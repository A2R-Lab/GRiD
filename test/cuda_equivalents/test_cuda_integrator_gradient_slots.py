"""The integrator gradients stay inside a workspace arena with fewer slots than states.

The arena holds one slice per launched block and the host caps the grid at the
fitted slot count, so a kernel that addresses it by state writes past its end.
The outputs do not show that, because every state still reads back what it
wrote. Each case therefore runs under the memory checker as well, at every
resource tier, and must reproduce the shared-tier answer bit for bit.
"""
import contextlib
import io
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from URDFParser import URDFParser
from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from grid_codegen.nvcc_flags import kernel_flags
from test.cuda_equivalents.cuda_harness import _detect_cuda_arch
from test.cuda_equivalents.executable_cache import cached_nvcc_executable

pytestmark = [pytest.mark.cuda_equivalence, pytest.mark.robot_smoke]

BATCH = 8
SLOTS = (1, 3, BATCH)  # serialized, does not divide the batch, one per state
TIERS = 3
THREADS = 128


@pytest.mark.parametrize(('name', 'dtype', 'integrator', 'mujoco'), [
    ('iiwa14', 'float32', 'EULER', False),
    ('go2', 'float32', 'EULER', False), ('go2', 'float32', 'EULER', True),
    ('go2', 'float64', 'EULER', False)])
def test_integrator_gradients_use_one_slice_per_block(tmp_path, name, dtype, integrator, mujoco):
    floating = name == 'go2'
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(str(robot_urdf(name)), floating_base=floating)
        GRiDCodeGenerator(robot, dtype=dtype).gen_all_code(
            algorithm_list=['integrator_gradient'], enable_mujoco_kernels=floating,
            output_path=str(tmp_path / 'grid.cuh'))
    real = np.dtype(dtype)
    exe, _ = cached_nvcc_executable(
        [Path(__file__).with_name('cuda_integrator_gradient_slots_runner.cu')],
        [*kernel_flags(), '-lineinfo', f'-arch=sm_{_detect_cuda_arch()}', f'-DGRID_BATCH={BATCH}',
         f"-DGRID_T={'double' if real.itemsize == 8 else 'float'}",
         f'-DVARIANT={integrator}', f'-DWITH_CONVENTION={str(mujoco).lower()}',
         *(['-DWITH_MJX'] if floating else [])],
        exe_name='integrator_gradient_slots', fallback_dir=tmp_path, include_dirs=[tmp_path],
        what='integrator gradient slots runner')

    nv, nq = robot.get_num_vel(), robot.get_num_pos()
    rng = np.random.default_rng(78)
    state = rng.uniform(-.8, .8, (BATCH, 3, nq)).astype(real)
    if floating:
        state[:, 0, 3:7] /= np.linalg.norm(state[:, 0, 3:7], axis=1, keepdims=True)
    state.tofile(tmp_path / 'input.bin')
    sanitizer = shutil.which('compute-sanitizer')
    assert sanitizer, 'CUDA acceptance requires compute-sanitizer on the capable box'

    def run(slots, prefix, label):
        env = dict(os.environ, GRID_WORKSPACE_TIMESTEP_SLOTS=str(slots))
        out = tmp_path / f'{label}-{slots}.bin'
        ran = subprocess.run([*prefix, str(exe), str(tmp_path / 'input.bin'), str(out), str(THREADS)],
                             capture_output=True, text=True, env=env)
        log = ran.stdout + ran.stderr
        assert ran.returncode == 0 and f'OK cases={TIERS} slots={slots} uses_workspace=1' in log, log[-4000:]
        values = np.fromfile(out, real).reshape(TIERS, -1)
        assert values.shape[-1] == BATCH * (12 * nv * nv + nq + nv) and np.isfinite(values).all()
        return values, log

    baseline, _ = run(BATCH, [], 'plain')
    baseline = baseline[:1]  # the shared tier with one slice per state
    for slots in SLOTS:
        for label, prefix in (('plain', []), ('checked', [
                sanitizer, '--tool', 'memcheck', '--error-exitcode', '86'])):
            values, log = run(slots, prefix, label)
            if prefix:
                assert 'ERROR SUMMARY: 0 errors' in log, log[-4000:]
            np.testing.assert_array_equal(values, np.broadcast_to(baseline, values.shape),
                                          err_msg=f'{name} {dtype} {integrator} slots={slots} {label}')
