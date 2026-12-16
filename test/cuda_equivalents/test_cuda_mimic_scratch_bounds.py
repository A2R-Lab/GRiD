"""No inner may write past the scratch its caller carved, on a fixed base with mimic joints.

Two defects of one class, both silent on every robot the suite ran:
nonlinear_effects, generalized_gravity and gravity_torque gave
inverse_dynamics_inner six scratch values per coordinate where it writes six
per body; minv, and forward_dynamics and aba through it, gave crba_inner a
region sized per coordinate where it writes thirty-six per body. The follower
chain (one coordinate, four bodies) overruns the second, the linear chain (two
coordinates, four bodies) and fr3 the first.

Each robot runs twice under memcheck: on the generated header, and on the same
header with s_temp carved last (scratch_last), which turns an overrun that
would land in s_topology_helpers into one the sanitizer reports. fr3's bias
overrun was of that hidden kind.
"""
import contextlib
import io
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
from test.cuda_equivalents.mimic_scratch_model import scratch_last, write_follower_chain
from test.cuda_equivalents.polynomial_coupling_model import write_polynomial_chain

pytestmark = [pytest.mark.cuda_equivalence, pytest.mark.robot_smoke]

ALGORITHMS = ['inverse_dynamics', 'crba', 'aba', 'minv', 'forward_dynamics',
              'nonlinear_effects', 'generalized_gravity']
BATCH = 4


def _urdf(name, directory):
    if name == 'follower_chain':
        return write_follower_chain(directory)
    if name == 'linear_chain':
        return write_polynomial_chain(directory, 'linear')
    return robot_urdf(name)


def _symmetric(rows, n):
    """Dense matrices from the kernels' storage, which may hold one triangle."""
    out = []
    for m in rows.reshape(-1, n, n):
        if not np.any(np.tril(m, -1)) or not np.any(np.triu(m, 1)):
            m = m + m.T - np.diag(np.diag(m))
        out.append(m)
    return np.stack(out)


@pytest.mark.parametrize('layout', ['generated', 'scratch_last'])
@pytest.mark.parametrize('name', ['follower_chain', 'linear_chain', 'fr3'])
def test_fixed_base_mimic_kernels_stay_inside_their_arenas(tmp_path, name, layout):
    from RBDReference import RBDReference
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(str(_urdf(name, tmp_path)), floating_base=False)
        generator = GRiDCodeGenerator(robot)
        generator.gen_all_code(algorithm_list=ALGORITHMS, emit_plant=True, enable_mujoco_kernels=False,
                               output_path=str(tmp_path / 'grid.cuh'))
    assert generator.robot_has_mimic_joints() and robot.get_num_bodies() > robot.get_num_vel()
    if layout == 'scratch_last':
        header = tmp_path / 'grid.cuh'
        header.write_text(scratch_last(header.read_text()))
    exe, _ = cached_nvcc_executable(
        [Path(__file__).with_name('cuda_mimic_scratch_bounds_runner.cu')],
        [*kernel_flags(), '-lineinfo', f'-arch=sm_{_detect_cuda_arch()}'],
        exe_name='mimic_scratch_bounds', fallback_dir=tmp_path, include_dirs=[tmp_path],
        what='mimic scratch bounds runner')

    n = robot.get_num_vel()
    rng = np.random.default_rng(1207)
    q, v, u = [rng.uniform(-.4, .4, (BATCH, n)).astype(np.float32) for _ in range(3)]
    np.concatenate([q, v, u], axis=1).tofile(tmp_path / 'input.bin')
    ref = RBDReference(robot)
    q64, v64, u64, zero = q.astype(float), v.astype(float), u.astype(float), np.zeros(n)
    bias = np.stack([np.ravel(ref.inverse_dynamics(a, b, zero)[0]) for a, b in zip(q64, v64)])
    gravity = np.stack([np.ravel(ref.inverse_dynamics(a, zero, zero)[0]) for a in q64])
    mass = np.stack([np.asarray(ref.crba(a)) for a in q64])
    accel = np.stack([np.ravel(ref.forward_dynamics(a, b, c)) for a, b, c in zip(q64, v64, u64)])
    expected = {'inverse_dynamics': bias, 'crba': mass, 'aba': accel, 'minv': np.linalg.inv(mass),
                'forward_dynamics': accel, 'nonlinear_effects': bias, 'generalized_gravity': gravity,
                'gravity_torque': gravity}

    def run(command, output):
        ran = subprocess.run([*command, str(exe), str(tmp_path / 'input.bin'), str(output), '17'
                              if command else str(threads)], capture_output=True, text=True)
        log = ran.stdout + ran.stderr
        assert ran.returncode == 0 and 'OK' in ran.stdout, log
        return np.fromfile(output, np.float32), log

    def check(values, label):
        at = 0
        for key, want in expected.items():
            got = values[at:at + want.size].astype(float)
            at += want.size
            got = _symmetric(got, n) if want.ndim == 3 else got.reshape(want.shape)
            np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-4 * max(1.0, float(np.max(np.abs(want)))),
                                       err_msg=f'{name} {layout} {key} {label}')
        assert at == values.size

    baseline = None
    for threads in (1, 17, 32, 128):
        values, _ = run([], tmp_path / f'out-{threads}.bin')
        check(values, f'threads={threads}')
        if baseline is not None:
            np.testing.assert_array_equal(values.view(np.uint8), baseline.view(np.uint8))
        baseline = values

    sanitizer = shutil.which('compute-sanitizer')
    assert sanitizer, 'CUDA acceptance requires compute-sanitizer on the capable box'
    values, log = run([sanitizer, '--tool', 'memcheck', '--error-exitcode', '86'], tmp_path / 'memcheck.bin')
    (tmp_path / 'memcheck.log').write_text(log)
    assert 'ERROR SUMMARY: 0 errors' in log, log
    np.testing.assert_array_equal(values.view(np.uint8), baseline.view(np.uint8))
