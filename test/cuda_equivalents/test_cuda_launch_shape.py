"""A host wrapper never launches more blocks than the workspace has slots.

The armature gradient capped only the x dimension of the grid, so a grid of
1 x 2 blocks on a workspace fitted to one slot wrote past the arena; memcheck
reports it, the values do not. The other cases are the shapes a kernel cannot
cover: a z layer repeats every state, and a _single_timing kernel computes state
0 in every block. test/test_host_launch_shapes.py checks the arithmetic of every
wrapper without a GPU.
"""
import contextlib
import io
import re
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

pytestmark = [pytest.mark.cuda_equivalence, pytest.mark.robot_smoke, pytest.mark.floating_base]

BATCH = 7
INVALID_CONFIGURATION = 9
WRAPPERS = ("armature", "forward_dynamics", "inverse_dynamics")


@pytest.fixture(scope="module")
def launch(tmp_path_factory):
    folder = tmp_path_factory.mktemp("launch_shape")
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(str(robot_urdf("go2")), floating_base=True)
        GRiDCodeGenerator(robot, runtime_armature=True).gen_all_code(
            algorithm_list=["forward_dynamics_armature_gradient", "forward_dynamics", "inverse_dynamics"],
            enable_mujoco_kernels=False, output_path=str(folder / "grid.cuh"))
    # Every tier default is the spilling one, so each scratch kernel here uses its workspace slot.
    exe, _ = cached_nvcc_executable(
        [Path(__file__).with_name("cuda_launch_shape_runner.cu")],
        [*kernel_flags(), "-lineinfo", f"-arch=sm_{_detect_cuda_arch()}", "-DGRID_GPUERRCHK_NO_EXIT",
         "-DGRID_DEFAULT_RESOURCE_TIER=TIER_MINIMAL"],
        exe_name="launch_shape", fallback_dir=folder, include_dirs=[folder], what="launch shape runner")
    sanitizer = shutil.which("compute-sanitizer")
    assert sanitizer, "CUDA acceptance requires compute-sanitizer on the capable box"

    def run(which, blocks, slots, *, memcheck=True, threads=64):
        output = folder / "out.bin"
        output.unlink(missing_ok=True)
        command = [sanitizer, "--tool", "memcheck", "--error-exitcode", "86"] if memcheck else []
        ran = subprocess.run([*command, str(exe), which, *map(str, blocks), str(slots), str(output), str(threads)],
                             capture_output=True, text=True)
        log = ran.stdout + ran.stderr
        assert ran.returncode == 0 and "OK" in ran.stdout, log[-4000:]
        assert not memcheck or "ERROR SUMMARY: 0 errors" in log, log[-4000:]
        row, used, error = map(int, re.search(r"^row=(\d+) used=(\d+) error=(\d+)$", ran.stdout, re.M).groups())
        host, device = np.fromfile(output, np.float32).reshape(2, BATCH, row)[:, :, :used]
        return host, device, error, log

    return run


@pytest.mark.parametrize("which", WRAPPERS)
def test_two_dimensional_grids_stay_inside_the_fitted_slots(launch, which):
    # Controls: one block on one slot, and as many slots as blocks.
    want, _, error, _ = launch(which, (1, 1, 1), 1)
    assert error == 0 and np.isfinite(want).all() and all(np.any(row) for row in want)
    assert len({row.tobytes() for row in want}) == BATCH  # the states differ
    for blocks, slots in (((1, 2, 1), 3), ((1, 2, 1), 1), ((3, 2, 1), 7), ((3, 2, 1), 3), ((4, 3, 1), 7)):
        host, device, error, _ = launch(which, blocks, slots)
        assert error == 0, (blocks, slots)
        for got in (host, device):
            assert got.tobytes() == want.tobytes(), (blocks, slots)


@pytest.mark.parametrize("which", WRAPPERS)
def test_a_grid_with_z_layers_is_refused(launch, which):
    for blocks in ((1, 1, 2), (3, 2, 2)):
        host, device, error, log = launch(which, blocks, BATCH, memcheck=False)
        assert error == INVALID_CONFIGURATION, log
        assert "%u x %u x %u: z must be 1" % blocks in log
        assert np.isnan(host).all() and np.isnan(device).all(), "a refused call must not launch"


def test_single_timing_takes_exactly_one_block(launch):
    _, device, error, _ = launch("forward_dynamics_single_timing", (1, 1, 1), 1)
    assert error == 0 and np.isfinite(device[0]).all() and np.isnan(device[1:]).all()
    for blocks in ((2, 1, 1), (1, 2, 1), (1, 1, 2)):
        host, device, error, log = launch("forward_dynamics_single_timing", blocks, 3, memcheck=False)
        assert error == INVALID_CONFIGURATION, log
        assert "one state in one block" in log
        assert np.isnan(host).all() and np.isnan(device).all(), "a refused call must not launch"
