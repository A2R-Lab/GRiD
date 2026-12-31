"""The forward dynamics gradient that takes the acceleration and inverse mass matrix as inputs.

It must equal the gradient that computes both itself, in every state. The host packs one
NUM_VEL x NUM_VEL matrix per state, and a spilled matrix must have its place in the workspace
before the inputs are copied into it."""
import contextlib
import io
import os
import re
import subprocess
from pathlib import Path

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from grid_codegen.nvcc_flags import kernel_flags
from test.cuda_equivalents.cuda_harness import _detect_cuda_arch
from test.cuda_equivalents.executable_cache import cached_nvcc_executable
from test.cuda_equivalents.sanitizer import clean_summary, sanitizer_command

pytestmark = [pytest.mark.cuda_equivalence, pytest.mark.robot_smoke, pytest.mark.floating_base]
HERE = Path(__file__).parent


@pytest.fixture(scope="module", params=["iiwa14-SHARED", "iiwa14-MINIMAL", "go2-SHARED", "go2-MINIMAL"])
def runner(request, tmp_path_factory):
    robot, tier = request.param.split("-")
    folder = tmp_path_factory.mktemp(request.param)
    with contextlib.redirect_stdout(io.StringIO()):
        model = URDFParser().parse(str(robot_urdf(robot)), floating_base=robot == "go2")
        GRiDCodeGenerator(model).gen_all_code(
            algorithm_list=["forward_dynamics_gradient", "forward_dynamics", "minv"],
            enable_mujoco_kernels=False, output_path=str(folder / "grid.cuh"))
    exe, _ = cached_nvcc_executable(
        [HERE / "cuda_fd_gradient_given_minv_runner.cu"],
        [*kernel_flags(), "-lineinfo", f"-arch=sm_{_detect_cuda_arch()}", "-DGRID_GPUERRCHK_NO_EXIT",
         f"-DGRID_DEFAULT_RESOURCE_TIER=TIER_{tier}"],
        exe_name="fd_gradient_given_minv", fallback_dir=folder, include_dirs=[folder],
        what="forward dynamics gradient runner")
    return exe


def errors(command, slots=None):
    limit = {} if slots is None else {"GRID_WORKSPACE_TIMESTEP_SLOTS": str(slots)}
    ran = subprocess.run(command, capture_output=True, text=True, env={**os.environ, **limit})
    log = ran.stdout + ran.stderr
    assert ran.returncode == 0 and re.search(r"^OK$", ran.stdout, re.M), log[-3000:]
    return [float(e) for e in re.findall(r"^state \d+ (\S+)$", ran.stdout, re.M)], log


def test_every_state_equals_the_gradient_from_the_applied_force(runner):
    worst, _ = errors([str(runner), "9"])
    assert len(worst) == 9 and max(worst) < 1e-3, worst


def test_memcheck_finds_no_access_outside_the_inputs(runner):
    worst, log = errors([*sanitizer_command("memcheck"), str(runner), "9"])
    assert len(worst) == 9 and clean_summary("memcheck") in log, log[-3000:]


def test_a_batch_larger_than_the_workspace(runner):
    """Most states share a slot with others. A slice moved by the state leaves the slot, and
    with few states it lands in space of the same slot that nothing uses."""
    states = 400
    worst, _ = errors([str(runner), str(states)], slots=4)
    assert len(worst) == states and max(worst) < 1e-3, sorted(worst)[-5:]
    worst, log = errors([*sanitizer_command("memcheck"), str(runner), str(states)], slots=1)
    assert len(worst) == states and max(worst) < 1e-3 and clean_summary("memcheck") in log, log[-3000:]
