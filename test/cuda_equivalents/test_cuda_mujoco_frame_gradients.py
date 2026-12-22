"""The frame velocity and acceleration gradients launched for the MuJoCo convention.

Each block must be the derivative of the frame's velocity or acceleration in MuJoCo
coordinates, taken by finite differences of the reference, in the three reference frames.
test/test_mujoco_frame_gradients.py checks the conversion alone, without a GPU."""
import contextlib
import io
import re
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
from test.cuda_equivalents.sanitizer import clean_summary, sanitizer_command
from test.mujoco_tangent import FRAMES, frame_gradient, states

pytestmark = [pytest.mark.cuda_equivalence, pytest.mark.robot_smoke, pytest.mark.floating_base]
RUNNER = Path(__file__).parent / "cuda_mujoco_frame_gradient_runner.cu"
STATES = 3
TOLERANCE = {"float": 2e-4, "double": 1e-7}


@pytest.fixture(scope="module", params=["go2", "g1"])
def model(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("mujoco_frame_gradients_" + request.param)
    with contextlib.redirect_stdout(io.StringIO()):
        GRiDCodeGenerator(URDFParser().parse(str(robot_urdf(request.param)), floating_base=True)).gen_all_code(
            algorithm_list=["frame_velocity_gradient", "frame_acceleration_gradient"],
            enable_mujoco_kernels=True, output_path=str(folder / "grid.cuh"))
    return folder, *states(request.param, STATES)


def build(folder, real):
    return cached_nvcc_executable(
        [RUNNER], [*kernel_flags(), "-lineinfo", f"-arch=sm_{_detect_cuda_arch()}", "-DGRID_GPUERRCHK_NO_EXIT",
                   f"-DGRID_TEST_REAL={real}"],
        exe_name="mujoco_frame_gradient_" + real, fallback_dir=folder, include_dirs=[folder],
        what="MuJoCo frame gradient runner")[0]


@pytest.mark.parametrize("mode", ["plain", "memcheck"])
@pytest.mark.parametrize("real", ["float", "double"])
def test_every_block_is_the_derivative_in_mujoco_coordinates(model, real, mode):
    folder, reference, rows = model
    dtype = np.float32 if real == "float" else np.float64
    exe = build(folder, real)
    (folder / "in.bin").write_bytes(rows.astype(dtype).tobytes())
    command = [str(exe), str(folder / "in.bin"), str(folder / "out.bin"), str(STATES)]
    if mode == "memcheck":
        command = [*sanitizer_command("memcheck"), *command]
    ran = subprocess.run(command, capture_output=True, text=True)
    log = ran.stdout + ran.stderr
    assert ran.returncode == 0 and re.search(r"^OK$", ran.stdout, re.M), log[-3000:]
    assert mode == "plain" or clean_summary("memcheck") in log, log[-3000:]

    values, at = np.fromfile(folder / "out.bin", dtype).astype(np.float64), 0
    nv, wrong = reference.robot.get_num_vel(), {}
    for frame in FRAMES:
        for acceleration in (False, True):
            want = np.stack([np.stack(frame_gradient(reference, row, frame, acceleration)) for row in rows])
            for form in ("batched", "compute_only"):
                # [state][block][column][row] in the kernel's column-major order
                got = values[at:at + want.size].reshape(STATES, -1, nv, 6).transpose(0, 1, 3, 2)
                at += want.size
                error = np.abs(got - want).max((2, 3)) / np.abs(want).max((2, 3))
                for k, e in enumerate(error.max(0)):
                    if not e < TOLERANCE[real]:
                        wrong[frame, "acceleration" if acceleration else "velocity", form, ("dq", "dqd", "dqdd")[k]] = float(e)
    assert at == values.size and not wrong, wrong
