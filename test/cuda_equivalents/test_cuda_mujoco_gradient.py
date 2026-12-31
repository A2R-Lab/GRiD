"""The first-order dynamics wrappers called for the MuJoCo convention, on a floating robot.

Every form (batched, compute-only, timing), with its scratch in shared memory and in the
workspace, must return the MuJoCo-convention answer of an
independent numpy reference, and nvcc must reject each call that has no MuJoCo kernel.
test/test_mujoco_flag_forwarding.py reads the same rules from the generated text, for every
wrapper; this module launches the kernels."""
import contextlib
import functools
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
from test.cuda_equivalents.sanitizer import clean_summary, sanitizer_command
from test.slot_sweep.reference import REFERENCES, State, model

pytestmark = [pytest.mark.cuda_equivalence, pytest.mark.robot_smoke, pytest.mark.floating_base]
HERE = Path(__file__).parent
RUNNER = HERE / "cuda_mujoco_gradient_runner.cu"
STATES = 5
TOLERANCE = {"float32": 2e-3, "float64": 1e-9}
# Where the scratch of the inverse dynamics gradient leaves shared memory depends on the
# robot and the precision. Its mass matrix once got a null pointer there.
CELLS = ["go2-float32-SHARED", "go2-float32-MINIMAL", "go2-float64-MINIMAL", "fetch-float64-LITE"]
BUFFER = {"inverse_dynamics": "c", "inverse_dynamics_gradient": "dc_du", "forward_dynamics_gradient": "df_du"}


@functools.lru_cache(None)
def reference_model(robot):
    return model(robot, True)


def generated(robot, folder, real="float"):
    with contextlib.redirect_stdout(io.StringIO()):
        GRiDCodeGenerator(URDFParser().parse(str(robot_urdf(robot)), floating_base=True), dtype=real).gen_all_code(
            algorithm_list=list(BUFFER), enable_mujoco_kernels=True, output_path=str(folder / "grid.cuh"))
    return folder


def inputs(nq, dtype):
    """``[state][q | qd | u | qdd][nq]`` in MuJoCo's convention, away from the identity rotation."""
    rng = np.random.default_rng(1222)
    x = rng.uniform(-0.8, 0.8, (STATES, 4, nq)).astype(dtype)
    x[:, 1:, -1] = 0  # velocities, forces and accelerations are one shorter than q
    x[:, 0, 3:7] = rng.standard_normal((STATES, 4)) + [1, 0, 0, 0]
    x[:, 0, 3:7] /= np.linalg.norm(x[:, 0, 3:7], axis=1, keepdims=True)
    return x


def expected(reference, name, row, mujoco=True):
    q, qd, u, qdd = np.asarray(row, np.float64)
    third = u if name == "forward_dynamics_gradient" else qdd
    state = State(reference, np.stack([q, qd, third]), mujoco)
    if name == "inverse_dynamics" and not mujoco:
        return state.torque(state.a)
    if name == "inverse_dynamics_gradient" and not mujoco:
        return np.concatenate([np.asarray(g).reshape(-1, order="F") for g in state.id_gradient(state.a)])
    return REFERENCES[name](state)[BUFFER[name]]


def repeated(name, row, repetition, first):
    """The inputs of a timing kernel's repetition, which overwrites one slot of every input
    buffer with its number and, for inverse dynamics, feeds the previous output back."""
    row = row.copy()
    row[0, repetition] = repetition
    if name == "inverse_dynamics_gradient":
        row[3, repetition] = repetition
        if repetition:
            row[0, repetition + 1] += first / (1 + abs(first))
    return row


@pytest.fixture(scope="module", params=[f"{cell}-{mode}" for cell in CELLS for mode in ("plain", "memcheck")])
def launched(request, tmp_path_factory):
    robot, dtype, tier, mode = request.param.split("-")
    real = {"float32": "float", "float64": "double"}[dtype]
    folder = generated(robot, tmp_path_factory.mktemp("mujoco_gradient"), real)
    reference = reference_model(robot)
    exe, _ = cached_nvcc_executable(
        [RUNNER], [*kernel_flags(), "-lineinfo", f"-arch=sm_{_detect_cuda_arch()}", "-DGRID_GPUERRCHK_NO_EXIT",
                   f"-DGRID_DEFAULT_RESOURCE_TIER=TIER_{tier}", f"-DREAL={real}"],
        exe_name="mujoco_gradient", fallback_dir=folder, include_dirs=[folder], what="MuJoCo gradient runner")
    x = inputs(reference.robot.get_num_pos(), dtype)
    (folder / "in.bin").write_bytes(x.tobytes())
    command = [str(exe), str(folder / "in.bin"), str(folder / "out.bin"), str(STATES)]
    if mode == "memcheck":
        command = [*sanitizer_command("memcheck"), *command]
    ran = subprocess.run(command, capture_output=True, text=True)
    log = ran.stdout + ran.stderr
    assert ran.returncode == 0 and re.search(r"^OK$", ran.stdout, re.M), log[-3000:]
    assert mode == "plain" or clean_summary("memcheck") in log, log[-3000:]
    values, at, out = np.fromfile(folder / "out.bin", dtype), 0, {}
    for name, count in re.findall(r"^launched (\w+) (\d+)$", ran.stdout, re.M):
        out.setdefault(name, []).append(values[at:at + int(count)])
        at += int(count)
    assert at == values.size and len(out) == 8
    return x, out, reference, TOLERANCE[dtype]


def close(got, want, tolerance):
    assert np.isfinite(got).all()
    error = np.abs(got - want).max() / np.abs(want).max()
    assert error < tolerance, error


@pytest.mark.parametrize("name", BUFFER)
@pytest.mark.parametrize("form", ["", "_compute_only"])
def test_every_state_has_the_mujoco_answer(launched, name, form):
    x, out, reference, tolerance = launched
    nv = reference.robot.get_num_vel()
    got = out[name + form][0].reshape(STATES, -1)
    if name == "inverse_dynamics":
        got = got[:, :nv]
    for row, values in zip(x, got):
        want = expected(reference, name, row)
        # The answer this wrapper must not give: the same numbers read as Pinocchio's. It has
        # to lie well outside the tolerance, or the check below could not tell the two apart.
        other = expected(reference, name, row, mujoco=False)
        assert np.abs(want - other).max() > 10 * tolerance * np.abs(want).max()
        close(values, want, tolerance)


@pytest.mark.parametrize("name", ["inverse_dynamics_gradient", "forward_dynamics_gradient"])
def test_a_timing_kernel_repeats_the_mujoco_computation(launched, name):
    """The second repetition starts from the caller's inputs again, converted once."""
    x, out, reference, tolerance = launched
    once, twice = out[name + "_single_timing"]
    close(once, expected(reference, name, repeated(name, x[0], 0, 0.0)), tolerance)
    close(twice, expected(reference, name, repeated(name, x[0], 1, float(once[0]))), tolerance)


def test_nvcc_rejects_a_call_without_a_mujoco_kernel(tmp_path):
    """Each refused call is an error of its own that names a supported one."""
    ran = subprocess.run([shutil.which("nvcc"), *kernel_flags(), f"-arch=sm_{_detect_cuda_arch()}", "-DREFUSED",
                          f"-I{generated('go2', tmp_path)}", "-c", str(RUNNER), "-o", str(tmp_path / "refused.o")],
                         capture_output=True, text=True)
    log = ran.stdout + ran.stderr
    assert ran.returncode != 0
    for name in BUFFER:
        for form in ("", "_compute_only", "_single_timing"):
            assert re.search(rf"static assertion failed.*\"{name}{form}: .*(USE_QDD\w*=|{name}<)", log), (name, form, log[-3000:])
