"""The feedback a _single_timing kernel uses to defeat loop-invariant code motion.

These kernels repeat state 0 and make each repetition depend on the ones before it:
repetition m overwrites input slot m with m and adds earlier outputs to the next three
input slots. The feedback goes through the output buffer, which holds as little as one
state, so it must stay inside that state and never read a slot this launch has not
written. Three referees, because each misses something:

* memcheck with 4096 bytes of padding, on buffers of exactly the allocated size;
* NaN guards around the output and a NaN filled output, compared bytewise;
* a replay: the batched kernel evaluated on the inputs repetition m must have seen.

test/test_single_timing_feedback_codegen.py checks the indices of every emitted kernel
without a GPU.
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

HERE = Path(__file__).parent
GUARD = 4096
BOTH = ("forward_dynamics", "energy", "end_effector_pose_hessian")
GO2 = BOTH + ("osc_inertia",)  # singular, in the batched kernel too, on an arm with fewer than six joints
FRAME_KINEMATICS = ("frame_velocity", "frame_acceleration", "frame_velocity_gradient", "frame_acceleration_gradient")
# Every other kernel family that feeds its output back, on a two-joint arm (2 to 160 outputs).
SMALL = BOTH + (
    "end_effector_pose", "end_effector_pose_gradient", "inverse_dynamics", "minv", "aba", "crba",
    "inverse_dynamics_gradient", "forward_dynamics_gradient", "inverse_dynamics_regressor_gradient",
    "inverse_dynamics_qdd", "inverse_dynamics_gradient_qdd", "forward_dynamics_gradient_qdd",
    "f_ext_gradient", "f_ext_gradient_dq", "integrator", "integrator_gradient", "integrator_with_gradient",
    "generalized_gravity", "nonlinear_effects", "com", "ccrba", "cmm_time_variation", "frame_jacobian",
    "frame_jacobian_dot", *FRAME_KINEMATICS, "end_effector_pose_runtime", "end_effector_pose_gradient_runtime",
    "multi_target_position", "multi_target_position_gradient")
CASES = [("go2", f) for f in GO2] + [(robot, f) for robot in ("small-shared", "small-minimal") for f in SMALL]
NO_FEEDBACK = {"forward_dynamics_gradient", "forward_dynamics_gradient_qdd"}  # its input still changes with the repetition


class Kernels:
    def __init__(self, folder, robot):
        self.folder, self.go2 = folder, robot == "go2"
        self.tier = "SHARED" if robot == "small-shared" else "MINIMAL"
        options = dict(algorithm_list=list(GO2))
        if not self.go2:
            options = dict(multi_target_batch=[{"anchor_jid": 1, "offset": (0.0, 0.0, 0.1)}],
                           algorithm_list=["all", "frame_jacobian", "frame_jacobian_dot", *FRAME_KINEMATICS,
                                           "end_effector_pose_runtime", "end_effector_pose_gradient_runtime"])
        urdf = robot_urdf("go2") if self.go2 else HERE / "consumer_acrobot.urdf"
        with contextlib.redirect_stdout(io.StringIO()):
            model = URDFParser().parse(str(urdf), floating_base=self.go2)
            GRiDCodeGenerator(model).gen_all_code(
                enable_mujoco_kernels=False, output_path=str(folder / "grid.cuh"), **options)
        self.nq, self.nv = model.get_num_pos(), model.get_num_vel()
        self.header = (folder / "grid.cuh").read_text()
        self.exe, _ = cached_nvcc_executable(
            [HERE / "cuda_single_timing_feedback_runner.cu"],
            [*kernel_flags(), "-lineinfo", f"-arch=sm_{_detect_cuda_arch()}", "-DGRID_GPUERRCHK_NO_EXIT",
             f"-DGRID_DEFAULT_RESOURCE_TIER=TIER_{self.tier}", *([] if self.go2 else ["-DFEEDBACK_ALL_FAMILIES"])],
            exe_name="single_timing_feedback", fallback_dir=folder, include_dirs=[folder],
            what="single timing feedback runner")
        listed = subprocess.run([str(self.exe), "list"], capture_output=True, text=True, check=True).stdout
        self.row = {name: int(row) for name, row in re.findall(r"^family (\w+) (\d+)$", listed, re.M)}
        assert set(self.row) == set(GO2 if self.go2 else SMALL)

    def used(self, family):  # an acceleration is NUM_VEL values in a NUM_POS wide row
        return self.nv if family in ("forward_dynamics", "aba") else self.row[family]

    def states(self, count):
        k, i = np.arange(count)[:, None], np.arange(4 * self.nq + self.nv ** 2)[None]
        x = (.12 * np.sin(.35 * k + .41 * i)).astype(np.float32)
        if self.go2:
            angle = .13 * (k[:, 0] + 1)
            x[:, 3:5], x[:, 5], x[:, 6] = 0, np.sin(angle), np.cos(angle)
        return x

    def body(self, family):
        """The emitted rep-loop kernel, reduced to the tier under test."""
        for indent, parameters, body in re.findall(
                rf"^( *)void {family.removesuffix('_qdd')}_kernel_single_timing\(([^{{;]*)\) ?\{{\n(.*?)\n\1\}}\n", self.header, re.S | re.M):
            if ("T *d_qdd, const" in parameters) != family.endswith("_qdd"):
                continue  # the other overload
            pieces = re.split(rf"\n{indent}    (?=(?:else )?if constexpr \(RESOURCE_TIER|else \{{)", "\n" + body)[1:]
            return body if not pieces else pieces[0] if self.tier == "SHARED" else pieces[-1]
        raise AssertionError(family)

    def launch(self, family, counts, *, mode="single", capacity=1, guard=GUARD, fill="fill", x=None,
               threads=64, memcheck=False):
        """Output buffers of each launch as [launch, guard | capacity rows | guard], and the log."""
        x = self.states(capacity) if x is None else x
        source, output = self.folder / "in.bin", self.folder / "out.bin"
        source.write_bytes(np.asarray(x, np.float32).tobytes())
        output.unlink(missing_ok=True)
        command = [str(self.exe), family, mode, ",".join(map(str, counts)), str(capacity), str(threads),
                   str(guard), fill, str(source), str(output)]
        if memcheck:
            sanitizer = shutil.which("compute-sanitizer")
            assert sanitizer, "CUDA acceptance requires compute-sanitizer on the capable box"
            command = [sanitizer, "--tool", "memcheck", "--padding", "4096", "--error-exitcode", "86", *command]
        ran = subprocess.run(command, capture_output=True, text=True)
        log = " ".join(command) + "\n" + ran.stdout + ran.stderr
        assert ran.returncode == 0 and re.search(r"^OK$", ran.stdout, re.M), log[-4000:]
        assert not memcheck or "ERROR SUMMARY: 0 errors" in log, log[-4000:]
        launched = re.findall(rf"^launched {family} {mode} (\d+)$", ran.stdout, re.M)
        assert launched == [str(n) for n in counts], log[-4000:]
        out = np.fromfile(output, np.float32).reshape(len(counts), 2 * guard + capacity * self.row[family])
        return out, log

    def state0(self, family, counts, **options):
        out, _ = self.launch(family, counts, **options)
        guard = options.get("guard", GUARD)
        return out[:, guard:guard + self.used(family)]

    def batched(self, family, x):
        out, _ = self.launch(family, [len(x)], mode="batched", capacity=len(x), x=x)
        return out[0, GUARD:-GUARD].reshape(len(x), -1)[:, :self.used(family)]


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    built = {}

    def get(robot):
        if robot not in built:
            built[robot] = Kernels(tmp_path_factory.mktemp(robot.replace("-", "_")), robot)
        return built[robot]
    return get


# robot, family, capacity, repetitions. Go2 forward dynamics at capacity 7 has 133 output
# elements, energy at 256 has 768, the arm's forward dynamics gradient at 1 has 8.
MEMCHECK = {
    "short-read": ("go2", "forward_dynamics", 7, 2),
    "write-past-133": ("go2", "forward_dynamics", 7, 134),
    "wraparound": ("go2", "forward_dynamics", 7, 1025),
    "energy-768": ("go2", "energy", 256, 1),
    "small-gradient": ("small-shared", "forward_dynamics_gradient", 1, 64),
    "small-gradient-spilled": ("small-minimal", "forward_dynamics_gradient", 1, 64),
    "spilled-hessian": ("small-minimal", "end_effector_pose_hessian", 256, 1),
}


@pytest.mark.parametrize("case", MEMCHECK)
def test_memcheck_finds_no_access_outside_the_output(kernels, case):
    robot, family, capacity, reps = MEMCHECK[case]
    kernels(robot).launch(family, [reps], capacity=capacity, guard=0, memcheck=True)


@pytest.mark.parametrize("mode,family,capacity,count", [
    ("batched", "forward_dynamics", 7, 7), ("batched", "energy", 256, 256), ("single", "energy", 342, 1)])
def test_memcheck_controls(kernels, mode, family, capacity, count):
    kernels("go2").launch(family, [count], mode=mode, capacity=capacity, guard=0, fill="zero", memcheck=True)


@pytest.mark.parametrize("robot,family", CASES)
def test_only_state_zero_of_the_output_is_written(kernels, robot, family):
    k = kernels(robot)
    counts = [1, 2, 9, 65, 134, 1026]
    out, _ = k.launch(family, counts, capacity=2)
    outside = np.delete(out, np.s_[GUARD:GUARD + k.used(family)], axis=1)
    assert (outside.view(np.uint32) == 0xFFFFFFFF).all(), np.argwhere(outside.view(np.uint32) != 0xFFFFFFFF)[:5]


def test_an_energy_result_has_three_elements(kernels):
    # A buffer large enough for the old fixed window, so only the source of the write is in question.
    out, _ = kernels("go2").launch("energy", [8], capacity=342, fill="zero")
    assert np.any(out[0, GUARD:GUARD + 3]) and not np.any(np.delete(out[0], np.s_[GUARD:GUARD + 3]))


@pytest.mark.parametrize("robot,family", CASES)
def test_results_are_finite_and_repeatable(kernels, robot, family):
    k = kernels(robot)
    counts = [1, 2, 3, 4, 134, 1025, 1100, 5000]
    poisoned = k.state0(family, counts + counts)
    assert np.isfinite(poisoned).all(), [n for n, y in zip(counts, poisoned) if not np.isfinite(y).all()]
    assert poisoned[:len(counts)].tobytes() == poisoned[len(counts):].tobytes()
    assert k.state0(family, counts, fill="zero").tobytes() == poisoned[:len(counts)].tobytes()
    assert k.state0(family, counts, threads=1).tobytes() == poisoned[:len(counts)].tobytes()


def close(got, want):
    scale = np.abs(want).max(axis=1, keepdims=True)
    return np.abs(got - want) <= 2e-5 * scale + 1e-6


@pytest.mark.parametrize("family", ("forward_dynamics", "energy"))
def test_first_repetition_matches_the_batched_kernel(kernels, family):
    """A control: with room for the fixed window and zeros in it, one repetition was right."""
    k = kernels("go2")
    x = k.states(1)
    x[0, 0] = 0
    assert close(k.state0(family, [1], capacity=342, fill="zero"), k.batched(family, x)).all()


@pytest.mark.parametrize("robot,family", CASES)
def test_each_repetition_matches_the_batched_kernel(kernels, robot, family):
    """Repetition m sees state 0 with slot m set to m and the last three outputs added."""
    k = kernels(robot)
    body, used = k.body(family), k.used(family)
    slots, *more = map(int, re.findall(r"\)\[rep % \((\d+)\)\] = static_cast<T>\(rep\);", body))
    staged = re.search(rf"\bd_\w+\[ind\] = s_{re.search(r'fb1 = .*?d_(\w+)', body)[1]}\[ind\];" if "fb1" in body else "$", body)
    repetitions = sorted({0, 1, 2, 3, 4, used - 1, used, used + 1, 133, 1024, 1030})
    counts = sorted({n for m in repetitions for n in range(max(1, m - 2), m + 2)})
    result = dict(zip(counts, k.state0(family, counts)))
    x = np.repeat(k.states(1), len(repetitions), axis=0)
    for row, m in zip(x, repetitions):
        row[m % slots] = m
        for start, size in zip((3 * k.nq, 4 * k.nq), more):  # qdd and Minv, where they are inputs
            row[start + m % size] = m
        for back in (1, 2, 3):
            if m >= back and family not in NO_FEEDBACK:
                # The slot holds what the last repetition with this remainder stored, or, in a
                # kernel that computes in the output buffer, the latest result.
                writer = m - 1 - (back - 1) % used if staged else m - 1
                value = result[writer + 1][(m - back) % used]
                row[(m + back) % slots] += value / (1 + abs(value))
    got, want = np.array([result[m + 1] for m in repetitions]), k.batched(family, x)
    assert np.isfinite(want).all()
    assert close(got, want).all(), [(m, g, w) for m, g, w in zip(repetitions, got, want) if not close(g[None], w[None]).all()][:3]
    assert len({y.tobytes() for y in got}) > 1, "the repetitions do not depend on their number"
