"""The anti-LICM accesses of every emitted _single_timing kernel, evaluated without a GPU.

Each repetition writes one output element to global memory and adds elements written by
earlier repetitions to the inputs. The test evaluates the emitted index expressions for
thousands of repetitions against the real lengths: the per-state row the batched kernel
strides by, and the shared arena layout. A feedback read must hit a slot this launch
already wrote. test/cuda_equivalents/test_cuda_single_timing_feedback.py runs the kernels.
"""
import contextlib
import functools
import io
import re
from pathlib import Path

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator

REPETITIONS = range(2100)
ACROBOT = Path(__file__).parent / "cuda_equivalents/consumer_acrobot.urdf"
ALGORITHMS = ["all", "frame_jacobian", "frame_jacobian_dot", "frame_velocity", "frame_acceleration",
              "frame_velocity_gradient", "frame_acceleration_gradient", "osc_inertia", "end_effector_pose_runtime",
              "end_effector_pose_gradient_runtime"]
ROBOTS = {"iiwa14": (robot_urdf("iiwa14"), False), "go2": (robot_urdf("go2"), True), "acrobot": (ACROBOT, False)}
# go2 again with kernels of their own for every fixed joint: <algorithm>_kernel_<target>_single_timing.
TARGETS = "go2 fixed targets"
ACCESS = re.compile(r"(?:rep < (\d+) \? static_cast<T>\(0\) : )?"
                    r"(?:reinterpret_cast<(?:const )?volatile T \*>\((\w+)\)|(\b[sd]_\w+))\[([^\[\]]*\brep\b[^\[\]]*)\]( = )?")


def generate(robot, folder, **options):
    if robot == TARGETS:
        robot, options = "go2", dict(options, fixed_target_name="all")
    urdf, floating = ROBOTS[robot]
    with contextlib.redirect_stdout(io.StringIO()):
        model = URDFParser().parse(str(urdf), floating_base=floating)
        batch = [{"anchor_jid": 1, "offset": (0.0, 0.0, 0.1)}]
        GRiDCodeGenerator(model).gen_all_code(algorithm_list=ALGORITHMS, multi_target_batch=batch,
                                              output_path=str(folder / "grid.cuh"), **options)
    return (folder / "grid.cuh").read_text()


def kernels(header, single_timing):
    """(name with any fixed target, one body per emitted tier) of every kernel of one sort."""
    for indent, algorithm, target, body in re.findall(
            r"^( *)void (\w+?)_kernel(\w*)\([^{;]*\) ?\{\n(.*?)\n\1\}\n", header, re.S | re.M):
        if target.endswith("_single_timing") != single_timing:
            continue
        name = algorithm + target.removesuffix("_single_timing")
        prefix, *tiers = re.split(rf"\n{indent}    (?=(?:else )?if constexpr \(RESOURCE_TIER|else \{{)", "\n" + body)
        yield name, [prefix + tier for tier in tiers] or [prefix]


@functools.lru_cache(None)
def index(expression):
    return eval("lambda rep: " + expression)  # the emitted C and Python agree for values >= 0


@pytest.fixture(scope="module", params=[*ROBOTS, TARGETS])
def header(request, tmp_path_factory):
    return generate(request.param, tmp_path_factory.mktemp(request.param))


def rep_loops(header):
    rows = {(name, output): int(row) for name, tiers in kernels(header, False) for body in tiers
            for output, row in re.findall(r"&(d_\w+)\[size_t\(k\)\*(\d+)\]", body)}
    found = [(name, body, rows) for name, tiers in kernels(header, True) for body in tiers]
    assert all("for (int rep = 0; rep < NUM_TIMESTEPS; rep++){" in body for _, body, _ in found)
    assert len({name for name, *_ in found}) == len(set(re.findall(r"void (\w+_kernel\w*_single_timing)\(", header))) > 35
    return found


def test_kernels_of_a_fixed_target_are_checked_too(tmp_path):
    header = generate(TARGETS, tmp_path)
    targeted = set(re.findall(r"void (\w+)_kernel(_\w+)_single_timing\(", header))
    assert len(targeted) > 40 and {a + t for a, t in targeted} <= {name for name, *_ in rep_loops(header)}
    # the window that every kernel once used, in one of them
    start = header.index("void end_effector_pose_kernel_FL_foot_joint_single_timing(")
    changed = header[:start] + header[start:].replace("% (6)]", "& 1023]", 1)
    with pytest.raises(AssertionError, match="end_effector_pose_FL_foot_joint"):
        test_every_feedback_access_is_inside_its_buffer(changed)


def test_every_feedback_access_is_inside_its_buffer(header):
    checked = set()
    for name, body, rows in rep_loops(header):
        sizes = {b: int(n) for b, n in re.findall(r"(?://\s+|__shared__ )T (\w+)\[(\d+)\]", body)}
        output = next((o for o in re.findall(r"volatile T \*>\((d_\w+)\)\[[^\]]*\brep\b", body)), None)
        for _, cast, plain, expression, _ in ACCESS.findall(body):
            buffer = cast or plain
            assert not re.search(rf"T \*{buffer} = nullptr;(?!.*\n\s*{buffer} = )", body.split("for (int rep")[0], re.S), \
                f"{name}: {buffer} is null"
            size = rows.get((name, buffer)) or sizes.get(buffer) or rows[name, output]
            reach = [index(expression)(rep) for rep in REPETITIONS if rep >= 3]
            assert 0 <= min(reach) and max(reach) < size, f"{name}: {buffer}[{expression}] reaches {max(reach)} of {size}"
            checked.add(name)
    assert {"energy", "forward_dynamics", "forward_dynamics_gradient", "end_effector_pose_hessian",
            "multi_target_position", "inverse_dynamics_regressor_gradient"} <= checked


def test_feedback_reads_only_what_this_launch_wrote(header):
    checked = 0
    for name, body, _ in rep_loops(header):
        reads = [(int(guard or 0), out, expression) for guard, out, _, expression, assigned in ACCESS.findall(body)
                 if out.startswith("d_") and not assigned and "_aopt_fb" in body.split(expression)[0].split("\n")[-1]]
        if not reads:
            continue
        output = reads[0][1]
        stores = [e for _, out, _, e, assigned in ACCESS.findall(body) if out == output and assigned]
        staged = re.search(rf"\b{output}\[ind\] = ", body)
        assert stores or not staged, name
        for guard, _, expression in reads:
            written = set()
            for rep in REPETITIONS:
                if rep >= guard:
                    # A kernel without a staging copy computes in the output buffer itself.
                    assert index(expression)(rep) in written or not staged and rep, \
                        f"{name}: repetition {rep} reads {output}[{index(expression)(rep)}] before any write"
                written.update(index(e)(rep) for e in stores)
        checked += 1
    assert checked > 25


def test_a_kernel_that_computes_in_the_output_buffer_does_not_move_its_values(header):
    checked = set()
    for name, body, _ in rep_loops(header):
        for target, to, source, at in re.findall(
                r"volatile T \*>\((d_\w+)\)\[([^\]]*\brep\b[^\]]*)\] = (?:reinterpret_cast<const volatile T \*>\()?(\w+)\)?\[([^\]]*)\]", body):
            if source == target or re.search(rf"T \*{source} = {target};", body):
                assert all(index(to)(r) == index(at)(r) for r in REPETITIONS), f"{name}: {target}[{to}] = {source}[{at}]"
                checked.add(name)
    assert {"forward_dynamics_gradient", "inverse_dynamics_regressor_gradient", "multi_target_position"} <= checked


def test_every_feedback_write_is_between_barriers(header):
    """Thread 0 stores an element other threads computed and, in the next repetition, compute again.

    Dropping either barrier changed no value in the GPU tests, so this one reads the text.
    """
    checked = set()
    for name, body, _ in rep_loops(header):
        lines = [line.strip() for line in body.split("\n")]
        for at, line in enumerate(lines):
            if re.search(r"volatile T \*>\(d_\w+\)\[[^\]]*\brep\b[^\]]*\] = ", line):
                assert lines[at - 1] == lines[at + 1] == "__syncthreads();", f"{name}: {lines[at - 1:at + 2]}"
                checked.add(name)
    assert {"energy", "forward_dynamics_gradient", "multi_target_position"} <= checked and len(checked) > 25


def test_the_opt_out_emits_no_feedback(tmp_path, monkeypatch):
    monkeypatch.setenv("GRID_NO_LICM_BARRIER", "1")
    header = generate("acrobot", tmp_path)
    assert "_aopt_" not in header and not re.search(r"volatile T \*>\(\w+\)\[[^\]]*\brep\b", header)
