"""The internal memory report, on the CPU: its arithmetic, its labels and its controls.

``test/python_wrappers/test_memory_plan_handles.py`` compares the same report with what
compiled handles allocate."""
import copy
import functools
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

import grid_rbd
from grid_assets import robot_urdf
from grid_codegen import memory_plan
from grid_rbd import _memory
from grid_rbd._handle import RobotHandle
from test.python_wrappers.memory_trace import CAPACITY, ROBOTS, SELECTIONS, differences, expected_allocations, name_runtime_arrays, options, read_events

REPO = Path(__file__).resolve().parents[1]
GIB = 2**30
SETTING = "GRID_WORKSPACE_TIMESTEP_SLOTS"


@functools.lru_cache(maxsize=None)
def generated(robot, selection="default", dtype="float32", **more):
    chosen = options(robot, selection, dtype, cuda_arch=120, **more)
    return _memory._generated(robot, str(robot_urdf(robot)), chosen)


def report(robot, selection="default", dtype="float32", capacity=CAPACITY, **more):
    return _memory._report(generated(robot, selection, dtype), capacity, **more)


def as_observed(context):
    """The report's own claims in the recorder's format, as a base for the controls."""
    return {kind: [i["bytes"] for i in items] for kind, items in expected_allocations(context).items()}


@pytest.mark.parametrize("text, value", [
    ("3*N*size_t(B)*sizeof(T)", 3 * 36 * 16384 * 4),
    ("sizeof(T)*N*N*N*B", 4 * 36**3 * 16384),
    ("(B > 1024 ? B : 1024)*sizeof(T)", 16384 * 4),
    ("(0 ? missing : 2)", 2),
    ("1 || missing", 1),
    ("(5 + 255) & ~(size_t)255", 256),
    ("std::max((size_t)3, (size_t)(N * N))", 1296),
    ("grid::N", 36),
])
def test_expressions_follow_cxx(text, value):
    scope = memory_plan.Scope(4).child(N=36, B=16384)
    assert scope.evaluate(text)[1] == value


@pytest.mark.parametrize("text", ["N*N*N*B*sizeof(T)", "size_t(N*N*N*B)", "(size_t)3 - (size_t)4", "sizeof(T)*(0 - N)"])
def test_a_32_bit_product_is_an_error_and_not_a_wide_number(text):
    with pytest.raises(memory_plan.CxxOverflow):
        memory_plan.Scope(4).child(N=36, B=1 << 20).evaluate(text)


@pytest.mark.parametrize("text", ["missing*2", "2 +", "f(1)", "a.b"])
def test_an_expression_that_cannot_be_read_is_refused(text):
    with pytest.raises((KeyError, ValueError, IndexError)):
        memory_plan.Scope(4).evaluate(text)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("robot", ROBOTS)
def test_no_generated_size_overflows_at_planning_capacities(robot, dtype):
    for capacity in (4096, 16384):
        found = report(robot, dtype=dtype, capacity=capacity)
        small = report(robot, dtype=dtype, capacity=1024)
        for name in ("d_idsva_so", "d_dAB", "d_workspace"):
            many, few = (next(i["bytes"] for i in r["contexts"][0]["device"]["arena"] if i["name"] == name) for r in (found, small))
            assert many == few * (capacity // 1024)


def test_a_restored_narrow_size_is_reported():
    generator, scope, *_ = generated("g1")
    arena = copy.copy(generator.arena_plan)
    record = arena.members["d_dY_dx"]
    wide = "sizeof(T)*2*NUM_VEL*NUM_VEL*10*NUM_BODIES*NUM_TIMESTEPS"
    assert record.size == wide
    narrow = type(record)(record.name, "2*NUM_VEL*NUM_VEL*10*NUM_BODIES*NUM_TIMESTEPS*sizeof(T)", *(
        getattr(record, f) for f in ("storage", "guards", "indent")))
    arena.members = {**arena.members, "d_dY_dx": narrow}
    memory_plan.arena_items(arena, scope, 2921, 1)
    with pytest.raises(memory_plan.CxxOverflow, match="NUM_TIMESTEPS"):
        memory_plan.arena_items(arena, scope, 2922, 1)


@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize("robot", ROBOTS)
def test_every_buffer_is_counted_once_with_a_label(robot, selection):
    found = report(robot, selection, workspace_slots=3)
    context, = found["contexts"]
    device = context["device"]["tables"] + context["device"]["arena"]
    items = device + context["host"]["staging"] + found["lazy"]
    names = [i["name"] for i in items]
    assert len(names) == len(set(names))
    assert all(i["kind"] in ("exact", "bound") and i["bytes"] > 0 for i in items)
    assert all("reason" in i for i in items if i["kind"] == "bound")
    assert sum(i["bytes"] for i in device) == found["totals"]["device"]["bytes"]
    assert sum(i["bytes"] for i in context["host"]["staging"]) == found["totals"]["host"]["bytes"]
    assert all(i["reserved_bytes"] % 256 == 0 and 0 <= i["reserved_bytes"] - i["bytes"] < 256 for i in context["device"]["arena"])
    assert all(i["bytes"] is None and i["reason"] for i in found["not_counted"])
    json.dumps(found)


def test_restricted_algorithms_drop_their_outputs():
    full, few = ({i["name"] for i in report("g1", s)["contexts"][0]["device"]["arena"]} for s in SELECTIONS)
    assert few < full
    assert {"d_idsva_so", "d_df2", "d_dY_dx", "d_f_ext_gradient_dq"} <= full - few


def test_opt_in_output_behind_an_allocation_gate_is_counted():
    chosen = dict(options("iiwa14", "default", "float32", cuda_arch=120), algorithm_list=["all", "forward_dynamics_armature_gradient"])
    found = _memory._report(_memory._generated("arm", str(robot_urdf("iiwa14")), chosen), CAPACITY)
    arena = {i["name"]: i["bytes"] for i in found["contexts"][0]["device"]["arena"]}
    assert arena["d_dqdd_da"] == 4 * 7 * 7 * CAPACITY and "d_dqdd_da" not in {
        i["name"] for i in report("iiwa14")["contexts"][0]["device"]["arena"]}


def test_workspace_follows_the_slot_count():
    def workspace(**more):
        return report("go2", **more)["contexts"][0]["device"]["arena"][-1]
    one, three, eight, free = (workspace(workspace_slots=1), workspace(workspace_slots=3), workspace(workspace_slots=8), workspace())
    assert one["name"] == "d_workspace" and one["kind"] == "exact"
    assert (one["slots"], three["slots"], eight["slots"]) == (1, 3, CAPACITY)     # clamped to the capacity
    assert three["bytes"] == 3 * one["bytes"] == 3 * one["bytes_per_slot"]
    assert free["kind"] == "bound" and free["bytes"] == eight["bytes"] and free["minimum_bytes"] == one["bytes"]


def test_slot_setting_in_the_environment_is_used(monkeypatch):
    monkeypatch.setenv("GRID_WORKSPACE_TIMESTEP_SLOTS", "2")
    last = report("iiwa14")["contexts"][0]["device"]["arena"][-1]
    assert (last["slots"], last["kind"], last["slots_source"]) == (2, "exact", "GRID_WORKSPACE_TIMESTEP_SLOTS")


@functools.lru_cache(maxsize=None)
def counted(robot, capacity, slots):
    """``(table bytes, aligned arena bytes)`` of one context with a fixed slot count."""
    device = report(robot, capacity=capacity, workspace_slots=slots)["contexts"][0]["device"]
    return sum(i["bytes"] for i in device["tables"]), device["arena_slab_bytes"]


class Runner:
    """The native calls ``install_device_pool`` makes. The size query answers with the aligned arena bytes
    that the GPU module compares with compiled handles."""

    def __init__(self, robot, capacity):
        self.robot, self.capacity, self.asked, self.installed = robot, capacity, [], None

    def has_owned_device_pool(self):
        return False

    def device_pool_used(self):
        return 0

    def device_pool_bytes(self, slots):
        self.asked.append(slots)
        return counted(self.robot, self.capacity, slots)[1]

    def install_owned_device_pool(self, pointer, size, slots, owner):
        self.installed = slots
        return True


def real_install(robot, capacity, budget):
    """Run the real ``RobotHandle.install_device_pool`` with a framework that grants ``budget`` counted bytes."""
    runner, tables = Runner(robot, capacity), counted(robot, capacity, 1)[0]

    def allocate(size):
        if tables + size > budget:
            raise MemoryError(size)
        return object(), 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        size = RobotHandle.install_device_pool(SimpleNamespace(_runner=runner, max_batch=capacity), allocate)
    return runner, size, caught


def predicted_slots(found):
    """The slot count of the slab one report expects a framework to grant. None: no slab is installed."""
    verdict = found["fit"]["device"]
    if "framework_slab" in verdict or verdict["status"] == "does_not_fit":
        return None
    return verdict.get("largest_slots", found["contexts"][0]["device"]["arena"][-1]["slots"])


def installed_slots(runner, capacity):
    return None if runner.installed is None else min(runner.installed, capacity)      # the generated code clamps


def check_the_rest(found, runner, size, caught, capacity):
    """What one report says beside the slot count, against the same real installation."""
    context, verdict = found["contexts"][0], found["fit"]["device"]
    assert context["slab_requests"][:len(runner.asked)] == runner.asked
    if runner.installed is None:
        assert size == 0 and len(caught) == 1 and "cudaMalloc" in str(caught[0].message)
        assert runner.asked == context["slab_requests"] and runner.asked[-1] == 1
        assert verdict["framework_slab"]["status"] == "refused_at_one_slot"
        return
    slots = installed_slots(runner, capacity)
    assert not caught and size == counted(runner.robot, capacity, slots)[1]
    assert verdict["status"] == ("counted_bytes_fit" if slots == context["device"]["arena"][-1]["slots"] else "needs_fewer_slots")


@pytest.mark.parametrize("slots, change, installed", [(4, 0, 4), (4, -1, 2), (2, 1, 2), (2, 0, 2), (2, -1, 1), (1, 0, 1), (1, -1, None)],
                         ids=["four", "four_less1", "two_plus1", "two", "two_less1", "one", "one_less1"])
def test_framework_slab_is_lowered_from_the_slot_setting_as_the_handle_lowers_it(monkeypatch, slots, change, installed):
    """The review's case: Go2, float32, capacity 8, PyTorch and a setting of four slots.

    The budget is the counted total at ``slots`` slots plus ``change`` bytes."""
    monkeypatch.setenv(SETTING, "4")
    budget = sum(counted("go2", 8, slots)) + change
    found = report("go2", backend="torch", capacity=8, device_free_bytes=budget)
    runner, size, caught = real_install("go2", 8, budget)
    assert runner.installed == installed and runner.asked == [4, 2, 1][:[4, 2, 1, None].index(installed) + 1]
    assert predicted_slots(found) == installed, found["fit"]["device"]
    check_the_rest(found, runner, size, caught, 8)
    workspace = found["contexts"][0]["device"]["arena"][-1]
    assert (workspace["slots"], workspace["kind"], workspace["slots_source"]) == (4, "bound", SETTING)
    assert found["totals"]["device"] == {"bytes": sum(counted("go2", 8, 4)), "kind": "bound", "minimum_bytes": sum(counted("go2", 8, 1))}
    if installed is None:      # the handle then allocates per buffer, where the setting is a fixed count
        native = report("go2", capacity=8, device_free_bytes=budget)
        fallback, verdict = found["fit"]["device"]["fallback"], found["fit"]["device"]
        assert (fallback["slots"], fallback["slots_source"], fallback["kind"]) == (4, SETTING, "exact")
        assert fallback["bytes"] == native["totals"]["device"]["bytes"] and "per buffer" in fallback["allocator"]
        assert (verdict["status"], verdict["short_bytes"]) == ("does_not_fit", native["fit"]["device"]["short_bytes"])
        assert verdict["framework_slab"]["short_bytes"] == 1


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("setting", [None, "1", "3", "5", "7", "16", " 4 ", "+4", "4.0", "0", "many"],
                         ids=["unset", "1", "3", "5", "7", "16", "4_in_spaces", "plus4", "4_point_0", "0", "text"])
def test_every_slab_budget_boundary_matches_the_real_install(monkeypatch, setting, backend):
    """Each slot count of the capacity, one byte under it and one byte over, for well-formed and other settings."""
    capacity = 7
    monkeypatch.delenv(SETTING, raising=False)
    if setting is not None:
        monkeypatch.setenv(SETTING, setting)
    cases, wrong = [], []
    for slots in range(1, capacity + 1):
        for change in (-1, 0, 1):
            budget = sum(counted("iiwa14", capacity, slots)) + change
            found = report("iiwa14", backend=backend, capacity=capacity, device_free_bytes=budget)
            cases.append((budget, found, *real_install("iiwa14", capacity, budget)))
            if predicted_slots(found) != installed_slots(cases[-1][2], capacity):
                wrong.append(f"{slots} slots{change:+d}: predicted {predicted_slots(found)}, installed {installed_slots(cases[-1][2], capacity)}")
    assert not wrong, wrong
    first = cases[0][2].asked[0]
    assert {installed_slots(c[2], capacity) for c in cases} == {min(first >> k, capacity) for k in range(6) if first >> k} | {None}
    for budget, found, runner, size, caught in cases:
        check_the_rest(found, runner, size, caught, capacity)
        if runner.installed is None:     # no slab: the report follows the per-buffer rule under the same setting
            native = report("iiwa14", capacity=capacity, device_free_bytes=budget)
            verdict = found["fit"]["device"]
            assert verdict["fallback"]["bytes"] == native["totals"]["device"]["bytes"]
            assert verdict["fallback"]["minimum_bytes"] == native["totals"]["device"]["minimum_bytes"]
            assert {k: verdict.get(k) for k in ("status", "short_bytes", "largest_slots")} == {
                k: native["fit"]["device"].get(k) for k in ("status", "short_bytes", "largest_slots")}


def test_extra_context_without_an_override_takes_the_slot_setting(monkeypatch):
    """The generated code reads a positive override first, then the setting, then fits the free memory."""
    def workspaces(**more):
        found = report("go2", capacity=8, extra_contexts=(0, 2, 16), **more)
        return found, [(w["slots"], w["kind"], w["slots_source"]) for w in (c["device"]["arena"][-1] for c in found["contexts"])]
    monkeypatch.delenv(SETTING, raising=False)
    free, seen = workspaces()
    assert seen == [(8, "bound", "one slot per state, lowered if memory is short"), (8, "bound", "auto-fit"),
                    (2, "exact", "argument"), (8, "exact", "argument")]
    assert free["totals"]["device"]["kind"] == "bound"
    monkeypatch.setenv(SETTING, "4")
    found, seen = workspaces()
    assert seen == [(4, "exact", SETTING), (4, "exact", SETTING), (2, "exact", "argument"), (8, "exact", "argument")]
    default, unset, *_ = found["contexts"]
    assert unset["device"] == default["device"] and unset["device"]["kind"] == "exact"
    alone = [report("go2", capacity=8, workspace_slots=n)["totals"]["device"]["bytes"] for n in (4, 4, 2, 8)]
    assert [c["device"]["bytes"] for c in found["contexts"]] == alone
    assert found["totals"]["device"] == {"bytes": sum(alone), "kind": "exact", "minimum_bytes": sum(alone)}
    # A framework halves its slab from the setting. Its further contexts are allocated per buffer at the setting.
    slab, seen = workspaces(backend="torch")
    assert seen == [(4, "bound", SETTING), (4, "exact", SETTING), (2, "exact", "argument"), (8, "exact", "argument")]
    assert slab["contexts"][1]["device"] == unset["device"]
    # The argument stands for the variable, so it reaches the same contexts.
    monkeypatch.setenv(SETTING, "2")
    given, seen = workspaces(workspace_slots=4)
    assert seen == [(4, "exact", "argument"), (4, "exact", SETTING), (2, "exact", "argument"), (8, "exact", "argument")]
    assert given["contexts"][1]["device"] == unset["device"]


def test_the_two_readers_of_the_slot_setting_are_modelled_apart(monkeypatch):
    """``install_device_pool`` accepts digits only. The generated code calls ``atoi``."""
    for text, framework, native in [("4", 4, 4), (" 4 ", 4, 4), ("+4", 0, 4), ("4.0", 0, 4), ("4 slots", 0, 4), ("0", 0, 0),
                                    ("-4", 0, 0), ("x4", 0, 0), ("", 0, 0)]:
        assert _memory._slot_settings(text) == (framework, native), text
        monkeypatch.setenv(SETTING, text)
        found = report("iiwa14", backend="torch", extra_contexts=(0,))
        assert [c["device"]["arena"][-1]["slots"] for c in found["contexts"]] == [framework or CAPACITY, native or CAPACITY]
        assert found["contexts"][0]["slab_requests"][0] == (framework or CAPACITY)
    with pytest.raises(ValueError, match="int"):
        _memory._slot_settings(str(2**31))


def test_contexts_and_frameworks():
    one = report("iiwa14", workspace_slots=3)
    two = report("iiwa14", workspace_slots=3, extra_contexts=(3,))
    assert two["totals"]["device"]["bytes"] == 2 * one["totals"]["device"]["bytes"]
    slab = report("iiwa14", workspace_slots=3, extra_contexts=(3,), backend="torch")
    default, extra = slab["contexts"]
    # Only the default context lives in the framework's slab, where every buffer is aligned.
    assert default["device"]["bytes"] == default["device"]["arena_slab_bytes"] + sum(i["bytes"] for i in default["device"]["tables"])
    assert extra["device"]["bytes"] == one["totals"]["device"]["bytes"] < default["device"]["bytes"]


def test_fit_is_unknown_without_a_budget():
    found = report("g1", capacity=16384)
    assert found["fit"]["device"]["status"] == found["fit"]["host"]["status"] == "unknown"
    need, least = found["totals"]["device"]["bytes"], found["totals"]["device"]["minimum_bytes"]

    def verdict(free, **more):
        return report("g1", capacity=16384, device_free_bytes=free, **more)["fit"]["device"]
    assert verdict(least - 1)["status"] == "does_not_fit"
    short = verdict(need - 1)
    assert short["status"] == "needs_fewer_slots" and 1 <= short["largest_slots"] < 16384
    roomy = verdict(2 * need)
    assert roomy["status"] == "counted_bytes_fit" and "not_counted" in roomy["reason"]
    assert verdict(need - 1, workspace_slots=16384)["status"] == "does_not_fit"     # a fixed slot count is never lowered
    assert verdict(need - 1, backend="jax")["largest_slots"] in {16384 >> k for k in range(1, 15)}


@pytest.mark.parametrize("robot", ROBOTS)
def test_controls_missing_output_wrong_size_and_unreported_buffer(robot):
    context, = report(robot, workspace_slots=3)["contexts"]
    claimed, observed = expected_allocations(context), as_observed(context)
    assert differences(claimed, observed) == []

    def without(items, name):
        return [i for i in items if i["name"] != name]
    missing = differences({**claimed, "device": without(claimed["device"], "d_Minv")}, observed)
    assert len(missing) == 1 and "allocated but not reported" in missing[0]
    wrong = [{**i, "bytes": i["bytes"] + 4} if i["name"] == "d_Minv" else i for i in claimed["device"]]
    assert differences({**claimed, "device": wrong}, observed) == [
        f"device: d_Minv reported with {wrong[[i['name'] for i in wrong].index('d_Minv')]['bytes']} bytes, "
        f"allocated {observed['device'][[i['name'] for i in wrong].index('d_Minv')]}"]
    fewer = {**observed, "pinned": observed["pinned"][1:]}
    assert differences(claimed, fewer) == [f"pinned: {claimed['pinned'][0]['name']} reported with {claimed['pinned'][0]['bytes']} bytes but not allocated"]
    assert differences(claimed, {**observed, "other": [0]}) == ["other: 0 bytes allocated but not reported"]


def test_recorder_lines_keep_only_what_is_still_held():
    live, released = read_events("device 8 0x1\npageable 4 0x2\npageable_free 0 0x2\ndevice 16 0x1000\ndevice_free 0 0x1\n")
    assert live == {"device": [16], "pinned": [], "pageable": [], "other": []}
    assert released == [("pageable", 4), ("device", 8)]


def test_every_wrapper_allocation_is_found():
    """With every feature on, each cudaMalloc of the template is one reported site."""
    template = (REPO / "bindings/grid_rbd/wrapper_template.cu").read_text()
    _, scope, macros, *_ = generated("go2")
    every = {**macros, **{m: "1" for m in re.findall(r"#ifdef (GRID_\w+)", template)}}
    wide = scope.child(NUM_CONTACT_FRAMES=2)
    items = _memory.wrapper_allocations(template, wide, every, CAPACITY)
    assert sum(len(i["allocated_by"]) for i in items) == len(re.findall(r"cudaMalloc\(&", template))
    # buffers that outlive their call; filed under "call", the report leaves them out of the total
    _, scope, macros, *_ = generated("iiwa14")
    fixed = _memory.wrapper_allocations(template, scope, {**macros, "GRID_HAS_FK_BATCHED": "1"}, CAPACITY)
    assert {i["name"] for i in fixed if i["lifetime"] == "process"} == {"d_q_fk", "d_pose7"}
    broken = template.replace("cudaFree(d_fc);", "", 5)
    with pytest.raises(ValueError, match="d_fc"):
        _memory.wrapper_allocations(broken, wide, every, CAPACITY)


def test_architecture_does_not_change_a_size():
    here, there = (_memory._report(_memory._generated("g1", str(robot_urdf("g1")), dict(options("g1", "default", "float32"), cuda_arch=a)), 7)
                   for a in (86, 120))
    assert here["contexts"] == there["contexts"] and here["lazy"] == there["lazy"]


def test_build_plan_never_generates_and_nothing_is_public(monkeypatch):
    from grid_rbd import _compile
    monkeypatch.setattr(_compile, "generate_grid_cuh", lambda *a, **k: pytest.fail("build_plan generated a header"))
    assert grid_rbd.build_plan("arm", str(robot_urdf("iiwa14")), cuda_arch=120)["input_key"]
    assert "estimate_memory" not in grid_rbd.__all__ and not hasattr(grid_rbd, "estimate_memory")


def test_estimate_needs_no_compiler_and_no_cuda(tmp_path):
    """No nvcc or nvidia-smi on PATH, no store written, and no CUDA or framework library mapped."""
    code = """
import json, sys
from grid_assets import robot_urdf
from grid_rbd._memory import estimate_memory
found = estimate_memory("arm", str(robot_urdf("iiwa14")), max_batch_size=64, cache_dir=sys.argv[1])
maps = open("/proc/self/maps").read()
assert not [n for n in ("libcuda", "robot.so", "libtorch", "libjax") if n in maps], maps
assert "torch" not in sys.modules and "jax" not in sys.modules
print(json.dumps(found["totals"]))
"""
    env = {k: v for k, v in os.environ.items() if k not in ("PATH", "CUDACXX", "GRID_WORKSPACE_TIMESTEP_SLOTS")}
    cache = tmp_path / "cache"
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(cache)], check=True, text=True, capture_output=True,
                         env={**env, "PATH": "/usr/bin/false", "CUDA_VISIBLE_DEVICES": ""}, cwd=REPO).stdout
    assert json.loads(out)["device"]["bytes"] == report("iiwa14", capacity=64)["totals"]["device"]["bytes"]
    assert not cache.exists()


@pytest.mark.parametrize("bad", [dict(backend="cupy"), dict(max_batch_size=0), dict(workspace_slots=0), dict(extra_contexts=(-1,))])
def test_invalid_requests_are_refused(bad):
    with pytest.raises(ValueError):
        _memory.estimate_memory("arm", str(robot_urdf("iiwa14")), cuda_arch=120, **bad)


def test_only_a_caller_inside_the_cuda_runtime_is_set_aside():
    symbols = "0000000000000100 t _ZN4grid4initEv\n0000000000000200 t libcudart_static_ab\n0000000000000300 T other\n"
    text = "pageable 56 1 {}\ndevice 56 2 0"
    kinds = [name_runtime_arrays(text.format(caller), symbols).split()[0] for caller in (0x50, 0x1ff, 0x200, 0x201, 0x300, 0x301)]
    assert kinds == ["pageable", "pageable", "pageable", "runtime", "runtime", "pageable"]
    assert read_events(name_runtime_arrays(text.format(0x210), symbols))[0]["pageable"] == []
    assert read_events(name_runtime_arrays(text.format(0x210), ""))[0]["pageable"] == [56]      # no symbols: nothing is excused
    opened, closed = (name_runtime_arrays(t, "") for t in ("device 8 1 0\n", "device_free 0 1 0\n"))
    assert read_events(opened + closed) == ({"device": [], "pinned": [], "pageable": [], "other": []}, [("device", 8)])
