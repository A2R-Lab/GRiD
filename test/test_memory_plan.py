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


POLICIES = {"largest_grant": "a framework that grants every slab within the budget",
            "joint_fit": "a framework that grants a slab only when what is allocated after it also fits"}


def real_install(robot, capacity, budget, reserve):
    """Run the real ``RobotHandle.install_device_pool`` with a framework that has ``budget`` counted bytes.

    The framework refuses a slab that does not leave ``reserve`` bytes free. With 0 it decides on the slab alone,
    as the real allocators do. With the bytes of the tables it keeps room for them, which no real allocator knows to do."""
    runner = Runner(robot, capacity)

    def allocate(size):
        if reserve + size > budget:
            raise MemoryError(size)
        return object(), 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        size = RobotHandle.install_device_pool(SimpleNamespace(_runner=runner, max_batch=capacity), allocate)
    return runner, size, caught


def installed_slots(runner, capacity):
    return None if runner.installed is None else min(runner.installed, capacity)      # the generated code clamps


def check_both_installs(found, robot, capacity, budget):
    """One report against the real installer under both frameworks of ``POLICIES``. Returns the two slot counts."""
    context, verdict = found["contexts"][0], found["fit"]["device"]
    slab = verdict["slab"]
    assert [r["request"] for r in slab["requests"]] == context["slab_requests"]
    after = slab["tables_bytes"] + slab["other_contexts_bytes"]
    assert slab["tables_bytes"] == counted(robot, capacity, 1)[0]
    for row in slab["requests"]:
        assert row["slots"] == min(row["request"], capacity) and row["slab_bytes"] == counted(robot, capacity, row["slots"])[1]
        left = budget - row["slab_bytes"]
        if left < 0:
            assert row == {"request": row["request"], "slots": row["slots"], "slab_bytes": row["slab_bytes"],
                           "within_budget": False, "short_bytes": -left}
            continue
        assert (row["within_budget"], row["left_bytes"]) == (True, left)
        assert row["tables_short_bytes"] == max(0, slab["tables_bytes"] - left) and row["short_bytes"] == max(0, after - left)
    seen = {}
    for which, reserve in (("largest_grant", 0), ("joint_fit", after)):
        runner, size, caught = real_install(robot, capacity, budget, reserve)
        row = slab[which]
        assert context["slab_requests"][:len(runner.asked)] == runner.asked
        seen[which] = installed_slots(runner, capacity)
        if runner.installed is None:
            assert size == 0 and len(caught) == 1 and "cudaMalloc" in str(caught[0].message)
            assert runner.asked == context["slab_requests"] and runner.asked[-1] == 1
            assert row is None and "fallback" in verdict, (POLICIES[which], verdict)
            continue
        assert not caught and row is not None, (POLICIES[which], verdict)
        assert (row["request"], row["slots"], row["slab_bytes"]) == (runner.installed, seen[which], size), (POLICIES[which], row)
        assert row["short_bytes"] == 0 or which == "largest_grant"
    assert ("framework_slab" in verdict) == (seen["largest_grant"] is None)
    return seen["largest_grant"], seen["joint_fit"]


def test_the_review_budget_reports_the_joint_fit_and_the_larger_grant_apart(monkeypatch):
    """The review's case: Go2, float32, capacity 8, PyTorch, a setting of four slots and 7,051,195 free bytes.

    The real installer is granted four slots on its first request and 29,371 bytes remain for 29,372 bytes of tables."""
    monkeypatch.setenv(SETTING, "4")
    tables, four = counted("go2", 8, 4)
    assert (tables, four, tables + four - 1) == (29372, 7021824, 7051195)
    found = report("go2", backend="torch", capacity=8, device_free_bytes=7051195)
    verdict = found["fit"]["device"]
    assert check_both_installs(found, "go2", 8, 7051195) == (4, 2)
    assert {k: v for k, v in verdict.items() if k not in ("slab", "reason")} == {
        "status": "depends_on_allocator", "budget_bytes": 7051195, "short_bytes": 1}
    assert verdict["slab"]["largest_grant"] == {"request": 4, "slots": 4, "slab_bytes": 7021824, "within_budget": True,
                                                "left_bytes": 29371, "tables_short_bytes": 1, "short_bytes": 1}
    two = counted("go2", 8, 2)[1]
    assert verdict["slab"]["joint_fit"] == {"request": 2, "slots": 2, "slab_bytes": two, "within_budget": True,
                                            "left_bytes": 7051195 - two, "tables_short_bytes": 0, "short_bytes": 0}
    # No retry is promised: the count is the framework's choice, and the report names no slot count as the outcome.
    assert "largest_slots" not in verdict and "only when the framework refuses" in verdict["slab"]["after_a_grant"]
    runner, size, _ = real_install("go2", 8, 7051195, reserve=0)
    assert (runner.asked, runner.installed, size, 7051195 - size) == ([4], 4, 7021824, 29371)
    # One byte more and both frameworks install four slots with nothing left over.
    roomy = report("go2", backend="torch", capacity=8, device_free_bytes=7051196)
    assert check_both_installs(roomy, "go2", 8, 7051196) == (4, 4)
    assert {k: v for k, v in roomy["fit"]["device"].items() if k not in ("slab", "reason")} == {
        "status": "counted_bytes_fit", "budget_bytes": 7051196, "left_bytes": 0}
    # One byte less than the review's budget: the same two outcomes, two bytes short.
    tight = report("go2", backend="torch", capacity=8, device_free_bytes=7051194)
    assert check_both_installs(tight, "go2", 8, 7051194) == (4, 2)
    assert (tight["fit"]["device"]["status"], tight["fit"]["device"]["short_bytes"]) == ("depends_on_allocator", 2)


BOUNDARIES = [
    # slots, with the tables, change: granted without a reservation, granted with one, status, short bytes, largest_slots
    (4, True, 1, 4, 4, "counted_bytes_fit", None, None), (4, True, 0, 4, 4, "counted_bytes_fit", None, None),
    (4, True, -1, 4, 2, "depends_on_allocator", 1, None),
    (4, False, 1, 4, 2, "depends_on_allocator", 29371, None), (4, False, 0, 4, 2, "depends_on_allocator", 29372, None),
    (4, False, -1, 2, 2, "needs_fewer_slots", 29373, 2),
    (2, True, 1, 2, 2, "needs_fewer_slots", None, 2), (2, True, 0, 2, 2, "needs_fewer_slots", None, 2),
    (2, True, -1, 2, 1, "depends_on_allocator", 1, None),
    (2, False, 1, 2, 1, "depends_on_allocator", 29371, None), (2, False, 0, 2, 1, "depends_on_allocator", 29372, None),
    (2, False, -1, 1, 1, "needs_fewer_slots", None, 1),
    (1, True, 1, 1, 1, "needs_fewer_slots", None, 1), (1, True, 0, 1, 1, "needs_fewer_slots", None, 1),
    (1, True, -1, 1, None, "does_not_fit", 1, None),
    (1, False, 1, 1, None, "does_not_fit", 29371, None), (1, False, 0, 1, None, "does_not_fit", 29372, None),
    (1, False, -1, None, None, "does_not_fit", None, None),
]


@pytest.mark.parametrize("slots, with_tables, change, granted, joint, status, short, largest", BOUNDARIES, ids=[
    f"{'total' if b[1] else 'slab'}{b[0]}{'_less1' if b[2] < 0 else '_plus1' if b[2] else ''}" for b in BOUNDARIES])
def test_one_byte_either_side_of_each_slab_boundary(monkeypatch, slots, with_tables, change, granted, joint, status, short, largest):
    """Go2, float32, capacity 8, PyTorch, setting 4. The budget is the slab of ``slots`` slots, alone or with the
    tables, plus ``change`` bytes. Both frameworks run the real installer."""
    monkeypatch.setenv(SETTING, "4")
    tables, slab = counted("go2", 8, slots)
    budget = slab + tables * with_tables + change
    found = report("go2", backend="torch", capacity=8, device_free_bytes=budget)
    verdict = found["fit"]["device"]
    assert check_both_installs(found, "go2", 8, budget) == (granted, joint), verdict
    assert (verdict["status"], verdict.get("largest_slots")) == (status, largest), verdict
    if short is not None:
        assert verdict["short_bytes"] == short
    # The totals describe the request and do not move with the budget.
    workspace = found["contexts"][0]["device"]["arena"][-1]
    assert (workspace["slots"], workspace["kind"], workspace["slots_source"]) == (4, "bound", SETTING)
    assert found["totals"]["device"] == {"bytes": sum(counted("go2", 8, 4)), "kind": "bound", "minimum_bytes": sum(counted("go2", 8, 1))}
    if joint is not None:
        assert "fallback" not in verdict
        return
    # No slab fits with its tables. A handle then works only when the framework refuses every request and the
    # generated code allocates per buffer, where the setting is a fixed count: four slots after one was refused.
    native = report("go2", capacity=8, device_free_bytes=budget)
    fallback = verdict["fallback"]
    assert (fallback["slots"], fallback["slots_source"], fallback["kind"]) == (4, SETTING, "exact")
    assert fallback["bytes"] == native["totals"]["device"]["bytes"] and "per buffer" in fallback["allocator"]
    assert fallback["fit"] == native["fit"]["device"] and fallback["fit"]["status"] == "does_not_fit"
    if granted is None:
        assert verdict["framework_slab"] == {"status": "refused_at_one_slot", "short_bytes": 1}
        assert verdict["short_bytes"] == fallback["fit"]["short_bytes"]
    else:
        assert verdict["short_bytes"] == min(verdict["slab"]["largest_grant"]["short_bytes"], fallback["fit"]["short_bytes"])


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("setting", [None, "1", "2", "3", "5", "6", "7", "8", "16", " 4 ", "+4", "4.0", "0", "many"],
                         ids=["unset", "1", "2", "3", "5", "6", "7", "8", "16", "4_in_spaces", "plus4", "4_point_0", "0", "text"])
def test_every_slab_budget_boundary_matches_the_real_install(monkeypatch, setting, backend):
    """Each slot count of the capacity, alone and with its tables, one byte under and over, for well-formed, odd,
    capped and other settings. The framework without a reservation must install ``largest_grant`` and the one that
    reserves the tables ``joint_fit``."""
    capacity = 7
    monkeypatch.delenv(SETTING, raising=False)
    if setting is not None:
        monkeypatch.setenv(SETTING, setting)
    tables = counted("iiwa14", capacity, 1)[0]
    granted, joint, statuses = set(), set(), set()
    for slots in range(1, capacity + 1):
        for with_tables in (False, True):
            for change in (-1, 0, 1):
                budget = counted("iiwa14", capacity, slots)[1] + tables * with_tables + change
                found = report("iiwa14", backend=backend, capacity=capacity, device_free_bytes=budget)
                verdict = found["fit"]["device"]
                first, second = check_both_installs(found, "iiwa14", capacity, budget)
                granted.add(first), joint.add(second), statuses.add(verdict["status"])
                nominal = found["contexts"][0]["device"]["arena"][-1]["slots"]
                if first == second and first is not None:
                    assert verdict["status"] == ("counted_bytes_fit" if first == nominal else "needs_fewer_slots")
                    assert verdict.get("largest_slots") == (None if first == nominal else first)
                    continue
                assert "largest_slots" not in verdict or first is None
                native = report("iiwa14", capacity=capacity, device_free_bytes=budget)
                if second is None:     # the per-buffer rule under the same setting decides what a full refusal leads to
                    assert verdict["fallback"]["fit"] == native["fit"]["device"]
                    assert verdict["fallback"]["bytes"] == native["totals"]["device"]["bytes"]
                    assert verdict["fallback"]["minimum_bytes"] == native["totals"]["device"]["minimum_bytes"]
                if first is None:
                    assert {k: verdict.get(k) for k in ("status", "short_bytes", "largest_slots")} == {
                        k: native["fit"]["device"].get(k) for k in ("status", "short_bytes", "largest_slots")}
                    continue
                works = second is not None or native["fit"]["device"]["status"] != "does_not_fit"
                assert verdict["status"] == ("depends_on_allocator" if works else "does_not_fit")
                assert verdict["short_bytes"] == verdict["slab"]["largest_grant"]["short_bytes"] or not works
    start = found["contexts"][0]["slab_requests"][0]
    reachable = {min(start >> k, capacity) for k in range(6) if start >> k}
    assert granted == reachable | {None} and joint == reachable | {None}
    assert "depends_on_allocator" in statuses and "counted_bytes_fit" in statuses


def test_extra_contexts_count_in_the_joint_fit_and_not_in_the_grant(monkeypatch):
    """Go2, capacity 8, PyTorch, setting 4 and three more contexts: no cap, a cap of 2 and a cap above the capacity.

    The framework is asked at registration, before any of them exists, so they cannot change what it grants."""
    monkeypatch.setenv(SETTING, "4")
    tables = counted("go2", 8, 1)[0]
    later = sum(report("go2", capacity=8, workspace_slots=n)["totals"]["device"]["bytes"] for n in (4, 2, 8))
    alone = report("go2", backend="torch", capacity=8, device_free_bytes=sum(counted("go2", 8, 4)))
    assert alone["fit"]["device"]["status"] == "counted_bytes_fit"
    for slots, lower in ((4, 2), (2, 1), (1, None)):
        for change in (-1, 0, 1):
            budget = sum(counted("go2", 8, slots)) + later + change
            found = report("go2", backend="torch", capacity=8, extra_contexts=(0, 2, 16), device_free_bytes=budget)
            verdict = found["fit"]["device"]
            slab = verdict["slab"]
            assert (slab["tables_bytes"], slab["other_contexts_bytes"]) == (tables, later)
            first, second = check_both_installs(found, "go2", 8, budget)
            # the slab alone is far within this budget, so the framework without a reservation grants the first request
            assert (first, second) == (4, slots if change >= 0 else lower), (slots, change, verdict)
            assert "largest_slots" not in verdict
            grant = slab["largest_grant"]
            assert grant["tables_short_bytes"] == 0 and grant["short_bytes"] == max(0, sum(counted("go2", 8, 4)) + later - budget)
            if second == 4:
                assert (verdict["status"], verdict["left_bytes"]) == ("counted_bytes_fit", change)
            elif second is not None:
                assert (verdict["status"], verdict["short_bytes"]) == ("depends_on_allocator", grant["short_bytes"])
            else:   # with every request refused the default context takes four slots per buffer, which is more again
                assert verdict["status"] == "does_not_fit" and verdict["fallback"]["slots"] == 4
                assert verdict["short_bytes"] == min(grant["short_bytes"], verdict["fallback"]["fit"]["short_bytes"])
    # Without a setting the context without a cap is fitted to the free memory: it counts at one slot in the joint fit.
    monkeypatch.delenv(SETTING)
    one, eight = (report("go2", capacity=8, workspace_slots=n)["totals"]["device"]["bytes"] for n in (1, 8))
    budget = sum(counted("go2", 8, 8)) + one
    for change in (-1, 0):
        found = report("go2", backend="torch", capacity=8, extra_contexts=(0,), device_free_bytes=budget + change)
        verdict = found["fit"]["device"]
        assert verdict["slab"]["other_contexts_bytes"] == one < eight
        assert check_both_installs(found, "go2", 8, budget + change) == (8, 8 if change == 0 else 4)
        # eight slots for the slab fit, eight more for the other context do not: that context is lowered, not refused
        assert verdict["status"] == ("needs_fewer_slots" if change == 0 else "depends_on_allocator") and "largest_slots" not in verdict


def test_a_sign_before_the_setting_reaches_one_reader_only(monkeypatch):
    """``+4``: ``install_device_pool`` wants digits and finds no setting, the generated ``atoi`` reads four.

    So the slab starts at the capacity while a context without a cap, and the default context after a fully
    refused slab, are allocated per buffer at four slots."""
    tables, one = counted("go2", 8, 1)
    seen = {}
    for text in ("4", "+4"):
        monkeypatch.setenv(SETTING, text)
        found = report("go2", backend="torch", capacity=8, extra_contexts=(0,), device_free_bytes=one - 1)
        default, extra = (c["device"]["arena"][-1] for c in found["contexts"])
        verdict = found["fit"]["device"]
        runner, _, _ = real_install("go2", 8, one - 1, reserve=0)
        assert runner.asked == found["contexts"][0]["slab_requests"] and runner.installed is None
        assert verdict["framework_slab"] == {"status": "refused_at_one_slot", "short_bytes": 1}
        seen[text] = (found["contexts"][0]["slab_requests"], default["slots"], default["slots_source"],
                      (extra["slots"], extra["kind"], extra["slots_source"]),
                      (verdict["fallback"]["slots"], verdict["fallback"]["kind"], verdict["fallback"]["slots_source"]))
    assert seen["4"] == ([4, 2, 1], 4, SETTING, (4, "exact", SETTING), (4, "exact", SETTING))
    assert seen["+4"] == ([8, 4, 2, 1], 8, "one slot per state, lowered if memory is short", (4, "exact", SETTING), (4, "exact", SETTING))
    # With room for the whole capacity the two spellings install different slabs under either framework.
    budget = sum(counted("go2", 8, 8))
    for text, slots in (("4", 4), ("+4", 8)):
        monkeypatch.setenv(SETTING, text)
        assert check_both_installs(report("go2", backend="torch", capacity=8, device_free_bytes=budget), "go2", 8, budget) == (slots, slots)


@pytest.mark.parametrize("setting, slots, kind, source", [("4", 4, "exact", SETTING), ("0", 8, "bound", "auto-fit"), (None, 8, "bound", "auto-fit")],
                         ids=["setting4", "setting0", "unset"])
def test_an_override_of_zero_is_no_override(monkeypatch, setting, slots, kind, source):
    """``handle.context(workspace_slots=0)`` and a setting of ``0`` both mean not given, for both readers."""
    monkeypatch.delenv(SETTING, raising=False)
    if setting is not None:
        monkeypatch.setenv(SETTING, setting)
    assert _memory._slot_settings(setting or "") == ((4, 4) if setting == "4" else (0, 0))
    tables, one = counted("go2", 8, 1)
    per_buffer_one = report("go2", capacity=8, workspace_slots=1)["totals"]["device"]["bytes"]
    for backend in ("numpy", "torch"):
        found = report("go2", backend=backend, capacity=8, extra_contexts=(0,))
        workspace = found["contexts"][1]["device"]["arena"][-1]
        assert (workspace["slots"], workspace["kind"], workspace["slots_source"]) == (slots, kind, source)
        assert found["fit"]["device"] == {"status": "unknown", "reason": "no budget was given"}
    # One byte either side of the least that the slab at one slot, its tables and the second context need.
    least = one + tables + (per_buffer_one if kind == "bound" else report("go2", capacity=8, workspace_slots=slots)["totals"]["device"]["bytes"])
    for change, joint in ((-1, None), (0, 1), (1, 1)):
        found = report("go2", backend="torch", capacity=8, extra_contexts=(0,), device_free_bytes=least + change)
        granted, second = check_both_installs(found, "go2", 8, least + change)
        assert second == joint and granted >= 1 and found["fit"]["device"]["slab"]["other_contexts_bytes"] == least - one - tables


def test_a_refused_slab_falls_back_to_the_per_buffer_rule_of_the_setting(monkeypatch):
    """One byte under the one-slot slab every framework refuses. What follows depends on the setting alone."""
    tables, one = counted("go2", 8, 1)
    for setting, slots, kind in (("4", 4, "exact"), (None, 8, "bound")):
        monkeypatch.delenv(SETTING, raising=False)
        if setting:
            monkeypatch.setenv(SETTING, setting)
        for backend in ("torch", "jax"):
            found = report("go2", backend=backend, capacity=8, device_free_bytes=one - 1)
            verdict = found["fit"]["device"]
            assert check_both_installs(found, "go2", 8, one - 1) == (None, None)
            assert verdict["slab"]["largest_grant"] is None and verdict["slab"]["joint_fit"] is None
            assert all(not r["within_budget"] for r in verdict["slab"]["requests"])
            assert verdict["framework_slab"] == {"status": "refused_at_one_slot", "short_bytes": 1}
            native = report("go2", capacity=8, device_free_bytes=one - 1)
            assert (verdict["fallback"]["slots"], verdict["fallback"]["kind"]) == (slots, kind)
            assert verdict["fallback"]["fit"] == native["fit"]["device"]
            assert {k: v for k, v in verdict.items() if k not in ("framework_slab", "fallback", "slab")} == native["fit"]["device"]
    # Per buffer nothing is padded, so without a setting one slot can fit where the padded one-slot slab did not.
    padding = one - (report("go2", capacity=8, workspace_slots=1)["totals"]["device"]["bytes"] - tables)
    assert 0 < padding < tables and native["fit"]["device"]["status"] == "does_not_fit"
    roomy = report("go2", backend="torch", capacity=8, device_free_bytes=one + tables - 1)
    assert check_both_installs(roomy, "go2", 8, one + tables - 1) == (1, None)
    assert roomy["fit"]["device"]["status"] == "depends_on_allocator" and roomy["fit"]["device"]["short_bytes"] == 1
    assert roomy["fit"]["device"]["fallback"]["fit"]["status"] == "needs_fewer_slots"
    assert roomy["fit"]["device"]["fallback"]["fit"]["largest_slots"] == 1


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
    # A framework: the padded slab at the full capacity is within this budget by itself and leaves the tables short.
    slab = verdict(need - 1, backend="jax")
    assert slab["status"] == "depends_on_allocator" and "largest_slots" not in slab
    assert slab["slab"]["largest_grant"]["slots"] == 16384 and slab["slab"]["joint_fit"]["slots"] == 8192
    assert 0 < slab["short_bytes"] == slab["slab"]["largest_grant"]["tables_short_bytes"] < slab["slab"]["tables_bytes"]


def test_a_fit_covers_pools_and_tables_and_names_the_kernel_stacks_as_not_counted(tmp_path):
    """The stacks of the kernels are reserved by the driver at the first launch and can be the largest item of all.

    The report cannot count them (the frame size comes from the compiled kernel), so its wording is pinned here."""
    fits = ("this covers the pools and the tables only. Memory listed under not_counted is not in the comparison: "
            "the stacks of the kernels are reserved at the first launch and can reach many GB on a large robot")
    stacks = {"name": "kernel_thread_stacks", "memory": "device", "bytes": None,
              "reason": "The driver reserves the stack of a kernel for every thread the device can run, at the first "
                        "launch of that kernel and whatever the block size. This can reach many GB on a large robot."}
    for backend in ("numpy", "torch", "jax"):
        found = report("iiwa14", backend=backend, device_free_bytes=GIB, host_free_bytes=GIB)
        assert [i for i in found["not_counted"] if "stack" in i["name"] or "stack" in i["reason"]] == [stacks]
        verdict = found["fit"]["device"]
        assert (verdict["status"], verdict["reason"]) == ("counted_bytes_fit", fits)
        assert found["fit"]["host"]["reason"] == "memory listed under not_counted is not in the comparison"
    for words in ("covers the pools and the tables only", "at the first launch", "h1_2", "2.33 GB in float32", "32.00 GB in float64"):
        assert words in _memory.__doc__, words
    printed = subprocess.run([sys.executable, "-W", "ignore", "-m", "grid_rbd._memory", "--free-bytes", str(GIB)],
                             check=True, text=True, capture_output=True, cwd=tmp_path).stdout
    assert "  " + fits in printed and f"  kernel_thread_stacks (device): {stacks['reason']}" in printed
    # The totals say what they leave out where they are printed, with or without a budget.
    left_out = [line for line in printed.splitlines() if line.startswith("  left out of the ")]
    assert [("device" in line, "kernel_thread_stacks" in line) for line in left_out] == [(True, True), (False, False)], printed
    assert "crba of fixed-base h1_2 at the shared tier reserved 2.33 GB in float32 and 32.00 GB in float64" in printed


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


def test_wrapper_only_evaluates_constants_needed_by_allocations():
    template = """void call() {
    const size_t smem = launch_only<T>();
    const int n = 3;
    const size_t bytes = n * sizeof(T);
    const int active = 1;
    if (active) {
        cudaMalloc(&buf, bytes);
        cudaFree(buf);
    }
}"""
    scope = memory_plan.Scope(4)
    assert _memory.wrapper_allocations(template, scope, {}, 1)[0]["bytes"] == 12
    # Unknown expressions must still fail when an allocation depends on them.
    for changed in ("bytes = smem", "active = smem"):
        name = changed.split()[0]
        broken = re.sub(name + r" = [^;]+", changed, template)
        with pytest.raises(KeyError, match="launch_only"):
            _memory.wrapper_allocations(broken, scope, {}, 1)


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


def test_the_standalone_printer_shows_both_slab_outcomes(tmp_path):
    """``python -m grid_rbd._memory`` from another folder, on the Go2 model shipped with the package."""
    env = {k: v for k, v in os.environ.items() if k != SETTING}

    def run(*args):
        return subprocess.run([sys.executable, "-W", "ignore", "-m", "grid_rbd._memory", *args], check=True, text=True,
                              capture_output=True, cwd=tmp_path, env=env).stdout
    request = ["go2", "--backend", "torch", "--max-batch-size", "8", "--slots", "4", "--free-bytes", "7051195"]
    text = run(*request)
    for line in ("not public API", "fit on the device with 7,051,195 free bytes: depends_on_allocator, short by 1 byte",
                 "4 slots         7,021,824 bytes  within the budget, leaves 29,371: the tables are short by 1 byte",
                 "largest joint fit: 2 slots", "largest grant: 4 slots, which leaves what follows 1 byte short",
                 "asks for a smaller slab only when the framework refuses one"):
        assert line in text, (line, text)
    assert "largest slot count" not in text
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same = _memory.estimate_memory("go2", grid_rbd.example_urdf("go2"), backend="torch", workspace_slots=4, extra_contexts=(0, 2),
                                       device_free_bytes=7051195, floating_base=True, dtype="float64", max_batch_size=8)
    printed = json.loads(run(*request, "--dtype", "float64", "--context", "0", "--context", "2", "--json"))
    assert printed == json.loads(json.dumps(same)) and printed["fit"]["device"]["slab"]["other_contexts_bytes"] > 0
    assert "fit on the device: unknown, no budget was given" in run()     # iiwa14, NumPy, nothing else given
    wrong = subprocess.run([sys.executable, "-m", "grid_rbd._memory", "no-such.urdf"], text=True, capture_output=True, cwd=tmp_path, env=env)
    assert wrong.returncode == 2 and "no-such.urdf is not a file" in wrong.stderr and "Traceback" not in wrong.stderr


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
