"""The memory report against what compiled handles really allocate.

A recorder outside GRiD lists every driver allocation of a process that uses one handle
(``test/python_wrappers/memory_trace.py``). Each listed size must match one reported buffer, in order. The
report must also say when it is wrong, so an omitted output and a wrong size are tried last."""
import copy
import json
from types import SimpleNamespace

import pytest

from grid_assets import robot_urdf
from grid_rbd import _memory
from grid_rbd._handle import RobotHandle
from test.python_wrappers.memory_trace import (CAPACITY, SETTING, build_probe, build_recorder, differences, expected_allocations,
                               handle_differences, options, read_events, run_handle, run_probe, run_probe_limited, run_slots)

pytestmark = pytest.mark.python_wrappers
CELLS = [("iiwa14", "default", "float32", "numpy"), ("go2", "restricted", "float64", "numpy"),
         ("iiwa14", "default", "float32", "torch"), ("iiwa14", "default", "float32", "jax"),
         ("iiwa14", "default", "float64", "torch"), ("iiwa14", "default", "float64", "jax")]


def generated(robot, selection, dtype):
    return _memory._generated(robot, str(robot_urdf(robot)), options(robot, selection, dtype, cuda_arch=120))


@pytest.fixture(scope="module")
def recorder(tmp_path_factory):
    return build_recorder(tmp_path_factory.mktemp("recorder"))


@pytest.mark.parametrize("robot, selection, dtype, backend", CELLS)
def test_report_matches_a_compiled_handle(recorder, tmp_path, robot, selection, dtype, backend):
    model = generated(robot, selection, dtype)
    record = run_handle(recorder, robot, selection, dtype, backend, tmp_path / "record.json")
    found = handle_differences(model, record)
    assert not any(found.values()), json.dumps(found, indent=1)
    if backend != "numpy":
        return
    # Controls against the same observation: a report without one output, and one wrong size.
    generator, *rest = model
    arena = generator.arena_plan
    real = read_events(record["default"])[0]
    for change in ("missing", "wrong"):
        broken = copy.copy(arena)
        broken.members = dict(arena.members)
        record_c = broken.members.pop("d_c")
        if change == "wrong":
            wider = type(record_c)("d_c", record_c.size + "*2", *(getattr(record_c, f) for f in ("storage", "guards", "indent")))
            broken.members = {name: wider if name == "d_c" else value for name, value in arena.members.items()}
        generator.arena_plan = broken
        try:
            context = _memory._report((generator, *rest), 7)["contexts"][0]
        finally:
            generator.arena_plan = arena
        problems = differences(expected_allocations(context), real)
        assert problems and ("d_c" if change == "wrong" else "not reported") in problems[0], problems


@pytest.mark.parametrize("states", [1, 7, 4096, 16384])
def test_compiled_sizes_match_at_capacities_nobody_allocates(tmp_path_factory, states):
    program = _probe(tmp_path_factory)
    model = generated("g1", "default", "float64")
    for slots in (1, 3, 8, states):
        context, = _memory._report(model, states, workspace_slots=slots)["contexts"]
        live, fitted, slab = run_probe(program, states, slots)
        assert differences(expected_allocations(context), live) == []
        assert fitted == min(slots, states) and slab in (None, context["device"]["arena_slab_bytes"])


def workspace(context):
    return next(i for i in context["device"]["arena"] if i["name"] == "d_workspace")


def with_setting(monkeypatch, setting):
    monkeypatch.delenv(SETTING, raising=False)
    if setting is not None:
        monkeypatch.setenv(SETTING, setting)


def named(setting):
    """A test id without the spaces and signs that a slot setting may carry."""
    return "unset" if setting is None else "".join(c if c.isalnum() else {"+": "plus", "-": "minus", " ": "space"}[c] for c in setting)


@pytest.mark.parametrize("setting", [None, "4", "9", "+3", "3 slots", " 2", "0", "-2", "many"], ids=named)
def test_compiled_initialization_reads_the_cap_then_the_setting_then_fits(tmp_path_factory, monkeypatch, setting):
    """The generated constructor itself: the slot count and every size, for each cap under each setting."""
    program = _probe(tmp_path_factory)
    model = generated("g1", "default", "float64")
    with_setting(monkeypatch, setting)
    for cap in (0, 2, 9):
        context = _memory._report(model, CAPACITY, extra_contexts=(cap,))["contexts"][1]
        per_slot = workspace(context)["bytes_per_slot"]
        for free in (per_slot, 7 * per_slot // 2, 100 * per_slot):
            live, fitted, _ = run_probe(program, CAPACITY, cap, free, setting)
            if workspace(context)["kind"] == "exact":
                assert fitted == workspace(context)["slots"]
                assert differences(expected_allocations(context), live) == []
                continue
            # The auto-fit: the probe answers the memory query with ``free`` when the workspace is the only buffer left.
            assert cap == 0 and workspace(context)["slots_source"] == "auto-fit"
            before = context["device"]["bytes"] - workspace(context)["bytes"]
            verdict = _memory._report(model, CAPACITY, device_free_bytes=before + free)["fit"]["device"]
            assert fitted == verdict.get("largest_slots", CAPACITY) == {per_slot: 1, 7 * per_slot // 2: 3}.get(free, CAPACITY)
            assert differences(expected_allocations(_memory._report(model, CAPACITY, workspace_slots=fitted)["contexts"][0]), live) == []


SLOTS = [(None, None), ("4", None), ("9", None), ("+4", None),
         ("4", (2, 0)), ("4", (2, -1)), ("4", (1, -1)), (None, (3, 0)), (None, (1, -1)), ("+4", (7, 0))]


@pytest.mark.parametrize("setting, slab", SLOTS, ids=[f"{named(setting)}-{'numpy' if slab is None else 'slab%d' % slab[0] + 'less1' * -slab[1]}" for setting, slab in SLOTS])
def test_slot_counts_a_real_handle_chooses_match_the_report(tmp_path, monkeypatch, setting, slab):
    """Under a slot setting: the default context, a context without a cap and two with one, on the GPU.

    ``slab=(slots, change)`` hands the default context to the real ``install_device_pool`` with an allocator
    that grants the slab of ``slots`` slots plus ``change`` bytes and no more."""
    robot, selection, dtype, _ = CELLS[0]
    model = generated(robot, selection, dtype)

    def fixed(slots):
        return _memory._report(model, CAPACITY, workspace_slots=slots)["contexts"][0]["device"]
    limit = None if slab is None else fixed(slab[0])["arena_slab_bytes"] + slab[1]
    seen = run_slots(robot, selection, dtype, tmp_path / "slots.json", setting, limit)
    with_setting(monkeypatch, setting)
    backend = "numpy" if slab is None else "torch"
    found = _memory._report(model, CAPACITY, backend=backend, extra_contexts=(0, 2, 8))
    default, *extra = found["contexts"]
    for cap, context in zip((0, 2, 8), extra):
        assert seen["extra"][str(cap)] == {"workspace_slots": workspace(context)["slots"], "slab_installed": 0,
                                           "arena_bytes": context["device"]["arena_slab_bytes"]}, (cap, seen)
    if slab is None:
        assert seen["default"] == {"workspace_slots": workspace(default)["slots"], "slab_installed": 0, "slab_used": 0,
                                   "arena_bytes": default["device"]["arena_slab_bytes"]}, seen
        return
    # This allocator stops at ``limit``. Of a budget that also holds the tables it therefore installs the joint fit.
    tables = sum(i["bytes"] for i in default["device"]["tables"])
    verdict = _memory._report(model, CAPACITY, backend=backend, device_free_bytes=tables + limit)["fit"]["device"]
    row = verdict["slab"]["joint_fit"]
    refused = row is None
    slots = verdict["fallback"]["slots"] if refused else row["slots"]
    assert seen["default"]["slab_installed"] == (not refused) and seen["default"]["workspace_slots"] == slots, (verdict, seen)
    requests = [fixed(count)["arena_slab_bytes"] for count in default["slab_requests"]]
    size = fixed(slots)["arena_slab_bytes"]
    if refused:
        assert seen["install"]["asked_bytes"] == requests and seen["install"]["slab_bytes"] == 0 and len(seen["install"]["warnings"]) == 1
        assert seen["default"] == {"workspace_slots": slots, "slab_installed": 0, "slab_used": 0, "arena_bytes": size}, seen
        return
    assert seen["install"] == {"asked_bytes": requests[:requests.index(size) + 1], "slab_bytes": size, "warnings": []}, seen
    assert seen["default"] == {"workspace_slots": slots, "slab_installed": 1, "slab_used": size, "arena_bytes": size}, seen


class CompiledSizes:
    """The native calls of ``install_device_pool``, answered with slab sizes that compiled code reported."""

    def __init__(self, sizes):
        self.sizes, self.asked, self.installed = sizes, [], None

    def has_owned_device_pool(self):
        return False

    def device_pool_used(self):
        return 0

    def device_pool_bytes(self, slots):
        self.asked.append(slots)
        return self.sizes[slots]

    def install_owned_device_pool(self, pointer, size, slots, owner):
        self.installed = slots
        return True


def install(sizes, capacity, budget, reserve):
    """The real ``install_device_pool`` with a framework that has ``budget`` bytes and keeps ``reserve`` of them free."""
    runner = CompiledSizes(sizes)

    def allocate(size):
        if reserve + size > budget:
            raise MemoryError(size)
        return object(), 1
    size = RobotHandle.install_device_pool(SimpleNamespace(_runner=runner, max_batch=capacity), allocate)
    return runner.asked, runner.installed, size


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_compiled_tables_come_up_short_by_the_reported_bytes_after_the_larger_grant(tmp_path_factory, monkeypatch, dtype):
    """Go2 at capacity 8, a setting of four slots, and one byte less than four slots and the tables need.

    The real installer gets the compiled slab sizes and a framework that grants every slab within the budget, or
    one that keeps the tables' bytes free. The compiled constructors then get the granted slab and what is left
    of the budget for cudaMalloc. This replays the order of the calls. No device runs out of memory."""
    program = _probe(tmp_path_factory, "go2", dtype)
    model = generated("go2", "default", dtype)
    with_setting(monkeypatch, "4")

    def fixed(slots):
        return _memory._report(model, 8, workspace_slots=slots)["contexts"][0]["device"]
    compiled = {slots: run_probe(program, 8, slots)[2] for slots in (4, 2, 1)}
    assert compiled == {slots: fixed(slots)["arena_slab_bytes"] for slots in (4, 2, 1)}
    tables = sum(i["bytes"] for i in fixed(1)["tables"])
    budget = compiled[4] + tables - 1
    verdict = _memory._report(model, 8, backend="torch", device_free_bytes=budget)["fit"]["device"]
    assert (verdict["status"], verdict["short_bytes"]) == ("depends_on_allocator", 1)
    for which, reserve in (("largest_grant", 0), ("joint_fit", tables)):
        asked, slots, size = install(compiled, 8, budget, reserve)
        row = verdict["slab"][which]
        assert (row["slots"], row["slab_bytes"]) == (slots, size)
        seen = run_probe_limited(program, 8, slots, budget - size, size, setting="4")
        if which == "largest_grant":     # granted at once, and then the last table is one byte short
            assert asked == [4] and (seen["code"], seen["failed"]) == (3, "cudaMalloc(d_robotModel)"), seen
            assert sum(seen["device"]) + seen["refused"][0] == tables
            assert seen["refused"][0] - seen["refused"][1] == row["tables_short_bytes"] == 1
        else:
            assert asked == [4, 2] and seen["code"] == 0 and (seen["slots"], seen["used"], seen["slab"]) == (2, size, size), seen
            assert sum(seen["device"]) == tables and seen["left"] == row["left_bytes"] - tables
    # One byte more: four slots and the tables fit with nothing left, and the arena fills its slab exactly.
    seen = run_probe_limited(program, 8, 4, tables, compiled[4], setting="4")
    assert seen["code"] == 0 and (seen["slots"], seen["used"], seen["left"]) == (4, compiled[4], 0), seen


POOLS = [("go2", "float32", 8), ("go2", "float64", 8), ("iiwa14", "float64", CAPACITY)]


@pytest.mark.parametrize("which", ["largest_grant", "joint_fit"])
@pytest.mark.parametrize("robot, dtype, capacity", POOLS, ids=[f"{r}-{d}-{c}" for r, d, c in POOLS])
def test_the_pool_of_a_real_handle_is_the_counted_slab_of_either_outcome(tmp_path, monkeypatch, robot, dtype, capacity, which):
    """The review's budget for each robot: four slots and the tables less one byte, under a setting of four.

    ``largest_grant`` runs the real installer with a PyTorch allocator that grants every slab within the budget,
    ``joint_fit`` with one that also keeps the tables' bytes free. The slab is a real tensor and the pool is read
    back from the library. The device has room either way, so the tables are allocated in both: this compares
    counts and sizes and is no out-of-memory threshold."""
    model = generated(robot, "default", dtype)
    with_setting(monkeypatch, "4")
    found = _memory._report(model, capacity, backend="torch", extra_contexts=(0, 2, 8))
    default, *extra = found["contexts"]
    tables = sum(i["bytes"] for i in default["device"]["tables"])
    budget = default["device"]["bytes"] - 1
    verdict = _memory._report(model, capacity, backend="torch", device_free_bytes=budget)["fit"]["device"]
    assert (verdict["status"], verdict["short_bytes"]) == ("depends_on_allocator", 1)
    row = verdict["slab"][which]
    assert row["slots"] == {"largest_grant": 4, "joint_fit": 2}[which]
    limit = budget - (tables if which == "joint_fit" else 0)
    seen = run_slots(robot, "default", dtype, tmp_path / "slots.json", "4", limit, capacity)
    requests = [r["slab_bytes"] for r in verdict["slab"]["requests"]]
    size = row["slab_bytes"]
    assert seen["install"] == {"asked_bytes": requests[:requests.index(size) + 1], "slab_bytes": size, "warnings": []}, seen
    assert seen["default"] == {"workspace_slots": row["slots"], "slab_installed": 1, "slab_used": size, "arena_bytes": size}, seen
    # PyTorch takes more from the driver than the slab it grants. The report lists that under not_counted.
    assert seen["framework"]["reserved_bytes"] >= seen["framework"]["allocated_bytes"] >= size
    for cap, context in zip((0, 2, 8), extra):     # allocated per buffer after the slab, at the setting or their cap
        assert seen["extra"][str(cap)] == {"workspace_slots": workspace(context)["slots"], "slab_installed": 0,
                                           "arena_bytes": context["device"]["arena_slab_bytes"]}, (cap, seen)


@pytest.mark.parametrize("change, installed", [(0, 8), (-1, 4)], ids=["slab8", "slab8less1"])
def test_a_signed_setting_reaches_only_the_per_buffer_contexts_of_a_real_handle(tmp_path, monkeypatch, change, installed):
    """``+4`` on Go2 in float64 at capacity 8, with a PyTorch allocator that grants every slab within the budget.

    ``install_device_pool`` wants digits, finds no setting and starts at the capacity. The generated code reads four
    with ``atoi`` for every context it allocates per buffer in the same process."""
    model = generated("go2", "default", "float64")
    with_setting(monkeypatch, "+4")
    found = _memory._report(model, 8, backend="torch", extra_contexts=(0, 2, 8))
    default, *extra = found["contexts"]
    assert default["slab_requests"] == [8, 4, 2, 1] and [workspace(c)["slots"] for c in extra] == [4, 2, 8]
    budget = default["device"]["arena_slab_bytes"] + change
    verdict = _memory._report(model, 8, backend="torch", device_free_bytes=budget)["fit"]["device"]
    row = verdict["slab"]["largest_grant"]
    assert row["slots"] == installed and (row["tables_short_bytes"] > 0) == (installed == 8)
    seen = run_slots("go2", "default", "float64", tmp_path / "slots.json", "+4", budget, 8)
    requests = [r["slab_bytes"] for r in verdict["slab"]["requests"]]
    size = row["slab_bytes"]
    assert seen["install"] == {"asked_bytes": requests[:requests.index(size) + 1], "slab_bytes": size, "warnings": []}, seen
    assert seen["default"] == {"workspace_slots": installed, "slab_installed": 1, "slab_used": size, "arena_bytes": size}, seen
    for cap, context in zip((0, 2, 8), extra):
        assert seen["extra"][str(cap)] == {"workspace_slots": workspace(context)["slots"], "slab_installed": 0,
                                           "arena_bytes": context["device"]["arena_slab_bytes"]}, (cap, seen)


def _probe(factory, robot="g1", dtype="float64", built={}):
    if (robot, dtype) not in built:
        built[robot, dtype] = build_probe(factory.mktemp("probe"), robot, "default", dtype)
    return built[robot, dtype]
