"""The memory report against what compiled handles really allocate.

A recorder outside GRiD lists every driver allocation of a process that uses one handle
(``test/python_wrappers/memory_trace.py``). Each listed size must match one reported buffer, in order. The
report must also say when it is wrong, so an omitted output and a wrong size are tried last."""
import copy
import json

import pytest

from grid_assets import robot_urdf
from grid_rbd import _memory
from test.python_wrappers.memory_trace import (CAPACITY, SETTING, build_probe, build_recorder, differences, expected_allocations,
                               handle_differences, options, read_events, run_handle, run_probe, run_slots)

pytestmark = pytest.mark.python_wrappers
CELLS = [("iiwa14", "default", "float32", "numpy"), ("go2", "restricted", "float64", "numpy"),
         ("iiwa14", "default", "float32", "torch"), ("iiwa14", "default", "float32", "jax")]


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
    tables = sum(i["bytes"] for i in default["device"]["tables"])
    verdict = _memory._report(model, CAPACITY, backend=backend, device_free_bytes=tables + limit)["fit"]["device"]
    refused = "framework_slab" in verdict or verdict["status"] == "does_not_fit"
    slots = verdict["fallback"]["slots"] if "fallback" in verdict else verdict.get("largest_slots", workspace(default)["slots"])
    assert seen["default"]["slab_installed"] == (not refused) and seen["default"]["workspace_slots"] == slots, (verdict, seen)
    requests = [fixed(count)["arena_slab_bytes"] for count in default["slab_requests"]]
    size = fixed(slots)["arena_slab_bytes"]
    if refused:
        assert seen["install"]["asked_bytes"] == requests and seen["install"]["slab_bytes"] == 0 and len(seen["install"]["warnings"]) == 1
        assert seen["default"] == {"workspace_slots": slots, "slab_installed": 0, "slab_used": 0, "arena_bytes": size}, seen
        return
    assert seen["install"] == {"asked_bytes": requests[:requests.index(size) + 1], "slab_bytes": size, "warnings": []}, seen
    assert seen["default"] == {"workspace_slots": slots, "slab_installed": 1, "slab_used": size, "arena_bytes": size}, seen


def _probe(factory, built={}):
    if not built:
        built["g1"] = build_probe(factory.mktemp("probe"), "g1", "default", "float64")
    return built["g1"]
