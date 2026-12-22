"""The memory report against what compiled handles really allocate.

A recorder outside GRiD lists every driver allocation of a process that uses one handle
(``test/python_wrappers/memory_trace.py``). Each listed size must match one reported buffer, in order. The
report must also say when it is wrong, so an omitted output and a wrong size are tried last."""
import copy
import json

import pytest

from grid_assets import robot_urdf
from grid_rbd import _memory
from test.python_wrappers.memory_trace import (build_probe, build_recorder, differences, expected_allocations,
                               handle_differences, options, read_events, run_handle, run_probe)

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


def _probe(factory, built={}):
    if not built:
        built["g1"] = build_probe(factory.mktemp("probe"), "g1", "default", "float64")
    return built["g1"]
