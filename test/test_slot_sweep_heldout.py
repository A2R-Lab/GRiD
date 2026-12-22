"""Controls on the reduced-slot sweep that its own eight states had no part in.

Two kinds, both on the CPU. The checker at its bound: in every output of every case of the
tracked plan, the last representable value inside the bound passes and the next one fails and
is named. And the held-out runner (``test/slot_sweep/heldout.py``): its states are not the
sweep's, its expected set comes from the plan, and it cannot pass a run that is not there.

The two bounds are written out here and not imported, so that a bound that moves in
``check.py`` fails these tests in either direction.
"""
import json

import numpy as np
import pytest

from test.slot_sweep import check as ck
from test.slot_sweep import heldout
from test.slot_sweep.program import BATCH, inputs

# What the December 22 sweep was judged with: 1000 roundings of single precision, and 1e-9.
BOUNDS = {"float32": 5.9604644775390625e-05, "float64": 1e-9}
PLAN = json.loads(heldout.PLAN.read_text())
HEADERS = sorted({name.rsplit("/", 1)[0] for name in PLAN["programs"]})


def test_the_bounds_are_the_ones_the_december_sweep_was_judged_with():
    assert ck.TOLERANCE == BOUNDS and BOUNDS["float32"] == 1000 * 2.0 ** -24


def error_of(value, want, scale):
    """The checker's number for one entry, in its arithmetic."""
    return abs(np.float64(value) - np.float64(want)) / np.float64(scale)


def straddle(want, scale, dtype):
    """``(inside, outside)``: neighbouring values of ``dtype`` above ``want``, the first within the
    bound of ``dtype`` by the checker's arithmetic and the second beyond it."""
    kind, limit = np.dtype(dtype).type, BOUNDS[dtype]
    inside = kind(np.float64(want) + limit * np.float64(scale))
    while error_of(inside, want, scale) > limit:
        inside = np.nextafter(inside, kind(-np.inf))
    while error_of(np.nextafter(inside, kind(np.inf)), want, scale) <= limit:
        inside = np.nextafter(inside, kind(np.inf))
    return inside, np.nextafter(inside, kind(np.inf))


@pytest.mark.parametrize("prefix", HEADERS)
def test_the_last_value_inside_the_bound_passes_and_the_next_one_is_a_miss_in_every_cell(prefix):
    """One entry per output of every case is put at the bound, in a state and at a place drawn
    here. With the last value inside it everywhere the program passes, with an error that is
    the bound to three digits. With the next value everywhere, every cell is a miss, at that
    state and entry and in that state only. The scale of an entry is worked out here, from the
    part numbers alone, and the parts are given different sizes."""
    dtype = prefix.split("/")[1]
    limit = BOUNDS[dtype]
    programs = {name: spec for name, spec in PLAN["programs"].items() if name.startswith(prefix + "/")}
    assert programs
    for index, (name, spec) in enumerate(programs.items()):
        rng = np.random.default_rng([heldout.STREAM, 2, HEADERS.index(prefix), index])
        want, inside, outside, probes = {}, {}, {}, []
        for case in spec["cases"]:
            for output, layout in spec["outputs"].items():
                part = ck.parts(output, spec)
                # Each part four times smaller than the one before, so that a bound on the whole row would show.
                reference = (rng.uniform(-1, 1, (BATCH, layout["width"])) * .25 ** part).astype(dtype)
                state, entry = int(rng.integers(BATCH)), int(rng.integers(layout["width"]))
                scale = np.abs(reference[state, part == part[entry]]).max()
                assert scale == ck.part_scale(reference.astype(np.float64), part)[state, entry] > 0
                low, high = straddle(reference[state, entry], scale, dtype)
                assert error_of(low, reference[state, entry], scale) <= limit < error_of(high, reference[state, entry], scale)
                want[f"{case}/{output}"] = reference.astype(np.float64)
                inside[case, output], outside[case, output] = reference.copy(), reference.copy()
                inside[case, output][state, entry], outside[case, output][state, entry] = low, high
                probes.append((case, output, state, entry))
        worst = ck.check_reference(name, spec, inside, want, BATCH)
        assert .998 * limit < worst <= limit, name
        with pytest.raises(ck.Misses) as found:
            ck.check_reference(name, spec, outside, want, BATCH)
        misses = found.value.misses
        assert [(m["case"], m["output"], m["state"], m["entry"]) for m in misses] == probes, name
        assert all(m["states_over"] == 1 and m["states"] == BATCH and m["limit"] == limit and limit < m["error"] < 1.002 * limit for m in misses), name
        assert found.value.worst == max(m["error"] for m in misses)


def test_an_error_at_the_bound_itself_passes():
    """The comparison is "within", so exactly 1000 roundings of 1 pass and 1001 do not; in double, 1e-9 of 1 passes."""
    spec = dict(cases=["pin/shared"], dtype="float32", outputs={"qdd": dict(width=2)})
    want = {"pin/shared/qdd": np.array([[1., 0], [-1, .5]])}
    at = lambda value, dtype="float32": {("pin/shared", "qdd"): np.array([[1, value], [-1, .5]], dtype)}
    step = 2.0 ** -24
    assert ck.check_reference("x", spec, at(1000 * step), want, 2) == BOUNDS["float32"]
    assert ck.check_reference("x", spec, at(999 * step), want, 2) == 999 * step
    with pytest.raises(ck.Misses):
        ck.check_reference("x", spec, at(1001 * step), want, 2)
    double = dict(spec, dtype="float64")
    assert ck.check_reference("x", double, at(1e-9, "float64"), want, 2) == BOUNDS["float64"]
    with pytest.raises(ck.Misses):
        ck.check_reference("x", double, at(np.nextafter(1e-9, 1), "float64"), want, 2)


# ── the held-out runner ──────────────────────────────────────────────────────

class Joints:
    """What ``program.inputs`` asks of a header."""

    def __init__(self, count):
        self.count = count

    def constant(self, name):
        assert name == "NUM_JOINTS"
        return self.count


ROBOTS = {"iiwa14": 7, "go2": 19, "g1": 36}  # NUM_JOINTS of the sweep's headers


def test_the_held_out_states_are_none_of_the_sweeps():
    assert heldout.SWEEP_SEED not in heldout.SEEDS and len(set(heldout.SEEDS)) == len(heldout.SEEDS) >= 3
    with pytest.raises(ValueError):
        heldout.heldout_inputs("go2", "float32", 19, heldout.SWEEP_SEED)
    rows = lambda state: {row.tobytes() for row in state.astype("f4").reshape(-1, state.shape[-1])}
    for robot, joints in ROBOTS.items():
        swept = inputs(robot, "float32", Joints(joints))
        seen = rows(swept)
        for seed in heldout.SEEDS:
            held = heldout.heldout_inputs(robot, "float32", joints, seed)
            assert held.shape == swept.shape and held.dtype == np.float32 and np.abs(held).max() <= 1
            assert held.tobytes() == heldout.heldout_inputs(robot, "float32", joints, seed).tobytes()
            assert not rows(held) & seen and len(rows(held)) == held.shape[0] * 3
            seen |= rows(held)
            # Both precisions answer for the same numbers.
            double = heldout.heldout_inputs(robot, "float64", joints, seed)
            assert double.dtype == np.float64 and np.array_equal(double, held.astype("f8"))
            if robot != "iiwa14":
                norm = np.linalg.norm(double[:, 0, 3:7], axis=1)
                assert np.abs(norm - 1).max() < 2e-7


@pytest.mark.parametrize("name, programs, cases", [("small", 13, 57), ("g1", 3, 18)])
def test_the_expected_set_of_a_held_out_run_comes_from_the_plan(name, programs, cases):
    matrix = heldout.expected_matrix(name)
    ck.validate_matrix(matrix)
    assert list(matrix["programs"]) == list(heldout.SETS[name]) and len(matrix["programs"]) == programs and matrix["case_count"] == cases
    assert (matrix["batch"], matrix["slots"], tuple(matrix["modes"])) == (PLAN["batch"], PLAN["slots"], ck.MODES)
    for program, spec in matrix["programs"].items():
        robot, dtype, operation = program.split("/")
        planned = PLAN["programs"].get(program)
        twin = PLAN["programs"][f"{robot}/float32/{operation}"]
        assert spec == (planned or dict(twin, dtype=dtype)) and spec["dtype"] == dtype
    # Every float64 program stands beside its float32 one.
    assert all(p.replace("float64", "float32") in matrix["programs"] for p in matrix["programs"])


def test_a_held_out_run_that_is_not_there_fails(tmp_path, capsys):
    assert heldout.check(tmp_path / "nothing", "small") == 1
    out = capsys.readouterr().out
    assert out.count("FAIL: 0 of 57 cases") == len(heldout.SEEDS) and "FAIL: 0 of 171 held-out cases" in out
    assert heldout.main(["check", str(tmp_path), "other"]) == 2 and heldout.main(["check", str(tmp_path)]) == 2


def test_a_run_on_other_states_than_the_held_out_ones_fails(tmp_path, monkeypatch, capsys):
    """Whatever the checker says of the run: the sweep's own states, or another seed's, are refused."""
    matrix = heldout.expected_matrix("small")
    monkeypatch.setattr(heldout, "check_run", lambda run, path: dict(
        passed=True, failures=[], passed_cases=matrix["case_count"],
        programs={p: dict(passed=True, cases=len(s["cases"]), reference_error=0.0) for p, s in matrix["programs"].items()}))

    def make(folder, states):
        for seed in heldout.SEEDS:
            for program, spec in matrix["programs"].items():
                files = ck.program_files(folder / f"seed-{seed}", program, spec)
                files["header"].parent.mkdir(parents=True, exist_ok=True)
                files["input"].parent.mkdir(parents=True, exist_ok=True)
                files["header"].write_text(f"const int NUM_JOINTS = {ROBOTS[spec['robot']]};\n")
                states(spec, seed).tofile(files["input"])
    held = lambda spec, seed: heldout.heldout_inputs(spec["robot"], spec["dtype"], ROBOTS[spec["robot"]], seed)
    make(tmp_path / "held", held)
    assert heldout.check(tmp_path / "held", "small") == 0 and "PASS: 171 of 171 held-out cases" in capsys.readouterr().out
    make(tmp_path / "swept", lambda spec, seed: inputs(spec["robot"], spec["dtype"], Joints(ROBOTS[spec["robot"]])))
    assert heldout.check(tmp_path / "swept", "small") == 1
    out = capsys.readouterr().out
    assert "FAIL: 0 of 171 held-out cases" in out and out.count("FAIL: 0 of 57 cases, 13 failures") == 3
    assert "iiwa14/float32/minv: the inputs are not the held-out states of seed 1001" in out
    make(tmp_path / "shifted", lambda spec, seed: held(spec, heldout.SEEDS[(heldout.SEEDS.index(seed) + 1) % len(heldout.SEEDS)]))
    assert heldout.check(tmp_path / "shifted", "small") == 1 and "FAIL: 0 of 171 held-out cases" in capsys.readouterr().out


def test_a_value_that_is_not_a_number_is_a_miss_where_the_reference_is_zero():
    """A part that is zero in the reference must be zero, and what is not a number is not zero.

    A run reaches the comparison only with finite outputs (``read_outputs``), so this is about
    callers that compare values of their own."""
    spec = dict(cases=["pin/shared"], dtype="float32", outputs={"dc_du": dict(width=4)})
    want = np.array([[1., 2, 0, 0], [2, 1, 0, 0]])
    for value, state, entry in ((np.nan, 0, 3), (-np.nan, 1, 2), (np.inf, 0, 2), (1e-30, 1, 3)):
        got = want.copy()
        got[state, entry] = value
        with pytest.raises(ck.Misses) as found:
            ck.check_reference("x", spec, {("pin/shared", "dc_du"): got}, {"pin/shared/dc_du": want}, 2)
        (miss,) = found.value.misses
        assert (miss["state"], miss["entry"], miss["states_over"]) == (state, entry, 1) and not miss["error"] <= BOUNDS["float32"]
    assert ck.check_reference("x", spec, {("pin/shared", "dc_du"): want.copy()}, {"pin/shared/dc_du": want}, 2) == 0
