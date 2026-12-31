"""Held-out states for the sweep's programs: states no bound, program or state list was chosen on.

    python -m test.slot_sweep.heldout prepare FOLDER SET      CPU: headers, held-out inputs, sources, references
    python -m test.slot_sweep.heldout build FOLDER SET ARCH   nvcc, once per program
    python -m test.slot_sweep.heldout run FOLDER SET          GPU
    python -m test.slot_sweep.heldout check FOLDER SET        exit 0 only if every held-out case passes

The sweep draws its eight states from one seed (``program.inputs``, seed 78), and its float32
bound and the split of the outputs into parts were settled while looking at those eight. This
runs chosen programs on other draws of the same distribution, through the same run directory
and the same :func:`check.check_run`: same bound, same parts, same slot counts, both modes.
A miss fails: a program further from the reference than allowed in any held-out state fails
with all of its cases, exactly as in the sweep, and ``check`` exits 1. This file holds no list
of known or expected misses and no bound of its own.

``SETS`` names the programs. The rule behind the choice was written before any of them ran
here: every float32 program whose worst cell in the December 22 run was at a quarter of its
bound or more, the float64 program of each one that was over it, the other robot's program of
an operation that was over it, and the operations a failing one is built from. ``g1`` is apart
because its programs take a heavy compile.

A float64 program gets the float32 states, widened: both precisions then answer for the same
numbers, and a floating base carries the quaternion a float32 caller passes, 1e-7 off unit norm.

The expected set is built here from the tracked plan and given to ``check_run`` from outside
the run directories, so a run cannot shrink it. A program the plan does not hold (iiwa14 and g1
in float64) takes the entry of its float32 program; ``prepare`` refuses it if the header of this
checkout gives anything else. Each seed has a run directory of its own. A program is compiled
in the first one; the others take that executable only after their own header and source are
found to be the same bytes, and record it with their own files' hashes.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from test.slot_sweep.check import check_run, folder_name, program_files, sha256, validate_matrix
from test.slot_sweep.program import BATCH, FIXED, Header, Run, generate_header, inputs

PLAN = Path(__file__).with_name("reduced_slots_718.json")
SWEEP_SEED = 78           # program.inputs
SEEDS = (1001, 1002, 1003)
STREAM = 20261222         # with a seed: numpy's SeedSequence([STREAM, seed])
SETS = {
    "small": (
        "iiwa14/float32/osc_inertia", "iiwa14/float32/fdsva_so",                    # over the bound on December 22
        "iiwa14/float64/osc_inertia", "iiwa14/float64/fdsva_so",                    # the same formulas in double
        "iiwa14/float32/idsva_so", "iiwa14/float32/minv", "iiwa14/float32/forward_dynamics_gradient",  # what fdsva_so is built from
        "go2/float32/cmm_time_variation", "go2/float32/fdsva_so", "go2/float32/dccrba",                # at 0.63, 0.39, 0.28 of it
        "go2/float32/idsva_so_world_frame", "go2/float32/idsva_so",                                    # at 0.27
        "go2/float32/osc_inertia",                                                  # the other robot's osc_inertia
    ),
    "g1": (
        "g1/float32/fdsva_so",                      # over the bound on December 22
        "g1/float64/fdsva_so",                      # the same formula in double
        "g1/float32/forward_dynamics_gradient",     # at 0.71 of it
    ),
}


def heldout_inputs(robot, dtype, joints, seed):
    """BATCH states ``[state][q | v | third][joints]`` of the sweep's distribution from another seed.

    Drawn and, for a floating base, normalized in float32 whatever ``dtype`` is."""
    if seed == SWEEP_SEED:
        raise ValueError("that is the sweep's own seed")
    state = np.random.default_rng([STREAM, seed]).uniform(-.8, .8, (BATCH, 3, joints)).astype(np.float32)
    if robot not in FIXED:
        state[:, 0, 3:7] /= np.linalg.norm(state[:, 0, 3:7], axis=1, keepdims=True)
    return state.astype(dtype)


def expected_matrix(name):
    """The matrix of one set, from the tracked plan alone."""
    plan = json.loads(PLAN.read_text())
    programs = {}
    for program in SETS[name]:
        robot, dtype, operation = program.split("/")
        programs[program] = plan["programs"].get(program) or dict(plan["programs"][f"{robot}/float32/{operation}"], dtype=dtype)
    matrix = dict(plan, programs=programs, case_count=sum(len(spec["cases"]) for spec in programs.values()))
    validate_matrix(matrix)
    return matrix


def _matrix_text(name):
    return json.dumps(expected_matrix(name), indent=1) + "\n"


def _runs(folder):
    return {seed: Run(Path(folder) / f"seed-{seed}") for seed in SEEDS}


def prepare(folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True)  # refuses to reuse one
    (folder / "matrix.json").write_text(_matrix_text(name))
    matrix, first = expected_matrix(name), None
    for seed, run in _runs(folder).items():
        Run.create(run.folder, folder / "matrix.json")
        for program, spec in matrix["programs"].items():
            files = program_files(run.folder, program, spec)
            if not files["header"].exists():
                files["header"].parent.mkdir(exist_ok=True)
                if first is None:
                    generate_header(spec["robot"], spec["dtype"], files["header"].with_name("partial"))
                    os.replace(files["header"].with_name("partial"), files["header"])
                else:  # one text per header for every seed
                    shutil.copyfile(program_files(first.folder, program, spec)["header"], files["header"])
            if not files["input"].exists():  # before the run directory writes the sweep's own
                joints = Header(files["header"].read_text()).constant("NUM_JOINTS")
                heldout_inputs(spec["robot"], spec["dtype"], joints, seed).tofile(files["input"])
            run.prepare(program)  # refuses a header that no longer gives this entry of the matrix
        first = first or run
    return 0


def build(folder, name, arch):
    matrix, runs = expected_matrix(name), list(_runs(folder).values())
    for program, spec in matrix["programs"].items():
        made = program_files(runs[0].folder, program, spec)
        if not made["executable"].exists():
            runs[0].build(program, arch)
            print(f"{program} built", flush=True)
        records = [json.loads(line) for line in (runs[0].folder / "provenance.jsonl").read_text().splitlines()]
        built = [r for r in records if r["program"] == program and r["event"] == "build"][-1]
        for run in runs[1:]:
            mine = program_files(run.folder, program, spec)
            if mine["executable"].exists():
                continue
            for kind in ("header", "source"):
                if sha256(mine[kind]) != built["files"][kind]:
                    raise RuntimeError(f"{program}: seed runs differ in their {kind}, so one executable cannot serve both")
            shutil.copyfile(made["executable"], mine["executable"])
            shutil.copymode(made["executable"], mine["executable"])
            run.record("build", program, built["code"])
    return 0


def run(folder, name):
    matrix = expected_matrix(name)
    for seed, one in _runs(folder).items():
        for program in matrix["programs"]:
            for slots in matrix["slots"]:
                for mode in matrix["modes"]:
                    execution = f"{program}@{slots}-{mode}"
                    if (one.folder / "executions" / folder_name(execution)).exists():
                        print(f"seed {seed} {execution} exists, left alone")
                        continue
                    print(f"seed {seed} {execution} exit {one.execute(program, slots, mode)}", flush=True)
    return 0


def input_problems(folder, matrix, seed):
    """The states of a seed's run must be the held-out ones, and none of them one of the sweep's."""
    problems, joints = [], {}
    for program, spec in matrix["programs"].items():
        files = program_files(folder, program, spec)
        if not (files["input"].is_file() and files["header"].is_file()):
            continue  # check_run reports the missing file
        key = files["header"]
        if key not in joints:
            header = Header(key.read_text())
            joints[key] = header.constant("NUM_JOINTS"), inputs(spec["robot"], spec["dtype"], header)
        held = heldout_inputs(spec["robot"], spec["dtype"], joints[key][0], seed)
        if files["input"].read_bytes() != held.tobytes():
            problems.append(f"{program}: the inputs are not the held-out states of seed {seed}")
        if {row.tobytes() for row in held.astype(np.float32).reshape(BATCH * 3, -1)} & \
                {row.tobytes() for row in joints[key][1].astype(np.float32).reshape(BATCH * 3, -1)}:
            problems.append(f"{program}: a held-out state repeats one of the sweep's")
    return problems


def check(folder, name):
    """Reads only. Every seed's run against the expected matrix, and its states against the held-out ones."""
    matrix, good, passed = expected_matrix(name), True, 0
    with tempfile.TemporaryDirectory() as outside:
        path = Path(outside) / "matrix.json"
        path.write_text(_matrix_text(name))
        for seed, one in _runs(folder).items():
            result = check_run(one.folder, path)
            problems = result["failures"] + input_problems(one.folder, matrix, seed)
            fine = result["passed"] and not problems
            good &= fine
            counted = result.get("passed_cases", 0) if len(problems) == len(result["failures"]) else 0  # none on other states
            passed += counted
            print(f"seed {seed}: {'PASS' if fine else 'FAIL'}: {counted} of {matrix['case_count']} cases, {len(problems)} failures")
            for program, verdict in result["programs"].items():
                print(f"    {program}: {'passed' if verdict['passed'] else 'FAILED'}, {verdict['cases']} cases, largest error {verdict['reference_error']}")
            print("".join(f"    {line}\n" for line in problems), end="")
    print(f"{'PASS' if good else 'FAIL'}: {passed} of {len(SEEDS) * matrix['case_count']} held-out cases, {len(SEEDS)} seeds of {BATCH} states")
    return 0 if good else 1


def main(argv):
    if len(argv) != (4 if argv[:1] == ["build"] else 3) or argv[0] not in ("prepare", "build", "run", "check") or argv[2] not in SETS:
        print(__doc__)
        return 2
    return {"prepare": prepare, "build": build, "run": run, "check": check}[argv[0]](*argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
