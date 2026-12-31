"""The reduced-slot sweep's checker accepts a complete run and nothing less.

A stand-in program and memory checker run through the real run directory; each
fault is something a broken program, a broken harness or a damaged file does.
"""
import contextlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from test.cuda_equivalents import sanitizer
from test.slot_sweep.__main__ import main
from test.slot_sweep.check import MODES, SCHEMA, TOLERANCE, Bad, case_ids, check_reference, checksum, part_scale, parts, sha256, validate_matrix
from test.slot_sweep.program import Header, Run, inputs, make_matrix, select, source

BATCH, SLOTS = 4, [4, 3, 1]
CODE = dict(commit="c" * 40, changed=[], changes_sha256=None, external=dict(GLASS="1" * 64))
PROGRAMS = ["arm/float32/first", "arm/float32/second"]
MATRIX = Path(__file__).parent / "slot_sweep" / "reduced_slots_718.json"

# Behaves like a compiled sweep program. ``fault`` applies where ``where`` says.
PROGRAM = r'''#!{python}
import json, os, sys
import numpy as np
sys.path.insert(0, {repo!r})
from test.slot_sweep.check import checksum
token, state, out, mode = sys.argv[1:]
name = os.path.basename(sys.argv[0])[:-4].split("_")[-1]
slots = int(os.environ["GRID_WORKSPACE_TIMESTEP_SLOTS"])
plan = json.load(open({plan!r}))
fault = plan["fault"] if plan["where"] in (f"{{name}}@{{slots}}-{{mode}}", "all") else None
cases = ["pin/shared", "pin/lite"]
if fault == "case missing": cases = cases[:1]
if fault == "case repeated": cases = cases + cases[-1:]
if fault == "case renamed": cases = ["pin/shared", "pin/minimal"]
print("BEGIN", "0"*32 if fault == "stale stdout" else token)
if fault == "skipped": print("SKIP no device"); sys.exit(0)
data = b""
for case in cases:
    print("CASE", case)
    blocks = {batch} if fault == "too many blocks" else 0 if fault == "no block" else min(slots, {batch})
    if fault != "no launch":
        kernel = "other_kernel" if fault == "other kernel" else name + "_kernel"
        print(f"LAUNCH _ZN4grid{{len(kernel)}}{{kernel}}IfLi0EEvPT_ grid={{blocks}},1,1 threads=8,1,1 error={{1 if fault == 'launch refused' else 0}}")
    print("GUARD", "none" if mode == "checked" else 16 if fault == "write past the arena" else 0)
    print(f"ARENA slices={{slots}} written=7 footprint={{'1' if fault == 'other place in every slice' else '0'}}{{0:015x}} same={{0 if fault == 'state inside the slice' else 1}}")
    values = np.load({references!r} + f"/arm_float32_{{name}}.npz")[f"pin/shared/out"].astype("f4")
    if fault == "nan": values[1, 0] = np.nan
    if fault == "infinite": values[1, 0] = np.inf
    if fault == "one state not written": values[2] = np.nan
    if fault == "last bit": values[1, 0] = np.nextafter(values[1, 0], np.float32(9))
    if fault == "wrong value": values[1, 0] += .1
    if fault == "states swapped": values[[1, 2]] = values[[2, 1]]
    buffer = np.frombuffer(b"\xff"*(4*(4*{batch} + 2)), "f4").copy()
    buffer[:4*{batch}].reshape({batch}, 4)[:, :3] = values
    if fault == "write between rows": buffer[3] = 5
    if fault == "write behind the rows": buffer[-1] = 5
    raw = buffer.tobytes()
    if fault == "output missing": continue
    print(f"OUTPUT out elements={{buffer.size}} checksum={{checksum(raw)}}")
    data += raw
if fault == "wrong checksum": data = data[:-1] + b"\x01"
if fault == "output file short": data = data[:-4]
if fault != "no output file":
    open(out, "wb").write((b"0"*32 if fault == "stale output" else token.encode()) + data)
if fault == "killed": os.kill(os.getpid(), 9)
if fault != "no end": print(f"END {{token}} cases={{len(cases)}} slots={{slots - 1 if fault == 'wrong slot count' else slots}}")
if fault == "exit status": sys.exit(1)
'''
CHECKER = r'''#!{python}
import json, os, subprocess, sys
plan = json.load(open({plan!r}))
log = sys.argv[sys.argv.index("--log-file") + 1]
command = sys.argv[sys.argv.index("--log-file") + 2:]
code = subprocess.run(command).returncode
name = os.path.basename(command[0])[:-4].split("_")[-1]
fault = plan["fault"] if plan["where"] == f"{{name}}@{{os.environ['GRID_WORKSPACE_TIMESTEP_SLOTS']}}-{{command[-1]}}" else None
text = "========= COMPUTE-SANITIZER\n"
if fault != "no summary": text += f"========= ERROR SUMMARY: {{2 if fault == 'errors reported, exit 0' else 0}} errors\n"
if fault == "two summaries": text += "========= ERROR SUMMARY: 3 errors\n"
if fault != "no log": open(log, "w").write(text)
sys.exit(code)
'''


def write_script(path, text):
    path.write_text(text)
    path.chmod(0o755)


@contextlib.contextmanager
def checker_at(path):
    """``path`` in place of the installed memory checker."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sanitizer.shutil, "which", lambda name: str(path))
        yield


class Setup:
    def __init__(self, folder):
        self.folder, self.run_folder, self.matrix = folder, folder / "run", folder / "matrix.json"
        spec = dict(robot="arm", dtype="float32", cases=["pin/shared", "pin/lite"], outputs={"out": dict(elements=BATCH * 4 + 2, pitch=4, width=3)})
        programs = {p: dict(spec, operation=p.split("/")[2], kernels=[p.split("/")[2] + "_kernel"],
                            arena_kernels=[p.split("/")[2] + "_kernel"]) for p in PROGRAMS}
        self.write_matrix(dict(schema=SCHEMA, batch=BATCH, slots=SLOTS, modes=list(MODES), case_count=4, programs=programs))

    def write_matrix(self, matrix):
        self.matrix.write_text(json.dumps(matrix))

    def make(self, fault=None, where=None, leave_out=()):
        self.run = run = Run.create(self.run_folder, self.matrix)
        (run.folder / "headers" / "arm_float32").mkdir()
        (run.folder / "headers" / "arm_float32" / "grid.cuh").write_text("// header")
        state = run.folder / "inputs" / "arm_float32.bin"
        state.write_bytes(b"input")
        rng = np.random.default_rng(1)
        plan = self.folder / "plan.json"
        plan.write_text(json.dumps(dict(fault=fault, where=where)))
        for program in PROGRAMS:
            values = rng.normal(size=(BATCH, 3))
            name = program.replace("/", "_")
            np.savez(run.folder / "references" / name, input_sha256=sha256(state), **{"pin/shared/out": values, "pin/lite/out": values})
            (run.folder / "programs" / f"{name}.cu").write_text(f"// source of {program}")
            write_script(run.folder / "programs" / f"{name}.exe", PROGRAM.format(
                python=sys.executable, repo=str(Path(__file__).resolve().parents[1]), plan=str(plan), batch=BATCH,
                references=str(run.folder / "references")))
            run.record("prepare", program, CODE)
            run.record("build", program, CODE)
        checker = self.folder / "checker"
        write_script(checker, CHECKER.format(python=sys.executable, plan=str(plan)))
        with checker_at(checker):
            for program in PROGRAMS:
                for slots in SLOTS:
                    for mode in MODES:
                        if (program, slots, mode) not in leave_out:
                            run.execute(program, slots, mode)
        return run

    def check(self):
        return main(["check", str(self.run_folder), str(self.matrix)])


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    setup = Setup(tmp_path_factory.mktemp("clean"))
    setup.make()
    return setup


@pytest.fixture
def copy(clean, tmp_path):
    """A clean run that a test may damage."""
    other = Setup(tmp_path)
    shutil.copytree(clean.run_folder, other.run_folder)
    shutil.copyfile(clean.matrix, other.matrix)
    assert other.check() == 0
    return other


def test_a_complete_clean_run_passes_and_names_what_it_tested(clean, capsys):
    assert clean.check() == 0
    out = capsys.readouterr().out
    assert "PASS: 4 of 4 cases, 0 failures" in out
    assert f"tested commit {'c' * 40} without local changes" in out
    assert f"tested header arm/float32 {sha256(clean.run_folder / 'headers' / 'arm_float32' / 'grid.cuh')}" in out
    assert all(sha256(f) in out for f in (clean.run_folder / "programs").glob("*.exe"))


def lines(setup):
    return (setup.run_folder / "ledger.jsonl").read_text().splitlines(keepends=True)


def write_lines(setup, new):
    (setup.run_folder / "ledger.jsonl").write_text("".join(new))


def folder(setup, name):
    return setup.run_folder / "executions" / f"arm_float32_{name}"


# At fewer slots, where the full-slot run is right, and under the memory checker.
FAULTS = {fault: "first@3-guarded" for fault in (
    "case missing", "case repeated", "case renamed", "stale stdout", "stale output", "skipped", "no launch", "no block",
    "too many blocks", "other kernel", "launch refused", "write past the arena", "state inside the slice", "other place in every slice", "nan", "infinite", "one state not written",
    "last bit", "wrong value", "states swapped", "write between rows", "write behind the rows", "output missing", "wrong checksum", "output file short", "no output file",
    "killed", "no end", "wrong slot count", "exit status")}
FAULTS |= {fault: "second@1-checked" for fault in ("no summary", "errors reported, exit 0", "two summaries", "no log")}


# What the checker must say, so that a fault cannot fail for some other reason.
FAULTS = {fault: (where, reason) for (fault, where), reason in zip(FAULTS.items(), (
    "case count", "case count", "expected ['pin/shared', 'pin/lite']", "token", "token",
    "files present", "no launch of", "ran no block", "4 blocks on 3 workspace slots", "unexpected kernel", "CUDA error 1",
    "16 bytes changed", "different places inside", "in other places than in the full-slot run", "not finite", "not finite", "not finite", "differs from the full-slot run in 1", "differs from the full-slot run in 1",
    "differs from the full-slot run in", "outside the states' rows", "outside the states' rows", "outputs []", "bytes differ from what the program wrote", "output file has", "files present",
    "exit status -9", "token", "ran with 2 workspace slots, not 3", "exit status 1",
    "no ERROR SUMMARY", "reports ['ERROR SUMMARY: 2 errors']", "reports ['ERROR SUMMARY: 0 errors', 'ERROR SUMMARY: 3 errors']", "files present"), strict=True)}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_faulty_execution_fails(copy, clean, fault, capsys):
    where, reason = FAULTS[fault]
    program, slots, mode = where.replace("@", "-").split("-")
    name = f"{program}@{slots}-{'memcheck' if mode == 'checked' else 'plain'}"
    shutil.rmtree(folder(copy, name))
    write_lines(copy, [line for line in lines(copy) if json.loads(line)["execution"] != f"arm/float32/{name}"])
    plan = clean.folder / "plan.json"
    was = plan.read_text()
    try:
        plan.write_text(json.dumps(dict(fault=fault, where=where)))
        with checker_at(clean.folder / "checker"):
            Run(copy.run_folder).execute(f"arm/float32/{program}", int(slots), name.split("-")[1])
    finally:
        plan.write_text(was)
    capsys.readouterr()
    assert copy.check() == 1
    result = json.JSONDecoder().raw_decode(capsys.readouterr().out)[0]
    assert len(result["failures"]) == 1 and name in result["failures"][0] and reason in result["failures"][0], result["failures"]
    assert [p for p, r in result["programs"].items() if r["passed"]] == [p for p in PROGRAMS if not p.endswith(program)]


@pytest.mark.parametrize("fault", ["wrong value", "states swapped", "nan", "wrong slot count", "no launch"])
def test_a_fault_shared_by_every_execution_fails(tmp_path, fault):
    """Parity between runs cannot see these; the reference and the absolute checks do."""
    setup = Setup(tmp_path)
    setup.make(fault, "all")
    assert setup.check() == 1


@pytest.mark.parametrize("left_out", [[(PROGRAMS[0], 3, "plain")], [(PROGRAMS[1], 1, "memcheck")],
                                      [(PROGRAMS[1], s, m) for s in SLOTS for m in MODES],
                                      [(p, s, m) for p in PROGRAMS for s in SLOTS for m in MODES]])
def test_a_missing_execution_fails(tmp_path, left_out):
    setup = Setup(tmp_path)
    setup.make(leave_out=left_out)
    assert setup.check() == 1


def rehash(setup, name):
    """Record the damaged files as if the runner had seen them."""
    out = []
    for line in lines(setup):
        record = json.loads(line)
        if record["event"] == "finish" and record["execution"] == f"arm/float32/{name}":
            record["files"] = {p.name: sha256(p) for p in folder(setup, name).iterdir()}
        out.append(json.dumps(record) + "\n")
    write_lines(setup, out)


DAMAGE = {
    "ledger absent": lambda s: (s.run_folder / "ledger.jsonl").unlink(),
    "ledger empty": lambda s: write_lines(s, []),
    "ledger cut inside a record": lambda s: write_lines(s, lines(s)[:-1] + [lines(s)[-1][:40]]),
    "ledger cut after a start": lambda s: write_lines(s, lines(s)[:-1]),
    "ledger record unreadable": lambda s: write_lines(s, lines(s) + ["{oops\n"]),
    "execution recorded twice": lambda s: write_lines(s, lines(s) + lines(s)[-2:]),
    "folder without a record": lambda s: folder(s, "first@2-plain").mkdir(),
    "folder deleted": lambda s: shutil.rmtree(folder(s, "first@3-plain")),
    "output replaced afterwards": lambda s: (folder(s, "first@3-plain") / "output.bin").write_bytes(b"x"),
    "stdout cut": lambda s: ((folder(s, "first@3-plain") / "stdout.log").write_text(
        (folder(s, "first@3-plain") / "stdout.log").read_text()[:-30]), rehash(s, "first@3-plain")),
    "output cut": lambda s: ((folder(s, "first@3-plain") / "output.bin").write_bytes(
        (folder(s, "first@3-plain") / "output.bin").read_bytes()[:-8]), rehash(s, "first@3-plain")),
    "output corrupted": lambda s: ((folder(s, "first@3-plain") / "output.bin").write_bytes(
        (folder(s, "first@3-plain") / "output.bin").read_bytes()[:-1] + b"\x7e"), rehash(s, "first@3-plain")),
    "checker log cut": lambda s: ((folder(s, "first@3-memcheck") / "sanitizer.log").write_text("========= COMPUTE-SANITIZER\n"),
                                  rehash(s, "first@3-memcheck")),
    "files of an earlier execution": lambda s: (shutil.rmtree(folder(s, "first@3-plain")), shutil.copytree(
        folder(s, "first@1-plain"), folder(s, "first@3-plain")), rehash(s, "first@3-plain")),
    "reference absent": lambda s: (s.run_folder / "references" / "arm_float32_first.npz").unlink(),
    "reference for other inputs": lambda s: np.savez(s.run_folder / "references" / "arm_float32_first", input_sha256="other"),
    "reference not finite": lambda s: np.savez(
        s.run_folder / "references" / "arm_float32_first", input_sha256=sha256(s.run_folder / "inputs" / "arm_float32.bin"),
        **{f"pin/{t}/out": np.full((BATCH, 3), np.nan) for t in ("shared", "lite")}),
    "header changed in between": lambda s: write_lines(s, [json.dumps(dict(r, header_sha256="other") if i == 2 else r) + "\n"
                                                           for i, r in enumerate(map(json.loads, lines(s)))]),
    "checker run without padding": lambda s: write_lines(s, [json.dumps(dict(r, argv=[a for a in r.get("argv", []) if a not in ("--padding", "4096")])
                                                             if r["event"] == "start" else r) + "\n" for r in map(json.loads, lines(s))]),
}


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_damaged_run_fails(copy, damage):
    DAMAGE[damage](copy)
    assert copy.check() == 1


def rewrite(setup, change):
    """``change`` applied to every provenance record; None drops it."""
    path = setup.run_folder / "provenance.jsonl"
    records = [change(json.loads(line)) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(r) + "\n" for r in records if r))


def overwrite(setup, name):
    (setup.run_folder / name).write_text("made from some other commit")


FIRST = "arm_float32_first"
IDENTITY = {
    "header replaced after the run": (lambda s: overwrite(s, "headers/arm_float32/grid.cuh"), "the header file is not the one"),
    "program replaced after the run": (lambda s: overwrite(s, f"programs/{FIRST}.exe"), "the executable file is not the one"),
    "source replaced after the run": (lambda s: overwrite(s, f"programs/{FIRST}.cu"), "the source file is not the one"),
    "input replaced after the run": (lambda s: overwrite(s, "inputs/arm_float32.bin"), "the input file is not the one"),
    "reference replaced after the run": (lambda s: np.savez(s.run_folder / "references" / FIRST, input_sha256="x"), "the reference file is not the one"),
    "program deleted": (lambda s: (s.run_folder / f"programs/{FIRST}.exe").unlink(), "the executable file is gone"),
    "program rebuilt after the run": (lambda s: (overwrite(s, f"programs/{FIRST}.exe"), Run(s.run_folder).record("build", PROGRAMS[0], CODE)),
                                      "used another program, header or input"),
    "header regenerated, not rebuilt": (lambda s: (overwrite(s, "headers/arm_float32/grid.cuh"), Run(s.run_folder).record("prepare", PROGRAMS[0], CODE)),
                                        "built from another header"),
    "two commits": (lambda s: Run(s.run_folder).record("build", PROGRAMS[0], dict(CODE, commit="d" * 40)), "different code"),
    "built with local changes": (lambda s: Run(s.run_folder).record("build", PROGRAMS[0], dict(CODE, changed=["a.py"], changes_sha256="e" * 64)), "different code"),
    "no records, as in older runs": (lambda s: (s.run_folder / "provenance.jsonl").unlink(), "cannot be accepted: prepare a new one"),
    "empty records": (lambda s: overwrite(s, "provenance.jsonl"), "provenance record"),
    "a build not recorded": (lambda s: rewrite(s, lambda r: None if r["event"] == "build" and r["program"] == PROGRAMS[0] else r), "no build record"),
    "a record without its hashes": (lambda s: rewrite(s, lambda r: dict(r, files={})), "unreadable provenance"),
}


@pytest.mark.parametrize("change", IDENTITY)
def test_a_run_of_unknown_or_changed_files_fails(copy, change, capsys):
    damage, reason = IDENTITY[change]
    damage(copy)
    capsys.readouterr()
    assert copy.check() == 1
    out = capsys.readouterr().out
    assert reason in out and "FAIL" in out


def test_local_changes_are_reported(copy, capsys):
    code = dict(CODE, changed=["grid_codegen/x.py"], changes_sha256="e" * 64)
    rewrite(copy, lambda r: dict(r, code=code))
    assert copy.check() == 0
    assert "with local changes (eeeeeeeeeeeeeeee) in grid_codegen/x.py" in capsys.readouterr().out


def test_the_code_identity_follows_the_working_tree(tmp_path, monkeypatch):
    import subprocess
    import grid_codegen
    from test.slot_sweep.program import code_identity
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    (tmp_path / "grid_codegen").mkdir()
    (tmp_path / "grid_codegen" / "__init__.py").write_text("")
    (tmp_path / "external" / "GLASS").mkdir(parents=True)
    git("init")
    git("add", ".")
    git("commit", "-m", "one")
    monkeypatch.setattr(grid_codegen, "__file__", str(tmp_path / "grid_codegen" / "__init__.py"))
    first = code_identity()
    assert len(first["commit"]) == 40 and first["changed"]  # this file lies outside that checkout
    (tmp_path / "grid_codegen" / "__init__.py").write_text("x = 1")
    second = code_identity()
    assert "grid_codegen/__init__.py" in second["changed"] and second["changes_sha256"] != first["changes_sha256"]
    (tmp_path / "external" / "GLASS" / "a.hpp").write_text("x")
    assert code_identity()["external"]["GLASS"] != second["external"]["GLASS"]


EMPTY = {
    "no programs": lambda m: dict(m, programs={}, case_count=0),
    "no cases": lambda m: dict(m, programs={PROGRAMS[0]: dict(m["programs"][PROGRAMS[0]], cases=[])}, case_count=0),
    "case count wrong": lambda m: dict(m, case_count=3),
    "full slots only": lambda m: dict(m, slots=[BATCH]),
    "no memory checker": lambda m: dict(m, modes=["plain"]),
    "no outputs": lambda m: dict(m, programs={p: dict(s, outputs={}) for p, s in m["programs"].items()}),
    "no kernels": lambda m: dict(m, programs={p: dict(s, kernels=[], arena_kernels=[]) for p, s in m["programs"].items()}),
    "repeated case": lambda m: dict(m, programs={p: dict(s, cases=["pin/shared"] * 2) for p, s in m["programs"].items()}),
}


@pytest.mark.parametrize("change", EMPTY)
def test_an_empty_or_hollow_expected_set_fails(copy, change):
    """Even when the run directory agrees with it."""
    copy.write_matrix(EMPTY[change](json.loads(copy.matrix.read_text())))
    shutil.copyfile(copy.matrix, copy.run_folder / "matrix.json")
    assert copy.check() == 1


def test_a_run_cannot_shrink_what_is_expected(copy):
    matrix = json.loads(copy.matrix.read_text())
    small = dict(matrix, programs={PROGRAMS[0]: matrix["programs"][PROGRAMS[0]]}, case_count=2)
    (copy.run_folder / "matrix.json").write_text(json.dumps(small))
    assert copy.check() == 1
    copy.matrix.write_text("")
    assert copy.check() == 1


def test_a_run_directory_is_append_only(copy):
    with pytest.raises(FileExistsError):
        Run.create(copy.run_folder, copy.matrix)
    before = lines(copy)
    with pytest.raises(FileExistsError):
        Run(copy.run_folder).execute(PROGRAMS[0], 3, "plain")
    assert lines(copy) == before


def test_the_historical_matrix_is_complete():
    """The 718 cases of the December 21 sweep, by name."""
    matrix = json.loads(MATRIX.read_text())
    validate_matrix(matrix)
    assert len(set(case_ids(matrix))) == matrix["case_count"] == 718 and len(matrix["programs"]) == 167
    count = lambda key: sum(len(s["cases"]) for p, s in matrix["programs"].items() if p.startswith(key))
    assert [count(k) for k in ("go2/float32", "iiwa14/float32", "go2/float64", "g1/float32")] == [231, 124, 231, 132]


@pytest.fixture(scope="module")
def arm_header(tmp_path_factory):
    from test.slot_sweep.program import generate_header
    path = tmp_path_factory.mktemp("arm") / "grid.cuh"
    generate_header("iiwa14", "float32", path)
    return path.read_text()


def test_the_matrix_follows_from_the_header(arm_header):
    """A wrapper that is added, renamed or changes its outputs shows up here."""
    listed = {p: s for p, s in json.loads(MATRIX.read_text())["programs"].items() if p.startswith("iiwa14/")}
    assert make_matrix({("iiwa14", "float32"): Header(arm_header)})["programs"] == listed


def test_every_listed_operation_has_a_reference():
    from test.slot_sweep.reference import COMPOSED, REFERENCES
    for spec in json.loads(MATRIX.read_text())["programs"].values():
        assert set(COMPOSED.get(spec["operation"], (spec["operation"],))) <= set(REFERENCES)


def test_references_have_the_size_of_the_buffers(arm_header):
    from test.slot_sweep.reference import model, references
    header = Header(arm_header)
    reference, state = model("iiwa14", False), inputs("iiwa14", "float32", header)
    for name in ("integrator_with_gradient", "f_ext_gradient", "all_dynamics", "kinematics_only"):
        spec = header.spec("iiwa14", "float32", name)
        values = references(spec, state, reference)
        assert {k: v.size for k, v in values.items()} == {
            f"{c}/{b}": 8 * o["width"] for c in spec["cases"] for b, o in spec["outputs"].items()}


def test_a_base_quaternion_off_unit_norm_has_the_reference_of_the_unit_one():
    """The generated code divides by the squared norm where it reads a quaternion, so a
    caller's drifted one gives the result of the unit one, and the reference must too.

    Three kinds of drift, in both conventions: longer, shorter, and a unit quaternion
    rounded to single precision, which is what a float32 caller passes."""
    from test.slot_sweep.reference import COMPOSED, model, references
    programs = {s["operation"]: s for p, s in json.loads(MATRIX.read_text())["programs"].items()
                if p.startswith("go2/float64/") and s["operation"] not in COMPOSED}
    drifted = np.random.default_rng(22).uniform(-.8, .8, (3, 3, 19))
    quaternion = drifted[:, 0, 3:7]
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    quaternion[2] = quaternion[2].astype("f4")
    quaternion[:2] *= [[1.25], [.8]]
    unit = drifted.copy()
    unit[:, 0, 3:7] /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    assert 1e-9 < abs(np.linalg.norm(quaternion[2]) - 1) < 1e-6
    reference, moved = model("go2", True), {}
    split = lambda values: {tuple(key.rsplit("/", 1)): v for key, v in values.items()}
    for operation, spec in programs.items():
        for case in set(spec["cases"]) & {"pin/shared", "mjx/shared"}:
            one = dict(spec, cases=[case])
            try:
                check_reference(operation, one, split(references(one, drifted, reference)), references(one, unit, reference), 3)
            except Bad as miss:
                moved[operation, case] = str(miss)
    assert len(programs) == 40 and not moved, "\n".join(f"{o} {m}" for (o, _), m in sorted(moved.items()))


@pytest.mark.parametrize("operation", ["fdsva_so", "idsva_so", "inverse_dynamics_gradient", "forward_dynamics_gradient", "crba", "minv"])
def test_small_entries_cannot_be_lost_under_large_ones(arm_header, operation):
    from test.slot_sweep.reference import model, references
    header = Header(arm_header)
    spec = header.spec("iiwa14", "float32", operation)
    want = references(spec, inputs("iiwa14", "float32", header), model("iiwa14", False))
    split = lambda values: {tuple(key.rsplit("/", 1)): v.astype("f4") for key, v in values.items()}
    assert check_reference(operation, spec, split(want), want, 8) < 2 ** -23
    lost = {k: np.where(np.abs(v) <= 1.9e-3 * np.abs(v).max(axis=1, keepdims=True), 0, v) for k, v in want.items()}
    with pytest.raises(Bad, match="of the largest entry of its part"):
        check_reference(operation, spec, split(lost), want, 8)


def test_a_part_that_is_zero_must_be_zero():
    spec = dict(cases=["pin/shared"], dtype="float32", outputs={"dc_du": dict(width=4)})
    want = np.array([[1., 2, 0, 0], [2, 1, 0, 0]])
    assert check_reference("x", spec, {("pin/shared", "dc_du"): want}, {"pin/shared/dc_du": want}, 2) == 0
    with pytest.raises(Bad):
        check_reference("x", spec, {("pin/shared", "dc_du"): want + [0, 0, 0, 1e-12]}, {"pin/shared/dc_du": want}, 2)


def test_a_miss_does_not_hide_the_misses_behind_it():
    """Every case and output over the limit is named, with its worst state and how many are over."""
    from test.slot_sweep import check
    spec = dict(cases=["pin/shared", "pin/lite", "mjx/shared"], dtype="float64", outputs={"a": dict(width=3), "b": dict(width=2)})
    want = {f"{c}/{o}": np.arange(1., 4 * layout["width"] + 1).reshape(4, -1) for c in spec["cases"] for o, layout in spec["outputs"].items()}
    got = {tuple(key.rsplit("/", 1)): value.copy() for key, value in want.items()}
    assert check_reference("x", spec, got, want, 4) == 0
    got["pin/shared", "a"][2, 1] += 9e-6                      # one state; its row is [7, 8, 9]
    got["pin/lite", "b"][[0, 3], [1, 0]] += [4e-8, 7e-8]      # two states; rows [1, 2] and [7, 8]
    got["mjx/shared", "a"][:, 0] += 1e-3                      # every state; the first row [1, 2, 3] is the worst
    got["mjx/shared", "b"][1, 0] += 3e-9                      # under the limit: row [3, 4], 7.5e-10
    with pytest.raises(Bad, match="of the largest entry of its part") as found:
        check_reference("x", spec, got, want, 4)
    assert isinstance(found.value, check.Misses)
    cells = [(m["case"], m["output"], m["state"], m["entry"], m["states_over"], m["states"], m["limit"]) for m in found.value.misses]
    assert cells == [("pin/shared", "a", 2, 1, 1, 4, 1e-9), ("pin/lite", "b", 0, 1, 2, 4, 1e-9), ("mjx/shared", "a", 0, 0, 4, 4, 1e-9)]
    np.testing.assert_allclose([m["error"] for m in found.value.misses], [1e-6, 2e-8, 1e-3 / 3], rtol=1e-6)
    assert found.value.worst == max(m["error"] for m in found.value.misses)
    assert str(found.value).split("; ") == [check.describe_miss(m) for m in found.value.misses]
    assert check.describe_miss(found.value.misses[1]) == ("pin/lite/b: state 0 entry 1 differs from the reference by 2e-08 of the "
                                                         "largest entry of its part, allowed 1e-09, over it in 2 of 4 states")
    # An error that is not a number is a miss too.
    got["mjx/shared", "b"][3, 1] = np.nan
    with pytest.raises(check.Misses) as found:
        check_reference("x", spec, got, want, 4)
    assert [(m["case"], m["output"], m["state"], m["states_over"]) for m in found.value.misses][3:] == [("mjx/shared", "b", 3, 1)]
    # What makes the comparison itself meaningless still stops it at once, whatever was found before.
    for broken in ({k: v for k, v in want.items() if k != "mjx/shared/b"}, dict(want, **{"pin/lite/b": want["pin/lite/b"][:3]}),
                   dict(want, **{"pin/lite/a": want["pin/lite/a"][[0, 1, 2, 2]]})):
        with pytest.raises(Bad, match="no reference value|incomplete|the same reference") as stop:
            check_reference("x", spec, got, broken, 4)
        assert type(stop.value) is Bad


def test_a_run_lists_every_miss_and_passes_none_of_them(tmp_path, clean, capsys):
    """Both cases of both programs are wrong in one state: four failures, and no case passes."""
    setup = Setup(tmp_path)
    setup.make("wrong value", "all")
    capsys.readouterr()
    assert setup.check() == 1
    out = capsys.readouterr().out
    result = json.JSONDecoder().raw_decode(out)[0]
    assert "FAIL: 0 of 4 cases, 4 failures" in out and result["passed_cases"] == 0 and not result["passed"]
    assert [f.split(" differs")[0] for f in result["failures"]] == [
        f"{p}@4-plain: pin/{tier}/out: state 1 entry 0" for p in PROGRAMS for tier in ("shared", "lite")]
    assert all(f.endswith(f"allowed {TOLERANCE['float32']:.3g}, over it in 1 of 4 states") for f in result["failures"])
    for program in result["programs"].values():
        assert not program["passed"] and program["reference_error"] > TOLERANCE["float32"]
        assert [(m["case"], m["output"], m["state"], m["entry"], m["states_over"]) for m in program["reference_misses"]] == [
            ("pin/shared", "out", 1, 0, 1), ("pin/lite", "out", 1, 0, 1)]
        assert {m["error"] for m in program["reference_misses"]} == {program["reference_error"]}
    assert clean.check() == 0
    passing = json.JSONDecoder().raw_decode(capsys.readouterr().out)[0]["programs"].values()
    assert all(p["passed"] and p["reference_misses"] == [] and p["reference_error"] <= TOLERANCE["float32"] for p in passing)


def test_parts_follow_the_layout_of_the_outputs():
    """Against the shapes the reference writes, for a floating base."""
    outputs = {b: o for p, s in json.loads(MATRIX.read_text())["programs"].items() if p.startswith("go2/float32") for b, o in s["outputs"].items()}
    spec, nv, feet = dict(outputs=outputs), 18, 4
    place = lambda *shape: [axis.reshape(-1) for axis in np.indices(shape)]
    def same(output, *labels):
        part = parts(output, spec)
        groups = {}
        for number, label in zip(part, zip(*labels), strict=True):
            assert groups.setdefault(label, number) == number, output
        assert len(set(groups.values())) == len(groups) == part.max() + 1, output
    block, column, side, row = place(3, nv, 2, nv)
    same("dAB", block, side)
    foot, row, i, j = place(feet, 6, nv, nv)
    same("end_effector_pose_hessian", row // 3)
    half, dof, body, parameter = place(2, nv * nv, 13, 10)
    same("dY_dx", half, np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 2])[parameter])
    same("df2", place(4, nv ** 3)[0])
    same("dc_du", place(2, nv * nv)[0])
    same("x_kp1", np.arange(37) >= 19)
    same("com", np.arange(57) >= 3)
    same("osc_inertia", *(axis // 3 for axis in place(6, 6)))
    block, column, row = place(3, nv, 6)
    same("frame_acceleration_gradient", block, row // 3)
    assert part_scale(np.array([[1., -4, 2, 0]]), np.array([0, 0, 1, 1])).tolist() == [[4, 4, 2, 2]]


def test_programs_poison_everything_they_report(arm_header):
    header = Header(arm_header)
    text = source(header, header.spec("iiwa14", "float32", "fdsva_so"))
    poison = text.split("static void poison(")[1].split("\n}")[0]
    for buffer in ("d->h_df2", "d->d_df2", "d->d_idsva_so", "d->d_workspace"):
        assert f"{buffer}, 0xff" in poison


def test_selecting_programs_keeps_a_valid_matrix():
    matrix = json.loads(MATRIX.read_text())
    assert select(matrix, ["go2/float32/minv"])["case_count"] == 6
    for bad in ([], ["go2/float32/nothing"]):
        with pytest.raises(ValueError):
            select(matrix, bad)
    with pytest.raises(Bad):
        validate_matrix(dict(matrix, batch=1))


def test_the_checksum_sees_order_and_value():
    data = np.arange(8, dtype="f4")
    assert len({checksum(data.tobytes()), checksum(data[::-1].tobytes()), checksum((data + 1).tobytes())}) == 3
    assert set(TOLERANCE) == {"float32", "float64"}
