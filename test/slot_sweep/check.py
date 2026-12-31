"""Decide whether a reduced-slot sweep passed, from its files alone.

A sweep runs every case of a matrix with one workspace slot per state and with
fewer, plainly and under the memory checker. :func:`check_run` compares the run
directory with a matrix file kept outside it. It passes only if the executed set
is exactly the expected one and every execution shows what a correct run must
show: a clean exit, an accepted kernel launch per case, the requested slot count,
an explicit ``ERROR SUMMARY: 0 errors``, complete finite outputs written after
the launch, untouched guards around the arena, the same places written in every
slice of it, agreement with the numpy reference, and the same bits at every slot
count. The header, source, input, reference and program files must still be the
ones recorded in ``provenance.jsonl`` when they were made, all from one commit,
and the ones that ran. The result names that commit and those files. Nothing is inferred from silence: an absent line, file or value is a
failure.

A program with an output further from the reference than allowed fails with all of its
cases, as it does for any other failure. The result lists every such case and output, with
its worst state and the number of states over the limit, and not only the first one met:
a miss that is known must not cover a new one behind it. There is no list of expected
misses here, and no case of a failing program counts as passed.

A run directory is append-only. Each execution has a directory of its own, is
announced and closed in ``ledger.jsonl``, and carries a random token that the
program must repeat, so an old or copied file cannot stand in for a new one.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from test.cuda_equivalents.sanitizer import ERROR_EXIT_CODE, MEMCHECK_PADDING, clean_summary

SCHEMA = 1
MODES = ("plain", "memcheck")
TOKEN_BYTES = 32
# Error allowed against the numpy reference, per state and per part of an output (see
# :func:`parts`), relative to the largest reference entry of that part.
#
# float32: a kernel that chains n rounded operations returns every entry to within about
# n * 2**-24 of the size of the numbers it adds up, and the largest entry of the part stands
# for that size. Two passes over a chain of ten joints with some fifty operations each make
# n = 1000. Nothing here allows for a badly conditioned solve: a kernel that loses more
# digits in one fails, and someone has to look at it.
# float64: far above what rounding explains, and still far below any entry that matters.
TOLERANCE = {"float32": 1000 * 2.0 ** -24, "float64": 1e-9}


class Bad(Exception):
    """One reason why a run cannot be accepted."""


class Misses(Bad):
    """Outputs further from the reference than allowed: every one of a program, not the first.

    ``misses`` has one record per case and output, ``worst`` is the largest error of the
    program, as :func:`check_reference` returns it for a program without a miss."""

    def __init__(self, misses, worst):
        super().__init__("; ".join(describe_miss(miss) for miss in misses))
        self.misses, self.worst = misses, worst


def describe_miss(miss):
    return (f"{miss['case']}/{miss['output']}: state {miss['state']} entry {miss['entry']} differs from the reference by "
            f"{miss['error']:.3g} of the largest entry of its part, allowed {miss['limit']:.3g}, "
            f"over it in {miss['states_over']} of {miss['states']} states")


def need(condition, message):
    if not condition:
        raise Bad(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def execution_ids(matrix):
    return [f"{program}@{slots}-{mode}" for program in matrix["programs"]
            for slots in matrix["slots"] for mode in matrix["modes"]]


def case_ids(matrix):
    return [f"{program}/{case}" for program, spec in matrix["programs"].items() for case in spec["cases"]]


def validate_matrix(matrix):
    """The expected set itself must be worth running."""
    need(isinstance(matrix, dict) and matrix.get("schema") == SCHEMA, "matrix: unknown schema")
    batch, slots, programs = matrix.get("batch"), matrix.get("slots"), matrix.get("programs")
    need(isinstance(batch, int) and batch > 1, "matrix: the batch must hold several states")
    need(isinstance(slots, list) and len(set(slots)) == len(slots) and slots[:1] == [batch]
         and any(s < batch for s in slots) and all(isinstance(s, int) and 1 <= s <= batch for s in slots),
         "matrix: slot counts must start with one per state and include a smaller count")
    need(tuple(matrix.get("modes", ())) == MODES, f"matrix: modes must be {MODES}")
    need(isinstance(programs, dict) and programs, "matrix: the expected case set is empty")
    for name, spec in programs.items():
        need(name == f"{spec.get('robot')}/{spec.get('dtype')}/{spec.get('operation')}", f"matrix: {name}: misnamed program")
        need(spec["dtype"] in TOLERANCE, f"matrix: {name}: unknown precision")
        cases = spec.get("cases")
        need(isinstance(cases, list) and cases and len(set(cases)) == len(cases), f"matrix: {name}: no cases, or repeated ones")
        need(isinstance(spec.get("outputs"), dict) and spec["outputs"]
             and all(0 < o["width"] <= o["pitch"] and o["pitch"] * batch <= o["elements"] for o in spec["outputs"].values()),
             f"matrix: {name}: no outputs, or an output that does not hold every state")
        need(spec.get("kernels") and set(spec.get("arena_kernels", ())) <= set(spec["kernels"]),
             f"matrix: {name}: no kernels, or an unlisted arena kernel")
    count = matrix.get("case_count")
    need(count == len(case_ids(matrix)), f"matrix: {count} cases declared, {len(case_ids(matrix))} listed")


def checksum(data):
    """The program's own running checksum of one output (32-bit words)."""
    words = np.frombuffer(data, "<u4").astype(np.uint64)
    with np.errstate(over="ignore"):
        first = int(words.sum(dtype=np.uint64))
        second = int((words * np.arange(1, words.size + 1, dtype=np.uint64)).sum(dtype=np.uint64))
    return f"{first:016x}{second:016x}"


# ── one execution ────────────────────────────────────────────────────────────

_LAUNCH = re.compile(r"LAUNCH (\S+) grid=(\d+),(\d+),(\d+) threads=(\d+),(\d+),(\d+) error=(\d+)")
_ARENA = re.compile(r"ARENA slices=(\d+) written=(\d+) footprint=([0-9a-f]{16}) same=([01])")
_OUTPUT = re.compile(r"OUTPUT (\w+) elements=(\d+) checksum=([0-9a-f]{32})")


def parse_stdout(text, token, slots, spec, mode):
    """``({case: [(output, elements, checksum)]} in file order, {case: arena footprint})``.

    Every line must be one the program is specified to print. A skip message, a
    CUDA error or anything else unexpected is a failure."""
    need(text.endswith("\n"), "stdout ends in the middle of a line")
    lines = text.splitlines()
    need(lines and lines[0] == f"BEGIN {token}", "stdout does not open with this execution's token")
    need(re.fullmatch(rf"END {token} cases={len(spec['cases'])} slots=\d+", lines[-1]) is not None,
         "stdout does not close with this execution's token and case count")
    ran = int(lines[-1].rsplit("=", 1)[1])
    need(ran == slots, f"ran with {ran} workspace slots, not {slots}")
    cases, launches, guards, footprints = {}, {}, {}, {}
    current = None
    for line in lines[1:-1]:
        if line.startswith("CASE "):
            current = line[5:]
            need(current not in cases, f"case {current} was run twice")
            cases[current], launches[current] = [], []
        elif current is not None and (match := _LAUNCH.fullmatch(line)):
            launches[current].append((match[1], [int(x) for x in match.groups()[1:4]], int(match[8])))
        elif current is not None and line.startswith("GUARD ") and current not in guards:
            guards[current] = line[6:]
        elif current is not None and (match := _ARENA.fullmatch(line)) and current not in footprints:
            footprints[current] = match.groups()
        elif current is not None and (match := _OUTPUT.fullmatch(line)):
            cases[current].append((match[1], int(match[2]), match[3]))
        else:
            raise Bad(f"unexpected line in stdout: {line[:160]!r}")
    need(list(cases) == spec["cases"], f"cases run {list(cases)}, expected {spec['cases']}")
    for case, seen in launches.items():
        # A plain run gives the arena guards, a checked one leaves it to the checker's padding.
        wanted = "0" if mode == "plain" else "none"
        need(guards.get(case) == wanted, f"{case}: {guards.get(case)} bytes changed around the workspace arena, expected {wanted}")
        need(case in footprints, f"{case}: no account of the arena")
        slices, written, _, same = footprints[case]
        need(slices == str(slots) if spec["arena_kernels"] else written == "0",
             f"{case}: the arena shows {slices} slices and {written} words written")
        need(same == "1", f"{case}: the states wrote to different places inside their slices")
        names = {}
        for symbol, grid, error in seen:
            need(error == 0, f"{case}: launching {symbol} returned CUDA error {error}")
            # Itanium mangling writes the identifier after its length.
            name = [k for k in spec["kernels"] if re.search(rf"(?<!\d){len(k)}{k}(?!\w*_kernel)", symbol)]
            need(len(name) == 1, f"{case}: unexpected kernel {symbol}")
            blocks = grid[0] * grid[1] * grid[2]
            need(blocks >= 1, f"{case}: {name[0]} ran no block")
            if name[0] in spec["arena_kernels"]:
                need(blocks <= slots, f"{case}: {name[0]} ran {blocks} blocks on {slots} workspace slots")
            names[name[0]] = blocks
        need(set(names) == set(spec["kernels"]),
             f"{case}: no launch of {sorted(set(spec['kernels']) - set(names))}")
        wanted = [(b, o["elements"]) for b, o in spec["outputs"].items()]
        need([(b, n) for b, n, _ in cases[case]] == wanted, f"{case}: outputs {[(b, n) for b, n, _ in cases[case]]}, expected {wanted}")
    return cases, {case: seen[1:3] for case, seen in footprints.items()}


def check_sanitizer_log(text):
    summaries = re.findall(r"^=+ (ERROR SUMMARY: .*)$", text, re.M)
    need(summaries, "the memory checker's log has no ERROR SUMMARY line")
    need(summaries == [clean_summary()], f"the memory checker reports {summaries}")


def read_outputs(path, token, cases, spec, batch):
    """``{(case, output): [state][entry]}``, after checking length, checksum and freshness.

    A buffer may be wider than what a state writes (``pitch`` over ``width``, or
    entries behind the last state). Those must still hold the poison, or be zero."""
    dtype = spec["dtype"]
    data = Path(path).read_bytes()
    size = np.dtype(dtype).itemsize
    total = TOKEN_BYTES + size * sum(n for outs in cases.values() for _, n, _ in outs)
    need(len(data) == total, f"output file has {len(data)} bytes, expected {total}")
    need(data[:TOKEN_BYTES] == token.encode(), "output file does not carry this execution's token")
    values, at = {}, TOKEN_BYTES
    for case, outs in cases.items():
        for name, elements, digest in outs:
            raw = data[at:at + size * elements]
            at += len(raw)
            need(checksum(raw) == digest, f"{case} {name}: bytes differ from what the program wrote")
            layout = spec["outputs"][name]
            written = np.zeros(elements, bool)
            written[:batch * layout["pitch"]].reshape(batch, -1)[:, :layout["width"]] = True
            array = np.frombuffer(raw, dtype)
            bad = int(np.count_nonzero(~np.isfinite(array[written])))
            # The buffers hold NaN before the launch, so this also finds stale entries.
            need(bad == 0, f"{case} {name}: {bad} of {written.sum()} values are not finite (never written, or wrong)")
            rest = np.frombuffer(raw, np.uint8).reshape(elements, size)[~written]
            need(((rest == 0xff).all(axis=1) | (rest == 0).all(axis=1)).all(), f"{case} {name}: entries outside the states' rows were written")
            values[case, name] = array[written].reshape(batch, -1)
    return values


def check_execution(folder, start, finish, spec, slots, mode, batch):
    need(finish["returncode"] == 0, f"exit status {finish['returncode']}")
    argv = start["argv"]
    options = argv[1:argv.index("--log-file")] if "--log-file" in argv else []
    given = dict(zip(options[::2], options[1::2]))
    if mode == "memcheck":
        need(given.get("--tool") == "memcheck" and given.get("--padding") == str(MEMCHECK_PADDING)
             and str(ERROR_EXIT_CODE) in given.values(), f"the memory checker ran with other options: {argv}")
    else:
        need("--tool" not in argv, "a plain execution ran under the memory checker")
    names = ["stdout.log", "stderr.log", "output.bin"] + (["sanitizer.log"] if mode == "memcheck" else [])
    need(set(finish["files"]) == set(names) and sorted(p.name for p in folder.iterdir()) == sorted(names),
         f"files present {sorted(p.name for p in folder.iterdir())}, recorded {sorted(finish['files'])}, expected {sorted(names)}")
    for name in names:
        need(sha256(folder / name) == finish["files"][name], f"{name} changed after the execution")
    cases, footprints = parse_stdout((folder / "stdout.log").read_text(), start["token"], slots, spec, mode)
    if mode == "memcheck":
        check_sanitizer_log((folder / "sanitizer.log").read_text())
    return footprints, read_outputs(folder / "output.bin", start["token"], cases, spec, batch)


def parts(output, spec):
    """A part number for each entry of one state's ``output``.

    Entries of different units, or of different derivative blocks, have no common scale: an
    error in the small ones would hide under the large ones. A part is not cut into columns,
    because a column that is zero by cancellation holds nothing but rounding of the others."""
    width = spec["outputs"][output]["width"]
    at = np.arange(width)
    equal = lambda count: at * count // max(width, 1)
    linear = at % 6 // 3  # two kinds of rows: three angular, three linear, or the reverse
    inertial = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 2])[at % 10]  # mass, first moment, inertia
    if output in ("dc_du", "df_du"):  # d/dq, d/dv
        return equal(2)
    if output in ("idsva_so", "df2"):
        return equal(4)
    if output in ("Y", "dqdd_dpi", "ke_regressor", "pe_regressor"):
        return inertial
    if output == "dY_dx":
        return 3 * equal(2) + inertial
    if output == "dAB":  # columns d/dq, d/dv, d/du of rows q, v
        nv = round((width / 6) ** .5)
        return 2 * equal(3) + at // nv % 2
    if output == "x_kp1":
        return (at >= (width + 1) // 2).astype(int)
    if output == "com":  # the position, then its Jacobian
        return (at >= 3).astype(int)
    if output == "ccrba":  # the matrix, then the momentum
        return linear + 2 * (at >= width - 6)
    if output == "osc_inertia":
        return 2 * (at // 6 % 6 // 3) + linear
    if output == "frame_velocity_gradient":
        return 2 * equal(2) + linear
    if output == "frame_acceleration_gradient":
        return 2 * equal(3) + linear
    if output == "end_effector_pose_hessian":
        nv = width // spec["outputs"]["end_effector_pose_gradient"]["width"]
        return at // nv ** 2 % 6 // 3
    if output in ("end_effector_pose", "end_effector_pose_gradient", "eePose", "eePoseGrad", "frame_jacobian", "frame_jacobian_dot",
                  "frame_velocity", "frame_acceleration", "cmm_time_variation", "dccrba"):
        return linear
    return np.zeros(width, int)


def part_scale(want, part):
    """The largest entry of its part, for each entry of each state."""
    largest = np.zeros((len(want), int(part.max(initial=0)) + 1))
    for row, entries in zip(largest, np.abs(want)):
        np.maximum.at(row, part, entries)
    return largest[:, part]


def check_reference(name, spec, values, reference, batch):
    """Every output of every case against the numpy reference, state by state.

    Returns the largest error as a share of the size of its part. An output over the limit
    does not end the comparison: the others are still compared, and :class:`Misses` then
    names each one with its worst state, so that a miss cannot hide another behind it. A
    reference that is absent, incomplete or the same for two states is refused at once."""
    worst, misses, limit = 0.0, [], TOLERANCE[spec["dtype"]]
    for case in spec["cases"]:
        for output, layout in spec["outputs"].items():
            key = f"{case}/{output}"
            need(key in reference, f"{key}: no reference value")
            want = np.asarray(reference[key], np.float64)
            need(want.shape == (batch, layout["width"]) and np.isfinite(want).all(),
                 f"{key}: the reference is incomplete ({want.shape})")
            need(len({row.tobytes() for row in want}) == batch or want.shape[1] == 0 or not _depends_on_state(want),
                 f"{key}: two states have the same reference, so a mix-up would not show")
            got = values[case, output].astype(np.float64)
            wrong = np.abs(got - want)
            scale = part_scale(want, parts(output, spec))
            # A part that is zero in the reference must be zero, and what is not a number is not zero.
            error = np.divide(wrong, scale, out=np.where(wrong == 0, 0.0, np.inf), where=scale > 0)
            state, entry = np.unravel_index(int(error.argmax()), error.shape)
            worst = max(worst, float(error.max()))
            # "Not within" rather than "over": an error that is not a number is a miss.
            over = int(np.count_nonzero(~(error.max(axis=1) <= limit)))
            if over:
                misses.append(dict(case=case, output=output, state=int(state), entry=int(entry), error=float(error.max()),
                                   limit=limit, states_over=over, states=batch))
    if misses:
        raise Misses(misses, worst)
    return worst


def _depends_on_state(want):
    return bool(np.ptp(want, axis=0).any())


# ── the whole run ────────────────────────────────────────────────────────────

def read_ledger(path):
    """``(starts, finishes)`` by execution. A torn or foreign line is a failure."""
    need(path.is_file(), "no ledger")
    text = path.read_text()
    need(text.endswith("\n"), "the ledger ends in the middle of a record")
    starts, finishes, tokens = {}, {}, set()
    for line in text.splitlines():
        try:
            record = json.loads(line)
            event, execution, token = record["event"], record["execution"], record["token"]
        except (ValueError, KeyError, TypeError):
            raise Bad(f"unreadable ledger record {line[:120]!r}") from None
        need(event in ("start", "finish"), f"unknown ledger event {event!r}")
        side = starts if event == "start" else finishes
        need(execution not in side, f"{execution}: executed more than once")
        if event == "start":
            need(isinstance(token, str) and len(token) == TOKEN_BYTES and token not in tokens, f"{execution}: token reused")
            tokens.add(token)
        else:
            need(execution in starts and starts[execution]["token"] == token, f"{execution}: finished without its start")
        side[execution] = record
    return starts, finishes


def folder_name(execution):
    return execution.replace("/", "_")


# What a program is made of. Preparation writes the first group, the compiler reads it.
PREPARED = ("header", "input", "source", "reference")
BUILT = ("header", "source", "executable")


def program_files(run, name, spec):
    run, robot = Path(run), f"{spec['robot']}_{spec['dtype']}"
    return dict(header=run / "headers" / robot / "grid.cuh", input=run / "inputs" / f"{robot}.bin",
                source=run / "programs" / f"{folder_name(name)}.cu", reference=run / "references" / f"{folder_name(name)}.npz",
                executable=run / "programs" / f"{folder_name(name)}.exe")


def read_provenance(path):
    """The latest ``prepare`` and ``build`` record of every program, and the one commit they share."""
    need(path.is_file(), "the run has no provenance.jsonl, so nothing says which commit and which header and program files it tested. "
                         "Runs made before these records existed cannot be accepted: prepare a new one")
    text = path.read_text()
    need(text.endswith("\n"), "the provenance record is empty or ends in the middle of a line")
    records, codes = {}, {}
    for line in text.splitlines():
        try:
            record = json.loads(line)
            event, program, code, files = record["event"], record["program"], record["code"], record["files"]
            kinds = {"prepare": PREPARED, "build": BUILT}[event]
            complete = set(files) == set(kinds) and re.fullmatch(r"[0-9a-f]{40}", code["commit"]) and {"changed", "changes_sha256", "external"} <= set(code)
        except (ValueError, KeyError, TypeError):
            complete = False
        need(complete, f"unreadable provenance record {line[:120]!r}")
        records[program, event] = record
    for record in records.values():
        codes[json.dumps(record["code"], sort_keys=True)] = record["code"]
    need(len(codes) == 1, "programs were prepared or built from different code: "
                          + "; ".join(sorted(describe_code(code) for code in codes.values())))
    return records, next(iter(codes.values()))


def describe_code(code):
    external = ", ".join(f"{name} {digest[:16]}" for name, digest in sorted(code["external"].items()))
    changes = f"with local changes ({code['changes_sha256'][:16]}) in {', '.join(code['changed'])}" if code["changed"] else "without local changes"
    return f"commit {code['commit']} {changes}; submodule contents {external}"


def check_files(run, name, spec, records):
    """The files a program has now are those it was prepared, built and run with. Returns their hashes."""
    for event in ("prepare", "build"):
        need((name, event) in records, f"{name}: no {event} record")
    prepared, built = records[name, "prepare"]["files"], records[name, "build"]["files"]
    for kind in set(PREPARED) & set(BUILT):
        need(prepared[kind] == built[kind], f"{name}: built from another {kind} than the one prepared")
    recorded = {**prepared, **built}
    for kind, path in program_files(run, name, spec).items():
        need(path.is_file(), f"{name}: the {kind} file is gone")
        need(sha256(path) == recorded[kind], f"{name}: the {kind} file is not the one that was {'built' if kind == 'executable' else 'prepared'}")
    return recorded


def check_run(run, matrix_path):
    """``{"passed": bool, "failures": [...], "programs": {...}}`` for one run."""
    run, failures, programs = Path(run), [], {}
    result = dict(passed=False, failures=failures, programs=programs, run=str(run), matrix=str(matrix_path))
    try:
        matrix = json.loads(Path(matrix_path).read_text())
        validate_matrix(matrix)
        result["matrix_sha256"] = sha256(matrix_path)
        need((run / "matrix.json").is_file() and sha256(run / "matrix.json") == result["matrix_sha256"],
             "the run was made for another matrix")
        records, result["code"] = read_provenance(run / "provenance.jsonl")
        result["headers"] = {}
        starts, finishes = read_ledger(run / "ledger.jsonl")
        expected = execution_ids(matrix)
        for kind, names in (("missing", sorted(set(expected) - set(starts))),
                            ("unexpected", sorted(set(starts) - set(expected))),
                            ("unfinished", sorted(set(starts) - set(finishes)))):
            if names:
                failures.append(f"{len(names)} {kind} executions, first {names[0]}")
        folders = {p.name for p in (run / "executions").iterdir()} if (run / "executions").is_dir() else set()
        stray = folders - {folder_name(e) for e in starts}
        if stray:
            failures.append(f"output folders that no execution owns: {sorted(stray)[:3]}")
    except (Bad, OSError, ValueError, KeyError, TypeError) as error:
        failures.append(str(error) or repr(error))
        return result
    batch = matrix["batch"]
    for name, spec in matrix["programs"].items():
        baseline, problems, worst, misses, files = None, [], None, [], {}
        identity = set()
        try:
            files = check_files(run, name, spec, records)
            result["headers"][f"{spec['robot']}/{spec['dtype']}"] = files["header"]
        except (Bad, OSError) as error:
            problems.append(str(error))
        for slots in matrix["slots"]:
            for mode in matrix["modes"]:
                execution = f"{name}@{slots}-{mode}"
                if execution not in finishes:
                    problems.append(f"{execution}: not executed")
                    continue
                try:
                    start = starts[execution]
                    identity.add((start["executable_sha256"], start["header_sha256"], start["input_sha256"]))
                    footprints, values = check_execution(run / "executions" / folder_name(execution), start,
                                                         finishes[execution], spec, slots, mode, batch)
                    if baseline is None:
                        need(slots == batch and mode == "plain", "no full-slot plain run to compare with")
                        baseline, places = values, footprints
                        source = run / "references" / (folder_name(name) + ".npz")
                        need(source.is_file(), "no reference file")
                        with np.load(source) as reference:
                            need(str(reference["input_sha256"]) == start["input_sha256"],
                                 "the reference was computed for other inputs")
                            try:
                                worst = check_reference(name, spec, values, reference, batch)
                            except Misses as found:  # one failure for each, and the program fails
                                worst, misses = found.worst, found.misses
                                problems += [f"{execution}: {describe_miss(miss)}" for miss in misses]
                    else:
                        need(footprints == places, "the arena was written in other places than in the full-slot run")
                        for key, value in values.items():
                            need(value.tobytes() == baseline[key].tobytes(),
                                 f"{'/'.join(key)}: differs from the full-slot run in "
                                 f"{int(np.count_nonzero(value != baseline[key]))} of {value.size} values")
                except (Bad, OSError, ValueError, KeyError, TypeError) as error:
                    problems.append(f"{execution}: {error}")
        if len(identity) > 1:
            problems.append(f"{name}: executions used different programs, headers or inputs")
        elif files and identity and identity != {(files["executable"], files["header"], files["input"])}:
            problems.append(f"{name}: the executions used another program, header or input than the recorded one")
        programs[name] = dict(cases=len(spec["cases"]), passed=not problems, reference_error=worst, reference_misses=misses,
                              executable_sha256=files.get("executable"))
        failures += problems
    result["passed_cases"] = sum(p["cases"] for p in programs.values() if p["passed"])
    result["expected_cases"] = matrix["case_count"]
    result["passed"] = not failures and result["passed_cases"] == matrix["case_count"] > 0
    return result
