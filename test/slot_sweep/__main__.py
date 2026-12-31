"""Command line of the reduced-slot sweep.

    python -m test.slot_sweep matrix OUT.json [ROBOT/DTYPE[:op,op...] ...]   write a case matrix
    python -m test.slot_sweep select MATRIX.json OUT.json PROGRAM ...        a smaller one, for a pilot
    python -m test.slot_sweep create RUN MATRIX.json                         a new, empty run directory
    python -m test.slot_sweep prepare RUN [PROGRAM ...]                      headers, sources, references (CPU)
    python -m test.slot_sweep build RUN ARCH [PROGRAM ...]                   nvcc
    python -m test.slot_sweep run RUN [PROGRAM ...]                          GPU
    python -m test.slot_sweep check RUN MATRIX.json                          exit 0 only for a complete, clean run

``prepare`` and ``build`` record the commit, local changes and file hashes they worked
with. ``check`` verifies the files against them and prints them, so a PASS names what
was tested. ``check`` takes the matrix from outside the run directory, so a run cannot
shrink what is expected of it. The other steps may be split over several calls;
an execution that already exists is never repeated or replaced.
"""
import json
import sys
import tempfile
from pathlib import Path

from test.slot_sweep.check import check_run, describe_code, folder_name


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    command, target, *rest = argv
    if command == "check":
        if len(rest) != 1:
            print(__doc__)
            return 2
        result = check_run(target, rest[0])
        print(json.dumps(result, indent=1))
        if "code" in result:
            print("tested", describe_code(result["code"]))
            for header, digest in sorted(result["headers"].items()):
                print(f"tested header {header} {digest}")
        print(f"{'PASS' if result['passed'] else 'FAIL'}: {result.get('passed_cases', 0)} of "
              f"{result.get('expected_cases', 'unknown')} cases, {len(result['failures'])} failures")
        return 0 if result["passed"] else 1

    from test.slot_sweep import program as p
    if command == "matrix":
        headers, operations = {}, {}
        with tempfile.TemporaryDirectory() as folder:
            for item in rest:
                key, _, names = item.partition(":")
                robot, dtype = key.split("/")
                p.generate_header(robot, dtype, Path(folder) / "grid.cuh")
                headers[robot, dtype] = p.Header((Path(folder) / "grid.cuh").read_text())
                operations[robot, dtype] = names.split(",") if names else None
        matrix = p.make_matrix(headers, operations)
        Path(target).write_text(json.dumps(matrix, indent=1) + "\n")
        print(matrix["case_count"], "cases,", len(matrix["programs"]), "programs")
    elif command == "select":
        matrix = p.select(json.loads(Path(target).read_text()), rest[1:])
        Path(rest[0]).write_text(json.dumps(matrix, indent=1) + "\n")
        print(matrix["case_count"], "cases,", len(matrix["programs"]), "programs")
    elif command == "create":
        p.Run.create(target, rest[0])
    elif command in ("prepare", "build", "run"):
        run = p.Run(target)
        matrix = run.matrix
        arch = rest.pop(0) if command == "build" else None
        for name in rest or matrix["programs"]:
            if command == "prepare":
                run.prepare(name)
            elif command == "build":
                print(f"{name} built in {run.build(name, arch):.1f} s", flush=True)
            else:
                for slots in matrix["slots"]:
                    for mode in matrix["modes"]:
                        if (run.folder / "executions" / folder_name(f"{name}@{slots}-{mode}")).exists():
                            print(f"{name}@{slots}-{mode} exists, left alone")
                            continue
                        print(f"{name}@{slots}-{mode} exit {run.execute(name, slots, mode)}", flush=True)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
