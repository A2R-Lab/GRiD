"""Workspace addressing mistakes in a real kernel, compiled and run.

    python -m test.slot_sweep.mutations prepare FOLDER          CPU
    python -m test.slot_sweep.mutations build FOLDER ARCH       nvcc
    python -m test.slot_sweep.mutations run FOLDER              GPU
    python -m test.slot_sweep.mutations check FOLDER            exit 0 if the unchanged
                                                                kernel passes and no mistake does

Each mistake is one changed line of go2's ``integrator_gradient_kernel``. The
text rule refuses the first group. It cannot follow a slice into another
function, which is how the second group makes the same mistakes, so there the
sweep's checks on the device are what finds them. A state on an inner offset
lands in unused space of the block's own slice: values, guards and the memory
checker all stay clean, and only the places written differ.
"""
import json
import sys
from pathlib import Path

from grid_codegen.workspace_rules import workspace_problems
from test.slot_sweep.check import MODES, check_run, folder_name
from test.slot_sweep.program import SLOTS, Run, generate_header, select

PROGRAM = "go2/float32/integrator_gradient"
MATRIX = Path(__file__).with_name("reduced_slots_718.json")
SLOT = "grid_workspace_slot()*GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()"
INNER = "GRID_INTEGRATOR_GRADIENT_INNER_OFFSET_BYTES<T>()"
SPILL = f"d_temp_spill = reinterpret_cast<T *>(&d_workspace[{SLOT} + {INNER}]);"
RESULT = f"T *s_dAB = reinterpret_cast<T *>(&d_workspace[{SLOT} + GRID_INTEGRATOR_GRADIENT_DAB_OFFSET_BYTES<T>()]);"
RESULT_SIZE = 1944  # entries of s_dAB
_MOVED = "auto move = [](T *&slice, size_t entries) {{ slice += entries; }}; move({}, {});"
_BLOCK = "static_cast<size_t>(blockIdx.x + blockIdx.y*gridDim.x)"

REFUSED = {
    "state stride": (SPILL, SPILL.replace("grid_workspace_slot()", "k")),
    "slot applied twice": (SPILL, SPILL.replace(SLOT, f"{SLOT} + {SLOT}")),
    "aliased state on an inner offset": (SPILL, "const int state = k; " + SPILL.replace(INNER, f"state*{INNER}")),
    "typed pointer advanced by state": (RESULT, f"{RESULT} s_dAB += k*{RESULT_SIZE};"),
}
# The stride as a number: go2's in entries, checked against the header below.
STRIDE = 78624
HIDDEN = {
    "slot applied twice, in a function": (RESULT, f"{RESULT} " + _MOVED.format("s_dAB", f"{_BLOCK}*{STRIDE}")),
    "state on an inner offset, in a function": (SPILL, SPILL.replace(f" + {INNER}", "") + " " + _MOVED.format("d_temp_spill", f"k*{INNER}/sizeof(T)")),
    "typed pointer advanced by state, in a function": (RESULT, f"{RESULT} " + _MOVED.format("s_dAB", f"k*{RESULT_SIZE}")),
}
UNCHANGED = "unchanged"


def mutate(header, name):
    if name == UNCHANGED:
        return header
    old, new = (REFUSED | HIDDEN)[name]
    if old not in header:
        raise ValueError(f"{name}: the line to change is not in the header")
    return header.replace(old, new, 1)


def _run(folder, name):
    return Run(Path(folder) / name.replace(" ", "_").replace(",", ""))


def main(argv):
    if len(argv) != (3 if argv[:1] == ["build"] else 2) or argv[0] not in ("prepare", "build", "run", "check"):
        print(__doc__)
        return 2
    command, folder = argv[0], Path(argv[1])
    matrix, names = folder / "matrix.json", [UNCHANGED, *REFUSED, *HIDDEN]
    if command == "prepare":
        folder.mkdir(parents=True)
        matrix.write_text(json.dumps(select(json.loads(MATRIX.read_text()), [PROGRAM])))
        generate_header("go2", "float32", folder / "grid.cuh")
        header = (folder / "grid.cuh").read_text()
        sizes = {}
        for part in ("GRAD_WORKSPACE", "SO_WORKSPACE", "FDSVA_SO_SPILL"):
            sizes[part] = int(header.split(f"GRID_{part}_BYTES_PER_TIMESTEP() {{ return sizeof(T) * static_cast<size_t>(")[1].split(")")[0])
        if sum(sizes.values()) != STRIDE:
            raise ValueError(f"the workspace stride is now {sizes}")
        for name in names:
            run = Run.create(_run(folder, name).folder, matrix)
            place = run.folder / "headers" / "go2_float32"
            place.mkdir()
            (place / "grid.cuh").write_text(mutate(header, name))
            run.prepare(PROGRAM)
        return 0
    if command == "check":
        good = True
        for name in names:
            run = _run(folder, name)
            text = workspace_problems((run.folder / "headers" / "go2_float32" / "grid.cuh").read_text())
            result = check_run(run.folder, matrix)
            print(f"{name}: text rule {'refuses' if text else 'accepts'}, sweep {'accepts' if result['passed'] else 'refuses'}")
            print("".join(f"    {failure}\n" for failure in result["failures"]), end="")
            good &= result["passed"] == (name == UNCHANGED) and bool(text) == (name in REFUSED)
            # A run that is not there proves nothing.
            good &= not any("not executed" in failure or "no ledger" in failure for failure in result["failures"])
        print("PASS" if good else "FAIL")
        return 0 if good else 1
    for name in names:
        run = _run(folder, name)
        if command == "build":
            print(f"{name} built in {run.build(PROGRAM, argv[2]):.1f} s", flush=True)
            continue
        for slots in SLOTS:
            for mode in MODES:
                if not (run.folder / "executions" / folder_name(f"{PROGRAM}@{slots}-{mode}")).exists():
                    print(f"{name}@{slots}-{mode} exit {run.execute(PROGRAM, slots, mode)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
