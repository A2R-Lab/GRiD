"""Compare a memory report with what compiled code really allocates.

The observations never come from the estimator. A preloaded recorder
(``memory_trace.cpp``) reports every driver allocation of a process that uses a compiled
handle. ``memory_probe.cu`` compiles the generated constructors against counting
allocators, which reads the compiled sizes at capacities nobody wants to allocate.

``python -m test.python_wrappers.memory_trace handle <robot> <selection> <dtype> <backend> <out.json>``
runs one handle under the recorder. ``... slots <robot> <selection> <dtype> <out.json> <slab limit or -> [capacity]``
reads back the workspace slot counts one handle chooses under the caller's slot setting.
"""
from __future__ import annotations

import bisect
import ctypes
import difflib
import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROBOTS = {"iiwa14": False, "go2": True, "g1": True}
SELECTIONS = {"default": None, "restricted": ["inverse_dynamics", "forward_dynamics"]}
CAPACITY = 7     # odd, so no tail batch or slot count divides it
SETTING = "GRID_WORKSPACE_TIMESTEP_SLOTS"


def options(robot, selection, dtype, **more):
    return dict(floating_base=ROBOTS[robot], algorithm_list=SELECTIONS[selection], dtype=dtype, **{"max_batch_size": CAPACITY, **more})


def read_events(text):
    """Allocations still held at the end of ``text`` as ``{kind: [bytes, ...]}``, and those released in it."""
    held, released = [], []
    for line in text.splitlines():
        kind, size, address = line.split()[:3]
        if kind.endswith("_free"):
            match = next((h for h in reversed(held) if h[2] == address and h[0] == kind[:-5]), None)
            if match is not None:
                held.remove(match)
            released.append((kind[:-5], match and match[1]))
        else:
            held.append((kind, int(size), address))
    live = {kind: [h[1] for h in held if h[0] == kind] for kind in ("device", "pinned", "pageable", "other")}
    return live, released


def expected_allocations(context):
    """What one context of a report claims, by kind and in allocation order."""
    host = context["host"]["staging"]
    return {"device": context["device"]["tables"] + context["device"]["arena"],
            "pinned": [i for i in host if i["storage"] == "host"],
            "pageable": [i for i in host if i["storage"] == "zero"], "other": []}


def differences(claimed, observed):
    """Every disagreement between reported items and observed sizes, by name. Empty when they reconcile."""
    out = []
    for kind, items in claimed.items():
        want, got = [i["bytes"] for i in items], observed[kind]
        for op, a, b, c, d in difflib.SequenceMatcher(None, want, got, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            for k in range(max(b - a, d - c)):
                name = items[a + k]["name"] if a + k < b else None
                size = got[c + k] if c + k < d else None
                if name is None:
                    out.append(f"{kind}: {size} bytes allocated but not reported")
                elif size is None:
                    out.append(f"{kind}: {name} reported with {want[a + k]} bytes but not allocated")
                else:
                    out.append(f"{kind}: {name} reported with {want[a + k]} bytes, allocated {size}")
    return out


def handle_differences(generated, record):
    """Reconcile a report with one ``run_handle`` record. Returns ``{stage: [disagreement, ...]}``."""
    from grid_rbd import _memory

    found = {}
    if record["backend"] != "numpy":
        report = _memory._report(generated, CAPACITY, backend=record["backend"])
        device = report["contexts"][0]["device"]
        claimed = (device["arena_slab_bytes"],) * 2
        observed = (record["slab_bytes"], record["slab_used"])
        found["slab"] = [] if claimed == observed else [f"slab reported with {claimed[0]} bytes, sized and used {observed}"]
        # The framework allocates its own arrays in between, so the tables need only appear in order.
        sizes = iter(read_events(record["first_call"])[0]["device"])
        found["tables"] = [f"{t['name']} not allocated" for t in device["tables"] if t["bytes"] not in sizes]
        return found
    report = _memory._report(generated, CAPACITY, extra_contexts=(1, 3, 8))
    default, *extra = report["contexts"]
    nothing = {kind: [] for kind in ("device", "pinned", "pageable", "other")}
    found["register"] = differences(nothing, read_events(record["register"])[0])
    found["default"] = differences(expected_allocations(default), read_events(record["default"])[0])
    if record["profile"]["arena_bytes"] != default["device"]["arena_slab_bytes"]:
        found["default"].append(f"the library counts {record['profile']['arena_bytes']} aligned arena bytes")
    live, released = read_events(record["tail_calls"])
    found["tail_calls"] = differences(nothing, live) + [f"released {r}" for r in released]
    for slots, context in zip((1, 3, 8), extra):
        seen = record["extra"][str(slots)]
        opened, _ = read_events(seen["opened"])
        found[f"context_{slots}"] = differences(expected_allocations(context), opened)
        if seen["arena_bytes"] != context["device"]["arena_slab_bytes"] or seen["workspace_slots"] != min(slots, CAPACITY):
            found[f"context_{slots}"].append(f"the library counts {seen['arena_bytes']} bytes at {seen['workspace_slots']} slots")
        left, _ = read_events(seen["opened"] + seen["closed"])
        found[f"context_{slots}_closed"] = differences(nothing, left)
    by_call = {"plant_step_hessian": [i for i in report["lazy"] if i["lifetime"] == "context"],
               "fk_batched": [i for i in report["lazy"] if i["lifetime"] == "process"], "world_wrench_hessian": []}
    for call, text in record["lazy"].items():
        live, released = read_events(text)
        found[call] = differences({**nothing, "device": by_call[call]}, live)
        if call == "world_wrench_hessian":     # freed before the call returns, sized by its three states
            bound = next(i["bytes"] for i in report["lazy"] if i["name"] == "grid_rbd_world_wrench_hessian.d_H")
            if [r[1] for r in released] != [bound * 3 // CAPACITY]:
                found[call].append(f"call buffers {released}, bound {bound}")
    return found


def build_recorder(folder):
    """Compile the preloaded recorder with the CUPTI package that PyTorch installs."""
    spec = find_spec("nvidia.cuda_cupti")
    if spec is None:
        raise RuntimeError("the allocation recorder needs the CUPTI package that the PyTorch wheel installs")
    root = Path(next(iter(spec.submodule_search_locations)))
    library, = (root / "lib").glob("libcupti.so.*[0-9]")
    from grid_rbd._compile import find_nvcc
    toolkit = Path(find_nvcc()).resolve().parent.parent / "include"
    out = Path(folder) / "memory_trace.so"
    subprocess.run(["g++", "-std=c++17", "-fPIC", "-shared", f"-I{root / 'include'}", f"-I{toolkit}",
                    str(HERE / "memory_trace.cpp"), "-o", str(out), str(library), f"-Wl,-rpath,{library.parent}"], check=True)
    return out


# A helper may have to build its robot first. From an empty cache, beside other builds, Go2 alone
# took more than ten minutes; the limit only stops a process that hangs.
HELPER_LIMIT_S = 3600


def run_handle(recorder, robot, selection, dtype, backend, out):
    """Use one compiled handle in a fresh process under the recorder and return its observations."""
    env = dict(os.environ, LD_PRELOAD=str(recorder), XLA_PYTHON_CLIENT_PREALLOCATE="false")
    env.pop("GRID_WORKSPACE_TIMESTEP_SLOTS", None)
    subprocess.run([sys.executable, "-W", "ignore", "-m", "test.python_wrappers.memory_trace", "handle", robot, selection, dtype,
                    backend, str(out)], check=True, env=env, cwd=HERE.parents[1], timeout=HELPER_LIMIT_S)
    return json.loads(Path(out).read_text())


def build_probe(folder, robot, selection, dtype):
    """Compile the generated constructors of one registration against counting allocators."""
    import grid_rbd
    from grid_assets import robot_urdf
    from grid_codegen.nvcc_flags import kernel_flags
    from grid_rbd._compile import find_nvcc, generate_grid_cuh
    from test.cuda_equivalents.command_cache import cached_nvcc_run

    folder, urdf = Path(folder), robot_urdf(robot)
    plan = grid_rbd.warm_robot(robot, str(urdf), plan_only="options", **options(robot, selection, dtype, cuda_arch=120))
    generate_grid_cuh(Path(urdf), plan["code_options"], folder / "grid.cuh")
    program = folder / "memory_probe"
    done = cached_nvcc_run([find_nvcc(), *kernel_flags(), "-arch=sm_120", f"-DPROBE_T={'double' if dtype == 'float64' else 'float'}",
                            "-I", str(folder), "-o", str(program), str(HERE / "memory_probe.cu")],
                           cwd=folder, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-4000:]
    return program


def run_slots(robot, selection, dtype, out, setting=None, slab_limit=None, capacity=CAPACITY):
    """Slot counts of one compiled handle in a fresh process whose slot setting is ``setting`` (None: not set).

    With ``slab_limit`` the default context first goes through the real ``install_device_pool``, with PyTorch
    as the framework and an allocator that refuses every slab above that many bytes. The granted slab is a real
    tensor on the device, and the record carries the pool the library then reports for it."""
    env = {k: v for k, v in os.environ.items() if k != SETTING}
    if setting is not None:
        env[SETTING] = setting
    subprocess.run([sys.executable, "-W", "ignore", "-m", "test.python_wrappers.memory_trace", "slots", robot, selection, dtype,
                    str(out), "-" if slab_limit is None else str(slab_limit), str(capacity)], check=True, env=env, cwd=HERE.parents[1],
                   timeout=HELPER_LIMIT_S)
    return json.loads(Path(out).read_text())


def run_probe(program, states, slots, free_bytes=0, setting=None):
    """The compiled sizes at one capacity: ``(live allocations, fitted slots, slab bytes or None)``.

    ``slots`` is the cap of the context and ``setting`` the slot setting of the process (None: not set)."""
    env = {k: v for k, v in os.environ.items() if k != SETTING}
    if setting is not None:
        env[SETTING] = setting
    lines = subprocess.check_output([str(program), str(states), str(slots), str(free_bytes)], text=True, env=env).splitlines()
    rest = {name: int(value) for name, value in (l.split() for l in lines if l.startswith("sl"))}
    live, _ = read_events("\n".join(l for l in lines if not l.startswith("sl")))
    return live, rest["slots"], rest.get("slab")


def run_probe_limited(program, states, slots, limit, slab=0, setting=None):
    """The compiled constructors when cudaMalloc has ``limit`` bytes to hand out and no more.

    With ``slab`` the arena is carved from a slab of that many bytes that was granted before, as after
    ``install_device_pool``, and only the tables go through cudaMalloc. Returns the exit code (3: the tables
    failed), the failed operation, the refused ``(bytes asked, bytes left)``, the device sizes handed out, and
    what the constructors report when they succeed: ``slots``, ``left``, ``used`` (of the slab) and ``slab``."""
    env = {k: v for k, v in os.environ.items() if k != SETTING}
    if setting is not None:
        env[SETTING] = setting
    done = subprocess.run([str(program), str(states), str(slots), "0", str(limit), *([str(slab)] if slab else [])],
                          text=True, env=env, capture_output=True)
    seen = {"code": done.returncode, "failed": None, "refused": None, "device": []}
    for name, *rest in (l.split() for l in done.stdout.splitlines()):
        if name == "failed":
            seen["failed"] = " ".join(rest)
        elif name == "refused":
            seen["refused"] = (int(rest[0]), int(rest[1]))
        elif name == "device":
            seen["device"].append(int(rest[0]))
        elif name in ("slots", "left", "used", "slab"):
            seen[name] = int(rest[0])
    return seen


def name_runtime_arrays(text, symbols):
    """Rename the pageable arrays that the CUDA runtime linked into a robot library asks for as ``runtime``.

    The calling function decides, never the size. ``symbols`` is the output of ``nm -n`` for the library. A caller
    that is not a function of the static CUDA runtime stays ``pageable``, so the report has to account for it."""
    table = [(int(f[0], 16), f[2]) for f in (l.split() for l in symbols.splitlines()) if len(f) == 3 and f[1] in "tTwW"]
    starts, lines = [t[0] for t in table], []
    for line in text.splitlines():
        kind, size, address, *caller = line.split()
        if kind == "pageable" and caller:
            at = bisect.bisect_right(starts, int(caller[0]) - 1) - 1     # the return address follows the call
            if at >= 0 and table[at][1].startswith("libcudart_static_"):
                kind = "runtime"
        lines.append(f"{kind} {size} {address}\n")     # callers join the text of successive calls
    return "".join(lines)


def _process_mib():
    rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True)
    return next((int(r.split(",")[1]) for r in rows.splitlines() if int(r.split(",")[0]) == os.getpid()), 0)


def _observe_handle(robot, selection, dtype, backend, out):
    import grid_rbd
    from grid_assets import robot_urdf

    preload = ctypes.CDLL(None)
    scratch, symbols = f"{out}.events", {}

    def take():
        assert preload.memory_trace_write(scratch.encode()) == 0
        library = next((l.split()[-1] for l in Path("/proc/self/maps").read_text().splitlines() if l.endswith("robot.so")), None)
        if library and library not in symbols:
            symbols[library] = subprocess.check_output(["nm", "-n", library], text=True)
        return name_runtime_arrays(Path(scratch).read_text(), symbols.get(library, ""))

    record = {"backend": backend}
    if backend != "numpy":
        # Initialise the framework first: what it holds for itself is not GRiD's.
        import importlib
        framework = importlib.import_module("jax.numpy" if backend == "jax" else "torch")
        if backend == "jax":
            import jax
            if dtype == "float64":
                jax.config.update("jax_enable_x64", True)
            framework.zeros(1).block_until_ready()
        else:
            framework.zeros(1, device="cuda")
    assert preload.memory_trace_start() == 0, "CUPTI refused the recorder"
    kind = np.float64 if dtype == "float64" else np.float32
    h = grid_rbd.register_robot(f"{robot}_{selection}_{dtype}", str(robot_urdf(robot)), backend=backend,
                                **options(robot, selection, dtype))
    record["register"] = take()
    nq, nv = h.num_joints, h.num_vel
    q = np.zeros((CAPACITY, nq), kind)
    if ROBOTS[robot]:
        q[:, 6] = 1.0
    v = np.zeros((CAPACITY, nv), kind)
    if backend != "numpy":
        convert = framework.asarray if backend == "jax" else (lambda a: framework.as_tensor(a, device="cuda"))
        result = h.inverse_dynamics(convert(q), convert(v))
        result.block_until_ready() if backend == "jax" else framework.cuda.synchronize()
        runner = h._base._runner
        record.update(first_call=take(), slab_bytes=runner.device_pool_bytes(0), slab_used=runner.device_pool_used())
        Path(out).write_text(json.dumps(record))
        return
    before = _process_mib()
    h.inverse_dynamics(q, v)
    record["default"] = take()
    record["profile"] = dict(h.device_profile)
    record["process_mib"] = [before, _process_mib()]
    for tail in (3, 1):
        h.inverse_dynamics(q[:tail], v[:tail])
        h.forward_dynamics(q[:tail], v[:tail], v[:tail])
    record["tail_calls"] = take()
    record["extra"] = {}
    for slots in (1, 3, 8):
        extra = h.context(workspace_slots=slots)
        record["extra"][slots] = {"opened": take(), "arena_bytes": extra.device_profile["arena_bytes"],
                                  "workspace_slots": extra.device_profile["workspace_slots"]}
        extra.close()
        record["extra"][slots]["closed"] = take()
    record["lazy"] = {}
    if selection == "default":
        x = np.concatenate([q, v], axis=1)
        for name, call in (("plant_step_hessian", lambda: h.plant_step_hessian(x[:3], v[:3], 0.01)),
                           ("fk_batched", lambda: h.fk_batched(q[:3])),
                           ("world_wrench_hessian", lambda: h.world_wrench_hessian(q[:3], np.zeros((3, h.num_bodies, 6), kind)))):
            call()
            record["lazy"][name] = take()
    Path(out).write_text(json.dumps(record))


def _observe_slots(robot, selection, dtype, out, slab_limit, capacity=CAPACITY):
    import warnings

    import grid_rbd
    from grid_assets import robot_urdf

    def chosen(handle):
        profile = handle.device_profile
        return {k: int(profile[k]) for k in ("workspace_slots", "arena_bytes", "slab_installed")}

    capacity = int(capacity)
    name = f"{robot}_{selection}_{dtype}" + ("" if capacity == CAPACITY else f"_{capacity}")
    h = grid_rbd.register_robot(name, str(robot_urdf(robot)), **options(robot, selection, dtype, max_batch_size=capacity))
    record = {}
    if slab_limit != "-":
        import torch
        asked = []

        def allocate(size):
            asked.append(int(size))
            if size > int(slab_limit):
                raise MemoryError(size)
            buffer = torch.empty(int(size), dtype=torch.uint8, device="cuda")
            return buffer, buffer.data_ptr()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            size = h.install_device_pool(allocate)
        record["install"] = {"asked_bytes": asked, "slab_bytes": int(size), "warnings": [str(w.message) for w in caught]}
        # What PyTorch itself holds for the granted slab: it rounds a request up and takes whole blocks from the driver.
        record["framework"] = {"allocated_bytes": int(torch.cuda.memory_allocated()), "reserved_bytes": int(torch.cuda.memory_reserved())}
    kind = np.float64 if dtype == "float64" else np.float32
    q = np.zeros((capacity, h.num_joints), kind)
    if ROBOTS[robot]:
        q[:, 6] = 1.0
    h.inverse_dynamics(q, np.zeros((capacity, h.num_vel), kind))
    record["default"] = dict(chosen(h), slab_used=int(h._runner.device_pool_used()))
    record["extra"] = {}
    for cap in (0, 2, 8):
        extra = h.context(workspace_slots=cap)
        record["extra"][cap] = chosen(extra)
        extra.close()
    Path(out).write_text(json.dumps(record))


if __name__ == "__main__":
    {"handle": _observe_handle, "slots": _observe_slots}[sys.argv[1]](*sys.argv[2:])
