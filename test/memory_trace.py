"""Compare a memory report with what compiled code really allocates.

The observations never come from the estimator. A preloaded recorder
(``memory_trace.cpp``) reports every driver allocation of a process that uses a compiled
handle. ``memory_probe.cu`` compiles the generated constructors against counting
allocators, which reads the compiled sizes at capacities nobody wants to allocate.

``python -m test.memory_trace handle <robot> <selection> <dtype> <backend> <out.json>``
runs one handle under the recorder.
"""
from __future__ import annotations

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


def options(robot, selection, dtype, **more):
    return dict(floating_base=ROBOTS[robot], algorithm_list=SELECTIONS[selection], dtype=dtype, max_batch_size=CAPACITY, **more)


def read_events(text):
    """Allocations still held at the end of ``text`` as ``{kind: [bytes, ...]}``, and those released in it."""
    held, released = [], []
    for line in text.splitlines():
        kind, size, address = line.split()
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
    subprocess.run(["g++", "-std=c++17", "-O1", "-fPIC", "-shared", f"-I{root / 'include'}", f"-I{toolkit}",
                    str(HERE / "memory_trace.cpp"), "-o", str(out), str(library), f"-Wl,-rpath,{library.parent}"], check=True)
    return out


def run_handle(recorder, robot, selection, dtype, backend, out):
    """Use one compiled handle in a fresh process under the recorder and return its observations."""
    env = dict(os.environ, LD_PRELOAD=str(recorder), XLA_PYTHON_CLIENT_PREALLOCATE="false")
    env.pop("GRID_WORKSPACE_TIMESTEP_SLOTS", None)
    subprocess.run([sys.executable, "-W", "ignore", "-m", "test.memory_trace", "handle", robot, selection, dtype,
                    backend, str(out)], check=True, env=env, cwd=HERE.parent)
    return json.loads(Path(out).read_text())


def _process_mib():
    rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True)
    return next((int(r.split(",")[1]) for r in rows.splitlines() if int(r.split(",")[0]) == os.getpid()), 0)


def _observe_handle(robot, selection, dtype, backend, out):
    import grid_rbd
    from grid_assets import robot_urdf

    preload = ctypes.CDLL(None)
    scratch = f"{out}.events"

    def take():
        assert preload.memory_trace_write(scratch.encode()) == 0
        return Path(scratch).read_text()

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


if __name__ == "__main__":
    assert sys.argv[1] == "handle"
    _observe_handle(*sys.argv[2:])
