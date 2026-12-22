"""Internal prototype: the memory one registration will need, before compiling it.

``estimate_memory`` takes the arguments of ``register_robot``. It generates the header
in a temporary folder and evaluates the emitted allocation sizes on the CPU. It never
runs nvcc and never loads a robot library or the CUDA runtime. Nothing here is exported
from ``grid_rbd``.

Every number carries a ``kind``:

* ``exact``: the bytes the generated code asks its allocator for.
* ``bound``: at most this many bytes. ``reason`` says what decides the real value.
* ``observation``: measured on the machine named beside it, not derived.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any, Sequence

SCHEMA = 1

# The runtime, the driver and the framework add memory GRiD does not request.
_NOT_COUNTED = (
    ("cuda_context", "device", "The CUDA context, the kernels of the loaded library, the streams and the thread stacks."),
    ("driver_rounding", "device", "cudaMalloc reserves whole pages. Many small buffers can reserve more than they request."),
    ("framework_pool", "device", "JAX reserves most of the device by default. PyTorch rounds and keeps freed blocks."),
    ("call_results", "device", "JAX and PyTorch hold the inputs and results of each call in their own arrays."),
    ("call_results", "host", "NumPy calls return a new array unless out= is given."),
    ("process", "host", "The Python process, the CUDA runtime and the frameworks."),
    ("build", "host", "The compiler. A large floating robot needs many times the memory of its handle."),
)


def _balanced(text, start):
    """The end of the parenthesis opened at ``start``."""
    depth = 0
    for i in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        if depth == 0:
            return i
    raise ValueError("unbalanced parenthesis")


def _open_conditions(body):
    """The conditions of the ``if (...) {`` blocks still open at the end of ``body``."""
    opened = []
    for m in re.finditer(r"[{}]", body):
        if m[0] == "}":
            opened.pop()
            continue
        head = body[:m.start()].rstrip()
        cut, depth = len(head), 0
        if head.endswith(")"):
            for cut in range(len(head) - 1, -1, -1):
                depth += {")": 1, "(": -1}.get(head[cut], 0)
                if depth == 0:
                    break
        opened.append(head[cut + 1:-1] if re.search(r"\bif\s*$", head[:cut]) else "")
    return [c for c in opened if c]


def _arguments(text):
    out, depth, last = [], 0, 0
    for i, ch in enumerate(text):
        depth += {"(": 1, ")": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            out.append(text[last:i])
            last = i + 1
    return [a.strip() for a in out + [text[last:]]]


def wrapper_allocations(template, scope, macros, max_batch):
    """Every ``cudaMalloc`` the compiled wrapper can run, evaluated from its own source.

    ``context`` buffers stay until the context closes, ``process`` buffers stay until the
    process ends and ``call`` buffers are freed before the call returns."""
    from grid_codegen.memory_plan import active_lines

    # Blank the code this build leaves out, so positions and nesting stay intact.
    lines = [""] * (template.count("\n") + 1)
    for number, line in active_lines(template, dict(macros)):
        lines[number - 1] = re.sub(r"//.*", "", line)
    text = "\n".join(lines)
    starts = [(m.start(), m[1]) for m in re.finditer(r"^(?:extern \"C\" |static |template.*?> )*\w+ (\w+)\(", text, re.M)]
    items = {}
    for site in re.finditer(r"cudaMalloc\(", text):
        begin, function = [s for s in starts if s[0] < site.start()][-1]
        body = text[begin:site.start()]
        target, size = _arguments(text[site.end():_balanced(text, site.end() - 1)])
        target = target.lstrip("&")
        after = text[site.start():text.index("\n}", site.start())]
        local = scope.child(kMaxBatch=max_batch, batch=max_batch)
        for m in re.finditer(r"const (?:int|size_t) \w+ = [^;]+;", body):
            local.declare(m[0])
        # Pointer tests ask whether the buffer exists already. The others decide if it ever does.
        tests = [t.strip() for cond in _open_conditions(body) for t in cond.split("&&")]
        if not all(local.truth(t) for t in tests if "nullptr" not in t and not t.startswith("!d_")):
            continue
        published = re.search(r"g_plant\.(\w+) = " + re.escape(target) + ";", after)
        if target.startswith("tmp."):
            name, lifetime = "plant." + target[4:], "context"     # the arena reuses some of these names
        elif published:
            name, lifetime = "plant." + published[1], "context"
        elif re.search(r"static T\s*\* ?" + re.escape(target) + r"\b", body):
            name, lifetime = target, "process"
        elif f"cudaFree({target})" in after:
            name, lifetime = f"{function}.{target}", "call"
        else:
            raise ValueError(f"{function}: cannot tell when {target} is freed")
        item = {"name": name, "bytes": local.bytes(size), "expression": " ".join(size.split()), "storage": "device",
                "lifetime": lifetime, "allocated_by": [function]}
        known = items.setdefault(name, item)
        if known is not item:      # two entry points share one buffer
            if known["bytes"] != item["bytes"]:
                raise ValueError(f"{name} has two sizes")
            known["allocated_by"].append(function)
    return list(items.values())


def _total(items, key="bytes"):
    return sum(item[key] for item in items)


def _context(generator, scope, batch, slots, *, slab, source):
    """One runtime context. ``slots=None`` reports the full capacity as the upper bound."""
    from grid_codegen import memory_plan

    arena = generator.arena_plan
    items, sized = memory_plan.arena_items(arena, scope, batch, batch if slots is None else slots)
    tables = memory_plan.table_items(generator, scope)
    device = [i for i in items if i["storage"] == "device"]
    struct = {"name": "gridData", "bytes": scope.sizes["gridData"], "expression": "sizeof(gridData<T>)", "storage": "zero"}
    host = [struct] + [i for i in items if i["storage"] != "device"]
    for item in tables + host + device:
        item["kind"] = "exact"
    workspace = next((i for i in device if i["name"] == "d_workspace"), None)
    key = "reserved_bytes" if slab else "bytes"
    total = _total(tables) + _total(device, key)
    minimum = total
    if workspace is not None:
        per_slot = sized.lookup("_ws_per_ts")[1]
        workspace.update(bytes_per_slot=per_slot, slots=sized.lookup("_ws_slots")[1], slots_source=source)
        if slots is None:
            smallest = memory_plan.arena_items(arena, scope, batch, 1)[0]
            minimum = _total(tables) + _total([i for i in smallest if i["storage"] == "device"], key)
            workspace.update(kind="bound", minimum_bytes=per_slot, reason=(
                "a framework that refuses the slab is asked again with half the slots" if slab else
                "the generated code lowers the slot count when free device memory is short"))
    return {
        "allocator": "one framework slab for the arena, cudaMalloc for the tables" if slab else "cudaMalloc per buffer",
        "device": {"tables": tables, "arena": device, "bytes": total, "minimum_bytes": minimum,
                   "arena_requested_bytes": _total(device), "arena_slab_bytes": _total(device, "reserved_bytes"),
                   "kind": "bound" if minimum != total else "exact"},
        # "host" storage is page-locked, or pageable when the driver refuses. "zero" storage is always pageable.
        "host": {"staging": host, "bytes": _total(host), "kind": "exact"},
    }, sized


def _fit(budget, needed, minimum):
    if budget is None:
        return {"status": "unknown", "reason": "no budget was given"}
    if minimum > budget:
        return {"status": "does_not_fit", "budget_bytes": budget, "short_bytes": minimum - budget}
    if needed > budget:
        return {"status": "needs_fewer_slots", "budget_bytes": budget, "short_bytes": needed - budget}
    return {"status": "counted_bytes_fit", "budget_bytes": budget, "left_bytes": budget - needed,
            "reason": "memory listed under not_counted is not in the comparison"}


def estimate_memory(name: str, urdf_path: str | None = None, *, backend: str = "numpy",
                    workspace_slots: int | None = None, extra_contexts: Sequence[int] = (),
                    device_free_bytes: int | None = None, host_free_bytes: int | None = None,
                    **options: Any) -> dict[str, Any]:
    """Memory the handle of ``register_robot(name, urdf_path, **options)`` will request.

    ``workspace_slots`` is the value of ``GRID_WORKSPACE_TIMESTEP_SLOTS`` (default: that
    variable, then one slot per state). ``extra_contexts`` lists the ``workspace_slots`` of
    each further ``handle.context(...)``. Pass the free bytes to get a fit verdict."""
    if backend not in ("numpy", "jax", "torch"):
        raise ValueError(f"backend must be 'numpy', 'jax', or 'torch'; got {backend!r}")
    if workspace_slots is not None and workspace_slots < 1 or any(n < 0 for n in extra_contexts):
        raise ValueError("workspace slot counts must be positive (0 asks an extra context for the auto-fit)")
    batch = int(options.get("max_batch_size", 256))
    if batch < 1:
        raise ValueError("max_batch_size must be positive")
    return _report(_generated(name, urdf_path, options), batch, backend, workspace_slots, tuple(extra_contexts),
                   device_free_bytes, host_free_bytes)


def _generated(name, urdf_path, options):
    """Generate the header of one registration in a temporary folder. Its sizes hold for any batch."""
    from . import warm_robot
    from ._cache import detect_cuda_arch
    from ._compile import generate_grid_cuh
    from grid_codegen import memory_plan

    if options.get("cuda_arch") is None:
        # The architecture selects launch settings, never a buffer size.
        options = dict(options, cuda_arch=detect_cuda_arch() or 120)
    plan = warm_robot(name, urdf_path, plan_only="options", **options)
    code = plan["code_options"]
    seen = []
    with tempfile.TemporaryDirectory(prefix="grid_rbd_memory_") as folder:
        source = Path(folder) / "robot.urdf"
        if urdf_path is None:
            source.write_text(options["urdf_string"])
        else:
            source = Path(urdf_path).expanduser().resolve()
        header = Path(folder) / "grid.cuh"
        meta = generate_grid_cuh(source, code, header, observe=seen.append)
        text = header.read_text()
    generator, = seen
    dtype = code.get("dtype", "float32")
    scope, macros = memory_plan.header_scope(text, {"float32": 4, "float64": 8}[dtype])
    request = {"name": name, "dtype": dtype, "floating_base": meta["floating_base"], "algorithms": meta["algorithm_list"],
               "enable_mujoco_kernels": meta["enable_mujoco_kernels"], "cuda_arch": plan["cuda_arch"]}
    model = {k: meta[k] for k in ("num_joints", "num_vel", "num_bodies", "num_ees")}
    return generator, scope, macros, request, model


def _report(generated, batch, backend="numpy", workspace_slots=None, extra_contexts=(),
            device_free_bytes=None, host_free_bytes=None):
    generator, scope, macros, request, model = generated
    origin = "argument"
    if workspace_slots is None:
        setting = os.environ.get("GRID_WORKSPACE_TIMESTEP_SLOTS", "").strip()
        workspace_slots = int(setting) if setting.isdigit() and int(setting) > 0 else None
        origin = "GRID_WORKSPACE_TIMESTEP_SLOTS" if workspace_slots else "one slot per state, lowered if memory is short"
    contexts = []
    for i, slots in enumerate((workspace_slots, *extra_contexts)):
        # A framework hands its slab to the default context only.
        context, sized = _context(generator, scope, batch, slots or None, slab=backend != "numpy" and i == 0,
                                  source=origin if i == 0 else "argument" if slots else "auto-fit")
        contexts.append({"name": "default" if i == 0 else f"extra {i}", **context})
    template = (Path(__file__).parent / "wrapper_template.cu").read_text()
    lazy = wrapper_allocations(template, scope, macros, batch)
    for item in lazy:
        item["kind"] = "bound" if item["lifetime"] == "call" else "exact"
        if item["lifetime"] == "call":
            item["reason"] = "sized by the batch of the call, shown at the full capacity"

    device, minimum = (sum(c["device"][k] for c in contexts) for k in ("bytes", "minimum_bytes"))
    host = sum(c["host"]["bytes"] for c in contexts)
    kept = _total([i for i in lazy if i["lifetime"] == "context"]) * len(contexts) \
        + _total([i for i in lazy if i["lifetime"] == "process"])
    report = {
        "schema": SCHEMA,
        "request": {**request, "backend": backend, "max_batch_size": batch, "workspace_slots": workspace_slots,
                    "extra_contexts": list(extra_contexts)},
        "model": model,
        "contexts": contexts,
        "lazy": lazy,
        "totals": {
            "device": {"bytes": device, "kind": "exact" if device == minimum else "bound", "minimum_bytes": minimum},
            "device_after_every_lazy_call": {"bytes": device + kept, "kind": "exact" if device == minimum else "bound"},
            "largest_call_buffers": {"bytes": _largest_call(lazy), "kind": "bound"},
            "host": {"bytes": host, "kind": "exact"},
        },
        "fit": {"device": _fit(device_free_bytes, device, minimum), "host": _fit(host_free_bytes, host, host)},
        "not_counted": [{"name": n, "memory": where, "bytes": None, "reason": why} for n, where, why in _NOT_COUNTED],
    }
    verdict = report["fit"]["device"]
    if verdict["status"] in ("needs_fewer_slots", "counted_bytes_fit") and device != minimum and not extra_contexts:
        slots = _slots_that_fit(generator, scope, sized, batch, contexts[0], backend, device_free_bytes)
        if slots < batch:      # the auto-fit keeps headroom, so it can act before the bytes run out
            verdict.update(status="needs_fewer_slots", largest_slots=slots)
    return report


def _largest_call(lazy):
    calls = {}
    for item in lazy:
        if item["lifetime"] == "call":
            for function in item["allocated_by"]:
                calls[function] = calls.get(function, 0) + item["bytes"]
    return max(calls.values(), default=0)


def _slots_that_fit(generator, scope, sized, batch, context, backend, free):
    """The slot count the runtime's own rule picks. An upper limit: ``not_counted`` memory lowers it."""
    from grid_codegen import memory_plan
    from ._handle import _smaller_slab_slots

    tables = _total(context["device"]["tables"])
    if backend == "numpy":
        others = _total([i for i in context["device"]["arena"] if i["name"] != "d_workspace"])
        return memory_plan.fitted_slots(generator.arena_plan, sized, free - tables - others)
    slots = batch
    while slots > 1:
        items = memory_plan.arena_items(generator.arena_plan, scope, batch, slots)[0]
        if tables + _total([i for i in items if i["storage"] == "device"], "reserved_bytes") <= free:
            break
        slots = _smaller_slab_slots(slots)
    return slots
