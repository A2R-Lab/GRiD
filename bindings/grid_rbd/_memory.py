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
_SETTING = "GRID_WORKSPACE_TIMESTEP_SLOTS"
_UNSET = "one slot per state, lowered if memory is short"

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


def _slot_settings(text):
    """``GRID_WORKSPACE_TIMESTEP_SLOTS`` as its two readers take it: ``(framework, native)``, 0 for not set.

    ``RobotHandle.install_device_pool`` accepts digits only. The generated code calls ``atoi``, which
    also takes a sign and stops at the first other character."""
    framework = int(text) if text.strip().isdigit() and int(text) > 0 else 0
    number = re.match(r"[ \t\n\v\f\r]*[-+]?\d+", text)
    native = max(0, int(number[0])) if number else 0
    if native >= 2**31:
        raise ValueError(f"{_SETTING}={text!r} does not fit a C++ int, so atoi does not define the slot count")
    return framework, native


def _slab_requests(first):
    """The slot counts ``RobotHandle.install_device_pool`` asks a framework for, in order."""
    from ._handle import _smaller_slab_slots

    asked = [first]
    while asked[-1] > 1:
        asked.append(_smaller_slab_slots(asked[-1]))
    return asked


def _context(generator, scope, batch, slots, *, lowered=None, slab, source):
    """One runtime context at ``slots`` workspace slots, which the generated code clamps to the capacity.

    ``lowered`` says why the real count can be smaller, down to one slot. None: the count is fixed."""
    from grid_codegen import memory_plan

    arena = generator.arena_plan
    items, sized = memory_plan.arena_items(arena, scope, batch, slots)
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
        if lowered and workspace["slots"] > 1:
            smallest = memory_plan.arena_items(arena, scope, batch, 1)[0]
            minimum = _total(tables) + _total([i for i in smallest if i["storage"] == "device"], key)
            workspace.update(kind="bound", minimum_bytes=per_slot, reason=lowered)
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
    each further ``handle.context(...)``. Pass the free bytes to get a fit verdict.

    Two rules choose a slot count and the report follows each where the code uses it.
    A framework is asked for its slab at the setting, or at one slot per state, and again
    with half the slots each time it refuses. Every other context is allocated per buffer
    by the generated code: its own positive ``workspace_slots``, else the setting, and
    only without both the count that fits the free memory."""
    if backend not in ("numpy", "jax", "torch"):
        raise ValueError(f"backend must be 'numpy', 'jax', or 'torch'; got {backend!r}")
    if workspace_slots is not None and workspace_slots < 1 or any(n < 0 for n in extra_contexts):
        raise ValueError("workspace slot counts must be positive (0 leaves an extra context to the setting, then the auto-fit)")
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
    if workspace_slots is None:
        framework, native = _slot_settings(os.environ.get(_SETTING, ""))
        origin = _SETTING
    else:      # the argument stands for a well-formed value of the variable
        framework, native, origin = workspace_slots, workspace_slots, "argument"

    def per_buffer(cap, default):
        """The generated initialization: a positive cap of the context, then the setting, then the auto-fit."""
        fixed = cap or native
        source = "argument" if cap else (origin if default else _SETTING) if native else _UNSET if default else "auto-fit"
        return _context(generator, scope, batch, fixed or batch, slab=False, source=source, lowered=None if fixed else
                        "the generated code lowers the slot count when free device memory is short")

    contexts, sized = [], []
    for i, cap in enumerate((0, *extra_contexts)):
        if backend != "numpy" and i == 0:
            # A framework hands its slab to the default context only, and its installer never reads a cap.
            context, scope_i = _context(generator, scope, batch, framework or batch, slab=True, source=origin if framework else _UNSET,
                                        lowered="a framework that refuses the slab is asked again with half the slots")
            context["slab_requests"] = _slab_requests(framework or batch)
        else:
            context, scope_i = per_buffer(cap, i == 0)
        contexts.append({"name": "default" if i == 0 else f"extra {i}", **context})
        sized.append(scope_i)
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
    return {
        "schema": SCHEMA,
        "request": {**request, "backend": backend, "max_batch_size": batch, "workspace_slots": native or None,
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
        "fit": {"device": _device_fit(generator, scope, batch, contexts, sized[0], device_free_bytes, lambda: per_buffer(0, True)),
                "host": _fit(host_free_bytes, host, host)},
        "not_counted": [{"name": n, "memory": where, "bytes": None, "reason": why} for n, where, why in _NOT_COUNTED],
    }


def _device_fit(generator, scope, batch, contexts, sized, budget, per_buffer):
    """Take the default context down the path the code takes with ``budget`` bytes, then compare the counted bytes.

    A framework allocates its slab first, at registration. ``per_buffer`` builds the default context that the
    generated code allocates when the framework refuses the slab even at one slot."""
    from grid_codegen import memory_plan

    def slab_fits(slots):
        items = memory_plan.arena_items(generator.arena_plan, scope, batch, slots)[0]
        return tables + _total([i for i in items if i["storage"] == "device"], "reserved_bytes") <= budget

    default, granted, refused = contexts[0]["device"], None, {}
    tables = _total(default["tables"])
    if budget is not None and "slab_requests" in contexts[0]:
        granted = next((min(slots, batch) for slots in contexts[0]["slab_requests"] if slab_fits(slots)), None)
        if granted is None:
            fallback, sized = per_buffer()
            workspace = next((i for i in fallback["device"]["arena"] if i["name"] == "d_workspace"), {})
            refused = {"framework_slab": {"status": "refused_at_one_slot", "short_bytes": default["minimum_bytes"] - budget},
                       "fallback": {"allocator": fallback["allocator"], "slots": workspace.get("slots"),
                                    "slots_source": workspace.get("slots_source"),
                                    **{k: fallback["device"][k] for k in ("bytes", "minimum_bytes", "kind")}}}
            default = fallback["device"]
    others = [c["device"] for c in contexts[1:]]
    needed, minimum = (default[k] + sum(c[k] for c in others) for k in ("bytes", "minimum_bytes"))
    verdict = {**_fit(budget, needed, minimum), **refused}
    workspace = next((i for i in default["arena"] if i["name"] == "d_workspace"), None)
    if budget is None or others or verdict["status"] == "does_not_fit" or workspace is None or workspace["kind"] == "exact":
        return verdict
    # One context whose slot count the code lowers: say which count its own rule picks.
    # It is an upper limit, because memory under ``not_counted`` lowers it further.
    if granted is None:    # the auto-fit keeps headroom, so it can act before the bytes run out
        rest = _total([i for i in default["arena"] if i["name"] != "d_workspace"])
        granted = memory_plan.fitted_slots(generator.arena_plan, sized, budget - tables - rest)
    if granted < workspace["slots"]:
        verdict.update(status="needs_fewer_slots", largest_slots=granted)
    return verdict


def _largest_call(lazy):
    calls = {}
    for item in lazy:
        if item["lifetime"] == "call":
            for function in item["allocated_by"]:
                calls[function] = calls.get(function, 0) + item["bytes"]
    return max(calls.values(), default=0)
