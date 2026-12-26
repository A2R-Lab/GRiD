"""Internal prototype: the memory one registration will need, before compiling it.

``estimate_memory`` takes the arguments of ``register_robot``. It generates the header
in a temporary folder and evaluates the emitted allocation sizes on the CPU. It never
runs nvcc and never loads a robot library or the CUDA runtime. Nothing here is exported
from ``grid_rbd``: the name, the arguments and the fields are not public API and may change.

An installed grid_rbd prints the report without a checkout, a compiler or a GPU::

    python -m grid_rbd._memory                                   # iiwa14, NumPy, 256 states
    python -m grid_rbd._memory go2 --backend torch --max-batch-size 8 --slots 4 --free-bytes 7051195
    python -m grid_rbd._memory my_robot.urdf --floating-base --dtype float64 --context 0 --context 2 --json

Every number carries a ``kind``:

* ``exact``: the bytes the generated code asks its allocator for.
* ``bound``: at most this many bytes. ``reason`` says what decides the real value.
* ``observation``: measured on the machine named beside it, not derived.

A ``counted_bytes_fit`` answer covers the pools and the tables only, which is what GRiD asks its
allocators for. ``not_counted`` lists the rest without a number. The largest item there is the
stack of the kernels: the driver reserves the local memory of a kernel for every thread the device
can run, at the first launch of that kernel and whatever the block size, and the process keeps it.
The frame size comes from the compiled kernel, so nothing here can count it. As an example, measured
on an RTX 5090 (170 SMs x 1,536 threads) in December 2026: ``crba`` of fixed-base h1_2 reserved
2.33 GB in float32 at the shared tier (3.58 GB lite, 6.42 GB minimal) and 32.00 GB in float64 at
shared and lite (20.86 GB minimal), where the launch fails with "out of memory" as soon as anything
else holds 0.5 GB. A handle still held 20.9 GB after four ``crba`` calls at the minimal tier.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Sequence

SCHEMA = 2    # 2: fit.device.slab and the status depends_on_allocator
_SETTING = "GRID_WORKSPACE_TIMESTEP_SLOTS"
_UNSET = "one slot per state, lowered if memory is short"

# The runtime, the driver and the framework add memory GRiD does not request.
_NOT_COUNTED = (
    ("cuda_context", "device", "The CUDA context, the kernels of the loaded library and the streams."),
    ("kernel_thread_stacks", "device", "The driver reserves the stack of a kernel for every thread the device can run, at the first "
                                       "launch of that kernel and whatever the block size. This can reach many GB on a large robot."),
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
        # Pointer tests ask whether the buffer exists already. The others decide if it ever does.
        tests = [t.strip() for cond in _open_conditions(body) for t in cond.split("&&")]
        # Trace dependencies backwards, then evaluate in declaration order. Launch-only
        # constants can refer to CUDA helpers outside the allocation evaluator's scope.
        needed = set(re.findall(r"\w+", " ".join([size, *tests])))
        declarations = []
        for m in reversed(list(re.finditer(r"const (?:int|size_t) (\w+) = ([^;]+);", body))):
            if m[1] in needed:
                declarations.append(m[0])
                needed.remove(m[1])
                needed.update(re.findall(r"\w+", m[2]))
        for declaration in reversed(declarations):
            local.declare(declaration)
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


_FITS = "memory listed under not_counted is not in the comparison"
_FITS_ON_DEVICE = ("this covers the pools and the tables only. Memory listed under not_counted is not in the comparison: "
                   "the stacks of the kernels are reserved at the first launch and can reach many GB on a large robot")


def _fit(budget, needed, minimum, reason=_FITS):
    if budget is None:
        return {"status": "unknown", "reason": "no budget was given"}
    if minimum > budget:
        return {"status": "does_not_fit", "budget_bytes": budget, "short_bytes": minimum - budget}
    if needed > budget:
        return {"status": "needs_fewer_slots", "budget_bytes": budget, "short_bytes": needed - budget}
    return {"status": "counted_bytes_fit", "budget_bytes": budget, "left_bytes": budget - needed, "reason": reason}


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
    only without both the count that fits the free memory.

    The framework decides on the slab alone, at registration. The tables of that context
    are allocated at its first call and are not part of the slab. So with a budget the
    verdict of a JAX or PyTorch handle carries ``slab``: every request, the largest that
    fits together with what follows (``joint_fit``) and the first that is within the
    budget by itself (``largest_grant``). Which one is installed is the framework's
    choice. When they differ the status is ``depends_on_allocator`` and ``short_bytes`` is
    what the larger grant leaves short. Nothing retries with fewer slots after a grant.

    What the verdict assumes about a process with several contexts:

    * One budget. The slab, the tables and every other context draw on the same free bytes
      and nothing else allocates or frees meanwhile. A pool that JAX reserved earlier, or a
      PyTorch memory limit, is a second budget that the report does not see.
    * One order. The slab at registration, the tables of the default context at its first
      call, then the other contexts as listed. Only the default context can live in a slab.
    * Every context has its own tables and its own arena. The other contexts count at their
      smallest for ``joint_fit`` (an auto-fitted one at one slot) and as asked for the status.
      The slot count that each auto-fitted context ends with is not predicted.
    * The setting is read twice. ``install_device_pool`` takes digits only, the generated
      code calls ``atoi``. ``+4`` is therefore no setting for the slab and four slots for
      every context allocated per buffer, including the fallback after a refused slab."""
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


def _slab_rows(requests, slab_bytes, batch, tables, later, budget):
    """Each slab request of ``RobotHandle.install_device_pool`` against ``budget`` free bytes, in the order it asks.

    The framework answers for the slab alone. The tables of the context are allocated with cudaMalloc at its
    first call and every other context after that (``later`` bytes at their smallest), so a slab can be within
    the budget and still leave them short. ``request`` is the count asked for, ``slots`` what the context gets."""
    rows = []
    for asked in requests:
        slots = min(asked, batch)
        row = {"request": asked, "slots": slots, "slab_bytes": slab_bytes(slots)}
        if row["slab_bytes"] > budget:
            row.update(within_budget=False, short_bytes=row["slab_bytes"] - budget)
        else:
            left = budget - row["slab_bytes"]
            row.update(within_budget=True, left_bytes=left, tables_short_bytes=max(0, tables - left),
                       short_bytes=max(0, tables + later - left))
        rows.append(row)
    return rows


_AFTER_A_GRANT = ("install_device_pool asks for a smaller slab only when the framework refuses one. After a grant nothing is "
                  "asked again. What does not fit beside the slab fails where it is allocated: the tables at the first call, "
                  "another context when it is opened.")


def _device_fit(generator, scope, batch, contexts, sized, budget, per_buffer):
    """Compare the counted bytes with ``budget`` along the path the code takes.

    A framework is asked for its slab at registration and decides on the slab alone, so two answers are given
    under ``slab``. ``joint_fit`` is the first request that fits together with everything allocated after it.
    ``largest_grant`` is the first request that is within the budget by itself, which a framework that keeps no
    room for the tables grants. When they differ the verdict is ``depends_on_allocator`` and ``short_bytes`` is
    what the larger grant leaves the later allocations short. ``per_buffer`` builds the default context that
    the generated code allocates when the framework refuses the slab even at one slot."""
    from grid_codegen import memory_plan

    default = contexts[0]["device"]
    others = [c["device"] for c in contexts[1:]]
    tables = _total(default["tables"])
    later, later_least = (sum(c[k] for c in others) for k in ("bytes", "minimum_bytes"))

    def per_buffer_fit(device, sized):
        """A default context that the generated code allocates per buffer."""
        verdict = _fit(budget, device["bytes"] + later, device["minimum_bytes"] + later_least, _FITS_ON_DEVICE)
        workspace = next((i for i in device["arena"] if i["name"] == "d_workspace"), None)
        if budget is None or others or verdict["status"] == "does_not_fit" or workspace is None or workspace["kind"] == "exact":
            return verdict
        # One context whose slot count the auto-fit lowers: say which count it picks. The auto-fit keeps headroom,
        # so it can act before the bytes run out. It is an upper limit, because memory under ``not_counted`` lowers it.
        rest = _total([i for i in device["arena"] if i["name"] != "d_workspace"])
        fitted = memory_plan.fitted_slots(generator.arena_plan, sized, budget - tables - rest)
        if fitted < workspace["slots"]:
            verdict.update(status="needs_fewer_slots", largest_slots=fitted)
        return verdict

    if budget is None or "slab_requests" not in contexts[0]:
        return per_buffer_fit(default, sized)

    def slab_bytes(slots):
        items = memory_plan.arena_items(generator.arena_plan, scope, batch, slots)[0]
        return _total([i for i in items if i["storage"] == "device"], "reserved_bytes")

    rows = _slab_rows(contexts[0]["slab_requests"], slab_bytes, batch, tables, later_least, budget)
    grant = next((r for r in rows if r["within_budget"]), None)
    joint = next((r for r in rows if r["within_budget"] and not r["short_bytes"]), None)
    slab = {"requests": rows, "tables_bytes": tables, "other_contexts_bytes": later_least,
            "joint_fit": joint, "largest_grant": grant, "after_a_grant": _AFTER_A_GRANT}

    def fallen_back():
        """The default context after every request was refused: per buffer, with its own verdict."""
        context, fallback_sized = per_buffer()
        workspace = next((i for i in context["device"]["arena"] if i["name"] == "d_workspace"), {})
        return {"allocator": context["allocator"], "slots": workspace.get("slots"), "slots_source": workspace.get("slots_source"),
                **{k: context["device"][k] for k in ("bytes", "minimum_bytes", "kind")},
                "fit": per_buffer_fit(context["device"], fallback_sized)}

    # No slab fits with what follows: a handle then works only if every request is refused.
    fallback = fallen_back() if joint is None else None
    if grant is None:     # the slab is refused even at one slot, and the handle allocates per buffer
        return {**fallback["fit"], "framework_slab": {"status": "refused_at_one_slot", "short_bytes": rows[-1]["short_bytes"]},
                "fallback": fallback, "slab": slab}
    if grant is joint:
        verdict = _fit(budget, default["bytes"] + later, default["minimum_bytes"] + later_least, _FITS_ON_DEVICE)
        workspace = next((i for i in default["arena"] if i["name"] == "d_workspace"), None)
        if workspace is not None and not others and joint["slots"] < workspace["slots"]:
            verdict.update(status="needs_fewer_slots", largest_slots=joint["slots"])
        return {**verdict, "slab": slab}
    # The framework decides: the larger grant leaves the later allocations short.
    works = joint is not None or fallback["fit"]["status"] != "does_not_fit"
    short = grant["short_bytes"] if works else min(grant["short_bytes"], fallback["fit"]["short_bytes"])
    verdict = {"status": "depends_on_allocator" if works else "does_not_fit", "budget_bytes": budget, "short_bytes": short,
               "reason": "the framework grants the slab before the tables and the other contexts are allocated", "slab": slab}
    if fallback is not None:
        verdict["fallback"] = fallback
    return verdict


def _largest_call(lazy):
    calls = {}
    for item in lazy:
        if item["lifetime"] == "call":
            for function in item["allocated_by"]:
                calls[function] = calls.get(function, 0) + item["bytes"]
    return max(calls.values(), default=0)


def _n(value):
    return f"{value:,}"


def _bytes(value):
    return f"{value:,} byte{'' if value == 1 else 's'}"


def _workspace(context):
    return next((i for i in context["device"]["arena"] if i["name"] == "d_workspace"), None)


def _slab_lines(slab):
    yield "  slab requests, in the order the handle asks its framework:"
    for row in slab["requests"]:
        text = f"    {row['slots']} slot{'s' if row['slots'] != 1 else ' '}  {_n(row['slab_bytes']):>16} bytes  "
        if not row["within_budget"]:
            text += f"above the budget by {_n(row['short_bytes'])}"
        elif row["short_bytes"]:
            what = "the tables" if row["tables_short_bytes"] else "the other contexts"
            text += f"within the budget, leaves {_n(row['left_bytes'])}: {what} are short by {_bytes(row['short_bytes'])}"
        else:
            text += f"within the budget, leaves {_n(row['left_bytes'])}: enough for what follows"
        yield text
    after = slab["tables_bytes"] + slab["other_contexts_bytes"]
    yield (f"  allocated after the slab: {_n(slab['tables_bytes'])} bytes of tables"
           + (f" and at least {_n(slab['other_contexts_bytes'])} bytes of other contexts" if slab["other_contexts_bytes"] else "")
           + f" ({_n(after)} in all)")
    joint, grant = slab["joint_fit"], slab["largest_grant"]
    yield "  largest joint fit: " + (f"{joint['slots']} slots" if joint else "none, no slab fits together with what follows")
    if grant is None:
        yield "  largest grant: none, the one-slot slab is above the budget and the handle allocates per buffer"
    elif grant["short_bytes"]:
        yield f"  largest grant: {grant['slots']} slots, which leaves what follows {_bytes(grant['short_bytes'])} short"
    else:
        yield f"  largest grant: {grant['slots']} slots"
    yield "  " + slab["after_a_grant"]


def _lines(report):
    """The report as text, one line per item."""
    request, model = report["request"], report["model"]
    yield (f"Memory report for {request['name']}: {request['dtype']}, {'floating' if request['floating_base'] else 'fixed'} base, "
           f"{model['num_vel']} velocity coordinates, backend {request['backend']}, capacity {_n(request['max_batch_size'])} states")
    yield "Internal prototype (grid_rbd._memory), not public API. Bytes are what GRiD asks its allocators for."
    for context in report["contexts"]:
        device, host = context["device"], context["host"]
        yield ""
        yield f"context {context['name']}: {context['allocator']}"
        yield f"  tables        {_n(sum(i['bytes'] for i in device['tables'])):>16} bytes  exact"
        arena = device["bytes"] - sum(i["bytes"] for i in device["tables"])
        least = device["minimum_bytes"] - sum(i["bytes"] for i in device["tables"])
        yield f"  arena         {_n(arena):>16} bytes  " + ("exact" if device["kind"] == "exact" else f"bound, at least {_n(least)}")
        workspace = _workspace(context)
        if workspace is not None:
            yield (f"  workspace     {workspace['slots']} slots of {_n(workspace['bytes_per_slot'])} bytes ({workspace['slots_source']})"
                   + (f": {workspace['reason']}" if workspace["kind"] == "bound" else ""))
        if "slab_requests" in context:
            yield f"  slab requests {context['slab_requests']} slots, until the framework grants one"
        yield f"  host staging  {_n(host['bytes']):>16} bytes  exact"
    totals = report["totals"]
    yield ""
    yield "totals"
    for name, label in (("device", "device"), ("device_after_every_lazy_call", "device after every lazy call"),
                        ("largest_call_buffers", "largest buffers of one call"), ("host", "host")):
        item = totals[name]
        yield (f"  {label:<28} {_n(item['bytes']):>16} bytes  {item['kind']}"
               + (f", at least {_n(item['minimum_bytes'])}" if item.get("minimum_bytes", item["bytes"]) != item["bytes"] else ""))
    for where in ("device", "host"):
        names = dict.fromkeys(i["name"] for i in report["not_counted"] if i["memory"] == where)
        yield f"  left out of the {where} totals and of the fit below: {', '.join(names)}"
    for where in ("device", "host"):
        verdict = report["fit"][where]
        yield ""
        if verdict["status"] == "unknown":
            yield f"fit on the {where}: unknown, {verdict['reason']}"
            continue
        text = f"fit on the {where} with {_n(verdict['budget_bytes'])} free bytes: {verdict['status']}"
        if "short_bytes" in verdict:
            text += f", short by {_bytes(verdict['short_bytes'])}"
        if "left_bytes" in verdict:
            text += f", {_n(verdict['left_bytes'])} bytes left"
        if "largest_slots" in verdict:
            text += f", largest slot count {verdict['largest_slots']}"
        yield text
        if verdict["status"] == "counted_bytes_fit":
            yield "  " + verdict["reason"]
        if "slab" in verdict:
            yield from _slab_lines(verdict["slab"])
        if "fallback" in verdict:
            fallback = verdict["fallback"]
            yield (f"  with every request refused: {fallback['allocator']}, {fallback['slots']} slots ({fallback['slots_source']}), "
                   f"{_n(fallback['bytes'])} bytes: {fallback['fit']['status']}")
    yield ""
    yield "not counted"
    for item in report["not_counted"]:
        yield f"  {item['name']} ({item['memory']}): {item['reason']}"
        if item["name"] == "kernel_thread_stacks":
            yield ("    observation, RTX 5090, December 2026: crba of fixed-base h1_2 at the shared tier reserved 2.33 GB in float32 "
                   "and 32.00 GB in float64")


def _main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m grid_rbd._memory", description=(
        "Print the memory one robot handle will ask for, before anything is compiled. An internal prototype: not public "
        "API. A fit covers the pools and the tables only. The report ends with what it does not count, above all the "
        "stacks of the kernels, which the driver reserves at the first launch."))
    parser.add_argument("robot", nargs="?", default="iiwa14", help="iiwa14, go2 or the path of a URDF")
    parser.add_argument("--floating-base", action=argparse.BooleanOptionalAction, default=None, help="default: only for go2")
    parser.add_argument("--backend", choices=("numpy", "jax", "torch"), default="numpy")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--max-batch-size", type=int, default=256, help="capacity of the handle in states")
    parser.add_argument("--slots", type=int, default=None, help="stands for GRID_WORKSPACE_TIMESTEP_SLOTS (default: that variable)")
    parser.add_argument("--context", type=int, action="append", default=[], metavar="SLOTS",
                        help="one more handle.context(workspace_slots=SLOTS); 0 for no cap; repeat for more")
    parser.add_argument("--free-bytes", type=int, default=None, help="free device bytes, for a fit verdict")
    parser.add_argument("--json", action="store_true", help="print the whole report as JSON")
    args = parser.parse_args(argv)

    from . import example_urdf

    shipped = args.robot in ("iiwa14", "go2")
    urdf = example_urdf(args.robot) if shipped else args.robot
    if not Path(urdf).is_file():
        parser.error(f"{urdf} is not a file. Give iiwa14, go2 or the path of a URDF")
    floating = args.floating_base if args.floating_base is not None else args.robot == "go2"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # massless sensor links of the example models
        report = estimate_memory(args.robot if shipped else "robot", urdf, backend=args.backend, workspace_slots=args.slots,
                                 extra_contexts=tuple(args.context), device_free_bytes=args.free_bytes,
                                 floating_base=floating, dtype=args.dtype, max_batch_size=args.max_batch_size)
    print(json.dumps(report, indent=1) if args.json else "\n".join(_lines(report)))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
