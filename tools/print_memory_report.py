#!/usr/bin/env python3
"""Print the memory one robot handle will ask for, before anything is compiled.

    python tools/print_memory_report.py                                   # iiwa14, NumPy, 256 states
    python tools/print_memory_report.py go2 --backend torch --max-batch-size 8 --slots 4 --free-bytes 7051195
    python tools/print_memory_report.py my_robot.urdf --floating-base --dtype float64 --context 0 --context 2 --json

``robot`` is ``iiwa14`` or ``go2`` (the models shipped with grid_rbd) or the path of a URDF. The report comes from
``grid_rbd._memory.estimate_memory``, an internal prototype: its name, arguments and fields are not public API and
may change. It generates the header in a temporary folder and needs no compiler and no GPU.

With ``--free-bytes`` the report says whether the counted bytes fit. A JAX or PyTorch handle asks its framework for
one slab and the framework decides on the slab alone, so two outcomes are printed: the largest slab that fits
together with the tables allocated after it, and the largest slab the framework can grant. A fit covers the pools
and the tables only. Memory that GRiD does not request is listed and not counted: the CUDA context, the framework's
own pool and arrays, and the stacks of the kernels, which the driver reserves at the first launch and which can
reach many GB on a large robot.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings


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


def lines(report):
    """The report as text, one line per item."""
    request, model = report["request"], report["model"]
    yield (f"Memory report for {request['name']}: {request['dtype']}, {'floating' if request['floating_base'] else 'fixed'} base, "
           f"{model['num_vel']} velocity coordinates, backend {request['backend']}, capacity {_n(request['max_batch_size'])} states")
    yield "Internal prototype (grid_rbd._memory.estimate_memory), not public API. Bytes are what GRiD asks its allocators for."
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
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

    import grid_rbd
    from grid_rbd._memory import estimate_memory

    shipped = args.robot in ("iiwa14", "go2")
    urdf = grid_rbd.example_urdf(args.robot) if shipped else args.robot
    floating = args.floating_base if args.floating_base is not None else args.robot == "go2"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # massless sensor links of the example models
        report = estimate_memory(args.robot if shipped else "robot", urdf, backend=args.backend, workspace_slots=args.slots,
                                 extra_contexts=tuple(args.context), device_free_bytes=args.free_bytes,
                                 floating_base=floating, dtype=args.dtype, max_batch_size=args.max_batch_size)
    print(json.dumps(report, indent=1) if args.json else "\n".join(lines(report)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
