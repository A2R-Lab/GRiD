"""How generated kernels may address the shared workspace arena.

The arena holds one slice per launched block. The host caps the grid at the
number of slices that fit, and each block strides over its states, so a kernel
that loops over states must reach its scratch through ``grid_workspace_slot()``.
Addressing it by state writes past the end whenever fewer slices than states
fit, and the outputs do not show it. A fixed offset is only right in a kernel
that runs as one block.

:func:`check_workspace_addressing` reads the finished header and raises if a
kernel breaks the rule. It follows the arena pointer through local names, so a
slice taken from an already offset pointer is accepted and an unslotted copy of
the base is not.
"""
from __future__ import annotations

import re

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_KERNEL = re.compile(r"__global__\s+(?:__\w+__\s*\((?:[^()]|\([^()]*\))*\)\s+)*void\s+(\w+)\s*\(")
_STATE_LOOP = re.compile(r"\+=\s*gridDim\.x\s*\*\s*gridDim\.y")
_ASSIGN = re.compile(r"^\s*(?:[\w:]+(?:<[^<>]*>)?\s*\*\s*(?:const\s+|__restrict__\s+)*)?(\w+)\s*=(?!=)\s*(.*)$", re.S)
_SLOT = "grid_workspace_slot()"
# One capacity-sized buffer has the arena's parameter name and is allocated per
# state by the bindings (grid_plant_step_hessian).
_PER_STATE_STRIDE = re.compile(r"^k\s*\*\s*PLANT_HESSIAN_WORKSPACE_BYTES_PER_TIMESTEP<T>\(\)")


def _close(text, start, pair="{}"):
    """Index just past the bracket that closes the first one at or after ``start``."""
    depth = 0
    for at in range(text.index(pair[0], start), len(text)):
        depth += (text[at] == pair[0]) - (text[at] == pair[1])
        if depth == 0:
            return at + 1
    raise ValueError("unbalanced brackets in generated code")


def _problems(name, params, body):
    if not re.search(r"\bd_workspace\b", params):
        return
    loops = bool(_STATE_LOOP.search(body))
    if not loops:
        if not name.endswith("_single_timing"):
            yield f"{name}: takes the workspace but neither strides over states nor is a single-state kernel"
        return
    unslotted = {"d_workspace"}
    for statement in re.split(r"[;{}]", body):
        used = [n for n in unslotted if re.search(rf"\b{n}\b", statement)]
        assign = _ASSIGN.match(statement)
        target, value = assign.groups() if assign else (None, statement)
        if not used or re.fullmatch(r"\s*(?:\(void\)\s*\w+\s*)+", statement):
            if target in unslotted and target != "d_workspace":
                unslotted.discard(target)
            continue
        if _SLOT in value:
            unslotted.discard(target)
            continue
        index = re.search(r"\bd_workspace\s*\[(.*)\]", value, re.S)
        if index and _PER_STATE_STRIDE.match(index[1].strip()):
            continue
        if assign and re.fullmatch(r"[\w\s*<>(),]*", value) and not index:
            unslotted.add(target)  # a plain copy of the base: judged where it is used
            continue
        yield f"{name}: workspace addressed without the block slot: {' '.join(statement.split())[:160]}"


def workspace_problems(header):
    """Descriptions of every kernel that addresses the arena wrongly."""
    code = _COMMENT.sub(" ", header)
    kernels = list(_KERNEL.finditer(code))
    found = []
    if len(kernels) != len(re.findall(r"\b__global__\b", code)):
        found.append("a kernel's declaration was not recognised, so it could not be checked")
    for kernel in kernels:
        signature_end = _close(code, kernel.end() - 1, "()")
        if code[signature_end:signature_end + 40].lstrip()[:1] != "{":
            continue  # a declaration
        found += _problems(kernel[1], code[kernel.end():signature_end],
                           code[signature_end:_close(code, signature_end)])
    return found


def check_workspace_addressing(header):
    """Raise if any kernel in ``header`` addresses the shared arena wrongly."""
    problems = workspace_problems(header)
    if problems:
        raise RuntimeError("generated kernels address the workspace arena incorrectly:\n  " + "\n  ".join(problems))
