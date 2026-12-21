"""How generated kernels may address the shared workspace arena.

The arena holds one slice per launched block. The host caps the grid at the
number of slices that fit, and each block strides over its states, so a kernel
that loops over states must reach its scratch through ``grid_workspace_slot()``.
Addressing it by state writes past the end whenever fewer slices than states
fit, and the outputs do not show it. A fixed offset is only right in a kernel
that runs as one block.

:func:`check_workspace_addressing` reads the finished header and raises if a
kernel breaks the rule. The rule is strict so that it needs no knowledge of
control flow: in a kernel that loops over states, every single use of an arena
pointer (an ``unsigned char *`` or ``*workspace*`` parameter) is
``d_workspace[<slot>*<stride> ...]`` or the same sum, with the arena's own stride and no other mention of the state index. Copying the
base pointer, or passing it on whole, is refused.
"""
from __future__ import annotations

import re

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_KERNEL = re.compile(r"__global__\s+(?:__\w+__\s*\((?:[^()]|\([^()]*\))*\)\s+)*void\s+(\w+)\s*\(")
_ARENA_PARAMETER = re.compile(r"unsigned\s+char\s*\*\s*(?:__restrict__\s*)?(\w+)|\*\s*(?:__restrict__\s*)?(\w*workspace\w*)")
_STATE_LOOP = re.compile(r"\bfor\s*\(\s*(?:const\s+)?\w+\s+(\w+)\s*=\s*(?:\(\w+\)\s*)?blockIdx\.x\b")
_NS = r"(?:\w+::)*"
_SLICE = re.compile(rf"\s*[\[+]\s*{_NS}grid_workspace_slot\(\)\s*\*\s*{_NS}GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>\(\)\s*(?=[\]+:;)])")
# One capacity-sized buffer is allocated per state by the bindings
# (grid_plant_step_hessian), for one kernel.
_PER_STATE_KERNEL = "plant_step_hessian_kernel"
_PER_STATE_SLICE = re.compile(rf"\s*\[\s*k\s*\*\s*{_NS}PLANT_HESSIAN_WORKSPACE_BYTES_PER_TIMESTEP<T>\(\)\s*\]")


def _close(text, start, pair="{}"):
    """Index just past the bracket that closes the first one at or after ``start``."""
    depth = 0
    for at in range(text.index(pair[0], start), len(text)):
        depth += (text[at] == pair[0]) - (text[at] == pair[1])
        if depth == 0:
            return at + 1
    raise ValueError("unbalanced brackets in generated code")


def _problems(name, params, body):
    arenas = [a or b for a, b in _ARENA_PARAMETER.findall(params)]
    if not arenas:
        return
    states = set(_STATE_LOOP.findall(body))
    if not states:
        if not name.endswith("_single_timing"):
            yield f"{name}: takes the workspace but neither strides over states nor is a single-state kernel"
        return
    for use in re.finditer(rf"\b(?:{'|'.join(arenas)})\b", body):
        after = body[use.end():]
        if re.search(r"\(void\)\s*$", body[:use.start()]) and re.match(r"\s*;", after):
            continue
        if re.match(r"\s*\?", after):
            continue  # a null test
        if name == _PER_STATE_KERNEL and _PER_STATE_SLICE.match(after):
            continue
        if _SLICE.match(after):
            rest = re.split(r"[;,:]", after[_SLICE.match(after).end():], maxsplit=1)[0]
            if not any(re.search(rf"\b{re.escape(k)}\b", rest) for k in states | {"blockIdx"}):
                continue
        start = max(body.rfind(c, 0, use.start()) for c in ";{}") + 1
        statement = " ".join(body[start:use.end() + 100].split(";")[0].split())
        yield f"{name}: workspace addressed without the block slot: {statement[:160]}"


def workspace_problems(code):
    """Descriptions of every kernel in ``code`` that addresses the arena wrongly."""
    code = _COMMENT.sub(" ", code)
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
