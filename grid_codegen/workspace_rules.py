"""How generated kernels may address the shared workspace arena.

The arena holds one slice per launched block. The host caps the grid at the
number of slices that fit, and each block strides over its states, so a kernel
that loops over states must reach its scratch through ``grid_workspace_slot()``.
Addressing it by state writes past the end whenever fewer slices than states
fit, and the outputs do not show it. A fixed offset is only right in a kernel
that runs as one block.

:func:`check_workspace_addressing` reads the finished header and raises if a
kernel breaks the rule. It knows the few forms the generator writes and refuses
everything else, so it needs no knowledge of control flow or of C++:

- A kernel that loops over states takes its slice as ``&d_workspace[<slot>*<stride>
  + <fixed offsets>]`` or ``d_workspace + <slot>*<stride>``. A fixed offset is a sum of
  named offsets and literal sizes, nothing else is added where the slice is taken, and
  the slot and the stride appear nowhere else.
- A pointer that holds a slice is never moved, nor indexed with the state.
- A ``_single_timing`` kernel may use a fixed offset alone, because its host wrapper
  refuses more than one block.
- A device function receives a slice from its caller, so it uses neither the slot,
  the stride nor the block index.
- Every kernel the host gives the arena to is one of these.

These are text checks. A state that reaches a slice through another function's
arguments is not seen; ``test/slot_sweep`` finds that on the device.
"""
from __future__ import annotations

import re

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_KERNEL = re.compile(r"__global__\s+(?:__\w+__\s*\((?:[^()]|\([^()]*\))*\)\s+)*void\s+(\w+)\s*\(")
_ARENA_PARAMETER = re.compile(r"unsigned\s+char\s*\*\s*(?:__restrict__\s*)?(\w+)|\*\s*(?:__restrict__\s*)?(\w*workspace\w*)")
_STATE_LOOP = re.compile(r"\bfor\s*\(\s*(?:const\s+)?\w+\s+(\w+)\s*=\s*(?:\(\w+\)\s*)?blockIdx\.x\b")
_NS = r"(?:\w+::)*"
_SLOT = rf"{_NS}grid_workspace_slot\(\)\s*\*\s*{_NS}GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>\(\)"
# What a slice may be offset by: named carve offsets and literal sizes.
_OFFSET = rf"(?:{_NS}\w+_OFFSET_BYTES<T>\(\)|\d+(?:\s*\*\s*sizeof\(T\))?)"
_MORE = rf"(?:\s*\+\s*{_OFFSET}(?![\w*(]|\s*\*))*"
_SLICE = re.compile(rf"\s*(?:\[\s*{_SLOT}{_MORE}\s*\]|\+\s*{_SLOT}(?=\s*[;,:)])){_MORE}")
_FIXED = re.compile(rf"\s*(?:\[\s*{_OFFSET}{_MORE}\s*\])?{_MORE}")
# One capacity-sized buffer is allocated per state by the bindings
# (grid_plant_step_hessian), for one kernel.
_PER_STATE_KERNEL = "plant_step_hessian_kernel"
_PER_STATE_SLICE = re.compile(rf"\s*\[\s*k\s*\*\s*{_NS}PLANT_HESSIAN_WORKSPACE_BYTES_PER_TIMESTEP<T>\(\)\s*\]")
# The slot and every per-state size, which only those forms may use.
_STRIDE = re.compile(r"\b(?:grid_workspace_slot|\w+_BYTES_PER_TIMESTEP)\b")
_DEVICE = re.compile(r"((?:\b(?:__\w+__|inline|static|constexpr|const)\s+)*__device__\s[^;{}()]*?)\b(\w+)\s*\(")
_LOOP = re.compile(r"\bfor\s*\(\s*(?:const\s+)?\w+\s+(\w+)\s*=\s*([^;]*);")


def _close(text, start, pair="{}"):
    """Index just past the bracket that closes the first one at or after ``start``."""
    depth = 0
    for at in range(text.index(pair[0], start), len(text)):
        depth += (text[at] == pair[0]) - (text[at] == pair[1])
        if depth == 0:
            return at + 1
    raise ValueError("unbalanced brackets in generated code")


def _statement(text, start, end):
    start = max(text.rfind(c, 0, start) for c in ";{}") + 1
    return " ".join(text[start:end + 100].split(";")[0].split())[:160]


def _mentions(names, text):
    return any(re.search(rf"\b{re.escape(n)}\b", text) for n in names)


def _followed(names, body, keep):
    """``names`` and every variable assigned from an expression that ``keep`` accepts."""
    names, size = set(names), 0
    # Up to the end of the statement, or of the loop header that holds it.
    assignments = re.findall(r"\b(\w+)\s*[-+*]?=(?!=)\s*((?:[^;()]|\((?:[^;()]|\([^;()]*\))*\))*)", body)
    while len(names) != size:
        size = len(names)
        names |= {left for left, right in assignments if left not in names and keep(names, right)}
    return names


def _rename_inner_counters(body, states):
    """``body`` with every loop counter that reuses a state's name renamed in its loop."""
    for loop in reversed([m for m in _LOOP.finditer(body) if m[1] in states and "blockIdx" not in m[2]]):
        end = _close(body, loop.start(), "()")
        following = re.compile(r"\s*(?:(?:for|if)\s*\([^;{}]*(?:;[^;{}]*;[^;{}]*)?\)\s*)*\{").match(body, end)
        end = _close(body, following.end() - 1) if following else body.index(";", end)
        body = body[:loop.start()] + re.sub(rf"\b{loop[1]}\b", f"inner_{loop[1]}", body[loop.start():end]) + body[end:]
    return body


def _slice_problems(body, arenas, states):
    """Pointers that hold a slice stay where they were taken."""
    body = _rename_inner_counters(body, states)
    whole = lambda names, right: any(
        re.search(rf"(?<![\w.>]){re.escape(n)}\b(?!\s*[\[(])", right) for n in names if n not in arenas) or _mentions(arenas, right)
    held = _followed(arenas, body, whole) - set(arenas)
    # A pointer is no index, and a value read from a buffer is no state.
    indices = _followed(states, body, lambda names, right: _mentions(names, re.sub(r"\[[^\]]*\]", "", right))) - held
    for name in sorted(held):
        for use in re.finditer(rf"(\+\+|--)?\s*(?<![\w.>]){re.escape(name)}\b\s*(\+\+|--|[-+]=|[-+]|\[)?", body):
            if use[2] == "[":
                index = body[use.end():_close(body, use.end() - 1, "[]") - 1]
                if not _mentions(indices | {"blockIdx"}, index):
                    continue
            elif not use[1] and not use[2]:
                continue
            elif use[2] in ("+", "-"):
                offset = re.match(r"\s*\d+\s*(?=[;,)])", body[use.end():])
                if offset:
                    continue
            yield f"a workspace slice is moved or indexed by state: {_statement(body, use.start(), use.end())}"


def _problems(name, params, body):
    arenas = [a or b for a, b in _ARENA_PARAMETER.findall(params)]
    strides = {m.start() for m in _STRIDE.finditer(body)}
    if not arenas:
        if strides:
            yield f"{name}: uses the workspace slot or stride without taking the workspace"
        return
    states = set(_STATE_LOOP.findall(body))
    single = name.endswith("_single_timing")
    if not states and not single:
        yield f"{name}: takes the workspace but neither strides over states nor is a single-state kernel"
        return
    for use in re.finditer(rf"\b(?:{'|'.join(arenas)})\b", body):
        after = body[use.end():]
        if re.search(r"\(void\)\s*$", body[:use.start()]) and re.match(r"\s*;", after):
            continue
        if re.match(r"\s*\?", after):
            continue  # a null test
        if name == _PER_STATE_KERNEL and states:
            form = _PER_STATE_SLICE.match(after)
        else:
            # One block has slot 0, so a single-state kernel may use either form.
            form = _SLICE.match(after) or (None if states else _FIXED.match(after))
        # Nothing may be added to the pointer where it is taken.
        if form and re.match(r"\s*(?:[;,:]|\)\s*(?:[;,)]))", after[form.end():]):
            strides -= {use.end() + m.start() for m in _STRIDE.finditer(form[0])}
            continue
        yield f"{name}: workspace addressed without the block slot: {_statement(body, use.start(), use.end())}"
    for at in sorted(strides):
        yield f"{name}: the workspace slot or stride is used outside a slice: {_statement(body, at, at)}"
    for problem in _slice_problems(body, arenas, states):
        yield f"{name}: {problem}"


def _arguments(text):
    """The top-level arguments of ``(a, b, ...)``."""
    out, depth, start = [], 0, 1
    for at, c in enumerate(text):
        depth += (c in "([{") - (c in ")]}")
        if (c == "," and depth == 1) or at == len(text) - 1:
            out.append(text[start:at])
            start = at + 1
    return out


def _launched(code, at):
    """The function named before the ``<<<`` at ``at``."""
    head = code[max(code.rfind(c, 0, at) for c in ";{}") + 1:at].rstrip()
    if head.endswith(">"):
        depth, at = 0, len(head)
        while at and (depth or at == len(head)):
            at -= 1
            depth += (head[at] == ">") - (head[at] == "<")
        head = head[:at].rstrip()
    return re.search(r"\w*$", head)[0]


def _launch_problems(code, kernels, complete):
    """Every kernel the host hands the arena to must be one the rule has read."""
    names = dict(re.findall(r"^[ \t]*#define[ \t]+(\w+)[ \t]+(\w+)[ \t]*$", code, re.M))
    for launch in re.finditer("<<<", code):
        name = _launched(code, launch.start())
        name = names.get(name, name)
        shape_end = code.index(">>>", launch.end())
        opening = code.index("(", shape_end)
        given = _arguments(code[opening:_close(code, opening, "()")])
        places = [i for i, a in enumerate(given) if re.search(r"\bd_\w*workspace\b", a)]
        if not places:
            continue
        if name not in kernels:
            if complete:
                yield f"{name}: launched with the workspace, but its definition was not found"
            continue
        overloads = [p for p in map(_arguments, kernels[name]) if len(p) == len(given)]
        if not any(all(_ARENA_PARAMETER.search(p[i]) for i in places) for p in overloads):
            yield f"{name}: receives the workspace as a parameter the rule does not know"
        if name.endswith("_single_timing"):
            body = code[code.rfind("__host__", 0, launch.start()):launch.start()]
            if "grid_check_single_block(" not in body:
                yield f"{name}: uses fixed workspace offsets, but its wrapper does not refuse several blocks"


def workspace_problems(code, complete=True):
    """Descriptions of every place in ``code`` that addresses the arena wrongly.

    ``complete=False`` is for a source that also launches kernels defined elsewhere."""
    code = _COMMENT.sub(" ", code)
    kernels = list(_KERNEL.finditer(code))
    found, read, outside, last = [], {}, [], 0
    if len(kernels) != len(re.findall(r"\b__global__\b", code)):
        found.append("a kernel's declaration was not recognised, so it could not be checked")
    for kernel in kernels:
        signature_end = _close(code, kernel.end() - 1, "()")
        if code[signature_end:signature_end + 40].lstrip()[:1] != "{":
            continue  # a declaration
        read.setdefault(kernel[1], []).append(code[kernel.end() - 1:signature_end])
        end = _close(code, signature_end)
        found += _problems(kernel[1], code[kernel.end():signature_end], code[signature_end:end])
        outside.append(code[last:signature_end])
        last = end
    if re.search(r"\bgrid_workspace_slot\b(?!\s*\(\s*\)\s*\{)", "".join(outside) + code[last:]):
        found.append("the workspace slot is used outside a kernel")
    for function in _DEVICE.finditer(code):
        signature_end = _close(code, function.end() - 1, "()")
        if "__host__" in function[1] or not re.match(r"\s*(?:const\s*)?\{", code[signature_end:]):
            continue
        body = code[signature_end:_close(code, signature_end)]
        used = _STRIDE.search(body)
        if not used and _ARENA_PARAMETER.search(code[function.end():signature_end]):
            used = re.search(r"\bblockIdx\b", body)
        if used:
            found.append(f"{function[2]}: a device function takes its slice from the caller: {_statement(body, used.start(), used.end())}")
    return found + list(_launch_problems(code, read, complete))


def check_workspace_addressing(header):
    """Raise if any kernel in ``header`` addresses the shared arena wrongly."""
    problems = workspace_problems(header)
    if problems:
        raise RuntimeError("generated kernels address the workspace arena incorrectly:\n  " + "\n  ".join(problems))
