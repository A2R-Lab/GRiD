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
- A pointer that holds a slice is only ever used whole. A statement that contains one
  is ``name = slice;``, ``name = test ? slice : nullptr;``, ``function(..., slice, ...);`` or
  ``(void)slice;``, where ``slice`` is such a pointer or ``&pointer[<index>]``, with or without
  a ``reinterpret_cast``. The variable assigned to holds a slice too. Every other statement
  is refused: arithmetic on either side, ``+=``, a constructor, braces, an array of pointers.
- An index into a slice is made of literals, named sizes, ``threadIdx``, ``blockDim`` and
  integers that the state loop declares with ``=`` and only ever sets from the same.
- A ``_single_timing`` kernel may use a fixed offset alone, because its host wrapper
  refuses more than one block.
- A device function receives a slice from its caller, so it uses neither the slot,
  the stride nor the block index.
- Every kernel the host gives the arena to is one of these.

These are text checks, and they do not see everything:

- a state that reaches a slice inside another function, which gets both as arguments;
- an integer that a function or a branch on the state sets;
- a literal offset or index that is simply too large;
- a host wrapper that no longer caps the grid at the number of slices.

``test/slot_sweep`` looks for the results of these on the device.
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
# What an index into a slice may hold besides the kernel's own plain integers.
_FIXED_TERM = re.compile(rf"\b(?:threadIdx|blockDim)\.[xyz]\b|\b\d+\b|\bNUM_TIMESTEPS\b|\b{_NS}[A-Z]\w*<T>\(\)")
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


def _rename_inner_counters(body, states):
    """``body`` with every loop counter that reuses a state's name renamed in its loop."""
    for loop in reversed([m for m in _LOOP.finditer(body) if m[1] in states and "blockIdx" not in m[2]]):
        end = _close(body, loop.start(), "()")
        following = re.compile(r"\s*(?:(?:for|if)\s*\([^;{}]*(?:;[^;{}]*;[^;{}]*)?\)\s*)*\{").match(body, end)
        end = _close(body, following.end() - 1) if following else body.index(";", end)
        body = body[:loop.start()] + re.sub(rf"\b{loop[1]}\b", f"inner_{loop[1]}", body[loop.start():end]) + body[end:]
    return body


def _plain_integers(body):
    """Integers ``body`` declares with ``=`` and sets only from literals, the thread and each other."""
    declared = set(re.findall(r"\b(?:int|unsigned|size_t|auto)\s+(\w+)\s*=(?!=)", body))
    sources = {name: [] for name in declared}
    for name, value in re.findall(r"\b(\w+)\s*(?:[-+*/%|&^]|<<|>>)?=(?!=)\s*([^;]*)", body):
        if name in declared:
            sources[name].append(re.split(r"\)\s*\{", value)[0])  # the end of a loop header
    for counter, start, bound in re.findall(r"\bfor\s*\(\s*(?:(?:const\s+)?\w+\s+)?(\w+)\s*=([^;]*);([^;]*);", body):
        if counter in declared:
            sources[counter].append(bound)
    while True:
        wrong = {name for name in declared if not all(_is_plain(value, declared) for value in sources[name])}
        if not wrong:
            return declared
        declared -= wrong


def _is_plain(expression, integers):
    rest = _FIXED_TERM.sub(" ", expression)
    return not re.search(r"[\[\]{}\"'.]", rest) and set(re.findall(r"[A-Za-z_]\w*", rest)) <= integers


def _without_control(statement):
    """``statement`` after the ``if (...)``, ``for (...)`` or ``else`` in front of it."""
    while True:
        control = re.match(r"\s*(?:else\b|(?:if\s+constexpr|if|for|while)\s*(?=\())", statement)
        if not control:
            return statement.strip()
        statement = statement[control.end() if "else" in control[0] else _close(statement, control.end(), "()"):]


def _slice_problems(body, states, held):
    """Statements that do anything with a held pointer but pass it on whole.

    ``held`` names stand where a slice was taken from the arena."""
    body = _rename_inner_counters(body, states)
    integers = _plain_integers(body[min([m.start() for m in _STATE_LOOP.finditer(body)], default=0):])
    body = re.sub(r"\b(?:reinterpret_cast|static_cast)\s*<[^<>]*>\s*(?=\()", "", body)
    held, size = set(held), 0
    while size != len(held):
        size = len(held)
        name = rf"(?<![\w.>])(?:{'|'.join(map(re.escape, sorted(held)))})\b"
        # Brackets around a pointer alone mean nothing, unless they are a call's.
        while True:
            text = re.sub(rf"(?<![\w>])\(\s*({name}|&\s*{name}\s*\[[^\[\]()]*\])\s*\)", r"\1", body)
            if text == body:
                break
            body = text
        # What is left of a statement once its element accesses are gone.
        pointer = re.compile(rf"&\s*{name}|{name}(?!\s*\[)")
        for assigned in re.finditer(r"\b(\w+)\s*=(?!=)([^;{}]*)", body):
            if pointer.search(assigned[2]):
                held.add(assigned[1])
    whole = rf"(?:{name}|&\s*{name}\s*\[[^\[\]]*\])"
    assignment = re.compile(rf"(?:(?:const\s+|unsigned\s+)*\w+\s*\*\s*)?\w+\s*=\s*(?:\w+\s*\?\s*{whole}\s*:\s*nullptr|{whole})")
    declaration = re.compile(rf"(?:(?:const\s+|unsigned\s+)*\w+\s*\*\s*{name}(?:\s*=(?!=).*)?|{name}\s*=(?!=).*)", re.S)
    reference = re.search(r"[\w>*]\s*&\s*\w+\s*(?:=(?!=)|[({])", body)
    if reference:
        yield f"a reference in a kernel that takes the workspace cannot be followed: {_statement(body, reference.start(), reference.end())}"
    for use in re.finditer(name + r"\s*\[", body):
        index = body[use.end():_close(body, use.end() - 1, "[]") - 1]
        if not _is_plain(index, integers):
            yield f"a workspace slice is indexed with more than plain integers: {_statement(body, use.start(), use.end())}"
    for statement in re.split(r"[;{}]", body):
        if not pointer.search(statement):
            continue
        text = _without_control(statement)
        if assignment.fullmatch(text) or re.fullmatch(rf"\(void\)\s*{name}", text):
            continue
        own = declaration.fullmatch(text)
        if own and not pointer.search(text.split("=", 1)[1] if "=" in text else ""):
            continue  # its declaration, or an assignment of something else
        call = re.match(r"[\w:]+\s*(?:<[^;()]*?>\s*)?(?=\()", text)
        if call and _close(text, call.end(), "()") == len(text) and all(
                re.fullmatch(rf"\s*{whole}\s*", argument) or not pointer.search(argument)
                for argument in _arguments(text[call.end():])):
            continue
        yield f"a workspace slice is not used whole: {' '.join(text.split())[:160]}"


def _problems(name, params, body):
    arenas = [a or b for a, b in _ARENA_PARAMETER.findall(params)]
    strides = {m.start() for m in _STRIDE.finditer(body)}
    if not arenas:
        if strides:
            yield f"{name}: uses the workspace slot or stride without taking the workspace"
        return
    states = set(_STATE_LOOP.findall(body))
    single, taken = name.endswith("_single_timing"), []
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
        if form and not re.match(r"\s*\[", after[form.end():]):
            strides -= {use.end() + m.start() for m in _STRIDE.finditer(form[0])}
            taken.append((use.start(), use.end() + form.end()))
            continue
        yield f"{name}: workspace addressed without the block slot: {_statement(body, use.start(), use.end())}"
    for at in sorted(strides):
        yield f"{name}: the workspace slot or stride is used outside a slice: {_statement(body, at, at)}"
    # From here on a slice is a pointer like any other, named after no variable.
    for start, end in reversed(taken):
        address = re.search(r"&\s*$", body[:start]) if "[" in body[start:end] else None
        body = body[:address.start() if address else start] + " _slice " + body[end:]
    for problem in _slice_problems(body, states, {"_slice"}):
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
