"""What a kernel does when it is launched with ``MUJOCO_OUTPUT=true``.

A kernel template is ``kernel<T, ..., RESOURCE_TIER, MUJOCO_OUTPUT>`` (the host wrappers
have another order). Many kernels declare the flag for every robot and compile a
conversion only where the generator has one: not in an overload without ``qdd``, not in
most timing kernels, not in the gradient and second-order kernels of a robot with a mimic
joint, and nowhere completely for a ball joint. Launched with ``true``, such a kernel was
the Pinocchio kernel under another name. The host wrappers refuse these calls
(``gen_mjx_refusals``); a program that launches the kernel itself got no error.

:func:`refuse_unconverted_kernels` reads the finished header and gives each such kernel
the compile-time error as the first statement of its body:

- With a ball joint every kernel that declares the flag refuses it. A kernel reorders the
  quaternion of the free root only, and on a fixed base nothing.
- On a fixed base without one the flag is accepted and changes nothing: the two
  conventions are the same numbers, and the kernel compiles to the same code.
- On a floating base a kernel refuses the flag unless its own body, or a function it
  hands the flag to, has a block that is compiled only for MuJoCo. A timing kernel of
  ``_PINOCCHIO_TIMING_KERNELS`` refuses it also when it has such a block, because it has
  fewer of them than the batched kernel.
- A timing kernel reloads its raw inputs at the top of every repetition, so it converts
  only if it does so inside the repetition loop: a conversion ahead of the loop is undone
  before anything reads it (six kernels up to 0.7.7 accepted the flag that way and
  returned neither convention). Such a kernel refuses the flag.
  :func:`timing_kernel_conversions` gives a test what it needs to compare each timing
  kernel with its batched kernel, block for block.
- ``CONVENTION_FREE`` kernels return the same numbers in both conventions by definition
  and keep accepting the flag.

Only a ``static_assert`` is added. The template parameters stay, so a launch that passes
``false`` or nothing compiles as before and to the same device code.

This is a text rule, like ``workspace_rules``: it knows the forms the generator writes
(``if constexpr (MUJOCO_OUTPUT) { ... }`` and ``function<..., MUJOCO_OUTPUT, ...>(``) and
treats every other use of the flag as no conversion. It cannot tell whether a conversion
is right, only that there is one. ``test/test_mujoco_flag_forwarding.py`` reads the result
back with its own parser and ``test/cuda_equivalents/test_cuda_mujoco_flag_slots.py``
compiles the launches.
"""
from __future__ import annotations

import re

from .helpers._code_generation_helpers import _PINOCCHIO_TIMING_KERNELS
from .workspace_rules import _COMMENT, _close

# The cost of an input compares the generalized forces as they are given, with no state
# in it: the Python surface has no MuJoCo twin for it either (abi_specs).
CONVENTION_FREE = frozenset({"quadratic_input_cost_kernel"})

_FUNCTION = re.compile(r"template\s*<([^\n]*)>\s*((?:__\w+__(?:\([^\n]*\))?\s*)+)void\s+(\w+)\s*\(")
_BLOCK = re.compile(r"\bif\s+constexpr\s*\(\s*MUJOCO_OUTPUT\s*\)\s*(?=\{)")
_HANDED_ON = re.compile(r"\b(\w+)<[^;{}()]*\bMUJOCO_OUTPUT\b[^;{}()]*>\s*\(")
# The repetition loop of a timing kernel, up to its opening brace.
_REPETITION = re.compile(r"\bfor\s*\(\s*int\s+rep\s*=[^{}]*\)\s*\{")
# The state loop of a batched kernel (one state per block, striding the grid).
_STATE = re.compile(r"\bfor\s*\(\s*int\s+k\s*=[^{}]*\)\s*\{")
# A MuJoCo-only statement that points at scratch memory and converts nothing. A timing
# kernel has one slice, so it may set the pointer once, ahead of its loop.
_POINTER_SETUP = re.compile(r"\b\w+\s*=\s*reinterpret_cast<T \*>\(&d_workspace\[[^\[\];]*\]\);")
_REGISTERED = re.compile(r"static_cast<void \(\*\)\(([^()]*)\)>\(&(\w+)<[^<>;()]*\btrue>\)")
_AGGREGATE = re.compile(r"\binit_grid_kernel_attrs_checked\s*\(")


class _Function:
    def __init__(self, code, match):
        self.name = match[3]
        self.kernel = "__global__" in match[2]
        self.flag = bool(re.search(r"\b(?:bool|auto)\s+MUJOCO_OUTPUT\b", match[1]))
        closed = _close(code, match.end() - 1, "()")
        self.count = code[match.end():closed - 1].count(",") + 1
        self.opened = code.index("{", closed)
        self.body = code[self.opened + 1:_close(code, self.opened) - 1]


def _converts(function, by_name, seen=()):
    """Whether ``function`` compiles something only for MuJoCo, itself or through a callee."""
    if function in seen:
        return False
    for block in _BLOCK.finditer(function.body):
        if function.body[block.end() + 1:_close(function.body, block.end()) - 1].strip():
            return True
    return any(callee.flag and _converts(callee, by_name, (*seen, function))
               for name in _HANDED_ON.findall(function.body) for callee in by_name.get(name, ()))


def _loops(body, loop):
    """Spans of the bodies of the loops ``loop`` matches, braces included."""
    return [(match.end() - 1, _close(body, match.end() - 1)) for match in loop.finditer(body)]


def _conversions(body, loop):
    """The MuJoCo-only parts of a kernel body, split by where they stand: ``(inside, outside)``
    of the loops ``loop`` matches. A part is the text of a block that does more than point at
    scratch memory, or ``call <name>`` for a function the flag is handed to."""
    spans = _loops(body, loop)
    parts = ([], [])
    for block in _BLOCK.finditer(body):
        text = " ".join(_POINTER_SETUP.sub("", body[block.end() + 1:_close(body, block.end()) - 1]).split())
        if text:
            parts[not any(a <= block.start() < b for a, b in spans)].append(text)
    for call in _HANDED_ON.finditer(body):
        parts[not any(a <= call.start() < b for a, b in spans)].append("call " + call[1])
    return parts


def _converts_in_every_repetition(function, by_name):
    """Whether a timing kernel converts where a repetition can use it: every MuJoCo-only part
    stands inside a repetition loop, and what stands there converts (:func:`_converts`)."""
    spans = _loops(function.body, _REPETITION)
    if not spans or _conversions(function.body, _REPETITION)[1]:
        return False
    inside = _Repetitions(function, "".join(function.body[a:b] for a, b in spans))
    return _converts(inside, by_name)


class _Repetitions:
    """The repetition loops of a timing kernel, read as a body of their own."""
    def __init__(self, function, body):
        self.name, self.kernel, self.flag, self.count, self.body = function.name, True, function.flag, function.count, body


def timing_kernel_conversions(code):
    """For every timing kernel of the header ``code`` that declares the flag and does not
    refuse it: ``(name, arguments, inside, outside, batched)``. ``inside`` and ``outside`` are
    its MuJoCo-only parts in and out of its repetition loops (:func:`_conversions`), and
    ``batched`` the parts of the kernel of the same name and argument count without
    ``_single_timing``, inside its state loop (``None`` if there is no such kernel). A timing
    kernel returns what its batched kernel returns only if ``outside`` is empty and ``inside``
    has the parts of ``batched``."""
    plain = _COMMENT.sub(lambda comment: re.sub(r"[^\n]", " ", comment[0]), code)
    kernels = [f for f in (_Function(plain, match) for match in _FUNCTION.finditer(plain)) if f.kernel]
    rows = []
    for kernel in kernels:
        if not (kernel.name.endswith("_single_timing") and kernel.flag) or re.match(r"\s*static_assert\(!MUJOCO_OUTPUT\b", kernel.body):
            continue
        inside, outside = _conversions(kernel.body, _REPETITION)
        twins = [k for k in kernels if k.name == kernel.name.removesuffix("_single_timing") and k.count == kernel.count]
        rows.append((kernel.name, kernel.count, inside, outside, _conversions(twins[0].body, _STATE)[0] if twins else None))
    return rows


def _message(kernel, kernels, converting, ball):
    name = kernel.name
    launch = f"Launch {name}<...> with MUJOCO_OUTPUT=false and convert its inputs and outputs."
    if ball:
        return f"{name}: the kernels do not reorder the quaternion of a ball joint. {launch}"
    timing = name.endswith("_single_timing")
    what = "this timing kernel has no MuJoCo convention" if timing else "this kernel has no MuJoCo convention on this robot"
    text = f"{name}: {what}: MUJOCO_OUTPUT=true would return the Pinocchio convention. {launch}"
    # Name a kernel that does convert, where there is one.
    batched = [k for k in kernels if k.name == name.removesuffix("_single_timing") and k.count == kernel.count and k in converting]
    other = [k for k in kernels if k.name == name and k.count != kernel.count and k in converting]
    if timing and batched:
        text += f" The batched kernel {batched[0].name} converts."
    elif other:
        text += f" The overload with {other[0].count} arguments converts."
    return text


def refuse_unconverted_kernels(code, *, floating_base, ball_joint):
    """``code`` with a ``static_assert(!MUJOCO_OUTPUT, ...)`` in every kernel that declares
    the flag and would not return the MuJoCo convention. Raises if a kernel cannot be read
    or if the registration of every kernel would instantiate one that refuses the flag."""
    if not (floating_base or ball_joint):
        # Nothing to refuse, so nothing is read: this pass cannot stop the generation of a
        # header it would leave as it is.
        return code
    # Comments become spaces, so that an offset is the same in both texts.
    plain = _COMMENT.sub(lambda comment: re.sub(r"[^\n]", " ", comment[0]), code)
    functions = [_Function(plain, match) for match in _FUNCTION.finditer(plain)]
    kernels = [f for f in functions if f.kernel]
    if len(kernels) != len(re.findall(r"\b__global__\b", plain)):
        raise RuntimeError("a kernel's declaration was not recognised, so its MUJOCO_OUTPUT could not be checked")
    by_name = {}
    for function in functions:
        by_name.setdefault(function.name, []).append(function)
    declared = [k for k in kernels if k.flag and k.name not in CONVENTION_FREE]
    converting = set()
    if not ball_joint:
        converting = {k for k in declared if _converts(k, by_name) and not (
            k.name.endswith("_single_timing") and (
                k.name.split("_kernel")[0] in _PINOCCHIO_TIMING_KERNELS
                or not _converts_in_every_repetition(k, by_name)))}
    refused = [k for k in declared if k not in converting]
    aggregate = _AGGREGATE.search(plain)
    if aggregate:
        opened = plain.index("{", _close(plain, aggregate.end() - 1, "()"))
        named = {(name, signature.count(",") + 1) for signature, name in _REGISTERED.findall(plain[opened:_close(plain, opened)])}
        wrong = sorted(k.name for k in refused if (k.name, k.count) in named)
        if wrong:
            raise RuntimeError("init_grid_kernel_attrs registers kernels that refuse MUJOCO_OUTPUT: " + ", ".join(wrong))
    for kernel in sorted(refused, key=lambda k: k.opened, reverse=True):
        line = plain.rfind("\n", 0, kernel.opened) + 1
        indent = plain[line:kernel.opened][:len(plain[line:kernel.opened]) - len(plain[line:kernel.opened].lstrip())]
        end = code.index("\n", kernel.opened) + 1
        if plain[kernel.opened + 1:end].strip():
            raise RuntimeError(f"{kernel.name}: the body does not start on its own line")
        code = code[:end] + f'{indent}    static_assert(!MUJOCO_OUTPUT, "{_message(kernel, kernels, converting, ball_joint)}");\n' + code[end:]
    return code
