"""Does every kernel launch reserve the shared memory its kernel lays out?

A kernel's dynamic shared memory is one block that starts at the same address for
every ``extern __shared__`` array in the kernel and in every device function it
calls. Each of them carves that block from offset 0, so the block must be as large
as the largest carve reachable from the kernel. The launch chooses the size: the
third argument of ``kernel<<<grid, threads, bytes>>>``. A launch that passes fewer
bytes than the largest carve lets the kernel write past its block. On a small
overrun the result is wrong without an error; on a large one the GPU faults.

This module reads a finished header, with no compiler and no GPU, and computes both
sides for every instantiation the generated code can launch:

- ``Header.need(function, binding)`` walks the function body with its template
  arguments bound, follows ``if constexpr`` as the compiler would, replays every
  carve statement (``s_arena_offset = grid_align_up(...)``, ``s_arena_offset += ...``)
  and descends into every function it calls. A device function that carves from a
  pointer its caller passes is charged to the caller: to the caller's dynamic block
  when the caller passes its ``extern __shared__`` array, and against the size of the
  slot when the caller passes a buffer it carved itself.
- ``Header.launches()`` finds every ``<<<...>>>`` and evaluates the reserved bytes.

It knows the forms the generator writes and refuses the others: a condition, a size
or a call it cannot evaluate on a path that reaches shared memory raises
``ReservationError`` instead of being skipped.

What it does not see:

- how many elements of a caller-provided buffer a function really writes: a scratch
  pointer handed to an ``_inner`` is trusted to be as large as the inner assumes,
  unless the inner carves it with the arena statements;
- a kernel launched by code outside the files it is given;
- the registers or the stack of a kernel, and the global workspace, whose plan is
  ``workspace_need`` below.

:func:`check_shared_memory_reservations` is the generation-time gate: it raises when
a launch in the header reserves less than its kernel needs, and when a kernel's
``*_SHARED_MEM_NEED_BYTES`` constant (emitted by :func:`need_constants`) disagrees
with the layout.
"""
from __future__ import annotations

import bisect
import itertools
import re
from dataclasses import dataclass, field

from . import memory_plan

TIERS = {0: "shared", 1: "lite", 2: "minimal"}
SCALARS = {"float": 4, "double": 8}
_SIZEOF = {"float": 4, "double": 8, "int": 4, "unsigned": 4, "char": 1, "bool": 1, "size_t": 8, "uint32_t": 4,
           "int32_t": 4, "uint64_t": 8, "int64_t": 8, "long": 8}
_CONTROL = {"if", "for", "while", "switch", "do", "else", "return", "sizeof", "alignof", "static_assert", "assert",
            "catch", "decltype", "static_cast", "reinterpret_cast", "const_cast", "defined", "__launch_bounds__",
            "__maxnreg__", "__align__", "printf", "fprintf"}


class ReservationError(RuntimeError):
    """The generated code reserves less shared memory than it lays out, or cannot be read."""


class _Unknown(Exception):
    """An expression this module cannot evaluate."""


class Refused(Exception):
    """An instantiation a static_assert of the header refuses: it does not compile, so it is never launched."""


# ---------------------------------------------------------------------------------------------
# text preparation
# ---------------------------------------------------------------------------------------------

def blank_comments_and_strings(text):
    """Comments and the contents of literals become spaces. Offsets and line numbers are kept."""
    out, i, n = list(text), 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out[i:j] = " " * (j - i)
            i = j
        elif c == "/" and text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out[i:j] = [ch if ch == "\n" else " " for ch in text[i:j]]
            i = j
        elif c == '"' or (c == "'" and not (i and (text[i - 1].isalnum() or text[i - 1] == "_"))):
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            out[i + 1:j] = [ch if ch == "\n" else " " for ch in text[i + 1:j]]
            i = j + 1
        else:
            i += 1
    return "".join(out)


def preprocess(text, defines=None):
    """The text a compiler keeps under ``defines``, with every other line blanked. Returns ``(text, macros)``."""
    clean = blank_comments_and_strings(text).split("\n")
    # a macro body that continues over several lines is no code of the header
    for number, line in enumerate(clean):
        if line.rstrip().endswith("\\"):
            clean[number] = clean[number].rstrip()[:-1]
            if number + 1 < len(clean) and not clean[number].lstrip().startswith("#"):
                clean[number] = ""
            follow = number + 1
            if clean[number].lstrip().startswith("#") or clean[number] == "":
                while follow < len(clean):
                    more = clean[follow].rstrip().endswith("\\")
                    clean[follow] = "\\" if more else ""
                    if not more:
                        break
                    follow += 1
    macros = dict(defines or {})
    kept = [""] * len(clean)
    for number, line in memory_plan.active_lines("\n".join(clean), macros):
        if not line.lstrip().startswith("#"):
            kept[number - 1] = line
    return "\n".join(kept), macros


def _close(text, start, pair="{}"):
    depth = 0
    for at in range(start, len(text)):
        depth += (text[at] == pair[0]) - (text[at] == pair[1])
        if depth == 0:
            return at + 1
    raise ReservationError(f"unbalanced {pair} in generated code near {text[start:start + 60]!r}")


def _angle_close(text, start):
    """Index past the ``>`` closing the ``<`` at ``start``; parentheses hide comparison signs."""
    depth, at = 0, start
    while at < len(text):
        c = text[at]
        if c in "([{":
            at = _close(text, at, {"(": "()", "[": "[]", "{": "{}"}[c])
            continue
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
            if depth == 0:
                return at + 1
        elif c in ";":
            break
        at += 1
    raise ReservationError(f"unbalanced <> near {text[start:start + 60]!r}")


def split_arguments(text):
    """Split at the commas outside (), [], {} and outside the <> of a template argument list."""
    parts, depth, angle, last = [], 0, 0, 0
    for at, c in enumerate(text):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "<" and depth == 0 and at and (text[at - 1].isalnum() or text[at - 1] == "_") \
                and text[at + 1:at + 2] not in ("<", "="):
            angle += 1
        elif c == "<" and angle and depth == 0:
            angle += 1
        elif c == ">" and angle and depth == 0:
            angle -= 1
        elif c == "," and depth == 0 and angle == 0:
            parts.append(text[last:at].strip())
            last = at + 1
    tail = text[last:].strip()
    if tail or parts:
        parts.append(tail)
    return parts


# ---------------------------------------------------------------------------------------------
# declarations
# ---------------------------------------------------------------------------------------------

@dataclass
class Function:
    name: str
    scope: str                 # namespaces and structs, "grid::" or "grid_plant::arena<T>::"
    template: list             # [(kind, name, default or None)]
    params: list               # parameter names in order
    defaults: int              # how many trailing parameters have a default
    kind: str                  # "kernel", "device", "host", "constexpr", "other"
    start: int                 # offset of the body's opening brace
    end: int
    line: int
    header: str
    decl: int = 0              # offset where the declaration (its comment included) begins
    tree: list | None = None

    @property
    def qualified(self):
        return self.scope + self.name


@dataclass
class Need:
    """What one instantiation takes from the block's shared memory, in bytes."""
    dynamic: int = 0                      # from offset 0 of the dynamic block
    static: int = 0                       # __shared__ arrays of fixed size
    pointers: dict = field(default_factory=dict)   # parameter -> bytes carved from the pointer passed
    source: str = ""                      # the function whose carve is the largest
    slots: list = field(default_factory=list)      # (function, slot, capacity, carved) where carved > capacity
    kernels: list = field(default_factory=list)    # launches met on the way (a host function)

    def take(self, bytes_, source):
        if bytes_ > self.dynamic:
            self.dynamic, self.source = bytes_, source


_TEMPLATE_KINDS = ("typename", "class")


def _template_parameters(text):
    """``typename T, int TIER = X, auto FLAG = false`` -> [(kind, name, default)]."""
    out = []
    for part in split_arguments(text):
        if not part:
            continue
        default = None
        m = re.match(r"(.*?[^=!<>])=(?!=)(.*)$", part, re.S)
        if m:
            part, default = m[1].strip(), m[2].strip()
        words = part.replace("...", " ").split()
        name = words[-1] if len(words) > 1 else ""
        kind = " ".join(words[:-1]) if len(words) > 1 else words[0]
        out.append((kind, name, default))
    return out


def _parameters(text):
    names, defaults = [], 0
    for part in split_arguments(text):
        if not part or part == "void":
            continue
        has_default = re.search(r"[^=!<>]=(?!=)", part) is not None
        part = re.split(r"(?<![=!<>])=(?!=)", part)[0]
        part = re.sub(r"\[[^\]]*\]", "", part).strip()
        m = re.search(r"(\w+)\s*$", part)
        names.append(m[1] if m else "")
        defaults += int(has_default)
    return names, defaults


class Header:
    """The declarations of one or more generated files, and their evaluation."""

    def __init__(self, sources, defines=None, scalar=None):
        """``sources`` is the header text, or ``[(file name, text), ...]`` read in order as one program.

        With ``scalar`` ("float" or "double") the files' own ``T`` has that type, as in the bindings."""
        if isinstance(sources, str):
            sources = [("grid.cuh", sources)]
        self.macros, self.scalar, self.sources, pieces, at = dict(defines or {}), scalar, [], [], 0
        for name, text in sources:
            piece, self.macros = preprocess(text, self.macros)
            self.sources.append((at, name))
            pieces.append(piece)
            at += len(piece) + 1
        self.text = "\n".join(pieces)
        self.functions = {}        # name -> [Function]
        self.constexprs = {}       # name -> [(template, params, body text)]
        self.values = {}           # name -> expression text or int
        self.members = {}          # (struct, specialization text or None) -> {member: expression}
        self.enums = {}            # enum name -> {member: value}
        self.templates = set()     # names that take <...>
        self._line_starts = None
        self._need = {}
        self.launch_offsets = set()     # statements with a launch that some instantiation reached
        self.refuse = True              # a false static_assert ends the instantiation
        self._calls = {}
        self._used = {}
        self._relaxed = {}
        self._scan(0, len(self.text), "")
        if scalar is not None:
            self.values["T"] = scalar
        for name, value in self.macros.items():
            if value and name not in self.values:
                self.values[name] = value

    # -- reading declarations ----------------------------------------------------------------
    def line_of(self, offset):
        if self._line_starts is None:
            self._line_starts = [0] + [m.end() for m in re.finditer("\n", self.text)]
        return bisect.bisect_right(self._line_starts, offset)

    def where(self, offset):
        """``file:line`` of an offset of the joined text."""
        start, name = [source for source in self.sources if source[0] <= offset][-1]
        return f"{name}:{self.line_of(offset) - self.line_of(start) + 1}"

    def _scan(self, start, end, scope):
        """Read the declarations between two offsets of one namespace or struct."""
        text, at, begin = self.text, start, start
        while at < end:
            c = text[at]
            if c == ";":
                self._declaration(text[begin:at].strip(), scope)
                begin = at = at + 1
            elif c == "(":
                at = _close(text, at, "()")
            elif c == "<" and re.search(r"\btemplate\s*$", text[begin:at]):
                at = _angle_close(text, at)
            elif c == "{":
                head = " ".join(text[begin:at].split())
                close = _close(text, at)
                self._braced(head, at, close, scope, begin)
                at = close
                # "};" after a struct or an enum
                rest = re.match(r"\s*;", text[at:at + 8])
                if rest:
                    at += rest.end()
                begin = at
            elif c == "}":
                begin = at = at + 1
            else:
                at += 1

    def _braced(self, head, start, end, scope, begin=0):
        m = re.match(r"(?:inline\s+)?namespace\s*(\w*)$", head)
        if m:
            self._scan(start + 1, end - 1, scope + (m[1] + "::" if m[1] else ""))
            return
        if head.startswith("extern") and "(" not in head:      # extern "C" {
            self._scan(start + 1, end - 1, scope)
            return
        m = re.match(r"(?:typedef\s+)?enum\s+(?:class\s+|struct\s+)?(\w+)?(?:\s*:\s*[\w:]+)?$", head)
        if m:
            table, value = {}, -1
            for part in split_arguments(self.text[start + 1:end - 1]):
                if not part:
                    continue
                name, _, given = part.partition("=")
                value = self._eval(given, {}) if given.strip() else value + 1
                table[name.strip()] = value
                if "class" not in head and "struct" not in head.split(m[1] or "")[0]:
                    self.values.setdefault(name.strip(), value)
            self.enums[m[1] or ""] = table
            return
        template, rest = self._split_template(head)
        m = re.match(r"(?:struct|class|union)\s+(\w+)\s*(<.*>)?(?:\s*:\s*[^{]*)?$", rest)
        if m:
            if template is not None:
                self.templates.add(m[1])
            special = " ".join(m[2][1:-1].split()) if m[2] else None
            table = self.members.setdefault((m[1], special), {})
            body = self.text[start + 1:end - 1]
            for d in re.finditer(r"static\s+const(?:expr)?\s+[\w:]+\s+(\w+)\s*=\s*([^;]+);", body):
                table[d[1]] = d[2].strip()
            self._scan(start + 1, end - 1, scope + m[1] + "::")
            return
        if "(" not in rest or rest.split("(")[0].split()[-1:] == ["operator"]:
            return
        self._function(template, rest, start, end, scope, begin)

    @staticmethod
    def _split_template(head):
        template = None
        while True:
            m = re.match(r"template\s*<", head)
            if not m:
                return template, head.strip()
            close = _angle_close(head, m.end() - 1)
            params = _template_parameters(head[m.end():close - 1])
            template = params if template is None else template + params
            head = head[close:].strip()

    def _function(self, template, rest, start, end, scope, begin=0):
        # the parameter list is the last balanced (...) of the header; the name stands before it
        close = rest.rfind(")")
        if close < 0:
            return
        depth, open_ = 0, None
        for at in range(close, -1, -1):
            depth += (rest[at] == ")") - (rest[at] == "(")
            if depth == 0:
                open_ = at
                break
        if open_ is None:
            return
        before = rest[:open_].rstrip()
        m = re.search(r"([\w:~]+)\s*$", before)
        if not m or m[1] in _CONTROL or rest[close + 1:].strip() not in ("", "const", "noexcept", "const noexcept"):
            return
        name = m[1].split("::")[-1]
        if name in _CONTROL:
            return
        params, defaults = _parameters(rest[open_ + 1:close])
        kind = ("kernel" if "__global__" in before else "constexpr" if re.search(r"\bconstexpr\b", before)
                else "device" if "__device__" in before else "host" if "__host__" in before else "other")
        if template is not None:
            self.templates.add(name)
        function = Function(name, scope, template or [], params, defaults, kind, start, end,
                            self.line_of(start), rest, begin)
        if kind == "constexpr":
            body = self.text[start + 1:end - 1].strip()
            self.constexprs.setdefault(name, []).append(function)
            function.tree = body
            if "__device__" not in before and "__host__" not in before:
                return
        self.functions.setdefault(name, []).append(function)

    def _declaration(self, text, scope):
        text = " ".join(text.split())
        template, rest = self._split_template(text)
        m = re.match(r"(?:(?:static|inline|extern)\s+)*const(?:expr)?\s+(?:unsigned\s+)?[\w:]+\s+(\w+)\s*=\s*(.+)$", rest)
        if m and template is None:
            if self.values.setdefault(m[1], m[2]) != m[2]:
                self.values[m[1]] = _Unknown(f"{m[1]} has two definitions")

    # -- evaluating expressions --------------------------------------------------------------
    def _eval(self, text, env):
        return _Evaluator(self, text, env).run()

    def value(self, name, env):
        if name in env:
            value = env[name]
            if isinstance(value, _Lazy):
                value = env[name] = value.get(self)
            return value
        if name in ("true", "false"):
            return name == "true"
        if name == "nullptr":
            return 0
        if name in SCALARS or name in _SIZEOF:
            return name
        if name in self.values:
            value = self.values[name]
            if isinstance(value, _Unknown):
                raise value
            if isinstance(value, str) and value not in SCALARS:
                self.values[name] = _Unknown(f"{name} is defined by itself")
                try:
                    value = self._eval(value, {})
                finally:
                    self.values[name] = value
            return value
        raise _Unknown(f"the name {name} has no value here")

    def call_constexpr(self, name, targs, args, env):
        if name == "grid_align_up":
            return (args[0] + args[1] - 1) // args[1] * args[1]
        if name == "grid_shared_arena_bytes":
            size = SCALARS[targs[0]] if targs else None
            if size is None:
                raise _Unknown("grid_shared_arena_bytes needs its scalar type")
            t_count, int_count, extra = (list(args) + [0, 0])[:3]
            offset = size * t_count
            if int_count > 0:
                offset = (offset + 3) // 4 * 4 + 4 * int_count
            if extra > 0:
                offset = (offset + 15) // 16 * 16 + extra
            return (offset + 15) // 16 * 16
        if name in ("max", "min"):
            return (max if name == "max" else min)(args)
        # a namespace-scope constexpr function is a function of its arguments alone
        key = (name, tuple(targs), tuple(args), env.get("T") if not targs else None)
        if key in self._calls:
            return self._calls[key]
        self._calls[key] = value = self._call_constexpr(name, targs, args, env)
        return value

    def _call_constexpr(self, name, targs, args, env):
        candidates = [f for f in self.constexprs.get(name, [])
                      if len(f.params) - f.defaults <= len(args) <= len(f.params) and len(targs) <= len(f.template)]
        if not candidates:
            raise _Unknown(f"no constexpr function {name} takes these arguments")
        results = set()
        for function in candidates:
            inner = self.bind(function, targs, env)
            inner.update(zip(function.params, args))
            m = re.fullmatch(r"return\s+(.+);", function.tree, re.S)
            if not m:
                raise _Unknown(f"constexpr function {name} is more than one return statement")
            results.add(self._eval(m[1], inner))
        if len(results) != 1:
            raise _Unknown(f"the overloads of {name} disagree")
        return results.pop()

    def member(self, struct, targs_text, targs, name, env):
        """``struct<args>::name``: the explicit specialization for these values, else the primary template."""
        for (owner, special), table in self.members.items():
            if owner != struct or special is None or name not in table:
                continue
            try:
                if [self._eval(part, {}) for part in split_arguments(special)] == list(targs):
                    return self._eval(table[name], {})
            except _Unknown:
                continue
        table = self.members.get((struct, None), {})
        if name not in table:
            raise _Unknown(f"{struct}<{targs_text}>::{name} is not a constant of the header")
        return self._eval(table[name], {})

    def bind(self, function, targs, env):
        """The template arguments of one instantiation: explicit ones, then the defaults in order."""
        bound = {}
        for index, (kind, name, default) in enumerate(function.template):
            if index < len(targs):
                bound[name] = targs[index]
            elif default is not None:
                bound[name] = self._eval(default, bound)
            elif kind in _TEMPLATE_KINDS and "T" in env and name == "T":
                bound[name] = env["T"]          # deduced from the arguments, which share the caller's scalar
            elif kind in _TEMPLATE_KINDS and "T" in env:
                bound[name] = env["T"]
            else:
                raise _Unknown(f"{function.name}: the template argument {name} is not given and has no default")
        return bound

    # -- bodies ------------------------------------------------------------------------------
    def tree(self, function):
        if function.tree is None:
            function.tree = _Body(self.text, function.start + 1, function.end - 1).nodes
        return function.tree

    def need(self, function, binding):
        # a template parameter the body never names cannot change what the body does
        used = self._used.get(id(function))
        if used is None:
            words = set(re.findall(r"[A-Za-z_]\w*", self.text[function.start:function.end]))
            used = self._used[id(function)] = tuple(sorted(name for _, name, _ in function.template if name in words))
        key = (id(function), tuple(str(binding.get(name)) for name in used))
        if key not in self._need:
            self._need[key] = None      # a recursive call takes nothing new from the arena
            try:
                walker = _Walker(self, function, dict(binding))
                walker.block(self.tree(function))
                walker.finish()
            except BaseException:
                del self._need[key]
                raise
            self._need[key] = walker.result
        return self._need[key] or Need()

    def need_unrefused(self, function, binding):
        """``need`` where no static_assert ends an instantiation: a size for arguments that do not compile too."""
        try:
            return self.need(function, binding)
        except Refused:
            saved, self._need, self.refuse = self._need, self._relaxed, False
            try:
                return self.need(function, binding)
            finally:
                self._need, self.refuse = saved, True

    def resolve(self, name, qualifier, count, caller):
        """The functions a call may mean: same name, a matching number of arguments."""
        found = [f for f in self.functions.get(name, [])
                 if len(f.params) - f.defaults <= count <= len(f.params)]
        if qualifier:
            exact = [f for f in found if f.scope.endswith(qualifier) or f.scope.split("<")[0].endswith(qualifier)]
            found = exact or found
        elif caller is not None:
            near = [f for f in found if f.scope == caller.scope]
            found = near or found
        return found

    def kernels(self):
        return [f for group in self.functions.values() for f in group if f.kind == "kernel"]

    def domain(self, function, scalars=("float", "double"), fixed=None):
        """Every template argument list worth evaluating: both flags, three tiers, every integrator."""
        fixed = fixed or {}
        choices = []
        for kind, name, default in function.template:
            if name in fixed:
                choices.append([fixed[name]])
            elif kind in _TEMPLATE_KINDS:
                choices.append([self.scalar] if self.scalar else list(scalars))
            elif "TIER" in name and kind in ("int", "auto"):
                choices.append([0, 1, 2])
            elif kind == "bool" or (kind == "auto" and default in ("true", "false")):
                choices.append([False, True])
            elif kind.split("::")[-1] in self.enums:
                choices.append(sorted(self.enums[kind.split("::")[-1]].values()))
            elif default is not None:
                choices.append([None])          # evaluated from the default
            elif self.instantiated(function, len(choices)):
                choices.append(self.instantiated(function, len(choices)))
            else:
                raise ReservationError(f"{function.qualified} (line {function.line}): no values are known for "
                                       f"the template parameter '{kind} {name}'")
        for combination in itertools.product(*choices):
            binding = {}
            for (kind, name, default), value in zip(function.template, combination):
                binding[name] = self._eval(default, binding) if value is None else value
            yield binding


def _instantiated(self, function, index):
    """The literal values the files give one template parameter of a function, where it has no default."""
    found = set()
    for m in re.finditer(r"\b%s\s*<(?!<)" % re.escape(function.name), self.text):
        try:
            parts = split_arguments(self.text[m.end():_angle_close(self.text, m.end() - 1) - 1])
            found.add(self._eval(parts[index], {}))
        except (ReservationError, _Unknown, IndexError):
            continue
    return sorted(found, key=str)


Header.instantiated = _instantiated


class _Lazy:
    """A local constant, evaluated when a size or a condition first reads it."""

    def __init__(self, text, env):
        self.text, self.env = text, env

    def get(self, header):
        return header._eval(self.text, self.env)


# ---------------------------------------------------------------------------------------------
# expressions
# ---------------------------------------------------------------------------------------------

_TOKEN = re.compile(r"\s*(?:(0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)([uUlLfF]*)|([A-Za-z_]\w*)"
                    r"|(::|&&|\|\||<<|>>|[=!<>]=|[-+*/%&|^~!<>?:(),\[\].]))")
_LEVELS = [("||",), ("&&",), ("|",), ("^",), ("&",), ("==", "!="), ("<", ">", "<=", ">="), ("<<", ">>"),
           ("+", "-"), ("*", "/", "%")]
_CASTS = {"size_t", "int", "bool", "unsigned", "long", "T", "float", "double", "uint32_t", "int32_t", "uint64_t"}


_TOKENS = {}     # expression text -> tokens


class _Evaluator:
    """Integer constant expressions as the generator writes them. Template arguments may be types."""

    def __init__(self, header, text, env):
        self.header, self.env, self.text = header, env, text
        self.i, self.no_gt = 0, 0
        self.toks = _TOKENS.get(text)
        if self.toks is not None:
            return
        self.toks, at = [], 0
        text = text.strip()
        while at < len(text):
            m = _TOKEN.match(text, at)
            if m is None:
                raise _Unknown(f"cannot read {text!r} at {text[at:at + 20]!r}")
            if m[1] is not None:
                if "." in m[1] or "e" in m[1].lower() and not m[1].lower().startswith("0x"):
                    raise _Unknown(f"{text!r} is not an integer expression")
                self.toks.append(int(m[1], 0))
            else:
                self.toks.append(m[3] or m[4])
            at = m.end()
        _TOKENS[self.text] = self.toks

    def run(self):
        value = self.ternary()
        if self.i != len(self.toks):
            raise _Unknown(f"cannot read {self.text!r}: stopped at {self.toks[self.i:self.i + 4]}")
        return value

    def peek(self, offset=0):
        return self.toks[self.i + offset] if self.i + offset < len(self.toks) else None

    def take(self, want):
        if self.peek() != want:
            raise _Unknown(f"expected {want!r} in {self.text!r}, found {self.toks[self.i:self.i + 3]}")
        self.i += 1

    def ternary(self):
        test = self.binary(0)
        if self.peek() != "?":
            return test
        self.i += 1
        yes = self.guarded(bool(test))
        self.take(":")
        no = self.guarded(not test)
        return yes if test else no

    def guarded(self, live):
        """A branch the compiler does not instantiate may name things that have no value."""
        if live:
            return self.ternary()
        try:
            return self.ternary()
        except _Unknown:
            # skip to the end of the dead branch: the ':' or ')' or ',' that closes it at depth 0
            depth = 0
            while self.i < len(self.toks):
                tok = self.toks[self.i]
                if tok in ("(", "["):
                    depth += 1
                elif tok in (")", "]"):
                    if depth == 0:
                        break
                    depth -= 1
                elif tok in (":", ",") and depth == 0:
                    break
                self.i += 1
            return 0

    def binary(self, level):
        if level == len(_LEVELS):
            return self.unary()
        left = self.binary(level + 1)
        while self.peek() in _LEVELS[level] and not (self.no_gt and self.peek() in (">", ">>")):
            op = self.peek()
            self.i += 1
            if op in ("&&", "||") and bool(left) == (op == "||"):
                saved = self.env
                try:
                    self.binary(level + 1)        # read, not evaluated
                except _Unknown:
                    self.skip_operand()
                finally:
                    self.env = saved
                left = op == "||"
                continue
            right = self.binary(level + 1)
            left = self.apply(op, left, right)
        return left

    def skip_operand(self):
        depth = 0
        while self.i < len(self.toks):
            tok = self.toks[self.i]
            if tok in ("(", "["):
                depth += 1
            elif tok in (")", "]"):
                if depth == 0:
                    return
                depth -= 1
            elif depth == 0 and tok in ("?", ":", ",", "||", "&&"):
                return
            self.i += 1

    def apply(self, op, x, y):
        if isinstance(x, str) or isinstance(y, str):
            if op in ("==", "!="):
                return (x == y) == (op == "==")
            raise _Unknown(f"{op} on a type in {self.text!r}")
        x, y = int(x), int(y)
        if op in ("/", "%") and y == 0:
            raise _Unknown(f"division by zero in {self.text!r}")
        return {"||": lambda: bool(x or y), "&&": lambda: bool(x and y), "|": lambda: x | y, "^": lambda: x ^ y,
                "&": lambda: x & y, "==": lambda: x == y, "!=": lambda: x != y, "<": lambda: x < y,
                ">": lambda: x > y, "<=": lambda: x <= y, ">=": lambda: x >= y, "<<": lambda: x << y,
                ">>": lambda: x >> y, "+": lambda: x + y, "-": lambda: x - y, "*": lambda: x * y,
                "/": lambda: x // y if (x >= 0) == (y > 0) else -(-x // y), "%": lambda: x % y}[op]()

    def type_name(self):
        """Read ``T``, ``int``, ``const T *``, ``grid::robotModel<T>`` and return what sizeof needs."""
        words, pointer = [], False
        while self.peek() is not None and self.peek() not in (")", ">", ","):
            tok = self.peek()
            if tok == "*":
                pointer = True
            elif tok == "<":
                depth = 0
                while True:
                    depth += (self.peek() == "<") - (self.peek() == ">")
                    self.i += 1
                    if depth == 0:
                        break
                continue
            elif isinstance(tok, str) and tok not in ("const", "::", "unsigned", "typename"):
                words.append(tok)
            self.i += 1
        if pointer:
            return "pointer"
        name = words[-1] if words else "int"
        return self.env.get(name, name) if name == "T" or name in self.env else name

    def sizeof(self, name):
        if name == "pointer":
            return 8
        if isinstance(name, str) and name in _SIZEOF:
            return _SIZEOF[name]
        raise _Unknown(f"sizeof({name}) is not known here")

    def unary(self):
        tok = self.peek()
        if tok is None:
            raise _Unknown(f"{self.text!r} ends early")
        self.i += 1
        if isinstance(tok, int):
            return tok
        if tok == "-":
            return -self.unary()
        if tok == "+":
            return self.unary()
        if tok == "!":
            return not self.unary()
        if tok == "~":
            return ~self.unary()
        if tok == "(":
            # a C cast: (size_t)x, (int)x
            if self.peek() in _CASTS and self.peek(1) == ")" and self.peek(2) not in (None, ")", ",", "?", ":") \
                    and self.peek(2) not in [op for level in _LEVELS for op in level]:
                kind = self.peek()
                self.i += 2
                return self.cast(kind, self.unary())
            saved, self.no_gt = self.no_gt, 0
            value = self.ternary()
            self.no_gt = saved
            self.take(")")
            return value
        if tok in ("sizeof", "alignof"):
            self.take("(")
            name = self.type_name()
            self.take(")")
            return self.sizeof(name)
        if tok in ("static_cast", "reinterpret_cast", "const_cast"):
            self.take("<")
            kind = self.type_name()
            self.take(">")
            self.take("(")
            saved, self.no_gt = self.no_gt, 0
            value = self.ternary()
            self.no_gt = saved
            self.take(")")
            return self.cast(kind, value)
        if not isinstance(tok, str) or not re.match(r"[A-Za-z_]", tok):
            raise _Unknown(f"cannot read {self.text!r} at {tok!r}")
        return self.name(tok)

    def cast(self, kind, value):
        if isinstance(value, str):
            return value
        if kind == "bool":
            return bool(value)
        return int(value)

    def template_arguments(self):
        """After ``name``: the values between < and >, or None when no argument list follows."""
        if self.peek() != "<":
            return None
        self.i += 1
        self.no_gt += 1
        args = []
        try:
            while self.peek() != ">":
                if self.peek() == ">>":
                    raise _Unknown(f"nested template arguments in {self.text!r}")
                args.append(self.ternary())
                if self.peek() == ",":
                    self.i += 1
        finally:
            self.no_gt -= 1
        self.take(">")
        return args

    def name(self, tok):
        header, qualifier = self.header, []
        while self.peek() == "::":
            qualifier.append(tok)
            self.i += 1
            tok = self.peek()
            self.i += 1
        if tok in ("unsigned", "long") and self.peek() in _CASTS:      # unsigned int(...)
            tok = self.peek()
            self.i += 1
        if qualifier and qualifier[-1] in header.enums and tok in header.enums[qualifier[-1]]:
            return header.enums[qualifier[-1]][tok]
        if tok in _CASTS and tok not in self.env and self.peek() == "(":
            self.i += 1
            saved, self.no_gt = self.no_gt, 0
            value = self.ternary()
            self.no_gt = saved
            self.take(")")
            return self.cast(tok, value)
        targs, targs_at = None, self.i
        if tok in header.templates or tok in ("grid_shared_arena_bytes",):
            targs = self.template_arguments()
        if targs is not None and self.peek() == "::":
            self.i += 1
            member = self.peek()
            self.i += 1
            return header.member(tok, self.text, targs, member, self.env)
        if self.peek() == "(" and (tok in header.constexprs or tok in ("grid_align_up", "grid_shared_arena_bytes",
                                                                         "max", "min")):
            self.i += 1
            saved, self.no_gt = self.no_gt, 0
            args = []
            while self.peek() != ")":
                args.append(self.ternary())
                if self.peek() == ",":
                    self.i += 1
            self.no_gt = saved
            self.take(")")
            return header.call_constexpr(tok, targs or [], args, self.env)
        if targs is not None:
            raise _Unknown(f"{tok}<...> is not a constexpr call in {self.text!r}")
        del targs_at
        return header.value(tok, self.env)


# ---------------------------------------------------------------------------------------------
# function bodies
# ---------------------------------------------------------------------------------------------

class _Body:
    """A body as nested statements: ("stmt", text, offset), ("block", nodes), ("if", [(condition, nodes)])."""

    def __init__(self, text, start, end):
        self.text, self.end = text, end
        self.nodes, at = self.block(start, end)

    def skip(self, at, end):
        while at < end and self.text[at].isspace():
            at += 1
        return at

    def block(self, at, end):
        nodes = []
        while True:
            at = self.skip(at, end)
            if at >= end:
                return nodes, at
            node, at = self.statement(at, end)
            if node is not None:
                nodes.append(node)

    def branch(self, at, end):
        """The statement or braced block that follows a condition or an else."""
        at = self.skip(at, end)
        if self.text[at] == "{":
            close = _close(self.text, at)
            return self.block(at + 1, close - 1)[0], close
        node, at = self.statement(at, end)
        return ([node] if node is not None else []), at

    def statement(self, at, end):
        text = self.text
        if text[at] == "{":
            close = _close(text, at)
            return ("block", self.block(at + 1, close - 1)[0]), close
        # "else if constexpr" after an ordinary if: the else arm is itself a compile-time choice
        m = re.compile(r"(?:else\s+)?if\s*constexpr\s*\(").match(text, at)
        if m:
            arms = []
            while True:
                close = _close(text, m.end() - 1, "()")
                condition = " ".join(text[m.end():close - 1].split())
                nodes, at = self.branch(close, end)
                arms.append((condition, nodes))
                rest = self.skip(at, end)
                e = re.compile(r"else\b").match(text, rest)
                if not e:
                    return ("if", arms), at
                after = self.skip(e.end(), end)
                m = re.compile(r"if\s*constexpr\s*\(").match(text, after)
                if m:
                    continue
                nodes, at = self.branch(e.end(), end)
                arms.append((None, nodes))
                return ("if", arms), at
        # an ordinary statement ends at ';', or at the '{' of the block it controls
        scan = at
        while scan < end:
            c = text[scan]
            if c == "(":
                scan = _close(text, scan, "()")
            elif c == "[":
                scan = _close(text, scan, "[]")
            elif c == ";":
                return ("stmt", " ".join(text[at:scan].split()), at), scan + 1
            elif c == "{":
                head = " ".join(text[at:scan].split())
                if re.search(r"=\s*$", head) or re.search(r"\]\s*$", head) and "(" not in head.split("]")[-1]:
                    # an initializer list: part of the statement
                    scan = _close(text, scan)
                    continue
                close = _close(text, scan)
                return ("block", [("stmt", head, at)] + self.block(scan + 1, close - 1)[0]), close
            else:
                scan += 1
        return ("stmt", " ".join(text[at:end].split()), at), end


_CARVE = re.compile(r"\bs_arena_offset\b|\bextern\s+__shared__\b|\b__shared__\b|<<<")
_ALIGN = re.compile(r"s_arena_offset = (?:\w+::)*grid_align_up\(s_arena_offset, (.+)\)$")
_ADVANCE = re.compile(r"s_arena_offset \+= (.+)$")
_START = re.compile(r"size_t s_arena_offset = (.+)$")
_BASE = re.compile(r"unsigned char \*\s*s_arena = reinterpret_cast<unsigned char \*>\((\w+)\)$")
_EXTERN = re.compile(r"extern __shared__ (?:__align__\(\d+\) )?[\w ]+?\b(\w+)\[\]$")
_STATIC = re.compile(r"__shared__ (?:__align__\((\d+)\) )?([\w:]+(?: \w+)*?) (\w+)\[(.+)\]$")
_SLOT = re.compile(r"(?:(?:T|int|unsigned char) \*\s*)?((?:\w+\.)?\w+) = (?:(?:\w+::)*grid_arena_ptr<\w+>\(s_arena, s_arena_offset\)"
                   r"|reinterpret_cast<\w+ \*>\(s_arena \+ s_arena_offset\))$")
_LOCAL = re.compile(r"(?:static )?(?:const(?:expr)? )?(?:unsigned )?(?:int|bool|size_t) (\w+) = (.+)$"
                    r"|(?:static )?const(?:expr)? auto (\w+) = (.+)$")
_ASSIGNED = re.compile(r"(?:\+\+|--)?(\w+)\s*(?:[-+*/%|&^]|<<|>>)?=(?!=)|(\w+)(?:\+\+|--)$")
_CHECK = re.compile(r"assert\((\(?)s_arena_offset (==|<=) (.+)\)$")
_CALL = re.compile(r"(?<![\w.])((?:\w+::)*)(\w+)\s*(?=[<(])")
_ALIAS = re.compile(r"(?:const )?auto (\w+) = (?:static_cast<void \(\*\)\(.*\)>\()?&?((?:\w+::)*\w+_kernel\w*\s*<.*>)\)?$")


class _Walker:
    """Replays one instantiation: constants, the arena carve, the calls and the launches."""

    def __init__(self, header, function, binding):
        self.header, self.function, self.env = header, function, binding
        self.result = Need()
        self.offset = None          # the running offset of the carve in progress
        self.base = None            # None: the dynamic block; a name: a pointer of the caller
        self.peak = 0
        self.accounted = set()
        self.arenas = set()         # names of this function's extern __shared__ arrays
        self.slots = {}             # buffer -> [offset, bytes] carved from the dynamic block
        self.open_slot = None
        self.aliases = {}           # variable -> kernel expression

    def fail(self, message, offset=None):
        where = f"{self.function.qualified} ({self.header.where(offset if offset is not None else self.function.start)})"
        binding = ", ".join(f"{k}={v}" for k, v in self.env.items() if not isinstance(v, _Lazy))
        raise ReservationError(f"{where} with <{binding}>: {message}")

    def evaluate(self, text, offset):
        try:
            return self.header._eval(text, self.env)
        except _Unknown as problem:
            self.fail(f"cannot evaluate '{text}': {problem}", offset)

    @staticmethod
    def touches(nodes):
        """Does this piece of a body carve, declare shared memory, call anything or launch?"""
        for node in nodes:
            if node[0] == "stmt":
                if _CARVE.search(node[1]) or "(" in node[1]:
                    return True
            elif node[0] == "block":
                if _Walker.touches(node[1]):
                    return True
            elif any(_Walker.touches(nodes) for _, nodes in node[1]):
                return True
        return False

    def relevant(self, nodes):
        """2 when a branch carves, or calls or launches something that reaches shared memory; 1 when it
        only holds a static_assert, which may refuse the instantiation."""
        level = 0
        for node in nodes:
            if node[0] == "stmt":
                text = node[1]
                if _CARVE.search(text) or _LOCAL.match(text) or _ALIAS.match(text):
                    return 2
                for m in _CALL.finditer(text):
                    if m[2] not in _CONTROL and any(self.header.reaches(f) for f in self.header.functions.get(m[2], [])):
                        return 2
                if text.startswith("static_assert"):
                    level = 1
            elif node[0] == "block":
                level = max(level, self.relevant(node[1]))
            else:
                level = max([level] + [self.relevant(nodes) for _, nodes in node[1]])
            if level == 2:
                return 2
        return level

    def block(self, nodes):
        for node in nodes:
            if node[0] == "stmt":
                self.statement(node[1], node[2])
            elif node[0] == "block":
                self.block(node[1])
            else:
                self.conditional(node[1])

    def conditional(self, arms):
        level = max(self.relevant(nodes) for _, nodes in arms)
        if not level:
            return
        for condition, nodes in arms:
            if condition is None:
                self.block(nodes)
                return
            try:
                taken = self.header._eval(condition, self.env)
            except _Unknown as problem:
                if level == 1:
                    return
                self.fail(f"cannot decide 'if constexpr ({condition})', which guards shared memory: {problem}")
            if taken:
                self.block(nodes)
                return

    def close_carve(self):
        if self.offset is None:
            return
        if self.base is None:
            self.accounted.add("s_arena")
            self.result.take(self.peak, self.function.qualified)
        else:
            previous = self.result.pointers.get(self.base, 0)
            self.result.pointers[self.base] = max(previous, self.peak)
        self.offset, self.open_slot = None, None

    def finish(self):
        self.close_carve()
        unseen = self.arenas - self.accounted
        if unseen:
            self.fail(f"dynamic shared array without a measured layout: {sorted(unseen)}")

    def statement(self, text, offset):
        if text.startswith("static_assert"):
            condition = split_arguments(text[text.index("(") + 1:text.rindex(")")])[0]
            try:
                holds = self.header._eval(condition, self.env)
            except _Unknown:
                return
            if not holds and NEED_NAMESPACE + "::" in condition:
                self.fail(f"the reservation assertion does not hold: static_assert({condition})", offset)
            if not holds and self.header.refuse:
                raise Refused(f"{self.function.qualified}: static_assert({condition})")
            return
        if not text or text.startswith(("printf", "fprintf")):
            return
        m = _EXTERN.match(text)
        if m:
            self.arenas.add(m[1])
            if m[1] != "s_arena":
                return
            self.close_carve()
            self.base = None
            return
        m = _STATIC.match(text) if text.startswith("__shared__") else None
        if m:
            kind = self.header.value("T", self.env) if m[2] == "T" else m[2].split()[-1]
            if kind not in _SIZEOF:
                self.fail(f"a static shared array of unknown element type: {text}", offset)
            size = _SIZEOF[kind]
            align = max(size, int(m[1] or 0))
            count = self.evaluate(m[4], offset)
            self.result.static = (self.result.static + align - 1) // align * align + size * count
            return
        if "__shared__" in text:
            # several declarations on one line, as the mjx staging buffers
            self.fail(f"a shared-memory declaration this check does not read: {text}", offset)
        m = _BASE.match(text)
        if m:
            self.close_carve()
            self.base = m[1]
            if m[1] not in self.function.params:
                self.fail(f"an arena carved from '{m[1]}', which is not a parameter", offset)
            return
        m = _START.match(text)
        if m:
            if self.offset is not None:
                self.close_carve()
                self.base = None
            self.offset = self.peak = self.evaluate(m[1], offset)
            return
        if "s_arena_offset" in text:
            if self.offset is None:
                self.fail(f"a carve statement before its start: {text}", offset)
            m = _ALIGN.match(text)
            if m:
                self.offset = (self.offset + (a := self.evaluate(m[1], offset)) - 1) // a * a
                return
            m = _ADVANCE.match(text)
            if m:
                step = self.evaluate(m[1], offset)
                if step < 0:
                    self.fail(f"a negative carve step: {text}", offset)
                if self.open_slot is not None and self.base is None:
                    self.slots[self.open_slot] = [self.offset, step]
                self.open_slot = None
                self.offset += step
                self.peak = max(self.peak, self.offset)
                return
            m = _SLOT.match(text)
            if m:
                self.open_slot = m[1]
                return
            m = _CHECK.match(text)
            if m:
                declared = self.evaluate(m[3][:-1] if m[1] else m[3], offset)
                if (m[2] == "==" and declared != self.offset) or (m[2] == "<=" and self.offset > declared):
                    self.fail(f"the layout assertion '{text}' does not hold: the carve ends at {self.offset} "
                              f"and the assertion names {declared}", offset)
                return
            if text == "(void)s_arena_offset":
                return
            self.fail(f"a carve statement this check does not read: {text}", offset)
        m = _LOCAL.match(text)
        if m:
            self.env[m[1] or m[3]] = _Lazy(m[2] or m[4], self.env)
        else:
            m = _ASSIGNED.match(text)
            name = m and (m[1] or m[2])
            if name and isinstance(self.env.get(name), _Lazy):
                self.env[name] = _Lazy(f"value_of_{name}_after_an_assignment", {})     # no longer a constant
        m = _ALIAS.match(text)
        if m:
            self.aliases[m[1]] = m[2]
        if "<<<" in text:
            self.launch(text, offset)
            return
        self.calls(text, offset)

    # -- calls -------------------------------------------------------------------------------
    def calls(self, text, offset):
        for m in _CALL.finditer(text):
            name = m[2]
            if name in _CONTROL or name not in self.header.functions:
                continue
            at, targs_text = m.end(), None
            if text[at] == "<":
                try:
                    close = _angle_close(text, at)
                except ReservationError:
                    continue
                targs_text, at = text[at + 1:close - 1], close
                while at < len(text) and text[at] == " ":
                    at += 1
            if at >= len(text) or text[at] != "(":
                continue                    # the address of a function, not a call
            if text[:m.start()].rstrip().endswith(("void", "T", "int", "bool", "size_t", "auto", "*", "&", "dim3")) \
                    and not text[:m.start()].rstrip().endswith(("return", "=", "(", ",")) and m.start() > 0 \
                    and re.search(r"(?:^|[\s(,])(?:void|T|int|bool|size_t|auto|dim3|cudaError_t)\s*[*&]?\s*$", text[:m.start()]):
                continue                    # a declaration
            args = split_arguments(text[at + 1:_close(text, at, "()") - 1])
            self.call(name, m[1], targs_text, args, offset)

    def call(self, name, qualifier, targs_text, args, offset):
        candidates = self.header.resolve(name, qualifier, len(args), self.function)
        if not candidates:
            return
        for callee in candidates:
            if callee.kind == "constexpr" or not self.header.reaches(callee):
                continue
            binding = self.bind(callee, targs_text, offset)
            if binding is None:
                continue
            need = self.header.need(callee, binding)
            self.merge(callee, need, args, offset)

    def bind(self, callee, targs_text, offset):
        targs = []
        if targs_text is not None:
            for part in split_arguments(targs_text):
                targs.append(self.evaluate(part, offset))
        if len(targs) > len(callee.template):
            return None
        try:
            return self.header.bind(callee, targs, self.env)
        except _Unknown as problem:
            self.fail(f"cannot bind the call to {callee.qualified}: {problem}", offset)

    def merge(self, callee, need, args, offset):
        result = self.result
        if need.dynamic:
            result.take(need.dynamic, need.source)
        result.static += need.static
        result.slots += [s for s in need.slots if s not in result.slots]
        result.kernels += need.kernels
        for parameter, bytes_ in need.pointers.items():
            if not bytes_:
                continue
            index = callee.params.index(parameter)
            argument = args[index] if index < len(args) else ""
            argument = re.sub(r"^reinterpret_cast<[^>]*>\((.*)\)$", r"\1", argument).strip()
            argument = re.sub(r"^\(\s*(?:unsigned char|T|void)\s*\*\s*\)\s*", "", argument)
            if argument in self.arenas:
                self.accounted.add(argument)
                result.take(bytes_, callee.qualified)
            elif argument in self.function.params:
                result.pointers[argument] = max(result.pointers.get(argument, 0), bytes_)
            elif argument in self.slots:
                capacity = self.slots[argument][1]
                if bytes_ > capacity:
                    result.slots.append((self.function.qualified, argument, capacity, bytes_, callee.qualified))
            elif argument in ("nullptr", "NULL", "0"):
                self.fail(f"{callee.qualified} carves {bytes_} bytes from its '{parameter}', and is passed null", offset)
            else:
                self.fail(f"{callee.qualified} carves {bytes_} bytes from its '{parameter}', and this check cannot "
                          f"tell what '{argument}' points to", offset)

    # -- launches ----------------------------------------------------------------------------
    def launch(self, text, offset):
        for m in re.finditer(r"((?:\w+::)*\w+)\s*(<(?!<<))?", text):
            at = m.end()
            targs_text = None
            if m[2]:
                try:
                    close = _angle_close(text, at - 1)
                except ReservationError:
                    continue
                targs_text, at = text[at:close - 1], close
            if not text.startswith("<<<", at):
                continue
            end = text.index(">>>", at)
            self.header.launch_offsets.add(offset)
            config = split_arguments(text[at + 3:end])
            name = m[1].split("::")[-1]
            if name in self.aliases and targs_text is None:
                alias = self.aliases[name]
                name = alias.split("<")[0].strip().split("::")[-1]
                targs_text = alias[alias.index("<") + 1:alias.rindex(">")]
            name = self.header.macros.get(name) or name          # a kernel named through a macro
            kernels = [f for f in self.header.functions.get(name, []) if f.kind == "kernel"]
            if not kernels:
                self.fail(f"a launch of '{m[1]}', which is no kernel of the header: {text[:120]}", offset)
            arguments = split_arguments(text[text.index("(", end) + 1:_close(text, text.index("(", end), "()") - 1])
            kernels = [k for k in kernels if len(k.params) == len(arguments)] or kernels
            reserved_text = shown = config[2] if len(config) > 2 else "0"
            if isinstance(self.env.get(reserved_text), _Lazy):
                shown = self.env[reserved_text].text        # the expression a local was set from
            body = self.header.text[self.function.start:self.function.end]
            opts_in = bool(re.search(r"\bgrid_rbd_(?:allow_smem|prepare_plant)\s*\(|\bcudaFuncSetAttribute\s*\(", body))
            for kernel in kernels:
                binding = self.bind(kernel, targs_text, offset)
                if binding is None:
                    continue
                self.result.kernels.append(Launch(self.function, kernel, binding, shown,
                                                  self.evaluate(reserved_text, offset), self.header.where(offset),
                                                  opts_in))
            return
        self.fail(f"a launch this check does not read: {text[:160]}", offset)


@dataclass
class Launch:
    host: Function
    kernel: Function
    binding: dict
    reserved_text: str
    reserved: int
    site: str
    opts_in: bool = False      # the launching function raises the kernel's shared-memory limit itself


def _reaches(self, function, _seen=None):
    """Whether a body, or anything it calls, declares or carves shared memory or launches a kernel. A text test."""
    cache = self.__dict__.setdefault("_reaches_cache", {})
    if id(function) in cache:
        return cache[id(function)]
    seen = _seen if _seen is not None else set()
    if id(function) in seen:
        return False
    seen.add(id(function))
    body = self.text[function.start:function.end]
    found = bool(re.search(r"\b__shared__\b|\bs_arena_offset\b|<<<", body))
    if not found:
        for m in _CALL.finditer(body):
            if m[2] in self.functions and m[2] != function.name and m[2] not in _CONTROL:
                if any(_reaches(self, callee, seen) for callee in self.functions[m[2]] if callee.kind != "constexpr"):
                    found = True
                    break
    if _seen is None or found:
        cache[id(function)] = found
    return found


Header.reaches = _reaches


# ---------------------------------------------------------------------------------------------
# reserved against needed
# ---------------------------------------------------------------------------------------------

def _label(header, binding):
    """Template arguments as a reader writes them: T=float, IT=RK4, RESOURCE_TIER=lite."""
    names = {value: name for name, value in header.enums.get("IntegratorType", {}).items()}
    parts = []
    for name, value in binding.items():
        if isinstance(value, _Lazy):
            continue
        if name == "IT":
            value = names.get(value, value)
        elif "TIER" in name:
            value = TIERS.get(value, value)
        elif isinstance(value, bool):
            value = str(value).lower()
        parts.append(f"{name}={value}")
    return ", ".join(parts)


@dataclass
class Report:
    rows: list              # one per launch site, kernel instantiation and reserved size
    problems: list          # what could not be read, and launches nothing explains: each fails the gate
    uninstantiated: list    # (site, function, refusal) launches that no instantiation that compiles reaches

    def short(self):
        return [row for row in self.rows if row["short"]]

    def overflows(self):
        return sorted({tuple(slot) for row in self.rows for slot in row["slots"]})


def analyse(header):
    """Every launch reachable from every host function, over the function's template arguments.

    A row holds the bytes the launch reserves, the bytes the kernel and everything it calls
    lay out from the start of the dynamic block, the kernel's static shared arrays and the
    functions the launch was reached from."""
    rows, problems, refusals = {}, [], {}
    for group in list(header.functions.values()):
        for function in group:
            if function.kind in ("kernel", "device", "constexpr") or not header.reaches(function):
                continue
            try:
                bindings = list(header.domain(function))
            except (ReservationError, _Unknown) as problem:
                problems.append(f"{function.qualified} ({header.where(function.start)}): {problem}")
                continue
            for binding in bindings:
                try:
                    reached = header.need(function, binding)
                except Refused as refusal:
                    refusals.setdefault(id(function), str(refusal))
                    continue
                except ReservationError as problem:
                    problems.append(str(problem))
                    continue
                for launch in reached.kernels:
                    try:
                        need = header.need(launch.kernel, launch.binding)
                    except Refused as refusal:
                        refusals.setdefault(id(launch.host), str(refusal))
                        continue
                    except ReservationError as problem:
                        problems.append(str(problem))
                        continue
                    key = (launch.site, launch.kernel.qualified, _label(header, launch.binding), launch.reserved)
                    row = rows.setdefault(key, {
                        "site": launch.site, "host": launch.host.qualified, "kernel": launch.kernel.qualified,
                        "arguments": _label(header, launch.binding),
                        "scalar": launch.binding.get("T", header.scalar),
                        "tier": next((TIERS.get(v, v) for k, v in launch.binding.items() if "TIER" in k), None),
                        "reserved_expression": launch.reserved_text, "reserved": launch.reserved,
                        "needed": need.dynamic, "needed_by": need.source, "static": need.static,
                        "short": max(0, need.dynamic - launch.reserved), "slots": list(need.slots),
                        "opts_in": launch.opts_in, "reached_from": []})
                    if function.qualified not in row["reached_from"]:
                        row["reached_from"].append(function.qualified)
    # every launch in the compiled text was reached, or a static_assert explains why it never is
    uninstantiated = []
    reached = sorted(header.launch_offsets)
    for m in re.finditer("<<<", header.text):
        at = bisect.bisect_right(reached, m.start())
        if at and ";" not in header.text[reached[at - 1]:m.start()]:
            continue
        owner = next((f for group in header.functions.values() for f in group
                      if f.start <= m.start() < f.end and f.kind != "constexpr"), None)
        site = header.where(m.start())
        if owner is not None and id(owner) in refusals:
            uninstantiated.append((site, owner.qualified, refusals[id(owner)]))
        else:
            problems.append(f"the launch at {site}" + (f" in {owner.qualified}" if owner else "")
                            + " was not read: no instantiation of its function reaches it")
    return Report(list(rows.values()), sorted(set(problems)), uninstantiated)


def kernel_needs(header):
    """What every kernel instantiation lays out: ``{kernel name: (template, {argument values: bytes})}``.

    Overloads of one name are folded with ``max``; an instantiation a static_assert refuses needs 0."""
    needs = {}
    # Two handwritten wrapper kernels launch these device functions directly.
    # Their dynamic arenas are the complete transitive device requirements.
    entries = header.kernels()
    for name in ("f_ext_body_runtime_device", "f_ext_body_device"):
        entries.extend(f for f in header.functions.get(name, ()) if f.kind == "device")
    for kernel in entries:
        template = [(kind, name, default) for kind, name, default in kernel.template]
        known = needs.setdefault(kernel.name, (kernel, template, {}))
        if [t[:2] for t in known[1]] != [t[:2] for t in template]:
            raise ReservationError(f"the overloads of {kernel.qualified} take different template parameters")
        for binding in header.domain(kernel):
            need = header.need_unrefused(kernel, binding).dynamic
            key = tuple(binding[name] for _, name, _ in template)
            known[2][key] = max(known[2].get(key, 0), need)
    return needs


NEED_NAMESPACE = "shared_memory_need"


def _need_expression(header, template, table, index=0):
    """A constant expression over the template parameters that returns ``table``'s bytes."""
    values = set(table.values())
    if len(values) == 1:
        return f"static_cast<size_t>({values.pop()})"
    while len({key[index] for key in table}) == 1:
        index += 1
    kind, name, _ = template[index]
    groups = {}
    for key, bytes_ in table.items():
        groups.setdefault(key[index], {})[key] = bytes_
    parts = [(value, _need_expression(header, template, sub, index + 1)) for value, sub in groups.items()]
    if len({text for _, text in parts}) == 1:
        return parts[0][1]
    def test(value):
        if kind in _TEMPLATE_KINDS:
            return f"sizeof({name}) == {SCALARS[value]}"
        if isinstance(value, bool):
            return name if value else f"!{name}"
        return f"static_cast<int>({name}) == {int(value)}"
    text = parts[-1][1]
    for value, sub in reversed(parts[:-1]):
        text = f"(({test(value)}) ? {sub} : {text})"
    return text


def need_constants(header, indent="    "):
    """The lines of ``namespace shared_memory_need``: one constexpr function per kernel, with the
    kernel's own template parameters, that returns the bytes the kernel and the device functions
    it calls lay out from the start of its dynamic shared memory."""
    lines = [
        "// What each kernel lays out in its dynamic shared memory, in bytes, for the template arguments",
        "// it is instantiated with: the largest arena carved by the kernel and by every device function",
        "// it calls. Derived from the kernel bodies of this header (grid_codegen/shared_memory_rules.py).",
        "// A launch must reserve at least this: kernel<...><<<blocks, threads, bytes>>> with",
        "// bytes >= " + NEED_NAMESPACE + "::kernel<...>(). The generated launches assert it.",
        "namespace " + NEED_NAMESPACE + " {",
    ]
    for name, (kernel, template, table) in sorted(kernel_needs(header).items()):
        parameters = ", ".join(f"{kind} {pname}" + (f" = {default}" if default is not None else "")
                               for kind, pname, default in template)
        lines.append(f"{indent}template <{parameters}> __host__ __device__ constexpr size_t {name}() "
                     f"{{ return {_need_expression(header, template, table)}; }}")
    lines.append("}")
    return lines


# ---------------------------------------------------------------------------------------------
# the compile-time assertion at every launch, and the generation-time gate
# ---------------------------------------------------------------------------------------------

_MESSAGE = "{kernel}: the launch reserves less shared memory than the kernel lays out"


def _kernel_before(code, at):
    """The kernel expression that ends at ``at``: ``(start, qualified name, template arguments text)``."""
    end = at
    while end and code[end - 1] == " ":
        end -= 1
    start, targs = end, ""
    if end and code[end - 1] == ">":
        depth = 0
        for start in range(end - 1, -1, -1):
            depth += (code[start] == ">") - (code[start] == "<")
            if depth == 0:
                break
        else:
            return None
        targs = code[start:end]
    m = re.search(r"((?:\w+::)*\w+)\s*$", code[:start])
    return (m.start(1), m[1], targs) if m else None


def guard_launches(text, namespace, known, aliases=True):
    """Put ``static_assert(reserved >= <namespace>::shared_memory_need::kernel<...>(), ...)`` before every
    launch of a kernel named in ``known``. Returns ``(text, guarded, skipped)``.

    The assertion stands in the block of the launch: on a line of its own when the launch
    statement starts its line, and in front of the launch when it follows a ``{`` or a ``;`` on
    the same line. Launches written as one-line arms of an ordinary ``if``/``else`` chain get
    their assertions on the lines before the chain: every arm of a run-time ``if`` is compiled
    with the function, and the lines between a launch and its error check stay as they were.
    The arms of an ``if constexpr`` keep theirs inside, where only the chosen arm is checked.
    Any other form is refused: an assertion placed after a braceless ``if`` would become its
    body. A launch that already has its assertion is left alone."""
    raw, code = text.split("\n"), blank_comments_and_strings(text).split("\n")
    out, guarded, skipped = [], 0, []
    chain = None        # index in ``out`` of the line that opens the if/else chain being read

    def constant_local(number, name):
        """Is the nearest declaration of ``name`` above the launch a const or constexpr one?"""
        for back in range(number - 1, max(number - 120, -1), -1):
            m = re.search(r"\b(const\s+|constexpr\s+)?(?:size_t|int)\s+%s\s*=" % re.escape(name), code[back])
            if m:
                return bool(m[1])
        return False

    for number, (line, bare) in enumerate(zip(raw, code)):
        at = bare.find("<<<")
        if at < 0:
            out.append(line)
            continue
        found = _kernel_before(bare, at)
        if found is None:
            raise ReservationError(f"line {number + 1}: a launch this pass does not read: {line.strip()[:120]}")
        start, name, targs = found
        if not targs and aliases:            # auto kernel = static_cast<...>(&grid::name<T>);
            for back in range(number - 1, max(number - 60, -1), -1):
                m = re.search(r"\bauto\s+%s\s*=.*?((?:\w+::)*\w+_kernel\w*)\s*(<[^;()]*>)\s*\)?\s*;" % re.escape(name), code[back])
                if m:
                    name, targs = m[1], m[2]
                    break
        kernel = name.split("::")[-1]
        if not (known(kernel) if callable(known) else kernel in known):
            skipped.append((number + 1, name))
            out.append(line)
            continue
        launch, last = bare[at:], number
        while ">>>" not in launch:
            last += 1
            launch += " " + code[last].strip()
        config = split_arguments(launch[3:launch.index(">>>")])
        reserved = config[2] if len(config) > 2 else "0"
        if re.fullmatch(r"\w+", reserved) and not reserved.isdigit():
            if not constant_local(number, reserved):
                raise ReservationError(f"line {number + 1}: the launch of {kernel} reserves '{reserved}', which is not "
                                       f"declared 'const size_t {reserved} = <constant>;' above it: the compiler "
                                       "could not check the size")
        check = (f"static_assert({reserved} >= {namespace}::{NEED_NAMESPACE}::{kernel}{targs}(), "
                 f"\"{_MESSAGE.format(kernel=kernel)}\");")
        before = bare[:start].strip()
        arm = re.match(r"(if\s*\(|else\b)", before) and "constexpr" not in before and before.endswith(("{", ";"))
        if arm and before.startswith("if"):
            chain = len(out)
        elif not (arm and chain is not None and re.match(r"(if\s*\(|else\b)", code[number - 1].strip() or "x")):
            chain = None if not arm else chain
            arm = arm and chain is not None
        if check in line or (out and out[-1].strip() == check) or \
                (arm and any(l.strip() == check for l in out[max(0, chain - 12):chain])):
            out.append(line)
            guarded += 1
            continue
        if arm:
            out.insert(chain, line[:len(line) - len(line.lstrip())] + check)
            chain += 1
            out.append(line)
            guarded += 1
            continue
        previous = next((c.strip() for c in reversed(code[:number]) if c.strip()), "")
        if not before:
            if previous and not previous.endswith((";", "{", "}", ":")) and not previous.startswith("#"):
                raise ReservationError(f"line {number + 1}: the launch of {kernel} continues the statement "
                                       f"'{previous[:80]}'; this pass cannot place its assertion")
            out.append(line[:len(line) - len(line.lstrip())] + check)
            out.append(line)
        elif before.endswith(("{", ";")):
            out.append(line[:start] + check + " " + line[start:])
        else:
            raise ReservationError(f"line {number + 1}: the launch of {kernel} follows '{before[:80]}' without "
                                   "braces; this pass cannot place its assertion")
        guarded += 1
    return "\n".join(out), guarded, skipped


def guard_wrapper_launches(text, namespace="grid"):
    """The bindings' wrapper source, or a generated region of it, with the assertion before every
    launch of a header kernel. The kernels the wrapper defines itself have no need constant and
    are left alone; the CPU test of this module checks their launches from the text.

    A launch size held in a local must be ``const size_t name = <constant expression>;`` so
    that the compiler can compare it: anything else is refused here."""
    own = set(re.findall(r"__global__\s+void\s+(\w+)\s*\(", blank_comments_and_strings(text))) | {
        "grid_rbd_tool_fext_kernel", "grid_rbd_contact_fext_kernel", "grid_rbd_stamp_kernel"}
    return guard_launches(text, namespace, lambda kernel: kernel not in own)[0]


def _failures(header, report, declared=None):
    """Every reason the text must not be compiled, as sentences."""
    failures = list(report.problems)
    for row in report.short():
        failures.append(f"{row['kernel']}<{row['arguments']}> launched at {row['site']} reserves {row['reserved']} bytes "
                        f"({row['reserved_expression']}) and lays out {row['needed']} (in {row['needed_by']}): "
                        f"{row['short']} bytes short")
    for function, slot, capacity, carved, callee in report.overflows():
        failures.append(f"{callee} carves {carved} bytes from the {capacity}-byte buffer '{slot}' of {function}")
    needs = kernel_needs(header)
    for name in sorted(set(declared or {}) - set(needs)):
        failures.append(f"a launch size is declared for {name}, which is no kernel of the text")
    for name, (kernel, template, table) in needs.items():
        size = (declared or {}).get(name)
        constant = [f for f in header.constexprs.get(name, []) if f.scope.endswith(NEED_NAMESPACE + "::")]
        for key, need in table.items():
            binding = {pname: value for (_, pname, _), value in zip(template, key)}
            if constant:
                stated = header._eval(f"{name}<{', '.join(pname for _, pname, _ in template)}>()", dict(binding))
                if stated != need:
                    failures.append(f"{NEED_NAMESPACE}::{name}<{_label(header, binding)}> is {stated} and the kernel lays out {need}")
            if size is not None:
                try:
                    reserved = header._eval(size, dict(binding))
                except _Unknown as problem:
                    failures.append(f"the launch size of {name}, '{size}', cannot be evaluated: {problem}")
                    break
                if reserved < need:
                    failures.append(f"{name}<{_label(header, binding)}>: its launch size {size} is {reserved} bytes "
                                    f"and the kernel lays out {need}: {need - reserved} bytes short")
    return failures


def _raise(failures):
    if failures:
        shown = "\n  ".join(failures[:20])
        raise ReservationError(f"{len(failures)} shared-memory reservation failure(s):\n  {shown}")


def guard_header(text, declared=None):
    """The generation-time gate and the compile-time one: check the finished header, then return it
    with ``namespace shared_memory_need`` and an assertion before every launch.

    Raises ``ReservationError`` when a launch of the header reserves less than its kernel lays
    out, when a size in ``declared`` (kernel -> the expression its launches outside the header
    use) is below the kernel's need for either scalar type, when a function carves more than
    the slot it was given, and when something on the way could not be read. The constants are
    placed before the first kernel, where the types and defaults of every kernel's template
    parameters are declared."""
    if "namespace " + NEED_NAMESPACE in text:
        raise ReservationError("the header already holds its shared-memory need constants")
    header = Header(text, {"GRID_CUDA_DEBUG_LAYOUT": "1"})
    kernels = header.kernels()
    if not kernels:
        return text
    _raise(_failures(header, analyse(header), declared))
    first = min(kernels, key=lambda k: k.decl)
    namespace = first.scope.split("::")[0]
    lines = text.split("\n")
    at = header.line_of(first.decl)            # the line after the declaration that precedes the first kernel
    depth = sum(bool(re.match(r"\s*#\s*if", l)) - bool(re.match(r"\s*#\s*endif", l)) for l in lines[:at])
    if depth:
        raise ReservationError("the first kernel stands inside a preprocessor condition; the need constants "
                               "would not be visible to every launch")
    lines[at:at] = ["    " + line for line in need_constants(header)] + [""]
    guarded_text, guarded, skipped = guard_launches("\n".join(lines), namespace, set(kernel_needs(header)), aliases=False)
    if skipped:
        raise ReservationError(f"launches of kernels without a need constant: {skipped[:5]}")
    return guarded_text


def check_shared_memory_reservations(text, declared=None, sources=None, scalar=None):
    """Raise unless every launch in the text reserves the shared memory its kernel lays out.

    For a finished header, or with ``sources`` (``[(file name, text), ...]``) for a header and
    the files that launch its kernels, as one program with ``scalar`` as their ``T``: then the
    NumPy, JAX and PyTorch surfaces of the bindings are all read, at that precision. Fails as
    ``guard_header`` does, and also when a ``shared_memory_need`` constant differs from the
    layout or an assertion of the text does not hold. Returns the ``Report``."""
    defines = {"GRID_CUDA_DEBUG_LAYOUT": "1"}
    if sources:
        defines.update({"GRID_RBD_WITH_JAX": "1", "GRID_RBD_WITH_TORCH": "1"})
        if scalar == "double":
            defines["GRID_WRAPPER_T_DOUBLE"] = "1"
    header = Header(sources or text, defines, scalar=scalar)
    report = analyse(header)
    _raise(_failures(header, report, declared))
    return report
