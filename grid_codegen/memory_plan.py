"""Evaluate the generated allocation sizes on the CPU, without a compiler or CUDA.

The sizes are the C++ expressions the generator emits: the arena records of
``_constants_arena``, the robot table sizes and the constants of the finished
header. This module holds no size formula. It evaluates those expressions with C++
integer types, so a product that leaves the 32-bit range raises ``CxxOverflow``
instead of giving the wide result Python would.
"""
from __future__ import annotations

import re

_INT, _LONG, _SIZE = "int", "long", "size_t"
_RANGE = {_INT: (-2**31, 2**31 - 1), _LONG: (-2**63, 2**63 - 1), _SIZE: (0, 2**64 - 1)}
_TYPES = {"int": _INT, "bool": _INT, "size_t": _SIZE, "long long": _LONG}
_TOKEN = re.compile(r"\s*(?:(\d+)([uUlL]*)|([A-Za-z_]\w*)|(&&|\|\||[=!<>]=|[-+*/%&~!<>?:(),]))")
_PRECEDENCE = [("||",), ("&&",), ("&",), ("==", "!="), ("<", ">", "<=", ">="), ("+", "-"), ("*", "/", "%")]


class CxxOverflow(ArithmeticError):
    """A generated size does not fit the C++ type that computes it."""


def _fit(kind, value, text):
    low, high = _RANGE[kind]
    if not low <= value <= high:
        raise CxxOverflow(f"{value} does not fit {kind} in: {text}")
    return kind, value


class Scope:
    """Names visible to a generated expression. Values are ``(type, value)``."""

    def __init__(self, scalar_bytes, pointer_bytes=8):
        self.values, self.functions, self.sizes = {}, {}, {"int": 4, "T": scalar_bytes}
        self.pointer_bytes, self.macros = pointer_bytes, {}

    def child(self, **values):
        new = Scope(self.sizes["T"], self.pointer_bytes)
        new.values, new.functions, new.sizes, new.macros = dict(self.values), self.functions, self.sizes, self.macros
        for name, value in values.items():
            new.values[name] = _fit(_INT, value, name)
        return new

    def declare(self, line):
        """Read one ``[const] int|size_t name = expression;`` declaration."""
        m = re.fullmatch(r"\s*(?:const\s+)?(int|size_t)\s+(\w+)\s*=\s*(.*?);\s*", line, re.S)
        if m is None:
            raise ValueError(f"not a sizing declaration: {line!r}")
        self.values[m[2]] = _fit(_TYPES[m[1]], self.evaluate(m[3])[1], line.strip())

    def evaluate(self, text):
        return _Parser(re.sub(r"/\*.*?\*/", " ", text, flags=re.S), self).run()

    def bytes(self, text):
        """Evaluate a size expression. The result is a C++ ``size_t``."""
        return _fit(_SIZE, self.evaluate(text)[1], text)[1]

    def truth(self, text):
        return bool(self.evaluate(text)[1])

    def lookup(self, name):
        if name not in self.values:
            raise KeyError(f"the generated header does not define {name}")
        value = self.values[name]
        if isinstance(value, str):   # a macro or constant body, evaluated on first use
            value = self.values[name] = self.evaluate(value)
        return value

    def call(self, name, args):
        if name == "max":
            if args[0][0] != args[1][0]:
                raise TypeError("std::max of two C++ types")
            return max(args, key=lambda a: a[1])
        if name not in self.functions:
            raise KeyError(f"the generated header does not define {name}()")
        result, params, body = self.functions[name]
        if len(params) != len(args):
            raise TypeError(f"{name} takes {len(params)} arguments")
        inner = self.child()
        for (kind, param), (_, value) in zip(params, args):
            inner.values[param] = _fit(_TYPES[kind], value, name)
        return _fit(_TYPES[result], inner.evaluate(body)[1], body)


class _Parser:
    def __init__(self, text, scope):
        self.text, self.scope, self.toks, pos = text.strip(), scope, [], 0
        source = re.sub(r"\b\w+::", "", self.text)
        while pos < len(source):
            m = _TOKEN.match(source, pos)
            if m is None:
                raise ValueError(f"cannot evaluate {self.text!r} at {source[pos:pos + 20]!r}")
            self.toks.append(m[3] or m[4] or (int(m[1]), m[2].upper()))
            pos = m.end()
        self.i, self.live = 0, True

    def run(self):
        value = self.ternary()
        if self.i != len(self.toks):
            raise ValueError(f"cannot evaluate {self.text!r}: unread {self.toks[self.i:]}")
        return value

    def peek(self, *want):
        return tuple(self.toks[self.i:self.i + len(want)]) == want

    def take(self, *want):
        if not self.peek(*want):
            raise ValueError(f"expected {want} in {self.text!r}, found {self.toks[self.i:self.i + 3]}")
        self.i += len(want)

    def skip(self, live, parse, *args):
        """Parse a branch C++ does not evaluate, without looking its names up."""
        saved, self.live = self.live, self.live and live
        try:
            return parse(*args)
        finally:
            self.live = saved

    def ternary(self):
        test = self.binary(0)
        if not self.peek("?"):
            return test
        self.take("?")
        yes = self.skip(bool(test[1]), self.ternary)
        self.take(":")
        no = self.skip(not test[1], self.ternary)
        if not self.live:
            return _INT, 0
        return yes if test[1] else no

    def binary(self, level):
        if level == len(_PRECEDENCE):
            return self.unary()
        left = self.binary(level + 1)
        while self.i < len(self.toks) and self.toks[self.i] in _PRECEDENCE[level]:
            op = self.toks[self.i]
            self.i += 1
            wanted = {"&&": bool(left[1]), "||": not left[1]}.get(op, True)
            left = self.apply(op, left, self.skip(wanted, self.binary, level + 1))
        return left

    def apply(self, op, a, b):
        if not self.live:
            return _INT, 0
        x, y = a[1], b[1]
        if op in ("&&", "||"):
            return _INT, int(bool(x) and bool(y) if op == "&&" else bool(x) or bool(y))
        kind = max(a[0], b[0], key=(_INT, _LONG, _SIZE).index)
        _fit(kind, x, self.text), _fit(kind, y, self.text)
        if op in ("==", "!=", "<", ">", "<=", ">="):
            return _INT, int({"==": x == y, "!=": x != y, "<": x < y, ">": x > y, "<=": x <= y, ">=": x >= y}[op])
        if op in "/%" and (x < 0 or y <= 0):
            raise ValueError(f"unsupported division in {self.text!r}")
        value = {"+": lambda: x + y, "-": lambda: x - y, "*": lambda: x * y, "/": lambda: x // y,
                 "%": lambda: x % y, "&": lambda: x & y}[op]()
        return _fit(kind, value, self.text)

    def cast(self, kind, value):
        return _fit(_TYPES[kind], value[1], self.text) if self.live else (_INT, 0)

    def unary(self):
        tok = self.toks[self.i] if self.i < len(self.toks) else None
        if tok in ("-", "!", "~"):
            self.i += 1
            kind, value = self.unary()
            if tok == "!":
                return _INT, int(not value)
            if tok == "~":
                return kind, (_RANGE[_SIZE][1] ^ value if kind == _SIZE else ~value)
            return self.apply("-", (_INT, 0), (kind, value))
        if tok == "(":
            for kind in ("size_t", "int"):
                if self.peek("(", kind, ")"):
                    self.i += 3
                    return self.cast(kind, self.unary())
            self.i += 1
            value = self.ternary()
            self.take(")")
            return value
        self.i += 1
        if isinstance(tok, tuple):
            return _fit(_SIZE if "U" in tok[1] else _LONG if "L" in tok[1] or tok[0] >= 2**31 else _INT, tok[0], self.text)
        if tok == "sizeof":
            self.take("(")
            name = self.toks[self.i]
            self.i += 1
            if self.peek("<", "T", ">"):
                self.i += 3
            self.take(")")
            return _SIZE, self.scope.sizes[name]
        if tok in ("size_t", "int", "static_cast"):
            kind = tok
            if tok == "static_cast":
                self.take("<")
                kind = self.toks[self.i]
                self.i += 1
                self.take(">")
            self.take("(")
            value = self.ternary()
            self.take(")")
            return self.cast(kind, value)
        if not isinstance(tok, str) or not re.match(r"[A-Za-z_]", tok):
            raise ValueError(f"cannot evaluate {self.text!r} at {tok!r}")
        if self.peek("<", "T", ">", "("):
            self.i += 3
        if self.peek("("):
            self.i += 1
            args = []
            while not self.peek(")"):
                args.append(self.ternary())
                if not self.peek(")"):
                    self.take(",")
            self.i += 1
            return self.scope.call(tok, args) if self.live else (_INT, 0)
        return self.scope.lookup(tok) if self.live else (_INT, 0)


_DIRECTIVE = re.compile(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif|define)\b\s*(.*?)\s*(?://.*)?$")
_UNKNOWN = re.compile(r"__has_include|CUDART_VERSION|__CUDA")


def _condition(text, macros):
    """An ``#if`` condition: ``defined`` is answered and an undefined name is 0. None when it cannot be known here."""
    if _UNKNOWN.search(text):
        return None
    text = re.sub(r"\bdefined\s*\(?\s*(\w+)\s*\)?", lambda m: str(int(m[1] in macros)), text)
    scope = Scope(4)
    for name in set(re.findall(r"[A-Za-z_]\w*", text)):
        scope.values[name] = macros.get(name) or "0"
        if re.fullmatch(r"[A-Za-z_]\w*", scope.values[name]):
            scope.values.setdefault(scope.values[name], "0")
    return scope.truth(text)


def active_lines(text, macros):
    """Yield the ``(number, line)`` pairs a compiler would keep, and add ``#define`` names to ``macros``.

    A test on the toolkit version or an installed header cannot be answered here. Both of
    its branches are left out, so a name that only such a branch defines stays undefined."""
    def holds(kind, rest):
        if kind in ("ifdef", "ifndef"):
            return (rest.split()[0] in macros) == (kind == "ifdef")
        return _condition(rest, macros)

    stack = []   # [this branch is kept, an earlier branch was taken or is unknown]
    for number, line in enumerate(text.splitlines(), 1):
        m = _DIRECTIVE.match(line) if "#" in line else None
        kept = all(s[0] for s in stack)
        if m is None:
            if kept:
                yield number, line
        elif m[1] == "define":
            d = re.match(r"(\w+)(?!\()(?:\s+(.*))?$", m[2])
            if kept and d:
                macros[d[1]] = d[2] or ""
        elif m[1] == "endif":
            stack.pop()
        elif m[1] in ("if", "ifdef", "ifndef"):
            value = holds(m[1], m[2]) if kept else False
            stack.append([value is True, value is not False])
        else:
            above = all(s[0] for s in stack[:-1])
            value = above and not stack[-1][1] and (m[1] == "else" or holds("if", m[2]))
            stack[-1] = [value is True, stack[-1][1] or value is not False]


_CONST = re.compile(r"\s*(?:static\s+)?const(?:expr)?\s+(?:int|size_t)\s+(\w+)\s*=\s*([^;]+);")
_FUNCTION = re.compile(r"\s*(?:template\s*<\s*typename T\s*>)?\s*(?:static |inline |__host__ |__device__ )*constexpr "
                       r"(size_t|int|bool) (\w+)\(([^)]*)\)\s*\{\s*return ([^;]+);\s*\}")
_MEMBER = re.compile(r"\s*([\w ]+?)\s*(\*?)\s*(\w+)\s*;")


def header_scope(header, scalar_bytes, defines=None):
    """Constants, sizing functions and struct sizes of a generated header. Returns ``(scope, macros)``."""
    macros, scope, struct = dict(defines or {}), Scope(scalar_bytes), None
    clash = set()

    def record(table, name, value):
        if table.setdefault(name, value) != value:
            clash.add(name)

    for _, line in active_lines(header, macros):
        if struct is not None:
            if line.strip().startswith("};"):
                name, fields = struct
                align = max(size for size in fields)
                offset = 0
                for size in fields:
                    offset = (offset + size - 1) // size * size + size
                scope.sizes[name] = (offset + align - 1) // align * align
                struct = None
                continue
            body = line.split("//")[0]
            if body.strip():
                m = _MEMBER.fullmatch(body.rstrip())
                if m is None or not (m[2] or m[1] == "int"):
                    raise ValueError(f"unsupported member of {struct[0]}: {line.strip()}")
                struct[1].append(scope.pointer_bytes if m[2] else 4)
        elif (m := re.match(r"\s*struct (robotModel|gridData) \{", line)):
            struct = (m[1], [])
        elif "const" in line:
            if (m := _CONST.match(line)):
                record(scope.values, m[1], m[2])
            elif (m := _FUNCTION.match(line)):
                params = [tuple(p.split()) for p in m[3].split(",")] if m[3].strip() else []
                record(scope.functions, m[2], (m[1], params, m[4]))
    scope.macros = macros
    for name in clash:     # one name with two meanings must never be read by accident
        scope.values.pop(name, None), scope.functions.pop(name, None)
    for name, value in macros.items():
        if value:
            scope.values.setdefault(name, value)
    return scope, macros


def _guarded(scope, guards):
    return all(_condition(text, scope.macros) if cpp else scope.truth(text) for cpp, text in guards)


def _item(name, size, expression, **extra):
    return {"name": name, "bytes": size, "expression": expression, **extra}


def arena_items(arena, scope, batch, slots):
    """Evaluate the arena records in allocation order for ``batch`` states and ``slots`` workspace slots."""
    scope = scope.child(NUM_TIMESTEPS=batch, ws_slots=slots, needs_dynamics=1, needs_kinematics=1)   # GRID_DATA_ALL
    for line in arena.locals:
        scope.declare(line)
    items = []
    for record in arena.members.values():
        if not _guarded(scope, record.guards):
            continue
        # a zeroed host array records a count, which calloc multiplies by the scalar size
        expression = f"({record.size})*sizeof(T)" if record.storage == "zero" else record.size
        size = scope.bytes(expression)
        extra = {"reserved_bytes": scope.call("grid_pool_align", [(_SIZE, size)])[1]} if record.storage == "device" else {}
        items.append(_item(record.name, size, expression, storage=record.storage, **extra))
    return items, scope


def fitted_slots(arena, scope, free_bytes):
    """The slot count the generated auto-fit picks when ``free_bytes`` remain. ``scope`` comes from ``arena_items``."""
    scope = scope.child()
    batch, per_state = scope.lookup("NUM_TIMESTEPS")[1], scope.lookup("_ws_per_ts")[1]
    scope.values["_ws_free"] = (_SIZE, max(0, int(free_bytes)))
    scope.values["_ws_budget"] = (_SIZE, scope.bytes(arena.fit["_ws_budget"]))
    if per_state * batch <= scope.values["_ws_budget"][1]:
        return batch
    return max(1, scope.evaluate(arena.fit["_ws_slots"])[1])


def table_items(generator, scope):
    """The device tables of one ``robotModel`` in allocation order, then the struct itself."""
    items = []
    for member, _, _ in generator._robotModel_members():
        expression = generator.table_sizes.get(member)
        if expression is None:
            if member != "d_topology_helpers" or generator.robot.is_serial_chain() is False:
                raise KeyError(f"no recorded size for the robot table {member}")
            continue     # a serial chain with one joint axis has no topology table
        items.append(_item(member, scope.bytes(expression), expression, storage="device"))
    items.append(_item("d_robotModel", scope.bytes("sizeof(robotModel<T>)"), "sizeof(robotModel<T>)", storage="device"))
    return items
