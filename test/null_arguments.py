"""Generated calls that pass ``nullptr`` for an argument the called function would use.

A device function takes its scratch from one parameter or another according to a template
flag, so the same ``nullptr`` is right under one flag value and wrong under the other.
Each call is read with every value its flags can take. Read from the header text, so it
needs neither nvcc nor a GPU."""
from __future__ import annotations

import itertools
import re

from grid_codegen.workspace_rules import _COMMENT, _close
from test.generated_text import evaluate, live, split

_DEVICE = re.compile(r"template\s*<([^\n]*)>\s*((?:__\w+__(?:\([^\n]*\))?\s*)+)(?:static\s+|inline\s+)*(?:void|T|bool|int)\s+(\w+)\s*\(")
_CALL = re.compile(r"\b(\w+)<([^;{}()]*)>\s*\(")


class Function:
    def __init__(self, code, match):
        opened = match.end() - 1
        closed = _close(code, opened, "()")
        start = code.index("{", closed)
        self.name = match[3]
        self.template = [(p.split("=")[0].split()[-1], p.split("=", 1)[1].strip() if "=" in p else None) for p in split(match[1])]
        self.flags = [p.split("=")[0].split()[-1] for p in split(match[1]) if p.startswith("bool ")]
        declared = split(code[opened + 1:closed - 1])
        self.parameters = [re.sub(r"\[.*", "", p.split("=")[0].strip()).split()[-1].lstrip("*&") for p in declared]
        self.needed = sum("=" not in p for p in declared)
        body = code[start + 1:_close(code, start) - 1]
        self.body = re.sub(r"\b(\w+) == nullptr\b", r"!\1", re.sub(r"\b(\w+) != nullptr\b", r"\1", body))


class Calls:
    def __init__(self, text):
        self.code = _COMMENT.sub(" ", text)
        self.functions = {}
        for match in _DEVICE.finditer(self.code):
            closed = _close(self.code, match.end() - 1, "()")
            if re.match(r"\s*\{", self.code[closed:]):  # a definition, not a declaration
                function = Function(self.code, match)
                self.functions.setdefault(function.name, []).append(function)
        self._seen = {}

    def callee(self, name, count):
        found = [f for f in self.functions.get(name, []) if f.needed <= count <= len(f.parameters)]
        return found[0] if len(found) == 1 else None

    def calls(self, body, values):
        """``(callee, what is known of its flags and null arguments, arguments)`` of each call
        to a function of this header."""
        unset = {n for n in re.findall(r"\bT \*(\w+) = nullptr;", body) if not re.search(rf"\b{n} = (?!nullptr)", body)}
        for match in _CALL.finditer(body):
            arguments = split(body[match.end():_close(body, match.end() - 1, "()") - 1])
            callee = self.callee(match[1], len(arguments))
            if callee is None:
                continue
            given = split(match[2]) + [d for _, d in callee.template[len(split(match[2])):]]
            known = {name: evaluate(str(value), values) for (name, _), value in zip(callee.template, given) if name in callee.flags}
            known = {k: str(v).lower() for k, v in known.items() if v is not None}
            yield callee, known | {name: "false" for name, a in zip(callee.parameters, arguments)
                                   if a == "nullptr" or a in unset or values.get(a) == "false"}, arguments

    def uses(self, function, known, parameter):
        """Whether the function reads, writes or repoints through a null ``parameter``."""
        key = (id(function), tuple(sorted(known.items())), parameter)
        if key not in self._seen:
            self._seen[key] = False  # a cycle adds nothing
            body = re.sub(rf"\(void\)\s*{parameter}\b", " ", live(function.body, known))
            first = re.search(rf"\b{parameter}\b\s*(\?|&&|=(?!=))?", body)
            # Tested in an expression, or given its own value before any use.
            self._seen[key] = first is not None and first[1] is None and (
                re.search(rf"\b{parameter}\s*\[|=\s*{parameter}\s*[;+]|\*\s*{parameter}\b\s*[;=)]|\(\s*&?\s*{parameter}\s*[\[+]|\(\w[\w ]*\*\)\s*{parameter}\b", body) is not None
                or any(self.uses(callee, given, name) for callee, given, arguments in self.calls(body, known)
                       for name, argument in zip(callee.parameters, arguments) if argument == parameter))
        return self._seen[key]

    def wrong(self):
        """Every null argument that would be used, as ``caller<flags>: callee<flags> parameter``."""
        found = set()
        for function in itertools.chain(*self.functions.values()):
            for choice in itertools.product(("true", "false"), repeat=len(function.flags)):
                values = dict(zip(function.flags, choice))
                for callee, known, arguments in self.calls(live(function.body, values), values):
                    for name, argument in zip(callee.parameters, arguments):
                        if known.get(name) == "false" and name not in callee.flags and self.uses(callee, known, name):
                            show = lambda v, f: ", ".join(f"{k}={v[k]}" for k in f.flags if k in v)
                            found.add(f"{function.name}<{show(values, function)}>: {callee.name}<{show(known, callee)}> uses {name}, given {argument}")
        return sorted(found)
