"""Which kernels a generated host wrapper launches for given template arguments,
and whether those kernels convert to the MuJoCo convention.

Read from the header text, so it needs neither nvcc nor a GPU."""
from __future__ import annotations

import itertools
import re

from grid_codegen.workspace_rules import _COMMENT, _close
from test.generated_text import evaluate, live, split

_FUNCTION = re.compile(r"template\s*<([^\n]*)>\s*((?:__\w+__(?:\([^\n]*\))?\s*)+)void\s+(\w+)\s*\(")
_ASSERT = re.compile(r"static_assert\s*\((.*?),\s*\"(.*?)\"\s*\)\s*;", re.S)
_CONVERT = "if constexpr (MUJOCO_OUTPUT) "
# Where a kernel keeps scratch: per block in a batched kernel, at a fixed offset in a timing one.
_PLACED = re.compile(r"\w+ = reinterpret_cast<T \*>\(&d_workspace\[[^\]]*\]\); ")


class Function:
    def __init__(self, code, match):
        opened = match.end() - 1
        closed = _close(code, opened, "()")
        start = code.index("{", closed)
        self.name = match[3]
        self.kernel = "__global__" in match[2]
        self.host = "__host__" in match[2] and "__device__" not in match[2]
        self.template = [(p.split("=")[0].split()[-1], (p.split("=", 1)[1:] or [None])[0]) for p in split(match[1])]
        self.types = {p.split("=")[0].split()[-1]: " ".join(p.split("=")[0].split()[:-1]) for p in split(match[1])}
        self.parameters = split(code[opened + 1:closed - 1])
        self.body = code[start + 1:_close(code, start) - 1]

    @property
    def flag(self):
        return "MUJOCO_OUTPUT" in dict(self.template)

    @property
    def refusal(self):
        """The message with which this function refuses MUJOCO_OUTPUT whatever its other arguments, if it does."""
        found = [message for condition, message in _ASSERT.findall(self.body) if condition.split() == ["!MUJOCO_OUTPUT"]]
        return found[0] if found else None

    @property
    def conversions(self):
        """The blocks this kernel compiles only for MuJoCo, and the functions it passes the flag to."""
        blocks = {_PLACED.sub("", " ".join(self.body[at:_close(self.body, at)].split()))
                  for at in (m.end() for m in re.finditer(re.escape(_CONVERT), self.body))}
        return blocks - {"{ }"} | set(re.findall(r"\b(\w+)<[^;{}()]*\bMUJOCO_OUTPUT\b[^;{}()]*>\(", self.body))


class Header:
    def __init__(self, text):
        self.code = code = _COMMENT.sub(" ", text)
        self.functions = [Function(code, m) for m in _FUNCTION.finditer(code)]
        self.hosts = {f.name: f for f in self.functions if f.host and
                      re.search(r"<<<|\bhd_data\s*,\s*d_robotModel\b", f.body)}

    @property
    def kernels(self):
        return [f for f in self.functions if f.kernel]

    def converts(self, function, seen=()):
        """Whether the flag changes what ``function`` compiles to: a block of its own that is
        compiled only for MuJoCo, or a function it passes the flag to that has one."""
        if function in seen:
            return False
        return any(c.startswith("{") or any(g.flag and self.converts(g, (*seen, function)) for g in self.functions if g.name == c)
                   for c in function.conversions)

    def batched(self, kernel):
        """The kernel a timing kernel repeats: the same name without the suffix and the same arguments."""
        return self.kernel(kernel.name.removesuffix("_single_timing"), len(kernel.parameters))

    def registered(self, name):
        """The kernels whose MuJoCo instantiation the function ``name`` registers, as ``(kernel, argument count)``."""
        start = re.search(rf"\b{name}\s*\(", self.code).end() - 1
        opened = self.code.index("{", _close(self.code, start, "()"))
        return [(kernel, len(split(signature))) for signature, kernel in
                re.findall(r"static_cast<void \(\*\)\(([^()]*)\)>\(&(\w+)<[^<>;()]*\btrue>\)", self.code[opened:_close(self.code, opened)])]

    def kernel(self, name, count):
        """The overload of a kernel that accepts ``count`` arguments."""
        found = [f for f in self.functions if f.kernel and f.name == name
                 and sum("=" not in p for p in f.parameters) <= count <= len(f.parameters)]
        assert len(found) == 1, (name, count, [len(f.parameters) for f in found])
        return found[0]

    def refusal(self, name, values):
        """The message that stops this instantiation from compiling, if there is one."""
        for condition, message in _ASSERT.findall(self.hosts[name].body):
            # Resource assertions can take the convention as a template argument.
            if ">= grid::shared_memory_need::" in condition and message.endswith("the launch reserves less shared memory than the kernel lays out"):
                continue
            if "MUJOCO_OUTPUT" in condition and "decltype" not in condition:  # not the check of the argument's type
                holds = evaluate(condition, values)
                assert holds is not None, (name, condition)
                if not holds:
                    return message
        return None

    def bind(self, name, arguments):
        """Template arguments by name. A missing one takes its default."""
        template = self.hosts[name].template
        assert len(arguments) <= len(template), (name, arguments)
        return {p: (arguments[i] if i < len(arguments) else default) for i, (p, default) in enumerate(template)}

    def launches(self, name, values):
        """``(kernel, flag)`` of every launch, through the wrappers this one calls."""
        body, found = live(self.hosts[name].body, values), []
        for m in re.finditer(r"\b(\w+)<([^;{}]*?)>\s*<<<", body):
            stop = body.index(">>>", m.end()) + 3
            count = len(split(body[body.index("(", stop) + 1:_close(body, stop, "()") - 1]))
            kernel = self.kernel(m[1], count)
            names = [p for p, _ in kernel.template]
            passed = dict(zip(names, split(m[2]))).get("MUJOCO_OUTPUT", "false")
            found.append((kernel, bool(evaluate(passed, values))))
        for m in re.finditer(r"\b(\w+)<([^;{}()]*)>\(\s*hd_data\s*,", body):
            if m[1] in self.hosts:
                inner = self.bind(m[1], [str(values.get(a, a)) for a in split(m[2])])
                assert self.refusal(m[1], inner) is None, (name, m[1])
                found += self.launches(m[1], inner)
        assert found, f"{name}: no launch recognised"
        return found

    def ignored(self, name, values):
        """Why this call, asked for the MuJoCo convention, returns another. Empty if it does not."""
        problems = []
        for kernel, flag in self.launches(name, values):
            batched = kernel.name.removesuffix("_single_timing")
            whole = self.kernel(batched, len(kernel.parameters)).conversions
            if not flag:
                problems.append(f"{name} launches {kernel.name} without the flag")
            elif not whole:
                problems.append(f"{name}: {kernel.name} does not convert")
            elif missing := whole - kernel.conversions:
                problems.append(f"{name}: {kernel.name} lacks {len(missing)} of the {len(whole)} conversions of {batched}")
        return problems

    def calls(self, name):
        """Every combination of a wrapper's boolean flags with MUJOCO_OUTPUT on."""
        flags = [p for p, default in self.hosts[name].template if default in (" false", " true") and p != "MUJOCO_OUTPUT"]
        for chosen in itertools.product(("false", "true"), repeat=len(flags)):
            yield dict(self.bind(name, []), MUJOCO_OUTPUT="true", **dict(zip(flags, chosen)))
