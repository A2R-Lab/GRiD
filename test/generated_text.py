"""Reading C++ out of a generated header: argument lists and flag-dependent branches."""
from __future__ import annotations

import re

from grid_codegen.workspace_rules import _close


def split(text):
    """Split at the commas outside every bracket."""
    parts, depth = [""], 0
    for char in text.replace("->", "."):
        depth += (char in "(<[") - (char in ")>]")
        if char == "," and not depth:
            parts.append("")
        else:
            parts[-1] += char
    return [p.strip() for p in parts if p.strip()]


def evaluate(expression, values):
    """A template condition with the wrapper's flags substituted; None if it names anything else."""
    text = re.sub(r"\w+", lambda m: str(values.get(m[0], m[0])), expression)
    text = text.replace("&&", " and ").replace("||", " or ").replace("!", " not ").strip()
    text = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", text))
    return bool(eval(text)) if re.fullmatch(r"(?:True|False|and|or|not|[\s()])+", text) else None


def live(body, values):
    """``body`` without the ``if (FLAG) {...} else {...}`` branches these values do not take."""
    at = 0
    while found := re.compile(r"\bif\s*(?:constexpr\s*)?\(([^(){}]*)\)\s*(?=\{)").search(body, at):
        taken, first = evaluate(found[1], values), _close(body, found.end())
        if taken is None:
            at = found.end()
            continue
        other = re.compile(r"\s*else\s*(?=\{)").match(body, first)
        last = _close(body, other.end()) if other else first
        kept = body[found.end():first] if taken else body[other.end():last] if other else ""
        body, at = body[:found.start()] + kept + body[last:], found.start()
    return body
