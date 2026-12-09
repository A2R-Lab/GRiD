"""The interface index printed at the top of a generated header.

The index is built from the definitions the header actually contains, so a
signature listed there is the signature the compiler sees. It covers the
layered entry points of every emitted algorithm (host launcher, kernel, device
function and inner) and the host set-up and tear-down functions; helpers and
the timing twins are left to their own documentation at the definition.

An entry is written `name(parameters) -> return type  [<template parameters>]`
and never as a C++ definition. Tools read a generated header as text and find
a definition by `void name(` with its `template <...>` line just above
(grid_rbd._compile derives its MuJoCo signature flags that way); an index
written like the definitions would be found first.
"""
import re

PLACEHOLDER = "@GRID_INTERFACE_INDEX@"

_QUALIFIERS = ("__host__", "__device__", "__global__")
_LAYER = re.compile(r"_(inner|device|kernel)(_\w+)?$")
_TWIN = re.compile(r"_(single_timing|compute_only|checked)$")
_SETUP = re.compile(r"^(init_|close_|free_)")
_NAME = re.compile(r"([A-Za-z_]\w*)\s*\($")


def _definitions(lines):
    """Yield (qualifier, template, name, signature) for each qualified definition."""
    template, index, count = None, 0, len(lines)
    while index < count:
        text = lines[index].strip()
        index += 1
        if text.startswith("template") and text.endswith(">"):
            template = text
            continue
        qualifier = next((q for q in _QUALIFIERS if text.startswith(q)), None)
        if qualifier is None:
            if text and not text.startswith(("//", "#")):
                template = None
            continue
        rest = text
        while rest.split(" ", 1)[0] in _QUALIFIERS + ("inline", "static", "constexpr"):
            rest = rest.split(" ", 1)[1].strip() if " " in rest else ""
        while (not rest or rest.startswith(("__launch_bounds__", "__maxnreg__"))) and index < count:
            rest = lines[index].strip()
            index += 1
        if rest.startswith("__forceinline__"):
            rest = rest[len("__forceinline__"):].strip()
        signature, depth, opened = "", 0, False
        while True:
            for position, character in enumerate(rest):
                if character == "(":
                    depth, opened = depth + 1, True
                elif character == ")":
                    depth -= 1
                    if depth == 0:
                        signature += rest[:position + 1]
                        break
            else:
                signature += rest + " "
                if not opened and (";" in rest or "{" in rest or index >= count):
                    signature = ""
                    break
                rest = lines[index].strip()
                index += 1
                continue
            break
        named = _NAME.search(signature[:signature.index("(") + 1]) if signature else None
        if named:
            yield qualifier, template, named.group(1), " ".join(signature.split())
        template = None


def interface_index(header_text):
    """The index lines for a header's text, in definition order."""
    start = header_text.find("} // namespace glass")
    lines = header_text[max(start, 0):].split("\n")
    found = list(_definitions(lines))
    kernels = {name[:-len("_kernel")] for _, _, name, _ in found if name.endswith("_kernel")}
    entries, seen = [], set()
    for qualifier, template, name, signature in found:
        if _TWIN.search(name):
            continue
        layered = _LAYER.search(name) and not name.startswith(("grid_", "init_grid_kernel_attr"))
        host = (qualifier == "__host__" and (name in kernels or _SETUP.match(name))
                and not name.startswith("init_grid_kernel_attr"))
        if not (layered or host):
            continue
        head = signature[:signature.index("(")]
        returned = head[:_NAME.search(head + "(").start(1)].strip()
        entry = qualifier.ljust(10) + " " + name + signature[signature.index("("):] + " -> " + returned
        if template and template != "template <typename T>":
            entry += "  [" + template[len("template"):].strip() + "]"
        if entry not in seen:
            seen.add(entry)
            entries.append(entry)
    return entries


def fill_interface_index(header_text):
    """Replace the placeholder line with the index, one comment line per entry."""
    marker = header_text.find(PLACEHOLDER)
    if marker < 0:
        return header_text
    line_start = header_text.rfind("\n", 0, marker) + 1
    line_end = header_text.find("\n", marker)
    prefix = header_text[line_start:marker]
    body = "\n".join((prefix + entry).rstrip() for entry in interface_index(header_text))
    return header_text[:line_start] + body + header_text[line_end:]
