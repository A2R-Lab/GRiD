"""Fixtures for the caller-sized scratch regions of generated inners.

A follower joint adds a body and no coordinate, so a region that one inner
sizes per coordinate and another indexes per body is too small exactly when a
robot has enough followers. The follower chain is the smallest such robot:
one coordinate driving every joint of a fixed-base serial chain."""
from __future__ import annotations

import re

from test.cuda_equivalents.polynomial_coupling_model import _INERTIAL, _joint

_AXES = ("0 0 1", "0 1 0", "1 0 0", "0 1 0")
_XYZ = ("0 0 0.1", "0.2 0 0.05", "0.15 0.05 0", "0.1 0 0.1")
_RPY = ("0 0 0", "0.1 0 0", "0 0.2 0", "0 0 0.3")
_RATIO = (None, 2.0, -1.5, 0.75)


def follower_chain_urdf():
    """Four revolute bodies, one coordinate: joints two to four follow the first."""
    links = '<link name="base"/>' + "".join(f'<link name="l{k}">{_INERTIAL}</link>' for k in range(1, 5))
    joints = ""
    for k in range(4):
        mimic = "" if k == 0 else f'<mimic joint="j1" multiplier="{_RATIO[k]}" offset="{0.1 * k}"/>'
        joints += _joint(f"j{k + 1}", "base" if k == 0 else f"l{k}", f"l{k + 1}", _AXES[k], _XYZ[k], _RPY[k], mimic)
    return f'<robot name="follower_chain">{links}{joints}</robot>'


def write_follower_chain(directory):
    path = directory / "follower_chain.urdf"
    path.write_text(follower_chain_urdf())
    return path


_TEMP_THEN_TOPOLOGY = re.compile(
    r"(?P<temp>[ \t]*s_arena_offset = grid_align_up\(s_arena_offset, alignof\(T\)\);\n"
    r"[ \t]*T \*s_temp = grid_arena_ptr<T>\(s_arena, s_arena_offset\);\n"
    r"[ \t]*s_arena_offset \+= sizeof\(T\) \* static_cast<size_t>\([^\n]*\);\n)"
    r"(?P<topology>[ \t]*s_arena_offset = grid_align_up\(s_arena_offset, alignof\(int\)\);\n"
    r"[ \t]*int \*s_topology_helpers = grid_arena_ptr<int>\(s_arena, s_arena_offset\);\n"
    r"[ \t]*s_arena_offset \+= sizeof\(int\) \* static_cast<size_t>\([^\n]*\);\n)")
_TEMP_CARVE = re.compile(r"T \*s_temp = grid_arena_ptr<T>\(s_arena, s_arena_offset\);")


def scratch_last(header_text):
    """The same header with s_temp carved after s_topology_helpers in every arena.

    Sizes and code are unchanged. With s_temp as the last region, an inner that
    writes past its scratch leaves the launch's shared memory, where memcheck
    reports it; in the generated order the same write lands in
    s_topology_helpers, inside the arena, and no sanitizer sees it."""
    moved, count = _TEMP_THEN_TOPOLOGY.subn(lambda m: m.group("topology") + m.group("temp"), header_text)
    carves = len(_TEMP_CARVE.findall(header_text))
    assert carves and count == carves, f"moved {count} of {carves} scratch carves; the arena emitter changed"
    return moved
