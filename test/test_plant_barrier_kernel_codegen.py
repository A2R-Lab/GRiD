"""The barrier kernels read each sample from the sample's own view (CPU, generated text only).

`joint_*_barrier_kernel` hands one sample of the caller's array to the device
function `joint_*_barrier<T, COUNT, VAR_OFFSET>`, which reads
`s_var[VAR_OFFSET .. VAR_OFFSET + COUNT)`. The device function's defaults are
for the packed state `[q; qd]` (the velocity barrier defaults to
`VAR_OFFSET = NUM_POS`), so a kernel call that leaves the offset to its default
reads the next sample's entries, and past the array on the last samples. Up to
0.7.7 the velocity kernel did. The values are checked on a GPU by
test/python_wrappers/test_plant_barrier_values.py.
"""
from __future__ import annotations

import re

import pytest

from test.test_plant_menu_codegen import _gen, _robot

_BARRIERS = ("joint_position_barrier", "joint_velocity_barrier", "joint_torque_barrier")


@pytest.fixture(scope="module", params=[("iiwa14", False), ("go2", True)], ids=["iiwa14", "go2-floating"])
def header(request, tmp_path_factory):
    name, floating = request.param
    robot = _robot(name, floating)
    _, text = _gen(tmp_path_factory.mktemp(name), robot)
    return robot, text


def _function(text, name):
    """Template head and body of the one definition of `name`."""
    found = list(re.finditer(r"template <([^\n]*)>\n\s*__(?:device|global)__\n\s*void " + name + r"\(", text))
    assert len(found) == 1, f"{name}: {len(found)} definitions"
    start = text.index("{", found[0].end())
    depth, pos = 0, start
    while True:
        depth += {"{": 1, "}": -1}.get(text[pos], 0)
        if depth == 0:
            return found[0].group(1), text[start:pos + 1]
        pos += 1


def _defaults(head):
    return {name: int(value) for name, value in re.findall(r"int (\w+) = (\d+)", head)}


@pytest.mark.parametrize("barrier", _BARRIERS)
def test_kernel_reads_inside_its_sample(header, barrier):
    robot, text = header
    width = robot.get_num_pos() if barrier == "joint_position_barrier" else robot.get_num_vel()
    head, _ = _function(text, barrier)
    assert head.startswith("typename T, int COUNT = "), head
    defaults = _defaults(head)
    _, kernel = _function(text, barrier + "_kernel")
    views = re.findall(r"const T \*s_var = &d_var\[size_t\(k\)\*(\d+)\]", kernel)
    assert views == [str(width)], f"{barrier}_kernel: one view of {width} entries a sample expected, found {views}"
    calls = re.findall(r"\b" + barrier + r"<([^>]*)>\(&d_out\[k\], s_var,", kernel)
    assert len(calls) == 1, f"{barrier}_kernel: one call of the value function on the view expected, found {calls}"
    given = [a.strip() for a in calls[0].split(",")][1:]
    count = int(given[0]) if len(given) > 0 else defaults["COUNT"]
    offset = int(given[1]) if len(given) > 1 else defaults["VAR_OFFSET"]
    assert (offset, count) == (0, width), (
        f"{barrier}_kernel calls {barrier}<{calls[0]}> on a view of {width} entries: it reads "
        f"s_var[{offset} .. {offset + count}), which is not the sample")


def test_velocity_default_is_the_packed_state_offset(header):
    """The kernel must name the offset because this default is not zero: the composites rely on it."""
    robot, text = header
    head, _ = _function(text, "joint_velocity_barrier")
    assert _defaults(head) == {"COUNT": robot.get_num_vel(), "VAR_OFFSET": robot.get_num_pos()}
