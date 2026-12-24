"""Every plant template that takes an end-effector or cost-frame index refuses an index out of range (CPU, generated text).

``EE`` (the ``ee_pos_cost`` family, the tracking presets and ``ee_pos_cost_kernel``)
and ``CF`` / ``CF2`` (the cost-menu presets) are template arguments that select a
block of a pose, a Jacobian or a frame table. Up to 0.7.7 none of them was
checked, so ``ee_pos_cost_kernel<T, grid::TIER_LITE>`` compiled as end effector 1
and, on a robot with one end effector, read past the pose. The check is a
``static_assert`` among those that open the body, and names the function and
the valid range. test/cuda_equivalents/test_cuda_index_range_probe.py compiles
the calls.
"""
from __future__ import annotations

import contextlib
import io
import re

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator

# robot, floating base, generator options, end effectors, cost frames (None: no cost menu in the header)
_MODELS = [
    pytest.param(("iiwa14", False, {}, 1, None), id="iiwa14"),
    pytest.param(("go2", True, {}, 4, None), id="go2-floating"),
    pytest.param(("go2", True, {"fixed_target_name": "FL_foot_joint", "cost_frames": ["FL_foot_joint", "RR_foot_joint"],
                                "contact_frames": ["FL_foot_joint", "FR_foot_joint"]}, 1, 2), id="go2-named-target-frames-contacts"),
]
_EE_TEMPLATES = {"ee_pos_cost", "ee_pos_cost_gradient", "ee_pos_cost_hessian", "tracking_cost", "tracking_cost_gradient",
                 "tracking_cost_hessian", "ee_pos_cost_kernel"}
_FC_TEMPLATES = {"tracking_cost_fc", "tracking_cost_gradient_fc", "tracking_cost_hessian_fc"}
_CF_TEMPLATES = {"tracking_cost_menu", "tracking_cost_menu_gradient", "tracking_cost_menu_hessian"}
_FUNCTION = re.compile(r"template\s*<([^\n]*)>\s*(?:__\w+__(?:\([^\n]*\))?\s*)+void\s+(\w+)\s*\(")


@pytest.fixture(scope="module", params=_MODELS)
def header(request, tmp_path_factory):
    robot, floating, options, end_effectors, frames = request.param
    options = dict(options)
    path = tmp_path_factory.mktemp(robot) / "grid.cuh"
    with contextlib.redirect_stdout(io.StringIO()):
        model = URDFParser().parse(str(robot_urdf(robot)), floating_base=floating)
        generator = GRiDCodeGenerator(model)
        if "contact_frames" in options:
            from grid_codegen.algorithms._f_ext_contact import contact_frames_from_urdf
            options["contact_frames"] = contact_frames_from_urdf(model, options["contact_frames"])
        generator.gen_all_code(output_path=str(path), include_homogenous_transforms=True, **options)
    return path.read_text(), end_effectors, frames, bool(options.get("contact_frames"))


def _opening_checks(text, match):
    """The static_asserts a body opens with, one a line (a kernel checks the types of its flags first)."""
    depth, at = 0, match.end() - 1
    while True:
        depth += (text[at] == "(") - (text[at] == ")")
        at += 1
        if depth == 0:
            break
    checks = []
    for line in text[text.index("{", at) + 1:].lstrip().split("\n"):
        if not line.strip().startswith("static_assert("):
            break
        checks.append(line.strip())
    return checks


def test_every_indexed_template_checks_its_index(header):
    text, end_effectors, frames, contacts = header
    assert (f"const int GRID_PLANT_NUM_COST_FRAMES = {frames};" in text) is (frames is not None)
    seen = {"EE": set(), "CF": set()}
    for match in _FUNCTION.finditer(text):
        parameters, name = match[1], match[2]
        checks = _opening_checks(text, match)
        if re.search(r"\bint EE\b", parameters):
            seen["EE"].add(name)
            valid = "0" if end_effectors == 1 else f"0 to {end_effectors - 1}"
            wanted = f'static_assert(EE >= 0 && EE < {end_effectors}, "{name}: EE is the end-effector index, {valid} in this header.'
            assert any(c.startswith(wanted) for c in checks), f"{name}: the body does not open with the range check of EE: {checks[:1]}"
        if re.search(r"\bint CF\b", parameters):
            seen["CF"].add(name)
            wanted = ('static_assert(CF >= 0 && CF < GRID_PLANT_NUM_COST_FRAMES && CF2 >= -1 && CF2 < GRID_PLANT_NUM_COST_FRAMES, '
                      f'"{name}: CF and CF2 are cost-frame indices')
            assert any(c.startswith(wanted) for c in checks), f"{name}: the body does not open with the range check of CF and CF2: {checks[:1]}"
    assert seen["EE"] == _EE_TEMPLATES | (_FC_TEMPLATES if contacts else set()), sorted(seen["EE"])
    assert seen["CF"] == (_CF_TEMPLATES if frames is not None else set()), sorted(seen["CF"])


def test_no_other_template_takes_an_index(header):
    """The integer template parameters of the plant block, by name: a new index parameter must get a check and a row here."""
    text = header[0]
    plant = text[text.index("namespace grid_plant {"):]
    names = set()
    for match in _FUNCTION.finditer(plant):
        names |= set(re.findall(r"\bint (\w+)", match[1]))
    counts_strides_and_tiers = {"COUNT", "VAR_OFFSET", "GRAD_OFFSET", "HESS_OFFSET", "HESS_STRIDE", "N", "M", "LD", "MX", "MU",
                                "RESOURCE_TIER", "TIER", "Offset", "ORDER", "NUM_POS"}
    assert names - counts_strides_and_tiers <= {"EE", "CF", "CF2"}, sorted(names - counts_strides_and_tiers - {"EE", "CF", "CF2"})
