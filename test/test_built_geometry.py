"""Pinocchio loads the exported model and evaluates link frames independently."""
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from grid_assets import robot_urdf
from grid_rbd import describe_model
from grid_rbd._model import parse_model
from grid_rbd.conventions import PinocchioMap, built_geometry, kinematic_urdf


@pytest.mark.parametrize("robot_id", ["gen3", "iiwa14", "slider_fixed_tool", "rizon4", "fr3", "go2", "g1", "baxter", "revolute_mimic_fixed_tool"])
def test_exported_positions_match_effective_model(tmp_path, robot_id):
    pin = pytest.importorskip("pinocchio")
    path = robot_urdf(robot_id)
    xml = ET.parse(path)
    # Use portable asymmetric probes, including a welded link. No mesh cache required.
    for link in xml.findall("link"):
        for c in link.findall("collision"):
            link.remove(c)
        c = ET.SubElement(link, "collision")
        ET.SubElement(c, "origin", xyz=".011 .017 -.023")
        ET.SubElement(ET.SubElement(c, "geometry"), "sphere", radius=".031")
    src = tmp_path / "input.urdf"
    xml.write(src)
    view = json.loads(json.dumps(built_geometry(src, sphere_resolution_m=.05), allow_nan=False))
    assert view["descriptor"] == describe_model(src)
    if robot_id == "gen3":
        assert max(row["rotation_delta_rad"] for row in view["placements"]) > 1e-6
    emitted = kinematic_urdf(view)
    model = pin.buildModelFromXML(emitted)
    data = model.createData()
    mapping = PinocchioMap(view["descriptor"], model)
    robot = parse_model(src)
    # Check the actual serialized spheres too, including radii and ordering per frame.
    exported = ET.fromstring(emitted)
    for body in view["descriptor"]["bodies"]:
        cols = exported.find(f"link[@name='{body['name']}']").findall("collision")
        expected = [s for s in view["spheres"] if s["body_id"] == body["id"]]
        assert len(cols) == len(expected)
        for col, sphere in zip(cols, expected):
            assert float(col.find("geometry/sphere").get("radius")) == sphere["radius_m"]
            np.testing.assert_array_equal(np.fromstring(col.find("origin").get("xyz"), sep=" "),
                                          sphere["center_m"])
    assert view["spheres"]
    for seed in range(3):
        q = np.random.default_rng(seed).uniform(-.4, .4, robot.get_num_pos())
        pin.framesForwardKinematics(model, data, mapping.q_to_pinocchio(q))
        poses = {-1: np.eye(4)}
        for j in robot.get_joints_ordered_by_id():
            idx = j.get_id()
            poses[idx] = poses[robot.get_parent_id(idx)] @ np.asarray(
                robot.get_Xmat_hom_Func_by_id(idx)(robot.q_for_joint(idx, q)), dtype=float)
        for s in view["spheres"]:
            point = np.asarray(s["center_m"])
            p_ref = (poses[s["body_id"]] @ np.r_[point, 1.])[:3]
            p_exp = data.oMf[model.getFrameId(s["frame"], pin.BODY)].act(point)
            np.testing.assert_allclose(p_ref, p_exp, atol=1e-9, rtol=0)


def test_invalid_xml_explains_required_input(tmp_path):
    # A legacy simulator extension with an undeclared namespace (as in Fetch).
    path = tmp_path / "legacy.urdf"
    path.write_text('<robot name="r"><gazebo><sensor:camera/></gazebo></robot>')
    with pytest.raises(ValueError, match="well-formed URDF XML.*unbound prefix"):
        built_geometry(path)
