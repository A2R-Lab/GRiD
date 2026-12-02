"""Pinocchio loads the exported model and evaluates link frames independently."""
import json
from pathlib import Path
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
    view = json.loads(json.dumps(built_geometry(src, preview_sphere_resolution_m=.05), allow_nan=False))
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
    moving = [j for j in exported.findall("joint") if j.get("type") != "fixed"]
    ordered = robot.get_joints_ordered_by_id()
    assert [j.get("name") for j in moving] == [j.get_name() for j in ordered]
    for element, joint in zip(moving, ordered):
        idx = joint.get_id()
        limits = element.find("limit")
        for key, value in (("velocity", robot.get_velocity_limit_by_id(idx)),
                           ("effort", robot.get_effort_limit_by_id(idx))):
            if value is not None and np.isfinite(value):
                assert float(limits.get(key)) == value
        if element.get("type") != "continuous":
            assert [float(limits.get(k)) for k in ("lower", "upper")] == list(robot.get_joint_limits_by_id(idx))
        if joint.is_mimic:
            relation = element.find("mimic")
            assert relation.get("joint") == ordered[joint.mimic_target_id].get_name()
            assert float(relation.get("multiplier")) == joint.get_mimic_multiplier()
            assert float(relation.get("offset")) == joint.get_mimic_offset()

    for seed in range(3):
        q = np.random.default_rng(seed).uniform(-.4, .4, robot.get_num_pos())
        pin.framesForwardKinematics(model, data, mapping.q_to_pinocchio(q))
        poses = {-1: np.eye(4)}
        for j in robot.get_joints_ordered_by_id():
            idx = j.get_id()
            poses[idx] = poses[robot.get_parent_id(idx)] @ np.asarray(
                robot.get_Xmat_hom_Func_by_id(idx)(robot.q_for_joint(idx, q)), dtype=float)
        for j in ordered:
            frame = model.getFrameId(j.get_child(), pin.BODY)
            np.testing.assert_allclose(data.oMf[frame].homogeneous, poses[j.get_id()], atol=1e-9, rtol=0)
        for weld in robot.fixed_joints:
            parent = robot.get_joint_by_name(weld.get_parent())
            pose = poses[-1 if parent is None else parent.get_id()] @ weld.get_transformation_matrix_hom()
            frame = model.getFrameId(weld.get_name(), pin.FIXED_JOINT)
            np.testing.assert_allclose(data.oMf[frame].homogeneous, np.asarray(pose, float), atol=1e-9, rtol=0)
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


def test_origin_report_preserves_header_and_warns_only_over_requested_limit(tmp_path, monkeypatch, capsys):
    import sys
    from grid_codegen.cli import main

    src = tmp_path / "source.urdf"
    xml = ET.parse(robot_urdf("slider_fixed_tool"))
    xml.find("joint/origin").set("rpy", "1.5708 0 0")
    xml.write(src)
    header = tmp_path / "grid.cuh"
    argv = ["grid-generate", str(src), "--algorithm-list", "end_effector_pose", "-o", str(header)]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    baseline = header.read_bytes()
    normal = capsys.readouterr()
    assert "translation_delta_m" not in normal.out
    monkeypatch.setattr(sys, "argv", argv + ["--report-origins"])
    main()
    report = capsys.readouterr()
    assert "translation_delta_m" in report.out and "origin differs" not in report.err
    assert header.read_bytes() == baseline
    monkeypatch.setattr(sys, "argv", argv + ["--warn-origin-rad", "0.000001"])
    main()
    assert "Warning: slide origin differs" in capsys.readouterr().err
    assert header.read_bytes() == baseline


@pytest.mark.parametrize("value", ["-1", "nan", "inf"])
def test_invalid_origin_limits_fail_before_writing(tmp_path, monkeypatch, value):
    import sys
    from grid_codegen.cli import main
    output = tmp_path / "untouched"
    monkeypatch.setattr(sys, "argv", ["grid-generate", str(robot_urdf("gen3")),
                                      "--warn-origin-m", value, "-o", str(output)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and not output.exists()


@pytest.mark.parametrize("layout", ["current", "frozen_074", "reformatted", "wrong_extent"])
def test_cover_comes_from_prepared_header(tmp_path, monkeypatch, layout):
    import hashlib
    from grid_rbd._artifacts import ArtifactIncompatibleError, ConsumerArtifact
    from grid_rbd._compile import generate_grid_cuh
    from grid_rbd._model_artifact import record_model_association

    source = tmp_path / "probe.urdf"
    tree = ET.parse(robot_urdf("slider_fixed_tool"))
    tree.find("joint/axis").set("xyz", "1 0 0")
    for link in tree.findall("link"):
        for collision in link.findall("collision"):
            link.remove(collision)
        shape = ET.SubElement(ET.SubElement(link, "collision"), "geometry")
        ET.SubElement(shape, "sphere", radius=".031")
    tree.write(source)
    header = tmp_path / "grid.cuh"
    options = dict(collision=True, collision_res=.047)
    generate_grid_cuh(source, options, header)
    if layout != "current":
        fixture = Path(__file__).with_name("fixtures") / "built_geometry_074.cuh"
        text = fixture.read_text()
        if layout == "reformatted":
            text = (text.replace("constexpr int", "constexpr\n  int").replace("[", " [ ")
                    .replace("]", " ] ").replace(" = ", "=").replace("};", ",\n} ;")
                    .replace("0.04f", "4.0E-2F"))
        elif layout == "wrong_extent":
            text = text.replace("sphere_radius[2]", "sphere_radius[3]")
        identity = [row for row in header.read_text().splitlines()
                    if "inline constexpr char descriptor_" in row]
        header.write_text("\n".join(identity) + "\n" + text)
    binary = tmp_path / "fixture.so"
    binary.write_bytes(b"test association")
    meta = dict(code_options=options, urdf_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                model_association=record_model_association(tmp_path, binary.name))
    prepared = ConsumerArtifact("fixture", "probe", binary, header, tmp_path, "", None, 120, meta, False)
    def unexpected_fit(*args, **kwargs):
        pytest.fail("reading a baked cover attempted to fit spheres")

    monkeypatch.setattr("grid_codegen.algorithms._collision.collision_spec_from_urdf", unexpected_fit)
    if layout == "wrong_extent":
        with pytest.raises(ValueError, match="unexpected length for sphere_radius"):
            built_geometry(source, artifact=prepared)
        return
    view = built_geometry(source, artifact=prepared)
    np.testing.assert_array_equal([row["center_m"] for row in view["spheres"]],
                                  np.float32([[0, 0, 0], [.04, .01, .02]]))
    assert view["sphere_source"] == "artifact" and view["sphere_resolution_m"] == .047
    assert view["spheres"] and all(s["radius_m"] == float(np.float32(.031)) for s in view["spheres"])
    with pytest.raises(ValueError, match="supplies its own"):
        built_geometry(source, artifact=prepared, preview_sphere_resolution_m=.03)
    original = header.read_bytes()
    header.write_bytes(original + b"\n")
    with pytest.raises(ArtifactIncompatibleError, match="association mismatch"):
        built_geometry(source, artifact=prepared)
    header.write_bytes(original)
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="source URDF"):
        built_geometry(source, artifact=prepared)
