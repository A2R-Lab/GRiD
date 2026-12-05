"""CPU admission evidence for sampled sphere overlaps, including exact boundary cases."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from grid_codegen.algorithms._collision import build_self_cc_ranges
from grid_codegen.sphere_overlap import analyze_sphere_overlaps
from grid_rbd._artifacts import ConsumerArtifact
from grid_rbd._compile import generate_grid_cuh
from grid_rbd._model import parse_model
from grid_rbd._model_artifact import record_model_association
from grid_rbd.conventions import sphere_overlap_report

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ROOT / "grid_assets" / "robots"


@pytest.fixture
def sliders(tmp_path):
    # Two sibling bodies give precisely one eligible pair. The unbounded
    # slider is held at zero. The bounded slider sweeps in x from 0 to 2.
    source = tmp_path / "siblings.urdf"
    inertia = '<inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>'
    sphere = '<collision><geometry><sphere radius="0.25"/></geometry></collision>'
    source.write_text(f'''<robot name="siblings"><link name="base"/>
        <link name="a">{inertia}{sphere}</link><link name="b">{inertia}{sphere}</link>
        <joint name="a_slide" type="prismatic"><parent link="base"/><child link="a"/>
          <axis xyz="1 0 0"/></joint>
        <joint name="b_slide" type="prismatic"><parent link="base"/><child link="b"/>
          <axis xyz="1 0 0"/><limit lower="0" upper="2" effort="1" velocity="1"/></joint></robot>''')
    return source


def test_synthetic_pair_statistics_and_limits(sliders):
    robot = parse_model(sliders)
    tier = dict(anchor=[0, 1], offset=[0.]*6, radius=[.25, .25], self_cc_ranges=[(0, 1, 1)])
    custom = {"touch": [0., .5]}
    result = analyze_sphere_overlaps(robot, tier, named_poses=custom, margin_m=.75)
    q = np.asarray(result["sampled_poses"])
    assert q.shape == (67, 2)
    assert not q[:, 0].any()
    np.testing.assert_array_equal(q[[0, 1, -1], 1], [0, 1, .5])
    assert np.all((0 <= q[:, 1]) & (q[:, 1] <= 2))
    assert result["held_prismatic_joints"] == ["a_slide"]
    assert result["named_poses"] == {"zero": 0, "midpoint": 1, "touch": 66}
    assert result["always_overlapping_pairs"] == []
    pair, = result["pairs"]
    assert (pair["link_i"], pair["link_j"]) == ("a", "b")
    # Independent analytic clearances: the sibling separation is exactly q_b.
    gaps = q[:, 1] - .5
    assert pair["named_clearance_m"] == {"zero": -.5, "midpoint": .5, "touch": 0.}
    assert pair["overlap_fraction"] == np.mean(gaps < 0)
    assert pair["below_margin_fraction"] == np.mean(gaps < .75)
    assert pair["min_clearance_m"] == min(gaps) and pair["max_clearance_m"] == max(gaps)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert analyze_sphere_overlaps(robot, tier, named_poses=custom, margin_m=.75) == result
    assert analyze_sphere_overlaps(robot, tier, seed=1)["sampled_poses"][2:66] != result["sampled_poses"][2:66]

    always = analyze_sphere_overlaps(robot, dict(tier, radius=[2., 1.]))
    assert always["always_overlapping_pairs"] == always["pairs"] and len(always["pairs"]) == 1
    never = dict(tier, offset=[0., 0., 0., 3., 0., 0.])
    assert analyze_sphere_overlaps(robot, never)["pairs"] == []
    nearby = analyze_sphere_overlaps(robot, never, margin_m=4.)
    assert nearby["pairs"][0]["overlap_fraction"] == 0
    assert nearby["always_overlapping_pairs"] == []
    no_pairs = analyze_sphere_overlaps(robot, dict(tier, self_cc_ranges=[]))
    assert no_pairs["spheres_without_eligible_partner"] == [0, 1]


@pytest.mark.parametrize("kwargs", [
    {"named_poses": {"zero": [0, 0]}}, {"named_poses": {"short": [0]}},
    {"named_poses": {"bad": [float("nan"), 0]}}, {"margin_m": -1}, {"seed": -1},
])
def test_reject_invalid_inputs(sliders, kwargs):
    with pytest.raises(ValueError):
        sphere_overlap_report(sliders, preview_sphere_resolution_m=.75, **kwargs)


def test_floating_distances_invariant_to_named_world_transform(sliders):
    robot = parse_model(sliders, floating_base=True)
    tier = dict(anchor=[1, 2], offset=[0.]*6, radius=[.25, .25], self_cc_ranges=[(0, 1, 1)])
    q = [0, 0, 0, 0, 0, 0, 1, 0, .375]
    moved = [1e12, -2e12, 3e12, 0, 0, 1, 0, 0, .375]
    rep = analyze_sphere_overlaps(robot, tier, named_poses={"local": q, "moved": moved})
    assert rep["pairs"][0]["named_clearance_m"]["local"] == -.125
    assert rep["pairs"][0]["named_clearance_m"]["moved"] == -.125
    assert rep["sampled_poses"][-1] == moved
    with pytest.raises(ValueError, match="unit quaternion"):
        analyze_sphere_overlaps(robot, tier, named_poses={"bad": [0.]*9})


def test_gen3_fit_at_015m_reports_persistent_wrist_bracelet():
    # Frozen fit of the bundled Gen3 at .15 m: mesh assets used to build the
    # 14-sphere fixture are external. FK and eligibility use today's URDF.
    tier = json.loads((ROOT / "test/fixtures/gen3_overlap_015.json").read_text())
    robot = parse_model(ROBOTS / "gen3.urdf")
    tier["self_cc_ranges"] = build_self_cc_ranges(robot, tier["anchor"])
    report = analyze_sphere_overlaps(robot, tier)
    assert report["pose_count"] == 66 and report["eligible_pair_count"] == 57
    wrist = [pair for pair in report["always_overlapping_pairs"]
             if (pair["link_i"], pair["link_j"]) == ("spherical_wrist_1_link", "bracelet_link")]
    assert [(pair["sphere_i"], pair["sphere_j"]) for pair in wrist] == [(9, 13), (10, 13)]
    assert wrist[0]["max_clearance_m"] < -.12


def test_fixed_go2_preview_has_no_persistent_overlaps():
    report = sphere_overlap_report(ROBOTS / "go2.urdf", preview_sphere_resolution_m=.075)
    assert report["pose_count"] == 66 and report["eligible_pair_count"] == 1078
    assert report["pairs"] and not report["always_overlapping_pairs"]
    assert report["sphere_source"] == "preview" and report["artifact_identity"] is None


def test_public_report_reads_prepared_geometry_and_checks_identity(sliders, tmp_path, monkeypatch):
    options = dict(collision=True, collision_res=.75)
    header = tmp_path / "grid.cuh"
    generate_grid_cuh(sliders, options, header)
    binary = tmp_path / "fixture.so"
    binary.write_bytes(b"test-only CPU artifact")
    meta = dict(code_options=options, urdf_sha256=hashlib.sha256(sliders.read_bytes()).hexdigest(),
                model_association=record_model_association(tmp_path, binary.name))
    artifact = ConsumerArtifact("fixture", "probe", binary, header, tmp_path, "abcd", None, 120, meta, False)
    def unexpected_fit(*args, **kwargs):
        pytest.fail("an artifact report must read the emitted cover")
    monkeypatch.setattr("grid_rbd._sphere_overlap.collision_spec_from_urdf", unexpected_fit)
    report = sphere_overlap_report(sliders, artifact=artifact)
    assert report["eligible_pair_count"] == 1
    assert report["artifact_identity"] == {"content_key": "abcd", **meta["model_association"]}
    assert report["sphere_source"] == "artifact" and report["sphere_resolution_m"] == .75
    with pytest.raises(ValueError, match="supplies its own"):
        sphere_overlap_report(sliders, artifact=artifact, preview_sphere_resolution_m=.075)
    with pytest.raises(ValueError, match="floating_base"):
        sphere_overlap_report(sliders, artifact=artifact, floating_base=True)
    sliders.write_text(sliders.read_text() + "\n")
    with pytest.raises(ValueError, match="source URDF"):
        sphere_overlap_report(sliders, artifact=artifact)
