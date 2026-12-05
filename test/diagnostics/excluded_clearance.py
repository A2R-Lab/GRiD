"""Check the opt-in fine pair table and no-partner rows on the GPU.

Run in the developer environment with python -m test.diagnostics.excluded_clearance.
"""
import ctypes
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import torch
from grid_rbd import build_artifact
from grid_rbd.conventions import PinocchioMap, built_geometry, kinematic_urdf
from test.diagnostics.branched_clearance import fixture
from test._sphere_cover_fixture import gen3_fixture


def eligible_pairs(descriptor, rows):
    """All non-adjacent sphere pairs, based on frame ancestry from the descriptor."""
    parents = {row["id"]: row["parent_body"] for row in descriptor["bodies"]}
    pairs = set()
    for i, a in enumerate(rows):
        for j, b in enumerate(rows[i + 1:], i + 1):
            u, v = a["body_id"], b["body_id"]
            if u != v and parents[u] != v and parents[v] != u:
                pairs.add((i, j))
    return pairs


def check(urdf, name, cache):
    source = Path(__file__).with_name("branched_clearance.cu")
    artifact = build_artifact("diagnostic", name, urdf, cache_dir=cache,
                              sources=[source], algorithm_list=["kinematics"],
                              collision_res=.15, exclude_always_overlapping=True)
    view = built_geometry(urdf, artifact=artifact)
    radii = np.array([r["radius_m"] for r in view["spheres"]])
    omitted = {(row["sphere_i"], row["sphere_j"]) for row in view["excluded_pairs"]}
    pairs = eligible_pairs(view["descriptor"], view["spheres"]) - omitted
    if name == "gen3":
        assert pairs and any("spherical_wrist_1_link" in {r["link_i"], r["link_j"]}
                             and any("bracelet" in l for l in (r["link_i"], r["link_j"]))
                             for r in view["excluded_pairs"])
    else:
        assert not pairs and len(omitted) == 3
    header = artifact.header.read_text()
    size = int(re.search(r'NUM_SELF_COLLISION_PAIRS\s*=\s*(\d+)', header)[1])
    def entries(axis):
        match = re.search(r'g_collision_self_pair_' + axis + r'\[\d+\] = \{([^{}]+)\}', header)
        return [int(x) for x in match[1].strip(", ").split(",")][:size]
    assert sorted(pairs) == list(zip(entries("i"), entries("j")))

    model = pin.buildModelFromXML(kinematic_urdf(view))
    mapping = PinocchioMap(view["descriptor"], model)
    data = model.createData()
    evaluate = ctypes.CDLL(str(artifact.path)).evaluate
    evaluate.argtypes = [ctypes.c_void_p] * 5
    for pose in ("zero", "midpoint", 23):
        report = artifact.meta["sphere_overlap"]
        q = np.asarray(report["sampled_poses"][report["named_poses"].get(pose, pose)], dtype=np.float32)
        pin.framesForwardKinematics(model, data, mapping.q_to_pinocchio(q.astype(float)))
        centres = np.array([data.oMf[model.getFrameId(r["frame"], pin.BODY)].act(np.asarray(r["center_m"]))
                            for r in view["spheres"]])
        n = len(radii)
        gaps = np.full((n,n), np.inf)
        for i,j in pairs:
            gaps[i,j] = gaps[j,i] = np.linalg.norm(centres[i]-centres[j]) - radii[i] - radii[j]
        buf = [torch.as_tensor(q, device="cuda")]
        for shape, dtype in [((n,),torch.float32), ((n,3),torch.float32), ((n,),torch.int32),
                             ((n,len(q)),torch.float32)]:
            buf.append(torch.empty(shape, device="cuda", dtype=dtype))
        rc = evaluate(*(a.data_ptr() for a in buf))
        assert rc == 0, f"CUDA error {rc} evaluating {name}"
        dist, _, partner, grad = [b.cpu().numpy() for b in buf[1:]]
        for i, row in enumerate(gaps):
            if np.isfinite(row).any():
                assert partner[i] >= 0 and np.isfinite(row[partner[i]])
                np.testing.assert_allclose([dist[i],row[partner[i]]], row.min(), rtol=0, atol=1e-6)
            else:
                assert partner[i] == -1 and dist[i] == np.float32(1e30)
                np.testing.assert_array_equal(grad[i], 0.)
    print(name, "verified", len(pairs), "active and", len(omitted), "excluded pairs", flush=True)


def main(gen3_urdf=None):
    with TemporaryDirectory() as temp:
        cache = Path(temp)
        check(gen3_urdf or gen3_fixture(cache / "gen3.urdf"), "gen3", cache)
        src = cache / "near.urdf"
        fixture(src)
        tree = ET.parse(src)
        for limits in tree.iter("limit"):
            limits.set("lower","-0.01")
            limits.set("upper","0.01")
        tree.write(src)
        check(src, "no_partner", cache)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gen3-urdf", type=Path, help="fit live Gen3 meshes at 0.15 m")
    main(parser.parse_args().gen3_urdf)
