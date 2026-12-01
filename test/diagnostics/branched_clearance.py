"""Check a generated three-branch self-clearance kernel against independent FK.

Run with python -m test.diagnostics.branched_clearance in a GRiD dev environment.
"""
import ctypes
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import torch
from grid_rbd import build_artifact
from grid_rbd.conventions import built_geometry


def fixture(path):
    root = ET.Element("robot", name="three_sliders")
    ET.SubElement(root, "link", name="base")
    for name, axis in zip("abc", ("1 0 0", "0 1 0", "1 0 0")):
        link = ET.SubElement(root, "link", name=name)
        inertia = ET.SubElement(link, "inertial")
        ET.SubElement(inertia, "mass", value="1")
        ET.SubElement(inertia, "inertia", ixx=".01", iyy=".01", izz=".01", ixy="0", ixz="0", iyz="0")
        shape = ET.SubElement(ET.SubElement(link, "collision"), "geometry")
        ET.SubElement(shape, "sphere", radius=".125")
        joint = ET.SubElement(root, "joint", name="slide_" + name, type="prismatic")
        ET.SubElement(joint, "parent", link="base")
        ET.SubElement(joint, "child", link=name)
        ET.SubElement(joint, "axis", xyz=axis)
        ET.SubElement(joint, "limit", lower="-2", upper="2", effort="1", velocity="1")
    ET.ElementTree(root).write(path)


def main():
    with TemporaryDirectory() as name:
        folder = Path(name)
        src = folder / "three.urdf"
        fixture(src)
        artifact = build_artifact("diagnostic", "clearance", src, cache_dir=folder,
                                  sources=[Path(__file__).with_suffix(".cu")], collision=True,
                                  collision_res=.05, algorithm_list=["kinematics"])
        view = built_geometry(src, artifact=artifact)
        rows = view["spheres"]
        assert [r["frame"] for r in rows] == list("abc")
        np.testing.assert_array_equal([r["radius_m"] for r in rows], [.125] * 3)
        model = pin.buildModelFromUrdf(str(src))
        assert list(model.names)[1:] == [j["name"] for j in view["descriptor"]["joints"]]
        # Every moving body is a distinct direct child of the base.
        assert list(model.parents)[1:] == [0, 0, 0]
        data = model.createData()

        def oracle(q):
            pin.framesForwardKinematics(model, data, q)
            centres = np.array([data.oMf[model.getFrameId(row["frame"], pin.BODY)].act(
                np.array(row["center_m"])) for row in rows])
            gaps = np.full((3, 3), np.inf)
            for i, j in combinations(range(3), 2):
                gaps[i, j] = gaps[j, i] = np.linalg.norm(centres[i] - centres[j]) - (
                    rows[i]["radius_m"] + rows[j]["radius_m"])
            winners = np.argmin(gaps, axis=1)
            vectors = centres - centres[winners]
            lengths = np.linalg.norm(vectors, axis=1)
            normals = np.tile([1., 0., 0.], (3, 1))
            valid = lengths > 1e-12
            normals[valid] = vectors[valid] / lengths[valid, None]
            return gaps.min(axis=1), winners, normals, gaps

        evaluate = ctypes.CDLL(str(artifact.path)).evaluate
        evaluate.argtypes = [ctypes.c_void_p] * 5
        for label, values in [("separated", [.5, .375, -1.5]), ("contact", [0, .25, -1]),
                              ("penetrating", [.125, .125, -1]), ("tie", [0, .5, -.5]),
                              ("coincident", [0, 0, -1])]:
            q = np.asarray(values)
            buf = [torch.as_tensor(q, dtype=torch.float32, device="cuda")]
            for shape, dtype in [((3,), torch.float32), ((3, 3), torch.float32),
                                 ((3,), torch.int32), ((3, 3), torch.float32)]:
                buf.append(torch.empty(shape, device="cuda", dtype=dtype))
            rc = evaluate(*(b.data_ptr() for b in buf))
            if rc:
                raise RuntimeError(f"clearance kernel for {label} returned CUDA error {rc}")
            dist, normals, partners, gradient = [b.cpu().numpy() for b in buf[1:]]
            expected, winners, directions, gaps = oracle(q.astype(float))
            np.testing.assert_array_equal(partners, winners)
            np.testing.assert_allclose(dist, expected, atol=2e-7, rtol=0)
            np.testing.assert_allclose(normals, directions, atol=2e-7, rtol=0)
            if label in ("separated", "contact", "penetrating"):
                assert np.sign(dist[0]) == {"separated": 1, "contact": 0, "penetrating": -1}[label]
                assert np.all(np.diff(np.sort(gaps)[:, :2], axis=1) > .01)
                for width in (1e-4, 5e-5):
                    fd = np.column_stack([(oracle(q + e)[0] - oracle(q - e)[0]) / (2 * width)
                                          for e in width * np.eye(3)])
                    np.testing.assert_allclose(gradient, fd, rtol=0, atol=3e-7)
            elif label == "tie":
                assert partners[0] == 1 and gaps[0, 1] == gaps[0, 2]
            else:
                np.testing.assert_array_equal(normals[0], [1, 0, 0])
            print(label, dist.tolist(), partners.tolist(), flush=True)


if __name__ == "__main__":
    main()
