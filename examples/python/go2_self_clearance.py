"""Get fixed-base go2 self-clearance for two poses, or inspect the model on CPU."""
import argparse
import ctypes
from itertools import combinations
from pathlib import Path

import numpy as np
from grid_rbd import build_artifact
from grid_rbd.conventions import built_geometry


def numpy_clearance(centres, spheres, parents):
    """Check all pairs on distinct, non-adjacent bodies in float64."""
    anchors = [s["body_id"] for s in spheres]
    radii = np.array([s["radius_m"] for s in spheres])
    pairs = [(i, j) for i, j in combinations(range(len(spheres)), 2)
             if anchors[i] != anchors[j] and parents[anchors[i]] != anchors[j]
             and parents[anchors[j]] != anchors[i]]
    if not pairs:
        raise ValueError("the model has no eligible sphere pairs")
    left, right = np.array(pairs).T
    centres = np.asarray(centres, dtype=np.float64)
    gaps = np.linalg.norm(centres[:, left] - centres[:, right], axis=2) - radii[left] - radii[right]
    return gaps.min(axis=1), len(pairs)


def main(urdf, *, preview_only=False):
    if preview_only:
        preview = built_geometry(urdf, preview_sphere_resolution_m=.075)
        desc = preview["descriptor"]
        print(f"Fixed-base go2: nq={desc['nq']}, nv={desc['nv']}, {len(preview['spheres'])} preview spheres")
        return

    source = Path(__file__).with_suffix(".cu")
    artifact = build_artifact("quickstart", "go2_clearance", urdf, sources=[source],
                              algorithm_list=["kinematics"], collision=True, collision_res=.075)
    print("Compiled CUDA consumer." if artifact.compiled else "Reused CUDA build.")
    view = built_geometry(urdf, artifact=artifact)
    spheres = view["spheres"]
    nq = view["descriptor"]["nq"]
    q = np.array([np.zeros(nq), np.linspace(-.3, .4, nq)], dtype=np.float32)
    rows = np.empty((len(q), 1 + 3 * len(spheres)), dtype=np.float32)
    evaluate = ctypes.CDLL(str(artifact.path)).go2_clearance
    matrix = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
    evaluate.argtypes = [matrix, ctypes.c_int, ctypes.c_int, ctypes.c_int, matrix]
    evaluate.restype = ctypes.c_char_p
    error = evaluate(q, len(q), nq, len(spheres), rows)
    if error:
        raise RuntimeError(error.decode())

    gpu = rows[:, 0]
    centres = rows[:, 1:].reshape(len(q), len(spheres), 3)
    parents = [body["parent_body"] for body in view["descriptor"]["bodies"]]
    host, count = numpy_clearance(centres, spheres, parents)
    np.testing.assert_allclose(gpu, host, rtol=1e-6, atol=2e-7)
    # Independent FP64 frame-kinematics reference for these two bundled go2 poses.
    np.testing.assert_allclose(gpu, [.11268051, .11104135], rtol=0, atol=2e-6)
    print(f"{len(spheres)} baked spheres, {count} eligible pairs")
    for i, value in enumerate(gpu):
        print(f"Pose {i}: GPU {value:.6f} m, NumPy check {host[i]:.6f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", nargs="?",
                        help="go2 URDF (default: the copy shipped in the wheel)")
    parser.add_argument("--preview-only", action="store_true", help="Inspect the sphere cover on CPU and exit")
    args = parser.parse_args()
    if args.urdf is None:
        from grid_rbd import example_urdf
        args.urdf = example_urdf("go2")
    main(args.urdf, preview_only=args.preview_only)
