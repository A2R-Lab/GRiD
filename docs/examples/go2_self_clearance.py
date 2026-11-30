"""Compute fixed-base go2 sphere-cover self-clearance for two poses.

Run: python go2_self_clearance.py go2.urdf
Requires the GRiD model-view API, nvcc, and a supported NVIDIA GPU.
"""
import argparse
from itertools import combinations

import numpy as np
from grid_rbd import register_robot
from grid_rbd.conventions import built_geometry


def main(urdf):
    view = built_geometry(urdf, preview_sphere_resolution_m=.075)
    spheres = view["spheres"]
    descriptor = view["descriptor"]
    parents = [body["parent_body"] for body in descriptor["bodies"]]
    anchors = [sphere["body_id"] for sphere in spheres]
    targets = [descriptor["joints"][i]["name"] for i in anchors]
    offsets = [sphere["center_m"] for sphere in spheres]
    radii = np.array([sphere["radius_m"] for sphere in spheres])

    # The GPU maps every local centre to world xyz for both configurations.
    q = np.stack([np.zeros(descriptor["nq"]), np.linspace(-.3, .4, descriptor["nq"])])
    robot = register_robot("go2_clearance_example", str(urdf), max_batch_size=len(q),
                           algorithm_list=["end_effector_pose_runtime"])
    try:
        poses = robot.end_effector_pose_runtime(q, ee_joint_names=targets, ee_offsets=offsets)
    finally:
        robot.close()
    assert poses.shape == (2, len(spheres), 6)
    centres = poses[:, :, :3]

    # Compare only spheres on distinct, non-adjacent bodies. The downloadable
    # example reduces on the host so the set of pairs is visible.
    pairs = [(i, j) for i, j in combinations(range(len(spheres)), 2)
             if anchors[i] != anchors[j] and parents[anchors[i]] != anchors[j]
             and parents[anchors[j]] != anchors[i]]
    left, right = np.asarray(pairs).T
    gaps = np.linalg.norm(centres[:, left] - centres[:, right], axis=2) - radii[left] - radii[right]
    nearest = gaps.min(axis=1)
    # Independent FP64 frame kinematics on this exact bundled URDF and cover.
    np.testing.assert_allclose(nearest, [.11268051, .11104135], rtol=0, atol=2e-6)
    print(f"{len(spheres)} preview spheres, {len(pairs)} eligible pairs")
    for index, distance in enumerate(nearest):
        print(f"Pose {index}: {distance:.6f} m self-clearance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf")
    main(parser.parse_args().urdf)
