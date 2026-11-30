"""Compare Gen3 clearance from source and baked geometry.

Pass a Gen3 URDF whose collision mesh paths resolve on this machine. Requires
grid-rbd, Pinocchio, and the mesh reader for the URDF's collision file format.
"""
import argparse

import numpy as np
import pinocchio as pin

from grid_rbd.conventions import PinocchioMap, built_geometry, kinematic_urdf


def world_centers(model, view, q):
    mapping = PinocchioMap(view["descriptor"], model)
    data = model.createData()
    pin.framesForwardKinematics(model, data, mapping.q_to_pinocchio(q))
    return np.asarray([data.oMf[model.getFrameId(s["frame"], pin.BODY)].act(
        np.asarray(s["center_m"])) for s in view["spheres"]])


def compare(path, spacing):
    view = built_geometry(path, sphere_resolution_m=spacing)
    if not view["spheres"]:
        raise ValueError("the collision cover contains no moving spheres")
    baked = pin.buildModelFromXML(kinematic_urdf(view))
    source = pin.buildModelFromUrdf(str(path))
    q = np.linspace(-.4, .6, view["descriptor"]["nq"])
    centers = world_centers(baked, view, q)
    source_centers = world_centers(source, view, q)
    radii = np.asarray([s["radius_m"] for s in view["spheres"]])
    obstacle_center = np.array([.4, -.1, .3])
    def clearance(points):
        return np.min(np.linalg.norm(points - obstacle_center, axis=1) - radii - .08)
    print(f"{len(radii)} fitted spheres at {spacing:g} m spacing")
    print(f"Maximum centre displacement: {1e6*np.linalg.norm(centers-source_centers, axis=1).max():.4f} µm")
    print(f"Baked clearance:  {clearance(centers):.9f} m")
    print(f"Source clearance: {clearance(source_centers):.9f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf")
    parser.add_argument("--spacing", type=float, default=.05)
    args = parser.parse_args()
    compare(args.urdf, args.spacing)
