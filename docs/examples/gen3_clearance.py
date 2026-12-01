"""Compare Gen3 clearance from source and baked geometry.

Pass a Gen3 URDF whose collision mesh paths resolve on this machine. Requires
grid-rbd, Pinocchio, and the mesh reader for the URDF's collision file format.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from grid_rbd.conventions import PinocchioMap, built_geometry, kinematic_urdf


def relocate_gen3_meshes(source, package, destination):
    """Rebase the bundled URDF's mesh references onto the local Kinova package."""
    tree = ET.parse(source)
    for mesh in tree.findall(".//mesh"):
        filename = mesh.attrib["filename"]
        prefix, marker, relative = filename.partition("kortex_description/")
        if not marker or (prefix and not prefix.endswith("/")):
            raise ValueError(f"expected a kortex_description mesh, found {filename}")
        path = (package / relative).resolve()
        if not path.is_relative_to(package.resolve()) or not path.is_file():
            raise ValueError(f"missing Kinova mesh in the supplied package: {relative}")
        mesh.set("filename", str(path))
    tree.write(destination, encoding="utf-8", xml_declaration=True)


def world_centers(model, view, q):
    mapping = PinocchioMap(view["descriptor"], model)
    data = model.createData()
    pin.framesForwardKinematics(model, data, mapping.q_to_pinocchio(q))
    return np.asarray([data.oMf[model.getFrameId(s["frame"], pin.BODY)].act(
        np.asarray(s["center_m"])) for s in view["spheres"]])


def compare(path, spacing=None, *, artifact=None):
    view = built_geometry(path, artifact=artifact, preview_sphere_resolution_m=spacing)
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
    resolution = view["sphere_resolution_m"]
    label = "prepared artifact" if view["sphere_source"] == "artifact" else "source preview"
    spacing_label = f" at {resolution:g} m spacing" if resolution is not None else ""
    print(f"{len(radii)} spheres from {label}{spacing_label}")
    print(f"Maximum centre displacement: {1e6*np.linalg.norm(centers-source_centers, axis=1).max():.4f} µm")
    print(f"Baked clearance:  {clearance(centers):.9f} m")
    print(f"Source clearance: {clearance(source_centers):.9f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf")
    cover = parser.add_mutually_exclusive_group()
    cover.add_argument("--spacing", type=float, help="fit a source preview at this spacing (default 0.05 m)")
    cover.add_argument("--artifact", nargs=2, metavar=("CONSUMER", "NAME"),
                       help="read the public sphere tier from a prepared consumer artifact")
    parser.add_argument("--kortex-description", type=Path,
                        help="Kinova kortex_description directory for the bundled GRiD URDF")
    args = parser.parse_args()
    if args.artifact:
        from grid_rbd import load_artifact

        if args.kortex_description is not None:
            parser.error("--artifact requires the same URDF bytes used during preparation")
        compare(args.urdf, artifact=load_artifact(*args.artifact))
    elif args.kortex_description is None:
        compare(args.urdf, .05 if args.spacing is None else args.spacing)
    else:
        with TemporaryDirectory() as directory:
            local = Path(directory) / "gen3.urdf"
            relocate_gen3_meshes(args.urdf, args.kortex_description, local)
            compare(local, .05 if args.spacing is None else args.spacing)
