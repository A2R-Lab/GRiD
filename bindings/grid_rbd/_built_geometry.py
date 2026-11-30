"""Nominal fixed-base geometry, independent of the prepared-artifact schema."""
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

from ._model import parse_model


def built_geometry(urdf_path, *, sphere_resolution_m=None):
    """Inspect the baked geometry of a fixed-base scalar-joint URDF on CPU.

    The descriptor retains its existing identity. Placements in the companion
    span any welded links back to the retained parent. Origin differences
    compare that same path through the source XML at zero joint displacement.
    Sphere rows follow generation order and use retained-body coordinates.
    """
    from grid_codegen.algorithms._collision import collision_spec_from_urdf
    from grid_codegen.model_origins import origin_placements, read_origin_source
    from grid_codegen.model_descriptor import descriptor_from_robot

    source = read_origin_source(urdf_path)
    robot = parse_model(urdf_path)
    descriptor = descriptor_from_robot(robot)
    root_link, placements = origin_placements(source, descriptor)
    bodies = descriptor["bodies"]
    spheres = []
    if sphere_resolution_m is not None:
        with TemporaryDirectory() as tmp:
            cover = collision_spec_from_urdf(robot, urdf_path, sphere_resolution_m,
                                             out_path=str(Path(tmp) / "cover.urdf"))
        for i, (anchor, radius) in enumerate(zip(cover["anchor"], cover["radius"])):
            spheres.append(dict(body_id=anchor, frame=bodies[anchor]["name"],
                                center_m=cover["offset"][3*i:3*i+3], radius_m=radius))
    return dict(schema_version=1, descriptor=descriptor, root_link=root_link,
                placements=placements, sphere_resolution_m=sphere_resolution_m,
                spheres=spheres)


def kinematic_urdf(view):
    """Serialize the companion's frames, joint limits and fitted collision spheres.

    This geometry-only URDF omits inertials, actuation and source visual meshes.
    Its intended use is collision and pose comparison at baked defaults.
    """
    from scipy.spatial.transform import Rotation

    if view["schema_version"] != 1:
        raise ValueError("unsupported built geometry version")
    descriptor = view["descriptor"]
    root = ET.Element("robot", name=descriptor["model_name"])
    links = {name: ET.SubElement(root, "link", name=name) for name in
             [view["root_link"], *(p["child_link"] for p in view["placements"])]}

    def vector(values):
        return " ".join(format(float(v), ".17g") for v in values)

    for sphere in view["spheres"]:
        col = ET.SubElement(links[sphere["frame"]], "collision")
        ET.SubElement(col, "origin", xyz=vector(sphere["center_m"]))
        ET.SubElement(ET.SubElement(col, "geometry"), "sphere", radius=str(sphere["radius_m"]))
    by_name = {j["name"]: j for j in descriptor["joints"]}
    for p in view["placements"]:
        joint = by_name.get(p["joint"])
        element = ET.SubElement(root, "joint", name=p["joint"], type=joint["kind"] if joint else "fixed")
        ET.SubElement(element, "parent", link=p["parent_link"])
        ET.SubElement(element, "child", link=p["child_link"])
        t = np.asarray(p["T_parent_child_zero"])
        rpy = Rotation.from_matrix(t[:3, :3]).as_euler("xyz")
        ET.SubElement(element, "origin", xyz=vector(t[:3, 3]), rpy=vector(rpy))
        if joint:
            ET.SubElement(element, "axis", xyz=vector(joint["axis"]))
            mimic = joint["mimic"]
            if mimic:
                leader = descriptor["joints"][mimic["leader_joint"]]["name"]
                ET.SubElement(element, "mimic", joint=leader, multiplier=str(mimic["multiplier"]),
                              offset=str(mimic["offset"]))
            limits = joint["limits"]
            attrs = {k: str(limits[k]) for k in ("velocity", "effort") if limits[k] is not None}
            if limits["position"]:
                attrs.update(zip(("lower", "upper"), map(str, limits["position"])))
            if joint["kind"] != "continuous" and not {"lower", "upper", "velocity", "effort"} <= attrs.keys():
                raise ValueError(f"{joint['name']}: finite URDF limits required for export")
            if attrs:
                ET.SubElement(element, "limit", **attrs)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")
