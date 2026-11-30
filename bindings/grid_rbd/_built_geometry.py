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
    from scipy.spatial.transform import Rotation

    from grid_codegen.algorithms._collision import collision_spec_from_urdf
    from grid_codegen.algorithms._spherize import _origin_of
    from grid_codegen.model_descriptor import descriptor_from_robot

    try:
        source = ET.parse(urdf_path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"built geometry requires well-formed URDF XML: {exc}") from exc
    joints = {j.get("name"): j for j in source.findall("joint")}
    if any(j.get("type") not in ("fixed", "revolute", "continuous", "prismatic")
           for j in joints.values()):
        raise ValueError("built_geometry supports independent fixed-base scalar joints")
    robot = parse_model(urdf_path)
    descriptor = descriptor_from_robot(robot)
    if any(j["mimic"] and (j["mimic"]["leader_joint"] is None or
                           j["mimic"].get("kind") == "polynomial") for j in descriptor["joints"]):
        raise ValueError("built geometry requires scalar joints with at most linear mimic coupling")

    incoming = {j.find("child").get("link"): j for j in joints.values()}
    roots = {link.get("name") for link in source.findall("link")} - incoming.keys()
    if len(roots) != 1:
        raise ValueError("a single URDF root link is required")
    root_link = roots.pop()
    bodies = descriptor["bodies"]
    placements = []
    for frame in descriptor["frames"]:
        if frame["kind"] == "root":
            continue
        name = frame["name"]
        joint = joints[name]
        if frame["kind"] == "joint":
            effective = descriptor["joints"][frame["joint_id"]]
            parent = effective["parent_body"]
            transform = effective["T_parent_joint_zero"]
        else:
            parent = frame["attached_body"]
            transform = frame["T_body_frame"]
        parent_link = root_link if parent < 0 else bodies[parent]["name"]
        child = joint.find("child").get("link")
        link = child
        raw = np.eye(4)
        while link != parent_link:
            if link not in incoming:
                raise ValueError(f"{name}: effective parent {parent_link} is outside source ancestry")
            edge = incoming[link]
            step = np.eye(4)
            step[:3, :3], step[:3, 3] = _origin_of(edge)
            raw = step @ raw
            link = edge.find("parent").get("link")
        built = np.asarray(transform)
        rotation_delta = Rotation.from_matrix(raw[:3, :3].T @ built[:3, :3]).magnitude()
        placements.append(dict(joint=name, parent_link=parent_link, child_link=child,
                               T_parent_child_zero=transform,
                               rotation_delta_rad=float(rotation_delta),
                               translation_delta_m=float(np.linalg.norm(built[:3, 3] - raw[:3, 3]))))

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
