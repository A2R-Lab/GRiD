"""Compare nominal URDF joint origins in the retained parent's frame."""
import xml.etree.ElementTree as ET

import numpy as np


def read_origin_source(urdf_path):
    """Read scalar-joint URDF geometry for the nominal placement comparison."""
    try:
        source = ET.parse(urdf_path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"built geometry requires well-formed URDF XML: {exc}") from exc
    if any(j.get("type") not in ("fixed", "revolute", "continuous", "prismatic")
           for j in source.findall("joint")):
        raise ValueError("origin comparison supports fixed-base scalar-joint URDFs")
    return source


def origin_placements(source, descriptor):
    from scipy.spatial.transform import Rotation
    from .algorithms._spherize import _origin_of

    joints = {j.get("name"): j for j in source.findall("joint")}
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

    return root_link, placements
