"""Nominal fixed-base geometry, independent of the prepared-artifact schema."""
import hashlib
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

from ._model import parse_model


def _artifact_cover(artifact, urdf_path, descriptor, *, include_self_ranges=False):
    """Read the public sphere tier's emitted constants at their device precision."""
    if artifact.model_descriptor != descriptor:
        raise ValueError("geometry descriptor does not match the artifact")
    if hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest() != artifact.meta["urdf_sha256"]:
        raise ValueError("source URDF does not match the artifact")
    options = artifact.meta["code_options"]
    if options.get("collision_native"):
        raise ValueError("geometry export supports sphere covers only")
    if not (options.get("collision") or options.get("spherized_urdf")):
        return None, None
    data = artifact.header.read_bytes()
    if hashlib.sha256(data).hexdigest() != artifact.meta["model_association"]["header_sha256"]:
        raise ValueError("geometry header does not match the artifact")
    header = data.decode("utf-8")
    count = re.search(r"\bconstexpr\s+int\s+NUM_COLLISION_SPHERES\s*=\s*([0-9]+)\s*;", header)
    if count is None:
        raise ValueError("generated header lacks a public sphere tier")
    n = int(count[1])

    def array(name, size, dtype):
        match = re.search(r"\b" + name + r"\s*\[\s*([0-9]+)\s*\]\s*=\s*\{([^{}]*)\}\s*;", header)
        if match is None:
            raise ValueError(f"generated header lacks {name}")
        tokens = match[2].strip().removesuffix(",").split(",")
        if int(match[1]) != max(1, size) or len(tokens) != max(1, size):
            raise ValueError(f"unexpected length for {name}")
        values = [v.strip() for v in tokens]
        if dtype is np.float32:
            values = [v.removesuffix("f").removesuffix("F") for v in values]
        return np.asarray(values[:size], dtype=dtype).tolist()

    cover = dict(anchor=array("sphere_anchor", n, int), offset=array("sphere_offset", 3 * n, np.float32),
                 radius=array("sphere_radius", n, np.float32))
    if include_self_ranges:
        ranges = re.search(r"\bconstexpr\s+int\s+NUM_COLLISION_SELF_CC_RANGES\s*=\s*([0-9]+)\s*;", header)
        if ranges is None:
            raise ValueError("generated header lacks a public self-collision pair table")
        flat = array("g_collision_self_cc_ranges", 3 * int(ranges[1]), int)
        cover["self_cc_ranges"] = [flat[i:i+3] for i in range(0, len(flat), 3)]
    resolution = options.get("collision_res")
    if isinstance(resolution, list):
        resolution = min(resolution)
    return cover, resolution


def built_geometry(urdf_path, *, artifact=None, preview_sphere_resolution_m=None):
    """Inspect the baked geometry of a fixed-base scalar-joint URDF on CPU.

    The descriptor retains its existing identity. Placements in the companion
    span any welded links back to the retained parent. Origin differences
    compare that same path through the source XML at zero joint displacement.
    Pass a prepared consumer artifact to read its emitted sphere rows, or
    preview_sphere_resolution_m to fit a new source preview on CPU.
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
    resolution = preview_sphere_resolution_m
    cover = None
    if artifact is not None:
        if resolution is not None:
            raise ValueError("a prepared artifact supplies its own sphere cover and resolution")
        cover, resolution = _artifact_cover(artifact, urdf_path, descriptor)
    elif resolution is not None:
        with TemporaryDirectory() as tmp:
            cover = collision_spec_from_urdf(robot, urdf_path, resolution,
                                             out_path=str(Path(tmp) / "cover.urdf"))
    if cover is not None:
        for i, (anchor, radius) in enumerate(zip(cover["anchor"], cover["radius"])):
            spheres.append(dict(body_id=anchor, frame=bodies[anchor]["name"],
                                center_m=cover["offset"][3*i:3*i+3], radius_m=radius))
    source_kind = None
    if cover is not None:
        source_kind = "artifact" if artifact is not None else "preview"
    return dict(schema_version=1, descriptor=descriptor,
                excluded_pairs=(artifact.meta.get("sphere_overlap", {}).get("excluded_pairs", [])
                                if artifact is not None else []), root_link=root_link,
                placements=placements, sphere_resolution_m=resolution,
                sphere_source=source_kind,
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
