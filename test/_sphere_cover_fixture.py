"""Materialize the stored Gen3 0.15 m sphere fit without external mesh assets."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from grid_assets import robot_urdf
from grid_rbd import describe_model


def gen3_fixture(target):
    source = robot_urdf("gen3")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        "0e7c89432f9800ac863ad20da6c0cb4e211d0e2cd4faea1b88aa7570d55c7bf2")
    cover = json.loads((Path(__file__).parent / "fixtures/gen3_overlap_015.json").read_text())
    bodies = describe_model(source)["bodies"]
    tree = ET.parse(source)
    links = {link.get("name"): link for link in tree.iter("link")}
    for link in links.values():
        for element in link.findall("collision"):
            link.remove(element)
    for i, (a, r) in enumerate(zip(cover["anchor"], cover["radius"], strict=True)):
        link = links[bodies[a]["name"]]
        collision = ET.SubElement(link, "collision")
        xyz = " ".join(str(v) for v in cover["offset"][3*i:3*i+3])
        ET.SubElement(collision, "origin", xyz=xyz)
        ET.SubElement(ET.SubElement(collision, "geometry"), "sphere", radius=str(r))
    tree.write(target, encoding="utf-8")
    return target
