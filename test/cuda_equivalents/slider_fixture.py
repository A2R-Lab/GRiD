"""Build the same slider fixture for CUDA checks and CPU header replay."""
import hashlib
import tempfile
from pathlib import Path

from grid_assets import robot_urdf
from URDFParser import URDFParser


def parse_slider(path, name, *, cardinal=False, constant=False, revolute=False):
    if not all(isinstance(v, bool) for v in (cardinal, constant, revolute)):
        raise ValueError("Expected boolean slider switches")
    if name not in {"slider_fixed_tool", "slider_mimic_fixed_tool"}:
        raise ValueError(f"Not a slider fixture: {name}")
    if constant and name != "slider_mimic_fixed_tool":
        raise ValueError("A constant follower needs the mimic fixture")
    source = robot_urdf(name).read_text()
    joints = 2 if name == "slider_mimic_fixed_tool" else 1
    for switch, enabled, pattern, replacement, expected in (
        ("cardinal", cardinal, "0.6 0 0.8", "0 0 1", joints),
        ("constant", constant, 'mimic joint="slide"', 'mimic joint="tool"', 1),
        ("revolute", revolute, 'type="prismatic"', 'type="revolute"', joints),
    ):
        if enabled:
            count = source.count(pattern)
            if count != expected:
                raise ValueError(f"{name}: {switch} expected {expected} matches, found {count}")
            source = source.replace(pattern, replacement)
    path.write_text(source)
    robot = URDFParser().parse(str(path))
    # The robot's name still identifies the original asset. Keep the recipe
    # and exact input hash on this instance, even after the temp file is gone.
    robot._slider_fixture = {
        "cardinal": cardinal, "constant": constant, "revolute": revolute,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return robot


def replay_slider(record):
    if not record.get("urdf_sha256") or record.get("floating"):
        raise ValueError("Expected a fixed-base slider with a source hash")
    fixture = record["slider_fixture"]
    with tempfile.TemporaryDirectory(prefix="slider_replay_") as td:
        robot = parse_slider(Path(td) / "slider.urdf", record["robot"],
                             cardinal=fixture["cardinal"], constant=fixture["constant"],
                             revolute=fixture["revolute"])
    if robot._slider_fixture != fixture:
        raise ValueError("Transformed slider URDF or recipe changed")
    return robot
