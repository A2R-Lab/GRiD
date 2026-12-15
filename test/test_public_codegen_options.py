"""CPU checks for the options shared by grid-generate and Python registration."""
from pathlib import Path
import re
import sys

import pytest

from grid_codegen import cli
from grid_rbd._compile import generate_grid_cuh


ROBOT = Path(__file__).parent.parent / "external/RBDReference/robot_assets/signed_axis_arm.urdf"


@pytest.mark.parametrize("algorithms", [None, ["minv"]])
def test_cli_and_python_emit_same_capabilities(tmp_path, monkeypatch, algorithms):
    cli_header, python_header = (tmp_path / name for name in ("cli.cuh", "python.cuh"))
    args = ["grid-generate", str(ROBOT), "--dtype", "float64", "--runtime-armature",
            "--no-mujoco-kernels", "-o", str(cli_header)]
    options = {"dtype": "float64", "runtime_armature": True, "enable_mujoco_kernels": False}
    if algorithms is not None:
        args.extend(("--algorithm-list", ",".join(algorithms)))
        options["algorithm_list"] = algorithms
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    generate_grid_cuh(ROBOT, options, python_header)

    def capabilities(path):
        return dict(re.findall(r"^#define (GRID_(?:HAS_|PLANT_HAS_)\w+)([^\n]*)$",
                               path.read_text(), re.MULTILINE))

    expected = capabilities(python_header)
    assert expected
    assert capabilities(cli_header) == expected


@pytest.mark.parametrize("algorithm", ["energy", "kinetic_energy_regressor"])
def test_energy_capability_matches_compiled_guard(tmp_path, algorithm):
    from types import SimpleNamespace
    from grid_rbd import RobotHandle, example_urdf

    header = tmp_path / "grid.cuh"
    handle = object.__new__(RobotHandle)
    handle._runner = SimpleNamespace(num_joints=7, num_vel=7, num_ees=1, num_bodies=7)
    handle._meta = generate_grid_cuh(Path(example_urdf("iiwa14")),
                                    {"algorithm_list": [algorithm]}, header)
    emitted = bool(re.search(r"^\s*#define GRID_HAS_ENERGY 1\b", header.read_text(), re.M))
    assert emitted == (algorithm == "energy")
    assert handle.capabilities()["energy"]["built"] is emitted
