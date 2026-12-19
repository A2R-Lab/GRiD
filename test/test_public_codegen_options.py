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


def _report_handle(meta):
    from types import SimpleNamespace
    from grid_rbd import RobotHandle

    handle = object.__new__(RobotHandle)
    handle._meta = meta
    handle._runner = SimpleNamespace(**{k: meta[k] for k in
                                      ("num_joints", "num_vel", "num_ees", "num_bodies")})
    return handle


@pytest.mark.parametrize("model", ["iiwa14", "go2", "polynomial"])
@pytest.mark.parametrize("algorithm", ["minv", "inverse_dynamics", "integrator", None])
def test_report_follows_emitted_world_load_and_plant_guards(tmp_path, model, algorithm):
    from grid_rbd import example_urdf
    from test.cuda_equivalents.polynomial_coupling_model import write_polynomial_chain

    path = write_polynomial_chain(tmp_path) if model == "polynomial" else Path(example_urdf(model))
    opts = {"floating_base": model == "go2"}
    if algorithm:
        opts["algorithm_list"] = [algorithm]
    header = tmp_path / "grid.cuh"
    if model == "polynomial" and algorithm is None:
        # The full profile includes unsupported second derivatives.
        with pytest.raises(NotImplementedError, match="polynomial couplings"):
            generate_grid_cuh(path, opts, header)
        return
    meta = generate_grid_cuh(path, opts, header)
    report = _report_handle(meta).capabilities()
    source = header.read_text()
    gates = {
        "xfrc_to_link_wrench": "GRID_HAS_WORLD_WRENCH",
        "world_wrench_gradient": "GRID_HAS_WORLD_WRENCH_GRADIENT",
        "world_wrench_hessian": "GRID_HAS_WORLD_WRENCH_HESSIAN",
        "world_wrench_jacobian": "GRID_HAS_WORLD_WRENCH_JACOBIAN",
        "world_wrench_gradient_point": "GRID_HAS_WORLD_WRENCH_JACOBIAN",
        "world_wrench_hessian_point": "GRID_HAS_WORLD_WRENCH_JACOBIAN",
        "integrator_world_wrench": "GRID_HAS_INTEGRATOR_WORLD_WRENCH",
        "plant_step": "GRID_PLANT_HAS_STEP",
        "plant_step_gradient": "GRID_PLANT_HAS_STEP_GRADIENT",
        "plant_step_hessian": "GRID_PLANT_HAS_STEP_HESSIAN",
    }
    for key, gate in gates.items():
        assert report[key]["built"] is bool(re.search(rf"^\s*#define {gate} 1\b", source, re.M)), key
    assert report["xfrc_to_link_wrench"]["built"] is (algorithm != "minv")
    assert report["world_wrench_jacobian"]["built"] is (algorithm != "minv" and model != "polynomial")
    assert report["minv"]["built"] is (algorithm != "inverse_dynamics")

    # Older compatible records cannot distinguish an omitted child kernel
    # from a generated child without an algorithm_list entry of its own.
    meta.pop("built_surfaces")
    assert _report_handle(meta).capabilities()["xfrc_to_link_wrench"]["built"] is None
