"""CPU-only checks for documented interfaces and runnable input examples."""
import ast
import csv
import os
import re
from pathlib import Path
from types import SimpleNamespace

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import numpy as np
import pytest

from examples import go2_self_clearance
from examples.integrator_semantics import position_error
from examples.model_inputs import inertial_parameters, model_inputs, regressor_residual

ROOT = Path(__file__).resolve().parents[1]
PIP_PIN = r"^\s*(?:python -m )?pip install ['\"]?grid-rbd==([^'\"\s]+)"

INSTALL_PINS = {
    "README.md": PIP_PIN,
    "docs/source/user_guide/getting_started/fast_robot_setup.rst": PIP_PIN,
    "install/environment.yml": r"^\s*-\s+grid-rbd(?:\[[^\]]+\])?==([^\s#]+)",
    "install/docker/Dockerfile": r"^ARG GRID_RBD_VERSION=([^\s#]+)",
}


@pytest.mark.parametrize(("path", "pin"), INSTALL_PINS.items(), ids=INSTALL_PINS)
def test_install_pin_matches_package_version(path, pin):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    pins = re.findall(pin, (ROOT / path).read_text(), re.MULTILINE)
    assert pins, f"{path}: missing release pin"
    assert set(pins) == {version}, f"{path}: expected {version}, found {pins}"


def test_backend_inventory_matches_class_definitions():
    sources = (
        ("bindings/grid_rbd/_handle.py", "RobotHandle"),
        ("bindings/grid_rbd/jax/__init__.py", "JaxRobotHandle"),
        ("bindings/grid_rbd/torch/__init__.py", "TorchRobotHandle"),
    )
    methods = []
    for path, name in sources:
        tree = ast.parse((ROOT / path).read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        methods.append({n.name for n in cls.body if isinstance(n, ast.FunctionDef)})
    page = ROOT / "docs/source/user_guide/tutorials/backend_coverage.rst"
    table = page.read_text().split("   :widths: 55, 15, 15, 15\n\n", 1)[1].split("\n\n", 1)[0]
    rows = list(csv.reader(table.splitlines(), skipinitialspace=True))
    assert len(rows) == 39  # Guard against accidentally testing an empty/truncated table.
    assert len({row[0] for row in rows}) == len(rows)
    for method, *flags in rows:
        assert flags == ["Yes" if method in m else "No" for m in methods], method


@pytest.mark.parametrize("name,nq,nv", [("iiwa14", 7, 7), ("go2", 19, 18)])
def test_documented_input_packing(name, nq, nv):
    robot, q, qd, u, x = model_inputs(name)
    assert (robot.get_num_pos(), robot.get_num_vel()) == (nq, nv)
    assert q.shape == (2, nq)
    assert qd.shape == u.shape == (2, nv)
    assert x.shape == (2, nq + nv)
    for array in (q, qd, u, x):
        assert array.dtype == np.float32
        assert array.flags.c_contiguous
    np.testing.assert_array_equal(x[:, :nq], q)
    np.testing.assert_array_equal(x[:, nq:], qd)
    if name == "go2":
        np.testing.assert_array_equal(q[:, 3:7], [[0, 0, 0, 1]] * 2)


def test_go2_cpu_preview_stops_before_registration(monkeypatch, capsys):
    def unexpected_registration(*args, **kwargs):
        pytest.fail("CPU preview requested a GPU build")

    monkeypatch.setattr(go2_self_clearance, "build_artifact", unexpected_registration)
    go2_self_clearance.main(ROOT / "grid_assets/robots/go2.urdf", preview_only=True)
    assert capsys.readouterr().out.strip() == "Fixed-base go2: nq=12, nv=12, 52 preview spheres"


def test_go2_host_crosscheck_excludes_parent_child_and_same_body_pairs():
    spheres = [{"body_id": i, "radius_m": .125} for i in [0, 0, 1, 2]]
    centres = np.zeros((2, 4, 3), dtype=np.float32)
    centres[:, 3, 0] = [.375, .125]
    gap, count = go2_self_clearance.numpy_clearance(centres, spheres, [-1, 0, 0])
    assert count == 1
    np.testing.assert_array_equal(gap, [.125, -.125])


def test_documented_inertia_basis_matches_reference_regressor():
    robot, *_ = model_inputs("iiwa14")
    assert inertial_parameters(robot).shape == (10 * robot.get_num_bodies(),)
    assert regressor_residual(robot) < 1e-11


def test_runtime_tool_transform_normalization_cpu_only():
    from grid_rbd._handle import RobotHandle

    # Exercise the real pure-NumPy helper without constructing a GPU handle.
    context = SimpleNamespace(_dt=np.float32)
    normalize = lambda offsets, count: RobotHandle._normalize_ee_offsets(context, offsets, count)
    X = np.eye(4, dtype=np.float32)
    X[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    X[:3, 3] = [0.1, 0.2, 0.3]
    for normalized in normalize(X, 2):
        np.testing.assert_array_equal(normalized.reshape(4, 4, order="F"), X)
    for normalized in normalize([[0, 0, 0.1]], 2):
        actual = normalized.reshape(4, 4, order="F")
        np.testing.assert_array_equal(actual[:3, :3], np.eye(3))
        np.testing.assert_allclose(actual[:3, 3], [0, 0, 0.1])
    np.testing.assert_array_equal(normalize(None, 1)[0].reshape(4, 4), np.eye(4))
    with pytest.raises(ValueError, match="length"):
        normalize([[0, 0, 0], [0, 0, 1]], 3)


def test_fused_control_step_example_registers_per_algorithm():
    example = ROOT / "examples/cuda/fused_control_step"
    source = (example / "fused_control_step.cu").read_text()
    assert "grid::init_grid_kernel_attr_inverse_dynamics_checked" in source
    assert "grid::init_grid<" not in source  # the aggregate compiles every kernel in the header
    assert "grid::inverse_dynamics_device<T>" in source
    # The --json record is a contract with the release-measurement collector.
    for key in ("example", "batch", "fused_us", "layered_us", "repeats", "arch"):
        assert f'\\"{key}\\"' in source, key
    script = example / "build_and_time.sh"
    assert os.access(script, os.X_OK)
    for flag in ("--batch", "--repeats", "--json", "GRID_CUDA_ARCH"):
        assert flag in script.read_text(), flag
    page = (ROOT / "docs/source/user_guide/tutorials/fused_cuda_control_step.rst").read_text()
    assert "examples/cuda/fused_control_step" in page


def test_jax_ik_example_uses_only_jax_and_grid_rbd():
    path = ROOT / "examples/jax/ik_gradient_descent.py"
    tree = ast.parse(path.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert {"jax", "grid_rbd"} <= imported
    assert imported <= {"jax", "grid_rbd", "argparse", "sys", "pathlib", "__future__"}, imported
    page = (ROOT / "docs/source/user_guide/tutorials/jax_ik_gradient_descent.rst").read_text()
    assert "examples/jax/ik_gradient_descent.py" in page


def test_reference_integrator_constant_acceleration():
    # A simple exact-solution check; oscillator/manifold convergence tests live
    # in RBDReference. This test makes no claim about generated GPU kernels.
    for steps in (10, 20, 40, 80):
        assert position_error(steps, "euler") == pytest.approx(0.5 / steps, abs=1e-14)
        assert position_error(steps) < 1e-14
        assert position_error(steps, "constant_acceleration") < 1e-14
        assert position_error(steps, "trapezoidal") < 1e-14
