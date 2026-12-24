"""CPU-only checks for documented interfaces and runnable input examples."""
import ast
import contextlib
import csv
import importlib.util
import inspect
import io
import json
import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import numpy as np
import pytest

from examples.integrator_semantics import position_error
from examples.model_inputs import inertial_parameters, model_inputs, regressor_residual

ROOT = Path(__file__).resolve().parents[1]


def _load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _iiwa14_header(tmp_path, **options):
    """The parsed packaged iiwa14 and the text of a header generated for it."""
    from grid_codegen.GRiDCodeGenerator import GRiDCodeGenerator
    from grid_rbd import example_urdf
    from URDFParser import URDFParser

    path = tmp_path / "grid.cuh"
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(str(example_urdf("iiwa14")))
        GRiDCodeGenerator(robot).gen_all_code(output_path=str(path), **options)
    return robot, path.read_text()


go2_self_clearance = _load_script(ROOT / "examples/python/go2_self_clearance.py")
PIP_PIN = r"^\s*(?:python -m )?pip install ['\"]?grid-rbd==([^'\"\s]+)"

INSTALL_PINS = {
    "README.md": PIP_PIN,
    "docs/source/user_guide/getting_started/first_result.rst": PIP_PIN,
    "docs/source/user_guide/cuda/collisions.rst": PIP_PIN,
    "install/environment.yml": r"^\s*-\s+grid-rbd(?:\[[^\]]+\])?==([^\s#]+)",
    "install/docker/Dockerfile": r"^ARG GRID_RBD_VERSION=([^\s#]+)",
}


@pytest.mark.parametrize(("path", "pin"), INSTALL_PINS.items(), ids=INSTALL_PINS)
def test_install_pin_matches_package_version(path, pin):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    pins = re.findall(pin, (ROOT / path).read_text(), re.MULTILINE)
    assert pins, f"{path}: missing release pin"
    assert set(pins) == {version}, f"{path}: expected {version}, found {pins}"


HANDLE_SOURCES = (
    "bindings/grid_rbd/_surface_common.py",
    "bindings/grid_rbd/_handle.py",
    "bindings/grid_rbd/jax/__init__.py",
    "bindings/grid_rbd/torch/__init__.py",
)
HANDLES = ("RobotHandle", "JaxRobotHandle", "TorchRobotHandle")
SUPPORT_PAGE = "docs/source/api_reference/cuda_support_status.rst"


def _handle_classes():
    """Every top-level class of the handle modules, parsed and never imported:
    the modules need jax, torch and the compiled core."""
    classes = {}
    for path in HANDLE_SOURCES:
        for node in ast.parse((ROOT / path).read_text()).body:
            if isinstance(node, ast.ClassDef):
                assert node.name not in classes, node.name
                classes[node.name] = node
    return classes


def _resolved_methods(classes, name):
    """Method name to (defining class, function node), following the bases
    depth first in declaration order, as attribute lookup does for these
    single-chain hierarchies."""
    found = {}
    pending = [name]
    while pending:
        cls = classes[pending.pop(0)]
        for node in cls.body:
            if isinstance(node, ast.FunctionDef):
                found.setdefault(node.name, (cls.name, node))
        pending = [b.id for b in cls.bases if isinstance(b, ast.Name) and b.id in classes] + pending
    return found


def _csv_table(widths):
    text = (ROOT / SUPPORT_PAGE).read_text()
    table = text.split(f"   :widths: {widths}\n\n", 1)[1].split("\n\n", 1)[0]
    rows = list(csv.reader(table.splitlines(), skipinitialspace=True))
    assert len({row[0] for row in rows}) == len(rows)
    return rows


def _torch_forward_only():
    """``FORWARD_ONLY_METHODS`` minus the methods that guard in their own body,
    read from the source of the torch module."""
    tree = ast.parse((ROOT / "bindings/grid_rbd/torch/__init__.py").read_text())
    values = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Name)}
    refused = set(ast.literal_eval(values["FORWARD_ONLY_METHODS"]))
    guarded = set(ast.literal_eval(values["_GUARDED_IN_BODY"].args[0]))
    assert guarded < refused
    return refused - guarded


def _calls(function, attribute):
    return [n for n in ast.walk(function) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == attribute]


def test_backend_inventory_matches_class_definitions():
    classes = _handle_classes()
    methods = [_resolved_methods(classes, name) for name in HANDLES]
    rows = _csv_table("55, 15, 15, 15")
    assert len(rows) == 47  # Guard against accidentally testing an empty/truncated table.
    for method, *flags in rows:
        assert flags == ["Yes" if method in m else "No" for m in methods], method


def test_inherited_world_force_methods_are_listed_as_public():
    classes = _handle_classes()
    listed = {method: flags for method, *flags in _csv_table("55, 15, 15, 15")}
    for name in ("xfrc_to_link_wrench", "world_wrench_jacobian", "world_wrench_gradient",
                 "world_wrench_hessian"):
        for handle in ("JaxRobotHandle", "TorchRobotHandle"):
            # Not in the class body: the old direct-definition check reported No.
            assert name not in {n.name for n in classes[handle].body if isinstance(n, ast.FunctionDef)}
            assert _resolved_methods(classes, handle)[name][0] == "BaseDelegateMixin", (handle, name)
        assert listed[name] == ["Yes", "Yes", "Yes"], name
    # Negative control: a method no base provides stays absent after resolution.
    for handle in ("JaxRobotHandle", "TorchRobotHandle"):
        assert "fk_batched" not in _resolved_methods(classes, handle)
    assert listed["fk_batched"] == ["Yes", "No", "No"]


def test_differentiation_table_matches_the_refusals_in_the_code():
    from grid_codegen.abi_specs import ABI_SPECS

    classes = _handle_classes()
    frameworks = [_resolved_methods(classes, name) for name in HANDLES[1:]]
    refused = _torch_forward_only()
    rows = _csv_table("46, 27, 27")
    assert len(rows) == 20
    for method, jax_mode, torch_mode in rows:
        assert all(method in m for m in frameworks), method
        assert jax_mode == torch_mode, method
        assert (torch_mode == "raises") == (method in refused), method
        assert (torch_mode == "analytic VJP") == (method in ABI_SPECS and ABI_SPECS[method].vjp is not None), method
        if torch_mode == "concrete arrays only":
            for resolved in frameworks:
                owner, function = resolved["_" + method if method == "plant_step_hessian" else method]
                assert owner == "BaseDelegateMixin" and _calls(function, "_world_delegate"), method
    modes = {method: mode for method, _, mode in rows}
    # The refused mode of the inherited world-force methods: no gradient through them.
    for name in ("xfrc_to_link_wrench", "world_wrench_jacobian", "world_wrench_gradient",
                 "world_wrench_hessian"):
        assert name in refused and modes[name] == "raises", name
    # The host-composed methods refuse a traced or gradient-carrying input.
    for handle in HANDLES[1:]:
        concrete = _resolved_methods(classes, handle)["_concrete"]
        assert concrete[0] == handle
        assert any(isinstance(n, ast.Raise) for n in ast.walk(concrete[1]))


def test_parameterized_dynamics_take_a_link_frame_load_only():
    classes = _handle_classes()
    page = (ROOT / SUPPORT_PAGE).read_text()
    for handle in HANDLES[1:]:
        resolved = _resolved_methods(classes, handle)
        for name in ("inverse_dynamics_wrt_params", "forward_dynamics_wrt_params"):
            owner, function = resolved[name]
            assert owner == handle
            assert "f_ext" in {a.arg for a in function.args.kwonlyargs}, (handle, name)
            (refusal,) = _calls(function, "_refuse_world_wrench")
            assert refusal.args[0].value == name
    assert "inverse_dynamics_wrt_params" not in _resolved_methods(classes, "RobotHandle")
    assert "take an\n  optional link-frame ``f_ext``" in page


def test_native_registration_table_matches_the_abi_rows():
    from grid_codegen.abi_specs import ABI_SPECS

    text = (ROOT / SUPPORT_PAGE).read_text()
    table = text.split(".. list-table:: Native registration of the operations in the ABI table", 1)[1]
    table = table.split("\nThe ABI table also carries", 1)[0]
    checked = set()
    for row in table.split("\n   * - ")[2:]:
        cells = [" ".join(cell.split()) for cell in row.split("\n     - ")]
        assert len(cells) == 4, cells
        for name in re.findall(r"``(\w+)``", cells[0]):
            if name not in ABI_SPECS:
                continue
            spec = ABI_SPECS[name]
            expected = {"optional": "optional", "produces": "produces it", "none": "no"}[spec.f_ext_mode]
            if spec.surface_class == "python_only":
                expected = "no kernel of its own"
            assert cells[1] == expected, name
            assert cells[2] == ("yes" if spec.has_mjx_twin else "no"), name
            native = cells[3]
            assert native.startswith("None.") == (spec.surface_class == "python_only"), name
            assert ("no C entry point" in native) == (spec.surface_class == "ffi_only"), name
            assert native.startswith("Kernel and launch-table entry only") == (spec.surface_class == "kernel_only"), name
            assert ("world-wrench family" in native) == (spec.surface_class == "world_wrench"), name
            checked.add(name)
    assert len(checked) >= 30
    for name in ("inverse_dynamics_wrt_params", "world_wrench_hessian", "integrator_world_wrench",
                 "f_ext_gradient_dq", "forward_dynamics_parameter_gradient", "plant_step_hessian"):
        assert name in checked, name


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


def test_readme_preview_uses_wheel_assets(tmp_path, monkeypatch, capsys):
    script = ROOT / "examples/preview_go2.py"
    body = script.read_text().split("\n", 1)[1]
    assert f"```python\n{body}```" in (ROOT / "README.md").read_text()
    monkeypatch.chdir(tmp_path)
    _load_script(script)
    assert capsys.readouterr().out.strip() == "12 12 52"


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
    page = (ROOT / "docs/source/user_guide/cuda/fused_cuda_control_step.rst").read_text()
    assert "examples/cuda/fused_control_step" in page


def test_jax_ik_example_uses_only_jax_and_grid_rbd():
    path = ROOT / "examples/python/ik_gradient_descent.py"
    tree = ast.parse(path.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert {"jax", "grid_rbd"} <= imported
    assert imported <= {"jax", "grid_rbd", "argparse", "sys", "pathlib", "__future__"}, imported
    page = (ROOT / "docs/source/user_guide/python/jax_ik_gradient_descent.rst").read_text()
    assert ':download:`ik_gradient_descent.py <../../../../examples/python/ik_gradient_descent.py>`' in page
    assert 'grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"), backend="jax")' in page
    assert "grid_assets" not in page


def test_jax_ik_download_selects_the_model_before_registration(tmp_path, monkeypatch):
    import grid_rbd

    script = tmp_path / "ik_gradient_descent.py"
    shutil.copyfile(ROOT / "examples/python" / script.name, script)
    monkeypatch.chdir(tmp_path)
    example = _load_script(script)
    # JAX is optional on the CPU lane. Stop at the first GPU operation.
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(numpy=np))
    monkeypatch.setitem(sys.modules, "jax.numpy", np)
    calls = []

    class StopAtRegistration(Exception):
        pass

    def capture(urdf, *, backend):
        calls.append((Path(urdf).resolve(), backend))
        raise StopAtRegistration

    monkeypatch.setattr(grid_rbd, "load_robot", capture)
    packaged = Path(grid_rbd.example_urdf("iiwa14")).resolve()
    monkeypatch.setattr(sys, "argv", [script.name])
    with pytest.raises(StopAtRegistration):
        example.main()
    assert calls == [(packaged, "jax")]

    custom = tmp_path / "my arm.urdf"
    shutil.copyfile(packaged, custom)
    monkeypatch.delattr(grid_rbd, "example_urdf")  # Explicit paths bypass the packaged model.
    monkeypatch.setattr(sys, "argv", [script.name, "--urdf", custom.name])
    with pytest.raises(StopAtRegistration):
        example.main()
    assert calls[-1] == (custom, "jax")

    monkeypatch.setattr(sys, "argv", [script.name, "--urdf", "missing.urdf"])
    with pytest.raises(SystemExit, match="URDF not found: missing.urdf"):
        example.main()
    assert len(calls) == 2


def test_reference_integrator_constant_acceleration():
    # A simple exact-solution check; oscillator/manifold convergence tests live
    # in RBDReference. This test makes no claim about generated GPU kernels.
    for steps in (10, 20, 40, 80):
        assert position_error(steps, "euler") == pytest.approx(0.5 / steps, abs=1e-14)
        assert position_error(steps) < 1e-14
        assert position_error(steps, "constant_acceleration") < 1e-14
        assert position_error(steps, "trapezoidal") < 1e-14


def test_upgrade_examples_use_the_installed_model_layout():
    """Run the new standalone calls exactly as printed, without loading CUDA."""
    from grid_rbd import conventions, describe_model, example_urdf

    text = (ROOT / "docs/source/user_guide/getting_started/installation.rst").read_text()
    section = text.split(".. _upgrading-from-0-7-6:", 1)[1].split("Source install for contributors", 1)[0]
    blocks = re.findall(r"::\n\n((?:   [^\n]*\n)+)", section)
    calls = [block for block in blocks if "descriptor=" in block]
    assert len(calls) == 2
    arm = describe_model(str(example_urdf("iiwa14")))
    base = describe_model(str(example_urdf("go2")), floating_base=True)
    rng = np.random.default_rng(7)
    q = rng.normal(size=base["nq"])
    q[3:7] /= np.linalg.norm(q[3:7])
    a = rng.normal(size=base["nv"])
    names = dict(c=conventions, arm=SimpleNamespace(model_descriptor=arm),
                 floating=SimpleNamespace(model_descriptor=base),
                 arm_q=np.zeros(arm["nq"]), arm_v=rng.normal(size=arm["nv"]),
                 base_q=q, base_v=rng.normal(size=base["nv"]), base_a=a.copy())
    import textwrap
    for block in calls:
        exec(textwrap.dedent(block), names)
    np.testing.assert_array_equal(names["arm_v_mj"], names["arm_v"])
    np.testing.assert_allclose(names["base_a"], a, rtol=1e-12, atol=1e-12)


def test_inverse_dynamics_trace_matches_the_generated_header(tmp_path):
    """The trace on the code generation page: its names, its table entries, its line of code and its torque."""
    from RBDReference import RBDReference

    page = (ROOT / "docs/source/contributing/codegen_architecture.rst").read_text()
    trace = page.split(".. _trace-inverse-dynamics:", 1)[1].split("Orchestrator signature", 1)[0]
    robot, header = _iiwa14_header(tmp_path, algorithm_list=["inverse_dynamics"])

    names = set(re.findall(r"``((?:inverse_dynamics|init_XImats|load_update|launch_cfg|INVERSE)\w*|[hsd]_\w+)", trace))
    assert len(names) >= 15
    assert not {name for name in names if not re.search(rf"\b{name}\b", header)}
    assert "s_XImats[36] = static_cast<T>(-s_temp[8]);" in trace and "s_XImats[36] = static_cast<T>(-s_temp[8]);" in header
    assert "h_XImats[41] = static_cast<T>(-0.2025);" in header
    assert "s_c[dof_id] = (1) * s_vaf[84 + 6*dof_id + 2];" in header

    q, qd = np.zeros((2, 7))
    q[1] = np.pi / 2
    tau, _, _, f = RBDReference(robot).inverse_dynamics(q, qd)
    np.testing.assert_allclose([tau[1], f[2, 1]], -80.578653, atol=1e-6)
    rows = re.findall(r"   \* - (\d)\n     - ([\d.]+)\n     - ([\d. +]+)\n     - ([\d.]+)\n", trace)
    assert len(rows) == 6
    for _, mass, distance, product in rows:
        assert float(mass) * sum(map(float, distance.split("+"))) == pytest.approx(float(product), abs=1e-9)
    assert 9.81 * sum(float(row[3]) for row in rows) == pytest.approx(-tau[1], abs=1e-4)


def test_documented_placement_parameters_match_the_generated_signatures(tmp_path):
    """Each device function of the tier page is listed with the template parameters the header gives it."""
    page = (ROOT / "docs/source/user_guide/cuda/resource_tier_system.rst").read_text()
    section = page.split("Inline-CUDA entry points\n---", 1)[1].split("\n.. _", 1)[0]
    listed = re.findall(r"``(\w+_(?:device|contract))<T, ([\w, ]+)>", section)
    assert len(listed) == 5
    _, header = _iiwa14_header(tmp_path, algorithm_list=[
        "fdsva_so", "forward_dynamics_gradient", "end_effector_pose_hessian"])
    for name, parameters in listed:
        template = re.search(rf"template <typename T, ([^>]*)>\s+__device__[^\n]*\n\s*void {name}\(", header)
        assert template, name
        names = [part.split("=")[0].split()[-1] for part in template.group(1).split(",")]
        assert parameters.split(", ") == names, name


def test_troubleshooting_quotes_messages_that_the_code_produces():
    """Every message in the tables is a string of the product, in full or up to its values."""
    text = (ROOT / "docs/source/user_guide/getting_started/troubleshooting.rst").read_text()
    sources = [*(ROOT / "bindings/grid_rbd").rglob("*.py"), *(ROOT / "bindings/grid_rbd").glob("*.cu*"),
               ROOT / "bindings/src/_core.cpp", *(ROOT / "grid_codegen").rglob("*.py")]
    code = "\n".join(path.read_text() for path in sources)
    code = re.sub(r'"[ \t]*\n\s*[fr]?"', "", code)          # adjacent literals are one string
    code += "\n".join(("StaleRobotError from get_robot", "RobotNotRegisteredError from get_robot",
                       "ArtifactIncompatibleError from load_artifact"))
    outside = ("error: externally-managed-environment", "no kernel image is available")  # pip and PyTorch
    cells = re.findall(r"^   \* - (.*?)\n     - ", text.split("How long buffers live")[0], re.S | re.M)
    quoted = [" ".join(q.split()) for cell in cells for q in re.findall(r"``(.*?)``", cell, re.S)
              if not re.fullmatch(r"get_robot|load_artifact", q)]
    assert len(quoted) >= 22
    for message in quoted:
        if message in outside:
            continue
        parts = [part.strip(" '") for part in re.split(r"\.\.\.|\bN\b|\bM\b|<kernel>", message)]
        for part in filter(None, parts):
            assert part in code or part.replace("GRID", "GRID %s", 1) in code, (message, part)


def test_joint_barriers_add_and_costs_overwrite_by_default(tmp_path):
    """The accumulation rules of the troubleshooting page, read from the emitted functions."""
    _, header = _iiwa14_header(tmp_path, emit_plant=True, algorithm_list=["end_effector_pose_hessian"])
    functions = re.findall(r"template <([^>]*)>\s+__device__\s+void (\w+_(?:cost|barrier)(?:_gradient|_hessian)?)\(", header)
    costs = [(name, args) for args, name in functions if name.endswith(("cost", "cost_gradient", "cost_hessian"))]
    barriers = [(name, args) for args, name in functions if "barrier" in name]
    assert len(costs) >= 10 and all("bool ACCUMULATE = false" in args for _, args in costs)
    assert len(barriers) == 9 and not any("ACCUMULATE" in args for _, args in barriers)
    for name, _ in barriers:
        body = header.split(f"void {name}(", 1)[1].split("/**", 1)[0]
        assert re.search(r"s_(out|grad|hess)\[[^\]]*\] \+= ", body), name
        assert not re.search(r"s_(out|grad|hess)\[[^\]]*\] = ", body), name


BACKEND_HANDLES = dict(zip(("numpy", "jax", "torch"), HANDLES))


def _example_code():
    """The Python of every example: a script as it is, a notebook as its code cells in order."""
    for path in sorted((ROOT / "examples").rglob("*")):
        if path.suffix == ".py" and path.name != "conftest.py":
            yield path.relative_to(ROOT / "examples").as_posix(), path.read_text()
        elif path.suffix == ".ipynb":
            cells = json.loads(path.read_text())["cells"]
            yield path.relative_to(ROOT / "examples").as_posix(), "\n".join(
                "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")


def _example_text():
    """The Markdown of every notebook."""
    for path in sorted((ROOT / "examples/notebooks").glob("*.ipynb")):
        cells = json.loads(path.read_text())["cells"]
        yield path.relative_to(ROOT / "examples").as_posix(), "\n\n".join(
            "".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown")


def _signature(function):
    """The signature of a method that is parsed and not imported; ``self`` is left out."""
    a, P = function.args, inspect.Parameter
    positional = a.posonlyargs + a.args
    required = len(positional) - len(a.defaults)
    parameters = [P(p.arg, P.POSITIONAL_OR_KEYWORD, default=P.empty if i < required else None)
                  for i, p in enumerate(positional)][1:]
    parameters += [P(a.vararg.arg, P.VAR_POSITIONAL)] if a.vararg else []
    parameters += [P(p.arg, P.KEYWORD_ONLY, default=P.empty if d is None else None)
                   for p, d in zip(a.kwonlyargs, a.kw_defaults)]
    parameters += [P(a.kwarg.arg, P.VAR_KEYWORD)] if a.kwarg else []
    return inspect.Signature(parameters)


def _api_errors(source, classes):
    """Calls and reads of the grid_rbd package and of its handles that the code of this checkout does not offer."""
    import grid_rbd

    handles, errors, checked = {}, [], 0
    package = {name: getattr(grid_rbd, name) for name in grid_rbd.__all__}
    methods = {name: _resolved_methods(classes, name) for name in HANDLES}
    # Instance attributes: self.<name> = ... in the class or a base.
    stored = {name: {t.attr for owner in {name, *(o for o, _ in methods[name].values())}
                     for n in ast.walk(classes[owner]) if isinstance(n, (ast.Assign, ast.AnnAssign))
                     for t in ast.walk(n) if isinstance(t, ast.Attribute) and isinstance(t.ctx, ast.Store)}
              for name in HANDLES}

    def fits(call, signature, label, skip=()):
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
            bind = signature.bind_partial   # *args or **options: the names that are written out still have to exist
        else:
            bind = signature.bind
        try:
            bind(*(a for a in call.args if not isinstance(a, ast.Starred)),
                 **{k.arg: None for k in call.keywords if k.arg and k.arg not in skip})
        except TypeError as error:
            errors.append(f"line {call.lineno}: {label}: {error}")

    tree = ast.parse(source)
    nodes = sorted((n for n in ast.walk(tree) if hasattr(n, "lineno")), key=lambda n: (n.lineno, n.col_offset))
    for node in nodes:      # which names hold a handle, and of which backend
        target, value = None, None
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
        elif isinstance(node, ast.With) and isinstance(node.items[0].optional_vars, ast.Name):
            target, value = node.items[0].optional_vars.id, node.items[0].context_expr
        elif isinstance(node, ast.FunctionDef) and any(a.arg == "robot" for a in node.args.args):
            handles.setdefault("robot", "RobotHandle")
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and isinstance(value.func.value, ast.Name):
            base, name = value.func.value.id, value.func.attr
            if base == "grid_rbd" and name in ("load_robot", "register_robot"):
                backend = next((k.value.value for k in value.keywords if k.arg == "backend"), "numpy")
                handles[target] = BACKEND_HANDLES[backend]
            elif base in handles and name == "context":
                handles[target] = handles[base]
    called = {id(n.func): n for n in nodes if isinstance(n, ast.Call)}
    for node in nodes:
        if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
            continue
        base, name, call = node.value.id, node.attr, called.get(id(node))
        if base == "grid_rbd" and name != "conventions":
            checked += 1
            if name not in package:
                errors.append(f"line {node.lineno}: grid_rbd.{name} does not exist")
            elif call and name == "load_robot":     # its other keywords go to register_robot
                own = set(inspect.signature(grid_rbd.load_robot).parameters)
                fits(call, inspect.signature(grid_rbd.load_robot), "grid_rbd.load_robot")
                unknown = {k.arg for k in call.keywords} - own - set(inspect.signature(grid_rbd.register_robot).parameters)
                errors.extend(f"line {node.lineno}: grid_rbd.load_robot: no option {k}" for k in sorted(unknown))
            elif call:
                fits(call, inspect.signature(package[name]), f"grid_rbd.{name}")
        elif base in handles:
            checked += 1
            if name in methods[handles[base]]:
                if call:
                    fits(call, _signature(methods[handles[base]][name][1]), f"{handles[base]}.{name}")
            elif name not in stored[handles[base]]:
                errors.append(f"line {node.lineno}: {handles[base]}.{name} does not exist")
    return errors, checked


def test_examples_call_the_package_as_it_is():
    """Every name and argument an example uses exists. The GPU lanes run the examples; this finds a stale call on the CPU."""
    classes = _handle_classes()
    counts = {}
    for path, source in _example_code():
        errors, counts[path] = _api_errors(source, classes)
        assert not errors, (path, errors)
    # A script that loads a robot and has nothing checked means that the scan lost track of its handle.
    assert all(counts[path] >= 5 for path, source in _example_code() if "load_robot(" in source), counts


@pytest.mark.parametrize("line,message", [
    ("robot.forward_dynamic(q, qd, u)", "RobotHandle.forward_dynamic does not exist"),
    ("robot.forward_dynamics(q)", "missing a required argument"),
    ("robot.forward_dynamics(q, qd, u, force=f)", "unexpected keyword argument 'force'"),
    ("grid_rbd.load_robot(urdf, runtime_inertias=True)", "no option runtime_inertias"),
    ("grid_rbd.load(urdf)", "grid_rbd.load does not exist"),
])
def test_a_stale_example_call_is_found(line, message):
    load = "robot = grid_rbd.load_robot(urdf)\nrobot.forward_dynamics(q, qd, u, f_ext=f)\n"
    classes = _handle_classes()
    assert _api_errors(load, classes)[0] == []
    errors, _ = _api_errors(load + line, classes)
    assert len(errors) == 1 and message in errors[0], errors


def test_examples_index_lists_each_example_once():
    """examples/README.md: one table row per example, and no dead link in the README files of the folder."""
    examples = ROOT / "examples"
    link = re.compile(r"\]\((?!https?://)([^)#]+)(?:#[^)]*)?\)")
    readmes = sorted(examples.rglob("README.md"))
    assert len(readmes) == 4
    for readme in readmes:
        for target in link.findall(readme.read_text()):
            assert (readme.parent / target).exists(), (readme, target)

    index = (examples / "README.md").read_text()
    rows = [line for line in index.splitlines() if line.startswith("| [")]
    listed = [link.search(row.split("|")[1]).group(1).rstrip("/") for row in rows]
    helpers = {"notebooks/conftest.py", "cuda/validate.py", "cuda/validate_so.py"}
    runnable = {path.relative_to(examples).as_posix() for path in examples.rglob("*")
                if path.suffix in (".py", ".ipynb", ".sh")} - helpers
    runnable = {name.replace("/build_and_time.sh", "") for name in runnable} | {"codegen/README.md"}
    assert sorted(listed) == sorted(runnable)
    for row in rows:
        needs = {need.strip() for need in row.split("|")[-2].split(",")}
        assert needs <= {"CPU", "GPU", "JAX", "PyTorch", "Checkout"} and len(needs & {"CPU", "GPU"}) == 1, row


def test_jax_notebook_lists_every_differentiable_method():
    from grid_codegen.abi_specs import ABI_SPECS

    source = dict(_example_text())["notebooks/04_jax_backend.ipynb"]
    table = source.split("| Method | Differentiable inputs |", 1)[1].split("\n\n", 1)[0]
    rows = [row.split("|")[1:3] for row in table.splitlines()[2:]]
    listed = {method for methods, _ in rows for method in re.findall(r"`(\w+)`", methods)}
    assert listed == {name for name, spec in ABI_SPECS.items() if spec.vjp is not None}


def test_cuda_readme_names_exist_in_the_generated_header(tmp_path):
    """The ``grid::`` names of the CUDA walkthrough, and the template arguments it lists in order."""
    page = (ROOT / "examples/cuda/README.md").read_text()
    _, header = _iiwa14_header(tmp_path, algorithm_list=["inverse_dynamics", "idsva_so_body_frame"])
    names = set(re.findall(r"grid::(\w+)", page))
    assert len(names) >= 12
    assert not {name for name in names if not re.search(rf"\b{name}\b", header)}
    template = re.search(r"template <typename T, ([^>]*)>\s+__host__\s+void inverse_dynamics\(", header).group(1)
    order = [part.split("=")[0].split()[-1] for part in template.split(",")]
    assert order == ["USE_QDD_FLAG", "USE_COMPRESSED_MEM", "KIND", "MUJOCO_OUTPUT", "RESOURCE_TIER"]
    paragraph = page.split("Template arguments after `T`", 1)[1].replace("the data kind", "`KIND`")
    assert re.findall(r"`([A-Z_]+)`", paragraph)[:5] == order
