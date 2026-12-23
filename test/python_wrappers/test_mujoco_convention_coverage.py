"""Every method reads a MuJoCo state as a MuJoCo state.

With ``output_convention="mujoco"`` active on a floating base, the same call
must answer for the same physical state as in the standard convention. Six
methods did not: they took ``qpos`` (and ``qvel``, ``qfrc``) as Pinocchio
arrays and raised nothing.

    NumPy            fk_batched, tool_fext, contact_fext
    JAX, PyTorch     tool_fext and contact_fext (through the NumPy handle),
                     forward_dynamics_parameter_gradient,
                     forward_dynamics_wrt_params, inverse_dynamics_wrt_params

All six convert now. This module is the float32 check on compiled go2 kernels,
with controls that show the state, its MuJoCo form and the reference answers
are right. The double-precision proof of the three parameter operators is
test_mujoco_convention_parameter_operators.py; the bit-exact proof of the three
that take only ``q`` is test/test_mujoco_convention_q_only_methods.py.

Run with:
    pytest test/python_wrappers/test_mujoco_convention_coverage.py -m python_wrappers -v
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

grid_rbd = pytest.importorskip("grid_rbd", reason="grid-rbd not installed")
from grid_assets import robot_urdf  # noqa: E402
from grid_rbd import conventions  # noqa: E402

if shutil.which("nvcc") is None:
    pytest.skip("nvcc not on PATH; grid-rbd register_robot requires it", allow_module_level=True)

pytestmark = pytest.mark.python_wrappers

NAME = "go2_mujoco_convention_coverage_pytest"
FEET = ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"]
OPTIONS = dict(
    floating_base=True, max_batch_size=8, enable_tool=True, contact_frames=FEET,
    algorithm_list=["end_effector_pose", "forward_dynamics", "inverse_dynamics", "inverse_dynamics_regressor",
                    "forward_dynamics_parameter_gradient", "inverse_dynamics_gradient", "forward_dynamics_gradient"],
)
TOOL = dict(joint="FR_calf_joint", offset=[0.0, 0.0, -0.2])
BATCH = 2
# float32: two evaluations of one quantity through different kernels.
RTOL = 2e-4


@pytest.fixture(scope="module")
def numpy_pair():
    """The standard handle and one with the MuJoCo convention active, on one library."""
    standard = grid_rbd.register_robot(NAME, str(robot_urdf("go2")), **OPTIONS)
    mujoco = grid_rbd.get_robot(NAME)
    mujoco.output_convention = "mujoco"
    yield standard, mujoco
    mujoco.close()


def _framework_pair(backend, numpy_pair):
    pytest.importorskip(backend)
    standard = grid_rbd.get_robot(NAME, backend=backend)
    mujoco = grid_rbd.get_robot(NAME, backend=backend)
    mujoco.output_convention = "mujoco"      # the setter of the framework handle
    return standard, mujoco


@pytest.fixture(scope="module")
def jax_pair(numpy_pair):
    return _framework_pair("jax", numpy_pair)


@pytest.fixture(scope="module")
def torch_pair(numpy_pair):
    return _framework_pair("torch", numpy_pair)


@pytest.fixture
def pair(request, numpy_pair):
    """(backend, standard handle, handle with the convention active)."""
    backend = request.param
    return (backend, *(numpy_pair if backend == "numpy" else request.getfixturevalue(backend + "_pair")))


@pytest.fixture(scope="module")
def state(numpy_pair):
    """One physical state and force in both conventions, base turned and moving."""
    handle = numpy_pair[0]
    descriptor = handle.model_descriptor
    rng = np.random.default_rng(20261223)
    q = 0.4 * rng.standard_normal((BATCH, handle.nq))
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    v = rng.standard_normal((BATCH, handle.nv))
    f = 3.0 * rng.standard_normal((BATCH, handle.nv))
    f32 = lambda rows: np.stack(rows).astype(np.float32)   # noqa: E731
    return dict(
        descriptor=descriptor, q=q.astype(np.float32), v=v.astype(np.float32), f=f.astype(np.float32),
        qpos=f32([conventions.q_to_mujoco(a, descriptor=descriptor) for a in q]),
        qvel=f32([conventions.v_to_mujoco(a, b, descriptor=descriptor) for a, b in zip(q, v)]),
        # A generalized force maps like a velocity: the base map is a rotation.
        qfrc=f32([conventions.v_to_mujoco(a, b, descriptor=descriptor) for a, b in zip(q, f)]),
        params=np.tile(np.asarray(handle.inertia_params, dtype=np.float32).reshape(1, -1), (BATCH, 1)),
        wrench=rng.uniform(-5.0, 5.0, (BATCH, 6)).astype(np.float32),
        f_c=rng.uniform(-5.0, 5.0, (BATCH, 6 * len(FEET))).astype(np.float32),
        weights=rng.standard_normal((BATCH, handle.nv)).astype(np.float32),
    )


def _device(backend, *arrays):
    if backend == "torch":
        import torch
        return [torch.as_tensor(a, device="cuda") for a in arrays]
    if backend == "jax":
        import jax.numpy as jnp
        return [jnp.asarray(a) for a in arrays]
    return list(arrays)


def _host(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _relative_error(value, answer):
    value, answer = _host(value), _host(answer)
    assert value.shape == answer.shape, (value.shape, answer.shape)
    return float(np.abs(value - answer).max() / np.abs(answer).max())


def _converted_or_refused(call, answer):
    """The answer for the physical state, from MuJoCo arrays. (The name is from
    before the decision to convert: a refusal is not accepted.)"""
    error = _relative_error(call(), answer)
    assert error < RTOL, (
        f"relative error {error:.3g} against the answer for the physical state: the MuJoCo arrays "
        "were read as Pinocchio arrays")


def _acceleration_rows_to_mujoco(state, matrix):
    """``d(qacc)/d(parameter)`` from ``d(qdd)/d(parameter)``: the acceleration map
    is affine in the acceleration, so each column goes through its linear part."""
    matrix = _host(matrix).astype(np.float64)
    out = np.empty_like(matrix)
    for i, (q, v) in enumerate(zip(state["q"].astype(np.float64), state["v"].astype(np.float64))):
        origin = conventions.a_to_mujoco(q, v, np.zeros(matrix.shape[1]), descriptor=state["descriptor"])
        for column in range(matrix.shape[2]):
            out[i, :, column] = conventions.a_to_mujoco(q, v, matrix[i, :, column], descriptor=state["descriptor"]) - origin
    return out


def _parameter_gradient(backend, method, weights, *arguments):
    """Gradient in the inertial parameters of ``sum(weights * method(..., params))``."""
    *leading, params = arguments
    if backend == "torch":
        params = params.clone().requires_grad_(True)
        (weights * method(*leading, params)).sum().backward()
        return params.grad
    import jax
    return jax.grad(lambda p: (weights * method(*leading, p)).sum())(params)


# ── controls: these convert today ─────────────────────────────────────────────

def test_control_end_effector_pose_reads_the_mujoco_configuration(numpy_pair, state):
    standard, mujoco = numpy_pair
    assert _relative_error(mujoco.end_effector_pose(state["qpos"]), standard.end_effector_pose(state["q"])) < RTOL
    # The two forms of the state differ: reading one as the other is another pose.
    assert _relative_error(standard.end_effector_pose(state["qpos"]), standard.end_effector_pose(state["q"])) > 1e-2


@pytest.mark.parametrize("pair", ["numpy", "jax", "torch"], indirect=True)
def test_control_forward_dynamics_converts(pair, state):
    backend, standard, mujoco = pair
    qdd = _host(standard.forward_dynamics(*_device(backend, state["q"], state["v"], state["f"])))
    answer = np.stack([conventions.a_to_mujoco(q, v, a, descriptor=state["descriptor"])
                       for q, v, a in zip(state["q"], state["v"], qdd)])
    assert _relative_error(mujoco.forward_dynamics(*_device(backend, state["qpos"], state["qvel"], state["qfrc"])), answer) < RTOL


@pytest.mark.parametrize("pair", ["numpy", "jax", "torch"], indirect=True)
def test_control_inverse_dynamics_without_acceleration_is_at_zero_mujoco_acceleration(pair, state):
    backend, standard, mujoco = pair
    zero = np.zeros(standard.nv)
    qdd = np.stack([conventions.a_from_mujoco(q, v, zero, descriptor=state["descriptor"])
                    for q, v in zip(state["q"], state["v"])]).astype(np.float32)
    tau = _host(standard.inverse_dynamics(*_device(backend, state["q"], state["v"], qdd)))
    answer = np.stack([conventions.v_to_mujoco(q, t, descriptor=state["descriptor"]) for q, t in zip(state["q"], tau)])
    assert _relative_error(mujoco.inverse_dynamics(*_device(backend, state["qpos"], state["qvel"])), answer) < RTOL


# ── the six ───────────────────────────────────────────────────────────────────

def test_fk_batched(numpy_pair, state):
    standard, mujoco = numpy_pair
    _converted_or_refused(lambda: mujoco.fk_batched(state["qpos"]), standard.fk_batched(state["q"]))


def _as_default_rows(numpy_pair, state, rows):
    """Link-frame rows of the standard call as the MuJoCo-convention handle returns
    them: ``xfrc_applied`` rows of the same load at the same configuration."""
    return np.asarray(numpy_pair[0].link_wrench_to_xfrc(state["q"], rows)).reshape(BATCH, -1)


@pytest.mark.parametrize("pair", ["numpy", "jax", "torch"], indirect=True)
def test_tool_fext(pair, state, numpy_pair):
    backend, standard, mujoco = pair
    _converted_or_refused(lambda: mujoco.tool_fext(state["qpos"], state["wrench"], **TOOL),
                          _as_default_rows(numpy_pair, state, numpy_pair[0].tool_fext(state["q"], state["wrench"], **TOOL)))


@pytest.mark.parametrize("pair", ["numpy", "jax", "torch"], indirect=True)
def test_contact_fext(pair, state, numpy_pair):
    backend, standard, mujoco = pair
    _converted_or_refused(lambda: mujoco.contact_fext(state["qpos"], state["f_c"]),
                          _as_default_rows(numpy_pair, state, numpy_pair[0].contact_fext(state["q"], state["f_c"])))


@pytest.mark.parametrize("pair", ["jax", "torch"], indirect=True)
def test_forward_dynamics_parameter_gradient(pair, state):
    backend, standard, mujoco = pair
    answer = _acceleration_rows_to_mujoco(
        state, standard.forward_dynamics_parameter_gradient(*_device(backend, state["q"], state["v"], state["f"])))
    _converted_or_refused(
        lambda: mujoco.forward_dynamics_parameter_gradient(*_device(backend, state["qpos"], state["qvel"], state["qfrc"])),
        answer)


@pytest.mark.parametrize("pair", ["jax", "torch"], indirect=True)
def test_forward_dynamics_wrt_params(pair, state):
    backend, standard, mujoco = pair
    arrays = _device(backend, state["qpos"], state["qvel"], state["qfrc"], state["params"])
    _converted_or_refused(lambda: mujoco.forward_dynamics_wrt_params(*arrays), mujoco.forward_dynamics(*arrays[:3]))
    # The gradient in the parameters: the weights times d(qacc)/d(parameter).
    rows = _acceleration_rows_to_mujoco(
        state, standard.forward_dynamics_parameter_gradient(*_device(backend, state["q"], state["v"], state["f"])))
    answer = np.einsum("bi,bij->bj", state["weights"].astype(np.float64), rows)
    (weights,) = _device(backend, state["weights"])
    _converted_or_refused(lambda: _parameter_gradient(backend, mujoco.forward_dynamics_wrt_params, weights, *arrays), answer)


@pytest.mark.parametrize("pair", ["jax", "torch"], indirect=True)
def test_inverse_dynamics_wrt_params(pair, state):
    backend, standard, mujoco = pair
    arrays = _device(backend, state["qpos"], state["qvel"], state["params"])
    _converted_or_refused(lambda: mujoco.inverse_dynamics_wrt_params(*arrays), mujoco.inverse_dynamics(*arrays[:2]))


# ── the same six through ``handle.mujoco`` ────────────────────────────────────

VIEW_CASES = [("numpy", "fk_batched")] + [
    (backend, method) for backend in ("numpy", "jax", "torch") for method in ("tool_fext", "contact_fext")] + [
    (backend, method) for backend in ("jax", "torch") for method in (
        "forward_dynamics_parameter_gradient", "forward_dynamics_wrt_params", "inverse_dynamics_wrt_params")]


@pytest.mark.parametrize("pair,method", VIEW_CASES, indirect=["pair"])
def test_the_view_gives_what_the_handle_with_the_convention_gives(pair, method, state):
    """``standard.mujoco.<method>`` and ``<method>`` on a handle with ``output_convention="mujoco"``: bit for bit."""
    backend, standard, mujoco = pair
    arguments = {"fk_batched": ("qpos",), "tool_fext": ("qpos", "wrench"), "contact_fext": ("qpos", "f_c"),
                 "forward_dynamics_parameter_gradient": ("qpos", "qvel", "qfrc"),
                 "forward_dynamics_wrt_params": ("qpos", "qvel", "qfrc", "params"),
                 "inverse_dynamics_wrt_params": ("qpos", "qvel", "params")}[method]
    host_only = method in ("fk_batched", "tool_fext", "contact_fext")
    arrays = [state[name] for name in arguments] if host_only else _device(backend, *(state[name] for name in arguments))
    options = TOOL if method == "tool_fext" else {}
    view, handle = getattr(standard.mujoco, method), getattr(mujoco, method)
    result, answer = _host(view(*arrays, **options)), _host(handle(*arrays, **options))
    assert np.abs(answer).max() > 0 and np.array_equal(result, answer)
    # Under the convention already, the view changes nothing; and it leaves the standard handle standard.
    assert np.array_equal(_host(getattr(mujoco.mujoco, method)(*arrays, **options)), answer)
    assert standard.output_convention == "pinocchio"
    if method.endswith("_wrt_params"):
        (weights,) = _device(backend, state["weights"])
        assert np.array_equal(_host(_parameter_gradient(backend, view, weights, *arrays)),
                              _host(_parameter_gradient(backend, handle, weights, *arrays)))
