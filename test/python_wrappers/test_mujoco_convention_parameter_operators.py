"""The inertial-parameter operators in MuJoCo coordinates, proven in double precision.

``forward_dynamics_parameter_gradient``, ``forward_dynamics_wrt_params`` and
``inverse_dynamics_wrt_params`` of the JAX and PyTorch handles used to read a
MuJoCo state as a Pinocchio one. Under ``output_convention="mujoco"`` on a
floating base they now work in MuJoCo coordinates. Each is checked per entry,
on go2 in float64, against two independent references:

(a) the standard-convention result of the same physical state, transformed by
    the documented rule (``grid_rbd.conventions``);
(b) central finite differences taken in MuJoCo coordinates: in the inertial
    parameters through ``set_inertia_params``, and in the state.

The two differentiable operators are also differentiated with ``jax.grad`` and
``torch`` backward, in the parameters and in the state. The state cotangents
must equal those of ``forward_dynamics`` / ``inverse_dynamics`` under the
convention, which use the same kernels; the four quaternion entries of ``qpos``
are compared that way only, the others also with finite differences.

Controls: the finite differences reproduce the standard kernels in the standard
convention, and every converted answer differs from the standard call fed the
raw MuJoCo arrays, so a conversion that did nothing cannot pass.

Run with:
    pytest test/python_wrappers/test_mujoco_convention_parameter_operators.py -m python_wrappers -v
"""
from __future__ import annotations

import contextlib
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

OPTIONS = dict(
    floating_base=True, max_batch_size=8, enable_tool=True,
    contact_frames=["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"],
    algorithm_list=["end_effector_pose", "forward_dynamics", "inverse_dynamics", "inverse_dynamics_regressor",
                    "forward_dynamics_parameter_gradient", "inverse_dynamics_gradient", "forward_dynamics_gradient"],
)
NAMES = {"float64": "go2_mujoco_convention_coverage_f64_pytest", "float32": "go2_mujoco_convention_coverage_pytest"}
BATCH = 2
# Per entry, absolute, in units of the largest entry of the reference.
RULE = {"float64": 1e-9, "float32": 1e-5}      # measured: 1e-16 and 1.4e-7
FINITE_DIFFERENCE = 1e-5
SAME_KERNELS = 1e-12
NOT_A_NO_OP = 1e-5
STEP = 1e-6


def _scope(backend, dtype):
    """float64 on JAX needs x64 mode for the duration of the test."""
    if backend == "jax" and dtype == "float64":
        import jax
        return jax.enable_x64()
    return contextlib.nullcontext()


def _numpy_pair(dtype):
    options = dict(OPTIONS, dtype=dtype) if dtype == "float64" else OPTIONS
    standard = grid_rbd.register_robot(NAMES[dtype], str(robot_urdf("go2")), **options)
    mujoco = grid_rbd.get_robot(NAMES[dtype])
    mujoco.output_convention = "mujoco"
    return dtype, standard, mujoco


@pytest.fixture(scope="module", params=["float64", "float32"])
def numpy_pair(request):
    pair = _numpy_pair(request.param)
    yield pair
    pair[2].close()


@pytest.fixture(scope="module", params=["jax", "torch"])
def case(request, numpy_pair):
    """One backend at one precision: handles, the state in both conventions, array helpers."""
    return _case(request.param, numpy_pair)


@pytest.fixture(scope="module", params=["jax", "torch"])
def double_case(request):
    """The same in float64 only, for the control that needs finite differences."""
    pair = _numpy_pair("float64")
    yield _case(request.param, pair)
    pair[2].close()


def _case(backend, numpy_pair):
    pytest.importorskip(backend)
    dtype, numpy_standard, numpy_mujoco = numpy_pair
    real = np.dtype(dtype).type
    with _scope(backend, dtype):
        standard = grid_rbd.get_robot(NAMES[dtype], backend=backend)
        mujoco = grid_rbd.get_robot(NAMES[dtype], backend=backend)
    mujoco.output_convention = "mujoco"
    descriptor = numpy_standard.model_descriptor
    rng = np.random.default_rng(20261223)
    q = 0.4 * rng.standard_normal((BATCH, numpy_standard.nq))
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q = q.astype(real).astype(np.float64)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    v = rng.standard_normal((BATCH, numpy_standard.nv))
    f = 3.0 * rng.standard_normal((BATCH, numpy_standard.nv))
    rows = lambda fn, *arguments: np.stack([fn(*row, descriptor=descriptor) for row in zip(*arguments)])   # noqa: E731
    state = dict(q=q, v=v, f=f, qpos=rows(conventions.q_to_mujoco, q), qvel=rows(conventions.v_to_mujoco, q, v),
                 qfrc=rows(conventions.v_to_mujoco, q, f),
                 params=np.tile(np.asarray(numpy_standard.inertia_params, np.float64).reshape(1, -1), (BATCH, 1)),
                 weights=rng.standard_normal((BATCH, numpy_standard.nv)))
    return dict(backend=backend, dtype=dtype, real=real, standard=standard, mujoco=mujoco, numpy_standard=numpy_standard,
                descriptor=descriptor, rows=rows, **state)


def _device(case, *arrays):
    arrays = [np.asarray(a, dtype=case["real"]) for a in arrays]
    if case["backend"] == "torch":
        import torch
        return [torch.as_tensor(a, device="cuda") for a in arrays]
    import jax.numpy as jnp
    return [jnp.asarray(a) for a in arrays]


def _host(value):
    return (value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)).astype(np.float64)


def _assert_entries(got, want, tolerance, what):
    got, want = _host(got), _host(want)
    assert got.shape == want.shape, (what, got.shape, want.shape)
    scale = float(np.abs(want).max())
    worst = float(np.abs(got - want).max())
    print(f"MEASURED {what}: worst entry {worst / scale:.3g} of the largest reference entry (limit {tolerance:g})")
    assert worst <= tolerance * scale, f"{what}: worst entry off by {worst / scale:.3g} of the largest reference entry"
    return worst / scale


def _differs(got, raw, what):
    got, raw = _host(got), _host(raw)
    assert float(np.abs(got - raw).max()) > NOT_A_NO_OP * float(np.abs(got).max()), f"{what}: equals the unconverted call"


def _linear_rows(case, matrix, convert):
    """Apply the linear part of a documented vector map to every column of ``matrix``."""
    matrix = _host(matrix)
    out = np.empty_like(matrix)
    for i in range(matrix.shape[0]):
        origin = convert(i, np.zeros(matrix.shape[1]))
        for column in range(matrix.shape[2]):
            out[i, :, column] = convert(i, matrix[i, :, column]) - origin
    return out


def _acceleration_map(case):
    return lambda i, a: conventions.a_to_mujoco(case["q"][i], case["v"][i], a, descriptor=case["descriptor"])


def _force_map(case):
    return lambda i, tau: conventions.v_to_mujoco(case["q"][i], tau, descriptor=case["descriptor"])


def _parameter_differences(case, evaluate):
    """d evaluate / d(inertial parameters) by central differences through the runtime table."""
    handle = case["numpy_standard"]
    base = np.asarray(handle.inertia_params, dtype=np.float64).copy()
    columns = []
    try:
        for index in range(base.size):
            step = STEP * max(1.0, abs(base.flat[index]))
            values = []
            for sign in (1.0, -1.0):
                table = base.copy()
                table.flat[index] += sign * step
                handle.set_inertia_params(table)
                values.append(_host(evaluate()))
            columns.append((values[0] - values[1]) / (2.0 * step))
    finally:
        handle.set_inertia_params(base)
    return np.stack(columns, axis=-1)


def _state_differences(evaluate, arrays, which, entries):
    """d sum(weights * value) / d arrays[which][:, entry] by central differences (one sample per row)."""
    out = np.zeros((arrays[which].shape[0], len(entries)))
    for k, entry in enumerate(entries):
        values = []
        for sign in (1.0, -1.0):
            moved = [a.copy() for a in arrays]
            moved[which][:, entry] += sign * STEP
            values.append(evaluate(*moved))
        out[:, k] = (values[0] - values[1]) / (2.0 * STEP)
    return out


def _gradients(case, function, arrays):
    """Gradients of ``sum(weights * function(*arrays))`` in every array, by the framework."""
    (weights,) = _device(case, case["weights"])
    if case["backend"] == "torch":
        tensors = [t.requires_grad_(True) for t in _device(case, *arrays)]
        (weights * function(*tensors)).sum().backward()
        return [_host(t.grad) for t in tensors]
    import jax
    grads = jax.grad(lambda *xs: (weights * function(*xs)).sum(), argnums=tuple(range(len(arrays))))(*_device(case, *arrays))
    return [_host(g) for g in grads]


def _weighted(case, function):
    """Host scalar per sample: sum(weights * function(...)) over the output entries."""
    return lambda *arrays: (case["weights"] * _host(function(*_device(case, *arrays)))).sum(axis=1)


# ── controls ──────────────────────────────────────────────────────────────────

def test_control_finite_differences_reproduce_the_standard_kernels(double_case):
    case = double_case
    with _scope(case["backend"], case["dtype"]):
        h = case["standard"]
        state = (case["q"], case["v"], case["f"])
        kernel = h.forward_dynamics_parameter_gradient(*_device(case, *state))
        _assert_entries(_parameter_differences(case, lambda: h.forward_dynamics(*_device(case, *state))), kernel,
                        FINITE_DIFFERENCE, "standard d qdd / d parameters")
        zero = np.zeros_like(case["v"])
        regressor = h.inverse_dynamics_regressor(*_device(case, case["q"], case["v"], zero))
        _assert_entries(_parameter_differences(case, lambda: h.inverse_dynamics(*_device(case, case["q"], case["v"]))),
                        regressor, FINITE_DIFFERENCE, "standard d tau / d parameters")


# ── the three operators ───────────────────────────────────────────────────────

def test_forward_dynamics_parameter_gradient(case):
    with _scope(case["backend"], case["dtype"]):
        standard, mujoco = case["standard"], case["mujoco"]
        pin, mj = (case["q"], case["v"], case["f"]), (case["qpos"], case["qvel"], case["qfrc"])
        got = mujoco.forward_dynamics_parameter_gradient(*_device(case, *mj))
        # (a) the documented rule: the rows of the standard result become rows of qacc.
        rule = _linear_rows(case, standard.forward_dynamics_parameter_gradient(*_device(case, *pin)), _acceleration_map(case))
        _assert_entries(got, rule, RULE[case["dtype"]], "rule")
        _differs(got, standard.forward_dynamics_parameter_gradient(*_device(case, *mj)), "parameter gradient")
        # The per-call override gives the same on a standard handle.
        _assert_entries(standard.forward_dynamics_parameter_gradient(*_device(case, *mj), _convention="mujoco"), got,
                        SAME_KERNELS, "override")
        if case["dtype"] == "float64":
            # (b) finite differences of forward dynamics in MuJoCo coordinates.
            _assert_entries(got, _parameter_differences(case, lambda: mujoco.forward_dynamics(*_device(case, *mj))),
                            FINITE_DIFFERENCE, "finite differences")


def test_forward_dynamics_wrt_params(case):
    with _scope(case["backend"], case["dtype"]):
        standard, mujoco = case["standard"], case["mujoco"]
        pin, mj = (case["q"], case["v"], case["f"]), [case["qpos"], case["qvel"], case["qfrc"]]
        (params,) = _device(case, case["params"])
        operator = lambda qpos, qvel, qfrc, table=params: mujoco.forward_dynamics_wrt_params(qpos, qvel, qfrc, table)   # noqa: E731
        got = operator(*_device(case, *mj))
        # (a) value: the standard acceleration in MuJoCo coordinates.
        qdd = _host(standard.forward_dynamics(*_device(case, *pin)))
        rule = case["rows"](conventions.a_to_mujoco, case["q"], case["v"], qdd)
        _assert_entries(got, rule, RULE[case["dtype"]], "value by the rule")
        _differs(got, standard.forward_dynamics_wrt_params(*_device(case, *mj), params), "value")
        # Gradient in the parameters: weights times d qacc / d parameters.
        *state_grads, parameter_grad = _gradients(
            case, lambda qpos, qvel, qfrc, table: mujoco.forward_dynamics_wrt_params(qpos, qvel, qfrc, table),
            [*mj, case["params"]])
        matrix = _linear_rows(case, standard.forward_dynamics_parameter_gradient(*_device(case, *pin)), _acceleration_map(case))
        _assert_entries(parameter_grad, np.einsum("bi,bij->bj", case["weights"], matrix), RULE[case["dtype"]],
                        "parameter gradient by the rule")
        # State cotangents: the same kernels as forward_dynamics under the convention.
        plain = _gradients(case, lambda qpos, qvel, qfrc: mujoco.forward_dynamics(qpos, qvel, qfrc), mj)
        for name, mine, theirs in zip(("qpos", "qvel", "qfrc"), state_grads, plain):
            _assert_entries(mine, theirs, SAME_KERNELS, f"cotangent in {name} against forward_dynamics")
        if case["dtype"] == "float64":
            # (b) finite differences in MuJoCo coordinates.
            differences = _parameter_differences(case, lambda: mujoco.forward_dynamics(*_device(case, *mj)))
            _assert_entries(parameter_grad, np.einsum("bi,bij->bj", case["weights"], differences), FINITE_DIFFERENCE,
                            "parameter gradient by finite differences")
            scalar = _weighted(case, operator)
            nq, nv = case["qpos"].shape[1], case["qvel"].shape[1]
            not_quaternion = [i for i in range(nq) if not 3 <= i < 7]
            for which, name, entries in ((0, "qpos", not_quaternion), (1, "qvel", range(nv)), (2, "qfrc", range(nv))):
                entries = list(entries)
                _assert_entries(state_grads[which][:, entries], _state_differences(scalar, mj, which, entries),
                                FINITE_DIFFERENCE, f"cotangent in {name} by finite differences")


def test_inverse_dynamics_wrt_params(case):
    with _scope(case["backend"], case["dtype"]):
        standard, mujoco = case["standard"], case["mujoco"]
        mj = [case["qpos"], case["qvel"]]
        (params,) = _device(case, case["params"])
        operator = lambda qpos, qvel, table=params: mujoco.inverse_dynamics_wrt_params(qpos, qvel, table)   # noqa: E731
        got = operator(*_device(case, *mj))
        # (a) value: the bias at zero MuJoCo acceleration, from the standard call at the matching acceleration.
        zero = np.zeros_like(case["v"])
        qdd = case["rows"](conventions.a_from_mujoco, case["q"], case["v"], zero)
        tau = _host(standard.inverse_dynamics(*_device(case, case["q"], case["v"], qdd)))
        _assert_entries(got, case["rows"](conventions.v_to_mujoco, case["q"], tau), RULE[case["dtype"]], "value by the rule")
        _differs(got, standard.inverse_dynamics_wrt_params(*_device(case, *mj), params), "value")
        # Gradient in the parameters: weights times the regressor rows in MuJoCo coordinates.
        *state_grads, parameter_grad = _gradients(
            case, lambda qpos, qvel, table: mujoco.inverse_dynamics_wrt_params(qpos, qvel, table), [*mj, case["params"]])
        regressor = _linear_rows(case, standard.inverse_dynamics_regressor(*_device(case, case["q"], case["v"], qdd)),
                                 _force_map(case))
        _assert_entries(parameter_grad, np.einsum("bi,bij->bj", case["weights"], regressor), RULE[case["dtype"]],
                        "parameter gradient by the rule")
        plain = _gradients(case, lambda qpos, qvel: mujoco.inverse_dynamics(qpos, qvel), mj)
        for name, mine, theirs in zip(("qpos", "qvel"), state_grads, plain):
            _assert_entries(mine, theirs, SAME_KERNELS, f"cotangent in {name} against inverse_dynamics")
        if case["dtype"] == "float64":
            differences = _parameter_differences(case, lambda: mujoco.inverse_dynamics(*_device(case, *mj)))
            _assert_entries(parameter_grad, np.einsum("bi,bij->bj", case["weights"], differences), FINITE_DIFFERENCE,
                            "parameter gradient by finite differences")
            scalar = _weighted(case, operator)
            nq, nv = case["qpos"].shape[1], case["qvel"].shape[1]
            not_quaternion = [i for i in range(nq) if not 3 <= i < 7]
            for which, name, entries in ((0, "qpos", not_quaternion), (1, "qvel", range(nv))):
                entries = list(entries)
                _assert_entries(state_grads[which][:, entries], _state_differences(scalar, mj, which, entries),
                                FINITE_DIFFERENCE, f"cotangent in {name} by finite differences")


def test_a_load_is_refused_under_the_convention(case):
    with _scope(case["backend"], case["dtype"]):
        mujoco = case["mujoco"]
        q, v, f, params = _device(case, case["qpos"], case["qvel"], case["qfrc"], case["params"])
        (load,) = _device(case, np.ones((BATCH, 6 * case["numpy_standard"].nb)))
        for call in (lambda **k: mujoco.forward_dynamics_parameter_gradient(q, v, f, **k),
                     lambda **k: mujoco.forward_dynamics_wrt_params(q, v, f, params, **k),
                     lambda **k: mujoco.inverse_dynamics_wrt_params(q, v, params, **k)):
            with pytest.raises(NotImplementedError):
                call(f_ext=load)
            with pytest.raises(NotImplementedError):
                call(f_ext=load, wrench_convention="grid_link_origin")


# ── fixed base: the convention is a no-op ─────────────────────────────────────

@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_fixed_base_the_convention_changes_nothing(backend):
    """On iiwa14 the three operators give the same bits in both conventions.
    (The build of test_iiwa14_torch_smoke: the same options, so no second compile.)"""
    pytest.importorskip(backend)
    name = "iiwa14_parameter_operators_fixed_base"
    numpy_handle = grid_rbd.register_robot(name, str(robot_urdf("iiwa14")), floating_base=False, max_batch_size=64)
    standard = grid_rbd.get_robot(name, backend=backend)
    mujoco = grid_rbd.get_robot(name, backend=backend)
    mujoco.output_convention = "mujoco"
    fixed = dict(backend=backend, real=np.float32)
    rng = np.random.default_rng(5)
    q, v, f = (rng.uniform(-1.0, 1.0, (BATCH, numpy_handle.nv)) for _ in range(3))
    params = rng.standard_normal((BATCH, 10 * numpy_handle.nb))
    weights = rng.standard_normal((BATCH, numpy_handle.nv))
    fixed["weights"] = weights
    q_, v_, f_, params_ = _device(fixed, q, v, f, params)
    for call in (lambda h, **k: h.forward_dynamics_parameter_gradient(q_, v_, f_, **k),
                 lambda h, **k: h.forward_dynamics_wrt_params(q_, v_, f_, params_, **k),
                 lambda h, **k: h.inverse_dynamics_wrt_params(q_, v_, params_, **k)):
        reference = _host(call(standard))
        assert np.isfinite(reference).all() and np.abs(reference).max() > 0
        assert np.array_equal(_host(call(mujoco)), reference)
        assert np.array_equal(_host(call(standard, _convention="mujoco")), reference)
    for operator in ("forward_dynamics_wrt_params", "inverse_dynamics_wrt_params"):
        arrays = [q, v, f, params] if operator.startswith("forward") else [q, v, params]
        mine = _gradients(fixed, lambda *xs: getattr(mujoco, operator)(*xs), arrays)
        theirs = _gradients(fixed, lambda *xs: getattr(standard, operator)(*xs), arrays)
        assert all(np.array_equal(a, b) for a, b in zip(mine, theirs))
    numpy_handle.close()
