"""Each sample of a plant cost comes from that sample's operands alone (NumPy handle).

The plant kernels hand one sample of each operand array to a device function.
A function that indexes that view as if it were the packed state returns the
entries of a later sample, and on the last samples what an earlier call left
on the device (the velocity barrier did, up to 0.7.7: see
test_plant_barrier_values.py). No reference implementation is needed to see
that, only two properties and one closed form:

* reordering the samples reorders every output;
* the same call returns the same numbers after a different call;
* the quadratic costs equal 1/2 sum W (v - v_des)^2 on every sample.

Run with:
    pytest test/python_wrappers/test_plant_value_samples.py -v
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))
from grid_assets import robot_urdf

_grid_rbd = pytest.importorskip("grid_rbd", reason="grid-rbd not installed (pip install -e . (repo root))")
if shutil.which("nvcc") is None:
    pytest.skip("nvcc not on PATH; grid-rbd register_robot requires it", allow_module_level=True)

pytestmark = pytest.mark.python_wrappers

_MAX_BATCH = 8
_MODELS = [
    pytest.param(("iiwa14", False, "float32"), id="iiwa14-float32"),
    pytest.param(("go2", True, "float32"), id="go2-float32"),
    pytest.param(("iiwa14", False, "float64"), id="iiwa14-float64", marks=pytest.mark.fp64_alpha),
    pytest.param(("go2", True, "float64"), id="go2-float64", marks=pytest.mark.fp64_alpha),
]
_COSTS = ("quadratic_state_cost", "quadratic_input_cost", "ee_pos_cost", "com_cost", "momentum_cost")
# relative to max(1, |value|)
_CLOSED_FORM_TOL = {"float32": 2e-5, "float64": 1e-12}
_SAME_SAMPLE_TOL = {"float32": 1e-5, "float64": 1e-11}


@pytest.fixture(scope="module", params=_MODELS)
def case(request):
    robot, floating, dtype = request.param
    handle = _grid_rbd.register_robot(
        name=f"plant_values_{robot}_{dtype}", urdf_path=str(robot_urdf(robot)),
        floating_base=floating, enable_mujoco_kernels=False,
        algorithm_list=["end_effector_pose", "end_effector_pose_gradient", "com", "ccrba", "dccrba"],
        max_batch_size=_MAX_BATCH, dtype=dtype)
    return request.param, handle


def _wave(batch, width, phase, scale=0.6):
    k = np.arange(batch, dtype=np.float64)[:, None]
    i = np.arange(width, dtype=np.float64)[None, :]
    return scale * np.sin(0.9 * k + 0.37 * i + phase)


def _operands(handle, floating, cost, batch, dtype, phase=0.0):
    """Operands that differ on every sample and every entry; a unit base quaternion on a floating base."""
    nq, nv = handle.nq, handle.nv
    q = _wave(batch, nq, 0.1 + phase)
    if floating:
        q[:, 3:7] += np.array([0.0, 0.0, 0.0, 1.0])
        q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    qd = _wave(batch, nv, 0.7 + phase)
    weight = lambda width, p: 0.5 + _wave(batch, width, p + phase, 0.4) ** 2
    ops = {
        "quadratic_state_cost": (np.hstack((q, qd)), _wave(batch, nq + nv, 1.3 + phase), weight(nq + nv, 1.9)),
        "quadratic_input_cost": (_wave(batch, nv, 2.3 + phase), _wave(batch, nv, 2.9 + phase), weight(nv, 3.1)),
        "ee_pos_cost": (q, _wave(batch, 3, 3.7 + phase), weight(3, 4.1)),
        "com_cost": (q, _wave(batch, 3, 4.3 + phase), weight(3, 4.7)),
        "momentum_cost": (q, qd, _wave(batch, 6, 5.3 + phase), weight(6, 5.9)),
    }[cost]
    return tuple(np.ascontiguousarray(a.astype(dtype)) for a in ops)


def _outputs(result):
    return [np.array(a, dtype=np.float64) for a in result]


def _assert_same(a, b, dtype, what):
    tol = _SAME_SAMPLE_TOL[dtype]
    assert a.shape == b.shape, what
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol * max(1.0, float(np.abs(b).max())), err_msg=what)


@pytest.mark.parametrize("cost", _COSTS)
def test_reordering_the_samples_reorders_the_outputs(case, cost):
    (robot, floating, dtype), handle = case
    operands = _operands(handle, floating, cost, 5, dtype)
    order = np.array([3, 0, 4, 2, 1])
    call = getattr(handle, cost)
    straight = _outputs(call(*operands))
    shuffled = _outputs(call(*(np.ascontiguousarray(a[order]) for a in operands)))
    for name, a, b in zip(("value", "gradient", "Hessian"), straight, shuffled):
        _assert_same(b, a[order], dtype, f"{robot} {dtype} {cost}: {name} mixes samples")


@pytest.mark.parametrize("cost", _COSTS)
def test_same_call_after_a_different_call(case, cost):
    (robot, floating, dtype), handle = case
    call = getattr(handle, cost)
    operands = _operands(handle, floating, cost, 3, dtype)
    first = _outputs(call(*operands))
    call(*_operands(handle, floating, cost, _MAX_BATCH, dtype, phase=1.7))
    second = _outputs(call(*operands))
    for name, a, b in zip(("value", "gradient", "Hessian"), first, second):
        _assert_same(b, a, dtype, f"{robot} {dtype} {cost}: {name} changed after another call")


@pytest.mark.parametrize("cost", ["quadratic_state_cost", "quadratic_input_cost"])
@pytest.mark.parametrize("batch", [1, 4, _MAX_BATCH], ids=["one", "four", "full"])
def test_quadratic_cost_closed_form(case, cost, batch):
    (robot, floating, dtype), handle = case
    var, des, weight = _operands(handle, floating, cost, batch, dtype)
    value, grad, hess = _outputs(getattr(handle, cost)(var, des, weight))
    residual = var.astype(np.float64) - des.astype(np.float64)
    w = weight.astype(np.float64)
    want = 0.5 * (w * residual ** 2).sum(axis=1)
    tol = _CLOSED_FORM_TOL[dtype]
    value = value.reshape(-1)
    for k in range(batch):
        assert abs(value[k] - want[k]) <= tol * max(1.0, abs(want[k])), (
            f"{robot} {dtype} {cost} batch {batch}: value of sample {k}: got {value[k]!r}, closed form {want[k]!r}")
    np.testing.assert_allclose(grad, w * residual, rtol=tol, atol=tol, err_msg=f"{robot} {dtype} {cost}: gradient")
    width = var.shape[1]
    want_hess = np.zeros((batch, width, width))
    want_hess[:, np.arange(width), np.arange(width)] = w
    np.testing.assert_allclose(hess.reshape(batch, width, width), want_hess, rtol=tol, atol=tol,
                               err_msg=f"{robot} {dtype} {cost}: Hessian")
