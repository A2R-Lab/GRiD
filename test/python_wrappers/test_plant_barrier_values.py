"""Values of the three joint log barriers on the NumPy, JAX and PyTorch handles.

The expectation is the closed form, evaluated in float64 from the operands the
handle receives. No reference implementation is involved:

    value[k]   = -mu * sum_i ( log(x[k,i] - lo[k,i]) + log(hi[k,i] - x[k,i]) )
    grad[k,i]  = -mu * ( 1/(x - lo) - 1/(hi - x) )
    hdiag[k,i] =  mu * ( 1/(x - lo)^2 + 1/(hi - x)^2 )

Every sample has its own operands and its own bounds, so a value computed from
another sample's entries, or from entries past the operand, cannot pass. Up to
0.7.7 `joint_velocity_barrier_kernel` read the velocity NUM_POS entries late:
on iiwa14 sample k returned the value of sample k+1, and the last samples
depended on what an earlier call had left in the device buffer.

Run with:
    pytest test/python_wrappers/test_plant_barrier_values.py -v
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
_MU = 0.37  # inexact in float32, so an accidental FP64 downcast is visible
_BARRIERS = ("joint_position_barrier", "joint_velocity_barrier", "joint_torque_barrier")
# robot, floating base, dtype
_MODELS = [
    pytest.param(("iiwa14", False, "float32"), id="iiwa14-float32"),
    pytest.param(("go2", True, "float32"), id="go2-float32"),
    pytest.param(("iiwa14", False, "float64"), id="iiwa14-float64", marks=pytest.mark.fp64_alpha),
    pytest.param(("go2", True, "float64"), id="go2-float64", marks=pytest.mark.fp64_alpha),
]
# relative to max(1, |expected|): float32 sums up to 2 * 19 logarithms
_TOL = {"float32": 2e-5, "float64": 1e-12}


def _register(model, backend):
    robot, floating, dtype = model
    return _grid_rbd.register_robot(
        name=f"barrier_values_{robot}_{dtype}", urdf_path=str(robot_urdf(robot)),
        floating_base=floating, algorithm_list=["integrator"], enable_mujoco_kernels=False,
        max_batch_size=_MAX_BATCH, dtype=dtype, backend=backend)


@pytest.fixture(scope="module", params=_MODELS)
def numpy_case(request):
    return request.param, _register(request.param, "numpy")


def _width(handle, barrier):
    return handle.nq if barrier == "joint_position_barrier" else handle.nv


def _operands(width, batch, dtype, shift=0.0):
    """Interior points with bounds that differ on every sample and every entry."""
    k = np.arange(batch, dtype=np.float64)[:, None]
    i = np.arange(width, dtype=np.float64)[None, :]
    var = 0.8 * np.sin(0.7 * k + 0.3 * i + 0.2 + shift)
    lower = -1.5 - 0.11 * k - 0.05 * i
    upper = 2.0 + 0.23 * k + 0.03 * i
    return tuple(np.ascontiguousarray(a.astype(dtype)) for a in (var, lower, upper))


def _closed_form(var, lower, upper, mu):
    var, lower, upper = (np.asarray(a, np.float64) for a in (var, lower, upper))
    below, above = var - lower, upper - var
    with np.errstate(divide="ignore", invalid="ignore"):
        value = -mu * (np.where(np.isfinite(lower), np.log(below), 0.0)
                       + np.where(np.isfinite(upper), np.log(above), 0.0)).sum(axis=1)
        grad = -mu * (np.where(np.isfinite(lower), 1.0 / below, 0.0)
                      - np.where(np.isfinite(upper), 1.0 / above, 0.0))
        hdiag = mu * (np.where(np.isfinite(lower), 1.0 / below ** 2, 0.0)
                      + np.where(np.isfinite(upper), 1.0 / above ** 2, 0.0))
    return value, grad, hdiag


def _assert_closed_form(got, operands, mu, dtype, where):
    value, grad, hdiag = (np.asarray(a, np.float64) for a in got)
    value = value.reshape(-1)
    want_value, want_grad, want_hdiag = _closed_form(*operands, mu)
    tol = _TOL[dtype]
    assert value.shape == want_value.shape, where
    assert grad.shape == want_grad.shape and hdiag.shape == want_hdiag.shape, where
    # one assertion per sample, so a failure names the sample
    for k in range(want_value.shape[0]):
        scale = max(1.0, abs(want_value[k]))
        assert abs(value[k] - want_value[k]) <= tol * scale, (
            f"{where}: value of sample {k} of {want_value.shape[0]}: got {value[k]!r}, "
            f"closed form {want_value[k]!r}; all samples got {value.tolist()}, "
            f"closed form {want_value.tolist()}")
    np.testing.assert_allclose(grad, want_grad, rtol=tol, atol=tol, err_msg=f"{where}: gradient")
    np.testing.assert_allclose(hdiag, want_hdiag, rtol=tol, atol=tol, err_msg=f"{where}: Hessian diagonal")


@pytest.mark.parametrize("barrier", _BARRIERS)
@pytest.mark.parametrize("batch", [1, 4, _MAX_BATCH], ids=["one", "four", "full"])
def test_value_of_every_sample(numpy_case, barrier, batch):
    (robot, _, dtype), handle = numpy_case
    operands = _operands(_width(handle, barrier), batch, dtype)
    got = getattr(handle, barrier)(*operands, _MU)
    _assert_closed_form(got, operands, _MU, dtype, f"{robot} {dtype} {barrier} batch {batch}")


@pytest.mark.parametrize("barrier", _BARRIERS)
def test_value_does_not_depend_on_the_call_before(numpy_case, barrier):
    """The same call gives the same bits whatever an earlier call left on the device."""
    (robot, _, dtype), handle = numpy_case
    width = _width(handle, barrier)
    call = getattr(handle, barrier)
    operands = _operands(width, 3, dtype)
    first = [np.array(a) for a in call(*operands, _MU)]
    # a full batch of other operands, close to the upper bound
    other = _operands(width, _MAX_BATCH, dtype, shift=1.9)
    call(other[2] - np.asarray(0.01, dtype), other[1], other[2], 1.0)
    second = [np.array(a) for a in call(*operands, _MU)]
    for name, a, b in zip(("value", "gradient", "Hessian diagonal"), first, second):
        assert a.tobytes() == b.tobytes(), f"{robot} {dtype} {barrier}: {name} changed after another call"
    _assert_closed_form(second, operands, _MU, dtype, f"{robot} {dtype} {barrier} after another call")


@pytest.mark.parametrize("barrier", _BARRIERS)
def test_samples_are_independent(numpy_case, barrier):
    """Reordering the samples reorders the outputs, bit for bit."""
    (robot, _, dtype), handle = numpy_case
    operands = _operands(_width(handle, barrier), 5, dtype)
    order = np.array([3, 0, 4, 2, 1])
    call = getattr(handle, barrier)
    straight = [np.array(a) for a in call(*operands, _MU)]
    shuffled = [np.array(a) for a in call(*(np.ascontiguousarray(a[order]) for a in operands), _MU)]
    for name, a, b in zip(("value", "gradient", "Hessian diagonal"), straight, shuffled):
        assert a[order].tobytes() == b.tobytes(), f"{robot} {dtype} {barrier}: {name} mixes samples"


@pytest.mark.parametrize("barrier", _BARRIERS)
def test_infinite_bound_and_zero_weight(numpy_case, barrier):
    (robot, _, dtype), handle = numpy_case
    var, lower, upper = _operands(_width(handle, barrier), 4, dtype)
    lower[:, 0] = -np.inf
    upper[:, 1] = np.inf
    lower[2, 3], upper[2, 3] = -np.inf, np.inf
    call = getattr(handle, barrier)
    got = call(var, lower, upper, _MU)
    _assert_closed_form(got, (var, lower, upper), _MU, dtype, f"{robot} {dtype} {barrier} infinite bounds")
    assert np.asarray(got[1])[2, 3] == 0.0 and np.asarray(got[2])[2, 3] == 0.0
    for name, a in zip(("value", "gradient", "Hessian diagonal"), call(var, lower, upper, 0.0)):
        assert not np.asarray(a).any(), f"{robot} {dtype} {barrier}: {name} is not zero at mu = 0"


# ---- the same closed form on the framework handles (the same kernels, other launch sites) ----

@pytest.fixture(scope="module", params=_MODELS)
def jax_case(request):
    pytest.importorskip("jax", reason="jax not installed")
    if request.param[2] == "float64":
        import jax
        jax.config.update("jax_enable_x64", True)
    return request.param, _register(request.param, "jax")


@pytest.fixture(scope="module", params=_MODELS)
def torch_case(request):
    torch = pytest.importorskip("torch", reason="torch not installed")
    if not torch.cuda.is_available():
        pytest.skip("torch has no CUDA device")
    return request.param, _register(request.param, "torch")


@pytest.mark.parametrize("barrier", _BARRIERS)
@pytest.mark.parametrize("batch", [1, 4, _MAX_BATCH], ids=["one", "four", "full"])
def test_value_of_every_sample_jax(jax_case, barrier, batch):
    import jax.numpy as jnp
    (robot, _, dtype), handle = jax_case
    operands = _operands(_width(handle, barrier), batch, dtype)
    got = getattr(handle, barrier)(*(jnp.asarray(a) for a in operands), _MU)
    assert all(str(a.dtype) == dtype for a in got)
    _assert_closed_form([np.asarray(a) for a in got], operands, _MU, dtype,
                        f"jax {robot} {dtype} {barrier} batch {batch}")


@pytest.mark.parametrize("barrier", _BARRIERS)
@pytest.mark.parametrize("batch", [1, 4, _MAX_BATCH], ids=["one", "four", "full"])
def test_value_of_every_sample_torch(torch_case, barrier, batch):
    import torch
    (robot, _, dtype), handle = torch_case
    operands = _operands(_width(handle, barrier), batch, dtype)
    got = getattr(handle, barrier)(*(torch.tensor(a, device="cuda") for a in operands), _MU)
    assert all(str(a.dtype) == "torch." + dtype for a in got)
    _assert_closed_form([a.detach().cpu().numpy() for a in got], operands, _MU, dtype,
                        f"torch {robot} {dtype} {barrier} batch {batch}")
