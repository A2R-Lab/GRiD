"""Inputs of the methods a JAX or PyTorch handle composes on the host.

``link_wrench_to_xfrc``, ``f_ext_gradient`` and ``xfrc_gradient`` run through
the NumPy handle. Two inputs went wrong on the way:

* an extra leading axis on ``q`` was flattened into the batch without an error;
* ``point=`` given as a PyTorch CUDA tensor raised a bare ``TypeError``, because
  the NumPy handle builds its table with ``np.asarray``.

CPU only. The handle classes are real; the NumPy handle underneath records what
it is given. A CUDA tensor cannot exist here, so the second case uses a
stand-in that refuses ``np.asarray`` in the same way.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import grid_rbd

NQ, BODIES = 7, 7
METHODS = ["link_wrench_to_xfrc", "f_ext_gradient", "xfrc_gradient"]


class _RecordingBase:
    """Stands in for the NumPy handle: records the shape of ``q``."""
    num_bodies = BODIES
    num_vel = num_joints = NQ
    max_batch = 8
    num_ees = 1
    dtype = "float32"
    floating_base = False

    def __init__(self):
        self.seen = []

    def _record(self, q, *arguments, **options):
        self.seen.append(np.asarray(q).shape)
        return np.zeros((np.asarray(q).shape[0], 1), dtype=np.float32)

    link_wrench_to_xfrc = f_ext_gradient = xfrc_gradient = _record


def _framework_handle(backend):
    module = pytest.importorskip(backend, reason=f"{backend} not installed")
    if backend == "jax":
        from grid_rbd.jax import JaxRobotHandle as handle_class
        to_array = module.numpy.asarray
    else:
        from grid_rbd.torch import TorchRobotHandle as handle_class
        to_array = module.as_tensor
    handle = object.__new__(handle_class)
    handle._base, handle._output_convention, handle._np_dt = _RecordingBase(), "pinocchio", np.float32
    return handle, to_array


def _call(handle, method, q, to_array):
    if method == "link_wrench_to_xfrc":
        return handle.link_wrench_to_xfrc(q, to_array(np.zeros((1, 6 * BODIES), dtype=np.float32)))
    return getattr(handle, method)(q)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_extra_leading_axis_on_q_is_refused(backend, method):
    handle, to_array = _framework_handle(backend)
    with pytest.raises(ValueError) as refusal:
        _call(handle, method, to_array(np.zeros((2, 3, NQ), dtype=np.float32)), to_array)
    message = str(refusal.value)
    assert method in message and f"(B, {NQ})" in message and "(2, 3, 7)" in message
    assert handle._base.seen == []
    # A batch and one sample reach the NumPy handle as rows, as before.
    _call(handle, method, to_array(np.zeros((3, NQ), dtype=np.float32)), to_array)
    _call(handle, method, to_array(np.zeros(NQ, dtype=np.float32)), to_array)
    assert handle._base.seen == [(3, NQ), (1, NQ)]


class _OnTheDevice:
    """Behaves like a PyTorch CUDA tensor where it matters here."""

    def __init__(self, values):
        self._values = values

    def __array__(self, *arguments, **options):
        raise TypeError("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor "
                        "to host memory first.")

    def detach(self):
        return self

    def cpu(self):
        return SimpleNamespace(numpy=lambda: self._values)


def test_point_given_as_a_device_tensor_becomes_the_same_table():
    handle = object.__new__(grid_rbd.RobotHandle)
    handle._runner = SimpleNamespace(num_bodies=BODIES)
    points = np.arange(3.0 * BODIES).reshape(BODIES, 3)
    expected = handle._point_table(points)
    assert np.array_equal(handle._point_table(_OnTheDevice(points)), expected)
    torch = pytest.importorskip("torch", reason="torch not installed")
    assert np.array_equal(handle._point_table(torch.as_tensor(points)), expected)
    assert np.array_equal(handle._point_table(torch.as_tensor(points).requires_grad_(True)), expected)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("method", METHODS)
def test_torch_result_uses_handle_precision(method, precision):
    torch = pytest.importorskip("torch")
    h, tensor = _framework_handle("torch")
    h._base.dtype = precision
    value = np.array([[1.234567890123]], dtype=precision)
    setattr(h._base, method, lambda *args, **kwargs: value)
    for dtype in (torch.int64, torch.float16, torch.float32, torch.float64):
        q = torch.zeros((1, NQ), dtype=dtype)
        result = _call(h, method, q, tensor)
        assert result.device == q.device and result.dtype == getattr(torch, precision)
        assert np.array_equal(result.numpy(), value)


@pytest.mark.parametrize("key", ["point", "gravity", "dt"])
def test_torch_constants_cannot_silently_drop_a_gradient(key):
    torch = pytest.importorskip("torch")
    h, _ = _framework_handle("torch")
    q = torch.zeros((1, NQ))
    load = torch.zeros((1, 6 * BODIES))
    value = torch.tensor(0.01, requires_grad=True)
    opts = {key: value.expand(BODIES, 3) if key == "point" else value}
    if key != "dt":
        for fn in (h.inverse_dynamics, h.forward_dynamics, h.aba, h.nonlinear_effects):
            args = (q, q) if fn == h.nonlinear_effects else (q, q, q)
            with pytest.raises(NotImplementedError, match=key):
                fn(*args, **opts, f_ext=load, _convention="mujoco")
    if key == "gravity":
        params = torch.zeros((1, 10 * BODIES))
        for fn, args in ((h.inverse_dynamics_wrt_params, (q, q)), (h.forward_dynamics_wrt_params, (q, q, q))):
            with pytest.raises(NotImplementedError, match=key):
                fn(*args, params, **opts)
    for fn in (h.integrator, h.plant_step, h.plant_step_hessian):
        args = (q, q, q) if fn == h.integrator else (torch.cat([q, q], 1), q)
        with pytest.raises(NotImplementedError, match=key):
            fn(*args, **{"dt": 0.01, **opts}, f_ext=load, _convention="mujoco")
    if key == "point":
        for fn, args in ((h.link_wrench_to_xfrc, (q, load)), (h.xfrc_gradient, (q,))):
            with pytest.raises(NotImplementedError, match="no backward pass"):
                fn(*args, **opts)
            with torch.no_grad():
                fn(*args, **opts)
    assert len(h._base.seen) == (2 if key == "point" else 0)


def test_torch_host_tuple_preserves_values_and_handle_precision():
    torch = pytest.importorskip("torch")
    h, _ = _framework_handle("torch")
    h._base.dtype = "float64"
    blocks = [np.full((1, NQ, NQ, NQ), i + 2.0**-32) for i in range(1, 5)]
    h._base.fdsva_so = lambda *a, **kw: grid_rbd.SecondOrderFD(*blocks)
    q = torch.zeros((1, NQ), dtype=torch.int64)
    result = h.fdsva_so(q, q, q, f_ext=torch.zeros((1, 6 * BODIES)), _convention="mujoco")
    assert isinstance(result, grid_rbd.SecondOrderFD)
    for got, want in zip(result, blocks, strict=True):
        assert got.dtype == torch.float64 and np.array_equal(got.numpy(), want)


def test_torch_point_tangent_is_not_silently_discarded():
    torch = pytest.importorskip("torch")
    h, _ = _framework_handle("torch")
    ad = torch.autograd.forward_ad
    point = torch.zeros((BODIES, 3))
    with ad.dual_level(), torch.no_grad():
        dual = ad.make_dual(point, torch.ones_like(point))
        with pytest.raises(NotImplementedError, match="point"):
            h.xfrc_gradient(torch.zeros((1, NQ)), point=dual)
    assert h._base.seen == []


def test_jax_host_call_rechecks_precision_when_x64_scope_ends():
    jax = pytest.importorskip("jax")
    with jax.experimental.enable_x64() if hasattr(jax.experimental, "enable_x64") else jax.enable_x64(True):
        h, tensor = _framework_handle("jax")
        h._base.dtype, h._np_dt = "float64", np.float64
        q = tensor(np.zeros((1, NQ)))
    with jax.experimental.disable_x64() if hasattr(jax.experimental, "disable_x64") else jax.enable_x64(False):
        with pytest.raises(RuntimeError, match="jax_enable_x64"):
            h.f_ext_gradient(q)
    assert h._base.seen == []


def test_jax_reload_checks_precision_before_installing_targets(monkeypatch):
    jax = pytest.importorskip("jax")
    from grid_rbd import jax as backend
    monkeypatch.setattr(grid_rbd, "get_robot", lambda *a, **kw: SimpleNamespace(dtype="float64"))
    with jax.experimental.disable_x64() if hasattr(jax.experimental, "disable_x64") else jax.enable_x64(False):
        with pytest.raises(RuntimeError, match="jax_enable_x64"):
            backend.get_robot("cached")


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_shared_force_does_not_broadcast_a_control(backend):
    h, tensor = _framework_handle(backend)
    q = tensor(np.zeros((3, NQ), np.float32))
    load = tensor(np.zeros((1, 6 * BODIES), np.float32))
    for fn, args, extra in ((h.forward_dynamics, (q, q), ()), (h.aba, (q, q), ()),
                            (h.integrator, (q, q), (0.01,)),
                            (h.plant_step, (tensor(np.zeros((3, 2 * NQ), np.float32)),), (0.01,))):
        for shape in [(1, NQ), (3, 1)]:
            with pytest.raises(ValueError, match="u must have shape"):
                fn(*args, tensor(np.zeros(shape, np.float32)), *extra,
                   f_ext=load, _convention="mujoco")
    assert h._base.seen == []


def test_empty_load_gradient_refuses_before_requesting_columns():
    h = object.__new__(grid_rbd.RobotHandle)
    h._runner = SimpleNamespace(num_bodies=BODIES)
    with pytest.raises(ValueError, match="empty batch"):
        h._unit_load_columns(np.empty((0, NQ)), pytest.fail)


def test_jax_runtime_transform_preserves_double_translation():
    jax = pytest.importorskip("jax")
    h, tensor = _framework_handle("jax")
    h._np_dt = h._base._dt = np.float64
    h._base._resolve_ee_jids = lambda names: [0]
    h._base._normalize_ee_offsets = grid_rbd.RobotHandle._normalize_ee_offsets.__get__(h._base)
    h._mt = lambda *args: "runtime"
    translation = 1 + 2.0**-32
    seen = []

    def ffi(target, shape, **kwargs):
        def call(q, *, target_jid, xtool):
            seen.append(xtool[12])
            return jax.numpy.zeros(shape.shape, dtype=shape.dtype)
        return call

    h._ffi = ffi
    with jax.experimental.enable_x64() if hasattr(jax.experimental, "enable_x64") else jax.enable_x64(True):
        for fn in (h.end_effector_pose_runtime, h.end_effector_pose_gradient_runtime):
            fn(tensor(np.zeros((1, NQ))), ee_offsets=[[translation, 0, 0]])
    assert seen == [translation, translation]
