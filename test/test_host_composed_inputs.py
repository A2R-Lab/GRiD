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
    for shape in ((2, 3, NQ), (), (1, 0), (NQ + 1,), (2, NQ - 1)):
        with pytest.raises(ValueError) as refusal:
            _call(handle, method, to_array(np.zeros(shape, dtype=np.float32)), to_array)
        message = str(refusal.value)
        assert method in message and f"(B, {NQ})" in message and str(shape) in message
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
    def unexpected(*args, **kwargs):
        pytest.fail(f"dispatched with live {key}")

    h._world_force_pin = h._fns_for = unexpected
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
        for value in (dual, [list(row) for row in dual]):
            with pytest.raises(NotImplementedError, match="point"):
                h.xfrc_gradient(torch.zeros((1, NQ)), point=value)
    assert h._base.seen == []
    h.xfrc_gradient(torch.zeros((1, NQ)), point=point.tolist())
    assert h._base.seen == [(1, NQ)]


def test_jax_host_call_rechecks_precision_when_x64_scope_ends():
    jax = pytest.importorskip("jax")
    with jax.experimental.enable_x64() if hasattr(jax.experimental, "enable_x64") else jax.enable_x64(True):
        h, tensor = _framework_handle("jax")
        h._base.dtype, h._np_dt = "float64", np.float64
        q = tensor(np.zeros((1, NQ)))
        h._base.armature_slots = [0]
    with jax.experimental.disable_x64() if hasattr(jax.experimental, "disable_x64") else jax.enable_x64(False):
        for call in (lambda: h.f_ext_gradient(q), lambda: h.armature_regressor(q),
                     lambda: h._prep_2d("fd", q), lambda: h._prep_plant("cost", q=q),
                     lambda: h._world_q(q)):
            with pytest.raises(RuntimeError, match="jax_enable_x64"):
                call()
    assert h._base.seen == []
    with jax.experimental.enable_x64() if hasattr(jax.experimental, "enable_x64") else jax.enable_x64(True):
        assert h.armature_regressor(q).dtype == np.float64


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


def test_torch_host_inputs_preserve_double_values():
    torch = pytest.importorskip("torch")
    h, _ = _framework_handle("torch")
    h._base.dtype = "float64"
    h._base.f_ext_gradient = lambda q, **kw: q
    q = torch.full((1, NQ), 1 + 2.0**-32, dtype=torch.float64)
    assert torch.equal(h.f_ext_gradient(q), q)


def test_world_control_and_shared_load_keep_values_and_gradients():
    torch = pytest.importorskip("torch")
    h, _ = _framework_handle("torch")
    h._base.dtype = "float64"
    # Identity dynamics and a known wrench map isolate the composition.
    h.forward_dynamics = lambda q, v, u, **kw: u
    h._world_force_pin = lambda q, rows, points: rows[..., :NQ]
    u = torch.full((2, NQ), 1 + 2.0**-32, dtype=torch.float64, requires_grad=True)
    load = torch.ones((1, 6 * BODIES), dtype=u.dtype, requires_grad=True)
    q = torch.zeros_like(u)
    result = h._world_value("forward_dynamics", (q, q, u), -9.81, load, None, "mujoco")
    assert torch.equal(result, u + 1)
    result.sum().backward()
    assert u.grad is not None and torch.equal(u.grad, torch.ones_like(u))
    assert torch.equal(load.grad[:, :NQ], torch.full_like(load[:, :NQ], 2))
    assert not load.grad[:, NQ:].any()

    # torch.as_tensor on a sequence of live scalars silently strips autograd.
    # Keep ordinary arrays and tensors usable, including a broadcast load.
    for convert, tensor in ((h._world_rows, load), (lambda q, v: h._surface_array(v, q), u)):
        with pytest.raises(NotImplementedError, match="stack"):
            convert(q, [list(row) for row in tensor])
        with pytest.raises(NotImplementedError, match="stack"):
            convert(q, tuple(tuple(row) for row in tensor))
        with torch.no_grad(), torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(tensor, torch.ones_like(tensor))
            with pytest.raises(NotImplementedError, match="Forward-mode"):
                convert(q, [tuple(row) for row in dual])
            assert torch.equal(convert(q, tensor.tolist()), convert(q, tensor))


def test_mujoco_root_force_rotates_from_body_to_world():
    torch = pytest.importorskip("torch")
    h, _ = _framework_handle("torch")
    h._base.floating_base = True
    h._base._runner = SimpleNamespace(has_inverse_dynamics_mujoco=True)
    h._world_force_pin = lambda q, rows, points: rows[..., :6]
    # A positive quarter turn about z maps body +y to world -x.
    q = torch.tensor([[0., 0., 0., 1., 0., 0., 1.]], dtype=torch.float64)
    load = torch.zeros((1, 6 * BODIES), dtype=q.dtype)
    load[0, 1] = 1
    force = h._world_force(q, load, None, "mujoco")
    np.testing.assert_allclose(force.numpy(), [[-1, 0, 0, 0, 0, 0]], atol=1e-15, rtol=0)


def test_jax_refuses_oversized_batch_and_traced_point_before_dispatch():
    jax = pytest.importorskip("jax")
    h, tensor = _framework_handle("jax")
    q = tensor(np.zeros((h.max_batch + 1, NQ), np.float32))
    h._differentiable = lambda *_: pytest.fail("dispatched above max_batch")
    with pytest.raises(ValueError, match="max_batch"):
        h.forward_dynamics(q, q, q)
    # Slice outside the trace so only point can trigger the check.
    q = q[:1]
    with pytest.raises(NotImplementedError, match="concrete arrays"):
        jax.make_jaxpr(lambda point: h.xfrc_gradient(q, point=point))(tensor(np.zeros((BODIES, 3))))
    assert h._base.seen == []


@pytest.mark.parametrize("method", ["inverse_dynamics", "forward_dynamics", "aba", "integrator"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_jax_pullback_rechecks_precision_before_native_call(monkeypatch, method, dtype):
    jax = pytest.importorskip("jax")
    import grid_rbd.jax as gj
    h, tensor = _framework_handle("jax")
    h._base.dtype = np.dtype(dtype).name
    h._base._dispatch_id = lambda: 47
    h._base.configuration_layout = grid_rbd.RobotHandle.configuration_layout.fget(
        SimpleNamespace(_meta={}, num_joints=NQ, num_vel=NQ))
    h._np_dt, h._cache_key, h._so_path = dtype, "test", "unused"
    monkeypatch.setattr(gj, "_register_method_target", lambda path, key, name, symbol: name)
    calls = []

    def ffi(target, shape, **options):
        def call(*args, **attrs):
            calls.append(target)
            return jax.tree.map(lambda x: jax.numpy.zeros(x.shape, x.dtype), shape)
        return call

    monkeypatch.setattr(jax.ffi, "ffi_call", ffi)
    enable = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with enable(True):
        q = tensor(np.ones((1, NQ), dtype))
        fn = getattr(h, method)
        out, pullback = jax.vjp(lambda *args: fn(*args, **({"dt": 0.01} if method == "integrator" else {})), q, q, q)
        cotangent = jax.numpy.ones_like(out)
        expected = pullback(cotangent)
        before = len(calls)
        with enable(False):
            if dtype is np.float64:
                with pytest.raises(RuntimeError, match="requires x64"):
                    pullback(cotangent)
                assert len(calls) == before
            else:
                assert all(a.dtype == dtype for a in pullback(cotangent))
        for actual, ref in zip(pullback(cotangent), expected, strict=True):
            assert actual.dtype == dtype and np.array_equal(actual, ref)
        assert len(calls) > before


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_host_configuration_width_differs_from_velocity_width(backend):
    h, tensor = _framework_handle(backend)
    h._base.num_vel = NQ - 1
    h._base.floating_base = True
    _call(h, "f_ext_gradient", tensor(np.zeros((1, NQ), np.float32)), tensor)
    with pytest.raises(ValueError, match="shape"):
        _call(h, "f_ext_gradient", tensor(np.zeros((1, NQ - 1), np.float32)), tensor)
    assert h._base.seen == [(1, NQ)]


def test_loaded_step_validates_velocity_and_applies_force_once():
    torch = pytest.importorskip("torch")
    h, _ = _framework_handle("torch")
    h._world_force_pin = lambda q, rows, points: rows[..., :NQ]
    h.integrator = lambda q, v, u, dt, **kwargs: v + dt * u
    q = torch.zeros((2, NQ))
    v = torch.full_like(q, 3., requires_grad=True)
    u = torch.full_like(q, 4.)
    load = torch.full((1, 6 * BODIES), 2.)

    def step(velocity):
        return h._world_step("integrator", q, velocity, u, 0.5, "euler", -9.81, load, None, "mujoco")

    with pytest.raises(NotImplementedError, match="stack"):
        step(tuple(tuple(row) for row in v))
    assert torch.equal(step(v), v + 3)
