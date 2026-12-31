"""Every ordered pair of inputs of every differentiable operator, differentiated twice.

An operator's backward contracts the cotangent with the result of an analytic
gradient kernel, and that result has no graph. A second differentiation is right
only when no kernel result depends on the second input. So for each operator and
each pair (first input, second input) there are two acceptable outcomes: the call
returns the derivative of the first gradient, checked here against central finite
differences of that gradient in float64, or it is refused with the message that
says so. ``ALLOWED`` states which pairs are which. A returned number that is wrong
fails, and so does a refusal of a pair listed as allowed.

The inertial parameters are the case to watch: the forward value never reads the
``params`` array (the library holds the inertia table), yet the inverse mass, the
link-load gradient of forward dynamics and its parameter gradient are functions of
that table. The finite difference in ``params`` therefore moves the table.

CPU only: the real operator registries and the real autograd, over stand-in kernels
with known derivatives. test/python_wrappers/test_second_derivative_pairs_compiled.py
does the same on a compiled robot.
"""
from __future__ import annotations

import numpy as np
import pytest

NV, BATCH, WIDTH = 2, 3, 10
STEP, TOLERANCE = 1e-6, 1e-6


class Model:
    """A diagonal two-joint model of one body, linear in its ten parameters.

        tau = m qdd + h - G f,      m = p0:2 (2 + cos q),
                                    h = p2:4 sin(q) qd^2 + p4:6 q + p6:8 qd
        G[i, r] = cos((r + 1) q_i / 4), the generalized force of a link-frame load
        W[i, r] = sin((r + 1) q_i / 5), the same for a load fixed in the world
    """

    def __init__(self):
        self.table = np.array([1.3, 0.8, 0.7, -0.6, 0.9, 1.1, 0.5, 0.4, 0.2, 0.1])

    def mass(self, q):
        return self.table[0:2] * (2 + np.cos(q))

    def bias(self, q, qd):
        return self.table[2:4] * np.sin(q) * qd ** 2 + self.table[4:6] * q + self.table[6:8] * qd

    @staticmethod
    def load(q, f):
        return 0.0 if f is None else (Model.link(q) * f[:, None, :]).sum(-1)

    @staticmethod
    def link(q):
        return np.cos(np.arange(1, 7) * q[..., None] / 4)

    @staticmethod
    def world(q):
        return np.sin(np.arange(1, 7) * q[..., None] / 5)

    @staticmethod
    def world_gradient(q, rows):
        k = np.arange(1, 7) / 5
        return _diagonal((k * np.cos(k * q[..., None]) * rows[:, None, :]).sum(-1))

    def inverse(self, q, qd, qdd, f):
        return self.mass(q) * (0.0 if qdd is None else qdd) + self.bias(q, qd) - self.load(q, f)

    def inverse_gradient(self, q, qd, qdd, f):
        k = np.arange(1, 7) / 4
        d_q = self.table[2:4] * np.cos(q) * qd ** 2 + self.table[4:6]
        if qdd is not None:
            d_q = d_q - self.table[0:2] * np.sin(q) * qdd
        if f is not None:
            d_q = d_q + (k * np.sin(k * q[..., None]) * f[:, None, :]).sum(-1)
        return _diagonal(d_q), _diagonal(2 * self.table[2:4] * np.sin(q) * qd + self.table[6:8])

    def forward(self, q, qd, u, f):
        return (u + self.load(q, f) - self.bias(q, qd)) / self.mass(q)

    def forward_gradient(self, q, qd, u, f):
        d_q, d_qd = self.inverse_gradient(q, qd, self.forward(q, qd, u, f), f)
        return -d_q / self.mass(q)[..., None], -d_qd / self.mass(q)[..., None]

    @staticmethod
    def regressor(q, qd, qdd):
        blocks = [(2 + np.cos(q)) * qdd, np.sin(q) * qd ** 2, q, qd, 0 * q]
        return np.concatenate([_diagonal(b) for b in blocks], axis=-1)

    def parameter_gradient(self, q, qd, u, f):
        return -self.regressor(q, qd, self.forward(q, qd, u, f)) / self.mass(q)[..., None]

    def step(self, q, qd, u, dt, f):
        return np.concatenate([q + dt * qd, qd + dt * self.forward(q, qd, u, f)], axis=-1)

    def step_gradient(self, q, qd, u, dt, f):
        d_q, d_qd = self.forward_gradient(q, qd, u, f)
        eye = np.broadcast_to(np.eye(NV), d_q.shape)
        top = np.concatenate([eye, dt * eye, 0 * eye], axis=-1)
        return np.concatenate([top, np.concatenate([dt * d_q, eye + dt * d_qd, dt * _diagonal(1 / self.mass(q))], -1)], 1)

    POSE = np.array([[1.0, -0.4], [0.3, 0.8], [-0.7, 0.2], [0.5, 0.5], [0.1, -0.9], [0.6, 0.3]])

    def pose(self, q):
        return np.sin(q) @ self.POSE.T

    def pose_gradient(self, q):
        return self.POSE * np.cos(q)[:, None, :]


def _diagonal(v):
    return v[..., None] * np.eye(v.shape[-1])


def _column_major(m):
    return np.swapaxes(m, -1, -2).reshape(m.shape[0], -1)


# operator -> its differentiable inputs
INPUTS = {
    "inverse_dynamics": ("q", "qd", "qdd", "f_ext"),
    "forward_dynamics": ("q", "qd", "u", "f_ext"),
    "aba": ("q", "qd", "u", "f_ext"),
    "integrator": ("q", "qd", "u", "f_ext"),
    "end_effector_pose": ("q",),
    "inverse_dynamics_wrt_params": ("q", "qd", "params", "f_ext"),
    "forward_dynamics_wrt_params": ("q", "qd", "u", "params", "f_ext"),
}
# PyTorch: operator -> first input -> the second inputs that are differentiated. Every
# other pair is refused. The gradients in q and qd need a kernel derivative in general.
# forward_dynamics_wrt_params never allows params second: Minv(q; params) is a factor of
# the first three gradients. Twice in params it is refused as well (an owner decision:
# the Gauss-Newton matrix is exact only if the operator is read as its linearization).
ALLOWED = {
    "inverse_dynamics": {"qdd": {"qd", "qdd", "f_ext"}, "f_ext": {"qd", "qdd", "f_ext"}},
    "forward_dynamics": {"u": {"qd", "u", "f_ext"}, "f_ext": {"qd", "u", "f_ext"}},
    "aba": {"u": {"qd", "u", "f_ext"}, "f_ext": {"qd", "u", "f_ext"}},
    "integrator": {},
    "end_effector_pose": {},
    "inverse_dynamics_wrt_params": {"params": {"params"}, "f_ext": {"qd", "params", "f_ext"}},
    "forward_dynamics_wrt_params": {"u": {"qd", "u", "f_ext"}, "f_ext": {"qd", "u", "f_ext"}},
    "world-fixed load": {"xfrc": {"xfrc"}},
}
PAIRS = [(op, i, j) for op, names in INPUTS.items() for i in names for j in names]


@pytest.fixture
def model():
    return Model()


@pytest.fixture
def arrays(model):
    rng = np.random.default_rng(12)
    draw = lambda *shape: rng.uniform(0.4, 1.4, shape)      # noqa: E731
    return dict(q=draw(BATCH, NV), qd=draw(BATCH, NV), qdd=draw(BATCH, NV), u=draw(BATCH, NV), f_ext=draw(BATCH, 6),
                xfrc=draw(BATCH, 6), params=np.tile(model.table, (BATCH, 1)))


def _directions(arrays):
    """One fixed direction per input; one table direction for the whole batch."""
    rng = np.random.default_rng(3)
    out = {name: rng.standard_normal(a.shape) for name, a in arrays.items()}
    out["params"] = np.tile(out["params"][:1], (BATCH, 1))
    return out


def _difference(model, arrays, second, along, first_derivative):
    """Central difference of ``first_derivative(arrays)`` in the input ``second``."""
    values = []
    for step in (STEP, -STEP):
        moved = dict(arrays)
        table = model.table
        if second == "params":
            model.table = table + step * along[0]
        else:
            moved[second] = arrays[second] + step * along
        try:
            values.append(first_derivative(moved))
        finally:
            model.table = table
    return (values[0] - values[1]) / (2 * STEP)


def _assert_right(got, want, floor):
    """``floor``: the size of the first derivative, for a second derivative that is zero."""
    assert abs(got - want) <= TOLERANCE * max(abs(want), floor), f"returned {got:.9g}, finite differences give {want:.9g}"


# ── PyTorch ──────────────────────────────────────────────────────────────────

class _TorchKernels:
    """The stand-in model behind the raw signatures and layouts of the compiled operators."""
    quadratic_input_cost = None          # the sentinel _resolve_core_op looks for

    def __init__(self, model):
        import torch
        host = lambda x: x.detach().numpy() if isinstance(x, torch.Tensor) else x                       # noqa: E731
        run = lambda fn, *args: torch.as_tensor(np.ascontiguousarray(fn(*map(host, args))))              # noqa: E731
        halves = lambda pair: np.concatenate([_column_major(m) for m in pair], axis=-1)                 # noqa: E731
        m = model
        self.inverse_dynamics = lambda q, qd, g, qdd, f, **_: run(m.inverse, q, qd, qdd, f)
        self.inverse_dynamics_gradient = lambda q, qd, g, qdd, f, **_: run(
            lambda *a: halves(m.inverse_gradient(*a)), q, qd, qdd, f)
        self.crba = lambda q, **_: run(lambda q: _diagonal(m.mass(q)).reshape(len(q), -1), q)
        self.minv = lambda q, **_: run(lambda q: _diagonal(1 / m.mass(q)).reshape(len(q), -1), q)
        self.forward_dynamics = self.aba = lambda q, qd, u, g, f, **_: run(m.forward, q, qd, u, f)
        self.forward_dynamics_gradient = lambda q, qd, u, g, f, **_: run(
            lambda *a: halves(m.forward_gradient(*a)), q, qd, u, f)
        self.inverse_dynamics_regressor = lambda q, qd, qdd, g, **_: run(
            lambda *a: m.regressor(*a).reshape(len(a[0]), -1), q, qd, qdd)
        self.forward_dynamics_parameter_gradient = lambda q, qd, u, g, f, **_: run(
            lambda *a: m.parameter_gradient(*a).reshape(len(a[0]), -1), q, qd, u, f)
        self.integrator = lambda q, qd, u, dt, it, g, f, **_: run(m.step, q, qd, u, dt, f)
        self.integrator_gradient = lambda q, qd, u, dt, it, g, f, **_: run(
            lambda *a: _column_major(m.step_gradient(*a)), q, qd, u, dt, f)
        self.end_effector_pose = lambda q, **_: run(m.pose, q)
        self.end_effector_pose_gradient = lambda q, **_: run(lambda q: _column_major(m.pose_gradient(q)), q)
        self.link_jacobian = lambda key, q, *_, **__: run(m.link, q)
        self.world_form = lambda name, q, rows, points, **_: (
            run(m.world, q) if name == "world_wrench_jacobian" else run(m.world_gradient, q, rows))


@pytest.fixture
def torch_operators(model, monkeypatch):
    """Operator name -> call on a dictionary of tensors, through the real registry."""
    pytest.importorskip("torch", reason="torch not installed")
    from types import SimpleNamespace

    import grid_rbd.torch as grid_torch
    kernels = _TorchKernels(model)
    monkeypatch.setattr(grid_torch, "_CtxOps", lambda ops, ctx_id_fn: kernels)
    fns = grid_torch._make_autograd("stand_in", NV, nee=1, load_jacobian=kernels.link_jacobian)
    handle = object.__new__(grid_torch.TorchRobotHandle)
    handle._base = SimpleNamespace(num_joints=NV, num_vel=NV, num_bodies=1, configuration_layout=None)
    handle._world_form = kernels.world_form
    g = -9.81
    return {
        "inverse_dynamics": lambda d: fns["inverse_dynamics"].apply(d["q"], d["qd"], g, d["qdd"], d["f_ext"]),
        "forward_dynamics": lambda d: fns["fd"].apply(d["q"], d["qd"], d["u"], g, d["f_ext"]),
        "aba": lambda d: fns["aba"].apply(d["q"], d["qd"], d["u"], g, d["f_ext"]),
        "integrator": lambda d: fns["integrator"].apply(d["q"], d["qd"], d["u"], 0.1, 0, g, d["f_ext"]),
        "end_effector_pose": lambda d: fns["ee_pose"].apply(d["q"]),
        "inverse_dynamics_wrt_params": lambda d: fns["id_wrt_params"].apply(d["q"], d["qd"], d["params"], g, d["f_ext"]),
        "forward_dynamics_wrt_params": lambda d: fns["fd_wrt_params"].apply(
            d["q"], d["qd"], d["u"], d["params"], g, d["f_ext"]),
        "world-fixed load": lambda d: handle._world_force_pin(d["q"], d["xfrc"], None),
    }


def _torch_loss(value, curved):
    import torch
    weights = torch.linspace(-1.0, 2.0, value.numel(), dtype=value.dtype, device=value.device).reshape(value.shape)
    return (weights * value).sum() + (0.5 * ((1.5 - weights) * value ** 2).sum() if curved else 0.0)


def _torch_first(call, arrays, first, along, curved, wants, create_graph=False):
    import torch
    tensors = {name: torch.tensor(a, requires_grad=name in wants) for name, a in arrays.items()}
    (gradient,) = torch.autograd.grad(_torch_loss(call(tensors), curved), tensors[first], create_graph=create_graph)
    return (gradient * torch.as_tensor(along)).sum(), tensors


@pytest.mark.parametrize("curved", [False, True], ids=["linear loss", "curved loss"])
@pytest.mark.parametrize("operator,first,second", PAIRS + [("world-fixed load", i, j) for i in ("q", "xfrc") for j in ("q", "xfrc")])
def test_torch_pair_is_right_or_refused(torch_operators, model, arrays, operator, first, second, curved):
    import torch
    call, along = torch_operators[operator], _directions(arrays)
    names = INPUTS.get(operator, ("q", "xfrc"))
    difference = _difference(model, arrays, second, along[second], lambda moved: float(
        _torch_first(call, moved, first, along[first], curved, {first})[0]))
    # With only the two inputs requiring a gradient, and with all of them.
    for wants in ({first, second}, set(names)):
        value, tensors = _torch_first(call, arrays, first, along[first], curved, wants, create_graph=True)
        if second in ALLOWED[operator].get(first, ()):
            product = None
            if value.requires_grad:
                (product,) = torch.autograd.grad(value, tensors[second], allow_unused=True)
            got = 0.0 if product is None else float((product * torch.as_tensor(along[second])).sum())
            _assert_right(got, difference, abs(float(value.detach())))
        else:
            with pytest.raises(NotImplementedError) as refusal:
                torch.autograd.grad(value, tensors[second], allow_unused=True)
            assert "first derivatives only" in str(refusal.value) and operator in str(refusal.value)


def test_the_finite_differences_see_the_inertia_table(torch_operators, model, arrays):
    """Control for the params column: the quantity the refused pairs would have to return is not small."""
    along = _directions(arrays)
    for first in ("u", "f_ext", "params"):
        call = lambda moved: float(_torch_first(                                                       # noqa: E731
            torch_operators["forward_dynamics_wrt_params"], moved, first, along[first], False, {first})[0])
        assert abs(_difference(model, arrays, "params", along["params"], call)) > 1e-2


# ── JAX ──────────────────────────────────────────────────────────────────────

# JAX raises its own error when a kernel input carries a tangent, so a second derivative
# in q, qd, qdd, u or a link-frame load is never silent. ``params`` reaches no kernel:
# without a guard the result is an exact zero. The zero is the right answer for these
# two only, and only when the loss is linear in the value (the bias is linear in params).
JAX_ZERO_IN_PARAMS = {("inverse_dynamics_wrt_params", "params"), ("inverse_dynamics_wrt_params", "f_ext")}


@pytest.fixture
def jax_operators(model, monkeypatch):
    """Operator name -> call on a dictionary of arrays, through the real registry of the JAX handle.

    The foreign calls are host callbacks, which JAX refuses to differentiate as it does an FFI call."""
    jax = pytest.importorskip("jax", reason="jax not installed")
    from types import SimpleNamespace

    import grid_rbd.jax as grid_jax
    m = model
    halves = lambda pair: np.concatenate([_column_major(x) for x in pair], axis=-1)                   # noqa: E731
    flat = lambda x: x.reshape(len(x), -1)                                                            # noqa: E731
    dt = 0.1
    host = {
        "inverse_dynamics": lambda q, qd, qdd, f: m.inverse(q, qd, qdd, f),
        "inverse_dynamics_gradient": lambda q, qd, qdd, f: halves(m.inverse_gradient(q, qd, qdd, f)),
        "crba": lambda q: flat(_diagonal(m.mass(q))),
        "minv": lambda q: flat(_diagonal(1 / m.mass(q))),
        "forward_dynamics": lambda q, qd, u, f: m.forward(q, qd, u, f),
        "forward_dynamics_gradient": lambda q, qd, u, f: halves(m.forward_gradient(q, qd, u, f)),
        "inverse_dynamics_regressor": lambda q, qd, qdd: flat(m.regressor(q, qd, qdd)),
        "forward_dynamics_parameter_gradient": lambda q, qd, u, f: flat(m.parameter_gradient(q, qd, u, f)),
        "integrator": lambda q, qd, u, f: m.step(q, qd, u, dt, f),
        "integrator_gradient": lambda q, qd, u, f: _column_major(m.step_gradient(q, qd, u, dt, f)),
        "end_effector_pose": m.pose,
        "end_effector_pose_gradient": lambda q: _column_major(m.pose_gradient(q)),
        "link_jacobian": m.link,
    }
    host["aba"] = host["forward_dynamics"]
    monkeypatch.setattr(grid_jax, "_register_method_target", lambda so, cache, method, symbol: method)

    def callback(name, out, *buffers):
        def run(*values):
            values = [np.asarray(v) for v in values]
            lead = values[0].shape[:-1]                      # any leading axes, as broadcast_all presents them
            result = host[name](*(np.broadcast_to(v, (*lead, v.shape[-1])).reshape(-1, v.shape[-1]) for v in values))
            return np.ascontiguousarray(result.reshape(*lead, *result.shape[1:]), dtype=np.float64)
        return jax.pure_callback(run, out, *buffers, vmap_method="broadcast_all")

    def ffi(target, out, *, vmap_method=None):
        name, _, kind = target.partition("_stamped")
        checked = name.endswith("_checked")
        name = name.removesuffix("_checked")

        def call(*buffers, **attrs):
            buffers = buffers[1:] if checked else buffers     # the stamp comes first
            if not isinstance(out, tuple):
                return callback(name, out, *buffers)
            return callback(name, out[0], *buffers), jax.numpy.zeros(out[1].shape, out[1].dtype)
        return call

    handle = object.__new__(grid_jax.JaxRobotHandle)
    handle._base = SimpleNamespace(num_joints=NV, num_vel=NV, num_ees=1, num_bodies=1, max_batch=16, floating_base=False,
                                   configuration_layout=None, ctx_id=0)
    handle._so_path = handle._cache_key = "stand_in"
    handle._np_dt, handle._output_convention, handle._ffi = np.float64, "pinocchio", ffi
    handle._link_force_jacobian = lambda key, q, *_, **__: callback(
        "link_jacobian", jax.ShapeDtypeStruct((*q.shape[:-1], NV, 6), np.float64), q)
    with jax.enable_x64():
        yield {
            "inverse_dynamics": lambda d: handle.inverse_dynamics(d["q"], d["qd"], d["qdd"], f_ext=d["f_ext"]),
            "forward_dynamics": lambda d: handle.forward_dynamics(d["q"], d["qd"], d["u"], f_ext=d["f_ext"]),
            "aba": lambda d: handle.aba(d["q"], d["qd"], d["u"], f_ext=d["f_ext"]),
            "integrator": lambda d: handle.integrator(d["q"], d["qd"], d["u"], dt, f_ext=d["f_ext"]),
            "end_effector_pose": lambda d: handle.end_effector_pose(d["q"]),
            "inverse_dynamics_wrt_params": lambda d: handle.inverse_dynamics_wrt_params(
                d["q"], d["qd"], d["params"], f_ext=d["f_ext"]),
            "forward_dynamics_wrt_params": lambda d: handle.forward_dynamics_wrt_params(
                d["q"], d["qd"], d["u"], d["params"], f_ext=d["f_ext"]),
        }


def _jax_loss(value, curved):
    import jax.numpy as jnp
    weights = jnp.linspace(-1.0, 2.0, value.size).reshape(value.shape)
    return (weights * value).sum() + (0.5 * ((1.5 - weights) * value ** 2).sum() if curved else 0.0)


def _jax_first(call, first, along, curved):
    """``arrays -> <dL/d(first), along>``."""
    import jax

    def scalar(arrays):
        gradient = jax.grad(lambda x: _jax_loss(call({**arrays, first: x}), curved))(arrays[first])
        return (gradient * along).sum()
    return scalar


@pytest.mark.parametrize("transform", ["eager", "jit"])
@pytest.mark.parametrize("curved", [False, True], ids=["linear loss", "curved loss"])
@pytest.mark.parametrize("operator,first,second", PAIRS)
def test_jax_pair_is_right_or_refused(jax_operators, model, arrays, operator, first, second, curved, transform):
    import jax
    import jax.numpy as jnp
    along = _directions(arrays)
    scalar = _jax_first(jax_operators[operator], first, jnp.asarray(along[first]), curved)
    state = {name: jnp.asarray(a) for name, a in arrays.items()}
    differentiate = jax.grad(lambda x: scalar({**state, second: x}))
    differentiate = jax.jit(differentiate) if transform == "jit" else differentiate
    if second == "params":
        difference = _difference(model, arrays, second, along[second], lambda moved: float(scalar(
            {name: jnp.asarray(a) for name, a in moved.items()})))
        if (operator, first) in JAX_ZERO_IN_PARAMS and not curved:
            _assert_right(float((differentiate(state[second]) * along[second]).sum()), difference, abs(float(scalar(state))))
            return
        assert abs(difference) > 1e-3                      # zero would be wrong
        with pytest.raises(NotImplementedError) as refusal:
            differentiate(state[second])
        assert "first derivatives only" in str(refusal.value) and operator in str(refusal.value)
    else:
        with pytest.raises(ValueError, match="(?i)callbacks do not support"):     # JAX's own refusal
            differentiate(state[second])


@pytest.mark.parametrize("operator", ["inverse_dynamics_wrt_params", "forward_dynamics_wrt_params"])
def test_jax_every_way_to_a_second_derivative_in_params_is_refused(jax_operators, arrays, operator):
    import jax
    import jax.numpy as jnp
    state = {name: jnp.asarray(a) for name, a in arrays.items()}
    loss = lambda p, s=state: _jax_loss(jax_operators[operator]({**s, "params": p}), True)            # noqa: E731
    params = state["params"]
    sample = lambda p, q, qd, u, f: jax_operators[operator](                                          # noqa: E731
        dict(q=q, qd=qd, u=u, f_ext=f, params=p)) @ jnp.array([1.0, -2.0])
    per_sample = lambda p: jax.vmap(jax.grad(lambda *a: sample(*a) ** 2))(                            # noqa: E731
        p, state["q"], state["qd"], state["u"], state["f_ext"]).sum()
    ways = {
        "hessian": lambda: jax.hessian(loss)(params),
        "jitted hessian": lambda: jax.jit(jax.hessian(loss))(params),
        "forward over reverse": lambda: jax.jvp(jax.grad(loss), (params,), (params,)),
        "reverse over reverse": lambda: jax.jacrev(jax.grad(loss))(params),
        "jitted inner function": lambda: jax.grad(lambda p: jax.grad(jax.jit(loss))(p).sum())(params),
        "vmap of the first gradient": lambda: jax.grad(per_sample)(params),
        "vmap of the second": lambda: jax.vmap(jax.grad(lambda *a: jax.grad(lambda *b: sample(*b) ** 2)(*a).sum()))(
            params, state["q"], state["qd"], state["u"], state["f_ext"]),
        "mixed into a loss": lambda: jax.grad(lambda p: (jax.grad(loss)(p) ** 2).sum() + (p ** 2).sum())(params),
    }
    for way, call in ways.items():
        with pytest.raises(NotImplementedError, match="first derivatives only"):
            call()
            pytest.fail(way)


@pytest.mark.parametrize("operator", ["inverse_dynamics_wrt_params", "forward_dynamics_wrt_params"])
def test_jax_first_gradients_and_the_cotangent_alone_are_untouched(jax_operators, model, arrays, operator):
    """First gradients agree with finite differences under eager, jit, vmap, scan and remat; the derivative of a
    first gradient in the cotangent alone is exact in both modes, also while params is being differentiated."""
    import jax
    import jax.numpy as jnp
    call, along = jax_operators[operator], _directions(arrays)
    state = {name: jnp.asarray(a) for name, a in arrays.items()}
    loss = lambda d: _jax_loss(call(d), True)                                                         # noqa: E731
    eager = jax.grad(loss)(state)
    for name in INPUTS[operator]:
        got = float((eager[name] * along[name]).sum())
        _assert_right(got, _difference(model, arrays, name, along[name], lambda moved: float(
            loss({k: jnp.asarray(a) for k, a in moved.items()}))), 0.0)
    for transformed in (jax.jit(jax.grad(loss)), jax.grad(jax.checkpoint(loss)),
                        jax.grad(lambda d: jax.lax.scan(lambda c, _: (c + loss(d), None), 0.0, None, length=1)[0])):
        for name, gradient in transformed(state).items():
            np.testing.assert_allclose(gradient, eager[name], rtol=1e-13, atol=1e-13)
    # weights -> gradient in params is linear: its derivative is the transposed Jacobian.
    weights = jnp.asarray(along["q"])
    gradient = lambda w: jax.grad(lambda p: (w * call({**state, "params": p})).sum())(state["params"])  # noqa: E731
    want = np.asarray(gradient(jnp.asarray(along["qd"])))
    np.testing.assert_allclose(jax.jvp(gradient, (weights,), (jnp.asarray(along["qd"]),))[1], want, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jax.vjp(gradient, weights)[1](state["params"])[0].shape, weights.shape)
    along_w = jax.grad(lambda w: (gradient(w) * along["params"]).sum())(weights)
    np.testing.assert_allclose(float((along_w * along["qd"]).sum()), float((want * along["params"]).sum()), rtol=1e-12)
