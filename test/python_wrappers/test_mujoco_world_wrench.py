"""MuJoCo interfaces take MuJoCo's own external force: ``xfrc_applied`` rows,
world-aligned ``[force; torque]`` at each body centre of mass, held fixed in the
world. The oracle is ``RBDReference.equivalents.mujoco_wrench.WorldWrenchView``.
"""
from pathlib import Path

import grid_rbd
import numpy as np
import pytest


pytestmark = [pytest.mark.python_wrappers, pytest.mark.fp64_alpha]

GRAVITY = -2.3
MODELS = [("signed_axis_arm", False), ("signed_axis_arm", True),
          ("fr3", False), ("mixed_spherical_arm", False)]
ALGORITHMS = ["inverse_dynamics", "forward_dynamics", "aba", "nonlinear_effects", "minv", "crba",
              "inverse_dynamics_gradient", "forward_dynamics_gradient",
              "idsva_so_body_frame", "fdsva_so",
              "integrator", "integrator_gradient", "integrator_hessian"]


# The floating arm with the MuJoCo kernel twins. The jax and torch handles run the
# twins for every unloaded MuJoCo operator, so the list holds the value, gradient
# and step operators their world-load paths compose.
TWIN_ALGORITHMS = ["inverse_dynamics", "forward_dynamics", "aba", "nonlinear_effects", "minv", "crba",
                   "inverse_dynamics_gradient", "forward_dynamics_gradient", "idsva_so_body_frame", "fdsva_so",
                   "inverse_dynamics_regressor", "integrator", "integrator_gradient", "integrator_hessian"]


def _urdf(model):
    root = Path(__file__).resolve().parents[2] / "external"
    path = root / "RBDReference/robot_assets" / f"{model}.urdf"
    return path if path.exists() else root / "URDFParser/tests/fixtures" / f"{model}.urdf"


class Case:
    """One robot: the handle, the reference, and a two-row state in both conventions."""

    def __init__(self, model, floating, *, twins=False, algorithms=ALGORITHMS, dtype="float64", path=None):
        from URDFParser import URDFParser
        from RBDReference import RBDReference
        from RBDReference.equivalents import mujoco_convention as mc
        from grid_codegen.model_descriptor import descriptor_from_robot

        self.mc, self.floating, self.model = mc, floating, model
        # ``path`` names the URDF of a robot outside the peers' fixture folders
        self.path = path = _urdf(model) if path is None else Path(path)
        robot = URDFParser().parse(str(path), floating_base=floating)
        self.ref = RBDReference(robot)
        self.name = (f"world_wrench_{model}_{int(floating)}" + ("_twins" if twins else "")
                     + ("" if dtype == "float64" else "_" + dtype))
        self.handle = grid_rbd.register_robot(
            self.name, str(path), dtype=dtype, max_batch_size=2, floating_base=floating,
            enable_mujoco_kernels=twins, algorithm_list=algorithms)
        h = self.handle
        rng = np.random.default_rng(2206)
        neutral = np.zeros(h.num_joints)
        for joint in descriptor_from_robot(robot)["configuration_layout"]:
            if joint["nq"] != joint["nv"]:
                neutral[joint["q_start"] + joint["nq"] - 1] = 1
        # pinocchio-convention state (the reference's); the MuJoCo interfaces take
        # MuJoCo's coordinates, built from it below (wxyz for the free root and for
        # every ball joint, on a fixed base as well)
        self.descriptor = h.model_descriptor
        self.q = np.stack([self.ref.integrate(neutral, rng.normal(0, 0.4, h.num_vel)) for _ in range(2)])
        self.v, self.a, self.u = rng.normal(0, 0.5, (3, 2, h.num_vel))
        self.xfrc = rng.normal(0, 1.5, (2, h.num_bodies, 6))
        self.rng = rng

    # coordinates of the MuJoCo interface (identity on a fixed base without ball joints)
    def to_mujoco(self, q):
        """MuJoCo's configuration for rows of the reference's, through the public converter."""
        from grid_rbd.conventions import q_to_mujoco
        return np.stack([q_to_mujoco(row, descriptor=self.descriptor) for row in np.atleast_2d(q)])

    def from_mujoco(self, qpos):
        from grid_rbd.conventions import q_from_mujoco
        return np.stack([q_from_mujoco(row, descriptor=self.descriptor) for row in np.atleast_2d(qpos)])

    def state_to_mujoco(self, x):
        """A reference state ``[q; v]`` of a fixed base with its configuration in MuJoCo's order."""
        nq = self.handle.num_joints
        x = np.atleast_2d(np.asarray(x, float))
        return np.concatenate((self.to_mujoco(x[:, :nq]), x[:, nq:]), axis=1)

    def rotation(self, i):
        return self.mc.base_rotation(self.q[i]) if self.floating else None

    def rows(self, fn):
        return np.stack([fn(i) for i in range(2)])

    def qpos(self):
        return self.to_mujoco(self.q)

    def qvel(self):
        return self.rows(lambda i: self.mc.v_pin_to_mjx(self.v[i], self.rotation(i))) if self.floating else self.v

    def qacc(self):
        if not self.floating:
            return self.a
        return self.rows(lambda i: self.mc.accel_pin_to_mjx(self.a[i], self.v[i], self.rotation(i)))

    def qfrc(self):
        # a generalized force maps like the inverse-dynamics output
        return self.rows(lambda i: self.mc.id_tau_pin_to_mjx(self.u[i], self.rotation(i))) if self.floating else self.u

    def tau_out(self, tau, i):
        return self.mc.id_tau_pin_to_mjx(np.ravel(tau), self.rotation(i)) if self.floating else np.ravel(tau)

    def acc_out(self, acc, i):
        return self.mc.fd_qdd_pin_to_mjx(np.ravel(acc), self.v[i], self.rotation(i)) if self.floating else np.ravel(acc)

    def view(self, xfrc):
        from RBDReference.equivalents.mujoco_wrench import WorldWrenchView
        return WorldWrenchView(self.ref, xfrc)


@pytest.fixture(scope="module", params=MODELS, ids=lambda m: f"{m[0]}-{'floating' if m[1] else 'fixed'}")
def case(request):
    model, floating = request.param
    return Case(model, floating)


@pytest.fixture(scope="module")
def twin_case():
    """The floating arm built with the MuJoCo kernel twins: the unloaded MuJoCo
    methods then run the twins instead of the host transforms."""
    return Case("signed_axis_arm", True, twins=True, algorithms=TWIN_ALGORITHMS)


def _has_ball(case):
    return any(block["kind"] == "spherical" for block in case.descriptor["configuration_layout"])


def test_configurations_cross_the_mujoco_boundary_in_mujoco_order(case):
    """Under the MuJoCo convention every configuration is in MuJoCo's order: wxyz for
    each ball joint as for the free root, on inputs and on returned states. No load
    is needed to see it. A fixed base with scalar joints only is the control."""
    h = case.handle
    qpos, nq = case.qpos(), h.num_joints
    ball = _has_ball(case)
    assert np.array_equal(qpos, case.q) == (not ball and not case.floating)
    if case.floating:
        return      # the free root is covered by the value tests of this module
    dt = 0.02
    pin_tau = h.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY)
    pin_step = h.integrator(case.q, case.v, case.u, dt, gravity=GRAVITY)
    pin_grad = h.inverse_dynamics_gradient(case.q, case.v, case.a, gravity=GRAVITY)
    for i in range(2):
        np.testing.assert_allclose(
            pin_tau[i], np.ravel(case.ref.inverse_dynamics(case.q[i], case.v[i], case.a[i], gravity=GRAVITY)[0]),
            rtol=1e-9, atol=1e-9)

    def check(view, call):
        # the same kernel on the same numbers: bit for bit the standard interface's result
        np.testing.assert_array_equal(view.inverse_dynamics(qpos, case.v, case.a, gravity=GRAVITY), pin_tau)
        np.testing.assert_array_equal(call("inverse_dynamics", qpos, case.v, case.a, gravity=GRAVITY), pin_tau)
        # derivatives are in tangent coordinates, where a ball joint reads the same
        np.testing.assert_array_equal(view.inverse_dynamics_gradient(qpos, case.v, case.a, gravity=GRAVITY), pin_grad)
        # a returned state is in MuJoCo's order
        want = case.state_to_mujoco(pin_step)
        np.testing.assert_array_equal(view.integrator(qpos, case.v, case.u, dt, gravity=GRAVITY), want)
        state = np.concatenate((qpos, case.v), axis=1)
        np.testing.assert_array_equal(view.plant_step(state, case.u, dt, gravity=GRAVITY), want)
        np.testing.assert_array_equal(call("plant_step", state, case.u, dt, gravity=GRAVITY), want)
        np.testing.assert_array_equal(call("plant_step", x=state, u=case.u, dt=dt, gravity=GRAVITY), want)

    check(h.mujoco, lambda name, *a, **k: getattr(h, name)(*a, _convention="mujoco", **k))
    h.output_convention = "mujoco"
    try:
        check(h.mujoco, lambda name, *a, **k: getattr(h, name)(*a, **k))
        # one sample, without the batch axis
        np.testing.assert_array_equal(h.inverse_dynamics(qpos[0], case.v[0], case.a[0], gravity=GRAVITY), pin_tau[0])
    finally:
        h.output_convention = "pinocchio"
    # the standard interface is not touched by the view
    np.testing.assert_array_equal(h.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY), pin_tau)
    if ball:
        # Negative control: GRiD's order on the MuJoCo interface is another configuration.
        wrong = h.mujoco.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY)
        assert np.max(np.abs(wrong - pin_tau)) > 1e-2
        assert np.max(np.abs(h.mujoco.integrator(qpos, case.v, case.u, dt, gravity=GRAVITY)[:, :nq]
                             - pin_step[:, :nq])) > 1e-2


def test_torch_and_jax_read_mujoco_order_too(case):
    """The same boundary on the jax and torch handles, and through their derivatives."""
    import jax
    import torch

    h = case.handle
    if case.floating:
        return
    qpos, dt = case.qpos(), 0.02
    pin_tau = h.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY)
    want_step = case.state_to_mujoco(h.integrator(case.q, case.v, case.u, dt, gravity=GRAVITY))

    jh = grid_rbd.get_robot(case.name, backend="jax")
    with jax.enable_x64():
        np.testing.assert_allclose(jh.mujoco.inverse_dynamics(qpos, case.v, case.a, gravity=GRAVITY), pin_tau,
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(jh.mujoco.integrator(qpos, case.v, case.u, dt, gravity=GRAVITY), want_step,
                                   rtol=1e-12, atol=1e-12)
        state = np.concatenate((qpos, case.v), axis=1)
        np.testing.assert_allclose(jh.mujoco.plant_step(state, case.u, dt, gravity=GRAVITY), want_step,
                                   rtol=1e-12, atol=1e-12)
        # the cotangent of the configuration comes back in the order it went in
        loss = lambda interface, pos: interface.inverse_dynamics(pos, case.v, case.a, gravity=GRAVITY).sum()
        g_pin = np.asarray(jax.grad(lambda pos: loss(jh, pos))(jax.numpy.asarray(case.q)))
        g_mj = np.asarray(jax.grad(lambda pos: loss(jh.mujoco, pos))(jax.numpy.asarray(qpos)))
        np.testing.assert_allclose(g_mj, case.to_mujoco(g_pin), rtol=1e-12, atol=1e-12)
        jitted = jax.jit(lambda pos: jh.mujoco.inverse_dynamics(pos, case.v, case.a, gravity=GRAVITY))
        np.testing.assert_allclose(jitted(jax.numpy.asarray(qpos)), pin_tau, rtol=1e-12, atol=1e-12)

    th = grid_rbd.get_robot(case.name, backend="torch")
    q, qp, v, a, u = [torch.as_tensor(x, device="cuda") for x in (case.q, qpos, case.v, case.a, case.u)]
    np.testing.assert_allclose(th.mujoco.inverse_dynamics(qp, v, a, gravity=GRAVITY).cpu().numpy(), pin_tau,
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(th.mujoco.integrator(qp, v, u, dt, gravity=GRAVITY).cpu().numpy(), want_step,
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(th.mujoco.plant_step(torch.cat((qp, v), dim=1), u, dt, gravity=GRAVITY).cpu().numpy(),
                               want_step, rtol=1e-12, atol=1e-12)
    leaf_pin, leaf_mj = q.clone().requires_grad_(), qp.clone().requires_grad_()
    th.inverse_dynamics(leaf_pin, v, a, gravity=GRAVITY).sum().backward()
    th.mujoco.inverse_dynamics(leaf_mj, v, a, gravity=GRAVITY).sum().backward()
    np.testing.assert_allclose(leaf_mj.grad.cpu().numpy(), case.to_mujoco(leaf_pin.grad.cpu().numpy()),
                               rtol=1e-12, atol=1e-12)
    if _has_ball(case):
        wrong = th.mujoco.inverse_dynamics(q, v, a, gravity=GRAVITY).cpu().numpy()
        assert np.max(np.abs(wrong - pin_tau)) > 1e-2


def _zero_qacc_oracle(case, xfrc):
    """Inverse dynamics at a zero MuJoCo acceleration, from the reference: the pin
    acceleration of a zero qacc has the base-linear part -omega x v."""
    rows = []
    for i in range(2):
        a_pin = (case.mc.accel_mjx_to_pin(np.zeros(case.handle.num_vel), case.v[i], case.rotation(i))
                 if case.floating else np.zeros(case.handle.num_vel))
        oracle = case.ref if xfrc is None else case.view(xfrc[i])
        rows.append(case.tau_out(oracle.inverse_dynamics(case.q[i], case.v[i], a_pin, gravity=GRAVITY)[0], i))
    return np.stack(rows)


def test_an_omitted_acceleration_is_a_zero_qacc(case):
    """Omitting the acceleration means zero in the caller's coordinates. At a moving,
    rotated free root a zero qacc is not a zero pin acceleration."""
    h = case.handle
    qpos, qvel = case.qpos(), case.qvel()
    zero = np.zeros_like(qvel)
    for load in (None, case.xfrc):
        kwargs = dict(gravity=GRAVITY, f_ext=load)
        omitted = h.mujoco.inverse_dynamics(qpos, qvel, **kwargs)
        np.testing.assert_array_equal(omitted, h.mujoco.inverse_dynamics(qpos, qvel, zero, **kwargs))
        np.testing.assert_allclose(omitted, _zero_qacc_oracle(case, load), rtol=1e-9, atol=1e-9)
        np.testing.assert_array_equal(h.nonlinear_effects(qpos, qvel, _convention="mujoco", **kwargs), omitted)
        if case.floating:
            # Negative control: a zero pin acceleration is another motion.
            pin_zero = np.stack([case.tau_out(
                (case.ref if load is None else case.view(load[i])).inverse_dynamics(
                    case.q[i], case.v[i], np.zeros(h.num_vel), gravity=GRAVITY)[0], i) for i in range(2)])
            assert np.max(np.abs(pin_zero - omitted)) > 1e-2
    # the derivative defaults follow the same contract
    kwargs = dict(gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco")
    np.testing.assert_array_equal(h.inverse_dynamics_gradient(qpos, qvel, **kwargs),
                                  h.inverse_dynamics_gradient(qpos, qvel, zero, **kwargs))
    if not case.floating:
        np.testing.assert_array_equal(h.mujoco.inverse_dynamics_gradient(qpos, qvel, gravity=GRAVITY),
                                      h.mujoco.inverse_dynamics_gradient(qpos, qvel, zero, gravity=GRAVITY))
        for got, want in zip(h.idsva_so(qpos, qvel, **kwargs), h.idsva_so(qpos, qvel, zero, **kwargs)):
            np.testing.assert_array_equal(got, want)
    # the standard interface: an omitted acceleration is a zero pin acceleration, as before
    np.testing.assert_array_equal(h.inverse_dynamics(case.q, case.v, gravity=GRAVITY),
                                  h.inverse_dynamics(case.q, case.v, np.zeros_like(case.v), gravity=GRAVITY))
    for i in range(2):
        np.testing.assert_allclose(
            h.inverse_dynamics(case.q, case.v, gravity=GRAVITY)[i],
            np.ravel(case.ref.inverse_dynamics(case.q[i], case.v[i], np.zeros(h.num_vel), gravity=GRAVITY)[0]),
            rtol=1e-9, atol=1e-9)


def test_an_omitted_acceleration_is_a_zero_qacc_on_the_kernel_twins(twin_case):
    """The same contract where the MuJoCo kernel twins serve the call, on the numpy,
    jax and torch handles: values, the bias, and every derivative that takes an
    optional acceleration."""
    import jax
    import torch

    case, h = twin_case, twin_case.handle
    assert h._runner.has_inverse_dynamics_mujoco and h._runner.has_inverse_dynamics_gradient_mujoco
    qpos, qvel = case.qpos(), case.qvel()
    zero = np.zeros_like(qvel)
    want = _zero_qacc_oracle(case, None)
    tau = h.mujoco.inverse_dynamics(qpos, qvel, gravity=GRAVITY)
    np.testing.assert_array_equal(tau, h.mujoco.inverse_dynamics(qpos, qvel, zero, gravity=GRAVITY))
    np.testing.assert_allclose(tau, want, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(h.nonlinear_effects(qpos, qvel, gravity=GRAVITY, _convention="mujoco"), want,
                               rtol=1e-9, atol=1e-9)
    # with a load the host path serves the call: the same contract
    loaded = h.mujoco.inverse_dynamics(qpos, qvel, gravity=GRAVITY, f_ext=case.xfrc)
    np.testing.assert_array_equal(loaded, h.mujoco.inverse_dynamics(qpos, qvel, zero, gravity=GRAVITY, f_ext=case.xfrc))
    np.testing.assert_allclose(loaded, _zero_qacc_oracle(case, case.xfrc), rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(
        h.nonlinear_effects(qpos, qvel, gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco"), loaded)
    grad = h.mujoco.inverse_dynamics_gradient(qpos, qvel, gravity=GRAVITY)
    np.testing.assert_array_equal(grad, h.mujoco.inverse_dynamics_gradient(qpos, qvel, zero, gravity=GRAVITY))
    so = h.mujoco.idsva_so(qpos, qvel, gravity=GRAVITY)
    for got, ref in zip(so, h.mujoco.idsva_so(qpos, qvel, zero, gravity=GRAVITY)):
        np.testing.assert_array_equal(got, ref)
    reg = h.mujoco.inverse_dynamics_regressor(qpos, qvel, gravity=GRAVITY)
    np.testing.assert_array_equal(reg, h.mujoco.inverse_dynamics_regressor(qpos, qvel, zero, gravity=GRAVITY))
    # Negative control: the result at a zero pin acceleration differs, value and gradient.
    a_pin_zero = np.stack([case.mc.accel_pin_to_mjx(np.zeros(h.num_vel), case.v[i], case.rotation(i)) for i in range(2)])
    assert np.max(np.abs(h.mujoco.inverse_dynamics(qpos, qvel, a_pin_zero, gravity=GRAVITY) - tau)) > 1e-2
    assert np.max(np.abs(h.mujoco.inverse_dynamics_gradient(qpos, qvel, a_pin_zero, gravity=GRAVITY) - grad)) > 1e-2
    # The gradient default against central differences of the bias along the MuJoCo velocity.
    nv = h.num_vel
    direction, eps = case.rng.normal(size=(2, nv)), 1e-6
    dtau = (h.mujoco.inverse_dynamics(qpos, qvel + eps * direction, gravity=GRAVITY)
            - h.mujoco.inverse_dynamics(qpos, qvel - eps * direction, gravity=GRAVITY)) / (2 * eps)
    np.testing.assert_allclose(np.einsum("bij,bj->bi", grad[:, :, nv:], direction), dtau, rtol=2e-6, atol=2e-6)

    jh = grid_rbd.get_robot(case.name, backend="jax")
    with jax.enable_x64():
        np.testing.assert_allclose(jh.mujoco.inverse_dynamics(qpos, qvel, gravity=GRAVITY), tau, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(jh.mujoco.inverse_dynamics(qpos, qvel, zero, gravity=GRAVITY), tau, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(jh.nonlinear_effects(qpos, qvel, gravity=GRAVITY, _convention="mujoco"), want,
                                   rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(jh.mujoco.inverse_dynamics_gradient(qpos, qvel, gravity=GRAVITY), grad,
                                   rtol=1e-12, atol=1e-12)
        for got, ref in zip(jh.mujoco.idsva_so(qpos, qvel, gravity=GRAVITY), so):
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(jh.mujoco.inverse_dynamics_regressor(qpos, qvel, gravity=GRAVITY), reg,
                                   rtol=1e-12, atol=1e-12)

    th = grid_rbd.get_robot(case.name, backend="torch")
    qp, qv = [torch.as_tensor(x, device="cuda") for x in (qpos, qvel)]
    host = lambda x: x.cpu().numpy()
    np.testing.assert_allclose(host(th.mujoco.inverse_dynamics(qp, qv, gravity=GRAVITY)), tau, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(host(th.mujoco.inverse_dynamics(qp, qv, torch.zeros_like(qv), gravity=GRAVITY)), tau,
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(host(th.nonlinear_effects(qp, qv, gravity=GRAVITY, _convention="mujoco")), want,
                               rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(host(th.mujoco.inverse_dynamics_gradient(qp, qv, gravity=GRAVITY)), grad,
                               rtol=1e-12, atol=1e-12)
    for got, ref in zip(th.mujoco.idsva_so(qp, qv, gravity=GRAVITY), so):
        np.testing.assert_allclose(host(got), ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(host(th.mujoco.inverse_dynamics_regressor(qp, qv, gravity=GRAVITY)), reg,
                               rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("order", [1, 2])
def test_a_caller_owned_buffer_is_validated_before_computing(case, order):
    """A supplied ``out`` follows the native runner's rules on every first- and
    second-order path, the host-composed floating ones included: the compute dtype,
    the flat shape, C-contiguous, writeable. A valid buffer is filled and returned
    as a view."""
    h = case.handle
    nv = h.num_vel
    qpos, qvel, qacc, qfrc = case.qpos(), case.qvel(), case.qacc(), case.qfrc()
    kwargs = dict(gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco")
    if order == 2:
        _check_second_order_buffers(case, kwargs)
        return
    cols = 2 * nv * nv
    calls = {"inverse_dynamics_gradient": lambda out: h.inverse_dynamics_gradient(qpos, qvel, qacc, out=out, **kwargs),
             "forward_dynamics_gradient": lambda out: h.forward_dynamics_gradient(qpos, qvel, qfrc, out=out, **kwargs)}
    read_only = np.zeros((2, cols))
    read_only.flags.writeable = False
    for name, call in calls.items():
        want = call(None)
        sentinel = np.full((2, cols), 7, np.int32)
        with pytest.raises(ValueError, match=name + ": out has the wrong dtype"):
            call(sentinel)
        assert np.all(sentinel == 7)       # refused before anything was written
        with pytest.raises(ValueError, match=name + ": out has the wrong dtype"):
            call(np.zeros((2, cols), np.float32))
        for bad in (np.zeros((2, cols + 1)), np.zeros((1, cols)), np.zeros(2 * cols), np.zeros((2, nv, 2 * nv))):
            with pytest.raises(ValueError, match=name + ": out must have shape"):
                call(bad)
        with pytest.raises(ValueError, match=name + ": out must be C-contiguous and writeable"):
            call(np.zeros((2, 2 * cols))[:, ::2])
        with pytest.raises(ValueError, match=name + ": out must be C-contiguous and writeable"):
            call(read_only)
        with pytest.raises(ValueError, match=name + ": out must be a numpy array"):
            call([[0.0] * cols] * 2)
        out = np.full((2, cols), np.nan)
        mine = call(out)
        assert np.shares_memory(mine, out)
        np.testing.assert_array_equal(mine, want)
        # the buffer holds the result in the raw layout: two column-major NV x NV halves
        np.testing.assert_array_equal(out.reshape(2, 2 * nv, nv).transpose(0, 2, 1), want)


def _check_second_order_buffers(case, kwargs):
    h = case.handle
    nv = h.num_vel
    cols = 4 * nv ** 3
    qpos, qvel, qacc, qfrc = case.qpos(), case.qvel(), case.qacc(), case.qfrc()
    calls = {"idsva_so": lambda out: h.idsva_so(qpos, qvel, qacc, out=out, **kwargs),
             "fdsva_so": lambda out: h.fdsva_so(qpos, qvel, qfrc, out=out, **kwargs)}
    read_only = np.zeros((2, cols))
    read_only.flags.writeable = False
    for name, call in calls.items():
        want = call(None)
        sentinel = np.full((2, cols), 7, np.int32)
        with pytest.raises(ValueError, match=name + ": out has the wrong dtype"):
            call(sentinel)
        assert np.all(sentinel == 7)       # refused before anything was written
        with pytest.raises(ValueError, match=name + ": out has the wrong dtype"):
            call(np.zeros((2, cols), np.float32))
        for bad in (np.zeros((2, cols + 1)), np.zeros((1, cols)), np.zeros(2 * cols), np.zeros((2, 4, nv, nv, nv))):
            with pytest.raises(ValueError, match=name + ": out must have shape"):
                call(bad)
        with pytest.raises(ValueError, match=name + ": out must be C-contiguous and writeable"):
            call(np.zeros((2, 2 * cols))[:, ::2])
        with pytest.raises(ValueError, match=name + ": out must be C-contiguous and writeable"):
            call(read_only)
        with pytest.raises(ValueError, match=name + ": out must be a numpy array"):
            call([[0.0] * cols] * 2)
        out = np.full((2, cols), np.nan)
        mine = call(out)
        # the buffer holds the four tensors one after the other, each in C order
        raw = out.reshape(2, 4, nv, nv, nv)
        for block in range(4):
            assert np.shares_memory(mine[block], out)
            np.testing.assert_array_equal(mine[block], want[block])
            np.testing.assert_array_equal(raw[:, block], want[block])


def test_world_rows_convert_to_link_wrenches_on_the_gpu(case):
    from RBDReference.equivalents.mujoco_wrench import xfrc_to_link_wrench
    h = case.handle
    want = np.stack([xfrc_to_link_wrench(case.ref, case.q[i], case.xfrc[i]) for i in range(2)])
    got = h.xfrc_to_link_wrench(case.q, case.xfrc)
    assert got.shape == (2, h.num_bodies, 6)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    # The MuJoCo interface reads its own quaternion order.
    np.testing.assert_allclose(h.mujoco._h.xfrc_to_link_wrench(case.qpos(), case.xfrc, _convention="mujoco"),
                               want, rtol=1e-12, atol=1e-12)
    # The jax and torch handles convert on the device (the same kernel on their own
    # buffers), in the same two conventions.
    import jax
    import torch
    with jax.enable_x64():
        jh = grid_rbd.get_robot(case.name, backend="jax")
        np.testing.assert_array_equal(np.asarray(jh.xfrc_to_link_wrench(case.q, case.xfrc)), got)
        np.testing.assert_allclose(np.asarray(jh.xfrc_to_link_wrench(case.qpos(), case.xfrc, _convention="mujoco")),
                                   want, rtol=1e-12, atol=1e-12)
    th = grid_rbd.get_robot(case.name, backend="torch")
    on_device = lambda x: torch.as_tensor(np.asarray(x), device="cuda")
    np.testing.assert_array_equal(th.xfrc_to_link_wrench(on_device(case.q), on_device(case.xfrc)).cpu().numpy(), got)
    np.testing.assert_allclose(
        th.xfrc_to_link_wrench(on_device(case.qpos()), on_device(case.xfrc), _convention="mujoco").cpu().numpy(),
        want, rtol=1e-12, atol=1e-12)
    # The layouts differ by more than a reordering of the six entries.
    swapped = np.concatenate((case.xfrc[..., 3:], case.xfrc[..., :3]), axis=-1)
    assert np.max(np.abs(got - swapped)) > 1e-2
    # The buffer is clean afterwards: an unloaded call sees no load.
    free = h.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY)
    h.xfrc_to_link_wrench(case.q, case.xfrc)
    np.testing.assert_array_equal(h.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY), free)


def test_value_methods_apply_a_world_fixed_wrench(case):
    h, view = case.handle, case.view
    qpos, qvel, qacc, qfrc = case.qpos(), case.qvel(), case.qacc(), case.qfrc()
    free_tau = h.mujoco.inverse_dynamics(qpos, qvel, qacc, gravity=GRAVITY)
    free_acc = h.mujoco.forward_dynamics(qpos, qvel, qfrc, gravity=GRAVITY)

    for label, load in (("per row", case.xfrc), ("shared", case.xfrc[1]), ("none", None)):
        rows = None if load is None else np.broadcast_to(load, case.xfrc.shape)
        tau = h.mujoco.inverse_dynamics(qpos, qvel, qacc, gravity=GRAVITY, f_ext=load)
        fd = h.mujoco.forward_dynamics(qpos, qvel, qfrc, gravity=GRAVITY, f_ext=load)
        aba = h.mujoco.aba(qpos, qvel, qfrc, gravity=GRAVITY, f_ext=load)
        if load is None:
            # no load after loaded calls: nothing is left in the force buffer
            np.testing.assert_array_equal(tau, free_tau)
            np.testing.assert_array_equal(fd, free_acc)
            continue
        for i in range(2):
            oracle = view(rows[i])
            want_tau = case.tau_out(oracle.inverse_dynamics(case.q[i], case.v[i], case.a[i], gravity=GRAVITY)[0], i)
            want_fd = case.acc_out(oracle.forward_dynamics(case.q[i], case.v[i], case.u[i], gravity=GRAVITY), i)
            want_aba = case.acc_out(oracle.aba(case.q[i], case.v[i], case.u[i], gravity=GRAVITY), i)
            np.testing.assert_allclose(tau[i], want_tau, rtol=1e-9, atol=1e-9, err_msg=label)
            np.testing.assert_allclose(fd[i], want_fd, rtol=1e-9, atol=1e-9, err_msg=label)
            np.testing.assert_allclose(aba[i], want_aba, rtol=1e-9, atol=1e-9, err_msg=label)
        assert np.max(np.abs(tau - free_tau)) > 1e-2
        # Negative control: the same numbers read as link-frame wrenches give another answer.
        link = h.mujoco.inverse_dynamics(qpos, qvel, qacc, gravity=GRAVITY, f_ext=load,
                                         wrench_convention="grid_link_origin")
        assert np.max(np.abs(link - tau)) > 1e-2

    if not case.floating:
        bias = h.mujoco.inverse_dynamics(qpos, qvel, np.zeros_like(qvel), gravity=GRAVITY, f_ext=case.xfrc)
        h.output_convention = "mujoco"
        try:
            np.testing.assert_array_equal(
                h.nonlinear_effects(qpos, qvel, gravity=GRAVITY, f_ext=case.xfrc), bias)
            np.testing.assert_array_equal(
                h.inverse_dynamics(qpos, qvel, np.zeros_like(qvel), gravity=GRAVITY, f_ext=case.xfrc), bias)
        finally:
            h.output_convention = "pinocchio"


def test_link_origin_selector_keeps_the_standard_layout(case):
    """``grid_link_origin`` on the MuJoCo interface is the standard interface's f_ext,
    bit for bit on a fixed base (where the two conventions share coordinates)."""
    h = case.handle
    link = case.rng.normal(size=(2, h.num_bodies, 6))
    qpos, qvel, qacc, qfrc = case.qpos(), case.qvel(), case.qacc(), case.qfrc()
    kwargs = dict(gravity=GRAVITY, f_ext=link)
    got = h.mujoco.inverse_dynamics(qpos, qvel, qacc, wrench_convention="grid_link_origin", **kwargs)
    acc = h.mujoco.forward_dynamics(qpos, qvel, qfrc, wrench_convention="grid_link_origin", **kwargs)
    if case.floating:
        want = np.stack([case.tau_out(case.ref.inverse_dynamics(
            case.q[i], case.v[i], case.a[i], gravity=GRAVITY, f_ext=link[i])[0], i) for i in range(2)])
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
    else:
        np.testing.assert_array_equal(got, h.inverse_dynamics(case.q, case.v, case.a, **kwargs))
        np.testing.assert_array_equal(acc, h.forward_dynamics(case.q, case.v, case.u, **kwargs))
        np.testing.assert_array_equal(
            h.inverse_dynamics(case.q, case.v, case.a, wrench_convention="grid_link_origin", **kwargs),
            h.inverse_dynamics(case.q, case.v, case.a, **kwargs))


def test_selector_is_validated(case):
    h = case.handle
    args = (case.q, case.v, case.a)
    with pytest.raises(ValueError, match="wrench_convention must be one of"):
        h.mujoco.inverse_dynamics(case.qpos(), case.qvel(), case.qacc(), f_ext=case.xfrc, wrench_convention="world")
    # The standard interface does not take a world-fixed force.
    with pytest.raises(ValueError, match="belongs to the MuJoCo interfaces"):
        h.inverse_dynamics(*args, f_ext=case.xfrc, wrench_convention="mujoco_world_com")
    with pytest.raises(ValueError, match="f_ext"):
        h.mujoco.inverse_dynamics(case.qpos(), case.qvel(), case.qacc(), f_ext=np.zeros((2, 5)))


SCHEMES = ["euler", "semi_implicit_euler", "midpoint", "trapezoidal", "rk4"]
SINGLE_STAGE = ("euler", "semi_implicit_euler", "constant_acceleration")


def _check_floating_step(case, scheme, dt):
    """The MuJoCo free-joint step is defined for the two single-stage Euler schemes.
    They evaluate the dynamics once, at the initial configuration, so the world rows
    are converted there; the MuJoCo velocity and position steps follow."""
    h, mc = case.handle, case.mc
    nq = h.num_joints
    qpos, qvel, qfrc = case.qpos(), case.qvel(), case.qfrc()
    state = np.concatenate((qpos, qvel), axis=1)
    args = dict(integrator_type=scheme, gravity=GRAVITY)
    if scheme not in ("euler", "semi_implicit_euler"):
        with pytest.raises(NotImplementedError, match="integrator under the MuJoCo convention on a floating base"):
            h.mujoco.integrator(qpos, qvel, qfrc, dt, **args, f_ext=case.xfrc)
        with pytest.raises(NotImplementedError, match="plant_step under the MuJoCo convention on a floating base"):
            h.mujoco.plant_step(state, qfrc, dt, **args, f_ext=case.xfrc)
        return

    def mujoco_step(reference, i):
        # the reference's MuJoCo step: pin step for the quaternion and the joints, the
        # velocity stepped with the MuJoCo-frame acceleration, the base position added globally
        x = np.asarray(reference.integrator(case.q[i], case.v[i], case.u[i], dt, scheme, gravity=GRAVITY), float)
        q_next = mc.q_pin_to_mjx(x[:nq])
        acc = case.acc_out(reference.forward_dynamics(case.q[i], case.v[i], case.u[i], gravity=GRAVITY), i)
        v_next = qvel[i] + dt * acc
        q_next[:3] = qpos[i, :3] + dt * (qvel[i, :3] if scheme == "euler" else v_next[:3])
        return np.concatenate((q_next, v_next))

    free = np.stack([mujoco_step(case.ref, i) for i in range(2)])
    for label, load in (("per row", case.xfrc), ("shared", case.xfrc[0])):
        rows = np.broadcast_to(load, case.xfrc.shape)
        want = np.stack([mujoco_step(case.view(rows[i]), i) for i in range(2)])
        got = h.mujoco.integrator(qpos, qvel, qfrc, dt, **args, f_ext=load)
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, err_msg=label)
        np.testing.assert_array_equal(h.mujoco.plant_step(state, qfrc, dt, **args, f_ext=load), got)
        assert np.max(np.abs(got - free)) > 1e-3
        # Negative control: the same rows read as link-frame wrenches move the joints
        # differently (joint velocities are the same coordinates in both conventions).
        link = h.integrator(case.q, case.v, case.u, dt, **args, f_ext=rows)
        assert np.max(np.abs(link[:, nq + 6:] - got[:, nq + 6:])) > 1e-3
    # A link-frame load is still not accepted in MuJoCo coordinates on a floating base.
    with pytest.raises(NotImplementedError, match="f_ext"):
        h.mujoco.integrator(qpos, qvel, qfrc, dt, **args, f_ext=case.xfrc, wrench_convention="grid_link_origin")


@pytest.mark.parametrize("scheme", SCHEMES)
def test_integrators_convert_the_wrench_at_every_stage(case, scheme):
    """A force fixed in the world keeps its direction while the links turn, so a
    multistage scheme must convert it at each stage configuration."""
    h = case.handle
    dt = 0.05
    if case.floating:
        _check_floating_step(case, scheme, dt)
        return
    # a fast arm under transverse world forces
    v = 4.0 * case.v
    xfrc = np.zeros_like(case.xfrc)
    xfrc[..., :3] = 6.0 * case.xfrc[..., :3]
    args = dict(integrator_type=scheme, gravity=GRAVITY)
    qpos = case.qpos()
    free = h.mujoco.integrator(qpos, v, case.u, dt, **args)
    for label, load in (("per row", xfrc), ("shared", xfrc[0]), ("none", None)):
        got = h.mujoco.integrator(qpos, v, case.u, dt, **args, f_ext=load)
        if load is None:
            np.testing.assert_array_equal(got, free)
            continue
        rows = np.broadcast_to(load, xfrc.shape)
        # the returned state is in MuJoCo's order as well
        want = case.state_to_mujoco(np.stack([
            case.view(rows[i]).integrator(case.q[i], v[i], case.u[i], dt, scheme, gravity=GRAVITY)
            for i in range(2)]))
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, err_msg=label)
        state = np.concatenate((qpos, v), axis=1)
        np.testing.assert_allclose(h.mujoco.plant_step(state, case.u, dt, **args, f_ext=load), want,
                                   rtol=1e-9, atol=1e-9, err_msg=label)
        assert np.max(np.abs(got - free)) > 1e-3
        # Negative control: converting once at the initial configuration holds the
        # force fixed in the link instead.
        once = case.state_to_mujoco(
            h.integrator(case.q, v, case.u, dt, **args, f_ext=h.xfrc_to_link_wrench(case.q, rows)))
        np.testing.assert_array_equal(
            once, h.mujoco.integrator(qpos, v, case.u, dt, **args, f_ext=h.xfrc_to_link_wrench(case.q, rows),
                                      wrench_convention="grid_link_origin"))
        gap = np.max(np.abs(once - got))
        if scheme in ("euler", "semi_implicit_euler"):
            # one dynamics evaluation, at the initial configuration: the two agree
            assert gap < 1e-9
        else:
            assert gap > 1e-4, gap


def _check_floating_first_order(case):
    """MuJoCo coordinates on a floating base: a derivative in qpos holds qvel, qacc (or
    the applied generalized force) fixed in MuJoCo coordinates and the load fixed in the world."""
    h, mc = case.handle, case.mc
    nv = h.num_vel
    qpos, qvel, qacc, qfrc = case.qpos(), case.qvel(), case.qacc(), case.qfrc()
    kwargs = dict(gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco")
    id_grad = h.inverse_dynamics_gradient(qpos, qvel, qacc, **kwargs)
    fd_grad = h.forward_dynamics_gradient(qpos, qvel, qfrc, **kwargs)
    assert id_grad.shape == fd_grad.shape == (2, nv, 2 * nv)
    link = h.xfrc_to_link_wrench(case.q, case.xfrc)
    id_link = h.inverse_dynamics_gradient(case.q, case.v, case.a, gravity=GRAVITY, f_ext=link)
    fd_link = h.forward_dynamics_gradient(case.q, case.v, case.u, gravity=GRAVITY, f_ext=link)
    for i in range(2):
        q, v, a, u, R = case.q[i], case.v[i], case.a[i], case.u[i], case.rotation(i)
        oracle = case.view(case.xfrc[i])
        M, Minv = np.asarray(case.ref.crba(q)), np.asarray(case.ref.minv(q))
        tau = np.ravel(oracle.inverse_dynamics(q, v, a, gravity=GRAVITY)[0])
        acc = np.ravel(oracle.forward_dynamics(q, v, u, gravity=GRAVITY))
        pin_id = np.asarray(oracle.inverse_dynamics_gradient(q, v, a, gravity=GRAVITY))
        pin_fd = oracle.forward_dynamics_gradient(q, v, u, gravity=GRAVITY)
        want_id = np.hstack(mc.id_gradient_pin_to_mjx(pin_id[:, :nv], pin_id[:, nv:], M, tau, v, a, R))
        want_fd = np.hstack(mc.fd_gradient_pin_to_mjx(np.asarray(pin_fd[0]), np.asarray(pin_fd[1]), Minv, acc, v, u, R))
        np.testing.assert_allclose(id_grad[i], want_id, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(fd_grad[i], want_fd, rtol=1e-9, atol=1e-9)
        # Negative control: the link-constant pin gradients through the same coordinate
        # change miss the configuration block.
        ctl_id = mc.id_gradient_pin_to_mjx(id_link[i][:, :nv], id_link[i][:, nv:], M, tau, v, a, R)[0]
        ctl_fd = mc.fd_gradient_pin_to_mjx(fd_link[i][:, :nv], fd_link[i][:, nv:], Minv, acc, v, u, R)[0]
        assert np.max(np.abs(ctl_id - id_grad[i][:, :nv])) > 1e-2
        assert np.max(np.abs(ctl_fd - fd_grad[i][:, :nv])) > 1e-2

    # The library's own MuJoCo-coordinate values, differenced along the MuJoCo retract
    # (global base translation) and along a velocity direction.
    direction = case.rng.normal(size=(2, 2 * nv))
    eps = 1e-6
    value = dict(gravity=GRAVITY, f_ext=case.xfrc)

    def moved(sign):
        pos = np.stack([mc.q_pin_to_mjx(mc.mjx_retract(case.q[i], sign * eps * direction[i, :nv], case.ref))
                        for i in range(2)])
        vel = qvel + sign * eps * direction[:, nv:]
        return (h.mujoco.inverse_dynamics(pos, vel, qacc, **value), h.mujoco.forward_dynamics(pos, vel, qfrc, **value))

    (tau_p, acc_p), (tau_m, acc_m) = moved(1), moved(-1)
    np.testing.assert_allclose(np.einsum("bij,bj->bi", id_grad, direction), (tau_p - tau_m) / (2 * eps),
                               rtol=2e-6, atol=2e-6)
    scale = max(1.0, np.max(np.abs(fd_grad)))
    np.testing.assert_allclose(np.einsum("bij,bj->bi", fd_grad, direction), (acc_p - acc_m) / (2 * eps),
                               rtol=2e-6, atol=2e-6 * scale)
    # The caller-owned output path.
    out = np.zeros((2, 2 * nv * nv))
    mine = h.inverse_dynamics_gradient(qpos, qvel, qacc, out=out, **kwargs)
    np.testing.assert_array_equal(mine, id_grad)
    assert np.shares_memory(mine, out)
    # An omitted acceleration is a zero qacc; MuJoCo coordinates take no link-frame load.
    np.testing.assert_array_equal(h.inverse_dynamics_gradient(qpos, qvel, **kwargs),
                                  h.inverse_dynamics_gradient(qpos, qvel, np.zeros_like(qvel), **kwargs))
    with pytest.raises(NotImplementedError, match="f_ext"):
        h.inverse_dynamics_gradient(qpos, qvel, qacc, gravity=GRAVITY, f_ext=case.xfrc,
                                    wrench_convention="grid_link_origin", _convention="mujoco")
    with pytest.raises(NotImplementedError, match="f_ext"):
        h.forward_dynamics_gradient(qpos, qvel, qfrc, gravity=GRAVITY, f_ext=case.xfrc,
                                    wrench_convention="grid_link_origin", _convention="mujoco")


def test_first_order_under_a_world_fixed_wrench(case):
    """A force fixed in the world turns in the link frame as the robot moves, so the
    configuration blocks gain the derivative of the conversion; the velocity blocks do not."""
    h = case.handle
    nv = h.num_vel
    if case.floating:
        _check_floating_first_order(case)
        return
    qpos = case.qpos()
    free = h.inverse_dynamics_gradient(case.q, case.v, case.a, gravity=GRAVITY)
    for label, load in (("per row", case.xfrc), ("shared", case.xfrc[1])):
        rows = np.broadcast_to(load, case.xfrc.shape)
        kwargs = dict(gravity=GRAVITY, f_ext=load, _convention="mujoco")
        id_grad = h.inverse_dynamics_gradient(qpos, case.v, case.a, **kwargs)
        fd_grad = h.forward_dynamics_gradient(qpos, case.v, case.u, **kwargs)
        # The MuJoCo view forwards the load on its derivative methods too.
        np.testing.assert_array_equal(
            h.mujoco.inverse_dynamics_gradient(qpos, case.v, case.a, gravity=GRAVITY, f_ext=load), id_grad)
        np.testing.assert_array_equal(
            h.mujoco.forward_dynamics_gradient(qpos, case.v, case.u, gravity=GRAVITY, f_ext=load), fd_grad)
        for i in range(2):
            oracle = case.view(rows[i])
            want_id = np.asarray(oracle.inverse_dynamics_gradient(case.q[i], case.v[i], case.a[i], gravity=GRAVITY))
            want_fd = np.hstack(oracle.forward_dynamics_gradient(case.q[i], case.v[i], case.u[i], gravity=GRAVITY))
            np.testing.assert_allclose(id_grad[i], want_id, rtol=1e-9, atol=1e-9, err_msg=label)
            np.testing.assert_allclose(fd_grad[i], want_fd, rtol=1e-9, atol=1e-9, err_msg=label)
        # Negative control: the link-constant gradient at the converted wrench misses
        # the configuration block and agrees on the velocity block.
        link = h.xfrc_to_link_wrench(case.q, rows)
        id_link = h.inverse_dynamics_gradient(case.q, case.v, case.a, gravity=GRAVITY, f_ext=link)
        fd_link = h.forward_dynamics_gradient(case.q, case.v, case.u, gravity=GRAVITY, f_ext=link)
        assert np.max(np.abs(id_link[:, :, :nv] - id_grad[:, :, :nv])) > 1e-2
        assert np.max(np.abs(fd_link[:, :, :nv] - fd_grad[:, :, :nv])) > 1e-2
        np.testing.assert_allclose(id_link[:, :, nv:], id_grad[:, :, nv:], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(fd_link[:, :, nv:], fd_grad[:, :, nv:])
        # The explicit term (taken against the unloaded gradient), and the caller-owned output path.
        np.testing.assert_allclose(free[:, :, :nv] - id_grad[:, :, :nv], h.world_wrench_gradient(case.q, rows),
                                   rtol=1e-12, atol=1e-12)
        out = np.zeros((2, 2 * nv * nv))
        np.testing.assert_array_equal(h.inverse_dynamics_gradient(qpos, case.v, case.a, out=out, **kwargs), id_grad)

    # The library's own values, differenced along a tangent direction with the load fixed in the world.
    direction = case.rng.normal(size=(2, nv))
    eps = 1e-6
    step = lambda sign: case.to_mujoco([case.ref.integrate(case.q[i], sign * eps * direction[i]) for i in range(2)])
    kwargs = dict(gravity=GRAVITY, f_ext=case.xfrc)
    id_grad = h.inverse_dynamics_gradient(qpos, case.v, case.a, _convention="mujoco", **kwargs)
    fd_grad = h.forward_dynamics_gradient(qpos, case.v, case.u, _convention="mujoco", **kwargs)
    dtau = (h.mujoco.inverse_dynamics(step(1), case.v, case.a, **kwargs)
            - h.mujoco.inverse_dynamics(step(-1), case.v, case.a, **kwargs)) / (2 * eps)
    dacc = (h.mujoco.forward_dynamics(step(1), case.v, case.u, **kwargs)
            - h.mujoco.forward_dynamics(step(-1), case.v, case.u, **kwargs)) / (2 * eps)
    np.testing.assert_allclose(np.einsum("bij,bj->bi", id_grad[:, :, :nv], direction), dtau, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(np.einsum("bij,bj->bi", fd_grad[:, :, :nv], direction), dacc, rtol=2e-6, atol=2e-6)
    # No load after loaded calls.
    np.testing.assert_array_equal(
        h.inverse_dynamics_gradient(qpos, case.v, case.a, gravity=GRAVITY, _convention="mujoco"), free)


def _floating_inputs(case, i, qpos, qvel, qacc=None, qfrc=None):
    """Pin inputs of row ``i`` for MuJoCo-coordinate inputs, through the reference."""
    mc = case.mc
    q = mc.q_mjx_to_pin(qpos[i])
    R = mc.base_rotation(q)
    v = mc.v_mjx_to_pin(qvel[i], R)
    a = None if qacc is None else mc.accel_mjx_to_pin(qacc[i], v, R)
    u = None if qfrc is None else mc.force_mjx_to_pin(qfrc[i], R)
    return q, v, a, u, R


def _floating_second_order_oracle(case, oracle, i, link=None):
    """The reference's pin tensors and first-order gradients under ``oracle`` (the
    world-fixed view, or the reference itself with a link-frame load), put through
    the reference's pin-to-MuJoCo second-order transforms."""
    mc, nv = case.mc, case.handle.num_vel
    q, v, a, u, R = case.q[i], case.v[i], case.a[i], case.u[i], case.rotation(i)
    load = {} if link is None else dict(f_ext=link)
    M, Minv = np.asarray(case.ref.crba(q)), np.asarray(case.ref.minv(q))
    tau = np.ravel(oracle.inverse_dynamics(q, v, a, gravity=GRAVITY, **load)[0])
    acc = np.ravel(oracle.forward_dynamics(q, v, u, gravity=GRAVITY, **load))
    id_grad = np.asarray(oracle.inverse_dynamics_gradient(q, v, a, gravity=GRAVITY, **load))
    fd_grad = oracle.forward_dynamics_gradient(q, v, u, gravity=GRAVITY, **load)
    id_so = mc.second_order_id_pin_to_mjx(
        tuple(np.asarray(t) for t in oracle.idsva_so(q, v, a, gravity=GRAVITY, **load)),
        id_grad[:, :nv], id_grad[:, nv:], M, tau, v, a, R)
    fd_so = mc.second_order_fd_pin_to_mjx(
        tuple(np.asarray(t) for t in oracle.fdsva_so(q, v, u, gravity=GRAVITY, **load)),
        np.asarray(fd_grad[0]), np.asarray(fd_grad[1]), Minv, acc, v, u, R)
    return id_so, fd_so


def _check_floating_second_order(case):
    """MuJoCo coordinates on a floating base: the second derivatives hold qvel, qacc
    (or the applied generalized force) fixed in MuJoCo coordinates and the load fixed
    in the world. The base-rotation directions turn the pin inputs, so every tensor
    sees the load there, not only the configuration block."""
    from RBDReference.equivalents.mujoco_wrench import xfrc_to_link_wrench
    h, mc = case.handle, case.mc
    nv = h.num_vel
    qpos, qvel, qacc, qfrc = case.qpos(), case.qvel(), case.qacc(), case.qfrc()
    for label, load in (("per row", case.xfrc), ("shared", case.xfrc[1])):
        rows = np.broadcast_to(load, case.xfrc.shape)
        kwargs = dict(gravity=GRAVITY, f_ext=load, _convention="mujoco")
        got_id = h.idsva_so(qpos, qvel, qacc, **kwargs)
        got_fd = h.fdsva_so(qpos, qvel, qfrc, **kwargs)
        # The MuJoCo view forwards the load on its second-order methods.
        for mine, got in zip(h.mujoco.idsva_so(qpos, qvel, qacc, gravity=GRAVITY, f_ext=load), got_id):
            np.testing.assert_array_equal(mine, got)
        for i in range(2):
            want_id, want_fd = _floating_second_order_oracle(case, case.view(rows[i]), i)
            # Negative control: the link-constant tensors at the converted wrench,
            # through the same coordinate change.
            ctl_id, ctl_fd = _floating_second_order_oracle(
                case, case.ref, i, link=xfrc_to_link_wrench(case.ref, case.q[i], rows[i]))
            for block in range(4):
                assert got_id[block].shape == got_fd[block].shape == (2, nv, nv, nv)
                np.testing.assert_allclose(got_id[block][i], want_id[block], rtol=1e-9, atol=1e-9,
                                           err_msg=f"{label} idsva_so block {block}")
                np.testing.assert_allclose(got_fd[block][i], want_fd[block], rtol=1e-9, atol=1e-9,
                                           err_msg=f"{label} fdsva_so block {block}")
            assert np.max(np.abs(ctl_id[0] - got_id[0][i])) > 1e-2
            assert np.max(np.abs(ctl_fd[0] - got_fd[0][i])) > 1e-2
            # The configuration block is not symmetric in its two configuration indices here.
            assert np.max(np.abs(got_id[0][i] - got_id[0][i].transpose(0, 2, 1))) > 1e-2

    # The library's own MuJoCo first-order gradients, differenced along the MuJoCo
    # retract, a velocity direction and an applied-force direction.
    kwargs = dict(gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco")
    id_so = h.idsva_so(qpos, qvel, qacc, **kwargs)
    fd_so = h.fdsva_so(qpos, qvel, qfrc, **kwargs)
    direction = case.rng.normal(size=(2, nv))
    eps = 1e-6
    moved = lambda sign: np.stack([mc.q_pin_to_mjx(mc.mjx_retract(case.q[i], sign * eps * direction[i], case.ref))
                                   for i in range(2)])
    central = lambda fn: (fn(1) - fn(-1)) / (2 * eps)
    id_q = central(lambda s: h.inverse_dynamics_gradient(moved(s), qvel, qacc, **kwargs))
    id_v = central(lambda s: h.inverse_dynamics_gradient(qpos, qvel + s * eps * direction, qacc, **kwargs))
    fd_q = central(lambda s: h.forward_dynamics_gradient(moved(s), qvel, qfrc, **kwargs))
    fd_v = central(lambda s: h.forward_dynamics_gradient(qpos, qvel + s * eps * direction, qfrc, **kwargs))
    fd_u = central(lambda s: h.forward_dynamics_gradient(qpos, qvel, qfrc + s * eps * direction, **kwargs))
    along = lambda block: np.einsum("bijk,bk->bij", block, direction)
    scale = max(1.0, np.max(np.abs(fd_q)))
    np.testing.assert_allclose(along(id_so[0]), id_q[:, :, :nv], rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(along(id_so[1]), id_q[:, :, nv:], rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(along(id_so[2]), id_v[:, :, nv:], rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(along(fd_so[0]), fd_q[:, :, :nv], rtol=2e-6, atol=2e-6 * scale)
    np.testing.assert_allclose(along(fd_so[1]), fd_q[:, :, nv:], rtol=2e-6, atol=2e-6 * scale)
    np.testing.assert_allclose(along(fd_so[2]), fd_v[:, :, nv:], rtol=2e-6, atol=2e-6 * scale)
    # The last block is [output, force, configuration]: the applied-force direction
    # contracts its middle index and leaves the configuration columns of the gradient.
    np.testing.assert_allclose(np.einsum("bijk,bj->bik", fd_so[3], direction), fd_u[:, :, :nv],
                               rtol=2e-6, atol=2e-6 * scale)
    # The same block read the other way: the acceleration per unit applied force (the
    # MuJoCo inverse mass matrix), differenced along the retract.
    response = lambda pos: np.stack([
        (h.forward_dynamics(pos, qvel, qfrc + np.eye(nv)[j], **kwargs) - h.forward_dynamics(pos, qvel, qfrc, **kwargs))
        for j in range(nv)], axis=2)
    np.testing.assert_allclose(along(fd_so[3]), central(lambda s: response(moved(s))), rtol=2e-6, atol=2e-6 * scale)
    # The layout is at stake, not only the values: the block is far from symmetric here.
    assert np.max(np.abs(fd_so[3] - fd_so[3].transpose(0, 1, 3, 2))) > 1e-2
    # dM/dq is the derivative of the applied-force block of the inverse-dynamics
    # gradient in qacc, which is the MuJoCo mass matrix: difference it along the retract.
    mass = lambda pos: np.stack([
        (h.inverse_dynamics(pos, qvel, qacc + np.eye(nv)[j], **kwargs) - h.inverse_dynamics(pos, qvel, qacc, **kwargs))
        for j in range(nv)], axis=2)
    np.testing.assert_allclose(along(id_so[3]), central(lambda s: mass(moved(s))), rtol=2e-6, atol=2e-6)
    # An omitted acceleration is a zero qacc; MuJoCo coordinates take no link-frame load.
    for got, want in zip(h.idsva_so(qpos, qvel, **kwargs), h.idsva_so(qpos, qvel, np.zeros_like(qvel), **kwargs)):
        np.testing.assert_array_equal(got, want)
    for name, args in (("idsva_so", (qpos, qvel, qacc)), ("fdsva_so", (qpos, qvel, qfrc))):
        with pytest.raises(NotImplementedError, match="f_ext"):
            getattr(h, name)(*args, gravity=GRAVITY, f_ext=case.xfrc, wrench_convention="grid_link_origin",
                             _convention="mujoco")


def test_second_order_under_a_world_fixed_wrench(case):
    """Only the configuration block of second-order inverse dynamics sees how the force
    is held: it loses H, the second derivative of the applied generalized force. Forward
    dynamics follows through the implicit relation M qdd + bias = u."""
    h = case.handle
    nv = h.num_vel
    if case.floating:
        _check_floating_second_order(case)
        return
    qpos = case.qpos()
    free = h.idsva_so(case.q, case.v, case.a, gravity=GRAVITY)
    for label, load in (("per row", case.xfrc), ("shared", case.xfrc[1])):
        rows = np.broadcast_to(load, case.xfrc.shape)
        kwargs = dict(gravity=GRAVITY, f_ext=load, _convention="mujoco")
        got_id = h.idsva_so(qpos, case.v, case.a, **kwargs)
        got_fd = h.fdsva_so(qpos, case.v, case.u, **kwargs)
        for i in range(2):
            oracle = case.view(rows[i])
            want_id = oracle.idsva_so(case.q[i], case.v[i], case.a[i], gravity=GRAVITY)
            want_fd = oracle.fdsva_so(case.q[i], case.v[i], case.u[i], gravity=GRAVITY)
            for block in range(4):
                np.testing.assert_allclose(got_id[block][i], want_id[block], rtol=1e-9, atol=1e-9,
                                           err_msg=f"{label} idsva_so block {block}")
                np.testing.assert_allclose(got_fd[block][i], want_fd[block], rtol=1e-9, atol=1e-9,
                                           err_msg=f"{label} fdsva_so block {block}")
        # Negative control: the link-constant result at the converted wrench misses the
        # configuration block and agrees on the other three.
        link = h.xfrc_to_link_wrench(case.q, rows)
        id_link = h.idsva_so(case.q, case.v, case.a, gravity=GRAVITY, f_ext=link)
        fd_link = h.fdsva_so(case.q, case.v, case.u, gravity=GRAVITY, f_ext=link)
        assert np.max(np.abs(id_link[0] - got_id[0])) > 1e-2
        assert np.max(np.abs(fd_link[0] - got_fd[0])) > 1e-2
        for block in range(1, 4):
            np.testing.assert_allclose(id_link[block], got_id[block], rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(fd_link[block], got_fd[block])
        # The explicit term, and the caller-owned output path.
        np.testing.assert_allclose(free[0] - got_id[0], h.world_wrench_hessian(case.q, rows), rtol=1e-12, atol=1e-12)
        out = np.zeros((2, 4 * nv ** 3))
        for got, mine in zip(got_id, h.idsva_so(qpos, case.v, case.a, out=out, **kwargs)):
            np.testing.assert_array_equal(mine, got)
            assert np.shares_memory(mine, out)
        for got, mine in zip(got_fd, h.fdsva_so(qpos, case.v, case.u, out=out, **kwargs)):
            np.testing.assert_array_equal(mine, got)
            assert np.shares_memory(mine, out)

    # The library's own first-order blocks, differenced along a tangent direction with
    # the load fixed in the world.
    direction = case.rng.normal(size=(2, nv))
    eps = 1e-6
    step = lambda sign: case.to_mujoco([case.ref.integrate(case.q[i], sign * eps * direction[i]) for i in range(2)])
    kwargs = dict(gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco")
    id_so = h.idsva_so(qpos, case.v, case.a, **kwargs)
    fd_so = h.fdsva_so(qpos, case.v, case.u, **kwargs)
    d_id = (h.inverse_dynamics_gradient(step(1), case.v, case.a, **kwargs)
            - h.inverse_dynamics_gradient(step(-1), case.v, case.a, **kwargs))[:, :, :nv] / (2 * eps)
    d_fd = (h.forward_dynamics_gradient(step(1), case.v, case.u, **kwargs)
            - h.forward_dynamics_gradient(step(-1), case.v, case.u, **kwargs))[:, :, :nv] / (2 * eps)
    scale = max(1.0, np.max(np.abs(d_fd)))
    np.testing.assert_allclose(np.einsum("bijk,bk->bij", id_so[0], direction), d_id, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(np.einsum("bijk,bk->bij", fd_so[0], direction), d_fd, rtol=2e-6, atol=2e-6 * scale)
    # No load after loaded calls.
    for got, want in zip(h.idsva_so(qpos, case.v, case.a, gravity=GRAVITY, _convention="mujoco"), free):
        np.testing.assert_array_equal(got, want)


def _floating_step_oracle(case, oracle, i, dt, scheme, link=None):
    """The reference's MuJoCo step Jacobian and step Hessian of row ``i`` under
    ``oracle``: its pin results through the reference's pin-to-MuJoCo step transforms."""
    mc = case.mc
    q, v, u, R = case.q[i], case.v[i], case.u[i], case.rotation(i)
    load = dict(gravity=GRAVITY) if link is None else dict(gravity=GRAVITY, f_ext=link)
    acc = np.ravel(oracle.forward_dynamics(q, v, u, **load))
    grad = np.asarray(oracle.integrator_gradient(q, v, u, dt, scheme, **load))
    hess = np.asarray(oracle.plant_step_hessian(q, v, u, dt, scheme, **load))
    Minv = np.asarray(case.ref.minv(q))
    return (mc.integrator_gradient_pin_to_mjx(grad, Minv, acc, v, u, R, dt, scheme),
            mc.integrator_hessian_pin_to_mjx(hess, grad, acc, v, u, R, dt, scheme))


def _check_floating_step_derivatives(case, scheme, dt, *, hessian):
    """The MuJoCo free-joint step of a floating base under a world-fixed load: its
    Jacobian (``hessian=False``) or its Hessian, for Euler and semi-implicit Euler."""
    from RBDReference.equivalents.mujoco_wrench import xfrc_to_link_wrench
    h, mc = case.handle, case.mc
    nq, nv = h.num_joints, h.num_vel
    qpos, qvel, qfrc = case.qpos(), case.qvel(), case.qfrc()
    state = np.concatenate((qpos, qvel), axis=1)
    args = dict(integrator_type=scheme, gravity=GRAVITY)
    world = dict(args, f_ext=case.xfrc, _convention="mujoco")
    gradient = lambda pos, vel, frc, **kw: h.integrator_gradient(pos, vel, frc, dt, **kw)
    if scheme not in ("euler", "semi_implicit_euler"):
        if hessian:
            with pytest.raises(NotImplementedError, match="plant_step_hessian under the MuJoCo convention on a floating base"):
                h.plant_step_hessian(state, qfrc, dt, **world)
            return
        with pytest.raises(NotImplementedError, match="integrator_gradient under the MuJoCo convention on a floating base"):
            gradient(qpos, qvel, qfrc, **world)
        with pytest.raises(NotImplementedError, match="plant_step_gradient under the MuJoCo convention on a floating base"):
            h.plant_step_gradient(state, qfrc, dt, **world)
        return
    which = 1 if hessian else 0
    call = ((lambda **kw: h.plant_step_hessian(state, qfrc, dt, **kw)) if hessian
            else (lambda **kw: gradient(qpos, qvel, qfrc, **kw)))
    shape = (2, 2 * nv, 3 * nv, 3 * nv) if hessian else (2, 2 * nv, 3 * nv)
    for label, load in (("per row", case.xfrc), ("shared", case.xfrc[1])):
        rows = np.broadcast_to(load, case.xfrc.shape)
        got = call(**dict(args, f_ext=load, _convention="mujoco"))
        assert got.shape == shape
        if not hessian:
            np.testing.assert_array_equal(h.plant_step_gradient(state, qfrc, dt, **args, f_ext=load, _convention="mujoco"), got)
            np.testing.assert_array_equal(h.mujoco.integrator_gradient(qpos, qvel, qfrc, dt, **args, f_ext=load), got)
        for i in range(2):
            want = _floating_step_oracle(case, case.view(rows[i]), i, dt, scheme)[which]
            np.testing.assert_allclose(got[i], want, rtol=1e-9, atol=1e-9, err_msg=label)
            # Negative control: the link-constant result at the converted wrench through
            # the same coordinate change misses the configuration directions.
            ctl = _floating_step_oracle(case, case.ref, i, dt, scheme,
                                        link=xfrc_to_link_wrench(case.ref, case.q[i], rows[i]))[which]
            assert np.max(np.abs(ctl - got[i])) > 1e-3

    # Central differences of the library's own lower-order values along one direction of
    # (MuJoCo retract, velocity, applied force), with the load fixed in the world.
    got = call(**world)
    direction = case.rng.normal(size=(2, 3 * nv))
    eps = 1e-6

    def moved(sign):
        pos = np.stack([mc.q_pin_to_mjx(mc.mjx_retract(case.q[i], sign * eps * direction[i, :nv], case.ref))
                        for i in range(2)])
        return pos, qvel + sign * eps * direction[:, nv:2 * nv], qfrc + sign * eps * direction[:, 2 * nv:]

    if hessian:
        lower = lambda sign: gradient(*moved(sign), **world)
        np.testing.assert_allclose(np.einsum("boac,ba->boc", got, direction), (lower(1) - lower(-1)) / (2 * eps),
                                   rtol=2e-6, atol=2e-6 * max(1.0, np.max(np.abs(got))))
    else:
        value = dict(args, f_ext=case.xfrc)
        nominal = h.mujoco.integrator(qpos, qvel, qfrc, dt, **value)

        def lower(sign):
            x = h.mujoco.integrator(*moved(sign), dt, **value)
            # the MuJoCo tangent of the next configuration: global base translation,
            # the reference's difference elsewhere
            tangent = np.stack([case.ref.difference(mc.q_mjx_to_pin(nominal[i, :nq]), mc.q_mjx_to_pin(x[i, :nq]))
                                for i in range(2)])
            tangent[:, :3] = x[:, :3] - nominal[:, :3]
            return np.concatenate((tangent, x[:, nq:]), axis=1)

        np.testing.assert_allclose(np.einsum("bij,bj->bi", got, direction), (lower(1) - lower(-1)) / (2 * eps),
                                   rtol=2e-6, atol=2e-6)
    # A zero world load takes the world-fixed path and must reproduce the unloaded result.
    zero = call(**dict(args, f_ext=np.zeros_like(case.xfrc), _convention="mujoco"))
    for i in range(2):
        np.testing.assert_allclose(zero[i], _floating_step_oracle(case, case.ref, i, dt, scheme)[which],
                                   rtol=1e-9, atol=1e-9)
    # A link-frame load is not accepted in MuJoCo coordinates on a floating base.
    with pytest.raises(NotImplementedError, match="f_ext"):
        call(**dict(world, wrench_convention="grid_link_origin"))


@pytest.mark.parametrize("scheme", ["euler", "semi_implicit_euler", "constant_acceleration",
                                    "midpoint", "trapezoidal", "rk4"])
def test_step_gradients_under_a_world_fixed_wrench(case, scheme):
    """The step Jacobian is the derivative of the step that converts the wrench at
    every stage configuration."""
    h = case.handle
    nq, nv = h.num_joints, h.num_vel
    dt = 0.05
    args = dict(integrator_type=scheme, gravity=GRAVITY)
    if case.floating:
        _check_floating_step_derivatives(case, scheme, dt, hessian=False)
        return
    v = 2.0 * case.v
    qpos = case.qpos()
    state = np.concatenate((qpos, v), axis=1)       # the MuJoCo interface's state
    pin_state = np.concatenate((case.q, v), axis=1)
    world = dict(args, f_ext=case.xfrc, _convention="mujoco")
    if scheme not in SINGLE_STAGE and nq != nv:
        # Multistage step gradients are generated for scalar joints only.
        with pytest.raises(NotImplementedError, match="integrator_gradient with integrator_type"):
            h.integrator_gradient(qpos, v, case.u, dt, **world)
        with pytest.raises(NotImplementedError, match="plant_step_gradient with integrator_type"):
            h.plant_step_gradient(state, case.u, dt, **world)
        return
    free = h.integrator_gradient(case.q, v, case.u, dt, **args)
    for label, load in (("per row", case.xfrc), ("shared", case.xfrc[1])):
        rows = np.broadcast_to(load, case.xfrc.shape)
        kwargs = dict(args, f_ext=load, _convention="mujoco")
        got = h.integrator_gradient(qpos, v, case.u, dt, **kwargs)
        assert got.shape == (2, 2 * nv, 3 * nv)
        want = np.stack([np.asarray(case.view(rows[i]).integrator_gradient(case.q[i], v[i], case.u[i], dt, scheme,
                                                                           gravity=GRAVITY)) for i in range(2)])
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, err_msg=label)
        np.testing.assert_array_equal(h.plant_step_gradient(state, case.u, dt, **kwargs), got)
        # Negative control: the link-constant Jacobian at the converted wrench misses the
        # configuration columns.
        link = h.integrator_gradient(case.q, v, case.u, dt, **args, f_ext=h.xfrc_to_link_wrench(case.q, rows))
        assert np.max(np.abs(link[:, :, :nv] - got[:, :, :nv])) > 1e-3
        if scheme in SINGLE_STAGE:
            # one dynamics evaluation: the velocity and input columns are the kernel's own
            np.testing.assert_array_equal(link[:, :, nv:], got[:, :, nv:])

    # Central differences of the library's own step along one direction of
    # (configuration tangent, velocity, input), with the load fixed in the world.
    got = h.integrator_gradient(qpos, v, case.u, dt, **world)
    direction = case.rng.normal(size=(2, 3 * nv))
    eps = 1e-6
    # states come back in MuJoCo's order; the reference differences its own
    nominal = case.from_mujoco(h.mujoco.integrator(qpos, v, case.u, dt, **args, f_ext=case.xfrc)[:, :nq])

    def moved(sign):
        q = case.to_mujoco([case.ref.integrate(case.q[i], sign * eps * direction[i, :nv]) for i in range(2)])
        x = h.mujoco.integrator(q, v + sign * eps * direction[:, nv:2 * nv], case.u + sign * eps * direction[:, 2 * nv:],
                                dt, **args, f_ext=case.xfrc)
        q_next = case.from_mujoco(x[:, :nq])
        tangent = np.stack([case.ref.difference(nominal[i], q_next[i]) for i in range(2)])
        return np.concatenate((tangent, x[:, nq:]), axis=1)

    np.testing.assert_allclose(np.einsum("bij,bj->bi", got, direction), (moved(1) - moved(-1)) / (2 * eps),
                               rtol=2e-6, atol=2e-6)
    # A zero world load takes the world-fixed path and must reproduce the unloaded kernel
    # (for the multistage schemes this checks the composed stage recurrence against it).
    np.testing.assert_allclose(h.integrator_gradient(qpos, v, case.u, dt, **args, f_ext=np.zeros_like(case.xfrc),
                                                     _convention="mujoco"), free, rtol=1e-10, atol=1e-10)
    # The link-frame selector and the unloaded call are the standard interface's.
    np.testing.assert_array_equal(h.integrator_gradient(qpos, v, case.u, dt, **args, _convention="mujoco"), free)
    link = case.rng.normal(size=(2, h.num_bodies, 6))
    np.testing.assert_array_equal(
        h.integrator_gradient(qpos, v, case.u, dt, **args, f_ext=link, wrench_convention="grid_link_origin",
                              _convention="mujoco"),
        h.integrator_gradient(case.q, v, case.u, dt, **args, f_ext=link))
    np.testing.assert_array_equal(
        h.plant_step_gradient(state, case.u, dt, **args, f_ext=link, wrench_convention="grid_link_origin",
                              _convention="mujoco"),
        h.plant_step_gradient(pin_state, case.u, dt, **args, f_ext=link))


@pytest.mark.parametrize("scheme", ["euler", "semi_implicit_euler", "midpoint"])
def test_step_hessians_under_a_world_fixed_wrench(case, scheme):
    """The step Hessian is the derivative of the step Jacobian that holds the wrench
    fixed in the world: perturbation axis first, gradient column second."""
    h = case.handle
    nq, nv = h.num_joints, h.num_vel
    dt = 0.05
    args = dict(integrator_type=scheme, gravity=GRAVITY)
    if case.floating:
        _check_floating_step_derivatives(case, scheme, dt, hessian=True)
        return
    v = 2.0 * case.v
    qpos = case.qpos()
    state = np.concatenate((qpos, v), axis=1)       # the MuJoCo interface's state
    pin_state = np.concatenate((case.q, v), axis=1)
    world = dict(args, f_ext=case.xfrc, _convention="mujoco")
    if scheme == "midpoint":
        # Multistage step Hessians are not generated, with or without a load.
        with pytest.raises(NotImplementedError, match="plant_step_hessian supports integrator_type"):
            h.plant_step_hessian(state, case.u, dt, **world)
        return
    free = h.plant_step_hessian(pin_state, case.u, dt, **args)
    for label, load in (("per row", case.xfrc), ("shared", case.xfrc[1])):
        rows = np.broadcast_to(load, case.xfrc.shape)
        got = h.plant_step_hessian(state, case.u, dt, **args, f_ext=load, _convention="mujoco")
        assert got.shape == (2, 2 * nv, 3 * nv, 3 * nv)
        want = np.stack([np.asarray(case.view(rows[i]).plant_step_hessian(case.q[i], v[i], case.u[i], dt, scheme,
                                                                          gravity=GRAVITY)) for i in range(2)])
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, err_msg=label)
        # Negative control: the link-constant Hessian at the converted wrench.
        link = h.plant_step_hessian(pin_state, case.u, dt, **args, f_ext=h.xfrc_to_link_wrench(case.q, rows))
        assert np.max(np.abs(link - got)) > 1e-3
        # the velocity-velocity block does not see how the force is held
        np.testing.assert_allclose(link[:, :, nv:2 * nv, nv:2 * nv], got[:, :, nv:2 * nv, nv:2 * nv],
                                   rtol=1e-12, atol=1e-12)

    # Central differences of the library's own step Jacobian along one direction of
    # (configuration tangent, velocity, input), with the load fixed in the world.
    got = h.plant_step_hessian(state, case.u, dt, **world)
    direction = case.rng.normal(size=(2, 3 * nv))
    eps = 1e-6

    def moved(sign):
        q = case.to_mujoco([case.ref.integrate(case.q[i], sign * eps * direction[i, :nv]) for i in range(2)])
        return h.integrator_gradient(q, v + sign * eps * direction[:, nv:2 * nv],
                                     case.u + sign * eps * direction[:, 2 * nv:], dt, **world)

    np.testing.assert_allclose(np.einsum("boac,ba->boc", got, direction), (moved(1) - moved(-1)) / (2 * eps),
                               rtol=2e-6, atol=2e-6 * max(1.0, np.max(np.abs(got))))
    # A zero world load takes the world-fixed path and must reproduce the unloaded kernel.
    np.testing.assert_allclose(h.plant_step_hessian(state, case.u, dt, **args, f_ext=np.zeros_like(case.xfrc),
                                                    _convention="mujoco"), free, rtol=1e-12, atol=1e-12)
    # The link-frame selector and the unloaded call are the standard interface's.
    np.testing.assert_array_equal(h.plant_step_hessian(state, case.u, dt, **args, _convention="mujoco"), free)
    link = case.rng.normal(size=(2, h.num_bodies, 6))
    np.testing.assert_array_equal(
        h.plant_step_hessian(state, case.u, dt, **args, f_ext=link, wrench_convention="grid_link_origin",
                             _convention="mujoco"),
        h.plant_step_hessian(pin_state, case.u, dt, **args, f_ext=link))


def test_world_form_kernels_match_the_reference_at_any_thread_count(case):
    """The first- and second-order world terms against the reference's world-frame form
    on every layout (pin coordinates, floating base included), and bit for bit the same
    at every block size."""
    from RBDReference.equivalents.mujoco_wrench import applied_force_world_form
    h = case.handle

    def run():
        return (h.xfrc_to_link_wrench(case.q, case.xfrc), h.world_wrench_gradient(case.q, case.xfrc),
                h.world_wrench_hessian(case.q, case.xfrc))

    base = run()
    transposed = 0.0
    for i in range(2):
        _, C, H = applied_force_world_form(case.ref, case.q[i], case.xfrc[i])
        np.testing.assert_allclose(base[1][i], C, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(base[2][i], H, rtol=1e-11, atol=1e-11)
        transposed = max(transposed, np.max(np.abs(base[2][i] - H.transpose(0, 2, 1))))
    if h.num_joints != h.num_vel:
        # A free or spherical joint: the two derivative directions do not commute, so
        # the block with its last two indices exchanged is another tensor.
        assert transposed > 1e-2
    try:
        for threads in (1, 7, 32, 128):
            h.set_threads_per_block(threads)
            for got, want in zip(run(), base):
                np.testing.assert_array_equal(got, want, err_msg=f"{threads} threads")
    finally:
        h.set_threads_per_block(0)
    assert h.threads_per_block == -1


def test_world_fixed_wrench_is_refused_where_it_is_not_implemented(case):
    """No method may apply a world-fixed load with link-frame semantics."""
    h = case.handle
    state = np.concatenate((case.qpos(), case.qvel()), axis=1)
    # No multistage step Hessian exists, so none is composed under a world load.
    with pytest.raises(NotImplementedError, match="plant_step_hessian"):
        h.plant_step_hessian(state, case.qfrc(), 0.01, integrator_type="rk4", f_ext=case.xfrc, _convention="mujoco")
    # A world-fixed load does not exist on the standard interface.
    with pytest.raises(ValueError, match="belongs to the MuJoCo interfaces"):
        h.plant_step_hessian(np.concatenate((case.q, case.v), axis=1), case.u, 0.01, f_ext=case.xfrc,
                             wrench_convention="mujoco_world_com")
    if case.floating:
        # The explicit world terms are pin-coordinate quantities.
        with pytest.raises(NotImplementedError, match="world_wrench_gradient is not available in MuJoCo coordinates"):
            h.world_wrench_gradient(case.qpos(), case.xfrc, _convention="mujoco")
        with pytest.raises(NotImplementedError, match="world_wrench_hessian is not available in MuJoCo coordinates"):
            h.world_wrench_hessian(case.qpos(), case.xfrc, _convention="mujoco")


def test_torch_and_jax_share_the_selector(case):
    import jax
    import torch

    h = case.handle
    if case.floating:
        return
    dt = 0.03
    qpos = case.qpos()      # MuJoCo's order on every surface
    want_tau = h.mujoco.inverse_dynamics(qpos, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc)
    want_acc = h.mujoco.forward_dynamics(qpos, case.v, case.u, gravity=GRAVITY, f_ext=case.xfrc)
    want_step = h.mujoco.integrator(qpos, case.v, case.u, dt, integrator_type="rk4", gravity=GRAVITY, f_ext=case.xfrc)
    link_tau = h.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc)
    want_id_grad = h.inverse_dynamics_gradient(qpos, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco")
    want_fd_grad = h.forward_dynamics_gradient(qpos, case.v, case.u, gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco")

    jh = grid_rbd.get_robot(case.name, backend="jax")
    with jax.enable_x64():
        np.testing.assert_allclose(jh.mujoco.inverse_dynamics(qpos, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc),
                                   want_tau, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(jh.mujoco.forward_dynamics(qpos, case.v, case.u, gravity=GRAVITY, f_ext=case.xfrc),
                                   want_acc, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(jh.mujoco.aba(qpos, case.v, case.u, gravity=GRAVITY, f_ext=case.xfrc),
                                   want_acc, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(
            jh.mujoco.integrator(qpos, case.v, case.u, dt, integrator_type="rk4", gravity=GRAVITY, f_ext=case.xfrc),
            want_step, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(
            jh.mujoco.inverse_dynamics(qpos, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc,
                                       wrench_convention="grid_link_origin"), link_tau, rtol=1e-10, atol=1e-11)
        # A traced call differentiates with the load held fixed in the world
        # (test_mujoco_world_wrench_frameworks.py checks the cotangents).
        cotangent = jax.grad(lambda pos: jh.mujoco.inverse_dynamics(
            pos, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc).sum())(jax.numpy.asarray(qpos))
        assert cotangent.shape == qpos.shape and bool(np.isfinite(np.asarray(cotangent)).all())
        np.testing.assert_allclose(
            jh.inverse_dynamics_gradient(qpos, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco"),
            want_id_grad, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(
            jh.forward_dynamics_gradient(qpos, case.v, case.u, gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco"),
            want_fd_grad, rtol=1e-10, atol=1e-11)
        np.testing.assert_array_equal(
            np.asarray(jh.integrator_gradient(qpos, case.v, case.u, dt, f_ext=case.xfrc, _convention="mujoco")),
            h.integrator_gradient(qpos, case.v, case.u, dt, f_ext=case.xfrc, _convention="mujoco"))

    th = grid_rbd.get_robot(case.name, backend="torch")
    q, v, a, u, load = [torch.as_tensor(x, device="cuda") for x in (qpos, case.v, case.a, case.u, case.xfrc)]
    np.testing.assert_allclose(th.mujoco.inverse_dynamics(q, v, a, gravity=GRAVITY, f_ext=load).cpu().numpy(),
                               want_tau, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(th.mujoco.forward_dynamics(q, v, u, gravity=GRAVITY, f_ext=load).cpu().numpy(),
                               want_acc, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(th.mujoco.aba(q, v, u, gravity=GRAVITY, f_ext=load).cpu().numpy(),
                               want_acc, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        th.mujoco.integrator(q, v, u, dt, integrator_type="rk4", gravity=GRAVITY, f_ext=load).cpu().numpy(),
        want_step, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        th.mujoco.inverse_dynamics(q, v, a, gravity=GRAVITY, f_ext=load,
                                   wrench_convention="grid_link_origin").cpu().numpy(), link_tau, rtol=1e-10, atol=1e-11)
    leaf = q.clone().requires_grad_()
    th.mujoco.inverse_dynamics(leaf, v, a, gravity=GRAVITY, f_ext=load).sum().backward()
    assert leaf.grad.shape == q.shape and bool(torch.isfinite(leaf.grad).all())
    np.testing.assert_allclose(
        th.inverse_dynamics_gradient(q, v, a, gravity=GRAVITY, f_ext=load, _convention="mujoco").cpu().numpy(),
        want_id_grad, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        th.forward_dynamics_gradient(q, v, u, gravity=GRAVITY, f_ext=load, _convention="mujoco").cpu().numpy(),
        want_fd_grad, rtol=1e-10, atol=1e-11)
    np.testing.assert_array_equal(
        th.integrator_gradient(q, v, u, dt, f_ext=load, _convention="mujoco").cpu().numpy(),
        h.integrator_gradient(qpos, case.v, case.u, dt, f_ext=case.xfrc, _convention="mujoco"))
    # identical signatures on the two frameworks
    import inspect
    for name in ("inverse_dynamics", "forward_dynamics", "aba", "nonlinear_effects", "integrator", "plant_step",
                 "inverse_dynamics_gradient", "forward_dynamics_gradient", "integrator_gradient"):
        sig_j = inspect.signature(getattr(type(jh), name))
        sig_t = inspect.signature(getattr(type(th), name))
        assert "wrench_convention" in sig_j.parameters and "wrench_convention" in sig_t.parameters, name
        assert sig_j.parameters["wrench_convention"].kind is inspect.Parameter.KEYWORD_ONLY
        assert sig_t.parameters["wrench_convention"].kind is inspect.Parameter.KEYWORD_ONLY
