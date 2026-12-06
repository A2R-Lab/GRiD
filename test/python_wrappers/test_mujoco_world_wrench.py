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
ALGORITHMS = ["inverse_dynamics", "forward_dynamics", "aba", "nonlinear_effects", "minv",
              "inverse_dynamics_gradient", "forward_dynamics_gradient",
              "integrator", "integrator_gradient"]


def _urdf(model):
    root = Path(__file__).resolve().parents[2] / "external"
    path = root / "RBDReference/robot_assets" / f"{model}.urdf"
    return path if path.exists() else root / "URDFParser/tests/fixtures" / f"{model}.urdf"


class Case:
    """One robot: the handle, the reference, and a two-row state in both conventions."""

    def __init__(self, model, floating):
        from URDFParser import URDFParser
        from RBDReference import RBDReference
        from RBDReference.equivalents import mujoco_convention as mc
        from grid_codegen.model_descriptor import descriptor_from_robot

        self.mc, self.floating = mc, floating
        path = _urdf(model)
        robot = URDFParser().parse(str(path), floating_base=floating)
        self.ref = RBDReference(robot)
        self.name = f"world_wrench_{model}_{int(floating)}"
        self.handle = grid_rbd.register_robot(
            self.name, str(path), dtype="float64", max_batch_size=2, floating_base=floating,
            enable_mujoco_kernels=False, algorithm_list=ALGORITHMS)
        h = self.handle
        rng = np.random.default_rng(2206)
        neutral = np.zeros(h.num_joints)
        for joint in descriptor_from_robot(robot)["configuration_layout"]:
            if joint["nq"] != joint["nv"]:
                neutral[joint["q_start"] + joint["nq"] - 1] = 1
        # pinocchio-convention state (the reference's), then MuJoCo's coordinates
        self.q = np.stack([self.ref.integrate(neutral, rng.normal(0, 0.4, h.num_vel)) for _ in range(2)])
        self.v, self.a, self.u = rng.normal(0, 0.5, (3, 2, h.num_vel))
        self.xfrc = rng.normal(0, 1.5, (2, h.num_bodies, 6))
        self.rng = rng

    # coordinates of the MuJoCo interface (identity on a fixed base)
    def rotation(self, i):
        return self.mc.base_rotation(self.q[i]) if self.floating else None

    def rows(self, fn):
        return np.stack([fn(i) for i in range(2)])

    def qpos(self):
        return self.rows(lambda i: self.mc.q_pin_to_mjx(self.q[i])) if self.floating else self.q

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
    return Case(*request.param)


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


@pytest.mark.parametrize("scheme", SCHEMES)
def test_integrators_convert_the_wrench_at_every_stage(case, scheme):
    """A force fixed in the world keeps its direction while the links turn, so a
    multistage scheme must convert it at each stage configuration."""
    h = case.handle
    dt = 0.05
    if case.floating:
        # The MuJoCo convention on a floating base takes no load in the integrators.
        with pytest.raises(NotImplementedError, match="f_ext"):
            h.mujoco.integrator(case.qpos(), case.qvel(), case.qfrc(), dt, integrator_type=scheme,
                                gravity=GRAVITY, f_ext=case.xfrc)
        return
    # a fast arm under transverse world forces
    v = 4.0 * case.v
    xfrc = np.zeros_like(case.xfrc)
    xfrc[..., :3] = 6.0 * case.xfrc[..., :3]
    args = dict(integrator_type=scheme, gravity=GRAVITY)
    free = h.mujoco.integrator(case.q, v, case.u, dt, **args)
    for label, load in (("per row", xfrc), ("shared", xfrc[0]), ("none", None)):
        got = h.mujoco.integrator(case.q, v, case.u, dt, **args, f_ext=load)
        if load is None:
            np.testing.assert_array_equal(got, free)
            continue
        rows = np.broadcast_to(load, xfrc.shape)
        want = np.stack([case.view(rows[i]).integrator(case.q[i], v[i], case.u[i], dt, scheme, gravity=GRAVITY)
                         for i in range(2)])
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, err_msg=label)
        state = np.concatenate((case.q, v), axis=1)
        np.testing.assert_allclose(h.mujoco.plant_step(state, case.u, dt, **args, f_ext=load), want,
                                   rtol=1e-9, atol=1e-9, err_msg=label)
        assert np.max(np.abs(got - free)) > 1e-3
        # Negative control: converting once at the initial configuration holds the
        # force fixed in the link instead.
        once = h.integrator(case.q, v, case.u, dt, **args, f_ext=h.xfrc_to_link_wrench(case.q, rows))
        np.testing.assert_array_equal(
            once, h.mujoco.integrator(case.q, v, case.u, dt, **args, f_ext=h.xfrc_to_link_wrench(case.q, rows),
                                      wrench_convention="grid_link_origin"))
        gap = np.max(np.abs(once - got))
        if scheme in ("euler", "semi_implicit_euler"):
            # one dynamics evaluation, at the initial configuration: the two agree
            assert gap < 1e-9
        else:
            assert gap > 1e-4, gap


def test_first_order_under_a_world_fixed_wrench(case):
    """A force fixed in the world turns in the link frame as the robot moves, so the
    configuration blocks gain the derivative of the conversion; the velocity blocks do not."""
    h = case.handle
    nv = h.num_vel
    if case.floating:
        # MuJoCo coordinates on a floating base take no load in the gradients.
        with pytest.raises(NotImplementedError, match="f_ext"):
            h.mujoco._h.inverse_dynamics_gradient(case.qpos(), case.qvel(), case.qacc(), gravity=GRAVITY,
                                                  f_ext=case.xfrc, _convention="mujoco")
        return
    free = h.inverse_dynamics_gradient(case.q, case.v, case.a, gravity=GRAVITY)
    for label, load in (("per row", case.xfrc), ("shared", case.xfrc[1])):
        rows = np.broadcast_to(load, case.xfrc.shape)
        kwargs = dict(gravity=GRAVITY, f_ext=load, _convention="mujoco")
        id_grad = h.inverse_dynamics_gradient(case.q, case.v, case.a, **kwargs)
        fd_grad = h.forward_dynamics_gradient(case.q, case.v, case.u, **kwargs)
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
        np.testing.assert_array_equal(h.inverse_dynamics_gradient(case.q, case.v, case.a, out=out, **kwargs), id_grad)

    # The library's own values, differenced along a tangent direction with the load fixed in the world.
    direction = case.rng.normal(size=(2, nv))
    eps = 1e-6
    step = lambda sign: np.stack([case.ref.integrate(case.q[i], sign * eps * direction[i]) for i in range(2)])
    kwargs = dict(gravity=GRAVITY, f_ext=case.xfrc)
    id_grad = h.inverse_dynamics_gradient(case.q, case.v, case.a, _convention="mujoco", **kwargs)
    fd_grad = h.forward_dynamics_gradient(case.q, case.v, case.u, _convention="mujoco", **kwargs)
    dtau = (h.mujoco.inverse_dynamics(step(1), case.v, case.a, **kwargs)
            - h.mujoco.inverse_dynamics(step(-1), case.v, case.a, **kwargs)) / (2 * eps)
    dacc = (h.mujoco.forward_dynamics(step(1), case.v, case.u, **kwargs)
            - h.mujoco.forward_dynamics(step(-1), case.v, case.u, **kwargs)) / (2 * eps)
    np.testing.assert_allclose(np.einsum("bij,bj->bi", id_grad[:, :, :nv], direction), dtau, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(np.einsum("bij,bj->bi", fd_grad[:, :, :nv], direction), dacc, rtol=2e-6, atol=2e-6)
    # No load after loaded calls.
    np.testing.assert_array_equal(
        h.inverse_dynamics_gradient(case.q, case.v, case.a, gravity=GRAVITY, _convention="mujoco"), free)


def test_world_fixed_wrench_is_refused_where_it_is_not_implemented(case):
    """No method may apply a world-fixed load with link-frame semantics."""
    h = case.handle
    if case.floating:
        return
    state = np.concatenate((case.q, case.v), axis=1)
    for name, call in (
        ("integrator_gradient", lambda **k: h.integrator_gradient(case.q, case.v, case.u, 0.01, _convention="mujoco", **k)),
        ("plant_step_gradient", lambda **k: h.plant_step_gradient(state, case.u, 0.01, _convention="mujoco", **k)),
    ):
        with pytest.raises(NotImplementedError, match="mujoco_world_com"):
            call(f_ext=case.xfrc)
        assert np.all(np.isfinite(call(f_ext=case.xfrc, wrench_convention="grid_link_origin"))), name
        np.testing.assert_array_equal(call(), call(wrench_convention="grid_link_origin"))
    # refused before any kernel is reached, whether or not the robot was built with them
    for refused in (
        lambda: h.idsva_so(case.q, case.v, case.a, f_ext=case.xfrc, _convention="mujoco"),
        lambda: h.fdsva_so(case.q, case.v, case.u, f_ext=case.xfrc, _convention="mujoco"),
        lambda: h.plant_step_hessian(state, case.u, 0.01, f_ext=case.xfrc, _convention="mujoco"),
    ):
        with pytest.raises(NotImplementedError, match="mujoco_world_com"):
            refused()


def test_torch_and_jax_share_the_selector(case):
    import jax
    import torch

    h = case.handle
    if case.floating:
        return
    dt = 0.03
    want_tau = h.mujoco.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc)
    want_acc = h.mujoco.forward_dynamics(case.q, case.v, case.u, gravity=GRAVITY, f_ext=case.xfrc)
    want_step = h.mujoco.integrator(case.q, case.v, case.u, dt, integrator_type="rk4", gravity=GRAVITY, f_ext=case.xfrc)
    link_tau = h.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc)
    want_id_grad = h.inverse_dynamics_gradient(case.q, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco")
    want_fd_grad = h.forward_dynamics_gradient(case.q, case.v, case.u, gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco")

    jh = grid_rbd.get_robot(case.name, backend="jax")
    with jax.enable_x64():
        np.testing.assert_allclose(jh.mujoco.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc),
                                   want_tau, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(jh.mujoco.forward_dynamics(case.q, case.v, case.u, gravity=GRAVITY, f_ext=case.xfrc),
                                   want_acc, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(jh.mujoco.aba(case.q, case.v, case.u, gravity=GRAVITY, f_ext=case.xfrc),
                                   want_acc, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(
            jh.mujoco.integrator(case.q, case.v, case.u, dt, integrator_type="rk4", gravity=GRAVITY, f_ext=case.xfrc),
            want_step, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(
            jh.mujoco.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc,
                                       wrench_convention="grid_link_origin"), link_tau, rtol=1e-10, atol=1e-11)
        # The derivative rule holds the load fixed in the link, so a traced call is refused.
        with pytest.raises(NotImplementedError, match="mujoco_world_com"):
            jax.grad(lambda pos: jh.mujoco.inverse_dynamics(pos, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc).sum())(
                jax.numpy.asarray(case.q))
        np.testing.assert_allclose(
            jh.inverse_dynamics_gradient(case.q, case.v, case.a, gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco"),
            want_id_grad, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(
            jh.forward_dynamics_gradient(case.q, case.v, case.u, gravity=GRAVITY, f_ext=case.xfrc, _convention="mujoco"),
            want_fd_grad, rtol=1e-10, atol=1e-11)
        with pytest.raises(NotImplementedError, match="mujoco_world_com"):
            jh.integrator_gradient(case.q, case.v, case.u, dt, f_ext=case.xfrc, _convention="mujoco")

    th = grid_rbd.get_robot(case.name, backend="torch")
    q, v, a, u, load = [torch.as_tensor(x, device="cuda") for x in (case.q, case.v, case.a, case.u, case.xfrc)]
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
    with pytest.raises(NotImplementedError, match="mujoco_world_com"):
        th.mujoco.inverse_dynamics(q.clone().requires_grad_(), v, a, gravity=GRAVITY, f_ext=load)
    np.testing.assert_allclose(
        th.inverse_dynamics_gradient(q, v, a, gravity=GRAVITY, f_ext=load, _convention="mujoco").cpu().numpy(),
        want_id_grad, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        th.forward_dynamics_gradient(q, v, u, gravity=GRAVITY, f_ext=load, _convention="mujoco").cpu().numpy(),
        want_fd_grad, rtol=1e-10, atol=1e-11)
    with pytest.raises(NotImplementedError, match="mujoco_world_com"):
        th.integrator_gradient(q, v, u, dt, f_ext=load, _convention="mujoco")
    # identical signatures on the two frameworks
    import inspect
    for name in ("inverse_dynamics", "forward_dynamics", "aba", "nonlinear_effects", "integrator", "plant_step",
                 "inverse_dynamics_gradient", "forward_dynamics_gradient", "integrator_gradient"):
        sig_j = inspect.signature(getattr(type(jh), name))
        sig_t = inspect.signature(getattr(type(th), name))
        assert "wrench_convention" in sig_j.parameters and "wrench_convention" in sig_t.parameters, name
        assert sig_j.parameters["wrench_convention"].kind is inspect.Parameter.KEYWORD_ONLY
        assert sig_t.parameters["wrench_convention"].kind is inspect.Parameter.KEYWORD_ONLY
