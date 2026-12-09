"""A world-fixed MuJoCo load (``xfrc_applied``) has one contract on the numpy, jax
and torch handles: the same values, the same derivatives, the same point of
application and the same adapters.

Sibling of ``test_mujoco_world_wrench.py``: it registers the same robots with the
same options, so it runs on the same cached libraries. Oracles are the reference
(``RBDReference.equivalents.mujoco_wrench``), the numpy handle's analytic
derivatives, central differences, and MuJoCo itself.
"""
import grid_rbd
import numpy as np
import pytest

from .test_mujoco_world_wrench import (GRAVITY, MODELS, TWIN_ALGORITHMS, Case, _floating_second_order_oracle,
                                        _floating_step_oracle, _urdf)

pytestmark = [pytest.mark.python_wrappers, pytest.mark.fp64_alpha]

DT = 0.05
SINGLE_STAGE = ("euler", "semi_implicit_euler", "constant_acceleration")
MULTISTAGE = ("midpoint", "trapezoidal", "rk4")


@pytest.fixture(scope="module", params=MODELS, ids=lambda m: f"{m[0]}-{'floating' if m[1] else 'fixed'}")
def case(request):
    model, floating = request.param
    return Case(model, floating)


@pytest.fixture(scope="module")
def twin_case():
    """The floating arm built with the MuJoCo kernel twins, which the jax and torch
    handles need for MuJoCo coordinates on a floating base."""
    return Case("signed_axis_arm", True, twins=True, algorithms=TWIN_ALGORITHMS)


@pytest.fixture(scope="module", params=[m for m in MODELS if not m[1]] + [("signed_axis_arm", True)],
                ids=lambda m: f"{m[0]}-{'floating-twins' if m[1] else 'fixed'}")
def surface_case(request):
    """Every layout the jax and torch handles serve under the MuJoCo convention."""
    model, floating = request.param
    if floating:
        return Case(model, True, twins=True, algorithms=TWIN_ALGORITHMS)
    return Case(model, False)


def _points(case, seed=41):
    """A point of application on every body, away from the baked centre of mass."""
    rng = np.random.default_rng(seed)
    return case.handle.xfrc_points + rng.normal(0, 0.2, (case.handle.num_bodies, 3))


def _host(value):
    import torch
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _surfaces(case):
    """``(name, handle, to surface array)`` for jax and torch."""
    import jax
    import torch
    return (("jax", grid_rbd.get_robot(case.name, backend="jax"), jax.numpy.asarray),
            ("torch", grid_rbd.get_robot(case.name, backend="torch"),
             lambda x: torch.as_tensor(np.asarray(x), device="cuda")))


def _schemes(case):
    return ("euler", "semi_implicit_euler") if case.floating else SINGLE_STAGE + MULTISTAGE


def _ambient(case, tangent, qpos):
    """The configuration cotangent autodiff returns for a tangent-space cotangent in
    the coordinates of a MuJoCo-interface call: the chart map of every quaternion
    block, in MuJoCo's order."""
    from grid_rbd._vjp_common import _configuration_cotangent
    h = case.handle
    if h.num_joints == h.num_vel:
        return tangent
    layout = h.configuration_layout
    if case.floating:
        return _configuration_cotangent(tangent, qpos, mjx=True, layout=layout)
    to_grid, to_mujoco = h._mujoco_ball_orders()[:2]
    return _configuration_cotangent(tangent, qpos[..., to_grid], mjx=False, layout=layout)[..., to_mujoco]


def _state_tangent(case, weight, state):
    """A state cotangent pulled onto the tangent rows of the step Jacobian."""
    from grid_rbd._vjp_common import integrator_state_cotangent
    h = case.handle
    nq, nv = h.num_joints, h.num_vel
    if nq == nv:
        return weight
    layout = h.configuration_layout
    if case.floating:
        return integrator_state_cotangent(weight, state, nq=nq, nv=nv, mjx=True, layout=layout)
    order = h._mujoco_ball_orders()[2]
    return integrator_state_cotangent(weight[..., order], state[..., order], nq=nq, nv=nv, mjx=False, layout=layout)


def _standard_state_tangent(case, weight, state):
    """The same pull on the standard interface (the reference's coordinates)."""
    from grid_rbd._vjp_common import integrator_state_cotangent
    h = case.handle
    nq, nv = h.num_joints, h.num_vel
    if nq == nv:
        return weight
    return integrator_state_cotangent(weight, state, nq=nq, nv=nv, mjx=False, layout=h.configuration_layout)


# ─── world-form kernels with a runtime point ─────────────────────────────────

def test_world_form_kernels_take_a_runtime_point(case):
    """``G``, ``C`` and ``H`` against the reference at the baked centres of mass and
    at a caller's points, in pin coordinates on every layout; the point-capable
    kernels with no point are the baked kernels bit for bit; every one is
    independent of the block size."""
    from grid_codegen.algorithms._world_wrench import world_wrench_points
    from RBDReference.equivalents import mujoco_wrench as mw
    h, ref = case.handle, case.ref
    nb = h.num_bodies
    np.testing.assert_allclose(h.xfrc_points, np.reshape(world_wrench_points(ref.robot), (nb, 3)), rtol=0, atol=1e-15)
    point = _points(case)
    per_sample = np.stack((point, _points(case, seed=42)))

    def run(**kw):
        return (h.world_wrench_jacobian(case.q, **kw), h.world_wrench_gradient(case.q, case.xfrc, **kw),
                h.world_wrench_hessian(case.q, case.xfrc, **kw))

    for kw, tables in (({}, (None, None)), (dict(point=point), (point, point)),
                       (dict(point=per_sample), tuple(per_sample))):
        got = run(**kw)
        assert got[0].shape == (2, h.num_vel, 6 * nb)
        for i in range(2):
            extra = {} if tables[i] is None else dict(point=tables[i])
            tau, C, H = mw.applied_force_world_form(ref, case.q[i], case.xfrc[i], **extra)
            np.testing.assert_allclose(got[0][i], -mw.xfrc_gradient(ref, case.q[i], **extra)["dtau_dxfrc"],
                                       rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(got[0][i] @ case.xfrc[i].ravel(), tau, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(got[1][i], C, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(got[2][i], H, rtol=1e-11, atol=1e-11)
    # Negative control: the point matters.
    baked, moved = run(), run(point=point)
    assert all(np.max(np.abs(a - b)) > 1e-2 for a, b in zip(baked, moved))
    rows = np.ascontiguousarray(case.xfrc.reshape(2, -1))
    runner = h._runner
    np.testing.assert_array_equal(runner.world_wrench_gradient_point(case.q, rows, None),
                                  runner.world_wrench_gradient(case.q, rows))
    np.testing.assert_array_equal(runner.world_wrench_hessian_point(case.q, rows, None),
                                  runner.world_wrench_hessian(case.q, rows))
    with pytest.raises(ValueError, match="point must have shape"):
        h.world_wrench_jacobian(case.q, point=point[:, :2])
    try:
        for threads in (1, 7, 32, 128):
            h.set_threads_per_block(threads)
            for kw, want in (({}, baked), (dict(point=point), moved)):
                for a, b in zip(run(**kw), want):
                    np.testing.assert_array_equal(a, b, err_msg=f"{threads} threads")
    finally:
        h.set_threads_per_block(0)


# ─── adapters ────────────────────────────────────────────────────────────────

def test_adapters_match_the_reference(case):
    """The public adapters carry the reference's names, defaults and keyword order
    on the three handles, and agree with it."""
    import inspect
    import jax
    from RBDReference.equivalents import mujoco_wrench as mw
    h, ref = case.handle, case.ref
    nb = h.num_bodies
    point = _points(case)
    qpos = case.qpos()
    for kw in ({}, dict(point=point)):
        want = np.stack([mw.xfrc_to_link_wrench(ref, case.q[i], case.xfrc[i], **kw) for i in range(2)])
        link = h.xfrc_to_link_wrench(case.q, case.xfrc, **kw)
        np.testing.assert_allclose(link, want, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(h.mujoco.xfrc_to_link_wrench(qpos, case.xfrc, **kw), want, rtol=1e-12, atol=1e-12)
        back = h.link_wrench_to_xfrc(case.q, link, **kw)
        np.testing.assert_allclose(back, case.xfrc, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            back, np.stack([mw.link_wrench_to_xfrc(ref, case.q[i], want[i], **kw) for i in range(2)]),
            rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(h.mujoco.link_wrench_to_xfrc(qpos, link, **kw), case.xfrc, rtol=1e-12, atol=1e-12)
        # device-resident on jax and torch, in both conventions, and traceable
        for name, surface, cast in _surfaces(case):
            with jax.enable_x64():
                got = surface.xfrc_to_link_wrench(cast(case.q), cast(case.xfrc), **kw)
                assert type(got).__module__.split(".")[0] in ("jax", "jaxlib", "torch"), type(got)
                np.testing.assert_allclose(_host(got), link, rtol=1e-12, atol=1e-12, err_msg=name)
                np.testing.assert_allclose(
                    _host(surface.mujoco.xfrc_to_link_wrench(cast(qpos), cast(case.xfrc), **kw)), link,
                    rtol=1e-12, atol=1e-12, err_msg=name)
                np.testing.assert_allclose(_host(surface.link_wrench_to_xfrc(cast(case.q), cast(link), **kw)),
                                           case.xfrc, rtol=1e-12, atol=1e-12, err_msg=name)
                if name == "jax":
                    jitted = jax.jit(lambda q, x: surface.xfrc_to_link_wrench(q, x, **kw))
                    np.testing.assert_allclose(jitted(cast(case.q), cast(case.xfrc)), link, rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(h.xfrc_to_link_wrench(case.q, case.xfrc, point=point)
                         - h.xfrc_to_link_wrench(case.q, case.xfrc))) > 1e-2

    # rows of a raw MuJoCo array, by link name
    mine = h.project_body_names()
    assert mine == mw.project_body_names(ref)
    names = ["world", "kept_by_mujoco"] + mine[::-1]
    raw = h.xfrc_to_mujoco(names, case.xfrc[0])
    np.testing.assert_array_equal(raw, mw.xfrc_to_mujoco(ref, names, case.xfrc[0]))
    assert raw.shape == (nb + 2, 6) and not raw[:2].any()
    np.testing.assert_array_equal(h.xfrc_from_mujoco(names, raw), case.xfrc[0])
    np.testing.assert_array_equal(h.xfrc_from_mujoco(names, raw), mw.xfrc_from_mujoco(ref, names, raw))
    # a leading batch axis maps row by row
    np.testing.assert_array_equal(h.xfrc_from_mujoco(names, h.xfrc_to_mujoco(names, case.xfrc)), case.xfrc)
    on_world = raw.copy()
    on_world[0, 2] = 1.0
    with pytest.raises(ValueError, match="does not model"):
        h.xfrc_from_mujoco(names, on_world)
    with pytest.raises(ValueError, match="no body"):
        h.xfrc_from_mujoco(names[:-1], raw[:-1])
    with pytest.raises(ValueError, match="no body"):
        h.xfrc_to_mujoco(names[:-1], case.xfrc[0])
    with pytest.raises(ValueError, match="shape"):
        h.xfrc_from_mujoco(names, raw[:, :3])

    # same names, defaults and keyword order as the reference, on the three handles
    reference = {"xfrc_to_link_wrench": mw.xfrc_to_link_wrench, "link_wrench_to_xfrc": mw.link_wrench_to_xfrc,
                 "xfrc_from_mujoco": mw.xfrc_from_mujoco, "xfrc_to_mujoco": mw.xfrc_to_mujoco,
                 "project_body_names": mw.project_body_names, "xfrc_gradient": mw.xfrc_gradient}
    handles = [h] + [surface for _, surface, _ in _surfaces(case)]
    for name, function in reference.items():
        want = [(p.name, p.kind, p.default) for p in list(inspect.signature(function).parameters.values())[1:]]
        for handle in handles:
            got = [(p.name, p.kind, p.default) for p in inspect.signature(getattr(type(handle), name)).parameters.values()
                   if p.name not in ("self", "_convention")]
            assert got == want, (type(handle).__name__, name)
            np.testing.assert_array_equal(handle.xfrc_points, h.xfrc_points)
            assert handle.project_body_names() == mine


# ─── the mixed force-configuration block ─────────────────────────────────────

def test_the_mixed_force_configuration_block(case):
    """``dqdd_dfext_dq`` (and the other blocks of ``f_ext_gradient``) against
    ``RBDReference.f_ext_gradient`` for link-frame loads, and ``xfrc_gradient``
    against the reference's for world loads, on the three handles."""
    import jax
    from RBDReference.equivalents import mujoco_wrench as mw
    h, ref, mc = case.handle, case.ref, case.mc
    nv, width = h.num_vel, 6 * h.num_bodies
    link = h.f_ext_gradient(case.q)
    assert link["dqdd_dfext_dq"].shape == (2, nv, width, nv)
    for i in range(2):
        want = ref.f_ext_gradient(case.q[i])
        assert set(link) == set(want)
        for name in want:
            np.testing.assert_allclose(link[name][i], want[name], rtol=1e-9, atol=1e-9, err_msg=name)
    # The block is the configuration derivative of dqdd_dfext: the library's own values, differenced.
    direction = case.rng.normal(size=(2, nv))
    eps = 1e-6
    step = lambda sign: np.stack([ref.integrate(case.q[i], sign * eps * direction[i]) for i in range(2)])
    difference = (h.f_ext_gradient(step(1))["dqdd_dfext"] - h.f_ext_gradient(step(-1))["dqdd_dfext"]) / (2 * eps)
    np.testing.assert_allclose(np.einsum("bifk,bk->bif", link["dqdd_dfext_dq"], direction), difference,
                               rtol=2e-6, atol=2e-6)
    assert np.max(np.abs(link["dqdd_dfext_dq"])) > 1e-2

    point = _points(case)
    qpos = case.qpos()
    with pytest.raises(ValueError, match="belongs to the MuJoCo interfaces"):
        h.xfrc_gradient(case.q)
    for kw in ({}, dict(point=point)):
        world = h.mujoco.xfrc_gradient(qpos, **kw)
        assert world["dqdd_dxfrc_dq"].shape == (2, nv, width, nv)
        for i in range(2):
            want = mw.xfrc_gradient(ref, case.q[i], **kw)
            assert set(world) == set(want)
            if not case.floating:
                for name in want:
                    np.testing.assert_allclose(world[name][i], want[name], rtol=1e-9, atol=1e-9, err_msg=name)
                continue
            # MuJoCo coordinates: a generalized force and a difference of accelerations turn
            # their base-linear rows into the world frame; the mixed block is the MuJoCo
            # gradient of the reference's forward dynamics under each unit row.
            R = case.rotation(i)
            turn = lambda block: np.stack([mc.id_tau_pin_to_mjx(column, R) for column in block.T], axis=1)
            np.testing.assert_allclose(world["dtau_dxfrc"][i], turn(want["dtau_dxfrc"]), rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(world["dqdd_dxfrc"][i], turn(want["dqdd_dxfrc"]), rtol=1e-9, atol=1e-9)
            Minv = np.asarray(ref.minv(case.q[i]))
            zero = np.zeros(nv)
            for column in (0, 4, width - 1):
                unit = np.zeros(width)
                unit[column] = 1.0
                view = mw.WorldWrenchView(ref, unit, **kw)
                acc = np.ravel(view.forward_dynamics(case.q[i], zero, zero, gravity=0.0))
                pin = view.forward_dynamics_gradient(case.q[i], zero, zero, gravity=0.0)
                expected = mc.fd_gradient_pin_to_mjx(np.asarray(pin[0]), np.asarray(pin[1]), Minv, acc, zero, zero, R)[0]
                np.testing.assert_allclose(world["dqdd_dxfrc_dq"][i][:, column, :], expected, rtol=1e-9, atol=1e-9)
        # the library's own dqdd_dxfrc, differenced along the retract of the call's coordinates
        moved = lambda sign: case.to_mujoco([ref.integrate(case.q[i], sign * eps * direction[i]) for i in range(2)])
        difference = (h.mujoco.xfrc_gradient(moved(1), **kw)["dqdd_dxfrc"]
                      - h.mujoco.xfrc_gradient(moved(-1), **kw)["dqdd_dxfrc"]) / (2 * eps)
        tangent = direction
        if case.floating:
            # the reference's retract moves the base along its own axes; MuJoCo's tangent is the world's
            tangent = np.stack([mc.v_pin_to_mjx(direction[i], case.rotation(i)) for i in range(2)])
        np.testing.assert_allclose(np.einsum("bifk,bk->bif", world["dqdd_dxfrc_dq"], tangent), difference,
                                   rtol=2e-6, atol=2e-6)
    # jax and torch: the same dicts, and a traced call names the method
    for name, surface, cast in _surfaces(case):
        with jax.enable_x64():
            got = surface.f_ext_gradient(cast(case.q))
            for key, value in link.items():
                np.testing.assert_array_equal(_host(got[key]), value, err_msg=f"{name} {key}")
            got = surface.mujoco.xfrc_gradient(cast(qpos), point=point)
            for key, value in world.items():
                np.testing.assert_array_equal(_host(got[key]), value, err_msg=f"{name} {key}")
    jh = grid_rbd.get_robot(case.name, backend="jax")
    with jax.enable_x64():
        for method in ("f_ext_gradient", "xfrc_gradient"):
            with pytest.raises(NotImplementedError, match=method):
                jax.jit(lambda q: getattr(jh.mujoco._h, method)(q, _convention="mujoco"))(jax.numpy.asarray(qpos))


# ─── the point of application on every method ────────────────────────────────

def test_point_of_application_on_every_method(case):
    """``point=`` moves where a world-fixed load acts on the conversion and on every
    method that takes the load, against the reference's view built with the same
    point. The baked centre of mass gives another answer."""
    from RBDReference.equivalents.mujoco_wrench import WorldWrenchView
    h, ref, mc = case.handle, case.ref, case.mc
    nq, nv = h.num_joints, h.num_vel
    point = _points(case)
    views = [WorldWrenchView(ref, case.xfrc[i], point=point) for i in range(2)]
    qpos, qvel, qacc, qfrc = case.qpos(), case.qvel(), case.qacc(), case.qfrc()
    m = h.mujoco
    kw = dict(gravity=GRAVITY, f_ext=case.xfrc, point=point)
    baked = dict(gravity=GRAVITY, f_ext=case.xfrc)
    moved = lambda a, b: np.max(np.abs(np.asarray(a) - np.asarray(b))) > 1e-2
    q, v, a, u = case.q, case.v, case.a, case.u

    tau = m.inverse_dynamics(qpos, qvel, qacc, **kw)
    acc = m.forward_dynamics(qpos, qvel, qfrc, **kw)
    assert moved(tau, m.inverse_dynamics(qpos, qvel, qacc, **baked))
    assert moved(acc, m.forward_dynamics(qpos, qvel, qfrc, **baked))
    np.testing.assert_allclose(m.aba(qpos, qvel, qfrc, **kw), acc, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(m.nonlinear_effects(qpos, qvel, **kw),
                               m.inverse_dynamics(qpos, qvel, np.zeros_like(qvel), **kw), rtol=1e-12, atol=1e-12)
    for i in range(2):
        np.testing.assert_allclose(
            tau[i], case.tau_out(views[i].inverse_dynamics(q[i], v[i], a[i], gravity=GRAVITY)[0], i), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(
            acc[i], case.acc_out(views[i].forward_dynamics(q[i], v[i], u[i], gravity=GRAVITY), i), rtol=1e-9, atol=1e-9)

    id_grad = m.inverse_dynamics_gradient(qpos, qvel, qacc, **kw)
    fd_grad = m.forward_dynamics_gradient(qpos, qvel, qfrc, **kw)
    id_so = m.idsva_so(qpos, qvel, qacc, **kw)
    fd_so = m.fdsva_so(qpos, qvel, qfrc, **kw)
    assert moved(id_grad, m.inverse_dynamics_gradient(qpos, qvel, qacc, **baked))
    assert moved(id_so[0], m.idsva_so(qpos, qvel, qacc, **baked)[0])
    for i in range(2):
        view = views[i]
        if case.floating:
            M, Minv, R = np.asarray(ref.crba(q[i])), np.asarray(ref.minv(q[i])), case.rotation(i)
            pin_tau = np.ravel(view.inverse_dynamics(q[i], v[i], a[i], gravity=GRAVITY)[0])
            pin_acc = np.ravel(view.forward_dynamics(q[i], v[i], u[i], gravity=GRAVITY))
            pin_id = np.asarray(view.inverse_dynamics_gradient(q[i], v[i], a[i], gravity=GRAVITY))
            pin_fd = view.forward_dynamics_gradient(q[i], v[i], u[i], gravity=GRAVITY)
            want_id = np.hstack(mc.id_gradient_pin_to_mjx(pin_id[:, :nv], pin_id[:, nv:], M, pin_tau, v[i], a[i], R))
            want_fd = np.hstack(mc.fd_gradient_pin_to_mjx(np.asarray(pin_fd[0]), np.asarray(pin_fd[1]), Minv, pin_acc,
                                                          v[i], u[i], R))
            want_id_so, want_fd_so = _floating_second_order_oracle(case, view, i)
        else:
            want_id = np.asarray(view.inverse_dynamics_gradient(q[i], v[i], a[i], gravity=GRAVITY))
            want_fd = np.hstack(view.forward_dynamics_gradient(q[i], v[i], u[i], gravity=GRAVITY))
            want_id_so = view.idsva_so(q[i], v[i], a[i], gravity=GRAVITY)
            want_fd_so = view.fdsva_so(q[i], v[i], u[i], gravity=GRAVITY)
        np.testing.assert_allclose(id_grad[i], want_id, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(fd_grad[i], want_fd, rtol=1e-9, atol=1e-9)
        for got, want in zip(id_so, want_id_so):
            np.testing.assert_allclose(got[i], want, rtol=1e-9, atol=1e-9)
        for got, want in zip(fd_so, want_fd_so):
            np.testing.assert_allclose(got[i], want, rtol=1e-9, atol=1e-9)

    state = np.concatenate((qpos, qvel), axis=1)
    ball = nq != nv and not case.floating
    for scheme in _schemes(case):
        step_kw = dict(integrator_type=scheme, **kw)
        if ball and scheme in MULTISTAGE:
            # the stage-wise kernel converts at the baked centres of mass
            with pytest.raises(NotImplementedError, match="point="):
                m.integrator(qpos, qvel, qfrc, DT, **step_kw)
            continue
        x = m.integrator(qpos, qvel, qfrc, DT, **step_kw)
        np.testing.assert_array_equal(m.plant_step(state, qfrc, DT, **step_kw), x)
        assert moved(x, m.integrator(qpos, qvel, qfrc, DT, integrator_type=scheme, **baked))
        grad = m.integrator_gradient(qpos, qvel, qfrc, DT, **step_kw)
        np.testing.assert_array_equal(m.plant_step_gradient(state, qfrc, DT, **step_kw), grad)
        hess = m.plant_step_hessian(state, qfrc, DT, **step_kw) if scheme in ("euler", "semi_implicit_euler") else None
        for i in range(2):
            view = views[i]
            if case.floating:
                # the step value under the load at this point, from the library's own lower-order
                # MuJoCo values: v' = v + dt qacc, and the Jacobian and Hessian from the reference
                want_grad, want_hess = _floating_step_oracle(case, view, i, DT, scheme)
                np.testing.assert_allclose(x[i, nq:], qvel[i] + DT * acc[i], rtol=1e-9, atol=1e-9)
            else:
                want = np.ravel(view.integrator(q[i], v[i], u[i], DT, scheme, gravity=GRAVITY))
                np.testing.assert_allclose(x[i], case.state_to_mujoco(want)[0], rtol=1e-9, atol=1e-9, err_msg=scheme)
                want_grad = np.asarray(view.integrator_gradient(q[i], v[i], u[i], DT, scheme, gravity=GRAVITY))
                want_hess = (np.asarray(view.plant_step_hessian(q[i], v[i], u[i], DT, scheme, gravity=GRAVITY))
                             if hess is not None else None)
            np.testing.assert_allclose(grad[i], want_grad, rtol=1e-9, atol=1e-9, err_msg=scheme)
            if hess is not None:
                np.testing.assert_allclose(hess[i], want_hess, rtol=1e-9, atol=1e-9, err_msg=scheme)
    # A point belongs to the world layout.
    with pytest.raises(ValueError, match="point= is the application point"):
        m.inverse_dynamics(qpos, qvel, qacc, gravity=GRAVITY, f_ext=case.xfrc, wrench_convention="grid_link_origin",
                           point=point)
    with pytest.raises(ValueError, match="point must have shape"):
        m.inverse_dynamics(qpos, qvel, qacc, gravity=GRAVITY, f_ext=case.xfrc, point=point[:, :2])
    # No point is left in force: the next call acts at the baked centres of mass.
    np.testing.assert_array_equal(m.inverse_dynamics(qpos, qvel, qacc, **baked),
                                  h.inverse_dynamics(qpos, qvel, qacc, _convention="mujoco", **baked))
    assert moved(m.inverse_dynamics(qpos, qvel, qacc, **baked), tau)


# ─── jax and torch: values, tracing, derivative methods ──────────────────────

def test_frameworks_apply_a_world_fixed_wrench(surface_case):
    """Values on jax and torch equal the numpy handle's on every layout, stay on the
    device, and run under ``jax.jit`` and ``jax.vmap``; with and without a point.
    Every derivative method the numpy handle offers under the load returns the same
    result, and a traced call to one of them raises naming the method."""
    import jax
    import torch
    case = surface_case
    h = case.handle
    nq, nv = h.num_joints, h.num_vel
    m = h.mujoco
    qpos, qvel, qacc, qfrc = case.qpos(), case.qvel(), case.qacc(), case.qfrc()
    state = np.concatenate((qpos, qvel), axis=1)
    point = _points(case)
    ball = nq != nv and not case.floating
    for extra in ({}, dict(point=point)):
        kw = dict(gravity=GRAVITY, f_ext=case.xfrc, **extra)
        steps = [s for s in _schemes(case) if not (ball and extra and s in MULTISTAGE)]
        want = {"inverse_dynamics": m.inverse_dynamics(qpos, qvel, qacc, **kw),
                "forward_dynamics": m.forward_dynamics(qpos, qvel, qfrc, **kw),
                "aba": m.aba(qpos, qvel, qfrc, **kw),
                "nonlinear_effects": m.nonlinear_effects(qpos, qvel, **kw)}
        want_step = {s: m.integrator(qpos, qvel, qfrc, DT, integrator_type=s, **kw) for s in steps}
        derivative = {
            "inverse_dynamics_gradient": lambda v, c: v.inverse_dynamics_gradient(c(qpos), c(qvel), c(qacc), **kw),
            "forward_dynamics_gradient": lambda v, c: v.forward_dynamics_gradient(c(qpos), c(qvel), c(qfrc), **kw),
            "idsva_so": lambda v, c: v.idsva_so(c(qpos), c(qvel), c(qacc), **kw),
            "fdsva_so": lambda v, c: v.fdsva_so(c(qpos), c(qvel), c(qfrc), **kw),
            "integrator_gradient": lambda v, c: v.integrator_gradient(c(qpos), c(qvel), c(qfrc), DT, **kw),
            "plant_step_gradient": lambda v, c: v.plant_step_gradient(c(state), c(qfrc), DT, **kw),
            "plant_step_hessian": lambda v, c: v.plant_step_hessian(c(state), c(qfrc), DT, **kw),
        }
        want_derivative = {name: call(m, np.asarray) for name, call in derivative.items()}
        for name, surface, cast in _surfaces(case):
            view = surface.mujoco
            with jax.enable_x64():
                lk = dict(gravity=GRAVITY, f_ext=cast(case.xfrc), **extra)
                got = {"inverse_dynamics": view.inverse_dynamics(cast(qpos), cast(qvel), cast(qacc), **lk),
                       "forward_dynamics": view.forward_dynamics(cast(qpos), cast(qvel), cast(qfrc), **lk),
                       "aba": view.aba(cast(qpos), cast(qvel), cast(qfrc), **lk),
                       "nonlinear_effects": view.nonlinear_effects(cast(qpos), cast(qvel), **lk)}
                for key, value in got.items():
                    if name == "torch":
                        assert value.is_cuda, key        # computed and returned on the device
                    else:
                        assert isinstance(value, jax.Array), key
                    np.testing.assert_allclose(_host(value), want[key], rtol=1e-9, atol=1e-9, err_msg=f"{name} {key}")
                # a shared load, and the handle default instead of the view
                np.testing.assert_allclose(
                    _host(view.forward_dynamics(cast(qpos), cast(qvel), cast(qfrc), gravity=GRAVITY,
                                                f_ext=cast(case.xfrc[1]), **extra)),
                    m.forward_dynamics(qpos, qvel, qfrc, gravity=GRAVITY, f_ext=case.xfrc[1], **extra),
                    rtol=1e-9, atol=1e-9, err_msg=name)
                for scheme in steps:
                    step = view.integrator(cast(qpos), cast(qvel), cast(qfrc), DT, integrator_type=scheme, **lk)
                    np.testing.assert_allclose(_host(step), want_step[scheme], rtol=1e-9, atol=1e-9,
                                               err_msg=f"{name} {scheme}")
                    np.testing.assert_allclose(
                        _host(view.plant_step(cast(state), cast(qfrc), DT, integrator_type=scheme, **lk)),
                        want_step[scheme], rtol=1e-9, atol=1e-9, err_msg=f"{name} {scheme}")
                if ball and extra:
                    with pytest.raises(NotImplementedError, match="spherical joints"):
                        view.integrator(cast(qpos), cast(qvel), cast(qfrc), DT, integrator_type="rk4", **lk)
                # derivative methods: the numpy handle's results
                for key, call in derivative.items():
                    result, expected = call(view, cast), want_derivative[key]
                    if isinstance(expected, tuple):
                        assert type(result).__name__ == type(expected).__name__, key
                        for a, b in zip(result, expected):
                            np.testing.assert_array_equal(_host(a), b, err_msg=f"{name} {key}")
                    else:
                        np.testing.assert_array_equal(_host(result), expected, err_msg=f"{name} {key}")
        # tracing
        jh = grid_rbd.get_robot(case.name, backend="jax")
        with jax.enable_x64():
            args = [jax.numpy.asarray(x) for x in (qpos, qvel, qacc, qfrc, case.xfrc)]
            pin = dict(gravity=GRAVITY, **extra)
            np.testing.assert_allclose(
                jax.jit(lambda q, v, a, x: jh.mujoco.inverse_dynamics(q, v, a, f_ext=x, **pin))(
                    args[0], args[1], args[2], args[4]), want["inverse_dynamics"], rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(
                jax.vmap(lambda q, v, u, x: jh.mujoco.forward_dynamics(q, v, u, f_ext=x, **pin))(
                    args[0], args[1], args[3], args[4]), want["forward_dynamics"], rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(
                jax.jit(jax.vmap(lambda q, v, u, x: jh.mujoco.aba(q, v, u, f_ext=x, **pin)))(
                    args[0], args[1], args[3], args[4]), want["aba"], rtol=1e-9, atol=1e-9)
            for scheme in steps:
                jitted = jax.jit(lambda q, v, u, x: jh.mujoco.integrator(q, v, u, DT, integrator_type=scheme,
                                                                         f_ext=x, **pin))
                np.testing.assert_allclose(jitted(args[0], args[1], args[3], args[4]), want_step[scheme],
                                           rtol=1e-9, atol=1e-9, err_msg=scheme)
            for key, call in derivative.items():
                with pytest.raises(NotImplementedError, match=key):
                    jax.jit(lambda q: call(jh.mujoco, lambda x: q if x is qpos else (
                        jax.numpy.concatenate((q, args[1]), axis=1) if x is state else jax.numpy.asarray(x))))(args[0])
        th = grid_rbd.get_robot(case.name, backend="torch")
        tensor = lambda x: torch.as_tensor(np.asarray(x), device="cuda")
        grad_q = tensor(qpos).requires_grad_()
        grad_cast = lambda x: grad_q if x is qpos else (
            torch.cat((grad_q, tensor(qvel)), dim=1) if x is state else tensor(x))
        for key, call in derivative.items():
            with pytest.raises(NotImplementedError, match=key):
                call(th.mujoco, grad_cast)
            # the refusal is for a live graph: under no_grad the same inputs give the detached value
            with torch.no_grad():
                result = call(th.mujoco, grad_cast)
            detached = call(th.mujoco, tensor)
            pairs = zip(result, detached) if isinstance(result, tuple) else [(result, detached)]
            for a, b in pairs:
                assert not a.requires_grad, key
                np.testing.assert_array_equal(_host(a), _host(b), err_msg=f"torch no_grad {key}")
            expected = want_derivative[key]
            for a, b in zip(result, expected) if isinstance(expected, tuple) else [(result, expected)]:
                np.testing.assert_array_equal(_host(a), b, err_msg=f"torch no_grad {key}")
    # the world-form maps are public on the three handles, on the device
    if not case.floating:
        for name, surface, cast in _surfaces(case):
            with jax.enable_x64():
                for extra in ({}, dict(point=point)):
                    np.testing.assert_allclose(_host(surface.world_wrench_jacobian(cast(case.q), **extra)),
                                               h.world_wrench_jacobian(case.q, **extra), rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(_host(surface.world_wrench_gradient(cast(case.q), cast(case.xfrc), **extra)),
                                               h.world_wrench_gradient(case.q, case.xfrc, **extra), rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(_host(surface.world_wrench_hessian(cast(case.q), cast(case.xfrc), **extra)),
                                               h.world_wrench_hessian(case.q, case.xfrc, **extra), rtol=1e-12, atol=1e-12)
    # No load is left behind on either surface.
    for name, surface, cast in _surfaces(case):
        with jax.enable_x64():
            np.testing.assert_allclose(_host(surface.mujoco.inverse_dynamics(cast(qpos), cast(qvel), cast(qacc), gravity=GRAVITY)),
                                       m.inverse_dynamics(qpos, qvel, qacc, gravity=GRAVITY), rtol=1e-11, atol=1e-11)


def test_frameworks_differentiate_through_a_world_fixed_wrench(surface_case):
    """``jax.grad`` and torch ``backward`` through the value methods under a
    world-fixed load, with respect to the configuration (which must carry the whole
    configuration derivative ``C`` of the applied force), the velocity, the input and
    the load itself: against the numpy handle's analytic gradients and against
    central differences of the numpy values."""
    import jax
    import torch
    case = surface_case
    h = case.handle
    nq, nv, nb = h.num_joints, h.num_vel, h.num_bodies
    m = h.mujoco
    qpos, qvel, qacc, qfrc, xfrc = case.qpos(), case.qvel(), case.qacc(), case.qfrc(), case.xfrc
    rng = np.random.default_rng(77)
    weight = rng.normal(size=(2, nv))
    state_weight = rng.normal(size=(2, nq + nv))
    load_direction = rng.normal(size=xfrc.shape)
    eps = 1e-6
    jh = grid_rbd.get_robot(case.name, backend="jax")
    th = grid_rbd.get_robot(case.name, backend="torch")
    tensor = lambda x: torch.as_tensor(np.asarray(x), device="cuda")
    ball = nq != nv and not case.floating
    close = lambda got, want, what: np.testing.assert_allclose(_host(got), want, rtol=1e-9, atol=1e-9, err_msg=what)

    def load_difference(value):
        """Directional derivative of a numpy value in the load, by central differences."""
        return (value(xfrc + eps * load_direction) - value(xfrc - eps * load_direction)) / (2 * eps)

    for extra in ({}, dict(point=_points(case))):
        kw = dict(gravity=GRAVITY, f_ext=xfrc, **extra)
        pin = dict(gravity=GRAVITY, **extra)
        id_grad = m.inverse_dynamics_gradient(qpos, qvel, qacc, **kw)
        fd_grad = m.forward_dynamics_gradient(qpos, qvel, qfrc, **kw)
        Minv = h.minv(qpos, _convention="mujoco")
        pull = lambda block: np.einsum("bk,bkm->bm", weight, block)
        want = {"inverse_dynamics": (_ambient(case, pull(id_grad[:, :, :nv]), qpos), pull(id_grad[:, :, nv:]),
                                     pull(h.crba(qpos, _convention="mujoco"))),
                "forward_dynamics": (_ambient(case, pull(fd_grad[:, :, :nv]), qpos), pull(fd_grad[:, :, nv:]), pull(Minv))}
        want["aba"] = want["forward_dynamics"]
        # Negative control: holding the load in the link at the converted wrench gives another
        # configuration cotangent, so the turning of the force is in the result.
        link = h.xfrc_to_link_wrench(qpos, xfrc, _convention="mujoco", **extra)
        if not case.floating:
            link_grad = h.inverse_dynamics_gradient(qpos, qvel, qacc, gravity=GRAVITY, f_ext=link,
                                                    wrench_convention="grid_link_origin", _convention="mujoco")
            assert np.max(np.abs(pull(link_grad[:, :, :nv]) - pull(id_grad[:, :, :nv]))) > 1e-2
        for key, third in (("inverse_dynamics", qacc), ("forward_dynamics", qfrc), ("aba", qfrc)):
            numpy_value = lambda rows: (getattr(m, key)(qpos, qvel, third, gravity=GRAVITY, f_ext=rows, **extra) * weight).sum()
            want_load = load_difference(numpy_value)
            with jax.enable_x64():
                args = [jax.numpy.asarray(x) for x in (qpos, qvel, third, xfrc)]
                scalar = lambda q, v, t, x: (getattr(jh.mujoco, key)(q, v, t, f_ext=x, **pin) * jax.numpy.asarray(weight)).sum()
                for transform in (lambda f: f, jax.jit):
                    g = transform(jax.grad(scalar, argnums=(0, 1, 2, 3)))(*args)
                    for got, expected, what in zip(g, want[key], ("q", "qd", "u")):
                        close(got, expected, f"jax {key} {what}")
                    np.testing.assert_allclose((np.asarray(g[3]) * load_direction).sum(), want_load, rtol=2e-6, atol=2e-6)
                # the same cotangents through vjp and through jvp-free forward composition under vmap
                value, vjp = jax.vjp(lambda q: getattr(jh.mujoco, key)(q, args[1], args[2], f_ext=args[3], **pin), args[0])
                close(vjp(jax.numpy.asarray(weight))[0], want[key][0], f"jax vjp {key}")
                per_sample = jax.vmap(jax.grad(
                    lambda q, v, t, x, w: (getattr(jh.mujoco, key)(q, v, t, f_ext=x, **pin) * w).sum()))(
                        *args, jax.numpy.asarray(weight))
                close(per_sample, want[key][0], f"jax vmap grad {key}")
            leaves = [tensor(x).requires_grad_() for x in (qpos, qvel, third, xfrc)]
            (getattr(th.mujoco, key)(*leaves[:3], f_ext=leaves[3], **pin) * tensor(weight)).sum().backward()
            for leaf, expected, what in zip(leaves, want[key], ("q", "qd", "u")):
                close(leaf.grad, expected, f"torch {key} {what}")
            np.testing.assert_allclose((_host(leaves[3].grad) * load_direction).sum(), want_load, rtol=2e-6, atol=2e-6)
            if not case.floating:
                # the load cotangent in closed form: -G^T w for inverse dynamics, G^T Minv w for forward
                G = h.world_wrench_jacobian(case.q, **extra)
                closed = (-np.einsum("bk,bkj->bj", weight, G) if key == "inverse_dynamics"
                          else np.einsum("bk,bkm,bmj->bj", weight, Minv, G)).reshape(2, nb, 6)
                close(leaves[3].grad, closed, f"torch {key} xfrc")
                close(g[3], closed, f"jax {key} xfrc")

        # steps: cotangents of the returned state
        for scheme in _schemes(case):
            step_kw = dict(integrator_type=scheme, **kw)
            refused = ball and scheme in MULTISTAGE
            with jax.enable_x64():
                args = [jax.numpy.asarray(x) for x in (qpos, qvel, qfrc, xfrc)]
                scalar = lambda q, v, u, x: (jh.mujoco.integrator(q, v, u, DT, integrator_type=scheme, f_ext=x, **pin)
                                             * jax.numpy.asarray(state_weight)).sum()
                if refused:
                    # multistage step derivatives exist for scalar joints only, as on the numpy handle
                    with pytest.raises(NotImplementedError, match="spherical joints"):
                        jax.grad(scalar)(*args)
                    with pytest.raises(NotImplementedError, match="spherical joints"):
                        leaf = tensor(qpos).requires_grad_()
                        th.mujoco.integrator(leaf, tensor(qvel), tensor(qfrc), DT, integrator_type=scheme,
                                             f_ext=tensor(xfrc), **pin)
                    continue
                g = jax.jit(jax.grad(scalar, argnums=(0, 1, 2, 3)))(*args)
            out = m.integrator(qpos, qvel, qfrc, DT, **step_kw)
            jacobian = m.integrator_gradient(qpos, qvel, qfrc, DT, **step_kw)
            pulled = np.einsum("bo,boc->bc", _state_tangent(case, state_weight, out), jacobian)
            expected = (_ambient(case, pulled[:, :nv], qpos), pulled[:, nv:2 * nv], pulled[:, 2 * nv:])
            want_load = load_difference(lambda rows: (m.integrator(
                qpos, qvel, qfrc, DT, integrator_type=scheme, gravity=GRAVITY, f_ext=rows, **extra) * state_weight).sum())
            for got, value, what in zip(g, expected, ("q", "qd", "u")):
                close(got, value, f"jax integrator {scheme} {what}")
            np.testing.assert_allclose((np.asarray(g[3]) * load_direction).sum(), want_load, rtol=2e-6, atol=2e-6)
            leaves = [tensor(x).requires_grad_() for x in (qpos, qvel, qfrc, xfrc)]
            (th.mujoco.integrator(*leaves[:3], DT, integrator_type=scheme, f_ext=leaves[3], **pin)
             * tensor(state_weight)).sum().backward()
            for leaf, value, what in zip(leaves, expected, ("q", "qd", "u")):
                close(leaf.grad, value, f"torch integrator {scheme} {what}")
            np.testing.assert_allclose((_host(leaves[3].grad) * load_direction).sum(), want_load, rtol=2e-6, atol=2e-6)
            # plant_step is the same operator on the stacked state
            state = torch.cat((tensor(qpos), tensor(qvel)), dim=1).requires_grad_()
            (th.mujoco.plant_step(state, tensor(qfrc), DT, integrator_type=scheme, f_ext=tensor(xfrc), **pin)
             * tensor(state_weight)).sum().backward()
            close(state.grad, np.concatenate(expected[:2], axis=1), f"torch plant_step {scheme}")


# ─── the acceleration and the link-frame load are differentiable inputs ──────

def test_frameworks_differentiate_in_the_acceleration_and_the_link_load(surface_case):
    """Inverse dynamics is differentiated in the acceleration, ``d tau / d qdd = M(q)``,
    and every differentiable operator in a link-frame load, which enters through its
    generalized force ``J^T f_ext``. On the standard and the MuJoCo interface, with no
    load, a link-frame load and a world-fixed load: against the numpy handle's mass
    matrix and its ``f_ext_gradient`` blocks, and against central differences of the
    numpy values."""
    import jax
    import torch
    case = surface_case
    h = case.handle
    nq, nv, nb = h.num_joints, h.num_vel, h.num_bodies
    rng = np.random.default_rng(91)
    weight = rng.normal(size=(2, nv))
    state_weight = rng.normal(size=(2, nq + nv))
    link = rng.normal(0, 1.5, (2, 6 * nb))
    direction, load_direction = rng.normal(size=(2, nv)), rng.normal(size=(2, 6 * nb))
    eps = 1e-6
    jh = grid_rbd.get_robot(case.name, backend="jax")
    th = grid_rbd.get_robot(case.name, backend="torch")
    tensor = lambda x: torch.as_tensor(np.asarray(x), device="cuda")
    close = lambda got, want, what: np.testing.assert_allclose(_host(got), want, rtol=1e-9, atol=1e-9, err_msg=what)
    pull = lambda block: np.einsum("bk,bkm->bm", weight, block)
    blocks = h.f_ext_gradient(case.q)               # link-frame columns, standard coordinates

    def central(value, x, d):
        return (value(x + eps * d) - value(x - eps * d)) / (2 * eps)

    for mujoco in (False, True):
        conv = "mujoco" if mujoco else "pinocchio"
        view = (lambda handle: handle.mujoco) if mujoco else (lambda handle: handle)
        q, v, a, u = (case.qpos(), case.qvel(), case.qacc(), case.qfrc()) if mujoco else (case.q, case.v, case.a, case.u)
        mass = pull(h.crba(q, _convention=conv))
        loads = [("no load", {})]
        if not (mujoco and case.floating):
            # a floating base takes no link-frame load in MuJoCo coordinates
            loads.append(("link", dict(f_ext=link, **(dict(wrench_convention="grid_link_origin") if mujoco else {}))))
        if mujoco:
            loads.append(("world", dict(f_ext=case.xfrc)))

        # ── the acceleration ─────────────────────────────────────────────────
        for label, load in loads:
            what = f"{conv} {label}"
            numpy_value = lambda acc: (view(h).inverse_dynamics(q, v, acc, gravity=GRAVITY, **load) * weight).sum()
            np.testing.assert_allclose((mass * direction).sum(), central(numpy_value, a, direction), rtol=2e-6, atol=2e-6)
            with jax.enable_x64():
                J = lambda x: jax.numpy.asarray(x)
                jload = {k: J(x) if k == "f_ext" else x for k, x in load.items()}
                tau = lambda acc, w=J(weight): view(jh).inverse_dynamics(J(q), J(v), acc, gravity=GRAVITY, **jload)
                scalar = lambda acc: (tau(acc) * J(weight)).sum()
                close(jax.grad(scalar)(J(a)), mass, f"jax grad qdd {what}")
                close(jax.jit(jax.grad(scalar))(J(a)), mass, f"jax jit grad qdd {what}")
                close(jax.vjp(tau, J(a))[1](J(weight))[0], mass, f"jax vjp qdd {what}")
                per_sample = jax.vmap(jax.grad(lambda q_, v_, a_, w_, *f_: (view(jh).inverse_dynamics(
                    q_, v_, a_, gravity=GRAVITY, **(dict(jload, f_ext=f_[0]) if f_ else {})) * w_).sum(), argnums=2))
                close(per_sample(J(q), J(v), J(a), J(weight), *([jload["f_ext"]] if load else [])), mass,
                      f"jax vmap grad qdd {what}")
                # every input at once: the acceleration cotangent rides with the others
                both = jax.grad(lambda q_, a_: (view(jh).inverse_dynamics(q_, J(v), a_, gravity=GRAVITY, **jload)
                                                * J(weight)).sum(), argnums=(0, 1))(J(q), J(a))
                close(both[1], mass, f"jax grad (q, qdd) {what}")
                # the Jacobian itself is the mass matrix
                if not load:
                    jacobian = jax.jacrev(lambda a_: view(jh).inverse_dynamics(J(q[:1]), J(v[:1]), a_, gravity=GRAVITY))(J(a[:1]))
                    close(jacobian[0, :, 0, :], h.crba(q[:1], _convention=conv)[0], f"jax jacrev qdd {what}")
            tload = {k: tensor(x) if k == "f_ext" else x for k, x in load.items()}
            leaf = tensor(a).requires_grad_()
            (view(th).inverse_dynamics(tensor(q), tensor(v), leaf, gravity=GRAVITY, **tload) * tensor(weight)).sum().backward()
            close(leaf.grad, mass, f"torch backward qdd {what}")
            leaves = [tensor(x).requires_grad_() for x in (q, v, a)]
            out = view(th).inverse_dynamics(*leaves, gravity=GRAVITY, **tload)
            got = torch.autograd.grad(out, leaves, grad_outputs=tensor(weight))
            close(got[2], mass, f"torch autograd.grad qdd {what}")
            close(got[1], pull(view(h).inverse_dynamics_gradient(q, v, a, gravity=GRAVITY, **load)[:, :, nv:]),
                  f"torch autograd.grad qd {what}")

        # ── an omitted acceleration is a constant zero ───────────────────────
        bias_gradient = view(h).inverse_dynamics_gradient(q, v, gravity=GRAVITY)
        with jax.enable_x64():
            g = jax.grad(lambda v_: (view(jh).inverse_dynamics(jax.numpy.asarray(q), v_, gravity=GRAVITY)
                                     * jax.numpy.asarray(weight)).sum())(jax.numpy.asarray(v))
        close(g, pull(bias_gradient[:, :, nv:]), f"jax bias qd {conv}")
        leaf = tensor(v).requires_grad_()
        (view(th).inverse_dynamics(tensor(q), leaf, gravity=GRAVITY) * tensor(weight)).sum().backward()
        close(leaf.grad, pull(bias_gradient[:, :, nv:]), f"torch bias qd {conv}")

        # ── the link-frame load ──────────────────────────────────────────────
        if mujoco and case.floating:
            continue
        selector = dict(wrench_convention="grid_link_origin") if mujoco else {}
        kw = dict(gravity=GRAVITY, **selector)
        want = {"inverse_dynamics": pull(blocks["dtau_dfext"]), "forward_dynamics": pull(blocks["dqdd_dfext"])}
        want["aba"] = want["forward_dynamics"]
        for key, third in (("inverse_dynamics", a), ("forward_dynamics", u), ("aba", u)):
            numpy_value = lambda rows: (getattr(view(h), key)(q, v, third, f_ext=rows, **kw) * weight).sum()
            np.testing.assert_allclose((want[key] * load_direction).sum(), central(numpy_value, link, load_direction),
                                       rtol=2e-6, atol=2e-6)
            with jax.enable_x64():
                args = [jax.numpy.asarray(x) for x in (q, v, third, link)]
                scalar = lambda q_, v_, t_, f_: (getattr(view(jh), key)(q_, v_, t_, f_ext=f_, **kw) * jax.numpy.asarray(weight)).sum()
                for transform in (lambda f: f, jax.jit):
                    close(transform(jax.grad(scalar, argnums=3))(*args), want[key], f"jax {key} f_ext {conv}")
                close(jax.vmap(jax.grad(lambda q_, v_, t_, f_, w_: (
                    getattr(view(jh), key)(q_, v_, t_, f_ext=f_, **kw) * w_).sum(), argnums=3))(
                        *args, jax.numpy.asarray(weight)), want[key], f"jax vmap {key} f_ext {conv}")
                # the per-body layout (B, NB, 6) gets its cotangent in the same layout
                shaped = jax.grad(scalar, argnums=3)(*args[:3], args[3].reshape(2, nb, 6))
                close(shaped, want[key].reshape(2, nb, 6), f"jax {key} f_ext per body {conv}")
            leaves = [tensor(x).requires_grad_() for x in (q, v, third, link)]
            (getattr(view(th), key)(*leaves[:3], f_ext=leaves[3], **kw) * tensor(weight)).sum().backward()
            close(leaves[3].grad, want[key], f"torch {key} f_ext {conv}")
            # the load cotangent does not disturb the others
            gradient = getattr(view(h), ("forward_dynamics" if key == "aba" else key) + "_gradient")(
                q, v, third, f_ext=link, **kw)
            close(leaves[1].grad, pull(gradient[:, :, nv:]), f"torch {key} qd under a link load {conv}")

        for scheme in _schemes(case):
            step_kw = dict(integrator_type=scheme, **kw)
            numpy_value = lambda rows: (view(h).integrator(q, v, u, DT, f_ext=rows, **step_kw) * state_weight).sum()
            with jax.enable_x64():
                args = [jax.numpy.asarray(x) for x in (q, v, u, link)]
                scalar = lambda q_, v_, u_, f_: (view(jh).integrator(q_, v_, u_, DT, f_ext=f_, **step_kw)
                                                 * jax.numpy.asarray(state_weight)).sum()
                if scheme in MULTISTAGE:
                    # the load acts at every stage: no cotangent, and an error instead of a zero
                    with pytest.raises(NotImplementedError, match="multistage"):
                        jax.grad(scalar, argnums=3)(*args)
                    leaves = [tensor(x).requires_grad_() for x in (q, v, u, link)]
                    out = view(th).integrator(*leaves[:3], DT, f_ext=leaves[3], **step_kw)
                    with pytest.raises(NotImplementedError, match="multistage"):
                        (out * tensor(state_weight)).sum().backward()
                    if nq != nv:
                        continue          # multistage step derivatives exist for scalar joints only
                    # with the load held constant the step still differentiates in the state
                    jacobian = view(h).integrator_gradient(q, v, u, DT, f_ext=link, **step_kw)
                    out_np = view(h).integrator(q, v, u, DT, f_ext=link, **step_kw)
                    pulled = np.einsum("bo,boc->bc", _state_tangent(case, state_weight, out_np) if mujoco else
                                       _standard_state_tangent(case, state_weight, out_np), jacobian)
                    close(jax.grad(scalar, argnums=2)(*args), pulled[:, 2 * nv:], f"jax integrator {scheme} u {conv}")
                    leaf = tensor(u).requires_grad_()
                    (view(th).integrator(tensor(q), tensor(v), leaf, DT, f_ext=tensor(link), **step_kw)
                     * tensor(state_weight)).sum().backward()
                    close(leaf.grad, pulled[:, 2 * nv:], f"torch integrator {scheme} u {conv}")
                    continue
                g = jax.jit(jax.grad(scalar, argnums=3))(*args)
            # one evaluation of the dynamics: the load adds J^T f_ext to u
            jacobian = view(h).integrator_gradient(q, v, u, DT, f_ext=link, **step_kw)
            out_np = view(h).integrator(q, v, u, DT, f_ext=link, **step_kw)
            tangent = _state_tangent(case, state_weight, out_np) if mujoco else _standard_state_tangent(case, state_weight, out_np)
            through_u = np.einsum("bo,boc->bc", tangent, jacobian)[:, 2 * nv:]
            expected = -np.einsum("bk,bkm->bm", through_u, blocks["dtau_dfext"])
            np.testing.assert_allclose((expected * load_direction).sum(), central(numpy_value, link, load_direction),
                                       rtol=2e-6, atol=2e-6)
            close(g, expected, f"jax integrator {scheme} f_ext {conv}")
            leaves = [tensor(x).requires_grad_() for x in (q, v, u, link)]
            (view(th).integrator(*leaves[:3], DT, f_ext=leaves[3], **step_kw) * tensor(state_weight)).sum().backward()
            close(leaves[3].grad, expected, f"torch integrator {scheme} f_ext {conv}")
            close(leaves[2].grad, through_u, f"torch integrator {scheme} u under a link load {conv}")

    # nonlinear_effects has no backward pass; under a world-fixed load its difference with the
    # applied force would carry the force term alone, so both surfaces refuse instead
    qpos, qvel = case.qpos(), case.qvel()
    leaf = tensor(qpos).requires_grad_()
    with pytest.raises(NotImplementedError, match="nonlinear_effects has no backward pass"):
        th.mujoco.nonlinear_effects(leaf, tensor(qvel), gravity=GRAVITY, f_ext=tensor(case.xfrc))
    # the refusal is for a live graph: under no_grad the same inputs give the detached value
    with torch.no_grad():
        value = th.mujoco.nonlinear_effects(leaf, tensor(qvel), gravity=GRAVITY, f_ext=tensor(case.xfrc))
        stepped = {s: th.mujoco.integrator(leaf, tensor(qvel), tensor(case.qfrc()), DT, integrator_type=s,
                                           gravity=GRAVITY, f_ext=tensor(case.xfrc)) for s in _schemes(case)}
    assert not value.requires_grad
    np.testing.assert_array_equal(_host(value), _host(th.mujoco.nonlinear_effects(
        leaf.detach(), tensor(qvel), gravity=GRAVITY, f_ext=tensor(case.xfrc))))
    for scheme, step in stepped.items():
        assert not step.requires_grad, scheme
        np.testing.assert_array_equal(_host(step), _host(th.mujoco.integrator(
            leaf.detach(), tensor(qvel), tensor(case.qfrc()), DT, integrator_type=scheme, gravity=GRAVITY,
            f_ext=tensor(case.xfrc))), err_msg=scheme)
    with jax.enable_x64(), pytest.raises(ValueError, match="cannot be differentiated"):
        jax.grad(lambda q_: jh.mujoco.nonlinear_effects(q_, jax.numpy.asarray(qvel), gravity=GRAVITY,
                                                         f_ext=jax.numpy.asarray(case.xfrc)).sum())(jax.numpy.asarray(qpos))


# ─── MuJoCo itself ───────────────────────────────────────────────────────────

class _Mujoco:
    """MuJoCo's own model of a case's URDF, matched to the robot as registered:
    its gravity, and joint damping and friction loss as registered (this module
    registers without ``use_joint_dynamics``, so both are zero). The floating
    model keeps links joined by fixed joints as separate bodies, so the rows are
    mapped by name and the forces act at MuJoCo's body centres of mass through
    ``point``. States stay inside the joint limits and every joint moves."""

    def __init__(self, case):
        import re
        import mujoco
        self.mujoco, self.case = mujoco, case
        h = case.handle
        text = re.sub(r"<(visual|collision)>.*?</\1>", "", _urdf(case.model).read_text(), flags=re.S)
        spec = mujoco.MjSpec.from_string(text)
        mine = h.project_body_names()
        if case.floating:
            spec.compiler.fusestatic = False
            spec.body(mine[0]).add_freejoint()
        self.model = model = spec.compile()
        model.opt.gravity[:] = (0.0, 0.0, GRAVITY)
        model.dof_damping[:] = 0.0
        model.dof_frictionloss[:] = 0.0
        model.opt.timestep = DT
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        self.data = mujoco.MjData(model)
        self.names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(model.nbody)]
        self.rows = [self.names.index(n) for n in mine]
        assert model.nq == h.num_joints and model.nv == h.num_vel
        self.point = model.body_ipos[self.rows].copy()
        rng = np.random.default_rng(19)
        first = 1 if case.floating else 0
        lo, hi = model.jnt_range[first:, 0], model.jnt_range[first:, 1]
        limited = model.jnt_limited[first:].astype(bool)
        joints = lambda: np.where(limited, lo + (hi - lo) * rng.uniform(0.3, 0.7, lo.size), rng.uniform(-0.5, 0.5, lo.size))
        root = lambda: np.concatenate((rng.uniform(-0.5, 0.5, 3), (lambda p: p / np.linalg.norm(p))(rng.normal(size=4))))
        self.qpos = np.stack([np.concatenate((root(), joints())) if case.floating else joints() for _ in range(2)])
        self.qvel = rng.uniform(0.5, 1.5, (2, model.nv)) * rng.choice([-1.0, 1.0], (2, model.nv))
        self.qfrc = rng.uniform(-1.0, 1.0, (2, model.nv))
        self.xfrc = rng.uniform(-3.0, 3.0, (2, h.num_bodies, 6))

    def _set(self, qpos, qvel, qfrc, raw):
        d = self.data
        d.qpos[:], d.qvel[:], d.qfrc_applied[:] = qpos, qvel, qfrc
        d.xfrc_applied[:] = raw

    def acceleration(self, i, raw, *, qpos=None, qvel=None, qfrc=None):
        self._set(self.qpos[i] if qpos is None else qpos, self.qvel[i] if qvel is None else qvel,
                  self.qfrc[i] if qfrc is None else qfrc, raw)
        self.mujoco.mj_forward(self.model, self.data)
        assert self.data.nefc == 0          # no limit or contact is active
        return self.data.qacc.copy()

    def step(self, i, raw):
        self._set(self.qpos[i], self.qvel[i], self.qfrc[i], raw)
        self.mujoco.mj_step(self.model, self.data)
        return np.concatenate((self.data.qpos, self.data.qvel))

    def force_at(self, i, xfrc, point):
        """Generalized force of world rows acting at link-frame points, from MuJoCo's ``mj_applyFT``."""
        mujoco = self.mujoco
        self._set(self.qpos[i], self.qvel[i], 0.0, 0.0)
        mujoco.mj_forward(self.model, self.data)
        total = np.zeros(self.model.nv)
        for row, body in enumerate(self.rows):
            where = self.data.xpos[body] + self.data.xmat[body].reshape(3, 3) @ point[row]
            mujoco.mj_applyFT(self.model, self.data, xfrc[row, :3].copy(), xfrc[row, 3:].copy(), where, body, total)
        return total

    def moved(self, i, direction, eps):
        """``qpos`` of row ``i`` displaced along a tangent direction, by MuJoCo's own retract."""
        qpos = self.qpos[i].copy()
        self.mujoco.mj_integratePos(self.model, qpos, direction, eps)
        return qpos


@pytest.mark.parametrize("floating", [False, True], ids=["fixed", "floating"])
def test_against_mujoco(floating):
    """The signed-axis arm, fixed and floating, directly against MuJoCo in MuJoCo's own
    coordinates, at 1e-6 relative (MuJoCo reads the URDF in single precision):
    acceleration, the Euler step, the rows of a raw ``xfrc_applied`` mapped by name,
    a point of application (``mj_applyFT``), and the first-order and mixed
    derivatives against central differences of MuJoCo's acceleration."""
    import jax
    case = Case("signed_axis_arm", floating)
    h, mj = case.handle, _Mujoco(case)
    m, nq, nv = h.mujoco, h.num_joints, h.num_vel
    zero = np.zeros((len(mj.names), 6))
    raw = np.stack([h.xfrc_to_mujoco(mj.names, mj.xfrc[i]) for i in range(2)])
    load = np.stack([h.xfrc_from_mujoco(mj.names, raw[i]) for i in range(2)])
    np.testing.assert_array_equal(load, mj.xfrc)
    free = np.stack([mj.acceleration(i, zero) for i in range(2)])
    forced = np.stack([mj.acceleration(i, raw[i]) for i in range(2)])
    scale = np.abs(forced).max()
    tol = 1e-6 * scale
    assert np.abs(forced - free).max() > 1.0
    kw = dict(gravity=GRAVITY, f_ext=load, point=mj.point)
    np.testing.assert_allclose(m.forward_dynamics(mj.qpos, mj.qvel, mj.qfrc, gravity=GRAVITY), free, rtol=0, atol=tol)
    np.testing.assert_allclose(m.forward_dynamics(mj.qpos, mj.qvel, mj.qfrc, **kw), forced, rtol=0, atol=tol)
    np.testing.assert_allclose(m.aba(mj.qpos, mj.qvel, mj.qfrc, **kw), forced, rtol=0, atol=tol)
    # inverse dynamics returns the applied joint force at MuJoCo's acceleration
    np.testing.assert_allclose(m.inverse_dynamics(mj.qpos, mj.qvel, forced, **kw), mj.qfrc, rtol=0,
                               atol=1e-6 * max(1.0, np.abs(m.inverse_dynamics(mj.qpos, mj.qvel, forced, gravity=GRAVITY)).max()))
    # MuJoCo's Euler step without joint damping is the semi-implicit Euler step
    stepped = np.stack([mj.step(i, raw[i]) for i in range(2)])
    np.testing.assert_allclose(m.integrator(mj.qpos, mj.qvel, mj.qfrc, DT, integrator_type="semi_implicit_euler", **kw),
                               stepped, rtol=0, atol=1e-6 * np.abs(stepped).max())
    # the same rows acting at another point of every body: MuJoCo's own generalized force
    other = mj.point + np.random.default_rng(23).normal(0, 0.15, mj.point.shape)
    at_point = np.stack([mj.acceleration(i, zero, qfrc=mj.qfrc[i] + mj.force_at(i, mj.xfrc[i], other)) for i in range(2)])
    assert np.abs(at_point - forced).max() > 1.0
    np.testing.assert_allclose(m.forward_dynamics(mj.qpos, mj.qvel, mj.qfrc, gravity=GRAVITY, f_ext=load, point=other),
                               at_point, rtol=0, atol=1e-6 * np.abs(at_point).max())
    # the load's generalized force itself, in MuJoCo coordinates
    applied = np.stack([mj.force_at(i, mj.xfrc[i], other) for i in range(2)])
    tau_free = m.inverse_dynamics(mj.qpos, mj.qvel, forced, gravity=GRAVITY)
    np.testing.assert_allclose(
        tau_free - m.inverse_dynamics(mj.qpos, mj.qvel, forced, gravity=GRAVITY, f_ext=load, point=other), applied,
        rtol=0, atol=1e-6 * np.abs(applied).max())

    # first order: MuJoCo's acceleration differenced along its own retract and in velocity
    grad = m.forward_dynamics_gradient(mj.qpos, mj.qvel, mj.qfrc, **kw)
    mixed = m.xfrc_gradient(mj.qpos, point=mj.point)
    eps = 1e-6
    rng = np.random.default_rng(29)
    for i in range(2):
        direction = rng.normal(size=nv)
        dq = (mj.acceleration(i, raw[i], qpos=mj.moved(i, direction, eps))
              - mj.acceleration(i, raw[i], qpos=mj.moved(i, direction, -eps))) / (2 * eps)
        dv = (mj.acceleration(i, raw[i], qvel=mj.qvel[i] + eps * direction)
              - mj.acceleration(i, raw[i], qvel=mj.qvel[i] - eps * direction)) / (2 * eps)
        np.testing.assert_allclose(grad[i][:, :nv] @ direction, dq, rtol=0, atol=2e-6 * max(1.0, np.abs(dq).max()))
        np.testing.assert_allclose(grad[i][:, nv:] @ direction, dv, rtol=0, atol=2e-6 * max(1.0, np.abs(dv).max()))
        # acceleration per unit row, and its configuration derivative (the mixed block)
        row = rng.normal(size=mj.xfrc[i].shape)
        push = lambda qpos=None: (mj.acceleration(i, h.xfrc_to_mujoco(mj.names, row), qpos=qpos)
                                  - mj.acceleration(i, zero, qpos=qpos))
        response = push()
        np.testing.assert_allclose(mixed["dqdd_dxfrc"][i] @ row.ravel(), response, rtol=0,
                                   atol=1e-6 * np.abs(response).max())
        dmixed = (push(mj.moved(i, direction, eps)) - push(mj.moved(i, direction, -eps))) / (2 * eps)
        np.testing.assert_allclose(np.einsum("ifk,f,k->i", mixed["dqdd_dxfrc_dq"][i], row.ravel(), direction), dmixed,
                                   rtol=0, atol=2e-6 * max(1.0, np.abs(dmixed).max()))
    if floating:
        return      # the jax and torch handles need the kernel twins on a floating base
    for name, surface, cast in _surfaces(case):
        with jax.enable_x64():
            got = surface.mujoco.forward_dynamics(cast(mj.qpos), cast(mj.qvel), cast(mj.qfrc), gravity=GRAVITY,
                                                  f_ext=cast(load), point=other)
            np.testing.assert_allclose(_host(got), at_point, rtol=0, atol=1e-6 * np.abs(at_point).max(), err_msg=name)
