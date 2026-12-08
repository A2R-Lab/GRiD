"""World-fixed loads on three robot classes the other force modules do not build.

``test_mujoco_world_wrench_fp32.py`` runs the MuJoCo external-force surface
(``xfrc_applied`` rows, ``wrench_convention="mujoco_world_com"``) on fixed-base
arms, a floating arm and a fixed-base ball joint. This module adds, in single
precision, the precision of the signed receipt:

``floating ball``     the floating ``mixed_spherical_arm``: a free root whose
                      tree also holds a ball joint. The generator ports inverse
                      and forward dynamics and their gradients for it and
                      refuses the rest by name; it never gets the MuJoCo kernel
                      twins, so the numpy handle composes every MuJoCo
                      coordinate result on the host.
``prismatic root``    ``skew_rail`` of ``test_root_translation_offset_invariance``:
                      a rail along a skew axis mounted at a rotated, offset
                      origin, a second prismatic joint on the cart, then two
                      revolute joints. Its base position comes from prismatic
                      joints, not from a free joint.
``coupled chains``    the chains of ``polynomial_coupling_model``: polynomial
                      followers, where the derivative of a world-fixed load is
                      refused by name, and the same chain with the constant
                      ratios 2 and -1.5, where every method runs.

Oracles are double precision. MuJoCo itself (``mj_forward``, ``mj_inverse``,
``mj_step``, ``mj_applyFT``) is the first one wherever MuJoCo can hold the
robot: directly for the first two classes, through ``test_mujoco_direct.Direct``,
and for the coupled chains on the full spanning tree (the same URDF without its
``<mimic>`` elements) projected by hand onto the independent coordinates,
``tau = Gamma^T ID_full(gamma(q), Gamma v, Gamma a + dGamma/dq v v)``, with the
coupling polynomial read from the parsed joints. ``RBDReference`` and its
``WorldWrenchView`` are the second oracle, and the only one for the analytic
second order of the coupled chain's remaining blocks and for its steps. No
expectation is a difference of single-precision values.

Tolerance: ``TOL`` of ``test_mujoco_world_wrench_fp32.py`` relative to the scale
of the quantity. The largest error measured on these robots is 2.3e-6 of the
scale (the configuration block of ``idsva_so`` on the rail).

Every refusal met on these classes is asserted by its exception type and text
(``test_*_refusals``); none is a skip.
"""
import contextlib
import copy
import io
import re

import grid_rbd
import mujoco
import numpy as np
import pytest

from test.cuda_equivalents.polynomial_coupling_model import polynomial_chain_urdf

from .test_mujoco_direct import (DT, STENCIL, EPS, EPS2, Direct, _close, _first_differences, check_first_order,
                                 check_force_configuration_block, check_second_order)
from .test_mujoco_world_wrench import ALGORITHMS, GRAVITY
from .test_mujoco_world_wrench_fp32 import (OFFSETS, TOL, SingleCase, _first_order_oracle, _load, _mj, _quiet, _single,
                                            _stack, _surfaces, check_adapters, check_cotangents, check_derivatives,
                                            check_force_gradients, check_omitted_acceleration, check_steps,
                                            check_thread_counts, check_translated_base, check_values, check_world_form)
from .test_mujoco_world_wrench_frameworks import _host
from .test_polynomial_coupling_handle import _SUPPORTED as POLYNOMIAL_ALGORITHMS
from .test_root_translation_offset_invariance import _SKEW_RAIL

pytestmark = pytest.mark.python_wrappers

# what the generator ports for a ball joint behind a free root
FLOATING_BALL_ALGORITHMS = ["inverse_dynamics", "forward_dynamics", "crba", "minv",
                            "inverse_dynamics_gradient", "forward_dynamics_gradient"]
SCHEMES = ("semi_implicit_euler", "euler", "rk4")


def _numpy(x):
    return np.asarray(x, np.float32)


# ─── a free root with a ball joint in the tree ───────────────────────────────

@pytest.fixture(scope="module")
def floating_ball(tmp_path_factory):
    """The floating ``mixed_spherical_arm`` and MuJoCo's model of it. The MuJoCo
    kernel twins are requested, as by default, and are not generated."""
    case = SingleCase("mixed_spherical_arm", True, twins=True, algorithms=FLOATING_BALL_ALGORITHMS)
    return Direct(case.model, True, tmp_path_factory.mktemp("classes_floating_ball"), case=case)


def check_floating_ball_values(direct, report=_quiet):
    """``forward_dynamics``, ``inverse_dynamics`` and ``nonlinear_effects`` of the
    numpy handle against ``mj_forward`` and ``mj_inverse``, without a load, under
    ``xfrc_applied`` and under the rows at a caller's points."""
    case, view = direct.case, direct.case.handle.mujoco
    qpos, qvel, qacc, qfrc = direct.qpos, direct.qvel, direct.qacc, direct.qfrc
    still, free = np.zeros(direct.nv), None
    for label, xfrc, point in case.loads():
        forward, inverse, _ = _mj(direct, xfrc, point)
        acc = direct.rows_of(forward)
        if xfrc is None:
            free = acc
        else:
            assert np.max(np.abs(acc - free)) > 1.0             # the load matters
        kw = _load(_numpy, xfrc, point)
        _close(report, f"forward_dynamics against mj_forward, {label}",
               view.forward_dynamics(qpos, qvel, qfrc, **kw), acc, TOL)
        _close(report, f"inverse_dynamics against mj_inverse, {label}",
               view.inverse_dynamics(qpos, qvel, qacc, **kw), direct.rows_of(inverse), TOL)
        _close(report, f"nonlinear_effects against mj_inverse at zero qacc, {label}",
               view.nonlinear_effects(qpos, qvel, **kw), direct.rows_of(lambda i: inverse(i, still)), TOL)


def check_floating_ball_first_order(direct, report=_quiet):
    """Both gradients of the numpy handle: against central differences of
    ``mj_forward`` and ``mj_inverse`` in MuJoCo's tangent space with the load held
    fixed in the world, and entry by entry against the reference through its
    coordinate transforms, at the baked centres of mass and at a caller's points.
    Without the kernel twins an unloaded MuJoCo-coordinate gradient is asked for
    as a zero load, which the host composition serves."""
    case, view = direct.case, direct.case.handle.mujoco
    qpos, qvel, qacc, qfrc = direct.qpos, direct.qvel, direct.qacc, direct.qfrc
    for label, xfrc in (("zero load on the host path", np.zeros_like(case.xfrc)), ("xfrc_applied", case.xfrc)):
        kw = dict(gravity=GRAVITY, f_ext=xfrc)
        want = direct.rows_of(lambda i: _first_differences(
            direct, lambda q, v, u: direct.mj_forward(q, v, u, xfrc[i]), qpos[i], qvel[i], qfrc[i], "qv"))
        _close(report, f"forward_dynamics_gradient against differences of mj_forward, {label}",
               view.forward_dynamics_gradient(qpos, qvel, qfrc, **kw), want, TOL)
        want = direct.rows_of(lambda i: _first_differences(
            direct, lambda q, v, a: direct.mj_inverse(q, v, a, xfrc[i]), qpos[i], qvel[i], qacc[i], "qv"))
        _close(report, f"inverse_dynamics_gradient against differences of mj_inverse, {label}",
               view.inverse_dynamics_gradient(qpos, qvel, qacc, **kw), want, TOL)
    for label, xfrc, point in case.loads()[1:]:
        want_id, want_fd = _stack(lambda i: _first_order_oracle(case, case.oracle(i, xfrc, point), i))
        kw = _load(_numpy, xfrc, point)
        _close(report, f"inverse_dynamics_gradient against the reference, {label}",
               view.inverse_dynamics_gradient(qpos, qvel, qacc, **kw), want_id, TOL)
        _close(report, f"forward_dynamics_gradient against the reference, {label}",
               view.forward_dynamics_gradient(qpos, qvel, qfrc, **kw), want_fd, TOL)
    # the load is in the configuration block: the unloaded gradient is another matrix
    free = view.inverse_dynamics_gradient(qpos, qvel, qacc, gravity=GRAVITY, f_ext=np.zeros_like(case.xfrc))
    assert np.max(np.abs(free - want_id)) > 1e-2


def check_floating_ball_frameworks(direct, report=_quiet):
    """jax and torch. Their MuJoCo interface under a world-fixed load composes the
    kernel twins, which this class does not have, so the load goes through the
    adapter: ``xfrc_to_link_wrench`` on the device, then the standard interface
    with the link-frame wrench. The result, turned into MuJoCo's coordinates in
    double, is compared with ``mj_forward`` and ``mj_inverse`` under
    ``xfrc_applied``."""
    case = direct.case
    forward, inverse, _ = _mj(direct, case.xfrc, None)
    acc, tau = direct.rows_of(forward), direct.rows_of(inverse)
    for name, handle, cast in _surfaces(case)[1:]:
        link = handle.xfrc_to_link_wrench(cast(case.q), cast(case.xfrc))
        got = _host(handle.forward_dynamics(cast(case.q), cast(case.v), cast(case.u), gravity=GRAVITY, f_ext=link))
        _close(report, f"{name} forward_dynamics at the adapter's wrench against mj_forward, xfrc_applied",
               np.stack([case.acc_out(got[i].astype(np.float64), i) for i in range(2)]), acc, TOL)
        got = _host(handle.inverse_dynamics(cast(case.q), cast(case.v), cast(case.a), gravity=GRAVITY, f_ext=link))
        _close(report, f"{name} inverse_dynamics at the adapter's wrench against mj_inverse, xfrc_applied",
               np.stack([case.tau_out(got[i].astype(np.float64), i) for i in range(2)]), tau, TOL)


def check_floating_ball_order(direct, report=_quiet):
    """The ball joint's quaternion is ``wxyz`` on the MuJoCo interface behind a
    free root as well: MuJoCo's own ``qpos`` is the right input, and the same
    numbers with the ball block in the standard ``xyzw`` order are another
    configuration."""
    case, view = direct.case, direct.case.handle.mujoco
    balls = [block for block in case.descriptor["configuration_layout"] if block["kind"] == "spherical"]
    assert len(balls) == 1 and balls[0]["q_start"] >= 7
    start = balls[0]["q_start"]
    wrong = direct.qpos.copy()
    wrong[:, start:start + 4] = direct.qpos[:, [start + 1, start + 2, start + 3, start]]
    np.testing.assert_array_equal(wrong[:, start:start + 4], case.q[:, start:start + 4])
    kw = dict(gravity=GRAVITY, f_ext=case.xfrc)
    tau = direct.rows_of(_mj(direct, case.xfrc, None)[1])
    _close(report, "inverse_dynamics at MuJoCo's qpos against mj_inverse, xfrc_applied",
           view.inverse_dynamics(direct.qpos, direct.qvel, direct.qacc, **kw), tau, TOL)
    assert np.max(np.abs(view.inverse_dynamics(wrong, direct.qvel, direct.qacc, **kw) - tau)) > 1e-2


def floating_ball_translated(direct, offset):
    """``{name: (result, double-precision oracle)}`` with the base of the first row
    ``offset`` metres from the world origin; nothing here depends on it."""
    from RBDReference.equivalents import mujoco_wrench as mw
    case, h = direct.case, direct.case.handle
    m = h.mujoco
    xfrc = case.xfrc[:1]
    qvel, qacc, qfrc = direct.qvel[:1], direct.qacc[:1], direct.qfrc[:1]
    qpos = direct.qpos[:1].copy()
    qpos[:, :3] = _single(offset * np.array([0.6, -0.48, 0.64]))
    moved = copy.copy(case)
    moved.q = q = case.from_mujoco(qpos)
    _, C, H = mw.applied_force_world_form(case.ref, q[0], xfrc[0])
    id_grad, fd_grad = _first_order_oracle(moved, moved.oracle(0, xfrc), 0)
    load = dict(gravity=GRAVITY, f_ext=xfrc)
    out = {"world_wrench_jacobian": (h.world_wrench_jacobian(q), -mw.xfrc_gradient(case.ref, q[0])["dtau_dxfrc"]),
           "world_wrench_gradient": (h.world_wrench_gradient(q, xfrc), C),
           "world_wrench_hessian": (h.world_wrench_hessian(q, xfrc), H),
           "forward_dynamics": (m.forward_dynamics(qpos, qvel, qfrc, **load),
                                direct.mj_forward(qpos[0], qvel[0], qfrc[0], xfrc[0])),
           "inverse_dynamics": (m.inverse_dynamics(qpos, qvel, qacc, **load),
                                direct.mj_inverse(qpos[0], qvel[0], qacc[0], xfrc[0])),
           "inverse_dynamics_gradient": (m.inverse_dynamics_gradient(qpos, qvel, qacc, **load), id_grad),
           "forward_dynamics_gradient": (m.forward_dynamics_gradient(qpos, qvel, qfrc, **load), fd_grad)}
    return {name: (_host(value).reshape(np.shape(want)), want) for name, (value, want) in out.items()}


def check_floating_ball_translated(direct, report=_quiet):
    """The same bits wherever the base is, and within tolerance of the
    double-precision oracle evaluated there."""
    home = floating_ball_translated(direct, 0.0)
    for offset in OFFSETS:
        for name, (value, want) in floating_ball_translated(direct, offset).items():
            _close(report, f"{name} with the base at {offset:g} m, xfrc_applied", value, want, TOL)
            np.testing.assert_array_equal(value, home[name][0], err_msg=f"{name} with the base at {offset:g} m")


def test_floating_ball_values_against_mujoco(floating_ball):
    check_floating_ball_values(floating_ball)


def test_floating_ball_first_order_against_mujoco_and_the_reference(floating_ball):
    check_floating_ball_first_order(floating_ball)


def test_floating_ball_force_gradients_and_world_form_kernels(floating_ball):
    """``f_ext_gradient``, ``xfrc_gradient`` and the three world-form kernels on
    numpy, jax and torch against the reference, with and without a point."""
    check_force_gradients(floating_ball)
    check_world_form(floating_ball)


def test_floating_ball_on_jax_and_torch_through_the_adapter(floating_ball):
    check_floating_ball_frameworks(floating_ball)


def test_floating_ball_reads_mujoco_order(floating_ball):
    check_floating_ball_order(floating_ball)


def test_floating_ball_gives_the_same_bits_at_any_base_position(floating_ball):
    check_floating_ball_translated(floating_ball)


def test_floating_ball_refusals(floating_ball):
    """What this class refuses, by name. The generator: second order, the
    integrators and their derivatives, ``aba`` and the ``nonlinear_effects``
    kernel. The library: no MuJoCo kernel twins, so an unloaded MuJoCo-coordinate
    derivative on any handle and a world-fixed load on jax and torch."""
    import jax
    import torch
    case, h = floating_ball.case, floating_ball.case.handle
    qpos, qvel, qacc, qfrc = floating_ball.qpos, floating_ball.qvel, floating_ball.qacc, floating_ball.qfrc
    for algorithm in ("idsva_so_body_frame", "fdsva_so", "integrator", "integrator_gradient", "integrator_hessian",
                      "aba", "nonlinear_effects"):
        with pytest.raises(NotImplementedError, match="ball\\) joint behind a floating base.*" + algorithm):
            grid_rbd.register_robot("classes_floating_ball_refused", str(case.path), dtype="float32", max_batch_size=2,
                                    floating_base=True, algorithm_list=FLOATING_BALL_ALGORITHMS + [algorithm])
    # the twins were requested and are not there
    assert not any(getattr(h._runner, flag) for flag in dir(h._runner) if flag.startswith("has_") and flag.endswith("_mujoco"))
    m = h.mujoco
    with pytest.raises(NotImplementedError, match="ball joint"):
        m.inverse_dynamics_gradient(qpos, qvel, qacc, gravity=GRAVITY)
    with pytest.raises(NotImplementedError, match="ball joint"):
        m.forward_dynamics_gradient(qpos, qvel, qfrc, gravity=GRAVITY)
    # methods the build does not hold say so
    load = dict(gravity=GRAVITY, f_ext=case.xfrc)
    state = np.concatenate((qpos, qvel), axis=1)
    for method, call in (("idsva_so", lambda: m.idsva_so(qpos, qvel, qacc, **load)),
                         ("idsva_so", lambda: m.fdsva_so(qpos, qvel, qfrc, **load)),
                         ("aba", lambda: m.aba(qpos, qvel, qfrc, **load)),
                         ("integrator", lambda: m.integrator(qpos, qvel, qfrc, DT, **load)),
                         ("integrator_gradient", lambda: m.integrator_gradient(qpos, qvel, qfrc, DT, **load)),
                         ("plant_step_hessian", lambda: m.plant_step_hessian(state, qfrc, DT, **load))):
        with pytest.raises(RuntimeError, match=method + " not built into this robot|does not export " + method):
            call()
    for name, handle, cast in _surfaces(case)[1:]:
        args = (cast(qpos), cast(qvel), cast(qacc))
        with pytest.raises(NotImplementedError, match="MuJoCo kernel twins.*ball joint"):
            handle.mujoco.inverse_dynamics(*args, gravity=GRAVITY, f_ext=cast(case.xfrc))
        with pytest.raises(NotImplementedError, match="MuJoCo kernel twins.*ball joint"):
            handle.mujoco.forward_dynamics(cast(qpos), cast(qvel), cast(qfrc), gravity=GRAVITY, f_ext=cast(case.xfrc))
    del jax, torch


# ─── a base position that comes from prismatic joints ────────────────────────

@pytest.fixture(scope="module")
def rail(tmp_path_factory):
    """``skew_rail`` in single precision and MuJoCo's model of the same URDF."""
    from grid_codegen.helpers._topology_helpers import _root_translation_joints
    tmp = tmp_path_factory.mktemp("classes_rail")
    path = tmp / "skew_rail.urdf"
    path.write_text(_SKEW_RAIL)
    case = SingleCase("skew_rail", False, path=path)
    robot = case.ref.robot
    names = [robot.get_joint_by_id(j).get_name() for j in range(robot.get_num_bodies())]
    assert names[:2] == ["rail", "slide"] and _root_translation_joints(robot, len(names)) == {0, 1}
    return Direct(case.model, False, tmp, case=case)


def _place_rail(qpos, offset):
    """Both root translation coordinates ``offset`` metres out (the rail one way,
    the slide the other): the base is that far from the world origin."""
    qpos[:, 0] = _single(offset)
    qpos[:, 1] = _single(-0.4 * offset)


def test_rail_values_and_steps_against_mujoco(rail):
    check_values(rail)
    check_steps(rail)


def test_rail_first_order_against_differences_of_mujoco(rail):
    check_first_order(rail, tol=TOL)


def test_rail_second_order_against_second_differences_of_mujoco(rail):
    check_second_order(rail, tol=TOL)
    check_force_configuration_block(rail, tol=TOL)


def test_rail_derivatives_against_the_reference(rail):
    check_derivatives(rail)


def test_rail_force_gradients_and_world_form_kernels(rail):
    check_force_gradients(rail)
    check_world_form(rail)


def test_rail_cotangents_on_jax_and_torch(rail):
    check_cotangents(rail)


def test_rail_omitted_acceleration_and_adapters(rail):
    check_omitted_acceleration(rail)
    check_adapters(rail)


def test_rail_kernels_return_the_same_bits_at_any_thread_count(rail):
    check_thread_counts(rail)


def test_rail_gives_the_same_bits_wherever_the_prismatic_root_is(rail):
    """The translated-base control of the floating arm, with the translation
    coming from the two root prismatic joints: 3 m, 10 m and 1000 m out, every
    result is the same bits as at zero and within tolerance of the
    double-precision oracle evaluated at that position."""
    check_translated_base(rail, place=_place_rail)
    # the control means something: the joints were moved, and MuJoCo sees the move
    far = rail.qpos[:1].copy()
    _place_rail(far, OFFSETS[-1])
    assert abs(far[0, 0] - rail.qpos[0, 0]) > 900.0
    d = rail._set(far[0], 0.0, 0.0, 0.0)
    mujoco.mj_forward(rail.m, d)
    assert np.min(np.linalg.norm(d.xpos[rail.rows], axis=1)) > 600.0


# ─── joint couplings: polynomial followers and constant ratios ───────────────

class Coupled:
    """One coupled chain: the handle on its independent coordinates, the
    reference, MuJoCo's model of the full spanning tree, and a two-row state."""

    def __init__(self, kind, tmp):
        from RBDReference import RBDReference
        from URDFParser import URDFParser
        text = polynomial_chain_urdf(kind)
        self.kind, self.polynomial = kind, kind == "polynomial"
        self.path = tmp / f"{kind}_chain.urdf"
        self.path.write_text(text)
        with contextlib.redirect_stdout(io.StringIO()):
            self.robot = robot = URDFParser().parse(str(self.path), floating_base=False)
        self.ref = RBDReference(robot)
        assert (self.ref._embedding is not None) == self.polynomial
        # the polynomial chain with the options of test_polynomial_coupling_handle: one library
        self.name = f"world_wrench_{kind}_chain_float32"
        self.handle = h = grid_rbd.register_robot(
            name=self.name, urdf_path=str(self.path), floating_base=False, max_batch_size=8,
            algorithm_list=POLYNOMIAL_ALGORITHMS if self.polynomial else ALGORITHMS, enable_mujoco_kernels=False)
        self.nv, self.nb = h.num_vel, h.num_bodies
        assert (h.num_joints, self.nv, self.nb) == (2, 2, 4)
        # MuJoCo holds the tree, not the couplings: the same URDF without them
        full = tmp / f"{kind}_chain_full.urdf"
        full.write_text(re.sub(r"<mimic[^>]*/>", "", text))
        assert "mimic" not in full.read_text() and text.count("<mimic") == 2
        self.m = m = mujoco.MjModel.from_xml_path(str(full))
        self.d = mujoco.MjData(m)
        m.opt.gravity[:] = [0.0, 0.0, GRAVITY]
        m.dof_damping[:] = 0.0
        m.dof_frictionloss[:] = 0.0
        self.joints = [robot.get_joint_by_id(j) for j in range(self.nb)]
        assert [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)] == \
            [joint.get_name() for joint in self.joints]
        assert m.nv == self.nb and m.ngeom == 0 and not np.any(m.dof_armature)
        self.slot = [int(np.ravel(robot.get_joint_index_v(j))[0]) for j in range(self.nb)]
        self.follower = [bool(getattr(joint, "is_mimic", False)) for joint in self.joints]
        assert sum(self.follower) == 2
        self.rows = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, joint.get_child()) for joint in self.joints]
        rng = np.random.default_rng(2207)
        self.q, self.v, self.a, self.u = _single(rng.normal(0, 0.5, (4, 2, self.nv)))
        self.xfrc = _single(rng.normal(0, 1.5, (2, self.nb, 6)))
        self.point = _single(h.xfrc_points + rng.normal(0, 0.2, (self.nb, 3)))

    # ── the couplings, from the parsed joints ─────────────────────────────
    def expand(self, q, v, a):
        """The full tree's ``(qpos, qvel, qacc)`` and ``Gamma = d qpos / d q``."""
        full, gamma = np.zeros((3, self.nb)), np.zeros((self.nb, self.nv))
        for j, joint in enumerate(self.joints):
            k = self.slot[j]
            if self.follower[j]:
                alpha, curve = joint.coupling_alpha(q[k]), joint.coupling_alpha_d(q[k])
                full[:, j] = joint.coupling_value(q[k]), alpha * v[k], alpha * a[k] + curve * v[k] ** 2
            else:
                alpha = 1.0
                full[:, j] = q[k], v[k], a[k]
            gamma[j, k] = alpha
        return full[0], full[1], full[2], gamma

    # ── MuJoCo on the full tree, projected ────────────────────────────────
    def mj_inverse(self, q, v, a, xfrc=None, point=None):
        """The independent joint forces that produce ``a`` next to world rows on the
        bodies: ``Gamma^T`` of MuJoCo's inverse dynamics of the full tree, the
        load's generalized force taken off with ``mj_applyFT`` at each body's
        centre of mass (``xipos``) or at a link-frame point."""
        m, d = self.m, self.d
        qpos, qvel, qacc, gamma = self.expand(q, v, a)
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc[:] = qpos, qvel, qacc
        mujoco.mj_inverse(m, d)
        assert d.nefc == 0, "a constraint is active"
        load = np.zeros(m.nv)
        if xfrc is not None:
            for row, body in enumerate(self.rows):
                where = d.xipos[body] if point is None else d.xpos[body] + d.xmat[body].reshape(3, 3) @ point[row]
                mujoco.mj_applyFT(m, d, xfrc[row, :3].copy(), xfrc[row, 3:].copy(), np.array(where), body, load)
        return gamma.T @ (d.qfrc_inverse - load)

    def mj_forward(self, q, v, u, xfrc=None, point=None):
        """The acceleration under ``u``: the projected inverse dynamics is affine in
        the acceleration, so its bias and its columns give the reduced system."""
        bias = self.mj_inverse(q, v, np.zeros(self.nv), xfrc, point)
        mass = np.stack([self.mj_inverse(q, v, unit, xfrc, point) - bias for unit in np.eye(self.nv)], axis=1)
        return np.linalg.solve(mass, u - bias)

    # ── the reference ─────────────────────────────────────────────────────
    def oracle(self, i, xfrc=None, point=None):
        from RBDReference.equivalents.mujoco_wrench import WorldWrenchView
        return self.ref if xfrc is None else WorldWrenchView(self.ref, xfrc[i], point=point)

    def loads(self):
        return (("no load", None, None), ("xfrc_applied", self.xfrc, None),
                ("xfrc_applied at a point", self.xfrc, self.point))

    def surfaces(self):
        import jax
        import torch
        return (("numpy", self.handle, _numpy),
                ("jax", grid_rbd.get_robot(self.name, backend="jax"), lambda x: jax.numpy.asarray(_numpy(x))),
                ("torch", grid_rbd.get_robot(self.name, backend="torch"),
                 lambda x: torch.as_tensor(_numpy(x), device="cuda")))


@pytest.fixture(scope="module")
def chains(tmp_path_factory):
    built = {}

    def get(kind):
        if kind not in built:
            built[kind] = Coupled(kind, tmp_path_factory.mktemp("classes_" + kind))
        return built[kind]

    return get


@pytest.fixture(scope="module", params=["polynomial", "linear"])
def chain(request, chains):
    return chains(request.param)


@pytest.fixture(scope="module")
def polynomial(chains):
    return chains("polynomial")


@pytest.fixture(scope="module")
def linear(chains):
    return chains("linear")


def _rows(fn):
    return np.stack([np.asarray(fn(i), np.float64) for i in range(2)])


def check_chain_values(chain, report=_quiet):
    """``inverse_dynamics``, ``forward_dynamics``, ``aba`` and
    ``nonlinear_effects`` of the numpy handle against MuJoCo's full tree projected
    onto the independent coordinates, and against the reference; without a load,
    under ``xfrc_applied`` and at a caller's points."""
    q, v, a, u = chain.q, chain.v, chain.a, chain.u
    view, still, free = chain.handle.mujoco, np.zeros(chain.nv), None
    for label, xfrc, point in chain.loads():
        row = (lambda i: None) if xfrc is None else (lambda i: xfrc[i])
        tau = _rows(lambda i: chain.mj_inverse(q[i], v[i], a[i], row(i), point))
        acc = _rows(lambda i: chain.mj_forward(q[i], v[i], u[i], row(i), point))
        bias = _rows(lambda i: chain.mj_inverse(q[i], v[i], still, row(i), point))
        if xfrc is None:
            free = acc
        else:
            assert np.max(np.abs(acc - free)) > 1.0             # the load matters
        kw = _load(_numpy, xfrc, point)
        got = {"inverse_dynamics": (view.inverse_dynamics(q, v, a, **kw), tau),
               "forward_dynamics": (view.forward_dynamics(q, v, u, **kw), acc),
               "aba": (view.aba(q, v, u, **kw), acc),
               "nonlinear_effects": (view.nonlinear_effects(q, v, **kw), bias)}
        for method, (value, want) in got.items():
            _close(report, f"{method} against MuJoCo's full tree, projected, {label}", value, want, TOL)
        oracle = lambda i: chain.oracle(i, xfrc, point)
        _close(report, f"inverse_dynamics against the reference, {label}", got["inverse_dynamics"][0],
               _rows(lambda i: np.ravel(oracle(i).inverse_dynamics(q[i], v[i], a[i], gravity=GRAVITY)[0])), TOL)
        _close(report, f"forward_dynamics against the reference, {label}", got["forward_dynamics"][0],
               _rows(lambda i: np.ravel(oracle(i).forward_dynamics(q[i], v[i], u[i], gravity=GRAVITY))), TOL)
    # the two oracles agree with each other far inside the tolerance
    tau = _rows(lambda i: chain.mj_inverse(q[i], v[i], a[i], chain.xfrc[i]))
    ref = _rows(lambda i: np.ravel(chain.oracle(i, chain.xfrc).inverse_dynamics(q[i], v[i], a[i], gravity=GRAVITY)[0]))
    _close(report, "the reference against MuJoCo's full tree, projected, xfrc_applied", ref, tau, 1e-7)


def check_chain_steps(chain, report=_quiet):
    """The steps under the load. A step that evaluates the dynamics once is its
    definition applied to MuJoCo's projected acceleration; every scheme is
    compared with the reference, which converts the rows at each stage."""
    q, v, u = chain.q, chain.v, chain.u
    state = np.concatenate((q, v), axis=1)
    view = chain.handle.mujoco
    for label, xfrc, point in chain.loads()[:2]:
        kw = _load(_numpy, xfrc, point)
        row = (lambda i: None) if xfrc is None else (lambda i: xfrc[i])
        acc = _rows(lambda i: chain.mj_forward(q[i], v[i], u[i], row(i)))
        by_hand = {"semi_implicit_euler": np.concatenate((q + DT * (v + DT * acc), v + DT * acc), axis=1),
                   "euler": np.concatenate((q + DT * v, v + DT * acc), axis=1)}
        for scheme in SCHEMES:
            got = view.integrator(q, v, u, DT, integrator_type=scheme, **kw)
            want = _rows(lambda i: chain.oracle(i, xfrc).integrator(q[i], v[i], u[i], DT, scheme, gravity=GRAVITY))
            _close(report, f"integrator {scheme} against the reference, {label}", got, want, TOL)
            np.testing.assert_array_equal(view.plant_step(state, u, DT, integrator_type=scheme, **kw), got)
            if scheme in by_hand:
                _close(report, f"integrator {scheme} against MuJoCo's projected acceleration, {label}",
                       got, by_hand[scheme], TOL)


def check_chain_frameworks(chain, report=_quiet):
    """jax and torch under ``xfrc_applied``. The constant ratios: values against
    MuJoCo's projection, and the cotangents of inverse dynamics in the
    configuration and in the load against the reference's analytic derivatives.
    The polynomial followers: the world-fixed load composes the map from the rows
    to the generalized force, which is not generated, and is refused by name."""
    import jax
    import torch
    from RBDReference.equivalents import mujoco_wrench as mw
    q, v, a, u, xfrc = chain.q, chain.v, chain.a, chain.u, chain.xfrc
    tau = _rows(lambda i: chain.mj_inverse(q[i], v[i], a[i], xfrc[i]))
    acc = _rows(lambda i: chain.mj_forward(q[i], v[i], u[i], xfrc[i]))
    weight = _single(np.random.default_rng(78).normal(size=(2, chain.nv)))
    for name, handle, cast in chain.surfaces()[1:]:
        view, kw = handle.mujoco, dict(gravity=GRAVITY, f_ext=cast(xfrc))
        if chain.polynomial:
            for call in (lambda: view.inverse_dynamics(cast(q), cast(v), cast(a), **kw),
                         lambda: view.forward_dynamics(cast(q), cast(v), cast(u), **kw),
                         lambda: view.integrator(cast(q), cast(v), cast(u), DT, **kw)):
                with pytest.raises(NotImplementedError, match="polynomial joint coupling"):
                    call()
            # without a load the handle serves the chain
            free = _rows(lambda i: chain.mj_inverse(q[i], v[i], a[i]))
            _close(report, f"{name} inverse_dynamics against MuJoCo's full tree, projected, no load",
                   _host(view.inverse_dynamics(cast(q), cast(v), cast(a), gravity=GRAVITY)), free, TOL)
            continue
        _close(report, f"{name} inverse_dynamics against MuJoCo's full tree, projected, xfrc_applied",
               _host(view.inverse_dynamics(cast(q), cast(v), cast(a), **kw)), tau, TOL)
        _close(report, f"{name} forward_dynamics against MuJoCo's full tree, projected, xfrc_applied",
               _host(view.forward_dynamics(cast(q), cast(v), cast(u), **kw)), acc, TOL)
        want_q = np.einsum("bk,bkm->bm", weight, _rows(lambda i: np.asarray(chain.oracle(i, xfrc).inverse_dynamics_gradient(
            q[i], v[i], a[i], gravity=GRAVITY))[:, :chain.nv]))
        want_x = np.einsum("bk,bkm->bm", weight, _rows(
            lambda i: mw.xfrc_gradient(chain.ref, q[i])["dtau_dxfrc"])).reshape(2, chain.nb, 6)
        if name == "jax":
            scalar = lambda pos, rows: (view.inverse_dynamics(pos, cast(v), cast(a), gravity=GRAVITY, f_ext=rows)
                                        * cast(weight)).sum()
            got_q, got_x = jax.jit(jax.grad(scalar, argnums=(0, 1)))(cast(q), cast(xfrc))
        else:
            pos, rows = cast(q).requires_grad_(), cast(xfrc).requires_grad_()
            (view.inverse_dynamics(pos, cast(v), cast(a), gravity=GRAVITY, f_ext=rows) * cast(weight)).sum().backward()
            got_q, got_x = pos.grad, rows.grad
        _close(report, f"{name} cotangent of inverse_dynamics in q against the reference, xfrc_applied",
               _host(got_q), want_q, TOL)
        _close(report, f"{name} cotangent of inverse_dynamics in xfrc against the reference, xfrc_applied",
               _host(got_x), want_x, TOL)
    del torch


def _differences(fn, x, eps=EPS):
    """Central differences of ``fn`` along every coordinate of ``x``, as columns."""
    return np.stack([(fn(x + eps * unit) - fn(x - eps * unit)) / (2 * eps) for unit in np.eye(len(x))], axis=1)


def _second_differences(fn, x, column, direction):
    """Nested fourth-order central differences of ``fn`` at ``x``: the derivative
    along ``direction`` of the derivative along ``column``."""
    total = 0.0
    for outer, outer_weight in STENCIL:
        for inner, inner_weight in STENCIL:
            total = total + outer_weight * inner_weight * fn(x + EPS2 * (outer * direction + inner * column))
    return total / EPS2 ** 2


def check_linear_first_order(chain, report=_quiet):
    """Constant ratios 2 and -1.5, which enter the derivative of the load once
    per index: both gradients against central differences of MuJoCo's projection
    and against the reference, the step Jacobians, the force gradients and the
    world-form kernels against the reference."""
    from RBDReference.equivalents import mujoco_wrench as mw
    q, v, a, u, nv = chain.q, chain.v, chain.a, chain.u, chain.nv
    h, view = chain.handle, chain.handle.mujoco
    for label, xfrc, point in chain.loads():
        kw = _load(_numpy, xfrc, point)
        row = (lambda i: None) if xfrc is None else (lambda i: xfrc[i])
        oracle = lambda i: chain.oracle(i, xfrc, point)
        got_id = view.inverse_dynamics_gradient(q, v, a, **kw)
        got_fd = view.forward_dynamics_gradient(q, v, u, **kw)
        want = _rows(lambda i: np.hstack((
            _differences(lambda x: chain.mj_inverse(x, v[i], a[i], row(i), point), q[i]),
            _differences(lambda x: chain.mj_inverse(q[i], x, a[i], row(i), point), v[i]))))
        _close(report, f"inverse_dynamics_gradient against differences of MuJoCo's projection, {label}", got_id, want, TOL)
        want = _rows(lambda i: np.hstack((
            _differences(lambda x: chain.mj_forward(x, v[i], u[i], row(i), point), q[i]),
            _differences(lambda x: chain.mj_forward(q[i], x, u[i], row(i), point), v[i]))))
        _close(report, f"forward_dynamics_gradient against differences of MuJoCo's projection, {label}", got_fd, want, TOL)
        _close(report, f"inverse_dynamics_gradient against the reference, {label}", got_id,
               _rows(lambda i: oracle(i).inverse_dynamics_gradient(q[i], v[i], a[i], gravity=GRAVITY)), TOL)
        _close(report, f"forward_dynamics_gradient against the reference, {label}", got_fd,
               _rows(lambda i: np.hstack(oracle(i).forward_dynamics_gradient(q[i], v[i], u[i], gravity=GRAVITY))), TOL)
        for scheme in SCHEMES:
            _close(report, f"integrator_gradient {scheme} against the reference, {label}",
                   view.integrator_gradient(q, v, u, DT, integrator_type=scheme, **kw),
                   _rows(lambda i: oracle(i).integrator_gradient(q[i], v[i], u[i], DT, scheme, gravity=GRAVITY)), TOL)
    for label, point in (("", None), (" at a point", chain.point)):
        got = view.xfrc_gradient(q, point=point)
        want = [mw.xfrc_gradient(chain.ref, q[i], point=point) for i in range(2)]
        assert set(got) == set(want[0])
        for key in want[0]:
            _close(report, f"xfrc_gradient {key} against the reference{label}", got[key], _rows(lambda i: want[i][key]), TOL)
        form = [mw.applied_force_world_form(chain.ref, q[i], chain.xfrc[i], point=point) for i in range(2)]
        kw = {} if point is None else dict(point=point)
        _close(report, f"world_wrench_jacobian against the reference{label}", h.world_wrench_jacobian(q, **kw),
               _rows(lambda i: -want[i]["dtau_dxfrc"]), TOL)
        _close(report, f"world_wrench_gradient against the reference{label}", h.world_wrench_gradient(q, chain.xfrc, **kw),
               _rows(lambda i: form[i][1]), TOL)
        _close(report, f"world_wrench_hessian against the reference{label}", h.world_wrench_hessian(q, chain.xfrc, **kw),
               _rows(lambda i: form[i][2]), TOL)
    # the ratio is in the load's derivative: C of the chain is not C of the tree read on two columns
    C = h.world_wrench_gradient(q, chain.xfrc)
    want = _rows(lambda i: -_differences(
        lambda x: chain.mj_inverse(x, v[i], a[i], chain.xfrc[i]) - chain.mj_inverse(x, v[i], a[i]), q[i]))
    _close(report, "world_wrench_gradient against differences of MuJoCo's projected load", C, want, TOL)
    link = [chain.ref.f_ext_gradient(q[i]) for i in range(2)]
    got = h.f_ext_gradient(q)
    assert set(got) == set(link[0])
    for key in link[0]:
        _close(report, f"f_ext_gradient {key} against the reference", got[key], _rows(lambda i: link[i][key]), TOL)


def check_linear_second_order(chain, report=_quiet):
    """The eight second-order blocks and the step Hessians under the load against
    the reference, and the two configuration blocks against nested differences of
    MuJoCo's projection."""
    q, v, a, u, nv = chain.q, chain.v, chain.a, chain.u, chain.nv
    view = chain.handle.mujoco
    state = np.concatenate((q, v), axis=1)
    rng = np.random.default_rng(1714)
    column, direction = rng.normal(size=(2, 2, nv)) / np.sqrt(nv)
    for label, xfrc, point in chain.loads():
        kw = _load(_numpy, xfrc, point)
        row = (lambda i: None) if xfrc is None else (lambda i: xfrc[i])
        oracle = lambda i: chain.oracle(i, xfrc, point)
        id_so = view.idsva_so(q, v, a, **kw)
        fd_so = view.fdsva_so(q, v, u, **kw)
        for block, title in enumerate(("dq dq", "dv dq", "dv dv", "dM/dq")):
            _close(report, f"idsva_so {title} against the reference, {label}", id_so[block],
                   _rows(lambda i: oracle(i).idsva_so(q[i], v[i], a[i], gravity=GRAVITY)[block]), TOL)
        for block, title in enumerate(("dq dq", "dv dq", "dv dv", "du dq")):
            _close(report, f"fdsva_so {title} against the reference, {label}", fd_so[block],
                   _rows(lambda i: oracle(i).fdsva_so(q[i], v[i], u[i], gravity=GRAVITY)[block]), TOL)
        want = _rows(lambda i: _second_differences(
            lambda x: chain.mj_inverse(x, v[i], a[i], row(i), point), q[i], column[i], direction[i]))
        _close(report, f"idsva_so dq dq against second differences of MuJoCo's projection, {label}",
               np.einsum("bijk,bj,bk->bi", id_so[0], column, direction), want, TOL, scale=np.max(np.abs(id_so[0])))
        want = _rows(lambda i: _second_differences(
            lambda x: chain.mj_forward(x, v[i], u[i], row(i), point), q[i], column[i], direction[i]))
        _close(report, f"fdsva_so dq dq against second differences of MuJoCo's projection, {label}",
               np.einsum("bijk,bj,bk->bi", fd_so[0], column, direction), want, TOL, scale=np.max(np.abs(fd_so[0])))
        for scheme in SCHEMES[:2]:
            _close(report, f"plant_step_hessian {scheme} against the reference, {label}",
                   view.plant_step_hessian(state, u, DT, integrator_type=scheme, **kw),
                   _rows(lambda i: oracle(i).plant_step_hessian(q[i], v[i], u[i], DT, scheme, gravity=GRAVITY)), TOL)
    # the load is in the configuration block
    loaded = view.idsva_so(q, v, a, gravity=GRAVITY, f_ext=chain.xfrc)[0]
    assert np.max(np.abs(loaded - view.idsva_so(q, v, a, gravity=GRAVITY)[0])) > 1e-2


def test_chain_values_against_mujoco_and_the_reference(chain):
    check_chain_values(chain)


def test_chain_steps(chain):
    check_chain_steps(chain)


def test_chain_on_jax_and_torch(chain):
    check_chain_frameworks(chain)


def test_linear_chain_first_order(linear):
    check_linear_first_order(linear)


def test_linear_chain_second_order(linear):
    check_linear_second_order(linear)


def test_polynomial_chain_refusals(polynomial):
    """Polynomial followers: values and steps under a world-fixed load run; its
    derivative does not, and says so by name on every method that needs it. The
    unloaded gradients and the link-frame load keep working, against differences
    of MuJoCo's projection. Second order is refused by the generator."""
    chain = polynomial
    q, v, a, u = chain.q, chain.v, chain.a, chain.u
    h, view = chain.handle, chain.handle.mujoco
    load = dict(gravity=GRAVITY, f_ext=chain.xfrc)
    state = np.concatenate((q, v), axis=1)
    refused = {
        "inverse_dynamics_gradient": lambda **kw: view.inverse_dynamics_gradient(q, v, a, **load, **kw),
        "forward_dynamics_gradient": lambda **kw: view.forward_dynamics_gradient(q, v, u, **load, **kw),
        "integrator_gradient": lambda **kw: view.integrator_gradient(q, v, u, DT, **load, **kw),
        "plant_step_gradient": lambda **kw: view.plant_step_gradient(state, u, DT, **load, **kw),
        "xfrc_gradient": lambda **kw: view.xfrc_gradient(q, **kw),
        "world_wrench_jacobian": lambda **kw: h.world_wrench_jacobian(q, **kw),
        "world_wrench_gradient": lambda **kw: h.world_wrench_gradient(q, chain.xfrc, **kw),
        "world_wrench_hessian": lambda **kw: h.world_wrench_hessian(q, chain.xfrc, **kw)}
    for method, call in refused.items():
        for kw in ({}, dict(point=chain.point)):
            with pytest.raises(NotImplementedError, match="polynomial joint coupling"):
                call(**kw)
    # a refusal leaves the handle usable, and the unloaded gradient is right
    want = _rows(lambda i: np.hstack((
        _differences(lambda x: chain.mj_inverse(x, v[i], a[i]), q[i]),
        _differences(lambda x: chain.mj_inverse(q[i], x, a[i]), v[i]))))
    _close(_quiet, "inverse_dynamics_gradient against differences of MuJoCo's projection, no load",
           view.inverse_dynamics_gradient(q, v, a, gravity=GRAVITY), want, TOL)
    want = _rows(lambda i: np.hstack((
        _differences(lambda x: chain.mj_forward(x, v[i], u[i]), q[i]),
        _differences(lambda x: chain.mj_forward(q[i], x, u[i]), v[i]))))
    _close(_quiet, "forward_dynamics_gradient against differences of MuJoCo's projection, no load",
           view.forward_dynamics_gradient(q, v, u, gravity=GRAVITY), want, TOL)
    # the generator refuses second order and the step Hessian for a polynomial follower
    for algorithm in ("idsva_so_body_frame", "fdsva_so", "integrator_hessian"):
        with pytest.raises(NotImplementedError, match="polynomial couplings.*" + algorithm.split("_body")[0]):
            grid_rbd.register_robot(name="classes_polynomial_refused", urdf_path=str(chain.path), floating_base=False,
                                    max_batch_size=8, algorithm_list=POLYNOMIAL_ALGORITHMS + [algorithm],
                                    enable_mujoco_kernels=False)
    for method, call in (("idsva_so", lambda: view.idsva_so(q, v, a, **load)),
                         ("fdsva_so", lambda: view.fdsva_so(q, v, u, **load)),
                         ("plant_step_hessian", lambda: view.plant_step_hessian(state, u, DT, **load))):
        with pytest.raises(RuntimeError, match=method + " not built into this robot|does not export " + method):
            call()
