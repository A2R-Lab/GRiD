"""The MuJoCo interfaces against MuJoCo itself.

``test_mujoco_world_wrench.py`` checks the MuJoCo-convention paths against
``RBDReference`` seen through the reference's own coordinate transforms, which
the bindings port. Here the oracle is the ``mujoco`` package: ``mj_forward``,
``mj_inverse`` and ``mj_step`` on a model loaded from the same URDF, with and
without ``xfrc_applied``, and central differences of those three functions in
MuJoCo's tangent space (``mj_integratePos`` / ``mj_differentiatePos``) with the
load held fixed in the world. Nothing in the expectations passes through the
reference or the bindings' transforms.

The robots are registered through ``test_mujoco_world_wrench.Case``, with the
same names and options, so the compiled libraries are the ones that module
builds. The floating arm is compared twice: built without the MuJoCo kernel
twins, where the host composition serves every MuJoCo-coordinate derivative,
and built with them (the library ``test_mujoco_world_wrench.twin_case``
builds), where the unloaded calls run the kernel twins. The twins are otherwise
compared only with the reference's transforms. The registration requests no
joint damping or friction, so the MuJoCo model's ``dof_damping`` and
``dof_frictionloss`` are set to zero; gravity is matched; the states lie inside the joint limits and no constraint is active
(asserted).

Which steps correspond. MuJoCo's ``mjINT_EULER`` updates the velocity first and
integrates the position with the new velocity: with zero joint damping this is
the library's ``semi_implicit_euler``, compared through ``mj_step``. The
library's ``euler`` integrates the position with the old velocity; MuJoCo has
no such integrator, so it is compared with ``mj_forward`` and
``mj_integratePos`` composed by hand, not with ``mj_step``. MuJoCo's
``mjINT_RK4`` is compared with ``rk4`` where the library computes it under the
MuJoCo convention (see ``RK4``). ``implicit`` and ``implicitfast`` have no
counterpart in the library, and ``constant_acceleration``, ``midpoint`` and
``trapezoidal`` have none in MuJoCo.

``mj_inverse`` returns the total generalized force, the load's part included.
The joint force next to the load is that total minus the load's generalized
force from MuJoCo's ``mj_applyFT``; a second check needs no such subtraction:
``mj_forward`` driven by the library's inverse-dynamics force returns ``qacc``.

Second order is compared with nested central differences of the MuJoCo values
themselves (a fourth-order stencil in each of two directions), the inner
difference taken in the tangent basis of the moved configuration, which is the
definition the second-order tensors and the step Hessian use.
"""
import mujoco
import numpy as np
import pytest

from test.python_wrappers.test_mujoco_world_wrench import Case, GRAVITY, TWIN_ALGORITHMS, _urdf

pytestmark = [pytest.mark.python_wrappers, pytest.mark.fp64_alpha]

MODELS = [("signed_axis_arm", False), ("signed_axis_arm", True), ("mixed_spherical_arm", False)]
DT = 0.01
# Values and steps. Measured agreement is 1e-13 relative on the arm and 1e-10 on the
# robot with a ball joint, whose links have products of inertia: MuJoCo keeps each
# inertia as principal moments and a frame, which reproduces the URDF tensor to 3e-10.
VALUE_TOL = 1e-8
# the single-stage schemes and what stands for each on the MuJoCo side
SCHEMES = ("semi_implicit_euler", "euler")
# first differences: step and tolerance of the sibling module's central differences
EPS, FD_TOL = 1e-6, 2e-6
# nested (second) differences of MuJoCo values: fourth-order stencil in each direction
EPS2, FD2_TOL = 2e-3, 2e-6
STENCIL = ((-2, 1 / 12), (-1, -8 / 12), (1, 8 / 12), (2, -1 / 12))


class Direct:
    """One ``Case`` and the MuJoCo model of the same URDF."""

    def __init__(self, model, floating, tmp, *, twins=False, case=None):
        if case is None:
            case = Case(model, floating, twins=True, algorithms=TWIN_ALGORITHMS) if twins else Case(model, floating)
        self.case = case
        self.h, self.floating, self.twins = case.handle, floating, twins
        self.label = f"{model}-{'floating' if floating else 'fixed'}" + ("-twins" if twins else "")
        robot = case.ref.robot
        path = _urdf(model)
        if floating:
            # the same links behind a free joint: MuJoCo reads a URDF "floating" joint as one
            roots = [robot.get_joint_by_id(j).get_child() for j in range(robot.get_num_bodies())
                     if robot.get_parent_id(j) < 0]
            assert len(roots) == 1
            text = path.read_text().replace(
                "</robot>", '  <link name="mujoco_world"/>\n  <joint name="mujoco_free" type="floating">\n'
                f'    <parent link="mujoco_world"/>\n    <child link="{roots[0]}"/>\n  </joint>\n</robot>')
            path = tmp / f"{model}_floating.urdf"
            path.write_text(text)
        self.m = m = mujoco.MjModel.from_xml_path(str(path))
        self.d = mujoco.MjData(m)
        m.opt.gravity[:] = [0.0, 0.0, GRAVITY]
        # Case registers without joint damping or friction
        m.dof_damping[:] = 0.0
        m.dof_frictionloss[:] = 0.0
        assert (m.nq, m.nv) == (self.h.num_joints, self.h.num_vel)
        assert m.ngeom == 0 and m.nu == 0 and not np.any(m.dof_armature) and not np.any(m.jnt_stiffness)
        # rows of xfrc are project bodies; map them to MuJoCo bodies by link name
        names = [robot.get_joint_by_id(j).get_child() for j in range(robot.get_num_bodies())]
        self.rows = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) for name in names]
        assert min(self.rows) > 0 and len(set(self.rows)) == len(names) == m.nbody - 1
        self.nq, self.nv = m.nq, m.nv
        self.qpos, self.qvel, self.qacc, self.qfrc = case.qpos(), case.qvel(), case.qacc(), case.qfrc()
        # inside the joint limits
        for joint in range(m.njnt):
            if m.jnt_limited[joint]:
                value = self.qpos[:, m.jnt_qposadr[joint]]
                assert np.all(value > m.jnt_range[joint, 0] + 0.1) and np.all(value < m.jnt_range[joint, 1] - 0.1)

    # ── MuJoCo ────────────────────────────────────────────────────────────
    def _set(self, qpos, qvel, qfrc, xfrc):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        d.qpos[:], d.qvel[:], d.qfrc_applied[:] = qpos, qvel, qfrc
        d.xfrc_applied[:] = 0.0
        d.xfrc_applied[self.rows] = xfrc
        return d

    def mj_forward(self, qpos, qvel, qfrc, xfrc):
        d = self._set(qpos, qvel, qfrc, xfrc)
        mujoco.mj_forward(self.m, d)
        assert d.nefc == 0, "a constraint is active"
        return d.qacc.copy()

    def mj_inverse(self, qpos, qvel, qacc, xfrc):
        """The joint force that produces ``qacc`` next to the load. ``mj_inverse``
        returns the total generalized force, the load's included; the load's part
        is taken off with MuJoCo's own ``mj_applyFT`` at each body's ``xipos``."""
        d = self._set(qpos, qvel, 0.0, xfrc)
        d.qacc[:] = qacc
        mujoco.mj_inverse(self.m, d)
        assert d.nefc == 0, "a constraint is active"
        load = np.zeros(self.nv)
        for body in self.rows:
            mujoco.mj_applyFT(self.m, d, d.xfrc_applied[body, :3].copy(), d.xfrc_applied[body, 3:].copy(),
                              d.xipos[body].copy(), body, load)
        return d.qfrc_inverse - load

    def mj_next(self, qpos, qvel, qfrc, xfrc, scheme, dt=DT):
        """The next ``(qpos, qvel)``: ``mj_step`` for the schemes MuJoCo has, and for
        ``euler`` the hand composition of ``mj_forward`` and ``mj_integratePos``."""
        if scheme == "euler":
            qacc = self.mj_forward(qpos, qvel, qfrc, xfrc)
            return self.retract(qpos, np.asarray(qvel, float), dt), qvel + dt * qacc
        m, d = self.m, self._set(qpos, qvel, qfrc, xfrc)
        m.opt.timestep = dt
        m.opt.integrator = {"semi_implicit_euler": mujoco.mjtIntegrator.mjINT_EULER,
                            "rk4": mujoco.mjtIntegrator.mjINT_RK4}[scheme]
        mujoco.mj_step(m, d)
        assert d.nefc == 0, "a constraint is active"
        return d.qpos.copy(), d.qvel.copy()

    def retract(self, qpos, tangent, scale=1.0):
        out = np.array(qpos, dtype=float)
        mujoco.mj_integratePos(self.m, out, np.ascontiguousarray(tangent, dtype=float), scale)
        return out

    def difference(self, origin, qpos):
        """The tangent at ``origin`` that reaches ``qpos``."""
        out = np.zeros(self.nv)
        mujoco.mj_differentiatePos(self.m, out, 1.0, np.ascontiguousarray(origin), np.ascontiguousarray(qpos))
        return out

    def mj_step_tangent(self, origin, qpos, qvel, qfrc, xfrc, scheme):
        """The step's output as ``[tangent from origin; velocity]``."""
        pos, vel = self.mj_next(qpos, qvel, qfrc, xfrc, scheme)
        return np.concatenate((self.difference(origin, pos), vel))

    def loads(self):
        return (("no load", np.zeros_like(self.case.xfrc)), ("xfrc_applied", self.case.xfrc))

    def load_args(self, label, xfrc, *, value=False):
        """Keyword arguments of one library call. Without a load the call passes no
        ``f_ext``, except on the floating base without the MuJoCo kernel twins for
        steps and derivatives: those unloaded methods need the twins, so there they
        take an explicit zero load through the world-load path. With the twins the
        unloaded call runs the kernel twin and the loaded one the host composition."""
        if label == "no load" and (value or not self.floating or self.twins):
            return dict(gravity=GRAVITY)
        return dict(gravity=GRAVITY, f_ext=xfrc)

    def rows_of(self, fn):
        return np.stack([fn(i) for i in range(2)])


def _rk4(direct):
    """Where the library computes ``rk4`` under the MuJoCo convention with a world
    load: a fixed base (multistage schemes are refused on a floating base there)."""
    return not direct.floating


@pytest.fixture(scope="module", params=MODELS, ids=lambda m: f"{m[0]}-{'floating' if m[1] else 'fixed'}")
def direct(request, tmp_path_factory):
    return Direct(*request.param, tmp_path_factory.mktemp("mujoco_direct"))


@pytest.fixture(scope="module")
def twin_direct(tmp_path_factory):
    """The floating arm built with the MuJoCo kernel twins: an unloaded
    MuJoCo-coordinate call runs the twin of its kernel."""
    return Direct("signed_axis_arm", True, tmp_path_factory.mktemp("mujoco_direct_twins"), twins=True)


def _close(report, name, got, want, tol, scale=None):
    """Maximum error and the scale of the quantity, reported and bounded by
    ``tol`` relative to that scale."""
    got, want = np.asarray(got), np.asarray(want)
    scale = float(np.max(np.abs(want))) if scale is None else float(scale)
    error = float(np.max(np.abs(got - want)))
    report(name, error, scale)
    assert got.shape == want.shape, name
    assert error <= tol * max(1.0, scale), f"{name}: error {error:.3e}, scale {scale:.3e}"
    return error


def check_model(direct, report=lambda *a: None):
    """The point a row of ``xfrc_applied`` acts at: the centre of mass of the
    project body, fixed-joint children merged, is MuJoCo's ``body_ipos``."""
    from RBDReference.equivalents.mujoco_wrench import _link_frames
    com = _link_frames(direct.case.ref, direct.case.q[0])[1]
    _close(report, "body centre of mass against body_ipos", com, direct.m.body_ipos[direct.rows], 1e-9)
    inertia = [np.asarray(direct.case.ref.robot.get_Imat_by_id(i), float)[5, 5] for i in range(len(direct.rows))]
    _close(report, "body mass against body_mass", inertia, direct.m.body_mass[direct.rows], 1e-9)


def check_values(direct, report=lambda *a: None):
    view = direct.h.mujoco
    for label, xfrc in direct.loads():
        load = direct.load_args(label, xfrc, value=True)
        want = direct.rows_of(lambda i: direct.mj_forward(direct.qpos[i], direct.qvel[i], direct.qfrc[i], xfrc[i]))
        got = view.forward_dynamics(direct.qpos, direct.qvel, direct.qfrc, **load)
        _close(report, f"forward_dynamics against mj_forward, {label}", got, want, VALUE_TOL)
        want = direct.rows_of(lambda i: direct.mj_inverse(direct.qpos[i], direct.qvel[i], direct.qacc[i], xfrc[i]))
        got = view.inverse_dynamics(direct.qpos, direct.qvel, direct.qacc, **load)
        _close(report, f"inverse_dynamics against mj_inverse, {label}", got, want, VALUE_TOL)
        # without mj_applyFT: MuJoCo driven by the library's joint force reaches qacc
        back = direct.rows_of(lambda i: direct.mj_forward(direct.qpos[i], direct.qvel[i], got[i], xfrc[i]))
        _close(report, f"mj_forward at the inverse_dynamics force against qacc, {label}", back, direct.qacc, VALUE_TOL)
    # the load matters
    free = direct.rows_of(lambda i: direct.mj_forward(direct.qpos[i], direct.qvel[i], direct.qfrc[i], 0 * direct.case.xfrc[i]))
    loaded = direct.rows_of(lambda i: direct.mj_forward(direct.qpos[i], direct.qvel[i], direct.qfrc[i], direct.case.xfrc[i]))
    assert np.max(np.abs(loaded - free)) > 1.0


def check_steps(direct, report=lambda *a: None):
    view = direct.h.mujoco
    schemes = SCHEMES + (("rk4",) if _rk4(direct) else ())
    for label, xfrc in direct.loads():
        load = direct.load_args(label, xfrc)
        for scheme in schemes:
            oracle = "mj_step" if scheme != "euler" else "mj_forward and mj_integratePos"
            want = direct.rows_of(lambda i: np.concatenate(direct.mj_next(
                direct.qpos[i], direct.qvel[i], direct.qfrc[i], xfrc[i], scheme)))
            got = view.integrator(direct.qpos, direct.qvel, direct.qfrc, DT, integrator_type=scheme, **load)
            _close(report, f"integrator {scheme} against {oracle}, {label}", got, want, VALUE_TOL)
            state = np.concatenate((direct.qpos, direct.qvel), axis=1)
            again = view.plant_step(state, direct.qfrc, DT, integrator_type=scheme, **load)
            np.testing.assert_array_equal(again, got)
    # The two single-stage schemes are different steps: MuJoCo's Euler is not the library's "euler".
    xfrc = direct.case.xfrc
    explicit = view.integrator(direct.qpos, direct.qvel, direct.qfrc, DT, integrator_type="euler", gravity=GRAVITY, f_ext=xfrc)
    mj_euler = direct.rows_of(lambda i: np.concatenate(direct.mj_next(
        direct.qpos[i], direct.qvel[i], direct.qfrc[i], xfrc[i], "semi_implicit_euler")))
    assert np.max(np.abs(explicit - mj_euler)) > 1e-4


def _first_differences(direct, fn, qpos, qvel, third, blocks):
    """Central differences of ``fn(qpos, qvel, third)`` along every tangent
    direction of the requested blocks (``q``, ``v``, ``w`` for the third argument)."""
    nv, columns = direct.nv, []
    for block in blocks:
        for k in range(nv):
            step = np.zeros(nv)
            step[k] = EPS
            moved = {"q": lambda s: (direct.retract(qpos, s * step), qvel, third),
                     "v": lambda s: (qpos, qvel + s * step, third),
                     "w": lambda s: (qpos, qvel, third + s * step)}[block]
            columns.append((fn(*moved(1)) - fn(*moved(-1))) / (2 * EPS))
    return np.stack(columns, axis=1)


def check_first_order(direct, report=lambda *a: None, tol=None):
    view = direct.h.mujoco
    for label, xfrc in direct.loads():
        load = direct.load_args(label, xfrc)
        got = view.forward_dynamics_gradient(direct.qpos, direct.qvel, direct.qfrc, **load)
        want = direct.rows_of(lambda i: _first_differences(
            direct, lambda q, v, u: direct.mj_forward(q, v, u, xfrc[i]), direct.qpos[i], direct.qvel[i], direct.qfrc[i], "qv"))
        _close(report, f"forward_dynamics_gradient against differences of mj_forward, {label}", got, want, FD_TOL if tol is None else tol)
        got = view.inverse_dynamics_gradient(direct.qpos, direct.qvel, direct.qacc, **load)
        want = direct.rows_of(lambda i: _first_differences(
            direct, lambda q, v, a: direct.mj_inverse(q, v, a, xfrc[i]), direct.qpos[i], direct.qvel[i], direct.qacc[i], "qv"))
        _close(report, f"inverse_dynamics_gradient against differences of mj_inverse, {label}", got, want, FD_TOL if tol is None else tol)
        for scheme in SCHEMES + (("rk4",) if _rk4(direct) and _rk4_gradient(direct) else ()):
            oracle = "mj_step" if scheme != "euler" else "mj_forward and mj_integratePos"
            got = view.integrator_gradient(direct.qpos, direct.qvel, direct.qfrc, DT, integrator_type=scheme, **load)

            def want_row(i):
                origin = direct.mj_next(direct.qpos[i], direct.qvel[i], direct.qfrc[i], xfrc[i], scheme)[0]
                return _first_differences(
                    direct, lambda q, v, u: direct.mj_step_tangent(origin, q, v, u, xfrc[i], scheme),
                    direct.qpos[i], direct.qvel[i], direct.qfrc[i], "qvw")

            _close(report, f"integrator_gradient {scheme} against differences of {oracle}, {label}",
                   got, direct.rows_of(want_row), FD_TOL if tol is None else tol)


def _rk4_gradient(direct):
    """Multistage step gradients under a world load are refused with a ball joint."""
    return not any(block["kind"] == "spherical" for block in direct.case.descriptor["configuration_layout"])


def _second_difference(direct, fn, qpos, qvel, third, column, direction):
    """Nested central differences of ``fn(qpos, qvel, third)``: the derivative along
    ``direction`` of the derivative along ``column`` taken at the moved point. Each is
    a ``(block, tangent)`` pair; a configuration tangent moves through ``mj_integratePos``,
    so the column is taken in the tangent basis of the moved configuration."""
    def moved(point, pair, amount):
        qpos_, qvel_, third_ = point
        block, tangent = pair
        if block == "q":
            return direct.retract(qpos_, amount * tangent), qvel_, third_
        if block == "v":
            return qpos_, qvel_ + amount * tangent, third_
        return qpos_, qvel_, third_ + amount * tangent

    total = 0.0
    for outer, outer_weight in STENCIL:
        base = moved((qpos, qvel, third), direction, outer * EPS2)
        anchor = fn(*base, None)
        for inner, inner_weight in STENCIL:
            total = total + outer_weight * inner_weight * fn(*moved(base, column, inner * EPS2), anchor)
    return total / EPS2 ** 2


def check_second_order(direct, report=lambda *a: None, tol=None):
    h, nv = direct.h, direct.nv
    rng = np.random.default_rng(1712)
    c, d = rng.normal(size=(2, 2, 3 * nv)) / np.sqrt(nv)
    cq, cv, cw = c[:, :nv], c[:, nv:2 * nv], c[:, 2 * nv:]
    dq, dv, dw = d[:, :nv], d[:, nv:2 * nv], d[:, 2 * nv:]
    for label, xfrc in direct.loads():
        load = dict(direct.load_args(label, xfrc), _convention="mujoco")
        # [output, gradient column, direction]
        id_so = h.idsva_so(direct.qpos, direct.qvel, direct.qacc, **load)
        fd_so = h.fdsva_so(direct.qpos, direct.qvel, direct.qfrc, **load)
        inverse = lambda i: (lambda q, v, a, anchor: direct.mj_inverse(q, v, a, xfrc[i]))
        forward = lambda i: (lambda q, v, u, anchor: direct.mj_forward(q, v, u, xfrc[i]))
        for name, blocks, fn, third, pairs in (
                ("idsva_so", id_so, inverse, direct.qacc,
                 (("dq dq", "q", cq, "q", dq), ("dv dq", "v", cv, "q", dq), ("dv dv", "v", cv, "v", dv),
                  ("dM/dq", "w", cw, "q", dq))),
                ("fdsva_so", fd_so, forward, direct.qfrc,
                 (("dq dq", "q", cq, "q", dq), ("dv dq", "v", cv, "q", dq), ("dv dv", "v", cv, "v", dv)))):
            oracle = "mj_inverse" if name == "idsva_so" else "mj_forward"
            for block, (title, cb, cvec, db, dvec) in zip(blocks, pairs):
                got = np.einsum("bijk,bj,bk->bi", block, cvec, dvec)
                want = direct.rows_of(lambda i: _second_difference(
                    direct, fn(i), direct.qpos[i], direct.qvel[i], third[i], (cb, cvec[i]), (db, dvec[i])))
                _close(report, f"{name} {title} against second differences of {oracle}, {label}", got, want,
                       FD2_TOL if tol is None else tol, scale=np.max(np.abs(block)))
        state = np.concatenate((direct.qpos, direct.qvel), axis=1)
        for scheme in SCHEMES:
            oracle = "mj_step" if scheme != "euler" else "mj_forward and mj_integratePos"
            hess = h.plant_step_hessian(state, direct.qfrc, DT, integrator_type=scheme, **load)

            def step(i):
                def fn(q, v, u, anchor):
                    pos, vel = direct.mj_next(q, v, u, xfrc[i], scheme)
                    if anchor is None:          # the moved point's own next configuration
                        return np.concatenate((pos, vel))
                    return np.concatenate((direct.difference(anchor[:direct.nq], pos), vel))
                return fn

            def want_row(i):
                total = 0.0
                for cb, cvec, db, dvec in (("q", cq, "q", dq), ("q", cq, "v", dv), ("q", cq, "w", dw),
                                           ("v", cv, "q", dq), ("v", cv, "v", dv), ("v", cv, "w", dw),
                                           ("w", cw, "q", dq), ("w", cw, "v", dv), ("w", cw, "w", dw)):
                    total = total + _second_difference(direct, step(i), direct.qpos[i], direct.qvel[i], direct.qfrc[i],
                                                       (cb, cvec[i]), (db, dvec[i]))
                return total

            # H[output, perturbation, gradient column]
            got = np.einsum("boac,ba,bc->bo", hess, d, c)
            _close(report, f"plant_step_hessian {scheme} against second differences of {oracle}, {label}",
                   got, direct.rows_of(want_row), FD2_TOL if tol is None else tol, scale=np.max(np.abs(hess)))


def check_force_configuration_block(direct, report=lambda *a: None, tol=None):
    """The last ``fdsva_so`` block, documented as [output, generalized force,
    configuration tangent]: the derivative along a configuration tangent of the
    acceleration's sensitivity to the applied force. Kept apart from the other
    blocks because it is the one place the layout, not the value, is at stake:
    on a moving base the tensor is far from symmetric in its last two indices."""
    h, nv = direct.h, direct.nv
    rng = np.random.default_rng(1713)
    cw, dq = rng.normal(size=(2, 2, nv)) / np.sqrt(nv)
    for label, xfrc in direct.loads():
        block = h.fdsva_so(direct.qpos, direct.qvel, direct.qfrc, **direct.load_args(label, xfrc), _convention="mujoco")[3]
        want = direct.rows_of(lambda i: _second_difference(
            direct, lambda q, v, u, anchor: direct.mj_forward(q, v, u, xfrc[i]),
            direct.qpos[i], direct.qvel[i], direct.qfrc[i], ("w", cw[i]), ("q", dq[i])))
        _close(report, f"fdsva_so dqfrc dq [output, force, configuration] against second differences of mj_forward, {label}",
               np.einsum("bijk,bj,bk->bi", block, cw, dq), want, FD2_TOL if tol is None else tol, scale=np.max(np.abs(block)))


def check_force_configuration_block_on_the_frameworks(direct, report=lambda *a: None):
    """The same block from the jax and torch handles, whose unloaded MuJoCo
    calls run the kernel twin on the device."""
    import grid_rbd
    import jax
    import torch
    rng = np.random.default_rng(1713)
    cw, dq = rng.normal(size=(2, 2, direct.nv)) / np.sqrt(direct.nv)
    xfrc = np.zeros_like(direct.case.xfrc)
    want = direct.rows_of(lambda i: _second_difference(
        direct, lambda q, v, u, anchor: direct.mj_forward(q, v, u, xfrc[i]),
        direct.qpos[i], direct.qvel[i], direct.qfrc[i], ("w", cw[i]), ("q", dq[i])))
    with jax.enable_x64():
        view = grid_rbd.get_robot(direct.case.name, backend="jax").mujoco
        blocks = {"jax": np.asarray(view.fdsva_so(*(jax.numpy.asarray(x) for x in (direct.qpos, direct.qvel, direct.qfrc)),
                                                  gravity=GRAVITY)[3])}
    view = grid_rbd.get_robot(direct.case.name, backend="torch").mujoco
    blocks["torch"] = view.fdsva_so(*(torch.as_tensor(x, device="cuda") for x in (direct.qpos, direct.qvel, direct.qfrc)),
                                    gravity=GRAVITY)[3].detach().cpu().numpy()
    for name, block in blocks.items():
        _close(report, f"{name} fdsva_so dqfrc dq [output, force, configuration] against second differences of mj_forward",
               np.einsum("bijk,bj,bk->bi", block, cw, dq), want, FD2_TOL, scale=np.max(np.abs(block)))


def test_model_matches_the_registered_robot(direct):
    check_model(direct)


def test_values_against_mujoco(direct):
    check_values(direct)


def test_steps_against_mujoco(direct):
    check_steps(direct)


def test_first_order_against_differences_of_mujoco(direct):
    check_first_order(direct)


def test_second_order_against_second_differences_of_mujoco(direct):
    check_second_order(direct)


def test_force_configuration_block_against_second_differences_of_mujoco(direct):
    check_force_configuration_block(direct)


def check_twins_serve_the_unloaded_calls(direct):
    """The library holds the twins of the two second-order kernels, and the
    unloaded MuJoCo-coordinate call is not the host composition: the two paths
    agree to rounding but are different computations."""
    h = direct.h
    assert h._runner.has_idsva_so_mujoco and h._runner.has_fdsva_so_mujoco
    zero = np.zeros_like(direct.case.xfrc)
    twin = h.fdsva_so(direct.qpos, direct.qvel, direct.qfrc, gravity=GRAVITY, _convention="mujoco")
    host = h.fdsva_so(direct.qpos, direct.qvel, direct.qfrc, gravity=GRAVITY, f_ext=zero, _convention="mujoco")
    for a, b in zip(twin, host):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * max(1.0, np.max(np.abs(b))))
    # the twin returns the same bits at every block size
    try:
        for threads in (1, 32, 128):
            h.set_threads_per_block(threads)
            again = h.fdsva_so(direct.qpos, direct.qvel, direct.qfrc, gravity=GRAVITY, _convention="mujoco")
            for a, b in zip(again, twin):
                np.testing.assert_array_equal(a, b, err_msg=f"{threads} threads")
    finally:
        h.set_threads_per_block(0)


def test_kernel_twins_values_and_steps_against_mujoco(twin_direct):
    check_values(twin_direct)
    check_steps(twin_direct)


def test_kernel_twins_first_order_against_differences_of_mujoco(twin_direct):
    check_first_order(twin_direct)


def test_kernel_twins_second_order_against_second_differences_of_mujoco(twin_direct):
    """The four ``idsva_so`` blocks, the first three ``fdsva_so`` blocks and the
    step Hessian of the twin path (the "no load" pass) against MuJoCo."""
    check_twins_serve_the_unloaded_calls(twin_direct)
    check_second_order(twin_direct)


def test_kernel_twin_force_configuration_block_against_second_differences_of_mujoco(twin_direct):
    """The last ``fdsva_so`` block of the kernel twin, numpy, jax and torch, as
    [output, force, configuration]."""
    check_force_configuration_block(twin_direct)
    check_force_configuration_block_on_the_frameworks(twin_direct)
