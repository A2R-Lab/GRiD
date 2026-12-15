"""The MuJoCo external-force surface in single precision, the precision the
signed receipt certifies.

``test_mujoco_world_wrench.py``, its frameworks sibling and
``test_mujoco_direct.py`` establish the contract in double precision and stay
outside the receipt. This module runs the same surface on ``float32`` builds:
a world-fixed ``xfrc_applied`` load with and without ``point=``, the steps that
correspond to MuJoCo, first and second order on the host path and on the kernel
twins, ``f_ext_gradient`` and ``xfrc_gradient``, the jax and torch values and
cotangents, the quaternion order of a ball joint, an omitted acceleration, the
adapters and the world-form kernels.

Three robots are built: the fixed ``signed_axis_arm``, the floating
``signed_axis_arm`` with the MuJoCo kernel twins, and the fixed
``mixed_spherical_arm`` (a ball joint between two revolute joints).

Oracles are double precision throughout. Values and steps are compared with
MuJoCo itself (``mj_forward``, ``mj_inverse``, ``mj_step``, ``mj_applyFT`` for
a point of application), on the model ``test_mujoco_direct.Direct`` loads from
the same URDF. Derivatives are compared twice: with central differences of
those MuJoCo functions taken in double precision (the checks of the direct
module, at this module's tolerance), and entry by entry with the analytic
results of ``RBDReference`` and its ``WorldWrenchView``, put through the
reference's coordinate transforms on the floating base. No expectation is a
difference of single-precision values.

The inputs are representable in single precision: the MuJoCo-coordinate state
and the load are rounded to ``float32`` first and the reference's state is
derived from them, so both oracles see exactly the numbers the library sees.

Tolerance. Every comparison is bounded by ``TOL`` relative to the scale of the
quantity (``TOL * max(1, max|expected|)``), the bound the neighbouring
single-precision receipt tests use for values and analytic derivatives
(``_TOL`` in ``test_iiwa14_smoke.py``, ``test_iiwa14_f_ext.py`` and the jax and
torch smoke modules, applied relative to the scale as in their load-cotangent
checks). The largest error measured on these fixtures is 1.2e-4 of the scale
(the velocity block of ``fdsva_so`` on the floating base).

Base position. On the floating base nothing under a world-fixed load depends
on where the base is, and the single-precision bits must not either, as for
the dynamics kernels (``test_floating_base_offset_invariance.py``). The
world-form kernels therefore take their moments about the base origin; the
last test moves the base 3 m, 10 m and 1000 m from the world origin and
compares for equality.
"""
import copy

import grid_rbd
import mujoco
import numpy as np
import pytest

from .test_mujoco_direct import (DT, Direct, _close, _second_difference, check_first_order,
                                 check_force_configuration_block, check_second_order)
from .test_mujoco_world_wrench import (ALGORITHMS, GRAVITY, Case, _floating_second_order_oracle, _floating_step_oracle)
from .test_mujoco_world_wrench_frameworks import _ambient, _host, _points, _state_tangent

pytestmark = pytest.mark.python_wrappers

TOL = 5e-3
SINGLE_STAGE = ("semi_implicit_euler", "euler")
THREADS = (1, 32, 128)
OFFSETS = (0.0, 3.0, 10.0, 1000.0)
MODELS = {"signed_axis_arm-fixed": ("signed_axis_arm", False),
          "signed_axis_arm-floating-twins": ("signed_axis_arm", True),
          "mixed_spherical_arm-fixed": ("mixed_spherical_arm", False)}


def _single(x):
    """The nearest single-precision numbers, held in double."""
    return np.asarray(x, np.float32).astype(np.float64)


def _quiet(*args):
    pass


class SingleCase(Case):
    """A ``Case`` built in single precision (a floating base with the MuJoCo
    kernel twins). The MuJoCo-coordinate state and the load are rounded to
    ``float32`` and the reference's state is derived from the rounded numbers."""

    def __init__(self, model, floating, *, twins=None, algorithms=ALGORITHMS, path=None):
        super().__init__(model, floating, twins=floating if twins is None else twins, algorithms=algorithms,
                         dtype="float32", path=path)
        mc = self.mc
        qpos, qvel, qacc, qfrc = (_single(x) for x in (self.qpos(), self.qvel(), self.qacc(), self.qfrc()))
        self.xfrc = _single(self.xfrc)
        self.q = self.from_mujoco(qpos)
        if floating:
            rotation = [mc.base_rotation(q) for q in self.q]
            self.v = np.stack([mc.v_mjx_to_pin(qvel[i], rotation[i]) for i in range(2)])
            self.a = np.stack([mc.accel_mjx_to_pin(qacc[i], self.v[i], rotation[i]) for i in range(2)])
            self.u = np.stack([mc.force_mjx_to_pin(qfrc[i], rotation[i]) for i in range(2)])
        else:
            self.v, self.a, self.u = qvel, qacc, qfrc
        self.point = _single(_points(self))
        self.ball = self.handle.num_joints != self.handle.num_vel and not floating

    def oracle(self, i, xfrc=None, point=None):
        """The reference under row ``i`` of a load (the reference itself without one)."""
        from RBDReference.equivalents.mujoco_wrench import WorldWrenchView
        return self.ref if xfrc is None else WorldWrenchView(self.ref, xfrc[i], point=point)

    def loads(self):
        """``(label, rows, point)``: no load, the load at the baked centres of
        mass, and the load at a caller's points."""
        return (("no load", None, None), ("xfrc_applied", self.xfrc, None),
                ("xfrc_applied at a point", self.xfrc, self.point))


def _surfaces(case):
    """``(name, handle, to a single-precision array of the surface)``."""
    import jax
    import torch
    single = lambda x: np.asarray(x, np.float32)
    return (("numpy", case.handle, single),
            ("jax", grid_rbd.get_robot(case.name, backend="jax"), lambda x: jax.numpy.asarray(single(x))),
            ("torch", grid_rbd.get_robot(case.name, backend="torch"),
             lambda x: torch.as_tensor(single(x), device="cuda")))


def _load(cast, xfrc, point):
    """Keyword arguments of one library call under a load."""
    kwargs = dict(gravity=GRAVITY)
    if xfrc is not None:
        kwargs["f_ext"] = cast(xfrc)
    if point is not None:
        kwargs["point"] = point
    return kwargs


@pytest.fixture(scope="module")
def cases():
    built = {}

    def get(label):
        if label not in built:
            built[label] = SingleCase(*MODELS[label])
        return built[label]

    return get


@pytest.fixture(scope="module", params=list(MODELS))
def direct(request, cases, tmp_path_factory):
    """One robot in single precision and MuJoCo's model of the same URDF."""
    case = cases(request.param)
    made = Direct(case.model, case.floating, tmp_path_factory.mktemp("mujoco_fp32"), twins=case.floating, case=case)
    made.label = request.param
    return made


@pytest.fixture(scope="module")
def floating(cases, tmp_path_factory):
    case = cases("signed_axis_arm-floating-twins")
    return Direct(case.model, True, tmp_path_factory.mktemp("mujoco_fp32_floating"), twins=True, case=case)


@pytest.fixture(scope="module")
def ball(cases, tmp_path_factory):
    case = cases("mixed_spherical_arm-fixed")
    return Direct(case.model, False, tmp_path_factory.mktemp("mujoco_fp32_ball"), case=case)


# ─── MuJoCo with a point of application ──────────────────────────────────────

def _applied(direct, qpos, xfrc, point):
    """Generalized force of world rows acting at link-frame points, from
    MuJoCo's ``mj_applyFT``."""
    d = direct._set(qpos, 0.0, 0.0, 0.0)
    mujoco.mj_forward(direct.m, d)
    total = np.zeros(direct.nv)
    for row, body in enumerate(direct.rows):
        where = d.xpos[body] + d.xmat[body].reshape(3, 3) @ point[row]
        mujoco.mj_applyFT(direct.m, d, xfrc[row, :3].copy(), xfrc[row, 3:].copy(), where, body, total)
    return total


def _mj(direct, xfrc, point):
    """MuJoCo's ``(acceleration, inverse dynamics, next state)`` of one row under a
    load. A load at a point other than the centre of mass enters as its
    generalized force, which is exact for a step that evaluates the dynamics once."""
    zero = np.zeros_like(direct.case.xfrc[0])

    def split(i, qpos):
        if xfrc is None:
            return zero, 0.0
        if point is None:
            return xfrc[i], 0.0
        return zero, _applied(direct, qpos, xfrc[i], point)

    def forward(i):
        rows, extra = split(i, direct.qpos[i])
        return direct.mj_forward(direct.qpos[i], direct.qvel[i], direct.qfrc[i] + extra, rows)

    def inverse(i, qacc=None):
        rows, extra = split(i, direct.qpos[i])
        return direct.mj_inverse(direct.qpos[i], direct.qvel[i], direct.qacc[i] if qacc is None else qacc, rows) - extra

    def step(i, scheme):
        rows, extra = split(i, direct.qpos[i])
        return np.concatenate(direct.mj_next(direct.qpos[i], direct.qvel[i], direct.qfrc[i] + extra, rows, scheme))

    return forward, inverse, step


# ─── values and steps against MuJoCo ─────────────────────────────────────────

def check_values(direct, report=_quiet):
    """``forward_dynamics``, ``aba``, ``inverse_dynamics`` and ``nonlinear_effects``
    on the three handles against ``mj_forward`` and ``mj_inverse``."""
    case = direct.case
    qpos, qvel, qacc, qfrc = direct.qpos, direct.qvel, direct.qacc, direct.qfrc
    zero_acc = np.zeros(direct.nv)
    free = None
    for label, xfrc, point in case.loads():
        forward, inverse, _ = _mj(direct, xfrc, point)
        acc, tau = direct.rows_of(forward), direct.rows_of(inverse)
        bias = direct.rows_of(lambda i: inverse(i, zero_acc))
        if xfrc is None:
            free = acc
        else:
            assert np.max(np.abs(acc - free)) > 1.0             # the load matters
        for name, handle, cast in _surfaces(case):
            view, kw = handle.mujoco, _load(cast, xfrc, point)
            got = {"forward_dynamics": (view.forward_dynamics(cast(qpos), cast(qvel), cast(qfrc), **kw), acc, "mj_forward"),
                   "aba": (view.aba(cast(qpos), cast(qvel), cast(qfrc), **kw), acc, "mj_forward"),
                   "inverse_dynamics": (view.inverse_dynamics(cast(qpos), cast(qvel), cast(qacc), **kw), tau, "mj_inverse"),
                   "nonlinear_effects": (view.nonlinear_effects(cast(qpos), cast(qvel), **kw), bias, "mj_inverse at zero qacc")}
            for method, (value, want, oracle) in got.items():
                _close(report, f"{name} {method} against {oracle}, {label}", _host(value), want, TOL)
        if xfrc is not None and direct.floating and point is None:
            # the numpy handle's host path at a zero load, next to the kernel twin above
            host = case.handle.mujoco.forward_dynamics(qpos, qvel, qfrc, gravity=GRAVITY, f_ext=np.zeros_like(xfrc))
            _close(report, "numpy forward_dynamics against mj_forward, zero load on the host path", host, free, TOL)


def check_steps(direct, report=_quiet):
    """The steps MuJoCo has: ``semi_implicit_euler`` against ``mj_step``,
    ``euler`` against ``mj_forward`` and ``mj_integratePos``, and ``rk4`` against
    ``mj_step`` on a fixed base, where the library computes it under the load.
    A multistage step with a point of application has no MuJoCo counterpart and
    is compared with the reference."""
    case = direct.case
    qpos, qvel, qfrc = direct.qpos, direct.qvel, direct.qfrc
    state = np.concatenate((qpos, qvel), axis=1)
    for label, xfrc, point in case.loads():
        step = _mj(direct, xfrc, point)[2]
        for scheme in SINGLE_STAGE + (() if direct.floating else ("rk4",)):
            oracle = "mj_step" if scheme != "euler" else "mj_forward and mj_integratePos"
            if scheme == "rk4" and point is not None:
                if case.ball:
                    continue        # refused: the stage-wise kernel converts at the baked centres of mass
                oracle = "the reference"
                want = case.state_to_mujoco(np.stack([case.oracle(i, xfrc, point).integrator(
                    case.q[i], case.v[i], case.u[i], DT, scheme, gravity=GRAVITY) for i in range(2)]))
            else:
                want = direct.rows_of(lambda i: step(i, scheme))
            for name, handle, cast in _surfaces(case):
                view, kw = handle.mujoco, dict(_load(cast, xfrc, point), integrator_type=scheme)
                got = _host(view.integrator(cast(qpos), cast(qvel), cast(qfrc), DT, **kw))
                _close(report, f"{name} integrator {scheme} against {oracle}, {label}", got, want, TOL)
                again = _host(view.plant_step(cast(state), cast(qfrc), DT, **kw))
                _close(report, f"{name} plant_step {scheme} against {oracle}, {label}", again, want, TOL)
                if name == "numpy":
                    np.testing.assert_array_equal(again, got)
    # MuJoCo's Euler is the semi-implicit step, not the library's "euler"
    explicit = case.handle.mujoco.integrator(qpos, qvel, qfrc, DT, integrator_type="euler", gravity=GRAVITY, f_ext=case.xfrc)
    mj_euler = direct.rows_of(lambda i: _mj(direct, case.xfrc, None)[2](i, "semi_implicit_euler"))
    assert np.max(np.abs(explicit - mj_euler)) > 1e-4


# ─── derivatives against the reference's analytic results ────────────────────

def _first_order_oracle(case, oracle, i):
    """``(inverse, forward)`` dynamics gradients of row ``i`` in the coordinates of
    the MuJoCo interface, ``[d/dq, d/dv]`` side by side, from the reference."""
    mc, nv = case.mc, case.handle.num_vel
    q, v, a, u = case.q[i], case.v[i], case.a[i], case.u[i]
    id_grad = np.asarray(oracle.inverse_dynamics_gradient(q, v, a, gravity=GRAVITY))
    fd_grad = oracle.forward_dynamics_gradient(q, v, u, gravity=GRAVITY)
    if not case.floating:
        return id_grad, np.hstack(fd_grad)
    R = case.rotation(i)
    M, Minv = np.asarray(case.ref.crba(q)), np.asarray(case.ref.minv(q))
    tau = np.ravel(oracle.inverse_dynamics(q, v, a, gravity=GRAVITY)[0])
    acc = np.ravel(oracle.forward_dynamics(q, v, u, gravity=GRAVITY))
    return (np.hstack(mc.id_gradient_pin_to_mjx(id_grad[:, :nv], id_grad[:, nv:], M, tau, v, a, R)),
            np.hstack(mc.fd_gradient_pin_to_mjx(np.asarray(fd_grad[0]), np.asarray(fd_grad[1]), Minv, acc, v, u, R)))


def _second_order_oracle(case, oracle, i):
    """The four ``idsva_so`` and the four ``fdsva_so`` blocks of row ``i``."""
    if case.floating:
        return _floating_second_order_oracle(case, oracle, i)
    q, v, a, u = case.q[i], case.v[i], case.a[i], case.u[i]
    return (tuple(np.asarray(t) for t in oracle.idsva_so(q, v, a, gravity=GRAVITY)),
            tuple(np.asarray(t) for t in oracle.fdsva_so(q, v, u, gravity=GRAVITY)))


def _step_oracle(case, oracle, i, scheme):
    """The step Jacobian and the step Hessian of row ``i``."""
    if case.floating:
        return _floating_step_oracle(case, oracle, i, DT, scheme)
    q, v, u = case.q[i], case.v[i], case.u[i]
    return (np.asarray(oracle.integrator_gradient(q, v, u, DT, scheme, gravity=GRAVITY)),
            np.asarray(oracle.plant_step_hessian(q, v, u, DT, scheme, gravity=GRAVITY)))


def _stack(fn):
    """Rows 0 and 1 of a tuple-valued oracle, stacked entry by entry."""
    rows = [fn(0), fn(1)]
    return tuple(np.stack([np.asarray(row[k]) for row in rows]) for k in range(len(rows[0])))


def check_derivatives(direct, report=_quiet):
    """Both gradients, the step Jacobians, the eight second-order blocks and the
    step Hessians, entry by entry against the reference, on the three handles.
    On the floating base the unloaded call runs the kernel twins and the loaded
    one the host composition; a zero load puts the unloaded result on the host
    path as well."""
    case = direct.case
    qpos, qvel, qacc, qfrc = direct.qpos, direct.qvel, direct.qacc, direct.qfrc
    state = np.concatenate((qpos, qvel), axis=1)
    loads = case.loads()
    if case.floating:
        loads += (("zero load on the host path", np.zeros_like(case.xfrc), None),)
    for label, xfrc, point in loads:
        oracle = lambda i: case.oracle(i, xfrc, point)
        want_id, want_fd = _stack(lambda i: _first_order_oracle(case, oracle(i), i))
        want_id_so, want_fd_so = (_stack(lambda i: _second_order_oracle(case, oracle(i), i)[k]) for k in range(2))
        want_step = {scheme: _stack(lambda i: _step_oracle(case, oracle(i), i, scheme)) for scheme in SINGLE_STAGE}
        if case.floating:
            # the layout of the last block is at stake: it is far from symmetric on a moving base
            assert np.max(np.abs(want_fd_so[3] - want_fd_so[3].transpose(0, 1, 3, 2))) > 1e-2
        for name, handle, cast in _surfaces(case):
            view, kw = handle.mujoco, _load(cast, xfrc, point)
            close = lambda what, got, want: _close(report, f"{name} {what} against the reference, {label}",
                                                   _host(got), want, TOL)
            close("inverse_dynamics_gradient", view.inverse_dynamics_gradient(cast(qpos), cast(qvel), cast(qacc), **kw), want_id)
            close("forward_dynamics_gradient", view.forward_dynamics_gradient(cast(qpos), cast(qvel), cast(qfrc), **kw), want_fd)
            for block, title in enumerate(("dq dq", "dv dq", "dv dv", "dM/dq")):
                got = view.idsva_so(cast(qpos), cast(qvel), cast(qacc), **kw)[block]
                close(f"idsva_so {title}", got, want_id_so[block])
            fd_so = view.fdsva_so(cast(qpos), cast(qvel), cast(qfrc), **kw)
            for block, title in enumerate(("dq dq", "dv dq", "dv dv", "dqfrc dq [output, force, configuration]")):
                close(f"fdsva_so {title}", fd_so[block], want_fd_so[block])
            if case.floating:
                # Negative control: the last block with its last two indices exchanged is another tensor.
                assert np.max(np.abs(_host(fd_so[3]) - want_fd_so[3].transpose(0, 1, 3, 2))) > 1e-2
            for scheme in SINGLE_STAGE:
                step = dict(kw, integrator_type=scheme)
                close(f"integrator_gradient {scheme}", view.integrator_gradient(cast(qpos), cast(qvel), cast(qfrc), DT, **step),
                      want_step[scheme][0])
                close(f"plant_step_gradient {scheme}", view.plant_step_gradient(cast(state), cast(qfrc), DT, **step),
                      want_step[scheme][0])
                close(f"plant_step_hessian {scheme}", view.plant_step_hessian(cast(state), cast(qfrc), DT, **step),
                      want_step[scheme][1])
    if not case.floating and not case.ball:
        # a multistage step Jacobian under the load: scalar joints on a fixed base
        for label, xfrc, point in case.loads():
            want = np.stack([np.asarray(case.oracle(i, xfrc, point).integrator_gradient(
                case.q[i], case.v[i], case.u[i], DT, "rk4", gravity=GRAVITY)) for i in range(2)])
            got = case.handle.mujoco.integrator_gradient(qpos, qvel, qfrc, DT, integrator_type="rk4",
                                                         **_load(np.asarray, xfrc, point))
            _close(report, f"numpy integrator_gradient rk4 against the reference, {label}", got, want, TOL)


def check_kernel_twins(direct, report=_quiet):
    """The floating build holds the MuJoCo twins of the kernels, the unloaded
    MuJoCo-coordinate call runs them, and the host composition at a zero load is
    another computation of the same result. The last ``fdsva_so`` block of the
    twin on the three handles against second differences of ``mj_forward``."""
    case, h = direct.case, direct.case.handle
    runner = h._runner
    assert runner.has_inverse_dynamics_mujoco and runner.has_inverse_dynamics_gradient_mujoco
    assert runner.has_idsva_so_mujoco and runner.has_fdsva_so_mujoco
    qpos, qvel, qacc, qfrc = direct.qpos, direct.qvel, direct.qacc, direct.qfrc
    zero = dict(gravity=GRAVITY, f_ext=np.zeros_like(case.xfrc))
    pairs = {"inverse_dynamics_gradient": lambda **kw: (h.mujoco.inverse_dynamics_gradient(qpos, qvel, qacc, **kw),),
             "forward_dynamics_gradient": lambda **kw: (h.mujoco.forward_dynamics_gradient(qpos, qvel, qfrc, **kw),),
             "idsva_so": lambda **kw: h.mujoco.idsva_so(qpos, qvel, qacc, **kw),
             "fdsva_so": lambda **kw: h.mujoco.fdsva_so(qpos, qvel, qfrc, **kw)}
    different = False
    for method, call in pairs.items():
        for block, (twin, host) in enumerate(zip(call(gravity=GRAVITY), call(**zero))):
            _close(report, f"numpy {method} block {block}, kernel twin against the host path", twin,
                   np.asarray(host, np.float64), TOL)
            different = different or not np.array_equal(twin, host)
    assert different        # two computations, not one result returned twice
    rng = np.random.default_rng(1713)
    cw, dq = rng.normal(size=(2, 2, direct.nv)) / np.sqrt(direct.nv)
    none = np.zeros_like(case.xfrc)
    want = direct.rows_of(lambda i: _second_difference(
        direct, lambda q, v, u, anchor: direct.mj_forward(q, v, u, none[i]), qpos[i], qvel[i], qfrc[i],
        ("w", cw[i]), ("q", dq[i])))
    for name, handle, cast in _surfaces(case):
        block = _host(handle.mujoco.fdsva_so(cast(qpos), cast(qvel), cast(qfrc), gravity=GRAVITY)[3]).astype(np.float64)
        _close(report, f"{name} fdsva_so dqfrc dq of the kernel twin against second differences of mj_forward",
               np.einsum("bijk,bj,bk->bi", block, cw, dq), want, TOL, scale=np.max(np.abs(block)))
        # read as [output, configuration, force] the same numbers miss MuJoCo
        swapped = np.einsum("bikj,bj,bk->bi", block, cw, dq)
        assert np.max(np.abs(swapped - want)) > 1e-2


def check_force_gradients(direct, report=_quiet):
    """``f_ext_gradient`` against ``RBDReference.f_ext_gradient`` and
    ``xfrc_gradient`` against the reference's, with and without a point, on the
    three handles."""
    case = direct.case
    want_link = [case.ref.f_ext_gradient(case.q[i]) for i in range(2)]
    world = _xfrc_gradient_oracle(direct)
    for name, handle, cast in _surfaces(case):
        got = handle.f_ext_gradient(cast(case.q))
        assert set(got) == set(want_link[0])
        for key in want_link[0]:
            _close(report, f"{name} f_ext_gradient {key} against the reference", _host(got[key]),
                   np.stack([want_link[i][key] for i in range(2)]), TOL)
        for label, (point, rows) in world.items():
            got = handle.mujoco.xfrc_gradient(cast(direct.qpos), point=point)
            assert set(got) == set(rows[0])
            for key in rows[0]:
                _close(report, f"{name} xfrc_gradient {key} against the reference{label}", _host(got[key]),
                       np.stack([rows[i][key] for i in range(2)]), TOL)


def _xfrc_gradient_oracle(direct):
    """The reference's ``xfrc_gradient`` blocks in the coordinates of the MuJoCo
    interface, per row, at the baked centres of mass and at the case's points."""
    from RBDReference.equivalents import mujoco_wrench as mw
    case, mc = direct.case, direct.case.mc
    if hasattr(case, "xfrc_gradient_oracle"):
        return case.xfrc_gradient_oracle
    ref, nv, width = case.ref, direct.nv, 6 * case.handle.num_bodies
    world = {}
    per_sample = np.stack((case.point, _single(_points(case, seed=42))))
    for label, points in (("", None), (" at a point", case.point), (" at a point per sample", per_sample)):
        rows = []
        for i in range(2):
            point = points[i] if np.ndim(points) == 3 else points
            want = {key: np.asarray(value) for key, value in mw.xfrc_gradient(ref, case.q[i], point=point).items()}
            if case.floating:
                # MuJoCo coordinates: a generalized force and a difference of accelerations turn
                # their base-linear rows into the world frame; the mixed block is the MuJoCo
                # gradient of the reference's forward dynamics under each unit row
                R, Minv, still = case.rotation(i), np.asarray(ref.minv(case.q[i])), np.zeros(nv)
                turn = lambda block: np.stack([mc.id_tau_pin_to_mjx(column, R) for column in block.T], axis=1)
                mixed = np.empty((nv, width, nv))
                for column in range(width):
                    unit = np.zeros(width)
                    unit[column] = 1.0
                    view = mw.WorldWrenchView(ref, unit, point=point)
                    acc = np.ravel(view.forward_dynamics(case.q[i], still, still, gravity=0.0))
                    pin = view.forward_dynamics_gradient(case.q[i], still, still, gravity=0.0)
                    mixed[:, column, :] = mc.fd_gradient_pin_to_mjx(
                        np.asarray(pin[0]), np.asarray(pin[1]), Minv, acc, still, still, R)[0]
                want = {"dtau_dxfrc": turn(want["dtau_dxfrc"]), "dqdd_dxfrc": turn(want["dqdd_dxfrc"]),
                        "dqdd_dxfrc_dq": mixed}
            rows.append(want)
        world[label] = (points, rows)
    case.xfrc_gradient_oracle = world
    return world


# ─── jax and torch cotangents ────────────────────────────────────────────────

def check_cotangents(direct, report=_quiet):
    """``jax.grad`` and torch ``backward`` through the value methods and the
    one-evaluation steps under a world-fixed load, in the configuration, the
    velocity, the input (the acceleration for inverse dynamics) and the load,
    against the reference's analytic derivatives pulled back in double."""
    import jax
    import torch
    from RBDReference.equivalents import mujoco_wrench as mw
    case, mc, ref = direct.case, direct.case.mc, direct.case.ref
    h = case.handle
    nq, nv, nb = h.num_joints, h.num_vel, h.num_bodies
    qpos, qvel, qacc, qfrc, xfrc = direct.qpos, direct.qvel, direct.qacc, direct.qfrc, case.xfrc
    rng = np.random.default_rng(77)
    weight, state_weight = _single(rng.normal(size=(2, nv))), _single(rng.normal(size=(2, nq + nv)))
    surfaces = {name: (handle, cast) for name, handle, cast in _surfaces(case)}
    jh, jcast = surfaces["jax"]
    th, tcast = surfaces["torch"]
    pull = lambda block: np.einsum("bk,bkm->bm", weight, block)
    mass, minv = [], []
    for i in range(2):
        M, Minv = np.asarray(ref.crba(case.q[i])), np.asarray(ref.minv(case.q[i]))
        if case.floating:
            M, Minv = mc.mass_matrix_pin_to_mjx(M, case.rotation(i)), mc.minv_pin_to_mjx(Minv, case.rotation(i))
        mass.append(M)
        minv.append(Minv)
    mass, minv = np.stack(mass), np.stack(minv)
    force_blocks = _xfrc_gradient_oracle(direct)
    for label, point in (("", None), (" at a point", case.point)):
        rows = force_blocks[label][1]
        dtau, dqdd = (np.stack([rows[i][key] for i in range(2)]) for key in ("dtau_dxfrc", "dqdd_dxfrc"))
        id_grad, fd_grad = _stack(lambda i: _first_order_oracle(case, case.oracle(i, xfrc, point), i))
        pin = dict(gravity=GRAVITY) if point is None else dict(gravity=GRAVITY, point=point)
        want = {"inverse_dynamics": (_ambient(case, pull(id_grad[:, :, :nv]), qpos), pull(id_grad[:, :, nv:]),
                                     pull(mass), pull(dtau).reshape(2, nb, 6)),
                "forward_dynamics": (_ambient(case, pull(fd_grad[:, :, :nv]), qpos), pull(fd_grad[:, :, nv:]),
                                     pull(minv), pull(dqdd).reshape(2, nb, 6))}
        want["aba"] = want["forward_dynamics"]
        for key, third in (("inverse_dynamics", qacc), ("forward_dynamics", qfrc), ("aba", qfrc)):
            names = ("q", "qd", "qdd" if key == "inverse_dynamics" else "u", "xfrc")
            args = [jcast(x) for x in (qpos, qvel, third, xfrc)]
            scalar = lambda q, v, t, x: (getattr(jh.mujoco, key)(q, v, t, f_ext=x, **pin) * jcast(weight)).sum()
            for transform, how in ((lambda f: f, "grad"), (jax.jit, "jit grad")):
                got = transform(jax.grad(scalar, argnums=(0, 1, 2, 3)))(*args)
                for value, expected, what in zip(got, want[key], names):
                    _close(report, f"jax {how} of {key} in {what} against the reference, xfrc_applied{label}",
                           _host(value), expected, TOL)
            leaves = [tcast(x).requires_grad_() for x in (qpos, qvel, third, xfrc)]
            (getattr(th.mujoco, key)(*leaves[:3], f_ext=leaves[3], **pin) * tcast(weight)).sum().backward()
            for leaf, expected, what in zip(leaves, want[key], names):
                _close(report, f"torch backward of {key} in {what} against the reference, xfrc_applied{label}",
                       _host(leaf.grad), expected, TOL)
        for scheme in SINGLE_STAGE:
            step = _mj(direct, xfrc, point)[2]
            out = direct.rows_of(lambda i: step(i, scheme))             # MuJoCo's next state
            jacobian = _stack(lambda i: _step_oracle(case, case.oracle(i, xfrc, point), i, scheme)[:1])[0]
            pulled = np.einsum("bo,boc->bc", _state_tangent(case, state_weight, out), jacobian)
            through_u = pulled[:, 2 * nv:]
            expected = (_ambient(case, pulled[:, :nv], qpos), pulled[:, nv:2 * nv], through_u,
                        -np.einsum("bk,bkm->bm", through_u, dtau).reshape(2, nb, 6))
            names = ("q", "qd", "u", "xfrc")
            args = [jcast(x) for x in (qpos, qvel, qfrc, xfrc)]
            scalar = lambda q, v, u, x: (jh.mujoco.integrator(q, v, u, DT, integrator_type=scheme, f_ext=x, **pin)
                                         * jcast(state_weight)).sum()
            got = jax.jit(jax.grad(scalar, argnums=(0, 1, 2, 3)))(*args)
            for value, wanted, what in zip(got, expected, names):
                _close(report, f"jax jit grad of integrator {scheme} in {what} against the reference, xfrc_applied{label}",
                       _host(value), wanted, TOL)
            leaves = [tcast(x).requires_grad_() for x in (qpos, qvel, qfrc, xfrc)]
            (th.mujoco.integrator(*leaves[:3], DT, integrator_type=scheme, f_ext=leaves[3], **pin)
             * tcast(state_weight)).sum().backward()
            for leaf, wanted, what in zip(leaves, expected, names):
                _close(report, f"torch backward of integrator {scheme} in {what} against the reference, xfrc_applied{label}",
                       _host(leaf.grad), wanted, TOL)
    # the acceleration without a load: d tau / d qacc is the mass matrix of the call's coordinates
    got = jax.grad(lambda a: (jh.mujoco.inverse_dynamics(jcast(qpos), jcast(qvel), a, gravity=GRAVITY)
                              * jcast(weight)).sum())(jcast(qacc))
    _close(report, "jax grad of inverse_dynamics in qdd against the reference, no load", _host(got), pull(mass), TOL)
    leaf = tcast(qacc).requires_grad_()
    (th.mujoco.inverse_dynamics(tcast(qpos), tcast(qvel), leaf, gravity=GRAVITY) * tcast(weight)).sum().backward()
    _close(report, "torch backward of inverse_dynamics in qdd against the reference, no load", _host(leaf.grad),
           pull(mass), TOL)


# ─── quaternion order, omitted acceleration, adapters ────────────────────────

def check_ball_order(direct, report=_quiet):
    """A ball joint's quaternion is ``wxyz`` on the MuJoCo interfaces, as MuJoCo
    stores it, and ``xyzw`` on the standard interface. MuJoCo's own ``qpos`` is
    the right input; the standard order on the MuJoCo interface is another
    configuration."""
    case = direct.case
    assert case.ball and not np.array_equal(direct.qpos, case.q)
    qpos, qvel, qacc, qfrc = direct.qpos, direct.qvel, direct.qacc, direct.qfrc
    nq = direct.nq
    _, inverse, step = _mj(direct, case.xfrc, None)
    tau = direct.rows_of(inverse)
    stepped = direct.rows_of(lambda i: step(i, "semi_implicit_euler"))
    for name, handle, cast in _surfaces(case):
        kw = _load(cast, case.xfrc, None)
        right = _host(handle.mujoco.inverse_dynamics(cast(qpos), cast(qvel), cast(qacc), **kw))
        _close(report, f"{name} inverse_dynamics at MuJoCo's qpos against mj_inverse", right, tau, TOL)
        wrong = _host(handle.mujoco.inverse_dynamics(cast(case.q), cast(qvel), cast(qacc), **kw))
        assert np.max(np.abs(wrong - tau)) > 1e-2, name
        # a returned state is in MuJoCo's order
        got = _host(handle.mujoco.integrator(cast(qpos), cast(qvel), cast(qfrc), DT, integrator_type="semi_implicit_euler", **kw))
        _close(report, f"{name} integrator state in MuJoCo's order against mj_step", got, stepped, TOL)
        wrong = _host(handle.mujoco.integrator(cast(case.q), cast(qvel), cast(qfrc), DT, integrator_type="semi_implicit_euler", **kw))
        assert np.max(np.abs(wrong[:, :nq] - stepped[:, :nq])) > 1e-2, name
        # the standard interface reads its own order
        unloaded = _host(handle.inverse_dynamics(cast(case.q), cast(qvel), cast(qacc), gravity=GRAVITY))
        free = direct.rows_of(_mj(direct, None, None)[1])
        _close(report, f"{name} standard inverse_dynamics at the standard order against mj_inverse", unloaded, free, TOL)


def check_omitted_acceleration(direct, report=_quiet):
    """Omitting the acceleration is a zero ``qacc``, in the caller's coordinates:
    the same bits as an explicit zero, and MuJoCo's inverse dynamics at zero
    ``qacc``. At a moving free root a zero acceleration of the standard
    interface is another motion."""
    case = direct.case
    qpos, qvel = direct.qpos, direct.qvel
    zero = np.zeros_like(qvel)
    for label, xfrc, point in case.loads()[:2]:
        inverse = _mj(direct, xfrc, point)[1]
        want = direct.rows_of(lambda i: inverse(i, zero[i]))
        for name, handle, cast in _surfaces(case):
            view, kw = handle.mujoco, _load(cast, xfrc, point)
            omitted = _host(view.inverse_dynamics(cast(qpos), cast(qvel), **kw))
            np.testing.assert_array_equal(omitted, _host(view.inverse_dynamics(cast(qpos), cast(qvel), cast(zero), **kw)),
                                          err_msg=f"{name} {label}")
            _close(report, f"{name} inverse_dynamics with the acceleration omitted against mj_inverse at zero qacc, {label}",
                   omitted, want, TOL)
            if case.floating:
                pin_zero = np.stack([case.mc.accel_pin_to_mjx(np.zeros(direct.nv), case.v[i], case.rotation(i))
                                     for i in range(2)])
                other = _host(view.inverse_dynamics(cast(qpos), cast(qvel), cast(pin_zero), **kw))
                assert np.max(np.abs(other - omitted)) > 1e-2, name
    # the derivative defaults follow the same contract
    m = case.handle.mujoco
    for kw in (dict(gravity=GRAVITY), dict(gravity=GRAVITY, f_ext=case.xfrc)):
        np.testing.assert_array_equal(m.inverse_dynamics_gradient(qpos, qvel, **kw),
                                      m.inverse_dynamics_gradient(qpos, qvel, zero, **kw))
        for got, want in zip(m.idsva_so(qpos, qvel, **kw), m.idsva_so(qpos, qvel, zero, **kw)):
            np.testing.assert_array_equal(got, want)


def check_adapters(direct, report=_quiet):
    """The conversion between ``xfrc_applied`` rows and link-frame wrenches in
    both directions and both conventions, with and without a point, against the
    reference; the baked points against MuJoCo's ``body_ipos``; the row maps of
    a raw MuJoCo array."""
    from RBDReference.equivalents import mujoco_wrench as mw
    case, ref = direct.case, direct.case.ref
    h = case.handle
    _close(report, "xfrc_points against body_ipos", h.xfrc_points, direct.m.body_ipos[direct.rows], TOL)
    for label, point in (("", None), (" at a point", case.point)):
        kw = {} if point is None else dict(point=point)
        link = np.stack([mw.xfrc_to_link_wrench(ref, case.q[i], case.xfrc[i], **kw) for i in range(2)])
        assert np.max(np.abs(link - np.concatenate((case.xfrc[..., 3:], case.xfrc[..., :3]), axis=-1))) > 1e-2
        for name, handle, cast in _surfaces(case):
            close = lambda what, got, want: _close(report, f"{name} {what} against the reference{label}",
                                                   _host(got), want, TOL)
            close("xfrc_to_link_wrench", handle.xfrc_to_link_wrench(cast(case.q), cast(case.xfrc), **kw), link)
            close("mujoco.xfrc_to_link_wrench", handle.mujoco.xfrc_to_link_wrench(cast(direct.qpos), cast(case.xfrc), **kw), link)
            close("link_wrench_to_xfrc", handle.link_wrench_to_xfrc(cast(case.q), cast(link), **kw), case.xfrc)
            close("mujoco.link_wrench_to_xfrc", handle.mujoco.link_wrench_to_xfrc(cast(direct.qpos), cast(link), **kw), case.xfrc)
    # rows of a raw MuJoCo array, by link name: MuJoCo's own body order
    names = [mujoco.mj_id2name(direct.m, mujoco.mjtObj.mjOBJ_BODY, body) for body in range(direct.m.nbody)]
    assert h.project_body_names() == mw.project_body_names(ref)
    raw = h.xfrc_to_mujoco(names, case.xfrc[0])
    want = np.zeros((direct.m.nbody, 6))
    want[direct.rows] = case.xfrc[0]
    np.testing.assert_array_equal(raw, want)
    np.testing.assert_array_equal(h.xfrc_from_mujoco(names, raw), case.xfrc[0])
    # the buffer is clean afterwards: an unloaded call sees no load
    free = h.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY)
    h.xfrc_to_link_wrench(case.q, case.xfrc)
    np.testing.assert_array_equal(h.inverse_dynamics(case.q, case.v, case.a, gravity=GRAVITY), free)


# ─── world-form kernels, thread counts, base translation ─────────────────────

def check_world_form(direct, report=_quiet):
    """``G``, ``C`` and ``H`` against the reference's world-frame form at the
    baked centres of mass, at a caller's points and at one table of points per
    sample, in the standard coordinates of every layout."""
    from RBDReference.equivalents import mujoco_wrench as mw
    case, ref = direct.case, direct.case.ref
    per_sample = np.stack((case.point, _single(_points(case, seed=42))))
    for label, kw, tables in (("", {}, (None, None)), (" at a point", dict(point=case.point), (case.point,) * 2),
                              (" at a point per sample", dict(point=per_sample), tuple(per_sample))):
        want = [mw.applied_force_world_form(ref, case.q[i], case.xfrc[i], point=tables[i]) for i in range(2)]
        G = np.stack([-mw.xfrc_gradient(ref, case.q[i], point=tables[i])["dtau_dxfrc"] for i in range(2)])
        for name, handle, cast in _surfaces(case):
            close = lambda what, got, expected: _close(report, f"{name} {what} against the reference{label}",
                                                       _host(got), expected, TOL)
            close("world_wrench_jacobian", handle.world_wrench_jacobian(cast(case.q), **kw), G)
            close("world_wrench_gradient", handle.world_wrench_gradient(cast(case.q), cast(case.xfrc), **kw),
                  np.stack([want[i][1] for i in range(2)]))
            close("world_wrench_hessian", handle.world_wrench_hessian(cast(case.q), cast(case.xfrc), **kw),
                  np.stack([want[i][2] for i in range(2)]))


def _kernel_outputs(direct):
    """Every new kernel's output, and the public results composed from them."""
    case, h = direct.case, direct.case.handle
    m = h.mujoco
    qpos, qvel, qacc, qfrc = direct.qpos, direct.qvel, direct.qacc, direct.qfrc
    state = np.concatenate((qpos, qvel), axis=1)
    out = {}
    for label, kw in (("", {}), (" at a point", dict(point=case.point))):
        out["xfrc_to_link_wrench" + label] = h.xfrc_to_link_wrench(case.q, case.xfrc, **kw)
        out["world_wrench_jacobian" + label] = h.world_wrench_jacobian(case.q, **kw)
        out["world_wrench_gradient" + label] = h.world_wrench_gradient(case.q, case.xfrc, **kw)
        out["world_wrench_hessian" + label] = h.world_wrench_hessian(case.q, case.xfrc, **kw)
        load = dict(gravity=GRAVITY, f_ext=case.xfrc, **kw)
        out["inverse_dynamics" + label] = m.inverse_dynamics(qpos, qvel, qacc, **load)
        out["forward_dynamics" + label] = m.forward_dynamics(qpos, qvel, qfrc, **load)
        out["inverse_dynamics_gradient" + label] = m.inverse_dynamics_gradient(qpos, qvel, qacc, **load)
        out["forward_dynamics_gradient" + label] = m.forward_dynamics_gradient(qpos, qvel, qfrc, **load)
        for block, tensor in enumerate(m.idsva_so(qpos, qvel, qacc, **load) + m.fdsva_so(qpos, qvel, qfrc, **load)):
            out[f"second order block {block}" + label] = tensor
        for scheme in SINGLE_STAGE + (() if direct.floating or (case.ball and kw) else ("rk4",)):
            out[f"integrator {scheme}" + label] = m.integrator(qpos, qvel, qfrc, DT, integrator_type=scheme, **load)
        out["plant_step_hessian" + label] = m.plant_step_hessian(state, qfrc, DT, integrator_type="semi_implicit_euler", **load)
    if direct.floating:
        # the kernel twins
        for block, tensor in enumerate(m.idsva_so(qpos, qvel, qacc, gravity=GRAVITY) + m.fdsva_so(qpos, qvel, qfrc, gravity=GRAVITY)):
            out[f"second order twin block {block}"] = tensor
        out["inverse_dynamics twin"] = m.inverse_dynamics(qpos, qvel, qacc, gravity=GRAVITY)
        out["forward_dynamics_gradient twin"] = m.forward_dynamics_gradient(qpos, qvel, qfrc, gravity=GRAVITY)
    return out


def check_thread_counts(direct):
    """Every kernel returns the same bits at every block size."""
    h = direct.case.handle
    base = _kernel_outputs(direct)
    try:
        for threads in THREADS:
            h.set_threads_per_block(threads)
            for name, got in _kernel_outputs(direct).items():
                np.testing.assert_array_equal(got, base[name], err_msg=f"{name}, {threads} threads")
    finally:
        h.set_threads_per_block(0)


def translated_outputs(direct, offset, place=None):
    """``{name: (result, double-precision oracle)}`` with the base of the first
    row ``offset`` metres from the world origin along a fixed direction.
    Orientation, joint angles, velocities and loads are unchanged, and none of
    the quantities depends on where the base is. ``place(qpos, offset)`` moves a
    base that is not a free joint (root translation joints) in place."""
    import torch
    from RBDReference.equivalents import mujoco_wrench as mw
    case, h = direct.case, direct.case.handle
    m, nv = h.mujoco, direct.nv
    xfrc = case.xfrc[:1]
    qvel, qacc, qfrc = direct.qvel[:1], direct.qacc[:1], direct.qfrc[:1]
    qpos = direct.qpos[:1].copy()
    if place is None:
        qpos[:, :3] = _single(offset * np.array([0.6, -0.48, 0.64]))
    else:
        place(qpos, offset)
    moved = copy.copy(case)             # the same row at the moved configuration
    moved.q = q = case.from_mujoco(qpos)
    oracle = moved.oracle(0, xfrc)
    _, C, H = mw.applied_force_world_form(case.ref, q[0], xfrc[0])
    G = -mw.xfrc_gradient(case.ref, q[0])["dtau_dxfrc"]
    id_grad, fd_grad = _first_order_oracle(moved, oracle, 0)
    id_so, fd_so = _second_order_oracle(moved, oracle, 0)
    acc = direct.mj_forward(qpos[0], qvel[0], qfrc[0], xfrc[0])
    tau = direct.mj_inverse(qpos[0], qvel[0], qacc[0], xfrc[0])
    load = dict(gravity=GRAVITY, f_ext=xfrc)
    out = {"world_wrench_jacobian": (h.world_wrench_jacobian(q), G),
           "world_wrench_gradient": (h.world_wrench_gradient(q, xfrc), C),
           "world_wrench_hessian": (h.world_wrench_hessian(q, xfrc), H),
           "numpy inverse_dynamics_gradient": (m.inverse_dynamics_gradient(qpos, qvel, qacc, **load), id_grad),
           "numpy forward_dynamics_gradient": (m.forward_dynamics_gradient(qpos, qvel, qfrc, **load), fd_grad),
           "numpy idsva_so dq dq": (m.idsva_so(qpos, qvel, qacc, **load)[0], id_so[0]),
           "numpy fdsva_so dq dq": (m.fdsva_so(qpos, qvel, qfrc, **load)[0], fd_so[0])}
    weight = _single(np.random.default_rng(5).normal(size=(1, nv)))
    for name, handle, cast in _surfaces(case):
        kw = _load(cast, xfrc, None)
        out[f"{name} forward_dynamics"] = (handle.mujoco.forward_dynamics(cast(qpos), cast(qvel), cast(qfrc), **kw), acc)
        out[f"{name} inverse_dynamics"] = (handle.mujoco.inverse_dynamics(cast(qpos), cast(qvel), cast(qacc), **kw), tau)
        if name == "torch":
            # the configuration cotangent pulls back through C on the device
            leaf = cast(qpos).requires_grad_()
            (handle.mujoco.inverse_dynamics(leaf, cast(qvel), cast(qacc), **kw) * cast(weight)).sum().backward()
            out["torch backward of inverse_dynamics in q"] = (leaf.grad, _ambient(case, weight @ id_grad[:, :nv], qpos))
    return {name: (_host(value).reshape(np.shape(want)), want) for name, (value, want) in out.items()}


def check_translated_base(direct, report=_quiet, place=None):
    """The control for the world-form kernels, which once took moments about the
    world origin and lost single precision in proportion to the distance of the
    base from it. With the base at each offset the results are the same bits as
    with the base at the world origin, and within tolerance of the
    double-precision oracle evaluated at that offset."""
    home = translated_outputs(direct, 0.0, place)
    for offset in OFFSETS:
        for name, (value, want) in translated_outputs(direct, offset, place).items():
            _close(report, f"{name} with the base at {offset:g} m, xfrc_applied", value, want, TOL)
            np.testing.assert_array_equal(value, home[name][0], err_msg=f"{name} with the base at {offset:g} m")


# ─── tests ───────────────────────────────────────────────────────────────────

def test_values_against_mujoco(direct):
    check_values(direct)


def test_steps_against_mujoco(direct):
    check_steps(direct)


def test_first_order_against_differences_of_mujoco(direct):
    check_first_order(direct, tol=TOL)


def test_second_order_against_second_differences_of_mujoco(direct):
    check_second_order(direct, tol=TOL)
    check_force_configuration_block(direct, tol=TOL)


def test_derivatives_against_the_reference(direct):
    check_derivatives(direct)


def test_kernel_twins_serve_the_unloaded_calls(floating):
    check_kernel_twins(floating)


def test_force_gradients_against_the_reference(direct):
    check_force_gradients(direct)


def test_cotangents_against_the_reference(direct):
    check_cotangents(direct)


def test_a_ball_joint_reads_mujoco_order(ball, cases):
    check_ball_order(ball)
    # the control: a fixed base with scalar joints only has one order
    arm = cases("signed_axis_arm-fixed")
    np.testing.assert_array_equal(arm.qpos(), arm.q)


def test_an_omitted_acceleration_is_a_zero_qacc(direct):
    check_omitted_acceleration(direct)


def test_adapters_against_the_reference(direct):
    check_adapters(direct)


def test_world_form_kernels_against_the_reference(direct):
    check_world_form(direct)


def test_kernels_return_the_same_bits_at_any_thread_count(direct):
    check_thread_counts(direct)


def test_a_world_fixed_load_gives_the_same_bits_at_any_base_position(floating):
    check_translated_base(floating)
