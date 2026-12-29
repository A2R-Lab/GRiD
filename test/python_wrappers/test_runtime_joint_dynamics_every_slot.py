"""set_joint_dynamics is honoured on every velocity slot of a runtime_joint_dynamics build.

A build registered with ``runtime_joint_dynamics=True`` applies the table the
setter writes: on every velocity slot, for damping and for friction, whether or
not the URDF declares a value there and whether or not ``use_joint_dynamics``
was passed. Up to 0.7.7 a term was generated only with ``use_joint_dynamics``
and only for a slot whose URDF value was nonzero, so the setter was accepted
and changed nothing elsewhere (iiwa14 friction, everything on go2).

The expectations are closed forms and identities of the handle's own outputs.
No reference implementation is involved. With ``s(qd) = sign(qd)``, or
``tanh(qd / w)`` on a ``friction_model="tanh"`` build, and the table (d, f, w):

    inverse_dynamics                 tau - tau[zero table] = d*qd + f*s(qd)
    forward_dynamics, aba            inverse_dynamics[zero table](q, qd, qdd) = u - (d*qd + f*s(qd))
    inverse_dynamics_gradient        d/dqd gains diag(d + (f/w) sech^2(qd/w)); d/dq is unchanged
    idsva_so                         d2tau/dqd2 gains -(2f/w^2) tanh sech^2 on the triple diagonal
    forward_dynamics_gradient, fdsva_so, integrator, integrator_gradient
                                     follow by composition: finite differences and Euler identities

A sign-model slot at rest has no friction torque and no friction slope.

Run with:
    pytest test/python_wrappers/test_runtime_joint_dynamics_every_slot.py -v
"""
from __future__ import annotations

import shutil

import numpy as np
import pytest

from grid_assets import robot_urdf

_grid_rbd = pytest.importorskip("grid_rbd", reason="grid-rbd not installed (pip install -e . (repo root))")
if shutil.which("nvcc") is None:
    pytest.skip("nvcc not on PATH; grid-rbd register_robot requires it", allow_module_level=True)

pytestmark = pytest.mark.python_wrappers

_FIRST_ORDER = ["inverse_dynamics", "forward_dynamics", "aba", "inverse_dynamics_gradient",
                "forward_dynamics_gradient", "integrator", "integrator_gradient"]
# idsva_so is served by the body-frame kernel on a fixed base and the world-frame kernel on a floating one
_SECOND_ORDER = _FIRST_ORDER + ["idsva_so_body_frame", "fdsva_so"]
_B = 4
_DT = 0.01
_WIDTH = 0.5   # tanh width used by the tests: the samples then sit on the curved part of tanh

# robot, floating base, use_joint_dynamics, friction model, dtype
_fp64 = pytest.mark.fp64_alpha
_SIGN32 = [
    pytest.param(("iiwa14", False, False, "sign", "float32"), id="iiwa14-runtime-float32"),
    pytest.param(("iiwa14", False, True, "sign", "float32"), id="iiwa14-urdf-runtime-float32"),
    pytest.param(("go2", True, False, "sign", "float32"), id="go2-runtime-float32"),
    pytest.param(("go2", True, True, "sign", "float32"), id="go2-urdf-runtime-float32"),
]
_SIGN64 = [
    pytest.param(("go2", True, False, "sign", "float64"), id="go2-runtime-float64", marks=_fp64),
]
_TANH64 = [
    pytest.param(("iiwa14", False, True, "tanh", "float64"), id="iiwa14-urdf-runtime-tanh-float64", marks=_fp64),
    pytest.param(("go2", True, True, "tanh", "float64"), id="go2-urdf-runtime-tanh-float64", marks=_fp64),
]
_CASES = _SIGN32 + _SIGN64 + _TANH64
# closed forms, relative to max(1, |expected|)
_TOL = {"float32": 2e-3, "float64": 1e-9}
# forward dynamics solves with the mass matrix before the comparison
_SOLVE_TOL = {"float32": 2e-2, "float64": 1e-7}


class _Case:
    def __init__(self, param):
        self.robot, self.floating, self.use, self.model, self.dtype = param
        tanh = self.model == "tanh"
        options = dict(use_joint_dynamics=True) if self.use else {}
        if tanh:
            options["friction_model"] = "tanh"
        self.h = _grid_rbd.register_robot(
            name=f"jd_every_slot_{self.robot}_{int(self.use)}_{self.model}_{self.dtype}",
            urdf_path=str(robot_urdf(self.robot)), floating_base=self.floating, max_batch_size=8,
            dtype=self.dtype, runtime_joint_dynamics=True, enable_mujoco_kernels=False,
            algorithm_list=(_SECOND_ORDER + (["idsva_so_world_frame"] if self.floating else [])) if tanh else _FIRST_ORDER,
            **options)
        h = self.h
        self.nq, self.nv = h.nq, h.nv
        rng = np.random.default_rng(11)
        q = rng.uniform(-0.5, 0.5, (_B, self.nq))
        if self.floating:
            q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
        # away from rest, both signs
        qd = rng.uniform(0.2, 0.9, (_B, self.nv)) * np.where(rng.uniform(size=(_B, self.nv)) < 0.5, -1.0, 1.0)
        self.q, self.qd, self.u = (a.astype(self.dtype) for a in (q, qd, rng.uniform(-2.0, 2.0, (_B, self.nv))))
        self.zero = np.zeros(self.nv, self.dtype)
        self.tol, self.solve_tol = _TOL[self.dtype], _SOLVE_TOL[self.dtype]
        # what the build reports and does before any call of the setter
        self.reported = (np.array(h.joint_damping, np.float64), np.array(h.joint_friction, np.float64))
        self.reported_width = None
        if tanh:
            try:
                self.reported_width = np.array(h.joint_friction_width, np.float64)
            except RuntimeError:
                pass   # the build carries no width row: the first test says so
        self.untouched = np.array(h.inverse_dynamics(self.q, self.qd), np.float64)
        self.width = np.full(self.nv, _WIDTH) if tanh else None

    def set(self, damping, friction):
        if self.width is None:
            self.h.set_joint_dynamics(damping=np.asarray(damping, self.dtype), friction=np.asarray(friction, self.dtype))
        else:
            self.h.set_joint_dynamics(damping=np.asarray(damping, self.dtype), friction=np.asarray(friction, self.dtype),
                                      friction_width=self.width.astype(self.dtype))

    def shape(self, qd, width=None):
        qd = np.asarray(qd, np.float64)
        if self.model == "sign":
            return np.sign(qd)
        return np.tanh(qd / (self.width if width is None else width))

    def bias(self, damping, friction, qd=None):
        qd = np.asarray(self.qd if qd is None else qd, np.float64)
        return np.asarray(damping, np.float64) * qd + np.asarray(friction, np.float64) * self.shape(qd)

    def table(self, seed):
        rng = np.random.default_rng(seed)
        return rng.uniform(0.5, 2.5, self.nv), rng.uniform(0.5, 3.5, self.nv)

    def close(self, got, want, tol, what):
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        assert got.shape == want.shape, f"{self.label} {what}: shape {got.shape}, expected {want.shape}"
        scale = max(1.0, float(np.abs(want).max()))
        worst = float(np.abs(got - want).max())
        assert worst <= tol * scale, (
            f"{self.label} {what}: largest difference {worst:.3e}, allowed {tol * scale:.1e}; "
            f"per slot (largest over the samples) {np.abs(got - want).reshape(-1, got.shape[-1]).max(axis=0).round(6).tolist()}")

    @property
    def label(self):
        return f"{self.robot} use_joint_dynamics={self.use} {self.model} {self.dtype}"


@pytest.fixture(scope="module", params=_CASES)
def case(request):
    return _Case(request.param)


def test_the_reported_table_is_the_one_applied(case):
    """Before any call of the setter: the dynamics apply joint_damping and joint_friction as the handle reports them."""
    damping, friction = case.reported
    assert damping.shape == (case.nv,) and friction.shape == (case.nv,)
    np.testing.assert_array_equal(np.array(case.h.inverse_dynamics(case.q, case.qd), np.float64), case.untouched)
    case.set(case.zero, case.zero)
    bare = np.array(case.h.inverse_dynamics(case.q, case.qd), np.float64)
    width = case.reported_width
    applied = damping * case.qd.astype(np.float64) + friction * case.shape(case.qd, width)
    case.close(case.untouched - bare, applied, case.tol, "torque of the untouched table")
    if case.model == "tanh":
        assert width is not None and width.shape == (case.nv,) and (width > 0).all(), (
            f"{case.label}: a tanh runtime build reports one positive friction width per slot, got {width}")


def test_inverse_dynamics_one_slot_at_a_time(case):
    """Damping 2.0, then friction 3.0, on each velocity slot alone: only that slot's torque changes, by the closed form."""
    h = case.h
    case.set(case.zero, case.zero)
    bare = np.array(h.inverse_dynamics(case.q, case.qd), np.float64)
    for name, value in (("damping", 2.0), ("friction", 3.0)):
        for slot in range(case.nv):
            row = case.zero.astype(np.float64).copy()
            row[slot] = value
            version = h.model_version
            damping, friction = (row, case.zero) if name == "damping" else (case.zero, row)
            case.set(damping, friction)
            assert h.model_version > version
            got = np.array(h.inverse_dynamics(case.q, case.qd), np.float64) - bare
            case.close(got, case.bias(damping, friction), case.tol, f"{name} {value} on slot {slot} alone")
    case.set(case.zero, case.zero)


def test_inverse_dynamics_every_slot_at_once(case):
    damping, friction = case.table(21)
    case.set(case.zero, case.zero)
    qdd = np.random.default_rng(22).uniform(-1.0, 1.0, (_B, case.nv)).astype(case.dtype)
    for args in ((case.q, case.qd), (case.q, case.qd, qdd)):
        case.set(case.zero, case.zero)
        bare = np.array(case.h.inverse_dynamics(*args), np.float64)
        case.set(damping, friction)
        got = np.array(case.h.inverse_dynamics(*args), np.float64) - bare
        case.close(got, case.bias(damping, friction), case.tol, f"all slots, {len(args)} operands")
    case.set(case.zero, case.zero)


@pytest.mark.parametrize("solver", ["forward_dynamics", "aba"])
def test_forward_dynamics_closed_form(case, solver):
    """The acceleration under the table, put through inverse dynamics without it, leaves u less the joint torque."""
    damping, friction = case.table(31)
    case.set(case.zero, case.zero)
    qdd_bare = np.array(getattr(case.h, solver)(case.q, case.qd, case.u))
    case.set(damping, friction)
    qdd = np.array(getattr(case.h, solver)(case.q, case.qd, case.u))
    case.set(case.zero, case.zero)
    tau = np.array(case.h.inverse_dynamics(case.q, case.qd, qdd), np.float64)
    tau_bare = np.array(case.h.inverse_dynamics(case.q, case.qd, qdd_bare), np.float64)
    u = case.u.astype(np.float64)
    case.close(tau_bare, u, case.solve_tol, f"{solver}, zero table: inverse dynamics of its acceleration")
    case.close(u - tau, case.bias(damping, friction), case.solve_tol, f"{solver}: torque taken by the table")


def test_at_rest_a_sign_slot_has_no_friction(case):
    """sign(0) = 0 and tanh(0) = 0: a slot at rest gets no friction torque; the sign model adds no slope there."""
    damping, friction = case.table(41)
    qd = case.qd.copy()
    qd[:, ::2] = 0.0
    case.set(case.zero, case.zero)
    bare = np.array(case.h.inverse_dynamics(case.q, qd), np.float64)
    grad_bare = np.array(case.h.inverse_dynamics_gradient(case.q, qd), np.float64)
    case.set(damping, friction)
    got = np.array(case.h.inverse_dynamics(case.q, qd), np.float64) - bare
    grad = np.array(case.h.inverse_dynamics_gradient(case.q, qd), np.float64) - grad_bare
    case.set(case.zero, case.zero)
    case.close(got, case.bias(damping, friction, qd), case.tol, "torque with every other slot at rest")
    assert not np.abs(case.bias(damping, friction, qd)[:, ::2]).any()
    slope = damping + (0.0 if case.model == "sign" else friction / case.width * (1.0 - np.tanh(qd.astype(np.float64) / case.width) ** 2))
    want = np.zeros_like(grad)
    want[:, np.arange(case.nv), case.nv + np.arange(case.nv)] = np.broadcast_to(slope, (_B, case.nv))
    case.close(grad, want, case.tol, "gradient with every other slot at rest")


def test_inverse_dynamics_gradient_closed_form(case):
    damping, friction = case.table(51)
    case.set(case.zero, case.zero)
    bare = np.array(case.h.inverse_dynamics_gradient(case.q, case.qd), np.float64)
    case.set(damping, friction)
    got = np.array(case.h.inverse_dynamics_gradient(case.q, case.qd), np.float64) - bare
    case.set(case.zero, case.zero)
    qd = case.qd.astype(np.float64)
    slope = damping + (0.0 if case.model == "sign" else friction / case.width * (1.0 - np.tanh(qd / case.width) ** 2))
    want = np.zeros_like(got)
    want[:, np.arange(case.nv), case.nv + np.arange(case.nv)] = np.broadcast_to(slope, (_B, case.nv))
    case.close(got, want, case.tol, "change of [d tau/dq | d tau/dqd]")


def test_integrator_uses_the_table(case):
    """Explicit Euler: v_new = qd + dt*qdd with the forward dynamics of the same table, and its qd derivative follows."""
    damping, friction = case.table(61)
    nv = case.nv
    case.set(case.zero, case.zero)
    bare = np.array(case.h.integrator(case.q, case.qd, case.u, _DT), np.float64)
    case.set(damping, friction)
    step = np.array(case.h.integrator(case.q, case.qd, case.u, _DT), np.float64)
    qdd = np.array(case.h.forward_dynamics(case.q, case.qd, case.u), np.float64)
    step_grad = np.array(case.h.integrator_gradient(case.q, case.qd, case.u, _DT), np.float64)
    fd_grad = np.array(case.h.forward_dynamics_gradient(case.q, case.qd, case.u), np.float64)
    case.set(case.zero, case.zero)
    case.close(step[:, case.nq:], case.qd.astype(np.float64) + _DT * qdd, case.tol, "integrator velocity")
    assert np.abs(step[:, case.nq:] - bare[:, case.nq:]).max() > 1e-4, f"{case.label}: the integrator ignores the table"
    case.close(step_grad[:, nv:, nv:2 * nv], np.eye(nv) + _DT * fd_grad[:, :, nv:], case.tol,
               "integrator gradient, velocity rows and qd columns")


# ---- double precision: the gradients are the derivatives of the values ----

def _central(f, qd, h=1e-6):
    """d f / d qd by central differences: (B, out, nv)."""
    cols = []
    for k in range(qd.shape[1]):
        e = np.zeros_like(qd)
        e[:, k] = h
        cols.append((np.array(f(qd + e), np.float64) - np.array(f(qd - e), np.float64)) / (2 * h))
    return np.stack(cols, axis=-1)


@pytest.mark.parametrize("case", _SIGN64 + _TANH64, indirect=True, scope="module")
def test_first_order_gradients_match_finite_differences(case):
    damping, friction = case.table(71)
    h, nv = case.h, case.nv
    case.set(damping, friction)
    try:
        id_grad = np.array(h.inverse_dynamics_gradient(case.q, case.qd), np.float64)[:, :, nv:]
        fd_grad = np.array(h.forward_dynamics_gradient(case.q, case.qd, case.u), np.float64)[:, :, nv:]
        id_fd = _central(lambda v: h.inverse_dynamics(case.q, v), case.qd)
        fd_fd = _central(lambda v: h.forward_dynamics(case.q, v, case.u), case.qd)
        aba_fd = _central(lambda v: h.aba(case.q, v, case.u), case.qd)
    finally:
        case.set(case.zero, case.zero)
    case.close(id_grad, id_fd, 1e-6, "d tau/dqd against central differences of inverse_dynamics")
    case.close(fd_grad, fd_fd, 1e-6, "d qdd/dqd against central differences of forward_dynamics")
    case.close(fd_grad, aba_fd, 1e-6, "d qdd/dqd against central differences of aba")


@pytest.mark.parametrize("case", _TANH64, indirect=True, scope="module")
def test_second_order_closed_form_and_finite_differences(case):
    damping, friction = case.table(81)
    h, nv = case.h, case.nv
    case.set(case.zero, case.zero)
    bare = [np.array(a, np.float64) for a in h.idsva_so(case.q, case.qd)]
    case.set(damping, friction)
    try:
        so = [np.array(a, np.float64) for a in h.idsva_so(case.q, case.qd)]
        fd_so = np.array(h.fdsva_so(case.q, case.qd, case.u).d2qdd_dvdv, np.float64)
        id_grad_fd = _central(lambda v: np.array(h.inverse_dynamics_gradient(case.q, v), np.float64)[:, :, nv:].reshape(_B, -1), case.qd)
        fd_grad_fd = _central(lambda v: np.array(h.forward_dynamics_gradient(case.q, v, case.u), np.float64)[:, :, nv:].reshape(_B, -1), case.qd)
    finally:
        case.set(case.zero, case.zero)
    qd = case.qd.astype(np.float64)
    th = np.tanh(qd / case.width)
    curvature = -2.0 * friction / case.width ** 2 * th * (1.0 - th * th)
    idx = np.arange(nv)
    for k, name in enumerate(("d2tau_dqdq", "d2tau_dvdq", "d2tau_dvdv", "dM_dq")):
        want = np.zeros_like(so[k])
        if name == "d2tau_dvdv":
            want[:, idx, idx, idx] = curvature
        case.close(so[k] - bare[k], want, 1e-8, f"change of idsva_so {name}")
    case.close(so[2], id_grad_fd.reshape(_B, nv, nv, nv), 1e-5, "idsva_so d2tau_dvdv against central differences of the gradient")
    case.close(fd_so, fd_grad_fd.reshape(_B, nv, nv, nv), 1e-5, "fdsva_so d2qdd_dvdv against central differences of the gradient")
