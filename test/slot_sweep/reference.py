"""Numpy reference values for every output buffer of the sweep, in both conventions.

RBDReference supplies the dynamics and ``equivalents.mujoco_convention`` the
MuJoCo-frame conversions. Each function writes its buffer's layout out.
"""
from __future__ import annotations

import contextlib
import io
from functools import cached_property

import numpy as np

from RBDReference.equivalents import mujoco_convention as mj

DT, GRAVITY = 0.01, -9.81  # as the programs pass them
_G = dict(gravity=GRAVITY)
_colmajor = lambda m: np.asarray(m).T.reshape(-1)


def unit_base(q):
    """``q`` (Pinocchio layout) with the quaternion of its floating base at unit norm.

    The sweep's headers have the default semantics (``program.generate_header``): the
    generated code divides by ``grid_quat_norm2`` wherever it reads a quaternion, in
    ``grid_base_rotation`` and in the joint transforms, so a quaternion that is off unit
    norm gives the result of the unit one. One rounded to single precision is off by 1e-7.
    ``mujoco_convention`` and RBDReference's ``integrate`` write the rotation of a unit
    quaternion and do not divide. A header generated with ``assume_unit_quaternions`` is
    given unit quaternions by contract, and there this moves nothing by more than the
    rounding of the caller's precision. The sweep generates none."""
    q = np.array(q, np.float64)
    quaternion = mj.FloatingRootLayout().quat_slice
    q[quaternion] /= np.linalg.norm(q[quaternion])
    return q


class State:
    """One input row ``[q, v, third]`` read in one convention, as Pinocchio-frame values.

    The base-frame transforms below are the identity in the Pinocchio convention."""

    def __init__(self, reference, row, mujoco):
        self.ref, self.mujoco = reference, mujoco
        self.nv = reference.robot.get_num_vel()
        self.row = row = np.asarray(row, np.float64)
        q, v, third = row[0], row[1, :self.nv], row[2, :self.nv]
        if mujoco:
            q = mj.q_mjx_to_pin(q)
        if reference.robot.floating_base:
            q = unit_base(q)
        if mujoco:
            self.R = mj.base_rotation(q)
            v = mj.v_mjx_to_pin(v, self.R)
        self.q, self.v, self.third = q, v, third

    def acceleration(self, raw):
        return mj.accel_mjx_to_pin(raw, self.v, self.R) if self.mujoco else raw

    @cached_property
    def a(self):
        return self.acceleration(self.third)

    @cached_property
    def a_zero(self):
        """A zero acceleration of the caller's own convention."""
        return self.acceleration(np.zeros(self.nv))

    @cached_property
    def u(self):
        return mj.force_mjx_to_pin(self.third, self.R) if self.mujoco else self.third

    rows = lambda self, y: mj.base_rotate_pin_to_mjx(y, self.R) if self.mujoco else y
    columns = lambda self, j: mj.jacobian_pin_to_mjx(j, self.R) if self.mujoco else j
    congruence = lambda self, m: mj.mass_matrix_pin_to_mjx(m, self.R) if self.mujoco else m

    @cached_property
    def M(self):
        return np.asarray(self.ref.crba(self.q))

    @cached_property
    def Minv(self):
        return np.asarray(self.ref.minv(self.q))

    @cached_property
    def qdd(self):
        return np.asarray(self.ref.forward_dynamics(self.q, self.v, self.u, **_G)).reshape(-1)

    @cached_property
    def fd_gradient(self):
        return tuple(np.asarray(g) for g in self.ref.forward_dynamics_gradient(self.q, self.v, self.u, **_G))

    def torque(self, a):
        return np.asarray(self.ref.inverse_dynamics(self.q, self.v, a, **_G)[0]).reshape(-1)

    def id_gradient(self, a):
        both = np.asarray(self.ref.inverse_dynamics_gradient(self.q, self.v, a, **_G))
        return both[:, :self.nv], both[:, self.nv:]


# ── one function per wrapper: State -> {buffer: flat values} ─────────────────

# The inverse dynamics wrappers convert to the MuJoCo convention only when they are
# given an acceleration, so the sweep gives them one there, and none otherwise.
def _inverse_dynamics(s):
    return {"c": s.rows(s.torque(s.a if s.mujoco else s.a_zero))}


def _minv(s):
    # The Pinocchio-convention kernel fills the upper triangle of a symmetric matrix.
    return {"Minv": s.congruence(s.Minv).reshape(-1) if s.mujoco else np.triu(s.Minv).T.reshape(-1)}


def _forward_dynamics(s):
    return {"qdd": mj.fd_qdd_pin_to_mjx(s.qdd, s.v, s.R) if s.mujoco else s.qdd}


def _inverse_dynamics_gradient(s):
    blocks = s.id_gradient(s.a if s.mujoco else s.a_zero)
    if s.mujoco:
        blocks = mj.id_gradient_pin_to_mjx(*blocks, s.M, s.torque(s.a), s.v, s.a, s.R)
    return {"dc_du": np.concatenate([_colmajor(g) for g in blocks])}


def _forward_dynamics_gradient(s):
    dq, dv = s.fd_gradient
    if s.mujoco:
        dq, dv = mj.fd_gradient_pin_to_mjx(dq, dv, s.Minv, s.qdd, s.v, s.u, s.R)
    return {"df_du": np.concatenate([_colmajor(dq), _colmajor(dv)])}


def _idsva_so(s):
    blocks = tuple(np.asarray(b) for b in s.ref.idsva_so(s.q, s.v, s.a, **_G))
    if s.mujoco:
        blocks = mj.second_order_id_pin_to_mjx(blocks, *s.id_gradient(s.a), s.M, s.torque(s.a), s.v, s.a, s.R)
    return {"idsva_so": np.concatenate([np.asarray(b).reshape(-1) for b in blocks])}


def _fdsva_so(s):
    blocks = tuple(np.asarray(b) for b in s.ref.fdsva_so(s.q, s.v, s.u, **_G))
    if s.mujoco:
        blocks = mj.second_order_fd_pin_to_mjx(blocks, *s.fd_gradient, s.Minv, s.qdd, s.v, s.u, s.R)
    return {"df2": np.concatenate([np.asarray(b).reshape(-1) for b in blocks])}


def _regressor(s):
    return {"Y": s.rows(np.asarray(s.ref.inverse_dynamics_regressor(s.q, s.v, s.a, **_G))).reshape(-1)}


def _regressor_gradient(s):
    return {"dY_dx": np.concatenate([np.asarray(d).reshape(-1) for d in
                                     s.ref.inverse_dynamics_regressor_gradient(s.q, s.v, s.a, **_G)])}


def _parameter_gradient(s):
    return {"dqdd_dpi": s.rows(np.asarray(s.ref.forward_dynamics_parameter_gradient(s.q, s.v, s.u, **_G))).reshape(-1)}


def _f_ext_gradient(s):
    gradient = s.ref.f_ext_gradient(s.q)
    return {"dtau_dfext": _colmajor(gradient["dtau_dfext"]), "dqdd_dfext": _colmajor(gradient["dqdd_dfext"])}


def _f_ext_gradient_dq(s):
    return {"f_ext_gradient_dq": _colmajor(s.ref.f_ext_gradient(s.q)["did_du_dfext_dq"])}


def _integrator(s):
    x = np.asarray(s.ref.integrator(s.q, s.v, s.u, DT, **_G)).reshape(-1)
    if s.mujoco:
        # MuJoCo's own step: velocity with qacc, base position by the world velocity.
        nq = len(s.q)
        q, v = x[:nq].copy(), x[nq:].copy()
        world = mj.v_pin_to_mjx(s.v, s.R)
        v = world + DT * mj.fd_qdd_pin_to_mjx(s.qdd, s.v, s.R)
        q[:3] = s.q[:3] + DT * world[:3]
        x = np.concatenate([mj.q_pin_to_mjx(q), v])
    return {"x_kp1": x}


def _integrator_gradient(s):
    d = np.asarray(s.ref.integrator_gradient(s.q, s.v, s.u, DT, **_G))
    if s.mujoco:
        d = mj.integrator_gradient_pin_to_mjx(d, s.Minv, s.qdd, s.v, s.u, s.R, DT)
    return {"dAB": _colmajor(d)}


def _poses(s):
    return [np.asarray(p).reshape(-1) for p in s.ref.end_effector_pose(s.q)]


def _pose_gradients(s):
    return [np.asarray(g) for g in s.ref.end_effector_pose_gradient(s.q)]


def _pose(s):
    return {"end_effector_pose": np.concatenate(_poses(s))}


def _pose_gradient(s):
    return {"end_effector_pose_gradient": np.concatenate([_colmajor(s.columns(g)) for g in _pose_gradients(s)])}


def _pose_hessian(s):
    hessians = [np.asarray(h) for h in s.ref.end_effector_pose_hessian_analytic(s.q)]
    if s.mujoco:
        hessians = [mj.ee_pose_hessian_pin_to_mjx(h, g, s.R) for h, g in zip(hessians, _pose_gradients(s))]
    return dict(_pose_gradient(s), end_effector_pose_hessian=np.concatenate([h.reshape(-1) for h in hessians]))


def _leaf(s):
    """The default target of the frame wrappers: the first leaf joint."""
    robot = s.ref.robot
    return robot.get_joint_by_id(robot.get_leaf_nodes()[0]).get_name()


def _com(s):
    return {"com": np.concatenate([np.asarray(s.ref.com(s.q)).reshape(-1), _colmajor(s.columns(np.asarray(s.ref.jacobian_com(s.q))))])}


def _ccrba(s):
    A, h = s.ref.ccrba(s.q, s.v)
    return {"ccrba": np.concatenate([_colmajor(s.columns(np.asarray(A))), np.asarray(h).reshape(-1)])}


def _dccrba(s):
    d = np.asarray(s.ref.dccrba(s.q))
    if s.mujoco:
        d = mj.dccrba_dA_dq_pin_to_mjx(d, np.asarray(s.ref.ccrba(s.q, s.v)[0]), s.R)
    return {"dccrba": d.transpose(2, 1, 0).reshape(-1)}


def _cmm_time_variation(s):
    return {"cmm_time_variation": _colmajor(s.columns(np.asarray(s.ref.cmm_time_variation(s.q, s.v))))}


def _energy(s):
    kinetic, potential = s.ref.kinetic_energy(s.q, s.v), s.ref.potential_energy(s.q, **_G)
    return {"energy": np.array([kinetic, potential, kinetic + potential], np.float64).reshape(-1)}


def _frame_velocity_gradient(s):
    blocks = s.ref.frame_velocity_derivatives(s.q, s.v, _leaf(s))
    return {"frame_velocity_gradient": np.concatenate([_colmajor(b) for b in _frame_blocks(s, blocks)])}


def _frame_acceleration_gradient(s):
    blocks = s.ref.frame_acceleration_derivatives(s.q, s.v, s.a, _leaf(s))[1:]
    return {"frame_acceleration_gradient": np.concatenate([_colmajor(b) for b in _frame_blocks(s, blocks)])}


def _frame_blocks(s, blocks):
    """``[d/dq, d/dv(, d/da)]`` with the MuJoCo velocity and acceleration held fixed:
    the chain rule through the input conversions."""
    blocks = [np.asarray(b, np.float64) for b in blocks]
    if not s.mujoco:
        return blocks
    inverse = mj.g_matrix(s.R, s.nv).T
    layout = mj.FloatingRootLayout()
    velocity_by_q, acceleration_by_q = mj._id_input_xi_jacobians(s.v, s.a, s.R, s.nv, layout)
    if len(blocks) == 2:
        return [blocks[0] @ inverse + blocks[1] @ velocity_by_q, blocks[1] @ inverse]
    _, acceleration_by_v = mj._id_qd_xi_jacobians(s.v, s.R, s.nv, layout)
    return [blocks[0] @ inverse + blocks[1] @ velocity_by_q + blocks[2] @ acceleration_by_q,
            blocks[1] @ inverse + blocks[2] @ acceleration_by_v, blocks[2] @ inverse]


_vector = lambda buffer, fn: lambda s: {buffer: np.asarray(fn(s), np.float64).reshape(-1)}

REFERENCES = {
    "inverse_dynamics": _inverse_dynamics,
    "nonlinear_effects": _vector("c", lambda s: s.rows(s.torque(s.a_zero))),
    "generalized_gravity": _vector("c", lambda s: s.rows(s.ref.generalized_gravity(s.q, **_G))),
    "minv": _minv, "crba": _vector("M", lambda s: s.congruence(s.M)),
    "forward_dynamics": _forward_dynamics, "aba": _forward_dynamics,
    "inverse_dynamics_gradient": _inverse_dynamics_gradient, "forward_dynamics_gradient": _forward_dynamics_gradient,
    "idsva_so": _idsva_so, "idsva_so_world_frame": _idsva_so, "idsva_so_body_frame": _idsva_so, "fdsva_so": _fdsva_so,
    "inverse_dynamics_regressor": _regressor, "inverse_dynamics_regressor_gradient": _regressor_gradient,
    "forward_dynamics_parameter_gradient": _parameter_gradient,
    "kinetic_energy_regressor": _vector("ke_regressor", lambda s: s.ref.kinetic_energy_regressor(s.q, s.v)),
    "potential_energy_regressor": _vector("pe_regressor", lambda s: s.ref.potential_energy_regressor(s.q, **_G)),
    "f_ext_gradient": _f_ext_gradient, "f_ext_gradient_dq": _f_ext_gradient_dq,
    "integrator": _integrator, "integrator_gradient": _integrator_gradient,
    "integrator_with_gradient": lambda s: {**_integrator(s), **_integrator_gradient(s)},
    "end_effector_pose": _pose, "end_effector_pose_gradient": _pose_gradient, "end_effector_pose_hessian": _pose_hessian,
    "end_effector_pose_runtime": _vector("eePose", lambda s: _poses(s)[0]),
    "end_effector_pose_gradient_runtime": _vector("eePoseGrad", lambda s: _colmajor(s.columns(_pose_gradients(s)[0]))),
    "com": _com, "ccrba": _ccrba, "dccrba": _dccrba, "cmm_time_variation": _cmm_time_variation, "energy": _energy,
    "coriolis_matrix": _vector("coriolis", lambda s: s.congruence(np.asarray(s.ref.coriolis_matrix(s.q, s.v)))),
    "frame_jacobian": _vector("frame_jacobian", lambda s: _colmajor(s.columns(np.asarray(s.ref.frame_jacobian(s.q, _leaf(s)))))),
    "frame_jacobian_dot": _vector("frame_jacobian_dot", lambda s: _colmajor(s.columns(np.asarray(s.ref.frame_jacobian_dot(s.q, s.v, _leaf(s)))))),
    "frame_velocity": _vector("frame_velocity", lambda s: s.ref.frame_velocity(s.q, s.v, _leaf(s))),
    "frame_acceleration": _vector("frame_acceleration", lambda s: s.ref.frame_acceleration(s.q, s.v, s.a, _leaf(s))),
    "frame_velocity_gradient": _frame_velocity_gradient, "frame_acceleration_gradient": _frame_acceleration_gradient,
    "osc_inertia": _vector("osc_inertia", lambda s: s.ref.osc_inertia(s.q, _leaf(s))),
}
# Wrappers that only call others, in order; a later call overwrites a shared buffer.
_FD = ("inverse_dynamics", "minv", "forward_dynamics")
COMPOSED = {
    "dynamics_core": _FD, "id_minv_fd": _FD,
    "id_and_id_gradient": ("inverse_dynamics", "inverse_dynamics_gradient"),
    "fd_and_fd_gradient": ("forward_dynamics", "forward_dynamics_gradient"),
    "dynamics_gradients": ("inverse_dynamics_gradient", "forward_dynamics_gradient"),
    "all_dynamics": _FD + ("aba", "crba", "inverse_dynamics_gradient", "forward_dynamics_gradient"),
    "dynamics_only": _FD + ("aba", "crba", "inverse_dynamics_gradient", "forward_dynamics_gradient"),
    "kinematics_only": ("end_effector_pose", "end_effector_pose_gradient", "end_effector_pose_hessian"),
}


def model(robot, floating):
    from URDFParser import URDFParser
    from grid_assets import robot_urdf
    from RBDReference import RBDReference
    with contextlib.redirect_stdout(io.StringIO()):
        return RBDReference(URDFParser().parse(str(robot_urdf(robot)), floating_base=floating))


def references(spec, rows, reference):
    """``{"<case>/<buffer>": [state][entry]}`` for one program. Tiers share their values."""
    parts = COMPOSED.get(spec["operation"], (spec["operation"],))
    out = {}
    for convention in dict.fromkeys(case.split("/")[0] for case in spec["cases"]):
        states = [State(reference, row, convention == "mjx") for row in rows]
        buffers = {}
        for part in parts:
            values = [REFERENCES[part](s) for s in states]
            buffers.update({b: np.stack([v[b] for v in values]).astype(np.float64) for b in values[0]})
        for case in spec["cases"]:
            if case.split("/")[0] == convention:
                out.update({f"{case}/{b}": v for b, v in buffers.items()})
    return out
