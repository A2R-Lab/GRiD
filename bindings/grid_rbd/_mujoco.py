"""MuJoCo / mjx output-convention transforms (binding-side mirror).

A self-contained copy of the floating-base pin<->mjx value transforms validated
in ``external/RBDReference/equivalents/mujoco_convention.py`` (which the binding cannot
import). Used by ``RobotHandle`` when ``output_convention="mujoco"``.

GRiD is natively pinocchio-convention. For a free-floating base MuJoCo differs in
two ways: the free-flyer quaternion is wxyz (pin/GRiD xyzw), and the free-joint
velocity is ``[v_lin GLOBAL ; omega LOCAL]`` (pin spatial twist is fully LOCAL),
related by ``G(q) = blockdiag(R, I_3)`` on the leading 6 tangent DOF. ``G`` is
orthogonal, so ``G^{-1}=G^T`` and ``G^{-T}=G``. Acceleration is NOT a plain
rotation: ``a_mjx_lin = R(a_pin_lin + omega x v_local)``.

Every function is a no-op for a fixed base (``floating=False``) — the mjx flag is
a provable, byte-identical no-op there. Batched: leading axis is the batch.

Tangent layout assumed (matches the binding's floating output ordering): the
free-flyer root occupies q ``[pos(3), quat_xyzw(4)]`` and tangent
``[v_lin(3), omega(3)]`` at the front; everything after is internal joints.
"""
from __future__ import annotations

import numpy as np

_QUAT = slice(3, 7)
_LIN = slice(0, 3)
_ANG = slice(3, 6)


def _R_from_quat_xyzw(q4):
    """Batched 3x3 rotation(s) from xyzw quaternion(s); q4 shape (..., 4)."""
    x, y, z, w = q4[..., 0], q4[..., 1], q4[..., 2], q4[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.empty(q4.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1 - 2 * (yy + zz); R[..., 0, 1] = 2 * (xy - wz);     R[..., 0, 2] = 2 * (xz + wy)
    R[..., 1, 0] = 2 * (xy + wz);     R[..., 1, 1] = 1 - 2 * (xx + zz); R[..., 1, 2] = 2 * (yz - wx)
    R[..., 2, 0] = 2 * (xz - wy);     R[..., 2, 1] = 2 * (yz + wx);     R[..., 2, 2] = 1 - 2 * (xx + yy)
    return R


def base_rotation(q):
    """(B,3,3) base rotation(s) from a batched floating-base config ``q`` (B,nq)."""
    return _R_from_quat_xyzw(np.asarray(q, dtype=np.float64)[:, _QUAT])


# --- configuration / input relabels -------------------------------------------

def q_pin_to_mjx(q, floating):
    q = np.array(q, dtype=np.float64, copy=True)
    if floating:
        quat = q[:, _QUAT].copy()
        q[:, 3] = quat[:, 3]; q[:, 4] = quat[:, 0]; q[:, 5] = quat[:, 1]; q[:, 6] = quat[:, 2]
    return q


def q_mjx_to_pin(q, floating):
    q = np.array(q, dtype=np.float64, copy=True)
    if floating:
        wxyz = q[:, _QUAT].copy()
        q[:, 3] = wxyz[:, 1]; q[:, 4] = wxyz[:, 2]; q[:, 5] = wxyz[:, 3]; q[:, 6] = wxyz[:, 0]
    return q


def v_mjx_to_pin(v, R, floating):
    v = np.array(v, dtype=np.float64, copy=True)
    if floating:
        v[:, _LIN] = np.einsum('bji,bj->bi', R, v[:, _LIN])   # R^T @ v_lin
    return v


def v_pin_to_mjx(v, R, floating):
    v = np.array(v, dtype=np.float64, copy=True)
    if floating:
        v[:, _LIN] = np.einsum('bij,bj->bi', R, v[:, _LIN])   # R @ v_lin
    return v


force_mjx_to_pin = v_mjx_to_pin     # covector: G^{-T}=G, so input uses R^T as well


def accel_mjx_to_pin(a, v_pin, R, floating):
    """a_pin_lin = R^T a_mjx_lin - omega x v_local (v_pin already in pin frame)."""
    a = np.array(a, dtype=np.float64, copy=True)
    if floating:
        v_pin = np.asarray(v_pin, dtype=np.float64)
        omega = v_pin[:, _ANG]; v_lin = v_pin[:, _LIN]
        a[:, _LIN] = np.einsum('bji,bj->bi', R, a[:, _LIN]) - np.cross(omega, v_lin)
    return a


def accel_pin_to_mjx(a, v_pin, R, floating):
    """a_mjx_lin = R(a_pin_lin + omega x v_local)."""
    a = np.array(a, dtype=np.float64, copy=True)
    if floating:
        v_pin = np.asarray(v_pin, dtype=np.float64)
        omega = v_pin[:, _ANG]; v_lin = v_pin[:, _LIN]
        a[:, _LIN] = np.einsum('bij,bj->bi', R, a[:, _LIN] + np.cross(omega, v_lin))
    return a


# --- value-output transforms pin->mjx -----------------------------------------

def integrator_step_pin_to_mjx(x_pin, q_pin, qd_pin, R, dt, semi_implicit, nq):
    """MuJoCo output of a single-stage step from the pin step ``x_pin = [q; qd]``
    taken from the pin state ``(q_pin, qd_pin)``: the velocity steps with the
    MuJoCo-frame acceleration (base-linear block ``R (qd_new + dt omega x v)``),
    the base position takes the global additive step with the world-frame
    linear velocity of step k (Euler) or k+1 (semi-implicit Euler), and the base
    quaternion is reordered. The host form of the integrator kernel's epilogue
    (``gen_mjx_integrator_output``)."""
    x = np.array(x_pin, dtype=np.float64, copy=True)
    q_pin = np.asarray(q_pin, dtype=np.float64)
    qd_pin = np.asarray(qd_pin, dtype=np.float64)
    omega = qd_pin[:, _ANG]; v_lin = qd_pin[:, _LIN]
    lin = np.einsum('bij,bj->bi', R, x[:, nq:nq + 3] + dt * np.cross(omega, v_lin))
    x[:, nq:nq + 3] = lin
    step = lin if semi_implicit else np.einsum('bij,bj->bi', R, v_lin)
    x[:, :nq] = q_pin_to_mjx(x[:, :nq], True)
    x[:, 0:3] = q_pin[:, 0:3] + dt * step
    return x


# --- first-order gradient transforms pin->mjx ----------------------------------
# Batched host forms of ``id_gradient_pin_to_mjx`` / ``fd_gradient_pin_to_mjx`` in
# the reference's ``mujoco_convention``. A MuJoCo derivative in ``qpos`` holds
# ``qvel`` and ``qacc`` (or the applied force) fixed in MuJoCo coordinates, so a
# turn of the base also turns the pin-frame inputs the kernels consumed; the
# base-rotation columns pick up those couplings. Used where no kernel twin
# applies: a world-fixed load on a floating base.

def _g_matrix(R, nv):
    G = np.broadcast_to(np.eye(nv), (R.shape[0], nv, nv)).copy()
    G[:, _LIN, _LIN] = R
    return G


def _cross_cols(vec, sign, nv):
    """(B, nv, nv) with base-rotation column ``a`` equal to ``sign * (e_a x vec)``
    in the base-linear rows."""
    out = np.zeros((vec.shape[0], nv, nv))
    eye = np.eye(3)
    for a in range(3):
        out[:, _LIN, 3 + a] = sign * np.cross(eye[a], vec)
    return out


def id_gradient_pin_to_mjx(dtau_dq, dtau_dqd, M, tau_pin, qd_pin, qdd_pin, R):
    """``(dtau/dqpos, dtau/dqvel)`` in MuJoCo coordinates from the pin gradients
    ``(B, nv, nv)``, the mass matrix, the pin torque and the pin inputs."""
    dtau_dq = np.asarray(dtau_dq, dtype=np.float64); dtau_dqd = np.asarray(dtau_dqd, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64); tau_pin = np.asarray(tau_pin, dtype=np.float64)
    qd_pin = np.asarray(qd_pin, dtype=np.float64); qdd_pin = np.asarray(qdd_pin, dtype=np.float64)
    nv = dtau_dq.shape[-1]
    G = _g_matrix(R, nv)
    Ginv = G.transpose(0, 2, 1)
    v_lin = qd_pin[:, _LIN]; omega = qd_pin[:, _ANG]; qdd_lin = qdd_pin[:, _LIN]
    eye = np.eye(3)
    # derivative of the output map G along the base rotation: R [e_a]x tau_lin
    pref = np.zeros_like(dtau_dq)
    Ja_q = _cross_cols(qdd_lin, -1.0, nv)
    Ja_v = np.zeros_like(dtau_dq)
    for a in range(3):
        pref[:, _LIN, 3 + a] = np.einsum('bij,bj->bi', R, np.cross(eye[a], tau_pin[:, _LIN]))
        Ja_q[:, _LIN, 3 + a] += -np.cross(eye[a], np.cross(omega, v_lin)) + np.cross(omega, np.cross(eye[a], v_lin))
        Ja_v[:, _LIN, a] = -np.cross(omega, R[:, a, :])          # R^T e_a is row a of R
        Ja_v[:, _LIN, 3 + a] = -np.cross(eye[a], v_lin)
    dq = pref + G @ (dtau_dq @ Ginv + dtau_dqd @ _cross_cols(v_lin, -1.0, nv) + M @ Ja_q)
    dqd = G @ (dtau_dqd @ Ginv + M @ Ja_v)
    return dq, dqd


def fd_gradient_pin_to_mjx(dqdd_dq, dqdd_dqd, Minv, qdd_pin, qd_pin, u_pin, R):
    """``(dqacc/dqpos, dqacc/dqvel)`` in MuJoCo coordinates from the pin gradients
    ``(B, nv, nv)``, the inverse mass matrix, the pin acceleration and the pin inputs."""
    dqdd_dq = np.asarray(dqdd_dq, dtype=np.float64); dqdd_dqd = np.asarray(dqdd_dqd, dtype=np.float64)
    Minv = np.asarray(Minv, dtype=np.float64); qdd_pin = np.asarray(qdd_pin, dtype=np.float64)
    qd_pin = np.asarray(qd_pin, dtype=np.float64); u_pin = np.asarray(u_pin, dtype=np.float64)
    nv = dqdd_dq.shape[-1]
    G = _g_matrix(R, nv)
    Ginv = G.transpose(0, 2, 1)
    v_lin = qd_pin[:, _LIN]; omega = qd_pin[:, _ANG]; u_lin = u_pin[:, _LIN]; qdd_lin = qdd_pin[:, _LIN]
    eye = np.eye(3)
    rot = lambda vec: np.einsum('bij,bj->bi', R, vec)
    inner_q = dqdd_dq @ Ginv + dqdd_dqd @ _cross_cols(v_lin, -1.0, nv) + Minv @ _cross_cols(u_lin, -1.0, nv)
    out_q = np.zeros_like(dqdd_dq)
    out_v = np.zeros_like(dqdd_dq)
    for a in range(3):
        # the output map R (a_lin + omega x v_lin): its own turn, and the turn of v_lin
        out_q[:, _LIN, 3 + a] = (rot(np.cross(eye[a], qdd_lin + np.cross(omega, v_lin)))
                                 + rot(np.cross(omega, -np.cross(eye[a], v_lin))))
        out_v[:, _LIN, a] = rot(np.cross(omega, R[:, a, :]))
        out_v[:, _LIN, 3 + a] = rot(np.cross(eye[a], v_lin))
    return G @ inner_q + out_q, G @ (dqdd_dqd @ Ginv) + out_v


def id_tau_pin_to_mjx(tau, R, floating):
    tau = np.array(tau, dtype=np.float64, copy=True)
    if floating:
        tau[:, _LIN] = np.einsum('bij,bj->bi', R, tau[:, _LIN])
    return tau


def fd_qdd_pin_to_mjx(qdd, qd_pin, R, floating):
    return accel_pin_to_mjx(qdd, qd_pin, R, floating)


def _congruence(M, R, floating):
    """G M G^T for batched M (B,nv,nv); G = I except top-left 3x3 = R."""
    if not floating:
        return np.asarray(M, dtype=np.float64)
    M = np.array(M, dtype=np.float64, copy=True)
    # left-multiply rows 0:3 by R, then right-multiply cols 0:3 by R^T.
    M[:, _LIN, :] = np.einsum('bij,bjk->bik', R, M[:, _LIN, :])
    M[:, :, _LIN] = np.einsum('bik,bjk->bij', M[:, :, _LIN], R)
    return M


mass_matrix_pin_to_mjx = _congruence    # M_mjx = G M G^T (G^{-T}=G)
minv_pin_to_mjx = _congruence           # Minv_mjx = G Minv G^T
coriolis_matrix_pin_to_mjx = _congruence  # C_mjx = G C G^T (true similarity; C non-symmetric)


def jacobian_pin_to_mjx(J, R, floating):
    """Column reframe J_mjx = J G^{-1} for a batched Jacobian J (B, n_rows, NV):
    the base-linear COLUMNS 0:3 (the free-flyer linear-velocity dofs) right-multiply
    by R^T; the output rows are frame-invariant. Covers frame_jacobian / _dot /
    jacobian_com / the CCRBA matrix A / cmm_time_variation / ee_pose_gradient."""
    if not floating:
        return np.asarray(J, dtype=np.float64)
    J = np.array(J, dtype=np.float64, copy=True)
    # new base cols: J_mjx[:, :, c] = sum_k J[:, :, k] R[c, k]  (= J_lin @ R^T)
    J[:, :, _LIN] = np.einsum('brk,bck->brc', J[:, :, _LIN], R)
    return J
