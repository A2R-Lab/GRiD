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

def _num(x):
    """An array in float64, or unchanged when complex: the second-order transforms
    differentiate the first-order ones by a complex step."""
    x = np.asarray(x)
    return x if np.iscomplexobj(x) else x.astype(np.float64)


def _skew(e):
    return np.array([[0.0, -e[2], e[1]], [e[2], 0.0, -e[0]], [-e[1], e[0], 0.0]])


def _g_matrix(R, nv):
    R = np.asarray(R)
    G = np.broadcast_to(np.eye(nv, dtype=R.dtype if np.iscomplexobj(R) else np.float64),
                        (R.shape[0], nv, nv)).copy()
    G[:, _LIN, _LIN] = R
    return G


def _cross_cols(vec, sign, nv):
    """(B, nv, nv) with base-rotation column ``a`` equal to ``sign * (e_a x vec)``
    in the base-linear rows."""
    out = np.zeros((vec.shape[0], nv, nv), dtype=vec.dtype)
    eye = np.eye(3)
    for a in range(3):
        out[:, _LIN, 3 + a] = sign * np.cross(eye[a], vec)
    return out


def id_gradient_pin_to_mjx(dtau_dq, dtau_dqd, M, tau_pin, qd_pin, qdd_pin, R):
    """``(dtau/dqpos, dtau/dqvel)`` in MuJoCo coordinates from the pin gradients
    ``(B, nv, nv)``, the mass matrix, the pin torque and the pin inputs."""
    dtau_dq = _num(dtau_dq); dtau_dqd = _num(dtau_dqd)
    M = _num(M); tau_pin = _num(tau_pin)
    qd_pin = _num(qd_pin); qdd_pin = _num(qdd_pin)
    nv = dtau_dq.shape[-1]
    G = _g_matrix(R, nv)
    Ginv = G.transpose(0, 2, 1)
    v_lin = qd_pin[:, _LIN]; omega = qd_pin[:, _ANG]; qdd_lin = qdd_pin[:, _LIN]
    eye = np.eye(3)
    dtype = np.result_type(dtau_dq, dtau_dqd, M, tau_pin, qd_pin, qdd_pin, G)
    # derivative of the output map G along the base rotation: R [e_a]x tau_lin
    pref = np.zeros(dtau_dq.shape, dtype=dtype)
    Ja_q = _cross_cols(qdd_lin, -1.0, nv).astype(dtype)
    Ja_v = np.zeros(dtau_dq.shape, dtype=dtype)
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
    dqdd_dq = _num(dqdd_dq); dqdd_dqd = _num(dqdd_dqd)
    Minv = _num(Minv); qdd_pin = _num(qdd_pin)
    qd_pin = _num(qd_pin); u_pin = _num(u_pin)
    nv = dqdd_dq.shape[-1]
    G = _g_matrix(R, nv)
    Ginv = G.transpose(0, 2, 1)
    v_lin = qd_pin[:, _LIN]; omega = qd_pin[:, _ANG]; u_lin = u_pin[:, _LIN]; qdd_lin = qdd_pin[:, _LIN]
    eye = np.eye(3)
    dtype = np.result_type(dqdd_dq, dqdd_dqd, Minv, qdd_pin, qd_pin, u_pin, G)
    rot = lambda vec: np.einsum('bij,bj->bi', R, vec)
    inner_q = dqdd_dq @ Ginv + dqdd_dqd @ _cross_cols(v_lin, -1.0, nv) + Minv @ _cross_cols(u_lin, -1.0, nv)
    out_q = np.zeros(dqdd_dq.shape, dtype=dtype)
    out_v = np.zeros(dqdd_dq.shape, dtype=dtype)
    for a in range(3):
        # the output map R (a_lin + omega x v_lin): its own turn, and the turn of v_lin
        out_q[:, _LIN, 3 + a] = (rot(np.cross(eye[a], qdd_lin + np.cross(omega, v_lin)))
                                 + rot(np.cross(omega, -np.cross(eye[a], v_lin))))
        out_v[:, _LIN, a] = rot(np.cross(omega, R[:, a, :]))
        out_v[:, _LIN, 3 + a] = rot(np.cross(eye[a], v_lin))
    return G @ inner_q + out_q, G @ (dqdd_dqd @ Ginv) + out_v


# --- second-order and step transforms pin->mjx ----------------------------------
# Batched host forms of ``second_order_id_pin_to_mjx``, ``second_order_fd_pin_to_mjx``,
# ``integrator_gradient_pin_to_mjx`` and ``integrator_hessian_pin_to_mjx`` in the
# reference's ``mujoco_convention``. A MuJoCo second derivative is one derivative of
# the MuJoCo first-order gradient, so each tensor is the complex-step derivative of
# the first-order transform above along the change of its pin inputs that one MuJoCo
# coordinate causes. The step is exact to roundoff (no subtraction). Used where no
# kernel twin applies: a world-fixed load on a floating base.

_STEP = 1e-30


def _input_jacobians(qd_pin, qdd_pin, R, nv):
    """Derivatives of the MuJoCo-to-pin input conversions at the base point:
    ``(Jq, Jv_q, Ja_q, Ja_v)`` with ``Jq = G^T`` (configuration tangent, also the
    velocity and force columns), ``Jv_q`` / ``Ja_q`` the change of the pin velocity
    and acceleration along a configuration direction, and ``Ja_v`` the change of the
    pin acceleration along a MuJoCo velocity direction."""
    v_lin = qd_pin[:, _LIN]; omega = qd_pin[:, _ANG]
    eye = np.eye(3)
    Jq = _g_matrix(R, nv).transpose(0, 2, 1)
    Jv_q = _cross_cols(v_lin, -1.0, nv)
    Ja_q = _cross_cols(qdd_pin[:, _LIN], -1.0, nv)
    Ja_v = np.zeros_like(Jv_q)
    for a in range(3):
        Ja_q[:, _LIN, 3 + a] += -np.cross(eye[a], np.cross(omega, v_lin)) + np.cross(omega, np.cross(eye[a], v_lin))
        Ja_v[:, _LIN, a] = -np.cross(omega, R[:, a, :])
        Ja_v[:, _LIN, 3 + a] = -np.cross(eye[a], v_lin)
    return Jq, Jv_q, Ja_q, Ja_v


def _rotation_step(R, k):
    """Derivative of the base rotation along configuration tangent ``k``: ``R [e_a]x``
    on the three base-rotation directions, zero elsewhere."""
    if not 3 <= k < 6:
        return np.zeros_like(R)
    return R @ _skew(np.eye(3)[k - 3])


def dM_dq_pin_to_mjx(dM_dq, M, R):
    """``dM/dq`` in MuJoCo coordinates, index order ``[i, l, k] = d M_il / dq_k``."""
    dM_dq = np.asarray(dM_dq, dtype=np.float64); M = np.asarray(M, dtype=np.float64)
    nv = M.shape[-1]
    G = _g_matrix(R, nv)
    Gt = G.transpose(0, 2, 1)
    out = np.einsum('bai,bijk,bcj->back', G, np.einsum('bilm,bmk->bilk', dM_dq, Gt), G)
    for a in range(3):
        Gd = np.zeros_like(G)
        Gd[:, _LIN, _LIN] = _rotation_step(R, 3 + a)
        out[:, :, :, 3 + a] += Gd @ M @ Gt + G @ M @ Gd.transpose(0, 2, 1)
    return out


def second_order_id_pin_to_mjx(blocks, dtau_dq, dtau_dqd, M, tau_pin, qd_pin, qdd_pin, R):
    """The four ``idsva_so`` tensors ``(d2tau_dqdq, d2tau_dvdq, d2tau_dvdv, dM_dq)``,
    each ``(B, nv, nv, nv)``, in MuJoCo coordinates from the pin tensors, the pin
    first-order gradients, the mass matrix, the pin torque and the pin inputs."""
    d2q, cross, d2v, dM = (np.asarray(t, dtype=np.float64) for t in blocks)
    dtau_dq = np.asarray(dtau_dq, dtype=np.float64); dtau_dqd = np.asarray(dtau_dqd, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64); tau_pin = np.asarray(tau_pin, dtype=np.float64)
    qd_pin = np.asarray(qd_pin, dtype=np.float64); qdd_pin = np.asarray(qdd_pin, dtype=np.float64)
    nv = M.shape[-1]
    Jq, Jv_q, Ja_q, Ja_v = _input_jacobians(qd_pin, qdd_pin, R, nv)
    out_q, out_x, out_v = np.zeros_like(d2q), np.zeros_like(d2q), np.zeros_like(d2q)
    step = 1j * _STEP
    for k in range(nv):
        # a configuration direction: the pin configuration, velocity and acceleration move
        jq, jv, ja = Jq[:, :, k], Jv_q[:, :, k], Ja_q[:, :, k]
        g0, g1 = id_gradient_pin_to_mjx(
            dtau_dq + step * (np.einsum('bijm,bm->bij', d2q, jq) + np.einsum('binj,bn->bij', cross, jv)
                              + np.einsum('bilj,bl->bij', dM, ja)),
            dtau_dqd + step * (np.einsum('bijm,bm->bij', cross, jq) + np.einsum('bijn,bn->bij', d2v, jv)),
            M + step * np.einsum('bilm,bm->bil', dM, jq),
            tau_pin + step * (np.einsum('bij,bj->bi', dtau_dq, jq) + np.einsum('bij,bj->bi', dtau_dqd, jv)
                              + np.einsum('bij,bj->bi', M, ja)),
            qd_pin + step * jv, qdd_pin + step * ja, R + step * _rotation_step(R, k))
        out_q[:, :, :, k] = np.imag(g0) / _STEP
        out_x[:, :, :, k] = np.imag(g1) / _STEP
        # a velocity direction: the pin velocity and acceleration move
        jv, ja = Jq[:, :, k], Ja_v[:, :, k]
        g1 = id_gradient_pin_to_mjx(
            dtau_dq + step * (np.einsum('binj,bn->bij', cross, jv) + np.einsum('bilj,bl->bij', dM, ja)),
            dtau_dqd + step * np.einsum('bijn,bn->bij', d2v, jv), M,
            tau_pin + step * (np.einsum('bij,bj->bi', dtau_dqd, jv) + np.einsum('bij,bj->bi', M, ja)),
            qd_pin + step * jv, qdd_pin + step * ja, R)[1]
        out_v[:, :, :, k] = np.imag(g1) / _STEP
    return out_q, out_x, out_v, dM_dq_pin_to_mjx(dM, M, R)


def second_order_fd_pin_to_mjx(blocks, dqdd_dq, dqdd_dqd, Minv, qdd_pin, qd_pin, u_pin, R):
    """The four ``fdsva_so`` tensors ``(d2qdd_dqdq, d2qdd_dvdq, d2qdd_dvdv, d2qdd_dudq)``,
    each ``(B, nv, nv, nv)``, in MuJoCo coordinates from the pin tensors, the pin
    first-order gradients, the inverse mass matrix, the pin acceleration and the pin inputs.
    The last tensor is ``[output, generalized force, configuration tangent]``, as on
    every other path."""
    d2q, cross, d2v, dudq = (np.asarray(t, dtype=np.float64) for t in blocks)
    dqdd_dq = np.asarray(dqdd_dq, dtype=np.float64); dqdd_dqd = np.asarray(dqdd_dqd, dtype=np.float64)
    Minv = np.asarray(Minv, dtype=np.float64); qdd_pin = np.asarray(qdd_pin, dtype=np.float64)
    qd_pin = np.asarray(qd_pin, dtype=np.float64); u_pin = np.asarray(u_pin, dtype=np.float64)
    nv = Minv.shape[-1]
    Jq, Jv_q, _, _ = _input_jacobians(qd_pin, qdd_pin, R, nv)
    Ju_q = _cross_cols(u_pin[:, _LIN], -1.0, nv)
    out_q, out_x, out_v, out_u = (np.zeros_like(d2q) for _ in range(4))
    step = 1j * _STEP
    for k in range(nv):
        # a configuration direction: the pin configuration, velocity and applied force move
        jq, jv, ju = Jq[:, :, k], Jv_q[:, :, k], Ju_q[:, :, k]
        g0, g1 = fd_gradient_pin_to_mjx(
            dqdd_dq + step * (np.einsum('bijm,bm->bij', d2q, jq) + np.einsum('binj,bn->bij', cross, jv)
                              + np.einsum('bilj,bl->bij', dudq, ju)),
            dqdd_dqd + step * (np.einsum('bijm,bm->bij', cross, jq) + np.einsum('bijn,bn->bij', d2v, jv)),
            Minv + step * np.einsum('bijm,bm->bij', dudq, jq),
            qdd_pin + step * (np.einsum('bij,bj->bi', dqdd_dq, jq) + np.einsum('bij,bj->bi', dqdd_dqd, jv)
                              + np.einsum('bij,bj->bi', Minv, ju)),
            qd_pin + step * jv, u_pin + step * ju, R + step * _rotation_step(R, k))
        out_q[:, :, :, k] = np.imag(g0) / _STEP
        out_x[:, :, :, k] = np.imag(g1) / _STEP
        # a velocity direction
        jv = Jq[:, :, k]
        g1 = fd_gradient_pin_to_mjx(
            dqdd_dq + step * np.einsum('binj,bn->bij', cross, jv),
            dqdd_dqd + step * np.einsum('bijn,bn->bij', d2v, jv), Minv,
            qdd_pin + step * np.einsum('bij,bj->bi', dqdd_dqd, jv), qd_pin + step * jv, u_pin, R)[1]
        out_v[:, :, :, k] = np.imag(g1) / _STEP
        # an applied-force direction
        ju = Jq[:, :, k]
        g0 = fd_gradient_pin_to_mjx(
            dqdd_dq + step * np.einsum('bilj,bl->bij', dudq, ju), dqdd_dqd, Minv,
            qdd_pin + step * np.einsum('bij,bj->bi', Minv, ju), qd_pin, u_pin + step * ju, R)[0]
        out_u[:, :, k, :] = np.imag(g0) / _STEP          # [output, force k, configuration]
    return out_q, out_x, out_v, out_u


def integrator_gradient_pin_to_mjx(dAB_pin, qdd_pin, qd_pin, u_pin, R, dt, semi_implicit):
    """The MuJoCo step Jacobian ``(B, 2 nv, 3 nv)`` of an Euler or semi-implicit Euler
    step from the pin one, the pin acceleration and the pin inputs. The velocity rows
    are the MuJoCo velocity step ``qvel + dt qacc``; the base-position rows follow the
    global additive position step; the other position rows are the pin ones with
    their columns reframed."""
    dAB_pin = _num(dAB_pin); qdd_pin = _num(qdd_pin); qd_pin = _num(qd_pin); u_pin = _num(u_pin)
    nv = qd_pin.shape[-1]
    G = _g_matrix(R, nv)
    Ginv = G.transpose(0, 2, 1)
    Tq, Tv, Tu = dAB_pin[:, :nv, :nv], dAB_pin[:, :nv, nv:2 * nv], dAB_pin[:, :nv, 2 * nv:]
    Bq, Bv, Bu = dAB_pin[:, nv:, :nv], dAB_pin[:, nv:, nv:2 * nv], dAB_pin[:, nv:, 2 * nv:]
    eye = np.eye(nv)
    # the pin forward-dynamics gradient is in the velocity rows: [dt Fq | I + dt Fv | dt Minv]
    Fq, Fv = fd_gradient_pin_to_mjx(Bq / dt, (Bv - eye) / dt, Bu / dt, qdd_pin, qd_pin, u_pin, R)
    botq, botv, botu = dt * Fq, eye + dt * Fv, G @ Bu @ Ginv
    topq = Tq @ Ginv + Tv @ _cross_cols(qd_pin[:, _LIN], -1.0, nv) + Tu @ _cross_cols(u_pin[:, _LIN], -1.0, nv)
    topv = Tv @ Ginv
    topu = Tu @ Ginv
    dtype = np.result_type(topq, botq)
    topq, topv, topu = topq.astype(dtype), topv.astype(dtype), topu.astype(dtype)
    topq[:, _LIN, :] = 0.0; topv[:, _LIN, :] = 0.0; topu[:, _LIN, :] = 0.0
    for a in range(3):
        topq[:, a, a] = 1.0
        if semi_implicit:
            topq[:, a, :] += dt * botq[:, a, :]
            topv[:, a, :] += dt * botv[:, a, :]
            topu[:, a, :] += dt * botu[:, a, :]
        else:
            topv[:, a, a] = dt
    return np.concatenate((np.concatenate((topq, topv, topu), axis=2),
                           np.concatenate((botq, botv, botu), axis=2)), axis=1)


def integrator_hessian_pin_to_mjx(d2AB_pin, dAB_pin, qdd_pin, qd_pin, u_pin, R, dt, semi_implicit):
    """The MuJoCo step Hessian ``(B, 2 nv, 3 nv, 3 nv)``, perturbation axis before the
    gradient-column axis, from the pin one, the pin step Jacobian, the pin
    acceleration and the pin inputs."""
    d2AB_pin = np.asarray(d2AB_pin, dtype=np.float64); dAB_pin = np.asarray(dAB_pin, dtype=np.float64)
    qdd_pin = np.asarray(qdd_pin, dtype=np.float64)
    qd_pin = np.asarray(qd_pin, dtype=np.float64); u_pin = np.asarray(u_pin, dtype=np.float64)
    nv = qd_pin.shape[-1]
    Jq, Jv_q, _, _ = _input_jacobians(qd_pin, qdd_pin, R, nv)
    Ju_q = _cross_cols(u_pin[:, _LIN], -1.0, nv)
    Bq, Bv, Bu = dAB_pin[:, nv:, :nv], dAB_pin[:, nv:, nv:2 * nv], dAB_pin[:, nv:, 2 * nv:]
    Fq, Fv, Minv = Bq / dt, (Bv - np.eye(nv)) / dt, Bu / dt
    zero = np.zeros_like(qd_pin)
    out = np.zeros_like(d2AB_pin)
    step = 1j * _STEP
    for k in range(3 * nv):
        block, col = divmod(k, nv)
        jq, jv, ju, dR = zero, zero, zero, np.zeros_like(R)
        if block == 0:
            jq, jv, ju, dR = Jq[:, :, col], Jv_q[:, :, col], Ju_q[:, :, col], _rotation_step(R, col)
        elif block == 1:
            jv = Jq[:, :, col]
        else:
            ju = Jq[:, :, col]
        d_dAB = np.einsum('boac,ba->boc', d2AB_pin, np.concatenate((jq, jv, ju), axis=1))
        d_qdd = (np.einsum('bij,bj->bi', Fq, jq) + np.einsum('bij,bj->bi', Fv, jv)
                 + np.einsum('bij,bj->bi', Minv, ju))
        g = integrator_gradient_pin_to_mjx(dAB_pin + step * d_dAB, qdd_pin + step * d_qdd, qd_pin + step * jv,
                                           u_pin + step * ju, R + step * dR, dt, semi_implicit)
        out[:, :, k, :] = np.imag(g) / _STEP
    return out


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
