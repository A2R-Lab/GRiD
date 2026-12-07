"""ONE implementation of the analytic VJP recipes (A4-1 vjp_ops, approved
2026-09-09). The jax custom_vjp closures and the torch autograd.Function
backwards previously duplicated the same five facts per differentiable op —
which analytic gradient backs it, the saved residuals, the per-input
cotangent recipes (Jacobian blocks / M⁻¹ / regressor), the quaternion
configuration pull-back, and the non-diff set. Those facts now live in
``grid_codegen.abi_specs`` (``AbiSpec.vjp``: a :class:`VjpSpec`); this module
is the one driver both surfaces call. The surfaces keep only their
registration shells (``defvjp`` / the ``ctx`` protocol) plus callables that
return SHAPED gradient-op outputs (their ``out_layout`` applied via
``_shape_out`` / ``apply_out_layout``).

Framework-agnostic like ``_out_transform`` (imports NO numpy/jax/torch):

- The contraction is a broadcast matmul ``(ct[..., None, :] @ G)[..., 0, :]``,
  which spells identically on jax arrays and torch tensors and replaces both
  ``jnp.einsum('...o,...oi->...i')`` and ``torch.bmm`` — gated bit-identical
  against the pre-collapse gradients on real kernels.
- Contracting the whole block matrix ``[A|B|…]`` and splitting the result is
  EXACTLY contracting each block separately (each output element reduces over
  the same rows either way), so the fd/id halves, the EE single block, and
  the integrator thirds all flow through one path.
- Every surface passes velocity-like inputs and dynamics outputs at the tangent
  width NV (2026-09-26 width contract), so no padding or slicing happens here;
  only the configuration cotangent needs the quaternion pull-back.
"""
from __future__ import annotations

from ._out_transform import _concat_last


def _contract(ct, G):
    """Row-cotangent × matrix over the last two axes: (…, o) × (…, o, i) →
    (…, i). Identical spelling for jax and torch.

    Spelled as broadcast multiply + sum, NOT ``(ct[..., None, :] @ G)``:
    under ``jax.jacobian`` the batched matmul lowers to an XLA gemm that is
    TF32-eligible at the DEFAULT matmul precision (10-bit mantissa → ~5e-4
    relative error; repro 2026-09-10: jacrev dc/dq off by 0.013 on O(64)
    entries while the eager per-one-hot vjp was bit-exact, and
    ``jax.default_matmul_precision("highest")`` restored 0.0). Multiply+sum
    lowers to an exact fp32 multiply/reduce on both frameworks — the same
    class the pre-collapse einsum spelling used — and these contractions are
    tiny (nv × len(wrt)·nv), so gemm throughput is irrelevant."""
    return (ct[..., :, None] * G).sum(-2)


def _quaternion_cotangent(g_ang, p, scalar_first=False):
    """Pull a local SO(3) cotangent through quaternion normalization.

    Pin kernels evaluate R(p/|p|); 2*vec(qhat^-1 * dp)/|p| maps ambient
    perturbations to their local angular tangent. The radial derivative is zero.
    MuJoCo's unit-quaternion contract uses the same tangential pullback.
    """
    pn = (p * p).sum(-1, keepdims=True) ** 0.5
    qn = p / pn
    if scalar_first:
        w, x, y, z = qn[..., 0:1], qn[..., 1:2], qn[..., 2:3], qn[..., 3:4]
    else:
        x, y, z, w = qn[..., 0:1], qn[..., 1:2], qn[..., 2:3], qn[..., 3:4]
    a0, a1, a2 = g_ang[..., 0:1], g_ang[..., 1:2], g_ang[..., 2:3]
    gx = w * a0 - z * a1 + y * a2
    gy = z * a0 + w * a1 - x * a2
    gz = -y * a0 + x * a1 + w * a2
    gw = -x * a0 - y * a1 - z * a2
    return _concat_last([gw, gx, gy, gz] if scalar_first else [gx, gy, gz, gw]) * (2 / pn)


def _tangent_from_quaternion_cotangent(c, p, scalar_first=False):
    """Transpose of the output-side chart map of a quaternion block.

    A local angular tangent ``delta`` moves a unit quaternion by
    ``dq = 0.5 * q (x) (delta, 0)`` (the retract's derivative at zero), a
    4 x 3 map whose transpose sends an ambient quaternion cotangent ``c`` to
    ``0.5 * vec(qhat^-1 (x) c)``. This is the direction
    :func:`_quaternion_cotangent` does not cover: that one pulls a tangent
    cotangent back to an ambient INPUT, this one pulls an ambient OUTPUT
    cotangent forward onto the tangent rows of a gradient kernel.
    """
    pn = (p * p).sum(-1, keepdims=True) ** 0.5
    qn = p / pn
    if scalar_first:
        w, x, y, z = qn[..., 0:1], qn[..., 1:2], qn[..., 2:3], qn[..., 3:4]
        cw, cx, cy, cz = c[..., 0:1], c[..., 1:2], c[..., 2:3], c[..., 3:4]
    else:
        x, y, z, w = qn[..., 0:1], qn[..., 1:2], qn[..., 2:3], qn[..., 3:4]
        cx, cy, cz, cw = c[..., 0:1], c[..., 1:2], c[..., 2:3], c[..., 3:4]
    dx = w * cx - x * cw - y * cz + z * cy
    dy = w * cy - y * cw - z * cx + x * cz
    dz = w * cz - z * cw - x * cy + y * cx
    return _concat_last([dx, dy, dz]) * 0.5


def integrator_state_cotangent(ct, x_next, *, nq, nv, mjx=False, layout=None):
    """Pull the ``nq + nv`` cotangent of the integrator state ``x_{k+1}`` onto
    the ``2 * nv`` tangent rows of ``integrator_gradient``.

    The gradient kernel's configuration rows are a local tangent at
    ``q_{k+1}``: a perturbation ``delta`` there moves the ambient state by
    the chart's derivative, block by block: identity on scalar joints, the
    quaternion map of :func:`_tangent_from_quaternion_cotangent` on a
    spherical block, and on the floating root ``R(q_{k+1}) delta_lin`` for
    the position (pin: the linear tangent is local; mjx: identity, its
    linear part is a world-frame add) plus the quaternion map (xyzw for pin,
    wxyz for mjx). The velocity rows are the ambient velocity itself. Scalar
    models (``nq == nv``) pass through unchanged.
    """
    if nq == nv:
        return ct
    if layout is None:
        raise ValueError("integrator_state_cotangent: quaternion joints need configuration_layout metadata")
    cq, cqd = ct[..., :nq], ct[..., nq:]
    qn = x_next[..., :nq]
    parts = []
    for kind, qi, vi, bnq, bnv in layout:
        c = cq[..., qi:qi + bnq]
        if kind == "euclidean":
            parts.append(c)
        elif kind == "spherical":
            parts.append(_tangent_from_quaternion_cotangent(c, qn[..., qi:qi + bnq]))
        elif kind == "floating":
            p = qn[..., qi + 3:qi + 7]
            c_lin = c[..., :3]
            if not mjx:
                pn = (p * p).sum(-1, keepdims=True) ** 0.5
                u = p / pn
                x, y, z, w = (u[..., i:i + 1] for i in range(4))
                l0, l1, l2 = (c_lin[..., i:i + 1] for i in range(3))
                # R(qhat)^T: a world position cotangent onto the local linear tangent.
                c_lin = _concat_last([
                    (1 - 2 * (y*y + z*z))*l0 + 2*(x*y + z*w)*l1 + 2*(x*z - y*w)*l2,
                    2*(x*y - z*w)*l0 + (1 - 2 * (x*x + z*z))*l1 + 2*(y*z + x*w)*l2,
                    2*(x*z + y*w)*l0 + 2*(y*z - x*w)*l1 + (1 - 2 * (x*x + y*y))*l2,
                ])
            parts.extend([c_lin, _tangent_from_quaternion_cotangent(c[..., 3:7], p, mjx)])
        else:
            raise ValueError(
                f"Unknown joint block kind {kind!r} in the cached joint layout; "
                f"re-register the robot with register_robot(..., force_rebuild=True).")
    tq = _concat_last(parts)
    if tq.shape[-1] != nv:
        raise ValueError("Integrator state cotangent layout does not match the tangent width")
    return _concat_last([tq, cqd])


def _configuration_cotangent(g, q, mjx=False, *, layout):
    """Map every independent joint's tangent block to its public q block.

    ``layout`` is validated model metadata: (kind, q_start, v_start, nq, nv).
    Spherical joints have their own xyzw quaternion at any position in the
    chain; nq>nv alone does NOT imply a free-flyer at the start. MuJoCo changes
    only the floating root to world-linear / local-angular / wxyz coordinates.
    """
    parts = []
    for kind, qi, vi, nq, nv in layout:
        block = g[..., vi:vi + nv]
        if kind == "euclidean":
            parts.append(block)
        elif kind == "spherical":
            parts.append(_quaternion_cotangent(block, q[..., qi:qi + nq]))
        elif kind == "floating":
            p = q[..., qi + 3:qi + 7]
            g_lin = block[..., :3]
            if not mjx:
                pn = (p * p).sum(-1, keepdims=True) ** 0.5
                qn = p / pn
                x, y, z, w = (qn[..., i:i + 1] for i in range(4))
                l0, l1, l2 = (g_lin[..., i:i + 1] for i in range(3))
                # R(qhat) maps the local linear tangent to world positions.
                g_lin = _concat_last([
                    (1 - 2 * (y*y + z*z))*l0 + 2*(x*y - z*w)*l1 + 2*(x*z + y*w)*l2,
                    2*(x*y + z*w)*l0 + (1 - 2*(x*x + z*z))*l1 + 2*(y*z - x*w)*l2,
                    2*(x*z - y*w)*l0 + 2*(y*z + x*w)*l1 + (1 - 2*(x*x + y*y))*l2,
                ])
            parts.extend([g_lin, _quaternion_cotangent(block[..., 3:6], p, mjx)])
        else:
            raise ValueError(
                f"Unknown joint block kind {kind!r} in the cached joint layout; "
                f"re-register the robot with register_robot(..., force_rebuild=True).")
    result = _concat_last(parts)
    if result.shape[-1] != q.shape[-1]:
        raise ValueError("Configuration cotangent layout does not match q")
    return result


def mass_kernel_missing(key, cause):
    """The error of a build that cannot give the acceleration cotangent."""
    return RuntimeError(
        f"{key}: differentiating with respect to qdd contracts the cotangent with the mass matrix "
        f"(d tau / d qdd = M(q)), which is the crba kernel. {cause}")


def vjp_backward(vjp, ct, ops, *, nv, nq, q=None, mjx=False, configuration_layout=None, wanted=None):
    """Run one recipe: returns ``{input_name: cotangent-or-None}``.

    ``vjp`` is the :class:`grid_codegen.abi_specs.VjpSpec` row. ``ct`` is the
    value cotangent (NV-wide for dynamics vectors, 6*NEE for the EE pose, 2NV
    for the integrator state). ``ops`` maps recipe roles to callables
    returning SHAPED arrays (built by the calling surface so this module stays
    framework- and dispatch-free):

    - ``"grad"``       → the grad_op output, last dim ``len(wrt) * nv``
                          (grad_concat halves / ee_grad / colmajor_whole dAB —
                          for ee_grad the contraction runs over its 6*NEE rows).
    - ``"minv"``       → (…, nv, nv), required when ``u_via_minv``.
    - ``"param_grad"`` → (…, nv, 10*NB), required when ``param_grad_op``.
    - ``"mass"``       → the mass matrix (…, nv, nv) in the convention of the
                          call, required when ``qdd_via_mass``.
    - ``"load"``       → ``J(q)^T`` as (…, nv, 6*NB), required when
                          ``f_ext_via``: column ``6*i + r`` is the generalized
                          force of a unit link-frame load on component ``r`` of
                          body ``i``, so a row cotangent contracted with it is
                          the link-frame spatial velocity of every body.

    Every role takes no argument and depends on the saved inputs only, never
    on the cotangent, so a surface may launch it from a kernel that has no
    batching rule of its own (``jax.jacrev`` maps the cotangent alone).

    ``wanted`` names the inputs the caller differentiates (``None``: every
    one). An input left out gets ``None`` and a role that only serves inputs
    left out is not called, so its kernel is neither launched nor required of
    the build.

    Velocity-like cotangents (qd/qdd/u) are the tangent blocks as contracted.
    The ``q`` cotangent is tangent-width from the contraction; on a model with
    quaternion joints (``nq != nv``) it is pulled back to the per-joint position
    layout by :func:`_configuration_cotangent` (needs the saved ``q`` and
    ``configuration_layout``). Scalar joints: identity.
    """
    want = (lambda name: True) if wanted is None else (lambda name: name in wanted)
    # A load that adds to u takes its cotangent from the cotangent of u.
    load_u = vjp.f_ext_via == "u" and want("f_ext")
    need = lambda name: want(name) or (name == "u" and load_u)
    out = dict.fromkeys((*vjp.residuals, *vjp.nondiff, "f_ext", *(("params",) if vjp.param_grad_op else ())))
    g_u = None
    # First, so that a load with no cotangent (a multistage step) is refused by name
    # before any kernel runs.
    load = ops["load"]() if vjp.f_ext_via and want("f_ext") else None
    if any(need(name) for name in vjp.wrt):
        G = ops["grad"]()
        g_all = _contract(ct, G)
        w = G.shape[-1] // len(vjp.wrt)
        for i, name in enumerate(vjp.wrt):
            if not need(name):
                continue
            block = g_all[..., i * w:(i + 1) * w]
            if name == "u":
                g_u = block
            if not want(name):
                continue
            if name == "q" and nq != nv:
                if q is None:
                    raise ValueError("vjp_backward: a quaternion-joint 'q' cotangent needs the saved q "
                                     "(pass q=) and its joint layout")
                if configuration_layout is None:
                    raise ValueError("vjp_backward: quaternion joints need configuration_layout metadata")
                out[name] = _configuration_cotangent(block, q, mjx=mjx, layout=configuration_layout)
            else:
                out[name] = block
    if vjp.u_via_minv and need("u"):
        g_u = _contract(ct, ops["minv"]())
        if want("u"):
            out["u"] = g_u
    if vjp.qdd_via_mass and want("qdd"):
        out["qdd"] = _contract(ct, ops["mass"]())      # M is symmetric
    if vjp.param_grad_op and want("params"):
        out["params"] = _contract(ct, ops["param_grad"]())
    if vjp.f_ext_via == "output" and want("f_ext"):
        out["f_ext"] = -_contract(ct, load)
    elif load_u:
        out["f_ext"] = _contract(g_u, load)
    return out
