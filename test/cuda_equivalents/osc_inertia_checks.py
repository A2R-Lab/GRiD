"""Operational-space inertia checks shared by host and device tests."""
from __future__ import annotations

import numpy as np
from test.cuda_equivalents.cuda_harness import CUDA_DEFAULT_TOLERANCE


# Lambda = inv(A) with A = J Minv J^T, compared in two tiers (guide 7.z48).
# A float32 inverse carries an entrywise relative error of about u*cond(A),
# u = 2^-24, so the 5e-3 entrywise class is meaningful below cond(A) ~1e5 and
# ill-posed above it. The raw residual |Lambda A - I| is bounded by the same
# u*cond and is no fix (a CPU float32 inverse measures 8e-2 at cond 1.2e7).
# The check that holds at every conditioning is the normwise backward error
# of each column x_j of Lambda_cuda as the solution of A_ref x = e_j
# (Rigal and Gaches 1967):
#     eta_j = ||A_ref x_j - e_j||_2 / (||A_ref||_2 ||x_j||_2),
# the smallest relative perturbation of A_ref for which x_j is exact. So
# eta <= float32 class states that Lambda_cuda is the exact inverse of a
# matrix within that class of A_ref, whatever cond(A_ref) is. Measured eta is
# 1e-11..9e-8 on every well-conditioned sample of every robot and <= 3e-6 at
# the exactly singular corner samples (cond ~1e14); the class is the harness
# default 2e-4. Below cond 1e5 the entrywise comparison is kept as well. When
# A_ref is singular at float32 working precision (cond >= 2^24 = 1/u) the
# float32 inverse need not exist: the q=0 corner of iiwa14 (cond inf) and of
# h1_2 (cond 6e18) gives a non-finite Lambda on the device and from a CPU
# float32 inverse alike, so a non-finite Lambda is accepted there and only
# there; a finite Lambda is always held to the backward-error check.
OSC_INERTIA_ENTRYWISE_COND = 1e5
OSC_INERTIA_BACKWARD_TOL = CUDA_DEFAULT_TOLERANCE["rtol"]
OSC_INERTIA_FLOAT32_SINGULAR_COND = 2.0 ** 24


def check_osc_inertia(L_cuda, A_ref, osc_inertia_ref, tag, *, rtol=5e-3, atol=5e-3):
    """Assert Lambda_cuda inverts A_ref to the float32 class; return (cond, eta, mode).

    `osc_inertia_ref` is a callable returning the float64 oracle Lambda; it is
    only evaluated in the entrywise tier (cond(A_ref) < 1e5), so an exactly
    singular A_ref never reaches the oracle's inverse.
    """
    L = np.asarray(L_cuda, dtype=np.float64).reshape(6, 6)
    A = np.asarray(A_ref, dtype=np.float64)
    cond = float(np.linalg.cond(A))
    mode = ("entrywise+backward-error" if cond < OSC_INERTIA_ENTRYWISE_COND
            else "backward-error")
    if not np.isfinite(L).all():
        assert cond >= OSC_INERTIA_FLOAT32_SINGULAR_COND, (
            f"Lambda {tag}: non-finite entries although A_ref is nonsingular at "
            f"float32 precision (cond(A_ref)={cond:.3e} < 2^24, check={mode})")
        return cond, float("nan"), "singular-at-float32 (non-finite inverse)"
    norm_a = float(np.linalg.norm(A, 2))
    resid = A @ L - np.eye(6)
    tiny = np.finfo(np.float64).tiny
    eta = max(
        float(np.linalg.norm(resid[:, j])) / (norm_a * max(float(np.linalg.norm(L[:, j])), tiny))
        for j in range(6)
    )
    assert eta <= OSC_INERTIA_BACKWARD_TOL, (
        f"Lambda {tag}: normwise backward error {eta:.3e} > {OSC_INERTIA_BACKWARD_TOL:.0e} "
        f"(cond(A_ref)={cond:.3e}, check={mode})")
    if cond < OSC_INERTIA_ENTRYWISE_COND:
        L_ref = np.asarray(osc_inertia_ref(), dtype=np.float64)
        scale = float(np.max(np.abs(L_ref)))
        np.testing.assert_allclose(
            L, L_ref, rtol=rtol, atol=max(atol, rtol * scale),
            err_msg=f"Lambda {tag} (cond(A_ref)={cond:.3e}, check={mode})")
    return cond, eta, mode


def osc_inertia_summary(prefix, records):
    """One line per cell: cond range, how many samples took which check, max eta."""
    if not records:
        return f"[osc_inertia] {prefix}: no Lambda checks"
    conds = [r[0] for r in records]
    both = sum(1 for r in records if r[2].startswith("entrywise"))
    singular = sum(1 for r in records if r[2].startswith("singular"))
    etas = [r[1] for r in records if np.isfinite(r[1])]
    max_eta = f"{max(etas):.1e}" if etas else "n/a"
    return (f"[osc_inertia] {prefix}: {len(records)} Lambda checks, cond(A_ref) "
            f"{min(conds):.1e}..{max(conds):.1e}, entrywise+backward-error {both}, "
            f"backward-error only {len(records) - both - singular}, "
            f"singular-at-float32 non-finite {singular}, max eta {max_eta}")
