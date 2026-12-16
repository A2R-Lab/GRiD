"""PyTorch-backend smoke tests for the `grid-rbd` package (D.3).

Registers iiwa14 (fixed-base) with the torch backend, exercises every method,
and asserts:
  1. forward parity vs the numpy `RobotHandle` (same .so/cache),
  2. analytic backward (autograd) vs central-difference VJP for the 4
     differentiable ops (inverse_dynamics / forward_dynamics / aba / integrator),
  3. CUDA-Graphs capture/replay equivalence vs eager.

Skips when torch / CUDA / nvcc are unavailable.

Run with:
    pytest test/python_wrappers/test_iiwa14_torch_smoke.py -v
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest


_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))
from grid_assets import robot_urdf

_grid_rbd = pytest.importorskip("grid_rbd", reason="grid-rbd not installed")
torch = pytest.importorskip("torch", reason="torch not installed")
if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)
if shutil.which("nvcc") is None:
    pytest.skip("nvcc not on PATH", allow_module_level=True)

_URDF = robot_urdf("iiwa14")
if not _URDF.exists():
    pytest.skip(f"iiwa14 URDF fixture not present at {_URDF}", allow_module_level=True)


pytestmark = pytest.mark.python_wrappers

_TOL = 5e-3
_GTOL = 2e-2  # loose float32 finite-difference VJP tolerance


@pytest.fixture(scope="module")
def th():
    import grid_rbd.torch as gt
    return gt.register_robot(
        name="iiwa14_torch_smoke", urdf_path=str(_URDF),
        floating_base=False, max_batch_size=64)


@pytest.fixture(scope="module")
def nh():
    # numpy handle on the same robot (same .so/cache) for parity reference.
    return _grid_rbd.get_robot("iiwa14_torch_smoke")


@pytest.fixture(scope="module")
def samples(th):
    rng = np.random.default_rng(0)
    NJ = th.num_joints
    B = 8
    return {
        "qn":  rng.standard_normal((B, NJ)).astype(np.float32),
        "qdn": rng.standard_normal((B, NJ)).astype(np.float32),
        "un":  rng.standard_normal((B, NJ)).astype(np.float32),
        "qddn": rng.standard_normal((B, NJ)).astype(np.float32),
        "B": B,
    }


def _t(x):
    return torch.tensor(x, device="cuda", dtype=torch.float32)


def _rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b) / (np.abs(b) + 1e-3)))


# ─── (1) forward parity vs numpy ────────────────────────────────────────────


def test_forward_parity(th, nh, samples):
    qn, qdn, un = samples["qn"], samples["qdn"], samples["un"]
    q, qd, u = _t(qn), _t(qdn), _t(un)
    checks = {
        "inverse_dynamics": (th.inverse_dynamics(q, qd).cpu().numpy(), nh.inverse_dynamics(qn, qdn)),
        "forward_dynamics": (th.forward_dynamics(q, qd, u).cpu().numpy(), nh.forward_dynamics(qn, qdn, un)),
        "aba": (th.aba(q, qd, u).cpu().numpy(), nh.aba(qn, qdn, un)),
        "minv": (th.minv(q).cpu().numpy(), nh.minv(qn)),
        "crba": (th.crba(q).cpu().numpy(), nh.crba(qn)),
        "end_effector_pose": (th.end_effector_pose(q).cpu().numpy(), nh.end_effector_pose(qn)),
        "ee_pose_gradient": (th.end_effector_pose_gradient(q).cpu().numpy(), nh.end_effector_pose_gradient(qn)),
        "ee_pose_hessian": (th.end_effector_pose_hessian(q).cpu().numpy(), nh.end_effector_pose_hessian(qn)),
        "inverse_dynamics_gradient": (th.inverse_dynamics_gradient(q, qd).cpu().numpy(), nh.inverse_dynamics_gradient(qn, qdn)),
        "forward_dynamics_gradient": (th.forward_dynamics_gradient(q, qd, u).cpu().numpy(), nh.forward_dynamics_gradient(qn, qdn, un)),
        "integrator": (th.integrator(q, qd, u, 0.01).detach().cpu().numpy(), nh.integrator(qn, qdn, un, 0.01)),
        "integrator_grad": (th.integrator_gradient(q, qd, u, 0.01).cpu().numpy(), nh.integrator_gradient(qn, qdn, un, 0.01)),
    }
    for name, (a, b) in checks.items():
        assert _rel(a, b) < _TOL, f"{name}: {_rel(a, b):.3e}"


def test_idsva_so_parity(th, nh, samples):
    q, qd = _t(samples["qn"]), _t(samples["qdn"])
    tso = th.idsva_so(q, qd)
    nso = nh.idsva_so(samples["qn"], samples["qdn"])
    for i in range(4):
        assert _rel(tso[i].cpu().numpy(), nso[i]) < _TOL


def test_inverse_dynamics_honors_qdd(th, nh, samples):
    """torch inverse_dynamics must USE qdd: full RNEA τ at a nonzero qdd matches
    the numpy handle; qdd=None == bias; nonzero qdd shifts τ."""
    qn, qdn, an = samples["qn"], samples["qdn"], samples["un"]
    q, qd, a = _t(qn), _t(qdn), _t(an)
    tau = th.inverse_dynamics(q, qd, a).cpu().numpy()
    assert _rel(tau, nh.inverse_dynamics(qn, qdn, an)) < _TOL, "torch RNEA(qdd) != numpy"
    bias = th.inverse_dynamics(q, qd, None).cpu().numpy()
    assert _rel(bias, nh.inverse_dynamics(qn, qdn)) < _TOL
    assert float(np.max(np.abs(tau - bias))) > 1e-2, "torch inverse_dynamics ignored qdd"


# ─── (1b) inertial-parameter (sysID) ops: forward parity vs the JAX surface ──
# The numpy RobotHandle doesn't expose the regressor / param-gradient family;
# the JAX surface is the task's named algorithmic reference, so we cross-check
# the torch regressor + FD-parameter-gradient forward values against it.


@pytest.fixture(scope="module")
def jh():
    jax = pytest.importorskip("jax", reason="jax not installed")
    import grid_rbd.jax as gj
    return gj.get_robot("iiwa14_torch_smoke")


def test_param_op_forward_parity_vs_jax(th, jh, samples):
    import jax.numpy as jnp
    qn, qdn, un = samples["qn"], samples["qdn"], samples["un"]
    q, qd, u = _t(qn), _t(qdn), _t(un)
    # regressor Y = ∂c/∂π at qdd=0  (B, NJ, 10*NB)
    Yt = th.inverse_dynamics_regressor(q, qd).cpu().numpy()
    Yj = np.asarray(jh.inverse_dynamics_regressor(jnp.asarray(qn), jnp.asarray(qdn)))
    assert _rel(Yt, Yj) < _TOL, f"regressor: {_rel(Yt, Yj):.3e}"
    # FD parameter gradient G = ∂qdd/∂π = -M⁻¹·Y  (B, NJ, 10*NB)
    Gt = th.forward_dynamics_parameter_gradient(q, qd, u).cpu().numpy()
    Gj = np.asarray(jh.forward_dynamics_parameter_gradient(
        jnp.asarray(qn), jnp.asarray(qdn), jnp.asarray(un)))
    assert _rel(Gt, Gj) < _TOL, f"fd_param_grad: {_rel(Gt, Gj):.3e}"


# ─── (2) autograd: analytic backward vs central-difference VJP ──────────────


def _fd_vjp_err(fn_apply, args_np, eps=1e-3):
    leafs = [_t(a).requires_grad_(True) for a in args_np]
    out = fn_apply(*leafs)
    # Deterministic cotangent: torch's GLOBAL rng seeded the old randn_like,
    # so the FD-vs-analytic error varied with process rng state and grazed
    # _GTOL run-to-run (2.11e-2 vs 2e-2, night-7 receipt pass 2026-09-08).
    # A dedicated generator pins the draw without touching global state.
    gen = torch.Generator(device=out.device).manual_seed(20260908)
    gout = torch.empty_like(out).normal_(generator=gen)
    (out * gout).sum().backward()
    ana = [l.grad.detach().cpu().numpy().copy() for l in leafs]
    gout_np = gout.cpu().numpy()
    errs = []
    for ai, a in enumerate(args_np):
        ga = np.zeros_like(a)
        for idx in range(a.size):
            ap = [x.copy() for x in args_np]; am = [x.copy() for x in args_np]
            ap[ai].reshape(-1)[idx] += eps; am[ai].reshape(-1)[idx] -= eps
            with torch.no_grad():
                fp = fn_apply(*[_t(x) for x in ap]).cpu().numpy()
                fm = fn_apply(*[_t(x) for x in am]).cpu().numpy()
            ga.reshape(-1)[idx] = np.sum(gout_np * (fp - fm) / (2 * eps))
        # globally-normalized error: max|ana-fd| / (max|fd| + atol). A per-element
        # relative metric blows up on near-zero gradient entries (float32 FD noise).
        errs.append(float(np.max(np.abs(ana[ai] - ga)) / (np.max(np.abs(ga)) + 1e-3)))
    return max(errs)


def test_autograd_inverse_dynamics(th, samples):
    b = 2
    err = _fd_vjp_err(lambda a, c: th.inverse_dynamics(a, c),
                      [samples["qn"][:b], samples["qdn"][:b]])
    assert err < _GTOL, f"inverse_dynamics VJP err {err:.3e}"


def test_autograd_forward_dynamics(th, samples):
    b = 2
    err = _fd_vjp_err(lambda a, c, d: th.forward_dynamics(a, c, d),
                      [samples["qn"][:b], samples["qdn"][:b], samples["un"][:b]])
    assert err < _GTOL, f"fd VJP err {err:.3e}"


def test_autograd_aba(th, samples):
    b = 2
    err = _fd_vjp_err(lambda a, c, d: th.aba(a, c, d),
                      [samples["qn"][:b], samples["qdn"][:b], samples["un"][:b]])
    assert err < _GTOL, f"aba VJP err {err:.3e}"


def test_autograd_integrator(th, samples):
    b = 2
    err = _fd_vjp_err(lambda a, c, d: th.integrator(a, c, d, 0.01),
                      [samples["qn"][:b], samples["qdn"][:b], samples["un"][:b]])
    assert err < _GTOL, f"integrator VJP err {err:.3e}"


def test_autograd_inverse_dynamics_in_the_acceleration(th, nh, samples):
    """``d tau / d qdd = M(q)``: ``backward`` and ``autograd.grad`` give the
    acceleration ``M(q) ct``, against the numpy handle's ``crba``, with and without
    a link-frame load, alone and together with the other inputs. An omitted
    acceleration is a constant zero."""
    b = 4
    qn, qdn, qddn = samples["qn"][:b], samples["qdn"][:b], samples["qddn"][:b]
    rng = np.random.default_rng(23)
    weight = rng.standard_normal(qn.shape).astype(np.float32)
    f_ext = (0.2 * rng.standard_normal((b, 6 * th.num_bodies))).astype(np.float32)
    want = np.einsum("bk,bkm->bm", weight, nh.crba(qn))
    assert np.max(np.abs(want)) > 1e-1
    for load in ({}, dict(f_ext=_t(f_ext))):
        qdd = _t(qddn).requires_grad_(True)
        (th.inverse_dynamics(_t(qn), _t(qdn), qdd, **load) * _t(weight)).sum().backward()
        assert np.max(np.abs(qdd.grad.cpu().numpy() - want)) < _TOL
        leaves = [_t(x).requires_grad_(True) for x in (qn, qdn, qddn)]
        out = th.inverse_dynamics(*leaves, **load)
        got = torch.autograd.grad(out, leaves, grad_outputs=_t(weight))
        assert np.max(np.abs(got[2].cpu().numpy() - want)) < _TOL
        assert all(torch.isfinite(g).all() and float(g.abs().max()) > 0 for g in got)
    err = _fd_vjp_err(lambda a, c, d: th.inverse_dynamics(a, c, d), [qn[:2], qdn[:2], qddn[:2]])
    assert err < _GTOL, f"inverse_dynamics VJP with an acceleration err {err:.3e}"
    # an omitted acceleration is a constant zero: the bias, with the bias gradient
    grads = []
    for acceleration in ((), (torch.zeros_like(_t(qdn)),)):
        qd = _t(qdn).requires_grad_(True)
        (th.inverse_dynamics(_t(qn), qd, *acceleration) * _t(weight)).sum().backward()
        grads.append(qd.grad.cpu().numpy())
    assert np.max(np.abs(grads[0] - grads[1])) < 1e-6


def test_autograd_link_frame_load(th, nh, samples):
    """A link-frame ``f_ext`` enters through its generalized force ``J^T f_ext``:
    its cotangent is ``-J ct`` for inverse dynamics and ``J Minv ct`` for forward
    dynamics, on the parameter-sensitivity variants too. Against the numpy handle's
    ``f_ext_gradient`` blocks; a one-evaluation step against central differences,
    and a multistage step refuses by name."""
    b = 4
    qn, qdn, un = samples["qn"][:b], samples["qdn"][:b], samples["un"][:b]
    nb = th.num_bodies
    rng = np.random.default_rng(29)
    weight = rng.standard_normal(qn.shape).astype(np.float32)
    f_ext = (0.2 * rng.standard_normal((b, 6 * nb))).astype(np.float32)
    params = _t(rng.standard_normal((b, 10 * nb)).astype(np.float32))
    blocks = nh.f_ext_gradient(qn)
    pull = lambda block: np.einsum("bk,bkm->bm", weight, block)
    q, qd, u = _t(qn), _t(qdn), _t(un)
    calls = {
        "inverse_dynamics": (lambda f: th.inverse_dynamics(q, qd, f_ext=f), "dtau_dfext"),
        "forward_dynamics": (lambda f: th.forward_dynamics(q, qd, u, f_ext=f), "dqdd_dfext"),
        "aba": (lambda f: th.aba(q, qd, u, f_ext=f), "dqdd_dfext"),
        "inverse_dynamics_wrt_params": (lambda f: th.inverse_dynamics_wrt_params(q, qd, params, f_ext=f), "dtau_dfext"),
        "forward_dynamics_wrt_params": (lambda f: th.forward_dynamics_wrt_params(q, qd, u, params, f_ext=f), "dqdd_dfext"),
    }
    for name, (call, block) in calls.items():
        want = pull(blocks[block])
        assert np.max(np.abs(want)) > 1e-2, name
        leaf = _t(f_ext).requires_grad_(True)
        (call(leaf) * _t(weight)).sum().backward()
        scale = max(1.0, float(np.max(np.abs(want))))
        assert np.max(np.abs(leaf.grad.cpu().numpy() - want)) < _TOL * scale, f"{name}: f_ext cotangent"
    for scheme in ("euler", "semi_implicit_euler", "constant_acceleration"):
        err = _fd_vjp_err(lambda a, c, d, f: th.integrator(a, c, d, 0.01, integrator_type=scheme, f_ext=f),
                          [qn[:2], qdn[:2], un[:2], f_ext[:2]])
        assert err < _GTOL, f"integrator {scheme} VJP with a load err {err:.3e}"
    leaf = _t(f_ext).requires_grad_(True)
    out = th.integrator(q, qd, u, 0.01, integrator_type="rk4", f_ext=leaf)
    with pytest.raises(NotImplementedError, match="multistage"):
        out.sum().backward()


# ─── (2b) inertial-parameter (sysID) VJP: torch autograd vs JAX custom_vjp ──
# Analytic-vs-analytic: torch's π-gradient (and q/qd[/u] gradients) from the
# wrt_params ops must match the JAX custom_vjp surface for the SAME scalar loss
# (cotangent), and equal the closed-form contraction grad·Y / grad·G.


def test_autograd_inverse_dynamics_wrt_params(th, jh, samples):
    import jax
    import jax.numpy as jnp
    b = 2
    qn, qdn = samples["qn"][:b], samples["qdn"][:b]
    NB = th.num_bodies
    rng = np.random.default_rng(7)
    pi_n = rng.standard_normal((b, 10 * NB)).astype(np.float32)
    cot = rng.standard_normal((b, th.num_joints)).astype(np.float32)  # shared cotangent

    # torch: scalar loss = <cot, c(q,qd;π)>; backprop to (q, qd, π).
    q = _t(qn).requires_grad_(True)
    qd = _t(qdn).requires_grad_(True)
    pi = _t(pi_n).requires_grad_(True)
    c = th.inverse_dynamics_wrt_params(q, qd, pi)
    (c * _t(cot)).sum().backward()
    gq_t, gqd_t, gpi_t = (x.grad.cpu().numpy() for x in (q, qd, pi))

    # closed form: gpi = cot · Y, with Y the torch regressor at qdd=0.
    Y = th.inverse_dynamics_regressor(_t(qn), _t(qdn)).cpu().numpy()
    gpi_cf = np.einsum("bo,bop->bp", cot, Y)
    assert _rel(gpi_t, gpi_cf) < _TOL, f"id π-grad vs closed-form: {_rel(gpi_t, gpi_cf):.3e}"

    # JAX custom_vjp reference for (q, qd, π).
    def loss(qj, qdj, pij):
        out = jh.inverse_dynamics_wrt_params(qj, qdj, pij)
        return jnp.sum(out * jnp.asarray(cot))
    gq_j, gqd_j, gpi_j = jax.grad(loss, argnums=(0, 1, 2))(
        jnp.asarray(qn), jnp.asarray(qdn), jnp.asarray(pi_n))
    assert _rel(gq_t, np.asarray(gq_j)) < _TOL, f"id grad_q vs jax: {_rel(gq_t, np.asarray(gq_j)):.3e}"
    assert _rel(gqd_t, np.asarray(gqd_j)) < _TOL, f"id grad_qd vs jax: {_rel(gqd_t, np.asarray(gqd_j)):.3e}"
    assert _rel(gpi_t, np.asarray(gpi_j)) < _TOL, f"id grad_π vs jax: {_rel(gpi_t, np.asarray(gpi_j)):.3e}"


def test_autograd_forward_dynamics_wrt_params(th, jh, samples):
    import jax
    import jax.numpy as jnp
    b = 2
    qn, qdn, un = samples["qn"][:b], samples["qdn"][:b], samples["un"][:b]
    NB = th.num_bodies
    rng = np.random.default_rng(11)
    pi_n = rng.standard_normal((b, 10 * NB)).astype(np.float32)
    cot = rng.standard_normal((b, th.num_joints)).astype(np.float32)

    q = _t(qn).requires_grad_(True)
    qd = _t(qdn).requires_grad_(True)
    u = _t(un).requires_grad_(True)
    pi = _t(pi_n).requires_grad_(True)
    qdd = th.forward_dynamics_wrt_params(q, qd, u, pi)
    (qdd * _t(cot)).sum().backward()
    gq_t, gqd_t, gu_t, gpi_t = (x.grad.cpu().numpy() for x in (q, qd, u, pi))

    # closed form: gpi = cot · G, G = ∂qdd/∂π = -M⁻¹·Y.
    G = th.forward_dynamics_parameter_gradient(_t(qn), _t(qdn), _t(un)).cpu().numpy()
    gpi_cf = np.einsum("bo,bop->bp", cot, G)
    assert _rel(gpi_t, gpi_cf) < _TOL, f"fd π-grad vs closed-form: {_rel(gpi_t, gpi_cf):.3e}"

    def loss(qj, qdj, uj, pij):
        out = jh.forward_dynamics_wrt_params(qj, qdj, uj, pij)
        return jnp.sum(out * jnp.asarray(cot))
    gq_j, gqd_j, gu_j, gpi_j = jax.grad(loss, argnums=(0, 1, 2, 3))(
        jnp.asarray(qn), jnp.asarray(qdn), jnp.asarray(un), jnp.asarray(pi_n))
    assert _rel(gq_t, np.asarray(gq_j)) < _TOL, f"fd grad_q vs jax: {_rel(gq_t, np.asarray(gq_j)):.3e}"
    assert _rel(gqd_t, np.asarray(gqd_j)) < _TOL, f"fd grad_qd vs jax: {_rel(gqd_t, np.asarray(gqd_j)):.3e}"
    assert _rel(gu_t, np.asarray(gu_j)) < _TOL, f"fd grad_u vs jax: {_rel(gu_t, np.asarray(gu_j)):.3e}"
    assert _rel(gpi_t, np.asarray(gpi_j)) < _TOL, f"fd grad_π vs jax: {_rel(gpi_t, np.asarray(gpi_j)):.3e}"


# ─── (3) CUDA-Graphs capture/replay ─────────────────────────────────────────


def test_cuda_graph_replay(th, samples):
    q, qd, u = _t(samples["qn"]), _t(samples["qdn"]), _t(samples["un"])
    g = th.capture("forward_dynamics", q, qd, u)
    rng = np.random.default_rng(1)
    B, NJ = samples["B"], th.num_joints
    q2 = _t(rng.standard_normal((B, NJ)).astype(np.float32))
    qd2 = _t(rng.standard_normal((B, NJ)).astype(np.float32))
    u2 = _t(rng.standard_normal((B, NJ)).astype(np.float32))
    captured = g(q2, qd2, u2).clone()
    eager = th.forward_dynamics(q2, qd2, u2)
    # same kernel, same config → identical (bit-for-bit within tight tol).
    assert _rel(captured.cpu().numpy(), eager.detach().cpu().numpy()) < 1e-5
    # a second replay with new inputs must give new correct outputs.
    q3 = _t(rng.standard_normal((B, NJ)).astype(np.float32))
    out3 = g(q3, qd2, u2).clone()
    eager3 = th.forward_dynamics(q3, qd2, u2)
    assert _rel(out3.cpu().numpy(), eager3.detach().cpu().numpy()) < 1e-5


def test_capture_over_max_batch_raises(th):
    NJ = th.num_joints
    big = _t(np.zeros((th.max_batch + 1, NJ), np.float32))
    with pytest.raises(Exception):
        th.forward_dynamics(big, big, big)


# ─── P-tier1: centroidal / kinematics family parity (torch vs numpy oracle) ───

_PTIER1_ARRAY = [
    ("generalized_gravity",        ("qn",)),
    ("nonlinear_effects",          ("qn", "qdn")),
    ("coriolis_matrix",            ("qn", "qdn")),
    ("kinetic_energy_regressor",   ("qn", "qdn")),
    ("potential_energy_regressor", ("qn",)),
    ("energy",                     ("qn", "qdn")),
    ("cmm_time_variation",         ("qn", "qdn")),
    ("dccrba",                     ("qn",)),
    ("frame_jacobian",             ("qn",)),
    ("frame_jacobian_dot",         ("qn", "qdn")),
    ("frame_velocity",             ("qn", "qdn")),
    ("frame_acceleration",         ("qn", "qdn", "qddn")),
    ("frame_velocity_gradient",    ("qn", "qdn")),
    ("frame_acceleration_gradient", ("qn", "qdn", "qddn")),
    ("osc_inertia",                ("qn",)),
]


@pytest.mark.parametrize("method,argnames", _PTIER1_ARRAY, ids=[m for m, _ in _PTIER1_ARRAY])
def test_ptier1_array_matches_numpy(th, nh, samples, method, argnames):
    """Each centroidal/kinematics value op on the torch surface must match the
    plain numpy handle (pinocchio-validated oracle) — same .so, same kernel."""
    nargs = [samples[a] for a in argnames]
    targs = [_t(samples[a]) for a in argnames]
    out_torch = getattr(th, method)(*targs).detach().cpu().numpy()
    out_numpy = np.asarray(getattr(nh, method)(*nargs))
    assert out_torch.shape == out_numpy.shape, f"{method}: {out_torch.shape} vs {out_numpy.shape}"
    assert _rel(out_torch, out_numpy) < _TOL, f"{method}: rel {_rel(out_torch, out_numpy):.3e}"


def test_ptier1_com_ccrba_tuple_matches_numpy(th, nh, samples):
    """com / ccrba return (a, b) tuples — both elements must match the oracle."""
    qn, qdn = samples["qn"], samples["qdn"]
    for name, nargs, targs in (("com", (qn,), (_t(qn),)), ("ccrba", (qn, qdn), (_t(qn), _t(qdn)))):
        tt = getattr(th, name)(*targs)
        nn = getattr(nh, name)(*nargs)
        for i, (a, b) in enumerate(zip(tt, nn)):
            a = a.detach().cpu().numpy(); b = np.asarray(b)
            assert a.shape == b.shape, f"{name}[{i}]: {a.shape} vs {b.shape}"
            assert _rel(a, b) < _TOL, f"{name}[{i}]: rel {_rel(a, b):.3e}"


def test_ptier1_runtime_ee_matches_numpy(th, nh, samples):
    """Runtime-target multi-EE pose + gradient on the torch surface must match the
    numpy oracle — default (all leaves) and an explicit name list with offsets."""
    qn = samples["qn"]; q = _t(qn)
    a = th.end_effector_pose_runtime(q).detach().cpu().numpy()
    b = np.asarray(nh.end_effector_pose_runtime(qn))
    assert a.shape == b.shape, f"pose default: {a.shape} vs {b.shape}"
    assert _rel(a, b) < _TOL
    names = nh._meta["joint_names"]
    targets = [names[3], names[6]]
    offs = [[0.01, 0.02, 0.03], [0.0, -0.05, 0.1]]
    a2 = th.end_effector_pose_runtime(q, ee_joint_names=targets, ee_offsets=offs).detach().cpu().numpy()
    b2 = np.asarray(nh.end_effector_pose_runtime(qn, ee_joint_names=targets, ee_offsets=offs))
    assert a2.shape == b2.shape and a2.shape[-2] == 2, f"pose explicit: {a2.shape}"
    assert _rel(a2, b2) < _TOL
    ga = th.end_effector_pose_gradient_runtime(q, ee_joint_names=targets, ee_offsets=offs).detach().cpu().numpy()
    gb = np.asarray(nh.end_effector_pose_gradient_runtime(qn, ee_joint_names=targets, ee_offsets=offs))
    assert ga.shape == gb.shape, f"grad: {ga.shape} vs {gb.shape}"
    assert _rel(ga, gb) < _TOL


# ─── forward-only methods refuse to drop a gradient ─────────────────────────
#
# A method with no backward pass used to return a result without a gradient
# when an input required one. It raises now, under grad mode only, as jax
# does when the same method is differentiated.

_DT = 0.01


def _forward_only_calls(h, s):
    """One call of every forward-only method: name -> positional arguments
    (arrays become tensors, everything else is passed as is)."""
    q, qd, u, qdd = s["qn"], s["qdn"], s["un"], s["qddn"]
    nq, nv, nb, B = h.num_joints, h.num_vel, int(h.num_bodies), s["B"]
    x = np.concatenate([q, qd], axis=1)
    ones = lambda n: np.ones((B, n), np.float32)
    inside = 0.1 * np.tanh(q)
    xfrc = 0.1 * np.arange(B * 6 * nb, dtype=np.float32).reshape(B, 6 * nb) / (B * 6 * nb)
    state = {m: (q, qd) for m in (
        "nonlinear_effects", "energy", "ccrba", "cmm_time_variation", "coriolis_matrix",
        "kinetic_energy_regressor", "frame_jacobian_dot", "frame_velocity", "frame_velocity_gradient",
        "inverse_dynamics_gradient")}
    configuration = {m: (q,) for m in (
        "minv", "crba", "generalized_gravity", "com", "dccrba", "potential_energy_regressor",
        "frame_jacobian", "osc_inertia", "end_effector_pose_gradient", "end_effector_pose_hessian",
        "end_effector_pose_runtime", "end_effector_pose_gradient_runtime", "world_wrench_jacobian")}
    return {
        **state, **configuration,
        "frame_acceleration": (q, qd, qdd),
        "frame_acceleration_gradient": (q, qd, qdd),
        "inverse_dynamics_regressor": (q, qd, qdd),
        "idsva_so": (q, qd, qdd),
        "forward_dynamics_gradient": (q, qd, u),
        "forward_dynamics_parameter_gradient": (q, qd, u),
        "forward_dynamics_armature_gradient": (q, qd, u),
        "fdsva_so": (q, qd, u),
        "integrator_gradient": (q, qd, u, _DT),
        "plant_step": (x, u, _DT),
        "plant_step_gradient": (x, u, _DT),
        "quadratic_state_cost": (x, 0.5 * x, ones(nq + nv)),
        "quadratic_input_cost": (u, 0.5 * u, ones(nv)),
        "joint_position_barrier": (inside, -ones(nq), ones(nq), 0.1),
        "joint_velocity_barrier": (inside, -ones(nv), ones(nv), 0.1),
        "joint_torque_barrier": (inside, -ones(nv), ones(nv), 0.1),
        "ee_pos_cost": (q, ones(3), ones(3)),
        "com_cost": (q, ones(3), ones(3)),
        "momentum_cost": (q, qd, ones(6), ones(6)),
        "xfrc_to_link_wrench": (q, xfrc),
        "world_wrench_gradient": (q, xfrc),
        "world_wrench_hessian": (q, xfrc),
    }


def _leaves(out):
    if isinstance(out, dict):
        out = tuple(out.values())
    return tuple(out) if isinstance(out, (tuple, list)) else (out,)


def _outcome(call):
    """The arrays a call returns, or the error it raises."""
    try:
        return tuple(np.asarray(leaf.detach().cpu()) for leaf in _leaves(call()))
    except Exception as exc:  # noqa: BLE001 - compared below, never swallowed
        return type(exc), str(exc)


def _forward_only_names():
    import grid_rbd.torch as gt
    return sorted(gt.FORWARD_ONLY_METHODS)


def test_forward_only_table_covers_every_method(th):
    """Every public method of the torch handle is classified: differentiable,
    forward-only (guarded), composed on the host from concrete arrays (raises
    on its own), or not a computation on tensors."""
    import inspect
    import grid_rbd.torch as gt
    differentiable = {"inverse_dynamics", "forward_dynamics", "aba", "rnea", "fd", "integrator",
                      "end_effector_pose", "inverse_dynamics_wrt_params", "forward_dynamics_wrt_params",
                      "armature_regressor"}
    host_composed = {"plant_step_hessian", "link_wrench_to_xfrc", "f_ext_gradient", "xfrc_gradient",
                     "tool_fext", "contact_fext"}
    not_tensor = {"context", "capture", "close", "attach_tool", "detach_tool", "kernel_max_threads",
                  "set_armature", "set_inertia_params", "set_joint_dynamics", "set_threads_per_block",
                  "set_transform_params", "apply_profile_overlay", "apply_batch_overlay",
                  "xfrc_from_mujoco", "xfrc_to_mujoco", "project_body_names"}
    public = {name for name, member in inspect.getmembers(type(th), inspect.isfunction) if not name.startswith("_")}
    forward_only = set(gt.FORWARD_ONLY_METHODS)
    assert public == differentiable | host_composed | not_tensor | forward_only
    assert not forward_only & (differentiable | host_composed | not_tensor)
    assert forward_only == set(_forward_only_calls(th, {k: np.zeros((1, 1), np.float32) for k in
                                                        ("qn", "qdn", "un", "qddn")} | {"B": 1}))


@pytest.mark.parametrize("method", _forward_only_names())
def test_forward_only_method_refuses_a_gradient(th, samples, method):
    args = _forward_only_calls(th, samples)[method]
    tensors = lambda: [_t(a) if isinstance(a, np.ndarray) else a for a in args]
    call = getattr(th, method)
    reference = _outcome(lambda: call(*tensors()))
    for index, value in enumerate(args):
        if not isinstance(value, np.ndarray):
            continue
        leaves = tensors()
        leaves[index].requires_grad_()
        with pytest.raises(NotImplementedError, match=rf"^{method} has no backward pass on the torch handle "
                                                      r"and cannot be differentiated"):
            call(*leaves)
        # under no_grad the same call is what it was on detached inputs
        with torch.no_grad():
            quiet = _outcome(lambda: call(*leaves))
        assert type(quiet) is type(reference) and len(quiet) == len(reference)
        for got, want in zip(quiet, reference):
            if isinstance(want, np.ndarray):
                np.testing.assert_array_equal(got, want)
            else:
                assert got == want
    assert isinstance(reference[0], np.ndarray) or method == "forward_dynamics_armature_gradient", reference


def test_forward_only_refusal_names_the_differentiable_method(th, samples):
    q, qd = _t(samples["qn"]).requires_grad_(), _t(samples["qdn"])
    with pytest.raises(NotImplementedError, match=r"inverse_dynamics\(q, qd\) returns the same bias"):
        th.nonlinear_effects(q, qd)
    with pytest.raises(NotImplementedError, match=r"its input 'f_ext' requires a gradient"):
        th.nonlinear_effects(q.detach(), qd, f_ext=torch.zeros(q.shape[0], 6 * th.num_bodies, device="cuda").requires_grad_())
    with pytest.raises(NotImplementedError, match=r"integrator\(q, qd, u, dt\) returns the same step"):
        th.plant_step(torch.cat([q, qd], dim=1), _t(samples["un"]), _DT)
    # the differentiable methods are untouched
    th.inverse_dynamics(q, qd).sum().backward()
    assert torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0


def test_forward_only_methods_are_the_ones_jax_does_not_differentiate(th, jh, samples):
    """The two handles agree on what has a derivative: jax refuses to
    differentiate every method the torch handle guards (jax's own error for an
    FFI call without a rule) and differentiates every method torch does."""
    import jax
    import jax.numpy as jnp

    def total(out):
        return sum(jnp.sum(leaf) for leaf in _leaves(out))

    for method, args in _forward_only_calls(th, samples).items():
        call = getattr(jh, method)
        arrays = [index for index, value in enumerate(args) if isinstance(value, np.ndarray)]
        for index in arrays:
            def scalar(value, index=index):
                return total(call(*args[:index], value, *args[index + 1:]))
            if method == "forward_dynamics_armature_gradient":
                # not in a build without runtime armature: both handles say so by name
                # (RuntimeError on jax, the op namespace's AttributeError on torch)
                with pytest.raises(RuntimeError, match=method):
                    jax.grad(scalar)(jnp.asarray(args[index]))
                with pytest.raises(AttributeError, match=method), torch.no_grad():
                    getattr(th, method)(*[_t(a) if isinstance(a, np.ndarray) else a for a in args])
                continue
            with pytest.raises(ValueError, match="cannot be differentiated"):
                jax.grad(scalar)(jnp.asarray(args[index]))

    q, qd, u, qdd = (samples[k] for k in ("qn", "qdn", "un", "qddn"))
    params = np.zeros((q.shape[0], 10 * int(jh.num_bodies)), np.float32)   # the value is not read
    differentiable = {
        "inverse_dynamics": (q, qd, qdd), "forward_dynamics": (q, qd, u), "aba": (q, qd, u),
        "integrator": (q, qd, u, _DT), "end_effector_pose": (q,),
        "inverse_dynamics_wrt_params": (q, qd, params), "forward_dynamics_wrt_params": (q, qd, u, params),
        "armature_regressor": (qdd,),
    }
    for method, args in differentiable.items():
        for index, value in enumerate(args):
            if not isinstance(value, np.ndarray):
                continue
            g = jax.grad(lambda v: total(getattr(jh, method)(*args[:index], v, *args[index + 1:])))(jnp.asarray(value))
            assert np.isfinite(np.asarray(g)).all(), (method, index)
            leaves = [_t(a) if isinstance(a, np.ndarray) else a for a in args]
            leaves[index].requires_grad_()
            getattr(th, method)(*leaves).sum().backward()
            assert torch.isfinite(leaves[index].grad).all(), (method, index)
            np.testing.assert_allclose(leaves[index].grad.cpu().numpy(), np.asarray(g), rtol=2e-3, atol=2e-3,
                                       err_msg=f"{method} argument {index}")
