"""W03 malformed-input contract, driven through all three surfaces (2026-09-24).

Every row of the operand-validation table (docs: concepts/operand_validation)
is exercised with a malformed input on numpy, torch and JAX — including the
NATIVE JAX handler with the Python pre-checks bypassed, which is the boundary a
traced program or a direct handler call reaches. Subset artifacts (shared with
test_runtime_contexts.py, same names → cache hits).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
grid_rbd = pytest.importorskip("grid_rbd")
from ._subset_artifacts import register_subset, cache_key as _cache_key, random_state as _state  # noqa: E402

pytestmark = pytest.mark.python_wrappers
MAX_BATCH = 16


@pytest.fixture(scope="module")
def iiwa():
    h = register_subset("ctx_pytest_iiwa14", "iiwa14.urdf", floating=False,
                        algos=["forward_dynamics", "inverse_dynamics", "forward_dynamics_gradient", "minv"], runtime_inertia=True)
    yield h
    h.close()


@pytest.fixture(scope="module")
def go2():
    h = register_subset("ctx_pytest_go2", "go2.urdf", floating=True, algos=["forward_dynamics", "inverse_dynamics"])
    yield h
    h.close()


# ─── numpy ───────────────────────────────────────────────────────────────────

def test_numpy_rejects_zero_batch_and_shape_faults(iiwa):
    q, qd, u = _state(iiwa)
    # every operand-shape class refuses an empty batch as an ARGUMENT error
    # (2026-10-03: the q-only and q+qd validators let batch=0 through to the C
    # ABI, which answered "rc=1 ... runtime arena failed to initialize")
    with pytest.raises(ValueError, match="batch must be >= 1"):
        iiwa.forward_dynamics(q[:0], qd[:0], u[:0])
    with pytest.raises(ValueError, match="batch must be >= 1"):
        iiwa.inverse_dynamics(q[:0], qd[:0])
    with pytest.raises(ValueError, match="batch must be >= 1"):
        iiwa.minv(q[:0])
    with pytest.raises((ValueError, RuntimeError), match="batch"):   # pybind: matching batch dim
        iiwa.forward_dynamics(q, qd[:3], u)
    with pytest.raises((ValueError, RuntimeError), match="must be"):
        iiwa.forward_dynamics(q, np.zeros((4, iiwa.nq + 1), np.float32), u)
    # a per-sample 1D input is a documented convenience (batch of one, 1D result)
    assert iiwa.forward_dynamics(q[0], qd[0], u[0]).shape == (iiwa.nq,)
    big = np.zeros((MAX_BATCH + 1, iiwa.nq), np.float32)
    with pytest.raises(ValueError, match="max_batch"):
        iiwa.forward_dynamics(big, big, big)


def test_numpy_coerces_layout_and_dtype(iiwa):
    q, qd, u = _state(iiwa)
    ref = iiwa.forward_dynamics(q, qd, u)
    # a non-contiguous view and a float64 array are copied/cast, not refused
    qT = np.asfortranarray(q)
    assert not qT.flags["C_CONTIGUOUS"]
    assert np.allclose(iiwa.forward_dynamics(qT, qd.astype(np.float64), u), ref, atol=1e-6)


def test_numpy_broadcasts_one_shared_force_and_refuses_the_padded_width(iiwa, go2):
    q, qd, u = _state(iiwa)
    # one shared load broadcasts, unbatched or with a batch of one, as on jax and torch
    fe1 = np.linspace(-1.0, 1.0, 6 * iiwa.num_bodies, dtype=np.float32)
    full = iiwa.forward_dynamics(q, qd, u, f_ext=np.tile(fe1, (q.shape[0], 1)))
    assert np.array_equal(iiwa.forward_dynamics(q, qd, u, f_ext=fe1), full)
    assert np.array_equal(iiwa.forward_dynamics(q, qd, u, f_ext=fe1[None]), full)
    # a batch that is neither one nor the state batch is refused
    with pytest.raises(ValueError, match="cannot broadcast"):
        iiwa.forward_dynamics(q, qd, u, f_ext=np.tile(fe1, (q.shape[0] + 1, 1)))
    with pytest.raises(ValueError, match="last dim"):
        iiwa.forward_dynamics(q, qd, u, f_ext=fe1[:-1])
    q, qd, u = _state(go2)
    # velocity-like inputs are nv-wide; the old nq-wide padded layout is refused
    with pytest.raises(ValueError, match="tangent width"):
        go2.forward_dynamics(q, np.pad(qd, ((0, 0), (0, go2.nq - go2.nv))), u)
    assert go2.forward_dynamics(q, qd, u).shape == (q.shape[0], go2.nv)


# ─── torch ───────────────────────────────────────────────────────────────────

def _check_world_controls(handle, q, qd, u, load):
    for bad in (u[:1], u[:, :1]):
        with pytest.raises(ValueError, match="u must have shape"):
            handle.mujoco.forward_dynamics(q, qd, bad, f_ext=load)
        with pytest.raises(ValueError, match="u must have shape"):
            handle.mujoco.integrator(q, qd, bad, 0.01, f_ext=load)


def test_torch_native_checks(iiwa):
    torch = pytest.importorskip("torch")
    import grid_rbd.torch as gt
    tv = gt.TorchRobotHandle(iiwa, _cache_key(iiwa), iiwa._so_path)
    q, qd, u = (torch.as_tensor(x, device="cuda") for x in _state(iiwa))
    _check_world_controls(tv, q, qd, u, q.new_zeros((1, 6 * iiwa.num_bodies)))
    with pytest.raises(RuntimeError, match="batch must be >= 1"):
        tv.forward_dynamics(q[:0], qd[:0], u[:0])
    with pytest.raises(RuntimeError, match="must equal the leading operand's batch"):
        tv.forward_dynamics(q, qd[:3], u)
    with pytest.raises(RuntimeError, match="must be a CUDA tensor"):
        tv.forward_dynamics(q.cpu(), qd, u)
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tv.forward_dynamics(q.t().contiguous().t(), qd, u)
    with pytest.raises(RuntimeError, match="must be float32"):
        tv.forward_dynamics(q.double(), qd, u)
    with pytest.raises(RuntimeError, match="last dim"):
        tv.forward_dynamics(torch.zeros(4, iiwa.nq + 1, device="cuda"), qd, u)
    big = torch.zeros(MAX_BATCH + 1, iiwa.nq, device="cuda")
    with pytest.raises(RuntimeError, match="max_batch"):
        tv.forward_dynamics(big, big, big)
    with pytest.raises(ValueError, match="state batch"):
        tv.forward_dynamics(q, qd, u, f_ext=torch.zeros(3, 6 * iiwa.num_bodies, device="cuda"))


# ─── JAX: Python pre-checks, then the NATIVE handler with them bypassed ───────

def test_jax_python_checks(iiwa, go2):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp, grid_rbd.jax as gj
    jv = gj.JaxRobotHandle(iiwa, _cache_key(iiwa), iiwa._so_path)
    q, qd, u = (jnp.asarray(x) for x in _state(iiwa))
    _check_world_controls(jv, q, qd, u, jnp.zeros((1, 6 * iiwa.num_bodies)))
    with pytest.raises(ValueError, match="batch"):
        jv.forward_dynamics(q, qd[:3], u)
    with pytest.raises(ValueError, match="must be"):
        jv.forward_dynamics(q, jnp.zeros((4, iiwa.nq + 1)), u)
    with pytest.raises(ValueError, match="max_batch"):
        big = jnp.zeros((MAX_BATCH + 1, iiwa.nq)); jv.forward_dynamics(big, big, big)
    gv = gj.JaxRobotHandle(go2, _cache_key(go2), go2._so_path)
    q, qd, u = (jnp.asarray(x) for x in _state(go2))
    with pytest.raises(ValueError, match="tangent width"):
        gv.forward_dynamics(q, jnp.pad(qd, ((0, 0), (0, go2.nq - go2.nv))), u)
    assert gv.forward_dynamics(q, qd, u).shape == (q.shape[0], go2.nv)
    # an empty batch: XLA elides a zero-sized custom call, so the native check
    # is never reached and the result is simply empty (documented behaviour)
    z = jnp.zeros((0, iiwa.nq))
    assert jax.block_until_ready(jv.forward_dynamics(z, z, z)).shape == (0, iiwa.nq)


def test_jax_native_handler_checks_every_operand(iiwa):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp, grid_rbd.jax as gj
    key = _cache_key(iiwa)
    target = gj._register_method_target(iiwa._so_path, key, "forward_dynamics", "grid_rbd_jax_forward_dynamics")
    nj, nb = iiwa.nq, iiwa.num_bodies
    q, qd, u = (jnp.asarray(x) for x in _state(iiwa))
    fe = jnp.zeros((4, 6 * nb), jnp.float32)
    attrs = dict(gravity=np.float32(-9.81), ctx_id=np.int64(iiwa.ctx_id))

    def call(*ops, B=4):
        out = jax.ShapeDtypeStruct((B, nj), jnp.float32)
        return jax.block_until_ready(jax.ffi.ffi_call(target, out, vmap_method="broadcast_all")(*ops, **attrs))

    call(q, qd, u, fe)                                                    # well-formed
    with pytest.raises(Exception, match="qd batch must equal the leading operand's batch"):
        call(q, qd[:3], u, fe)
    with pytest.raises(Exception, match="u: must be 2D"):
        call(q, qd, u[0], fe)
    with pytest.raises(Exception, match="f_ext batch must equal the q batch"):
        call(q, qd, u, fe[:1])
    assert call(q[:0], qd[:0], u[:0], fe[:0], B=0).shape == (0, nj)   # XLA elides the zero-sized call
    with pytest.raises(Exception, match="batch > max_batch"):
        z = jnp.zeros((MAX_BATCH + 1, nj), jnp.float32)
        call(z, z, z, jnp.zeros((MAX_BATCH + 1, 6 * nb), jnp.float32), B=MAX_BATCH + 1)


# ─── plant, tool and runtime-offset classes (codex R8: representative native negatives) ──

@pytest.fixture(scope="module")
def plant():
    """The plant smoke's artifact (same registration → cache hit)."""
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not on PATH")
    h = grid_rbd.register_robot(name="iiwa14_plant_smoke", urdf_path=str(_REPO / "grid_assets/robots/iiwa14.urdf"),
                                floating_base=False, max_batch_size=8)
    yield h
    h.close()


def test_plant_operands_must_carry_the_leading_batch(plant):
    nx = plant.nq + plant.nv
    x = np.zeros((4, nx), np.float32); x_des = np.zeros((3, nx), np.float32); Q = np.ones((4, nx), np.float32)
    with pytest.raises((ValueError, RuntimeError), match="batch"):
        plant.quadratic_state_cost(x, x_des, Q)
    lo = -np.ones((4, plant.nq), np.float32); hi = np.ones((2, plant.nq), np.float32)
    with pytest.raises((ValueError, RuntimeError), match="batch"):
        plant.joint_position_barrier(np.zeros((4, plant.nq), np.float32), lo, hi, 1.0)
    torch = pytest.importorskip("torch")
    import grid_rbd.torch as gt
    tv = gt.TorchRobotHandle(plant, _cache_key(plant), plant._so_path)
    t = lambda a: torch.as_tensor(a, device="cuda")
    with pytest.raises(RuntimeError, match="must equal the leading operand's batch"):
        tv.quadratic_state_cost(t(x), t(x_des), t(Q))
    with pytest.raises(RuntimeError, match="must equal the leading operand's batch"):
        tv.joint_position_barrier(t(np.zeros((4, plant.nq), np.float32)), t(lo), t(hi), 1.0)
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp, grid_rbd.jax as gj
    jv = gj.JaxRobotHandle(plant, _cache_key(plant), plant._so_path)
    with pytest.raises(ValueError, match="batch"):
        jv.quadratic_state_cost(jnp.asarray(x), jnp.asarray(x_des), jnp.asarray(Q))


def test_tool_wrench_and_runtime_target_are_validated(iiwa, plant):
    q, qd, u = _state(iiwa)
    with pytest.raises((ValueError, RuntimeError)):
        iiwa.tool_fext(q, np.zeros(5, np.float32))                       # wrench must be 6 numbers
    # the native runtime-EE target range check (Python resolves joint NAMES, so the
    # pybind runner is the boundary a bad id can reach) — on the full artifact
    qf = np.zeros((4, plant.nq), np.float32)
    with pytest.raises(RuntimeError, match="target_jid must be a joint id from 0 to"):
        plant._runner.end_effector_pose_runtime(qf, 99, np.zeros(16, np.float32))
