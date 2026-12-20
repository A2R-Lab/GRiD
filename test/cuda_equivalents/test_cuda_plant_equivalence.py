"""CUDA equivalence test for the generated `grid_plant` primitives (T6).

Validates the sibling `grid_plant::` namespace emitted after `grid::` closes:
  - quadratic_state_cost / quadratic_input_cost (value + gradient + GN-diag hessian)
  - ee_pos_cost (value + gradient over x=[q;qd] + GN hessian J_p^T W J_p)
  - joint_{position,velocity,torque}_barrier (log-barrier value/grad/hess)
  - plant_step / plant_step_gradient (thin wrappers over grid::integrator[_gradient])

Strategy (correctness only; mirrors the integrator smoke-test pattern):
  * codegen iiwa14-fixed with the full profile, compile cuda_plant_smoke_runner.cu;
  * the runner builds a DETERMINISTIC cost/bound setup (mirrored here exactly);
  * checks:
      - GN diagonal hessians vs a NumPy diag(Q)/diag(R) recompute;
      - ee_pos_cost value/grad/hess vs a NumPy J_p^T W (...) recompute using the
        DOUBLE-PRECISION Python reference Jacobian (the FD oracle is run in double
        to avoid float32 cancellation), plus a central-difference FD check of the
        ee cost gradient against the Python double EE pose;
      - barrier value/grad/hess vs a NumPy log-barrier recompute, AND that the
        deliberately-unbounded DOF 0 contributes EXACTLY zero (isfinite-skip);
      - plant_step_gradient == grid::integrator_gradient (pass-through), and
        plant_step == grid::integrator.

Default robot is iiwa14-fixed (cheap, gate here first). Override the robot set
with GRID_CUDA_PLANT_ROBOTS.
"""

from __future__ import annotations

from grid_codegen.nvcc_flags import kernel_flags
import contextlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from test.cuda_equivalents.model_codegen import generator_for, parse_from_source, project_from_source
from test.cuda_equivalents.cuda_harness import (
    _build_cuda_samples,
    _detect_cuda_arch,
    _parse_runner_output,
    _run_runner,
)
from test.cuda_equivalents.hessian_checks import assert_bitwise_symmetric, assert_scalar_step_hessian_rows
from test.cuda_equivalents.executable_cache import cached_nvcc_executable
from RBDReference.tests import MANIFEST_PATH
from RBDReference.tests.model_sources import iter_robot_cases, resolve_robot_spec


RUNNER_SOURCE = Path(__file__).with_name("cuda_plant_smoke_runner.cu")
_DT = float(os.environ.get("GRID_CUDA_PLANT_DT", "0.01"))
_MU = 0.1  # barrier weight (must match the runner)
_PLANT_EE = 0  # which end-effector the runner exercises (PLANT_EE)


# ---- deterministic problem setup (MUST match cuda_plant_smoke_runner.cu) ----
def _x_des(nx):  return np.array([0.1 * i for i in range(nx)], dtype=np.float64)
def _Qw(nx):     return np.array([1.0 + 0.5 * i for i in range(nx)], dtype=np.float64)
def _u_des(nu):  return np.array([-0.05 * i for i in range(nu)], dtype=np.float64)
def _Rw(nu):     return np.array([2.0 + 0.1 * i for i in range(nu)], dtype=np.float64)
def _Ww():       return np.array([10.0 + r for r in range(3)], dtype=np.float64)
# Centroidal CoM-cost setup (3 axes), mirroring com_pdes_val/com_W_val in the runner
# exactly. (The full tangent-state momentum cost is covered by
# test_cuda_momentum_contract.py, which drives the fused dccrba kernel directly.)
def _com_pdes(): return np.array([0.2 + 0.1 * r for r in range(3)], dtype=np.float64)
def _com_W():    return np.array([3.0 + 0.5 * r for r in range(3)], dtype=np.float64)


def _comma_env(name, default):
    raw = os.environ.get(name, default)
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _robot_ids():
    return _comma_env("GRID_CUDA_PLANT_ROBOTS", "iiwa14")


# (robot_id, base_mode) cells for the MAIN plant-primitive equivalence
# (quadratic costs / ee_pos cost / barriers / plant pass-through).
# Default is iiwa14:fixed + go2:floating + fr3:fixed. The runner now `#if`-gates
# its centroidal block (com/momentum costs) behind GRID_PLANT_HAS_COM_COST /
# GRID_PLANT_HAS_MOMENTUM_COST (mirroring the GRID_PLANT_HAS_STEP_HESSIAN gate),
# so a robot/config that lacks those costs (e.g. fr3 mimic, whose ccrba is gated
# off → centroidal macros absent) compiles cleanly and emits a `*_skipped`
# sentinel for the centroidal blocks. The MAIN test below never reads the
# centroidal blocks, so it passes regardless; the SEPARATE centroidal test skips
# the cell when the sentinel is present.
#
# One pre-existing static-smem limit remains (not a plant correctness bug; the
# runner reports it with a sentinel rather than emitting a wrong number):
#   * go2:floating COMPILES and runs the cost/barrier/centroidal checks, but the
#     plant_step/integrator PASS-THROUGH self-gates off (the fixed-size s_temp[4096]
#     caller pool overflows: FD_DU_MAX_SHARED_MEM_COUNT 12040 > 4096), so the runner
#     emits `plant_step_skipped` and the test checks everything but that block.
#
# Launch thread count (2026-10-15). The runner launches every kernel at
# grid::MAX_PERF_LEVEL_THREADS unless GRID_CUDA_PLANT_THREADS is set. At that
# count two of the default cells could not launch in the -O0 runner build: the
# go2:floating tangent_cost_kernel at 288 threads and the fr3:fixed
# plant_step_kernel at 1024 threads both exceeded the 64K per-block register
# budget ("too many resources requested for launch", receipt evidence: refresh
# 2026-10-12), and because the runner aborts at the first failed launch every
# cell of those two robots was voided, including the plant_kernel and centroidal
# checks that had already launched. The runner's thread count is a test choice,
# not a production launch point (the flagship suite sweeps the generated kernels
# at MAX_PERF_LEVEL_THREADS), so _run launches the plant runner at
# _PLANT_RUNNER_THREADS for every cell: 256 threads fit the register budget by
# construction (255 registers per thread at most, times 256 threads, is within
# 64K) and every plant kernel strides its work over blockDim. Set
# GRID_CUDA_PLANT_THREADS to launch at another count.
# Bigger robots (g1/h1_2, nv~29) additionally overflow the 48 KB static cap in
# plant_kernel/plant_step_kernel (guide §7); the honest big-robot plant path is the
# BINDINGS (dynamic-smem + cudaFuncSetAttribute TU). Override with GRID_CUDA_PLANT_CELLS.
def _plant_cells():
    raw = os.environ.get("GRID_CUDA_PLANT_CELLS", None)
    if raw is None:
        return [("iiwa14", "fixed"), ("go2", "floating"), ("fr3", "fixed")]
    cells = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        robot_id, _, base = tok.partition(":")
        cells.append((robot_id, base or "fixed"))
    return cells


# (robot_id, base_mode) cells for the centroidal (com/momentum) plant-cost check.
# com_cost/momentum_cost emit whenever grid::com_device + grid::ccrba_device are
# present (de-gate #3: the cost emit rides the already-mimic-correct NV-sized
# com/ccrba output, so MIMIC robots are now covered too). Defaults exercise:
# iiwa14:fixed (cheap fixed-base), go2:floating (floating-base), fr3:fixed (mimic).
def _centroidal_cells():
    raw = os.environ.get("GRID_CUDA_PLANT_CENTROIDAL_CELLS", "iiwa14:fixed,go2:floating,fr3:fixed")
    cells = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        robot_id, _, base = tok.partition(":")
        cells.append((robot_id, base or "fixed"))
    return cells


def _robot_spec(robot_id, base_mode):
    for case in iter_robot_cases(MANIFEST_PATH, base_mode=base_mode):
        if case["spec"].robot_id == robot_id:
            return case["spec"]
    pytest.skip(f"{robot_id}-{base_mode} not in manifest")


def _cost_frames(project_model):
    """The two baked cost frames of this suite: the first leaf joint (the plant
    end-effector, frame 0) and joint 1 (an inner joint, frame 1)."""
    robot = project_model.robot
    return [robot.get_joint_by_id(robot.get_leaf_nodes()[_PLANT_EE]).get_name(), robot.get_joint_by_id(1).get_name()]


def _generate_header(project_model, build_dir):
    header = build_dir / "grid.cuh"
    codegen = generator_for(project_model.robot, FILE_NAMESPACE="grid")
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        # Full profile is JUSTIFIED here (unlike the other aux suites, which use
        # split codegen): plant_step_hessian consumes fdsva_so + integrator, the
        # cost families consume the full ee/centroidal surfaces — restricting
        # would drop the very compositions this suite validates. cost_frames adds
        # the frame Jacobian family and bakes the two frames the menu cells address.
        codegen.gen_all_code(codegen_profile="all", output_path=str(header), cost_frames=_cost_frames(project_model))
    return header


def _compile_runner(build_dir, base_mode):
    arch = _detect_cuda_arch()
    glass_inc = Path(__file__).resolve().parents[2] / "external" / "GLASS" / "include"
    return cached_nvcc_executable(
        [RUNNER_SOURCE, build_dir / "grid.cuh"],
        [*kernel_flags(), f"-DGRID_TEST_FLOATING_BASE={int(base_mode == 'floating')}", "-gencode", f"arch=compute_{arch},code=sm_{arch}"],
        exe_name="cuda_plant_smoke_runner.exe", fallback_dir=build_dir,
        include_dirs=[glass_inc], what="CUDA plant smoke runner",
    )


def _stdin(q, qd, u, dt):
    rows = [" ".join(f"{v:.9g}" for v in np.asarray(vec, dtype=np.float32))
            for vec in (q, qd, u)]
    return "\n".join(rows) + f"\n{dt}\n"


# Register-safe launch count for cuda_plant_smoke_runner.cu (see the note above
# _plant_cells). GRID_CUDA_PLANT_THREADS, when set, takes precedence.
_PLANT_RUNNER_THREADS = "256"


@contextlib.contextmanager
def _plant_runner_threads():
    key = "GRID_CUDA_PLANT_THREADS"
    previous = os.environ.get(key)
    if previous is None:
        os.environ[key] = _PLANT_RUNNER_THREADS
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _run(executable, cmd, q, qd, u, dt):
    with _plant_runner_threads():
        out = _run_runner(executable, _stdin(q, qd, u, dt), cmd)
    return _parse_runner_output(out)


def _ee_jacobian_and_pos(project_model, q):
    """Position rows (0..2) of the Python double EE pose + its Jacobian for EE 0."""
    leaf = project_model.robot.get_leaf_nodes()[_PLANT_EE]
    target = project_model.robot.get_joint_by_id(leaf).get_name()
    pose = np.asarray(project_model.end_effector_pose(q, target), dtype=np.float64).reshape(-1)
    J = np.asarray(project_model.end_effector_pose_gradient(q, target), dtype=np.float64)
    # J is 6 x nv (pose-deriv); position rows are 0..2.
    return pose[:3], J[:3, :]


def _check_tracking_chart(out, project_model, q, v, u, target=None):
    """Differentiate model values after retraction, independent of emitted Jacobians."""
    from grid_codegen.model_descriptor import descriptor_from_robot

    ref = project_model.reference
    nq, nv = q.size, v.size
    nx = 2 * nv
    if target is None:
        target = _x_des(nq + nv)
        for block in descriptor_from_robot(project_model.robot)["configuration_layout"]:
            if block["nq"] != block["nv"]:
                start = block["q_start"] + block["nq"] - 4
                target[start:start+4] = [0, 0, 0, 1]
    frame = project_model.robot.get_joint_by_id(project_model.robot.get_leaf_nodes()[_PLANT_EE]).get_name()
    weights = np.concatenate([_Qw(nx), _Ww()])
    def residual(d):
        pos = ref.integrate(q, d[:nv])
        ee = np.asarray(ref.end_effector_pose(pos, frame)).reshape(-1)[:3]
        return np.r_[ref.difference(target[:nq], pos), v+d[nv:]-target[nq:], ee]

    # The preset bounds stored q, so even a diagonal raw barrier has dense
    # tangent curvature. Freeze the bounds at the unperturbed state's values.
    def barrier(dq):
        shift = ref.integrate(q, dq) - q
        return -0.1 * (np.log1p(shift[1:]).sum() + np.log(1.4-shift).sum())

    zero = np.zeros(nx)
    eye = np.eye(nx)
    step = 2e-5
    res = residual(zero)
    jac = np.column_stack([(residual(step*b)-residual(-step*b))/(2*step) for b in eye])
    value = 0.5 * np.dot(res*weights, res) + barrier(zero[:nv])
    grad = jac.T @ (weights*res)
    hess = jac.T @ (weights[:, None]*jac)
    hess[nv:, nv:] += 0.2*np.eye(nv)
    step = 2e-4
    for i, di in enumerate(np.eye(nv)*step):
        grad[i] += (barrier(di)-barrier(-di))/(2*step)
        for j, dj in enumerate(np.eye(nv)*step):
            hess[i,j] += (barrier(di+dj)-barrier(di-dj)-barrier(-di+dj)+barrier(-di-dj))/(4*step**2)
    assert_bitwise_symmetric(out["tracking_preset_Qk"].reshape(nx, nx), "tracking chart")
    du = u - _u_des(nv)
    value += 0.5*np.dot(du*_Rw(nv), du)
    for key, expected in (("value", [value]), ("qk", grad), ("Qk", hess.flatten(order="F")),
                          ("rk", _Rw(nv)*du), ("Rk", np.diag(_Rw(nv)+0.2).flatten())):
        np.testing.assert_allclose(out["tracking_preset_"+key].ravel(), expected,
                                   atol=2e-4, rtol=2e-4, err_msg=key)


def _check_cost_accumulation(build_dir, nq, nv):
    """Check independent stored-coordinate and tangent blocks after two additions."""
    arch = _detect_cuda_arch()
    exe, _ = cached_nvcc_executable(
        [Path(__file__).with_name("cuda_cost_accumulation_runner.cu"), build_dir / "grid.cuh"],
        [*kernel_flags(), f"-arch=sm_{arch}"], exe_name="cuda_cost_accumulation_runner.exe",
        fallback_dir=build_dir, what="CUDA cost accumulation",
    )
    data = subprocess.check_output([str(exe)], timeout=300)
    # xyzw = (1,2,3,4)/sqrt(30). The rotation axis must not coincide with the seed.
    rotation = np.array([[4, -20, 22], [28, 10, 4], [-10, 20, 20]]) / 30
    names = ("raw", "com", "ee_gn", "ee_newton", "ee_projected")
    width = nq + nv
    stride = width + width**2
    offset = 0
    for dtype in (np.float32, np.float64):
        shape = (2, 4, len(names), stride)
        values = np.frombuffer(data, dtype, np.prod(shape), offset).reshape(shape)
        offset += values.nbytes
        seed = ((np.arange(len(names)*stride) % 17 - 8) / 16).astype(dtype).reshape(len(names), stride)
        assert np.isfinite(values).all()
        for k, name in enumerate(names):
            n = width if k == 0 else 2*nv
            start = nq if k == 0 else 0
            G = np.eye(n)
            G[start:start+3, start:start+3] = rotation
            for weight_index, (pin, mj, once, twice) in enumerate(values[:, :, k]):
                zero = weight_index == 0
                label = f"{name} {dtype} zero={zero}"
                for section, frame in ((slice(0, n), lambda a: G @ a),
                                       (slice(width, width+n*n), lambda a: G @ a @ G.T)):
                    def view(row):
                        block = row[section]
                        return block if block.size == n else block.reshape(n, n, order="F")
                    local, converted = view(pin), view(mj)
                    if converted.ndim == 2:
                        assert_bitwise_symmetric(converted, label)
                    # Only the optional projection can add a positive floor at zero weight.
                    if zero and (name != "ee_projected" or converted.ndim == 1):
                        np.testing.assert_array_equal(converted, 0, err_msg=label)
                        np.testing.assert_array_equal(view(once), view(seed[k]), err_msg=label)
                        np.testing.assert_array_equal(view(twice), view(seed[k]), err_msg=label)
                    # Floating-point dot products and additions may contract differently.
                    tol = 32 * np.finfo(dtype).eps
                    np.testing.assert_allclose(converted, frame(local), rtol=tol, atol=tol, err_msg=label)
                    if name == "ee_projected" and converted.ndim == 2:
                        # Project in the output frame independently. The rotation is
                        # orthogonal, so this must commute with flooring the q-block.
                        newton = view(values[weight_index, 1, names.index("ee_newton")])
                        eig, basis = np.linalg.eigh(newton[:nv, :nv].astype(np.float64))
                        if not zero:
                            assert eig.min() < 0, label
                        expected = np.zeros((n, n))
                        expected[:nv, :nv] = (basis * np.maximum(eig, 0.01)) @ basis.T
                        np.testing.assert_allclose(converted, expected, rtol=tol, atol=tol, err_msg=label)
                    np.testing.assert_allclose(view(once), view(seed[k])+converted, rtol=tol, atol=tol, err_msg=label)
                    np.testing.assert_allclose(view(twice), view(once)+converted, rtol=tol, atol=tol, err_msg=label)
    assert offset == len(data)


@pytest.mark.cuda_equivalence
@pytest.mark.developer_only
@pytest.mark.robot_smoke
@pytest.mark.parametrize(
    "robot_id,base_mode", _plant_cells(),
    ids=lambda v: str(v),
)
def test_cuda_plant_matches_reference(tmp_path, robot_id, base_mode):
    spec = _robot_spec(robot_id, base_mode)
    try:
        resolved = resolve_robot_spec(spec)
    except RuntimeError as exc:
        pytest.skip(f"Could not resolve manifest {spec.robot_id}: {exc}")
    project_model = project_from_source(spec, resolved, base_mode=base_mode)
    build_dir = tmp_path / f"{robot_id}_{base_mode}_plant"
    build_dir.mkdir()
    _generate_header(project_model, build_dir)
    if (robot_id, base_mode) == ("go2", "floating"):
        _check_cost_accumulation(build_dir, project_model.nq, project_model.nv)
    executable, cmd = _compile_runner(build_dir, base_mode)

    nq, nv = project_model.nq, project_model.nv
    nx, nu = nq + nv, nv
    samples = _build_cuda_samples(project_model, random_count=3, include_corner_samples=True)

    rtol, atol = 2e-3, 2e-3

    def close(actual, expected, msg):
        expected = np.asarray(expected, dtype=np.float64)
        scale = float(np.max(np.abs(expected))) if expected.size else 0.0
        np.testing.assert_allclose(
            np.asarray(actual, dtype=np.float64), expected,
            rtol=rtol, atol=max(atol, rtol * scale), err_msg=msg,
        )

    for sample in samples:
        q, qd = np.asarray(sample.q, np.float64), np.asarray(sample.qd, np.float64)
        u = np.asarray(sample.qdd, np.float64)
        out = _run(executable, cmd, q, qd, u, _DT)
        x = np.concatenate([q, qd])
        tag = f"{robot_id}:{base_mode} @ {sample.name}"

        # ---------- quadratic state cost ----------
        Qw, x_des = _Qw(nx), _x_des(nx)
        r = x - x_des
        close(out["state_cost_value"].reshape(-1)[0], 0.5 * np.sum(Qw * r * r), f"{tag} state value")
        close(out["state_cost_grad"].reshape(-1), Qw * r, f"{tag} state grad")
        close(out["state_cost_hess"].reshape(nx, nx, order="F"), np.diag(Qw), f"{tag} state GN hess (diag(Q))")
        np.testing.assert_array_equal(out["state_cost_hess"].reshape(nx, nx, order="F"),
                                      np.diag(Qw))

        # ---------- quadratic input cost ----------
        Rw, u_des = _Rw(nu), _u_des(nu)
        ru = u - u_des
        close(out["input_cost_value"].reshape(-1)[0], 0.5 * np.sum(Rw * ru * ru), f"{tag} input value")
        close(out["input_cost_grad"].reshape(-1), Rw * ru, f"{tag} input grad")
        close(out["input_cost_hess"].reshape(nu, nu, order="F"), np.diag(Rw), f"{tag} input GN hess (diag(R))")
        input_hess = out["input_cost_hess"].reshape(nu, nu, order="F")
        np.testing.assert_array_equal(input_hess[~np.eye(nu, dtype=bool)], 0.)
        np.testing.assert_array_max_ulp(np.diag(input_hess).astype(np.float32),
                                       Rw.astype(np.float32), maxulp=1)

        # ---------- ee position cost (double-precision oracle) ----------
        p, J = _ee_jacobian_and_pos(project_model, q)   # double
        W = _Ww()
        rp = p  # p_des = 0
        # value / grad / hess analytic recompute
        ee_val = 0.5 * np.sum(W * rp * rp)
        grad_q = J.T @ (W * rp)            # velocity-tangent gradient (nv entries)
        H_q = J.T @ np.diag(W) @ J
        H_x = np.zeros((2 * nv, 2 * nv)); H_x[:nv, :nv] = H_q
        # the runner prints p(q) it actually used — sanity-check it matches the double oracle
        close(out["ee_pos"].reshape(-1), p, f"{tag} ee_pos vs double Python pose")
        close(out["ee_cost_value"].reshape(-1)[0], ee_val, f"{tag} ee value")
        # Both derivative axes use the state tangent [dq, dv].
        ee_grad = np.asarray(out["ee_cost_grad"]).reshape(-1)
        close(ee_grad[:nv], grad_q, f"{tag} ee grad (J^T W r; velocity-tangent block)")
        # qd-block [NQ, NX) must be EXACTLY zero
        assert np.all(ee_grad[nv:] == 0.0), f"{tag} ee grad qd-block not exactly zero"
        ee_hess = out["ee_cost_hess"].reshape(2 * nv, 2 * nv, order="F")
        assert_bitwise_symmetric(ee_hess, "ee position")
        close(ee_hess, H_x, f"{tag} ee GN hess (J^T W J)")
        # A position residual has no velocity Jacobian, including on a free base.
        assert np.all(ee_hess[nv:, :] == 0), f"{tag} nonzero velocity row in EE Hessian"
        assert np.all(ee_hess[:, nv:] == 0), f"{tag} nonzero velocity column in EE Hessian"

        # ---------- FD check (in DOUBLE) of the ee cost gradient via the Python pose ----------
        # central difference of the double-precision ee cost value over each q DOF.
        # Only valid where q is Euclidean (NQ == NV): a raw-q perturbation on a
        # floating base would step off the configuration manifold (quaternion) and
        # would not match the velocity-tangent Jacobian, so skip the FD there (the
        # analytic J^T W r check above already pins the tangent gradient).
        if nq == nv:
            h = 1e-6
            fd = np.zeros(nv)
            for j in range(nv):
                qp, qm = q.copy(), q.copy()
                qp[j] += h; qm[j] -= h
                pp, _ = _ee_jacobian_and_pos(project_model, qp)
                pm, _ = _ee_jacobian_and_pos(project_model, qm)
                vp = 0.5 * np.sum(W * pp * pp)
                vm = 0.5 * np.sum(W * pm * pm)
                fd[j] = (vp - vm) / (2 * h)
            close(grad_q, fd, f"{tag} ee grad vs double central-difference FD")

        # ---------- barriers (deterministic interior bounds; DOF 0 position unbounded) ----------
        def barrier_terms(vals, los, his):
            v = 0.0
            g = np.zeros(len(vals))
            hd = np.zeros(len(vals))
            for i in range(len(vals)):
                if np.isfinite(los[i]):
                    d = max(vals[i] - los[i], 1e-10); v -= np.log(d)
                    g[i] -= 1.0 / (vals[i] - los[i]); hd[i] += 1.0 / (vals[i] - los[i]) ** 2
                if np.isfinite(his[i]):
                    d = max(his[i] - vals[i], 1e-10); v -= np.log(d)
                    g[i] += 1.0 / (his[i] - vals[i]); hd[i] += 1.0 / (his[i] - vals[i]) ** 2
            return _MU * v, _MU * g, _MU * hd

        # position barrier (q block); DOF 0 unbounded
        lo_q = q - 1.0; hi_q = q + 1.0
        lo_q[0] = -np.inf; hi_q[0] = np.inf
        bv, bg, bh = barrier_terms(q, lo_q, hi_q)
        close(out["pos_barrier_value"].reshape(-1)[0], bv, f"{tag} pos barrier value")
        close(out["pos_barrier_grad"].reshape(-1)[:nq], bg, f"{tag} pos barrier grad")
        close(out["pos_barrier_hess_diag"].reshape(-1), bh, f"{tag} pos barrier hess diag")
        # isfinite-skip: unbounded DOF 0 contributes EXACTLY zero
        assert out["pos_barrier_grad"].reshape(-1)[0] == 0.0, f"{tag} unbounded DOF grad not exactly zero"
        assert out["pos_barrier_hess_diag"].reshape(-1)[0] == 0.0, f"{tag} unbounded DOF hess not exactly zero"

        # velocity barrier (qd block of x)
        bv, bg, _ = barrier_terms(qd, qd - 1.0, qd + 1.0)
        close(out["vel_barrier_value"].reshape(-1)[0], bv, f"{tag} vel barrier value")
        close(out["vel_barrier_grad"].reshape(-1)[nq:nq + nv], bg, f"{tag} vel barrier grad (qd block)")

        # torque barrier (standalone u)
        bv, bg, _ = barrier_terms(u, u - 1.0, u + 1.0)
        close(out["ctrl_barrier_value"].reshape(-1)[0], bv, f"{tag} ctrl barrier value")
        close(out["ctrl_barrier_grad"].reshape(-1), bg, f"{tag} ctrl barrier grad")

        # ---------- tracking_cost PRESET == independent per-term composition ----------
        # Quaternion presets use an independent retraction oracle. For Euclidean
        # states the runner computes the
        # preset (chained ACCUMULATE) AND an independent reference (each term standalone,
        # summed explicitly) for value / s_qk(NX) / s_rk(NU) / s_Qk(NX*NX) / s_Rk(NU*NU);
        # assert the two agree (the per-term inners are oracle-validated above, so this
        # pins the composition: ACCUMULATE chaining + block offsets + race-free syncs).
        if nq != nv:
            _check_tracking_chart(out, project_model, q, qd, u)
        elif "tracking_preset_skipped" not in out:
            close(out["tracking_preset_value"].reshape(-1)[0],
                  out["tracking_ref_value"].reshape(-1)[0], f"{tag} tracking preset value == composition")
            close(out["tracking_preset_qk"].reshape(-1), out["tracking_ref_qk"].reshape(-1),
                  f"{tag} tracking preset s_qk == composition")
            close(out["tracking_preset_rk"].reshape(-1), out["tracking_ref_rk"].reshape(-1),
                  f"{tag} tracking preset s_rk == composition")
            close(out["tracking_preset_Qk"].reshape(nx, nx, order="F"),
                  out["tracking_ref_Qk"].reshape(nx, nx, order="F"), f"{tag} tracking preset s_Qk == composition")
            close(out["tracking_preset_Rk"].reshape(nu, nu, order="F"),
                  out["tracking_ref_Rk"].reshape(nu, nu, order="F"), f"{tag} tracking preset s_Rk == composition")

        # ---------- plant pass-through: plant == grid::integrator ----------
        # The runner self-gates the plant_step/integrator pass-through behind
        # `plant_step_fits` (the fixed-size s_temp[4096] caller pool overflows for
        # big floating-base robots, e.g. go2:floating where FD_DU_MAX_SHARED_MEM_COUNT
        # 12040 > 4096) and emits a `plant_step_skipped` sentinel instead. That is a
        # pre-existing static-smem infra limit (the honest big-robot plant path is the
        # bindings' dynamic-smem TU), not a plant correctness bug — so honor the
        # sentinel and skip ONLY the pass-through checks; the cost/barrier checks above
        # already validated for this cell.
        if "plant_step_skipped" in out:
            continue
        close(out["plant_x_kp1"].reshape(-1), out["integrator_x_kp1"].reshape(-1),
              f"{tag} plant_step == grid::integrator (value pass-through)")
        close(out["plant_dAB"].reshape(2 * nv, 3 * nv, order="F"),
              out["integrator_dAB"].reshape(2 * nv, 3 * nv, order="F"),
              f"{tag} plant_step_gradient == grid::integrator_gradient (dAB pass-through)")


# (robot_id, base_mode) cells for the plant_step_hessian (s_d2AB) check. Fixed-base
# is the cheap default gate; go2:floating exercises the SE(3) retract Hessian path
# (the F1 floating emit). Override with GRID_CUDA_PLANT_HESSIAN_CELLS.
def _hessian_cells():
    raw = os.environ.get("GRID_CUDA_PLANT_HESSIAN_CELLS", None)
    if raw is None:
        # default: each robot in _robot_ids() fixed, plus go2 floating.
        return [(r, "fixed") for r in _robot_ids()] + [("go2", "floating")]
    cells = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        robot_id, _, base = tok.partition(":")
        cells.append((robot_id, base or "fixed"))
    return cells


@pytest.mark.cuda_equivalence
@pytest.mark.developer_only
@pytest.mark.robot_smoke
@pytest.mark.parametrize(
    "robot_id,base_mode", _hessian_cells(),
    ids=lambda v: f"{v}",
)
def test_cuda_plant_step_hessian_matches_reference(tmp_path, robot_id, base_mode):
    """CUDA `grid_plant::plant_step_hessian` (s_d2AB) vs the RBDReference oracle.

    The Hessian H[o,a,b] = d^2 x_{k+1}[o] / dz[a] dz[b] composes
    grid::integrator_hessian_device -> fdsva_so_device per integrator (EULER /
    SI-EULER). Fixed-base is the dt-scaled fdsva_so assembly; floating-base adds
    the SE(3) retract second derivative (position rows) and reads D2qdd in
    moving-gradient order for both output blocks. The numpy oracle is `RBDReference.plant_step_hessian`
    (the same method the FD-sanity suite validates). Per-(robot,base) float32
    bucket; the per-cell atol absorbs static-sample conditioning (never loosen a
    global tolerance).
    """
    spec = _robot_spec(robot_id, base_mode)
    try:
        resolved = resolve_robot_spec(spec)
    except RuntimeError as exc:
        pytest.skip(f"Could not resolve manifest {spec.robot_id}: {exc}")
    project_model = project_from_source(spec, resolved, base_mode=base_mode)
    ref = project_model.reference
    build_dir = tmp_path / f"{robot_id}_{base_mode}_plant_hessian"
    build_dir.mkdir()
    _generate_header(project_model, build_dir)
    executable, cmd = _compile_runner(build_dir, base_mode)

    nv = project_model.nv
    nz = 3 * nv
    samples = _build_cuda_samples(project_model, random_count=3, include_corner_samples=True)

    # Per-robot float32 bucket. The Hessian carries dt^2 (~1e-4) scaling and the
    # M^{-1}-coupled fdsva_so blocks; iiwa14 is well-conditioned so a tight bucket
    # holds. Conditioning-driven static-sample residuals are absorbed by the
    # magnitude-relative atol (rtol * max|expected|), not a global loosen.
    # Big robots (g1/h1_2) run the SPILLED tier (s_d2AB + fdsva scratch -> global
    # workspace) and have a much larger |M^{-1}| dynamic range, so the float32
    # round-off floor is higher — give them their own (still magnitude-relative)
    # bucket. go2:floating adds the SE(3) retract second derivative (double-precision
    # FD of the dIntegrate blocks) on top of the spilled fdsva_so path; it sits at
    # ~1e-3 relative (the double FD keeps the float32 kernel matching the float64
    # oracle), so it gets the same 2e-3 default. NEVER loosen a global tolerance;
    # these are per-(robot,base) buckets.
    _hessian_buckets = {
        ("g1", "fixed"):      (5e-3, 5e-3),
        ("h1_2", "fixed"):    (1e-2, 1e-2),
        ("go2", "floating"):  (2e-3, 2e-3),
    }
    rtol, atol = _hessian_buckets.get((robot_id, base_mode), (2e-3, 2e-3))

    def close(actual, expected, msg):
        expected = np.asarray(expected, dtype=np.float64)
        scale = float(np.max(np.abs(expected))) if expected.size else 0.0
        np.testing.assert_allclose(
            np.asarray(actual, dtype=np.float64), expected,
            rtol=rtol, atol=max(atol, rtol * scale), err_msg=msg,
        )

    integ_blocks = {"euler": "plant_d2AB_euler", "semi_implicit_euler": "plant_d2AB_si_euler"}

    for sample in samples:
        q, qd = np.asarray(sample.q, np.float64), np.asarray(sample.qd, np.float64)
        u = np.asarray(sample.qdd, np.float64)
        out = _run(executable, cmd, q, qd, u, _DT)
        for integrator_type, block in integ_blocks.items():
            tag = f"{robot_id}:{base_mode} {integrator_type} @ {sample.name}"
            H_ref = np.asarray(ref.plant_step_hessian(q, qd, u, _DT, integrator_type=integrator_type),
                               dtype=np.float64)
            assert H_ref.shape == (2 * nv, nz, nz)
            # Runner prints a row-major flat 1 x (2nv*nz*nz) vector -> C-order reshape.
            H_cuda = np.asarray(out[block]).reshape(2 * nv, nz, nz)
            close(H_cuda, H_ref, f"{tag} plant_step_hessian vs RBDReference oracle")

            first_scalar = 6 if base_mode == "floating" else 0
            assert_scalar_step_hessian_rows(H_cuda, _DT, integrator_type, first_scalar)

    if base_mode == "floating":
        # A zero root wrench and a tilted base expose the noncommuting rotation
        # axes. The whole-tensor error budget above can hide this small entry.
        dt = 0.025
        q = np.zeros(project_model.nq)
        quat = np.array([0.1, -0.07, 0.12, 1.0])
        q[3:7] = quat / np.linalg.norm(quat)
        q[7:] = np.linspace(-0.3, 0.2, nv - 6)
        v = np.linspace(-0.04, 0.05, nv)
        u = np.r_[np.zeros(6), np.linspace(-0.2, 0.2, nv - 6)]
        out = _run(executable, cmd, q, v, u, dt)
        H = np.asarray(out["plant_d2AB_si_euler"]).reshape(2 * nv, nz, nz)
        assert np.isfinite(H).all(), "non-finite tilted-state step Hessian"
        # Differentiate gradient column 5 in direction 4. Reversing the two
        # axes answers a different question on a free flyer.
        def gradient_difference(direction, width):
            perturb = width * np.eye(nv)[direction]
            plus = ref.plant_step_gradient(ref.integrate(q, perturb), v, u, dt, "semi_implicit_euler")
            minus = ref.plant_step_gradient(ref.integrate(q, -perturb), v, u, dt, "semi_implicit_euler")
            return (plus - minus) / (2 * width)

        fd = gradient_difference(4, 1e-4)[1, 5]
        np.testing.assert_allclose(H[1, 4, 5], fd, rtol=0, atol=1e-4)
        if nv > 8:  # Columns 6 through 8 belong to articulated coordinates.
            # A small articulated position coefficient can be wrong in both
            # output blocks and still satisfy the row identity below.
            for width in (1e-4, 5e-5):
                expected = gradient_difference(6, width)[6, 8]
                np.testing.assert_allclose(H[6, 6, 8], expected, rtol=2e-3, atol=2e-8,
                                           err_msg=f"{robot_id} articulated step-Hessian coefficient")
        assert_scalar_step_hessian_rows(H, dt, "semi_implicit_euler", 6)


@pytest.mark.cuda_equivalence
@pytest.mark.developer_only
@pytest.mark.robot_smoke
@pytest.mark.parametrize(
    "robot_id,base_mode", _centroidal_cells(),
    ids=lambda v: str(v),
)
def test_cuda_plant_centroidal_costs_match_reference(tmp_path, robot_id, base_mode):
    """CUDA `grid_plant::com_cost` vs the RBDReference oracle.

    The CoM cost composes grid::com_device; validated on iiwa14:fixed and
    go2:floating. The runner drives the device cost kernel (value + gradient +
    GN hessian) with a DETERMINISTIC p_des/W setup (mirrored here); the oracle
    is the numpy `RBDReference` plant reference (`reference.com_cost`), the same
    path the numpy plant suite uses. The momentum cost (full tangent-state GN,
    fused dccrba) is covered by `test_cuda_momentum_contract.py`.
    """
    spec = _robot_spec(robot_id, base_mode)
    try:
        resolved = resolve_robot_spec(spec)
    except RuntimeError as exc:
        pytest.skip(f"Could not resolve manifest {spec.robot_id}: {exc}")
    project_model = project_from_source(spec, resolved, base_mode=base_mode)
    ref = project_model.reference
    build_dir = tmp_path / f"{robot_id}_{base_mode}_plant_centroidal"
    build_dir.mkdir()
    _generate_header(project_model, build_dir)
    executable, cmd = _compile_runner(build_dir, base_mode)

    nq, nv = project_model.nq, project_model.nv
    nx = nq + nv
    samples = _build_cuda_samples(project_model, random_count=3, include_corner_samples=True)

    rtol, atol = 2e-3, 2e-3

    def close(actual, expected, msg):
        expected = np.asarray(expected, dtype=np.float64)
        scale = float(np.max(np.abs(expected))) if expected.size else 0.0
        np.testing.assert_allclose(
            np.asarray(actual, dtype=np.float64), expected,
            rtol=rtol, atol=max(atol, rtol * scale), err_msg=msg,
        )

    p_des = _com_pdes(); cW = _com_W()

    for sample in samples:
        q, qd = np.asarray(sample.q, np.float64), np.asarray(sample.qd, np.float64)
        u = np.asarray(sample.qdd, np.float64)
        tag = f"{robot_id}:{base_mode} @ {sample.name}"

        # Degenerate / zero-inertia models (M_total==0) give NaN CoM/CMM; skip
        # those samples (same guard the numpy plant + energy/centroidal suites
        # use). iiwa14/go2 are physical, so this never triggers for them.
        m_total, _com_chk = ref._total_mass_and_com(q)
        if not (np.isfinite(m_total) and m_total != 0.0):
            continue

        out = _run(executable, cmd, q, qd, u, _DT)

        # The runner `#if`-gates the centroidal block behind the com/momentum
        # macros and emits a `com_cost_skipped` sentinel when they are absent
        # (e.g. a mimic robot whose ccrba is gated off). Defensive: the default
        # cells here are non-mimic so this normally never triggers, but honor the
        # sentinel cleanly if a mimic cell is passed via the override.
        if "com_cost_skipped" in out:
            pytest.skip(f"{tag}: centroidal costs not emitted (com/ccrba absent)")

        # ---------- CoM-tracking cost (value + grad_x + GN hess_x) ----------
        com_val, com_grad, com_hess = ref.com_cost(q, p_des, cW)
        close(out["com_cost_value"].reshape(-1)[0], com_val, f"{tag} com value")
        close(out["com_cost_grad"].reshape(-1), com_grad, f"{tag} com grad (J_com^T W r; qd-block zero)")
        # qd-block of the CoM-cost gradient must be EXACTLY zero.
        assert np.all(np.asarray(out["com_cost_grad"]).reshape(-1)[nv:] == 0.0), \
            f"{tag} com grad qd-block not exactly zero"
        matrix = out["com_cost_hess"].reshape(2 * nv, 2 * nv, order="F")
        assert_bitwise_symmetric(matrix, "com")
        # A position-only residual cannot couple to velocity in either input slot.
        np.testing.assert_array_equal(matrix[nv:, :], 0.)
        np.testing.assert_array_equal(matrix[:, nv:], 0.)
        close(out["com_cost_hess"].reshape(2 * nv, 2 * nv, order="F"), com_hess,
              f"{tag} com GN hess (J_com^T W J_com; top-left q-block)")


@pytest.mark.cuda_equivalence
@pytest.mark.developer_only
@pytest.mark.robot_smoke
@pytest.mark.floating_base
def test_cuda_tangent_state_cost_matches_reference(tmp_path):
    """GATO ASK3: quadratic_state_cost_tangent (value / gradient / GN hessian /
    full-Newton hessian) vs the RBDReference oracle twin.

    The runner builds x_des ON DEVICE (q_des = integrate(q, fixed delta) — a
    valid quaternion by construction) and dumps it, so the oracle is evaluated
    at the exact same float-rounded reference state; the integrate chart itself
    is covered by the integrator equivalence suite. The Newton hessian carries
    BOTH curvature terms (guide §7.z2) — the value-FD-gated oracle is the
    authority."""
    robot_id, base_mode = "go2", "floating"
    spec = _robot_spec(robot_id, base_mode)
    try:
        resolved = resolve_robot_spec(spec)
    except RuntimeError as exc:
        pytest.skip(f"Could not resolve manifest {spec.robot_id}: {exc}")
    project_model = project_from_source(spec, resolved, base_mode=base_mode)
    ref = project_model.reference
    build_dir = tmp_path / f"{robot_id}_{base_mode}_tangent"
    build_dir.mkdir()
    _generate_header(project_model, build_dir)
    executable, cmd = _compile_runner(build_dir, base_mode)

    nq, nv = project_model.nq, project_model.nv
    tn = 2 * nv
    samples = _build_cuda_samples(project_model, random_count=3, include_corner_samples=True)
    rtol, atol = 2e-3, 2e-3

    def close(actual, expected, msg):
        expected = np.asarray(expected, dtype=np.float64)
        scale = float(np.max(np.abs(expected))) if expected.size else 0.0
        np.testing.assert_allclose(
            np.asarray(actual, dtype=np.float64), expected,
            rtol=rtol, atol=max(atol, rtol * scale), err_msg=msg,
        )

    Q2 = 1.0 + 0.5 * np.arange(tn, dtype=np.float64)
    for sample in samples:
        q, qd = np.asarray(sample.q, np.float64), np.asarray(sample.qd, np.float64)
        u = np.asarray(sample.qdd, np.float64)
        out = _run(executable, cmd, q, qd, u, _DT)
        tag = f"{robot_id}:{base_mode} @ {sample.name} (tangent)"
        if "tangent_cost_skipped" in out:
            pytest.skip("tangent preset not emitted for this robot/config")
        x = np.concatenate([q, qd])
        x_des = np.asarray(out["tangent_cost_x_des"], dtype=np.float64).reshape(-1)
        v_gn, g_ref, h_gn = ref.quadratic_state_cost_tangent(x, x_des, Q2, gauss_newton=True)
        _, _, h_nw = ref.quadratic_state_cost_tangent(x, x_des, Q2, gauss_newton=False)
        close(out["tangent_cost_value"].reshape(-1)[0], v_gn, f"{tag} value")
        close(out["tangent_cost_grad"].reshape(-1), g_ref, f"{tag} grad (exact J_diff)")
        close(out["tangent_cost_hess_gn"].reshape(tn, tn, order="F"), h_gn, f"{tag} GN hess")
        close(out["tangent_cost_hess_newton"].reshape(tn, tn, order="F"), h_nw,
              f"{tag} Newton hess (BOTH curvature terms, guide 7.z2)")
        # The additive velocity residual is independent of the position chart.
        for key in ("tangent_cost_hess_gn", "tangent_cost_hess_newton"):
            matrix = out[key].reshape(tn, tn, order="F")
            assert_bitwise_symmetric(matrix, key)
            np.testing.assert_array_equal(matrix[:nv, nv:], 0.)
            np.testing.assert_array_equal(matrix[nv:, :nv], 0.)
            np.testing.assert_array_equal(matrix[nv:, nv:], np.diag(Q2[nv:]))
        # Newton != GN away from e = 0 — guard against a silently-dead curvature path.
        assert np.max(np.abs(h_nw - h_gn)) > 1e-6, f"{tag}: Newton == GN (curvature path dead?)"


# ---- cost menu: activated terms, barrier activations, linear features, cost frames, the preset ----
_MENU_MX, _MENU_MU = 2, 1
_GRAVITY = -9.81
_PSEUDO_HUBER = 1


def _menu_eps(t):      return 0.02 + 0.01 * t
def _lin_Ax(nx):       return np.array([[0.1 * (m + 1) + 0.05 * n * (1 if m == 0 else -1) for n in range(nx)] for m in range(_MENU_MX)], dtype=np.float64)
def _lin_bx():         return np.array([0.3 * m for m in range(_MENU_MX)], dtype=np.float64)
def _lin_tx():         return np.array([0.2 + 0.1 * m for m in range(_MENU_MX)], dtype=np.float64)
def _lin_Wx():         return np.array([4.0 + m for m in range(_MENU_MX)], dtype=np.float64)
def _lin_Au(nu):       return np.array([[0.2 - 0.03 * n for n in range(nu)]], dtype=np.float64)
def _v_des():          return np.array([0.1 * (r % 3) - 0.05 * (r // 3) for r in range(6)], dtype=np.float64)
def _Wv():             return np.array([1.0 + r for r in range(6)], dtype=np.float64)
def _Wcf():            return np.array([5.0 + 0.5 * r for r in range(3)], dtype=np.float64)
def _cf_des():         return np.array([0.05 * (r + 1) for r in range(3)], dtype=np.float64)
def _R_des():
    cy, sy, cp, sp, cr, sr = np.cos(0.3), np.sin(0.3), np.cos(0.2), np.sin(0.2), np.cos(0.1), np.sin(0.1)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]); Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]); Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def _unpack_term(blk, n):
    blk = np.asarray(blk, dtype=np.float64).reshape(-1)
    return blk[0], blk[1:1 + n], blk[1 + n:1 + n + n * n].reshape(n, n, order="F")


@pytest.mark.cuda_equivalence
@pytest.mark.developer_only
@pytest.mark.robot_smoke
@pytest.mark.parametrize(
    "robot_id,base_mode", _plant_cells(),
    ids=[f"{r}-{b}" for r, b in _plant_cells()],
)
def test_cuda_cost_menu_matches_reference(tmp_path, robot_id, base_mode):
    """The cost menu against RBDReference: gravity_torque; state_cost under pseudo-Huber and
    under the barrier activations with bounds; on a floating base the tangent state term
    (pseudo-Huber and the smooth hinge with tangent-indexed bounds); input_cost over the menu's
    input width; the frame 0 (end-effector) and frame 1 position, the frame 0 log-map
    orientation and twist; the linear features on x (or [q[7:]; qd]) and u; the quadratic
    activation reproducing the quadratic terms; and the tracking_cost_menu preset equal to the
    independent composition of its terms, in the x layout on a fixed base and the tangent
    layout on a floating base."""
    spec = _robot_spec(robot_id, base_mode)
    try:
        resolved = resolve_robot_spec(spec)
    except RuntimeError as exc:
        pytest.skip(f"Could not resolve manifest {spec.robot_id}: {exc}")
    project_model = project_from_source(spec, resolved, base_mode=base_mode)
    build_dir = tmp_path / f"{robot_id}_{base_mode}_menu"
    build_dir.mkdir()
    _generate_header(project_model, build_dir)
    executable, cmd = _compile_runner(build_dir, base_mode)
    ref = project_model.reference

    nq, nv = project_model.nq, project_model.nv
    nx, nu = nq + nv, nv
    floating = base_mode == "floating"
    tn = 2 * nv                           # the tangent width of the frame terms and the preset (== nx on a fixed base)
    mnu = nv - 6 if floating else nv      # the menu's input width
    nlx = 2 * nv - 6 if floating else nx  # the linear x feature's variable: [q[7:]; qd] or x
    samples = _build_cuda_samples(project_model, random_count=3, include_corner_samples=True)
    rtol, atol = 2e-3, 2e-3

    def close(actual, expected, msg):
        expected = np.asarray(expected, dtype=np.float64)
        scale = float(np.max(np.abs(expected))) if expected.size else 0.0
        np.testing.assert_allclose(np.asarray(actual, dtype=np.float64), expected,
                                   rtol=rtol, atol=max(atol, rtol * scale), err_msg=msg)

    checked = 0
    for sample in samples:
        q, qd = np.asarray(sample.q, np.float64), np.asarray(sample.qd, np.float64)
        u = np.asarray(sample.qdd, np.float64)
        out = _run(executable, cmd, q, qd, u, _DT)
        if "menu_skipped" in out:
            pytest.skip(f"{robot_id}:{base_mode}: the activated EE cost is not emitted (no ee_pos_cost)")
        x = np.concatenate([q, qd])
        tag = f"{robot_id}:{base_mode} @ {sample.name}"

        frames = _cost_frames(project_model)
        close(np.asarray(out["menu_gravity"], dtype=np.float64).reshape(-1), ref.gravity_torque(q, gravity=_GRAVITY),
              f"{tag} gravity_torque == RNEA(q, 0, 0)")

        val, grad, hess = _unpack_term(out["menu_state"], nx)
        rv, rg, rh = ref.state_cost(x, _x_des(nx), _Qw(nx), _PSEUDO_HUBER, _menu_eps(1))
        close(val, rv, f"{tag} state value"); close(grad, rg, f"{tag} state grad"); close(hess, rh, f"{tag} state hess")
        np.testing.assert_array_equal(hess - np.diag(np.diag(hess)), 0.)

        # barrier activations on the state with bounds x_des +- 0.45 (relaxed log barrier: mu = Q, delta = 0.2;
        # 0.45 keeps the bounds off the round corner-sample values, see the runner)
        lo, hi = _x_des(nx) - 0.45, _x_des(nx) + 0.45
        val, grad, hess = _unpack_term(out["menu_rlb_state"], nx)
        rv, rg, rh = ref.state_cost(x, _x_des(nx), _Qw(nx), 2, 0.2, lo, hi)
        close(val, rv, f"{tag} relaxed log barrier value"); close(grad, rg, f"{tag} relaxed log barrier grad"); close(hess, rh, f"{tag} relaxed log barrier hess")
        np.testing.assert_array_equal(hess - np.diag(np.diag(hess)), 0.)
        val, grad, hess = _unpack_term(out["menu_qb_state"], nx)
        rv, rg, rh = ref.state_cost(x, _x_des(nx), _Qw(nx), 3, 0.0, lo, hi)
        close(val, rv, f"{tag} quadratic barrier value"); close(grad, rg, f"{tag} quadratic barrier grad")
        # the quadratic barrier's curvature is a step at the bound (0 inside, w outside): value and
        # gradient are continuous there, the Hessian is not, so an entry within fp32 rounding of a
        # bound is compared on value and gradient only (the corner samples sit on round values)
        away = (np.abs(x - lo) > 1e-5) & (np.abs(x - hi) > 1e-5)
        close(np.diag(hess)[away], np.diag(rh)[away], f"{tag} quadratic barrier hess (entries away from a bound)")
        assert np.count_nonzero(hess - np.diag(np.diag(hess))) == 0, f"{tag} quadratic barrier hess must be diagonal"
        # smooth hinge (eps = 0.05): zero inside the bounds, pseudo-Huber in the violation outside; its
        # curvature steps from 0 to w / eps at the bound, so the Hessian is compared away from the bounds
        val, grad, hess = _unpack_term(out["menu_hinge_state"], nx)
        rv, rg, rh = ref.state_cost(x, _x_des(nx), _Qw(nx), 4, 0.05, lo, hi)
        close(val, rv, f"{tag} smooth hinge value"); close(grad, rg, f"{tag} smooth hinge grad")
        close(np.diag(hess)[away], np.diag(rh)[away], f"{tag} smooth hinge hess (entries away from a bound)")
        assert np.count_nonzero(hess - np.diag(np.diag(hess))) == 0, f"{tag} smooth hinge hess must be diagonal"

        val, grad, hess = _unpack_term(out["menu_input"], mnu)
        rv, rg, rh = ref.input_cost(u[:mnu], _u_des(mnu), _Rw(mnu), _PSEUDO_HUBER, _menu_eps(2))
        close(val, rv, f"{tag} input value"); close(grad, rg, f"{tag} input grad"); close(hess, rh, f"{tag} input hess")
        np.testing.assert_array_equal(hess - np.diag(np.diag(hess)), 0.)

        if floating:
            # the tangent state term: residual [difference(q_des, q); qd - qd_des] with the on-device
            # target (a valid quaternion by construction, dumped for the oracle); pseudo-Huber, then the
            # smooth hinge with tangent-indexed bounds (base pose unbounded, Hessian compared away from them)
            assert "menu_tstate" in out, f"{tag}: the floating menu must emit state_cost_tangent"
            x_des_t = np.asarray(out["menu_tstate_xdes"], dtype=np.float64).reshape(-1)
            val, grad, hess = _unpack_term(out["menu_tstate"], tn)
            assert_bitwise_symmetric(hess, "menu_tstate")
            rv, rg, rh = ref.state_cost_tangent(x, x_des_t, _Qw(tn), _PSEUDO_HUBER, _menu_eps(1))
            close(val, rv, f"{tag} tangent state value"); close(grad, rg, f"{tag} tangent state grad"); close(hess, rh, f"{tag} tangent state hess")
            feat = np.concatenate([np.zeros(6), x_des_t[7:nq], x_des_t[nq:]])
            tlo, thi = feat - 0.45, feat + 0.45
            val, grad, hess = _unpack_term(out["menu_tstate_hinge"], tn)
            rv, rg, rh = ref.state_cost_tangent(x, x_des_t, _Qw(tn), 4, 0.05, tlo, thi)
            close(val, rv, f"{tag} tangent hinge value"); close(grad, rg, f"{tag} tangent hinge grad")
            cur = np.concatenate([np.zeros(6), q[7:], qd])
            away = np.concatenate([np.ones(6, bool), (np.abs(cur[6:] - tlo[6:]) > 1e-5) & (np.abs(cur[6:] - thi[6:]) > 1e-5)])
            close(hess[np.ix_(away, away)], rh[np.ix_(away, away)], f"{tag} tangent hinge hess (away from a bound)")
        else:
            assert "menu_tstate" not in out

        # frame 0 position: the end-effector target
        val, grad, hess = _unpack_term(out["menu_ee"], tn)
        assert_bitwise_symmetric(hess, "menu_ee")
        rv, rg, rh = ref.frame_position_cost(q, frames[0], np.zeros(3), _Ww(), _PSEUDO_HUBER, _menu_eps(0))
        close(val, rv, f"{tag} frame 0 position value"); close(grad, rg, f"{tag} frame 0 position grad"); close(hess, rh, f"{tag} frame 0 position hess")
        assert np.count_nonzero(grad[nv:]) == 0, f"{tag} frame position grad qd-block must be zero"

        # frame 0 orientation: log-map residual against R_des = Rz(0.3) Ry(0.2) Rx(0.1)
        val, grad, hess = _unpack_term(out["menu_orient"], tn)
        assert_bitwise_symmetric(hess, "menu_orient")
        rv, rg, rh = ref.frame_orientation_cost(q, frames[0], _R_des().flatten(order="F"), _Ww(), _PSEUDO_HUBER, _menu_eps(5))
        close(val, rv, f"{tag} orientation value"); close(grad, rg, f"{tag} orientation grad"); close(hess, rh, f"{tag} orientation hess")

        # frame 1 position
        val, grad, hess = _unpack_term(out["menu_frame2"], tn)
        assert_bitwise_symmetric(hess, "menu_frame2")
        rv, rg, rh = ref.frame_position_cost(q, frames[1], _cf_des(), _Wcf(), _PSEUDO_HUBER, _menu_eps(7))
        close(val, rv, f"{tag} frame 1 position value"); close(grad, rg, f"{tag} frame 1 position grad"); close(hess, rh, f"{tag} frame 1 position hess")

        # frame 0 twist (both bases; the configuration derivative is taken along the tangent)
        assert "menu_vel" in out, f"{tag}: frame_velocity_cost must be emitted"
        val, grad, hess = _unpack_term(out["menu_vel"], tn)
        assert_bitwise_symmetric(hess, "menu_vel")
        rv, rg, rh = ref.frame_velocity_cost(q, qd, frames[0], _v_des(), _Wv(), _PSEUDO_HUBER, _menu_eps(6))
        close(val, rv, f"{tag} twist value"); close(grad, rg, f"{tag} twist grad"); close(hess, rh, f"{tag} twist hess")

        vx = np.concatenate([q[7:], qd]) if floating else x
        val, grad, hess = _unpack_term(out["menu_linx"], nlx)
        assert_bitwise_symmetric(hess, "menu_linx")
        rv, rg, rh = ref.linear_feature_cost(vx, _lin_Ax(nlx), _lin_bx(), _lin_tx(), _lin_Wx(), _PSEUDO_HUBER, _menu_eps(3))
        close(val, rv, f"{tag} linear x value"); close(grad, rg, f"{tag} linear x grad"); close(hess, rh, f"{tag} linear x hess")

        val, grad, hess = _unpack_term(out["menu_linu"], mnu)
        assert_bitwise_symmetric(hess, "menu_linu")
        rv, rg, rh = ref.linear_feature_cost(u[:mnu], _lin_Au(mnu), [0.1], [-0.1], [5.0], _PSEUDO_HUBER, _menu_eps(4))
        close(val, rv, f"{tag} linear u value"); close(grad, rg, f"{tag} linear u grad"); close(hess, rh, f"{tag} linear u hess")

        # the quadratic activation is the quadratic term: bit for bit for the state cost
        # (identical arithmetic); to fp32 rounding for the frame position, whose pose is
        # evaluated in a separate function body (nvcc contracts its multiplies into FMAs
        # differently, one ULP on go2 floating).
        quad = np.asarray(out["menu_quad"], dtype=np.float64).reshape(-1)
        assert quad[0] == np.asarray(out["state_cost_value"], dtype=np.float64).reshape(-1)[0], f"{tag} quadratic activation != quadratic_state_cost"
        ee_val = np.asarray(out["ee_cost_value"], dtype=np.float64).reshape(-1)[0]
        assert abs(quad[1] - ee_val) <= 4e-7 * max(1.0, abs(ee_val)), f"{tag} quadratic activation != ee_pos_cost ({quad[1]} vs {ee_val})"

        assert "menu_preset_skipped" not in out, f"{tag}: the preset must be emitted on both bases"
        blk = np.asarray(out["menu_preset"], dtype=np.float64).reshape(-1)
        cnt = 1 + tn + mnu + tn * tn + mnu * mnu
        preset, reference = blk[:cnt], blk[cnt:]
        assert_bitwise_symmetric(preset[1+tn+mnu:1+tn+mnu+tn*tn].reshape(tn, tn), "menu preset")
        close(preset[0], reference[0], f"{tag} menu preset value == composition")
        close(preset[1:1 + tn], reference[1:1 + tn], f"{tag} menu preset s_qk == composition")
        close(preset[1 + tn:1 + tn + mnu], reference[1 + tn:1 + tn + mnu], f"{tag} menu preset s_rk == composition")
        close(preset[1 + tn + mnu:1 + tn + mnu + tn * tn], reference[1 + tn + mnu:1 + tn + mnu + tn * tn], f"{tag} menu preset s_Qk == composition")
        close(preset[1 + tn + mnu + tn * tn:], reference[1 + tn + mnu + tn * tn:], f"{tag} menu preset s_Rk == composition")
        checked += 1
    assert checked >= 3


@pytest.mark.cuda_equivalence
@pytest.mark.developer_only
@pytest.mark.parametrize("floating", [False, True], ids=["fixed-ball", "floating-ball"])
def test_tracking_preset_quaternion_chain(tmp_path, floating):
    """Couple a mid-chain ball to scalar joints and, optionally, a free base."""
    from types import SimpleNamespace
    from RBDReference import RBDReference
    from grid_codegen.model_descriptor import descriptor_from_robot

    fixture = Path(__file__).resolve().parents[2] / "external/URDFParser/tests/fixtures/mixed_spherical_arm.urdf"
    robot = parse_from_source(str(fixture), floating_base=floating)
    ref = RBDReference(robot)
    model = SimpleNamespace(robot=robot, reference=ref)
    neutral = np.zeros(robot.get_num_pos())
    for b in descriptor_from_robot(robot)["configuration_layout"]:
        if b["nq"] != b["nv"]:
            neutral[b["q_start"] + b["nq"] - 1] = 1
    nv = robot.get_num_vel()
    q = ref.integrate(neutral, np.linspace(-0.55, 0.8, nv))
    v = np.linspace(0.7, -0.3, nv)
    u = np.linspace(-0.2, 0.4, nv)
    generator_for(robot, FILE_NAMESPACE="grid").gen_all_code(
        algorithm_list=["end_effector_pose", "end_effector_pose_gradient"],
        enable_mujoco_kernels=False, output_path=str(tmp_path / "grid.cuh"))
    exe, _ = cached_nvcc_executable(
        [Path(__file__).with_name("cuda_tracking_chart_runner.cu"), tmp_path / "grid.cuh"],
        [*kernel_flags(), f"-arch=sm_{_detect_cuda_arch()}"],
        exe_name="tracking_chart", fallback_dir=tmp_path, what="tracking chart")
    nq = q.size
    target = _x_des(nq+nv)
    target[:nq] = ref.integrate(neutral, np.linspace(0.35, -0.4, nv))
    lower = q-1
    lower[0] = -np.inf
    def evaluate(goal):
        inputs = np.r_[q, v, goal, u, _u_des(nv), np.zeros(3), _Qw(2*nv), _Rw(nv),
                       _Ww(), lower, q+1.4, v-1, v+1, u-1, u+1]
        import subprocess
        data = subprocess.run([exe], input=inputs.astype(np.float64).tobytes(),
                              capture_output=True, check=True).stdout
        return np.frombuffer(data, dtype=np.float64)

    raw = evaluate(target)
    sizes = [1, 2*nv, nv, 4*nv**2, nv**2]
    assert raw.size == sum(sizes)
    fields = np.split(raw, np.cumsum(sizes[:-1]))
    out = dict(zip(("tracking_preset_"+k for k in ("value","qk","rk","Qk","Rk")), fields))
    _check_tracking_chart(out, model, q, v, u, target=target)
    for block in descriptor_from_robot(robot)["configuration_layout"]:
        if block["nq"] != block["nv"]:
            flipped = target.copy()
            end = block["q_start"] + block["nq"]
            flipped[end-4:end] *= -1
            np.testing.assert_allclose(evaluate(flipped), raw, rtol=1e-12, atol=1e-12)
