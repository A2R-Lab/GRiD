"""CUDA equivalence test for the generated time-integrator kernels.

Validates `grid::integrator<EULER|SEMI_IMPLICIT_EULER>` and the matching
`integrator_gradient<...>` / `integrator_with_gradient<...>` host
wrappers against the Python reference composed in
`ProjectModelAdapter.integrator` / `integrator_gradient`. Mirrors the
world-frame IDSVA-SO smoke-runner pattern: codegen iiwa14 with the
``integrators`` profile, compile a small CUDA driver that exercises both
integrator types over each sample (q, qd, u, dt), then diff the printed
matrices block-by-block.

Every manifest robot on both bases by default (widened 2026-10-15); pass
GRID_CUDA_INTEGRATOR_ROBOTS to narrow the sweep. Set GRID_CUDA_INTEGRATOR_DT
to override the integration timesteps (default 0.001,0.01,0.1).
"""

from __future__ import annotations

from grid_codegen.nvcc_flags import kernel_flags
import contextlib
import dataclasses
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from grid_codegen import GRiDCodeGenerator
from test.cuda_equivalents.cuda_harness import (
    _build_cuda_samples,
    _detect_cuda_arch,
    _finite_comparison_arrays,
    _parse_runner_output,
    _run_runner,
    _assert_order_independent,
    _run_samples,
    _sample_to_stdin,
    _thread_counts,
)
from test.cuda_equivalents.executable_cache import cached_nvcc_executable
from RBDReference.tests import MANIFEST_PATH
from RBDReference.tests.model_sources import (
    iter_robot_cases,
    resolve_robot_spec,
)
from RBDReference.equivalents.reference_backend import build_project_adapter


RUNNER_SOURCE = Path(__file__).with_name("cuda_integrator_smoke_runner.cu")

# Both fixed- and floating-base emit value + gradient + both-at-once kernels for
# the EULER / SI-Euler / Midpoint / TRAPEZOIDAL / RK4 integrators (the floating SI-Euler /
# Midpoint / TRAPEZOIDAL / RK4 gradients carry the SE(3) dIntegrate chain-rule wiring);
# CONSTANT_ACCELERATION uses one evaluation on both bases. Floating-base MIMIC robots
# emit the gradient too (B3 RESOLVED 2026-06-02 — the floating multi-stage mimic
# gradient composes the correct B1 floating-mimic FD gradient in reduced tangent
# space and is structurally exact, matched by go2-floating non-mimic to ~3e-7).
# Every cell compares every sample and dt entrywise (audit 2026-09-30: the old
# floating-mimic scopes hid generator bugs, docs/agent_debugging_guide.md 7.z32/7.z34).
# Floating cells in the float32 floating FD-gradient class may fall back to a
# full-matrix norm bound: float32 rounding through the floating Minv misses single
# entries at dt=0.1 (see _FLOATING_MIMIC_NORM_RTOL and _FLOATING_FDGRAD_NORM_RTOL).
# (prefix, python-side integrator name, has_gradient, fixed_base_only)
# CONSTANT_ACCELERATION is single-stage; both fixed- and floating-base now emit value +
# gradient (the floating constant_acceleration gradient carries the SE(3) dIntegrate
# chain-rule wiring at the combined tangent w = dt*qd + 0.5*dt^2*qdd, mirroring
# the floating SI-Euler gradient). fixed_base_only is now False for all rows.
_INTEGRATORS = (
    ("integrator_euler",       "euler",                True,  False),
    ("integrator_si_euler",    "semi_implicit_euler",  True,  False),
    ("integrator_midpoint",    "midpoint",             True,  False),
    ("integrator_trapezoidal",         "trapezoidal",                  True,  False),
    ("integrator_rk4",         "rk4",                  True,  False),
    ("integrator_constant_acceleration", "constant_acceleration",          True,  False),
)


def _comma_separated_env(name: str, default: str) -> tuple[str, ...]:
    raw = os.environ.get(name, default)
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _robot_ids() -> tuple[str, ...]:
    # SMALL robots iiwa14/go2 fit at PERF; fr3 is the small MIMIC case (fixed +
    # floating): its integrator gradient COMPOSES the mimic-reduced FD gradient and
    # assembles dAB in reduced NV space. The mimic path needs s_vaf sized 18*NB
    # (NB>NV for fr3 fixed) so the composed FD-grad inner's body-indexed writes
    # don't overflow into s_Minv/s_qdd.
    #
    # BIG robots g1/h1_2 exercise the resource-tier SPILL paths (the integrator
    # gradient's FD-grad inner s_temp / s_D_qdd_stage band routes to d_workspace /
    # d_temp_spill under TIER_LITE/MINIMAL). g1 is non-mimic (NB==NV); h1_2 is the
    # BIG MIMIC case (NB=51>NV=39 fixed, NB=52>NV=45 floating) — its per-body
    # s_vaf/scratch MUST size by NB, not NV, or the composed FD-grad inner overflows
    # (the recurring mimic-overflow bug class).
    #
    # rizon4 / gen3 (7-DoF arms) and fetch / baxter (branched 14 / 15 DoF) complete
    # the manifest (widened 2026-10-15): the integrators profile codegens every
    # robot and the runner's host wrappers clamp to each kernel's cap.
    return _comma_separated_env(
        "GRID_CUDA_INTEGRATOR_ROBOTS", "iiwa14,go2,fr3,g1,h1_2,rizon4,gen3,fetch,baxter"
    )


def _dts() -> tuple[float, ...]:
    """Set of dt values to exercise. Override with comma-separated env var."""
    raw = os.environ.get("GRID_CUDA_INTEGRATOR_DT", "0.001,0.01,0.1")
    return tuple(float(item.strip()) for item in raw.split(",") if item.strip())


def _robot_spec(robot_id: str, base_mode: str):
    for case in iter_robot_cases(MANIFEST_PATH, base_mode=base_mode):
        if case["spec"].robot_id == robot_id:
            return case["spec"]
    pytest.skip(f"{robot_id}-{base_mode} not in manifest")


def _samples(project_model):
    return _build_cuda_samples(project_model, random_count=3, include_corner_samples=True)


def _torque_driven(project_model, sample):
    """The sample with its third vector replaced by the torque that produces its qdd.

    ``DynamicsSample.qdd`` is an acceleration. Fed in directly as the control torque,
    a torque of up to 50 on a light distal link gives a first-stage acceleration near
    1e5, and a dt=0.1 explicit step then diverges through its stages (G1 RK4 at
    high_acceleration: stage-4 qdd ~2e22, x_kp1 ~4e20). No float32 kernel can track
    the float64 reference through that: relative noise of one float32 ulp on each
    forward-dynamics evaluation already moves the result past rtol, so the comparison
    measured the step's conditioning rather than the kernel. u = ID(q, qd, qdd) makes
    the first-stage acceleration exactly the sample's qdd, so "high_acceleration"
    means 50 rad/s^2 as intended. A CPU noise model then keeps every value cell
    within float32 reach; a few dt=0.1 RK4 gradient cells on floating robots stay
    ill-conditioned (test/test_integrator_sample_conditioning.py covers values).
    """
    u = np.asarray(
        project_model.inverse_dynamics(sample.q, sample.qd, sample.qdd), dtype=np.float64,
    ).reshape(-1)
    return dataclasses.replace(sample, qdd=u)


# Floating mimic cells (fr3, h1_2): an entry that misses the scaled check may pass on
# the full-matrix norm instead. Audit 2026-09-30 with every sample and dt, gradients
# built on both robots: h1_2-floating passes entrywise everywhere (worst 0.10 of the
# allowance, RK4 at dt=0.1 included); fr3-floating misses single entries by up to
# 1.65x at high_acceleration, dt=0.1, with worst norm_rel 7.4e-4 -- the same float32
# floating-Minv rounding as the FD-gradient guards in cuda_harness. The old 1e-2
# guard, the value-only h1_2 cell and the zero/conservative, dt<=0.01 scopes are gone.
_FLOATING_MIMIC_NORM_RTOL = 3e-3

# Non-mimic floating robots in the harness's float32 floating FD-gradient class
# (cuda_harness.CUDA_ROBOT_ALGORITHM_TOLERANCES: float32 rounding through the
# floating Minv, cond(M) 3e4 to 6e4, exact in an fp64 build). RK4 at dt=0.1
# composes four FD-gradient evaluations, so the class reaches the integrator
# gradient. Each bound comes from the suite's fp32 noise model (7.z31), not from
# the failing diff: the harness-measured class noise (norm_rel on
# forward_dynamics_gradient_q, 2e-4 on the gradient_qd and Minv blocks, 1e-6 per
# forward-dynamics value) is injected into every evaluation of the fp64 reference
# and the bound is the spread's max norm_rel over 200 trials at the cell's worst
# sample, rounded up. Add a robot only with its own measurement.
#   rizon4-floating (2026-10-16, both tiers, RK4 dAB at dt=0.1, class noise 1.6e-3).
#   high_acceleration (cond(M) 2.9e4): the model gives norm_rel median 1.5e-3,
#   max 2.2e-3 and a median of 11 entries past the entrywise check per trial; the
#   kernel missed 2 of 1014 entries by at most 1.49x the allowance (max rel 5.1e-3,
#   1.3 sigma of the model's per-entry spread), norm_rel 7.8e-4. energetic_random_1
#   (cond(M) 3.1e4, the cell's worst): the model gives norm_rel median 4.0e-3, max
#   5.8e-3 and a median of 40 entries past the check; the kernel missed 4 entries by
#   at most 3.93x (max rel 5.0e-3, 0.5 to 1.4 sigma), norm_rel 2.06e-3. With only
#   the strict 2e-4 gradient noise the model's norm_rel stays at or below 7.6e-4 on
#   both samples, so the deviation is the floating-Minv class and nothing else.
#   Bound 6e-3 = the model's max at the worst sample; the kernel sits at a third of it.
#   gen3 (2026-10-16, the next member of the class: harness norm_rel 1.3e-3 on
#   forward_dynamics_gradient_q, cond(M) 5.9e4 to 6.1e4 floating): the receipt's full
#   pass missed rk4 dAB @ high_velocity dt=0.1 at both tiers (16 of 1014 entries, max
#   abs 413 at scale 1.2e5). The same model with grad_q 1.3e-3 and grad_qd/Minv 2.9e-4
#   (200 trials) gives norm_rel max 7.8e-3 at high_velocity, 6.1e-3 at
#   energetic_random_1, 4.6e-3 at high_acceleration. Bound 8e-3 = the model's max.
#   gen3, re-measured 2026-11-20 (bound 8e-3 to 2e-2, maintainer ruling). The model
#   above was too narrow. Measured on the RTX 5090 at the four RK4 stage states: the
#   float32 Minv and inverse dynamics gradient agree with the reference to 1e-7, but the
#   forward dynamics value is off by 2e-6 to 5e-4, because |qdd| is 1e3 to 3e4 times
#   smaller than |Minv| |u - c| in the product that forms it. The gradient in q is
#   formed at that qdd, and its error (up to 9e-3 at one stage) is reproduced by the
#   qdd error alone. How the transforms round therefore moves the cell: 15 kernels
#   that differ in a few transform assignments (literal times variable computed in
#   double or in float) give norm_rel 1.3e-3 to 7.8e-3 at high_velocity and 4.7e-4 to
#   1.16e-2 at energetic_random_1, always in the next-velocity rows and q columns.
#   Bound 2e-2 = 1.7 times the largest value seen on a real kernel. Removing the
#   error needs a refinement of qdd (one more inverse dynamics pass per evaluation),
#   which was ruled too slow for a float32 library; an fp64 build is exact. Not a
#   noise-model bound: if a kernel exceeds it, measure the stages again first.
#   g1 (2026-10-20, the Jetson AGX Orin sm_87 receipt at 9071c0a and again at main
#   47dd900: rk4 dAB @ high_velocity_accel dt=0.1 missed 2 of 7350 entries at both
#   tiers and both thread counts, worst 1.48x the allowance, norm_rel 1.45e-3; the
#   RTX 5090 passes the same cell entrywise at norm_rel 4.06e-4). The class noise
#   was measured where the cell spends it: the forward_dynamics_gradient kernel at
#   the four RK4 stage states of that sample (|qd| peaks at 567 by stage 3, cond(M)
#   1.4e5 to 1.6e5). Stages 0 to 2 and every gradient_qd block are bit-identical on
#   the two GPUs (norm_rel 3e-6 to 3e-5); the stage-3 gradient_q block alone is
#   3.77e-4 on sm_120 and 1.15e-3 on sm_87, the same float32 floating-Minv class
#   rounded differently by the sm_87 code. The model with grad_q 1.15e-3 and
#   grad_qd/Minv 2e-4 at every stage (200 trials) gives norm_rel max 1.33e-3 at
#   high_velocity_accel, 1.56e-3 at high_velocity, 1.77e-3 at energetic_random_1
#   and 2.21e-3 at high_acceleration, with up to 48 entries past the entrywise
#   check per trial; with the sm_120 class (4.5e-4) the max is 9.1e-4 and no
#   sample misses. Bound 2.5e-3 = the model's max at the worst sample, rounded up;
#   the sm_87 kernel sits at 0.58 of it, the sm_120 kernel at 0.16.
_FLOATING_FDGRAD_NORM_RTOL = {
    "rizon4": 6e-3,
    "gen3": 2e-2,
    "g1": 2.5e-3,
}


def _generate_header(project_model, build_dir: Path) -> Path:
    header = build_dir / "grid.cuh"
    codegen = GRiDCodeGenerator(
        project_model.robot,
        DEBUG_MODE=False,
        NEED_PRINT_MAT=False,
        FILE_NAMESPACE="grid",
    )
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        codegen.gen_all_code(output_path=str(header), codegen_profile="integrators")
    return header


def _compile_runner(build_dir: Path, tier: str | None = None, *, inspect_only=False):
    arch = _detect_cuda_arch()
    glass_inc = Path(__file__).resolve().parents[2] / "external" / "GLASS" / "include"
    flags = [*kernel_flags(), "-gencode", f"arch=compute_{arch},code=sm_{arch}"]
    # Tier override so the suite exercises the LITE/MINIMAL SPILL path (the
    # integrator gradient's FD-grad inner s_temp / s_D_qdd_stage band routes to
    # d_workspace / d_temp_spill) in addition to PERF. The math is tier-independent,
    # so a tier sweep must still match the reference. The default `tier` arg comes
    # from the parametrized `tier` fixture (TIER_SHARED + TIER_LITE); the legacy
    # GRID_CUDA_INTEGRATOR_TIER env still overrides it for ad-hoc single-tier runs.
    tier = os.environ.get("GRID_CUDA_INTEGRATOR_TIER", tier)
    if tier and tier != "TIER_SHARED":
        if tier not in ("TIER_SHARED", "TIER_LITE", "TIER_MINIMAL"):
            pytest.fail("GRID_CUDA_INTEGRATOR_TIER must be TIER_SHARED, TIER_LITE, or TIER_MINIMAL.")
        flags.append(f"-DGRID_DEFAULT_RESOURCE_TIER={tier}")
    return cached_nvcc_executable(
        [RUNNER_SOURCE, build_dir / "grid.cuh"], flags,
        exe_name="cuda_integrator_smoke_runner.exe", fallback_dir=build_dir,
        include_dirs=[glass_inc], what="CUDA integrator smoke runner",
        inspect_only=inspect_only,
    )


def _build_case(project_model, tmp_path, label, tier=None, *, inspect_only=False):
    build_dir = tmp_path / label
    build_dir.mkdir()
    _generate_header(project_model, build_dir)
    return _compile_runner(build_dir, tier=tier, inspect_only=inspect_only)


def _sample_stdin_with_dt(sample, dt: float) -> str:
    base = _sample_to_stdin(sample)
    return base + f" {dt}\n"


def _assert_close_scaled(actual, expected, rtol, atol, err_msg, norm_rtol=None):
    """assert_allclose with the absolute floor raised to rtol*max|expected|.

    A structurally-zero entry (e.g. a coupling term that vanishes at this
    operating point) carries float32 round-off ~ rtol*scale; comparing it with
    a fixed tiny atol trips at high velocity/dt even though the kernel is
    correct. Flooring atol at the array's overall scale lets "small relative to
    the matrix" count as close, while a genuine error stays O(scale) and fails.
    With norm_rtol, an entrywise miss still passes when
    ||actual - expected|| <= norm_rtol * ||expected|| (the flagship harness's
    norm-guard semantics)."""
    actual, expected_arr = _finite_comparison_arrays(actual, expected, err_msg)
    scale = float(np.max(np.abs(expected_arr))) if expected_arr.size else 0.0
    try:
        np.testing.assert_allclose(
            actual, expected_arr, rtol=rtol, atol=max(atol, rtol * scale), err_msg=err_msg,
        )
    except AssertionError:
        if norm_rtol is None:
            raise
        diff = np.linalg.norm((actual - expected_arr).reshape(-1))
        rel = diff / max(float(np.linalg.norm(expected_arr.reshape(-1))), 1e-300)
        if not rel <= norm_rtol:
            raise AssertionError(f"{err_msg}: entrywise miss and norm-relative error {rel:.3e} > {norm_rtol:.3e}")


def _base_modes() -> tuple[str, ...]:
    return _comma_separated_env("GRID_CUDA_INTEGRATOR_BASE_MODES", "fixed,floating")


def _tiers() -> tuple[str, ...]:
    """Resource tiers to compile+run each cell at. Defaults to PERF (TIER_SHARED)
    AND a spilled tier (TIER_LITE) so the big-robot SPILL path (FD-grad inner
    s_temp / s_D_qdd_stage -> d_workspace / d_temp_spill) is exercised, not just
    the all-in-smem PERF arena. Override with GRID_CUDA_INTEGRATOR_TIERS."""
    return _comma_separated_env("GRID_CUDA_INTEGRATOR_TIERS", "TIER_SHARED,TIER_LITE")


def _robot_has_mimic(project_model) -> bool:
    return any(
        getattr(j, "is_mimic", False)
        for j in project_model.robot.get_joints_ordered_by_id()
    )


@pytest.mark.cuda_equivalence
@pytest.mark.developer_only
@pytest.mark.robot_smoke
@pytest.mark.parametrize("tier", _tiers())
@pytest.mark.parametrize("base_mode", _base_modes())
@pytest.mark.parametrize(
    "robot_id",
    _robot_ids(),
    ids=lambda robot_id: f"{robot_id}-integrator",
)
def test_cuda_integrator_matches_python_reference(tmp_path, robot_id, base_mode, tier):
    """CUDA integrator kernels must match the Python reference composed via FD + Minv.

    Both fixed- and floating-base exercise value + gradient + both-at-once for
    all six integrators (including single-stage constant acceleration), at PERF
    (TIER_SHARED) AND at a spilled tier (TIER_LITE) so the big-robot (g1/h1_2)
    resource-tier SPILL path (FD-grad inner s_temp / s_D_qdd_stage band -> global
    d_workspace / d_temp_spill) is covered, not just the all-in-smem PERF arena.
    """
    spec = _robot_spec(robot_id, base_mode)
    try:
        resolved = resolve_robot_spec(spec)
    except RuntimeError as exc:
        pytest.skip(
            f"Could not resolve manifest {spec.robot_id}. Run ./install/developer_install.sh "
            f"before executing CUDA equivalence tests. Resolution error: {exc}"
        )
    project_model = build_project_adapter(spec, resolved, base_mode=base_mode)
    floating_mimic = _robot_has_mimic(project_model) and base_mode == "floating"
    norm_rtol = None
    if floating_mimic:
        norm_rtol = _FLOATING_MIMIC_NORM_RTOL
    elif base_mode == "floating":
        norm_rtol = _FLOATING_FDGRAD_NORM_RTOL.get(robot_id)
    label = f"{robot_id}_{base_mode}_{tier}_cuda_integrator"
    executable, compile_cmd = _build_case(project_model, tmp_path, label, tier=tier)
    samples = [_torque_driven(project_model, s) for s in _samples(project_model)]
    dts = _dts()
    nv = project_model.nv
    nq = project_model.nq

    rtol = 5e-4
    atol = 5e-4

    # Sweep block thread counts (one warp + multi-warp + a session-random count)
    # to catch thread-count-dependent races; the kernel is compiled once and the
    # thread count is passed to the runner via argv.
    # The reference does not depend on the block thread count, and for a
    # humanoid its gradient costs more than the kernel launch. Compute each
    # expected value once and compare every thread count against it.
    expected_values, expected_gradients = {}, {}

    def reference(cache, compute, sample, dt, integrator_type):
        key = (sample.name, dt, integrator_type)
        if key not in cache:
            # The third vector of each sample is the control torque u (see _torque_driven).
            cache[key] = compute(sample.q, sample.qd, sample.qdd, dt, integrator_type=integrator_type)
        return cache[key]

    assert len({sample.name for sample in samples}) == len(samples), "sample names must be distinct"
    cases = [(dt, sample) for dt in dts for sample in samples]
    stdins = [_sample_stdin_with_dt(sample, dt) for dt, sample in cases]
    for num_threads in _thread_counts():
        outputs = _run_samples(executable, compile_cmd, stdins, num_threads=num_threads)
        _assert_order_independent(executable, compile_cmd, stdins, outputs, num_threads=num_threads)
        for (dt, sample), actual in zip(cases, outputs):
            # The runner must answer the sample it was sent, in order.
            np.testing.assert_allclose(
                np.asarray(actual["input_q"], dtype=np.float64).reshape(-1),
                np.asarray(sample.q, dtype=np.float32), rtol=0.0, atol=1e-5,
                err_msg=f"runner output is not for sample {sample.name}")
            assert abs(float(actual["input_dt"][0, 0]) - dt) <= 1e-6 * max(1.0, abs(dt))
            for prefix, integrator_type, has_gradient, fixed_base_only in _INTEGRATORS:
                # Retain the per-row scope flag for future restricted schemes.
                if fixed_base_only and base_mode != "fixed":
                    continue
                expected_x_kp1 = reference(
                    expected_values, project_model.integrator, sample, dt, integrator_type)
                x_kp1_block = np.asarray(actual[prefix + "_x_kp1"], dtype=np.float64).reshape(-1)
                assert x_kp1_block.shape == (nq + nv,), (
                    f"{prefix} x_kp1 shape {x_kp1_block.shape} (expected {(nq + nv,)})"
                )
                _assert_close_scaled(
                    x_kp1_block, expected_x_kp1, rtol, atol, norm_rtol=norm_rtol,
                    err_msg=f"{robot_id}-{base_mode} {prefix} x_kp1 @ {sample.name} dt={dt} threads={num_threads}",
                )

                if not has_gradient:
                    continue

                expected_dAB = reference(
                    expected_gradients, project_model.integrator_gradient, sample, dt, integrator_type)
                dAB_block = np.asarray(actual[prefix + "_dAB"], dtype=np.float64)
                x_kp1_with_block = np.asarray(actual[prefix + "_x_kp1_with_dAB"], dtype=np.float64).reshape(-1)
                dAB_with_block = np.asarray(actual[prefix + "_dAB_with_x_kp1"], dtype=np.float64)

                assert dAB_block.shape == (2 * nv, 3 * nv), (
                    f"{prefix} dAB shape {dAB_block.shape} (expected {(2*nv, 3*nv)})"
                )

                _assert_close_scaled(
                    dAB_block, expected_dAB, rtol, atol, norm_rtol=norm_rtol,
                    err_msg=f"{robot_id}-{base_mode} {prefix} dAB @ {sample.name} dt={dt} threads={num_threads}",
                )
                _assert_close_scaled(
                    x_kp1_with_block, expected_x_kp1, rtol, atol, norm_rtol=norm_rtol,
                    err_msg=f"{robot_id}-{base_mode} {prefix} x_kp1_with_dAB @ {sample.name} dt={dt} threads={num_threads}",
                )
                _assert_close_scaled(
                    dAB_with_block, expected_dAB, rtol, atol, norm_rtol=norm_rtol,
                    err_msg=f"{robot_id}-{base_mode} {prefix} dAB_with_x_kp1 @ {sample.name} dt={dt} threads={num_threads}",
                )


def _num_bodies(project_model):
    r = project_model.robot
    for attr in ("get_num_bodies", "get_num_links"):
        if hasattr(r, attr):
            return int(getattr(r, attr)())
    return project_model.nv  # fixed-base non-mimic fallback (NUM_BODIES == NUM_VEL)


@pytest.mark.cuda_equivalence
@pytest.mark.developer_only
@pytest.mark.robot_smoke
def test_cuda_integrator_fext_matches_python_reference(tmp_path, monkeypatch):
    """Integrator with NONZERO external forces matches the Python reference.

    Gate for the f_ext threading through the integrator value + gradient: GRiD now
    passes d_f_ext into the integrator's FD inner (value) and the gradient's
    vaf/ID linearization, so a nonzero f_ext must shift x_kp1 AND [A|B] to match
    FD(q,qd,u, f_ext). The runner reads a body-major local-frame f_ext (opt-in via
    GRID_RUNNER_FEXT) into hd_data->d_f_ext; the host integrator wrapper reads it.

    Fixed-base iiwa14 (well-conditioned; also covers the new CONSTANT_ACCELERATION with
    f_ext). The no-fext path stays byte-identical (env unset) and is covered by
    test_cuda_integrator_matches_python_reference.
    """
    robot_id, base_mode = "iiwa14", "fixed"
    spec = _robot_spec(robot_id, base_mode)
    try:
        resolved = resolve_robot_spec(spec)
    except RuntimeError as exc:  # pragma: no cover - environment guard
        pytest.skip(f"Could not resolve manifest {spec.robot_id}: {exc}")
    project_model = build_project_adapter(spec, resolved, base_mode=base_mode)
    nq, nv = project_model.nq, project_model.nv
    nb = _num_bodies(project_model)

    executable, compile_cmd = _build_case(
        project_model, tmp_path, f"{robot_id}_{base_mode}_fext_cuda_integrator", tier="TIER_SHARED"
    )
    samples = [_torque_driven(project_model, s) for s in _samples(project_model)]
    dts = _dts()

    # Deterministic NONZERO body-major local-frame f_ext ([angular; linear] per body),
    # same convention the f_ext 3-way equivalence test uses.
    rng = np.random.default_rng(20260617)
    f_ext = [rng.uniform(-3.0, 3.0, size=6) for _ in range(nb)]
    f_ext_flat = np.concatenate(f_ext).astype(np.float64)
    f_ext_str = " ".join(repr(float(x)) for x in f_ext_flat) + "\n"

    monkeypatch.setenv("GRID_RUNNER_FEXT", "1")
    rtol = 5e-4
    atol = 5e-4

    cases = [(dt, sample) for dt in dts for sample in samples]
    stdins = [_sample_stdin_with_dt(sample, dt) + f_ext_str for dt, sample in cases]
    outputs = _run_samples(executable, compile_cmd, stdins)
    _assert_order_independent(executable, compile_cmd, stdins, outputs)
    for (dt, sample), actual in zip(cases, outputs):
            u = sample.qdd  # the control torque (see _torque_driven)
            # The runner must answer the sample it was sent, in order.
            np.testing.assert_allclose(
                np.asarray(actual["input_q"], dtype=np.float64).reshape(-1),
                np.asarray(sample.q, dtype=np.float32), rtol=0.0, atol=1e-5,
                err_msg=f"runner output is not for sample {sample.name}")
            assert abs(float(actual["input_dt"][0, 0]) - dt) <= 1e-6 * max(1.0, abs(dt))
            # The runner must have actually received the f_ext we fed it.
            echoed = np.asarray(actual["input_f_ext"], dtype=np.float64).reshape(-1)
            np.testing.assert_allclose(
                echoed, f_ext_flat, rtol=0.0, atol=1e-5,
                err_msg="runner did not receive the f_ext sent on stdin",
            )
            for prefix, integrator_type, has_gradient, fixed_base_only in _INTEGRATORS:
                if fixed_base_only and base_mode != "fixed":
                    continue
                exp_x = project_model.integrator(
                    sample.q, sample.qd, u, dt, integrator_type=integrator_type, f_ext=f_ext,
                )
                x_blk = np.asarray(actual[prefix + "_x_kp1"], dtype=np.float64).reshape(-1)
                assert x_blk.shape == (nq + nv,), f"{prefix} x_kp1 shape {x_blk.shape}"
                _assert_close_scaled(
                    x_blk, exp_x, rtol, atol,
                    err_msg=f"{robot_id}-{base_mode} fext {prefix} x_kp1 @ {sample.name} dt={dt}",
                )
                if not has_gradient:
                    continue
                exp_dAB = project_model.integrator_gradient(
                    sample.q, sample.qd, u, dt, integrator_type=integrator_type, f_ext=f_ext,
                )
                dAB_blk = np.asarray(actual[prefix + "_dAB"], dtype=np.float64)
                assert dAB_blk.shape == (2 * nv, 3 * nv), f"{prefix} dAB shape {dAB_blk.shape}"
                _assert_close_scaled(
                    dAB_blk, exp_dAB, rtol, atol,
                    err_msg=f"{robot_id}-{base_mode} fext {prefix} dAB @ {sample.name} dt={dt}",
                )
