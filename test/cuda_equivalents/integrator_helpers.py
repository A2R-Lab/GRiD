"""Integrator cases, sampling and comparison helpers."""
from __future__ import annotations

import contextlib
import dataclasses
import os
from pathlib import Path
import numpy as np
import pytest
from test.cuda_equivalents.model_codegen import generator_for
from test.cuda_equivalents.cuda_harness import _build_cuda_samples, _finite_comparison_arrays
from RBDReference.tests import MANIFEST_PATH
from RBDReference.tests.model_sources import iter_robot_cases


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


def _generate_header(project_model, build_dir: Path) -> Path:
    header = build_dir / "grid.cuh"
    codegen = generator_for(
        project_model.robot,
        DEBUG_MODE=False,
        NEED_PRINT_MAT=False,
        FILE_NAMESPACE="grid",
    )
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        codegen.gen_all_code(output_path=str(header), codegen_profile="integrators")
    return header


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
