"""CUDA equivalence test for the generated general-frame geometric Jacobian
family (E2): J, its time derivative Jdot, and the operational-space inertia
Lambda.

Validates against the RBDReference numpy oracle, which itself matches
pinocchio to ~1e-14:
  * grid::frame_jacobian_device      vs RBDReference.frame_jacobian
                                        (getFrameJacobian / getJointJacobian)
  * grid::frame_jacobian_dot_device  vs RBDReference.frame_jacobian_dot
                                        (computeJointJacobiansTimeVariation)
  * grid::osc_inertia_device         vs RBDReference.osc_inertia
                                        (inv(J Minv J^T))
for the three pinocchio reference frames (LOCAL / WORLD / LOCAL_WORLD_ALIGNED).

Lambda is self-contained: grid::osc_inertia_device composes Minv on device
(via minv_inner, F-region spilled to a shared s_F buffer) and densifies
the SYMMETRIC_UPPER output internally during the J*Minv*J^T contraction — the
runner feeds it q alone, no external Minv.

The CUDA path is float32, so the comparison uses a float32-scale tolerance like
the other CUDA smoke tests. Lambda, a float32 inverse, is held to the normwise
backward error at every sample and entrywise only below cond(A) 1e5 (see
check_osc_inertia; guide 7.z48). The frame target is the leaf joint id of each robot
(the project joint id passed straight through to the device as target_jid; the
numpy oracle is queried by the same joint's name).

Robots: every manifest robot on both bases (widened 2026-10-15; narrow with
GRID_CUDA_FRAME_JAC_ROBOTS="iiwa14:fixed,go2:floating,fr3:fixed").

fr3 (mimic) now exercises Lambda too: osc_inertia composes Minv on device via
minv_inner -> crba_inner -> invert (== RBDReference.minv's mimic fast
path inv(CRBA(q))), matching the numpy oracle to float32 on both bases x all 3
reference frames.

fr3 is a MIMIC robot (fr3_finger_joint2 mimics fr3_finger_joint1, multiplier 1.0,
sharing one velocity coordinate). It exercises the geometric-Jacobian mimic fold:
each chain joint accumulates its column contribution scaled by its mimic
multiplier onto the shared reduced v-slot (mirrors the ee_pose_gradient Step 3b
alpha-accumulate and RBDReference.frame_jacobian's `scale = mimic_scale(j)`).
"""

from __future__ import annotations

import os
import numpy as np
import pytest
from test.cuda_equivalents.model_codegen import project_from_source
from test.cuda_equivalents.cuda_harness import _build_cuda_samples, _parse_runner_output, _run_runner
from RBDReference.tests import MANIFEST_PATH
from RBDReference.tests.model_sources import iter_robot_cases, resolve_robot_spec
from test.cuda_equivalents.osc_inertia_checks import (
    OSC_INERTIA_ENTRYWISE_COND,
    OSC_INERTIA_BACKWARD_TOL,
    OSC_INERTIA_FLOAT32_SINGULAR_COND,
    check_osc_inertia,
    osc_inertia_summary,
)
from test.cuda_equivalents.frame_jacobian_runner import (
    RUNNER_SOURCE,
    _ALGO_KEYS,
    _generate_header,
    _compile_runner,
    _stdin,
)


# (J block, Jdot block, Lambda block, pinocchio reference frame).
_REF_FRAMES = (
    ("J_local", "Jd_local", "L_local", "LOCAL"),
    ("J_world", "Jd_world", "L_world", "WORLD"),
    ("J_lwa", "Jd_lwa", "L_lwa", "LOCAL_WORLD_ALIGNED"),
)
_ALL_ROBOTS = ("iiwa14", "go2", "g1", "h1_2", "fr3", "rizon4", "gen3", "fetch", "baxter")
_DEFAULT_ROBOTS = ",".join(f"{r}:{b}" for b in ("fixed", "floating") for r in _ALL_ROBOTS)


def _robot_modes():
    raw = os.environ.get("GRID_CUDA_FRAME_JAC_ROBOTS", _DEFAULT_ROBOTS)
    out = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        rid, _, mode = tok.partition(":")
        out.append((rid.strip(), (mode.strip() or "fixed")))
    return out


def _robot_spec(robot_id, base_mode):
    for case in iter_robot_cases(MANIFEST_PATH, base_mode=base_mode):
        if case["spec"].robot_id == robot_id:
            return case["spec"]
    pytest.skip(f"{robot_id}-{base_mode} not in manifest")


@pytest.mark.cuda_equivalence
@pytest.mark.developer_only
@pytest.mark.robot_smoke
@pytest.mark.parametrize(("robot_id", "base_mode"), _robot_modes(),
                         ids=lambda v: v if isinstance(v, str) else None)
def test_cuda_frame_jacobian_matches_reference(tmp_path, robot_id, base_mode):
    spec = _robot_spec(robot_id, base_mode)
    try:
        resolved = resolve_robot_spec(spec)
    except RuntimeError as exc:
        pytest.skip(f"Could not resolve manifest {spec.robot_id}: {exc}")
    project_model = project_from_source(spec, resolved, base_mode=base_mode)
    build_dir = tmp_path / f"{robot_id}_{base_mode}_frame_jac"
    build_dir.mkdir()
    _generate_header(project_model, build_dir)
    executable, cmd = _compile_runner(build_dir)

    robot = project_model.robot
    leaf_id = robot.get_leaf_nodes()[0]
    leaf_name = robot.get_joint_by_id(leaf_id).get_name()
    nv = project_model.nv

    samples = _build_cuda_samples(project_model, random_count=3, include_corner_samples=True)

    def close(actual, expected, msg, rtol=2e-3, atol=2e-3):
        expected = np.asarray(expected, dtype=np.float64)
        scale = float(np.max(np.abs(expected))) if expected.size else 0.0
        np.testing.assert_allclose(
            np.asarray(actual, dtype=np.float64), expected,
            rtol=rtol, atol=max(atol, rtol * scale), err_msg=msg,
        )

    lambda_records = []
    for sample in samples:
        q = np.asarray(sample.q, np.float64)
        qd = np.asarray(sample.qd, np.float64)
        out = _parse_runner_output(_run_runner(executable, _stdin(leaf_id, q, qd), cmd))
        minv_ref = np.asarray(project_model.minv(q), dtype=np.float64)
        for jblk, dblk, lblk, ref_frame in _REF_FRAMES:
            tag = f"{robot_id}-{base_mode} @ {sample.name} {ref_frame}"
            # J: analytic vs analytic (tight).
            J_ref = np.asarray(
                project_model.frame_jacobian(q, leaf_name, ref_frame), dtype=np.float64)
            close(out[jblk].reshape(6, nv, order="F"), J_ref, f"J {tag}")
            # Jdot: both sides are finite differences of the same analytic J
            # (numpy oracle h=1e-6, device h=1e-4) -> looser float32-FD tolerance.
            Jd_ref = np.asarray(
                project_model.frame_jacobian_dot(q, qd, leaf_name, ref_frame),
                dtype=np.float64)
            close(out[dblk].reshape(6, nv, order="F"), Jd_ref, f"Jdot {tag}",
                  rtol=5e-2, atol=5e-2)
            # Lambda = (J Minv J^T)^-1: 6x6. Emitted for mimic robots too
            # (e.g. fr3): osc_inertia composes Minv on device via
            # minv_inner -> crba_inner -> invert, which the fr3-fixed CUDA
            # crba/minv equivalence already proves correct. The L_* keys are
            # absent only if osc_inertia was not selected at all (then skip).
            if lblk not in out:
                continue
            # Every sample is checked, singular corners included; see
            # check_osc_inertia for the two-tier basis.
            lambda_records.append(check_osc_inertia(
                out[lblk].reshape(6, 6, order="F"), J_ref @ minv_ref @ J_ref.T,
                lambda: project_model.osc_inertia(q, leaf_name, ref_frame),
                tag))
    print(osc_inertia_summary(f"{robot_id}-{base_mode}", lambda_records))
