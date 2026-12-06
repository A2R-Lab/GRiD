"""CUDA equivalence for the inertial-parameter identification family on robots
with a SPHERICAL (ball) joint (2026-12-06 slice).

Covers `inverse_dynamics_regressor` (Y, tau = Y . pi), its state derivative
`inverse_dynamics_regressor_gradient` (dY/dq, dY/dqd in the tangent space) and
`forward_dynamics_parameter_gradient` (dqdd/dpi = -Minv . Y at the actual
acceleration), on a root ball joint (`spherical_arm`) and a ball joint in the
middle of a chain (`mixed_spherical_arm`: revolute, ball, revolute), where the
joints after the ball own velocity slots that differ from their body ids and
NUM_POS exceeds NUM_VEL on a fixed base.

A ball joint's motion subspace is the angular identity, so the regressor walk
projects the propagated force column onto the joint's three velocity slots by
plain row picks (the rule the inverse-dynamics bias extraction uses), the state
derivative reads the dense per-(body, direction) staging of the analytic
inverse-dynamics gradient, and the parameter gradient composes the reduced
mass-matrix inverse with that regressor.

Oracle: RBDReference (`inverse_dynamics_regressor`,
`inverse_dynamics_regressor_gradient`, `forward_dynamics_parameter_gradient`),
at a non-default gravity and, for the parameter gradient, with and without a
link-frame external wrench per body. Structural checks: Y . pi equals the
reference inverse dynamics and dY/dx . pi equals the reference inverse-dynamics
gradient. Compared in float and in double (the fp64 alpha tier), at thread
counts {1, 32, 256}.
"""
from grid_codegen.nvcc_flags import kernel_flags
import contextlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from URDFParser import URDFParser
from RBDReference import RBDReference
from grid_codegen import GRiDCodeGenerator
from test.cuda_equivalents.command_cache import cached_nvcc_run
from test.cuda_equivalents.cuda_harness import (
    _detect_cuda_arch,
    _parse_runner_output,
    GPU_UNAVAILABLE_PATTERNS,
)

pytestmark = [
    pytest.mark.cuda_equivalence,
    pytest.mark.developer_only,
    pytest.mark.robot_smoke,
]

RUNNER_SOURCE = Path(__file__).with_name("cuda_spherical_regressor_runner.cu")
FIXDIR = Path(__file__).resolve().parents[2] / "external" / "URDFParser" / "tests" / "fixtures"

ALGORITHMS = ["inverse_dynamics_regressor", "inverse_dynamics_regressor_gradient",
              "forward_dynamics_parameter_gradient"]
GRAVITY = -2.3
# (fixture, floating_base)
CASES = [
    ("spherical_arm.urdf", False),
    ("mixed_spherical_arm.urdf", False),
]


def _case_id(case):
    return case[0].split(".")[0] + ("-floating" if case[1] else "-fixed")


def _parse(name, floating):
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        return URDFParser().parse(str(FIXDIR / name), floating_base=floating)


def _generate_header(robot, build_dir):
    header = build_dir / "grid.cuh"
    codegen = GRiDCodeGenerator(
        robot, DEBUG_MODE=False, NEED_PRINT_MAT=True, FILE_NAMESPACE="grid"
    )
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        codegen.gen_all_code(
            include_homogenous_transforms=True,
            output_path=str(header),
            algorithm_list=ALGORITHMS,
            enable_mujoco_kernels=False,
        )
    return header


def _compile_runner(build_dir, floating, equiv_t):
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).exists():
        pytest.skip("nvcc not found; install CUDA Toolkit to run CUDA equivalence tests.")
    runner_copy = build_dir / RUNNER_SOURCE.name
    shutil.copyfile(RUNNER_SOURCE, runner_copy)
    arch = _detect_cuda_arch()
    exe = build_dir / f"cuda_spherical_regressor_runner_{equiv_t}.exe"
    cmd = [
        nvcc, *kernel_flags(),
        f"-DGRID_CUDA_FLOATING_BASE={1 if floating else 0}",
        "-DGRID_CUDA_LINALG_BACKEND=GRID_LINALG_GLASS",
        "-gencode", f"arch=compute_{arch},code=sm_{arch}",
        "-gencode", f"arch=compute_{arch},code=compute_{arch}",
        "-o", str(exe), str(runner_copy),
    ]
    result = cached_nvcc_run(cmd, cwd=build_dir, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.fail(
            "CUDA spherical regressor runner compilation failed.\n"
            f"Command: {' '.join(cmd)}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return exe


def _run(exe, nb, q, qd, qdd, u, f_ext, threads=32, equiv_t="float"):
    def row(v):
        return " ".join(f"{x:.17g}" for x in np.asarray(v, dtype=np.float64).reshape(-1))
    stdin = "\n".join([
        f"{GRAVITY:.17g} {0 if f_ext is None else 1}",
        row(q), row(qd), row(qdd), row(u),
        row(np.zeros(6 * nb) if f_ext is None else f_ext),
    ]) + "\n"
    env = dict(os.environ)
    env["GRID_EQUIV_T"] = equiv_t
    result = subprocess.run(
        [str(exe), str(threads)], input=stdin, cwd=exe.parent,
        capture_output=True, text=True, env=env,
    )
    combined = f"{result.stdout}\n{result.stderr}".lower()
    if result.returncode != 0:
        if any(p in combined for p in GPU_UNAVAILABLE_PATTERNS):
            pytest.skip("CUDA runtime unavailable.")
        pytest.fail(f"runner failed:\n{result.stdout}\n{result.stderr}")
    return _parse_runner_output(result.stdout)


def _random_q(robot, rng):
    """A valid configuration: every quaternion block (a ball joint's four
    coordinates, the last four of a free-flyer's seven) has unit norm."""
    q = rng.uniform(-1.0, 1.0, robot.get_num_pos())
    for jid in range(robot.get_num_bodies()):
        index = robot.get_joint_index_q(jid)
        if isinstance(index, (list, tuple)) and len(index) in (4, 7):
            quat = list(index)[-4:]
            q[quat] /= np.linalg.norm(q[quat])
    return q


def _pi(robot):
    """Stacked per-link parameters [m, m*c(3), Ixx, Ixy, Ixz, Iyy, Iyz, Izz] about
    the link-frame origin, read from each body's spatial inertia."""
    nb = robot.get_num_bodies()
    pi = np.zeros(10 * nb, dtype=np.float64)
    for b in range(nb):
        Ib = np.asarray(robot.get_Imat_by_id(b), dtype=np.float64)
        skew, I_O = Ib[:3, 3:6], Ib[:3, :3]
        pi[10 * b:10 * b + 10] = [
            Ib[5, 5], skew[2, 1], skew[0, 2], skew[1, 0],
            I_O[0, 0], I_O[0, 1], I_O[0, 2], I_O[1, 1], I_O[1, 2], I_O[2, 2],
        ]
    return pi


@pytest.fixture(scope="module", params=CASES, ids=_case_id)
def spherical_case(request, tmp_path_factory):
    fixture, floating = request.param
    robot = _parse(fixture, floating)
    assert robot is not None
    build_dir = tmp_path_factory.mktemp("sph_regressor_" + _case_id(request.param).replace("-", "_"))
    _generate_header(robot, build_dir)
    exes = {}

    def exe_for(equiv_t):
        if equiv_t not in exes:
            exes[equiv_t] = _compile_runner(build_dir, floating, equiv_t)
        return exes[equiv_t]

    return _case_id(request.param), robot, exe_for


def _close(label, got, expected, equiv_t):
    got = np.asarray(got, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    assert got.shape == expected.shape, (label, got.shape, expected.shape)
    err = float(np.max(np.abs(got - expected)))
    scale = max(1.0, float(np.max(np.abs(expected))))
    tol = 5e-3 * scale if equiv_t == "float" else 1e-9
    assert err < tol, f"{label} ({equiv_t}): max|d|={err:.3e} (tol {tol:.1e}, |ref|max {scale:.3e})"


# The double cell is the fp64 alpha tier: it carries fp64_alpha, stays outside the
# signed receipt by collection, and runs under make test-fp64.
@pytest.mark.parametrize("equiv_t", ["float", pytest.param("double", marks=pytest.mark.fp64_alpha)])
def test_spherical_regressor_family_matches_reference(spherical_case, equiv_t):
    name, robot, exe_for = spherical_case
    ref = RBDReference(robot)
    nq, nv, nb = robot.get_num_pos(), robot.get_num_vel(), robot.get_num_bodies()
    W = 10 * nb
    pi = _pi(robot)
    rng = np.random.default_rng(1206)

    for trial in range(3):
        q = _random_q(robot, rng)
        qd, qdd, u = rng.uniform(-1.0, 1.0, (3, nv))
        f_ext = rng.normal(size=(nb, 6))
        for load in (None, f_ext):
            tag = f"{name} trial {trial} {'f_ext' if load is not None else 'no load'}"
            out = _run(exe_for(equiv_t), nb, q, qd, qdd, u, load, threads=32, equiv_t=equiv_t)
            np.testing.assert_array_equal(out["regressor_config"][0, :3], [nq, nv, nb])

            Y = out["regressor"].reshape(nv, W)
            _close(tag + " Y", Y, ref.inverse_dynamics_regressor(q, qd, qdd, gravity=GRAVITY), equiv_t)
            _close(tag + " Y.pi vs inverse dynamics", Y @ pi,
                   np.asarray(ref.inverse_dynamics(q, qd, qdd, gravity=GRAVITY)[0]).reshape(-1), equiv_t)

            flat = out["regressor_gradient"].reshape(2 * nv * nv, W)
            dY_dq, dY_dqd = flat[: nv * nv].reshape(nv, nv, W), flat[nv * nv:].reshape(nv, nv, W)
            ref_dq, ref_dqd = ref.inverse_dynamics_regressor_gradient(q, qd, qdd, gravity=GRAVITY)
            _close(tag + " dY/dq", dY_dq, ref_dq, equiv_t)
            _close(tag + " dY/dqd", dY_dqd, ref_dqd, equiv_t)
            grad = np.asarray(ref.inverse_dynamics_gradient(q, qd, qdd, gravity=GRAVITY), dtype=np.float64)
            _close(tag + " dY/dq.pi vs inverse dynamics gradient",
                   np.stack([dY_dq[c] @ pi for c in range(nv)], axis=1), grad[:, :nv], equiv_t)
            _close(tag + " dY/dqd.pi vs inverse dynamics gradient",
                   np.stack([dY_dqd[c] @ pi for c in range(nv)], axis=1), grad[:, nv:], equiv_t)

            expected = ref.forward_dynamics_parameter_gradient(q, qd, u, gravity=GRAVITY, f_ext=load)
            _close(tag + " dqdd/dpi", out["forward_dynamics_parameter_gradient"].reshape(nv, W),
                   expected, equiv_t)
        # the wrench must reach the answer, or the loaded cell proves nothing
        unloaded = ref.forward_dynamics_parameter_gradient(q, qd, u, gravity=GRAVITY)
        assert float(np.max(np.abs(np.asarray(expected) - np.asarray(unloaded)))) > 1e-3


# Thread-count invariance is bitwise in both precisions: every output cell has one
# writer and the reductions run in a fixed order.
@pytest.mark.parametrize("equiv_t", ["float", pytest.param("double", marks=pytest.mark.fp64_alpha)])
def test_spherical_regressor_family_thread_invariance(spherical_case, equiv_t):
    name, robot, exe_for = spherical_case
    nv, nb = robot.get_num_vel(), robot.get_num_bodies()
    rng = np.random.default_rng(7)
    q = _random_q(robot, rng)
    qd, qdd, u = rng.uniform(-1.0, 1.0, (3, nv))
    f_ext = rng.normal(size=(nb, 6))
    baseline = None
    for threads in (1, 32, 256):
        out = _run(exe_for(equiv_t), nb, q, qd, qdd, u, f_ext, threads=threads, equiv_t=equiv_t)
        stacked = np.concatenate([out[key].reshape(-1) for key in (
            "regressor", "regressor_gradient", "forward_dynamics_parameter_gradient")])
        if baseline is None:
            baseline = stacked
        else:
            np.testing.assert_array_equal(
                stacked, baseline,
                err_msg=f"{name}: output differs at {threads} threads (thread-count variance)")
