"""The examples added in 0.7.6 run as written, and their closing checks can fail.

Each script under ``examples/python`` listed here is executed as its own
process from an empty directory and must exit zero: every one ends in an
assertion on a physical identity. The floating-base notebook is executed cell
by cell through the notebook lane (``pytest --nbval-lax`` under
``examples/notebooks/conftest.py``) in a fresh kernel.

Two controls show that the closing checks have teeth. They repeat the check on
the example's own build with one deliberate error and require the equality to
fail by a wide margin:

``contact``   the change in inverse dynamics under a foot force equals
              ``-J^T f``; with the sign swapped, or with a different force, it
              does not.
``MuJoCo``    ``robot.mujoco.forward_dynamics`` under ``xfrc_applied`` rows
              equals the standard call at the converted link-frame wrench; with
              the rows passed to the standard call unconverted, it does not.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.python_wrappers

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ["mujoco_convention.py", "joint_dynamics_and_armature.py", "mimic_and_ball_joints.py", "performance_knobs.py"]
NOTEBOOK = ROOT / "examples" / "notebooks" / "06_floating_base_contacts.ipynb"
FEET = ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_runs(script, tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "examples" / "python" / script)], cwd=tmp_path,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert ("max |" in result.stdout or "bit-identical" in result.stdout), result.stdout   # the closing check printed
    assert not any(tmp_path.iterdir()), "the script wrote into its working directory"


def test_notebook_runs_in_the_notebook_lane(tmp_path):
    """Every code cell of the notebook, in a fresh kernel. The lane's conftest
    turns a missing nvcc or grid_rbd into an error; a skip reported here is
    also a failure, because the notebook then did not run."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--nbval-lax", "-q", "-rs", "-p", "no:cacheprovider",
         f"--basetemp={tmp_path / 'lane'}", str(NOTEBOOK)],
        cwd=ROOT, text=True, capture_output=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert " passed" in result.stdout and "skipped" not in result.stdout and "failed" not in result.stdout, result.stdout


def test_contact_check_fails_for_a_wrong_sign_and_a_wrong_force():
    """The notebook's closing check on the notebook's build, then twice wrong."""
    import grid_rbd
    robot = grid_rbd.load_robot(grid_rbd.example_urdf("go2"), name="go2_four_contacts", floating_base=True, contact_frames=FEET)
    rng = np.random.default_rng(1)
    batch, foot = 4, 0
    q = np.zeros((batch, robot.nq), dtype=np.float32)
    q[:, :3] = [0.1, -0.2, 0.35]
    q[:, 3:7] = [0.1, -0.3, 0.3, 0.9]
    q[:, 7:] = rng.uniform(-0.4, 0.4, (batch, robot.nq - 7))
    qd, qdd = rng.uniform(-0.5, 0.5, (2, batch, robot.nv)).astype(np.float32)
    force = np.array([15.0, -10.0, 40.0], dtype=np.float32)
    f_c = np.zeros((batch, 6 * len(FEET)), dtype=np.float32)
    f_c[:, 6 * foot + 3:6 * foot + 6] = force
    change = (robot.inverse_dynamics(q, qd, qdd, f_ext=robot.contact_fext(q, f_c))
              - robot.inverse_dynamics(q, qd, qdd))
    frame = robot.contact_frames[foot]
    J = robot.end_effector_pose_gradient_runtime(q, robot.joint_names[frame["jid"]], [frame["offset"]])[:, 0, :3, :]
    scale = np.abs(change).max()
    assert scale > 1.0                                                      # the load matters
    assert np.abs(change + np.einsum("bij,i->bj", J, force)).max() < 1e-4 * scale
    # the sign swapped
    assert np.abs(change - np.einsum("bij,i->bj", J, force)).max() > 0.5 * scale
    # another force of the same size: two components exchanged
    assert np.abs(change + np.einsum("bij,i->bj", J, force[[1, 0, 2]])).max() > 0.1 * scale
    # the Jacobian of the foot's parent joint origin, not of the foot
    origin = robot.end_effector_pose_gradient_runtime(q, robot.joint_names[frame["jid"]])[:, 0, :3, :]
    assert np.abs(change + np.einsum("bij,i->bj", origin, force)).max() > 0.1 * scale
    robot.close()


def test_mujoco_comparison_fails_without_the_wrench_conversion():
    """The script's closing check on the script's build, then with the
    ``xfrc_applied`` rows handed to the standard interface as they are."""
    import grid_rbd
    from grid_rbd import conventions
    robot = grid_rbd.load_robot(grid_rbd.example_urdf("go2"), floating_base=True)
    rng = np.random.default_rng(2)
    qpos = np.zeros(robot.nq)
    qpos[:3] = [0.2, -0.1, 0.4]
    qpos[3:7] = [0.8, 0.2, -0.4, 0.4]
    qpos[7:] = rng.uniform(-0.5, 0.5, robot.nq - 7)
    qvel, qfrc = rng.uniform(-1.0, 1.0, (2, robot.nv))
    descriptor = robot.model_descriptor
    q = conventions.q_from_mujoco(qpos, descriptor=descriptor)
    v = conventions.v_from_mujoco(q, qvel, descriptor=descriptor)
    u = conventions.v_from_mujoco(q, qfrc, descriptor=descriptor)
    xfrc = np.zeros((1, robot.nb, 6))
    xfrc[0, robot.project_body_names().index("FR_calf"), :3] = [10.0, -5.0, 20.0]

    def to_mujoco(qdd):
        a = np.array(qdd[0], dtype=np.float64)
        a[:3] += np.cross(v[3:6], v[:3])
        return conventions.v_to_mujoco(q, a, descriptor=descriptor)

    qacc = robot.mujoco.forward_dynamics(qpos[None], qvel[None], qfrc[None], f_ext=xfrc)[0]
    free = robot.mujoco.forward_dynamics(qpos[None], qvel[None], qfrc[None])[0]
    tol = 1e-4 * np.abs(qacc).max()                                         # the script's tolerance
    assert np.abs(qacc - free).max() > 1.0                                  # the load matters
    converted = robot.forward_dynamics(q[None], v[None], u[None], f_ext=robot.xfrc_to_link_wrench(q[None], xfrc))
    assert np.abs(qacc - to_mujoco(converted)).max() < tol
    # the rows as they are: world axes read as link axes, force read as torque
    unconverted = robot.forward_dynamics(q[None], v[None], u[None], f_ext=xfrc)
    assert np.abs(qacc - to_mujoco(unconverted)).max() > 100 * tol
    # the acceleration left in standard coordinates
    assert np.abs(qacc - converted[0]).max() > 100 * tol
    robot.close()
