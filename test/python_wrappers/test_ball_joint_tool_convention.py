"""``tool_fext`` reads the quaternion of a ball joint in the handle's convention.

Under ``output_convention="mujoco"`` every ball joint's quaternion is ``wxyz``,
on a fixed base too. ``tool_fext`` and ``contact_fext`` took no convention and
were left out of the boundary that reorders it, so they read ``wxyz`` as
``xyzw``. This runs a fixed-base arm with a ball joint in the middle of the
chain (revolute, ball, revolute) on NumPy, JAX and PyTorch.

Run with:
    pytest test/python_wrappers/test_ball_joint_tool_convention.py -m python_wrappers -v
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

grid_rbd = pytest.importorskip("grid_rbd", reason="grid-rbd not installed")
from grid_rbd import conventions  # noqa: E402

if shutil.which("nvcc") is None:
    pytest.skip("nvcc not on PATH; grid-rbd register_robot requires it", allow_module_level=True)

pytestmark = pytest.mark.python_wrappers

NAME = "ball_joint_tool_convention_pytest"
URDF = _REPO_ROOT / "external/URDFParser/tests/fixtures/mixed_spherical_arm.urdf"
TOOL = dict(joint="joint_3", offset=[0.0, 0.0, 0.1])
BATCH = 4


@pytest.fixture(scope="module")
def standard():
    return grid_rbd.register_robot(NAME, str(URDF), floating_base=False, max_batch_size=8, enable_tool=True,
                                   algorithm_list=["inverse_dynamics"])


@pytest.fixture(scope="module")
def state(standard):
    descriptor = standard.model_descriptor
    (ball,) = [joint for joint in descriptor["joints"] if joint["local_nq"] == 4]
    rng = np.random.default_rng(12)
    q = rng.uniform(-1.0, 1.0, (BATCH, standard.nq))
    start = ball["q_start"]
    q[:, start:start + 4] /= np.linalg.norm(q[:, start:start + 4], axis=1, keepdims=True)
    q = q.astype(np.float32)
    qpos = np.stack([conventions.q_to_mujoco(row, descriptor=descriptor) for row in q]).astype(np.float32)
    assert not np.array_equal(q, qpos)
    return dict(q=q, qpos=qpos, wrench=rng.uniform(-5.0, 5.0, (BATCH, 6)).astype(np.float32))


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_tool_fext_reads_the_ball_quaternion_in_the_handle_convention(standard, state, backend):
    if backend != "numpy":
        pytest.importorskip(backend)
    reference = np.asarray(standard.tool_fext(state["q"], state["wrench"], **TOOL))
    assert np.isfinite(reference).all() and np.abs(reference).max() > 0
    # Reading the MuJoCo order as the standard one is another answer: this is what went wrong.
    misread = np.asarray(standard.tool_fext(state["qpos"], state["wrench"], **TOOL))
    assert np.abs(misread - reference).max() > 1e-2 * np.abs(reference).max()

    # Under the convention the rows come back as xfrc_applied rows of the same load.
    expected = np.asarray(standard.link_wrench_to_xfrc(state["q"], reference)).reshape(BATCH, -1)
    mujoco = grid_rbd.get_robot(NAME, backend=backend)
    mujoco.output_convention = "mujoco"
    assert np.array_equal(np.asarray(mujoco.tool_fext(state["qpos"], state["wrench"], **TOOL)), expected)
    other = grid_rbd.get_robot(NAME, backend=backend)
    assert np.array_equal(np.asarray(other.tool_fext(state["qpos"], state["wrench"], _convention="mujoco", **TOOL)), expected)
    assert np.array_equal(np.asarray(mujoco.tool_fext(state["q"], state["wrench"], _convention="pinocchio", **TOOL)), reference)
    # Fed on with no other argument, the load gives the standard torque (fixed base: same coordinates).
    velocity = np.zeros((BATCH, standard.nv), dtype=np.float32)
    torque = np.asarray(standard.inverse_dynamics(state["q"], velocity, f_ext=reference))
    numpy_mujoco = grid_rbd.get_robot(NAME)
    numpy_mujoco.output_convention = "mujoco"
    fed = np.asarray(numpy_mujoco.inverse_dynamics(state["qpos"], velocity, f_ext=numpy_mujoco.tool_fext(
        state["qpos"], state["wrench"], **TOOL)))
    assert np.abs(fed - torque).max() <= 2e-4 * np.abs(torque).max()
