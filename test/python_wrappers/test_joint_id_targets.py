"""Every joint of a robot with mimic joints can be named as the frame target, on NumPy, JAX and PyTorch.

A mimic joint has an id and no coordinate of its own, so on these robots the last ids
are at or above the configuration width nq. The native NumPy entries refused them.

The refusal of an id outside the robot is tested with every device path replaced by a
function that raises: no such id can reach the GPU here, whatever the handles do. The
native check itself is run as host code in test/test_joint_id_bound.py.

Run with:
    pytest test/python_wrappers/test_joint_id_targets.py -m python_wrappers -v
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
from grid_assets import robot_urdf  # noqa: E402

if shutil.which("nvcc") is None:
    pytest.skip("nvcc not on PATH; grid-rbd register_robot requires it", allow_module_level=True)

pytestmark = pytest.mark.python_wrappers

# model -> (floating base, nq, joints)
ROBOTS = {"revolute_mimic_fixed_tool": (False, 1, 2), "fr3": (False, 8, 9), "h1_2": (True, 46, 52)}
# method -> number of state arguments
FRAME_METHODS = {"frame_jacobian": 1, "frame_jacobian_dot": 2, "frame_velocity": 2, "frame_acceleration": 3,
                 "frame_velocity_gradient": 2, "frame_acceleration_gradient": 3}
RUNTIME_METHODS = ["end_effector_pose_runtime", "end_effector_pose_gradient_runtime"]
REFERENCE_FRAMES = ["LOCAL", "WORLD", "LOCAL_WORLD_ALIGNED"]
BACKENDS = ["numpy", "jax", "torch"]
BATCH = 3
TOL = 5e-3        # float32 kernel against the float64 reference, of the larger of 1 and the largest entry


def _name(model):
    return f"joint_id_targets_{model}_pytest"


@pytest.fixture(scope="module", params=list(ROBOTS))
def robot(request):
    model = request.param
    floating, nq, joints = ROBOTS[model]
    handle = grid_rbd.register_robot(_name(model), str(robot_urdf(model)), floating_base=floating, max_batch_size=4,
                                     algorithm_list=[*FRAME_METHODS, *RUNTIME_METHODS])
    assert (handle.nq, handle.nb, len(handle._meta["joint_names"])) == (nq, joints, joints)
    from RBDReference import RBDReference
    from URDFParser import URDFParser
    reference = RBDReference(URDFParser().parse(str(robot_urdf(model)), floating_base=floating))
    rng = np.random.default_rng(9)
    state = [rng.uniform(-0.6, 0.6, (BATCH, width)) for width in (handle.nq, handle.nv, handle.nv)]
    if floating:
        state[0][:, 3:7] /= np.linalg.norm(state[0][:, 3:7], axis=1, keepdims=True)
    return model, handle, reference, [x.astype(np.float32) for x in state]


def _backend(model, backend):
    """A handle of the backend, its input conversion and its output conversion."""
    if backend == "numpy":
        return grid_rbd.get_robot(_name(model)), np.asarray, np.asarray
    if backend == "jax":
        jnp = pytest.importorskip("jax.numpy")
        return grid_rbd.get_robot(_name(model), backend="jax"), jnp.asarray, np.asarray
    torch = pytest.importorskip("torch")
    return (grid_rbd.get_robot(_name(model), backend="torch"), lambda x: torch.as_tensor(x, device="cuda"),
            lambda x: x.detach().cpu().numpy())


def _oracle(reference, method, name, frame, sample):
    if method == "frame_velocity_gradient":
        return np.hstack(reference.frame_velocity_derivatives(*sample[:2], name, frame))
    if method == "frame_acceleration_gradient":
        return np.hstack(reference.frame_acceleration_derivatives(*sample, name, frame)[1:])
    return getattr(reference, method)(*sample[:FRAME_METHODS[method]], name, frame)


@pytest.mark.parametrize("method", FRAME_METHODS)
def test_every_joint_gives_the_same_result_on_the_three_backends(robot, method):
    model, handle, reference, state = robot
    inputs = state[:FRAME_METHODS[method]]
    names = handle._meta["joint_names"]
    results = {}
    for backend in BACKENDS:
        other, to_device, to_host = _backend(model, backend)
        operands = [to_device(x) for x in inputs]
        results[backend] = {(target, frame): to_host(getattr(other, method)(*operands, target_jid=target,
                                                                           reference_frame=frame))
                            for target in range(handle.nb) for frame in REFERENCE_FRAMES}
        default = to_host(getattr(other, method)(*operands))
        assert np.array_equal(default, results[backend][handle._meta["leaf_jids"][0], "LOCAL_WORLD_ALIGNED"])
    for (target, frame), value in results["numpy"].items():
        assert np.array_equal(value, results["jax"][target, frame]), (target, frame)
        assert np.array_equal(value, results["torch"][target, frame]), (target, frame)
        expected = np.stack([np.asarray(_oracle(reference, method, names[target], frame,
                                                [x[i].astype(np.float64) for x in state])).reshape(value.shape[1:])
                             for i in range(BATCH)])
        assert np.abs(value - expected).max() <= TOL * max(1.0, np.abs(expected).max()), (target, frame)


@pytest.mark.parametrize("backend", ["numpy"])
@pytest.mark.parametrize("method", RUNTIME_METHODS)
def test_every_joint_can_be_a_runtime_end_effector(robot, method, backend):
    model, handle, reference, state = robot
    names = handle._meta["joint_names"]
    other, to_device, to_host = _backend(model, backend)
    values = to_host(getattr(other, method)(to_device(state[0]), names))
    oracle = getattr(reference, method.removesuffix("_runtime"))
    for i in range(BATCH):
        expected = np.stack([np.asarray(x).reshape(values.shape[2:])
                             for x in oracle(state[0][i].astype(np.float64), names)])
        difference = values[i] - expected
        if method == "end_effector_pose_runtime":           # angles: the same turn may be written 2 pi apart
            difference[:, 3:] = (difference[:, 3:] + np.pi) % (2 * np.pi) - np.pi
        assert np.abs(difference).max() <= TOL * max(1.0, np.abs(expected).max())


class _NoLaunch:
    """The metadata of a runner; any native method raises instead of launching."""

    def __init__(self, runner):
        self._runner = runner

    def __getattr__(self, name):
        value = getattr(self._runner, name)
        if callable(value):
            return _launched
        return value


def _launched(*_, **__):
    raise AssertionError("an id outside the robot reached the device path")


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_first_id_on_each_side_is_refused_before_any_launch(robot, backend, monkeypatch):
    model, handle, _, state = robot
    other, to_device, _ = _backend(model, backend)
    base = other if backend == "numpy" else other._base
    monkeypatch.setattr(base, "_runner", _NoLaunch(base._runner))
    if backend == "jax":
        monkeypatch.setattr(other, "_ffi", _launched)
        monkeypatch.setattr(other, "_mt", _launched)
    elif backend == "torch":
        monkeypatch.setattr(other, "_op", _launched)
    for method, count in FRAME_METHODS.items():
        operands = [to_device(x) for x in state[:count]]
        with pytest.raises(AssertionError, match="device path"):          # the block is on the real path
            getattr(other, method)(*operands, target_jid=0)
        for target in (-1, handle.nb):
            with pytest.raises(ValueError, match=f"target_jid must be a joint id from 0 to {handle.nb - 1}"):
                getattr(other, method)(*operands, target_jid=target)
