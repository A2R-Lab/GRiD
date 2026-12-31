"""``target_jid`` and ``reference_frame`` are checked before anything is launched.

The frame methods index per-joint tables in the kernel with ``target_jid``. The
native C entry once refused only ids from the configuration width upward, which
is not the joint count on a floating base, and the JAX and PyTorch operators call
the kernel with no check at all: an id past the last joint returned zeros or
read outside the kernel's memory. Every backend now raises ``ValueError``
first.

CPU only, and on purpose: an out-of-range launch can fault the GPU for every
process on it. The handle classes are real. The native runner (NumPy), the FFI
plumbing (JAX) and the operator table (PyTorch) are stand-ins that record
whether a native call was reached and with which frame arguments.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import grid_rbd
from grid_rbd._compile import generate_grid_cuh
from grid_rbd.jax import JaxRobotHandle
from grid_rbd.torch import TorchRobotHandle

# method -> number of state arguments
FRAME_METHODS = {"frame_jacobian": 1, "frame_jacobian_dot": 2, "frame_velocity": 2, "frame_acceleration": 3,
                 "frame_velocity_gradient": 2, "frame_acceleration_gradient": 3}
BACKENDS = ["numpy", "jax", "torch"]
ROBOTS = {"iiwa14": False, "go2": True}        # model -> floating base


@pytest.fixture(scope="module")
def metadata(tmp_path_factory):
    out = {}
    for model, floating in ROBOTS.items():
        header = tmp_path_factory.mktemp(model) / "grid.cuh"
        out[model] = generate_grid_cuh(Path(grid_rbd.example_urdf(model)),
                                       {"floating_base": floating, "cuda_arch": 120,
                                        "algorithm_list": ["frame_jacobian"]}, header)
    return out


class _Recorder:
    """Stands in for a native call: records the frame arguments it was given."""

    def __init__(self):
        self.calls = []

    def native(self, key):
        def call(*arguments, **attributes):
            if attributes:                                   # JAX: FFI attributes
                frame = (int(attributes["target_jid"]), int(attributes["reference_frame"]))
            else:                                            # NumPy and PyTorch: trailing integers
                frame = tuple(int(a) for a in arguments[-2:])
            self.calls.append((key, *frame))
            return np.zeros((1, 1), dtype=np.float32)
        return call


def _handle(backend, meta, recorder):
    if backend == "torch":
        pytest.importorskip("torch")
    sizes = {key: meta[key] for key in ("num_joints", "num_vel", "num_ees", "num_bodies")}
    base = object.__new__(grid_rbd.RobotHandle)
    base._meta, base._dt, base._output_convention = meta, np.float32, "pinocchio"
    base._runner = SimpleNamespace(**sizes, **{key: recorder.native(key) for key in FRAME_METHODS})
    base._shape_out = lambda key, raw, **_: raw
    if backend == "numpy":
        return base
    handle = object.__new__(JaxRobotHandle if backend == "jax" else TorchRobotHandle)
    handle._base, handle._output_convention = base, "pinocchio"
    handle._shape_out = lambda key, raw, **_: raw
    if backend == "jax":
        handle._np_dt = np.float32
        handle._mt = lambda convention, key, symbol: key
        handle._prep_2d = lambda key, *arrays: arrays
        handle._out = lambda array, width: None
        handle._ffi = lambda target, out, **_: recorder.native(target)
    else:
        handle._op = lambda convention, key: recorder.native(key)
    return handle


def _call(handle, method, meta, **frame):
    q = np.zeros((1, meta["num_joints"]), dtype=np.float32)
    v = np.zeros((1, meta["num_vel"]), dtype=np.float32)
    return getattr(handle, method)(*([q] + [v] * (FRAME_METHODS[method] - 1)), **frame)


def _cases():
    return [pytest.param(backend, model, method, id=f"{backend}-{model}-{method}")
            for backend in BACKENDS for model in ROBOTS for method in FRAME_METHODS]


@pytest.mark.parametrize("backend,model,method", _cases())
def test_joint_id_outside_the_model_is_refused_before_any_launch(metadata, backend, model, method):
    meta = metadata[model]
    joints, nq = meta["num_bodies"], meta["num_joints"]
    assert joints == len(meta["joint_names"]) == {"iiwa14": 7, "go2": 13}[model]
    recorder = _Recorder()
    handle = _handle(backend, meta, recorder)
    # The first id past the last joint, the ids the native bound lets through on a
    # floating base (up to nq - 1), nq itself, and negative ids.
    for invalid in sorted({joints, nq - 1, nq, nq + 5, -1, -2} - set(range(joints))):
        with pytest.raises(ValueError) as refusal:
            _call(handle, method, meta, target_jid=invalid)
        message = str(refusal.value)
        assert "target_jid" in message and f"0 to {joints - 1}" in message and str(invalid) in message
    assert recorder.calls == []


@pytest.mark.parametrize("backend,model,method", _cases())
def test_valid_joint_ids_and_the_default_reach_the_kernel_unchanged(metadata, backend, model, method):
    meta = metadata[model]
    joints, leaf = meta["num_bodies"], meta["leaf_jids"][0]
    recorder = _Recorder()
    handle = _handle(backend, meta, recorder)
    for target in (0, joints - 1):
        _call(handle, method, meta, target_jid=target)
    _call(handle, method, meta)
    # NumPy leaves the defaults to the native launcher (-1); the frameworks resolve them here.
    default = (-1, -1) if backend == "numpy" else (leaf, 2)
    assert recorder.calls == [(method, 0, default[1]), (method, joints - 1, default[1]), (method, *default)]


@pytest.mark.parametrize("backend,model,method", _cases())
def test_reference_frame_is_checked(metadata, backend, model, method):
    meta = metadata[model]
    recorder = _Recorder()
    handle = _handle(backend, meta, recorder)
    for invalid in (3, -1, -2, "bogus"):
        with pytest.raises(ValueError, match="reference_frame"):
            _call(handle, method, meta, target_jid=0, reference_frame=invalid)
    assert recorder.calls == []
    for name, code in (("LOCAL", 0), ("world", 1), ("LOCAL_WORLD_ALIGNED", 2), (0, 0), (1, 1), (2, 2)):
        _call(handle, method, meta, target_jid=0, reference_frame=name)
        assert recorder.calls[-1] == (method, 0, code)
