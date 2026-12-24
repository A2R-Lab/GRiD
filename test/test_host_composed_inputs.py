"""Inputs of the methods a JAX or PyTorch handle composes on the host.

``link_wrench_to_xfrc``, ``f_ext_gradient`` and ``xfrc_gradient`` run through
the NumPy handle. Two inputs went wrong on the way:

* an extra leading axis on ``q`` was flattened into the batch without an error;
* ``point=`` given as a PyTorch CUDA tensor raised a bare ``TypeError``, because
  the NumPy handle builds its table with ``np.asarray``.

CPU only. The handle classes are real; the NumPy handle underneath records what
it is given. A CUDA tensor cannot exist here, so the second case uses a
stand-in that refuses ``np.asarray`` in the same way.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import grid_rbd

NQ, BODIES = 7, 7
METHODS = ["link_wrench_to_xfrc", "f_ext_gradient", "xfrc_gradient"]


class _RecordingBase:
    """Stands in for the NumPy handle: records the shape of ``q``."""
    num_bodies = BODIES

    def __init__(self):
        self.seen = []

    def _record(self, q, *arguments, **options):
        self.seen.append(np.asarray(q).shape)
        return np.zeros((np.asarray(q).shape[0], 1), dtype=np.float32)

    link_wrench_to_xfrc = f_ext_gradient = xfrc_gradient = _record


def _framework_handle(backend):
    module = pytest.importorskip(backend, reason=f"{backend} not installed")
    if backend == "jax":
        from grid_rbd.jax import JaxRobotHandle as handle_class
        to_array = module.numpy.asarray
    else:
        from grid_rbd.torch import TorchRobotHandle as handle_class
        to_array = module.as_tensor
    handle = object.__new__(handle_class)
    handle._base, handle._output_convention, handle._np_dt = _RecordingBase(), "pinocchio", np.float32
    return handle, to_array


def _call(handle, method, q, to_array):
    if method == "link_wrench_to_xfrc":
        return handle.link_wrench_to_xfrc(q, to_array(np.zeros((1, 6 * BODIES), dtype=np.float32)))
    return getattr(handle, method)(q)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_extra_leading_axis_on_q_is_refused(backend, method):
    handle, to_array = _framework_handle(backend)
    with pytest.raises(ValueError) as refusal:
        _call(handle, method, to_array(np.zeros((2, 3, NQ), dtype=np.float32)), to_array)
    message = str(refusal.value)
    assert method in message and f"(B, {NQ})" in message and "(2, 3, 7)" in message
    assert handle._base.seen == []
    # A batch and one sample reach the NumPy handle as rows, as before.
    _call(handle, method, to_array(np.zeros((3, NQ), dtype=np.float32)), to_array)
    _call(handle, method, to_array(np.zeros(NQ, dtype=np.float32)), to_array)
    assert handle._base.seen == [(3, NQ), (1, NQ)]


class _OnTheDevice:
    """Behaves like a PyTorch CUDA tensor where it matters here."""

    def __init__(self, values):
        self._values = values

    def __array__(self, *arguments, **options):
        raise TypeError("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor "
                        "to host memory first.")

    def detach(self):
        return self

    def cpu(self):
        return SimpleNamespace(numpy=lambda: self._values)


def test_point_given_as_a_device_tensor_becomes_the_same_table():
    handle = object.__new__(grid_rbd.RobotHandle)
    handle._runner = SimpleNamespace(num_bodies=BODIES)
    points = np.arange(3.0 * BODIES).reshape(BODIES, 3)
    expected = handle._point_table(points)
    assert np.array_equal(handle._point_table(_OnTheDevice(points)), expected)
    torch = pytest.importorskip("torch", reason="torch not installed")
    assert np.array_equal(handle._point_table(torch.as_tensor(points)), expected)
    assert np.array_equal(handle._point_table(torch.as_tensor(points).requires_grad_(True)), expected)
