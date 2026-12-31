"""``params`` of the two ``*_wrt_params`` operators is checked for its shape.

The forward value does not depend on ``params``, so a wrong width or batch used
to return the value and leave the mismatch to a later gradient. JAX and PyTorch
now raise ``ValueError`` before the operator runs.

CPU only: real handle classes and input preparation, stand-in operators that
record whether they were reached.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import grid_rbd

NQ = NV = 7
BODIES = 7
BATCH = 3
WIDTH = 10 * BODIES
WRONG = {"short width": (BATCH, WIDTH - 1), "long width": (BATCH, WIDTH + 1), "short batch": (BATCH - 1, WIDTH),
         "extra axis": (BATCH, 1, WIDTH), "short shared vector": (WIDTH - 1,)}
# One parameter vector for the whole batch. PyTorch sums a (B, W) gradient back onto
# it, which is the gradient of the shared vector, so it is accepted there. JAX needs
# the cotangent in the shape of the input and refuses it.
SHARED = {"batch of one": (1, WIDTH), "no batch axis": (WIDTH,)}
METHODS = {"inverse_dynamics_wrt_params": 2, "forward_dynamics_wrt_params": 3}      # number of state arguments


def _base():
    base = object.__new__(grid_rbd.RobotHandle)
    base._meta, base._output_convention = {"floating_base": False}, "pinocchio"
    base._runner = SimpleNamespace(num_joints=NQ, num_vel=NV, num_ees=1, num_bodies=BODIES, max_batch=16)
    return base


def _jax_handle(reached):
    pytest.importorskip("jax", reason="jax not installed")
    from grid_rbd.jax import JaxRobotHandle
    handle = object.__new__(JaxRobotHandle)
    handle._base, handle._output_convention, handle._np_dt = _base(), "pinocchio", np.float32
    handle._f_ext_or_zeros = lambda q, f_ext: None
    record = lambda *arguments: reached.append(tuple(arguments[-1].shape))     # noqa: E731
    handle._diff_cache = {"pinocchio": {name: record for name in METHODS}}
    return handle


def _torch_handle(reached):
    pytest.importorskip("torch", reason="torch not installed")
    from grid_rbd.torch import TorchRobotHandle
    handle = object.__new__(TorchRobotHandle)
    handle._base, handle._output_convention = _base(), "pinocchio"
    record = SimpleNamespace(apply=lambda *arguments: reached.append(tuple(arguments[len(arguments) - 3].shape)))
    handle._fns_cache = {"pinocchio": {"id_wrt_params": record, "fd_wrt_params": record}}
    return handle


def _arrays(backend, *shapes):
    if backend == "torch":
        import torch
        return [torch.zeros(*shape) for shape in shapes]
    return [np.zeros(shape, dtype=np.float32) for shape in shapes]


@pytest.fixture(params=["jax", "torch"])
def backend(request):
    return request.param


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", WRONG)
def test_wrong_params_shape_is_refused_before_the_operator(backend, method, kind):
    reached = []
    handle = (_jax_handle if backend == "jax" else _torch_handle)(reached)
    state = _arrays(backend, (BATCH, NQ), *[(BATCH, NV)] * (METHODS[method] - 1))
    (params,) = _arrays(backend, WRONG[kind])
    with pytest.raises(ValueError) as refusal:
        getattr(handle, method)(*state, params)
    message = str(refusal.value)
    assert method in message and "params" in message and f"({BATCH}, {WIDTH})" in message and str(WRONG[kind]) in message
    assert reached == []


@pytest.mark.parametrize("method", METHODS)
def test_documented_params_shapes_reach_the_operator(backend, method):
    reached = []
    handle = (_jax_handle if backend == "jax" else _torch_handle)(reached)
    state = _arrays(backend, (BATCH, NQ), *[(BATCH, NV)] * (METHODS[method] - 1))
    getattr(handle, method)(*state, *_arrays(backend, (BATCH, WIDTH)))
    assert reached == [(BATCH, WIDTH)]
    if backend == "jax":       # one sample, as jax.vmap presents it
        sample = _arrays(backend, (NQ,), *[(NV,)] * (METHODS[method] - 1))
        getattr(handle, method)(*sample, *_arrays(backend, (WIDTH,)))
        assert reached[-1] == (WIDTH,)
        with pytest.raises(ValueError, match="params"):
            getattr(handle, method)(*sample, *_arrays(backend, (BATCH, WIDTH)))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", SHARED)
def test_one_parameter_vector_shared_by_the_batch(backend, method, kind):
    reached = []
    handle = (_jax_handle if backend == "jax" else _torch_handle)(reached)
    state = _arrays(backend, (BATCH, NQ), *[(BATCH, NV)] * (METHODS[method] - 1))
    (params,) = _arrays(backend, SHARED[kind])
    if backend == "jax":
        with pytest.raises(ValueError, match="params"):
            getattr(handle, method)(*state, params)
        assert reached == []
    else:
        getattr(handle, method)(*state, params)
        assert reached == [(BATCH, WIDTH)]           # expanded: autograd sums the rows back


def test_shared_parameter_vector_gets_the_summed_gradient():
    """PyTorch, real autograd: the gradient of a shared vector is the sum of the per-sample rows."""
    torch = pytest.importorskip("torch", reason="torch not installed")
    reached = []
    handle = _torch_handle(reached)
    rows = torch.arange(float(BATCH * WIDTH)).reshape(BATCH, WIDTH)

    class Linear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, qd, params, gravity, f_ext):
            return q.new_zeros(BATCH, NV)

        @staticmethod
        def backward(ctx, ct):
            return None, None, rows * ct.sum(), None, None

    handle._fns_cache = {"pinocchio": {"id_wrt_params": Linear}}
    q, qd = torch.zeros(BATCH, NQ), torch.zeros(BATCH, NV)
    for shape in SHARED.values():
        shared = torch.zeros(shape, requires_grad=True)
        handle.inverse_dynamics_wrt_params(q, qd, shared).sum().backward()
        assert torch.equal(shared.grad.reshape(-1), rows.sum(0) * BATCH * NV)


@pytest.mark.parametrize("method", METHODS)
def test_torch_rejects_extra_state_axis_before_inferring_parameter_shape(method):
    reached = []
    handle = _torch_handle(reached)
    q, = _arrays("torch", (1, BATCH, NQ))
    rest = _arrays("torch", *[(BATCH, NV)] * (METHODS[method] - 1), (BATCH, WIDTH))
    with pytest.raises(RuntimeError, match="q must be"):
        getattr(handle, method)(q, *rest)
    assert reached == []
