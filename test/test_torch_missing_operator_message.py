"""A PyTorch operator left out of a build is reported as that, by name.

Two methods took their operator straight from the namespace, so a build
without it answered with PyTorch's ``'_OpNamespace' ... has no attribute``.
Every other method names the algorithm to add to ``algorithm_list``.

CPU only: the handle class is real, the operator namespace is a stand-in that
holds the always-present sentinel operator and nothing else.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")
import grid_rbd  # noqa: E402
import grid_rbd.torch as grid_torch  # noqa: E402


class _Namespace:
    """What ``torch.ops.<namespace>`` is for a build without the two operators."""
    quadratic_input_cost = staticmethod(lambda *arguments: None)


@pytest.fixture
def handle():
    base = object.__new__(grid_rbd.RobotHandle)
    base._meta, base._output_convention = {"floating_base": False}, "pinocchio"
    base._runner = SimpleNamespace(num_joints=7, num_vel=7, num_ees=1, num_bodies=7)
    handle = object.__new__(grid_torch.TorchRobotHandle)
    handle._base, handle._output_convention = base, "pinocchio"
    handle._ops = grid_torch._CtxOps(_Namespace(), lambda: 0)
    return handle


@pytest.mark.parametrize("method", ["forward_dynamics_armature_gradient", "forward_dynamics_parameter_gradient"])
def test_operator_left_out_of_the_build_is_named(handle, method):
    q = torch.zeros(1, 7)
    with pytest.raises(RuntimeError) as refusal:
        getattr(handle, method)(q, q, q)
    message = str(refusal.value)
    assert f"'{method}' not built into this robot .so" in message and "algorithm_list" in message
    assert "_OpNamespace" not in message and "has no attribute" not in message
