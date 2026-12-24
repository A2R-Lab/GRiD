"""The compiled PyTorch operators refuse a second differentiation in their inputs.

test/test_torch_second_differentiation.py checks the guard on stand-in kernels
with known derivatives. This runs every differentiable operator of a compiled
iiwa14 library: the seven of the autograd registry and the world-fixed load.
For each one the first gradient is the same with and without
``create_graph=True``, and differentiating it again in an input raises
``NotImplementedError`` instead of returning a number that leaves out the
derivative of the gradient kernel.

Run with:
    pytest test/python_wrappers/test_torch_second_differentiation.py -m python_wrappers -v
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("grid_rbd", reason="grid-rbd not installed")
torch = pytest.importorskip("torch", reason="torch not installed")
from grid_assets import robot_urdf  # noqa: E402

if shutil.which("nvcc") is None:
    pytest.skip("nvcc not on PATH; grid-rbd register_robot requires it", allow_module_level=True)

pytestmark = pytest.mark.python_wrappers

BATCH = 3


@pytest.fixture(scope="module")
def handle():
    import grid_rbd.torch as grid_torch
    # The build of test_iiwa14_torch_smoke: the same options, so no second compile.
    return grid_torch.register_robot(name="iiwa14_torch_second_differentiation", urdf_path=str(robot_urdf("iiwa14")),
                                     floating_base=False, max_batch_size=64)


def _inputs(handle):
    rng = np.random.default_rng(31)
    def tensor(*shape, scale=1.0):
        return torch.as_tensor((scale * rng.uniform(-1.0, 1.0, shape)).astype(np.float32), device="cuda").requires_grad_(True)
    nv, bodies = handle.nv, handle.nb
    return dict(q=tensor(BATCH, handle.nq), qd=tensor(BATCH, nv), qdd=tensor(BATCH, nv), u=tensor(BATCH, nv, scale=5.0),
                params=torch.as_tensor(np.tile(np.asarray(handle.inertia_params, np.float32).reshape(1, -1), (BATCH, 1)),
                                       device="cuda").requires_grad_(True) if handle.runtime_inertia else None,
                xfrc=tensor(BATCH, bodies, 6, scale=3.0))


# operator -> (call, the input of the first gradient, the input of the second differentiation, name in the error)
def _operators(handle, x):
    return {
        "inverse_dynamics": (lambda: handle.inverse_dynamics(x["q"], x["qd"], x["qdd"]), "q", "q", "inverse_dynamics"),
        "forward_dynamics": (lambda: handle.forward_dynamics(x["q"], x["qd"], x["u"]), "qd", "qd", "forward_dynamics"),
        "aba": (lambda: handle.aba(x["q"], x["qd"], x["u"]), "q", "qd", "aba"),
        "integrator": (lambda: handle.integrator(x["q"], x["qd"], x["u"], 0.01), "u", "q", "integrator"),
        "end_effector_pose": (lambda: handle.end_effector_pose(x["q"]), "q", "q", "end_effector_pose"),
        "inverse_dynamics_wrt_params": (lambda: handle.inverse_dynamics_wrt_params(x["q"], x["qd"], _params(handle, x)),
                                        "params", "q", "inverse_dynamics_wrt_params"),
        "forward_dynamics_wrt_params": (lambda: handle.forward_dynamics_wrt_params(x["q"], x["qd"], x["u"], _params(handle, x)),
                                        "params", "q", "forward_dynamics_wrt_params"),
        "world-fixed load": (lambda: handle.mujoco.inverse_dynamics(x["q"], x["qd"], x["qdd"], f_ext=x["xfrc"]),
                             "q", "q", "world-fixed load"),
    }


def _params(handle, x):
    if x["params"] is None:
        x["params"] = torch.zeros(BATCH, 10 * handle.nb, device="cuda").requires_grad_(True)
    return x["params"]


OPERATORS = ["inverse_dynamics", "forward_dynamics", "aba", "integrator", "end_effector_pose",
             "inverse_dynamics_wrt_params", "forward_dynamics_wrt_params", "world-fixed load"]


@pytest.mark.parametrize("operator", OPERATORS)
def test_second_differentiation_is_refused_and_the_first_gradient_is_unchanged(handle, operator):
    x = _inputs(handle)
    call, first, second, name = _operators(handle, x)[operator]
    weights = torch.linspace(-1.0, 2.0, call().shape[-1], device="cuda")

    (plain,) = torch.autograd.grad((weights * call()).sum(), _resolve(handle, x, first))
    (graphed,) = torch.autograd.grad((weights * call()).sum(), _resolve(handle, x, first), create_graph=True)
    assert torch.isfinite(plain).all() and bool((plain != 0).any())
    assert torch.equal(plain, graphed.detach())

    with pytest.raises(NotImplementedError) as refusal:
        torch.autograd.grad(graphed.sum(), _resolve(handle, x, second))
    assert "first derivatives" in str(refusal.value) and name in str(refusal.value)

    # A loss built on the first gradient: the same refusal from .backward().
    (graphed,) = torch.autograd.grad((weights * call()).sum(), _resolve(handle, x, first), create_graph=True)
    with pytest.raises(NotImplementedError, match="first derivatives"):
        ((graphed ** 2).sum() + (_resolve(handle, x, second) ** 2).sum()).backward()


def _resolve(handle, x, name):
    return _params(handle, x) if name == "params" else x[name]


def test_the_cotangent_alone_can_still_be_differentiated(handle):
    """``torch.autograd.functional.jvp`` differentiates the backward in its cotangent: exact, and kept."""
    x = _inputs(handle)
    q, qd, qdd = x["q"].detach(), x["qd"].detach(), x["qdd"].detach()
    direction = torch.linspace(-0.5, 0.5, handle.nv, device="cuda").expand(BATCH, handle.nv).contiguous()
    _, product = torch.autograd.functional.jvp(lambda velocity: handle.inverse_dynamics(q, velocity, qdd), qd, direction)
    jacobian = handle.inverse_dynamics_gradient(q, qd, qdd)[..., handle.nv:]          # d tau / d qd
    expected = torch.einsum("bij,bj->bi", jacobian, direction)
    assert torch.allclose(product, expected, rtol=1e-4, atol=1e-4 * float(expected.abs().max()))


@pytest.mark.parametrize("operator", ["forward_dynamics", "aba", "inverse_dynamics"])
def test_second_derivative_in_an_affine_input_stays_exact(handle, operator):
    """With ``q`` and ``qd`` as data the operator is affine in ``u`` (in ``qdd`` for
    inverse dynamics): the Hessian of ``sum(value**2)`` is ``2 K^T K`` with ``K`` the
    inverse mass (the mass). No kernel derivative is needed, so it is not refused."""
    x = _inputs(handle)
    q, qd = x["q"].detach(), x["qd"].detach()
    if operator == "inverse_dynamics":
        variable, value, matrix = x["qdd"], (lambda v: handle.inverse_dynamics(q, qd, v)), handle.crba(q)
    else:
        variable, value, matrix = x["u"], (lambda v: getattr(handle, operator)(q, qd, v)), handle.minv(q)
    direction = torch.linspace(-1.0, 1.0, handle.nv, device="cuda").expand(BATCH, handle.nv)
    (gradient,) = torch.autograd.grad((value(variable) ** 2).sum(), variable, create_graph=True)
    (product,) = torch.autograd.grad((gradient * direction).sum(), variable)
    expected = 2 * torch.einsum("bki,bkj,bj->bi", matrix, matrix, direction)
    assert torch.allclose(product, expected, rtol=1e-4, atol=1e-4 * float(expected.abs().max()))
