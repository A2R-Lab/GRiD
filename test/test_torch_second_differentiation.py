"""A PyTorch operator refuses to be differentiated twice with respect to its inputs.

The backward of every differentiable operator contracts the cotangent with the
result of a gradient kernel. That result has no graph. Under
``create_graph=True`` autograd took it for a constant, so a second
differentiation kept the part that runs through the cotangent, silently dropped
the derivative of the kernel's Jacobian and returned a wrong number. JAX raises
in the same place. The handles provide first derivatives; second derivatives
are the explicit methods (``idsva_so``, ``fdsva_so``, ...).

CPU only: the real ``_make_autograd`` registry and real autograd, over stand-in
kernels with known derivatives. What stays allowed is checked too:
differentiating the first gradient with respect to the cotangent alone, which
is how ``torch.autograd.functional.jvp`` works and is exact because the
backward is linear in the cotangent.
test/python_wrappers/test_torch_second_differentiation.py runs the compiled
operators.
"""
from __future__ import annotations

import ast
import inspect

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")
import grid_rbd.torch as grid_torch  # noqa: E402

NV = 2


class _Kernels:
    """Stand-ins for the compiled operators, in their raw layouts. No result has a graph.

        inverse dynamics   tau = sin(q) qd^2 + q + (2 + cos q) qdd     (mass diag(2 + cos q))
        forward dynamics   qdd = (1 + q^2) u - qd^3      (inverse mass diag(1 + q^2))
    """
    quadratic_input_cost = None          # the sentinel _resolve_core_op looks for

    @staticmethod
    def _halves(dq, dqd):
        return torch.cat([torch.diag_embed(dq).flatten(1), torch.diag_embed(dqd).flatten(1)], dim=1)

    @torch.no_grad()
    def inverse_dynamics(self, q, qd, gravity, qdd, f_ext, stamp_out=None):
        return torch.sin(q) * qd ** 2 + q + (0 if qdd is None else (2 + torch.cos(q)) * qdd)

    @torch.no_grad()
    def inverse_dynamics_gradient(self, q, qd, gravity, qdd, f_ext, stamp_expect=None):
        inertial = 0 if qdd is None else -torch.sin(q) * qdd
        return self._halves(torch.cos(q) * qd ** 2 + 1 + inertial, 2 * torch.sin(q) * qd)

    @torch.no_grad()
    def crba(self, q, stamp_expect=None):
        return torch.diag_embed(2 + torch.cos(q)).flatten(1)

    @torch.no_grad()
    def forward_dynamics(self, q, qd, u, gravity, f_ext, stamp_out=None):
        return (1 + q ** 2) * u - qd ** 3

    @torch.no_grad()
    def forward_dynamics_gradient(self, q, qd, u, gravity, f_ext, stamp_expect=None):
        return self._halves(2 * q * u, -3 * qd ** 2)

    @torch.no_grad()
    def minv(self, q, stamp_expect=None):
        return torch.diag_embed(1 + q ** 2).flatten(1)


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(grid_torch, "_CtxOps", lambda ops, ctx_id_fn: _Kernels())
    return grid_torch._make_autograd("stand_in", NV)


@pytest.fixture
def point():
    generator = torch.Generator().manual_seed(5)
    q, qd, u = (torch.rand(3, NV, generator=generator, dtype=torch.float64) + 0.5 for _ in range(3))
    return q.requires_grad_(True), qd.requires_grad_(True), u.requires_grad_(True)


def _tau(registry, q, qd):
    return registry["inverse_dynamics"].apply(q, qd, -9.81, None, None)


def _qdd(registry, q, qd, u):
    return registry["fd"].apply(q, qd, u, -9.81, None)


@pytest.mark.parametrize("create_graph", [False, True])
def test_first_gradients_are_the_analytic_ones(registry, point, create_graph):
    q, qd, u = point
    weights = torch.tensor([[1.0, -2.0]], dtype=torch.float64)
    g_q, g_qd = torch.autograd.grad((weights * _tau(registry, q, qd)).sum(), (q, qd), create_graph=create_graph)
    assert torch.allclose(g_q, weights * (torch.cos(q) * qd ** 2 + 1), rtol=1e-12, atol=0)
    assert torch.allclose(g_qd, weights * 2 * torch.sin(q) * qd, rtol=1e-12, atol=0)
    g_q, g_qd, g_u = torch.autograd.grad((weights * _qdd(registry, q, qd, u)).sum(), (q, qd, u), create_graph=create_graph)
    assert torch.allclose(g_q, weights * 2 * q * u, rtol=1e-12, atol=0)
    assert torch.allclose(g_qd, weights * -3 * qd ** 2, rtol=1e-12, atol=0)
    assert torch.allclose(g_u, weights * (1 + q ** 2), rtol=1e-12, atol=0)


def _second_differentiations(registry, point):
    """Every way the tests take a second derivative in an input of the operator."""
    q, qd, u = point

    def squared_in(variable):                       # lane C2's form: the cotangent has a graph
        (g,) = torch.autograd.grad((_tau(registry, q, qd) ** 2).sum(), variable, create_graph=True)
        return torch.autograd.grad(g.sum(), variable)

    def plain_in(variable):                         # the cotangent is a constant
        (g,) = torch.autograd.grad(_tau(registry, q, qd).sum(), variable, create_graph=True)
        return torch.autograd.grad(g.sum(), variable)

    def mixed_into_a_loss():                        # .backward() of a loss that also has its own term
        (g,) = torch.autograd.grad(_tau(registry, q, qd).sum(), qd, create_graph=True)
        ((g ** 2).sum() + (qd ** 2).sum()).backward()
        return qd.grad

    def forward_dynamics_in(variable):
        (g,) = torch.autograd.grad((_qdd(registry, q, qd, u) ** 2).sum(), variable, create_graph=True)
        return torch.autograd.grad(g.sum(), variable)

    def cross(first, second):                       # d/d(second) of the gradient in first
        (g,) = torch.autograd.grad(_qdd(registry, q, qd, u).sum(), first, create_graph=True)
        return torch.autograd.grad(g.sum(), second)

    return {
        "squared, twice in qd": lambda: squared_in(qd), "squared, twice in q": lambda: squared_in(q),
        "plain, twice in qd": lambda: plain_in(qd), "plain, twice in q": lambda: plain_in(q),
        "mixed into a loss": mixed_into_a_loss,
        "forward dynamics, twice in q": lambda: forward_dynamics_in(q),
        "forward dynamics, twice in qd": lambda: forward_dynamics_in(qd),
        "forward dynamics, gradient in u then in q": lambda: cross(u, q),
        "forward dynamics, gradient in q then in u": lambda: cross(q, u),
    }


_FORMS = ["squared, twice in qd", "squared, twice in q", "plain, twice in qd", "plain, twice in q", "mixed into a loss",
          "forward dynamics, twice in q", "forward dynamics, twice in qd",
          "forward dynamics, gradient in u then in q", "forward dynamics, gradient in q then in u"]


@pytest.mark.parametrize("form", _FORMS)
def test_second_differentiation_in_an_input_is_refused(registry, point, form):
    with pytest.raises(NotImplementedError) as refusal:
        _second_differentiations(registry, point)[form]()
    message = str(refusal.value)
    assert "first derivatives" in message and "idsva_so" in message
    assert ("forward_dynamics" if form.startswith("forward") else "inverse_dynamics") in message


def test_second_derivative_in_an_input_the_operator_is_affine_in_stays_exact(registry, point):
    """Forward dynamics is affine in ``u`` and inverse dynamics in ``qdd``, with a
    coefficient that depends on ``q`` alone. With ``q`` and ``qd`` as data, or when
    only that input is differentiated, no kernel derivative is involved and the
    second derivative that runs through the cotangent is the whole of it."""
    q, qd, u = point
    data_q, data_qd = q.detach(), qd.detach()
    # Hessian of sum(qdd^2) in u, q and qd as data.
    (g,) = torch.autograd.grad((_qdd(registry, data_q, data_qd, u) ** 2).sum(), u, create_graph=True)
    (h,) = torch.autograd.grad(g.sum(), u)
    assert torch.allclose(h, 2 * (1 + data_q ** 2) ** 2, rtol=1e-12, atol=0)
    hessian = torch.autograd.functional.hessian(lambda x: (_qdd(registry, data_q, data_qd, x) ** 2).sum(), u.detach())
    expected = torch.diag_embed(2 * (1 + data_q ** 2) ** 2)
    assert torch.allclose(torch.stack([hessian[i, :, i, :] for i in range(3)]), expected, rtol=1e-12, atol=1e-12)
    # Hessian of sum(tau^2) in qdd.
    qdd = u.detach().clone().requires_grad_(True)
    tau = registry["inverse_dynamics"].apply(data_q, data_qd, -9.81, qdd, None)
    (g,) = torch.autograd.grad((tau ** 2).sum(), qdd, create_graph=True)
    (h,) = torch.autograd.grad(g.sum(), qdd)
    assert torch.allclose(h, 2 * (2 + torch.cos(data_q)) ** 2, rtol=1e-12, atol=0)
    # The same in u while q also requires a gradient: asked in u alone it is exact,
    (g,) = torch.autograd.grad((_qdd(registry, q, data_qd, u) ** 2).sum(), u, create_graph=True)
    (h,) = torch.autograd.grad(g.sum(), u, retain_graph=True)
    assert torch.allclose(h, 2 * (1 + data_q ** 2) ** 2, rtol=1e-12, atol=0)
    # and asked in q, where the inverse mass would have to be differentiated, it is refused.
    with pytest.raises(NotImplementedError, match="first derivatives"):
        torch.autograd.grad(g.sum(), q)


def test_gradient_of_the_first_gradient_in_the_cotangent_alone_is_exact(registry, point):
    q, qd, u = point
    direction = torch.tensor([[0.3, -0.7]], dtype=torch.float64).expand(3, NV).contiguous()
    # torch.autograd.functional.jvp differentiates the vector-Jacobian product in its cotangent.
    _, product = torch.autograd.functional.jvp(lambda velocity: _tau(registry, q.detach(), velocity), qd.detach(), direction)
    assert torch.allclose(product, 2 * torch.sin(q) * qd * direction, rtol=1e-12, atol=0)
    # The same by hand, with the inputs of the operator requiring a gradient as well.
    cotangent = torch.ones(3, NV, dtype=torch.float64, requires_grad=True)
    (g,) = torch.autograd.grad(_qdd(registry, q, qd, u), q, cotangent, create_graph=True)
    (back,) = torch.autograd.grad(g, cotangent, direction)
    assert torch.allclose(back, 2 * q * u * direction, rtol=1e-12, atol=0)


def test_every_autograd_function_of_the_torch_surface_is_guarded(registry):
    """No Function is left out: the registry by behaviour, the module by its source."""
    assert set(registry) == {"inverse_dynamics", "fd", "aba", "integrator", "ee_pose", "id_wrt_params", "fd_wrt_params"}
    tree = ast.parse(inspect.getsource(grid_torch))
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
                 and any(ast.unparse(base) == "torch.autograd.Function" for base in node.bases)]
    assert sorted(node.name for node in functions) == ["NativeVjp", "WorldForce", "_FirstOrderOnly"]
    source = inspect.getsource(grid_torch)
    # Each differentiable Function routes its backward through the one guard.
    assert source.count("_first_order_only(") == 3      # its definition and the two Functions
    for name, function in registry.items():
        assert getattr(function.backward, "_first_order_only", False), name
