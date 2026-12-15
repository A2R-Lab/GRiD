"""The plant-step Hessian differentiates the gradient at the caller's link wrench."""
from pathlib import Path

import grid_rbd
import numpy as np
import pytest


pytestmark = [pytest.mark.python_wrappers, pytest.mark.fp64_alpha]


@pytest.fixture(scope="module")
def plant():
    path = Path(__file__).resolve().parents[2] / "external/RBDReference/robot_assets/signed_axis_arm.urdf"
    return grid_rbd.register_robot(
        "phase3_loaded_steps", str(path), dtype="float64", max_batch_size=2,
        enable_mujoco_kernels=False,
        algorithm_list=["integrator", "integrator_gradient", "fdsva_so", "integrator_hessian"],
    )


@pytest.mark.parametrize("scheme", ["euler", "semi_implicit_euler"])
def test_step_hessian_differentiates_loaded_gradient(plant, scheme):
    rng = np.random.default_rng(624)
    n = plant.num_vel
    x = rng.normal(0, 0.2, (2, 2*n))
    u = rng.normal(0, 0.2, (2, n))
    forces = rng.normal(0, 0.8, (2, plant.num_bodies, 6))
    args = dict(gravity=-2.3, integrator_type=scheme)
    dt = 0.011
    hess = plant.plant_step_hessian(x, u, dt, f_ext=forces, **args)
    unloaded = plant.plant_step_hessian(x, u, dt, **args)
    assert np.max(np.abs(hess - unloaded)) > 1e-4

    # The fixed arm is Euclidean. H[o, a, c] differentiates G[o, c] along a.
    # Use single-row gradients so the oracle also checks the batched force stride.
    eps = 2e-5
    for i in range(2):
        z = np.concatenate((x[i], u[i]))
        for axis, offset in enumerate(eps * np.eye(3*n)):
            plus, minus = z + offset, z - offset
            def gradient(row):
                return plant.plant_step_gradient(
                    row[None, :2*n], row[None, 2*n:], dt, f_ext=forces[i], **args,
                )[0]
            expected = (gradient(plus) - gradient(minus)) / (2 * eps)
            np.testing.assert_allclose(hess[i, :, axis, :], expected, rtol=5e-6, atol=5e-7)


def test_rk4_integrator_load_and_pullback(plant):
    """Check each backend against a force-conditioned directional difference."""
    import jax
    import jax.numpy as jnp
    import torch

    rng = np.random.default_rng(338)
    n = plant.num_vel
    q, v, u = rng.normal(0, 0.2, (3, 2, n))
    forces = rng.normal(size=(2, plant.num_bodies, 6))
    direction = rng.normal(size=q.shape)
    weight = rng.normal(size=(2, 2*n))
    dt = 0.017
    args = dict(integrator_type="rk4", gravity=-2.3)
    state = np.concatenate((q, v), axis=1)
    expected = plant.plant_step(state, u, dt, **args, f_ext=forces)
    assert np.max(np.abs(expected - plant.plant_step(state, u, dt, **args))) > 1e-5
    np.testing.assert_allclose(plant.integrator(q, v, u, dt, **args, f_ext=forces), expected,
                               rtol=1e-10, atol=1e-11)

    eps = 1e-5
    def objective(offset):
        x = np.concatenate((q + offset * direction, v), axis=1)
        return np.sum(weight * plant.plant_step(x, u, dt, **args, f_ext=forces))
    oracle = (objective(eps) - objective(-eps)) / (2 * eps)
    jac = plant.integrator_gradient(q, v, u, dt, **args, f_ext=forces)
    np.testing.assert_allclose(np.einsum("bi,bij,bj->", weight, jac[:, :, :n], direction),
                               oracle, rtol=2e-7, atol=2e-8)

    jt = grid_rbd.get_robot("phase3_loaded_steps", backend="jax")
    with jax.enable_x64():
        def loss(pos):
            return jnp.sum(weight * jt.integrator(pos, v, u, dt, **args, f_ext=forces))
        grad = jax.grad(loss)(jnp.asarray(q))
        np.testing.assert_allclose(np.sum(np.asarray(grad)*direction), oracle, rtol=2e-7, atol=2e-8)
        np.testing.assert_allclose(jt.integrator_gradient(q, v, u, dt, **args, f_ext=forces),
                                   jac, rtol=1e-10, atol=1e-11)

    tt = grid_rbd.get_robot("phase3_loaded_steps", backend="torch")
    pos, vel, control, load, w = [torch.as_tensor(a, device="cuda") for a in (q, v, u, forces, weight)]
    pos.requires_grad_()
    value = tt.integrator(pos, vel, control, dt, **args, f_ext=load)
    grad, = torch.autograd.grad(torch.sum(value * w), pos)
    np.testing.assert_allclose(np.sum(grad.detach().cpu().numpy()*direction), oracle, rtol=2e-7, atol=2e-8)
    np.testing.assert_allclose(tt.integrator_gradient(pos.detach(), vel, control, dt, **args, f_ext=load)
                               .cpu().numpy(), jac, rtol=1e-10, atol=1e-11)
