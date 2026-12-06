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
