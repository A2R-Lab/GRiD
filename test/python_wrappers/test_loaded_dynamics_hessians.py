"""Per-sample force and public block order in the three dynamics Hessian bindings."""
from pathlib import Path

import grid_rbd
import numpy as np
import pytest


pytestmark = [pytest.mark.python_wrappers, pytest.mark.fp64_alpha]


@pytest.fixture(scope="module")
def robot():
    path = Path(__file__).resolve().parents[2] / "external/RBDReference/robot_assets/signed_axis_arm.urdf"
    return grid_rbd.register_robot(
        "phase3_so_blocks", str(path), dtype="float64", max_batch_size=2,
        enable_mujoco_kernels=False, algorithm_list=["idsva_so_body_frame", "fdsva_so"],
    )


@pytest.mark.parametrize("method,fields", [
    ("idsva_so", ("d2tau_dqdq", "d2tau_dvdq", "d2tau_dvdv", "dM_dq")),
    ("fdsva_so", ("d2qdd_dqdq", "d2qdd_dvdq", "d2qdd_dvdv", "d2qdd_dudq")),
])
def test_batched_loaded_blocks(robot, method, fields):
    import torch
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(303)
    states = rng.normal(0, 0.45, (3, 2, robot.num_vel))
    forces = rng.normal(size=(2, robot.num_bodies, 6))
    gravity = -2.3
    numpy_method = getattr(robot, method)

    # Each oracle call has one row. Replacing the per-sample stride by a shared
    # pointer would get row zero right for every backend, including NumPy.
    def individual(i, force):
        return numpy_method(*(a[i:i+1] for a in states), gravity=gravity, f_ext=force)

    assert np.max(np.abs(individual(1, forces[0])[0] - individual(1, forces[1])[0])) > 1e-3
    with jax.enable_x64(True):
        for force, rows in ((forces, forces), (forces[0], [forces[0]] * 2), (None, [None] * 2)):
            expected = [individual(i, f) for i, f in enumerate(rows)]
            for backend in ("numpy", "torch", "jax"):
                if backend == "numpy":
                    result = numpy_method(*states, gravity=gravity, f_ext=force)
                else:
                    handle = grid_rbd.get_robot("phase3_so_blocks", backend=backend)
                    convert = (lambda x: torch.as_tensor(x, device="cuda")) if backend == "torch" else jnp.asarray
                    result = getattr(handle, method)(
                        *(convert(a) for a in states), gravity=gravity,
                        f_ext=None if force is None else convert(force),
                    )
                assert result._fields == fields
                for k, block in enumerate(result):
                    actual = block.detach().cpu().numpy() if backend == "torch" else np.asarray(block)
                    want = np.concatenate([sample[k] for sample in expected])
                    np.testing.assert_allclose(actual, want, rtol=1e-10, atol=1e-10)
