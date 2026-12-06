"""The mass matrix, Coriolis matrix and kinetic-energy regressor depend on no gravity."""
from pathlib import Path

import numpy as np
import pytest


pytestmark = [pytest.mark.python_wrappers, pytest.mark.fp64_alpha]


def test_gravity_independent_operators_on_each_backend():
    import grid_rbd
    import jax
    import torch
    from RBDReference import RBDReference
    from URDFParser import URDFParser

    path = Path(__file__).resolve().parents[2] / "external/RBDReference/robot_assets/signed_axis_arm.urdf"
    reference = RBDReference(URDFParser().parse(str(path)))
    ops = ("crba", "coriolis_matrix", "kinetic_energy_regressor")
    name = "phase3_gravity_independent"
    native = grid_rbd.register_robot(name, str(path), dtype="float64", max_batch_size=2,
                                     enable_mujoco_kernels=False, algorithm_list=ops)
    q, v = np.random.default_rng(883).normal(size=(2, 2, native.num_vel))
    for key in ops:
        args = (q,) if key == "crba" else (q, v)
        expected = np.stack([np.asarray(getattr(reference, key)(*sample))
                             for sample in zip(*args)])
        for backend in ("numpy", "torch", "jax"):
            h = native if backend == "numpy" else grid_rbd.get_robot(name, backend=backend)
            with jax.enable_x64():
                inputs = [torch.as_tensor(a, device="cuda") for a in args] if backend == "torch" else args
                result = getattr(h, key)(*inputs)
                actual = result.cpu().numpy() if backend == "torch" else np.asarray(result)
                with pytest.raises(TypeError, match="gravity"):
                    getattr(h, key)(*inputs, gravity=-2.3)
            np.testing.assert_allclose(actual, expected.reshape(actual.shape),
                                       atol=1e-10, rtol=1e-10, err_msg=f"{backend}.{key}")
