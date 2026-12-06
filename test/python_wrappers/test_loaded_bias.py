"""Bias torque under link wrenches is inverse dynamics at zero acceleration."""
from pathlib import Path

import grid_rbd
import numpy as np
import pytest


pytestmark = [pytest.mark.python_wrappers, pytest.mark.fp64_alpha]


def test_loaded_bias_matches_inverse_dynamics():
    import jax
    import torch

    path = Path(__file__).resolve().parents[2] / "external/RBDReference/robot_assets/signed_axis_arm.urdf"
    name = "phase3_loaded_bias"
    h = grid_rbd.register_robot(name, str(path), dtype="float64", max_batch_size=2,
                                enable_mujoco_kernels=False, algorithm_list=["nonlinear_effects", "inverse_dynamics"])
    jh = grid_rbd.get_robot(name, backend="jax")
    th = grid_rbd.get_robot(name, backend="torch")
    rng = np.random.default_rng(1721)
    q, v = rng.normal(size=(2, 2, h.num_vel))
    load = rng.normal(size=(2, h.num_bodies, 6))
    zero = h.inverse_dynamics(q, v, np.zeros_like(v), gravity=-2.3)
    for force in (load, load[0], None):
        want = h.inverse_dynamics(q, v, np.zeros_like(v), gravity=-2.3, f_ext=force)
        if force is not None:
            assert np.max(np.abs(want - zero)) > 1e-3
        actual = h.nonlinear_effects(q, v, gravity=-2.3, f_ext=force)
        np.testing.assert_allclose(actual, want, atol=1e-10, rtol=1e-10)
        with jax.enable_x64():
            np.testing.assert_allclose(jh.nonlinear_effects(q, v, gravity=-2.3, f_ext=force),
                                       want, atol=1e-10, rtol=1e-10)
        tq, tv = [torch.as_tensor(row, device="cuda") for row in (q, v)]
        tf = None if force is None else torch.as_tensor(force, device="cuda")
        np.testing.assert_allclose(th.nonlinear_effects(tq, tv, gravity=-2.3, f_ext=tf).cpu().numpy(),
                                   want, atol=1e-10, rtol=1e-10)
