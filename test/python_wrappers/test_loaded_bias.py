"""Bias torque under link wrenches is inverse dynamics at zero acceleration."""
from pathlib import Path

import grid_rbd
import numpy as np
import pytest


pytestmark = [pytest.mark.python_wrappers, pytest.mark.fp64_alpha]


@pytest.mark.parametrize("model,floating", [
    ("signed_axis_arm", False), ("signed_axis_arm", True),
    ("fr3", False), ("mixed_spherical_arm", False),
])
def test_loaded_bias_matches_inverse_dynamics(model, floating):
    import jax
    import torch
    from URDFParser import URDFParser
    from RBDReference import RBDReference
    from grid_codegen.model_descriptor import descriptor_from_robot

    root = Path(__file__).resolve().parents[2] / "external"
    path = root / "RBDReference/robot_assets" / f"{model}.urdf"
    if not path.exists():
        path = root / "URDFParser/tests/fixtures" / f"{model}.urdf"
    name = f"phase3_loaded_bias_{model}_{int(floating)}"
    robot = URDFParser().parse(str(path), floating_base=floating)
    ref = RBDReference(robot)
    h = grid_rbd.register_robot(name, str(path), dtype="float64", max_batch_size=2,
                                floating_base=floating, enable_mujoco_kernels=False,
                                algorithm_list=["nonlinear_effects", "inverse_dynamics"])
    jh = grid_rbd.get_robot(name, backend="jax")
    th = grid_rbd.get_robot(name, backend="torch")
    rng = np.random.default_rng(1721)
    neutral = np.zeros(h.num_joints)
    for joint in descriptor_from_robot(robot)["configuration_layout"]:
        if joint["nq"] != joint["nv"]:
            neutral[joint["q_start"] + joint["nq"] - 1] = 1
    q = np.stack([ref.integrate(neutral, rng.normal(0, 0.3, h.num_vel)) for _ in range(2)])
    v = rng.normal(size=(2, h.num_vel))
    load = rng.normal(size=(2, h.num_bodies, 6))
    zero = h.inverse_dynamics(q, v, np.zeros_like(v), gravity=-2.3)
    for force in (load, load[0], None):
        want = h.inverse_dynamics(q, v, np.zeros_like(v), gravity=-2.3, f_ext=force)
        if force is not None:
            assert np.max(np.abs(want - zero)) > 1e-3
            # The change from applying a wrench is independent of gravity.
            rows = np.broadcast_to(force, load.shape)
            reference_delta = np.stack([
                np.ravel(ref.inverse_dynamics(pos, vel, f_ext=wrench)[0])
                - np.ravel(ref.inverse_dynamics(pos, vel)[0])
                for pos, vel, wrench in zip(q, v, rows)
            ])
            np.testing.assert_allclose(want - zero, reference_delta, atol=1e-10, rtol=1e-10)
        actual = h.nonlinear_effects(q, v, gravity=-2.3, f_ext=force)
        np.testing.assert_allclose(actual, want, atol=1e-10, rtol=1e-10)
        with jax.enable_x64():
            np.testing.assert_allclose(jh.nonlinear_effects(q, v, gravity=-2.3, f_ext=force),
                                       want, atol=1e-10, rtol=1e-10)
        tq, tv = [torch.as_tensor(row, device="cuda") for row in (q, v)]
        tf = None if force is None else torch.as_tensor(force, device="cuda")
        np.testing.assert_allclose(th.nonlinear_effects(tq, tv, gravity=-2.3, f_ext=tf).cpu().numpy(),
                                   want, atol=1e-10, rtol=1e-10)
