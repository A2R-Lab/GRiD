"""Verify additive articulated rows on the production floating plant workspace path."""
import numpy as np
import pytest

from grid_rbd import register_robot
from RBDReference.tests import MANIFEST_PATH
from RBDReference.tests.model_sources import iter_robot_cases, resolve_robot_spec
from test.cuda_equivalents.hessian_checks import assert_scalar_step_hessian_rows

pytestmark = pytest.mark.python_wrappers
FLOATING_SPECS = [case["spec"] for case in iter_robot_cases(MANIFEST_PATH, base_mode="floating")]


def _states(nv):
    quat = np.array([0.1, -0.07, 0.12, 1.0])
    q = np.r_[np.zeros(3), quat / np.linalg.norm(quat), np.linspace(-0.3, 0.2, nv - 6)]
    v = np.linspace(-0.04, 0.05, nv)
    u = np.r_[np.zeros(6), np.linspace(-0.2, 0.2, nv - 6)]
    yield "tilted", q, v, u
    for seed in (3803, 8179):
        rng = np.random.default_rng(seed)
        quat = np.r_[rng.uniform(-0.3, 0.3, 3), 1.0]
        q = np.r_[rng.uniform(-0.5, 0.5, 3), quat / np.linalg.norm(quat),
                  rng.uniform(-0.3, 0.3, nv - 6)]
        v = rng.uniform(-0.15, 0.15, nv)
        u = np.r_[np.zeros(6), rng.uniform(-0.3, 0.3, nv - 6)]
        yield f"seed={seed}", q, v, u


@pytest.mark.parametrize("spec", FLOATING_SPECS, ids=lambda spec: spec.robot_id)
def test_floating_scalar_step_hessian(spec):
    urdf = resolve_robot_spec(spec).urdf_path
    handle = register_robot(
        f"floating_scalar_step_hessian_{spec.robot_id}", urdf, floating_base=True,
        algorithm_list=["integrator_hessian"], enable_mujoco_kernels=False, max_batch_size=1,
    )
    try:
        nq, nv = handle.nq, handle.nv
        assert nq == nv + 1  # Free base and scalar articulated coordinates in this manifest.
        dt = 0.025
        for state, q, v, u in _states(nv):
            H = handle.plant_step_hessian(np.r_[q, v][None], u[None], dt,
                                          integrator_type="semi_implicit_euler")[0]
            try:
                assert_scalar_step_hessian_rows(H, dt, "semi_implicit_euler", 6)
            except AssertionError as exc:
                raise AssertionError(f"{spec.robot_id} {state}: {exc}") from exc
    finally:
        handle.close()
