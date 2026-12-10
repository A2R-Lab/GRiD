"""First result on a fixed-base arm: forward dynamics on the GPU, checked by M(q) qdd + c(q, qd) = u."""
import numpy as np

import grid_rbd

robot = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"))  # generates and compiles once, then cached

rng = np.random.default_rng(0)
batch = 4
q = rng.uniform(-1.0, 1.0, (batch, robot.nq)).astype(np.float32)           # joint positions
qd = rng.uniform(-1.0, 1.0, (batch, robot.nv)).astype(np.float32)          # joint velocities
qdd_target = rng.uniform(-1.0, 1.0, (batch, robot.nv)).astype(np.float32)  # accelerations we ask for

u = robot.inverse_dynamics(q, qd, qdd_target)  # joint torques that produce them
qdd = robot.forward_dynamics(q, qd, u)         # and the accelerations those torques give back

# The equations of motion, from two other kernels: mass matrix and bias forces.
residual = np.einsum("bij,bj->bi", robot.crba(q), qdd) + robot.nonlinear_effects(q, qd) - u
print("qdd_target[0] =", qdd_target[0])
print("qdd[0] =", qdd[0])
print("max |M qdd + c - u| =", np.abs(residual).max())
np.testing.assert_allclose(qdd, qdd_target, rtol=1e-4, atol=3e-5, equal_nan=False)
assert np.abs(residual).max() < 5e-4 * np.abs(u).max()
