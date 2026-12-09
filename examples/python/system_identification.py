"""Inertial parameter identification with the joint-torque regressor.

Joint torque is linear in the ten inertial parameters of each link,
``tau = Y(q, qd, qdd) @ pi`` with ``pi = [m, m*com, I]`` per body, so fitting
them to torque measurements is one least-squares solve. Torque data pins down
only the identifiable combinations: the fit returned here is the minimum-norm
solution, which need not equal the true table entry by entry and still
predicts the same torques.

The fitted table is then installed in the compiled model with
``set_inertia_params`` (the ``runtime_inertia`` build option), with no rebuild.
"""
import numpy as np

import grid_rbd

robot = grid_rbd.register_robot("iiwa14_sysid", grid_rbd.example_urdf("iiwa14"), runtime_inertia=True,
                                algorithm_list=["inverse_dynamics", "inverse_dynamics_regressor"])
nv, n_params = robot.nv, 10 * robot.num_bodies
rng = np.random.default_rng(7)


def excitation(batch):
    q = rng.uniform(-1.5, 1.5, (batch, robot.nq)).astype(np.float32)
    qd = rng.uniform(-1.0, 1.0, (batch, nv)).astype(np.float32)
    qdd = rng.uniform(-2.0, 2.0, (batch, nv)).astype(np.float32)
    return q, qd, qdd


# 1. Measurements. On hardware these are torque sensors or motor currents; here a robot
#    that carries 0.5 kg more on its last link than the model was built with.
true_table = robot.inertia_params.copy()        # (num_bodies, 10), the table the build was given
true_table[-1, 0] += 0.5
robot.set_inertia_params(true_table)
train, held_out = excitation(64), excitation(16)
tau_train, tau_held_out = robot.inverse_dynamics(*train), robot.inverse_dynamics(*held_out)

# 2. Stack the regressors and solve.
Y = robot.inverse_dynamics_regressor(*train).astype(np.float64)        # (B, nv, 10 * num_bodies)
pi_hat, *_ = np.linalg.lstsq(Y.reshape(-1, n_params), tau_train.astype(np.float64).reshape(-1), rcond=None)
print(f"fitted {n_params} parameters from {Y.shape[0] * nv} torque equations")

# 3. Install the fit and predict torques at states the fit never saw.
robot.set_inertia_params(pi_hat.astype(np.float32).reshape(-1, 10))
error = np.abs(robot.inverse_dynamics(*held_out) - tau_held_out).max()
print(f"held-out torque error with the fitted model: {error:.2e} N m")
assert error < 1e-3
