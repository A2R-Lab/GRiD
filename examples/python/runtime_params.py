"""Runtime model parameters: change link inertias and joint origins without a recompile.

Two build options add a mutable table to the compiled robot. They are the
entry points for payload changes, domain randomization and kinematic
calibration, and they work on the NumPy, JAX and PyTorch handles.

``runtime_inertia=True`` enables ``set_inertia_params(table)``, with one row per
body: ``[m, hx, hy, hz, Ixx, Ixy, Ixz, Iyy, Iyz, Izz]`` where ``h = m * com``.

``runtime_transform=True`` enables ``set_transform_params(table)``, with one row
per joint: the URDF origin ``[x, y, z, roll, pitch, yaw]``. The table reaches
the dynamics; the baked kinematics keep the origin the build was given.

Each option is part of the cache key. Passing the build-time table back
reproduces the build-time result.
"""
import numpy as np

import grid_rbd

# algorithm_list keeps the build to the one kernel this script calls.
robot = grid_rbd.register_robot("iiwa14_runtime_tables", grid_rbd.example_urdf("iiwa14"),
                                runtime_inertia=True, runtime_transform=True, algorithm_list=["inverse_dynamics"])

rng = np.random.default_rng(0)
q = rng.uniform(-1.0, 1.0, (8, robot.nq)).astype(np.float32)
zero = np.zeros((8, robot.nv), dtype=np.float32)
inertia0 = robot.inertia_params.copy()      # (num_bodies, 10)
origin0 = robot.transform_params.copy()     # (num_joints, 6)
gravity0 = robot.inverse_dynamics(q, zero, zero)   # torque that holds each pose

# Domain randomization: scale each body's mass and first moment together, so its centre of mass stays put.
for draw in range(3):
    table = inertia0.copy()
    table[:, :4] *= rng.uniform(0.9, 1.1, (len(table), 1)).astype(np.float32)
    robot.set_inertia_params(table)
    print(f"draw {draw}: max holding torque {np.abs(robot.inverse_dynamics(q, zero, zero)).max():.2f} N m")

# Calibration: move the origin of the fourth joint 1 cm along the z axis of its parent link.
robot.set_inertia_params(inertia0)
origin = origin0.copy()
origin[3, 2] += 0.01
robot.set_transform_params(origin)
print(f"1 cm on joint 4: max torque change {np.abs(robot.inverse_dynamics(q, zero, zero) - gravity0).max():.3f} N m")
robot.set_transform_params(origin0)

# Gravity torque is linear in mass and first moment: doubling both for every body doubles the holding torque.
doubled = inertia0.copy()
doubled[:, :4] *= 2.0
robot.set_inertia_params(doubled)
np.testing.assert_allclose(robot.inverse_dynamics(q, zero, zero), 2.0 * gravity0, rtol=1e-4, atol=1e-3)
robot.set_inertia_params(inertia0)
print("doubling every mass doubled the holding torque, with no rebuild")
