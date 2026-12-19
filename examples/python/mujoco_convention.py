"""MuJoCo coordinates on a floating base: robot.mujoco next to the standard interface, with a world-frame push."""
import numpy as np

import grid_rbd
from grid_rbd import conventions

robot = grid_rbd.load_robot(grid_rbd.example_urdf("go2"), floating_base=True)
mj = robot.mujoco  # a per-call view of the same build: MuJoCo layouts in, MuJoCo layouts out
# use_joint_dynamics defaults to off here and on only under output_convention="mujoco" at registration; a view changes neither.

rng = np.random.default_rng(0)
qpos = np.zeros(robot.nq)
qpos[:3] = [0.2, -0.1, 0.4]
qpos[3:7] = [0.8, 0.2, -0.4, 0.4]                  # base quaternion [w, x, y, z], a unit quaternion away from identity
qpos[7:] = rng.uniform(-0.5, 0.5, robot.nq - 7)
qvel = rng.uniform(-1.0, 1.0, robot.nv)            # base linear velocity in the world frame, the rest as in GRiD
qfrc = rng.uniform(-5.0, 5.0, robot.nv)            # generalized force, base force in the world frame

# The same state in GRiD's layout: quaternion [x, y, z, w], base linear velocity and force in the body frame.
descriptor = robot.model_descriptor
q = conventions.q_from_mujoco(qpos, descriptor=descriptor)
v = conventions.v_from_mujoco(q, qvel, descriptor=descriptor)
u = conventions.v_from_mujoco(q, qfrc, descriptor=descriptor)             # a force rotates like a velocity: the map is orthogonal
print("qpos[3:7] =", qpos[3:7], " q[3:7] =", q[3:7])


def qacc_from_standard(qdd):
    # The converter includes the acceleration from the rotating base frame.
    return conventions.a_to_mujoco(q, v, qdd[0], descriptor=descriptor)


qacc = mj.forward_dynamics(qpos[None], qvel[None], qfrc[None])
qdd = robot.forward_dynamics(q[None], v[None], u[None])
error_free = np.abs(qacc[0] - qacc_from_standard(qdd)).max()
print("no load: max |qacc - converted qdd| =", error_free)

# With the acceleration omitted, inverse dynamics is MuJoCo's qfrc_bias.
qfrc_bias = mj.inverse_dynamics(qpos[None], qvel[None])
print("qfrc_bias[:6] =", qfrc_bias[0, :6])

# A push on the front right calf, MuJoCo's xfrc_applied: one [force; torque] row per body, in world axes,
# acting at the body's centre of mass and held fixed in the world.
bodies = robot.project_body_names()
xfrc = np.zeros((1, robot.nb, 6))
xfrc[0, bodies.index("FR_calf"), :3] = [2.0, -1.0, 4.0]
qacc_push = mj.forward_dynamics(qpos[None], qvel[None], qfrc[None], f_ext=xfrc)

# The standard interface takes link-frame wrenches, [torque; force] about the link origin. Convert, then call.
link_wrench = robot.xfrc_to_link_wrench(q[None], xfrc)
qdd_push = robot.forward_dynamics(q[None], v[None], u[None], f_ext=link_wrench)

error_push = np.abs(qacc_push[0] - qacc_from_standard(qdd_push)).max()
print("the push changes qacc by up to", np.abs(qacc_push - qacc).max())
print("with the push: max |qacc - converted qdd| =", error_push)
# Float32 solves of one system in two coordinate sets: agreement to 1e-4 of the acceleration scale.
assert max(error_free, error_push) < 1e-4 * np.abs(qacc_push).max()
