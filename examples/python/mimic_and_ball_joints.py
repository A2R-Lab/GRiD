"""Two joint classes beyond revolute chains: a mimic (coupled) joint and a ball joint, each from a small URDF string."""
import numpy as np

import grid_rbd

LINK = ('<link name="{0}"><inertial><origin xyz="0.1 0.02 0.15"/><mass value="{1}"/>'
        '<inertia ixx="0.02" ixy="0" ixz="0" iyy="0.03" iyz="0" izz="0.01"/></inertial></link>')
MIMIC_URDF = ('<robot name="coupled_fingers"><link name="palm"/>' + LINK.format("left", 0.5) + LINK.format("right", 0.4)
              + '<joint name="drive" type="revolute"><parent link="palm"/><child link="left"/>'
              '<origin xyz="0 0.05 0"/><axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="10" velocity="5"/></joint>'
              '<joint name="follow" type="revolute"><parent link="palm"/><child link="right"/>'
              '<origin xyz="0 -0.05 0"/><axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="10" velocity="5"/>'
              '<mimic joint="drive" multiplier="-1.0" offset="0.1"/></joint></robot>')
BALL_URDF = ('<robot name="ball_wrist"><link name="base"/>' + LINK.format("arm", 1.0) + LINK.format("hand", 0.3)
             + '<joint name="shoulder" type="revolute"><parent link="base"/><child link="arm"/>'
             '<axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="20" velocity="5"/></joint>'
             '<joint name="wrist" type="spherical"><parent link="arm"/><child link="hand"/>'
             '<origin xyz="0 0 0.3"/></joint></robot>')

rng = np.random.default_rng(0)


def equations_of_motion_residual(robot, q):
    """max |M qdd + c - u| for random velocities and forces, relative to the force scale."""
    qd = rng.uniform(-1.0, 1.0, (len(q), robot.nv)).astype(np.float32)
    u = rng.uniform(-2.0, 2.0, (len(q), robot.nv)).astype(np.float32)
    qdd = robot.forward_dynamics(q, qd, u)
    residual = np.einsum("bij,bj->bi", robot.crba(q), qdd) + robot.inverse_dynamics(q, qd) - u
    return np.abs(residual).max() / np.abs(u).max()


# A mimic joint follows its leader, q_follow = multiplier * q_drive + offset, and owns no coordinate.
# The robot has two moving joints and one degree of freedom; every input and output is in that one coordinate.
mimic = grid_rbd.load_robot(urdf_string=MIMIC_URDF)
print("mimic: nq =", mimic.nq, " nv =", mimic.nv, " bodies =", mimic.nb)
for joint in mimic.model_descriptor["joints"]:
    print("  joint", joint["name"], "owns a coordinate:", joint["owns_coordinates"], " mimic:", joint["mimic"])
q = rng.uniform(-0.5, 0.5, (4, mimic.nq)).astype(np.float32)
mimic_error = equations_of_motion_residual(mimic, q)
print("mimic: max |M qdd + c - u| / max |u| =", mimic_error)

# A ball joint has a unit quaternion [x, y, z, w] in q and a body-frame angular velocity in qd, so nq = nv + 1.
# The generator covers part of the method list for a ball joint. A default load asks for all of it and is
# refused before anything compiles; name the methods to build with algorithm_list.
try:
    grid_rbd.load_robot(urdf_string=BALL_URDF)
except NotImplementedError as error:
    print("ball, default load refused:", str(error)[:71], "...")
ball = grid_rbd.load_robot(urdf_string=BALL_URDF, algorithm_list=["forward_dynamics", "inverse_dynamics", "crba"])
print("ball: nq =", ball.nq, " nv =", ball.nv)
for kind, q_start, v_start, width_q, width_v in ball.configuration_layout:
    print("  block", kind, "q[%d:%d]" % (q_start, q_start + width_q), "qd[%d:%d]" % (v_start, v_start + width_v))
start = next(q_start for kind, q_start, *_ in ball.configuration_layout if kind == "spherical")
q = rng.uniform(-0.5, 0.5, (4, ball.nq)).astype(np.float32)
quaternion = rng.normal(size=(4, 4))
q[:, start:start + 4] = quaternion / np.linalg.norm(quaternion, axis=1, keepdims=True)
ball_error = equations_of_motion_residual(ball, q)
print("ball: max |M qdd + c - u| / max |u| =", ball_error)

# Forward dynamics, the mass matrix and the bias force are three float32 kernels: 5e-4 of the force scale.
assert mimic_error < 5e-4 and ball_error < 5e-4
