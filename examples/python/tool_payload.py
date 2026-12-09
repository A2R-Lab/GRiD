"""Tools and payloads: weld a rigid tool to a link at runtime, with no recompile.

A rigid tool has two effects. Its mass and inertia fold into the link it is
attached to, so the dynamics and their gradients see the composite body. Its
tip becomes a frame that the runtime end-effector methods report. A robot built
with ``enable_tool=True`` gets ``attach_tool``, ``detach_tool`` and
``tool_fext``; the last maps a world-aligned wrench at the tool tip to the
``f_ext`` argument of the dynamics.
"""
import numpy as np

import grid_rbd

WRIST = "iiwa_joint_7"
# algorithm_list keeps the build to the two kernels this script calls.
robot = grid_rbd.register_robot("iiwa14_tool", grid_rbd.example_urdf("iiwa14"), enable_tool=True,
                                algorithm_list=["inverse_dynamics", "end_effector_pose_runtime"])

q = np.linspace(0.1, 0.6, robot.nq, dtype=np.float32)[None, :]
zero = np.zeros((1, robot.nv), dtype=np.float32)
bare_torque = robot.inverse_dynamics(q, zero, zero)             # holds the pose with no tool
bare_pose = robot.end_effector_pose_runtime(q, ee_joint_names=[WRIST])

# 1. Payload: a 2 kg mass, 8 cm out along the wrist z axis. The tip frame is placed at its centre of mass.
mass, com = 2.0, [0.0, 0.0, 0.08]
tip = np.eye(4)
tip[:3, 3] = com
robot.attach_tool(WRIST, mass=mass, com=com, tip_transform=tip)
loaded_torque = robot.inverse_dynamics(q, zero, zero)
print("holding torque change from the payload:", np.round(loaded_torque - bare_torque, 3)[0])

# 2. Tip frame: with a tool attached, the runtime end-effector pose reports its tip.
tip_pose = robot.end_effector_pose_runtime(q)
print("wrist xyz:", bare_pose[0, 0, :3], " tool tip xyz:", tip_pose[0, 0, :3])

# 3. Tip wrench: [moment, force] in world axes at the tip. Here, a hand that carries the payload's weight.
lift = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, mass * 9.81]], dtype=np.float32)
supported_torque = robot.inverse_dynamics(q, zero, zero, f_ext=robot.tool_fext(q, lift))

# Supporting the payload at its centre of mass leaves the arm holding only itself.
np.testing.assert_allclose(supported_torque, bare_torque, atol=2e-3)
robot.detach_tool()
print("a lift of m g at the payload's centre of mass restores the bare holding torque")
