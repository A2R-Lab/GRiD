"""Named end-effector targets: choose the frame by joint name, per call or at build time.

By default the end-effector methods report the leaf frames of the robot. A tool
flange, a gripper centre point or a sensor mount is selected by the name of a
URDF joint, in one of two ways.

Per call: ``end_effector_pose_runtime(q, ee_joint_names=, ee_offsets=)`` and its
gradient take a moving joint and a point in that joint's frame, on a default
build and on all three backends. Use it when the target changes online.

At build time: ``ee_joint_names=[...]`` is a build option and also accepts a
fixed joint, such as a flange. ``end_effector_pose``, its gradient and its
Hessian then report that frame. The option is part of the cache key, so each
choice of targets is its own build.
"""
import numpy as np

import grid_rbd

URDF = grid_rbd.example_urdf("iiwa14")
WRIST, FLANGE = "iiwa_joint_7", "iiwa_joint_ee"   # the flange is fixed to the wrist link, 45 mm along its z axis
flange_in_wrist = np.array([0.0, 0.0, 0.045], dtype=np.float32)

rng = np.random.default_rng(0)
q = rng.uniform(-1.0, 1.0, (4, 7)).astype(np.float32)

# Per call, on the default build: the wrist frame origin, then the flange point in that frame.
robot = grid_rbd.load_robot(URDF)
wrist = robot.end_effector_pose_runtime(q, ee_joint_names=[WRIST])                               # (B, 1, 6): xyz, rpy
flange = robot.end_effector_pose_runtime(q, ee_joint_names=[WRIST], ee_offsets=[flange_in_wrist])
jacobian = robot.end_effector_pose_gradient_runtime(q, ee_joint_names=[WRIST], ee_offsets=[flange_in_wrist])
print("wrist xyz: ", wrist[0, 0, :3])
print("flange xyz:", flange[0, 0, :3], " Jacobian", jacobian.shape)                              # (B, 1, 6, nv)

# At build time: the option is the subject here, so this is the one place a second build is requested.
baked = grid_rbd.register_robot("iiwa14_flange", URDF, ee_joint_names=[FLANGE],
                                algorithm_list=["end_effector_pose", "end_effector_pose_gradient"])
pose = baked.end_effector_pose(q)            # (B, 6), the flange
grad = baked.end_effector_pose_gradient(q)   # (B, 6, nv)
print("baked pose", pose.shape, "gradient", grad.shape)

# The two routes reach the same frame, and the flange sits 45 mm from the wrist origin.
np.testing.assert_allclose(pose, flange[:, 0], atol=1e-5)
np.testing.assert_allclose(np.linalg.norm(flange[:, 0, :3] - wrist[:, 0, :3], axis=1), 0.045, atol=1e-5)
print("runtime and baked targets agree; the flange is 0.045 m from the wrist origin")
