Kinematics (end-effector pose, Jacobian, Hessian)
=================================================

.. currentmodule:: RBDReference.RBDReference

Overview
--------
The kinematics family maps a configuration to the pose of one or more
end-effector frames and to the first and second derivatives of that pose.
The end effectors are chosen at generation time (``-t`` of
``grid-generate`` or ``ee_joint_names`` of ``register_robot``). The
``_runtime`` variants take the target joints and offsets as call arguments.

Signature
---------
.. code-block:: python

   pose = h.end_effector_pose(q)                 # (B, 6*NUM_EES): [xyz, rpy] per end effector
   J    = h.end_effector_pose_gradient(q)        # (B, 6*NUM_EES, NV)
   H    = h.end_effector_pose_hessian(q)         # (B, 6*NUM_EES, NV, NV)
   pose = h.end_effector_pose_runtime(q, ee_joint_names, ee_offsets)  # (B, NEE, 6)
   J    = h.end_effector_pose_gradient_runtime(q, ee_joint_names, ee_offsets)  # (B, NEE, 6, NV)
   pose7 = h.fk_batched(q, use_warp=False)       # NumPy only: (B, 7), first leaf pose

Inputs are ``(B, h.nq)``. The pose is ``[x, y, z, roll, pitch, yaw]`` per
end effector. Derivatives are taken with respect to the tangent coordinates,
so the Jacobian is ``6·NUM_EES × NV`` and the Hessian
``6·NUM_EES × NV × NV``; read ``NV`` from ``h.num_vel``. For a floating base
the six base columns are the twist components in Pinocchio order (local
linear velocity, then local angular velocity).

These are derivatives of the pose coordinates (position and RPY angles).
They are not Pinocchio's spatial frame Jacobian, which is on
:doc:`frame_jacobian`. RPY coordinates have chart singularities, so their
derivatives are not a globally nonsingular orientation representation.

Conventions and variants
------------------------

With ``output_convention="mujoco"`` the input configuration is
MuJoCo-convention. The pose is unchanged, the Jacobian's base columns are
expressed in the MuJoCo frame, and the Hessian is the symmetric coordinate
Hessian along the MuJoCo retraction, all computed in the kernel. Mimic
robots return derivatives in the reduced coordinates.

.. list-table:: Runtime targets
   :header-rows: 1
   :widths: 26 74

   * - Argument
     - Meaning
   * - ``ee_joint_names``
     - Target joints, leaf or intermediate. The default is all leaf joints.
   * - ``ee_offsets``
     - A list with one offset per target, or one offset for all targets,
       for example ``ee_offsets=[[0, 0, 0.1]]``. An offset is a local point
       ``[x, y, z]``, a homogeneous point ``[x, y, z, 1]`` or a 4×4 SE(3)
       tool transform in the target joint frame; the transform's rotation
       changes the returned orientation. ``None`` selects the frame origin.

Runtime results keep a separate target axis, unlike the flattened baked
outputs.

``fk_batched`` returns the first leaf's pose as ``[tx, ty, tz, qw, qx, qy,
qz]``, not a transform for every body. It reads ``q`` in the handle's
convention and returns the same pose in both. It
exists on the NumPy handle only, and is generated only for non-spherical
models with at most 32 joints. Use ``end_effector_pose`` otherwise.

The CUDA host entries are ``grid::end_effector_pose``,
``grid::end_effector_pose_gradient`` and ``grid::end_effector_pose_hessian``,
each with a ``_compute_only`` variant. The references are
``RBDReference.end_effector_pose``, ``end_effector_pose_gradient`` and
``end_effector_pose_hessian_analytic``, and the generators are
``grid_codegen/algorithms/_eepose_gradient_hessian.py`` and
``_eepose_runtime.py``.

Dispatch is a large share of a short pose evaluation. The release collection
includes floating-base pose cells where MuJoCo Warp is faster; see
:doc:`../../release_measurements` for the measured boundary and batch size.

Building and selecting targets
------------------------------

**Wheel-only · GPU.** Load the packaged arm with the operations you need::

   import grid_rbd

   h = grid_rbd.load_robot(
       grid_rbd.example_urdf("iiwa14"),
       algorithm_list=["end_effector_pose", "end_effector_pose_gradient",
                       "end_effector_pose_hessian"],
   )

Without named targets, the baked pose family uses the robot's leaf joints.
The runtime-target operations must be named in ``algorithm_list``; a runtime
target does not add an operation to an existing artifact. Close the handle
when finished. Registration and the list of built operations are on
:doc:`../python/robot_handle`.

For CUDA callers the header also generates ``multi_target_position`` and
``multi_target_position_gradient``, the positions of a batch of targets and
their Jacobian (:ref:`native-contact-frame-positions`).

Related pages: :doc:`frame_jacobian` for the geometric Jacobian of any frame,
:doc:`integrators_and_plant` for the end-effector position cost, and the
:doc:`support matrix <../../api_reference/cuda_support_status>`.
