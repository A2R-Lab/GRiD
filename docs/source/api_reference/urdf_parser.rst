Inspecting a robot model with URDFParser
========================================

``grid-generate`` and ``grid_rbd.register_robot`` parse the URDF themselves,
so the parser is rarely called directly. Call it directly to see what the
generated code will assume, to write or check a reference algorithm in
RBDReference, or when a URDF fails to parse.

Parse and look around
---------------------

.. code:: python

   from URDFParser import URDFParser

   robot = URDFParser().parse("grid_assets/robots/iiwa14.urdf", floating_base=False)

   robot.get_num_pos(), robot.get_num_vel(), robot.get_num_bodies()
   [j.get_name() for j in robot.get_joints_ordered_by_id()]   # the input-vector order
   robot.get_parent_id_array()                                 # tree structure by joint id
   robot.get_S_by_id(3)                                        # motion subspace of joint 3
   robot.get_Imat_by_id(3)                                     # spatial inertia of body 3
   robot.get_Xmat_Func_by_id(3)(0.7)                           # joint transform at q3 = 0.7

Parse failures raise ``URDFParseError`` with the underlying cause instead of
returning ``None``. For this scalar-joint, non-mimic robot, joint order is coordinate order and
matches Pinocchio's by default (``joint_ordering="pinocchio_order"``).
For general models use ``get_joint_index_q(jid)`` and
``get_joint_index_v(jid)``: spherical joints occupy multiple coordinates,
planar/translation joints decompose, and mimic bodies share driver coordinates.
A floating base
(``floating_base=True``) prepends the free-flyer root: seven position
coordinates (position plus a unit quaternion, ``xyzw``) and six velocities.

Checking a model before generating code
---------------------------------------

* Parse with ``strict_inertial=True`` once. A real moving body without a valid
  ``<inertial>`` block raises (root/base and dummy links are exempt), before
  spending a compile on it.
* Confirm the joint types you expect with ``robot.get_joints_ordered_by_id()``;
  chained mimic relations resolve to their driving joint without removing
  the dependent bodies, and a spherical joint
  makes ``get_num_pos()`` and ``get_num_vel()`` differ.
* Joint limits are available as ``get_joint_limits_by_id(jid)`` and friends and
  are what the Python handles expose as ``joint_pos_limits`` and
  ``joint_effort_limits``.

The complete method list, the joint-type notes (including helical joints and
arbitrary axes) and the parse options are on the
:doc:`URDFParser API page <urdf>`.

Parser coordinates are not the packed CUDA ABI. Before constructing floating
or spherical dynamics inputs, read :doc:`../user_guide/python/input_output_abi` and
:doc:`../user_guide/python/robot_handle`: ``q`` is ``nq`` wide and velocities, accelerations and
torques are ``nv`` wide on every wrapper surface.

Where the built model can differ from the file
----------------------------------------------

* A joint's origin roll, pitch and yaw components each snap to a multiple of
  pi/2 when the difference is strictly below 1e-5 radians and the multiple is
  between -4 and +4 inclusive. This includes zero. The transform builder also
  simplifies matrix coefficients at rational tolerance 1e-15. A small rotation
  can move a point several micrometres at the end of a chain.
* Welding a fixed joint composes its placement into its descendants and combines
  body inertias. Its named frame remains available. A mimic follower retains a
  body, while the default reduced layout assigns its motion to its driver.
* The spatial inertia builder simplifies the centre-of-mass skew matrix at
  rational tolerance 1e-12 and sets entries within absolute 1e-10 of zero to
  zero. A missing inertial block is treated as massless in the default mode.
* A general scalar-joint axis is normalized. A zero axis is invalid. A planar
  joint expands into two translations in its plane and a rotation about the
  normal. A translation joint expands into three prismatic joints. Intermediate
  bodies in these expansions are massless.
* A requested floating base adds a free-flyer root. After welding, the parser
  assigns IDs again by depth-first traversal. Under the default Pinocchio
  ordering it sorts siblings by child link name, then by joint name.
