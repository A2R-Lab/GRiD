URDFParser
==========

URDFParser reads a URDF file and returns a ``robot`` object with the links,
joints, motion subspaces, spatial inertias and joint transforms that the
reference algorithms and the code generator use. ``grid-generate`` and
``grid_rbd.register_robot`` call it themselves. Call it directly to see what
the generated code will assume, to work with RBDReference, or to diagnose a
URDF that fails to parse.

Usage
-----

.. code:: python

   from URDFParser import URDFParser

   parser = URDFParser()
   robot = parser.parse(urdf_filepath, floating_base=False, joint_ordering="pinocchio_order")

The complete signature is::

   parse(filename, floating_base=False, using_quaternion=True,
         joint_ordering="pinocchio_order", strict_inertial=False,
         reduce_couplings=True, planar_base=False)

Keep ``using_quaternion=True`` for the documented floating-base paths.
``joint_ordering`` sets the order of sibling joints in the depth-first walk
that assigns joint ids:

.. code:: python

   joint_ordering="pinocchio_order"    # DFS with Pinocchio-style sibling sorting (default)
   joint_ordering="urdf_order"         # DFS preserving the raw URDF sibling order
   joint_ordering="alphabetical_order" # DFS sorting sibling joints by joint name

A floating base adds a free-flyer root joint with Pinocchio's layout,
``q = [x, y, z, qx, qy, qz, qw, joints]`` and ``v = [vx, vy, vz, wx, wy, wz,
joints]``, on the parser, RBDReference and the generated code.

.. _parse-and-look-around:

Inspecting a model
~~~~~~~~~~~~~~~~~~

**Wheel-only · CPU.** Inspect the packaged iiwa14 from any directory.

.. code:: python

   from grid_rbd import example_urdf
   from URDFParser import URDFParser

   robot = URDFParser().parse(example_urdf("iiwa14"), floating_base=False)

   robot.get_num_pos(), robot.get_num_vel(), robot.get_num_bodies()
   [j.get_name() for j in robot.get_joints_ordered_by_id()]   # the input-vector order
   robot.get_parent_id_array()                                 # tree structure by joint id
   robot.get_S_by_id(3)                                        # motion subspace of joint 3
   robot.get_Imat_by_id(3)                                     # spatial inertia of body 3
   robot.get_Xmat_Func_by_id(3)(0.7)                           # joint transform at q3 = 0.7

For a robot with scalar joints and no mimic joints, joint order is coordinate
order. For any other model use ``get_joint_index_q(jid)`` and
``get_joint_index_v(jid)``: a spherical joint occupies several coordinates, a
planar or translation joint is decomposed, and a mimic body shares its
driver's coordinate.

Parser coordinates are not the packed CUDA layout. On every handle ``q`` is
``nq`` wide and velocities, accelerations and torques are ``nv`` wide; see
:doc:`../user_guide/cuda/input_output_abi`.

.. _checking-a-model-before-generating-code:

Checks before generating code
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Parse once with ``strict_inertial=True``. A moving body without a valid
  ``<inertial>`` block then raises before any compile.
* Confirm the joint types with ``robot.get_joints_ordered_by_id()``. A
  spherical joint makes ``get_num_pos()`` and ``get_num_vel()`` differ.
* Read the limits with ``get_joint_limits_by_id(jid)``. The Python handles
  expose the same values as ``joint_pos_limits`` and ``joint_effort_limits``.

Supported joint types
---------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Joint type
     - Treatment
   * - Revolute, continuous, prismatic
     - One coordinate. An arbitrary ``<axis>`` becomes a dense 6-vector
       motion subspace ``S``; a robot with only cardinal axes keeps the
       compact form.
   * - Fixed
     - Merged into the moving-body model. Its named frame remains available.
   * - Helical (screw)
     - One coordinate drives rotation about and translation along one axis,
       ``S = [axis; pitch·axis]``. The pitch is a ``pitch`` attribute on
       ``<axis>``, in metres per radian, as in Pinocchio's
       ``JointModelHelical``.
   * - Planar
     - Expanded into two prismatic joints and one continuous joint (next
       section).
   * - ``translation`` (alias ``cartesian``)
     - Expanded into three prismatic joints.
   * - Spherical
     - Quaternion position and a 3-wide tangent, so ``NQ != NV``.
       ``joint_is_spherical(jid)`` and ``robot_has_spherical()`` report it.
   * - Mimic
     - The body stays in the tree and its coordinate is tied to the
       independent driver. Chained mimics are flattened; a cycle raises
       ``MimicResolutionError``.

Closed kinematic loops are not supported by the parser.

.. code:: xml

   <joint type="helical">
     <axis xyz="0 0 1" pitch="0.05"/>
   </joint>

A mimic may also be a polynomial follower, GRiD's reading of the MuJoCo joint
equality. ``<mimic joint="l" polycoef="c0 c1 c2 c3 c4" q0="..."/>`` sets
``q = c0 + c1 (q_l - q0) + c2 (q_l - q0)^2 + c3 (q_l - q0)^3 + c4
(q_l - q0)^4``. At most four coefficients follow the constant, and trailing
zeros may be omitted. ``multiplier`` and ``offset`` are excluded, since they
describe the degree-one polynomial, which is stored as a plain mimic. The
multiplier ``dq/dq_l`` varies with the leader, so the joint's constant
accessors raise and consumers read ``coupling_alpha(q_l)`` with its first and
second derivatives. A chain through a polynomial follower is not supported.
``parse(..., reduce_couplings=False)`` returns the full spanning tree with
every follower independent and the couplings on ``robot.couplings``; the
reference projects that tree onto the independent coordinates. The generated
code evaluates the multiplier on the device. The operations implemented for
such a robot are on the :ref:`support matrix
<joint-and-interface-restrictions>`; the others are refused.

Planar joints and the planar base
---------------------------------

A URDF ``planar`` joint named ``J`` is decomposed when the file is parsed. It
becomes three one-coordinate joints, ``J__sub0`` (prismatic), ``J__sub1``
(prismatic) and ``J__sub2`` (continuous), joined by two massless links
``J__dummy0`` and ``J__dummy1``. The decomposition is exact, and every
algorithm sees three scalar joints.

* The coordinates are ``[px, py, theta]``, with ``nq = nv = 3``. ``px`` and
  ``py`` are translations along the first and second in-plane axes of the
  parent frame, and ``theta`` is the rotation about the plane normal.
* The velocity is ``[d px/dt, d py/dt, d theta/dt]``. The linear part is
  expressed in the parent frame, so it does not rotate with ``theta``.
* ``<axis>`` is the plane normal and defaults to ``0 0 1``. For a normal along
  a coordinate axis the in-plane axes are the other two coordinate axes in
  the order x, y, z, and the rotation is about the positive coordinate axis
  whatever the sign written in the file. For any other normal ``n`` the
  in-plane axes are ``R x`` and ``R y``, where ``R`` is the smallest rotation
  that takes ``z`` to ``n``, and the rotation is about ``n``.
* The joint ``<origin>`` is placed on ``J__sub0``. The other two sub-joints
  have an identity origin.
* ``<limit>`` on a planar joint is not read. All three coordinates are
  unbounded. ``<dynamics>`` damping and friction apply to each sub-joint.
* A planar joint cannot carry ``<mimic>``.

Pinocchio's ``JointModelPlanar`` describes the same mechanism with different
coordinates: ``q_pin = [x, y, cos(theta), sin(theta)]`` and a velocity
``[vx, vy, omega]`` expressed in the moving joint frame. With ``c = cos(theta)``
and ``s = sin(theta)`` the velocities are related by
``v_pin = [c vx + s vy, -s vx + c vy, d theta/dt]``, written ``v_pin = G v``
with ``G = blockdiag(Rz(theta)^T, 1)``. The accelerations then satisfy
``a_pin = G a + (dG/dt) v``, the generalized forces ``tau = G^T tau_pin`` and
the mass matrices ``M = G^T M_pin G``. Pinocchio's URDF reader ignores the
``<axis>`` of a planar joint and always uses the XY plane.

``parse(..., planar_base=True)`` attaches the URDF's root link to a ``world``
link through a planar joint named ``planar_base_joint`` with normal ``0 0 1``
and identity origin. The first three joints are then
``planar_base_joint__sub0``, ``__sub1`` and ``__sub2``, and the first three
coordinates are the base pose ``[px, py, theta]`` in the world frame.

* A planar base is not a floating base. ``robot.floating_base`` stays false,
  there is no quaternion, and no MuJoCo-convention kernels are generated.
  ``robot.planar_base`` records that the option was used.
* ``planar_base`` and ``floating_base`` cannot both be set.
* When the URDF root is already a link named ``world``, it must have exactly
  one child joint and that joint must be fixed. The fixed joint is replaced
  and its origin is kept on the first sub-joint. Any other explicit ``world``
  root raises ``URDFParseError``, as does a URDF that already uses the
  ``planar_base_joint`` names.

The option is ``register_robot(..., planar_base=True)`` on the NumPy, JAX and
PyTorch backends, ``describe_model(..., planar_base=True)``,
``build_artifact(..., planar_base=True)`` and ``grid-generate -p``
(``--planar-base``). It enters the build cache key only when set, so a
planar-base build and the fixed-base build of one URDF are separate cache
entries. The handle property ``planar_base`` and the generated constant
``grid::model::planar_base`` report a planar base found either way; see
:doc:`model_coordinates`.

.. _where-the-built-model-can-differ-from-the-file:

Where the built model differs from the file
-------------------------------------------

* Each roll, pitch and yaw component of a joint origin snaps to a multiple of
  pi/2 when the difference is strictly below 1e-5 radians and the multiple
  is between -4 and +4 inclusive, zero included. The transform builder also
  simplifies matrix coefficients at rational tolerance 1e-15. A small
  rotation can move a point several micrometres at the end of a chain.
* Welding a fixed joint composes its placement into its descendants and
  combines the body inertias.
* The spatial inertia builder simplifies the centre-of-mass skew matrix at
  rational tolerance 1e-12 and sets entries within 1e-10 of zero to zero. A
  missing inertial block is treated as massless in the default mode.
* A scalar-joint axis is normalized. A zero axis is invalid. The intermediate
  bodies of a planar or translation expansion are massless.
* After welding, and after a floating base is added, the parser assigns ids
  again by depth-first traversal. Under the default Pinocchio ordering it
  sorts siblings by child link name, then by joint name.

Parse options and errors
------------------------

* A file that is not well-formed XML raises ``URDFParseError`` with the line and
  column, before any robot is built. So does a model whose links do not form one
  tree: several root links, a loop, a link declared twice, or a joint that names
  a link the file does not declare. Without collision geometry the reader also accepts an
  undeclared namespace prefix, blank space before ``<?xml ...?>`` and ``--``
  inside a comment.
* A revolute, continuous, prismatic or helical joint without ``<axis>`` raises.
  The URDF default of ``1 0 0`` is not applied, so write the axis.
* ``strict_inertial=True`` rejects a missing or degenerate ``<inertial>``
  on a moving body with ``URDFParseError``. Root, base and dummy links are
  exempt. The default keeps parsing and warns.
* Through 0.7.7 a damaged file could load as a robot with fewer joints and no
  message. If a file that you have used is refused now, repair it, register the
  robot again, compare its joints with the ones you expect, and recompute
  results that came from a robot without them. ``grid_rbd.describe_model`` checks
  a file without a GPU.
* A parse failure raises; ``parse`` does not return ``None``. The typed
  exceptions are in ``errors.py``: ``URDFParseError``,
  ``UnsupportedJointTypeError`` and ``MimicResolutionError``. Missing files,
  malformed model fields and invalid options raise ``URDFParseError``, and a
  wrapped failure keeps its cause in ``__cause__``.
* Joint limits from the ``<limit>`` tags are available through
  ``get_joint_limits_by_id``, ``get_velocity_limit_by_id`` and
  ``get_effort_limit_by_id``.
* ``get_origin_params_ordered_by_id()`` returns the per-joint
  ``[x, y, z, r, p, y]`` origin table used by the runtime-transform feature.

Installation
------------

The parser is installed with GRiD's editable install. Standalone, it needs
``beautifulsoup4``, ``lxml``, ``numpy`` and ``sympy``:

.. code:: shell

   pip install -r requirements.txt

Robot API
---------

The accessor families below take ``XXX`` as one of:

* ``joint``: a joint object (see the joint API below)
* ``link``: a link object (see the link API below)
* ``Xmat``: a sympy spatial transform with coordinates defined by its
  joint (a 4x4 homogeneous version and its first and second derivatives also
  exist, for example ``d2Xmat_hom``)
* ``Xmat_Func``: a function returning a numpy matrix for a value of the free
  variable (again with homogeneous and derivative variants)
* ``Imat``: a numpy 6x6 spatial inertia matrix
* ``S``: a numpy motion subspace, shape ``(6,)`` for a scalar joint and
  multiple columns for a multi-DoF joint

.. code:: python

   # A single object by its ID or by its name as defined in the URDF
   get_XXX_by_id(lid) # jid for joints 
   get_XXX_by_name(name)
   # A list of the objects that occur in the given bfs level (get_S_by_bfs_level has no s)
   get_XXXs_by_bfs_level(level)
   # A list of the object ordered by their IDs or by their names as defined in the URDF
   # Note: The base link/inertia exists at index -1 and so will appear at the beginning of the list
   get_XXXs_ordered_by_id(reverse = False)
   get_XXXs_ordered_by_name(reverse = False)
   # A dictionary of objects by their ID or by their name as defined in the URDF
   # Note: The base link/inertia exists at index -1
   get_XXXs_dict_by_id()
   get_XXXs_dict_by_name()

The API also includes the following functions:

.. code:: python

   # get the robot name
   get_name()
   # get the robot type (if applicable)
   is_serial_chain()
   # get the number of positions and velocities in the robot state as well as numbers of links and joints
   # Do not infer coordinate widths from the number of joints or bodies.
   # Each independent quaternion joint adds one position coordinate over NV.
   # Mimic joints add bodies, not independent coordinates.
   get_num_pos()
   get_num_vel()
   get_num_bodies() # effective moving bodies; excludes the fixed world base
   get_num_joints()
   get_num_links()
   get_num_links_effective() # num_links - 1 (base link is not used in many RBD algorithms when fixed)
   get_joint_index_q(jid) # scalar index or list of position indices
   get_joint_index_v(jid) # scalar index or list of tangent indices
   # get the max bfs_level
   get_max_bfs_level()
   # get the IDs at a given bfs level and the bfs level for a given id
   get_ids_by_bfs_level(level)
   get_bfs_level_by_id(jid)
   # get the ID of the parent(s) of a given link(s) by id
   get_parent_id(lid)
   get_parent_ids(lids)
   get_unique_parent_ids(lids) # remove duplicates
   # get the full list of parents ordered by id
   get_parent_id_array()
   # test if there is a repeated parent by ids
   has_repeated_parents(jids)
   # get the subtree IDs for a given id and total count and test if in a subtree
   get_subtree_by_id(jid)
   get_total_subtree_count()
   get_is_in_subtree_of(jid,jid_of)
   # get the ancestor IDs for a given id and total count and test if an ancestor
   get_ancestors_by_id(jid)
   get_total_ancestor_count()
   get_is_ancestor_of(jid,jid_of)
   # get all joints that have parent link name as the parent or child link name as the child
   get_joints_by_parent_name(parent_name)
   get_joints_by_child_name(child_name)
   # get the joint that has parent link name as the parent and child link name as the child
   get_joint_by_parent_child_name(parent_name,child_name)
   # see if the following joints have the same S (useful for codegen)
   are_Ss_identical(jids)

Joint API
---------

.. code:: python

   # get the name, id, and bfs of the joint
   get_name()
   get_id()
   get_bfs_id()
   get_bfs_level()
   # get the parent and child link name
   get_parent()
   get_child()
   # get the Xmat or Xmat_Func for this joint as defined above
   get_transformation_matrix()
   get_transformation_matrix_function()
   # get the S for this joint as defined above
   get_joint_subspace()
   # get the velocity damping coefficent for this joint
   get_damping()

Link API
--------

.. code:: python

   # get the name, id, and bfs of the link
   get_name()
   get_id()
   get_bfs_id()
   get_bfs_level()
   # get the link's spatial inertia matrix
   get_spatial_inertia()
