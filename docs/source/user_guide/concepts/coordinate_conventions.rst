Coordinate conventions across libraries
=======================================

GRiD, Pinocchio and MuJoCo describe the same robot state with different
vectors. The physical state is the same. What differs is how each joint type
stores its configuration, and in which frame the velocity of a moving base is
expressed. This page states the three conventions side by side, gives the
maps between them, and records why each library made its choice.

GRiD's own layout is specified in :doc:`../../api_reference/model_coordinates`.
The MuJoCo output convention that GRiD can serve natively is described in
:doc:`mjx_convention`.

Configuration and velocity per joint type
-----------------------------------------

``nq`` is the number of configuration entries of the joint and ``nv`` the
number of velocity entries.

.. list-table::
   :header-rows: 1
   :widths: 16 28 28 28

   * - Joint
     - GRiD
     - Pinocchio
     - MuJoCo
   * - Revolute with limits
     - Angle. ``nq = nv = 1``.
     - Angle. ``nq = nv = 1``.
     - Hinge: angle. ``nq = nv = 1``.
   * - Continuous (unbounded revolute)
     - Angle. ``nq = nv = 1``.
     - ``(cos, sin)``. ``nq = 2``, ``nv = 1``.
     - Hinge: angle. ``nq = nv = 1``.
   * - Prismatic
     - Displacement. ``nq = nv = 1``.
     - Displacement. ``nq = nv = 1``.
     - Slide: displacement. ``nq = nv = 1``.
   * - Spherical
     - Unit quaternion ``[x, y, z, w]``, local angular velocity.
       ``nq = 4``, ``nv = 3``.
     - Unit quaternion ``[x, y, z, w]``, local angular velocity.
       ``nq = 4``, ``nv = 3``.
     - Ball: unit quaternion ``[w, x, y, z]``, local angular velocity.
       ``nq = 4``, ``nv = 3``.
   * - Planar joint or planar base
     - ``[px, py, theta]``, velocity ``[vx, vy, omega]`` with the
       translation rates in the parent frame. ``nq = nv = 3``.
     - ``[x, y, cos, sin]``, velocity ``[vx, vy, omega]`` with the
       translation rates in the body frame. ``nq = 4``, ``nv = 3``.
     - No planar joint. Two slides and a hinge give ``[x, y, theta]`` with
       parent-frame rates. ``nq = nv = 3``.
   * - Floating base
     - ``[x, y, z, qx, qy, qz, qw]``, velocity ``[v; omega]`` with both
       parts in the body frame. ``nq = 7``, ``nv = 6``.
     - ``[x, y, z, qx, qy, qz, qw]``, velocity ``[v; omega]`` with both
       parts in the body frame. ``nq = 7``, ``nv = 6``.
     - Free joint: ``[x, y, z, qw, qx, qy, qz]``, velocity ``[v; omega]``
       with ``v`` in the world frame and ``omega`` in the body frame.
       ``nq = 7``, ``nv = 6``.

GRiD follows Pinocchio for the quaternion joints and differs from it for the
two joints that Pinocchio stores as ``(cos, sin)``. GRiD and MuJoCo agree on
every scalar joint and differ on the floating base.

The maps
--------

Each difference is a map on the configuration and a linear map on the
velocity. Forces transform by the inverse transpose of the velocity map, and
each derivative index contracts with the matching factor.

Continuous joint, GRiD to Pinocchio
   The configuration map is ``theta`` to ``(cos theta, sin theta)``, with
   Jacobian ``[-sin theta, cos theta]``. The velocity is unchanged. The
   inverse is ``atan2(sin, cos)``, which returns the angle in
   ``(-pi, pi]``: the number of turns is not recoverable from Pinocchio's
   storage.

Planar joint, GRiD to Pinocchio
   The configuration map is ``[px, py, theta]`` to
   ``[px, py, cos theta, sin theta]``. The translation rates rotate from the
   parent frame into the body frame:

   .. code-block:: text

      [vx_body]   [ cos theta   sin theta ] [vx_parent]
      [vy_body] = [-sin theta   cos theta ] [vy_parent]

   and ``omega`` is unchanged. The map depends on ``theta``, so
   accelerations and derivatives pick up its time derivative.

Floating base, GRiD to MuJoCo
   The quaternion is reordered from ``[x, y, z, w]`` to ``[w, x, y, z]``.
   The linear velocity rotates from the body frame into the world frame,
   ``v_world = R v_body`` with ``R`` the base orientation, and the angular
   velocity is unchanged. On the six base velocity entries this is
   ``G = blockdiag(R, I)``, which is orthogonal. :doc:`mjx_convention` lists
   the resulting transform of every GRiD output, including the
   ``omega x v`` term that the acceleration picks up.

Fixed-base robots built from revolute joints with limits and prismatic
joints need no conversion in any direction.

The floating step Hessian
-------------------------

For Euler and semi-implicit Euler, let G be the step gradient evaluated at
the current state and control. In GRiD's native convention, H[o,a,b] is
the derivative of G[o,b] along tangent direction a. Each gradient uses
the input tangent basis at its own state and the output tangent basis at
its own predicted next state. A finite-difference check therefore perturbs
the configuration by retraction and recomputes the whole step gradient.

Each input axis has three blocks of width nv (configuration tangent, velocity,
control). Output rows consist of nv position-tangent and nv velocity entries.
The last two axes have different roles and may be asymmetric on a free base.
A Hessian of a shooting defect expressed at a fixed reference pose also
requires derivatives of the change of chart.

GRiD 0.7.3 and earlier versions with this API read the two acceleration
derivative axes in reverse order in the floating semi-implicit position
rows. Version 0.7.4 corrects both position lookups. Consumers of generated headers
must regenerate and rebuild to receive it.

A separate float32 check on a tilted floating iiwa14 with zero base wrench
at dt = 0.0125 found an absolute velocity-row discrepancy of 1.24e-4
against a double-precision gradient difference. Two terms in the acceleration
Hessian partially cancel on that input. This is a measured example rather
than a bound for other states or robots.

Converting in code
------------------

``grid_rbd.conventions`` holds the maps as numpy functions. It needs no GPU
and no compiler, and it imports neither Pinocchio nor MuJoCo.

.. code-block:: python

   import pinocchio as pin
   from grid_rbd import conventions, describe_model

   descriptor = describe_model("robot.urdf", floating_base=True)
   pin_model = pin.buildModelFromUrdf("robot.urdf", pin.JointModelFreeFlyer())
   to_pin = conventions.PinocchioMap(descriptor, pin_model)

   q_pin = to_pin.q_to_pinocchio(q)
   v_pin = to_pin.v_to_pinocchio(q, v)
   tau = to_pin.tau_from_pinocchio(q, pin.rnea(pin_model, pin_model.createData(), q_pin, v_pin, a_pin))

``PinocchioMap`` pairs the joints of the two models by name, so the libraries
may order them differently. It pairs a GRiD floating base with a Pinocchio
free-flyer root and a GRiD planar base with a Pinocchio planar root, and it
refuses two models that are not the same robot. It provides the
configuration, velocity, acceleration and generalized force maps in both
directions, the velocity matrix ``P(q)`` with ``v_pin = P v``, and the
Jacobian of the configuration map. A handle's ``model_descriptor`` property
works in place of ``describe_model``.

For MuJoCo, ``q_to_mujoco``, ``q_from_mujoco``, ``v_to_mujoco`` and
``v_from_mujoco`` convert the floating base block of one state. Pass ``descriptor=grid_rbd.describe_model(...)`` to either configuration
helper to reorder spherical joint quaternions as well. Both models must have
the same independent joints in the same order. Without a descriptor the
helpers preserve every entry after the free base. To get
GRiD's outputs in the MuJoCo convention, use ``handle.mujoco`` or
``output_convention="mujoco"`` instead: the generated kernels have
MuJoCo-convention twins and need no conversion in user code
(:doc:`mjx_convention`).

Two cases are outside these functions. A mimic follower owns no GRiD
coordinate, so a force cannot be converted from GRiD to a Pinocchio model
that keeps the follower as its own joint. A planar or floating joint that is
not the root is split into scalar joints by GRiD and cannot be paired with a
Pinocchio joint.

Why the conventions differ
--------------------------

Each choice gives something up.

Angle or ``(cos, sin)`` for an unbounded rotation
   An angle is a minimal coordinate: ``nq = nv``, the state is a plain
   vector, and a difference of two configurations is a subtraction. It is
   not unique, since ``theta`` and ``theta + 2 pi`` are the same pose, so an
   interpolation or a distance has to decide whether to wrap. ``(cos, sin)``
   is unique and never wraps, which is what Pinocchio's Lie group operations
   want. It costs an extra entry, a unit-norm constraint that integration
   must preserve, and a configuration that can no longer be differenced by
   subtraction. GRiD keeps the angle because its kernels and its users'
   optimizers treat the scalar joints as a flat vector, and it documents
   that configuration differences on continuous joints are not wrapped
   (:doc:`../../api_reference/integration_conventions`).

Body-frame or parent-frame planar velocity
   Pinocchio treats the planar joint as the group SE(2) and uses the body
   velocity, as it does for every joint. GRiD decomposes a planar joint into
   two prismatic joints and a continuous joint, so its rates are those of
   the scalar joints, which are expressed in the parent frame. The
   decomposition reuses the scalar joint kernels unchanged. MuJoCo models
   built from two slides and a hinge make the same choice.

World-frame or body-frame linear velocity of a floating base
   With body-frame velocity the base is an ordinary joint of the spatial
   algebra: the six entries are one twist in one frame, and the recursive
   algorithms need no special case. Pinocchio and GRiD do this. MuJoCo
   stores the linear part in the world frame, so the position derivative is
   the velocity itself and integrating the position is an addition. The
   price is a rotation between the stored velocity and the twist the
   dynamics use.

Quaternion order
   ``[x, y, z, w]`` is the order of Eigen's coefficient storage, which
   Pinocchio inherits, and of ROS messages. ``[w, x, y, z]`` is the order
   of the mathematical notation, which MuJoCo uses. Neither has a numerical
   advantage. The conversion is a relabel and the mistake it invites is
   silent, since a misordered unit quaternion is still a unit quaternion.

GRiD's position is to keep its conventions and convert at the boundary. Its
choices are the ones that keep every scalar joint minimal and every base
velocity a twist, and changing them would move every output of the library.

Inspecting the fitted geometry
------------------------------

For a fixed-base tree of revolute, continuous or prismatic joints, use :func:`grid_rbd.conventions.built_geometry` with a source URDF
in well-formed XML. Pass ``artifact=prepared`` with a
:class:`grid_rbd._artifacts.ConsumerArtifact` to read the public (finest) sphere
tier directly from its validated generated header. The source URDF must match
the recorded SHA256. A pre-spherized cover has no fitted spacing.
Alternatively, ``preview_sphere_resolution_m=0.05`` fits a source preview.
The returned ``sphere_source`` distinguishes those two cases.

.. code-block:: python

   from grid_rbd import load_artifact
   from grid_rbd.conventions import built_geometry

   prepared = load_artifact("my_consumer", "gen3")
   view = built_geometry("gen3.urdf", artifact=prepared)

Linear mimic joints are supported. The companion contains the existing
model descriptor, a placement for every retained joint and welded frame, and
one list of fitted sphere centres and radii in the retained link frames.

For each placement, the origin report gives the translation difference in
metres and the relative rotation angle in radians. Both compare the path from
the same retained parent at zero displacement. A welded chain therefore
contributes its full transform on both sides.

:func:`grid_rbd.conventions.kinematic_urdf` writes this nominal geometry as
a URDF string for pose and clearance checks. The export contains joint axes,
joint limits and fitted collision spheres. It omits inertials, visuals and
actuation. The generator drops base-link spheres, so the export omits them.
Use this export with other tools. Reimporting a composed fixed chain into
GRiD can snap a rotation again if it lands within the parser's 1e-5 grid
tolerance. Provide the original URDF and its collision mesh files when fitting
spheres. Run ``docs/examples/gen3_clearance.py path/to/gen3.urdf`` with
Pinocchio to compare the same cover at source and baked placements.

To reproduce the mesh example with an installed wheel, download the
:download:`clearance script <../../../examples/gen3_clearance.py>` and the
:download:`Gen3 URDF <../../../../grid_assets/robots/gen3.urdf>` into one
directory. The pinned Kinova checkout supplies the meshes. With Pinocchio and
the COLLADA reader (pycollada) installed, run from the download directory::

    git clone https://github.com/Kinovarobotics/ros2_kortex.git /tmp/ros2_kortex
    git -C /tmp/ros2_kortex checkout ca433b079d672100cb1d42ee27049da548c08e2c
    python gen3_clearance.py gen3.urdf \
        --kortex-description /tmp/ros2_kortex/kortex_description

The example rewrites the mesh locations in a temporary copy and fits a source
preview. To compare the cover shipped inside an existing artifact, use the
exact XML file from preparation and the registered consumer and artifact names.
For a Gen3 artifact registered as ``geometry/gen3`` in a private cache::

    GRID_RBD_CACHE_DIR=/path/to/cache python gen3_clearance.py \
        /path/to/prepared-input.urdf --artifact geometry gen3

Both modes apply the same joint configuration to the exported and source
models, then compare sphere centres and clearance against the same obstacle.
The placement comparison can also run during generation::

    grid-generate grid_assets/robots/gen3.urdf --algorithm-list end_effector_pose \
        --report-origins --warn-origin-rad 0.000005 -o /tmp/gen3.cuh

The report lists each joint's translation and rotation differences relative to
its retained parent. Warning limits are optional and independent. Use
--warn-origin-m for translation in metres. A zero limit warns on every strictly
positive difference. Generation uses the same transforms at every limit.
