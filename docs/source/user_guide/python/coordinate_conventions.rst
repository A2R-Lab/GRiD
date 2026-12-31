Conventions
===========

This page states the widths and layouts of the arrays a handle takes and
returns, and how GRiD's coordinates relate to those of Pinocchio and MuJoCo.
:doc:`../../api_reference/model_coordinates` is the reference for joint
indices and named frames. :doc:`mjx_convention` describes the interfaces that
take and return MuJoCo's coordinates directly.

Widths and layouts
------------------

Every handle exposes three read-only widths.

.. list-table::
   :header-rows: 1
   :widths: 14 22 64

   * - Name
     - Alias
     - Meaning
   * - ``nq``
     - ``num_joints``
     - Configuration width of ``q``, shape ``(B, nq)``. A floating root
       adds seven entries (position and quaternion). A spherical joint
       contributes four. The alias counts coordinates, not physical joints.
   * - ``nv``
     - ``num_vel``
     - Tangent width of ``qd``, ``qdd`` and ``u``, shape ``(B, nv)``.
       A floating root adds six entries (linear then angular velocity).
       A spherical joint contributes three.
   * - ``nb``
     - ``num_bodies``
     - Body count, base included on a floating base: ``f_ext`` is
       ``(B, nb, 6)`` or ``(B, 6*nb)``. See :doc:`external_forces` for the
       frame and row order on each interface.

The rules are the same on the NumPy, JAX and PyTorch handles.

* The batch is axis 0.
* Velocities, accelerations and generalized forces are passed and returned at
  ``nv``, as in Pinocchio and MuJoCo. ``inverse_dynamics``,
  ``forward_dynamics``, ``aba``, ``nonlinear_effects`` and
  ``generalized_gravity`` return ``(B, nv)``.
* On a fixed base with scalar joints ``nq == nv``. Each quaternion
  (floating root or spherical joint) adds one to ``nq - nv``.
* An ``nq``-wide array passed for a velocity on such a robot raises a
  ``ValueError`` that names the tangent width. Nothing is padded or sliced.
* GRiD's standard convention uses ``[x, y, z, w]`` (identity
  ``[0, 0, 0, 1]``) and body-frame base velocities. The MuJoCo interface
  uses ``[w, x, y, z]`` and world-frame linear velocity. Both order the
  base velocity as ``[linear; angular]``.
* By default the generated code normalizes the quaternion of a floating base
  and of each spherical joint where it reads it, so a quaternion that has
  drifted from unit norm gives the result of the normalized one. A zero
  quaternion is invalid. ``register_robot(..., assume_unit_quaternions=True)``
  compiles the normalization out, as a separate cached build.

:doc:`../../api_reference/operand_validation` lists what each handle coerces
and refuses. The padded buffer that the generated kernels read is internal to
the compiled library; only a direct CUDA caller packs it
(:doc:`../cuda/input_output_abi`).

.. _fixed-and-floating-input-packing:

Packing inputs
~~~~~~~~~~~~~~

**Checkout-only · CPU.** The example below builds valid inputs for fixed-base iiwa14 (``nq = nv = 7``)
and floating-base Go2 (``nq = 19``, ``nv = 18``) in the standard convention.
It sets an identity base quaternion. It is not general to spherical joints or
to the MuJoCo convention, and the zero joint angles are not guaranteed to be
free of collision or inside the joint limits.

.. literalinclude:: ../../../examples/model_inputs.py
   :language: python
   :pyobject: model_inputs

For a batch of two, Go2's ``q`` is ``(2, 19)``, ``qd`` and ``u`` are
``(2, 18)`` and the plant state ``x`` is ``(2, 37)``. Torques and
accelerations are returned as ``(2, 18)``.

.. _constructing-a-regressor-parameter-vector:

Inertial parameter order
~~~~~~~~~~~~~~~~~~~~~~~~

The regressors use ten parameters per body in the order
``[m, hx, hy, hz, Ixx, Ixy, Ixz, Iyy, Iyz, Izz]``: mass, first moment and
inertia about the body origin, not the centre of mass. Read them from the
parser's merged body inertias, not from the link order of the original XML.
Pinocchio's ``toDynamicParameters`` places ``Iyy`` before ``Ixz``, so convert it
before you multiply a GRiD regressor by it.

.. literalinclude:: ../../../examples/model_inputs.py
   :language: python
   :pyobject: inertial_parameters

The example file checks ``Y @ pi == tau`` on a nonzero iiwa14 state with the
CPU reference (:doc:`../algorithms/centroidal_and_bias`).

.. _cpu-checked-input-examples:

Running the examples
~~~~~~~~~~~~~~~~~~~~

Both examples need a recursive source checkout and run without CUDA or a GPU.
From the repository root::

   python docs/examples/model_inputs.py
   python -m pytest docs/test_doc_examples.py -q

.. _an-integrator-diagnostic:

``python docs/examples/integrator_semantics.py`` runs the CPU reference
integrator on constant acceleration from rest to time 1, where the exact
final position is 0.5. Euler's position error for 10, 20, 40 and 80 steps is
0.05, 0.025, 0.0125 and 0.00625. The reference RK4, midpoint, Heun
(``trapezoidal``) and ``constant_acceleration`` schemes are exact up to
roundoff on this problem, not on arbitrary dynamics. The diagnostic isolates
the update rule. It is not a GPU test, and reference availability does not
establish GPU support (:doc:`../algorithms/integrators_and_plant`).

Configuration and velocity per joint type
-----------------------------------------

GRiD, Pinocchio and MuJoCo describe the same physical state with different
vectors. ``nq`` and ``nv`` below are the entries of one joint.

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
every scalar joint and differ on the floating base and on the quaternion
order. Fixed-base robots built from revolute joints with limits and prismatic
joints need no conversion in any direction.

The maps
--------

Each difference is a map on the configuration and a linear map on the
velocity. Forces transform by the inverse transpose of the velocity map, and
each derivative index contracts with the matching factor.

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - From GRiD to
     - Configuration
     - Velocity
   * - Pinocchio, continuous joint
     - ``theta`` to ``(cos theta, sin theta)``, with Jacobian
       ``[-sin theta, cos theta]``. The inverse, ``atan2(sin, cos)``, returns
       an angle in ``(-pi, pi]``: the number of turns is not recoverable.
     - Unchanged.
   * - Pinocchio, planar joint
     - ``[px, py, theta]`` to ``[px, py, cos theta, sin theta]``.
     - The translation rates rotate from the parent frame into the body
       frame by ``theta`` (below); ``omega`` is unchanged. The map depends on
       ``theta``, so accelerations and derivatives pick up its time
       derivative.
   * - MuJoCo, floating base
     - The quaternion is reordered from ``[x, y, z, w]`` to ``[w, x, y, z]``.
     - ``v_world = R v_body`` with ``R`` the base orientation; ``omega`` is
       unchanged. On the six base entries this is ``G = blockdiag(R, I)``,
       which is orthogonal. :doc:`mjx_convention` lists the resulting
       transform of every output.

.. code-block:: text

   [vx_body]   [ cos theta   sin theta ] [vx_parent]
   [vy_body] = [-sin theta   cos theta ] [vy_parent]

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
refuses two models that are not the same robot. It provides the configuration,
velocity, acceleration and generalized force maps in both directions, the
velocity matrix ``P(q)`` with ``v_pin = P v``, and the Jacobian of the
configuration map. A handle's ``model_descriptor`` property works in place of
``describe_model``.

Starting in 0.7.7, all six MuJoCo converters require ``descriptor=``.
Replace the old ``floating_base`` argument or implicit free base with
``handle.model_descriptor`` or the result of ``describe_model``. Both models
must have the same independent joints in the same order.

.. code-block:: python

   from grid_rbd import conventions

   d = handle.model_descriptor
   q = conventions.q_from_mujoco(qpos, descriptor=d)
   v = conventions.v_from_mujoco(q, qvel, descriptor=d)
   a = conventions.a_from_mujoco(q, v, qacc, descriptor=d)

Use GRiD ``q`` and ``v`` in both directions, including when calling
``v_to_mujoco`` and ``a_to_mujoco``. The configuration helpers reorder free
and ball quaternions. The acceleration helpers include the change in
world velocity caused by rotation of the base.
To get GRiD's outputs in MuJoCo's coordinates, use the MuJoCo
interfaces instead (:doc:`mjx_convention`).

Two cases are outside these functions. A mimic follower owns no GRiD
coordinate, so a force cannot be converted from GRiD to a Pinocchio model
that keeps the follower as its own joint. A planar or floating joint that is
not the root is split into scalar joints by GRiD and cannot be paired with a
Pinocchio joint.

Why the conventions differ
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Choice
     - GRiD's side
     - The other side
   * - Angle or ``(cos, sin)`` for an unbounded rotation
     - An angle is minimal: ``nq = nv`` and a difference of configurations
       is a subtraction. It is not unique, and GRiD does not wrap
       configuration differences on continuous joints
       (:doc:`../../api_reference/integration_conventions`).
     - ``(cos, sin)`` is unique and never wraps, which suits Pinocchio's Lie
       group operations. It costs an entry and a unit-norm constraint.
   * - Parent-frame or body-frame planar velocity
     - GRiD decomposes a planar joint into two prismatic joints and a
       continuous joint, so its rates are in the parent frame and the scalar
       kernels are reused. MuJoCo models built from two slides and a hinge do
       the same.
     - Pinocchio treats the joint as SE(2) and uses the body velocity.
   * - Body-frame or world-frame linear velocity of a floating base
     - With a body-frame velocity the six entries are one twist in one frame
       and the recursive algorithms need no special case. Pinocchio does the
       same.
     - MuJoCo's world-frame linear part makes the position derivative the
       velocity itself, at the price of a rotation between the stored
       velocity and the twist the dynamics use.
   * - Quaternion order
     - ``[x, y, z, w]`` is the order of Eigen's storage, which Pinocchio
       inherits, and of ROS messages.
     - ``[w, x, y, z]`` is the order of the mathematical notation, which
       MuJoCo uses.

Neither quaternion order has a numerical advantage. The mistake is silent,
since a misordered unit quaternion is still a unit quaternion. GRiD keeps its
conventions and converts at the boundary.
