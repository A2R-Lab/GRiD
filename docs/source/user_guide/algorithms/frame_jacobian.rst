Frame Jacobian (general-frame geometric Jacobian)
=================================================

.. currentmodule:: RBDReference.RBDReference

Overview
--------
The frame-Jacobian family computes the :math:`6 \times n_v` geometric
Jacobian :math:`J` of a target frame, which maps the generalized velocity
:math:`\dot q` to the twist of that frame. Rows are ordered
``[linear(3); angular(3)]``, as in Pinocchio's ``getFrameJacobian`` and
``getJointJacobian``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Quantity
     - Definition
   * - :math:`\dot J`
     - the time variation of the Jacobian
   * - :math:`v = J\,\dot q`
     - the frame velocity, a twist in the chosen reference frame
   * - :math:`a = J\,\ddot q + \dot J\,\dot q`
     - the frame acceleration: the spatial acceleration in ``LOCAL`` and
       ``WORLD``, and the classical acceleration of the frame origin in
       world axes in ``LOCAL_WORLD_ALIGNED``
   * - :math:`\Lambda = (J\,M^{-1}\,J^{\top})^{-1}`
     - the :math:`6 \times 6` operational-space inertia. It is defined only
       when at least six independent degrees of freedom reach the frame, so
       that :math:`J\,M^{-1}\,J^{\top}` is well conditioned.

Reference frames
----------------
The ``reference_frame`` argument selects one of Pinocchio's three
conventions:

* ``LOCAL`` (``0``): the frame's own axes.
* ``WORLD`` (``1``): the spatial Jacobian at the world origin.
* ``LOCAL_WORLD_ALIGNED`` (``2``, the default): at the frame origin, with
  world-aligned axes.

Signature
---------
.. code-block:: python

   # general-frame geometric Jacobian (6 x nv)
   J      = rbd.frame_jacobian(q, frame_name, reference_frame="LOCAL_WORLD_ALIGNED")
   # Jacobian time-variation (6 x nv)
   Jdot   = rbd.frame_jacobian_dot(q, qd, frame_name, reference_frame="LOCAL_WORLD_ALIGNED")
   # operational-space (OSC) inertia (6 x 6)
   Lambda = rbd.osc_inertia(q, frame_name, reference_frame="LOCAL_WORLD_ALIGNED")
   # frame velocity (6) and frame acceleration (6)
   v      = rbd.frame_velocity(q, qd, frame_name, reference_frame="LOCAL_WORLD_ALIGNED")
   a      = rbd.frame_acceleration(q, qd, qdd, frame_name, reference_frame="LOCAL_WORLD_ALIGNED")
   # their derivatives (each 6 x nv): dv/dq, dv/dqd and dv/dq, da/dq, da/dqd, da/dqdd
   dv_dq, dv_dqd = rbd.frame_velocity_derivatives(q, qd, frame_name, reference_frame="LOCAL_WORLD_ALIGNED")
   dv_dq, da_dq, da_dqd, da_dqdd = rbd.frame_acceleration_derivatives(q, qd, qdd, frame_name,
                                                                      reference_frame="LOCAL_WORLD_ALIGNED")

Derivatives
-----------

In ``LOCAL`` and ``WORLD`` the derivatives match Pinocchio's
``getFrameVelocityDerivatives`` and ``getFrameAccelerationDerivatives``. In
``LOCAL_WORLD_ALIGNED`` Pinocchio's q-derivatives hold the frame origin
fixed. GRiD differentiates the function itself, so its q-derivatives include
the moving origin (``w x dp_f/dq``) and, for the acceleration, the classical
term. Convert before comparing the two.

The derivatives follow from the Plücker form at the world origin. Let
:math:`A_j` be the column of joint :math:`j` with parent :math:`p`, let
:math:`i` be the target body, :math:`v` the body twists, :math:`a` the
spatial accelerations and :math:`\times` the motion cross product. Then

.. math::

   \frac{\partial v_i}{\partial q_j} = A_j \times (v_i - v_p), \qquad
   \frac{\partial a_i}{\partial q_j} = A_j \times (a_i - a_p)
     + (v_p \times A_j) \times (v_i - v_p), \qquad
   \frac{\partial a_i}{\partial \dot q_j} = v_j \times A_j + A_j \times (v_i - v_p),

since every column at or below :math:`j` has :math:`\partial A_k /
\partial q_j = A_j \times A_k`. The root's own columns are included, which
gives the local tangent chart.

Generated CUDA
--------------

The generator is ``grid_codegen/algorithms/_frame_jacobian.py`` and the
reference is ``RBDReference.frame_jacobian``, ``frame_jacobian_dot`` and
``osc_inertia``. Each operation is generated only when its key is selected.

.. list-table::
   :header-rows: 1
   :widths: 30 28 42

   * - Key
     - Output buffer
     - Notes
   * - ``frame_jacobian``
     - ``d_frame_jacobian`` (6 × NUM_VEL)
     - ``frame_jacobian_inner`` and ``frame_jacobian_device``
   * - ``frame_jacobian_dot``
     - ``d_frame_jacobian_dot`` (6 × NUM_VEL)
     - reads the packed ``[q; qd]`` input
   * - ``osc_inertia``
     - ``d_osc_inertia`` (6 × 6)
     - takes ``q`` only and forms :math:`M^{-1}` on the device with
       ``minv_inner``
   * - ``frame_velocity``, ``frame_acceleration``
     - 6 values each
     - ``frame_velocity_device``, ``frame_acceleration_device``
   * - ``frame_velocity_gradient``
     - 6 × 2 NUM_VEL
     - ``[dv/dq | dv/dqd]``
   * - ``frame_acceleration_gradient``
     - 6 × 3 NUM_VEL
     - ``[da/dq | da/dqd | da/dqdd]``

Each has a batched kernel and a host function in three modes (with
transfers, ``_single_timing`` and ``_compute_only``). The kernels and hosts
take ``target_jid`` and ``reference_frame`` at run time, with the leaf
end-effector joint and ``LOCAL_WORLD_ALIGNED`` as defaults. Mimic robots are
supported: the Jacobian columns are combined onto the shared velocity slot
with the mimic multiplier, and :math:`\Lambda` obtains :math:`M^{-1}`
through ``crba_inner``.

Python handle calls
-------------------

Name the operations you need in ``algorithm_list`` when building the handle;
the default list has all seven. The NumPy calls are::

   J = h.frame_jacobian(q, target_jid=jid, reference_frame="LOCAL")  # (B, 6, NV)
   Jdot = h.frame_jacobian_dot(q, qd, target_jid=jid,
                              reference_frame="LOCAL_WORLD_ALIGNED")  # (B, 6, NV)
   v = h.frame_velocity(q, qd, target_jid=jid, reference_frame="WORLD")  # (B, 6)
   a = h.frame_acceleration(q, qd, qdd, target_jid=jid,
                            reference_frame="WORLD")  # (B, 6)
   dv = h.frame_velocity_gradient(q, qd, target_jid=jid)  # (B, 6, 2 NV): [dv/dq | dv/dqd]
   da = h.frame_acceleration_gradient(q, qd, qdd, target_jid=jid)  # (B, 6, 3 NV): [da/dq | da/dqd | da/dqdd]
   Lambda = h.osc_inertia(q)  # (B, 6, 6), baked leaf-EE / LWA target

The JAX and PyTorch handles have the same seven methods with the same
arguments, forward only.

.. note::

   In MuJoCo coordinates on a floating base ``frame_jacobian_dot`` returns the
   standard matrix with its columns reframed. It is not the time derivative of
   the MuJoCo-convention Jacobian, and ``a = J qacc + J̇ qvel`` does not hold with
   it (:ref:`mujoco-outputs-that-are-not-derivatives`).

``h.osc_inertia`` takes no target or frame
argument; its CUDA device function does. Do not use an undamped
operational-space inverse at a singular task configuration.

Related: :ref:`dynamics-crba` and :ref:`dynamics-minv` for :math:`M` and
:math:`M^{-1}`.
