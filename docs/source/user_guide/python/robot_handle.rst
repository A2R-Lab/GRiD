The robot handle
================

``register_robot`` and ``load_robot`` generate and compile a per-robot library
once and return a handle. Every later call on the handle runs a batch on the
GPU. ``backend="numpy"`` (the default) returns a ``RobotHandle``, ``"jax"`` a
``JaxRobotHandle`` and ``"torch"`` a ``TorchRobotHandle``; the three share one
compiled library.

.. seealso::

   :doc:`../getting_started/building_and_caching` for the build calls, the
   cache and build times. :doc:`coordinate_conventions` for widths, layouts
   and frames.

.. _register-then-run-ux:

Register, then call
-------------------

.. code-block:: python

   import grid_rbd

   # One-time per (robot, options, GRiD version, CUDA arch).
   # cold: one nvcc build (the build-time table on Building and caching has
   # the per-robot numbers); warm: seconds.
   # Cached under ~/.cache/grid-rbd/ by content key.
   handle = grid_rbd.register_robot(
       name="iiwa14",
       urdf_path="path/to/iiwa.urdf",
       floating_base=False,
       max_batch_size=256,
   )

   # Fast inference. All methods are 2D-batched on axis 0.
   import numpy as np
   q  = np.random.randn(64, handle.num_joints).astype(np.float32)
   qd = np.random.randn(64, handle.num_joints).astype(np.float32)
   u  = np.random.randn(64, handle.num_joints).astype(np.float32)

   qdd = handle.forward_dynamics(q, qd, u)   # shape (64, NV)
   M   = handle.crba(q)                      # shape (64, NV, NV)  (fixed base: NV == NJ)

``examples/notebooks/01_quickstart_iiwa14.ipynb`` runs these calls and the terms of the
equations of motion.

Method surface
--------------

Inputs are 2D arrays with the batch on axis 0. ``q`` has ``NQ`` (``handle.nq``)
entries per row; velocities, accelerations and torques have ``NV``
(``handle.nv``). On a fixed base with scalar joints the two are equal; on a
floating base ``NQ = NV + 1`` (:doc:`coordinate_conventions`). ``NB`` is the
body count and ``NUM_EES`` the number of end effectors.

``gravity`` and ``f_ext`` are keyword-only on every method whose result
depends on them. ``gravity`` is the signed gravitational acceleration, default
``-9.81``, the same convention as ``RBDReference`` and Pinocchio.
:doc:`external_forces` covers ``f_ext`` and the force and contact methods.

.. list-table::
   :header-rows: 1
   :widths: 38 24 38

   * - Method
     - Returns
     - Notes
   * - ``inverse_dynamics(q, qd, qdd=None)``
     - ``(B, NV)``
     - RNEA; alias ``rnea``. Without ``qdd`` it is the bias at zero
       acceleration.
   * - ``forward_dynamics(q, qd, u)``
     - ``(B, NV)``
     - ``M⁻¹(u − c)``; alias ``fd``.
   * - ``aba(q, qd, u)``
     - ``(B, NV)``
     - Forward dynamics by the articulated body algorithm.
   * - ``crba(q)`` / ``minv(q)``
     - ``(B, NV, NV)``
     - Mass matrix and its inverse.
   * - ``generalized_gravity(q)`` / ``nonlinear_effects(q, qd)``
     - ``(B, NV)``
     - Gravity torque; bias torque at zero acceleration.
   * - ``coriolis_matrix(q, qd)``
     - ``(B, NV, NV)``
     - ``C`` with ``C qd + g`` equal to ``nonlinear_effects``.
   * - ``inverse_dynamics_gradient(q, qd, qdd=None)``
     - ``(B, NV, 2*NV)``
     - ``[dτ/dq | dτ/dqd]``.
   * - ``forward_dynamics_gradient(q, qd, u)``
     - ``(B, NV, 2*NV)``
     - ``[dqdd/dq | dqdd/dqd]``.
   * - ``idsva_so(q, qd, qdd=None)``
     - four ``(B, NV, NV, NV)``
     - Fields ``d2tau_dqdq``, ``d2tau_dvdq``, ``d2tau_dvdv``, ``dM_dq``. Read
       them by name: the blocks have one shape.
   * - ``fdsva_so(q, qd, u)``
     - four ``(B, NV, NV, NV)``
     - Fields ``d2qdd_dqdq``, ``d2qdd_dvdq``, ``d2qdd_dvdv``, ``d2qdd_dudq``.
   * - ``integrator(q, qd, u, dt)``
     - ``(B, NQ + NV)``
     - One step, ``[q_new, qd_new]``. ``integrator_type`` is ``euler``
       (default), ``semi_implicit_euler``, ``constant_acceleration``,
       ``trapezoidal``, ``midpoint`` or ``rk4``.
   * - ``integrator_gradient(q, qd, u, dt)``
     - ``(B, 2*NV, 3*NV)``
     - ``[d/dq | d/dqd | d/du]`` of the step, in tangent coordinates.
   * - ``end_effector_pose(q)``
     - ``(B, 6*NUM_EES)``
     - ``[xyz, rpy]`` per end effector.
   * - ``end_effector_pose_gradient(q)``
     - ``(B, 6*NUM_EES, NV)``
     - Pose Jacobian in tangent coordinates, as in Pinocchio. Rows are
       ``[xyz; rpy]`` per end effector. On a floating base the first six
       columns are the base tangent ``[v; omega]``; under the MuJoCo
       convention the three linear columns are in the world frame.
   * - ``end_effector_pose_hessian(q)``
     - ``(B, 6*NUM_EES, NV, NV)``
     - Pose Hessian.
   * - ``end_effector_pose_runtime(q, ee_joint_names=None, ee_offsets=None)``
     - ``(B, NUM_EES, 6)``
     - Pose of target joints and offsets chosen per call.
       ``end_effector_pose_gradient_runtime`` returns ``(B, NUM_EES, 6, NV)``.
   * - ``fk_batched(q)``
     - ``(B, 7)``
     - Large-batch pose of the leaf frame as ``[xyz, quat wxyz]``.
       ``use_warp=True`` selects the warp-cooperative variant.
   * - ``frame_jacobian(q)`` / ``frame_jacobian_dot(q, qd)``
     - ``(B, 6, NV)``
     - ``J`` and its time derivative for the frame ``target_jid`` in
       ``reference_frame``, both chosen per call.
   * - ``osc_inertia(q)``
     - ``(B, 6, 6)``
     - Operational-space inertia of that frame.
   * - ``frame_velocity(q, qd)`` / ``frame_acceleration(q, qd, qdd)``
     - ``(B, 6)``
     - ``J qd`` and ``J qdd + J̇ qd``: Pinocchio's ``getFrameVelocity`` and
       ``getFrameAcceleration`` in LOCAL and WORLD, and the classical
       acceleration in LOCAL_WORLD_ALIGNED.
   * - ``frame_velocity_gradient(q, qd)`` /
       ``frame_acceleration_gradient(q, qd, qdd)``
     - ``(B, 6, 2*NV)`` / ``(B, 6, 3*NV)``
     - ``[dv/dq | dv/dqd]`` and ``[da/dq | da/dqd | da/dqdd]``. In
       LOCAL_WORLD_ALIGNED the ``q`` block also moves the frame origin.
   * - ``com(q)``
     - ``(B, 3)``, ``(B, 3, NV)``
     - Centre of mass and its Jacobian.
   * - ``ccrba(q, qd)``
     - ``(B, 6, NV)``, ``(B, 6)``
     - Centroidal momentum matrix ``A`` and momentum ``h = A qd``.
   * - ``dccrba(q)``
     - ``(B, 6, NV, NV)``
     - ``∂A/∂q``.
   * - ``cmm_time_variation(q, qd)``
     - ``(B, 6, NV)``
     - ``Ȧ``.
   * - ``energy(q, qd)``
     - ``(B, 3)``
     - Kinetic, potential and mechanical energy.
   * - ``kinetic_energy_regressor(q, qd)`` /
       ``potential_energy_regressor(q)``
     - ``(B, 10*NB)``
     - Energy regressors in the inertial parameters, ``E = y·π``.
   * - ``inverse_dynamics_regressor(q, qd, qdd=None)``
     - ``(B, NV, 10*NB)``
     - ``Y`` with ``τ = Y π``.
   * - ``inverse_dynamics_wrt_params(q, qd, params)`` /
       ``forward_dynamics_wrt_params(q, qd, u, params)``
     - ``(B, NV)``
     - jax and torch only. Differentiable in ``params``
       (:doc:`differentiation`).
   * - ``forward_dynamics_parameter_gradient(q, qd, u)``
     - ``(B, NV, 10*NB)``
     - jax and torch only. ``∂qdd/∂π = −M⁻¹Y``.
   * - ``set_inertia_params(t)`` / ``set_transform_params(t)`` /
       ``set_joint_dynamics(damping=, friction=, friction_width=)`` /
       ``set_armature(a)``
     - none
     - Runtime model tables, on builds that enable them
       (:doc:`runtime_model_parameters`).

A method that was not built into the robot (``algorithm_list``) raises an
error that names it. :doc:`../../api_reference/cuda_support_status` lists
availability by backend and joint type.

Precision
---------

GRiD computes in single precision. Inputs of any float dtype are cast to
``float32`` and outputs are ``float32``; the signed receipt and the release
timing ran this path.

Single precision has a cost on ill-conditioned models. On a floating-base
robot with light distal links the mass matrix has a condition number of 1e4 to
1e5, and at high joint velocity the acceleration is much smaller than the
terms that form it. Forward dynamics is then accurate to 1e-5 to 5e-4 instead
of 1e-6, and its gradient in ``q`` to about 1e-2 of the gradient's norm. The
integrator gradients inherit this, most visibly RK4 at a large step. The worst
case the validation suite covers is Kinova Gen3 on a floating base, at 2e-2
through one RK4 step of 0.1 s. Moderate states are far from these figures. If
an application needs tighter derivatives in such states, use double precision.

``dtype="float64"`` selects double precision, an alpha feature. It builds a
separate library whose handle takes and returns ``float64`` on the three
backends. It is not validated by the receipt, and it is not guaranteed to
build or fit on every robot: double arenas halve the headroom under the
per-block shared-memory cap, and large-robot kernels that already spill fully
in single precision are left unregistered and raise when called.
``register_robot`` warns once per process when it is selected.

End-effector target selection
-----------------------------

By default the end effectors are all leaf nodes. Pass
``ee_joint_names=["iiwa_joint_7"]`` to bake a specific fixed-joint target into
the build:

.. code-block:: python

   handle = grid_rbd.register_robot(
       name="iiwa14_wrist",
       urdf_path="iiwa.urdf",
       ee_joint_names=["iiwa_joint_7"],
   )

A different ``ee_joint_names`` value is a separate cache entry, so both
builds coexist. ``end_effector_pose_runtime`` selects targets per call without
a rebuild.

``grid_plant`` cost / barrier / plant-step methods
--------------------------------------------------

The handle exposes the generated ``grid_plant`` layer for trajectory
optimization. Cost methods return ``(value, grad, hess)`` and barriers return
``(value, grad, hess_diag)``. ``NX = nq + nv`` is the stored state width; cost
gradients and step derivatives are in the tangent state, ``2*NV`` wide.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Method
     - Returns
   * - ``quadratic_state_cost(x, x_des, Q)``
     - ``value (B,)``, ``grad (B, NX)``, ``hess (B, NX, NX)``
   * - ``quadratic_input_cost(u, u_des, R)``
     - ``value (B,)``, ``grad (B, NV)``, ``hess (B, NV, NV)``
   * - ``ee_pos_cost(q, p_des, W)``
     - ``value (B,)``, ``grad (B, 2*NV)``, Gauss-Newton ``hess (B, 2*NV, 2*NV)``
   * - ``com_cost(q, p_des, W)``
     - ``value (B,)``, ``grad (B, 2*NV)``, Gauss-Newton ``hess (B, 2*NV, 2*NV)`` (CoM tracking)
   * - ``momentum_cost(q, qd, h_des, W)``
     - ``value (B,)``, ``grad (B, 2*NV)``, Gauss-Newton ``hess (B, 2*NV, 2*NV)``
       in tangent ``[dq | dv]`` order, configuration and cross blocks included
       (built on ``dccrba``; an exact cost Hessian is not implied)
   * - ``joint_position_barrier(var, lower, upper, mu)``
     - ``value (B,)``, ``grad (B, NP)``, ``hess_diag (B, NP)``
   * - ``joint_velocity_barrier(var, lower, upper, mu)``
     - as above over ``NV``
   * - ``joint_torque_barrier(var, lower, upper, mu)``
     - as above over ``NV``
   * - ``plant_step(x, u, dt, integrator_type="euler")``
     - ``(B, NX)`` next state
   * - ``plant_step_gradient(x, u, dt, integrator_type="euler")``
     - ``(B, 2*NV, 3*NV)`` ``[A|B]`` = ``d x_{k+1}/d(x,u)``
   * - ``plant_step_hessian(x, u, dt, integrator_type="euler")``
     - ``(B, 2*NV, 3*NV, 3*NV)`` second-order sensitivity ``d²x_{k+1}/d(x,u)²``
       (fixed and floating base; Euler and semi-implicit Euler only)

``plant_step_hessian`` is computed by the NumPy handle. The JAX and PyTorch
handles run it through that handle on concrete arrays and return a framework
array; a traced or gradient-carrying call raises.
:doc:`../algorithms/integrators_and_plant` gives input layouts, diagonal
weights and derivative scope, and
:doc:`../../api_reference/integration_conventions` what the step derivatives
mean on a floating base or a spherical joint.

``plant_step_gradient`` uses a full shared-memory arena and rejects a model
whose arena exceeds the device's per-block capacity. Use
``integrator_gradient(q, qd, u, dt)`` for the same state-transition Jacobian
through the tiered workspace path. The two allocations are not
interchangeable: a spill-selected integrator allocation can be smaller than
the plant layout. A native caller of
``plant_step_gradient_arena<T>::carve`` must allocate
``grid_plant::PLANT_STEP_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>()`` bytes, and an
enclosing kernel must also budget its own static and dynamic storage.
