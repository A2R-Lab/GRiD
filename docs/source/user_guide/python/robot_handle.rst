The robot handle
================

``register_robot`` and ``load_robot`` generate and compile a per-robot library
once and return a handle. Use that handle for subsequent batches.
``backend="numpy"`` (the default) returns a ``RobotHandle``, ``"jax"`` a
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

   import numpy as np
   import grid_rbd

   arm = grid_rbd.example_urdf("iiwa14")
   handle = grid_rbd.register_robot("iiwa14", arm, max_batch_size=256)
   q = np.zeros((64, handle.nq), dtype=np.float32)
   qd = np.zeros((64, handle.nv), dtype=np.float32)
   u = handle.inverse_dynamics(q, qd)       # Hold the arm still under gravity.
   qdd = handle.forward_dynamics(q, qd, u)
   M = handle.crba(q)

The packaged iiwa14 has scalar joints and a fixed base, so zero is a valid
configuration. For robots with quaternions, start with a unit quaternion.
See :ref:`fixed-and-floating-input-packing` for examples.

Use ``grid_rbd.get_robot("iiwa14")`` to retrieve this build by name. If
you only have a path, ``grid_rbd.load_robot(arm)`` derives a name for you.
See :doc:`../getting_started/building_and_caching` for build options and
what happens when you register another variant under the same name.

Method surface
--------------

Use :ref:`python-task-index` to find a call and its output layout.
The leading axis is the batch. Allocate configurations with ``handle.nq``,
velocities, accelerations and torques with ``handle.nv``, and one external
wrench per body with ``handle.nb``. Each spherical joint and each floating
base contributes one more configuration entry than velocity entries.
See :doc:`coordinate_conventions` for the order within a row.

* Inverse dynamics without an acceleration returns the bias
  torque. Forward dynamics solves for acceleration. The mass matrix
  ``M`` above has shape ``(64, handle.nv, handle.nv)``. Use the keyword
  ``gravity`` to change the signed acceleration along world z, and
  :doc:`external_forces` to choose the frame for ``f_ext``.
* Configuration derivatives act on tangent directions.
  Read second-order results by name, for example
  ``handle.idsva_so(q, qd).d2tau_dvdq`` and
  ``handle.fdsva_so(q, qd, u).d2qdd_dudq``. All four blocks share a
  shape, so swapping two can go unnoticed. See
  :doc:`../getting_started/migrating_to_0_7_6` for the field order.
* Use :py:meth:`~grid_rbd.RobotHandle.end_effector_pose`
  for baked targets and :py:meth:`~grid_rbd.RobotHandle.frame_jacobian`
  for a frame selected at call time. Choose the frame convention explicitly
  when comparing velocities or accelerations with another library.
* :ref:`constructing-a-regressor-parameter-vector`
  covers the ten inertial parameters per body. See :doc:`differentiation`
  for JAX and PyTorch gradients and :doc:`runtime_model_parameters` for
  changes to an existing handle.

More operations by task
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 30 70

   * - Separate dynamics terms
     - ``minv`` returns the inverse mass matrix. ``generalized_gravity``
       and ``coriolis_matrix`` isolate gravity and velocity effects.
   * - Track an end effector
     - Use ``end_effector_pose_gradient`` for baked targets or
       ``end_effector_pose_gradient_runtime`` for per-call targets.
       Both differentiate in the tangent coordinates of the configuration.
   * - Work in a task frame
     - ``frame_jacobian_dot`` gives the time derivative of the Jacobian, in
       standard coordinates only
       (:ref:`why <mujoco-outputs-that-are-not-derivatives>`).
       ``osc_inertia`` gives the operational-space inertia.
   * - Differentiate frame motion
     - Pair ``frame_velocity`` with ``frame_velocity_gradient``, or
       ``frame_acceleration`` with ``frame_acceleration_gradient``.
       In LOCAL_WORLD_ALIGNED the acceleration is classical.
   * - Track whole-body motion
     - ``com`` returns the centre of mass and its Jacobian. ``ccrba``
       returns the momentum matrix and momentum. Use ``dccrba`` for
       the matrix's configuration derivative and ``cmm_time_variation``
       for its time derivative along a velocity, in standard coordinates only.
   * - Identify inertial parameters
     - Compare ``energy`` with the predictions of ``kinetic_energy_regressor``
       and ``potential_energy_regressor``. On JAX and PyTorch,
       ``forward_dynamics_parameter_gradient`` gives acceleration sensitivity
       to the inertial parameters.

A method that was not built into the robot (``algorithm_list``) raises an
error that names it. :doc:`../../api_reference/cuda_support_status` lists
availability by backend and joint type.

``set_threads_per_block(n)`` requests a thread count for every kernel of the
handle. A kernel with a lower limit runs at that limit, without a warning
(:ref:`requested-and-actual-threads`).

Precision
---------

The default build uses ``float32``. Match the input dtype to the handle.
:doc:`../../api_reference/operand_validation` explains which conversions
each backend accepts.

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

By default the end effectors are all leaf nodes. To choose a wrist target
when building the packaged arm:

.. code-block:: python

   handle = grid_rbd.register_robot(
       name="iiwa14_wrist",
       urdf_path=grid_rbd.example_urdf("iiwa14"),
       ee_joint_names=["iiwa_joint_7"],
   )

A different ``ee_joint_names`` value is a separate cache entry, so both
builds coexist. ``end_effector_pose_runtime`` selects targets per call without
a rebuild.

``grid_plant`` cost / barrier / plant-step methods
--------------------------------------------------

Choose the derivative width by the quantity you are differentiating.

* ``quadratic_state_cost`` uses the stored
  state ``[q, qd]``, width ``nq + nv``. ``quadratic_input_cost`` uses ``nv``.
* The geometric costs ``ee_pos_cost``,
  ``com_cost`` and
  ``momentum_cost`` return a tangent gradient of
  width ``2*nv`` and a Gauss–Newton Hessian. The joint barriers
  ``joint_position_barrier``, ``joint_velocity_barrier`` and
  ``joint_torque_barrier`` return only the Hessian diagonal.
* :py:meth:`~grid_rbd.RobotHandle.plant_step` returns a stored state.
  Its gradient maps tangent state and control perturbations to a tangent
  state change, so its shape is ``(B, 2*nv, 3*nv)``. On quaternion models
  the :py:meth:`~grid_rbd.RobotHandle.plant_step_hessian` differentiates
  this moving gradient and can be asymmetric. ``plant_step_hessian`` takes only
  concrete arrays on JAX and PyTorch (:ref:`differentiation-by-handle`).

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
