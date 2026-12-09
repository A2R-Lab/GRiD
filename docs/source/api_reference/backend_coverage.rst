Python backend interfaces
=========================

This page lists which Python handle has which method. Which robots, joint
types and integration schemes each operation supports is on the
:doc:`support matrix <cuda_support_status>`.

The table is checked against the handle class definitions by
``docs/test_doc_examples.py``. Yes means the method exists on that handle. It
does not mean that every robot, dtype, convention or derivative order is
supported, and it is not a record of GPU validation.

.. csv-table:: Selected public methods
   :header: "Method", "NumPy", "JAX", "PyTorch"
   :widths: 55, 15, 15, 15

   inverse_dynamics, Yes, Yes, Yes
   inverse_dynamics_gradient, Yes, Yes, Yes
   idsva_so, Yes, Yes, Yes
   minv, Yes, Yes, Yes
   crba, Yes, Yes, Yes
   aba, Yes, Yes, Yes
   forward_dynamics, Yes, Yes, Yes
   forward_dynamics_gradient, Yes, Yes, Yes
   fdsva_so, Yes, Yes, Yes
   inverse_dynamics_regressor, Yes, Yes, Yes
   inverse_dynamics_wrt_params, No, Yes, Yes
   forward_dynamics_wrt_params, No, Yes, Yes
   forward_dynamics_parameter_gradient, No, Yes, Yes
   end_effector_pose, Yes, Yes, Yes
   end_effector_pose_gradient, Yes, Yes, Yes
   end_effector_pose_hessian, Yes, Yes, Yes
   end_effector_pose_runtime, Yes, Yes, Yes
   end_effector_pose_gradient_runtime, Yes, Yes, Yes
   fk_batched, Yes, No, No
   frame_jacobian, Yes, Yes, Yes
   frame_jacobian_dot, Yes, Yes, Yes
   frame_velocity, Yes, Yes, Yes
   frame_acceleration, Yes, Yes, Yes
   frame_velocity_gradient, Yes, Yes, Yes
   frame_acceleration_gradient, Yes, Yes, Yes
   osc_inertia, Yes, Yes, Yes
   com, Yes, Yes, Yes
   ccrba, Yes, Yes, Yes
   dccrba, Yes, Yes, Yes
   cmm_time_variation, Yes, Yes, Yes
   integrator, Yes, Yes, Yes
   integrator_gradient, Yes, Yes, Yes
   plant_step, Yes, Yes, Yes
   plant_step_gradient, Yes, Yes, Yes
   plant_step_hessian, Yes, Yes, Yes
   quadratic_state_cost, Yes, Yes, Yes
   com_cost, Yes, Yes, Yes
   momentum_cost, Yes, Yes, Yes
   capture, No, No, Yes

How to interpret availability
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Case
     - Meaning
   * - Absent interface
     - A ``No`` above. The framework handles have no ``fk_batched``. The
       NumPy handle has the regressor and not the framework method
       ``inverse_dynamics_wrt_params``.
   * - Not built
     - The method exists, and its operation was not selected for this robot
       artifact. Check the artifact's operations as described on
       :doc:`../user_guide/python/robot_handle`. Calling a different method
       cannot add generated code.
   * - Unsupported combination
     - The generator or the binding rejects the joint type, integration
       scheme or convention. See the :doc:`support matrix
       <cuda_support_status>`.
   * - Resource limit
     - The generated code exceeds the GPU's launch or memory limits for a
       robot or batch. The presence of a method does not remove the limit.

.. raw:: html

   <span id="joint-and-interface-restrictions"></span>

Differences between the handles
-------------------------------

* ``fk_batched`` is on the NumPy handle only.
* ``plant_step_hessian`` on the JAX and PyTorch handles runs through the
  NumPy handle on concrete arrays and returns a framework array. It has no
  derivative rule there, and a traced or gradient-carrying call raises.
* First-order differentiation (``torch`` ``backward``, ``jax.grad`` and
  ``vjp``) runs the analytic gradient kernels through ``custom_vjp`` and
  ``autograd.Function``. Higher-order differentiation through them is not
  provided. The second-order tensors (``idsva_so``, ``fdsva_so``, the
  explicit Hessians) are values, not operators that compose under autograd.
  See :doc:`../user_guide/python/differentiation`.
* ``inverse_dynamics_wrt_params``, ``forward_dynamics_wrt_params`` and
  ``forward_dynamics_parameter_gradient`` are on the JAX and PyTorch handles.
  They are local sensitivities of the compiled model, not parameterized
  functions. The NumPy handle exposes the regressor.
* ``capture`` is on the PyTorch handle only.

Restrictions by joint type and integration scheme are listed once, on the
:ref:`support matrix <joint-and-interface-restrictions>`. The configurations
measured or validated for a release are on the
:doc:`release measurements <../release_measurements>` and its linked receipts.
