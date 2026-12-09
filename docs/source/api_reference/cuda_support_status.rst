Support matrix
==============

This page states which generated operations exist for which robots. It uses
three terms.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Term
     - Meaning
   * - implemented
     - The generator emits the operation for that robot class and does not
       refuse it.
   * - validated
     - The operation's tests are in the collection of a signed release
       receipt, on the hardware that receipt names. The receipts, their
       hardware and their commits are listed on
       :doc:`../user_guide/getting_started/compatibility`. The primary
       receipt and the published measurements use an RTX 5090 (sm_120). The
       secondary Jetson AGX Orin receipt covers its recorded 0.7.0 commit.
   * - unqualified
     - This page holds no evidence either way. An untested combination is
       neither supported nor known to fail.

A row below that says "tested" names a path the developer test suite
exercises. Whether a given release validated it is answered by that release's
receipt, not by this page. The commands are on
:doc:`../contributing/cuda_validation`. Which Python handle exposes which
method is under :ref:`python-backend-interfaces`.

Operations
----------

The rows follow the ABI table ``grid_codegen/abi_specs.py``. A MuJoCo twin is
a second kernel in the MuJoCo convention. The generator emits the twins for a
floating-base robot without mimic joints, skew joint axes or ball joints,
unless the build sets ``enable_mujoco_kernels=False`` (see
:doc:`../user_guide/python/mjx_convention`).

.. list-table:: Operations in the ABI table
   :header-rows: 1
   :widths: 46 14 14 26

   * - Operations
     - ``f_ext``
     - MuJoCo twin
     - Python handles
   * - ``inverse_dynamics``, ``forward_dynamics``, ``aba``,
       ``nonlinear_effects``, ``inverse_dynamics_gradient``,
       ``forward_dynamics_gradient``, ``idsva_so``, ``fdsva_so``,
       ``integrator``, ``integrator_gradient``, ``plant_step``,
       ``plant_step_gradient``
     - optional
     - yes
     - all
   * - ``plant_step_hessian``
     - optional
     - yes
     - NumPy kernel; JAX and PyTorch call it on concrete arrays
   * - ``crba``, ``minv``, ``generalized_gravity``, ``coriolis_matrix``,
       ``energy``, ``com``, ``ccrba``, ``dccrba``, ``cmm_time_variation``
     - no
     - yes
     - all
   * - ``end_effector_pose``, its gradient and Hessian, the two ``_runtime``
       variants, ``frame_jacobian``, ``frame_jacobian_dot``,
       ``frame_velocity``, ``frame_acceleration``, their gradients,
       ``osc_inertia``
     - no
     - yes
     - all
   * - ``inverse_dynamics_regressor``, ``kinetic_energy_regressor``,
       ``potential_energy_regressor``
     - no
     - yes
     - all
   * - ``forward_dynamics_armature_gradient``
     - optional
     - no
     - all
   * - ``forward_dynamics_parameter_gradient``
     - optional
     - no
     - JAX and PyTorch
   * - ``inverse_dynamics_wrt_params``, ``forward_dynamics_wrt_params``
     - no
     - no
     - JAX and PyTorch
   * - ``fk_batched``
     - no
     - no
     - NumPy
   * - Costs: quadratic state, end-effector position, centre of mass,
       momentum
     - no
     - yes
     - all
   * - Quadratic input cost and the joint position, velocity and torque
       barriers
     - no
     - no
     - all
   * - ``world_wrench_jacobian``, ``world_wrench_gradient``,
       ``world_wrench_hessian``, ``xfrc_to_link_wrench``,
       ``integrator_world_wrench``
     - no
     - no
     - NumPy
   * - ``f_ext_contact`` (the handles' ``contact_fext``)
     - produces it
     - no
     - all
   * - ``f_ext_gradient``, ``f_ext_gradient_dq``
     - no
     - no
     - CUDA kernel only in the ABI table

The ABI table also carries the field ``mjx_rejects_f_ext``. It is true for
every operation with an optional ``f_ext`` and a MuJoCo twin, because the twin
does not reframe a link-frame wrench. A world-fixed load, the default meaning
of ``f_ext`` on the MuJoCo interfaces, does not pass through the twin as a
force and is not affected. The field matters for a link-frame wrench
(``wrench_convention="grid_link_origin"``) given in MuJoCo coordinates on a
floating base. The JAX and PyTorch handles then raise ``NotImplementedError``
for every such operation. The NumPy handle serves ``inverse_dynamics``,
``forward_dynamics``, ``aba`` and ``nonlinear_effects`` from the standard
kernel with a host transform and raises for the others.

Operations that the header generates outside this table include
``inverse_dynamics_regressor_gradient``, ``multi_target_position``,
``multi_target_position_gradient``, ``integrator_hessian`` and the collision
family
(:doc:`../user_guide/cuda/collisions`).

Base type
---------

.. list-table:: Coverage by base type
   :header-rows: 1
   :widths: 40 30 30

   * - Operations
     - Fixed base
     - Floating base
   * - Inverse dynamics, ``minv``, forward dynamics, ``aba``, ``crba``
     - tested
     - tested
   * - Inverse- and forward-dynamics gradients
     - tested, including the forced fallback for oversized kernels
     - tested
   * - ``idsva_so``, ``fdsva_so``
     - tested; developer-only checks on ``iiwa14``, ``go2``, ``gen3``,
       ``fr3``, ``fetch`` and ``rizon4``
     - tested, world-frame variant
   * - End-effector pose
     - tested
     - tested
   * - End-effector pose gradient and Hessian
     - tested
     - tested with opt-in checks; wide random Hessian coverage is opt-in
   * - ``com``, ``ccrba``, ``energy``, ``dccrba``, ``cmm_time_variation``
     - tested
     - tested; the two derivatives use a spill path on large robots such as
       ``g1`` and ``h1_2``
   * - ``coriolis_matrix``, the energy regressors, the ``_runtime``
       end-effector operations, runtime inertial parameters
     - tested
     - tested
   * - ``f_ext`` on the operations that take it
     - tested
     - tested: link-frame wrenches on ``inverse_dynamics``,
       ``forward_dynamics``, ``aba`` and the first-order gradients;
       world-fixed loads on the values, the steps and the derivatives
   * - ``grid_plant`` (``plant_step``, costs, barriers)
     - tested
     - tested: the costs, the barriers and the step Hessian on ``go2``;
       ``plant_step`` and its gradient through the Python handle
   * - ``f_ext_gradient``
     - tested
     - tested
   * - ``f_ext_gradient_dq``
     - tested
     - tested

The tests behind the floating-base entries of the last five rows are in the
receipt collection ``test/gpu-proof-tests.txt``, so a full receipt of a
release validates them.

.. _joint-and-interface-restrictions:

Joint types and restrictions
----------------------------

This is the one list of restrictions by joint type and integration scheme.
"Refused" means the generator raises ``NotImplementedError`` when the
operation is requested.

.. list-table:: Joint types
   :header-rows: 1
   :widths: 24 76

   * - Model feature
     - Status
   * - Planar and translation joints
     - The parser decomposes them into chains of scalar joints. The
       generator refuses a joint that is still of type ``planar``.
   * - Arbitrary joint axis
     - ``inverse_dynamics``, ``crba``, ``aba`` and ``minv`` are tested,
       including branching models. Second order (``idsva_so``,
       ``fdsva_so``) through the world-frame kernel is refused for a scalar
       joint with a skew axis, except on a fixed base with a ball joint.
       Other combinations are unqualified.
   * - Mimic joints, constant multiplier
     - Dependent bodies are kept and coordinates are reduced. All value
       operations and every gradient are implemented on both bases:
       the dynamics gradients, the end-effector gradient and Hessian,
       ``idsva_so``, ``fdsva_so``, ``f_ext_gradient`` and the integrator
       gradients. ``minv`` is a dense inverse of the reduced CRBA matrix. The
       centroidal family and its derivatives are tested on fixed-base mimic
       robots.
   * - Mimic joints, polynomial coupling
     - Implemented: the dynamics values and first-order gradients,
       end-effector pose and its gradient, the frame family, the
       integrator and its gradient, the regressors, the centroidal family,
       ``coriolis_matrix``, the ``_runtime`` end-effector operations and the
       external-force gradients. Every other operation is refused, including
       ``idsva_so``, ``fdsva_so`` and ``end_effector_pose_hessian``.
   * - Spherical joint, fixed base
     - Implemented: ``inverse_dynamics``, ``nonlinear_effects``, ``crba``,
       ``minv`` (dense inverse of CRBA), ``forward_dynamics``, ``aba``, the
       dynamics gradients, ``idsva_so``, ``fdsva_so``,
       ``forward_dynamics_armature_gradient``, ``inverse_dynamics_regressor``,
       its gradient, ``forward_dynamics_parameter_gradient``, the
       end-effector pose with its gradient and Hessian, ``frame_jacobian``,
       ``integrator``, its gradient and ``integrator_hessian`` (single-stage
       schemes). Every other
       operation is refused.
   * - Spherical joint behind a floating base
     - Implemented: ``inverse_dynamics``, ``crba``, ``minv``,
       ``forward_dynamics``, their first-order gradients,
       ``inverse_dynamics_regressor``, its gradient,
       ``forward_dynamics_parameter_gradient`` and the end-effector pose
       with its gradient and Hessian. Every other operation is refused. No
       MuJoCo twin is generated. ``handle.mujoco`` on the NumPy handle
       composes the dynamics values and the loaded first-order gradients on
       the host (:doc:`../user_guide/python/mjx_convention`).

Integration schemes:

* Integrator gradients with a multi-stage scheme (midpoint, trapezoidal,
  RK4) do not compile for a robot with a spherical joint or for a MuJoCo
  twin. MuJoCo-convention integration supports Euler and semi-implicit Euler
  only.
* ``plant_step_hessian`` supports Euler and semi-implicit Euler on fixed and
  floating bases, and the build must include ``fdsva_so``.
* The momentum cost uses the full ``2*NV`` tangent-state gradient and a
  Gauss-Newton Hessian, and requires ``dccrba``.
* ``fk_batched`` is a single-leaf pose helper. It is not generated for
  spherical models or models with more than 32 joints.

.. _python-backend-interfaces:

Methods by Python handle
------------------------

This section lists which Python handle has which method.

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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
       scheme or convention. See :ref:`joint-and-interface-restrictions`.
   * - Resource limit
     - The generated code exceeds the GPU's launch or memory limits for a
       robot or batch. The presence of a method does not remove the limit.

Differences between the handles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

The configurations measured or validated for a release are on the
:doc:`release measurements <../release_measurements>` and its linked receipts.

Shared-Memory Fallbacks
-----------------------

A generated kernel keeps its scratch in shared memory when that fits the
target budget, and otherwise moves buffers to the global workspace (see
:doc:`../user_guide/cuda/resource_tier_system`). The default target is
96 KiB:

.. code-block:: bash

   GRID_CUDA_TARGET_SHARED_MEM_BYTES=98304

Set a lower target to test the fallback paths. Set a higher one only when the
deployment GPU supports that much dynamic shared memory. Before a launch the
runtime compares the request with the device limit. The selection depends on
robot dimensions, base type and topology, never on a robot's name.

Known limits
------------

* Double precision (``dtype="float64"``) is an alpha feature. Double arenas
  halve the headroom under the per-block limit, and the spill ladders are
  not complete for large robots. Example: the ``g1`` floating-base
  forward-dynamics inertial-parameter gradient requests about 187 KiB of
  shared memory in double at the minimal tier, above the RTX 5090 limit. Such
  a kernel is left unregistered in a double build and raises when called.
* FDSVA-SO on ``g1_floating`` needs a spilling placement under the sm_120
  limit of about 100 KiB; the generator selects it.
* Run Compute Sanitizer on a supported GPU and driver before treating a
  fallback path as sanitizer-clean.
* The best tier depends on register pressure and occupancy. Measure on the
  target GPU. The tier names are ``TIER_SHARED``, ``TIER_LITE`` and
  ``TIER_MINIMAL``; ``TIER_PERF`` is not accepted.

Sources of the algorithms
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Algorithm
     - Source
   * - RNEA, CRBA, ABA
     - `Featherstone <https://link.springer.com/book/10.1007/978-1-4899-7560-7>`__
   * - Direct inverse of the mass matrix
     - `Carpentier <https://hal.science/hal-01790934>`__
   * - Analytical gradients of inverse and forward dynamics
     - `Carpentier <https://hal.archives-ouvertes.fr/hal-01790971>`__
   * - IDSVA-SO and FDSVA-SO
     - `Singh, Russell and Wensing <https://arxiv.org/abs/2302.06001>`__

Each operation is described on its page under
:doc:`../user_guide/algorithms/index`.
