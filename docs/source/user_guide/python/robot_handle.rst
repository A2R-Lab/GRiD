The robot handle
================

The ``grid-rbd`` package wraps GRiD's per-robot CUDA codegen behind a
two-tier Python API: a slow one-time ``register_robot()`` step that
generates and compiles a per-robot ``.so``, and fast subsequent
algorithm calls on the returned handle.

``register_robot`` accepts a ``backend=`` argument, ``"numpy"`` (the
default, returning a ``RobotHandle``), ``"jax"`` (a ``JaxRobotHandle``)
or ``"torch"`` (a ``TorchRobotHandle``), and a ``urdf_string=`` argument
to register from inline URDF text instead of a file on disk. All three
backends share the same content-addressed ``.so`` cache.

Source: ``bindings/`` in the GRiD repo.

.. seealso::

   :doc:`../getting_started/building_and_caching` is the short canonical
   path: one-call ``load_robot``, cache anatomy and warm-up recipes.

Install
-------

.. code-block:: shell

   pip install grid-rbd            # numpy backend; add [jax], [torch] or [all]

To develop GRiD, use an editable install from a checkout instead
(``pip install -e ".[all]"`` from the repository root, or
``bash install/base_install.sh``); it builds a small pybind11 extension
(``grid_rbd._core``) at install time. ``nvcc`` is not required for either
install. It is required only by :py:func:`grid_rbd.register_robot`, which
compiles a per-robot ``.so`` on first call. See
:doc:`../getting_started/installation`.

Register-then-run UX
--------------------

.. code-block:: python

   import grid_rbd

   # One-time per (robot, options, GRiD version, CUDA arch).
   # cold: one nvcc build (the cold/warm table on Fast Robot Setup has the
   # per-robot numbers); warm: seconds.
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

A complete walkthrough exercising every bound method is at
``bindings/examples/quickstart_iiwa14.py``.

Method surface
--------------

Inputs are 2D arrays of any float dtype, cast to ``float32`` on the way in
(see Precision below), with the batch on axis 0. A configuration has
``num_joints`` entries (``NJ``, the configuration width ``nq``) on axis 1. On
a floating base that is ``NV + 1``, because the base quaternion has four
entries; a velocity, acceleration or torque is passed at the tangent width
``NV`` (``num_vel``). Outputs are batched on axis 0 with the shapes below:
dynamics vectors, matrices, Jacobians and gradients are ``NV``-wide (on a
fixed base with scalar joints ``NV == NJ``). ``gravity`` is the
signed gravitational acceleration, default ``-9.81`` (standard downward
gravity). This is the same convention as
``RBDReference.inverse_dynamics(..., gravity=-9.81)`` and pinocchio, so
pass the same value to both for cross-validation.

.. list-table::
   :header-rows: 1
   :widths: 35 30 35

   * - Method
     - Returns
     - Notes
   * - ``inverse_dynamics(q, qd, qdd=None)``
     - ``(B, NV)``
     - Inverse dynamics bias (RNEA); alias ``rnea``. ``qdd=None`` gives the
       bias ``c = h − g``; a nonzero ``qdd`` adds the ``M·qdd`` term.
   * - ``minv(q)``
     - ``(B, NV, NV)``
     - Direct mass-matrix inverse.
   * - ``forward_dynamics(q, qd, u)``
     - ``(B, NV)``
     - ``M⁻¹·(τ − c)``; alias ``fd``.
   * - ``aba(q, qd, u)``
     - ``(B, NV)``
     - Articulated body algorithm FD.
   * - ``crba(q)``
     - ``(B, NV, NV)``
     - Composite-rigid-body mass matrix.
   * - ``end_effector_pose(q)``
     - ``(B, 6*NUM_EES)``
     - ``[xyz, rpy]`` per EE.
   * - ``end_effector_pose_gradient(q)``
     - ``(B, 6*NUM_EES, NV)``
     - EE pose Jacobian ``d(pose)/dv`` in tangent space (matches pinocchio).
       Fixed-base ``NV == NJ``; floating-base ``NV = 6 + n_joints`` (spatial
       twist, ``[omega; v]``) rather than the older quaternion-derivative columns.
   * - ``end_effector_pose_hessian(q)``
     - ``(B, 6*NUM_EES, NV, NV)``
     - EE pose Hessian (∂²ee/∂q²).
   * - ``inverse_dynamics_gradient(q, qd, qdd=None)``
     - ``(B, NV, 2*NV)``
     - ``[dc_dq | dc_dqd]``.
   * - ``forward_dynamics_gradient(q, qd, u)``
     - ``(B, NV, 2*NV)``
     - ``[df_dq | df_dqd]``.
   * - ``idsva_so(q, qd, qdd=None)``
     - tuple of 4 ``(B, NV, NV, NV)``
     - Second-order ID (dispatched).
   * - ``fdsva_so(q, qd, u)``
     - tuple of 4 ``(B, NV, NV, NV)``
     - Second-order FD.
   * - ``com(q)`` / ``ccrba(q, qd)`` / ``energy(q, qd)``
     - varies
     - Centroidal kinematics (CoM + CoM Jacobian; CMM ``A`` + momentum ``h``;
       KE/PE/mechanical energy).
   * - ``coriolis_matrix(q, qd)``
     - ``(B, NV, NV)``
     - Coriolis matrix ``C(q,q̇)`` (``C·q̇ + g = nonlinear_effects``).
   * - ``kinetic_energy_regressor(q, qd)`` / ``potential_energy_regressor(q)``
     - ``(B, 10*NB)``
     - Inertial-parameter energy regressors (``E = y·π``).
   * - ``dccrba(q)``
     - ``(B, 6, NV, NV)``
     - ∂A/∂q tensor (centroidal-momentum-matrix derivative).
   * - ``cmm_time_variation(q, qd)``
     - ``(B, 6, NV)``
     - Ȧ = ``Σ_i (∂A/∂q_i)·q̇_i``.
   * - ``frame_jacobian(q)`` / ``frame_jacobian_dot(q, qd)`` / ``osc_inertia(q)``
     - ``(B, 6, NV)`` / ``(B, 6, NV)`` / ``(B, 6, 6)``
     - General-frame J / J̇ (runtime ``target_jid`` + ``reference_frame``) and
       operational-space inertia Λ.
   * - ``frame_velocity(q, qd)`` / ``frame_acceleration(q, qd, qdd)``
     - ``(B, 6)`` / ``(B, 6)``
     - Frame twist ``J q̇`` and frame acceleration ``J q̈ + J̇ q̇`` (runtime
       ``target_jid`` + ``reference_frame``): pinocchio's ``getFrameVelocity``
       and ``getFrameAcceleration`` in LOCAL and WORLD, the classical
       acceleration in LOCAL_WORLD_ALIGNED.
   * - ``frame_velocity_gradient(q, qd)`` / ``frame_acceleration_gradient(q, qd, qdd)``
     - ``(B, 6, 2*NV)`` / ``(B, 6, 3*NV)``
     - ``[dv/dq | dv/dq̇]`` and ``[da/dq | da/dq̇ | da/dq̈]`` of the two above
       in the local tangent chart (pinocchio's ``getFrameVelocityDerivatives``
       / ``getFrameAccelerationDerivatives`` in LOCAL and WORLD; in
       LOCAL_WORLD_ALIGNED the q block also moves the frame origin).
   * - ``end_effector_pose_runtime(q, ee_joint_names=None, ee_offsets=None)``
     - ``(B, 6*NUM_EES)``
     - Runtime arbitrary multi-EE pose (runtime target joints + per-target
       offset); ``end_effector_pose_gradient_runtime`` returns its Jacobian.
   * - ``inverse_dynamics_regressor(q, qd, qdd=None)``
     - ``(B, NV, 10*NB)``
     - Joint-torque inertial-parameter regressor ``Y`` (``tau = Y·π``);
       bound on all three backends.
   * - ``inverse_dynamics_wrt_params(q, qd, params)`` /
       ``forward_dynamics_wrt_params(q, qd, u, params)``
     - ``(B, NV)``
     - jax/torch only: ID / FD as differentiable-in-π ops; autograd flows
       the analytic ``∂c/∂π = Y`` / ``∂q̈/∂π = −M⁻¹Y`` to ``params``.
   * - ``forward_dynamics_parameter_gradient(q, qd, u)``
     - ``(B, NV, 10*NB)``
     - jax/torch only: the FD inertial-parameter gradient ``∂q̈/∂π = −M⁻¹Y``.
   * - ``attach_tool(joint, mass=..., ...)`` / ``detach_tool()`` /
       ``tool_fext(q, wrench)``
     - varies / none / ``(B, 6*NB)``
     - Runtime welded tool/payload (``enable_tool=True``): numpy computes
       the composed payload inertia + tool-tip frame and delegates to the
       runtime tables; ``tool_fext`` maps a world-aligned tool-tip wrench to
       joint-local ``f_ext``.
   * - ``contact_fext(q, f_c)`` (+ the ``contact_frames`` property)
     - ``(B, 6*NB)``
     - Multi-contact: maps per-contact-frame world-aligned wrenches to
       joint-local ``f_ext``; needs a ``register_robot(contact_frames=[...])``
       build.
   * - ``xfrc_to_link_wrench(q, xfrc, point=None)`` /
       ``link_wrench_to_xfrc(q, f_ext, point=None)``
     - ``(B, NB, 6)``
     - MuJoCo ``xfrc_applied`` rows (per body ``[force; torque]``, world-aligned,
       at the body centre of mass or at ``point``) converted on the GPU to
       link-frame ``f_ext`` at ``q``, and the inverse. The MuJoCo interfaces
       take such rows directly as ``f_ext``
       (``wrench_convention="mujoco_world_com"``, their default) and keep the
       force fixed in the world across integrator stages, on the NumPy, JAX
       and PyTorch handles; ``jax.grad`` and PyTorch ``backward`` through the
       value methods differentiate with the force held fixed in the world.
       ``point=`` on those methods moves the point of application
       (``xfrc_points`` holds the baked one).
   * - ``project_body_names()`` / ``xfrc_from_mujoco(mujoco_body_names, xfrc_applied)`` /
       ``xfrc_to_mujoco(mujoco_body_names, xfrc)``
     - ``(NB, 6)`` / ``(nbody, 6)``
     - The link name of each row of an ``xfrc`` argument, and the rows of a raw
       ``data.xfrc_applied`` reordered to them by name and back. A nonzero row
       on a body GRiD does not model raises.
   * - ``f_ext_gradient(q)`` / ``xfrc_gradient(q, point=None)``
     - dict of ``(B, NV, 6*NB)`` and ``(B, NV, 6*NB, NV)`` blocks
     - Derivatives of the dynamics in the load: ``dtau_dfext``,
       ``dqdd_dfext``, ``did_du_dfext_dq``, ``did_du_dfext_dqd`` and the mixed
       block ``dqdd_dfext_dq`` for a link-frame load; ``dtau_dxfrc``,
       ``dqdd_dxfrc`` and ``dqdd_dxfrc_dq`` for a world-fixed load on the
       MuJoCo interfaces. Composed on the host from the dynamics kernels at
       unit loads.
   * - ``world_wrench_jacobian(q, point=None)``
     - ``(B, NV, 6*NB)``
     - ``G`` with ``τ_ext = G xfrc``: the generalized force of world-fixed rows
       per unit row. ``−G`` is ``dtau_dxfrc`` and ``M⁻¹G`` is ``dqdd_dxfrc``.
       Standard coordinates.
   * - ``world_wrench_gradient(q, xfrc, point=None)``
     - ``(B, NV, NV)``
     - ``C = ∂τ_ext/∂q`` of world-fixed ``xfrc`` rows: the MuJoCo interfaces
       return ``∂τ/∂q = ∂ID/∂q − C`` and ``∂q̈/∂q = −M⁻¹(∂ID/∂q − C)``, with
       the unloaded ``∂ID/∂q``, under
       ``wrench_convention="mujoco_world_com"``. On a floating base the two
       gradients are composed in the standard coordinates and then mapped to
       MuJoCo coordinates on the host. The step Jacobians
       (``integrator_gradient``, ``plant_step_gradient``) take the same load on
       a fixed base for every scheme and on a floating base for Euler and
       semi-implicit Euler.
   * - ``world_wrench_hessian(q, xfrc, point=None)``
     - ``(B, NV, NV, NV)``
     - ``H = ∂C/∂q`` of world-fixed ``xfrc`` rows, entry ``[k, m, l]`` the
       derivative of ``C[k, m]`` along tangent direction ``l``. Under
       ``wrench_convention="mujoco_world_com"`` on a fixed base ``idsva_so``
       returns the unloaded configuration block minus ``H`` and ``fdsva_so``
       composes its configuration block from it; the other second-order blocks
       do not depend on how the force is held. On a floating base the tensors
       composed this way are mapped to MuJoCo coordinates on the host.
       ``plant_step_hessian`` takes the same load for Euler and semi-implicit
       Euler on both bases. ``H`` is not symmetric in its last two indices on
       a robot with spherical joints or a floating base.
   * - ``set_inertia_params(t)`` / ``set_transform_params(t)`` /
       ``set_joint_dynamics(damping=, friction=, friction_width=)`` /
       ``set_armature(a)``
     - none
     - Runtime-mutable model tables (flag-gated builds; no recompile).
       ``friction_width`` is accepted on a ``friction_model="tanh"`` build;
       ``set_armature`` on a ``runtime_armature`` build.
   * - ``fk_batched(q)``
     - ``(B, 7)``
     - Large-batch forward kinematics for the leaf EE frame
       (``[xyz, quat wxyz]``); ``use_warp=True`` selects the warp-cooperative
       variant.

Validation against ``RBDReference`` lives at
``test/python_wrappers/test_iiwa14_smoke.py``, which compares the numerical
methods at float32 precision.

Precision
---------

GRiD computes in fp32 on the GPU. Inputs of any float dtype are cast to
``float32`` before the launch and outputs are ``float32``; the signed receipt
and the release timing both ran this path.

Single precision has a cost on ill-conditioned models. On a floating-base robot
with light distal links the mass matrix has a condition number of 1e4 to 1e5, and
at high joint velocity the acceleration is much smaller than the terms that form
it. Forward dynamics is then accurate to 1e-5 to 5e-4 instead of 1e-6, and its
gradient in ``q`` to about 1e-2 of the gradient's norm. The integrator gradients
inherit this, most visibly RK4 at a large step. The validation suite records the
measured bound per robot (Kinova Gen3 on a floating base is the worst case it
covers, at 2e-2 through one RK4 step of 0.1 s). Moderate states are far from
these figures. If an application needs tighter derivatives in such states, use
the fp64 tier below.

``dtype="float64"`` selects the fp64 tier, an alpha feature. It builds a
separate ``.so`` (``-DGRID_WRAPPER_T_DOUBLE`` and the codegen knob that
re-derives the shared-memory spill tiers for 8-byte values) whose handle takes
and returns ``float64`` arrays computed end to end in double, on the numpy,
jax and torch backends. The tier is kept in full but it is not validated by
the receipt: its tests are collected in a separate lane (``make test-fp64``),
it is not guaranteed to build or fit on every robot (double arenas halve the
headroom under the per-block shared-memory cap, and big-robot kernels that
already spill fully at fp32 are left unregistered and raise when called), and
``register_robot`` emits one warning per process when it is selected. Full
fp64 support is on the roadmap.

Dimensions and layouts
----------------------

Every handle exposes three read-only widths (the legacy names remain as
aliases):

.. list-table::
   :header-rows: 1
   :widths: 14 22 64

   * - Name
     - Legacy alias
     - Meaning
   * - ``nq``
     - ``num_joints``
     - Configuration width: ``q`` is ``(B, nq)``. Fixed base: the joint
       count. Floating base: ``7 + joints``, ``[p(3), quat xyzw(4), joints]``.
   * - ``nv``
     - ``num_vel``
     - Tangent width: matrix and gradient outputs are ``nv``-wide
       (``minv`` is ``(B, nv, nv)``, ``*_gradient`` blocks are ``nv`` columns).
       Floating base: ``6 + joints``, ``[v_lin(3), omega(3), joints]`` in the
       pinocchio ``LOCAL`` convention (``output_convention="mujoco"`` flips the
       root block, see :doc:`mjx_convention`).
   * - ``nb``
     - ``num_bodies``
     - Body count (base included on a floating base): ``f_ext`` is
       ``(B, nb, 6)`` or ``(B, 6*nb)``, one wrench per body in the link frame.

Velocity-space inputs and dynamics vector outputs are nv-wide. ``qd``,
``qdd`` and ``u`` are passed at the tangent width ``nv`` on every surface
(NumPy, JAX, PyTorch and the C ABI), and ``inverse_dynamics``,
``forward_dynamics``, ``aba``, ``nonlinear_effects`` and
``generalized_gravity`` return ``(B, nv)``. This is the Pinocchio and MuJoCo
convention; on a scalar-joint fixed base ``nq == nv`` and nothing changes. An
``nq``-wide padded array on a floating-base robot raises a ``ValueError``
naming the tangent width rather than being sliced silently. The kernels'
padded staging layout (:doc:`input_output_abi`) is internal to
the compiled wrapper.

End-effector target selection
-----------------------------

By default ``register_robot`` uses GRiD's default EE choice (all leaf
nodes). Pass ``ee_joint_names=["iiwa_joint_7"]`` to bake a specific
fixed-joint target into the codegen:

.. code-block:: python

   handle = grid_rbd.register_robot(
       name="iiwa14_wrist",
       urdf_path="iiwa.urdf",
       ee_joint_names=["iiwa_joint_7"],
   )

A different ``ee_joint_names`` value lands in a separate cache entry, so
both targets can coexist in the cache.

``grid_plant`` cost / barrier / plant-step methods
--------------------------------------------------

The handle also exposes the generated ``grid_plant`` trajectory-
optimization surface (validated against ``RBDReference._PlantMixin``).
All take/return 2D arrays with axis 0 = batch; cost methods return
``(value, grad, hess)`` and barriers return ``(value, grad, hess_diag)``.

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
       (fixed- and floating-base, euler/semi-implicit-euler; RK deferred)

``plant_step_hessian`` is computed by the NumPy handle; the JAX and PyTorch
handles run it through that handle on concrete arrays and return a framework
array (a traced or gradient-carrying call raises). See :doc:`../algorithms/integrators_and_plant` for
input layouts, diagonal weights and derivative scope.

``plant_step_gradient`` uses a full shared-memory arena. It rejects a model
whose arena exceeds the active device's per-block capacity; use
``integrator_gradient(q, qd, u, dt)`` for the equivalent state-transition
Jacobian through the tiered workspace path. The two allocations are not
interchangeable: a spill-selected integrator allocation can be smaller than
the plant layout. Native callers of ``plant_step_gradient_arena<T>::carve``
must allocate
``grid_plant::PLANT_STEP_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>()`` bytes.
An enclosing kernel must also budget its own static and dynamic storage.

See also
--------

* :doc:`../../contributing/benchmarks`: bench harness and what the methods cost.
* :doc:`../algorithms/index`: algorithm-level docs.
* :doc:`../../api_reference/model_coordinates`: the handle's ``model_descriptor``,
  coordinate ownership and named frames.
* :doc:`../../api_reference/integration_conventions`: what ``plant_step_gradient``
  and ``plant_step_hessian`` differentiate on a floating base or a spherical joint.
