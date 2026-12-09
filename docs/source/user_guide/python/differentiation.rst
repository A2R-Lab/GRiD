Differentiation
===============

``jax`` and ``torch`` handles attach an analytic backward (a batched VJP
through the ``*_gradient`` kernels) to exactly the methods below; everything
else is forward-only on every backend. Differentiating a forward-only method
raises on both handles and never returns a zero gradient. On jax it is jax's
own ``ValueError`` for an FFI call without a rule ("The FFI call to ...
cannot be differentiated"). On torch it is a ``NotImplementedError`` that
names the method, raised when grad mode is enabled and an input requires a
gradient: detach the inputs or call the method under ``torch.no_grad()`` to
take the value alone. ``grid_rbd.torch.FORWARD_ONLY_METHODS`` lists the
methods. ``plant_step`` is forward-only without a load (``integrator``
returns the same step and is differentiable) and differentiable under a
world-fixed load, on both handles.

.. list-table::
   :header-rows: 1
   :widths: 30 26 44

   * - Method
     - Differentiable inputs
     - Notes
   * - ``forward_dynamics`` / ``aba``
     - ``q``, ``qd``, ``u``, ``f_ext``
     - ``∂qdd/∂u = M⁻¹``. A link-frame load enters through its generalized
       force, ``∂qdd/∂f_ext = M⁻¹ Jᵀ`` with ``J`` the stacked link-frame body
       Jacobians.
   * - ``inverse_dynamics``
     - ``q``, ``qd``, ``qdd``, ``f_ext``
     - ``∂τ/∂qdd = M(q)``, from the ``crba`` kernel in the convention of the
       call, and ``∂τ/∂f_ext = -Jᵀ``. An omitted ``qdd`` is a constant zero
       and has no cotangent.
   * - ``end_effector_pose``
     - ``q``
     - the derivative of the returned coordinates ``[xyz, rpy]`` (6 per EE),
       i.e. a coordinate, not a geometric, orientation derivative.
       ``fk_batched`` is the 7-coordinate position + quaternion surface and is
       forward-only.
   * - ``integrator``
     - ``q``, ``qd``, ``u``, ``f_ext``
     - through the baked ``integrator_with_gradient`` kernel (the same fused
       step + Jacobian that ``integrator_gradient`` / ``plant_step_gradient``
       return); ``dt``/steps are static. A link-frame load is differentiated
       for the schemes that evaluate the dynamics once (``euler``,
       ``semi_implicit_euler``, ``constant_acceleration``), where it adds
       ``Jᵀ f_ext`` to ``u``; a multistage scheme raises when its load
       cotangent is requested. On a floating base or a spherical
       joint the state cotangent of ``x_{k+1}`` is pulled onto the kernel's
       tangent rows at ``q_{k+1}`` by the chart's output map (``R(q_{k+1})``
       on the pin linear block, ``0.5 q (x) (delta, 0)`` on each quaternion
       block), then the ``q`` cotangent is pulled back to the input
       quaternion as for every other op.
   * - ``inverse_dynamics_wrt_params``
     - ``params``, ``q``, ``qd``, ``f_ext``
     - local parameter sensitivity (``∂τ/∂π`` via the regressor at
       ``qdd = 0``) plus the ordinary ``q``/``qd``/``f_ext`` cotangents; see
       below.
   * - ``forward_dynamics_wrt_params``
     - ``params``, ``q``, ``qd``, ``u``, ``f_ext``
     - local parameter sensitivity (``∂qdd/∂π = -M⁻¹Y``) plus the ordinary
       ``q``/``qd``/``u``/``f_ext`` cotangents; see below.

A backward pass launches only the kernels of the inputs that are
differentiated, and a build is asked only for those. Differentiating
``inverse_dynamics`` in ``qdd`` needs ``crba`` in the ``algorithm_list``; the
cotangent of a link-frame ``f_ext`` needs the world-form kernels, which are
generated with ``inverse_dynamics`` for a robot without polynomial joint
coupling. A build that lacks the kernel raises at differentiation time and
names it. No differentiable input returns a zero in place of its derivative.
The kernels behind the ``qdd`` and ``f_ext`` cotangents check the
model-version stamp of the forward like every other gradient kernel, so a
backward pass that differentiates in those inputs alone also refuses a
runtime model edit made after the forward.

Each of these is a reverse-mode VJP only. There is no forward-mode
(``jax.jvp`` / ``jax.jacfwd`` through them fails) and no higher-order
autograd (differentiating the backward again is not supported; use the
explicit second-order kernels ``idsva_so`` / ``fdsva_so`` /
``end_effector_pose_hessian``, which are forward-only outputs), and
``jax.vmap`` composes only along the batch axis. The ``q`` cotangent on a
floating base is the exact ambient pullback through the kernel's quaternion
normalization (pinocchio handles) or the on-manifold pullback (``mjx``
handles); see *Gradient semantics* under the PyTorch section.

``*_wrt_params`` are local sensitivities, not parameterized functions.
``inverse_dynamics_wrt_params(q, qd, params)`` returns the same torque the
baked (or current runtime) inertial table gives, whatever ``params`` is
passed; the operand exists so that the backward can supply ``∂τ/∂π`` through
the regressor VJP. Use them as the linearization point for sysID /
calibration (the gradient with respect to ``π`` at the current model), not
as a function evaluated at a different ``π``. To change the model, call
``set_inertia_params`` (``runtime_inertia=True`` builds). The API does not
offer a functional parameterized forward.

Gradient semantics
------------------

The gradients mean the same thing on both backends.

On a floating base, with respect to ``q``, the analytic kernels
differentiate in the Pinocchio free-flyer tangent chart (``[v_lin local, ω
local, joints]``, nv-wide; that is what ``inverse_dynamics_gradient`` etc.
return). The public ``q`` is ``[pos(3), quat_xyzw(4), joints]`` (nq = nv+1),
and ``jax.grad`` / ``q.grad`` return the exact pullback to that layout: the
kernels evaluate ``R(p/|p|)``, so the value is ``f ∘ normalize`` on the
ambient quaternion and the gradient is its true ambient derivative (central
differences over any ``q`` component agree, including for a non-unit
quaternion; the radial direction is a null direction). Under
``output_convention="mujoco"`` the twins use the mjx free-joint chart
(linear world, angular local, ``quat_wxyz``) and expect a unit quaternion
(they do not renormalize): the returned ``q`` cotangent is the on-manifold
pullback (zero radial component). To obtain the tangent-space gradient
instead, contract the cotangent with the ``*_gradient`` Jacobian. Spherical
joints have their own four-position/three-tangent quaternion blocks. Their
pullbacks use the model's per-joint coordinate offsets, not a floating-root
assumption. Old spherical artifacts without this layout metadata must be
re-registered before using framework autodiff.

A link-frame ``f_ext`` is a differentiated input, and the ``q``/``qd``
gradients are taken at the given force (a fixed body-local wrench has
q-dependent joint torques). ``f_ext`` is ``(B, num_bodies, 6)`` or
``(B, 6*num_bodies)``; a single unbatched force, ``(num_bodies, 6)`` or
``(6*num_bodies,)``, is applied to every row, and a shape that does not match is rejected
before the FFI call (the native handlers reject a batch mismatch too).
