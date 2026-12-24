Differentiation
===============

The ``jax`` and ``torch`` handles attach an analytic backward, a batched VJP
through the ``*_gradient`` kernels, to exactly the methods below. Every other
method is forward-only on every backend. Differentiating a forward-only method
raises and never returns a zero gradient:

- On jax it is jax's own ``ValueError`` for an FFI call without a rule ("The
  FFI call to ... cannot be differentiated").
- On torch it is a ``NotImplementedError`` that names the method, raised when
  grad mode is enabled and an input requires a gradient. Detach the inputs or
  call the method under ``torch.no_grad()`` to take the value alone.
  ``grid_rbd.torch.FORWARD_ONLY_METHODS`` lists the methods.

``plant_step`` is forward-only without a load (``integrator`` returns the same
step and is differentiable) and differentiable under a world-fixed load
(:ref:`world-fixed-loads`), on both handles.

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
     - The derivative of the returned coordinates ``[xyz, rpy]`` (6 per EE):
       a coordinate derivative of the orientation, not a geometric one.
       ``fk_batched`` is the 7-coordinate position and quaternion output and
       is forward-only.
   * - ``integrator``
     - ``q``, ``qd``, ``u``, ``f_ext``
     - Through the fused step and Jacobian kernel that
       ``integrator_gradient`` and ``plant_step_gradient`` return. ``dt`` and
       the scheme are static. A link-frame load is differentiated for the
       schemes that evaluate the dynamics once (``euler``,
       ``semi_implicit_euler``, ``constant_acceleration``); a multistage
       scheme raises when its load cotangent is requested.
   * - ``inverse_dynamics_wrt_params``
     - ``params``, ``q``, ``qd``, ``f_ext``
     - Local parameter sensitivity (``∂τ/∂π`` through the regressor at
       ``qdd = 0``) and the ordinary ``q``, ``qd`` and ``f_ext`` cotangents.
   * - ``forward_dynamics_wrt_params``
     - ``params``, ``q``, ``qd``, ``u``, ``f_ext``
     - Local parameter sensitivity (``∂qdd/∂π = -M⁻¹Y``) and the ordinary
       ``q``, ``qd``, ``u`` and ``f_ext`` cotangents.

Each of these is a reverse-mode VJP only.
:doc:`jax_ik_gradient_descent` is a worked example.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Not provided
     - Use instead
   * - Forward mode (``jax.jvp``, ``jax.jacfwd`` through these methods fail)
     - Reverse mode, or the explicit ``*_gradient`` methods.
   * - Higher-order autograd (differentiating the backward again)
     - The explicit second-order methods ``idsva_so``, ``fdsva_so`` and
       ``end_effector_pose_hessian``, which are forward-only. A few second
       derivatives are exact and allowed (below).
   * - ``jax.vmap`` along an axis other than the batch
     - The batch axis.

A second differentiation raises where it would need the derivative of a gradient
kernel, and never drops that term.

* On PyTorch it is allowed where it is exact: in an input the operator is affine
  in (``u``, ``qdd``, a link-frame load) while the configuration is data, and in
  ``params`` for ``inverse_dynamics_wrt_params`` differentiated twice in
  ``params``, or first in a link-frame load and then in ``params``. The first
  gradient can also be differentiated in its cotangent
  (``torch.autograd.functional.jvp``). The order matters. For example, differentiating
  ``forward_dynamics`` in ``u`` then ``qd`` works, while reversing that order
  raises ``NotImplementedError``. ``forward_dynamics_wrt_params`` never allows
  ``params`` as the second input, because the inverse mass depends on it.
* On JAX a second differentiation in ``params`` raises ``NotImplementedError``
  where a term would be missing, and one in an array that a kernel reads raises
  JAX's ``ValueError`` quoted above.

For second derivatives in ``params``, take finite differences of the first
gradient in the inertia table (``set_inertia_params``).

A backward pass launches only the kernels of the inputs that are
differentiated, and a build needs only those:

* Differentiating ``inverse_dynamics`` in ``qdd`` needs ``crba`` in the
  ``algorithm_list``.
* The cotangent of a link-frame ``f_ext`` needs the world-form kernels, which
  are generated with ``inverse_dynamics`` for a robot without polynomial
  joint coupling.
* A build that lacks the kernel raises at differentiation time and names it.

Every gradient kernel checks the model version stamped by the forward, so a
runtime model edit between a forward and its backward raises
(:doc:`runtime_contexts`).

``*_wrt_params`` are local sensitivities
----------------------------------------

``inverse_dynamics_wrt_params(q, qd, params)`` returns the torque of the
installed inertial table, whatever ``params`` is passed. The operand exists so
that the backward can supply ``∂τ/∂π`` through the regressor. Use these
methods for the gradient with respect to ``π`` at the current model, as in
system identification and calibration, not to evaluate the dynamics at another
``π``. To change the model, call ``set_inertia_params`` on a
``runtime_inertia=True`` build (:doc:`runtime_model_parameters`).

Gradient semantics
------------------

The gradients mean the same thing on both backends.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Case
     - The ``q`` cotangent
   * - Floating base, standard convention
     - The kernels differentiate in the Pinocchio free-flyer tangent
       (``[v_lin local, ω local, joints]``, ``nv`` wide), which is what
       ``inverse_dynamics_gradient`` returns. ``q`` is ``[pos(3),
       quat_xyzw(4), joints]``, and ``jax.grad`` and ``q.grad`` return the
       exact pullback to that layout. The kernels normalize the quaternion,
       so the value is ``f ∘ normalize`` and the gradient is its true ambient
       derivative: central differences over any component of ``q`` agree,
       also for a non-unit quaternion, and the radial direction is a null
       direction.
   * - Floating base, MuJoCo convention
     - The twins use the MuJoCo free-joint chart (linear world, angular
       local, ``quat_wxyz``). The value is that of the normalized quaternion.
       The cotangent is the pullback on the manifold, with zero radial
       component. Pass a unit quaternion when you differentiate.
   * - Spherical joints
     - Each has its own block of four positions and three tangent entries.
       The pullback uses the model's per-joint coordinate offsets. A
       spherical artifact built without this layout metadata must be
       registered again before framework autodiff is used.
   * - ``integrator`` on a floating base or a spherical joint
     - The state cotangent of ``x_{k+1}`` is first pulled onto the kernel's
       tangent rows at ``q_{k+1}`` by the output map of the chart, then the
       ``q`` cotangent is pulled back to the input quaternion as for every
       other method.

To obtain the tangent-space gradient instead, contract the output cotangent
with the ``*_gradient`` Jacobian.

A link-frame ``f_ext`` is a differentiated input, and the ``q`` and ``qd``
gradients are taken at the given force: a wrench fixed in the body frame has
joint torques that depend on ``q``. :doc:`external_forces` gives its shapes.
A shape that does not match is rejected before the call.
