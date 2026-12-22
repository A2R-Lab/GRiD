Integrators and the plant layer
===============================

.. currentmodule:: RBDReference.RBDReference

Overview
--------
A trajectory optimizer needs the discrete step ``x_{k+1} = f(x_k, u_k)``,
its derivatives, and the costs and constraints of the problem, batched over
the knot points. GRiD generates these with the dynamics, so that a shooting
or collocation iteration can stay on the GPU. The integrators are in the
``grid`` namespace. The costs and barriers are in the ``grid_plant``
namespace and have matching methods on the Python handles. The Python
bindings always include the plant block; :doc:`../cuda/codegen` states when
a generated header includes it.

Signature
---------
.. code-block:: python

   x_next = h.integrator(q, qd, u, dt, integrator_type="rk4")   # (B, NQ + NV)
   AB     = h.integrator_gradient(q, qd, u, dt, integrator_type="rk4")   # (B, 2*NV, 3*NV)

   x_next = h.plant_step(x, u, dt, integrator_type="euler")     # x = [q; qd], (B, NX)
   AB     = h.plant_step_gradient(x, u, dt, integrator_type="euler")    # [A | B]
   H      = h.plant_step_hessian(x, u, dt, integrator_type="euler")     # NumPy: (B, 2*NV, 3*NV, 3*NV)

   value, grad, Hcost = h.quadratic_state_cost(x, x_des, Q)
   value, grad, Hcost = h.quadratic_input_cost(u, u_des, R)
   value, grad, Hcost = h.ee_pos_cost(q, p_des, W)       # first EE only
   value, grad, Hcost = h.com_cost(q, p_des, W)
   value, grad, Hcost = h.momentum_cost(q, qd, h_des, W) # tangent [dq | dv] derivatives
   value, grad, Hdiag = h.joint_position_barrier(q, lower, upper, mu)

``dt`` and ``gravity=-9.81`` are runtime arguments. The gradient is
``[A | B] = ∂x_{k+1}/∂(x, u)`` in the tangent space, ``2·NV`` rows by
``3·NV`` columns. The Hessian is the second-order sensitivity of the same
step. ``integrator_type`` defaults to ``euler``; ``rk3`` and ``si_euler``
are not accepted.

.. list-table:: Integration schemes
   :header-rows: 1
   :widths: 30 70

   * - ``integrator_type``
     - Scheme
   * - ``euler``, ``semi_implicit_euler``
     - one forward-dynamics evaluation
   * - ``constant_acceleration``
     - one evaluation: ``q_next = integrate(q, dt*v + 0.5*dt**2*a)``,
       ``v_next = v + dt*a``
   * - ``midpoint``
     - two stages, second order
   * - ``trapezoidal``
     - explicit two-stage Heun, second order. It is not an implicit solve.
   * - ``rk4``
     - four stages, fourth order on Euclidean configurations

The multi-stage schemes advance the full state. Each stage retracts from the
initial configuration with the preceding stage velocity, evaluates forward
dynamics there, and combines velocities and accelerations with the scheme's
weights. Controls and body-local external forces are constant over the step.
The base-point retraction limits rotational convergence to second order,
including for RK4; no Munthe-Kaas correction is applied.

Inputs, outputs and scope
---------------------------

The ``integrator`` calls take ``q`` of shape ``(B, NQ)`` and ``qd``, ``u`` of
shape ``(B, NV)``. The ``plant_step`` calls take ``x`` of shape
``(B, NQ+NV)`` and ``u`` of shape ``(B, NV)``. Both return the state of width
``NX = NQ + NV``. Derivative outputs use the ``2*NV`` tangent state, not the
stored quaternion coordinates. A :ref:`CPU diagnostic
<an-integrator-diagnostic>` shows the position update under constant
acceleration.

.. list-table:: Limits; each unsupported case raises an error
   :header-rows: 1
   :widths: 34 66

   * - Operation
     - Supported
   * - ``plant_step_hessian``
     - Euler and semi-implicit Euler, fixed and floating bases. The JAX and
       PyTorch handles run it through the NumPy handle on concrete arrays.
       The build must include ``fdsva_so``. The generated operation is
       ``integrator_hessian``. The default build includes it, and a subset
       ``algorithm_list`` must name it
       (:doc:`support matrix <../../api_reference/cuda_support_status>`).
   * - Multi-stage integrator gradients
     - Not on robots with spherical joints.
   * - MuJoCo-convention integration, values and gradients
     - Euler and semi-implicit Euler only.
   * - Momentum cost
     - Requires ``dccrba``. Not on the largest humanoids.

.. list-table:: Cost and barrier arguments (weights are diagonal, given as vectors)
   :header-rows: 1
   :widths: 30 34 36

   * - Method
     - Targets and weights
     - Gradient and Hessian coordinates
   * - ``quadratic_state_cost``
     - ``x_des``, ``Q``: ``(B, NX)``
     - all ``NX`` stored coordinates; exact Hessian
   * - ``quadratic_input_cost``
     - ``u_des``, ``R``: ``(B, NV)``
     - ``NV``; exact Hessian
   * - ``ee_pos_cost`` (first end effector), ``com_cost``
     - ``p_des``, ``W``: ``(B, 3)``
     - ``2*NV`` tangent; Gauss-Newton Hessian
   * - ``momentum_cost``
     - ``h_des``, ``W``: ``(B, 6)``
     - ``2*NV`` tangent ``[dq | dv]``, with configuration and cross blocks;
       Gauss-Newton Hessian ``(2*NV, 2*NV)``
   * - ``joint_position_barrier``
     - bounds ``(B, NQ)``, runtime ``mu``
     - the third output is the Hessian diagonal
   * - ``joint_velocity_barrier``, ``joint_torque_barrier``
     - bounds ``(B, NV)``, runtime ``mu``
     - the third output is the Hessian diagonal

Each cost returns its value ``(B,)``, its gradient and its Hessian. A finite
log-barrier bound requires a strictly interior input; an infinite bound
contributes no term. On quaternion models, end-effector position, center of
mass and momentum use the compact ``2*NV`` layout. The raw state cost retains
``NQ + NV`` coordinates.

The momentum cost uses the residual ``r = A(q)*qd - h_des`` and the full
residual Jacobian ``J = [(dA/dq)*qd | A]`` from ``dccrba``. Its gradient is
``J.T @ (W*r)`` and its Hessian ``J.T @ diag(W) @ J``. The Hessian omits the
curvature of the residual, so it is not the exact Hessian at a nonzero
residual. In the MuJoCo convention the derivatives include the configuration
dependence of the velocity-frame conversion.

For direct C++ calls with ``ACCUMULATE=true``, initialize the gradient and
Hessian in the requested output frame. Raw state, center-of-mass and
end-effector position costs transform only their own contribution before
adding it. The joint barrier functions have no ``ACCUMULATE`` parameter and
always add to their output. With ``MUJOCO_OUTPUT=true``, the base translation starts at
``NQ`` in the raw state's velocity block and at zero in the geometric costs.

For ``ee_pos_cost_hessian``, ``PSD_CLAMP=true`` floors the eigenvalues of the
new configuration block before frame conversion and addition. A positive
floor can contribute even at zero weight. To project a sum, accumulate with
the clamp off and project the completed block separately. MuJoCo output
applies a change of basis to the Pinocchio Hessian. It does not differentiate
the change of basis itself.

What the step computes
----------------------

The integrator composes forward dynamics (the ``minv`` path) with the scheme
inside one kernel, so the four stages of ``rk4`` are one launch. A sequence
of separate Python calls is still one launch per call. The gradient uses the
analytical forward-dynamics gradient. The step Hessian composes
:ref:`dynamics-fdsva-so` with the integration map, including the
floating-base retraction derivatives.

On a floating base or a spherical joint, the step Hessian is the derivative
of the moving step gradient, where each evaluated gradient has its own
tangent basis and output anchor
(:doc:`../../api_reference/integration_conventions`). It is not a
fixed-chart Hessian and not the curvature of a shooting defect. A solver
that needs those terms derives them from the difference Jacobians on that
page.

On a floating base the integrator applies Pinocchio's SE(3) update to the
base pose. With ``output_convention="mujoco"`` the base position takes
MuJoCo's global additive step, the quaternion is reordered and the returned
state is in the MuJoCo frame, all inside the kernel.

The references are ``plant_step``, ``plant_step_gradient``,
``plant_step_hessian`` and the cost and barrier functions of the
``_plant.py`` mixin of RBDReference. The generators are
``grid_codegen/algorithms/_integrator.py``, ``_integrator_gradient.py`` and
``_plant.py``.

The cost menu in ``grid_plant``
-------------------------------

Every cost term is an activation ``a`` applied per entry to a residual ``r``
with Jacobian ``J``: value ``sum_i a(r_i)``, gradient ``J^T a'(r)`` and
Gauss-Newton Hessian ``J^T diag(a''(r)) J``. The activation functions are
``activation_value``, ``activation_slope`` and ``activation_curvature``.

Both triangles of a weighted Jacobian product read operands in the same
order. For finite results, the generated ``quadratic_state_cost_tangent_hessian``
returns bitwise symmetric Gauss–Newton and full Newton matrices.
``ACCUMULATE=true`` adds the same increment to each paired entry, preserving
any difference in the incoming entries subject to rounding. This guarantee
excludes moving-frame derivatives, separate output conversions and projections.

Check ``grid_plant::tangent_state_hessian_symmetry == 1`` in a regenerated
header or ``artifact.meta["model_association"].get("tangent_state_hessian_symmetry") == 1``
on a validated consumer artifact. If the marker is absent, keep any downstream
symmetry check. Installing a newer wheel leaves existing binaries unchanged.

.. list-table:: Activations (``GRID_PLANT_ACTIVATION_*``)
   :header-rows: 1
   :widths: 26 74

   * - Activation
     - Definition
   * - quadratic
     - ``a = 1/2 w r^2``
   * - pseudo-Huber
     - ``a = w (sqrt(r^2 + eps^2) - eps)`` with ``eps > 0``: the weighted
       absolute value as ``eps`` goes to zero, and quadratic for ``|r|``
       small against ``eps``
   * - relaxed log barrier (Grandia et al.)
     - on the feature value ``v`` in ``[lo, hi]``, with ``w`` as ``mu`` and
       ``eps`` as the relaxation ``delta``: the log barrier above ``delta``
       and its quadratic extension below, so an infeasible iterate has a
       finite value and slope
   * - one-sided quadratic barrier
     - ``1/2 w (max(0, lo - v)^2 + max(0, v - hi)^2)``
   * - smooth hinge
     - ``w (sqrt(d^2 + eps^2) - eps)`` on the bound violation
       ``d = max(0, lo - v) + max(0, v - hi)`` with ``eps > 0``. It is zero
       inside the bounds, with curvature ``w eps^2 / s^3`` outside.
   * - ``GRID_PLANT_ACTIVATION_NONE``
     - the term is skipped

An infinite bound contributes nothing. Every activated term takes per-entry
bound buffers, which may be null when the activation is not a barrier.

.. list-table:: Residuals
   :header-rows: 1
   :widths: 34 66

   * - Term
     - Residual
   * - ``state_cost``, ``input_cost``
     - ``x - x_des``, ``u - u_des``
   * - ``linear_feature_cost<T, M, N>``
     - ``A v + b - target`` over the state (``N = NX``) or the input
       (``N = NU``), with a caller matrix
   * - ``frame_position_cost``
     - ``p_f(q) - p_des`` on a baked cost frame
   * - ``frame_orientation_cost``
     - the log-map residual ``log(R_des^T R_f(q))``, with Jacobian
       ``Jr(e)^-1`` times the frame's body-axes angular Jacobian. No Euler
       chart is used. The principal log map has a branch cut at a relative
       rotation of pi.
   * - ``frame_velocity_cost``
     - the twist ``J(q) qd - v_des``, with residual Jacobian
       ``[d(J qd)/dq | J]`` on a fixed base

A cost frame is a named joint or fixed joint baked with
``gen_all_code(cost_frames=[...])`` or ``register_robot(cost_frames=[...])``,
with a fixed joint's offset applied. The end-effector target is always frame
0. ``frame_eval`` is the evaluator behind the three frame terms and takes
caller scratch. ``gravity_torque`` computes ``RNEA(q, 0, 0)`` in caller
scratch, for setting a knot's torque target to the gravity-holding torque.

``tracking_cost_menu<T, MX, MU, CF, CF2>`` composes the frame position,
state, input, the three joint barriers, the linear features, the frame
orientation and twist and a second frame position behind
``cost_menu_params<T>``. Every target, weight, bound and activation
parameter is a runtime buffer that the caller writes per knot. With
quadratic activations on the first three terms and the others off, it equals
``tracking_cost``. The references are ``RBDReference.state_cost``,
``input_cost``, ``linear_feature_cost``, ``frame_position_cost``,
``frame_orientation_cost``, ``frame_velocity_cost`` and ``gravity_torque``.

On a floating base the menu uses the tangent layout. A spherical joint is
refused by name in the header.

* The state term is ``state_cost_tangent`` on the residual
  ``[difference(q_des, q); qd - qd_des]``, with tangent-indexed bounds whose
  six base-pose entries have no bound. With zero base weights under the
  quadratic activation it equals ``quadratic_state_cost_tangent``.
* The input terms, the torque barrier and the linear input feature act on
  the ``NUM_VEL - 6`` actuated inputs.
* The position barrier bounds the joint positions and the velocity barrier
  the tangent velocities. The linear state feature reads ``[q[7:]; qd]``.
* The gradient is ``2 NUM_VEL`` wide and the Hessian ``2 NUM_VEL`` square,
  column-major.
* The frame terms use the tangent layout on both bases.
  ``frame_velocity_cost`` takes its configuration derivative along the
  tangent, with the root entering as six columns.

``GRID_PLANT_MENU_TANGENT``, ``GRID_PLANT_MENU_NU`` and
``GRID_PLANT_MENU_NLX`` state the layout. One ``GRID_PLANT_HAS_*`` constant
per generated piece (``ACTIVATIONS``, ``STATE_COST``, ``STATE_COST_TANGENT``,
``INPUT_COST``, ``LINEAR_FEATURE_COST``, ``FRAME_EVAL``,
``FRAME_POSITION_COST``, ``FRAME_ORIENTATION_COST``, ``FRAME_VELOCITY_COST``,
``COST_MENU``, ``GRAVITY_TORQUE``, ``COST_FRAMES``) lets a consumer assert on
what the header contains.

Dependencies: select ``integrator`` and ``integrator_gradient`` for step
values and gradients, and ``fdsva_so`` for the step Hessian. The plant
generator emits only operations whose dependencies exist. Centre-of-mass
costs require ``com`` and ``ccrba``. CUDA callers of the momentum cost
supply a ``dccrba`` arena sized for the tier and a workspace slot for
spills. After registration, check which operations the handle has
(:doc:`../python/robot_handle`).

Tracking on quaternion models
-----------------------------

The generated ``grid_plant::tracking_cost`` preset takes stored states
``[q, v]`` of width ``nq + nv``. Its state weights and gradient have width
``2*nv``. Its column-major state Hessian is ``2*nv`` square. When the
configuration contains quaternions, pass ``x_des`` immediately after ``u``
to ``tracking_cost_hessian`` and its contact-force overload. The target
determines the orientation residual Jacobian even for Gauss–Newton.

The configuration residual is ``difference(q_des, q)`` with right tangent
perturbations, followed by the ordinary velocity error. Each spherical
joint contributes three residuals. A floating base contributes six. For a
residual with Jacobian :math:`J` and diagonal weights :math:`W`, the preset
adds :math:`J^T W r` to the gradient and :math:`J^T W J` to the Hessian.
This is also the Hessian convention for the end-effector position term.

Position bounds apply to the stored configuration coordinates. The preset
differentiates their log barriers through the same retraction, including the
curvature of the retraction itself. A finite quaternion-component bound
distinguishes the two signs of a quaternion. Leave both sides unbounded for
components where that distinction has no physical meaning.
