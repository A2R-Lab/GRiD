MuJoCo interfaces
=================

GRiD's standard convention is Pinocchio's. The MuJoCo interfaces take and
return the same quantities in MuJoCo's coordinates, so a state copied from
``qpos`` and ``qvel`` needs no conversion in user code. This page states what
changes under the MuJoCo convention and what a world-fixed load means there.
The derivation of every transform is in
``external/RBDReference/equivalents/mujoco_convention.md``.

When comparing with MuJoCo 3.9.0, keep links joined by fixed joints
separate during URDF import. Fusing them can change the placement of
their combined mass and hence the accelerations. Set
``<mujoco><compiler fusestatic="false"/></mujoco>`` under the URDF robot
element or set ``spec.compiler.fusestatic = False`` before compilation.
Compare the same base, joint order and loads in both models. In our
URDF comparisons, GRiD agreed with the unfused model. Fusing changed
some accelerations by up to 48% on g1 and 200% on fr3.

Requesting the convention
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Form
     - Scope
   * - ``handle.mujoco.<method>(...)``
     - One call. The view never changes shared state and is safe across
       threads. Recommended. It does not offer ``generalized_gravity``,
       ``coriolis_matrix``, ``dccrba``, ``cmm_time_variation``, ``osc_inertia``,
       ``f_ext_gradient``, the ``world_wrench_*`` methods, the frame methods,
       the ``_runtime`` end-effector methods or the ``fd`` and ``rnea`` aliases.
       Use the handle directly and check the method's input convention.
   * - ``handle.output_convention = "mujoco"``
     - Every later call on the handle.
   * - ``register_robot(..., output_convention="mujoco")``
     - The same default, set at registration. Here it also turns
       ``use_joint_dynamics`` on by default (see the table below).

.. _how-grid-serves-it-native-kernel-twins:
.. _build-cost-and-opting-out:

On a floating base the convention is served by a MuJoCo twin of each kernel,
with the input conversion and the output transform inside the kernel. The
generator emits the twins for a floating-base robot without mimic joints, skew
joint axes or ball joints. On a floating-base robot built without them, the
methods that need a twin raise an error that names the cause.

The twins roughly double a floating-base build
(:ref:`build-cost-on-large-floating-base-robots`). Build without them with
``enable_mujoco_kernels=False`` or ``grid-generate --no-mujoco-kernels``. A
floating-base build without twins refuses ``output_convention="mujoco"`` at
registration.

A fixed-base robot never gets twins and accepts ``output_convention="mujoco"``,
so generic code can set it for every robot.

A floating-base robot with a ball joint gets no twins, so the setter and
``register_robot(..., output_convention="mujoco")`` raise ``ValueError`` for
it. The convention is still available per call through ``handle.mujoco`` on
the NumPy handle, which composes the result on the host from the standard
kernels:

* ``inverse_dynamics``, ``forward_dynamics`` and ``nonlinear_effects`` run
  with and without a world-fixed load.
* ``inverse_dynamics_gradient`` and ``forward_dynamics_gradient`` run when
  ``f_ext`` is given, and a zero load is accepted. Without ``f_ext`` they
  raise ``NotImplementedError``.
* The ball quaternion is ``wxyz`` there as well.

On the JAX and PyTorch handles a world-fixed load on such a robot raises
``NotImplementedError``. Convert the load with ``xfrc_to_link_wrench`` and
call the standard interface.

What differs under the MuJoCo convention
----------------------------------------

``R`` is the orientation of the floating base and ``G = blockdiag(R, I)``
acts on the six base velocity entries. ``G`` is orthogonal.

.. list-table::
   :header-rows: 1
   :widths: 20 27 33 20

   * - Quantity
     - Standard
     - MuJoCo interfaces
     - Applies to
   * - Quaternion of the free root
     - ``[x, y, z, w]``
     - ``[w, x, y, z]``, on every configuration a method takes and on the
       states ``integrator`` and ``plant_step`` return
     - Floating base
   * - Quaternion of a ball joint
     - ``[x, y, z, w]``
     - ``[w, x, y, z]``, on the same inputs and outputs. The velocity is the
       body-frame angular velocity in both, so no force or derivative changes
     - Fixed and floating base
   * - Velocity of the free root
     - ``[v; omega]``, both in the body frame
     - ``[v; omega]`` with ``v`` in the world frame: ``qvel = G v``
     - Floating base
   * - Generalized forces, mass matrix, derivatives
     - Body-frame base rows and columns
     - Forces transform by ``G``, the mass matrix by ``G M Gᵀ``, and each
       derivative index contracts with the matching factor (table of outputs
       below)
     - Floating base
   * - An omitted acceleration
     - Zero
     - Zero ``qacc``. ``inverse_dynamics(qpos, qvel)`` is MuJoCo's
       ``qfrc_bias``, which ``nonlinear_effects`` also returns
     - Floating base
   * - Position step of the free root
     - The Pinocchio retraction, in the body frame
     - ``pos += dt * qvel[:3]``, an addition in the world frame
     - Floating base, ``integrator`` and ``plant_step``
   * - ``f_ext``
     - One wrench per body, ``[angular; linear]``, in the link frame about
       the link origin, held fixed in the link frame
     - MuJoCo's ``xfrc_applied``: one row per body, ``[force; torque]``, in
       world axes at the body's centre of mass, held fixed in the world.
       ``wrench_convention="grid_link_origin"`` restores the standard meaning
     - Fixed and floating base
   * - Joint damping and friction
     - Applied only with ``use_joint_dynamics=True``
     - Applied by default for a robot registered with
       ``output_convention="mujoco"``. Switching the convention of an existing
       handle does not change how it was built
       (:doc:`runtime_model_parameters`)
     - Fixed and floating base

Every other coordinate is identical in the two conventions: every scalar
joint, and everything on a fixed-base robot without ball joints apart from the
last two rows. The MuJoCo twins normalize the quaternion as the standard
kernels do (:doc:`coordinate_conventions`).

``grid_rbd.conventions`` converts single states between the two layouts
(:doc:`coordinate_conventions`).

Transform of each output
------------------------

On a floating base each output is the standard output transformed as below.
On a fixed base every transform is the identity.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Outputs
     - Transform
   * - ``energy``, the kinetic and potential energy regressors, the centre of
       mass, ``end_effector_pose``, ``osc_inertia``, the centroidal momentum,
       ``frame_velocity``, ``frame_acceleration``, ``fk_batched``
     - Invariant. Only the inputs are converted.
   * - ``generalized_gravity``, ``inverse_dynamics_regressor``,
       ``forward_dynamics_parameter_gradient``
     - Base rows rotated: ``G`` applied to the output rows.
   * - ``inverse_dynamics_wrt_params``, ``forward_dynamics_wrt_params``
     - As ``inverse_dynamics`` at zero ``qacc`` and ``forward_dynamics``. The
       cotangents of ``q``, ``qd`` and ``u`` are in MuJoCo coordinates.
   * - ``tool_fext``, ``contact_fext``
     - ``xfrc_applied`` rows (:ref:`below <mujoco-tool-and-contact-rows>`).
   * - ``nonlinear_effects``
     - ``G`` applied to inverse dynamics at zero MuJoCo acceleration. In
       standard coordinates that acceleration is ``-omega x v`` on the base,
       so this is not the rotated standard bias.
   * - ``crba``, ``minv``, ``coriolis_matrix``
     - ``G M Gᵀ``. For ``coriolis_matrix`` see
       :ref:`below <mujoco-outputs-that-are-not-derivatives>`.
   * - ``frame_jacobian``, ``frame_jacobian_dot``, the centre-of-mass
       Jacobian, ``ccrba``, ``cmm_time_variation``,
       ``end_effector_pose_gradient``
     - Columns reframed: ``J G⁻¹``. For ``frame_jacobian_dot`` and
       ``cmm_time_variation`` this is not the time derivative of the reframed
       matrix (:ref:`below <mujoco-outputs-that-are-not-derivatives>`).
   * - ``dccrba``
     - The velocity column and the tangent direction both contract with
       ``G⁻¹``, plus the derivative of ``G⁻¹`` on the base-rotation directions.
   * - ``frame_velocity_gradient``, ``frame_acceleration_gradient``
     - Columns reframed, plus the terms from holding ``qvel`` and ``qacc``
       fixed: on the base-rotation columns of ``d/dq``, and for the
       acceleration also on the six base columns of ``d/dqd``. ``d/dqdd`` is
       reframed only.
   * - ``inverse_dynamics_gradient``, ``forward_dynamics_gradient``,
       ``idsva_so``, ``fdsva_so``
     - Rows, columns and the couplings between them, including the terms from
       the derivative of ``R``.
   * - ``end_effector_pose_hessian``
     - Both tangent indices contract with ``G⁻¹``, plus the term from the
       derivative of ``G⁻¹``, symmetrized in the two tangent indices.
   * - ``integrator``, ``plant_step`` (Euler and semi-implicit Euler)
     - MuJoCo's step: ``qvel += dt * qacc`` with the MuJoCo acceleration, then
       the world-frame position addition, with the old velocity for Euler and
       the new one for semi-implicit Euler.
   * - ``integrator_gradient``, ``plant_step_gradient``
     - The derivative of that step in MuJoCo tangent coordinates. The two
       methods return the same matrix.
   * - ``plant_step_hessian``
     - The retraction Jacobian combined with the ``fdsva_so`` transform.
   * - ``quadratic_state_cost``
     - The value depends on the convention: supply ``x_des`` and ``Q`` in
       MuJoCo coordinates. The velocity block of the gradient and Hessian is
       reframed by ``G``.
   * - ``ee_pos_cost``, ``com_cost``
     - The value is invariant. The base-translation columns of the gradient
       are rotated by ``R``.
   * - ``momentum_cost``
     - The velocity input is converted. The gradient and Hessian are reframed,
       with the velocity term on the base-rotation entries.
   * - Joint barriers
     - Unchanged on joint coordinates.

The ``omega x v`` coupling, with ``omega`` and ``v`` the body-frame velocity of
the base, enters ``nonlinear_effects`` and the first- and second-order
gradients, including those of the frame velocity and acceleration.
``generalized_gravity`` and ``forward_dynamics_parameter_gradient`` do not have
it, and the three outputs of the next section leave it out.

.. _mujoco-outputs-that-are-not-derivatives:

Three outputs that are not time derivatives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On a floating base ``frame_jacobian_dot``, ``cmm_time_variation`` and
``coriolis_matrix`` follow the table above: the standard matrix is computed and
then transformed by ``G``. ``G`` turns with the base, and its own rate is not
included. The identities of the standard convention therefore need one more
term.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Output
     - In MuJoCo coordinates
   * - ``frame_jacobian_dot``
     - Returns ``J̇ G⁻¹``. The time derivative of the MuJoCo-convention
       ``frame_jacobian`` is ``J̇ G⁻¹ + J d(G⁻¹)/dt``. For the frame
       acceleration call ``frame_acceleration``: ``J qacc + J̇ qvel`` formed
       from the MuJoCo outputs exceeds it by ``J [omega x v; 0]``, with the
       standard ``J``.
   * - ``cmm_time_variation``
     - Returns ``Ȧ G⁻¹``. The time derivative of the MuJoCo-convention matrix
       of ``ccrba`` is ``Ȧ G⁻¹ + A d(G⁻¹)/dt``.
   * - ``coriolis_matrix``
     - Returns ``G C Gᵀ``. ``C qvel`` plus ``generalized_gravity`` is not
       ``nonlinear_effects``: it is larger by ``G M [omega x v; 0]``, with the
       standard ``M``. ``C + Cᵀ`` is not the time derivative of ``crba``.

The terms vanish when the base does not turn. For a time derivative, or for the
identities themselves, use the standard interface. Within the MuJoCo interfaces,
``dccrba`` contracted with ``qvel`` over its last index is the time derivative of
the ``ccrba`` matrix. MuJoCo's ``mj_jacDot`` is the derivative of its Jacobian, so
it differs from ``frame_jacobian_dot`` in the three base-linear columns.

.. _the-parity-contract:

The transforms are defined in
``RBDReference/equivalents/mujoco_convention.py``. They are validated against
MuJoCo itself (``mj_fullM``, ``mj_inverse``, ``mj_forward``, ``mj_jacBody``,
``mj_energy*``, ``mj_step``) to about 1e-15 in double precision, and by finite
differences along the MuJoCo retraction where MuJoCo has no equivalent. The
generated twins are validated against that reference.

.. _world-fixed-loads:

World-fixed loads
-----------------

On the MuJoCo interfaces ``f_ext`` is MuJoCo's ``xfrc_applied`` by default, on
a fixed and on a floating base. The keyword ``wrench_convention`` is on every
method that takes a force, on the NumPy, JAX and PyTorch handles.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - ``wrench_convention``
     - Meaning of ``f_ext``
     - Where
   * - ``"mujoco_world_com"``
     - ``xfrc_applied`` rows, held fixed in the world
     - Default on the MuJoCo interfaces. Refused by the standard interface,
       whose error names the adapter below.
   * - ``"grid_link_origin"``
     - Link-frame wrenches (:doc:`external_forces`)
     - Default everywhere else.

.. warning::

   The two forms are not interchangeable under motion. A world-fixed load
   turns in the link frame as the robot moves, so the integrators convert it
   at every stage and the configuration derivatives carry an extra term. A
   link-frame wrench passed through a MuJoCo interface without
   ``wrench_convention="grid_link_origin"`` runs without an error and returns
   a different answer.

MuJoCo's ``mj_inverse`` includes the applied load in ``qfrc_inverse``.
``inverse_dynamics(..., f_ext=xfrc)`` returns the joint force that acts beside
the load, so the two differ by the load's generalized force.

Rows and points
~~~~~~~~~~~~~~~

Rows are GRiD's bodies in joint order, not MuJoCo body ids.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Method
     - Returns
   * - ``project_body_names()``
     - The link name of each row.
   * - ``xfrc_from_mujoco(mujoco_body_names, xfrc_applied)``
     - A raw ``data.xfrc_applied`` reordered to GRiD's rows by link name,
       ``(NB, 6)``. A nonzero row on a body GRiD does not model raises.
   * - ``xfrc_to_mujoco(mujoco_body_names, xfrc)``
     - The inverse, ``(nbody, 6)``.
   * - ``xfrc_to_link_wrench(q, xfrc, *, point=None)``
     - The link-frame ``f_ext`` equivalent to the rows at ``q``,
       ``(B, NB, 6)``, computed on the GPU.
   * - ``link_wrench_to_xfrc(q, f_ext, *, point=None)``
     - The inverse, ``(B, NB, 6)``.
   * - ``xfrc_points``
     - The baked point of application of each row, ``(NB, 3)`` in the link
       frame.

GRiD merges links joined by fixed joints, so by default a row acts at the
centre of mass of the merged body. That is where MuJoCo applies it on a model
loaded from the same URDF with its default settings. The point is baked at
generation, so a later inertia edit does not move it. A MuJoCo model that
keeps those links separate applies the load elsewhere. For that case every
method that takes a world-fixed load, and both conversions, take ``point=``:
one link-frame point per body, ``(NB, 3)``, or one table per sample,
``(B, NB, 3)``, for example ``model.body_ipos`` of the matching bodies.

What takes a world-fixed load
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The three handles share one contract: the same signatures and the same
results.

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Methods
     - Fixed base
     - Floating base
   * - ``inverse_dynamics``, ``forward_dynamics``, ``aba``,
       ``nonlinear_effects``
     - Yes
     - Yes
   * - ``integrator``, ``plant_step``
     - Every scheme
     - Euler and semi-implicit Euler
   * - ``inverse_dynamics_gradient``, ``forward_dynamics_gradient``,
       ``idsva_so``, ``fdsva_so``
     - Yes
     - Yes
   * - ``integrator_gradient``, ``plant_step_gradient``
     - Every scheme. Multistage step gradients are refused for a robot with a
       spherical joint, with or without a load
     - Euler and semi-implicit Euler
   * - ``plant_step_hessian``
     - Euler and semi-implicit Euler
     - Euler and semi-implicit Euler

Euler and semi-implicit Euler are the two schemes the MuJoCo free-joint step
is defined for, and the two ``plant_step_hessian`` supports without a load.
Every other combination raises ``NotImplementedError`` under
``"mujoco_world_com"`` and names the method. None falls back to the link-frame
meaning. That covers multistage schemes on a floating base and multistage step
Hessians. A link-frame load in MuJoCo coordinates on a floating base is computed
by ``inverse_dynamics``, ``forward_dynamics``, ``aba`` and ``nonlinear_effects``
of the NumPy handle and refused by its other methods and by the JAX and PyTorch
handles.

``point=`` is honoured by every method above. One combination raises: a
multistage ``integrator`` or ``plant_step`` with a point on a robot with a
spherical joint.

Where it runs. The value methods run on the device on JAX and PyTorch and work
under ``jax.jit`` and ``jax.vmap``. On a floating base the JAX and PyTorch
handles need the MuJoCo twins in the build; the NumPy handle does not. The
derivative methods are composed on the host from several kernels by the NumPy
handle. The JAX and PyTorch handles run the same composition on concrete
arrays and return framework arrays; a traced or gradient-carrying call to one
of them raises ``NotImplementedError`` and names the method. On a floating
base the derivatives are composed in standard coordinates and mapped to MuJoCo
coordinates on the host. The build must hold the standard kernels they are
composed from: ``idsva_so``, ``fdsva_so``, ``crba``, ``minv``, the first-order
gradients, ``integrator`` and ``integrator_gradient``.

.. _mujoco-tool-and-contact-rows:

Rows from ``tool_fext`` and ``contact_fext``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Under the MuJoCo convention these two methods take ``qpos`` and return
``xfrc_applied`` rows, the default layout of ``f_ext=``. The build needs
``inverse_dynamics``. Take the rows and the dynamics from the same handle or
view:

.. code-block:: python

   rows = handle.mujoco.tool_fext(qpos, wrench, joint="FR_calf_joint", offset=[0, 0, -0.2])
   tau = handle.mujoco.inverse_dynamics(qpos, qvel, qacc, f_ext=rows)

.. warning::

   ``handle.tool_fext(...)`` on a standard handle reads ``q`` in the standard
   order and returns link-frame wrenches. Do not pass its rows to
   ``handle.mujoco``: nothing can detect the mix, and the torque is wrong.
   Through 0.7.7 both methods returned link-frame wrenches under the MuJoCo
   convention too. Delete the ``wrench_convention="grid_link_origin"`` or the
   ``link_wrench_to_xfrc(...)`` that older code applied to these rows. Code that
   keeps either one applies the wrong load without an error.

The rows belong to the configuration they were computed at. A gradient in ``q``
and a multi-stage integrator hold them fixed: link-frame rows in the link,
``xfrc_applied`` rows in the world. The two conventions therefore agree on
inverse and forward dynamics but not on gradients in ``q``, and neither gradient
contains the change of the rows with ``q``.

Differentiating through a world-fixed load
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``jax.grad``, ``jax.vjp`` and PyTorch ``backward`` through the value methods
return first derivatives with the load held fixed in the world, with respect
to ``q``, ``qd``, ``u`` and the load. The cotangent in ``q`` carries the whole
configuration derivative of the applied force. The limits are these:

* ``nonlinear_effects`` has no backward pass. Differentiating it raises on
  both handles; ``inverse_dynamics(q, qd)`` returns the same bias and is
  differentiable.
* A multistage step is differentiable on scalar joints. On a robot with a
  spherical joint its derivative raises, as the NumPy step gradient does.
* Second derivatives through autodiff are not offered.
* A runtime model edit between the forward and the backward raises, as it
  does without a load (:doc:`runtime_contexts`).

Explicit derivatives in the load:

.. list-table::
   :header-rows: 1
   :widths: 36 22 42

   * - Method
     - Returns
     - Meaning
   * - ``xfrc_gradient(q, *, point=None)``
     - dict of blocks
     - ``dtau_dxfrc``, ``dqdd_dxfrc`` and ``dqdd_dxfrc_dq`` for a world-fixed
       load, on the MuJoCo interfaces. Composed on the host from the dynamics
       kernels at unit loads; on JAX and PyTorch on concrete arrays.
   * - ``world_wrench_jacobian(q, *, point=None)``
     - ``(B, NV, 6*NB)``
     - ``G_w`` with ``tau_ext = G_w xfrc``, the generalized force per unit
       row. ``-G_w`` is ``dtau_dxfrc`` and ``M⁻¹ G_w`` is ``dqdd_dxfrc``.
   * - ``world_wrench_gradient(q, xfrc, *, point=None)``
     - ``(B, NV, NV)``
     - ``C = ∂tau_ext/∂q``. Under a world-fixed load ``∂tau/∂q = ∂ID/∂q - C``
       and ``∂qdd/∂q = -M⁻¹ (∂ID/∂q - C)``, with the unloaded ``∂ID/∂q``.
   * - ``world_wrench_hessian(q, xfrc, *, point=None)``
     - ``(B, NV, NV, NV)``
     - ``H = ∂C/∂q``; entry ``[k, m, l]`` is the derivative of ``C[k, m]``
       along tangent direction ``l``. On a fixed base ``idsva_so`` returns
       the unloaded configuration block minus ``H``, and ``fdsva_so``
       composes its configuration block from it; on a floating base the
       tensors composed this way are then mapped to MuJoCo coordinates. The
       other second-order blocks do not depend on how the force is held. ``H`` is not symmetric in its last
       two indices on a robot with spherical joints or a floating base.

The three ``world_wrench_*`` methods run on the device on the three handles
and return standard coordinates only.

Precision
~~~~~~~~~

The signed receipt runs world-fixed loads in single precision on a fixed arm,
the same arm on a floating base with the MuJoCo twins, and a fixed arm with a
ball joint, on the three handles, with and without ``point=``. Values and
steps are compared with MuJoCo. Derivatives are compared with differences of
MuJoCo taken in double precision and with the reference's analytic results.
Every comparison is held to ``5e-3`` of the scale of the quantity; the
measured errors are below ``2e-4``. The double-precision tests are outside the
receipt.

On a floating base the results under a world-fixed load, and their
single-precision bits, do not depend on where the base is: the
``world_wrench_*`` kernels take moments about the base origin. The receipt
checks this with the base at 3 m, 10 m and 1000 m. A root joined to the world
through prismatic joints has not been measured.
