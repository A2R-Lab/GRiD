Runtime model parameters
========================

A build can apply joint damping and friction, add rotor armature, and expose
mutable tables that change the model without a recompile.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Build option
     - Enables
   * - ``use_joint_dynamics=True``
     - The URDF's joint damping and friction.
   * - ``runtime_joint_dynamics=True``
     - ``set_joint_dynamics(damping=, friction=, friction_width=)``.
   * - ``runtime_inertia=True``
     - ``set_inertia_params``.
   * - ``runtime_transform=True``
     - ``set_transform_params``.
   * - ``armature=a``
     - Baked rotor armature.
   * - ``runtime_armature=True``
     - ``set_armature(a)``.

Joint damping and friction
--------------------------

.. warning::

   Joint damping and friction are off by default, except for a robot
   registered with ``output_convention="mujoco"``, where the default is on
   because MuJoCo applies both. The same robot therefore gives different
   accelerations under the two conventions unless ``use_joint_dynamics`` is
   set explicitly. An explicit value always wins, and switching the convention
   of an existing handle does not change how it was built.

``register_robot(use_joint_dynamics=True)`` applies the URDF
``<dynamics damping= friction=>`` values as the joint torque
``damping*qd + friction*s(qd)`` in ``inverse_dynamics``, ``forward_dynamics``
and ``aba``, and carries its derivative through the gradients. A mimic
follower's values fold into its leader's slot as ``alpha^2*damping`` and
``|alpha|*friction`` (:doc:`../algorithms/closed_loops`).

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - ``friction_model``
     - ``s(qd)``
     - Derivatives
   * - ``"sign"`` (default)
     - ``sign(qd)``
     - Zero almost everywhere, so a linearization at rest sees no friction
       slope.
   * - ``"tanh"``
     - ``tanh(qd/w)`` with ``w = friction_width`` (0.03 rad/s unless given;
       one scalar or one value per velocity slot)
     - The slope ``(friction/w) sech^2(qd/w)`` enters the velocity diagonal
       of ``inverse_dynamics_gradient`` and, by composition,
       ``forward_dynamics_gradient``. The second derivative
       ``-(2 friction/w^2) tanh(qd/w) sech^2(qd/w)`` enters the
       velocity-velocity diagonal of ``idsva_so`` and ``fdsva_so``.

With the option on, GRiD and MuJoCo agree while a joint is moving and differ at
rest. MuJoCo treats friction loss as a constraint and holds a resting joint
against any torque below the friction level. GRiD applies friction as a
torque, which is zero at rest. MuJoCo also enforces joint limits and contacts,
which GRiD's dynamics do not model.

A ``runtime_joint_dynamics`` build stores the width as the third row of the
mutable table, so ``set_joint_dynamics(friction_width=)`` changes it without a
recompile. The handle reports ``friction_model`` and ``joint_friction_width``.
The reference is ``RBDReference(robot, use_joint_dynamics=True,
friction_model=, friction_width=)``.

Rotor armature
--------------

Pass ``armature=a`` to ``register_robot``, ``load_robot``, ``warm_robot`` or
``build_artifact`` to bake reflected rotor inertia. Armature adds ``diag(a)``
to the mass matrix and ``a*qdd`` to inverse dynamics, and the kinetic energy
includes ``0.5*sum(a*qd**2)``. It is a reduced-coordinate inertia model, not
explicit rotor-body dynamics. The ten-per-body inertial regressor keeps its
columns; rotor terms are separate.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Rule
     - Detail
   * - Shape
     - ``(nv,)`` in reduced velocity order. Omitting it means zero.
   * - Values
     - Finite and nonnegative. Floating-root and spherical slots must be
       zero. A positive value below the smallest normal number of the
       selected precision is rejected, which keeps host readback consistent
       with kernels compiled with flush-to-zero arithmetic.
   * - Slots
     - ``handle.armature_slots`` lists the independent scalar slots in
       compact column order, ``handle.num_armature_params`` is their count,
       and ``handle.armature_units`` gives kg m^2 for angular slots and kg
       for prismatic slots.
   * - Mimic joints
     - A follower owns no column. For a constant-ratio transmission, supply
       the effective reduced inertia on the independent slot. This does not
       apply to a polynomial follower, whose ratio depends on the
       configuration. Follower rotor identification is not supported.
   * - Identity
     - The vector and the runtime flag are part of the build identity.
       Changing the vector may compile another library.

Add ``runtime_armature=True`` only when updates are needed.

* Each new context starts from the vector supplied at build time, including a
  ``context()`` opened from a handle whose values were changed.
* ``set_armature(a)`` changes its context without compiling, and every handle
  on that context sees the change. Invalid input
  changes neither the values nor the model version. A failed device copy does
  not promise rollback.
* ``handle.initial_armature`` returns a copy of the build-time vector and
  ``handle.armature`` a copy of the current values. Runtime readback may
  synchronize and belongs outside the inner loop.
* Registering the same library again does not reset its live table. A prepared
  artifact loaded in a fresh process needs neither the URDF nor ``nvcc`` and
  restores the build-time vector; it does not save live mutations. To deploy
  fitted values, bake them, or save them and call the setter after loading.

For generated C++, pass ``armature=a`` to the generator constructor. Runtime
builds provide ``validate_armature_params``, ``set_armature_params_checked``
and ``get_armature_params_checked`` with a buffer length and a CUDA error
return. The caller owns synchronization around its model.

Armature identification
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Method
     - Returns
   * - ``handle.armature_regressor(qdd)``
     - ``diag(qdd) S``, shape ``(..., nv, num_armature_params)``, where
       column ``c`` of ``S`` selects ``handle.armature_slots[c]``. It depends
       on the acceleration, not on the current armature. JAX and PyTorch can
       differentiate it in the acceleration.
   * - ``handle.forward_dynamics_armature_gradient(q, qd, u, f_ext=...)``
     - ``-Minv[:, armature_slots] * qdd[armature_slots]`` in the same column
       order, with ``qdd`` the forward acceleration at the supplied torque,
       gravity and loads under the installed parameters. Request
       ``"forward_dynamics_armature_gradient"`` in ``algorithm_list``.

Floating-root and spherical coordinates own no columns. The gradient method
uses the standard coordinates and refuses a floating MuJoCo view. It gives
first parameter derivatives only. It runs as one admitted operation, so a
setter cannot change the model between the acceleration and the inverse. Keep
its input buffers unchanged until it returns, and use separate contexts for
concurrent pipelines.

To fit link inertia and armature together, concatenate the two regressors and
subtract known friction and external-load torques from the measured torque.
For batched states in the standard convention:

.. code-block:: python

   # Request "inverse_dynamics_regressor" when registering handle.
   Y_inertia = handle.inverse_dynamics_regressor(q, qd, qdd)
   Y_armature = handle.armature_regressor(qdd)
   Y = np.concatenate((Y_inertia, Y_armature), axis=-1)
   # theta = [ten-per-body inertial parameters in the regressor's order,
   #          armature[handle.armature_slots]], not the full nv-slot table.
   design = Y.reshape(-1, Y.shape[-1])
   target = (measured_torque - known_bias).reshape(-1)
   theta, residuals, rank, singular_values = np.linalg.lstsq(
       design, target, rcond=None)

``known_bias`` holds the independently known friction and external-load
torques with their inverse-dynamics signs, at the same states. Do not subtract
gravity: its contribution is already in ``Y_inertia``. This unconstrained
least-squares fit does not enforce physical inertias or nonnegative armature,
and excitation and parameter dependencies can make the design rank deficient.

``examples/armature_identification.py``, in the source repository and not in
the wheel, keeps link inertias known, reports singular values and held-out
torque error, and rejects an unexcited negative control on synthetic,
noise-free data. Run
``python examples/armature_identification.py /path/to/robot.urdf`` from a
checkout; add ``--floating-base`` for a floating model.

For generated CUDA:

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Function
     - Contract
   * - ``armature_regressor_device(out, qdd)``
     - A collective block-stride write. Keep the output disjoint from the
       acceleration input and synchronize before reading the result.
   * - ``forward_dynamics_armature_gradient_device``
     - A shared-tier collective that returns synchronized output. Reserve
       ``FORWARD_DYNAMICS_ARMATURE_GRADIENT_DEVICE_SHARED_MEM_BYTES<T>()``
       and keep inputs and output disjoint from that arena. The size is
       unspilled even if a kernel tier uses a workspace-backed layout: check
       that it and the caller's static storage fit the device's shared-memory
       limit, and use the kernel entry point when they do not.

Both outputs are row-major, ``nv`` by the compact column count. Native callers
own the model's lifetime and synchronization.

Runtime geometry limits
-----------------------

Runtime tables reach the dynamics, not the baked kinematics. The
``runtime_*`` builds rebuild the dynamics tables from a mutable device table
once per launch, so ``inverse_dynamics``, ``forward_dynamics``, their
gradients and the second-order kernels follow the setters with no recompile.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - After
     - Result
   * - ``set_transform_params``
     - ``end_effector_pose`` and its gradient and Hessian,
       ``frame_jacobian`` and ``fk_batched`` still report the URDF geometry.
       This cannot be worked around from Python.
   * - ``set_inertia_params``
     - Energy, centre of mass, centroidal momentum and their derivatives use
       the live body inertias with the baked joint geometry.
