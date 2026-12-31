Upgrading from 0.7.5 or earlier
===============================

Start with :ref:`upgrading-from-0-7-6`, which applies to every older version.
This page adds the changes of 0.7.6, then those of 0.7.0. Follow the sections
that are newer than the version you have.

.. _migrating-from-0-7-5-to-0-7-6:

From 0.7.5 to 0.7.6
-------------------

If you unpack ``idsva_so`` by position, update that code before running it on
0.7.6. The mixed and velocity–velocity blocks have the same shape and have
swapped positions. Read ``so.d2tau_dvdq`` and ``so.d2tau_dvdv`` by name.
Also check the MuJoCo joint damping and friction default (section 2) and the
tangent-state derivatives of geometric costs (section 4).

On the Python handles and CPU reference, methods whose result depends on
gravity or an external force accept the corresponding keyword arguments
``gravity`` and ``f_ext``. In generated C++ these are explicit arguments.
Section 9 gives their order for direct callers.

1. Second-order results: unpack by field name
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``idsva_so`` and ``fdsva_so`` return their four blocks in one order:
configuration-configuration, velocity-configuration, velocity-velocity, then
the fourth block. In 0.7.5 ``idsva_so`` returned velocity-velocity second and
the mixed block third. All four blocks have the same shape, so code that
unpacks the old order by position keeps running and uses the wrong derivative.

.. code-block:: python

   # 0.7.5: second and third are velocity-velocity and mixed
   d2tau_dq, d2tau_dqd, d2tau_cross, dM_dq = handle.idsva_so(q, qd, qdd)

   # 0.7.6: read the fields
   so = handle.idsva_so(q, qd, qdd)
   so.d2tau_dqdq   # [output, q, q]
   so.d2tau_dvdq   # [output, velocity, q]
   so.d2tau_dvdv   # [output, velocity, velocity]
   so.dM_dq        # [row, column, q]

``fdsva_so`` keeps its order, and its fields are renamed to say what they
hold: ``d2qdd_dqdq``, ``d2qdd_dvdq``, ``d2qdd_dvdv``, ``d2qdd_dudq``. The 0.7.5
names ``d2qdd_dqd`` and ``d2qdd_cross`` held the mixed and the
velocity-velocity block respectively, the reverse of what they suggest, so
check code that read them by name. ``RBDReference.idsva_so`` and ``fdsva_so``
return the same orders.

2. Joint damping and friction under the MuJoCo convention
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. warning::

   A robot registered with ``output_convention="mujoco"`` and no
   ``use_joint_dynamics`` argument is now built with the URDF's joint damping
   and friction. In 0.7.5 it was built without them. Pass
   ``use_joint_dynamics=False`` to keep the old dynamics. These defaults
   also apply when ``get_robot(name, urdf_path=...)`` builds a missing
   registration. A name already in the cache keeps its baked settings.
   Use ``register_robot`` to change them.

On the standard interfaces the default stays off, which matches Pinocchio, so
the same robot gives different accelerations under the two conventions unless
``use_joint_dynamics`` is set explicitly. An explicit value always wins, and
switching the convention of an existing handle does not change how it was
built. With the option on, GRiD and MuJoCo agree while a joint moves and
differ at rest (:doc:`../python/runtime_model_parameters`).

3. Configurations and omitted accelerations under the MuJoCo convention
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Three results change on the MuJoCo interfaces (``handle.mujoco`` or a handle
with ``output_convention="mujoco"``). The standard interface is unchanged.
:doc:`../python/mjx_convention` states the convention in full.

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Result
     - 0.7.5
     - 0.7.6
   * - Quaternion of a ball joint
     - Only the free root was reordered. A fixed-base robot with a ball joint
       took ``xyzw`` through the MuJoCo interfaces, so a configuration copied
       from ``qpos`` ran without an error and described another pose.
     - Read and returned as ``wxyz`` on the three handles, on a fixed and on
       a floating base, for every configuration a method takes and for the
       states ``integrator`` and ``plant_step`` return. Pass ``qpos``
       unchanged. Derivatives are unchanged. A robot without ball joints
       sees no change.
   * - ``inverse_dynamics(qpos, qvel)`` with no acceleration, numpy handle,
       floating base
     - Evaluated at zero acceleration in GRiD's coordinates, which differs
       from MuJoCo's bias by ``omega x v`` in the base-linear rows whenever
       the base both moves and turns. ``inverse_dynamics_gradient`` refused
       an omitted acceleration.
     - Equals ``inverse_dynamics(qpos, qvel, zeros)``, which is MuJoCo's
       ``qfrc_bias`` and what ``nonlinear_effects`` returns.
       ``inverse_dynamics_gradient`` takes the same default. ``idsva_so``,
       ``inverse_dynamics_regressor`` and the jax and torch handles already
       followed this rule.
   * - Last block of ``fdsva_so``, ``d2qdd_dudq``, floating base
     - Returned as ``[output, configuration, force]`` on the three handles
       and in the generated MuJoCo kernel. The values were right and the
       shape is the same, so code that indexed the block as documented read
       the wrong entries.
     - ``[output, force, configuration]`` on every path. Drop any transpose
       added to compensate. A fixed base, the other three blocks,
       ``idsva_so`` and ``plant_step_hessian`` are unchanged.

``grid_rbd.conventions.q_to_mujoco`` and ``q_from_mujoco`` with
``descriptor=handle.model_descriptor`` convert a configuration between the two
layouts.

**Checkout-only · Developer oracle.** The comparison helper
``RBDReference.equivalents.mujoco_convention.second_order_fd_pin_to_mjx``
had the same swap as ``fdsva_so`` and now returns the documented layout.
It lives in the RBDReference source checkout. Applications can use the
conversions above without installing the test helpers.

4. Geometric cost derivatives use the tangent state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On a floating base or with a spherical joint the stored state has ``nq + nv``
entries and its tangent has ``2*nv``. ``ee_pos_cost`` and ``com_cost`` (and
``ee_pos_cost_activated`` on the reference) now return a gradient of width
``2*nv`` and a ``2*nv`` square Hessian, as ``frame_position_cost`` and
``momentum_cost`` already did. In 0.7.5 they returned a gradient padded to
``nq + nv``. Robots with only revolute and prismatic joints on a fixed base see
no change, because there ``nq`` equals ``nv``. The raw-coordinate state cost
and the tangent state cost remain two functions: on a quaternion, the same
orientation with the opposite sign costs 2 in raw coordinates and 0 in the
tangent.

For a generated C++ geometric cost, index the column-major Hessian with
``row + (2 * nv) * column``. Using the old state width as a stride silently
reads different coefficients. On floating go2 the stride is 36, even though
the stored state has 37 entries.

5. External force: one layout, validated
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``f_ext`` is one wrench per body, in that body's link frame about the link
origin, ordered ``[angular; linear]`` and held constant in the link frame. One
evaluation takes shape ``(NB, 6)`` or its flat form ``(6*NB,)``. Batched
handles take ``(B, NB, 6)`` or ``(B, 6*NB)``, and a single unbatched force is
applied to every row. Any other shape raises. In 0.7.5 the reference silently
ignored a force of the wrong shape, including the flat form, so a comparison
that passed it a flat force compared against the unforced answer. The
reference no longer accepts ``f_ext=[]`` or a list with ``None`` entries; pass
``None`` for no force.

.. warning::

   On the MuJoCo interfaces (``handle.mujoco``, or a handle registered with
   ``output_convention="mujoco"``, fixed or floating base) ``f_ext`` now means
   MuJoCo's ``xfrc_applied``: one row per body, ``[force; torque]``, in world
   axes, applied at the body's centre of mass and held constant in the world.
   In 0.7.5 the same argument was read as a link-frame wrench. Code that passed
   a link-frame wrench through a MuJoCo interface runs without an error and
   returns a different answer. To keep the 0.7.5 meaning, pass
   ``wrench_convention="grid_link_origin"``.

The contract for a world-fixed load is on the MuJoCo interfaces page, under
:ref:`world-fixed-loads`: the ``wrench_convention`` keyword, the row order and
the ``xfrc`` conversions, the ``point=`` argument, the methods and schemes that
take the load, its derivatives and the measured precision.

``f_ext`` is now accepted by ``idsva_so``, ``fdsva_so``, ``nonlinear_effects``,
``integrator``, ``integrator_gradient``, ``plant_step``, ``plant_step_gradient``
and ``plant_step_hessian``, and by the parameter gradients. The step Hessian
supports Euler and semi-implicit Euler, as before.

6. Gradients in the acceleration and in a link-frame load are no longer zero
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the JAX and PyTorch handles two inputs of the differentiable methods had no
derivative in 0.7.5: the acceleration of ``inverse_dynamics`` and a link-frame
``f_ext``. ``jax.grad`` returned zeros for them and PyTorch left their
``.grad`` empty, without an error. Both are differentiated now, so a loss that
depends on them gets a different gradient. :doc:`../python/differentiation`
gives the derivatives.

* Code that relied on a zero must stop the gradient itself:
  ``jax.lax.stop_gradient(qdd)`` or ``qdd.detach()``, and the same for the
  load.
* The backward pass in ``qdd`` reads the ``crba`` kernel. A robot registered
  with an ``algorithm_list`` needs ``"crba"`` in it to differentiate in
  ``qdd``; without it the backward pass raises and names the kernel. The value
  and the other gradients do not need it.
* An omitted ``qdd`` is still a constant zero.
* ``integrator`` and ``plant_step`` are differentiated in the load for
  ``euler``, ``semi_implicit_euler`` and ``constant_acceleration``. A
  multistage scheme raises ``NotImplementedError`` when its load cotangent is
  requested.
* Gradients in ``q``, ``qd`` and ``u`` are unchanged.

7. Arguments that were accepted and ignored are gone
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``crba``, ``coriolis_matrix`` and ``kinetic_energy_regressor`` do not depend on
gravity and no longer take it. Remove the argument; the result is unchanged.

8. The CPU reference
~~~~~~~~~~~~~~~~~~~~

* ``RBDReference`` spells the keyword ``gravity``, not ``GRAVITY``, and
  ``gravity`` and ``f_ext`` are keyword-only on every method. A call with
  ``GRAVITY=`` or with gravity in a positional slot raises ``TypeError``.
* ``forward_dynamics``, ``forward_dynamics_gradient``, ``integrator``,
  ``integrator_gradient`` and the ``plant_step`` family now take ``gravity``.
  In 0.7.5 they could not, and ``fdsva_so`` and
  ``forward_dynamics_parameter_gradient`` evaluated part of their result at
  the default gravity whatever the caller passed. Recompute any result from
  those two methods at a non-default gravity.
* ``f_ext_gradient`` returns one more entry, ``dqdd_dfext_dq``, the derivative
  of the forward-dynamics force columns in the configuration.
* The single-pass ``minv_fpass`` and ``minv_bpass`` are no longer public; call
  ``minv``.

9. Rebuild once
~~~~~~~~~~~~~~~

The generated code changed, so each robot recompiles on its first registration
after the upgrade. A consumer who compiles the header into their own kernels
must update direct calls: where a device or host function takes both, the
external force precedes gravity, and the time step follows gravity. A null
force pointer selects unforced dynamics.

.. _migrating-from-0-6-to-0-7:

From 0.6 to 0.7
---------------

Python code that calls ``load_robot`` and the batched handle methods needs only
a rebuild. Code that compiles the generated header into its own kernels should
check every row. Install the new version into a new environment with its own
cache (``cache_dir=`` or ``GRID_RBD_CACHE_DIR``) and keep the old one until your
own regression passes. Do not purge a cache that another process may use.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Changed in 0.7.0
     - What to do
   * - Prepared artifacts
     - An artifact now stores the model descriptor and binds it to the header
       and the binary. ``load_artifact`` refuses one built by 0.6. Rebuild it
       with ``build_artifact``; do not copy a descriptor beside an old binary.
       Pass ``expected_descriptor_id=`` if your application inspected the model
       earlier. The descriptor does not cover inertias
       (:doc:`../../api_reference/model_coordinates`).
   * - Python extensions
     - Pass ``python_extension=True`` to ``build_artifact`` for a pybind11
       module. Without it, a build that exports a ``PyInit_*`` symbol is
       refused. A module built for CPython 3.12 is reused by CPython 3.12 only.
       Load another revision of the same module in a new process.
   * - Lookup and prepared use
     - ``build_artifact`` runs ``nvcc -MM`` over the sources to find changed
       headers, so even a lookup that builds nothing needs the compiler and
       the sources. ``load_artifact`` needs neither. A container without a
       toolchain must use it.
   * - Collision margins
     - The checkers take ``CollisionMargins<T>`` with ``environment_margin`` and
       ``self_margin``. One scalar still compiles and applies to both. For a
       margin against the environment only, use
       ``grid_collision::make_collision_margins<float>(0.02f, std::nullopt, 0.0f)``.
       Negative and non-finite values are rejected (:doc:`../cuda/collisions`).
   * - Dimensions
     - On a floating base or a ball joint ``nq`` exceeds ``nv``. A stored state
       has ``nq + nv`` entries and a tangent state ``2*nv``. Neither count is
       the number of actuators (:doc:`../python/coordinate_conventions`).
   * - Defects and the step Hessian
     - The Jacobians of ``D(a, b)`` are ``-I`` and ``+I`` only for scalar joints.
       With a floating base or a ball joint, a shooting solver must compose the
       step gradient with the difference Jacobians and transport its
       multipliers. ``plant_step_hessian`` differentiates the moving step
       gradient. It is not the curvature of a defect
       (:doc:`../../api_reference/integration_conventions`).
   * - Workspaces in your kernel
     - ``grid_plant`` has checked ``bind`` views for the plant gradient, the plant
       Hessian and the costs. A view checks size and alignment. Your kernel
       must still fit its shared memory (:doc:`../cuda/workspace_composition`).

To check a consumer, load the rebuilt artifacts in a process without a compiler.
``test/python_wrappers/consumer_artifact_migration.py`` in the checkout does this
for a native library and a Python extension.
