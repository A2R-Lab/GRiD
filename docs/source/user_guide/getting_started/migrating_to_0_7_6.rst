Migrating from 0.7.5 to 0.7.6
=============================

Version 0.7.6 makes the public interfaces uniform. Every function whose result
depends on gravity or on an external force takes them as the keyword-only
arguments ``gravity`` and ``f_ext``, with the same names, order and defaults on
the generated header, the NumPy, PyTorch and JAX handles and the CPU reference.
A function whose result does not depend on one of them no longer accepts it.
Most code needs no change. The steps below are ordered by how quietly a missed
one fails, most quiet first.

1. Second-order results: unpack by field name
---------------------------------------------

``idsva_so`` and ``fdsva_so`` now return their four blocks in one order,
configuration-configuration, velocity-configuration, velocity-velocity, then the
fourth block. In 0.7.5 ``idsva_so`` returned velocity-velocity second and the
mixed block third. All four blocks have the same shape, so code that unpacks
the old order by position keeps running and uses the wrong derivative.

.. code-block:: python

   # 0.7.5: second and third are velocity-velocity and mixed
   d2tau_dq, d2tau_dqd, d2tau_cross, dM_dq = handle.idsva_so(q, qd, qdd)

   # 0.7.6: read the fields
   so = handle.idsva_so(q, qd, qdd)
   so.d2tau_dqdq   # [output, q, q]
   so.d2tau_dvdq   # [output, velocity, q]
   so.d2tau_dvdv   # [output, velocity, velocity]
   so.dM_dq        # [row, column, q]

``fdsva_so`` keeps its order and its fields are renamed to say what they hold:
``d2qdd_dqdq``, ``d2qdd_dvdq``, ``d2qdd_dvdv``, ``d2qdd_dudq``. The 0.7.5 names
``d2qdd_dqd`` and ``d2qdd_cross`` held the mixed and the velocity-velocity block
respectively, the reverse of what they suggest; code that read them by name
should be checked against the new names. The reference ``RBDReference.idsva_so``
and ``fdsva_so`` return the same orders.

2. Joint damping and friction under the MuJoCo convention
---------------------------------------------------------

.. warning::

   Joint damping and friction are off by default, except on the MuJoCo
   interfaces.

   A URDF can declare ``<dynamics damping="..." friction="..."/>`` on a joint.
   GRiD reads both. On the standard interfaces they are applied only when the
   robot is built with ``use_joint_dynamics=True``; the default is off, which
   matches Pinocchio. With ``output_convention="mujoco"`` the default is on,
   because MuJoCo applies both by default. The same robot therefore gives
   different accelerations under the two conventions unless
   ``use_joint_dynamics`` is set explicitly. An explicit value always wins, and
   switching the convention of an existing handle does not change how it was
   built.

   With the option on, GRiD and MuJoCo agree while a joint is moving. They do
   not agree at rest. MuJoCo treats friction loss as a constraint and holds a
   resting joint against any torque below the friction level. GRiD applies
   friction as a torque, ``friction * sign(qd)`` or its ``tanh`` smoothing,
   which is zero at rest. MuJoCo also enforces joint limits and contacts, which
   GRiD's dynamics do not model.

In 0.7.5 a robot registered with ``output_convention="mujoco"`` and no
``use_joint_dynamics`` argument was built without damping and friction. In
0.7.6 it is built with them. Pass ``use_joint_dynamics=False`` to keep the old
dynamics.

3. Configurations and omitted accelerations under the MuJoCo convention
-----------------------------------------------------------------------

Two results change on the MuJoCo interfaces (``handle.mujoco`` or a handle with
``output_convention="mujoco"``).

The quaternion of a ball joint is read and returned in MuJoCo's order, ``wxyz``,
as the quaternion of the free root already was. This holds on the numpy, jax
and torch handles, on a fixed and on a floating base, for every configuration a method takes and for the states that
``integrator`` and ``plant_step`` return. In 0.7.5 only the free root was
reordered: a fixed-base robot with a ball joint took GRiD's ``xyzw`` through
the MuJoCo interfaces, so a configuration copied from MuJoCo's ``qpos`` ran
without an error and described another pose. Code that passed ``xyzw`` there to
compensate must now pass MuJoCo's ``qpos`` unchanged.
``grid_rbd.conventions.q_to_mujoco`` and ``q_from_mujoco`` with
``descriptor=handle.model_descriptor`` convert between the two layouts.
Derivatives are unchanged: they are taken in tangent coordinates, and the
velocity of a ball joint is the body-frame angular velocity in both libraries.
A robot without ball joints sees no change, and neither does the standard
interface.

An omitted acceleration means zero in the caller's coordinates. On a floating
base under the MuJoCo convention ``inverse_dynamics(qpos, qvel)`` on the numpy
handle now equals ``inverse_dynamics(qpos, qvel, zeros)``, which is MuJoCo's
``qfrc_bias`` and what ``nonlinear_effects`` returns. In 0.7.5 the numpy handle
evaluated the omitted case at a zero acceleration in GRiD's coordinates. The
two differ by the term ``omega x v`` in the base-linear rows whenever the base
both moves and turns, so the 0.7.5 result was not the bias MuJoCo reports. The
numpy ``inverse_dynamics_gradient`` takes the same default; in 0.7.5 it refused
an omitted acceleration there. ``idsva_so``, ``inverse_dynamics_regressor`` and
the jax and torch handles already followed this rule and are unchanged, as is
the standard convention.

4. Geometric cost derivatives use the tangent state
---------------------------------------------------

On a floating base or with a spherical joint the stored state has ``nq + nv``
entries and its tangent has ``2*nv``. ``ee_pos_cost`` and ``com_cost`` (and
``ee_pos_cost_activated`` on the reference) now return a gradient of width ``2*nv`` and a ``2*nv`` square
Hessian, as ``frame_position_cost`` and ``momentum_cost`` already did. In 0.7.5
they returned a gradient padded to ``nq + nv``. Robots with only revolute and
prismatic joints on a fixed base see no change, because there ``nq`` equals
``nv``. The raw-coordinate state cost and the tangent state cost remain two
functions: they measure different things on a quaternion, where the same
orientation with the opposite sign costs 2 in raw coordinates and 0 in the
tangent.

5. External force: one layout, validated
----------------------------------------

``f_ext`` is one wrench per body, in that body's link frame about the link
origin, ordered ``[angular; linear]`` and held constant in the link frame. One
evaluation takes shape ``(NB, 6)`` or its flat form ``(6*NB,)``. Batched
handles take ``(B, NB, 6)`` or ``(B, 6*NB)``, and a single unbatched force is
applied to every row. Any other shape raises. In 0.7.5 the reference silently
ignored a force of the wrong shape, including the flat form; a comparison that
passed a flat force to it compared against the unforced answer. The reference
no longer accepts ``f_ext=[]`` or a list with ``None`` entries; pass ``None``
for no force.

.. warning::

   On the MuJoCo interfaces (``handle.mujoco``, or a handle registered with
   ``output_convention="mujoco"``, fixed or floating base) ``f_ext`` now means
   MuJoCo's ``xfrc_applied``: one row per body, ``[force; torque]``, in world
   axes, applied at the body's centre of mass and held constant in the world.
   In 0.7.5 the same argument was read as a link-frame wrench. Code that passed
   a link-frame wrench through a MuJoCo interface runs without an error and
   returns a different answer. To keep the 0.7.5 meaning, pass
   ``wrench_convention="grid_link_origin"``.

The keyword ``wrench_convention`` is on every force-taking method of the numpy,
jax and torch handles. It defaults to ``"mujoco_world_com"`` on the MuJoCo
interfaces and to ``"grid_link_origin"`` everywhere else; the standard
interface refuses ``"mujoco_world_com"`` and names the adapter instead.
``handle.xfrc_to_link_wrench(q, xfrc)`` converts a MuJoCo load into the project
layout at one configuration. The two forms are not interchangeable under
motion: a world-fixed load turns in the link frame as the robot moves, so the
integrators convert at every stage and the configuration derivatives carry an
extra term.

Rows are GRiD's bodies in joint order. GRiD merges links joined by fixed
joints, so the point of application is the centre of mass of the merged body.
A MuJoCo model that keeps those links separate applies the load at another
point; the reference adapters in ``RBDReference/equivalents/mujoco_wrench.py``
take ``point=`` for that case and map rows from a MuJoCo model by body name
(``xfrc_from_mujoco``). The GPU handles do not yet take a runtime point.

In this release the NumPy handle implements a world-fixed load for:

- ``inverse_dynamics``, ``forward_dynamics``, ``aba``, ``nonlinear_effects``,
  ``inverse_dynamics_gradient``, ``forward_dynamics_gradient``, ``idsva_so``
  and ``fdsva_so`` on both bases;
- ``integrator``, ``plant_step``, ``integrator_gradient`` and
  ``plant_step_gradient`` on a fixed base for every scheme (multistage step
  gradients are refused for a robot with a spherical joint, with or without a
  load), and on a floating base for Euler and semi-implicit Euler, the two
  schemes the MuJoCo free-joint step is defined for;
- ``plant_step_hessian`` on both bases for Euler and semi-implicit Euler, the
  two schemes it supports without a load.

On a floating base the derivatives are composed in the standard coordinates
and mapped to MuJoCo coordinates on the host. They need the standard kernels
they are composed from in the build (``idsva_so``, ``fdsva_so``, ``crba``,
``minv``, the first-order gradients, ``integrator`` and
``integrator_gradient``), not the MuJoCo kernel twins.

Every other combination raises ``NotImplementedError`` under
``"mujoco_world_com"`` and names the method; none falls back to the link-frame
meaning. ``world_wrench_gradient`` and ``world_wrench_hessian`` return their
terms in the standard coordinates only. On jax and torch a world-fixed load is
taken on a fixed base by the value methods, the integrators and the two
first-order gradient methods, through the NumPy handle on concrete arrays; the
other derivative methods, a floating base, and differentiation through a
loaded call raise.

``f_ext`` is now accepted by ``idsva_so``, ``fdsva_so``, ``nonlinear_effects``,
``integrator``, ``integrator_gradient``, ``plant_step``, ``plant_step_gradient``
and ``plant_step_hessian``, and by the parameter gradients. The step Hessian
supports Euler and semi-implicit Euler, as before.

6. Arguments that were accepted and ignored are gone
----------------------------------------------------

``crba``, ``coriolis_matrix`` and ``kinetic_energy_regressor`` do not depend on
gravity and no longer take it. Remove the argument; the result is unchanged.

7. The CPU reference
--------------------

``RBDReference`` spells the keyword ``gravity``, not ``GRAVITY``, and both
``gravity`` and ``f_ext`` are keyword-only on every method. A call with
``GRAVITY=`` or with gravity in a positional slot raises ``TypeError``.
``forward_dynamics``, ``forward_dynamics_gradient``, ``integrator``,
``integrator_gradient`` and the ``plant_step`` family now take ``gravity``; in
0.7.5 they could not, and ``fdsva_so`` and
``forward_dynamics_parameter_gradient`` evaluated part of their result at the
default gravity whatever the caller passed. Any result from those two methods
at a non-default gravity should be recomputed. ``f_ext_gradient`` returns one
more entry, ``dqdd_dfext_dq``, the derivative of the forward-dynamics force
columns in the configuration. The single-pass ``minv_fpass`` and ``minv_bpass``
are no longer public; call ``minv``.

8. Rebuild once
---------------

The generated code changed, so each robot recompiles on its first registration
after the upgrade. A consumer who compiles the header into their own kernels
must update direct calls: where a device or host function takes both, the
external force precedes gravity, and the time step follows gravity. A null
force pointer selects unforced dynamics.
