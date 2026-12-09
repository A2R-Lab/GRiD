Dynamics
========

.. currentmodule:: RBDReference.RBDReference

GRiD generates six core dynamics operations per robot. Each exists as a NumPy
reference in ``RBDReference`` and as a generated CUDA kernel, and the two are
tested for numerical agreement. This page states what each operation computes
and what is specific to it. Argument conventions are on
:doc:`../python/robot_handle` and :doc:`../python/input_output_abi`; supported
robots and joint types are on the
:doc:`support matrix <../../api_reference/cuda_support_status>`.

On every handle ``q`` has shape ``(B, h.nq)`` and ``qd``, ``qdd``, ``u`` have
shape ``(B, h.nv)``. Every output is ``nv``-wide (the tangent space). For a
fixed base with independent scalar joints ``nq == nv``; a floating base has
seven position and six tangent coordinates, so read ``h.nq`` and ``h.nv``
rather than counting joints.

.. list-table:: Core operations on a handle ``h``
   :header-rows: 1
   :widths: 24 34 22 20

   * - Call
     - Computes
     - Inputs
     - Output shape
   * - ``h.inverse_dynamics``
     - Joint torques :math:`\tau` (RNEA); the bias :math:`c(q, \dot q)` when
       ``qdd`` is omitted
     - ``q, qd, qdd=None``
     - ``(B, nv)``
   * - ``h.aba``
     - Joint accelerations :math:`\ddot q`, without forming :math:`M`
     - ``q, qd, u``
     - ``(B, nv)``
   * - ``h.crba``
     - Mass matrix :math:`M(q)`
     - ``q``
     - ``(B, nv, nv)``
   * - ``h.minv``
     - Inverse mass matrix :math:`M^{-1}(q)`
     - ``q``
     - ``(B, nv, nv)``
   * - ``h.idsva_so``
     - Second derivatives of :math:`\tau` and :math:`\partial M / \partial q`
     - ``q, qd, qdd=None``
     - four blocks, each ``(B, nv, nv, nv)``
   * - ``h.fdsva_so``
     - Second derivatives of :math:`\ddot q`
     - ``q, qd, u``
     - four blocks, each ``(B, nv, nv, nv)``

``gravity`` (signed, default ``-9.81``) and ``f_ext`` are keyword-only on every
operation that takes them. ``crba`` and ``minv`` take neither, since the mass
matrix does not depend on gravity. ``f_ext`` has shape ``(B, 6*num_bodies)``,
body-major, ``[angular; linear]`` in each body's local frame; see
:doc:`../python/external_forces`.

Each operation has a CUDA host entry ``grid::<name>`` (host arrays in, host
arrays out, copies included) and a ``<name>_compute_only`` variant that runs
the kernel on data already on the GPU; see :doc:`../cuda/codegen`.

.. list-table:: Reference calls on ``rbd = RBDReference(robot)``
   :header-rows: 1
   :widths: 62 38

   * - Reference call
     - Generator source (``grid_codegen/algorithms/``)
   * - ``(c, v, a, f) = rbd.inverse_dynamics(q, qd, qdd=None, gravity=-9.81)``
     - ``_inverse_dynamics.py``
   * - ``qdd = rbd.aba(q, qd, tau, gravity=-9.81, f_ext=None)``
     - ``_aba.py``
   * - ``M = rbd.crba(q)``
     - ``_crba.py``
   * - ``Minv = rbd.minv(q, output_dense=True)``
     - ``_minv.py``
   * - ``rbd.idsva_so(q, qd, qdd)``
     - ``_idsva_so.py``
   * - ``out = rbd.fdsva_so(q, qd, u)``
     - ``_fdsva_so.py``

.. _dynamics-inverse-dynamics:
.. _inverse-dynamics-overview:
.. _inverse-dynamics-signature:
.. _inverse-dynamics-implementation:
.. _inverse-dynamics-in-grid:
.. _inverse-dynamics-see-also:

Inverse dynamics
----------------

``h.inverse_dynamics(q, qd, qdd)`` returns the torques that produce ``qdd``,
by the Recursive Newton-Euler Algorithm. With ``qdd`` omitted it returns the
bias :math:`c(q, \dot q) = C(q, \dot q)\,\dot q + g(q)`. The same bias is
available as ``h.nonlinear_effects``, and ``h.generalized_gravity`` is its
``qd = 0`` case. External forces are subtracted from the per-body force.

``h.inverse_dynamics_gradient`` returns :math:`\partial\tau/\partial(q, \dot
q)` as ``(B, nv, 2*nv)``, with the ``q`` block first. The reference
``rbd.inverse_dynamics_gradient(q, qd, qdd, gravity=-9.81)`` returns the same
blocks as ``np.hstack((dc_dq, dc_dqd))``. ``h.inverse_dynamics_regressor``
returns the inertial-parameter regressor :math:`Y(q, \dot q, \ddot q)` with
:math:`\tau = Y\pi`. A regressor-gradient kernel is generated for CUDA callers
and is not a method on the NumPy handle. The reference also exposes the two
passes (``inverse_dynamics_fpass``, ``inverse_dynamics_bpass``) for callers
that need the spatial velocity, acceleration and force intermediates.

Inverse dynamics is a short operation, so dispatch and transfers can be a
large share of a call. The choice between the C++ host call and the NumPy,
PyTorch or JAX handle therefore affects the measured time; see the
:doc:`release measurements <../../release_measurements>`.

.. _dynamics-aba:
.. _aba-overview:
.. _aba-signature:
.. _aba-implementation:
.. _aba-in-grid:
.. _aba-see-also:

ABA and forward dynamics
------------------------

``h.aba(q, qd, u)`` is Featherstone's Articulated Body Algorithm. It returns
the accelerations without forming or inverting the mass matrix.
``h.forward_dynamics(q, qd, u)`` returns the same accelerations as
:math:`\ddot q = M^{-1}(u - c)`, composing :ref:`dynamics-minv` with
:ref:`dynamics-inverse-dynamics`. The two are independent implementations with
the same arguments. The forward-dynamics gradient and
:ref:`dynamics-fdsva-so` are built on ``forward_dynamics``, so a workload that
needs derivatives usually calls it for the value as well. The release table
reports ``forward_dynamics`` and has no separate ``aba`` row.

In single precision the forward-dynamics family can amplify rounding on
high-velocity states. The release collection keeps such a cell only under an
explicit relative-L2 warning gate, described under :ref:`dynamics-minv`.

.. _dynamics-crba:
.. _crba-overview:
.. _crba-signature:
.. _crba-implementation:
.. _crba-in-grid:
.. _crba-see-also:

CRBA
----

``h.crba(q)`` is the Composite Rigid Body Algorithm. It returns the dense
tangent-space mass matrix in the Pinocchio convention, which
operational-space formulations and Cholesky-based solves consume. When only
:math:`M^{-1}` is needed, call :ref:`dynamics-minv` instead. With
``output_convention="mujoco"`` the input is MuJoCo-convention and the matrix is
returned in the MuJoCo frame, computed in the kernel. Mimic and spherical
joints, arbitrary axes and the floating base are supported.

.. _dynamics-minv:
.. _minv-overview:
.. _minv-signature:
.. _minv-implementation:
.. _minv-in-grid:
.. _minv-see-also:

Minv
----

``h.minv(q)`` returns :math:`M^{-1}(q)` by the direct algorithm of
`Carpentier <https://hal.science/hal-01790934>`__, without forming :math:`M`.
A robot with mimic or spherical joints instead forms the reduced
:ref:`dynamics-crba` matrix and inverts it densely, matching Pinocchio's
reduced model. ``minv`` is the building block of ``h.forward_dynamics`` and of
the forward-dynamics gradients, and it is the operation to compare against
libraries that expose an inverse-inertia product (Frax in the release
benchmarks).

On the Pinocchio-convention path the kernel writes the upper triangle and the
NumPy handle symmetrises it, so the result matches ``rbd.minv(q,
output_dense=True)``. In the reference, ``output_dense=False`` on the direct
scalar-joint path leaves only the upper triangle populated; it is not an LTL
factorization, and the dense fallback can return the full inverse regardless.

Because ``minv`` enters the forward-dynamics derivative composition, its
rounding contributes to single-precision discrepancies there. The release
collection keeps an entrywise-failing fp32 forward-dynamics-family cell only
if every checked block also satisfies a 0.1 % relative-L2 gate; other
failures are excluded. That policy is not a universal entrywise error bound.

.. _dynamics-idsva:
.. _idsva-overview:
.. _idsva-dispatcher:
.. _idsva-implementation:
.. _idsva-example-usage:
.. _idsva-performance-characteristics:
.. _idsva-see-also:

IDSVA-SO (second-order inverse dynamics)
----------------------------------------

``h.idsva_so`` implements the second-order inverse dynamics algorithm of
Singh, Russell and Wensing (`arXiv:2302.06001
<https://arxiv.org/abs/2302.06001>`_). It returns a named tuple of four
rank-3 blocks in the order ``(d2tau_dqdq, d2tau_dvdq, d2tau_dvdv, dM_dq)``.
Read the blocks by name: positional unpacking in a different order still
returns arrays of the right shape.

Two variants compute the same tensors in different frames.
``idsva_so_body_frame`` propagates in the body frame with several forward and
backward sweeps. ``idsva_so_world_frame`` propagates in the world frame in a
single pass. Both are correct on either base type. The reference dispatcher
``rbd.idsva_so`` selects the body-frame variant for a fixed base and the
world-frame variant for a floating base. The generator makes the same
selection, and also routes a fixed-base robot to the world-frame variant when
it has a ball joint or many degrees of freedom (``NV_FIXED_WORLD_THRESHOLD``
in ``grid_codegen``). The host wrapper ``grid::idsva_so<T>()`` calls the
selected kernel.
The release measurements report the dispatched path only; they do not rank
the two variants in general.

.. code-block:: python

   from RBDReference import RBDReference
   rbd = RBDReference(robot)

   # Auto-dispatched (recommended):
   d2tau_dqdq, d2tau_dvdq, d2tau_dvdv, dM_dq = rbd.idsva_so(q, qd, qdd)

   # Or pick a variant explicitly (both are correct on either base):
   out_body  = rbd.idsva_so_body_frame(q, qd, qdd)
   out_world = rbd.idsva_so_world_frame(q, qd, qdd)

.. _dynamics-fdsva-so:
.. _fdsva-so-overview:
.. _fdsva-so-shared-memory-spill-ladder:
.. _fdsva-so-implementation:
.. _fdsva-so-example-usage:
.. _fdsva-so-performance-characteristics:
.. _fdsva-so-see-also:

FDSVA-SO (second-order forward dynamics)
----------------------------------------

``h.fdsva_so`` returns the second derivatives of forward dynamics, formed from
IDSVA-SO and the first-order forward-dynamics gradient as in the same paper.
The result is a named tuple in the order ``(d2qdd_dqdq, d2qdd_dvdq,
d2qdd_dvdv, d2qdd_dudq)``. The mixed block is indexed [output, velocity,
configuration tangent], and the last block [output, generalized force,
configuration tangent]. The inner pass uses the IDSVA-SO variant the
dispatcher selects for the base type.

FDSVA-SO needs more shared memory than any other GRiD kernel. On sm_120 (RTX
5090) the per-block dynamic shared-memory limit is about 100 KiB, and a large
floating-base humanoid such as ``g1_floating`` does not fit under it. The
generator therefore emits the kernel from a spill ladder: an ordered list of
placements, each of which moves more scratch from shared memory to the global
workspace ``d_workspace``. For each robot and each
:doc:`resource tier <../cuda/resource_tier_system>`, the generator selects
the first placement that fits that tier's shared-memory target. The selection
is fixed at generation time. Every placement computes the same numbers; only
the location of the buffers changes. Arms and quadrupeds fit with little or
no spill. The ``FDSVA_SO_*`` constants in the generated header record the
selection for a robot, and the ladder itself is listed in
:ref:`the design principles <design-fdsva-so-ladder>`.
