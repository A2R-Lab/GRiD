Dynamics
========

.. _dynamics-inverse-dynamics:

inverse_dynamics (RNEA / Recursive Newton-Euler Algorithm)
----------------------------------------------------------

.. currentmodule:: RBDReference.RBDReference

.. _inverse-dynamics-overview:

Overview
~~~~~~~~
``inverse_dynamics`` computes the inverse dynamics of a robot using the
Recursive Newton-Euler Algorithm (RNEA): given joint positions,
velocities, and accelerations, it returns the joint torques required to
produce them. GRiD also exposes the per-pass helpers
(``inverse_dynamics_fpass`` / ``inverse_dynamics_bpass``) for downstream
accelerator pieces that need access to the spatial velocity /
acceleration / force intermediates.

.. _inverse-dynamics-signature:

Signature
~~~~~~~~~
.. code-block:: python

   (c, v, a, f) = rbd.inverse_dynamics(q, qd, qdd=None, gravity=-9.81)

``gravity`` is the signed gravitational acceleration; the default
``-9.81`` is standard downward gravity (matching pinocchio /
RBDReference). If ``qdd`` is omitted, ``inverse_dynamics`` returns the
bias term (Coriolis + gravity) used by the forward dynamics composition
``qdd = Minv·(τ − c)``.

The gradient
^^^^^^^^^^^^
First-order gradients are available as
``rbd.inverse_dynamics_gradient(q, qd, qdd, gravity=-9.81)``, returning
``np.hstack((dc_dq, dc_dqd))``. The second-order tensors are exposed
through :ref:`dynamics-idsva` (``idsva_so_body_frame`` / ``idsva_so_world_frame``
/ the ``idsva_so`` dispatcher).

.. _inverse-dynamics-implementation:

Implementation
~~~~~~~~~~~~~~
The Python reference is ``RBDReference.inverse_dynamics`` in
`RBDReference/RBDReference.py
<https://github.com/A2R-Lab/RBDReference>`__. CUDA codegen lives in
`grid_codegen/algorithms/_inverse_dynamics.py
<https://github.com/A2R-Lab/GRiD/tree/main/grid_codegen>`__.

.. _inverse-dynamics-in-grid:

In GRiD
~~~~~~~
On every handle, ``tau = h.inverse_dynamics(q, qd, qdd)`` takes ``q`` at
``(B, h.nq)`` and ``qd``, ``qdd`` at ``(B, h.nv)``, and returns the torques at
``(B, h.nv)``. Matrix and derivative outputs are ``nv``-wide as well. See
:doc:`../python/input_output_abi` and :doc:`../python/robot_handle`. With ``qdd``
omitted it returns the bias ``c(q, qd) = C(q, qd)·qd + g(q)``, which is also
available as ``h.nonlinear_effects``; ``h.generalized_gravity`` is the
``qd = 0`` special case. Optional per-body external forces (``f_ext``,
``(B, 6*num_bodies)``, body-major, ``[angular; linear]`` in the body frame)
are subtracted from the per-body force, and the signed gravity defaults to
``-9.81``.

Derivatives: ``h.inverse_dynamics_gradient`` returns ``∂τ/∂(q, qd)`` as
``(B, NV, 2*NV)`` in the tangent space, and :ref:`dynamics-idsva` provides the
second-order tensors. Inverse dynamics also anchors the inertial-parameter
regressor ``Y(q, qd, qdd)`` with ``tau = Y·π`` (``h.inverse_dynamics_regressor``)
and a generated CUDA regressor-gradient operation. The latter is not a
method on the NumPy ``RobotHandle``.

The CUDA host entries are ``grid::inverse_dynamics`` and
``inverse_dynamics_compute_only``. RNEA is a short-running operation in the
release collection, so dispatch and transfers can be substantial relative
to compute time. The choice of C++ host call, NumPy, PyTorch or JAX surface
is therefore part of the performance comparison, not only a syntax choice.

.. _inverse-dynamics-see-also:

See Also
~~~~~~~~
* :ref:`dynamics-crba`: composite-rigid-body mass matrix.
* :ref:`dynamics-aba`: recursive forward dynamics counterpart.
* :ref:`dynamics-minv`: direct mass-matrix inverse (the FD composition partner).
* :ref:`dynamics-idsva`: second-order inverse dynamics (IDSVA-SO).

.. _dynamics-aba:

ABA (Articulated Body Algorithm)
--------------------------------

.. currentmodule:: RBDReference.RBDReference

.. _aba-overview:

Overview
~~~~~~~~
The Articulated Body Algorithm (ABA) is Featherstone's recursive
forward-dynamics algorithm: given joint positions, velocities, and
applied torques, compute joint accelerations directly without forming
or inverting the mass matrix.

GRiD also provides a ``forward_dynamics`` variant that composes
:ref:`dynamics-minv` ∘ :ref:`dynamics-inverse-dynamics` (i.e. ``qdd = M⁻¹·(τ − c)``). The two
forward-dynamics paths are independent implementations; the
library exposes both so users can choose by their downstream workload.

.. _aba-signature:

Signature
~~~~~~~~~
.. code-block:: python

   qdd = rbd.aba(q, qd, tau, gravity=-9.81, f_ext=None)

.. _aba-implementation:

Implementation
~~~~~~~~~~~~~~
The Python reference is ``RBDReference.aba`` in
`RBDReference/RBDReference.py
<https://github.com/A2R-Lab/RBDReference>`__. CUDA codegen lives in
`grid_codegen/algorithms/_aba.py
<https://github.com/A2R-Lab/GRiD/tree/main/grid_codegen>`__.

.. _aba-in-grid:

In GRiD
~~~~~~~
On every handle, ``qdd = h.aba(q, qd, u)`` takes ``q`` at ``(B, h.nq)`` and
``qd``, ``u`` at ``(B, h.nv)``, and returns the accelerations at
``(B, h.nv)``, the tangent width. See :doc:`../python/input_output_abi` and
:doc:`../python/robot_handle`.
It takes the same optional
per-body external forces as inverse dynamics (``f_ext``, shape
``(B, 6*num_bodies)``, body-major, ``[angular; linear]`` in each body's local
frame) and the signed gravity (default ``-9.81``). ``h.forward_dynamics`` gives
the same accelerations through the mass-matrix-inverse path,
``qdd = M⁻¹·(u − c)``; the two are independent implementations. The current
release table collects ``forward_dynamics``, not a separate GRiD ``aba`` row.
The forward-dynamics gradient and the
second-order :ref:`dynamics-fdsva-so` are built on the ``forward_dynamics`` path, so a
workload that needs derivatives usually calls that one for the value as
well.

The CUDA host entries are ``grid::aba`` and ``grid::forward_dynamics``, each
with a ``_compute_only`` variant. In fp32 the forward-dynamics family can
amplify rounding on high-velocity states; the release collection retains
eligible cells under the explicit relative-L2 warning gate, not every
entrywise failure (see the
:doc:`release measurements <../../release_measurements>`).

.. _aba-see-also:

See Also
~~~~~~~~
* :ref:`dynamics-inverse-dynamics`: inverse dynamics counterpart (RNEA).
* :ref:`dynamics-minv`: direct mass-matrix inverse (used by the FD variant).
* :ref:`dynamics-crba`: composite-rigid-body mass matrix.

.. _dynamics-crba:

CRBA (Composite Rigid Body Algorithm)
-------------------------------------

.. currentmodule:: RBDReference.RBDReference

.. _crba-overview:

Overview
~~~~~~~~
The Composite Rigid Body Algorithm (CRBA) computes the joint-space
mass matrix :math:`M(q)`. It does so by recursively combining
body inertias along the kinematic tree.

CRBA is one of two GRiD paths for getting mass-matrix information:

* CRBA produces the full :math:`M`, useful when downstream
  algorithms need the dense matrix (for example operational-space inverse
  dynamics, Cholesky-based forward-dynamics solves).
* :ref:`dynamics-minv` produces :math:`M^{-1}`, normally without forming :math:`M`
  first. Mimic and spherical models instead use a dense CRBA-based inverse.
  Forward dynamics can use Minv/RNEA composition or the independent :ref:`dynamics-aba`.

.. _crba-signature:

Signature
~~~~~~~~~
.. code-block:: python

   M = rbd.crba(q)

.. _crba-implementation:

Implementation
~~~~~~~~~~~~~~
The Python reference is ``RBDReference.crba`` in
`RBDReference/RBDReference.py
<https://github.com/A2R-Lab/RBDReference>`__. CUDA codegen lives in
`grid_codegen/algorithms/_crba.py
<https://github.com/A2R-Lab/GRiD/tree/main/grid_codegen>`__.

.. _crba-in-grid:

In GRiD
~~~~~~~
From the Python handles, ``M = h.crba(q)`` returns ``(B, NV, NV)``, the
tangent-space mass matrix in the Pinocchio convention. For a fixed base
with independent scalar joints, ``NV`` equals the joint count. A floating
root contributes six tangent and seven position coordinates; spherical and
mimic joints require the model's coordinate maps rather than joint counts.
Pass ``q`` as ``(B, h.nq)`` and obtain ``NV`` from ``h.num_vel``.
The mass matrix does not depend on gravity, so ``crba`` takes no ``gravity``
argument. With ``output_convention="mujoco"`` the input is
MuJoCo-convention and the matrix comes back in the MuJoCo frame, computed in
the kernel.

The generated CUDA host entry is ``grid::crba`` (host arrays in, host arrays
out, copies included) with a ``crba_compute_only`` variant that runs the kernel
alone on data already resident on the GPU; see
:doc:`../cuda/codegen` for the host-call pattern. The dense matrix is
what operational-space formulations and Cholesky-based solves consume.
Mimic and spherical joints, arbitrary axes and the floating
base are supported; per-robot caveats are listed on the
:doc:`support matrix <../../api_reference/cuda_support_status>`.

.. _crba-see-also:

See Also
~~~~~~~~
* :ref:`dynamics-minv`: direct mass-matrix inverse (``crba`` is not needed when
  only :math:`M^{-1}` is required for forward dynamics).
* :ref:`dynamics-inverse-dynamics`: inverse dynamics (RNEA).
* :ref:`dynamics-aba`: recursive forward dynamics (no explicit mass matrix).

.. _dynamics-minv:

Minv (Direct Mass-Matrix Inverse)
---------------------------------

.. currentmodule:: RBDReference.RBDReference

.. _minv-overview:

Overview
~~~~~~~~
The Direct Inverse of the Mass Matrix from
`Carpentier <https://hal.science/hal-01790934>`__
computes :math:`M(q)^{-1}` directly without first forming :math:`M` on
the scalar-joint non-mimic path. Mimic and spherical models instead form
the reduced :ref:`dynamics-crba` matrix and invert it densely.

GRiD's standard forward-dynamics path composes ``minv`` with
:ref:`dynamics-inverse-dynamics`:

.. math::

   \ddot{q} = M^{-1}(q) \cdot (\tau - c(q, \dot{q}))

The independent ABA path is exposed via :ref:`dynamics-aba`.

.. _minv-signature:

Signature
~~~~~~~~~
.. code-block:: python

   Minv = rbd.minv(q, output_dense=True)

On the direct scalar-joint path, ``output_dense=False`` leaves only the
upper triangle of the inverse populated; it does not return an LTL
factorization. Dense fallback paths can return the full inverse regardless
of this option.

.. _minv-implementation:

Implementation
~~~~~~~~~~~~~~
The Python reference is ``RBDReference.minv`` in
`RBDReference/RBDReference.py
<https://github.com/A2R-Lab/RBDReference>`__. CUDA codegen lives in
`grid_codegen/algorithms/_minv.py
<https://github.com/A2R-Lab/GRiD/tree/main/grid_codegen>`__.

.. _minv-in-grid:

In GRiD
~~~~~~~
``Minv = h.minv(q)`` takes ``q`` of shape ``(B, h.nq)`` and returns
``(B, h.num_vel, h.num_vel)``. On the default Pinocchio-convention path the
kernel writes the upper triangle; the NumPy handle symmetrises it before returning, so the
result matches ``RBDReference.minv(..., output_dense=True)``. It is the
building block of ``h.forward_dynamics`` and of the forward-dynamics
gradients, and it is the operation to compare against libraries that expose
an inverse-inertia product directly (Frax in the release benchmarks). On a
robot with mimic or spherical joints the CUDA path falls back to a dense inverse of
the composite-rigid-body matrix, matching Pinocchio's reduced model.

The CUDA host entries are ``grid::minv`` and ``minv_compute_only``. Because
``minv`` is used in the forward-dynamics derivative composition, its rounding
can contribute to fp32 discrepancies. The release collection retains an
entrywise-failing fp32 forward-dynamics-family cell only if every checked
block satisfies the additional 0.1 % relative-L2 gate. Other failures remain
excluded. The policy does not establish a universal entrywise error bound.

.. _minv-see-also:

See Also
~~~~~~~~
* :ref:`dynamics-crba`: full mass matrix (for callers that need :math:`M`
  itself rather than :math:`M^{-1}`).
* :ref:`dynamics-inverse-dynamics`: inverse dynamics (RNEA); the ``c`` term in
  the FD composition.
* :ref:`dynamics-aba`: recursive forward dynamics (independent of
  :math:`M^{-1}`).

.. _dynamics-idsva:

IDSVA / IDSVA-SO (Inverse Dynamics, Second-Order)
-------------------------------------------------

.. currentmodule:: RBDReference.RBDReference

.. _idsva-overview:

Overview
~~~~~~~~
GRiD implements the second-order inverse dynamics algorithm (IDSVA-SO)
from Singh, Russell, & Wensing (`arXiv:2302.06001
<https://arxiv.org/abs/2302.06001>`_), which produces the rank-3 tensors
:math:`\partial^2 \tau / \partial q^2`, the mixed
:math:`\partial^2 \tau / \partial \dot q \partial q`,
:math:`\partial^2 \tau / \partial \dot q^2`, and the mass-matrix gradient :math:`\partial M / \partial q`.

Two mathematically equivalent variants are implemented; they differ only
in reference frame, and the codegen picks between them per robot
configuration:

* ``idsva_so_body_frame``: body-frame propagation, body-frame inertia,
  body-frame motion subspace. Multi-pass forward/backward sweeps.
* ``idsva_so_world_frame``: world-frame propagation, world-frame motion
  subspace, gravity baked into the main sweep. Single-pass reference
  (closer to the textbook spatial-vector-algebra derivation).

.. _idsva-dispatcher:

Dispatcher
~~~~~~~~~~
Both variants are correct on either base type. The choice is a pure
performance optimization, baked in at codegen time:

* Fixed-base robots dispatch to ``idsva_so_body_frame``.
* Floating-base robots dispatch to ``idsva_so_world_frame``.

In Python, both variants stay publicly callable; the meta dispatcher
``rbd.idsva_so(q, qd, qdd)`` forwards based on ``robot.floating_base``.
The C++ codegen emits both kernels (so the benchmark can compare them)
and a ``grid::idsva_so<T>()`` host wrapper that hard-routes to the
chosen variant.

.. _idsva-implementation:

Implementation
~~~~~~~~~~~~~~
The reference implementations live in
`RBDReference/RBDReference.py
<https://github.com/A2R-Lab/RBDReference>`__ as
``idsva_so_body_frame``, ``idsva_so_world_frame``, and the meta
``idsva_so`` dispatcher. The codegen for the corresponding CUDA kernels
lives in
`grid_codegen/algorithms/_idsva_so.py
<https://github.com/A2R-Lab/GRiD/tree/main/grid_codegen>`__.

.. _idsva-example-usage:

Example Usage
~~~~~~~~~~~~~
.. code-block:: python

   from RBDReference import RBDReference
   rbd = RBDReference(robot)

   # Auto-dispatched (recommended):
   d2tau_dqdq, d2tau_dvdq, d2tau_dvdv, dM_dq = rbd.idsva_so(q, qd, qdd)

   # Or pick a variant explicitly (both are correct on either base):
   out_body  = rbd.idsva_so_body_frame(q, qd, qdd)
   out_world = rbd.idsva_so_world_frame(q, qd, qdd)

.. _idsva-performance-characteristics:

Performance Characteristics
~~~~~~~~~~~~~~~~~~~~~~~~~~~
The :doc:`release measurements <../../release_measurements>` report the
dispatched path on the stated robots, batches and hardware. The dispatcher
does not establish a universal speed ranking between variants.

.. _idsva-see-also:

See Also
~~~~~~~~
* :ref:`dynamics-fdsva-so`: second-order forward dynamics
* :ref:`dynamics-inverse-dynamics`
* :ref:`dynamics-crba`
* :ref:`dynamics-aba`
* :ref:`dynamics-minv`

.. _dynamics-fdsva-so:

FDSVA-SO (Forward Dynamics, Second-Order)
-----------------------------------------

.. currentmodule:: RBDReference.RBDReference

.. _fdsva-so-overview:

Overview
~~~~~~~~
FDSVA-SO computes the second-order partials of forward dynamics
:math:`\partial^2 \ddot q / \partial \cdot \partial \cdot` by combining
IDSVA-SO with first-order forward-dynamics gradients, following Singh,
Russell, & Wensing (`arXiv:2302.06001
<https://arxiv.org/abs/2302.06001>`_).

The inner pass reuses the IDSVA-SO variant selected by the dispatcher
(body-frame inner for fixed-base, world-frame inner for floating-base),
so FDSVA-SO inherits the same per-base-type performance crossover.

.. _fdsva-so-shared-memory-spill-ladder:

Shared-Memory Spill Ladder
~~~~~~~~~~~~~~~~~~~~~~~~~~
On sm_120 (RTX 5090) the per-block dynamic shared-memory cap is roughly
100 KiB. FDSVA-SO is the most shared-memory-intensive algorithm in GRiD, so
its kernel body is emitted from a spill ladder: an ordered list of rungs,
least spill first, each a tuple of flags saying which buffers move from the
shared-memory arena to the global ``d_workspace``
(``_FDSVA_SO_PICK_FLAGS`` in ``grid_codegen/algorithms/_fdsva_so.py``; the
per-rung arena sizes are composed in ``grid_codegen/_constants_arena.py``).
The rungs, in order:

#. ``full``: everything in shared memory.
#. ``global_tensors``: the four rank-3 output tensors live in
   ``d_workspace``.
#. ``idsva_cold``: additionally the embedded world-frame IDSVA-SO inner's
   cold buffers (its ``Xdown`` / ``v`` / ``a`` trio, dead before the hot
   triple walk) go to ``d_workspace`` while its hot pool stays in shared
   memory (a no-op for the body-frame inner).
#. ``workspace_temp``: the inner temp buffer moves to ``d_workspace``.
#. ``workspace_temp_spill``: additionally the first-order
   forward-dynamics-gradient ``da/df`` band spills, using the same
   mechanism the first-order ID gradient uses.
#. ``spill_df_du``: additionally the ``s_df_du`` block.
#. ``spill_Minv``: additionally ``s_Minv``.
#. ``pool_global``: the whole IDSVA-SO scratch pool goes to
   ``d_workspace`` (``SCRATCH_IN_SMEM=false``); ``s_df_du`` and ``s_Minv``
   stay in shared memory.
#. ``pool_global_spill_df_du``: ``pool_global`` plus ``s_df_du`` in
   ``d_workspace``; appended only for robots whose ``pool_global`` arena
   still overflows the target (nv ≈ 80 humanoids), so smaller robots keep a
   byte-identical ladder.

The selection is made at codegen time, per robot and base, for each of the
three :doc:`resource tiers <../cuda/resource_tier_system>`: the performance tier
takes the first rung whose arena fits ``GRID_CUDA_TARGET_SHARED_MEM_BYTES``,
the lite tier the first rung that fits the lite target (never less spill than
the performance pick), and the minimal tier always the last rung. No runtime
selection is involved; every rung computes the same numbers and only relocates
buffers.

.. _fdsva-so-implementation:

Implementation
~~~~~~~~~~~~~~
The reference implementation is ``RBDReference.fdsva_so`` in
`RBDReference/RBDReference.py
<https://github.com/A2R-Lab/RBDReference>`__. The CUDA kernel codegen
lives in
`grid_codegen/algorithms/_fdsva_so.py
<https://github.com/A2R-Lab/GRiD/tree/main/grid_codegen>`__.

.. _fdsva-so-example-usage:

Example Usage
~~~~~~~~~~~~~
.. code-block:: python

   from RBDReference import RBDReference
   rbd = RBDReference(robot)
   out = rbd.fdsva_so(q, qd, u)

.. _fdsva-so-performance-characteristics:

Performance Characteristics
~~~~~~~~~~~~~~~~~~~~~~~~~~~
On sm_120 (RTX 5090) large floating-base humanoids such as ``g1_floating``
need one of the spilling rungs to fit under the 100 KiB per-block cap; arms
and quadrupeds fit lower on the ladder. The generated header's
``FDSVA_SO_*`` constants record the picks for a robot; see the benchmark
report for current per-cell numbers.

.. _fdsva-so-see-also:

See Also
~~~~~~~~
* :ref:`dynamics-idsva`: second-order inverse dynamics (the inner pass)
* :ref:`dynamics-inverse-dynamics`
* :ref:`dynamics-aba`
