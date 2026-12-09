Bias terms, centroidal quantities and energy
============================================

.. currentmodule:: RBDReference.RBDReference

Overview
--------
These operations are special cases or by-products of the recursive
algorithms. Each has its own generated kernel:

* the bias (nonlinear effects) ``c(q, qd) = C(q, qd)·qd + g(q)`` and the
  generalized gravity ``g(q)``, both evaluated by RNEA with zero
  acceleration (and zero velocity for gravity);
* the Coriolis matrix ``C(q, qd)`` itself, with
  ``C·qd + g = nonlinear_effects``;
* the centroidal quantities: centre of mass and its Jacobian, the
  centroidal momentum matrix ``A(q)`` with the momentum ``h = A·qd``, the
  tensor ``∂A/∂q`` and the time variation ``Ȧ``;
* the energies (kinetic, potential, mechanical) and their
  inertial-parameter regressors, plus the inverse-dynamics regressor
  ``Y(q, qd, qdd)`` with ``tau = Y·π``.

Signature
---------
.. code-block:: python

   c    = h.nonlinear_effects(q, qd)       # (B, NV)
   g    = h.generalized_gravity(q)         # (B, NV)
   C    = h.coriolis_matrix(q, qd)         # (B, NV, NV)
   p, J = h.com(q)                         # (B, 3), (B, 3, NV)
   A, hm = h.ccrba(q, qd)                  # (B, 6, NV), (B, 6)
   dA   = h.dccrba(q)                      # (B, 6, NV, NV)
   Adot = h.cmm_time_variation(q, qd)      # (B, 6, NV)
   E    = h.energy(q, qd)                  # (B, 3): kinetic, potential, mechanical
   yKE  = h.kinetic_energy_regressor(q, qd)    # (B, 10*num_bodies)
   yPE  = h.potential_energy_regressor(q)      # (B, 10*num_bodies)
   Y    = h.inverse_dynamics_regressor(q, qd, qdd)   # (B, NV, 10*num_bodies)

The centroidal quantities follow the Pinocchio convention: ``[linear;
angular]`` at the centre of mass, world aligned. The ten inertial parameters
per body use GRiD's order
``[m, hx, hy, hz, Ixx, Ixy, Ixz, Iyy, Iyz, Izz]``: ``h = m*c`` and the
inertia is about the body-frame origin, not the centre of mass. This differs
from Pinocchio's ``toDynamicParameters`` (which places ``Iyy`` before
``Ixz``); do not multiply a GRiD regressor by an unconverted Pinocchio vector.
See :ref:`constructing-a-regressor-parameter-vector` for a CPU-tested
parameter-vector construction and regressor identity check.

With ``pi`` the stacked parameter vector, the energy regressors satisfy
``KE = y_KE . pi + 0.5 * sum(armature * qd**2)`` and ``PE = y_PE . pi``. Rotor
armature adds the second term of the kinetic energy and no columns to
``y_KE``.

``q`` is ``(B, h.nq)`` and ``qd``, ``qdd`` are ``(B, h.nv)``. ``dccrba`` is
indexed ``dA[b, row, column, tangent_direction]``. Name the operations in
``algorithm_list`` when loading the model
(:doc:`../python/robot_handle`).

Notes
-----

* The bias and gravity kernels reuse the inverse-dynamics recursion with
  the acceleration (and, for gravity, the velocity) held at zero. Their
  timings are not timings of ``inverse_dynamics``.
* ``dccrba`` and ``cmm_time_variation`` run on large floating-base
  humanoids by moving scratch to the global workspace
  (:doc:`resource tiers <../cuda/resource_tier_system>`). Generation and
  launch remain subject to the GPU's resource limits.
* On mimic robots every operation returns reduced coordinates.
* With ``output_convention="mujoco"`` the bias matches MuJoCo's
  ``qfrc_bias``, the Coriolis matrix is the congruence-transformed matrix in
  the MuJoCo frame, the centroidal momentum is unchanged and the columns of
  the centroidal matrix are expressed in the MuJoCo frame. See
  :doc:`../python/mjx_convention`.
* The CUDA host entries have the same names (``grid::nonlinear_effects``,
  ``grid::coriolis_matrix``, ``grid::ccrba`` and so on), each with a
  ``_compute_only`` variant. The references are the ``_energy.py`` and
  ``_centroidal.py`` mixins of RBDReference, each validated against
  Pinocchio.

In the :doc:`release measurements <../../release_measurements>`, the bias and
gravity vectors are where GRiD's advantage over Pinocchio's code-generated
C++ is smallest, because host-device copies are a large share of a cheap
operation. For the centroidal momentum matrix, Pinocchio's standard API is
faster than GRiD's host call on the floating-base robots at every measured
batch size. That timing does not identify the cause.

The header also generates ``inverse_dynamics_regressor_gradient``, the
derivatives of ``Y`` in ``q`` and ``qd``, as a CUDA operation without a Python
method; see the :doc:`support matrix <../../api_reference/cuda_support_status>`.

Related: :ref:`dynamics-inverse-dynamics`, and :doc:`integrators_and_plant`
for the centre-of-mass and momentum costs.
