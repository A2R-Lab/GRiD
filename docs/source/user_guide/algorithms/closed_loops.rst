Closed loops by constraint embedding
====================================

GRiD models a closed kinematic loop by constraint embedding (Jain; Chignoli
and Wensing). The bodies of the loop stay in the spanning tree, the
dependent joint coordinates are explicit functions of the independent ones,
and the tree recursions run on the reduced coordinates. A follower joint
whose coordinate is a function of a leader's is a one-body cluster with the
motion subspace :math:`S(y) = X\,\mathrm{diag}(S_i)\,G(y)`. The URDF mimic
joint is the case of a constant :math:`G`. No multipliers, proximal
iterations or soft equality constraints are used, no constraint force
appears, and the parallel structure of the tree recursions is unchanged.

Only explicit couplings are supported. Planar four-bar closures and loops
without a closed form (the ``<loop>`` element of URDF+, the ``connect`` and
``weld`` equalities of MJCF) are not.

The projection
--------------

With :math:`q = F(y)` the full-tree coordinates of the independent ones,
:math:`G = \partial F / \partial y` and
:math:`\dot q = G \dot y`, :math:`\ddot q = G \ddot y + \dot G \dot y`,
every reduced quantity is the projection of the full tree's:

.. math::

   \tau_y = G^{\top} \tau(F(y), G\dot y, G\ddot y + \dot G \dot y), \qquad
   M_y = G^{\top} M G, \qquad
   c_y = G^{\top}\,\mathrm{rnea}(F(y), G\dot y, \dot G \dot y),

and the derivatives follow by the chain rule, where
:math:`\partial G / \partial y` contains the second derivative of :math:`F`.
The reference implements this projection (``RBDReference/_embedding.py``) on
the full spanning tree that ``URDFParser.parse(..., reduce_couplings=False)``
returns. On a mimic robot it agrees with the reduced recursions to round-off.
The generated kernels are checked against it.

Explicit coupling kinds
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 16 34 50

   * - Kind
     - URDF element
     - Treatment
   * - Linear
     - ``<mimic joint multiplier offset>``
     - A constant multiplier, baked into the generated code. Every algorithm
       supports it.
   * - Polynomial
     - ``<mimic joint="l" polycoef="c0 c1 c2 c3 c4" q0="..."/>`` (the MuJoCo
       joint equality; see :doc:`../../api_reference/urdf`)
     - :math:`q = \sum_i c_i (q_l - q_0)^i` of degree at most four. The
       multiplier :math:`\alpha(q_l) = dq/dq_l` and its derivatives are
       evaluated on the device. The follower accelerates by
       :math:`\alpha' \dot q_l^{\,2}` in addition to
       :math:`\alpha \ddot q_l`, and the gradients contain the
       :math:`\alpha'`, :math:`\alpha''` and
       :math:`(\partial G/\partial q)^{\top} f` terms.

Joint damping and friction on a follower
----------------------------------------

A follower's ``<dynamics damping="b" friction="f"/>`` acts in the
follower's own coordinate, :math:`b \dot q_f + f\,\mathrm{sign}(\dot q_f)`
with :math:`\dot q_f = \alpha \dot q_l`, and projects onto its leader
through :math:`\alpha` like every other follower torque:

.. math::

   \tau_l \mathrel{+}= \alpha^{2} b\,\dot q_l + |\alpha|\, f\,\mathrm{sign}(\dot q_l),

the congruence :math:`G^{\top} B G` of the embedding. The sign of
:math:`\alpha` cancels in the Coulomb term, and the dissipated power
:math:`\dot q_l \tau_l` is non-negative for every ratio. With
``friction_model="tanh"`` the width belongs to the reduced coordinate: the
shape is :math:`\tanh(\dot q_l / w_l)`, scaled by :math:`|\alpha|`.

For a polynomial follower :math:`\alpha(q_l)` is evaluated on the device,
and the gradient of the bias has, on the leader's diagonal of
:math:`\partial \tau / \partial q`, the term
:math:`2 \alpha \alpha' b\,\dot q_l + \mathrm{sign}(\alpha)\,\alpha' f\,s(\dot q_l)`.
The runtime joint-dynamics table (``runtime_joint_dynamics``), which holds a
constant per reduced slot, is refused for a damped polynomial follower.

What a polynomial robot can generate today
------------------------------------------

For a robot with a polynomial follower the generator emits the following.
Every other algorithm is refused by ``gen_all_code`` with a message that
names it, including the pose Hessian, the multi-target kernels, the
regressor gradient, the second-order derivatives and the plant layer.
``register_robot`` therefore needs an explicit ``algorithm_list`` for such a
robot.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Family
     - Operations
   * - Dynamics
     - inverse dynamics, CRBA, :math:`M^{-1}`, forward dynamics, ABA, both
       first-order gradients, generalized gravity, the bias, the energies,
       and the joint damping and friction terms
   * - Kinematics
     - end-effector pose and its gradient, also with runtime targets; the
       frame Jacobian family (:math:`J`, :math:`\dot J`, the task inertia,
       frame velocity and acceleration and their derivatives)
   * - Integration
     - the six integrators with their ``[A | B]`` gradients
   * - Identification
     - the joint-torque regressor, the energy regressors and the
       forward-dynamics parameter gradient
   * - Centroidal
     - the centre of mass, the centroidal momentum matrix, ``dccrba`` and
       ``cmm_time_variation``, which contain the term
       :math:`A_f[:, f]\,\alpha'` of :math:`A_y = A_f G` at the leader's
       cell
   * - Coriolis matrix
     - :math:`C_y = G^{\top} C_f G + G^{\top} M_f \dot G`, so that
       :math:`C_y \dot y + g_y` is the bias and
       :math:`C_y + C_y^{\top} = \dot M_y`
   * - External-force gradients
     - ``f_ext_gradient`` and its configuration derivative, whose reduced
       form :math:`\partial(G^{\top} J_f^{\top})/\partial y` contains the
       follower's Jacobian row times :math:`\alpha'`

Each is checked on the GPU against the projection on a fixed-base and a
floating-base chain
(``test/cuda_equivalents/test_cuda_polynomial_coupling.py``).
