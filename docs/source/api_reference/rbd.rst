RBDReference
============

RBDReference is the CPU reference implementation of the dynamics,
kinematics, derivative and integration algorithms. It takes the same parsed
model as the code generator, works on one state at a time, and is the oracle
the generated CUDA is tested against. It lives in ``external/RBDReference``.
It is not the batched GPU handle.

.. _run-a-reference-calculation:

Quick start
-----------

**Wheel-only · CPU.** The base package includes the reference and the
iiwa14 model. Run this calculation from any directory.

.. code-block:: python

   import numpy as np
   from grid_rbd import example_urdf
   from URDFParser import URDFParser
   from RBDReference import RBDReference

   robot = URDFParser().parse(example_urdf("iiwa14"))
   rbd = RBDReference(robot)
   q = np.zeros(robot.get_num_pos())  # this example is fixed-base
   qd = np.zeros(robot.get_num_vel())
   tau, v, a, f = rbd.inverse_dynamics(q, qd)
   M = rbd.crba(q)
   qdd = rbd.forward_dynamics(q, qd, tau)

A configuration has width ``NQ``. Velocities, forces and tangent
perturbations have width ``NV``. Floating and spherical joints use
quaternions, so an all-zero configuration is not valid for those models. Use
``integrate`` and ``difference`` for configuration perturbations and errors.

Dynamics and derivatives
------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Operation
     - Call / result
   * - Inverse dynamics (RNEA)
     - ``tau, v, a, f = rbd.inverse_dynamics(q, qd, qdd=None)``
   * - Forward dynamics
     - ``rbd.forward_dynamics(q, qd, u)`` or ``rbd.aba(q, qd, u)``
   * - Mass matrix and inverse
     - ``rbd.crba(q)``, ``rbd.minv(q, output_dense=True)``
   * - Inverse-dynamics gradient
     - ``rbd.inverse_dynamics_gradient(q, qd, qdd=None)``; concatenated configuration-tangent and velocity blocks
   * - Forward-dynamics gradient
     - ``dqdd_dq, dqdd_dqd = rbd.forward_dynamics_gradient(q, qd, u)``
   * - Second-order inverse dynamics
     - ``rbd.idsva_so(q, qd, qdd)``; returns four tensors, including ``dM_dq``
   * - Second-order forward dynamics
     - ``rbd.fdsva_so(q, qd, u)``

``gravity`` and ``f_ext`` are keyword-only where a method takes them.
``idsva_so`` calls the body-frame implementation for a fixed base and the
world-frame implementation for a floating base. The generated code also uses
the world-frame kernel for any robot with a spherical joint and for a fixed
base with 20 or more degrees of freedom; see :ref:`dynamics-idsva`.

Kinematics, centroidal quantities and energy
------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Call
     - Result
   * - ``rbd.end_effector_pose(q)``
     - end-effector poses
   * - ``rbd.end_effector_pose_gradient(q)``
     - geometric Jacobians with tangent columns
   * - ``rbd.end_effector_pose_hessian(q)``
     - finite-difference reference, ``(6, NV, NV)`` per end effector
   * - ``rbd.end_effector_pose_hessian_analytic(q)``
     - the analytical Hessian
   * - ``rbd.frame_jacobian(q, frame_name, reference_frame)``,
       ``rbd.frame_jacobian_dot(q, qd, ...)``
     - Jacobian of a general frame and its time derivative
   * - ``rbd.com(q)``, ``rbd.jacobian_com(q)``
     - centre of mass ``(3,)`` and its Jacobian ``(3, NV)``
   * - ``A, h = rbd.ccrba(q, qd)``
     - centroidal momentum matrix and momentum
   * - ``rbd.dccrba(q)``, ``rbd.cmm_time_variation(q, qd)``
     - derivative of the matrix with respect to ``q``, and its time
       derivative

Gravity, nonlinear effects, the Coriolis matrix, energy and the
inertial-parameter regressors are on
:doc:`../user_guide/algorithms/centroidal_and_bias`.

State operations and plant
--------------------------

``integrate(q, delta)`` retracts a tangent perturbation, and
``difference(q_from, q_to)`` returns a tangent error. ``integrator(q, qd, u,
dt, integrator_type=...)`` supports Euler, semi-implicit Euler, constant
acceleration, midpoint, Heun (``trapezoidal``) and RK4. Orders, supported
derivatives and plant costs are on
:doc:`../user_guide/algorithms/integrators_and_plant`.

.. _methods-and-validation:
.. _rbdreference-dependencies:

Source and validation
---------------------

The `RBDReference README <https://github.com/A2R-Lab/RBDReference#readme>`_
lists every method family and the standalone installation. Signatures and
the per-pass helpers are in ``RBDReference.py`` and its topic mixins. A
method in the reference is not necessarily available on a GPU handle; check
:ref:`python-backend-interfaces`.

The reference needs NumPy, SymPy and URDFParser. The Pinocchio-backed
validation and the second-order extensions need more; follow the repository
installation rather than assuming NumPy alone is a complete oracle
environment. The tests are described on
:doc:`../contributing/cuda_validation` and in
``external/RBDReference/tests/README.md``.
