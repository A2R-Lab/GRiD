Algorithms
==========

GRiD implements the core rigid body dynamics algorithms, their analytical
derivatives, and the kinematic, centroidal and trajectory-optimization
operations built on them.

.. toctree::
    :maxdepth: 2

    dynamics
    kinematics
    frame_jacobian
    centroidal_and_bias
    integrators_and_plant
    closed_loops

Algorithm Overview
------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - Operations
   * - :doc:`dynamics`
     - ``inverse_dynamics`` (RNEA), ``aba``, ``crba``, ``minv``, and the
       second-order ``idsva_so`` and ``fdsva_so``
   * - :doc:`kinematics`
     - end-effector pose, its Jacobian and Hessian, batched forward
       kinematics, targets selected at run time
   * - :doc:`frame_jacobian`
     - the geometric Jacobian :math:`J` of any frame in ``LOCAL``, ``WORLD``
       or ``LOCAL_WORLD_ALIGNED``, :math:`\dot J`, frame velocity and
       acceleration, and the operational-space inertia
       :math:`\Lambda = (J M^{-1} J^{\top})^{-1}`
   * - :doc:`centroidal_and_bias`
     - bias and gravity vectors, the Coriolis matrix, centre of mass, the
       centroidal momentum matrix and its derivatives, energies and
       inertial-parameter regressors
   * - :doc:`integrators_and_plant`
     - the discrete step, its gradient and Hessian, and the costs and
       barriers of a trajectory optimizer
   * - :doc:`closed_loops`
     - mimic and polynomial couplings by constraint embedding
