grid_rbd (Python bindings)
==========================

New to GRiD? Run :doc:`../user_guide/getting_started/first_result` with the
packaged models. If you already have a robot, jump to the operation you need.

.. _python-task-index:

Find a Python operation
-----------------------

.. list-table::
   :widths: 30 70

   * - Build or reuse a robot
     - :py:func:`~grid_rbd.load_robot` from a URDF,
       :py:func:`~grid_rbd.register_robot` under a name, or
       :py:func:`~grid_rbd.get_robot` by name.
       :py:func:`~grid_rbd.build_plan` explains cache misses.
   * - Pack a batch
     - :py:attr:`~grid_rbd.RobotHandle.nq` for configurations,
       :py:attr:`~grid_rbd.RobotHandle.nv` for velocities and
       :py:attr:`~grid_rbd.RobotHandle.nb` for body loads.
       See :ref:`fixed-and-floating-input-packing`.
   * - Compute dynamics
     - :py:meth:`~grid_rbd.RobotHandle.inverse_dynamics` for torques,
       :py:meth:`~grid_rbd.RobotHandle.forward_dynamics` for accelerations,
       :py:meth:`~grid_rbd.RobotHandle.crba` for the mass matrix.
   * - Apply a force
     - Choose :ref:`world-fixed-loads` or a link-frame wrench.
       See :py:meth:`~grid_rbd.RobotHandle.xfrc_to_link_wrench` and
       :py:meth:`~grid_rbd.RobotHandle.xfrc_gradient`.
   * - Differentiate dynamics
     - :py:meth:`~grid_rbd.RobotHandle.inverse_dynamics_gradient`,
       :py:meth:`~grid_rbd.RobotHandle.forward_dynamics_gradient`,
       :py:meth:`~grid_rbd.RobotHandle.idsva_so` and
       :py:meth:`~grid_rbd.RobotHandle.fdsva_so`.
   * - Step and optimize
     - :py:meth:`~grid_rbd.RobotHandle.integrator`,
       :py:meth:`~grid_rbd.RobotHandle.plant_step_gradient`,
       :py:meth:`~grid_rbd.RobotHandle.plant_step_hessian` and
       :py:meth:`~grid_rbd.RobotHandle.ee_pos_cost`.
   * - Choose a backend
     - :ref:`python-backend-interfaces` lists methods by backend.
       :doc:`../user_guide/python/differentiation` lists differentiable inputs.

Model inspection
----------------

See :doc:`model_coordinates` for coordinate ownership, frame conventions and
prepared-artifact identity.

.. autofunction:: grid_rbd.describe_model

Coordinate conventions
----------------------

See :doc:`../user_guide/python/coordinate_conventions` for the conventions
of GRiD, Pinocchio and MuJoCo and the maps between them.

.. autoclass:: grid_rbd.conventions.PinocchioMap
   :members:

.. autofunction:: grid_rbd.conventions.sphere_overlap_report

.. autofunction:: grid_rbd.conventions.q_to_mujoco

.. autofunction:: grid_rbd.conventions.q_from_mujoco

.. autofunction:: grid_rbd.conventions.v_to_mujoco

.. autofunction:: grid_rbd.conventions.v_from_mujoco

.. autofunction:: grid_rbd.conventions.a_to_mujoco

.. autofunction:: grid_rbd.conventions.a_from_mujoco

Registration
------------

.. autofunction:: grid_rbd.register_robot

.. autofunction:: grid_rbd.load_robot

.. autofunction:: grid_rbd.example_urdf

.. autofunction:: grid_rbd.get_robot

Cache tools
-----------

.. autofunction:: grid_rbd.precompile

.. autofunction:: grid_rbd.build_plan

.. autofunction:: grid_rbd.gc_cache

Consumer artifacts
------------------

A consumer's own CUDA sources compiled against the header GRiD generates for a
robot, under the store's rules, in a namespace of the cache directory that
belongs to the consumer (``<cache_dir>/consumers/<consumer>/``). GRiD never
binds the consumer's symbols; the caller loads the artifact itself.

.. autofunction:: grid_rbd.build_artifact

.. autofunction:: grid_rbd.load_artifact

.. autofunction:: grid_rbd.list_artifacts

.. autoclass:: grid_rbd.ConsumerArtifact
   :members:

.. autoexception:: grid_rbd.ConsumerArtifactError

.. autoexception:: grid_rbd.ArtifactNotFoundError

.. autoexception:: grid_rbd.ArtifactIncompatibleError

The numpy handle
----------------

.. autoclass:: grid_rbd.RobotHandle
   :members:
   :undoc-members:
   :exclude-members: __init__, plant_step_hessian

Step Hessian
~~~~~~~~~~~~

.. automethod:: grid_rbd.RobotHandle.plant_step_hessian

See :doc:`integration_conventions` for the tangent bases and
:doc:`../user_guide/algorithms/integrators_and_plant` for input layouts.

JAX and torch handles
---------------------

``JaxRobotHandle`` (``grid_rbd.jax``) and ``TorchRobotHandle``
(``grid_rbd.torch``) expose framework-native value, explicit derivative,
integrator and selected plant methods. They are not exact mirrors:
``fk_batched`` is NumPy-only; ``capture`` is
PyTorch-only. ``plant_step_hessian`` and the other derivative methods that
the NumPy handle composes on the host run through that handle on concrete
arrays. Supported differentiable operations use ``custom_vjp`` /
``autograd.Function``; explicit Hessian outputs do not imply support for
nested higher-order autodiff. Their modules import ``jax`` / ``torch`` at load time, so they are
documented in the guided tour (:doc:`../user_guide/python/robot_handle`)
rather than autodoc'd here; the docstrings in
``bindings/grid_rbd/jax/__init__.py`` and ``bindings/grid_rbd/torch/__init__.py``
are the authoritative per-method reference.
