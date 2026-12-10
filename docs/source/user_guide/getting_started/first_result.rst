First result
============

This page runs forward dynamics on the GPU for a robot arm and checks the
answer against the equations of motion. It needs an NVIDIA GPU, the CUDA
toolkit with ``nvcc`` on the path, and the base install from
:doc:`installation`. It needs no repository checkout: the model ships inside
the package starting with GRiD 0.7.6.

A fixed-base arm
----------------

Save the following as ``first_result_iiwa14.py`` and run it with ``python``.

.. literalinclude:: ../../../../examples/first_result_iiwa14.py
   :language: python

The first run generates the CUDA code for the KUKA iiwa14 and compiles it,
which takes one to three minutes and prints a notice saying so. Later runs
load the cached build in under a second. :doc:`building_and_caching` covers
where the cache lives and what invalidates it.

The script asks for a batch of accelerations, computes the joint torques that
produce them with inverse dynamics, and passes those torques to forward
dynamics. The printed ``qdd[0]`` matches ``qdd_target[0]`` to float32
precision. The last line is an independent check from two other kernels: the
mass matrix :math:`M(q)` from ``crba`` and the bias forces :math:`c(q, \dot q)`
from ``nonlinear_effects`` satisfy :math:`M \ddot q + c = u`, with a residual
several orders of magnitude below the torques.

Every array has a leading batch dimension. ``robot.nq`` and ``robot.nv`` are
the position and velocity widths; they are equal for this arm.

A floating-base quadruped
-------------------------

The same check on the Unitree go2 with a free base:

.. literalinclude:: ../../../../examples/first_result_go2.py
   :language: python

Two things change. ``floating_base=True`` adds six base degrees of freedom,
and the base orientation is a unit quaternion, so ``robot.nq`` is
``robot.nv + 1``. The layout of ``q`` and ``qd`` is in
:doc:`../python/coordinate_conventions`. The first build is longer than the
arm's, typically several minutes and up to about twelve on four cores,
because a floating-base build also compiles the MuJoCo-convention kernels.

Your own robot
--------------

.. _the-three-line-path:

.. code-block:: python

   import grid_rbd
   robot = grid_rbd.load_robot("path/to/robot.urdf")
   qdd = robot.forward_dynamics(q, qd, u)

:py:func:`grid_rbd.load_robot` needs no name and no separate registration
call. It derives a stable name from the URDF bytes, generates and compiles on
the first call, and reuses a compatible cached build afterwards. Pass
``floating_base=True`` for a free base and ``backend="jax"`` or
``backend="torch"`` for a framework handle; the extras those need are listed
in :doc:`installation`. Any ``register_robot`` keyword passes through.

Next: :doc:`../python/robot_handle` for the full method list, or the
notebooks under ``examples/notebooks`` in the repository.
