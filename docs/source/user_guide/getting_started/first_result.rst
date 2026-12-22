First result
============

Check the installation on CPU
-----------------------------

After :doc:`installation`, run this in Python from any directory. The wheel
includes two robots. This checks the fixed-base go2 model
without compiling CUDA or downloading files.

.. literalinclude:: ../../../../examples/preview_go2.py
   :language: python

Expect ``12 12 52`` for the position width, velocity width and number of
preview spheres. This preview checks geometry only. Both bundled robots have
frames without an ``<inertial>`` element, so every load warns ``Links without
an <inertial> element are treated as massless`` and lists them. For the frames
listed here that is correct. For a moving link of your own robot it is an
error in the URDF.

For both dynamics checks, use an NVIDIA GPU with a compatible CUDA
toolkit, ``nvcc`` on your path and a C++17 host compiler. ``nvcc --version``
and ``nvidia-smi`` must both work in the shell that starts Python;
:doc:`troubleshooting` lists the errors you get otherwise.

A fixed-base arm
----------------

Run :download:`first_result_iiwa14.py <../../../../examples/first_result_iiwa14.py>` with ``python``.

.. literalinclude:: ../../../../examples/first_result_iiwa14.py
   :language: python

The first run generates the CUDA code for the KUKA iiwa14 and compiles it,
which can take several minutes. The build notice names a log file that receives
a line for each part as it finishes. Later runs
reuse the cached build when the inputs match. :doc:`building_and_caching` covers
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

Run :download:`first_result_go2.py <../../../../examples/first_result_go2.py>` for the same check on the Unitree go2 with a free base.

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

   import numpy as np
   import grid_rbd

   robot = grid_rbd.load_robot("path/to/robot.urdf")
   print(robot.joint_names, robot.nq, robot.nv)
   q = np.zeros((4, robot.nq), np.float32)            # a batch of four states
   qd, u = np.zeros((2, 4, robot.nv), np.float32)
   qdd = robot.forward_dynamics(q, qd, u)             # (4, nv)

:py:func:`grid_rbd.load_robot` needs no name and no separate registration
call. The zero configuration above is valid for a fixed base with revolute and
prismatic joints. A floating base or a ball joint needs a unit quaternion in
``q`` (:doc:`../python/coordinate_conventions`). As a first check, compare
``robot.inverse_dynamics(q, qd)`` in a pose where you can compute the holding
torque by hand; :ref:`trace-inverse-dynamics` does this for iiwa14.

GRiD ships thread counts tuned for the robots of its release measurements. For
any other robot the build warns ``no FFI-autotuned thread config`` and uses a
default thread count. The results are the same; :doc:`../performance/tuning`
shows how to choose the count for your robot.

``load_robot`` derives a stable name from the URDF bytes, generates and compiles on
the first call, and reuses a compatible cached build afterwards. Pass
``floating_base=True`` for a free base and ``backend="jax"`` or
``backend="torch"`` for a framework handle; the extras those need are listed
in :doc:`installation`. Any ``register_robot`` keyword passes through.

See :doc:`../python/robot_handle` for the method list or
:doc:`building_and_caching` to preview a build and diagnose a failure.
