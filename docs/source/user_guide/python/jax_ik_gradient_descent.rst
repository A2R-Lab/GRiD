Gradient descent through GRiD with plain JAX
============================================

This page solves inverse kinematics for the iiwa14 by gradient descent on the
end-effector position error, with ``jax.grad`` running through GRiD's
end-effector kinematics.

**Wheel-only · GPU.** Download
:download:`ik_gradient_descent.py <../../../../examples/python/ik_gradient_descent.py>`
and run it from any directory. The wheel includes the iiwa14 model. You need
``grid-rbd[jax]``, a CUDA build of JAX, an NVIDIA GPU and the
:doc:`CUDA build tools <../getting_started/installation>`. For the tested
JAX configuration, install both extras together::

   python -m pip install "grid-rbd[jax]" "jax[cuda12]"

What GRiD provides and what JAX provides
-----------------------------------------

GRiD provides the differentiable primitive. On the JAX handle,
``robot.end_effector_pose(q)`` is a batched FFI call into the compiled
per-robot kernels, wrapped in ``jax.custom_vjp`` so that its backward is
GRiD's analytic end-effector Jacobian, another FFI call. Nothing is traced
through the dynamics and nothing is finite-differenced. The forward and the
backward run on the device and return device arrays.

JAX provides the rest. ``jax.grad`` turns a scalar loss on that primitive into
a gradient, ``jax.jit`` with ``jax.lax.fori_loop`` compiles the whole descent
into one GPU program, and the leading batch axis solves several targets in one
call. The update rule is written out by hand.

Load the robot
--------------

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import grid_rbd

   robot = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"), backend="jax")
   nq = robot.nq

The first call generates and compiles the robot once; later calls load the
cached ``.so`` in seconds (:doc:`../getting_started/building_and_caching`).

Targets
-------

The targets are end-effector positions of known joint configurations, so each
one is reachable and the final error measures convergence alone. The start
and goal configurations are offsets from a bent-elbow posture. The iiwa14
zero configuration is fully stretched, where the position Jacobian is
singular and gradient descent stalls, so the example stays away from it.

.. literalinclude:: ../../../../examples/python/ik_gradient_descent.py
   :language: python
   :start-at: q_nom =
   :end-at: p_goal = robot.end_effector_pose
   :dedent: 4
   :prepend: B = 8

``end_effector_pose`` returns ``[xyz, rpy]`` per end effector, so ``[:, :3]``
keeps the position.

Loss and gradient
-----------------

.. literalinclude:: ../../../../examples/python/ik_gradient_descent.py
   :language: python
   :start-at: def loss(q):
   :end-at: grad = jax.grad(loss)
   :dedent: 4

The loss sums over the batch. Each target's error depends only on its own
row of ``q``, so the gradient of the sum is the per-target gradient
:math:`J_k^\top (p_k - p^*_k)`, with :math:`J_k` the position Jacobian GRiD
supplies in the backward pass. One ``grad`` call differentiates all ``B``
problems.

The descent as one GPU program
------------------------------

.. literalinclude:: ../../../../examples/python/ik_gradient_descent.py
   :language: python
   :start-at: @jax.jit
   :end-at: return jax.lax.fori_loop
   :dedent: 4
   :prepend: lr = 1.5

.. code-block:: python

   q = descend(q0, 300)
   err = jnp.linalg.norm(robot.end_effector_pose(q)[:, :3] - p_goal, axis=1)

Each iteration is one forward and one backward FFI call. Under ``jit`` and
``fori_loop`` the 300 iterations are a single XLA program and ``q`` never
leaves the device. The script runs the loop in chunks to print the error as
it falls, and asserts that the final error is below 1 mm for every target.

Run it
------

.. code-block:: shell

   python ik_gradient_descent.py --steps 300 --batch 8

For a custom URDF, use ``python ik_gradient_descent.py --urdf /path/to/arm.urdf``.
The example assumes a fixed-base arm with seven scalar joints and tracks
the first end effector. The initial posture, step size and 1 mm convergence
check are tuned for the iiwa14.

The inputs are fixed, so repeated runs agree to rounding. A JAX backward pass
carries no byte-level guarantee (:ref:`repeatability`). If the error grows,
try a smaller step size with ``--lr``. Momentum, a line search or a
Gauss-Newton step with ``robot.end_effector_pose_gradient`` all fit the same
pattern; the handle supplies the Jacobian either way.

The same structure extends to dynamics. ``robot.forward_dynamics`` and
``robot.inverse_dynamics`` carry analytic backward passes as well
(:doc:`differentiation`), so a short trajectory-optimisation loop replaces
``end_effector_pose`` with a rollout and the position error with a running
cost. ``examples/notebooks/04_jax_backend.ipynb`` shows a rollout under
``jax.lax.scan``.
