.. _first-result:

Quick start
===========

This page goes from an empty machine to a first GPU result, then to your own
robot and a gradient. Follow it from top to bottom. The two compiles take most
of the time: a few minutes each for a robot arm, once per robot.

1. What you need
----------------

Use Linux x86-64 with glibc 2.34 or newer and CPython 3.10–3.13.
The GPU examples were tested on Ubuntu 24.04 with Python 3.12, an RTX 5090,
driver |primary-driver|, CUDA Toolkit 13.2 and g++ 13.3. Step 6 used JAX
0.10.0 with its CUDA 12 plugin. JAX 0.12.1 passed the 0.7.7 installation
check. See :doc:`compatibility` for other configurations.

Steps 2 and 3 need only Python. The GPU steps also need the driver, the
`CUDA Toolkit <https://developer.nvidia.com/cuda-downloads>`_ and a C++
compiler (``sudo apt install g++``). The driver does not include the toolkit.
All three commands must work in the terminal where you run Python:

.. code-block:: shell

   nvidia-smi
   nvcc --version
   g++ --version

If ``nvcc`` is not found after you installed the toolkit, add it to the path:
``export PATH=/usr/local/cuda/bin:$PATH``.

2. Install
----------

.. code-block:: shell

   python3 -m venv .venv
   . .venv/bin/activate
   python -m pip install 'grid-rbd==0.7.7'

If ``python3 -m venv`` fails on Ubuntu, run ``sudo apt install python3-venv``
first. The command above installs the published wheel. To test a development
build, install its wheel file in the fresh environment instead.

For the optional gradient in step 6, run ``python -m pip install "jax[cuda12]"``
before step 4. Its CUDA 12 plugin works beside a CUDA 13 toolkit. Adding JAX
after building a robot requires recompilation to include the JAX interface.
See :doc:`installation` for PyTorch, containers and other setups.

3. Check the install on the CPU
-------------------------------

Save this as ``preview_go2.py`` and run ``python preview_go2.py`` in any
directory. It reads the Unitree go2 model that comes with the package. It needs
no GPU and no compiler, and takes a few seconds.

.. literalinclude:: ../../../../examples/preview_go2.py
   :language: python

It prints:

.. code-block:: text

   12 12 52

These are the widths of the position and velocity vectors and the number of
spheres that cover the robot. A warning about ``Links without an <inertial>
element`` comes first. It is correct for the camera and sensor frames that it
lists here.

4. First GPU result
-------------------

Save this as ``first_result_iiwa14.py``
(:download:`download <../../../../examples/first_result_iiwa14.py>`) and run it.

.. literalinclude:: ../../../../examples/first_result_iiwa14.py
   :language: python

The first run writes CUDA code for the KUKA iiwa14 arm and compiles it. That
takes a few minutes, longer on a machine with few cores. A notice says when the
compile starts and names a log file that you can watch. Then the script prints:

.. code-block:: text

   qdd_target[0] = [-0.09932127  0.59264857 -0.5387156  -0.8959574  -0.19089632 -0.60297394
    -0.8184939 ]
   qdd[0] = [-0.0993201   0.5926477  -0.53871405 -0.8959563  -0.19090043 -0.6029744
    -0.81849104]
   max |M qdd + c - u| = 1.9073486e-06

The script chooses accelerations, computes the joint torques that produce them,
and gives those torques back to forward dynamics. ``qdd`` matches
``qdd_target`` to about five decimal places, as expected from ``float32``. The last
line is a separate check of the equation of motion
:math:`M(q)\,\ddot q + c(q, \dot q) = u`. Your last digits may differ.

Every array has the batch as its first dimension: here four states, computed in
one call.

.. _the-three-line-path:

5. Your own robot
-----------------

First let GRiD read your URDF without compiling. Replace ``robot.urdf`` with
the path of your file.

.. code-block:: python

   import grid_rbd

   model = grid_rbd.describe_model("robot.urdf")
   print("nq, nv =", model["nq"], model["nv"])
   print([joint["name"] for joint in model["joints"]])

Check the joint names, their order and the warning about links without inertia.
A moving link in that list is an error in the URDF. Mesh files are not needed
for dynamics.

Then compile it and compare the result with the CPU reference that comes with
the package:

.. code-block:: python

   import numpy as np

   import grid_rbd
   from RBDReference import RBDReference
   from URDFParser import URDFParser

   robot = grid_rbd.load_robot("robot.urdf")
   rng = np.random.default_rng(0)
   q, qd, u = rng.uniform(-0.5, 0.5, (3, 4, robot.nv)).astype(np.float32)  # four states
   qdd = robot.forward_dynamics(q, qd, u)

   reference = RBDReference(URDFParser().parse("robot.urdf"))              # NumPy, float64, CPU
   expected = np.array([reference.forward_dynamics(*state) for state in zip(q, qd, u)])
   print(qdd.shape, "relative difference", np.abs(qdd - expected).max() / np.abs(expected).max())

It lists the joints and then prints the shape and the difference. For the Franka
FR3 arm the last line is:

.. code-block:: text

   (4, 8) relative difference 1.5061350526226515e-07

Expect a small number like this one. If yours is above ``1e-3``, please open an
`issue <https://github.com/A2R-Lab/GRiD/issues>`_. The comparison cannot find an
error in the URDF, because both sides read the same file.

This compiles your robot, so expect the same wait as in step 4. The warning
``no FFI-autotuned thread config`` only means that GRiD has no tuned thread
count for your robot. The results are the same (:doc:`../performance/tuning`).

This script is for a robot with a fixed base and hinge or sliding joints. For a
robot that moves freely, such as a quadruped, pass ``floating_base=True`` to
``load_robot``. The position then contains a unit quaternion and ``robot.nq``
is ``robot.nv + 1``. Run
:download:`first_result_go2.py <../../../../examples/first_result_go2.py>` for a
complete example, and see :doc:`../python/coordinate_conventions` for the layout.
Its compile takes several times as long as the arm's.

6. One gradient, with JAX
-------------------------

``backend="jax"`` returns a handle whose methods work under ``jax.jit`` and
``jax.grad``. This script differentiates a loss through forward dynamics and
checks the result against a finite difference.

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import numpy as np

   import grid_rbd

   robot = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"), backend="jax")
   rng = np.random.default_rng(0)
   q, qd, u = jnp.asarray(rng.uniform(-1.0, 1.0, (3, 4, robot.nv)), jnp.float32)  # four states


   @jax.jit
   def loss(q):
       return (robot.forward_dynamics(q, qd, u) ** 2).mean()


   gradient = jax.grad(loss)(q)
   length = jnp.linalg.norm(gradient)

   step = 1e-2 * gradient / length  # a small step along the gradient: the slope there is its length
   print("gradient        ", gradient.shape, float(length))
   print("finite difference", float((loss(q + step) - loss(q - step)) / 2e-2))

.. code-block:: text

   gradient         (4, 7) 10512.6708984375
   finite difference 10512.5

The numbers can differ because the finite difference subtracts two
nearly equal ``float32`` numbers.

If JAX was installed before step 4, this uses the library compiled there and
starts in seconds. :doc:`../python/jax_and_pytorch` has the PyTorch version, and
:doc:`../python/differentiation` lists the methods that have a gradient.

7. Where the compiled robots are
--------------------------------

.. code-block:: shell

   python -c "import grid_rbd; print(grid_rbd.default_cache_dir())"

The default is ``~/.cache/grid-rbd``. Set ``GRID_RBD_CACHE_DIR`` to change
it. Rerun step 4 to see the library load without compiling. Keep ``nvcc``
on the path for ``load_robot`` to check the compiler. Without a compiler,
use ``grid_rbd.list_registered()`` and ``grid_rbd.get_robot(name)`` to
open an existing compatible build. See :doc:`building_and_caching`.

If the first build fails, check the three commands in step 1 and read
the first compiler error. If the compiler was killed due to memory
pressure, retry with ``export GRID_RBD_BUILD_JOBS=1``.
See :doc:`troubleshooting` for driver and compiler errors.

Where to go next
----------------

* :doc:`../python/robot_handle`: every method of the handle.
* :doc:`../cuda/codegen`: a ``grid.cuh`` header for your own CUDA kernels.
* :doc:`compatibility`: what was tested, and the known limits.
