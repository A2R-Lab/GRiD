GRiD documentation
==================

GRiD generates CUDA from a robot description (URDF). Use it to compute
dynamics, kinematics, collisions and analytical derivatives in batches.

* :doc:`Install GRiD <user_guide/getting_started/installation>` and
  :doc:`try a bundled robot <user_guide/getting_started/first_result>`.
  Inspect the model on CPU or check dynamics on a CUDA GPU.
* :doc:`Generate a header <user_guide/cuda/codegen>` to call GRiD from your own kernel.
* :ref:`Upgrading from 0.7.7 <upgrading-from-0-7-7>` covers the one rebuild of
  every robot and the changed C++ calls. The sections after it cover older
  versions.
* :doc:`Troubleshooting <user_guide/getting_started/troubleshooting>` explains the
  errors of a build, a launch and a full GPU.

.. _library-overview:

RBDReference supplies NumPy reference algorithms for dynamics, kinematics, derivatives, state integration and optimization costs.
URDFParser builds the robot model consumed by the reference and generator: joint ordering, motion subspaces, spatial inertias, transforms and limits.
The generator emits ``grid.cuh`` and derives wrapper entry points from a shared ABI specification.
`GLASS <https://a2r-lab.org/GLASS/>`__ supplies device-side linear and spatial algebra, including dot products, matrix-vector products and matrix-matrix products.

Collision routines use the generated CUDA interface; see
:doc:`the collision workflow <user_guide/cuda/collisions>` for geometry
coverage and integration. Start with the installation guide and the examples
below, or visit the `project homepage <../>`_ for an overview.

Every algorithm runs as a single CUDA block per sample with in-block
parallelism, so a batch of 16 or of 4096 states uses the same kernel design on
a Jetson or on an RTX 5090. There are no multi-block reductions and no
cooperative groups. The thread count of a launch is a performance setting,
and the kernels are tested against the reference at several thread counts.
Byte-identical results are asserted for a stated set of native kernels and
launch configurations, listed under :ref:`repeatability`. They are not
asserted for the JAX and PyTorch backward passes, for every kernel, or
across GPU architectures. Artifacts are built per target architecture
(``sm_XX``): the model, the API and the generated code carry over, the
binary does not.

.. grid:: 1 2 4 4
   :gutter: 3

   .. grid-item-card:: numpy
      :link: user_guide/python/robot_handle
      :link-type: doc

      ``load_robot(urdf)`` returns a handle with more than 20 batched
      methods; inputs and outputs are host arrays batched on axis 0.

   .. grid-item-card:: JAX
      :link: jax-ffi-quickstart
      :link-type: ref

      ``backend="jax"`` gives device-in, device-out FFI targets that compose
      under ``jit``, ``vmap`` and ``scan``; ``jax.grad`` runs the analytical
      gradient kernels rather than finite differences.

   .. grid-item-card:: torch
      :link: user_guide/python/jax_and_pytorch
      :link-type: doc

      ``backend="torch"`` gives autograd-aware ops on the current CUDA
      stream, plus CUDA-graph capture for fixed-batch replay.

   .. grid-item-card:: header-only CUDA
      :link: user_guide/cuda/codegen
      :link-type: doc

      ``grid-generate robot.urdf`` writes one self-contained ``grid.cuh``
      to ``#include`` in your own kernels. Only ``nvcc`` is needed and no
      Python runs at runtime.

Complete, copy-paste examples for the Python surfaces are in the
:ref:`quickstart <landing-quickstart>` below; the header-only path is on
:doc:`user_guide/cuda/codegen`. The :doc:`glossary <user_guide/glossary>`
defines the terms of this site.

What you get per robot
----------------------

* Dynamics: inverse dynamics (RNEA), forward dynamics (Minv-based and
  ABA), the joint-space inertia matrix (CRBA) and its inverse, gravity,
  non-linear effects, the Coriolis matrix, external body wrenches and tool
  loads.
* Derivatives: analytical gradients of inverse and forward dynamics
  (IDSVA / FDSVA), their second-order tensors, inverse-dynamics and
  forward-dynamics gradients with respect to the inertial parameters, and
  end-effector pose Jacobians and Hessians.
* Kinematics and centroidal quantities: end-effector poses (baked or
  runtime targets), frame Jacobians and their time derivatives, centroidal
  momentum matrix, its time variation and the operational-space inertia.
* Plant layer: integrators with gradients, quadratic and barrier costs
  with gradients and Hessians, ready for a trajectory optimizer.
* Collisions: self- and environment-collision checks with covering-sphere
  or native-primitive representations and coarse-to-fine evaluation in CUDA.
* Conventions: Pinocchio by default; MuJoCo-convention values and
  derivatives on fixed and floating bases. See
  :doc:`user_guide/python/mjx_convention` for the methods on ``handle.mujoco``.

The test suites compare generated CUDA with CPU references and record GPU
results in signed receipts. See :doc:`validation <contributing/cuda_validation>`
for the test workflow and :doc:`support matrix <api_reference/cuda_support_status>`
for operation-specific support.

Performance and release measurements
------------------------------------------------------------

The :doc:`release measurements <release_measurements>` page holds one audited
collection: three robots, fifteen operations and batch sizes 16 to 1024, with
GRiD through every surface beside Pinocchio, MJX, MuJoCo Warp, MuJoCo CPU, BARD
and Frax. It states the protocol, every cell's validation status and the cases
GRiD loses.
The :doc:`benchmarks page <contributing/benchmarks>` retains dated
development experiments and harness guidance; those results are not release
evidence.

Portable by construction
------------------------

The generated code adapts to the device it runs on rather than to the one it
was tuned on. A per-algorithm resource tier chooses how much of the working set
lives in shared memory: ``SHARED`` for peak performance, and ``LITE`` and
``MINIMAL`` rungs that spill scratch to global memory so the largest humanoids
still fit a 48 KB budget. Launch configurations are autotuned per robot and
architecture. A runtime context carries the device arena, the streams and the
model tables, so several isolated pipelines can share one GPU, one handle can
swap inertial parameters at run time, and autograd refuses to differentiate a
model that changed under it. GRiD targets a single GPU, from embedded
Jetson-class devices to desktop cards, with one artifact per architecture. Each
release is tested on Linux x86-64 with an RTX 5090. The Jetson AGX Orin has a
test receipt for version 0.7.0;
:doc:`compatibility and known limitations <user_guide/getting_started/compatibility>`
lists what ran on each.

.. _landing-quickstart:

Quickstart
----------

Start with :doc:`Quick start <user_guide/getting_started/first_result>`.
For collisions, the :ref:`go2 walkthrough <go2-first-run>` has a URDF, Python script and CUDA source to download.
Inspect the robot on CPU, then compute self-clearance on the GPU and check
the minimum independently in NumPy using the same world centres.

The backend examples below use models bundled with the Python package.
For source setup and CUDA-enabled JAX or PyTorch extras, see
:doc:`installation <user_guide/getting_started/installation>`. The first
robot registration compiles CUDA; later compatible loads reuse the build.

.. tab-set::

   .. tab-item:: numpy

      .. code-block:: python

         import numpy as np
         import grid_rbd

         r = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"))
         q = np.zeros((8, r.nq), np.float32)
         qd, u = (np.zeros((8, r.nv), np.float32) for _ in range(2))
         qdd = r.forward_dynamics(q, qd, u)                 # (8, 7)
         dqdd = r.forward_dynamics_gradient(q, qd, u)       # (8, 7, 14) = [d/dq | d/dqd]
         print(qdd.shape, dqdd.shape)

   .. tab-item:: JAX

      .. code-block:: python

         import jax
         import jax.numpy as jnp
         import grid_rbd

         r = grid_rbd.load_robot(grid_rbd.example_urdf("go2"), backend="jax",
                                 floating_base=True)
         q = jnp.zeros((8, r.nq), jnp.float32).at[:, 6].set(1.0)   # unit quaternion (x, y, z, w)
         qd = jnp.zeros((8, r.nv), jnp.float32)                    # nv-wide: the tangent width
         u = jnp.zeros((8, r.nv), jnp.float32)
         loss = lambda a: r.forward_dynamics(a, qd, u).sum()
         g = jax.jit(jax.grad(loss))(q)                           # analytic VJP, stays on the device
         print(g.shape)

   .. tab-item:: torch

      .. code-block:: python

         import torch
         import grid_rbd

         r = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"), backend="torch")
         q = torch.zeros(8, r.nq, device="cuda", requires_grad=True)
         qd = torch.zeros(8, r.nv, device="cuda")
         u = torch.zeros(8, r.nv, device="cuda")
         qdd = r.forward_dynamics(q, qd, u)                 # CUDA tensors in and out
         qdd.sum().backward()                               # analytic backward
         step = r.capture("forward_dynamics", q.detach(), qd, u)   # CUDA-graph replay
         print(q.grad.shape, step.replay().shape)

Go deeper
---------

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card:: How do I…?
      :link: how_do_i
      :link-type: doc

      One table that routes every task: calling, generating, testing,
      benchmarking and debugging.

   .. grid-item-card:: Algorithms
      :link: user_guide/algorithms/index
      :link-type: doc

      Dynamics, kinematics, centroidal quantities, integrators and the plant
      layer.

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card:: API Reference
      :link: api_reference/index
      :link-type: doc

      The Python bindings, the URDF parser, the reference algorithms and
      the code generator.

   .. grid-item-card:: Benchmarks
      :link: contributing/benchmarks
      :link-type: doc

      Competitive and historical sweeps, the with-memory comparison, and
      how to re-measure on your hardware.

   .. grid-item-card:: Validation and CI
      :link: contributing/cuda_validation
      :link-type: doc

      The CUDA-vs-numpy equivalence suite, the signed GPU receipt and the
      split test driver.

Citation
--------

The original ICRA 2022 paper describes the implementation preserved at
`robot-acceleration/GRiD <https://github.com/robot-acceleration/GRiD>`_.
Ongoing development lives at
`A2R-Lab/GRiD <https://github.com/A2R-Lab/GRiD>`_. The paper does not describe
all current features or establish their performance. If you use GRiD in your
research, cite the original paper and record the software commit or release:

.. code-block:: text

   @inproceedings{plancher2022grid,
     title={GRiD: GPU-Accelerated Rigid Body Dynamics with Analytical Gradients},
     author={Brian Plancher and Sabrina M. Neuman and Radhika Ghosal and Scott Kuindersma and Vijay Janapa Reddi},
     booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
     year={2022},
     month={May}
   }

.. toctree::
   :hidden:

   how_do_i

.. toctree::
   :hidden:
   :caption: Get started

   user_guide/getting_started/installation
   user_guide/getting_started/first_result
   user_guide/getting_started/building_and_caching
   user_guide/getting_started/compatibility
   user_guide/getting_started/troubleshooting
   user_guide/getting_started/migrating_to_0_7_6
   user_guide/glossary

.. toctree::
   :hidden:
   :caption: Python guide

   user_guide/python/robot_handle
   user_guide/python/differentiation
   user_guide/python/jax_and_pytorch
   user_guide/python/coordinate_conventions
   user_guide/python/mjx_convention
   user_guide/python/external_forces
   user_guide/python/runtime_model_parameters
   user_guide/python/runtime_contexts
   user_guide/python/jax_ik_gradient_descent

.. toctree::
   :hidden:
   :caption: Algorithms

   user_guide/algorithms/index

.. toctree::
   :hidden:
   :caption: Header-only CUDA

   user_guide/cuda/codegen
   user_guide/cuda/fused_cuda_control_step
   user_guide/cuda/collisions
   user_guide/cuda/resource_tier_system
   user_guide/cuda/library_safe_initialization
   user_guide/cuda/workspace_composition
   user_guide/cuda/input_output_abi

.. toctree::
   :hidden:
   :caption: Performance

   release_measurements
   user_guide/performance/tuning

.. toctree::
   :hidden:
   :caption: Reference

   api_reference/index
   api_reference/grid_rbd
   api_reference/rbd
   api_reference/urdf
   api_reference/gridcodegen
   api_reference/model_coordinates
   api_reference/integration_conventions
   api_reference/operand_validation
   api_reference/cuda_support_status

.. toctree::
   :hidden:
   :caption: Contributing

   contributing/contribution_guidelines
   contributing/design_principles
   contributing/codegen_architecture
   contributing/parallelism_patterns
   contributing/adding_an_algorithm
   contributing/cuda_validation
   contributing/benchmarks
