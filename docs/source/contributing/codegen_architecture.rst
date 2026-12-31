Codegen architecture
====================

Every GRiD algorithm is emitted in three layers: a host function, a kernel
and a device function. This page describes the layers, the tables that
drive them and the binding code generated from them. The rules the layers
obey are on :doc:`design_principles`.

The three emission layers
-------------------------

For each algorithm ``X`` (for example ``inverse_dynamics``,
``forward_dynamics``, ``crba``, ``fdsva_so``), the codegen emits:

* ``X_device``, a ``__device__`` entry point. Scratch arguments are
  algorithm-specific: simple wrappers such as RNEA declare their helper
  storage internally, while composing orchestrators accept caller-supplied
  buffers and workspace. Placement belongs to the owning device routine;
  do not infer one algorithm's signature from another's. See
  :doc:`design_principles` and the generated header for the selected model.

* ``X_kernel``, a ``__global__`` entry point that handles batch scheduling
  (``blockIdx.x`` loops over timesteps) and the transfer between global and
  shared memory. It allocates ``__shared__`` smem for inputs, outputs and the
  ``s_temp`` pool, loads inputs, calls ``X_device``, and writes outputs back.
  Per-tier dispatch (the ``RESOURCE_TIER`` template) picks the spill flags;
  the kernel never decides placement itself.

* ``X`` (no suffix), a host function that wraps ``X_kernel`` and handles the
  host-device copies for inputs and outputs.

Inner helpers (``X_inner``, sub-step helpers like ``fdsva_so_contract``)
exist where useful, but they are internal to ``X_device`` and not part of
the external surface. Sub-algorithm composition routes through other
algorithms' ``_inner`` helpers when they are placement-free building blocks
(for example ``fdsva_so_device`` calls ``minv_inner`` and
``forward_dynamics_inner`` to reuse one XImats load across all of them).

Scratch ownership
-----------------

Public device entry points perform their own setup, and their buffer and
tier arguments vary by algorithm. The shared emitter helper
``gen_device_wrapper`` implements the simple device-wrapper pattern. Read
the generated signature; do not rely on the older ``_full_inner`` names.

Nested composition
------------------

A higher-level algorithm calls other algorithms' ``_inner`` directly, so that
one ``XImats`` load serves all of them. Second-order forward dynamics
(`_fdsva_so.py <https://github.com/A2R-Lab/GRiD/blob/main/grid_codegen/algorithms/_fdsva_so.py>`_)
needs forward dynamics and the inverse mass matrix internally.
``fdsva_so_device`` loads ``XImats`` once and then calls the ``_inner``
variants:

.. code-block:: text

   fdsva_so_device
     ├── [s_temp repoint based on SCRATCH_IN_SMEM]
     ├── load_update_XImats()       # once
     ├── minv_inner()               # reuses s_XImats
     ├── forward_dynamics_inner()   # reuses s_XImats
     ├── fd_gradient_inline()       # may surgically spill to d_fd_grad_spill
     ├── idsva_so_{world,body}_inner()
     └── fdsva_so_contract()        # the rank-3 contraction step

If each ``_inner`` were merged into its ``_device``, a composing algorithm
would pay the load three times.

Two emission details of the second-order kernels:

* The final ``-Minv`` contraction of ``fdsva_so_contract`` (``iL,Ljk->ijk``
  over the four n³ tensors) is register-tiled along ``i``. Each thread
  produces ``R`` outputs that share every strided arena load, where ``R`` is
  the largest divisor of ``n`` that is at most 8 and leaves at least two
  tiles (35 gives 7, 18 gives 6, 7 gives 1). The dot product of each cell is
  accumulated in the untiled order, so the outputs are bit-identical to the
  loop with one output per thread. On g1 floating the kernel is 7 to 11 %
  faster. ``GRID_FDSVA_SO_MINV_TILE=1`` at generation time forces the untiled
  loop; the variable is part of every header cache key.
* ``idsva_so_world_frame_inner`` (the floating-base and mimic path) runs its
  triple ancestor walk with one pair of block barriers per body column.
  Every ancestor-or-self velocity column ``(j, t)`` of body ``i`` is built
  into a per-pair scratch slab (``72 × WF_MAX_PAIRS`` floats, a generator
  constant) in one parallel loop, and one flattened ``(pair, k, r)`` loop
  performs every contraction. The cells written by different pairs are
  disjoint, except the symmetric ``dM_dq`` pair on a body with several
  columns (the floating root), for which the sequential last writer
  (``vel_j > vel_k``) is the only writer. The outputs are bit-identical to a
  per-pair loop. Barriers per launch fall from 264 to 36 on go2 and from 712
  to 70 on g1; measured compute falls by 20 % for ``idsva_so`` and 18 % for
  ``fdsva_so`` on g1 floating, and by 13 to 52 % on go2.

.. _trace-inverse-dynamics:
.. _schematic-layers-rnea-inverse-dynamics:

Trace: inverse dynamics from the URDF to numbers
------------------------------------------------

This section follows one call, ``inverse_dynamics`` on the bundled iiwa14, and
ends with a torque that you can compute by hand. It needs the installed
package. Only the last step needs a GPU. Generate the header and open it beside
this page:

.. code-block:: shell

   urdf=$(python -c 'from grid_rbd import example_urdf; print(example_urdf("iiwa14"))')
   grid-generate "$urdf" --algorithm-list inverse_dynamics -o grid.cuh

The indices below are those of this robot. Search the header for the names;
line numbers change between versions. Prefixes give the memory space: ``h_`` is
host memory, ``d_`` device memory and ``s_`` the shared memory of one block.

**1. The URDF describes one joint at a time.** Joint 2 turns about its local z
axis, 0.2025 m above joint 1. Its link has a mass of 6.35 kg:

.. code-block:: xml

   <joint name="iiwa_joint_2" type="revolute">
     <origin rpy="1.570796326794897   0 3.141592653589793" xyz="0 0 0.2025"/>
     <axis xyz="0 0 1"/>
   <link name="iiwa_link_2">
     <origin rpy="0 0 0" xyz="0.0003 0.059 0.042"/>
     <mass value="6.35"/>

``URDFParser`` orders the joints so that a parent comes before its children and
merges links attached by fixed joints into the link that carries them. For each
joint it returns a motion axis ``S``, a 6-by-6 transform ``X(q)`` from parent to
child as a symbolic expression, and the 6-by-6 inertia ``I`` of the link about
its own origin. Spatial vectors are ordered ``[angular; linear]``, so the axis
of every iiwa14 joint is entry 2.

**2. The generator writes the model into a table.** ``init_XImats_checked``
fills ``h_XImats`` with the seven ``X`` matrices, then the seven ``I`` matrices
(from index 252), each stored by columns. Entries that depend on ``q`` are left
at zero. ``h_XImats[41]`` is ``-0.2025``, the joint offset above. The table is
copied to the device once, as ``robotModel::d_XImats``.

For each state, ``load_update_XImats_helpers`` copies the table into shared
memory and fills in the entries that depend on ``q``. ``s_temp`` holds the
seven sines, then the seven cosines, so this line puts ``-cos(q2)`` in the first
entry of the transform of joint 2:

.. code-block:: cuda

   s_XImats[36] = static_cast<T>(-s_temp[8]);

**3. The inner function is the algorithm.** ``inverse_dynamics_inner`` is the
recursive Newton-Euler algorithm. ``s_vaf`` holds three 6-by-7 blocks: the
velocities from index 0, the accelerations from 42 and the forces from 84.

* The forward pass goes from the base to the hand. Gravity enters as an
  acceleration of the base, ``-X[:,5]*gravity`` with ``gravity = -9.81``, so
  no other line needs it. Each link then adds the motion of its own joint to
  the transformed motion of its parent.
* The link forces ``f = I a + v x* (I v)`` do not depend on each other and are
  computed in one parallel loop. An external force ``f_ext`` is subtracted here.
* The backward pass adds ``X^T f`` of each link to its parent. The torque of
  joint ``k`` is the force of link ``k`` along the joint axis:
  ``s_c[k] = s_vaf[84 + 6*k + 2]``.

All threads of the block run this function on the same state. A loop such as
``for(int row = threadIdx.x + threadIdx.y*blockDim.x; row < 6; row +=
blockDim.x*blockDim.y)`` divides the entries among them, and
``__syncthreads()`` separates a step from the one that reads its result.

**4. The kernel handles the batch.** ``inverse_dynamics_kernel`` divides the
shared memory of its block into ``s_q_qd``, ``s_c``, ``s_vaf``,
``s_XImats`` and ``s_temp``, and ``s_qdd`` in the variant that takes an
acceleration. Block ``b`` of a grid of ``G`` blocks computes the
states ``b``, ``b + G``, ``b + 2G`` and so on: it copies a state in, calls the two
functions above and writes seven torques to ``d_c``. To run the algorithm on a
state inside your own kernel, call ``inverse_dynamics_device``. It has no batch
loop and places its scratch in the dynamic shared memory that your launch
reserves, at least ``INVERSE_DYNAMICS_DYNAMIC_SHARED_MEM_BYTES<T>()``.

**5. The host function launches the kernel.** ``inverse_dynamics`` copies
``h_q_qd_u`` to the device, checks the shared memory request against the device,
reduces the thread count to the limit of the compiled kernel, launches, and
copies ``d_c`` back to ``h_c``. Each state occupies ``3*nq`` input entries
(:doc:`../user_guide/cuda/input_output_abi`).

**6. Python calls the host function through a C interface.** The build adds
``wrapper.cu`` beside the header. Its ``grid_rbd_inverse_dynamics`` checks the
batch against ``max_batch_size``, packs ``q`` and ``qd`` into ``h_q_qd_u``, calls
the host function with the tier and thread count of
``launch_cfg<GRID_ALGO_INVERSE_DYNAMICS>``, waits for the device and copies
``h_c`` out. A nonzero return code becomes a Python exception. The JAX and
PyTorch entry points launch the same kernel on the framework's stream and copy
only between device buffers.

**7. The numbers.** Hold the arm horizontal: ``q2`` is 90 degrees and
everything else is zero.

.. code-block:: python

   import numpy as np
   import grid_rbd
   from RBDReference import RBDReference
   from URDFParser import URDFParser

   urdf = str(grid_rbd.example_urdf("iiwa14"))
   q, qd = np.zeros((2, 7))
   q[1] = np.pi / 2
   tau, v, a, f = RBDReference(URDFParser().parse(urdf)).inverse_dynamics(q, qd)
   print(tau[1], f[2, 1])                 # -80.578653 twice: tau[k] is entry 2 of f[:, k]

   robot = grid_rbd.load_robot(urdf)      # needs the GPU
   print(robot.inverse_dynamics(q[None], qd[None])[0, 1])

The magnitude is ``9.81`` times the sum of mass times horizontal distance from
joint 2. The distances add the joint offsets and mass centers in the URDF:

.. list-table::
   :header-rows: 1
   :widths: 16 20 40 24

   * - Link
     - Mass (kg)
     - Distance (m)
     - Product (kg m)
   * - 2
     - 6.35
     - 0.059
     - 0.37465
   * - 3
     - 3.5
     - 0.2045 + 0.13
     - 1.17075
   * - 4
     - 3.5
     - 0.42 + 0.067
     - 1.70450
   * - 5
     - 3.5
     - 0.6045 + 0.076
     - 2.38175
   * - 6
     - 1.8
     - 0.82 + 0.0006
     - 1.47708
   * - 7
     - 1.2
     - 0.901 + 0.02
     - 1.10520

The sum is 8.21393 kg m, which gives 80.5787 N m. The sign follows from the
joint axis. To check another algorithm, compare the same way: the methods of
``RBDReference`` have the names of the handle methods, and the intermediate
``v``, ``a`` and ``f`` above are the three blocks of ``s_vaf``.

Orchestrator signature (fdsva_so / inverse_dynamics_gradient / forward_dynamics_gradient / integrator_gradient)
---------------------------------------------------------------------------------------------------------------

The orchestrators take the placement flags and a ``d_workspace`` pointer in
addition to the standard inputs:

.. code-block:: cuda

   template <typename T,
             bool SCRATCH_IN_SMEM = true,        // s_temp pool location
             bool FD_GRAD_USE_SPILL = false,     // selective spill bits
             bool CONTRACT_IN_SMEM = true,       // (fdsva_so only)
             bool IDSVA_COLD_IN_SMEM = true>     // (fdsva_so only)
   __device__ __forceinline__
   void fdsva_so_device(
       T *s_df2, T *s_idsva_so, T *s_Minv, T *s_df_du, T *s_qdd,
       const T *s_q, const T *s_qd, const T *s_u,
       T *s_XImats, int *s_topology_helpers,
       T *s_temp,              // smem pool; ignored when !SCRATCH_IN_SMEM
       T *d_workspace,         // global pool; ignored when SCRATCH_IN_SMEM
       T *d_fd_grad_spill,     // band-spill region; nullptr unless FD_GRAD_USE_SPILL
       T *s_fdsva_temp,        // contraction scratch; per CONTRACT_IN_SMEM
       const robotModel<T> *d_robotModel, T *d_f_ext, const T gravity,
       T *d_idsva_cold_spill = nullptr);

The kernel emitter passes per-tier ``true``/``false`` literals for the
template flags and threads the right ``d_workspace`` offsets in. Inline-CUDA
users size their smem from ``*_DEVICE_INLINE_SMEM_BYTES<T, TIER>()`` and
``d_workspace`` from ``*_DEVICE_INLINE_WORKSPACE_BYTES<T, TIER>()``.

Thread-count assumptions
------------------------

Each generated header defines ``MAX_PERF_LEVEL_THREADS``, computed from the
robot's parallel width, rounded up to a warp and capped at 512. It is 352
for iiwa14 and 288 for go2 fixed. It is the thread count of an algorithm
without a tuned entry (``launch_cfg<GRID_ALGO_*>::THREADS``). A host wrapper
takes its thread count as an argument.

The constant is a suggestion. Every ``X_inner`` computes one timestep
block-cooperatively with block-stride loops (``gen_add_parallel_loop``
emits ``for (int i = threadIdx.x + threadIdx.y*blockDim.x; i < max_val;
i += blockDim.x*blockDim.y)``), so any block size that fits is correct.
``X_kernel`` batches over timesteps with a grid-stride loop over
``blockIdx``. A caller may override the block size
(:py:meth:`grid_rbd.RobotHandle.set_threads_per_block`, or
``grid_rbd_set_threads_per_block`` in the C ABI). A smaller block is slower
at the same batch size, because the work per block is constant.

A kernel with a resource tier is emitted with
``__launch_bounds__(tier_max_threads<RESOURCE_TIER>())``. The integrator
kernels and ``plant_step_gradient_kernel`` use ``MAX_PERF_LEVEL_THREADS`` as
their bound. The cost, barrier and world-wrench kernels, ``plant_step_kernel``
and ``ee_pose_fk_batched_kernel`` have none. The limit that a launch must
respect is ``maxThreadsPerBlock`` of the compiled kernel, which register use can
put below the bound (:ref:`requested-and-actual-threads`).

Target batch sizes
~~~~~~~~~~~~~~~~~~

One timestep per block, with block-cooperative compute inside and a
grid-stride loop outside, targets batch sizes in the tens to hundreds: MPC
shooting nodes, trajectory optimization horizons and rollouts. For a batch
of 1 to 8 the fixed cost per block dominates, and a layout with several
timesteps per block could be faster. For a batch above ten thousand, a
layout that splits one timestep across blocks could expose more
parallelism. GRiD optimizes for neither extreme.

Per-algorithm metadata: the descriptor table
--------------------------------------------

Each algorithm has one ``AlgoDescriptor`` row in
``grid_codegen/algo_registry.py`` (the ``ALGO_DESCRIPTORS`` tuple). The row
holds its launch-config keys, its ``cudaFuncSetAttribute`` gate, the stem of
its dynamic shared-memory macro and whether it has a MuJoCo twin. The
generator derives from the table:

* the ``GridAlgo`` enum and the launch-config symbol map
  (``build_launch_config_algo_to_symbol``);
* the ``KERNEL_ATTR_MANIFEST`` and the MuJoCo-twin manifest heads;
* the arena and spill sizes (``ArenaCtx``, ``compose_arena_full``,
  ``compose_arena_rungs``), which feed every ``select_shared_tier_3way``
  call.

``test/test_algo_descriptor_parity.py`` checks the table against the
generated output on CPU. ``test/test_shared_arena_covers_carve.py`` checks
each kernel's launch-sizing macro against the regions the kernel uses. To
change an algorithm's arena, edit its closure in ``algo_registry.py``; do not
write ``t_count`` expressions in the generator.

The binding surface: generated from ``abi_specs.py``
-----------------------------------------------------

The descriptor table has a sibling: ``grid_codegen/abi_specs.py`` (the
``ABI_SPECS`` rows) transcribes every C-ABI body of the Python binding
(signature, packing, qdd/f_ext routing, launch template shape, output
buffer/size, mjx-twin variance), and ``grid_codegen/wrapper_body_gen.py``
emits these checked-in regions of
``bindings/grid_rbd/wrapper_template.cu`` from those rows:

* the ``extern "C"`` algorithm bodies and their ``grid_rbd_<algo>_mujoco``
  twins,
* the ``grid_rbd_kernel_max_threads`` branch table and the kernel attributes
  of each build family,
* the JAX FFI handlers, the torch op bodies and the torch op table,
* the world-wrench bodies, their JAX handlers and their torch ops.

``grid_codegen/wrapper_plant_gen.py`` emits the JAX and the torch plant tail.
Each region lies between ``BEGIN GENERATED`` and ``END GENERATED`` markers in
the checked-in file; never hand-edit inside them. To change a
generated body, edit the spec row (or the emitter) and regenerate::

    .venv/bin/python -m grid_codegen.wrapper_body_gen          # rewrite
    .venv/bin/python -m grid_codegen.wrapper_body_gen --check  # CI drift gate

``test/test_wrapper_generated_block.py`` runs ``--check`` in CI, and
``test/test_abi_spec_crosscheck.py`` validates every spec field against the
template text, so a hand-edit inside a marker region, or a stale block after
a table edit, fails a plain ``pytest -q``. Only ``tool_fext``,
``contact_fext``, ``fk_batched``, the four plant cost twins, and the
plant/FFI/torch/pybind scaffolding outside the marker regions remain
hand-written.

The same table also drives the numpy Runner's pybind surface:
``grid_codegen/core_body_gen.py`` emits the generated region of
``bindings/src/_core.cpp``, the spec-backed value, gradient and second-order
methods plus their ``has_*_mujoco`` accessors, from each row's
``inputs``/``py_out_dims``/``py_rc3_msg``/``py_twin_guard`` fields
(``-m grid_codegen.core_body_gen`` to regenerate, ``--check`` gated by
``test/test_core_generated_block.py``). Adding an algorithm's spec row
therefore produces its wrapper C-ABI body, its mjx twin, and its pybind
method in one regeneration. The pybind ``.def`` list (with its user-facing
docstrings), the plant family, and the metadata/overlay surface stay
hand-written.

See also
--------

* :doc:`../user_guide/algorithms/index`: algorithm-level docs.
* ``grid_codegen/README.md`` (repo root): codegen-helper reference for
  emitter authors.
