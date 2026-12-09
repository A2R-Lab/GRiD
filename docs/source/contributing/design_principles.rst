Algorithm design principles
===========================

This page states the rules that every generated algorithm follows and the
reasons for them. The mechanics are on :doc:`codegen_architecture` (the
emission layers) and :doc:`../user_guide/cuda/resource_tier_system` (tiers,
placement parameters and the exposed constants). The procedure for a new
algorithm is :doc:`adding_an_algorithm`.

.. raw:: html

   <span id="summary"></span>

Audience and entry points
-------------------------

GRiD is a code generator for users who call robot-specialized rigid body
dynamics kernels from their own CUDA code. All design decisions are placed in
the innermost device function. Every layer above it is a thin wrapper.

.. list-table:: Entry points, easiest to most powerful
   :header-rows: 1
   :widths: 22 24 54

   * - Goal
     - Entry point
     - Caller manages
   * - The answer, from Python
     - ``grid_rbd.RobotHandle``, ``grid_rbd.jax.JaxRobotHandle``
     - Nothing. The tier is the one baked per algorithm from the launch
       profile, or ``TIER_SHARED`` when untuned.
   * - The answer, from C++ host code
     - ``grid::<algo>(hd_data, ...)``
     - Nothing on the device. The wrapper copies in and out, sets
       shared-memory attributes and launches.
   * - A kernel for your own launch
     - ``grid::<algo>_kernel<T, TIER>``
     - Grid and block dimensions, dynamic shared-memory bytes, streams.
   * - A routine inside your own kernel
     - ``grid::<algo>_inner<T, PLACEMENT>``, ``_device``
     - Shared-memory arenas, scratch placement, syncs.

Smart inners, thin wrappers
---------------------------

* ``X_device`` and its ``_inner`` building blocks hold the placement, spill
  and orchestration decisions. The kernel and host layers stay mechanical, so
  each decision has one place where it is made and fixed.
* ``_device`` is block-cooperative. Every parallel region is a block-stride
  loop, so any block size that fits is correct. Batching is the kernel's
  grid-stride loop over ``blockIdx``. Never assume a thread count.
* Higher-level algorithms compose by calling other algorithms' ``_inner``.
  ``fdsva_so`` loads ``XImats`` once in its ``_device`` and calls the
  ``_inner`` variants of its sub-algorithms, so the load is paid once.
* Scratch signatures are specific to each algorithm. Orchestrators accept
  caller-owned scratch; simple device functions such as RNEA allocate it
  internally. Use the generated signature and resource constants.
* One body per algorithm. The arithmetic is identical at every tier, and
  ``if constexpr`` branches differ only in where a pointer points. Three
  independent bodies per tier would drift.

The inner owns its memory placement
-----------------------------------

When an inner's scratch does not fit shared memory, the inner decides where
it lives. A spill-capable helper takes a placement flag (``SCRATCH_IN_SMEM``,
or the ``RESOURCE_TIER``) and both pointers, ``s_temp`` (shared) and
``d_workspace`` (global), and selects at the top of its body::

    template <typename T, bool SCRATCH_IN_SMEM = true>
    __device__ void foo_inner(..., T *s_temp, T *d_workspace, ...) {
        if constexpr (!SCRATCH_IN_SMEM) { s_temp = d_workspace; } else { (void)d_workspace; }
        // ... the rest of the body is UNCHANGED; it just uses s_temp ...
    }

The caller sizes both arenas from the inner's ``*_SMEM_BYTES`` and
``*_WORKSPACE_BYTES`` constants, passes both pointers and passes the per-tier
flag. It never repoints or aliases the inner's scratch.

* The inner sizes and places its own scratch, so the size constants and the
  pointer arithmetic cannot disagree between callers.
* A later improvement, such as spilling only the cold buffers, reaches every
  caller through the flag. ``fdsva_so_device`` spills the embedded
  ``idsva_so`` scratch by passing ``SCRATCH_IN_SMEM=false``.
* ``SCRATCH_IN_SMEM = true`` leaves the generated code of small robots
  unchanged. Only robots that overflow set it to ``false``.

The ``XImats`` / ``XmatsHom`` load helper also uses ``s_temp``, for its
sincos scratch. Call it inside the inner after the repoint, or otherwise give
it a valid pointer.

.. _project-wide-conformance:

Placement template of each inner
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A new inner joins this table.

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Inner
     - Placement template
   * - ``aba_inner``
     - ``TEMP_IN_SMEM`` (whole arena), ``COLD_IN_SMEM`` (cold sub-band)
   * - ``forward_dynamics_inner``, ``minv_inner``, ``integrator_inner``
     - ``MINV_F_IN_SMEM`` / ``F_IN_SMEM`` (the F region)
   * - ``fdsva_so_contract``
     - ``SCRATCH_IN_SMEM`` (4·NV³)
   * - ``fdsva_so_device``
     - ``SCRATCH_IN_SMEM × FD_GRAD_USE_SPILL × CONTRACT_IN_SMEM``
   * - ``crba_inner``, ``end_effector_pose_gradient_inner``
     - ``TEMP_IN_SMEM``
   * - ``idsva_so_body_frame_inner``
     - ``SCRATCH_IN_SMEM × BC_IN_SMEM`` (mutually exclusive)
   * - ``idsva_so_world_frame_inner``
     - ``SCRATCH_IN_SMEM × COLD_IN_SMEM`` (the cold trio ``Xdown``, ``v_w``,
       ``a_w``; mutually exclusive)
   * - ``inverse_dynamics_gradient_device``,
       ``forward_dynamics_gradient_device``
     - ``SCRATCH_IN_SMEM`` (whole arena)
   * - ``integrator_gradient_device``
     - per-tier level (``Dqdd``, ``dAB``, inverse-dynamics-gradient level)

No kernel repoints ``s_temp``. The record of the second-order inner refactor
is ``docs/design_history/idsva_so_inner_refactor_notes.md``.

Memory-hierarchy design
-----------------------

* Shared memory is fast and scarce. On sm_120 (RTX 5090) the opt-in dynamic
  limit is about 99 KB, not 227 KB. Query it
  (``cudaDevAttrMaxSharedMemoryPerBlockOptin`` or
  ``grid_get_max_dynamic_shared_memory_bytes``); never hardcode it.
* ``s_temp`` is a reused pool. Phases overwrite it in turn, so its size is
  the largest live footprint over the phases, and aliasing (``f = vJ =
  Xdown``) keeps that low.
* ``d_workspace`` is one slot per timestep, indexed
  ``&d_workspace[k * GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>() + <band offset>]``
  and divided into the GRAD, SO and FDSVA_SO_SPILL bands. Buffers that are
  not live together may share a region.
* A pointer's prefix states where it lives: ``s_`` is shared memory and
  ``d_`` is device (global) memory.

.. _design-l2-pinning:

L2 pinning
~~~~~~~~~~

The generated workspace can be pinned in persisting L2 cache
(``GRID_CUDA_ENABLE_L2_PERSISTING=1``), so that a spilled access costs an L2
hit. The default is ``0``. A controlled comparison on an RTX 5090 covered the
spilling algorithms and shared-tier controls on iiwa14 fixed, g1 floating and
h1_2 floating, with four interleaved repetitions and spreads of at most
0.7 %. The pin never helped and slowed 17 of 51 cells, by up to 23 % in the
integrator family, including shared-tier cells that spill nothing. The
persisting window is installed on the stream whenever a workspace exists, and
it displaces more general L2 traffic than it saves.

The spill ladder and per-tier picks
-----------------------------------

Each algorithm has a fixed list of spill rungs. Rung 0 keeps everything in
shared memory, and each higher rung moves more buffers to ``d_workspace``.
At generation time, per robot, ``select_shared_tier_3way(*rung_arenas)`` maps
each ``RESOURCE_TIER`` to a rung:

* ``TIER_SHARED`` takes the lowest rung that fits
  ``GRID_CUDA_TARGET_SHARED_MEM_BYTES``. If none fits it takes the last rung,
  so a large robot spills at every tier.
* ``TIER_LITE`` takes the lowest rung that fits the 48 KB target
  ``cuda_target_lite_shared_mem_bytes``, never less spill than
  ``TIER_SHARED``. With a single pick, ``TIER_LITE`` would coincide with one
  of the other two tiers on any robot with several rungs.
* ``TIER_MINIMAL`` is always the last rung.
* A small robot keeps every tier at rung 0 and pays for no spill.

The arena size and the emitted layout must agree for every tier: the
``*_DYNAMIC_SHARED_MEM_BYTES<TIER>()`` macro, the rung's ``t_count`` in
``select_shared_tier_3way``, and what the kernel writes. A mismatch is a
silent out-of-bounds write. When adding a rung, prove that the last rung fits
the device limit.

The Python handles have no tier argument. The wrapper is compiled once, so
the tier is baked per algorithm: the autotuner writes ``{tier, threads}``
into ``grid_assets/launch_configs/``, the generator emits it as
``grid::launch_cfg<GRID_ALGO_*>::TIER``, and every binding launch site
instantiates that tier. A tier that differs from the default is a distinct
``__global__`` function and gets its own dynamic shared-memory registration
in ``init_grid_kernel_attrs``.

Every routine is correct at any block size up to ``MAX_PERF_LEVEL_THREADS``
(``set_threads_per_block``). ``TIER_MINIMAL`` extends that to the hardware
limit with ``launch_bounds=1024``.

.. _design-fdsva-so-ladder:

The FDSVA-SO ladder
~~~~~~~~~~~~~~~~~~~

``fdsva_so`` has the longest ladder (``_FDSVA_SO_PICK_FLAGS`` in
``grid_codegen/algorithms/_fdsva_so.py``; arena sizes are composed in
``grid_codegen/_constants_arena.py``).

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Rung
     - In ``d_workspace``
   * - ``full``
     - nothing
   * - ``global_tensors``
     - the four rank-3 output tensors
   * - ``idsva_cold``
     - the output tensors and the cold buffers of the embedded world-frame
       IDSVA-SO inner (``Xdown``, ``v``, ``a``); the same as
       ``global_tensors`` with the body-frame inner
   * - ``workspace_temp``
     - the output tensors and the inner temp buffer
   * - ``workspace_temp_spill``
     - ``workspace_temp`` plus the ``da/df`` band of the first-order
       forward-dynamics gradient
   * - ``spill_df_du``
     - ``workspace_temp_spill`` plus ``s_df_du``
   * - ``spill_Minv``
     - ``spill_df_du`` plus ``s_Minv``
   * - ``pool_global``
     - ``workspace_temp`` plus the whole IDSVA-SO scratch pool
       (``SCRATCH_IN_SMEM=false``); the ``da/df`` band, ``s_df_du`` and
       ``s_Minv`` are in shared memory
   * - ``pool_global_spill_df_du``
     - ``pool_global`` plus ``s_df_du``. Appended only for robots whose
       ``pool_global`` arena still exceeds the target (humanoids with nv
       near 80), so smaller robots keep the same ladder.

.. raw:: html

   <span id="adding-or-modifying-an-algorithm"></span>

Validation
----------

* Check equivalence against ``RBDReference`` at ``TIER_SHARED`` and at a
  forced deep spill (set ``GRID_CUDA_TARGET_SHARED_MEM_BYTES`` small). The
  first validates the arithmetic. The second validates the spill path, which
  a small robot otherwise never instantiates.
* A rung that only relocates buffers must be numerically identical to the
  unspilled path.
* Pass the inner the flag of the rung being emitted (for example ``"true" if
  use_selective_spill else "false"``), not a single-valued ``GRID_*_USES_*``
  macro, which holds the ``TIER_SHARED`` pick only.
* Compile and equivalence-check a small robot before a long timing sweep. A
  per-algorithm translation unit that fails to compile empties a whole robot
  and tier column.
* Keep numerical gates strict. Investigate fp32 near-misses and record the
  failing inputs. A reviewed benchmark accuracy-warning policy is separate
  from a correctness pass.
* Run no CPU-heavy work during a GPU timing sweep.

The full procedure is :doc:`adding_an_algorithm`; receipts are on
:doc:`cuda_validation`.

Anti-patterns
-------------

* A caller that repoints or aliases ``s_temp``. Placement is the inner's
  job.
* A null ``s_temp`` passed to the load helper. In a whole-arena spill rung
  the shared ``s_temp`` slot is ``nullptr``, and the ``XImats`` /
  ``XmatsHom`` helper dereferences it. Repoint first, or keep the helper
  inside the inner.
* A single-valued macro used as a per-rung flag. ``GRID_*_USES_DA_DF_SPILL``
  equals the ``TIER_SHARED`` pick. As the inner's template argument inside an
  ``if constexpr (RESOURCE_TIER==...)`` branch it gives another tier the
  wrong flag, and the full band is written into a smaller arena: a
  shared-memory out-of-bounds write on large robots.
* An arena sized for one rung with the inner flag of another.
* An assumed 227 KB shared-memory limit.

.. raw:: html

   <span id="further-reading"></span>

Diagnostic tools
----------------

* ``test/diagnostics/tier_baseline.py`` measures registers, shared memory
  and spill per algorithm and robot. The shipped picks came from an RTX 5090
  (sm_120) run. Its report is a local file.
* ``test/diagnostics/tier_instantiation_smoke.py`` checks that the nine
  single-overload kernels compile at all three tiers and that 17
  ``static_assert`` statements hold for the per-tier sizes.
* ``gen_declare_shared_arena`` and its ``tier_workspace_expr`` keyword, in
  ``grid_codegen/helpers/_code_generation_helpers.py``, declare an arena
  that follows the tier.
* ``grid_codegen/suggested_threads.py`` derives the
  ``<ALGO>_SUGGESTED_THREADS`` constants from the emitted loops.
