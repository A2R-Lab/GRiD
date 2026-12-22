Resource-tier system
====================

The resource-tier system lets a caller of the generated header choose the
shared-memory and register profile of every generated kernel and device
routine. It is for code that includes ``grid.cuh`` in its own kernel. The
Python handles need none of it: they launch each kernel at the tier baked
for that algorithm, ``grid::launch_cfg<GRID_ALGO_*>::TIER``, which comes from
the launch profile in ``grid_assets/launch_configs/<robot>/<gpu>.json`` (see
:doc:`../performance/tuning`). An untuned robot or algorithm uses
``TIER_SHARED``.

Tiers
-----

Every generated ``__global__`` kernel and every inline-callable ``_device`` or
``_inner`` function takes a template parameter ``int RESOURCE_TIER``, default
``TIER_SHARED``. A host wrapper takes it last
(:ref:`host-wrapper-template-arguments`). The tier selects a launch bound, a shared-memory footprint
and a register limit, so that a GRiD routine fits the resource budget of the
kernel that calls it.

.. list-table:: Tier semantics
   :header-rows: 1
   :widths: 18 22 22 38

   * - Tier
     - ``launch_bounds``
     - Register cap (sm_120)
     - Shared memory
   * - ``TIER_SHARED`` (default)
     - ``MAX_PERF_LEVEL_THREADS`` (288 to 512 per robot)
     - about 128 to 186 per thread
     - All inner scratch in shared memory. Fastest.
   * - ``TIER_LITE``
     - ``min(2*SUGGESTED, 768)``
     - about 85 per thread
     - The lowest spill level that fits the 48 KB target
       (``cuda_target_lite_shared_mem_bytes``), never less spill than
       ``TIER_SHARED``. On a robot with several spill levels this is an
       intermediate level.
   * - ``TIER_MINIMAL``
     - ``1024`` (hardware cap)
     - about 64 per thread
     - All inner scratch in ``d_workspace``. Smallest shared-memory
       footprint and the widest choice of block size.

The register cap follows from ``regs_per_thread * max_threads <= 65536`` on
sm_120. A tighter launch bound lets the compiler use more registers per
thread. ``__launch_bounds__`` limits the maximum block size only; it does not
fix the launch.

.. _host-wrapper-template-arguments:

Template arguments of a host wrapper
------------------------------------

A host wrapper (``grid::inverse_dynamics``, ``grid::idsva_so`` and the like,
with their ``_compute_only`` and ``_single_timing`` forms) takes its template
arguments in one order:

.. code-block:: text

   wrapper<T, [flags of the operation], [USE_COMPRESSED_MEM], KIND, MUJOCO_OUTPUT, [RESOURCE_TIER]>

``KIND`` is the ``gridDataKind`` of the ``gridData`` passed in. The order is
the same for every robot, fixed or floating, so one source file serves both.
The aggregate wrappers (``all_dynamics``, ``kinematics_only`` and the like)
stop at ``KIND``. Every argument after ``T`` has a default, so most calls stop
early:

.. code-block:: cuda

   grid::inverse_dynamics_gradient<float>(d, m, nullptr, g, N, blocks, threads, streams);
   // the MuJoCo convention, default tier
   grid::inverse_dynamics_gradient<float, true, false, grid::GRID_DATA_ALL, true>(d, m, nullptr, g, N, blocks, threads, streams);
   // the Pinocchio convention at TIER_LITE: the flag comes before the tier
   grid::inverse_dynamics_gradient<float, true, false, grid::GRID_DATA_ALL, false, grid::TIER_LITE>(d, m, nullptr, g, N, blocks, threads, streams);

What ``MUJOCO_OUTPUT=true`` does depends on the robot:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Robot
     - ``MUJOCO_OUTPUT=true``
   * - Floating base, no mimic joint, skew joint axis or ball joint
     - The MuJoCo kernels. ``f_ext_gradient``, ``f_ext_gradient_dq``,
       ``inverse_dynamics_regressor_gradient``,
       ``forward_dynamics_armature_gradient`` and the multi-target positions
       have none and do not compile with the flag. Nor do some flag
       combinations (``inverse_dynamics`` and its gradient need
       ``USE_QDD_FLAG=true``) and some ``_single_timing`` forms.
   * - Floating base with a mimic joint or a skew joint axis
     - As above, and the first- and second-order dynamics gradients
       (``inverse_dynamics_gradient``, ``forward_dynamics_gradient``,
       ``idsva_so``, ``fdsva_so``) do not compile with the flag.
   * - Any base with a ball joint
     - Does not compile: no kernel reorders the quaternion of a ball joint.
   * - Fixed base without a ball joint
     - Accepted, and the same kernels run. The two conventions differ in the
       free root and in ball joints only, so the numbers are the same, as with
       ``output_convention="mujoco"`` on the Python handles.

Where the flag does not compile, the ``static_assert`` names the wrapper and
the supported call.

.. note::

   Before 0.7.8 a wrapper without MuJoCo kernels left the flag out of its
   template: every wrapper of a fixed base, and on a floating base the ones
   listed above. There the tier followed ``KIND`` directly, and the ``true``
   of ``wrapper<..., KIND, true>`` was read as ``RESOURCE_TIER`` 1
   (``TIER_LITE``): the call returned the Pinocchio convention without an
   error. A call that passes a tier to such a wrapper now needs the flag
   before it: ``wrapper<..., KIND, tier>`` becomes
   ``wrapper<..., KIND, false, tier>``. The old spelling does not compile.

A wrapper also checks the type of these two arguments, because C++ converts a
Boolean to a tier and a tier to a Boolean without a diagnostic. An integer in
the flag's place, such as ``wrapper<..., KIND, grid::TIER_LITE>``, and a
Boolean in the tier's place do not compile. The ``static_assert`` gives the
wrapper's argument list. A tier is an ``int``: ``0``, ``grid::TIER_LITE`` and
``grid::launch_cfg<grid::GRID_ALGO_*>::TIER`` are accepted, ``1u`` and ``1L``
are not.

``ee_pose_fk_batched`` writes poses straight to a device buffer and has neither
``KIND`` nor a tier: it is ``ee_pose_fk_batched<T, USE_WARP, MUJOCO_OUTPUT>`` on
every robot, with the same rule for the flag and the same check of its type.

Template arguments of a kernel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The kernels have another order than the host wrappers. A kernel takes the
tier first and the flag last: ``*_kernel<T, RESOURCE_TIER, MUJOCO_OUTPUT>``,
with ``IntegratorType IT`` after ``T`` in the integrator kernels. The cost
and step kernels of ``grid_plant`` and ``ee_pose_fk_batched_kernel`` each
have their own list, given where they are defined in the header: most have
no tier, and ``momentum_cost_kernel<T, MUJOCO_OUTPUT, RESOURCE_TIER>`` takes
the flag before it. Those kernels check the type of the two arguments as the
wrappers do, so a tier written in the flag's place
(``momentum_cost_kernel<T, grid::TIER_LITE>``) and a Boolean in the tier's do
not compile. In the other kernels both parameters are a plain ``int`` and
``bool`` and there is no such check: ``kernel<T, true>`` is ``TIER_LITE`` with
the Pinocchio convention. Write the two arguments in the kernel's order.

A program that launches a kernel itself, or registers it with
``cudaFuncSetAttribute``, gets the same rule as through the wrapper:
``MUJOCO_OUTPUT=true`` returns the MuJoCo convention or does not compile.

.. list-table:: ``MUJOCO_OUTPUT=true`` on a kernel
   :header-rows: 1
   :widths: 40 60

   * - Kernel
     - Result
   * - Floating base, a kernel with a conversion
     - The MuJoCo kernel.
   * - Floating base, a kernel that declares the flag without a conversion
     - Does not compile. These are the overloads of
       ``inverse_dynamics_kernel`` and ``inverse_dynamics_gradient_kernel``
       without ``d_qdd``, the overload of ``forward_dynamics_gradient_kernel``
       that is given ``d_qdd`` and ``d_Minv``, the ``_single_timing`` kernels
       whose wrappers refuse the flag, and for a robot with a mimic joint the
       kernels of ``inverse_dynamics_gradient``, ``forward_dynamics_gradient``,
       ``idsva_so_world_frame`` and ``fdsva_so``.
   * - A robot with a ball joint, floating or fixed
     - Does not compile, in every kernel that declares the flag.
   * - Fixed base without a ball joint
     - Accepted, and it is the same kernel: nothing in it depends on the flag.
   * - ``grid_plant::quadratic_input_cost_kernel``
     - Accepted on every robot. The cost of an input is the same numbers in
       both conventions.
   * - A kernel whose template has no ``MUJOCO_OUTPUT``
     - A third argument is a compile error. ``f_ext_gradient``,
       ``f_ext_gradient_dq``, ``inverse_dynamics_regressor_gradient``,
       ``forward_dynamics_armature_gradient`` and the multi-target kernels
       are ``*_kernel<T, RESOURCE_TIER>``. ``xfrc_to_link_wrench_kernel``, the
       ``world_wrench_*`` kernels and the joint-barrier kernels are
       ``*_kernel<T>``.

The ``static_assert`` is the first statement of the kernel and names it. A
launch that passes ``false``, or leaves the flag out, compiles as before.
``init_grid_kernel_attrs`` registers the MuJoCo kernels that convert on the
robot and no other. ``init_grid_kernel_attr_<algorithm>_mjx`` exists for
every algorithm with a MuJoCo kernel on some robot, and asking for one that
this robot does not have is the same compile error.

.. note::

   Through 0.7.7, and in the first 0.7.8 development builds, the kernels of
   the second row and the kernels of a robot with a ball joint compiled with
   ``true``. Most were the Pinocchio kernel under another name, and with a
   ball joint a kernel reordered the quaternion of the root only.

.. _memory-hierarchy-shared-versus-global-spills-and-l2-pinning:

Shared memory, global memory and spills
---------------------------------------

An inner's working set holds inputs and outputs, which the caller places, and
scratch. Scratch lives in shared memory (fast and scarce: about 48 KB by
default and about 100 KB opt-in per block on sm_120) or in the global
workspace ``d_workspace`` (device memory, abundant and slower). A spill moves
a scratch buffer from shared memory to ``d_workspace``.

The inner decides the placement of each spillable buffer from a compile-time
placement parameter. The caller sizes both arenas from the exposed constants,
passes both pointers and passes the placement. All parameters default to
shared memory.

.. list-table:: Inner placement parameters
   :header-rows: 1
   :widths: 26 24 50

   * - Inner
     - Placement parameter
     - Buffer it places
   * - ``minv_inner``
     - ``bool F_IN_SMEM``
     - the 6·NV² articulated-body F region
   * - ``forward_dynamics_inner``
     - ``bool MINV_F_IN_SMEM``
     - the internal Minv F region
   * - ``aba_inner``
     - ``bool TEMP_IN_SMEM``
     - the recursion scratch band
   * - ``end_effector_pose_gradient_inner``
     - ``bool TEMP_IN_SMEM``
     - the double-buffered kinematic-chain workspace
   * - ``fdsva_so_contract``
     - ``bool SCRATCH_IN_SMEM``
     - the 4·NV³ contraction scratch
   * - ``integrator_inner``
     - ``bool MINV_F_IN_SMEM``
     - the forward-dynamics inner's Minv F region (value path)
   * - ``integrator_gradient_kernel``
     - per-tier level
     - the ``Dqdd`` block, the ``dAB`` output and the embedded
       inverse-dynamics-gradient scratch
   * - ``multi_target_position`` and ``_gradient`` kernels
     - per-tier output placement
     - at ``TIER_SHARED`` outputs are staged in static shared memory and
       copied out; at spilled tiers they are written directly to global
       memory, with per-timestep scratch in ``d_workspace``. The generated
       hosts pass ``hd_data->d_workspace``.
   * - ``*_device`` (``inverse_dynamics_gradient``,
       ``forward_dynamics_gradient``, ``idsva_so``,
       ``end_effector_pose_hessian``)
     - ``int RESOURCE_TIER``
     - the whole inner ``s_temp`` arena

Each algorithm has a fixed list of spill levels. Level 0 keeps everything in
shared memory, and each higher level moves more buffers to ``d_workspace``.
The generator maps each tier to a level per robot, from what fits that
robot's shared-memory budget. Every level computes the same numbers.

A small robot such as iiwa14 or go2 keeps every tier at level 0. Its tiers
then share one kernel body and differ only in ``__launch_bounds__``, so the
register allocation, and therefore the timing, can still differ between
tiers. For an algorithm with no spill at all, such as ``inverse_dynamics``, a
looser launch bound can make a tier slower through register pressure. A large
robot such as h1_2 maps the lower tiers to deeper levels. The generated
``*_IN_SMEM<TIER>()`` constants report the placement each tier has for the
robot you generated.

Pinning the workspace in persisting L2 cache is off by default
(``GRID_CUDA_ENABLE_L2_PERSISTING`` is ``0``). In a controlled comparison on
an RTX 5090 it never helped and slowed 17 of 51 cells, by up to 23 %. Build
with ``-DGRID_CUDA_ENABLE_L2_PERSISTING=1`` to enable it if your GPU or
workload measures otherwise. The experiment is recorded in
:ref:`the design principles <design-l2-pinning>`.

Block-wide parallelism in the inners
------------------------------------

Every parallel region of an inner is a block-stride loop::

    for (int i = threadIdx.x + threadIdx.y * blockDim.x;
         i < WORK_ITEMS;
         i += blockDim.x * blockDim.y) { ... }

The same generated routine is therefore correct at any block size, from 32
threads to 1024, including when the block size does not divide the work
evenly. The caller chooses the block size for its own kernel's occupancy
without regenerating. Each algorithm uses its natural parallel width
(tensor elements, columns per degree of freedom, 6×6 blocks per body) as the
loop bound. Where the recursion is serial, as in the breadth-first sweeps,
the parallel regions between syncs still use the whole block.

.. _suggested-thread-counts:

Suggested thread counts
~~~~~~~~~~~~~~~~~~~~~~~

The tuned ``launch_cfg`` entries are per GPU and exist only for robots the
autotuner has visited. For every other case, and for a kernel that fuses
several algorithms, the header defines ``grid::<ALGO>_SUGGESTED_THREADS`` for
each algorithm (and ``grid::TRACKING_COST_SUGGESTED_THREADS`` when the plant
preset is generated). The value is the smallest multiple of 32 that covers
the widest block-parallel compute loop reachable from the algorithm's kernel,
clamped to [32, 1024]. Copy and zero-fill loops are not counted. It does not
depend on the GPU. A fused kernel takes the maximum over the algorithms it
calls, in place of ``MAX_PERF_LEVEL_THREADS``.
``launch_cfg<GRID_ALGO_*>::THREADS`` remains the tuned value where one
exists. On iiwa14 the suggestion is 96 for inverse dynamics and 352 for its
gradient, which equals that robot's ``MAX_PERF_LEVEL_THREADS``.

Exposed sizing and placement constants
--------------------------------------

For every spillable inner the header defines three constants, shown here for
``fdsva_so``::

    // bytes to reserve in shared memory for this placement
    template <typename T, bool SCRATCH_IN_SMEM = true>
    constexpr size_t FDSVA_SO_INNER_SMEM_BYTES();

    // bytes to reserve in global memory for this placement
    template <typename T, bool SCRATCH_IN_SMEM = true>
    constexpr size_t FDSVA_SO_INNER_WORKSPACE_BYTES();

    // the placement codegen assigned to each tier, for THIS robot
    template <int TIER>
    constexpr bool FDSVA_SO_SCRATCH_IN_SMEM();

The sizes depend on the placement, not on the tier. With the scratch in
shared memory, ``FDSVA_SO_INNER_SMEM_BYTES`` is 4 nv\ :sup:`3` elements and
``FDSVA_SO_INNER_WORKSPACE_BYTES`` is zero; with the scratch in global memory
the two swap.

.. list-table:: Sizing and placement constants of the other inners
   :header-rows: 1
   :widths: 60 40

   * - Sizes
     - Placement per tier
   * - ``MINV_INNER_{SMEM,WORKSPACE}_BYTES<T, F_IN_SMEM>``
     - ``MINV_F_IN_SMEM<TIER>``
   * - ``FD_INNER_{SMEM,WORKSPACE}_BYTES<T, MINV_F_IN_SMEM>``
     - ``FD_MINV_F_IN_SMEM<TIER>``
   * - ``ABA_INNER_{SMEM,WORKSPACE}_BYTES<T, TEMP_IN_SMEM>``
     - ``ABA_TEMP_IN_SMEM<TIER>``
   * - ``EE_GRAD_INNER_{SMEM,WORKSPACE}_BYTES<T, TEMP_IN_SMEM>``
     - ``EE_GRAD_TEMP_IN_SMEM<TIER>``
   * - ``FORWARD_DYNAMICS_GRADIENT_DEVICE_INLINE_``,
       ``INVERSE_DYNAMICS_GRADIENT_DEVICE_INLINE_``,
       ``END_EFFECTOR_POSE_HESSIAN_DEVICE_INLINE_``,
       ``IDSVA_SO_DEVICE_INLINE_{SMEM,WORKSPACE}_BYTES<T, TIER>``
     - keyed on the tier directly; these ``*_device`` entries place their
       scratch internally

To call an inner inline:

#. Choose a tier, and read ``<ALGO>_..._IN_SMEM<TIER>()`` for the placement
   it has on your robot.
#. Reserve ``..._INNER_SMEM_BYTES<T, placement>()`` of your block's dynamic
   shared memory for the routine's ``s_temp``.
#. Allocate once, with ``cudaMalloc``,
   ``..._INNER_WORKSPACE_BYTES<T, placement>()`` per concurrently resident
   block for ``d_workspace``. The size is zero when the placement keeps
   everything in shared memory.
#. Call ``<algo>_inner<T, placement>(..., s_temp, d_workspace, ...)``.

.. _inline-cuda-entry-points:

Inline-CUDA entry points
------------------------

A kernel does not take its template arguments in the order of its host
wrapper, and the kernels do not all take the same ones. Read the template line
of a kernel in the interface list at the top of the generated header before
you launch it yourself.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Template line
     - Kernels
   * - ``<T, RESOURCE_TIER, MUJOCO_OUTPUT>``
     - Most kernels of the dynamics and kinematics operations.
   * - ``<T, IT, RESOURCE_TIER, MUJOCO_OUTPUT>``
     - The integrator kernels. ``IT`` is the ``IntegratorType``.
   * - ``<T, RESOURCE_TIER>``
     - ``f_ext_gradient_kernel``, ``f_ext_gradient_dq_kernel`` and
       ``inverse_dynamics_regressor_gradient_kernel``.
   * - ``<T, MUJOCO_OUTPUT, RESOURCE_TIER>``
     - ``grid_plant::momentum_cost_kernel``: the flag comes first.
   * - No tier
     - The other cost kernels, the barrier, wrench, regressor and
       parameter-gradient kernels, ``plant_step_kernel``,
       ``plant_step_gradient_kernel`` and ``ee_pose_fk_batched_kernel``.

The following device
functions take the tier or a placement and a caller-provided
``T *d_workspace``. Their full argument lists are in the same interface list.
Where a function takes both, ``d_f_ext`` precedes ``gravity``.

* ``fdsva_so_contract<T, SCRATCH_IN_SMEM>``. The 4·nv³ scratch is in
  ``s_temp`` or in ``d_workspace``.
* ``forward_dynamics_gradient_device<T, SCRATCH_IN_SMEM, USE_DA_DF_SPILL>`` and
  ``inverse_dynamics_gradient_device<T, SCRATCH_IN_SMEM, USE_DA_DF_SPILL>``.
  The whole ``s_temp`` arena follows ``SCRATCH_IN_SMEM``. ``USE_DA_DF_SPILL``
  moves only the acceleration and force derivative bands, to ``d_temp_spill``.
* ``end_effector_pose_hessian_device<T, RESOURCE_TIER>``. The part of its
  scratch that grows with ``num_ees*n²`` follows the tier. The rest stays in
  shared memory at every tier.
* ``idsva_so_device<T, RESOURCE_TIER>``. It calls the world-frame inner for a
  floating base, for any robot with a spherical joint and for a fixed base
  with ``nv >= NV_FIXED_WORLD_THRESHOLD`` (20), and the body-frame inner
  otherwise, selected at generation time (:ref:`dynamics-idsva`). The inner scratch follows the tier.

Example::

   __global__ void my_outer_kernel(...) {
       extern __shared__ unsigned char s_arena[];
       // ... slice s_arena for your own buffers ...
       T *s_grid_temp = /* slice for GRiD primitive */;

       constexpr bool in_smem = grid::FDSVA_SO_SCRATCH_IN_SMEM<grid::TIER_MINIMAL>();
       // The launch passed grid::FDSVA_SO_INNER_SMEM_BYTES<T, in_smem>() bytes of
       // dynamic shared memory for s_grid_temp (zero when the scratch is in global
       // memory) and allocated grid::FDSVA_SO_INNER_WORKSPACE_BYTES<T, in_smem>()
       // bytes of workspace (4 * NV^3 * sizeof(T) in that case).

       grid::fdsva_so_contract<T, in_smem>(
           s_df2, s_idsva_so, s_Minv, s_df_du, s_XImats, s_topology_helpers,
           /* s_temp */ s_grid_temp,   // unused when in_smem is false
           /* d_workspace */ workspace, // global mem
           gravity);
   }

Design rationale
----------------

The reasons for this design, the rules a new inner must follow, the entry
points from the Python handle down to the device routine, and the diagnostic
tools that measure the tiers are on :doc:`../../contributing/design_principles`.
