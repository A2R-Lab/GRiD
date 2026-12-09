How do I…?
==========

For a first result, see :doc:`user_guide/getting_started/first_result`. For
collisions, :ref:`inspect the downloadable go2 model on CPU and run
two poses on a GPU <go2-first-run>`. For other platforms and optional
backends, see :doc:`user_guide/getting_started/installation`.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Task
     - Start here
   * - Call GRiD from Python (numpy / JAX / torch)
     - ``grid_rbd.load_robot("robot.urdf", backend=...)``: one call, no name
       needed. Guided tour: :doc:`user_guide/python/robot_handle`;
       API: :doc:`api_reference/grid_rbd`; GPU-resident lifecycle notes
       (stay on device, CUDA graphs, zero-copy interop):
       ``bindings/examples/AGENT_INTEGRATION_GUIDE.md``.
   * - Generate CUDA for a new robot
     - ``grid-generate path/to/robot.urdf [-f]`` (ten sample URDFs in
       ``grid_assets/robots/``); walkthrough:
       :doc:`user_guide/cuda/codegen`.
   * - Make a big (humanoid) robot build fit in RAM or finish faster
     - :doc:`user_guide/getting_started/building_and_caching`: subset the build
       with ``algorithm_list=`` and/or skip the mjx twins with
       ``enable_mujoco_kernels=False`` (also ``grid-generate
       --algorithm-list ... --no-mujoco-kernels``).
   * - Use my own top-level GLASS instead of the copy vendored in grid.cuh
     - ``gen_all_code(..., vendor_glass=False)``: the header ``#include``\ s
       ``glass.cuh`` from your include path (``-I<GLASS root>``) and aliases
       ``grid::glass`` to ``::glass``, one GLASS per translation unit. The
       default (vendored, self-contained) header is byte-identical. All
       ``*_DYNAMIC_SHARED_MEM_BYTES<T[, TIER]>()`` sizers are ``constexpr``.
   * - Label the GLASS revision when generating from a source archive (no .git)
     - ``gen_all_code(..., glass_revision="<sha>")`` or
       ``GRID_GLASS_REVISION=<sha>``: the ``// Pinned commit:`` line carries
       the bare revision, so the header is byte-identical to a git checkout's;
       a live checkout that disagrees is an error, and
       ``gen.glass_revision_source`` reports ``git`` / ``git-verified`` /
       ``supplied-unverified`` / ``unknown``. Distribution artifacts record
       their packaged pin automatically and report ``bundled``.
   * - Embed the generated header in a library or interpreter (no exit() on CUDA errors)
     - ``init_robotModel_checked`` / ``init_joint_limits_checked`` /
       ``free_robotModel_checked`` (or ``robotModel_owner<T>``):
       :doc:`user_guide/cuda/library_safe_initialization`.
   * - Add a new algorithm to GRiD
     - :doc:`contributing/adding_an_algorithm` (numpy oracle in
       ``RBDReference`` first, then the codegen emitter, then equivalence
       tests).
   * - Run / verify the test suites, or fix a red receipt-verify CI job
     - :doc:`contributing/cuda_validation`: the marker map, the
       split-suite driver, and the two-tier ``gpu-proof.json`` receipt policy
       (a red verify job after touching fingerprinted tests is expected; run
       the everyday refresh and commit the receipt).
   * - Benchmark GRiD (or compare against Pinocchio / MJX / Warp)
     - :doc:`contributing/benchmarks`.
   * - Debug a CUDA-vs-numpy mismatch or an unexplained kernel failure
     - the `debugging guide <https://github.com/A2R-Lab/GRiD/blob/main/docs/agent_debugging_guide.md>`_
       (``docs/agent_debugging_guide.md``): the catalogue of known bug
       classes (shared-memory init, output-convention errors, reduction
       nondeterminism, launch-config pitfalls, …).
   * - Get MuJoCo/mjx-convention inputs and outputs
     - ``handle.mujoco.<method>(...)`` (per-call, thread-safe) or
       ``output_convention="mujoco"``: values and derivative/second-order
       surfaces, floating base; see the conventions section of
       :doc:`user_guide/python/robot_handle`.
   * - Run several pipelines on one GPU without them sharing scratch
     - ``handle.context()`` (numpy, jax and torch handles alike) opens an
       isolated runtime context on the same artifact (own arena, tables,
       streams, launch overrides), closed with that handle;
       ``handle.device_profile`` says what it was fitted to. One pipeline per
       context. :doc:`user_guide/python/runtime_contexts`.
   * - Swap inertias / attach a tool at run time and keep autograd consistent
     - ``set_inertia_params`` / ``attach_tool`` / ``set_joint_dynamics`` /
       ``set_armature``
       mutate the context under an exclusive admission lock and bump
       ``handle.model_version``; a torch/JAX backward whose forward ran under
       an older version raises, so recompute the forward. Same page as above.
   * - Know what this release supports, what changed, and what it does not do
     - :doc:`user_guide/getting_started/compatibility` (platforms, contexts,
       graphs, operands, native-interface stability, differentiation, build cost).
   * - Know what shapes / dtypes / devices a call accepts (and rejects)
     - One rule set per operand class, enforced natively on every surface:
       :doc:`api_reference/operand_validation`.
   * - Understand why something recompiled (or refused to)
     - See :doc:`user_guide/getting_started/building_and_caching` for the per-robot
       cache key, :ref:`wrapper-compiler-environment` for rebuilds caused by
       ``CPATH`` and compiler flags, and :doc:`contributing/cuda_validation`
       for test caches and receipt fingerprints.
   * - See what a registration would build, or warm the cache out-of-band
     - ``grid_rbd.build_plan`` / ``grid_rbd.precompile``:
       :doc:`user_guide/getting_started/building_and_caching`.
   * - Tune kernel launch configs for my GPU
     - ``grid_assets/autotune_robot.sh --help`` (writes
       ``grid_assets/launch_configs/<robot>/<gpu>.json``, baked at codegen time,
       overlay-able at runtime via ``apply_profile_overlay``).
