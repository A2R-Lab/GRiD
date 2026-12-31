Building and caching
====================

The first use of a robot generates its code and compiles a per-robot library
(``robot.so``) with ``nvcc``. The library is stored in a persistent,
content-keyed cache, so later loads with the same inputs do not compile.
Loading and runtime initialization still take time; a load under a second is
not guaranteed.

.. _the-three-build-calls:

The build calls
---------------

Start with the URDF when the model or its build options matter. Start with
the registered name when you want the library already bound to that name.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Call
     - Does
     - Use when
   * - ``load_robot(urdf_path, ...)``
     - Builds if missing and returns a handle. The name is derived from the
       URDF bytes.
     - Loading a model from source, including with custom options.
   * - ``register_robot(name, urdf_path, ...)``
     - Builds if missing and returns a handle under a name you choose. Takes
       every build option (``dtype``, ``algorithm_list``,
       ``runtime_inertia``, ``enable_mujoco_kernels``, …).
     - You want a stable name for later lookup.
   * - ``precompile(name, urdf_path, tiers=..., backends=...)``
     - Builds and returns manifest entries, with no handle. Can build several
       option variants (``tiers``) and warm several ``backends`` in one call.
     - Warming the cache from CI, a container build or a setup script.

``backend="numpy"`` (the default), ``"jax"`` or ``"torch"`` selects the handle
type. The three share one compiled library, so ``backend=`` never forces a
recompile. ``urdf_string=`` registers from inline URDF text.

``get_robot(name)`` looks a registered robot up without reading the URDF.
``get_robot(name, urdf_path=..., **register_options)`` builds and registers
on a miss. On a hit it ignores the supplied path and build options.
For example, switching a named handle to MuJoCo coordinates changes how
you pass values but keeps the baked damping and friction. To build new
physics, use ``load_robot`` or ``register_robot`` with the source again.

.. code-block:: python

   import grid_rbd

   path = grid_rbd.example_urdf("iiwa14")
   plan = grid_rbd.build_plan("arm", path, cuda_arch=120)
   print(plan["would"], plan["stale_reasons"])
   print(plan["code_options"]["launch_config_robot"])

This CPU preview assumes an SM 120 GPU. Set the target architecture to
match your deployment. A failed build stores nothing: the exception carries the
compiler output (:doc:`troubleshooting`). ``robot.build.log`` is kept for
builds that succeed; while a build runs it is in a temporary directory that the
build notice names. Use ``list_registered()`` to inspect named builds.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``get_robot(name)`` raises
     - When
   * - ``RobotNotRegisteredError``
     - The name is absent.
   * - ``StaleRobotError``
     - The record is missing, the build has incompatible numerics, wrapper,
       framework ABI or GPU architecture, ``robot.so`` does not match its
       recorded digest, or the library and its ``meta.json`` were not built
       for the store entry they sit in or are not the build registered under
       the name. Run ``register_robot`` or ``precompile`` again with the
       original source and options.

A named lookup can load a compatible shipped cache without discovering a
compiler or SDK headers. A numerical fix can invalidate older binaries even
when their ABI still matches. This includes the small-angle fix for floating
bases and spherical joints. Rebuild all earlier registrations, including
fixed arms. For a prepared consumer, ``load_artifact`` raises
``ArtifactIncompatibleError`` until you rebuild with ``build_artifact``.
On a runtime-only machine, deploy the rebuilt cache from the build host.
While an older GRiD release still uses a store, keep a separate one for the new
release, or a copy: a rebuild points the name at a build the older release refuses.

A read-only deployment can use a snapshot without lock files or on a file
system without file locking. Switch complete snapshots between runs. Never update a deployed snapshot
in place, merge stores or restore only ``manifest.json``. A name resolves
through the active manifest and can select another robot. If the mapping
is suspect, rebuild in a fresh store from the authoritative URDF and
original options or register with ``force_rebuild=True``.
Build a separate store, stop readers, switch the whole directory and restart
the readers. Use stable paths for consumer source files and include directories
on the build host. Moving these inputs can trigger a rebuild even when the
prepared store loads successfully at its new location. Even on
a file system with locks, a named load during a rebuild can report a stale
registration. Retry after the rebuild finishes. Run cache cleanup only when
no builds are in progress.

.. _compile-on-first-use:

A first build prints one ``WARNING`` on the ``grid_rbd`` logger with the robot,
the unit count and cores, a rough expected duration and the cache location,
and a second line with the elapsed time. ``GRID_RBD_QUIET=1`` silences both.

Cache layout
------------

The cache root is ``grid_rbd.default_cache_dir()``, by default
``~/.cache/grid-rbd/``. Override it with ``GRID_RBD_CACHE_DIR`` or
``cache_dir=`` on any build call.

.. code-block:: text

   ~/.cache/grid-rbd/
   ├── manifest.json              # name -> content key (writers take manifest.lock)
   ├── bykey/<input_key>          # stage-1 pointer -> content key
   ├── objects/<unit>-<key>.o     # per-unit object cache (multi-unit build)
   └── store/<content_key>/
       ├── requests/<input_key>   # record for this build request
       ├── grid.cuh
       ├── wrapper.cu             # the fenced wrapper source of truth
       ├── wrapper_common.cuh     # + wrapper_<unit>.cu: the units nvcc compiles
       ├── robot.so
       ├── meta.json
       ├── build_inputs.json      # the build identity this entry was built under
       └── robot.build.log        # per-unit rc / seconds / cache hits, then the link

The cache uses two keys and an object cache.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Level
     - Keyed on
   * - Input key (``bykey/``)
     - SHA-256 of the URDF bytes, the canonical option dictionary, the
       ``grid-rbd`` version, the generator sources and the build identity:
       CUDA architecture, ``nvcc`` path and version, host C++ compiler, the
       content of the GLASS headers, the compile flags, the wrapper template and its unit splitter,
       the torch and jax ABI tags and the environment variables below.
   * - Content key (``store/``)
     - SHA-256 covering the ordered unit names and contents, generated
       headers, compiler driver code, flags and toolchain.
   * - Object (``objects/``)
     - One object per wrapper unit (a core unit and one per algorithm
       family), keyed on its own text, ``grid.cuh``, ``wrapper_common.cuh``,
       flags and toolchain.

An input-key pointer is honoured only when the entry's ``build_inputs.json``
matches the current build identity. A change to the unit splitter, for
example, triggers generation. If the ordered units, headers and other
content-key inputs are unchanged, the build reuses the library. See
:ref:`wrapper-compiler-environment` for changes outside the tracked inputs.

* Registering again with identical inputs is a lookup, whatever the name.
* An inline ``urdf_string=`` and the equivalent file share one library.
* Different options (``ee_joint_names``, ``dtype``, ``algorithm_list``,
  ``floating_base``, …) give separate entries that coexist.
* A home directory shared between machines keeps a separate library per GPU
  architecture and per toolchain.
* A content-key miss recompiles only the units whose inputs changed. A change
  to ``grid.cuh`` recompiles every unit.
* To use a shipped library without rebuilding, call ``get_robot(name)``.
  Registering from source checks the local build environment again.
* For loading, ship or move the complete cache to any path. ``meta.json``
  names the content key of its entry, and ``manifest.json`` the digest of the
  library registered under each name. Files copied from one entry into
  another are refused, even when they agree with each other. So is an entry
  written before the entry was recorded; registering it again links it from
  the cached objects.
* The checks find stale, damaged and copied files, not records edited by hand to
  match a replaced library. ``get_robot`` checks the library and its record and
  does not read the generated sources; ``register_robot`` does. When in doubt,
  register with ``force_rebuild=True``.

These environment variables are part of the input key (the list is
``grid_codegen/env_knobs.py``):

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Read by
     - Variables
   * - The generator
     - ``GRID_CUDA_TARGET_SHARED_MEM_BYTES``,
       ``GRID_CUDA_TARGET_LITE_SHARED_MEM_BYTES``,
       ``GRID_CUDA_SHARED_MEM_TYPE_SIZE_BYTES``, ``GRID_NO_LICM_BARRIER``,
       ``GRID_FDSVA_SO_MINV_TILE``, ``GRID_GLASS_REVISION``,
       ``GRID_ENABLE_MUJOCO_KERNELS``
   * - ``grid_rbd`` only
     - ``GRID_RBD_CXX_STD``, ``GRID_RBD_SPLIT_COMPILE``,
       ``GRID_RBD_SPLIT_COMPILE_UNITS``
   * - The compile flag list
     - ``GRID_NVCC_FP_FLAGS``, an experiment override. The identity records
       the resolved flag list (``python -m grid_codegen.nvcc_flags``).

Objects and store entries are kept forever by default.
``GRID_RBD_OBJECT_CACHE_DAYS=N`` prunes objects not built or linked from in N
days.

.. _wrapper-compiler-environment:

Compiler include paths and wrapper reuse
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some compiler settings can change what is compiled without changing any text
that GRiD can hash. The cache treats them as follows.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Setting
     - Effect on registration
   * - JAX and PyTorch build settings
     - Both keys include the enabled frameworks, include paths, C++ standard,
       ABI flags and linker arguments. For example, installing missing JAX
       headers changes the key even if the JAX version stays the same.
       If you replace SDK files in place without changing versions or flags,
       pass ``force_rebuild=True``.
   * - ``CPATH``, ``C_INCLUDE_PATH`` or ``CPLUS_INCLUDE_PATH`` defined, even
       as an empty string
     - Every unit is recompiled into a new store entry. Shared objects and
       input-key pointers are left untouched. Removing the variables restores
       normal reuse.
   * - ``NVCC_PREPEND_FLAGS``, ``NVCC_APPEND_FLAGS``
     - Their ordered values are in the keys. A repeated scalar define such as
       ``-DROWS=8`` can hit the cache. Injected include paths, response files,
       compiler-forwarding flags and unrecognized options force a fresh
       registration.
   * - ``-ccbin``, ``--compiler-bindir``, ``NVCC_CCBIN``
     - The plain selectors take precedence over ``NVCC_CCBIN``. The keys hold
       the selected host driver's path, executable bytes and first version
       line, including the C++ link driver when ``nvcc`` selects a companion.
       A driver without a readable version bypasses reuse.

If a launcher changes its backend while reporting the same version and keeping
the same executable bytes, pass ``force_rebuild=True``, which recompiles every
unit and refreshes the object cache. After a rebuild triggered by an include
variable, ``build_plan`` names the variables and ``get_robot(name)`` loads the
library already registered; the first-build notice says the same.

Garbage collection
~~~~~~~~~~~~~~~~~~

The store never overwrites. Registering a name again after a generator,
bindings or toolchain change binds it to a new entry and leaves the old one.
``python -m grid_rbd.gc_cache`` (or ``grid_rbd.gc_cache()``) reports store
entries that no name binds, dangling ``bykey`` pointers and dead staging
directories, and ``--execute`` deletes them. Nothing a name still binds is
touched. Per-unit objects are kept unless ``--objects-days N`` is passed.

.. _build-inspection-build-plan:

Inspecting a build: ``build_plan``
----------------------------------

``grid_rbd.build_plan(name, urdf_path, cuda_arch=..., **options)`` resolves a
registration as ``register_robot`` would and stops. It returns the effective
options, the build identity, the input key and whether the cache holds a valid
entry (``cached``, ``content_key``, ``stale_reasons``, ``would``). It generates
nothing, runs no ``nvcc``, opens no library and creates no CUDA context; it
needs only the URDF and a ``cuda_arch`` (or ``nvidia-smi`` to detect one). Use
it to explain an unexpected rebuild or to check a shipped cache. To compare by
hand, read the entry's ``build_inputs.json`` against
``grid_rbd._cache.build_identity(arch)``; the ``grid_rbd`` logger reports a
rejected pointer's reasons at INFO level.

In a long-lived process the GLASS content hash and the compiler versions are
memoized behind the path, modification time and size of the headers and
compiler binaries. An edit that preserves size and timestamp, or a toolchain
swapped behind an identical path, is not noticed; call
``grid_rbd._cache.refresh_build_identity()`` in those cases.

How the launch profile baked into a build is chosen is described under
:ref:`baked-launch-profile`.

.. _robot-build-costs:

Build times
-----------

.. _cold-and-warm-build-times:

The library is compiled as a core unit and one unit per algorithm family, in
parallel, and linked on the host. Wall time is bounded by the slowest family
and peak memory by the number of parallel units.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Effect
   * - ``GRID_RBD_BUILD_JOBS=N``
     - Caps the parallel units. Default ``min(8, cores, available RAM / 3
       GB)``; ``1`` is sequential.
   * - ``GRID_RBD_SPLIT_COMPILE=N``
     - Off by default. Passes ``--split-compile N`` to ``nvcc`` on the
       heaviest units: about 3x faster for that unit at about 3x its memory.
       ``GRID_RBD_SPLIT_COMPILE_UNITS`` names the units.
   * - ``GRID_RBD_CUDA_ARCHS=86,89,120``
     - Builds one library for several architectures, in addition to the one of
       ``cuda_arch=`` or the detected GPU. All of them use the launch
       configuration of that one. The list is part of both keys.

Measured for 0.5.1 on an RTX 5090 with a 24-core host:
``max_batch_size=1024``, no MuJoCo twins, one build per process into an empty
cache, 8 parallel units, machine otherwise idle. Build RAM is the drop in
system ``MemAvailable`` during the build. A warm start is a fresh process
calling ``get_robot`` and one ``forward_dynamics``.

.. list-table::
   :header-rows: 1
   :widths: 36 16 16 16 16

   * - Robot and build
     - Cold build
     - Build RAM
     - Warm start
     - Host RSS after one call
   * - iiwa14 fixed, all algorithms
     - 1 min 41 s
     - 12 GB
     - 1.2 s
     - 0.9 GB
   * - go2 floating, all algorithms
     - 2 min 8 s
     - 11 GB
     - 1.4 s
     - 1.6 GB
   * - g1 floating, all algorithms
     - 6 min 6 s
     - 14 GB
     - 2.3 s
     - 6.4 GB
   * - g1 floating, ``algorithm_list`` = fd, id, fd-gradient
     - 1 min 18 s
     - 10 GB
     - 1.3 s
     - 1.1 GB

A generator edit that leaves the emitted bytes unchanged costs 1 to 3 s of
generation and no ``nvcc``. Of a warm start, about 0.9 s is loading the
library and initializing the device tables; the first call pays the lazy
allocations and the second runs at kernel speed.

The host memory of a full build is dominated by per-algorithm workspaces,
sized by ``max_batch_size`` and allocated at initialization whether or not the
process calls those algorithms. On a device with shared memory such as a
Jetson, size ``max_batch_size`` and ``algorithm_list`` to what you run.

.. _build-cost-on-large-floating-base-robots:

Large floating-base robots
--------------------------

.. _ram-safe-big-robot-builds:

On a floating-base robot without mimic joints, skew joint axes or ball joints
GRiD emits two variants of each kernel: the standard one and a MuJoCo-convention twin
(:doc:`../python/mjx_convention`). The twins roughly double a floating-base
build and are not in the table above. The second-order twins are the largest
kernels in a humanoid build. Size of the twin's compiled code relative to the
standard kernel, on go2 floating (``nv=18``):

.. list-table::
   :header-rows: 1

   * - Kernel
     - Twin / standard
   * - ``idsva_so_world_frame``
     - 2.42x
   * - ``fdsva_so``
     - 1.41x
   * - ``inverse_dynamics_gradient``, ``forward_dynamics``, ``minv``, ``crba``
     - ~1.0x

Three choices keep a large build tractable.

1. Skip the twins when MuJoCo-convention outputs are not needed:

   .. code-block:: python

      grid_rbd.load_robot("g1.urdf", floating_base=True,
                          enable_mujoco_kernels=False)

   Fixed-base robots and robots with mimic joints (``h1_2``, for example),
   skew joint axes or ball joints never get twins, so the flag does nothing
   there. It cannot be combined with ``output_convention="mujoco"``. The
   generator warns and names this flag when it emits twins for a robot with
   ``nv >= 30``.

2. Build only the algorithms needed, with ``algorithm_list=``. The named
   algorithms and their dependencies are compiled, which cuts compile time,
   peak memory and library size. A method that was not built raises an error
   that says to add it to ``algorithm_list`` and rebuild.

   .. code-block:: python

      grid_rbd.precompile(
          "g1", "g1.urdf", floating_base=True,
          tiers=[{"algorithm_list": ["forward_dynamics",
                                     "forward_dynamics_gradient"],
                  "enable_mujoco_kernels": False}],
      )

3. Build outside the interactive session, with ``precompile`` from a script or
   a CI step (next section).

``GRID_ENABLE_MUJOCO_KERNELS=0`` makes the build without twins the default for
every ``gen_all_code`` call that does not pass the argument; an explicit
argument wins. It does not affect ``register_robot`` or ``precompile``, whose
library is cached under the option dictionary.

.. _warming-the-jax-torch-backends:

Warming the cache
-----------------

.. _non-interactive-warming-for-ci-and-scripts:

``precompile`` fills the cache without constructing a handle, and can warm each
backend's artifacts on the shared library:

.. code-block:: python

   grid_rbd.precompile("iiwa14", "iiwa.urdf",
                       backends=("numpy", "jax", "torch"))

Each backend needs its extra installed. With ``backends=["numpy"]`` and
``cuda_arch=...`` a machine with ``nvcc`` and no usable GPU, such as a CI
builder or a container build, can produce the library for the target
architecture. The ``jax`` and ``torch`` backends need the device at warm time.

**Wheel-only · GPU.** With CUDA-enabled JAX installed, warm the bundled
go2 from a script or CI job. The call is safe to repeat.

.. code-block:: shell

   python -c "import grid_rbd; grid_rbd.precompile('go2', grid_rbd.example_urdf('go2'), floating_base=True, backends=('numpy', 'jax'))"

The first ``import jax`` or ``import torch`` and the first ``jax.jit`` trace in
a process have their own one-time costs, which the cache does not remove.

.. _gpu-memory-and-the-framework-allocator-pool:

GPU memory and the framework allocator pool
-------------------------------------------

The jax and torch handles install a device pool at ``register_robot`` and
``get_robot``: GRiD's device arena is carved from one slab that the framework
allocates (a buffer from XLA's memory pool, or a tensor from torch's caching
allocator) instead of ``cudaMalloc``. XLA's default 75% preallocation can stay
on without starving GRiD's allocations. The numpy handle keeps ``cudaMalloc``
and fits its arena to the free device memory.
``GRID_WORKSPACE_TIMESTEP_SLOTS`` is honoured in both modes.
:ref:`troubleshooting-gpu-memory` explains the slots and what to do when the
arena does not fit.

What a build contains
---------------------

Use :py:meth:`~grid_rbd.RobotHandle.capabilities` to inspect a build. The JAX
and PyTorch handles have the same method with the same result.
For example, ``handle.capabilities()["world_wrench_jacobian"]["built"]``
reports whether the generated header enabled this operation. It can be
enabled by ``inverse_dynamics`` without appearing in the list of requested
algorithms. Model and coordinate restrictions still apply at call time.

``tier`` and ``threads`` describe the tuning choice recorded at build time.
Both are ``None`` for methods omitted from the build.
The actual block width can differ because of kernel limits, a runtime
override or a small-batch switch. The latter reports its active threshold
and width as ``batch_threshold`` and ``threads_small``. Installing a different
tuning table leaves the build record unchanged. A runtime overlay can
change the width only for a matching compiled tier. Missing build records
give ``None`` for the corresponding fields and disable unverified overlays.

See also
--------

* :doc:`../python/robot_handle`: the methods of the handle.
* :doc:`../../api_reference/model_coordinates`: ``nq``, ``nv``, joint IDs and
  named frames of a loaded robot, and ``describe_model`` to inspect them
  without a GPU.
* :doc:`troubleshooting`: messages, rebuilding after an upgrade and GPU memory.
