Tuning for your GPU
===================

There are two tuning steps: the GLASS linear algebra table for the host, and
the launch configuration of each GRiD kernel for a robot and GPU.

Per-host autotuning (recommended for production)
------------------------------------------------

Run the GLASS autotuner once per host. It takes 10 to 15 minutes and writes
``external/GLASS/bench/tuning/<hostname>.cuh``; the shipped table is not
changed:

.. code-block:: shell

   cd external/GLASS
   python3 bench/autotune.py --sm AUTO

Use the file in later builds with
``-DGLASS_TUNING_TABLE_LOCAL='"external/GLASS/bench/tuning/<hostname>.cuh"'``
(:doc:`../getting_started/installation`).

.. _autotune-launch-config:

Autotune launch config for your robot / GPU
-------------------------------------------

A GRiD kernel gives the same result at any block size, so the resource tier
and the threads per block of each algorithm are performance choices that
depend on the robot and the GPU. Measured choices are stored in
``grid_assets/launch_configs/<robot>/<gpu>.json``. The generator bakes the
matching file into the header, and the host launchers and the Python handles
take their defaults from it. The repository has tables for one GPU, the RTX
5090 (``rtx5090_sm120``), and six robots. On another architecture the build uses
that robot's RTX 5090 table: the results are correct and the settings are not
tuned for your GPU. Missing entries use conservative settings. A handle can also load a profile at run time with ``apply_profile_overlay``.

**Checkout-only · GPU.** Run from the repository root to autotune a robot
and write the override.

.. code-block:: shell

   bash grid_assets/autotune_robot.sh <robot> [fixed floating]

   # examples
   bash grid_assets/autotune_robot.sh iiwa14             # fixed + floating
   bash grid_assets/autotune_robot.sh go2 floating        # floating only
   GPU_KEY=a40_sm86 bash grid_assets/autotune_robot.sh g1  # force the GPU key

The script:

#. Detects the GPU with ``nvidia-smi`` and derives the key
   ``<model>_sm<arch>``, for example ``rtx5090_sm120``. If detection fails,
   set ``GPU_KEY``.
#. Runs the sweep (``per_algo_bench.py --mode autotune --stage sweep``) for
   the robot and bases. It compiles one translation unit at a time
   (``--compile-jobs 1``) to bound memory.
#. Writes ``grid_assets/launch_configs/<robot>/<gpu>.json`` with the fields
   ``gpu``, ``cuda_arch``, ``gpu_name``, ``autotune_N``, ``source`` and
   ``bases``.

Regenerate the header and rebuild. For a custom model, select the table
explicitly as shown below.
The sweep times batches of ``N=256`` (override with ``AUTOTUNE_N``). Run it
on a quiet GPU.

To share a configuration, open a pull request that adds the one file. The
checklist is in `grid_assets/launch_configs/README.md
<https://github.com/A2R-Lab/GRiD/blob/main/grid_assets/launch_configs/README.md>`_.

.. _requested-and-actual-threads:

Requested and actual thread count
---------------------------------

A thread count is a request, whether it comes from ``set_threads_per_block(n)``,
a launch profile or the table baked into the build. Each compiled kernel has a
limit, ``maxThreadsPerBlock``, which follows from its launch bound and its
register use. A request above the limit is lowered to the limit at launch. This
happens without a warning, on the three Python handles and in the C++ host
wrappers, and no call reports the count that ran. It is the smaller of the
request and the limit.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Read
     - Value
   * - ``handle.threads_per_block``
     - The request set with ``set_threads_per_block``, unchanged by the limit;
       ``-1`` when none is set.
   * - ``handle.capabilities()[method]["threads"]``
     - The request baked into the build, or ``None`` without a tuned entry.
   * - ``handle.capabilities()[method]["max_threads"]``
     - The limit of the standard kernel at its baked tier, or ``None`` where it
       is not reported.

``set_threads_per_block`` replaces the count of every kernel of the handle's
context, and ``set_threads_per_block(0)`` returns to the baked counts. Every
count computes the same quantity (:ref:`repeatability`); which is fastest
depends on the kernel, the robot and the GPU. To
compare thread counts, keep the requests at or below ``max_threads``: above it
the same launch is repeated.

A kernel that you launch from your own CUDA code is not lowered. The GPU refuses
a launch above the limit (:ref:`troubleshooting-calls-and-launches`).

.. _baked-launch-profile:

The profile baked into a build
------------------------------

GRiD checks the URDF bytes against the known models before choosing a
launch table. Renaming a file preserves the match. For inline XML, use
``path.read_bytes().decode("utf-8")`` to keep the original line endings.
Even a comment or newline change disables automatic tuning. A planar base
also uses conservative settings. Check
``grid_rbd.build_plan(name, path)["code_options"]["launch_config_robot"]``
for the matched ID or ``None``.

To use your own table, install it under
``grid_assets/launch_configs/my_arm/`` in the checkout and pass
``launch_config_robot="my_arm"`` to registration or ``build_artifact``.
For the CLI use ``--launch-config-robot my_arm``. A pre-parsed robot alone
carries no source bytes. Supply ``LAUNCH_CONFIG_ROBOT="my_arm"`` to
``GRiDCodeGenerator`` to select its table explicitly.

For the Python build, the GPU profile is the one among
``grid_assets/launch_configs/<robot>/*.json`` whose name ends in
``_sm<arch>`` for the ``cuda_arch`` being built. Several profiles for one
architecture resolve to the default, else the first by name; GPU models that
share an architecture are not told apart. With no match the default profile is
baked with a one-time warning: it is correct but not that GPU's measured
optimum. The choice is part of the cache key and is recorded in ``meta.json``
as ``launch_config_gpu``.

Re-baking launch configs: ``refresh_launch_configs.sh``
-------------------------------------------------------

``grid_assets/refresh_launch_configs.sh`` rewrites the launch configurations
from an existing tier sweep without recompiling. It reads the latest
``tier_sweep_phased_*`` sweep in the local benchmark archive, or
``--sweep-dir``, merges the picks, writes the per-robot ``bases`` (and
``ffi_bases`` with ``--with-ffi``) and prints a ``git diff`` of
``grid_assets/launch_configs/``. It never commits.

``autotune_robot.sh`` builds one binary per tier, which takes about an hour
for the second-order kernels of a large robot (g1, h2_plus). Use it for a
robot and GPU with no earlier sweep. ``refresh_launch_configs.sh`` reuses the
binaries of a phased tier sweep
(``bash test/benchmarks/run_tier_sweep_phased.sh``).
