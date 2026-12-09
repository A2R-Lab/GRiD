Tuning for your GPU
===================

Per-host autotuning (recommended for production)
------------------------------------------------

For best performance on a given GPU, run the GLASS autotuner once per
host. It writes a per-host override file under
``external/GLASS/bench/tuning/<hostname>.cuh`` (the shipped table is left
untouched):

.. code-block:: shell

   cd external/GLASS
   python3 bench/autotune.py --sm AUTO

Wall time: ~10–15 minutes. Consume the override on subsequent builds
with ``-DGLASS_TUNING_TABLE_LOCAL='"external/GLASS/bench/tuning/<hostname>.cuh"'``.
See :doc:`../getting_started/installation` for details.

.. _autotune-launch-config:

Autotune launch config for your robot / GPU
-------------------------------------------

GRiD kernels are single-block and thread-count-invariant (same result
at any block size), so the optimal ``(resource_tier, threads_per_block)``
for each algorithm is a pure performance choice that depends on the
robot (DoF / topology) and the GPU. GRiD ships measured-optimal
launch configs under ``grid_assets/launch_configs/<robot>/<gpu>.json``; codegen bakes
the matching file into the generated header and the host launchers
(and therefore the python / jax / torch bindings) default their launch
config from it. With no entry for a (robot, GPU) pair, GRiD falls back to a
conservative default that is correct but slower.

To autotune a robot on a GPU and write the override:

.. code-block:: shell

   bash grid_assets/autotune_robot.sh <robot> [fixed floating]

   # examples
   bash grid_assets/autotune_robot.sh iiwa14             # fixed + floating
   bash grid_assets/autotune_robot.sh go2 floating        # floating only
   GPU_KEY=a40_sm86 bash grid_assets/autotune_robot.sh g1  # force the GPU key

This:

#. Detects the GPU (``nvidia-smi`` name + compute capability) and derives
   the GPU key ``<model>_sm<arch>`` (e.g. ``rtx5090_sm120``). If detection
   fails, set ``GPU_KEY=<model>_sm<arch>`` and re-run.
#. Runs the GRiD autotune sweep (``per_algo_bench.py --mode autotune
   --stage sweep``) for that robot + bases. The build is RAM-safe
   serial (``--compile-jobs 1``, one per-algo TU at a time) so the
   big-robot second-order TUs never OOM the box.
#. Converts the swept winners into ``grid_assets/launch_configs/<robot>/<gpu>.json`` in
   the documented schema (``gpu``, ``cuda_arch``, ``gpu_name``,
   ``autotune_N``, ``source``, ``bases``).

Then rebuild to pick it up: re-run codegen for the robot (codegen
auto-discovers the new ``launch_configs`` file) and rebuild GRiD / the
bindings as usual. The host launchers will default to the tuned
``(tier, threads)``.

.. note::

   The autotuner tunes on batch timing (``N=256`` by default; override
   with ``AUTOTUNE_N``), which is what the host launch config should optimize
   for. Single-call timing is not part of the sweep (the former
   ``--single-timing`` / ``GRID_BENCH_SINGLE_TIMING`` opt-in has been
   dropped; ``run_multi_version.py`` rejects it).

Run the sweep on a quiet GPU: timing must be isolated, so close other
GPU workloads first.

Once a good config exists, open a PR adding
``grid_assets/launch_configs/<robot>/<gpu>.json`` (one file per (robot, GPU)) so
everyone defaults to fast launches on that hardware. No code changes are
needed; codegen auto-discovers the file. See
`grid_assets/launch_configs/README.md
<https://github.com/A2R-Lab/GRiD/blob/main/grid_assets/launch_configs/README.md>`_
for the full contribution checklist (GPU model, driver / CUDA version,
robot DoF / base to include in the PR description).

Re-baking launch configs: ``refresh_launch_configs.sh``
-------------------------------------------------------

``grid_assets/refresh_launch_configs.sh`` re-bakes the live
``grid_assets/launch_configs/<robot>/<gpu>.json`` picks from an existing
tier-sweep without the day-long recompile: it harvests the latest
``tier_sweep_phased_*`` sweep in the local benchmark archive (or a
``--sweep-dir`` passed on the command line),
merges the picks, and bakes the per-robot ``bases`` (optionally
``ffi_bases`` with ``--with-ffi``), printing a ``git diff`` of
``grid_assets/launch_configs/`` at the end (it never commits).

``autotune_robot.sh`` builds a full monolithic per-tier binary, so big
robots (g1 / h2_plus) hit the ~hour second-order recompile; use it for a
robot/GPU with no prior sweep. ``refresh_launch_configs.sh`` reuses the
cached split (noSO/SO) binaries from a phased tier sweep
(``bash test/benchmarks/run_tier_sweep_phased.sh``), so re-baking after
a sweep costs no recompile at all.
