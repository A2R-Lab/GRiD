Benchmarks
==========

The benchmark harness under
`test/benchmarks/ <https://github.com/A2R-Lab/GRiD/tree/main/test/benchmarks>`_
times GRiD against CPU and GPU baselines (Pinocchio, MJX, Frax, BARD) and
against earlier GRiD configurations. BARD is timed on both torch CPU and
CUDA and contributes ``bard_cpu`` and ``bard_gpu`` columns. The audited
release numbers are on the :doc:`release measurements
<../release_measurements>`. The numbers on this page are development
measurements on one RTX 5090 (sm_120). Some use different timing boundaries
from the release collection, so do not quote their ratios as headline
results.

Quick start
-----------

The full multi-baseline sweep:

.. code-block:: shell

   .venv/bin/python test/benchmarks/run_benchmarks.py

One GRiD cell, with one translation unit, executable and process per
algorithm:

.. code-block:: shell

   .venv/bin/python test/benchmarks/per_algo_bench.py --robot iiwa14 --base fixed

A multi-version sweep that writes the markdown report:

.. code-block:: shell

   .venv/bin/python test/benchmarks/run_multi_version.py \
       --columns glass --robots iiwa14 go2 g1 --bases fixed floating \
       --single-call-iters 50000 --batch-iters 500 \
       --output-dir test/benchmarks/results/comparison_<tag> \
       --report test/benchmarks/benchmark_multi_version_<tag>.md

``test/benchmarks/results/`` is the local benchmark archive and is not
tracked; any output directory works. The full sweep takes about 1.5 hours on
an RTX 5090. Setup of the baselines is in `test/benchmarks/README.md
<https://github.com/A2R-Lab/GRiD/blob/main/test/benchmarks/README.md>`_.

Algorithms measured
-------------------

The report has 13 rows per cell.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Row
     - Operation
   * - ``inverse_dynamics``
     - inverse dynamics (RNEA)
   * - ``minv``
     - direct mass-matrix inverse
   * - ``forward_dynamics``
     - forward dynamics as ``Minv·(τ − c)``
   * - ``aba``
     - articulated body algorithm
   * - ``crba``
     - mass matrix
   * - ``inverse_dynamics_gradient``, ``forward_dynamics_gradient``
     - derivatives with respect to ``(q, qd)``
   * - ``end_effector_pose``, ``end_effector_pose_gradient``,
       ``end_effector_pose_hessian``
     - pose, Jacobian and Hessian
   * - ``idsva_so``, ``idsva_so_body_frame``, ``idsva_so_world_frame``,
       ``fdsva_so``
     - second order; three rows

The ``idsva_so`` row reports the variant the generator selected for that
cell: world-frame for a floating base, for any robot with a spherical joint
and for a fixed base with ``nv >= NV_FIXED_WORLD_THRESHOLD`` (20), body-frame
otherwise (see :ref:`dynamics-idsva`). The standalone variant that is the same
kernel as the dispatcher's selection is not timed twice, so the four
second-order algorithms give three rows.

The ``PER_ALGO_SPECS`` table in ``test/benchmarks/baselines/grid/run.py``
holds about 42 keys that can be timed the same way: the ``f_ext`` gradients,
``inverse_dynamics_regressor``, ``forward_dynamics_parameter_gradient``, the
energy regressors, the integrator family, ``multi_target_position`` and its
gradient, the runtime end-effector and frame-Jacobian families, the
centroidal set and the MuJoCo twins.

.. _stability-and-compile-flags:

Compile flags
~~~~~~~~~~~~~

* ``GRID_BENCH_EXTRA_NVCC_FLAGS`` adds ``nvcc`` flags to the bench build. The
  value is part of the bench's content stamp, so a change rebuilds the
  binaries.
* ``--ptxas-opt-level 2`` lowers ptxas from -O3 to -O2, for the rare case
  where ptxas itself crashes. The default is correct on sm_120; other
  architectures are untested.

Output schema
-------------

Each cell writes ``<output-dir>/<robot>_<base>_grid_<column>.json`` with
three measurements per algorithm.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Measurement
     - Boundary
   * - single-call
     - Wall time of one host-level call for one timestep. The harness
       prevents the compiler from hoisting the call out of the repetition
       loop.
   * - N=16 (compute)
     - Kernel-only time for a batch of 16, without host-device transfers.
   * - N=256 (compute)
     - Kernel-only time for a batch of 256.

Pinocchio numbers are batch times with memory, since a CPU library's results
are produced in host memory.

The three reporting layers are compute-only, C++ with transfers, and through
the Python bindings (``test/benchmarks/BENCHMARK_METHODOLOGY.md``). The
with-transfer comparison is asymmetric by construction: a CPU baseline pays
no output copy, and the GPU column carries the whole PCIe cost on top of
compute.

Pre-GLASS regression check
--------------------------

Adding ``pre_glass`` to ``--columns`` compares against the pre-GLASS
reference commit ``d2c0d18``. The harness creates a worktree at
``../GRiD-A2R-pre-glass`` (or ``$GRID_PRE_GLASS_WORKTREE``), initializes
submodules at their revisions for that commit, and runs the same cells with
that harness. The column is fixed-base only.

GPU-resident pipelines (no-transfer timing)
-------------------------------------------

The JAX and PyTorch handles can keep a control or rollout loop on the GPU.
``test/benchmarks/gpu_resident_timing.py`` times two example pairs:
``bindings/examples/jax_gpu_resident.py`` and ``torch_cuda_graphs.py`` for
iiwa14, and their ``_go2.py`` twins for floating-base go2. Run it on a quiet
GPU; results go to the local benchmark archive.

.. list-table:: RTX 5090 (sm_120); measurement date unqualified
   :header-rows: 1
   :widths: 40 60

   * - Case
     - Result
   * - JAX ``lax.scan`` rollout, resident against host round trip, iiwa14
     - 24.3×, 14.5× and 7.3× faster at batch 64, 256 and 1024 (1.5 ms
       against 36.6 ms at batch 64)
   * - Same, go2 floating (the rollout uses GRiD's ``integrator`` kernel for
       the base retraction)
     - 6.8×, 6.9× and 3.6×
   * - PyTorch CUDA graphs, replay against eager
     - Wall time 0.91 to 0.99× of eager. CPU submission cost is about 13 µs
       eager against about 1.9 µs replay (about 6.6×). Replay-only and
       copy-in variants are recorded separately.

Second-order derivatives: transfer cost
---------------------------------------

A second-order output has nv³ entries per timestep. g1's ``idsva_so`` at
N=256 is a 175.6 MB batch, so the device-to-host copy dominates the time
with transfers. On that cell the transfer was 13.2 ms of a 15.2 ms total
(87 %) with pageable host buffers, and about 80 % of a smaller total with
pinned buffers.

Every ``gridData`` host buffer is allocated with ``grid_host_alloc``
(``cudaMallocHost``). Pinned staging raised the device-to-host bandwidth on
large payloads from 13.3 to about 21 GB/s, the PCIe limit of the machine.
The other remedy is to leave the tensor on the GPU.

Staying resident (jax)
----------------------

The JAX FFI path takes device arrays and returns device arrays. Under ``jit``
or ``lax.scan`` the nv³ tensor is produced and consumed on the device. The
table gives total-batch microseconds through the JAX FFI (medians of 30
iterations after warmup, RTX 5090). *resident* is device in and device out,
*out_host* pulls outputs to the host, and *roundtrip* is NumPy in and NumPy
out.

============ ============= ==== ========== ============ =============
robot        op            B    resident   out_host     roundtrip
============ ============= ==== ========== ============ =============
iiwa14       idsva_so      16   515        643          790
iiwa14       fdsva_so      16   526        657          799
iiwa14       idsva_so      256  519        807          990
iiwa14       fdsva_so      256  529        831          997
go2          idsva_so      16   784        1081         1140
go2          fdsva_so      16   1018       1333         1474
go2          idsva_so      256  990        4783         4999
go2          fdsva_so      256  1412       4861         5137
g1           idsva_so      16   2003       3529         3801
g1           fdsva_so      16   5893       8310         8417
g1           idsva_so      256  2866       35024        34551
g1           fdsva_so      256  13949      45340        46514
============ ============= ==== ========== ============ =============


* The resident column includes a fixed dispatch cost of 0.4 to 0.5 ms per
  call. On iiwa14 the kernel takes 43 to 72 µs and the resident call 515 to
  530 µs. The cost is per call, so a call inside a jitted ``scan`` pays it
  once.
* The gap between resident and out_host is output transfer. It grows with
  nv³·B: negligible for iiwa14, about 3.8 ms for go2 ``idsva_so`` at N=256
  and about 32 ms for g1.
* For g1 ``idsva_so`` at N=256 the resident call takes 2.87 ms against
  2.38 ms for Pinocchio (CPU, 24 threads). If the consumer is on the GPU the
  resident result needs no transfer. If the result must be in host memory,
  CPU codegen is the better choice for this cell.

.. _release-figure-regeneration:

Regenerating the release figures
--------------------------------

The figures on the release measurements page and on the cover are
``stacked_core``, ``speedup_core``, ``speedup_pinocchio``,
``speedup_cpu_compute``, ``speedup_gpu_resident``,
``speedup_gpu_jax_resident``, ``speedup_gpu_full`` and ``wrappers``, each as
an SVG that the pages link and a PNG thumbnail for the cover and the README.
They are never edited by hand.

#. ``docs/release_pipeline.py`` rebuilds the report from the pinned captures
   and writes a preview.
#. ``docs/plot_release_figures.py <report> --approve`` writes the figures
   and ``manifest.json`` into ``docs/source/_static/release``.
#. ``docs/export_release_tables.py --approve`` refreshes the tables and
   audit files there.

``manifest.json`` lists every file in that directory with its hash, and
``docs/check_site.py`` refuses a site whose assets differ from it.

