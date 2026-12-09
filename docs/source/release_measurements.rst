Release measurements
====================

This page reports one timing dataset and states the boundary of every
comparison drawn from it.

.. list-table:: Dataset
   :widths: 24 76

   * - Hardware
     - One NVIDIA RTX 5090 GPU and a 24-core Intel Core Ultra 9 285K CPU
   * - Date and commit
     - 21 October 2026, commit ``86017f9596d0d4293efe0cb7ed6979a759ed6d45``,
       one session on an otherwise idle machine
   * - Robots
     - iiwa14 (fixed base, 7 velocities), go2 (floating base, 18 velocities)
       and G1 (floating base, 35 velocities)
   * - Batch sizes
     - 16, 32, 64, 128, 256 and 1024
   * - Operations
     - RNEA, its analytical gradient and its analytical Hessian
   * - GRiD surfaces
     - CUDA C++, the C ABI (RNEA and its gradient), NumPy, JAX and PyTorch.
       Each Python surface is measured as its default call and with its
       buffers allocated once and reused.
   * - Size
     - 315 worker processes and 1,890 measurements at 300 samples per
       repeat, all passing the strict numerical checks. No numerical
       tolerance was relaxed.

The session ran the core collection, the wrapper collection, the Hessian
wrapper collection and the CPU and GPU baseline collection, in that order.
Capture hashes and per-cell provenance are kept with the tables. The
secondary-operation table keeps its earlier 30-sample captures of 27
September and 7 October 2026, with its own provenance file. Timings and
relative speedups vary across platforms.

Baseline adapters:

* Frax's floating-base model (six prepended prismatic and Euler joints,
  ``nq == nv``) is mapped to the shared quaternion fixture through the exact
  velocity map between the two coordinate systems. go2 and G1 therefore have
  Frax cells for RNEA and its gradient here, and for gravity, bias, CRBA,
  M⁻¹, forward dynamics and the end-effector pose in the secondary table.
* The end-effector pose gradient, ``d[xyz; rpy]/dv``, is matched for
  Pinocchio (both API modes), MuJoCo CPU, MJX, MuJoCo Warp and Frax through
  one analytic map from each library's world-frame Jacobian to RPY rates
  (MJX and Frax by autodiff of the pose).
* cuRobo's native CUDA RNEA was wired on the shared iiwa14 URDF and failed
  the oracle gate with 23% relative L2 error: its development URDF parser
  doubles every inertial-origin offset and discards the parsed inertia
  tensor. It has no timing row, and the audit records the attempt.

What the measurements show
--------------------------

GRiD is fastest for solvers and libraries that keep robot data on the GPU.
The advantage can also survive transfers and framework dispatch.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Comparison
     - Result
   * - Native compute-only call against the GPU baselines
     - Lower median than every evaluated GPU baseline on the matched core
       RNEA and gradient cells. Against MuJoCo Warp and MJX the ratios span
       4.3–35.8×. These are resident calls: GRiD includes native launch and
       synchronization, and the competitors also include their framework
       dispatch.
   * - GRiD JAX against MJX
     - Faster on all 36 matched RNEA and gradient cells: 1.5–4.5× for
       complete host-to-host calls and 1.7–12.1× with inputs and outputs
       resident on the GPU. Every comparison stays above 1× across the
       observed ranges of the three process means. These are measured
       ranges, not statistical confidence intervals.
   * - RNEA gradient at batch 1024 against Pinocchio codegen (CPU)
     - Compute-only, GRiD takes 30.9 µs on iiwa14 and 116.9 µs on go2
       against 76.2 µs and 414.4 µs (2.5× and 3.5×). This excludes GRiD's
       transfers and includes launch and synchronization. With transfers,
       GRiD's C++ host calls take 59.4 µs and 257.1 µs (1.3× and 1.6×), and
       these wins remain separated across the observed repeat ranges.
   * - CUDA host call, transfers included, against the Pinocchio
       codegen-mode adapter
     - Lower median in 7 of 45 core cells at batches 16–256, all 7
       separated across observed ranges, and in 5 of 9 cells at batch 1024:
       all three robots' Hessians and the iiwa14 and go2 gradients.
       Pinocchio wins many small-batch comparisons, particularly the lighter
       RNEA workload. Full GRiD JAX calls do not beat this adapter in the
       core cells.
   * - Hessian peaks
     - 2.1× including I/O (iiwa14 at batch 1024: 344.9 µs against
       Pinocchio's 717.0 µs) and 12.8× compute-only (G1 at batch 1024:
       4.56 ms against 58.41 ms). Both compare GRiD fp32 with Pinocchio's
       standard analytical fp64 Hessian, which both Pinocchio modes use;
       neither is a JAX speedup or a same-precision comparison.
   * - Wrapper cost, one cell
     - iiwa14 RNEA at batch 256, median full calls: 23.2 µs in CUDA, 24.7 µs
       through the C ABI, 26.8 µs through NumPy, 59.7 µs through PyTorch and
       265.3 µs through JAX. This is one illustrative cell. GRiD JAX
       resident calls beat MuJoCo Warp on all 18 matched RNEA cells across
       observed ranges; the host-to-host results are mixed.
   * - Allocating once
     - A default Python call allocates its output on every call. With
       buffers created once and reused, NumPy and PyTorch are faster in all
       90 measured cells, and at batch 1024 they are within 10% of the C++
       host call on the go2 and G1 gradients and Hessians (from 1% faster to
       9% slower). G1's RNEA gradient at batch 1024 takes 1.12 ms in C++,
       1.17 ms through NumPy and 1.14 ms through PyTorch, against 2.11 ms
       and 3.36 ms for their default calls. Its Hessian takes 37.3 ms,
       37.2 ms and 38.7 ms against 106.9 ms and 255.5 ms. JAX's ``to_host``
       helps on large outputs (40.8 ms against 142.4 ms on that Hessian) and
       is the default download below 256 KiB.

Figure 1: Where the time goes
-----------------------------

Larger batches amortize transfers, and host-call wins extend to analytical
Hessians on all three robots at batch 1024. The crossover depends on the
operation, batch size, robot and baseline. Pinocchio wins many small-batch
host-call comparisons, especially for RNEA; GPU execution is not the fastest
choice for every workload.

.. image:: _static/release/stacked_core.svg
   :alt: Clustered bars for RNEA, its gradient and Hessian on three robots, with separate Pinocchio API bars and gray hatched boundary increments.
   :target: _static/release/stacked_core.svg

Absolute microseconds per complete batch, on a log axis. GRiD's JAX full-call
bar is divided into its native CUDA compute-only call (green), the CUDA
transfer increment (gray diagonal hatching) and the additional JAX API
increment (gray dots on white). These are differences of measured call
times, not isolated measurements of wrapper components. The compute-only
call includes native host launch and synchronization; it is not CUDA-event
timing of a bare kernel.

GPU competitors show resident calls plus full-call increments when the
decomposition is consistent. Pinocchio's two API modes are separate bars for
RNEA and its gradient. Only its standard analytical fp64 API is shown for
the Hessian. BARD and Frax are in the tables and omitted from this figure. A
red triangle means the decomposition is unavailable and the measured
full-call total is shown without a stack. Two MJX cells, one RNEA and one
gradient, have this flag because at least one repeat's resident time
exceeded its full-call time, even though the median difference is positive.
Neither boundary is discarded or clamped.

Figure 2: Speedup against Pinocchio (CPU)
-----------------------------------------

.. image:: _static/release/speedup_pinocchio.svg
   :alt: Core-operation speedups against both Pinocchio modes, separately for CUDA compute-only and CUDA host calls including copies.
   :target: _static/release/speedup_pinocchio.svg

Ratios are baseline time divided by GRiD time; above 1× favors GRiD. The top
row excludes GRiD's host–device transfers and is therefore a different
workload boundary from Pinocchio's host-array call. The bottom row includes
them and compares host arrays in and out on both sides.

Pinocchio uses a persistent C++ thread pool with the best recorded thread
count from ``{1, 2, 4, 8, 16, 24}``, excluding counts above the batch size.
All 24 logical CPUs were available. The 24-worker ceiling is a study
setting, not a Pinocchio limit. Selected counts and all tested variants are
in the raw captures. The secondary-operation table keeps its original
eight-worker ceiling.

Transfers can reverse a compute-only advantage. For iiwa14's RNEA gradient
at batch 32, GRiD's compute-only call takes 14.8 µs against 21.3 µs for
Pinocchio codegen, and GRiD's full C++ host call takes 24.6 µs.

Figure 2b: GRiD kernel against the CPU libraries, no I/O
--------------------------------------------------------

.. image:: _static/release/speedup_cpu_compute.svg
   :alt: Core-operation speedups of GRiD's CUDA compute-only call against Pinocchio codegen, Pinocchio standard API and MuJoCo CPU host calls.
   :target: _static/release/speedup_cpu_compute.svg

The same ratios at the compute-only boundary for all three CPU baselines.
GRiD's row excludes its host–device transfers (launch and synchronization
only, data resident on the GPU). Each CPU library is its warmed host-array
call: Pinocchio through its thread pool as above, MuJoCo CPU as a per-sample
``mj_inverse`` loop in fp64. This is the view for a solver that keeps its
state on the device. Figure 2's bottom row and the homepage figure are the
host-to-host view.

Figure 3: Speedup against the GPU libraries
-------------------------------------------

.. image:: _static/release/speedup_gpu_resident.svg
   :alt: CUDA compute-only calls against GPU-library resident calls.
   :target: _static/release/speedup_gpu_resident.svg

.. image:: _static/release/speedup_gpu_jax_resident.svg
   :alt: GRiD JAX and PyTorch resident calls against GPU-library resident calls, including each framework's dispatch and synchronization.
   :target: _static/release/speedup_gpu_jax_resident.svg

.. image:: _static/release/speedup_gpu_full.svg
   :alt: Complete host-array calls through GRiD JAX and each GPU baseline.
   :target: _static/release/speedup_gpu_full.svg

.. list-table::
   :header-rows: 1
   :widths: 14 43 43

   * - Panel
     - GRiD side
     - Baseline side
   * - Top
     - native CUDA compute-only call (launch and synchronization)
     - resident API call (launch, synchronization and framework dispatch)
   * - Middle
     - resident call through JAX (top row) and PyTorch (bottom row)
     - resident API call
   * - Bottom
     - full host-to-host call through JAX
     - full host-to-host call

These boundaries answer different application questions and must not be
combined into one speedup claim.

Heatmaps show ratios of medians, not guarantees of separation across repeat
ranges. ``~`` marks a side whose run means span more than 1.5×. Colors are
clipped at 100×; printed values are the measured ratios. A missing cell
reflects adapter coverage, model mismatch or study scope, not a limit of the
library. No finite-difference or nested-autodiff Hessian was added to this
analytical-Hessian comparison.

Figure 4: Wrapper costs
-----------------------

.. image:: _static/release/wrappers.svg
   :alt: RNEA, gradient and Hessian call wall times for CUDA Device, C++ Host, NumPy, PyTorch and JAX; each Python bar is solid up to its allocate-once call with a hatched cap up to its default call.
   :target: _static/release/wrappers.svg

Bars show the measured wall time at each call boundary, in the order CUDA
Device, C++ Host, NumPy, PyTorch, JAX.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Bar
     - Boundary
   * - CUDA Device
     - Native compute-only call with resident data, including launch and
       synchronization. It is not bare device-event timing.
   * - Resident PyTorch and JAX
     - Device tensors or arrays in and out, synchronised. The gap to CUDA
       Device is that framework's dispatch.
   * - C++ Host
     - Transfers included, with prepared host buffers.
   * - Python, solid bar
     - Complete host-to-host call with allocate-once buffers: the I/O
       buffers are created once, outside the timed window, and reused.
   * - Python, hatched cap
     - The default call, which allocates its output on every call.

.. list-table:: Allocate-once call per surface
   :header-rows: 1
   :widths: 16 84

   * - Surface
     - Call
   * - NumPy
     - ``out=`` with a page-locked buffer from ``handle.pinned_empty``, for
       the gradient and Hessian. RNEA has no ``out=``, so its bar is the
       default call.
   * - PyTorch
     - Page-locked host tensors for inputs and outputs with non-blocking
       copies (``pinned_host_like`` / ``copy_to_host``).
   * - JAX
     - ``grid_rbd.jax.to_host``. It uses its page-locked route only for
       arrays of at least 256 KiB and is otherwise the default download, so
       a JAX allocate-once bar is drawn only where that route was taken (23
       of 54 cells). For RNEA every JAX slot is one solid bar, because its
       outputs stay below that floor.

A short black tick marks the one cell where the default call was not the
slower of the two (JAX, go2 gradient at batch 128, by 2%).

Default and allocate-once calls use the same compiled artifact and the same
operation. NumPy and PyTorch are faster with reused buffers in every
measured cell, by 1.1–2.9× for NumPy and 1.2–6.6× for PyTorch, growing with
output size. Where the JAX page-locked route applies, the median gain is
1.3× on gradients and 2.5× on Hessians, up to 3.7×.

The C ABI is in the downloadable data and omitted from this figure. JAX full
calls vary more between repeats than the other surfaces: six of its 54
host-call cells and seven of its resident cells span more than 1.5× across
the three repeats.

The fused control step
----------------------

:doc:`user_guide/cuda/fused_cuda_control_step` fuses a computed-torque
control step for iiwa14 (a PD term, ``grid::inverse_dynamics_device`` and an
Euler step) into one kernel with one block per state, and checks it against
the same step through the generated host function. This number is not part
of the release dataset above.

.. list-table::
   :widths: 30 70

   * - Hardware and date
     - RTX 5090 (sm_120), idle GPU, 16 October 2026
   * - Configuration
     - batch 256, 128 threads per block, median of 200 cudaEvent-timed runs
   * - Fused kernel
     - 7.65 µs
   * - Layered path
     - 28.70 µs (ratio 3.75×)
   * - Agreement
     - worst relative error 3.8e-7 over the 256 states
   * - Source
     - ``test/benchmarks/timing_night.sh --stages tutorial``
       (``fused_control_step.json`` in the night's output directory);
       ``build_and_time.sh --batch 256 --repeats 200`` reproduces it

Protocol
--------

* Three independent worker-process repeats per robot, backend and operation.
  Each boundary warms for at least five calls and 1.5 seconds, then records
  300 samples for the main and wrapper figures. Reported times are medians
  of the three process means, with every repeat retained.
* CPU governors were ``performance`` on all 24 CPUs, with all CPUs available
  to the processes. Raw EPP was ``default`` under active ``intel_pstate``;
  the complete policy is captured.
* The box was reserved for serial measurement, with quiet checks between
  workers. Native CUDA, C ABI, NumPy, PyTorch, Warp and the other stable paths
  were not exempted from variability checks. Of 600 supported groups, 28
  full-call groups span more than 1.5× across process means; 21 of 240
  resident groups do so. These are marked, not selectively rerun.
* Resident means inputs already on the GPU and outputs left there, including
  synchronization and any device-side copies. Full call includes host input
  upload and output download. CUDA boundaries use the generated host functions
  through a C++ timing harness.
* fp32 arithmetic except marked ``*`` cells: Pinocchio analytical Hessians
  and MuJoCo CPU in this core study. Secondary tables also include fp64
  Pinocchio end-effector pose and pose gradient. Every JAX cell (GRiD, MJX,
  Frax) runs with ``jax_default_matmul_precision="highest"``: TF32 matmuls,
  JAX's GPU default, miss the oracle gate at the 1e-3 level on Frax's
  matmul-based dynamics. Input precision is recorded separately.
* Identical seeded states, normalized quaternions, URDF hashes and input-value
  hashes are used across backends. Every timed cell is checked before and
  after timing against RBDReference's Pinocchio-backed fp64 oracle, plus
  repeatability and boundary agreement (entrywise ``rtol=2e-4, atol=1e-3``).
  This is a separate reference path, not an independent library when checking
  Pinocchio itself. All 1,800 measurements pass the strict checks.
* Allocate-once calls set up their buffers once per batch size, before the
  warm-up, and never inside the timed window. Their validation outputs are
  copied out of the reused buffers, so the before/after oracle checks compare
  snapshots and not two views of one buffer.

Downloads and reproduction
--------------------------

* `Browse both complete tables <_static/release/tables.html>`_.
* :download:`Core and wrapper CSV <_static/release/table.csv>`:
  792 planned cells, including 600 validated and 192 explicit N/A cells.
* :download:`Secondary-operation CSV <_static/release/secondary_table.csv>`:
  the remaining operations, retained from the earlier 30-sample collection.
  This is a separate population, not mixed with 300-sample core comparisons.
* :download:`Decomposition CSV <_static/release/decomposition.csv>`;
  :download:`observed comparison ranges <_static/release/comparisons.json>`.
* :download:`Audit summary <_static/release/audit.json>`,
  :download:`figure manifest <_static/release/manifest.json>`, and
  :download:`secondary provenance <_static/release/secondary_provenance.json>`.

Every table row includes status, reason, dtype, times, run ranges and
numerical error information. No unavailable result is treated as zero.

.. list-table:: Status values
   :header-rows: 1
   :widths: 24 76

   * - Status
     - Meaning
   * - ``adapter_pending``
     - Our adapter is not wired. Frax's floating-base gradients are in this
       state: its autodiff Jacobian is taken on its Euler base coordinates,
       and the transport of a full dynamics Jacobian to the shared tangent is
       not implemented.
   * - ``excluded_method``
     - Outside the analytical study.
   * - ``not_applicable``
     - NumPy's allocate-once RNEA, which has no ``out=``.
   * - ``validation_failed``
     - The output missed the oracle gate and the cell was not timed: one Frax
       M⁻¹ cell on G1 at batch 64, with relative L2 error 1.1e-3 against the
       0.1% warning bound its other batches meet.

Secondary fp32 forward-dynamics-family cells may carry ``accuracy_warning``:
they exceed the strict entrywise gate while every output block remains within
0.1% relative L2 error under the explicitly accepted policy. Componentwise
relative errors can be percent-level or larger near zero. Those measurements
retain their error metrics and are not labeled strict passes.

From the repository root, plan without launching GPU work:

.. code-block:: shell

   .venv/bin/python -m test.benchmarks.release.collect --stage core --iterations 300
   .venv/bin/python -m test.benchmarks.release.collect --stage wrappers --iterations 300
   .venv/bin/python -m test.benchmarks.release.report <matched-capture> --output <report>
   .venv/bin/python docs/release_pipeline.py --output <new-review-directory>

Add ``--execute --output <fresh-capture>`` only in a coordinated quiet window.
Raw captures remain in the local benchmark archive (not tracked); published
assets contain their hashes and provenance.

Regenerating the figures
~~~~~~~~~~~~~~~~~~~~~~~~

The figures are regenerated only by ``docs/plot_release_figures.py`` from a
reviewed report directory and are never edited by hand. The procedure is on
:ref:`the benchmarks page <release-figure-regeneration>`.

Measurement scope
-----------------

* One desktop CPU/GPU system and three robots do not establish performance on
  every robot or on Jetson. Some JAX, MJX and Pinocchio cells remain variable;
  these measurements do not establish a root cause.
* Core Pinocchio candidate thread counts extend to 24; secondary operations
  retain the original eight-worker cap. Neither establishes optimal CPU
  threading. Its fp64 Hessians are a precision exception, not
  an equal-precision comparison with GRiD's fp32 Hessians.
* Boundary increments do not separately identify framework dispatch, staging,
  or large-output costs.
* This dataset does not measure collision performance.
