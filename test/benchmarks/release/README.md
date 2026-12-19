# GRiD release collection

## First consumer-boundary slice (schema 1)

`collect --stage consumers` is a separate, versioned contract; legacy captures
are not relabelled or combined with it. It covers inverse dynamics, forward
dynamics and end-effector pose on iiwa14 and go2, with GRiD CUDA and standard-API
Pinocchio. Both use dense, row-major fp32 project-order inputs and outputs at batches
1, 4, 16, 64, 256 and 1024. Pinocchio keeps its existing fp32 dynamics and fp64 pose
arithmetic; casts and quaternion normalization occur inside the native sample.

The **GPU dense-contract** boundary starts with device inputs and returns a ready device
result. Pinocchio includes download, readiness, conversion, CPU evaluation,
output cast and upload completion. GRiD includes copies from the common packed
device inputs into its arena, computation and the dense device result copy.
GRiD also reports a separate **GPU native-layout** boundary: inputs are already
in its native arena and its result stays there, ready on return. Staging, dense
output packing and validation downloads are outside that sample. Both layouts
are explicitly named; neither is a silent headline or substitute for the other.
CPU/GRiD ratios use only the common dense contract, never the native-layout row.
The host boundary starts and ends in host memory. Both allocate page-locked
I/O buffers once outside samples, with no pageable fallback. Existing internal
algorithm/pool allocations remain included. These measurements are synchronous
consumer-call costs, not device-event kernel timings or asynchronous throughput.
They must not be subtracted from legacy pre-staged timings as a pure copy cost.

One acceptance function checks every explicit fixture row, both outputs against
the oracle before and after sampling, the actual last timed outputs, and
inter-call and cross-boundary agreement. A strict failure is ineligible. Equal
repeat counts, every repeat's samples and mean, and the spread of repeat means
are retained in `consumer-report.json`; the report flags spread exceeding 10%
of the median repeat mean. Pinocchio is reported at one thread and at the requested
ceiling, capped by batch, as separate variants with equal repeats. There is no
tuning sweep or timing-based choice. Warning labels remain visible in
the aggregation contract; this bounded slice uses strict policy.

### Pose Hessians

Select `--robots iiwa14 go2 --operations end_effector_pose_hessian` with
`--batches 16 64 256 --backends grid_cuda cusadi2_pin cusadi2_jax`. The plain
Pinocchio worker has no matching analytical Hessian. The independent reference
uses central differences of Pinocchio pose gradients and symmetrizes them.
Every backend returns one dense C-order row shaped as (6, nv, nv). The first
axis is world xyz, roll, pitch and yaw. The last two axes differentiate the
pose along the same local tangent retraction. For floating roots its
translation includes the mixed angular and linear term. Both optional
front ends differentiate the second-order expansion at zero. The GRiD path
calls the generated compute-only function and includes its completion fence.

### Optional cuSADi2 front ends

Set `CUSADI2_PYTHON` to an interpreter with a clean editable cuSADi2 checkout at
`433b3e9f441ef3ad315e4cfb49a30a4fca811cc2`, JAX, MuJoCo and CasADi. For the
Pinocchio front end also set `PIN_CASADI_PYTHON` to an interpreter with
`pinocchio.casadi` and a compatible CasADi. Both are optional and run in separate
processes outside GRiD's Python environment. Use a clean CUDA compiler environment.
This command previews a correctness check. To run it, add `--execute` and a fresh
`--output` directory while holding the shared correctness reservation.

```bash
.venv/bin/python -m test.benchmarks.release.collect --stage consumers \
  --robots g1 --operations forward_dynamics end_effector_pose \
  --backends grid_cuda pinocchio_plain cusadi2_pin cusadi2_jax \
  --batches 256 1024 4096 16384 --correctness-only
```

The g1 pilot supports these two operations. Batches 4096 and 16384 are
exploratory. Keep both front ends separate across the whole matrix. The FP32
level kernels include any coordinate conversion in the plan. The host call
includes upload, evaluation and download. The device call takes device buffers
and waits for the result. Compare only like dense boundaries. Leave launch
settings at the shipped defaults and label any separate tuning experiment.

Every backend follows the same strict accuracy gate. A complete numerical
rejection excludes that cell, leaves the other cells available and returns
a nonzero exit code. A failed setup, abort or partial result marks that
worker's planned rows as errors and suppresses all ratios in the report.
Independent workers still run unless a timeout stops the campaign. Check
`campaign_complete`, `validation_rejected`, `repeat_status`, `repeat_reasons`
and the raw worker files. Correctness runs collect no timing samples.

| Implementation | Compiler and conversion notes for results tables |
|---|---|
| GRiD CUDA | Shipped flags from `kernel_bridge_flags`. The bridge reports actual threads for mirrored launches and requested threads for generated host calls. |
| cuSADi2 | FP32 with `-O3` and no `--use_fast_math`. See `bridge_flags`, `bridge_compiler` and `bridge_toolchains` on each row. |

Report both cuSADi2 counts. `dense_instructions` includes conversion to
the common convention. `native_instructions` counts a companion CasADi
graph with normalized inputs already in the backend's convention. Both
keep the same output dimensions and derivative order. The count difference
measures symbolic instructions only. A permutation can be free in this
count while affecting memory access on the GPU. Neither count measures
elapsed conversion time.


Dry planning (no build, GPU use or timing):

```bash
.venv/bin/python -m test.benchmarks.release.collect --stage consumers
```

After explicit GPU approval and a booked correctness window, this smoke performs
no timing samples and is never comparison or release evidence:

```bash
.venv/bin/python -m test.benchmarks.release.collect --stage consumers \
  --correctness-only --batches 1 4 --cpu-threads 2 \
  --execute --output /tmp/grid-consumer-correctness-NEW
```

Timing needs separate approval and an isolated window. A new `--output` directory
is required. `--repeats 3` is the default across backends. Bridge
identities include compiler-resolved header dependencies, flags and compiler.
Runtime fixture hashes remain in the validation/contract metadata and do not
invalidate compiled code. Batches through 4096 share the largest capacity
requested in that range. Batch 16384 has its own worker group on every
backend. Use each job's `batches` in the plan to identify its rows.
GRiD registers the requested operation and reads the workspace size from
the bridge arena. Reading the wrapper device profile here would allocate
a second arena that the consumer never uses.
The CUDA toolkit follows `find_nvcc()` and the host compiler honors `CXX`.
The worker defaults to 100 iterations, matching the core stage. No receipt cache
or correctness evidence is reused by this stage.

The legacy `clamp_threads` attribute-query failure now uses `gpuAssert`: this
aborts under the default generated error policy, or records a sticky error under
`GRID_GPUERRCHK_NO_EXIT`. Either behavior fails the worker instead of clearing
and ignoring a CUDA error. The consumer bridge enqueues the same generated kernel
and resource tier directly: the legacy host wrapper fences internally, which would
add an extra fence here. Registration, shared-memory checks and the kernel thread
limit are checked during setup; the actual thread count is recorded. The dense
GPU callback completes after its output copy, and the native-layout callback
after computation; each has one explicit device fence. The common driver adds
no duplicate fence. Legacy host-call paths retain their existing behavior.

Forward dynamics, and any operation added after it, does not mirror the launch. It
calls GRiD's generated compute-only host function, so the launch, the workspace and
the completion fence are the generator's. That fence is inside every call, so the
bridge adds none on the native layout: the sample has the function's fence alone. The
dense sample has the function's fence before the output copy and the bridge's after
it. `consumer_completion.h` holds this rule and a CPU test traces all three cases.
The capture records which launch a cell used (`consumer_launch`). For a mirrored
launch it records the block size launched (`consumer_threads_used`); for a host call
only the size requested (`consumer_threads_requested`), because the generated function
applies its own clamp. Inverse dynamics and pose keep the single mirrored launch, and
their native-layout time must agree with the legacy `grid_kernel_time` resident time
of the same cell within the repeat spread.

## Existing collector stages

This validation-gated collector supplies the release figures. It
does not reuse historical timing values or the old drivers' unmatched `with_mem`
measurements. Collision work is excluded. Nothing here changes
GPU/CPU clocks, deploys website data, or approves a performance claim.

[BUG_TRIAGE.md](BUG_TRIAGE.md) records the fixes and retests, and
[SMOKE_STATUS.md](SMOKE_STATUS.md) the original smoke audit. The original
Pinocchio core blocker is fixed. The reviewed `fp32-fd-warnings` policy
allows the expanded FD table's bounded fp32 discrepancies to be timed and
included with explicit accuracy warnings, not strict validation-pass labels.

## Reproduce the website data

`docs/release_dataset.json` is the ordered capture recipe. Its required-baseline
check prevents a later GRiD-only addendum from dropping the completed Pinocchio
24-worker follow-up. Core Pinocchio calls choose among 1, 2, 4, 8, 16 and 24
workers, capped by batch size; secondary tables retain their original policy.
The worker count is retained per cell. It is not CPU affinity or a BLAS limit.

```bash
.venv/bin/python docs/release_pipeline.py --output <scratch-dir>
```

`--output` is a scratch directory of your choice (outside the tracked tree;
the script refuses to overwrite an existing one).

This CPU-only step verifies capture hashes and numerical statuses, rebuilds the
report, and exports figures and tables under `website-preview/`. It requires
the pinned local captures but performs no collection. Review the preview and
its audit before publication; figure and table export to tracked assets both
require an explicit `--approve`. Smoke and preparation captures are not
substitutes for the release dataset.

## Inspect or collect a new matrix

Run from the repository root, using the existing development environment:

```bash
# From the GRiD checkout
# No GPU work and no files written. Inspect the exact job matrix first.
.venv/bin/python -m test.benchmarks.release.collect --stage core

# Real numerical + timing-path smoke checks. Fresh output directory required.
.venv/bin/python -m test.benchmarks.release.collect --stage core --smoke \
  --execute --output test/benchmarks/results/release-core-smoke
.venv/bin/python -m test.benchmarks.release.collect --stage wrappers --smoke \
  --execute --output test/benchmarks/results/release-wrapper-smoke

# Export a diagnostic report, not website assets.
.venv/bin/python -m test.benchmarks.release.report \
  test/benchmarks/results/release-core-smoke \
  --output test/benchmarks/results/release-core-smoke-report
```

Open the resulting `index.html` directly, or serve its containing directory
with `python -m http.server 8011 --bind 127.0.0.1 --directory PATH_TO_REPORT`.
The website remains separate. Smoke reports are diagnostic artifacts, not
publication-ready measurements.

## Prepare now, collect later

Preparation builds/loads each implementation and exercises both available API
paths at B=16,32,64,128,256. It writes no timing samples, performs only a
finite-output check (not oracle validation), and is rejected by the
performance report exporter. It does not change GPU clocks or baseline math.

```bash
.venv/bin/python -m test.benchmarks.release.collect --stage core \
  --prepare-only --execute --output test/benchmarks/results/prepare-core
.venv/bin/python -m test.benchmarks.release.collect --stage wrappers \
  --prepare-only --execute --output test/benchmarks/results/prepare-wrappers
.venv/bin/python -m test.benchmarks.release.collect --stage table \
  --operations minv forward_dynamics forward_dynamics_gradient fdsva_so \
    end_effector_pose end_effector_pose_gradient end_effector_pose_hessian \
  --prepare-only --execute --output test/benchmarks/results/prepare-table
```

Run sequentially. The collector enables an owner-controlled persistent JAX
cache in `test/benchmarks/results/release-jax-cache` for both preparation and
later collection. GRiD's build cache, the content/toolchain-keyed Pinocchio and
native bridges in `release-build-cache`, and Warp's usual kernel cache are
reused too. Do not import executable caches from untrusted sources. Keep the
same checkout, environment, GPU, operations, and maximum batch size; changing
them may require recompilation. Preparation is optional, never an accuracy gate.

Later collection still performs process/model initialization, oracle checks,
warmups and timed repetitions. JAX tracing can recur even on an executable
cache hit. Cache misses compile before timing; preparation reduces startup work,
not the amount of statistically useful measurement. Do not delete these caches
between preparation and collection.

## Collection after reviewing smoke failures and the protocol

Omit `--smoke` to run B=16,32,64,128,256,1024, three isolated warmed repetitions,
five warmups sustained for at least `--warm-seconds` (default 1.5 s) and 30
timed samples per boundary. A displayed value is the median of the three run
means, not a pooled single-call median. Run-mean ranges are retained in the
tables; the homepage bars omit whiskers. Published core and wrapper captures
use 300 timed samples, selected explicitly with `--iterations 300`. Adjust
repetitions/iterations explicitly when needed.

The warm-up is time-based because a handful of microsecond calls never
leaves the idle clock on a GPU that cannot be clock-locked without root. This
box idles far below its sustained boost; `timeGRiD_common.h` records the
measured range. As such, every backend, CPU or GPU, is driven for the same wall
time before its samples are taken. `nvidia-smi -lgc` by the operator remains
the stronger control and is recorded in provenance when used.

```bash
.venv/bin/python -m test.benchmarks.release.collect --stage core \
  --execute --output test/benchmarks/results/release-core
.venv/bin/python -m test.benchmarks.release.collect --stage wrappers \
  --execute --output test/benchmarks/results/release-wrappers
# Deferred table work; selecting only the non-core operations avoids recollecting core ops.
.venv/bin/python -m test.benchmarks.release.collect --stage table \
  --accuracy-policy fp32-fd-warnings \
  --operations minv forward_dynamics forward_dynamics_gradient fdsva_so \
    end_effector_pose end_effector_pose_gradient end_effector_pose_hessian \
    crba nonlinear_effects generalized_gravity ccrba coriolis_matrix \
  --execute --output test/benchmarks/results/release-table
# The CPU/tensor baselines on the core operations are not in the core stage
# (PRIMARY selects the headline comparators only); collect them separately.
.venv/bin/python -m test.benchmarks.release.collect --stage table \
  --operations inverse_dynamics inverse_dynamics_gradient idsva_so \
  --backends mujoco_cpu bard frax \
  --execute --output test/benchmarks/results/release-table-core-baselines
```

The gap cells added after the published capture (the Frax floating-base
gradients, the `grid_cuda` end-effector pose gradient and the BARD end-effector
pose gradient) collect through the same path:

```bash
.venv/bin/python -m test.benchmarks.release.collect --stage table \
  --robots go2 g1 --backends frax \
  --operations inverse_dynamics_gradient forward_dynamics_gradient \
  --accuracy-policy fp32-fd-warnings \
  --execute --output test/benchmarks/results/release-gap-frax-floating-gradients
.venv/bin/python -m test.benchmarks.release.collect --stage table \
  --backends grid_cuda --operations end_effector_pose_gradient \
  --execute --output test/benchmarks/results/release-gap-grid-cuda-ee-gradient
.venv/bin/python -m test.benchmarks.release.collect --stage table \
  --backends bard --operations end_effector_pose_gradient \
  --execute --output test/benchmarks/results/release-gap-bard-ee-gradient
```

`test/benchmarks/timing_night.sh` runs these gap cells, the four collection
commands above, the fused control-step microbench and a diagnostic report as
one resumable overnight job (see `test/benchmarks/README.md`).

`--robots`, `--operations`, `--backends`, and `--batches` restrict work before
compilation, not only plotting. `--smoke --batches 16 256` exercises both endpoints
without becoming release evidence. `--timeout` is per job, including build.
Subprocesses run sequentially. Do not run other GPU experiments concurrently
during a real capture. Idle-device status and thermal/clock stability still need
human review; one `nvidia-smi` snapshot cannot certify an idle collection.

Fresh directories prevent overwriting an earlier capture. On failure, the
collector continues to record other jobs and exits nonzero. An interrupted run
can still be exported: unrecorded planned cells become `not_collected`, not zero.
There is no automatic resume; collect a narrowly selected retry in a fresh
directory and choose which version to retain. Do not merge duplicate repeats.

## Measurement contract and implementation choices

- The core plot configuration comprises GRiD CUDA compute-only, host-call and JAX
  increments; separate Pinocchio codegen and standard API bars; MuJoCo CPU,
  MuJoCo Warp and MJX where supported. Pinocchio Hessians use its standard
  analytical fp64 path, never a codegen bar. BARD and Frax remain in the detailed
  tables. The wrapper plot compares CUDA Device, C++ Host, NumPy, PyTorch and
  JAX. C ABI measurements remain in the tables, not the homepage plot.
- `grid_cuda` is GRiD's own C++ host calls. `kernel_bridge.cu` is compiled
  per robot/operation against the same `grid.cuh` the wrapper `.so` was built
  from (same nvcc flags and arch; content-keyed on the header, the bridge, the
  flags and the compiler). Its `resident` boundary is the generated
  `<op>_compute_only` host function (inputs already in the gridData arena,
  kernel launch, device sync); its full-call boundary is the generated `<op>`
  host function (H2D copies, kernel, D2H copy). The batch is one block per
  sample at the artifact's baked per-algorithm thread count (recorded). Both
  outputs, and the two boundaries against each other, must be bitwise equal to
  the NumPy wrapper's result before any timing is kept. No Python is in the loop.
  The bridge registers only the timed operation's kernels through the generated
  `init_grid_kernel_attr_<op>_checked` twin, never the header's aggregate
  `init_grid`, so one cell compiles one kernel family. The bridge also covers
  the end-effector pose Hessian. The separate dense consumer path now
  supports this operation for a single named target. A legacy host-call
  result cannot stand in for a packed consumer measurement.
- Full-call wall time includes host inputs, necessary H2D copies, evaluation,
  synchronization, and all selected outputs copied to host. Resident wall
  time includes ordinary API dispatch and synchronization. Input generation,
  oracle conversion, code generation/JIT, setup, and warmups are excluded.
- Gray hatched caps are full-call minus resident wall time from the same job.
  They are not separately measured PCIe or Python costs, even for `grid_cuda`:
  differences can also include host dispatch and timing variation. Negative differences
  are flagged for recollection, never silently clamped. C ABI/NumPy and CPU
  baselines have full-call measurements only and are unstacked.
- MuJoCo Warp is timed as a captured CUDA graph replay (its own benchmark
  path) for both boundaries after one eager call has loaded every kernel; the
  eager launch is recorded as a secondary `resident_eager` series and never
  plotted as the library's cost.
- The native timing loop calls the same C ABI and compiled artifact used by
  the wrappers, with no Python inside the loop. Its output is checked bitwise
  against the NumPy wrapper. Native output allocation is inside the timer;
  the final validation copy is outside it. Native bridge coverage currently
  includes RNEA and grad RNEA, exactly the wrapper-study operations.
- Each robot/backend/operation/repetition is a fresh process. Builds and JITs
  are not timed. Pinocchio runs on a persistent C++ pool (`release_pool.h`)
  with an independent model/data/codegen context per thread; the batch is
  split into contiguous slices, slice 0 on the calling thread. Every cell is
  timed at each candidate thread count (1, `max(1, B//16)` and the
  `--cpu-threads` ceiling, default eight) and the best run mean is the
  reported full-call time; every variant and the selected count are kept in
  the capture and the report's `threads` column. BLAS/OpenMP threads are
  pinned to one. This is still not a claim of the optimal possible CPU
  threading implementation, but no Python executor is inside the timed call.
- Full Jacobians are validated as two blocks (d/dq and d/dv) so the gross-error
  backstop cannot hide a wrong velocity block under a large position block.
- Bias (`nonlinear_effects`) and gravity are each library's inverse dynamics at
  zero acceleration (and zero velocity) in its own convention; the oracle transport
  carries the pin-frame correction ("qacc = 0" is not frame-invariant on a
  floating base). `crba` is the dense mass matrix (MJX `crb` + `full_m`,
  MuJoCo `mj_crb` + `mj_fullM`, BARD `crba`, Frax `mass_matrix`, Pinocchio
  codegen `CodeGenCRBA` / standard `crba`); Warp's dense `qM` layout is not
  validated yet. The centroidal momentum and Coriolis matrices are GRiD vs the
  standard Pinocchio API only (no codegen class, no simulator output).
- Each GRiD capture records the fitted `workspace_slots`: a value below the
  batch means the kernels grid-stride with fewer blocks in flight (still
  correct). In the dense consumer report, `workspace_by_repeat` lists repeat
  IDs and fitted slots. Read `workspace_limited` alongside each ratio. For
  example, g1 at batch 16,384 fits fewer slots on the 32 GB RTX 5090.
  Missing, invalid or differing counts prevent pooling and suppress the ratio.
  GRiD uses its shipped `-prec-div=false -prec-sqrt=false -ftz=true` options.
  The cuSADi2 bridge uses none of those flags.
- Default arithmetic is fp32. JAX matrix products use `highest` precision
  (no reduced-precision TF32 default), x64 is disabled, and BARD TF32 is disabled.
  Pinocchio codegen uses `-O3`, without `-Ofast`, and nine significant digits
  (`float::max_digits10`) when serializing fp32 constants, rather than the
  upstream six-digit default that loses model precision. Current Pinocchio analytical
  Hessian and direct FK paths use fp64; installed MuJoCo CPU uses double too.
  Those exceptions are recorded and starred in figures. Pinocchio materializes
  its output in float64 storage even for fp32 codegen; storage casts are timed.
- Pinocchio FD/grad FD are explicitly Minv/RNEA compositions, not mislabeled
  native ABA codegen. Analytical FDSVA-SO is composed from second-order RNEA
  and first-order ABA derivatives. No baseline Hessian timing uses finite
  differences or nested automatic differentiation.

## Matching and validation

`fixtures.py` resolves the curated iiwa14-fixed, go2-floating and g1-floating
URDFs. Every implemented adapter uses those exact URDFs, not a same-named
Menagerie model. Simulator import strips visual/collision geometry, preserves
fixed bodies, adds the floating root when necessary, and disables constraints,
contacts, damping, friction, armature and springs. Gravity is [0,0,-9.81].

Inputs are deterministic, bounded joint states and normalized free-base
quaternions, with nonzero velocity/acceleration/torque samples. Each worker saves
the actual fp32 arrays and both file and value hashes. MuJoCo adapters reorder
joints and transport the independent oracle into MuJoCo tangent coordinates
outside timing. Full Jacobians differentiate q in nv-dimensional tangent space
and velocity, with acceleration/torque held fixed. Four full SO tensor blocks are
materialized; no VJP/JVP substitutes. FK is one named endpoint's xyz+RPY pose,
not an all-body transform dump.

The independent numerical oracle is the Pinocchio adapter in RBDReference,
running in fp64 on the saved fp32 values. Pinocchio baseline validation therefore
checks its native/codegen bridge against the reference adapter, not an independent
library. FK coordinate derivatives in the oracle use finite differences; those
are validation-only and never timed as an analytical comparator.

The strict gate remains entrywise `atol=1e-3, rtol=2e-4`. This is not a uniform
0.02% accuracy guarantee. The default `--accuracy-policy strict` still blocks a
cell that exceeds it. Following review, `--accuracy-policy fp32-fd-warnings`
retains such cells as `accuracy_warning` for fp32 Minv, FD, grad FD and FDSVA only,
equally for all backends. A gross-error backstop requires every output block's
relative L2 error to be at most `1e-3` (0.1%); this is not an entrywise bound.
Shape/nonfinite failures, fp64 discrepancies and other operations still block.
Policy v2 applies that same rule to bounded host/resident and repeatability
differences, reflecting the diagnosed stock-MJX reduction-order variation.
Host and resident outputs are independently checked against the oracle before
and after timing; their variations are recorded separately. A close pair of
wrong outputs cannot bypass the oracle. Native C++/NumPy comparison stays exact.
These are sampled pre/post checks, not a guarantee for every timed invocation or
proof that no small state mutation exists. Captures record the policy version;
v1 captures retain their original strict variation gates when exported.
Old failed captures are not retroactively granted timings; recollect them.

Caption/table footnote:

> FP32 forward-dynamics computations can amplify rounding and cancellation,
> particularly in high-velocity cases. Selected entries show percent-level
> discrepancies from the fp64 reference; relative errors can be larger near
> zero. GPU reduction order can also cause small run-to-run differences.
> Accuracy-warning timings are retained with measured errors and entrywise
> exceedance counts, not labeled strict validation passes.

Do not describe single-digit percentages as an upper bound: the pinned G1
Hessian has about 17% relative error in one entry with reference magnitude above
0.1, and larger percentages closer to zero. Output scales/units differ, so these
are not a universal robotics application error bound or proof that every backend
discrepancy is caused solely by rounding.

## Availability is not inferred capability

`protocol.py` is the executable matrix. Planned gaps are explicit:

- Pinocchio FK pose-coordinate gradient/Hessian adapters remain pending; its
  spatial derivatives are not automatically the same as xyz+RPY derivatives.
- MuJoCo Warp dense Minv and full derivative adapters are pending. MuJoCo CPU
  derivative adapters are pending. MJX Minv adapters are pending.
- BARD has RNEA, FD, CRBA, bias and gravity adapters and the end-effector pose
  gradient as `torch.func.jacfwd` of its forward kinematics along the pin
  tangent (the fixed target joint is composed onto its parent link's frame).
  Its dynamics gradients are not wired.
- Frax covers RNEA, FD, Minv, CRBA, bias, gravity, the end-effector pose and
  its gradient on both bases, and the autodiff RNEA and FD gradients on both
  bases. Frax's free base is x/y/z plus intrinsic XYZ Euler angles; values and
  first-order gradients are transported between those coordinates and the
  shared tangent in fp64 outside the timed window (`frax_floating.py`, with the
  derivation in its module docstring). Frax second derivatives are excluded
  like every other non-analytical Hessian: the transport would need the
  Hessian of the Euler-to-tangent map and the cell would no longer be
  like-for-like.
- Nonanalytical Hessian approaches are excluded from this study, not labeled
  unsupported. Collision data and protocols remain deferred.

Use `adapter_pending`, `model_mismatch`, `excluded_method`, `validation_failed`,
`error`, or `timeout` accurately. An unwritten adapter is not evidence that a
competing library cannot support the operation.

## Artifacts, dependencies, and tests

Each capture contains `plan.json`, incremental `results.json`, job logs,
per-job JSON, input NPZs, and a completed-capture SHA-256 `manifest.json`.
Metadata includes commit/dirty diff/submodule state, collector source hashes,
package versions, CPU/GPU identity, arithmetic/thread policy, robot hashes,
and GRiD build metadata or baseline-library hashes. Raw timed samples are kept.
The report checks recorded hashes before exporting CSV/JSON/HTML/PNG/SVG.
No speedup claims or automatic website updates are generated.

The existing `.venv` supplies the optional backends. Native compilation needs
g++, GRiD needs its usual CUDA toolchain, and Pinocchio codegen needs the installed
CppADCodeGen headers/libraries. Missing dependencies are errors, not unsupported
capability claims. The first Pinocchio bridge compilation can take several
minutes and approximately 10 GB of host RAM. Its content-keyed library cache is
under the ignored `test/benchmarks/results/release-build-cache/`; JIT libraries
are keyed on the code generators and their settings (`pin_codegen_init.h`,
`timePinocchio.cpp`, the util headers, compiler flags, gcc and the Pinocchio
version: the `codegen_cache_key` in adapter metadata), URDF and base mode,
with distinct operation library names, protected by a build lock, and hashed
in the capture; a change to the dispatch code in `pin_bridge.cpp` rebuilds the
bridge only. The CUDA host-call harnesses (`kernel-<key>.so`, one per robot and
operation) live in the same cache, keyed on the artifact header. Full G1 codegen setup may take minutes
per op on the first run; repetitions reuse the compiled library but create
fresh contexts and repeat all warmups.

```bash
.venv/bin/python -m pytest test/benchmarks/test_release_collection.py \
  test/benchmarks/test_release_frax_transport.py test/benchmarks/test_release_kernel_bridge.py \
  test/benchmarks/test_release_night_script.py \
  test/benchmarks/test_timing_contracts.py test/benchmarks/test_autotune_picker.py -q
```

These CPU tests cover the matrix, bad selections, numerical gates, timer
synchronization, native ABI bridge with a fake CPU library, missing/negative
overhead, timeouts, hash checks, strict repeat aggregation, the Frax
floating-base transports (round trips and a finite-difference check of the
gradient transports against the value transports on a synthetic dynamics),
the CUDA bridge's per-algorithm registration and operation table, and the
night script's dry run. Real GPU smoke
captures are a separate requirement and are not a replacement for the final
release's full GPU validation receipt.
