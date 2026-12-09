.. raw:: html

   <span id="cuda-validation-and-performance-reporting"></span>

Validation and receipts
=======================

GPU correctness is recorded in a signed receipt, so that a merge can be
gated on CPU-only CI without re-running GPU tests. This page is the one
description of that system in the documentation. ``RELEASING.md`` holds the
release procedure, and ``test/TESTING_STRATEGY.md`` describes how the
equivalence tests are designed (``RBDReference`` against Pinocchio, then
generated CUDA against ``RBDReference``).

.. list-table:: Tools
   :header-rows: 1
   :widths: 30 70

   * - Tool
     - Role
   * - ``test/run_validation.py``
     - The launcher: plan, ``--execute``, commit the evidence,
       ``--finalize``. Add ``--full`` for a release receipt.
   * - ``test/run_split_suite.py``
     - The driver. It divides the ``cuda_equivalence`` and
       ``python_wrappers`` suites into bounded shards, so that one module's
       abort does not stop the rest, and it can pause and resume.
   * - ``test/run_gpu_proof.sh``
     - A thin wrapper over the driver for ad hoc runs, without the
       launcher's lock, logs and provenance checks.

All three write the receipt that ``test/gpu-proof-receipts.yaml`` assigns to
the detected GPU architecture: ``gpu-proof.json`` on the primary (sm_120),
which CI verifies, and a file under ``receipts/`` on a secondary architecture
such as a Jetson. ``make verify-all`` checks every receipt on disk.

.. _gpu-proof-signed-receipts:

What a receipt attests
----------------------

* Scope. The ``gpu_proof`` marker is applied to every ``cuda_equivalence``
  and ``python_wrappers`` item by ``test/conftest.py``. Main accepts only a
  receipt whose collection equals ``test/gpu-proof-tests.txt`` exactly (the
  policies' ``required_test_manifest``). A narrowed run, such as
  ``PYTEST_ARGS="-k go2" test/run_gpu_proof.sh``, is a local diagnostic and
  never a candidate receipt.
* Fingerprint. The receipt hashes the tracked generator, bindings,
  configuration and GPU-test sources and pins the peer submodules (GLASS,
  RBDReference, URDFParser) by gitlink. The exact list is
  ``tool.gpu_proof.fingerprint_paths`` in ``pyproject.toml``. Documentation
  and the website are outside it.
* Clean tree. The run refuses a dirty tree (``allow_dirty:false``), so the
  receipt's commit SHA identifies the code under test.
* Signature. The receipt is signed with the local SSH key. The plugin is
  ``pytest-gpu-proof``, installed at the version pinned in
  ``install/requirements-dev.txt``; CI installs the same pin.
* Precision. The receipt's tests run in fp32. The fp64 tier
  (``dtype="float64"``) is an alpha feature. Its tests carry the
  ``fp64_alpha`` marker and run in their own lane, ``make test-fp64``. One
  fp64 test stays in the receipt, the NumPy ``iiwa14`` parity test, to show
  that the double build compiles and agrees with the oracle on one robot.

CI (``.github/workflows/verify-gpu-proof.yml``) verifies the committed
receipt with no GPU and no secrets: signature (through
``github.com/{signer}.keys``), fingerprint, commit SHA, freshness and exact
test manifest. It fails when the receipt is missing or stale. A second CPU
lane runs the tests that need no GPU.

The launcher
------------

Plan without collecting tests or compiling. The ``--out`` directory holds
the run's logs and shards::

   .venv/bin/python test/run_validation.py --out validation-runs/next

Add ``--execute`` only on a clean committed candidate in a coordinated quiet
window. The launcher holds ``/tmp/a2rlab-timing.lock`` for the whole run,
records logs, validates the header-key provenance of fresh and carried
shards, verifies the merged receipt under the everyday policy, and stages
the receipt, the header manifest and the tier table that names the receipt.
Its ``awaiting-evidence-commit`` state means the recording succeeded. Commit
only those generated files, then verify the clean descendant without
rerunning any test::

   git add gpu-proof.json test/gpu-proof-header-keys.json \
       docs/source/user_guide/getting_started/receipt_tiers.inc
   git commit -m "Record GPU correctness evidence"
   .venv/bin/python test/run_validation.py --finalize validation-runs/next

Finalization rejects altered evidence, a dirty tree and source changes since
the recorded candidate. It does not commit files or start GPU work.
``--resume <split-directory>`` reuses completed shards; choose a new
``--out`` directory for the resumed launch's logs.

After a reviewed change adds, removes or renames tests, plan the manifest
with ``test/run_split_suite.py --plan-manifest test/gpu-proof-tests.txt``
and commit it before recording. The manifest diff is reviewed in the pull
request.

The two-tier receipt policy
---------------------------

The committed ``gpu-proof.json`` goes stale, and CI's verify job fails, when
a push touches a fingerprinted path. The remedy is a refreshed receipt.

.. list-table::
   :header-rows: 1
   :widths: 14 30 56

   * - Policy
     - File
     - Rule
   * - Everyday
     - ``test/gpu-proof-policy.yaml`` (``allow_carried: true``)
     - Re-run only the shards whose narrow fingerprints changed and carry
       the rest. A carried shard attests that its tests, whose files are
       unchanged, passed at an ancestor commit at most 30 days old. A
       cross-cutting generator or bindings change is not re-proven by carry.
   * - Release
     - ``test/gpu-proof-policy-release.yaml`` (``allow_carried: false``)
     - One fresh full pass at the release tip, with no carried shard. Add
       ``--full`` to the plan, the execution and any resume; it selects this
       policy at finalization. Freeze implementation and package inputs
       before the run. Installed-artifact checks complement the source
       receipt and do not replace it.

A smoke receipt cannot replace full-scope evidence under either policy.

Carry rules:

* Stale shard names are reused in the fresh partition. A deleted test module
  forces a full pass.
* The header-key replay (``test/header_key_replay.py``, records in
  ``test/gpu-proof-header-keys.json``) checks that each carried shard's
  generated headers regenerate byte for byte.
* The robot-asset gate (``codegen_neutrality.changed_robot_assets``) demotes
  the covering shards when an oracle-side robot asset changes.
* Every environment variable that shapes emission is part of the header
  cache key, so a variable such as ``GRID_ENABLE_MUJOCO_KERNELS`` cannot
  change the generated code without changing the key.

The driver and the thin wrapper
-------------------------------

.. code-block:: bash

   # everything, sharded + receipt-signed, every shard fresh (prefer
   # test/run_validation.py above for the locked, logged refresh):
   SPLIT=1 test/run_gpu_proof.sh

   # only the shards whose inputs changed vs the committed receipt:
   SPLIT=1 SPLIT_REFRESH=1 test/run_gpu_proof.sh

   # the driver directly (no receipt), e.g. wrappers only:
   .venv/bin/python test/run_split_suite.py --domains wrappers
   .venv/bin/python test/run_split_suite.py --domains wrappers,cuda --changed-only

``touch <out>/PAUSE`` stops between shards, and ``--resume <out>`` continues
without re-running completed shards. ``GRID_SPLIT_REFRESH_DRY=1`` previews
the stale and carried plan on a clean tree. ``test/run_split_suite.py
--help`` and ``CLAUDE.md`` give the full contract.

.. _targeted-checks:

For a quick targeted check, plain pytest works:

.. code-block:: bash

   .venv/bin/python -m pytest -m cuda_equivalence -q   # CUDA vs numpy oracle
   .venv/bin/python -m pytest -m python_wrappers -q    # jax/torch handles

Compile memory estimates
~~~~~~~~~~~~~~~~~~~~~~~~

The compile pool records the peak resident memory of each job's process
tree. Warm variants of one robot share a lower bound equal to that robot's
largest recorded warm-job peak, so a variant measured as a cached relink is
not later admitted as if a cold compile were as small. An unmeasured variant
keeps the conservative default when that is larger. The estimate is a
prediction, not a memory limit. An empty pool admits one job even if its
estimate exceeds the budget, so a single build must fit on the machine.

On a memory-constrained Jetson, bound both the concurrent compile jobs and
each job's compiler processes. The driver honors ``GRID_SPLIT_COMPILE_JOBS``
(for example 2) and ``GRID_RBD_BUILD_JOBS``. The launcher sets its own
profile and does not inherit those variables. Its ``--print-resources``
option reports cores, memory and pool budget without compiling, and
``--compile-slots``, ``--build-jobs`` and ``--memory-cap`` adjust the
bounded-overlap and adaptive profiles. The adaptive profile sizes itself to
the machine and, with ``--shard-jobs``, runs several GPU shards at once;
``RELEASING.md`` gives its admission rules. Check free memory and disk
before a run. A pool size that worked before is no guarantee for a cold
cache or a larger robot.

.. _cuda-artifact-cache:
.. _progress-output:

Test environment variables
--------------------------

The CUDA equivalence tests cache generated headers and compiled runners.
The header key includes robot identity, base mode, generator source hash,
target shared-memory bytes, profile or algorithm selection and the cache
schema version. The runner key adds the CUDA architecture, the ``nvcc``
version, the L2 mode, the compile flags and the runner source hash.

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Variable
     - Effect
   * - ``GRID_CUDA_CACHE_DIR=.grid_build_cache/cuda``
     - cache root
   * - ``GRID_CUDA_DISABLE_CACHE=1``
     - no header or runner reuse
   * - ``GRID_CUDA_VERBOSE_CACHE=1``
     - print cache hits and misses, also in progress output
   * - ``GRID_CUDA_ARCH=120``
     - override architecture detection
   * - ``GRID_CUDA_PROGRESS=0``
     - disable the live progress output
   * - ``GRID_CUDA_VERBOSE_PROGRESS=1``
     - progress detail per algorithm
   * - ``GRID_CUDA_SAMPLE_NAMES``
     - deterministic samples to run; ``all`` selects every one
   * - ``GRID_CUDA_RANDOM_SAMPLES=N``
     - append ``N`` seeded random samples
   * - ``GRID_CUDA_TARGET_SHARED_MEM_BYTES``
     - shared-memory target at generation time (default ``98304``)
   * - ``GRID_CUDA_ENABLE_L2_PERSISTING=1``
     - enable the persisting-L2 hint; passed to the compile as
       ``-DGRID_CUDA_ENABLE_L2_PERSISTING=<n>``
   * - ``GRID_CUDA_SECOND_ORDER_SMOKE_ROBOTS``,
       ``GRID_CUDA_SECOND_ORDER_TEST_THREADS``
     - robot set and thread count of the second-order fallback diagnostics

Sample Selection
~~~~~~~~~~~~~~~~

.. code-block:: bash

   GRID_CUDA_RANDOM_SAMPLES=0 \
   GRID_CUDA_SAMPLE_NAMES=zero,positive,negative,mixed_sign,tiny \
   .venv/bin/python -m pytest test/cuda_equivalents/test_cuda_executable_equivalence.py -q -s

The deterministic sample names are ``zero``, ``positive``, ``negative``,
``mixed_sign``, ``tiny``, ``velocity_only``, ``accel_or_torque_only``,
``near_limit``, ``floating_quat_identity``, ``floating_quat_positive`` and
``floating_quat_mixed``.

Shared-Memory And L2 Controls
-----------------------------

The generator keeps a kernel's scratch in shared memory when the arena fits
the target and selects a spill placement otherwise
(:doc:`../user_guide/cuda/resource_tier_system`). Set the target at
generation time:

.. code-block:: bash

   # More portable target; useful for testing low-shared-memory fallback paths.
   GRID_CUDA_TARGET_SHARED_MEM_BYTES=49152 grid-generate path/to/robot.urdf

   # Current default: prefer all-shared kernels up to 96 KiB.
   GRID_CUDA_TARGET_SHARED_MEM_BYTES=98304 grid-generate path/to/robot.urdf

   # Experimental only: use a larger target if the deployment GPU supports it.
   GRID_CUDA_TARGET_SHARED_MEM_BYTES=120000 grid-generate path/to/robot.urdf

``GRID_CUDA_TARGET_SHARED_MEM_BYTES=10000`` forces the fallback paths. At
run time the generated host initialization compares the request with the
device's per-block limit, including the opt-in limit, and reports a
configuration error if the request is too large.

The target is a legality and first-pass performance heuristic. It does not
model register pressure or occupancy, so on some robots a spilling placement
is faster than the all-shared one.

Register-Pressure And Tier Analysis
-----------------------------------

To choose a tier for a robot on a target GPU:

1. Generate the same robot and profile with several shared-memory targets,
   usually ``49152``, ``98304`` and optionally the device's opt-in maximum.
2. Compile with ``-Xptxas=-v`` added to the timing binary's compile command.
3. Record, per kernel, registers per thread, local memory and any spills the
   compiler reports.
4. Run the timing kernels with GPU warmup and internal repeats.
5. Prefer the fastest correct tier on that GPU. Keep the 96 KiB default for
   code that has not been tuned locally.

.. _performance-reporting:

``test/benchmarks/perf_regression_report.py`` wraps a timing command and
never fails. It records the GPU name, compute capability, CUDA version,
robot, base mode, profile, fallback tier and precision, prints a ``ptxas
summary`` when the compile emits ptxas lines, and reports min, median or
mean, max, spread and the percent change from a matching JSON baseline:

.. code-block:: bash

   .venv/bin/python test/benchmarks/perf_regression_report.py \
     --robot g1 \
     --base-mode floating \
     --profile all \
     --fallback-tier auto \
     --precision float \
     -- ./path/to/generated_timing_binary

Save a baseline only from a stable, representative GPU machine:

.. code-block:: bash

   .venv/bin/python test/benchmarks/perf_regression_report.py \
     --robot g1 --base-mode floating --profile all \
     --fallback-tier GRID_SPILL_DA_DF_OUTPUT --precision float --save \
     -- ./path/to/generated_timing_binary

The second-order forced-fallback diagnostics
(``test/cuda_equivalents/test_cuda_second_order_fallback.py``) are selected
by their markers only (``cuda_equivalence``, ``developer_only``,
``robot_smoke``):

.. code-block:: bash

   GRID_CUDA_SECOND_ORDER_SMOKE_ROBOTS=iiwa14 \
   .venv/bin/python -m pytest test/cuda_equivalents/test_cuda_second_order_fallback.py -q -s

The benchmark harness is described on :doc:`benchmarks`.

Linear Algebra Backend
----------------------

A generated header includes a GRiD-owned linear algebra adapter that vendors
the SIMT subset of `GLASS <https://github.com/A2R-Lab/GLASS>`_ (``L1/dot``,
``L2/gemv``, ``L3/gemm``) at generation time. The header has no external SDK
dependency.
