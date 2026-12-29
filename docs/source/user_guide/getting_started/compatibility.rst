Compatibility and known limitations
===================================

Platforms and toolchain
-----------------------

.. include:: receipt_tiers.inc

The primary architecture is tested for every release, a minor-tier
architecture for each X.Y.0 and a major-tier architecture for each X.0.0. A
provisional contributor receipt does not add a supported platform.
``docs/RELEASING.md`` holds the policy.

* A robot library is compiled for the ``sm_XX`` of the GPU that registers it,
  or for ``cuda_arch=``. Loading it on another architecture is refused at
  context creation with an error. ``GRID_RBD_CUDA_ARCHS`` names several
  architectures for one fat binary. The model, the interfaces and the
  generated code carry over between machines; the binary does not.
* The host compiler standard is C++17 for the generator, the benchmarks and a
  numpy-only build. With the ``[torch]`` extra the standard is the one torch's
  ATen headers demand. The torch we run (2.12.0, cu128) compiles with C++17.
  The C++20 path ran under the Orin receipt (torch 2.14.0+cu130).
  ``GRID_RBD_CXX_STD`` forces the standard (:doc:`installation`).
* The ``[jax]`` and ``[torch]`` extras do not install a CUDA build of the
  framework; install that wheel yourself. A CPU-only jax is refused at handle
  construction with that hint.

What we ran
-----------

The primary receipt records |primary-tests| passing tests across
|primary-shards| fresh shards at commit |primary-sha| on |primary-date|, on
|primary-gpu| with driver |primary-driver|. Everything validated ran in fp32,
the default precision. The fp64 tier (``dtype="float64"``) is an alpha feature
outside the receipt. The :doc:`release measurements
<../../release_measurements>` page identifies the separate source revision and
hardware used for benchmarking.

The Jetson AGX Orin receipt is tied to the 0.7.0 source. It does not attest
anything added since, including armature, the planar base and the
single-precision changes of 0.7.2. It documents the architecture and does not
gate CI. The Xavier ran header-only code and has no receipt. JetPack 5 ships
CUDA 11.4 and Python 3.8. The generator and bindings need Python 3.10.
The Xavier check covered a fused iiwa14 header generated elsewhere.
Full headers can use ``__maxnreg__``, which that toolkit cannot compile.

.. list-table::
   :header-rows: 1
   :widths: 9 9 9 9 7 12 11 10 12 12

   * - GPU architecture
     - GPU
     - CUDA toolkit (nvcc)
     - Driver
     - Python
     - torch wheel
     - jax plugin
     - OS
     - What ran
     - Date
   * - sm_120 (compute capability 12.0)
     - NVIDIA GeForce RTX 5090, 32 GB
     - 13.2 (V13.2.86)
     - |primary-driver|
     - CPython 3.12.3
     - 2.12.0.dev20260408+cu128 (CUDA 12.8 runtime)
     - jax 0.10.0 with jax-cuda12-plugin 0.10.0
     - Ubuntu 24.04.5, Linux 7.0.0-43, x86-64
     - primary receipt at |primary-sha|
     - |primary-date|
   * - sm_87 (compute capability 8.7)
     - NVIDIA Jetson AGX Orin, 64 GB
     - 13.2 (V13.2.78)
     - L4T R39.2 (JetPack; driver 595.78)
     - CPython 3.12.3
     - 2.14.0+cu130 (NVIDIA Jetson build)
     - jax 0.11.1 with jax-cuda13-plugin 0.11.1 (NVIDIA Jetson build)
     - Ubuntu 24.04.4, Linux 6.8.12-1021-tegra, aarch64
     - secondary receipt ``receipts/gpu-proof-sm87.json`` at the 0.7.0
       receipt commit 607efc2: 2056 tests, 2055 passed, 1 skipped (the
       compute-sanitizer racecheck cell listed in
       ``test/gpu-proof-expected-skips-sm87.txt``), 82 shards in 24 hours
       with ``GRID_SPLIT_COMPILE_JOBS=2`` and ``GRID_RBD_BUILD_JOBS=4``;
       pinocchio 3.9.0 and mujoco 3.9.0 from PyPI aarch64 wheels
     - receipt 2026-11-01 to 2026-11-02
   * - sm_72 (compute capability 7.2)
     - NVIDIA Jetson AGX Xavier, 32 GB
     - 11.4 (V11.4.315)
     - L4T R35.3.1 (JetPack 5)
     - CPython 3.8.10 and 3.9 only; grid-rbd needs 3.10
     - not applicable
     - not applicable
     - Ubuntu 20.04, Linux 5.10.104-tegra, aarch64
     - header-only CUDA: the fused control step example, built against an
       iiwa14 header generated on the x86-64 machine, compiled with nvcc 11.4
       for sm_72 and validated fused against layered. In 0.7.6, float32
       inverse dynamics of iiwa14 agreed with the reference in six
       comparisons (worst relative error 2.7e-7). The generator, the
       bindings and the test suite do not install on this Python
     - 2026-10-16

The host compiler was g++ 13.3 on the RTX 5090 machine and on the Orin. The
0.7.7 wheel also passed the clean-install check on the RTX 5090 with jax
0.12.1, torch 2.11.0+cu128 and numpy 2.5.5.

``nvcc`` compiles the generated kernels and the per-robot library. The torch
wheel and the jax plugin carry their own CUDA runtime libraries and do not use
``nvcc``. The driver has to satisfy every runtime in the process, and
|primary-driver| does.

Untested on x86-64: a ``jax[cuda13]`` plugin, a torch wheel other than cu128,
a CUDA 12 toolkit, a host compiler other than g++ 13.3, and CPython 3.10, 3.11 or 3.13 on a GPU. The CI wheel builds
for those three Python versions and the CPU test lane on 3.10 and 3.13 run on
CPU only. The Orin receipt is the one run of ``jax-cuda13-plugin`` and a cu130
torch wheel, on aarch64.

Known limitations
-----------------

.. list-table::
   :header-rows: 1
   :widths: 18 60 22

   * - Area
     - Limit
     - Specified in
   * - Runtime contexts
     - Concurrent asynchronous calls on one context share its scratch
       buffers, so each context carries one ordered pipeline. Use one context
       per pipeline. Execution is not fully asynchronous. A torch or JAX
       backward refuses a forward that ran under a different
       ``model_version``.
     - :doc:`../python/runtime_contexts`
   * - Captured CUDA graphs (torch)
     - A graph from ``handle.capture(...)`` replays only on its context at
       the captured model epoch. A replay after a model mutation or after
       the context was closed is refused. Replays of one graph are
       serialized and ``static_out`` is overwritten by the next replay.
       Capturing a backward is unsupported. Do not mix graph replay and
       concurrent eager calls on one context.
     - :doc:`../python/runtime_contexts`
   * - Operands
     - ``1 <= B <= max_batch``, an exact last dimension, and every operand
       with the leading batch, enforced natively on the three handles.
       Configurations have width ``nq``; velocities, accelerations and
       generalized forces have width ``nv``.
     - :doc:`../../api_reference/operand_validation`,
       :doc:`../python/coordinate_conventions`
   * - Differentiation
     - First-order autograd (torch ``backward``, ``jax.grad`` and ``vjp``)
       runs the analytic gradient kernels. Higher-order differentiation
       through them is not provided; second-order tensors are values
       (``idsva_so``, ``fdsva_so``). ``*_wrt_params`` is the local
       sensitivity of the compiled model to its inertial parameters and does
       not install a new model.
     - :doc:`../python/differentiation`,
       :ref:`python-backend-interfaces`
   * - Build cost
     - A humanoid build with every algorithm is expensive. Use
       ``algorithm_list=`` and ``enable_mujoco_kernels=False`` when compile
       time or memory matters.
     - :ref:`Build times <robot-build-costs>`
   * - Launch limits
     - Some kernels on go2, g1, h1_2 and h2_plus exceed the shared memory
       available per block on an RTX 5090. The support matrix gives examples.
     - :doc:`../../api_reference/cuda_support_status`
   * - Runtime geometry
     - Runtime transform updates reach the dynamics, not the baked
       kinematics.
     - :doc:`../python/runtime_model_parameters`

Native interface stability
--------------------------

* The public generated interfaces are those documented on the reference pages
  and the CUDA pages: the kernel and ``*_device`` entry points named in
  :doc:`../../api_reference/cuda_support_status`, the ``grid::model`` metadata
  and transform helpers of :doc:`../../api_reference/model_coordinates`, the
  configuration primitives of
  :doc:`../../api_reference/integration_conventions` and the ``grid_plant``
  workspace views of :doc:`../cuda/workspace_composition`. A generated
  function absent from those pages is an implementation detail that a later
  release may rename or remove, whatever its spelling.
* During 0.x any release may change a documented public contract. A release
  that does so says so in the changelog with the migration step, as
  :doc:`migrating_to_0_7_6` does. Correctness fixes name the affected
  operations, the numerical change and any rebuild they require. No
  deprecation period, support window or response time is promised. A public
  contract never changes silently.
* Source compatibility, descriptor schema compatibility, reuse of compiled
  artifacts and tested numerical support are separate promises. A call that
  still compiles does not imply that an old prepared artifact loads: reuse is
  decided by the content, toolchain and descriptor checks described on the
  model-coordinates page, and a schema change requires one rebuild.
* The ``extern "C" grid_rbd_*`` symbols of the per-robot library are private
  to the package. Do not link against them.
* The two joint-transform helpers in ``grid::model`` are CUDA device
  functions. Host code reads the same placements through the constexpr
  ``joint`` and ``frame`` record accessors.

.. _sanitizer-diagnostics-with-jax:

Sanitizer diagnostics with JAX and PyTorch
------------------------------------------

NVIDIA Compute Sanitizer can report a CUDA API warning about selective
device-code recompilation when JAX or PyTorch first uses the GPU. Some
JAX installations also report a fabric-handle warning about IMEX channels.
We reproduced these warnings without GRiD using a JAX reduction or a
PyTorch tensor allocation.

In small float32 checks on an RTX 5090 with CUDA 13.2, NumPy passed
padded memory checking on iiwa14 and Go2. The JAX and PyTorch calls met
their numerical checks, but the sanitizer returned a nonzero status in
both processes on cold starts (exit 86). Warm repeats returned zero.
Framework memory pools can hide writes beyond an individual tensor. The checks included seven value operations
on two robots and backward passes for inverse dynamics, forward dynamics
and ABA with JAX 0.10.0 and PyTorch 2.12.0.dev20260408+cu128. Reproducing
a warning without GRiD does not establish that the checker instrumented
GRiD's kernels. These results provide numerical evidence only.

Keep the full report and check the same operation without GRiD in the
same environment. A nonzero result leaves the memory check unresolved.
Investigate any invalid access or additional diagnostic separately.
