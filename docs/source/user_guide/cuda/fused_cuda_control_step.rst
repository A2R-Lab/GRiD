Fuse dynamics into your own kernel
==================================

This page builds a kernel that calls GRiD's inverse dynamics next to
application code: a computed-torque control step over a batch of joint
states, with no launch or host round trip between its stages. The same step
is then computed through the generated host function, so that the two paths
can be compared and timed. The source is
``examples/cuda/fused_control_step/``: ``fused_control_step.cu`` and
``build_and_time.sh``.

The control step
----------------

One control step for a batch of ``B`` states of a fixed-base arm has three
stages: the commanded acceleration from the desired trajectory and a PD term
on the tracking error; inverse dynamics, the torque that realises that
acceleration; and one Euler step at the commanded acceleration.

.. math::

   \ddot q_{cmd} &= \ddot q_{des} + k_p (q_{des} - q) + k_d (\dot q_{des} - \dot q) \\
   \tau &= \mathrm{ID}(q, \dot q, \ddot q_{cmd}) \\
   q_{next} &= q + \Delta t\, \dot q, \qquad \dot q_{next} = \dot q + \Delta t\, \ddot q_{cmd}

Stage 2 is GRiD's RNEA. Stages 1 and 3 are elementwise and belong to the
application. In the fused design all three run in one block on
shared-memory operands.

Generate the header
-------------------

The example needs only ``inverse_dynamics``, so it generates a header
restricted to that algorithm (``examples/cuda/gen_iiwa14_header.py``, which
``build_and_time.sh`` runs for you):

.. code-block:: python

   from URDFParser import URDFParser
   from grid_codegen import GRiDCodeGenerator

   robot = URDFParser().parse("grid_assets/robots/iiwa14.urdf", floating_base=False)
   GRiDCodeGenerator(robot, FILE_NAMESPACE="grid").gen_all_code(
       algorithm_list=["inverse_dynamics"], output_path="grid.cuh")

``grid-generate`` produces the same header outside a checkout
(:doc:`codegen`).

Write the kernel
----------------

Stages 1 and 3 are block-cooperative helpers. Each thread handles a strided
subset of the joints, as in GRiD's own kernels, so the helpers are correct
at any block size:

.. code-block:: cuda

   template <typename T>
   __device__ __forceinline__ void pd_acceleration(
       T *s_qdd_cmd, const T *s_q, const T *s_qd, const T *s_q_des,
       const T *s_qd_des, const T *s_qdd_des, const T kp, const T kd)
   {
       for (int i = threadIdx.x; i < grid::NUM_JOINTS; i += blockDim.x)
           s_qdd_cmd[i] = s_qdd_des[i] + kp * (s_q_des[i] - s_q[i]) + kd * (s_qd_des[i] - s_qd[i]);
   }

   template <typename T>
   __device__ __forceinline__ void euler_step(
       T *s_q_next, T *s_qd_next, const T *s_q, const T *s_qd, const T *s_qdd_cmd, const T dt)
   {
       for (int i = threadIdx.x; i < grid::NUM_JOINTS; i += blockDim.x) {
           s_q_next[i]  = s_q[i]  + dt * s_qd[i];
           s_qd_next[i] = s_qd[i] + dt * s_qdd_cmd[i];
       }
   }

Block ``k`` handles state ``k``, with a grid-stride loop so that the kernel
is correct when the batch exceeds the grid. The three stages run in sequence
on shared-memory vectors, separated by ``__syncthreads()``. Stage 2 is the
generated ``grid::inverse_dynamics_device<T>``. It takes shared-memory
inputs and outputs, takes its scratch from the dynamic shared-memory arena,
and returns the torques in ``s_tau``:

.. code-block:: cuda

   template <typename T>
   __global__ void fused_control_step_kernel(
       T *d_tau, T *d_q_next, T *d_qd_next,
       const T *d_q, const T *d_qd, const T *d_q_des, const T *d_qd_des, const T *d_qdd_des,
       const int B, const grid::robotModel<T> *d_robotModel,
       const T gravity, const T kp, const T kd, const T dt)
   {
       constexpr int n = grid::NUM_JOINTS;
       __shared__ T s_q[n], s_qd[n], s_q_des[n], s_qd_des[n], s_qdd_des[n];
       __shared__ T s_qdd_cmd[n], s_tau[n], s_q_next[n], s_qd_next[n];

       for (int k = blockIdx.x; k < B; k += gridDim.x) {
           for (int i = threadIdx.x; i < n; i += blockDim.x) {
               s_q[i] = d_q[k * n + i];           s_qd[i] = d_qd[k * n + i];
               s_q_des[i] = d_q_des[k * n + i];   s_qd_des[i] = d_qd_des[k * n + i];
               s_qdd_des[i] = d_qdd_des[k * n + i];
           }
           __syncthreads();

           pd_acceleration<T>(s_qdd_cmd, s_q, s_qd, s_q_des, s_qd_des, s_qdd_des, kp, kd);
           __syncthreads();

           grid::inverse_dynamics_device<T>(
               s_tau, s_q, s_qd, s_qdd_cmd, d_robotModel, /*d_f_ext=*/nullptr, gravity);
           __syncthreads();

           euler_step<T>(s_q_next, s_qd_next, s_q, s_qd, s_qdd_cmd, dt);
           __syncthreads();

           for (int i = threadIdx.x; i < n; i += blockDim.x) {
               d_tau[k * n + i] = s_tau[i];
               d_q_next[k * n + i] = s_q_next[i];
               d_qd_next[k * n + i] = s_qd_next[i];
           }
           __syncthreads();
       }
   }

The commanded acceleration ``s_qdd_cmd`` stays in shared memory. Only the
three results are written to global memory, where they remain on the device.

Initialise and launch
---------------------

The host creates the header's streams and registers the dynamic
shared-memory attribute of the one generated kernel this program launches
(for the layered path below), using the per-algorithm form described on
:doc:`codegen`. The fused kernel is not in the header, so its arena is
registered by hand with the size of the ``_device`` routine:

.. code-block:: cuda

   cudaStream_t *streams = grid::init_grid_streams<T>();
   gpuErrchk(grid::init_grid_kernel_attr_inverse_dynamics_checked<T>());
   grid::robotModel<T> *d_robotModel = grid::init_robotModel<T>();

   const size_t smem = grid::INVERSE_DYNAMICS_DEVICE_DYNAMIC_SHARED_MEM_BYTES<T>();
   gpuErrchk(cudaFuncSetAttribute(fused_control_step_kernel<T>,
       cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));

   fused_control_step_kernel<T><<<B, threads, smem>>>(
       d_tau, d_q_next, d_qd_next, d_q, d_qd, d_q_des, d_qd_des, d_qdd_des,
       B, d_robotModel, gravity, kp, kd, dt);
   gpuErrchk(cudaPeekAtLastError());

One launch covers the whole batch. ``threads`` is capped at
``grid::MAX_PERF_LEVEL_THREADS``; the example defaults to 128 and accepts
``--threads``.

The layered path
----------------

``grid::inverse_dynamics<T, USE_QDD_FLAG, USE_COMPRESSED_MEM>`` reads its
inputs from the host side of a ``gridData``, copies them to the device,
launches the generated ``inverse_dynamics_kernel``, synchronises and copies
the torques back into ``hd_data->h_c``. Stages 1 and 3 are host loops around
it:

.. code-block:: cuda

   // stage 1 on the host, packed into the host function's inputs
   for (int k = 0; k < B; ++k)
       for (int i = 0; i < n; ++i) {
           qdd_cmd[k * n + i] = qdd_des[k * n + i] + kp * (q_des[k * n + i] - q[k * n + i])
                              + kd * (qd_des[k * n + i] - qd[k * n + i]);
           hd_data->h_q_qd[k * 2 * n + i]     = q[k * n + i];
           hd_data->h_q_qd[k * 2 * n + n + i] = qd[k * n + i];
           hd_data->h_qdd[k * n + i] = qdd_cmd[k * n + i];
       }
   // stage 2: host-to-device copies, the generated kernel, device-to-host copy
   grid::inverse_dynamics<T, /*USE_QDD_FLAG=*/true, /*USE_COMPRESSED_MEM=*/true>(
       hd_data, d_robotModel, nullptr, gravity, B, dim3(B), dim3(threads), streams);
   // stage 3 on the host
   for (int e = 0; e < B * n; ++e) {
       tau[e] = hd_data->h_c[e];
       q_next[e] = q[e] + dt * qd[e];
       qd_next[e] = qd[e] + dt * qdd_cmd[e];
   }

``USE_QDD_FLAG`` selects the RNEA variant that takes an acceleration input,
and ``USE_COMPRESSED_MEM`` the ``[q | qd]`` packing of ``h_q_qd`` with the
acceleration in its own ``h_qdd`` slot. The ``gridData`` for ``B`` states
comes from ``grid::init_gridData<T>(B)`` and is released by
``grid::close_grid<T>``.

Why fusion is faster
--------------------

The layered step copies two input arrays in, launches one kernel,
synchronises after the copies, after the kernel and after the copy back, and
runs the two host loops on data that was on the device. Each of these is a
fixed cost that does not shrink with the batch. At batches of tens to
hundreds of states they dominate a 7-DoF RNEA.

The fused step has one launch and no copies. The inputs are resident, the
intermediate exists only in shared memory, and the outputs stay resident.
The ``_device`` routines take shared-memory operands for this reason: they
are called from a kernel that already holds the state.

Build, check and time
---------------------

From the repository root:

.. code-block:: shell

   bash examples/cuda/fused_control_step/build_and_time.sh --batch 256 --repeats 200

The script generates the header, compiles ``fused_control_step.cu`` with
``nvcc -arch=sm_XX`` and the flag list from ``python -m
grid_codegen.nvcc_flags``, and runs the binary. The architecture comes from
``GRID_CUDA_ARCH``, else ``nvidia-smi``, else the generator's default
(``grid_codegen/cuda_env.py``).

The binary computes the step both ways on the same deterministic batch and
compares the three outputs state by state. The process exits non-zero unless
the worst relative error is below 1e-4. Both paths run the same
single-precision RNEA, so the observed error is at the rounding level. It
then times each path as the median of ``--repeats`` cudaEvent-timed runs
after a warm-up:

.. code-block:: text

   correctness: fused vs layered over 256 states, worst rel_err tau=... q_next=... qd_next=... (tol 1e-04) OK
   timing: batch=256 threads=128 repeats=200  fused=... us  layered=... us  (medians; sm_120)

``--json PATH`` writes the same numbers as
``{"example": "fused_control_step", "batch": N, "fused_us": x, "layered_us": y,
"repeats": R, "arch": "sm_XX"}``, which is the record the release measurements
collect. ``--header PATH`` builds against an existing header and skips the
Python generation step.

On an RTX 5090 (sm_120) at batch 256 with 128 threads per block, the fused
kernel takes 7.65 µs and the layered path 28.70 µs, a ratio of 3.75×
(medians of 200 runs on an idle GPU, 16 October 2026).
:doc:`../../release_measurements` records the provenance. A number taken on
a shared or busy device is not comparable.

Adapting the kernel
-------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Change
     - What to edit
   * - Robot
     - The URDF in the generation step. Every size in the kernel comes from
       the header's constants.
   * - Floating base
     - The input widths (``q`` is ``NUM_POS`` wide; velocities and torques
       are ``NUM_VEL`` wide) and the load helpers.
       ``examples/cuda/README.md`` points at the floating-base pattern.
   * - Algorithm
     - The ``_device`` call and the arena macro
       ``grid::<ALGO>_DEVICE_DYNAMIC_SHARED_MEM_BYTES<T>()``. Read the exact
       signature in the generated header, since buffer order differs by
       algorithm.
   * - Several algorithms sharing one ``XImats`` load
     - Use the ``_inner`` layer with caller-placed scratch
       (``examples/cuda/wrapper_types.md``,
       :doc:`../../contributing/codegen_architecture`).
