# Writing your own CUDA kernel against the generated GRiD header

GRiD writes a CUDA header, `grid.cuh`, for your robot. The `grid_rbd` Python
package hides it; this directory shows how to call it from your own kernel, as
you do when you fuse GRiD dynamics into an MPC, learning or control kernel.

| File | What it is |
|------|------------|
| `build_and_validate.sh` | generates, compiles, runs and validates the two programs below |
| `inverse_dynamics_kernel_example.cu` | three hand-written kernels around `inverse_dynamics`: `_device`, `_inner`, and a batch |
| `idsva_so_host_example.cu` | a second-order algorithm called from the host |
| `validate.py`, `validate_so.py` | compare the printed results with the `RBDReference` numpy reference |
| `fused_control_step/` | a computed-torque control step fused into one kernel, compared with the host-function path |

Both programs use the fixed-base KUKA iiwa14 in float32. The notebook
[`08_inline_cuda`](../notebooks/08_inline_cuda.ipynb) runs the first one step by
step from Python.

## Quickstart

```bash
bash examples/cuda/build_and_validate.sh
```

It prints the torques of each kernel and the relative error of each block against
the reference (tolerance 1e-4; 1e-3 for the second-order tensors). `PYTHON`,
`NVCC` and `GRID_CUDA_ARCH` override the interpreter, the compiler and the
architecture.

## Choose a layer

The header offers an algorithm at up to four layers, each built on the one before:

| Layer | Runs | You provide | Use it to |
|---|---|---|---|
| `<algo>_inner` | in your kernel | every scratch buffer, and `s_XImats` filled by `load_update_XImats_helpers` | share scratch between several algorithms in one kernel |
| `<algo>_device` | in your kernel | inputs and outputs in shared memory, and the arena at launch | call one algorithm from your own kernel; the default choice |
| `<algo>_kernel` | as a launch | packed device buffers and the launch | launch a batch while you own the buffers and copies |
| `<algo>`, no suffix | on the host | a `gridData` with the host arrays filled | call one algorithm from host code |

Not every algorithm has every layer, and a few names differ (the second-order device
function is `idsva_so_device`). The comment at the top of `grid.cuh` lists the
functions of your header with their signatures.

A batch is not a layer of its own. GRiD computes one state per block and never
splits a robot across blocks. `_kernel` and the host function loop over the batch
themselves; around `_device` or `_inner` you write that loop (step 5).

## Step by step

### 0. Generate the header

```bash
grid-generate grid_assets/robots/iiwa14.urdf --algorithm-list inverse_dynamics -o grid.cuh   # or your own URDF
```

`--algorithm-list` restricts the header to the kernels you need, which makes
`nvcc` faster. More commands are in [`../codegen/README.md`](../codegen/README.md).

### 1. Include it

```cpp
#include "grid.cuh"   // everything lives in namespace grid::
```

The header is self-contained and needs no other include path. Compile it with the
flags that `python -m grid_codegen.nvcc_flags` prints. `gpuErrchk` is defined in it.

### 2. Reserve dynamic shared memory

Each algorithm has macros for the size of its shared-memory arena:

| Macro | Used by |
|-------|---------|
| `grid::INVERSE_DYNAMICS_DEVICE_DYNAMIC_SHARED_MEM_BYTES<T>()` | a kernel of yours that calls `inverse_dynamics_device` |
| `grid::INVERSE_DYNAMICS_DYNAMIC_SHARED_MEM_BYTES<T>()` | the generated `inverse_dynamics_kernel`; larger, because it also holds the inputs and outputs |

The prefix is the algorithm's name in capitals. Grep the header for
`_DYNAMIC_SHARED_MEM_BYTES` to see them all.

### 3. Write the kernel

With `_device` you hand over inputs and outputs in shared memory. The function
carves its scratch out of the arena and fills `s_XImats` itself:

```cpp
grid::inverse_dynamics_device<T>(
    s_c, s_q, s_qd, s_qdd, d_robotModel, /*d_f_ext=*/nullptr, gravity);
```

With `_inner` you place every buffer, fill `s_XImats`, then call:

```cpp
__shared__ T s_vaf[18*grid::NUM_JOINTS];     // v/a/f, 6 each per body
__shared__ T s_XImats[72*grid::NUM_JOINTS];  // 6x6 transform + inertia per body
__shared__ T s_temp[6*grid::NUM_JOINTS];     // helper scratch
grid::load_update_XImats_helpers<T>(s_XImats, s_q, /*s_topology_helpers=*/nullptr, d_robotModel, s_temp);
__syncthreads();
grid::inverse_dynamics_inner<T>(
    s_c, s_vaf, s_q, s_qd, s_qdd, s_XImats,
    /*s_topology_helpers=*/nullptr, s_temp, /*d_f_ext=*/nullptr, gravity);
```

These sizes are for a fixed base. The comment above each function in the header gives
the sizes for your robot. A buffer that is too small corrupts its neighbour without
an error, and per-body buffers must not be sized by `NUM_VEL`.

`s_topology_helpers` holds `grid::TOPOLOGY_HELPERS_COUNT` ints that describe the
tree and the joint axes. The count is `(not serial) * (5n + 1) + (not identical S) * n`
with `n = max(NUM_POS, NUM_JOINTS)`: zero for a serial chain whose joints all turn
about +Z (iiwa14), `n` for a serial chain with any other axis (a three-joint +Z, -Z,
+X arm: 3; rizon4: 7), and `5n + 1` more when the tree branches (go2, g1). When it is
nonzero, pass a block that `load_update_XImats_helpers` has filled. A header generated
with `DEBUG_MODE=True` asserts that the pointer is not null. In an arena sized in T
from the `*_SHARED_MEM_COUNT` constants, reserve `grid::TOPOLOGY_HELPERS_T_COUNT<T>()`
elements for it.

### 4. Initialise, register, launch, check

The header needs its streams, and the shared memory of the kernels you launch
registered once before the first launch:

```cpp
// (a) every kernel in the header
cudaStream_t *streams = grid::init_grid<T>();

// (b) only what you launch
cudaStream_t *streams = grid::init_grid_streams<T>();
gpuErrchk(grid::init_grid_kernel_attr_inverse_dynamics_checked<T>());
```

A program compiles every kernel it registers, so (a) makes the compile time and
memory grow with the whole header. It is fine for the headers of
`build_and_validate.sh`, which hold one algorithm each; with a larger header use
(b), as `fused_control_step/` does.

Your own kernel is not in the header, so register its shared memory yourself:

```cpp
gpuErrchk(cudaFuncSetAttribute(my_kernel,
    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
my_kernel<<<1, threads, smem_bytes>>>(...);
gpuErrchk(cudaPeekAtLastError());     // a refused launch
gpuErrchk(cudaDeviceSynchronize());   // a fault inside the kernel
```

Always check after the launch. A launch without the registration is refused with
`cudaErrorInvalidValue`, computes nothing and leaves the output buffer as it was,
which reads as a wrong answer. This is the most common error when writing against
GRiD kernels.

Keep `threads <= grid::MAX_PERF_LEVEL_THREADS`, or `grid::tier_max_threads<TIER>()`
for another tier; a generated kernel refuses a wider launch. One warp (32) is
enough for a 7-DoF arm. `grid::<ALGO>_SUGGESTED_THREADS` is the smallest multiple of
32 that covers the widest loop of an algorithm; a fused kernel takes the largest
over the algorithms it calls.

### 5. Batch: one block per state

```cpp
my_batched_kernel<<<B, threads, smem_bytes>>>(d_cB, d_qB, d_qdB, d_qddB, B, ...);
```

Inside, wrap the same call in `for (int k = blockIdx.x; k < B; k += gridDim.x)`, so
the kernel is also correct when `B` is larger than the grid.

## Calling an algorithm from the host

The host function copies the inputs in, launches the generated kernel and copies
the results out. It is the layer for an algorithm you only want to call, above all a
second-order one, whose workspace it also manages. `idsva_so_host_example.cu` shows
the whole life cycle: `init_grid`, `init_robotModel`, `init_gridData`, the call,
`close_grid`.

```cpp
grid::idsva_so_body_frame<T>(
    hd_data, d_robotModel, /*d_f_ext=*/nullptr, gravity, num_timesteps,
    block_dimms, thread_dimms, streams);
```

Template arguments after `T` select variants, and their order differs between
algorithms. For `inverse_dynamics` they are `USE_QDD_FLAG`, `USE_COMPRESSED_MEM`,
the data kind, `MUJOCO_OUTPUT` (a `bool`) and `RESOURCE_TIER` (an `int`). A `bool` in
the place of the tier, or a tier in the place of the flag, does not compile, and the
message lists the order. `fused_control_step/` calls it with the first two set.

The result of `idsva_so_body_frame` is four `NV x NV x NV` blocks back to back:
`d2tau_dqdq`, `d2tau_dvdq`, `d2tau_dvdv` and `dM_dq`.

## Fused control step

`fused_control_step/fused_control_step.cu` computes a PD term, inverse dynamics and
an Euler step in one kernel, on shared-memory operands, with no launch or host copy
between them. The same step through the host function is the reference; the program
fails unless the two agree to 1e-4 relative, and then times both.

```bash
bash examples/cuda/fused_control_step/build_and_time.sh --batch 256 --repeats 200 [--json out.json]
bash examples/cuda/fused_control_step/build_and_time.sh --correctness-only    # no timing, for a shared GPU
```

The [tutorial on the site](https://a2r-lab.org/GRiD/docs/user_guide/cuda/fused_cuda_control_step.html)
builds the kernel up in order, and the measured times are on the release
measurements page.

## Another robot or algorithm

1. Change the URDF in the `grid-generate` command, and add `-f` for a floating base.
   `q` is then `NUM_POS` wide while velocities, accelerations and torques are `NUM_VEL`
   wide; `test/cuda_equivalents/cuda_equivalence_runner.cu` shows the floating pattern.
2. Change `--algorithm-list`.
3. Read the signatures and the arena macro in the new header, because the buffer order
   differs per algorithm, and update the kernel.
