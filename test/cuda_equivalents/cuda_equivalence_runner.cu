#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "grid.cuh"


// Mimic robots (fr3, h1_2) do NOT emit gradient algorithms (the G0 footgun guard
// refuses mimic-gradient codegen — deferred to T3-finisher). The test passes
// -DGRID_RUNNER_SKIP_GRADIENTS=1 for those robots so this runner compiles against
// their gradient-free header. Default 0 for non-mimic robots (full surface).
#ifndef GRID_RUNNER_SKIP_GRADIENTS
#define GRID_RUNNER_SKIP_GRADIENTS 0
#endif

// Finer-grained: ee_pose gradient/hessian (kinematic 1st/2nd order) land in a
// LATER mimic phase (P4) than the dynamics gradients id_du/fd_du (P3). Fixed-base
// mimic emits id_du/fd_du (so GRID_RUNNER_SKIP_GRADIENTS=0) but NOT the ee_pose
// gradients yet, so the test sets -DGRID_RUNNER_SKIP_EEPOSE_GRADIENTS=1 for mimic
// robots to skip only those. Defaults to GRID_RUNNER_SKIP_GRADIENTS so non-mimic
// robots and the floating-skip path behave exactly as before.
#ifndef GRID_RUNNER_SKIP_EEPOSE_GRADIENTS
#define GRID_RUNNER_SKIP_EEPOSE_GRADIENTS GRID_RUNNER_SKIP_GRADIENTS
#endif

// Per-algorithm COMPILE selection (split). With -DGRID_RUN_SPLIT the harness
// compiles ONE algo per TU (passes -DRUN_<ALGO>=1 for the selected algo); every
// other RUN_<ALGO> defaults to 0 so only that algo's kernels/blocks compile and a
// build break in one algo can't void the others. Without -DGRID_RUN_SPLIT every
// RUN_<ALGO> defaults to 1 (back-compat all-in-one build). See grid_runner_select.cuh.
#include "grid_runner_select.cuh"
#ifndef RUN_INVERSE_DYNAMICS
#  define RUN_INVERSE_DYNAMICS GRID_RUN_DEFAULT
#endif
#ifndef RUN_MINV
#  define RUN_MINV GRID_RUN_DEFAULT
#endif
#ifndef RUN_FORWARD_DYNAMICS
#  define RUN_FORWARD_DYNAMICS GRID_RUN_DEFAULT
#endif
#ifndef RUN_ABA
#  define RUN_ABA GRID_RUN_DEFAULT
#endif
#ifndef RUN_CRBA
#  define RUN_CRBA GRID_RUN_DEFAULT
#endif
#ifndef RUN_END_EFFECTOR_POSE
#  define RUN_END_EFFECTOR_POSE GRID_RUN_DEFAULT
#endif
#ifndef RUN_END_EFFECTOR_POSE_GRADIENT
#  define RUN_END_EFFECTOR_POSE_GRADIENT GRID_RUN_DEFAULT
#endif
#ifndef RUN_END_EFFECTOR_POSE_HESSIAN
#  define RUN_END_EFFECTOR_POSE_HESSIAN GRID_RUN_DEFAULT
#endif
#ifndef RUN_INVERSE_DYNAMICS_GRADIENT
#  define RUN_INVERSE_DYNAMICS_GRADIENT GRID_RUN_DEFAULT
#endif
#ifndef RUN_FORWARD_DYNAMICS_GRADIENT
#  define RUN_FORWARD_DYNAMICS_GRADIENT GRID_RUN_DEFAULT
#endif


// Block thread count for all kernel launches. Defaults to 32 (one warp) and is
// overridable via argv[1] so the test harness can sweep warp counts to catch
// thread-count-dependent races.
int g_num_threads = 32;
// True when argv[1] was 0 (the harness's "suggested" sweep point): g_num_threads
// then holds grid::MAX_PERF_LEVEL_THREADS and every launch is clamped per kernel,
// see grid_runner_launch_threads.
bool g_suggested_launch = false;

// Launch width for one kernel (2026-10-15). At the "suggested" point the request is
// the robot's MAX_PERF_LEVEL_THREADS clamped to the LAUNCHED kernel's
// cudaFuncAttributes maxThreadsPerBlock: the same mechanism as the generated host
// wrappers (grid_host_clamp_threads in grid.cuh) and the bindings
// (grid_clamp_threads_for in bindings/grid_rbd/wrapper_common.cuh), so the runner
// launches exactly the way production does. A register-heavy -O0 kernel (the
// floating forward_dynamics inline kernel on fr3 / h1_2) cannot hold
// MAX_PERF_LEVEL_THREADS in the 64K-register block budget, and production never
// asks it to. An EXPLICIT count (argv[1] > 0) is launched as requested, so the
// explicit sweep points still probe the cap ("too many resources requested for
// launch" at those points is a real launch limit the harness reports). The
// effective width goes to stderr as a `[launch]` line, which the harness logs.
template <typename KernelFn>
static int grid_runner_launch_threads(KernelFn kernel, const char *name) {
    int threads = g_num_threads;
    int cap = -1;
    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, (const void *)kernel) == cudaSuccess) {
        cap = attr.maxThreadsPerBlock;
    } else {
        cudaGetLastError();  // swallow: fall back to the requested width
    }
    if (g_suggested_launch && cap > 0 && threads > cap) threads = cap;
    std::fprintf(stderr, "[launch] %s threads=%d requested=%d kernel_cap=%d mode=%s\n",
                 name, threads, g_num_threads, cap,
                 g_suggested_launch ? "suggested" : "explicit");
    return threads;
}
template <typename KernelFn>
static dim3 grid_runner_launch_dims(KernelFn kernel, const char *name) {
    return dim3(grid_runner_launch_threads(kernel, name), 1, 1);
}
// The id / id-gradient / fd-gradient kernels are overloaded (a d_qdd-taking twin),
// so taking their address needs the exact signature the runner launches: the
// no-qdd overloads, which the fixed-path host wrappers <T, false, ...> also pick.
template <typename T>
using grid_runner_id_kernel_t = void (*)(T *, const T *, const int, T *,
                                         const grid::robotModel<T> *, const T, const int);
template <typename T>
using grid_runner_grad_kernel_t = void (*)(T *, unsigned char *, const T *, const int, T *,
                                           const grid::robotModel<T> *, const T, const int);

template <typename T>
__global__ void runtime_probe_kernel(T *dst) {
    for (int ind = threadIdx.x; ind < grid::NUM_VEL; ind += blockDim.x) {
        dst[ind] = static_cast<T>(10 + ind);
    }
}

// ── smem-poison audit mode (opt-in via GRID_POISON_SMEM=1) ───────────────────
// Fills every SM's dynamic shared memory with NaN (0xFF bytes = NaN for float AND
// double) BEFORE each algorithm launch, so any device fn that reads a caller-carved
// arena slot before writing it surfaces as a NaN in its output — which then fails
// the golden comparison. initcheck is blind to shared memory and racecheck does not
// flag never-written reads, so this poison sweep is the only tool that catches the
// §1j/§1p class (a beta==0 GLASS op reading its poisoned destination, or a genuine
// read-before-write). Default OFF ⇒ byte-identical to before. See docs §1p.
__global__ void poison_smem_kernel(int nbytes) {
    extern __shared__ unsigned char s_poison[];
    for (int i = threadIdx.x; i < nbytes; i += blockDim.x) s_poison[i] = 0xFF;
    __syncthreads();
    if (threadIdx.x == 0 && s_poison[0] == 0x00) printf("poison-unreachable\n");
}
bool   g_poison_on    = false;
int    g_poison_bytes = 0;
int    g_poison_numSMs = 0;
// Poison launches of the current sample. The runner reports the count so a test
// can tell a poisoned run from one that only set the flag.
int    g_poison_launches = 0;
static inline void maybe_poison_smem() {
    if (!g_poison_on) return;
    ++g_poison_launches;
    poison_smem_kernel<<<8 * g_poison_numSMs, 256, g_poison_bytes>>>(g_poison_bytes);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaDeviceSynchronize());
}

#if GRID_CUDA_FLOATING_BASE
template <typename T>
__device__ void load_floating_inputs(
    T *s_q, T *s_qd, T *s_u, const T *d_q, const T *d_qd, const T *d_u
) {
    for (int ind = threadIdx.x; ind < grid::NUM_JOINTS; ind += blockDim.x) {
        s_q[ind] = d_q[ind];
    }
    for (int ind = threadIdx.x; ind < grid::NUM_VEL; ind += blockDim.x) {
        s_qd[ind] = d_qd[ind];
        s_u[ind] = d_u[ind];
    }
    __syncthreads();
}

#if RUN_INVERSE_DYNAMICS
template <typename T>
__global__ void floating_inverse_dynamics_runner(
    T *d_out, const T *d_q, const T *d_qd, const T *d_u,
    const grid::robotModel<T> *d_robot_model, const T gravity, T *d_f_ext = nullptr
) {
    __shared__ T s_q[grid::NUM_JOINTS];
    __shared__ T s_qd[grid::NUM_VEL];
    __shared__ T s_u[grid::NUM_VEL];
    __shared__ T s_out[grid::NUM_VEL];
    load_floating_inputs(s_q, s_qd, s_u, d_q, d_qd, d_u);
    grid::inverse_dynamics_device<T>(s_out, s_q, s_qd, s_u, d_robot_model, d_f_ext, gravity);
    __syncthreads();
    for (int ind = threadIdx.x; ind < grid::NUM_VEL; ind += blockDim.x) {
        d_out[ind] = s_out[ind];
    }
}
#endif  // RUN_INVERSE_DYNAMICS

#if RUN_MINV
template <typename T>
__global__ void floating_minv_runner(
    T *d_out, const T *d_q, const grid::robotModel<T> *d_robot_model
) {
    __shared__ T s_q[grid::NUM_JOINTS];
    __shared__ T s_out[grid::NUM_VEL * grid::NUM_VEL];
    for (int ind = threadIdx.x; ind < grid::NUM_JOINTS; ind += blockDim.x) {
        s_q[ind] = d_q[ind];
    }
    __syncthreads();
    grid::minv_device<T>(s_out, s_q, d_robot_model);
    __syncthreads();
    for (int ind = threadIdx.x; ind < grid::NUM_VEL * grid::NUM_VEL; ind += blockDim.x) {
        d_out[ind] = s_out[ind];
    }
}
#endif  // RUN_MINV

// forward_dynamics_device is tier-aware (mirrors idsva_so_device / d2ee_device).
// We pick the smallest-smem rung that's still safe: TIER_MINIMAL routes the whole
// FD inner s_temp arena (incl. the Minv-F band at its tail) to L2-pinned
// d_workspace, freeing ~120 KB of smem on humanoid-scale robots. For smaller
// robots TIER_MINIMAL is byte-identical to TIER_SHARED in numerical output (only
// the pointer routing changes). The d_workspace pointer comes from the
// already-allocated hd_data->d_workspace (size GRID_WORKSPACE_BYTES_PER_TIMESTEP).
#if RUN_FORWARD_DYNAMICS
template <typename T>
__global__ void floating_forward_dynamics_runner(
    T *d_out, const T *d_q, const T *d_qd, const T *d_u,
    const grid::robotModel<T> *d_robot_model, const T gravity,
    unsigned char *d_workspace, T *d_f_ext = nullptr
) {
    __shared__ T s_q[grid::NUM_JOINTS];
    __shared__ T s_qd[grid::NUM_VEL];
    __shared__ T s_u[grid::NUM_VEL];
    __shared__ T s_out[grid::NUM_VEL];
    load_floating_inputs(s_q, s_qd, s_u, d_q, d_qd, d_u);
    grid::forward_dynamics_device<T, grid::TIER_MINIMAL>(
        s_out, s_q, s_qd, s_u, d_robot_model, d_f_ext, gravity,
        reinterpret_cast<T *>(d_workspace));
    __syncthreads();
    for (int ind = threadIdx.x; ind < grid::NUM_VEL; ind += blockDim.x) {
        d_out[ind] = s_out[ind];
    }
}
#endif  // RUN_FORWARD_DYNAMICS

#endif

template <typename T>
void read_vector(T *dst, int count) {
    for (int i = 0; i < count; ++i) {
        double value;
        if (!(std::cin >> value)) {
            std::cerr << "Failed to read input value " << i << std::endl;
            std::exit(2);
        }
        dst[i] = static_cast<T>(value);
    }
}

template <typename T>
void print_matrix_col_major(
    const std::string &name, const T *data, int rows, int cols
) {
    std::cout << "BEGIN " << name << " " << rows << " " << cols << "\n";
    std::cout << std::setprecision(10);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            if (col) {
                std::cout << " ";
            }
            std::cout << static_cast<double>(data[row + rows * col]);
        }
        std::cout << "\n";
    }
    std::cout << "END " << name << "\n";
}

template <typename T>
void print_vector(const std::string &name, const T *data, int count) {
    print_matrix_col_major(name, data, 1, count);
}

#if GRID_CUDA_FLOATING_BASE
bool floating_algorithm_requested(const std::string &name) {
    const char *raw = std::getenv("GRID_CUDA_FLOATING_ALGORITHMS");
    if (raw == nullptr || std::string(raw).empty()) {
        return name == "inverse_dynamics" ||
               name == "minv" ||
               name == "forward_dynamics" ||
               name == "inverse_dynamics_gradient_q" ||
               name == "inverse_dynamics_gradient_qd" ||
               name == "forward_dynamics_gradient_q" ||
               name == "forward_dynamics_gradient_qd" ||
               name == "aba" ||
               name == "crba" ||
               name == "end_effector_pose" ||
               name == "end_effector_pose_gradient" ||
               name == "end_effector_pose_hessian";
    }
    const std::string selected(raw);
    if (selected == "all") {
        return true;
    }
    size_t start = 0;
    while (start <= selected.size()) {
        size_t comma = selected.find(',', start);
        std::string item = selected.substr(
            start,
            comma == std::string::npos ? std::string::npos : comma - start
        );
        size_t first = item.find_first_not_of(" \t\n\r");
        size_t last = item.find_last_not_of(" \t\n\r");
        if (first != std::string::npos &&
            item.substr(first, last - first + 1) == name) {
            return true;
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return false;
}
#endif

// Register a kernel's opt-in dynamic shared memory, but if the request exceeds
// this device's per-block cap, emit the standard GRID message and exit cleanly
// (rc=2) instead of letting gpuErrchk hard-abort with "invalid argument". The
// Python harness (_run_runner) treats that message as a SKIP, so a robot whose
// PERF-tier kernel doesn't fit this GPU (e.g. h1_2-floating minv) skips
// honestly rather than failing. Unlike the generated init_grid_kernel_attrs,
// this floating runner block registers a few RUNNER-LOCAL kernels too, so it
// needs its own guard. (A spilled tier would fit; default tier is PERF.)
template <typename FuncT>
static void grid_runner_set_smem_or_skip(FuncT func, const char *name, size_t bytes) {
    int dev = 0;
    gpuErrchk(cudaGetDevice(&dev));
    int smem_max = 0;
    gpuErrchk(cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    if (bytes > static_cast<size_t>(smem_max)) {
        fprintf(stderr,
                "GRID shared-memory request for %s is %zu bytes, but this device "
                "supports %d bytes per block\n",
                name, bytes, smem_max);
        std::exit(2);
    }
    gpuErrchk(cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(bytes)));
}

// Receipt-infra arc R1 (2026-10-10): register ONLY the kernels this cell launches.
// grid::init_grid<T>() calls the header's aggregate init_grid_kernel_attrs, which
// address-takes EVERY kernel in the header (bench-only _single_timing twins and
// never-launched overloads included) — and whoever address-takes a kernel compiles
// it. Non-mimic cells get a subset header so the waste was the twins; MIMIC robots
// (fr3, h1_2) share ONE full header across all cells, so every cell compiled the
// whole robot (h1_2 fixed: 10 cells = 4.5 h of prewarm, 11.5 GB). The generated
// per-algorithm `init_grid_kernel_attr_<algo>_checked` twins (kernel_attrs.py, in
// every grid.cuh since 2026-10-09) register one algorithm's kernels only, so a
// split cell instantiates exactly its RUN token's kernels. Same guards as the
// launch blocks below: a token that is compiled out registers nothing.
template <typename T>
static void grid_runner_register_run_tokens() {
#if RUN_INVERSE_DYNAMICS
    gpuErrchk(grid::init_grid_kernel_attr_inverse_dynamics_checked<T>());
#endif
#if RUN_MINV
    gpuErrchk(grid::init_grid_kernel_attr_minv_checked<T>());
#endif
#if RUN_FORWARD_DYNAMICS
    gpuErrchk(grid::init_grid_kernel_attr_forward_dynamics_checked<T>());
#endif
#if RUN_ABA
    gpuErrchk(grid::init_grid_kernel_attr_aba_checked<T>());
#endif
#if RUN_CRBA
    gpuErrchk(grid::init_grid_kernel_attr_crba_checked<T>());
#endif
#if RUN_END_EFFECTOR_POSE
    gpuErrchk(grid::init_grid_kernel_attr_end_effector_pose_checked<T>());
#endif
#if !GRID_RUNNER_SKIP_EEPOSE_GRADIENTS
#if RUN_END_EFFECTOR_POSE_GRADIENT
    gpuErrchk(grid::init_grid_kernel_attr_end_effector_pose_gradient_checked<T>());
#endif
#if RUN_END_EFFECTOR_POSE_HESSIAN
    gpuErrchk(grid::init_grid_kernel_attr_end_effector_pose_hessian_checked<T>());
#endif
#endif  // !GRID_RUNNER_SKIP_EEPOSE_GRADIENTS
#if !GRID_RUNNER_SKIP_GRADIENTS
#if RUN_INVERSE_DYNAMICS_GRADIENT
    gpuErrchk(grid::init_grid_kernel_attr_inverse_dynamics_gradient_checked<T>());
#endif
#if RUN_FORWARD_DYNAMICS_GRADIENT
    gpuErrchk(grid::init_grid_kernel_attr_forward_dynamics_gradient_checked<T>());
#endif
#endif  // !GRID_RUNNER_SKIP_GRADIENTS
}

template <typename T>
void run() {
    const T gravity = static_cast<T>(-9.81);
    const dim3 block_dimms(1, 1, 1);
    // No shared thread_dimms: every launch below takes its own width from
    // grid_runner_launch_threads / grid_runner_launch_dims (per-kernel clamp at
    // the suggested point, the requested count at an explicit one).

    // Streams only (no aggregate kernel registration), then this cell's kernels.
    // The floating block below additionally registers its runner-local kernels.
    cudaStream_t *streams = grid::init_grid_streams<T>();
    grid_runner_register_run_tokens<T>();
    grid::robotModel<T> *d_robot_model = grid::init_robotModel<T>();
    grid::gridData<T> *hd_data = grid::init_gridData<T, 1>();

    // smem-poison audit setup: poison a generous fixed span (the device's max opt-in
    // dynamic smem) before each launch — it covers every algo's arena, so no per-algo
    // byte accounting is needed. Off unless GRID_POISON_SMEM is set.
    g_poison_on = (std::getenv("GRID_POISON_SMEM") != nullptr);
    if (g_poison_on) {
        gpuErrchk(cudaDeviceGetAttribute(&g_poison_numSMs, cudaDevAttrMultiProcessorCount, 0));
        int max_optin = 0;
        gpuErrchk(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
        g_poison_bytes = max_optin;
        gpuErrchk(cudaFuncSetAttribute(poison_smem_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, g_poison_bytes));
        std::fprintf(stderr, "[poison] smem-poison ON: %d bytes x %d SMs x8\n",
                     g_poison_bytes, g_poison_numSMs);
    }

    // One launch runs every sample on stdin: a CUDA context per sample costs far
    // more than the kernels. A NEXT_SAMPLE line separates the samples' outputs,
    // so the output of a single sample is unchanged.
    for (int sample_index = 0; ; ++sample_index) {
    if (sample_index > 0) {
        std::cin >> std::ws;
        if (std::cin.peek() == std::char_traits<char>::eof()) break;
        std::cout << "NEXT_SAMPLE\n";
        // An external force read for the previous sample must not reach this
        // sample's outputs without one.
        std::fill(hd_data->h_f_ext, hd_data->h_f_ext + 6 * grid::NUM_BODIES, static_cast<T>(0));
        gpuErrchk(cudaMemcpy(hd_data->d_f_ext, hd_data->h_f_ext,
                             6 * grid::NUM_BODIES * sizeof(T), cudaMemcpyHostToDevice));
    }
#if GRID_CUDA_FLOATING_BASE
    std::vector<T> h_q(grid::NUM_JOINTS);
    std::vector<T> h_qd(grid::NUM_VEL);
    std::vector<T> h_u(grid::NUM_VEL);
    std::vector<T> h_q_qd(grid::NUM_JOINTS + grid::NUM_VEL);
    // canonical nq-wide-slot layout [q | qd | u], each slot NUM_JOINTS wide (qd/u
    // use NUM_VEL of it, pad zero) — matches the generated kernels' unpack
    // (s_qd = &buf[NUM_JOINTS], s_tau = &buf[2*NUM_JOINTS]) and the binding's
    // packing. The old tight NUM_JOINTS+2*NUM_VEL pack sheared qd/u by one slot
    // on a floating base (fixed-base coincides: nq == nv), which went unseen
    // while the floating suite compared only the zero sample.
    std::vector<T> h_q_qd_u(3 * grid::NUM_JOINTS);
    std::vector<T> h_vec(grid::NUM_VEL);
    std::vector<T> h_mat(grid::NUM_VEL * grid::NUM_VEL);
    std::vector<T> h_grad(grid::NUM_VEL * 2 * grid::NUM_VEL);
    std::vector<T> h_ee(6 * grid::NUM_EES);
    std::vector<T> h_dee(6 * grid::NUM_VEL * grid::NUM_EES);
    std::vector<T> h_d2ee(6 * grid::NUM_VEL * grid::NUM_VEL * grid::NUM_EES);

    read_vector(h_q.data(), grid::NUM_JOINTS);
    read_vector(h_qd.data(), grid::NUM_VEL);
    read_vector(h_u.data(), grid::NUM_VEL);

    print_vector("input_q", h_q.data(), grid::NUM_JOINTS);
    print_vector("input_qd", h_qd.data(), grid::NUM_VEL);
    print_vector("input_u", h_u.data(), grid::NUM_VEL);

    T *d_q;
    T *d_qd;
    T *d_u;
    T *d_q_qd;
    T *d_q_qd_u;
    T *d_zero;
    T *d_vec;
    T *d_mat;
    T *d_grad;
    T *d_ee;
    T *d_dee;
    T *d_d2ee;
    for (int i = 0; i < grid::NUM_JOINTS; ++i) {
        h_q_qd[i] = h_q[i];
        h_q_qd_u[i] = h_q[i];
    }
    for (int i = 0; i < grid::NUM_VEL; ++i) {
        h_q_qd[grid::NUM_JOINTS + i] = h_qd[i];
        h_q_qd_u[grid::NUM_JOINTS + i] = h_qd[i];
        h_q_qd_u[2 * grid::NUM_JOINTS + i] = h_u[i];
    }
    gpuErrchk(cudaMalloc((void**)&d_q, grid::NUM_JOINTS * sizeof(T)));
    gpuErrchk(cudaMalloc((void**)&d_qd, grid::NUM_VEL * sizeof(T)));
    gpuErrchk(cudaMalloc((void**)&d_u, grid::NUM_VEL * sizeof(T)));
    gpuErrchk(cudaMalloc((void**)&d_q_qd, (grid::NUM_JOINTS + grid::NUM_VEL) * sizeof(T)));
    gpuErrchk(cudaMalloc((void**)&d_q_qd_u, 3 * grid::NUM_JOINTS * sizeof(T)));
    gpuErrchk(cudaMalloc((void**)&d_zero, grid::NUM_VEL * sizeof(T)));
    gpuErrchk(cudaMalloc((void**)&d_vec, grid::NUM_VEL * sizeof(T)));
    gpuErrchk(cudaMalloc((void**)&d_mat, grid::NUM_JOINTS * grid::NUM_JOINTS * sizeof(T)));
    gpuErrchk(cudaMalloc((void**)&d_grad, grid::NUM_VEL * 2 * grid::NUM_VEL * sizeof(T)));
    gpuErrchk(cudaMalloc((void**)&d_ee, 6 * grid::NUM_EES * sizeof(T)));
    gpuErrchk(cudaMalloc((void**)&d_dee, 6 * grid::NUM_VEL * grid::NUM_EES * sizeof(T)));
    gpuErrchk(cudaMalloc((void**)&d_d2ee, 6 * grid::NUM_VEL * grid::NUM_VEL * grid::NUM_EES * sizeof(T)));
    gpuErrchk(cudaMemcpy(d_q, h_q.data(), grid::NUM_JOINTS * sizeof(T), cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_qd, h_qd.data(), grid::NUM_VEL * sizeof(T), cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_u, h_u.data(), grid::NUM_VEL * sizeof(T), cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_q_qd, h_q_qd.data(), h_q_qd.size() * sizeof(T), cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_q_qd_u, h_q_qd_u.data(), h_q_qd_u.size() * sizeof(T), cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemset(d_zero, 0, grid::NUM_VEL * sizeof(T)));

    runtime_probe_kernel<T><<<1, g_num_threads>>>(d_vec);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaDeviceSynchronize());
    gpuErrchk(cudaMemcpy(h_vec.data(), d_vec, grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
    print_vector("runtime_probe", h_vec.data(), grid::NUM_VEL);

    // External forces (opt-in via GRID_RUNNER_FEXT=1): read 6*NUM_BODIES values
    // (body-major, local-frame [angular; linear]) into hd_data->d_f_ext and run
    // the fext-aware launches below. d_f_ext_active is nullptr in the default
    // (no-fext) path, so existing behavior is byte-identical.
    const bool g_use_fext = (std::getenv("GRID_RUNNER_FEXT") != nullptr);
    T *d_f_ext_active = nullptr;
    if (g_use_fext) {
        read_vector(hd_data->h_f_ext, 6 * grid::NUM_BODIES);
        gpuErrchk(cudaMemcpy(hd_data->d_f_ext, hd_data->h_f_ext,
                             6 * grid::NUM_BODIES * sizeof(T), cudaMemcpyHostToDevice));
        d_f_ext_active = hd_data->d_f_ext;
        print_vector("input_f_ext", hd_data->h_f_ext, 6 * grid::NUM_BODIES);
    }

#if RUN_INVERSE_DYNAMICS
    grid_runner_set_smem_or_skip(floating_inverse_dynamics_runner<T>,
        "inverse_dynamics", grid::INVERSE_DYNAMICS_DEVICE_DYNAMIC_SHARED_MEM_BYTES<T>());
#endif
#if RUN_MINV
    grid_runner_set_smem_or_skip(grid::minv_kernel<T>,
        "minv", grid::MINV_DYNAMIC_SHARED_MEM_BYTES<T>());
#endif
#if RUN_FORWARD_DYNAMICS
    grid_runner_set_smem_or_skip(floating_forward_dynamics_runner<T>,
        "forward_dynamics", grid::FORWARD_DYNAMICS_DEVICE_INLINE_SMEM_BYTES<T, grid::TIER_MINIMAL>());
#endif
#if RUN_ABA
    grid_runner_set_smem_or_skip(grid::aba_kernel<T>,
        "aba", grid::ABA_DYNAMIC_SHARED_MEM_BYTES<T>());
#endif
#if RUN_CRBA
    grid_runner_set_smem_or_skip(grid::crba_kernel<T>,
        "crba", grid::CRBA_DYNAMIC_SHARED_MEM_BYTES<T>());
#endif
#if RUN_END_EFFECTOR_POSE
    grid_runner_set_smem_or_skip(grid::end_effector_pose_kernel<T>,
        "end_effector_pose", grid::END_EFFECTOR_POSE_DYNAMIC_SHARED_MEM_BYTES<T>());
#endif
    // ee-pose grad/hessian SMEM registration: gate on SKIP_EEPOSE so floating
    // mimic (id_du/fd_du emitted, ee derivatives not) skips only the ee kernels.
#if !GRID_RUNNER_SKIP_EEPOSE_GRADIENTS
#if RUN_END_EFFECTOR_POSE_GRADIENT
    if (floating_algorithm_requested("end_effector_pose_gradient")) {
        grid_runner_set_smem_or_skip(grid::end_effector_pose_gradient_kernel<T>,
            "end_effector_pose_gradient", grid::END_EFFECTOR_POSE_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>());
    }
#endif
#if RUN_END_EFFECTOR_POSE_HESSIAN
    if (floating_algorithm_requested("end_effector_pose_hessian")) {
        grid_runner_set_smem_or_skip(grid::end_effector_pose_hessian_kernel<T>,
            "end_effector_pose_hessian", grid::END_EFFECTOR_POSE_HESSIAN_DYNAMIC_SHARED_MEM_BYTES<T>());
    }
#endif
#endif  // !GRID_RUNNER_SKIP_EEPOSE_GRADIENTS

#if RUN_INVERSE_DYNAMICS
    if (floating_algorithm_requested("inverse_dynamics")) {
        maybe_poison_smem();
        floating_inverse_dynamics_runner<T><<<1, grid_runner_launch_threads(floating_inverse_dynamics_runner<T>, "inverse_dynamics"), grid::INVERSE_DYNAMICS_DEVICE_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_vec, d_q, d_qd, d_zero, d_robot_model, gravity, /*d_f_ext=*/nullptr
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_vec.data(), d_vec, grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_vector("inverse_dynamics", h_vec.data(), grid::NUM_VEL);
    }
#endif

#if RUN_MINV
    if (floating_algorithm_requested("minv")) {
        maybe_poison_smem();
        grid::minv_kernel<T><<<1, grid_runner_launch_threads(grid::minv_kernel<T>, "minv"), grid::MINV_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_mat, hd_data->d_workspace, d_q, grid::NUM_JOINTS, d_robot_model, 1
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_mat.data(), d_mat, grid::NUM_VEL * grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_matrix_col_major("minv", h_mat.data(), grid::NUM_VEL, grid::NUM_VEL);
    }
#endif

#if RUN_FORWARD_DYNAMICS
    if (floating_algorithm_requested("forward_dynamics")) {
        maybe_poison_smem();
        floating_forward_dynamics_runner<T><<<1, grid_runner_launch_threads(floating_forward_dynamics_runner<T>, "forward_dynamics"), grid::FORWARD_DYNAMICS_DEVICE_INLINE_SMEM_BYTES<T, grid::TIER_MINIMAL>()>>>(
            d_vec, d_q, d_qd, d_u, d_robot_model, gravity, hd_data->d_workspace, /*d_f_ext=*/nullptr
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_vec.data(), d_vec, grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_vector("forward_dynamics", h_vec.data(), grid::NUM_VEL);
    }
#endif

#if RUN_ABA
    if (floating_algorithm_requested("aba")) {
        maybe_poison_smem();
        grid::aba_kernel<T><<<1, grid_runner_launch_threads(grid::aba_kernel<T>, "aba"), grid::ABA_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_vec,
            hd_data->d_workspace,
            d_q_qd_u,
            3 * grid::NUM_JOINTS,
            /*d_f_ext=*/nullptr,
            d_robot_model,
            gravity,
            1
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_vec.data(), d_vec, grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_vector("aba", h_vec.data(), grid::NUM_VEL);
    }
#endif

#if RUN_CRBA
    if (floating_algorithm_requested("crba")) {
        maybe_poison_smem();
        grid::crba_kernel<T><<<1, grid_runner_launch_threads(grid::crba_kernel<T>, "crba"), grid::CRBA_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_mat,
            hd_data->d_workspace,
            d_q_qd,
            grid::NUM_JOINTS + grid::NUM_VEL,
            d_robot_model,
            gravity,
            1
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_mat.data(), d_mat, grid::NUM_VEL * grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_matrix_col_major("crba", h_mat.data(), grid::NUM_VEL, grid::NUM_VEL);
    }
#endif

#if RUN_END_EFFECTOR_POSE
    if (floating_algorithm_requested("end_effector_pose")) {
        maybe_poison_smem();
        grid::end_effector_pose_kernel<T><<<1, grid_runner_launch_threads(grid::end_effector_pose_kernel<T>, "end_effector_pose"), grid::END_EFFECTOR_POSE_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_ee,
            d_q,
            grid::NUM_JOINTS,
            d_robot_model,
            1
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_ee.data(), d_ee, 6 * grid::NUM_EES * sizeof(T), cudaMemcpyDeviceToHost));
        print_vector("end_effector_pose", h_ee.data(), 6 * grid::NUM_EES);
    }
#endif

#if !GRID_RUNNER_SKIP_GRADIENTS
    // ee_pose grad/hessian for FLOATING base. Gated separately from the dynamics
    // gradients so a floating MIMIC robot (which emits id_du/fd_du but NOT the
    // ee-pose derivatives — their floating-root subspace fold is deferred) can
    // compile the id_du/fd_du block while skipping the un-emitted ee kernels.
    // GRID_RUNNER_SKIP_EEPOSE_GRADIENTS defaults to GRID_RUNNER_SKIP_GRADIENTS,
    // so non-mimic floating (both 0) still compiles the ee blocks as before.
#if !GRID_RUNNER_SKIP_EEPOSE_GRADIENTS
#if RUN_END_EFFECTOR_POSE_GRADIENT
    if (floating_algorithm_requested("end_effector_pose_gradient")) {
        maybe_poison_smem();
        grid::end_effector_pose_gradient_kernel<T><<<1, grid_runner_launch_threads(grid::end_effector_pose_gradient_kernel<T>, "end_effector_pose_gradient"), grid::END_EFFECTOR_POSE_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_dee,
            hd_data->d_workspace,
            d_q,
            grid::NUM_JOINTS,
            d_robot_model,
            1
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_dee.data(), d_dee, 6 * grid::NUM_VEL * grid::NUM_EES * sizeof(T), cudaMemcpyDeviceToHost));
        print_vector("end_effector_pose_gradient", h_dee.data(), 6 * grid::NUM_VEL * grid::NUM_EES);
    }
#endif

#if RUN_END_EFFECTOR_POSE_HESSIAN
    if (floating_algorithm_requested("end_effector_pose_hessian")) {
        if (grid::GRID_END_EFFECTOR_POSE_HESSIAN_USES_WORKSPACE_TEMP) {
            gpuErrchk(grid::grid_begin_l2_persisting(
                0, hd_data->d_workspace, grid::GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()
            ));
        }
        maybe_poison_smem();
        grid::end_effector_pose_hessian_kernel<T><<<1, grid_runner_launch_threads(grid::end_effector_pose_hessian_kernel<T>, "end_effector_pose_hessian"), grid::END_EFFECTOR_POSE_HESSIAN_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_d2ee,
            d_dee,
            hd_data->d_workspace,
            d_q,
            grid::NUM_JOINTS,
            d_robot_model,
            1
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        if (grid::GRID_END_EFFECTOR_POSE_HESSIAN_USES_WORKSPACE_TEMP) {
            gpuErrchk(grid::grid_end_l2_persisting(0));
        }
        gpuErrchk(cudaMemcpy(h_d2ee.data(), d_d2ee, 6 * grid::NUM_VEL * grid::NUM_VEL * grid::NUM_EES * sizeof(T), cudaMemcpyDeviceToHost));
        print_vector("end_effector_pose_hessian", h_d2ee.data(), 6 * grid::NUM_VEL * grid::NUM_VEL * grid::NUM_EES);
    }
#endif  // RUN_END_EFFECTOR_POSE_HESSIAN
#endif  // !GRID_RUNNER_SKIP_EEPOSE_GRADIENTS

#if RUN_INVERSE_DYNAMICS_GRADIENT
    if (floating_algorithm_requested("inverse_dynamics_gradient_q") ||
        floating_algorithm_requested("inverse_dynamics_gradient_qd")) {
        maybe_poison_smem();
        grid::inverse_dynamics_gradient_kernel<T><<<1, grid_runner_launch_threads(static_cast<grid_runner_grad_kernel_t<T>>(&grid::inverse_dynamics_gradient_kernel<T>), "inverse_dynamics_gradient"), grid::INVERSE_DYNAMICS_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_grad,
            hd_data->d_workspace,
            d_q_qd,
            grid::NUM_JOINTS + grid::NUM_VEL,
            /*d_f_ext=*/nullptr,
            d_robot_model,
            gravity,
            1
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_grad.data(), d_grad, grid::NUM_VEL * 2 * grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_matrix_col_major("inverse_dynamics_gradient_q", h_grad.data(), grid::NUM_VEL, grid::NUM_VEL);
        print_matrix_col_major(
            "inverse_dynamics_gradient_qd",
            &h_grad[grid::NUM_VEL * grid::NUM_VEL],
            grid::NUM_VEL,
            grid::NUM_VEL
        );
    }
#endif  // RUN_INVERSE_DYNAMICS_GRADIENT

#if RUN_FORWARD_DYNAMICS_GRADIENT
    if (floating_algorithm_requested("forward_dynamics_gradient_q") ||
        floating_algorithm_requested("forward_dynamics_gradient_qd")) {
        maybe_poison_smem();
        grid::forward_dynamics_gradient_kernel<T><<<1, grid_runner_launch_threads(static_cast<grid_runner_grad_kernel_t<T>>(&grid::forward_dynamics_gradient_kernel<T>), "forward_dynamics_gradient"), grid::FORWARD_DYNAMICS_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_grad,
            hd_data->d_workspace,
            d_q_qd_u,
            3 * grid::NUM_JOINTS,
            /*d_f_ext=*/nullptr,
            d_robot_model,
            gravity,
            1
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_grad.data(), d_grad, grid::NUM_VEL * 2 * grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_matrix_col_major("forward_dynamics_gradient_q", h_grad.data(), grid::NUM_VEL, grid::NUM_VEL);
        print_matrix_col_major(
            "forward_dynamics_gradient_qd",
            &h_grad[grid::NUM_VEL * grid::NUM_VEL],
            grid::NUM_VEL,
            grid::NUM_VEL
        );
    }
#endif  // RUN_FORWARD_DYNAMICS_GRADIENT
#endif  // !GRID_RUNNER_SKIP_GRADIENTS

    // External forces (opt-in via GRID_RUNNER_FEXT=1): re-run the dynamics that
    // thread d_f_ext, emitting *_fext-labeled outputs. The default outputs above
    // used nullptr (byte-identical to no-fext). d_f_ext_active was populated from
    // stdin earlier in this block.
    if (g_use_fext) {
#if RUN_INVERSE_DYNAMICS
        maybe_poison_smem();
        floating_inverse_dynamics_runner<T><<<1, grid_runner_launch_threads(floating_inverse_dynamics_runner<T>, "inverse_dynamics"), grid::INVERSE_DYNAMICS_DEVICE_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_vec, d_q, d_qd, d_zero, d_robot_model, gravity, d_f_ext_active
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_vec.data(), d_vec, grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_vector("inverse_dynamics_fext", h_vec.data(), grid::NUM_VEL);
#endif

#if RUN_FORWARD_DYNAMICS
        maybe_poison_smem();
        floating_forward_dynamics_runner<T><<<1, grid_runner_launch_threads(floating_forward_dynamics_runner<T>, "forward_dynamics"), grid::FORWARD_DYNAMICS_DEVICE_INLINE_SMEM_BYTES<T, grid::TIER_MINIMAL>()>>>(
            d_vec, d_q, d_qd, d_u, d_robot_model, gravity, hd_data->d_workspace, d_f_ext_active
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_vec.data(), d_vec, grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_vector("forward_dynamics_fext", h_vec.data(), grid::NUM_VEL);
#endif

#if RUN_ABA
        maybe_poison_smem();
        grid::aba_kernel<T><<<1, grid_runner_launch_threads(grid::aba_kernel<T>, "aba"), grid::ABA_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_vec, hd_data->d_workspace, d_q_qd_u, 3 * grid::NUM_JOINTS,
            d_f_ext_active, d_robot_model, gravity, 1
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_vec.data(), d_vec, grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_vector("aba_fext", h_vec.data(), grid::NUM_VEL);
#endif

#if !GRID_RUNNER_SKIP_GRADIENTS
#if RUN_INVERSE_DYNAMICS_GRADIENT
        maybe_poison_smem();
        grid::inverse_dynamics_gradient_kernel<T><<<1, grid_runner_launch_threads(static_cast<grid_runner_grad_kernel_t<T>>(&grid::inverse_dynamics_gradient_kernel<T>), "inverse_dynamics_gradient"), grid::INVERSE_DYNAMICS_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_grad, hd_data->d_workspace, d_q_qd, grid::NUM_JOINTS + grid::NUM_VEL,
            d_f_ext_active, d_robot_model, gravity, 1
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_grad.data(), d_grad, grid::NUM_VEL * 2 * grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_matrix_col_major("inverse_dynamics_gradient_q_fext", h_grad.data(), grid::NUM_VEL, grid::NUM_VEL);
        print_matrix_col_major("inverse_dynamics_gradient_qd_fext",
            &h_grad[grid::NUM_VEL * grid::NUM_VEL], grid::NUM_VEL, grid::NUM_VEL);
#endif

#if RUN_FORWARD_DYNAMICS_GRADIENT
        maybe_poison_smem();
        grid::forward_dynamics_gradient_kernel<T><<<1, grid_runner_launch_threads(static_cast<grid_runner_grad_kernel_t<T>>(&grid::forward_dynamics_gradient_kernel<T>), "forward_dynamics_gradient"), grid::FORWARD_DYNAMICS_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>()>>>(
            d_grad, hd_data->d_workspace, d_q_qd_u, 3 * grid::NUM_JOINTS,
            d_f_ext_active, d_robot_model, gravity, 1
        );
        gpuErrchk(cudaPeekAtLastError());
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(h_grad.data(), d_grad, grid::NUM_VEL * 2 * grid::NUM_VEL * sizeof(T), cudaMemcpyDeviceToHost));
        print_matrix_col_major("forward_dynamics_gradient_q_fext", h_grad.data(), grid::NUM_VEL, grid::NUM_VEL);
        print_matrix_col_major("forward_dynamics_gradient_qd_fext",
            &h_grad[grid::NUM_VEL * grid::NUM_VEL], grid::NUM_VEL, grid::NUM_VEL);
#endif
#endif  // !GRID_RUNNER_SKIP_GRADIENTS
    }

    gpuErrchk(cudaFree(d_q));
    gpuErrchk(cudaFree(d_qd));
    gpuErrchk(cudaFree(d_u));
    gpuErrchk(cudaFree(d_q_qd));
    gpuErrchk(cudaFree(d_q_qd_u));
    gpuErrchk(cudaFree(d_zero));
    gpuErrchk(cudaFree(d_vec));
    gpuErrchk(cudaFree(d_mat));
    gpuErrchk(cudaFree(d_grad));
    gpuErrchk(cudaFree(d_ee));
    gpuErrchk(cudaFree(d_dee));
    gpuErrchk(cudaFree(d_d2ee));
#else
    read_vector(hd_data->h_q, grid::NUM_JOINTS);
    read_vector(&hd_data->h_q_qd[grid::NUM_JOINTS], grid::NUM_JOINTS);
    read_vector(&hd_data->h_q_qd_u[2 * grid::NUM_JOINTS], grid::NUM_JOINTS);

    for (int i = 0; i < grid::NUM_JOINTS; ++i) {
        hd_data->h_q_qd[i] = hd_data->h_q[i];
        hd_data->h_q_qd_u[i] = hd_data->h_q[i];
        hd_data->h_q_qd_u[i + grid::NUM_JOINTS] =
            hd_data->h_q_qd[i + grid::NUM_JOINTS];
        hd_data->h_qdd[i] = static_cast<T>(0);
    }

    print_vector("input_q", hd_data->h_q, grid::NUM_JOINTS);
    print_vector("input_qd", &hd_data->h_q_qd[grid::NUM_JOINTS], grid::NUM_JOINTS);
    print_vector("input_u", &hd_data->h_q_qd_u[2 * grid::NUM_JOINTS], grid::NUM_JOINTS);

    runtime_probe_kernel<T><<<1, g_num_threads>>>(hd_data->d_c);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaDeviceSynchronize());
    gpuErrchk(cudaMemcpy(
        hd_data->h_c, hd_data->d_c, grid::NUM_JOINTS * sizeof(T),
        cudaMemcpyDeviceToHost
    ));
    print_vector("runtime_probe", hd_data->h_c, grid::NUM_JOINTS);

#if RUN_INVERSE_DYNAMICS
    const dim3 thr_inverse_dynamics = grid_runner_launch_dims(static_cast<grid_runner_id_kernel_t<T>>(&grid::inverse_dynamics_kernel<T>), "inverse_dynamics");
    maybe_poison_smem();
    grid::inverse_dynamics<T, false, true>(
        hd_data, d_robot_model, hd_data->d_f_ext, gravity, 1, block_dimms, thr_inverse_dynamics, streams
    );
    gpuErrchk(cudaPeekAtLastError());
    print_vector("inverse_dynamics", hd_data->h_c, grid::NUM_JOINTS);
#endif

#if RUN_MINV
    const dim3 thr_minv = grid_runner_launch_dims(grid::minv_kernel<T>, "minv");
    maybe_poison_smem();
    grid::minv<T, true>(
        hd_data, d_robot_model, 1, block_dimms, thr_minv, streams
    );
    gpuErrchk(cudaPeekAtLastError());
    print_matrix_col_major(
        "minv", hd_data->h_Minv, grid::NUM_JOINTS, grid::NUM_JOINTS
    );
#endif

#if RUN_FORWARD_DYNAMICS
    const dim3 thr_forward_dynamics = grid_runner_launch_dims(grid::forward_dynamics_kernel<T>, "forward_dynamics");
    maybe_poison_smem();
    grid::forward_dynamics<T>(
        hd_data, d_robot_model, hd_data->d_f_ext, gravity, 1, block_dimms, thr_forward_dynamics, streams
    );
    gpuErrchk(cudaPeekAtLastError());
    print_vector("forward_dynamics", hd_data->h_qdd, grid::NUM_JOINTS);
#endif

    // Gradient algorithms are NOT emitted for mimic robots (the G0 footgun guard
    // refuses mimic-gradient codegen — deferred to T3-finisher). The test passes
    // -DGRID_RUNNER_SKIP_GRADIENTS=1 for mimic robots so this runner compiles
    // against their (gradient-free) header; the suite already skips comparing
    // gradient algorithms for mimic robots (MIMIC_SUPPORTED_ALGORITHMS).
#if !GRID_RUNNER_SKIP_GRADIENTS
#if RUN_INVERSE_DYNAMICS_GRADIENT
    const dim3 thr_inverse_dynamics_gradient = grid_runner_launch_dims(static_cast<grid_runner_grad_kernel_t<T>>(&grid::inverse_dynamics_gradient_kernel<T>), "inverse_dynamics_gradient");
    maybe_poison_smem();
    grid::inverse_dynamics_gradient<T, false, true>(
        hd_data, d_robot_model, hd_data->d_f_ext, gravity, 1, block_dimms, thr_inverse_dynamics_gradient, streams
    );
    gpuErrchk(cudaPeekAtLastError());
    print_matrix_col_major(
        "inverse_dynamics_gradient_q",
        hd_data->h_dc_du,
        grid::NUM_VEL,
        grid::NUM_VEL
    );
    print_matrix_col_major(
        "inverse_dynamics_gradient_qd",
        &hd_data->h_dc_du[grid::NUM_VEL * grid::NUM_VEL],
        grid::NUM_VEL,
        grid::NUM_VEL
    );
#endif

#if RUN_FORWARD_DYNAMICS_GRADIENT
    const dim3 thr_forward_dynamics_gradient = grid_runner_launch_dims(static_cast<grid_runner_grad_kernel_t<T>>(&grid::forward_dynamics_gradient_kernel<T>), "forward_dynamics_gradient");
    maybe_poison_smem();
    grid::forward_dynamics_gradient<T, false>(
        hd_data, d_robot_model, hd_data->d_f_ext, gravity, 1, block_dimms, thr_forward_dynamics_gradient, streams
    );
    gpuErrchk(cudaPeekAtLastError());
    print_matrix_col_major(
        "forward_dynamics_gradient_q",
        hd_data->h_df_du,
        grid::NUM_VEL,
        grid::NUM_VEL
    );
    print_matrix_col_major(
        "forward_dynamics_gradient_qd",
        &hd_data->h_df_du[grid::NUM_VEL * grid::NUM_VEL],
        grid::NUM_VEL,
        grid::NUM_VEL
    );
#endif
#endif

#if RUN_ABA
    const dim3 thr_aba = grid_runner_launch_dims(grid::aba_kernel<T>, "aba");
    maybe_poison_smem();
    grid::aba<T>(
        hd_data, d_robot_model, hd_data->d_f_ext, gravity, 1, block_dimms, thr_aba, streams
    );
    gpuErrchk(cudaPeekAtLastError());
    print_vector("aba", hd_data->h_qdd, grid::NUM_JOINTS);
#endif

#if RUN_CRBA
    const dim3 thr_crba = grid_runner_launch_dims(grid::crba_kernel<T>, "crba");
    maybe_poison_smem();
    grid::crba<T, true>(
        hd_data, d_robot_model, gravity, 1, block_dimms, thr_crba, streams
    );
    gpuErrchk(cudaPeekAtLastError());
    print_matrix_col_major(
        "crba", hd_data->h_M, grid::NUM_JOINTS, grid::NUM_JOINTS
    );
#endif

#if RUN_END_EFFECTOR_POSE
    const dim3 thr_end_effector_pose = grid_runner_launch_dims(grid::end_effector_pose_kernel<T>, "end_effector_pose");
    maybe_poison_smem();
    grid::end_effector_pose<T>(
        hd_data, d_robot_model, 1, block_dimms, thr_end_effector_pose, streams
    );
    gpuErrchk(cudaPeekAtLastError());
    print_vector("end_effector_pose", hd_data->h_end_effector_pose, 6 * grid::NUM_EES);
#endif

#if !GRID_RUNNER_SKIP_EEPOSE_GRADIENTS
#if RUN_END_EFFECTOR_POSE_GRADIENT
    const dim3 thr_end_effector_pose_gradient = grid_runner_launch_dims(grid::end_effector_pose_gradient_kernel<T>, "end_effector_pose_gradient");
    maybe_poison_smem();
    grid::end_effector_pose_gradient<T>(
        hd_data, d_robot_model, 1, block_dimms, thr_end_effector_pose_gradient, streams
    );
    gpuErrchk(cudaPeekAtLastError());
    print_vector(
        "end_effector_pose_gradient", hd_data->h_end_effector_pose_gradient,
        6 * grid::NUM_VEL * grid::NUM_EES
    );
#endif

#if RUN_END_EFFECTOR_POSE_HESSIAN
    const dim3 thr_end_effector_pose_hessian = grid_runner_launch_dims(grid::end_effector_pose_hessian_kernel<T>, "end_effector_pose_hessian");
    maybe_poison_smem();
    grid::end_effector_pose_hessian<T>(
        hd_data, d_robot_model, 1, block_dimms, thr_end_effector_pose_hessian, streams
    );
    gpuErrchk(cudaPeekAtLastError());
    print_vector(
        "end_effector_pose_hessian", hd_data->h_end_effector_pose_hessian,
        6 * grid::NUM_VEL * grid::NUM_VEL * grid::NUM_EES
    );
#endif
#endif

    // External forces (opt-in via GRID_RUNNER_FEXT=1). The host wrappers read
    // hd_data->d_f_ext (body-major 6*NUM_BODIES local-frame); it is zeroed at
    // init so all the outputs above are byte-identical to the no-fext path.
    // Here we read a nonzero f_ext, copy it into d_f_ext, and re-run the
    // dynamics that thread external forces, emitting *_fext-labeled outputs.
    if (std::getenv("GRID_RUNNER_FEXT") != nullptr) {
        read_vector(hd_data->h_f_ext, 6 * grid::NUM_BODIES);
        gpuErrchk(cudaMemcpy(hd_data->d_f_ext, hd_data->h_f_ext,
                             6 * grid::NUM_BODIES * sizeof(T), cudaMemcpyHostToDevice));
        print_vector("input_f_ext", hd_data->h_f_ext, 6 * grid::NUM_BODIES);

#if RUN_INVERSE_DYNAMICS
        maybe_poison_smem();
        grid::inverse_dynamics<T, false, true>(
            hd_data, d_robot_model, hd_data->d_f_ext, gravity, 1, block_dimms, thr_inverse_dynamics, streams
        );
        gpuErrchk(cudaPeekAtLastError());
        print_vector("inverse_dynamics_fext", hd_data->h_c, grid::NUM_JOINTS);
#endif

#if RUN_FORWARD_DYNAMICS
        maybe_poison_smem();
        grid::forward_dynamics<T>(
            hd_data, d_robot_model, hd_data->d_f_ext, gravity, 1, block_dimms, thr_forward_dynamics, streams
        );
        gpuErrchk(cudaPeekAtLastError());
        print_vector("forward_dynamics_fext", hd_data->h_qdd, grid::NUM_JOINTS);
#endif

#if RUN_ABA
        maybe_poison_smem();
        grid::aba<T>(
            hd_data, d_robot_model, hd_data->d_f_ext, gravity, 1, block_dimms, thr_aba, streams
        );
        gpuErrchk(cudaPeekAtLastError());
        print_vector("aba_fext", hd_data->h_qdd, grid::NUM_JOINTS);
#endif

#if !GRID_RUNNER_SKIP_GRADIENTS
#if RUN_INVERSE_DYNAMICS_GRADIENT
        maybe_poison_smem();
        grid::inverse_dynamics_gradient<T, false, true>(
            hd_data, d_robot_model, hd_data->d_f_ext, gravity, 1, block_dimms, thr_inverse_dynamics_gradient, streams
        );
        gpuErrchk(cudaPeekAtLastError());
        print_matrix_col_major("inverse_dynamics_gradient_q_fext",
            hd_data->h_dc_du, grid::NUM_VEL, grid::NUM_VEL);
        print_matrix_col_major("inverse_dynamics_gradient_qd_fext",
            &hd_data->h_dc_du[grid::NUM_VEL * grid::NUM_VEL],
            grid::NUM_VEL, grid::NUM_VEL);
#endif

#if RUN_FORWARD_DYNAMICS_GRADIENT
        maybe_poison_smem();
        grid::forward_dynamics_gradient<T, false>(
            hd_data, d_robot_model, hd_data->d_f_ext, gravity, 1, block_dimms, thr_forward_dynamics_gradient, streams
        );
        gpuErrchk(cudaPeekAtLastError());
        print_matrix_col_major("forward_dynamics_gradient_q_fext",
            hd_data->h_df_du, grid::NUM_VEL, grid::NUM_VEL);
        print_matrix_col_major("forward_dynamics_gradient_qd_fext",
            &hd_data->h_df_du[grid::NUM_VEL * grid::NUM_VEL],
            grid::NUM_VEL, grid::NUM_VEL);
#endif
#endif
    }
#endif
    if (g_poison_on) {
        std::cout << "BEGIN poison_launches 1 1\n" << g_poison_launches << "\nEND poison_launches\n";
        g_poison_launches = 0;
    }
    }  // samples

    grid::close_grid<T>(streams, d_robot_model, hd_data);
}

int main(int argc, char **argv) {
    // Optional argv[1] = block thread count (default 32). Lets the test sweep
    // launches across warp counts to catch thread-count-dependent races (e.g.
    // a missing __syncthreads between a write phase and a read/accumulate phase
    // that is correct only within a single warp).
    if (argc > 1) {
        int requested = std::atoi(argv[1]);
        // 0 (or non-positive) is the sentinel for "launch the way production does":
        // the robot's MAX_PERF_LEVEL_THREADS clamped per kernel to its real
        // maxThreadsPerBlock (grid_runner_launch_threads). >0 requests an explicit
        // count that is launched as is.
        g_num_threads = requested > 0 ? requested : 0;
    }
    g_suggested_launch = (g_num_threads <= 0);
    // Dynamic clamp: the kernels carry __launch_bounds__(tier_max_threads<TIER>())
    // (= grid::MAX_PERF_LEVEL_THREADS at the default tier), so launching with MORE
    // threads is an invalid configuration. Derive the cap from the generated
    // header per-robot rather than hardcoding it; 0 => start from MAX_PERF_LEVEL_THREADS
    // and let each launch clamp to its kernel.
    if (g_num_threads <= 0 || g_num_threads > grid::MAX_PERF_LEVEL_THREADS) {
        g_num_threads = grid::MAX_PERF_LEVEL_THREADS;
    }
    // fp64 (Phase 8): GRID_EQUIV_T=double runs the double-precision path against
    // a float64 oracle (tight tol). The runner is already template<typename T>;
    // the matching grid.cuh must be generated with the dtype="double" codegen
    // knob so its spill tiers are sized for sizeof(double). Default = float.
    const char *equiv_t = std::getenv("GRID_EQUIV_T");
    if (equiv_t != nullptr && std::string(equiv_t) == "double") {
        run<double>();
    } else {
        run<float>();
    }
    return 0;
}
