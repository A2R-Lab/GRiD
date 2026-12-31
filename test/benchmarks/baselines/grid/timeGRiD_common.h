/***
 * Shared setup for the split GRiD timing binaries.
 *
 * Why split?
 * ----------
 * `_single_timing` kernels need `__noinline__ grid_licm_barrier` (calls
 * across a separate-compilation boundary so nvcc cannot LICM-elide the rep
 * loop), which only works when the TU is compiled with `-rdc=true`. But
 * `-rdc=true` disables aggressive cross-function inlining for ALL kernels
 * in the TU, including the batch ones — which we measured at up to 3×
 * slowdown on chain-heavy algos (iiwa14 ee_pose_gradient N=16 was the
 * worst offender). Splitting batch vs single timings into separate TUs
 * lets each compile with its own optimal flags:
 *
 *   timeGRiD_single.cu  →  -rdc=true   (anti-LICM correctness)
 *   timeGRiD_batch.cu   →  no -rdc     (aggressive inlining, fast batch)
 *
 * This header carries the shared host-side scaffolding (init / load
 * inputs / warmup / close) and the `measure_batch_pair` template loop
 * used by every batch wrapper. Each .cu file defines its own
 * `measure_*_entry` host function, and (for dispatcher mains) its own
 * `int main()`.
 *
 * Per-algo TU layout (P6-7b, default):
 *   timeGRiD_single_<algo>.cu  → measure_<algo>_single_entry()      (compiled with -rdc=true)
 *   timeGRiD_batch_<algo>.cu   → measure_<algo>_batch_entry()        (compiled WITHOUT -rdc=true)
 *   timeGRiD_single_main.cu    → main() that calls each *_single_entry
 *   timeGRiD_batch_main.cu     → main() that calls each *_batch_entry, looped over N
 *
 * Monolithic fallback (--no-per-algo-tus):
 *   timeGRiD_single.cu (this entire single-call binary in one TU)
 *   timeGRiD_batch.cu  (this entire batch binary in one TU)
 ***/
#pragma once

#ifndef GRID_HEADER_FILE
#include "../../../../grid.cuh"
#else
#include GRID_HEADER_FILE
#endif
#include "../util/experiment_helpers.h"
#include <cstdlib>   // std::getenv, std::strtol — used by grid_resolve_threads_per_block()
#include <vector>    // grid_autotune_thread_list (in-process thread sweep)

#define GRAVITY 9.81

// Per-block thread count for the timing kernels.
//
// Compile-time default = grid::MAX_PERF_LEVEL_THREADS (codegen-emitted per
// robot, baked into grid.cuh). Runtime override = GRID_AUTOTUNE_THREAD_COUNT
// env var, used by the benchmark autotuner (run.py --autotune-threads) to
// sweep a small grid of block sizes per (robot, base, algo) and pick the
// batch-throughput winner without recompiling. Resolved once at first call
// and cached.
//
// Env var must be a positive integer; 0 / unset / unparseable falls back to
// the codegen default. The autotuner is opt-in — when GRID_AUTOTUNE_THREAD_COUNT
// is unset, this function returns exactly what it always did (MAX_PERF_LEVEL_THREADS).
inline int grid_resolve_threads_per_block() {
    const char *env = std::getenv("GRID_AUTOTUNE_THREAD_COUNT");
    if (env != nullptr && env[0] != '\0') {
        char *endp = nullptr;
        long v = std::strtol(env, &endp, 10);
        if (endp != env && v > 0 && v <= 1024) {
            return static_cast<int>(v);
        }
    }
    return grid::MAX_PERF_LEVEL_THREADS;
}

// Current timing thread count. Resolved once from the env/codegen default and
// then SETTABLE: the in-process autotune sweep (2026-08-23) re-points it per
// thread config inside ONE exe run — one CUDA context for the whole grid
// instead of one context create/destroy per point. Rationale: rapid ~30 GB
// context cycles race the driver's lazy vidmem free (nvidia_uvm free_chunk
// NULL-deref froze the box twice — guide §7.x); in-process sweeping removes
// >10x of those cycles AND keeps GPU clocks uniform across the sweep.
inline int &grid_timing_threads_ref() {
    static int current = grid_resolve_threads_per_block();
    return current;
}

inline void grid_set_timing_threads(int threads) {
    if (threads > 0 && threads <= 1024) grid_timing_threads_ref() = threads;
}

inline dim3 grid_timing_dimms() {
    return dim3(grid_timing_threads_ref(), 1, 1);
}

// GRID_AUTOTUNE_THREAD_COUNT as a COMMA list ("32,64,96") for the in-process
// sweep. A single integer (the historical form) yields a one-element list;
// unset/empty yields an empty list (caller keeps the resolved default).
inline std::vector<int> grid_autotune_thread_list() {
    std::vector<int> out;
    const char *env = std::getenv("GRID_AUTOTUNE_THREAD_COUNT");
    if (env == nullptr || env[0] == '\0') return out;
    const char *p = env;
    while (*p != '\0') {
        char *endp = nullptr;
        long v = std::strtol(p, &endp, 10);
        if (endp == p) break;               // no progress: malformed tail
        if (v > 0 && v <= 1024) out.push_back(static_cast<int>(v));
        if (*endp == '\0') break;
        p = (*endp == ',') ? endp + 1 : endp + 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Shared timing loop for one (with-memory, compute-only) batch pair. Takes
// the invocations as lambdas — a function-style macro chokes on the commas
// inside `dim3(N,1,1)`.
//
// Hoisted into the common header so the per-algo batch TUs
// (timeGRiD_batch_<algo>.cu) and the monolithic timeGRiD_batch.cu can both
// share it. Must stay a template so each TU instantiates it locally
// (no .o symbol leakage across TUs).
// ---------------------------------------------------------------------------
template <int TEST_ITERS, typename WMFn, typename COFn>
__host__ void measure_batch_pair(const char *label, int NUM_TIMESTEPS, WMFn with_mem, COFn compute_only){
    struct timespec start, end;
    std::vector<double> times;
    times.reserve(TEST_ITERS);
    for(int iter = 0; iter < TEST_ITERS; iter++){
        clock_gettime(CLOCK_MONOTONIC,&start);
        with_mem();
        clock_gettime(CLOCK_MONOTONIC,&end);
        times.push_back(time_delta_us_timespec(start,end));
    }
    printf("[N:%d]: %s WITH MEMORY: ",NUM_TIMESTEPS,label); printStats(&times); times.clear();
    for(int iter = 0; iter < TEST_ITERS; iter++){
        clock_gettime(CLOCK_MONOTONIC,&start);
        compute_only();
        clock_gettime(CLOCK_MONOTONIC,&end);
        times.push_back(time_delta_us_timespec(start,end));
    }
    printf("[N:%d]: %s COMPUTE ONLY: ",NUM_TIMESTEPS,label); printStats(&times); times.clear();
}

// True when the kernel's requested dynamic shared memory exceeds the device's
// per-block cap (i.e. not even cudaFuncSetAttribute could open enough). Used
// by measure_* helpers to skip kernels that can't possibly run on this device
// (e.g. fdsva_so on g1_floating wants ~197 KB but sm_120 caps at ~100 KB).
inline bool grid_kernel_fits_device(size_t requested_bytes) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    int max_bytes = 0;
    if (cudaDeviceGetAttribute(&max_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) return false;
    return requested_bytes <= static_cast<size_t>(max_bytes);
}

// One-liner skip used at the top of each measure_<algo>_{single,batch}.
// Prints a parseable "<LABEL> SKIPPED" line (matches timing_parser.py null
// handling) and returns from the enclosing function when the kernel's
// requested smem exceeds the device cap. The smem-bytes constexpr name is
// passed as TOK so callers stay one line.
#define GRID_SKIP_IF_KERNEL_TOO_BIG(LABEL, TOK)                                          \
    do {                                                                                 \
        if (!grid_kernel_fits_device(grid::TOK<T>())) {                                  \
            printf("Single Call " LABEL " SKIPPED (kernel needs %zu bytes shared mem, " \
                   "exceeds device cap)\n", grid::TOK<T>());                             \
            return;                                                                      \
        }                                                                                \
    } while (0)
#define GRID_SKIP_BATCH_IF_KERNEL_TOO_BIG(LABEL, N, TOK)                                 \
    do {                                                                                 \
        if (!grid_kernel_fits_device(grid::TOK<T>())) {                                  \
            printf("[N:%d]: " LABEL " SKIPPED (kernel needs %zu bytes shared mem, "      \
                   "exceeds device cap)\n", (N), grid::TOK<T>());                        \
            return;                                                                      \
        }                                                                                \
    } while (0)

// ---------------------------------------------------------------------------
// run_all_tests<>: shared init / load / warmup / close skeleton.
// `do_timings` is the per-TU dispatcher (single or batch) — passes
// streams + device pointers + max timesteps so the dispatcher can pick
// whichever NUM_TIMESTEPS values it cares about.
// ---------------------------------------------------------------------------
// Shared body: given already-registered kernel attrs + allocated streams/robotModel,
// load inputs, warm up, run do_timings, and clean up. Split out so the monolith and
// per-algo (split-compile) entry points share one implementation.
template <typename T, int MAX_TIMESTEPS, typename DispatcherFn>
__host__ void run_all_tests_body(bool floating_base, DispatcherFn do_timings,
                                 cudaStream_t *streams, grid::robotModel<T> *d_robotModel){
    grid::gridData<T> *hd_data = grid::init_gridData<T,MAX_TIMESTEPS>();
    // Report the runtime-auto-fit workspace slot count (== MAX_TIMESTEPS when memory
    // is comfortable; smaller when init_gridData clamped the arena). The bench parses
    // this into JSON metadata so a slot-clamped timing cell is never silently compared
    // against an unclamped one.
    printf("workspace_timestep_slots=%d\n", hd_data->workspace_timestep_slots);

    // load q,qd,u — codegen's NUM_JOINTS already accounts for floating-base position dim;
    // strides match init_gridData allocs (NUM_JOINTS, 2*NUM_JOINTS, 3*NUM_JOINTS). The
    // floating_base flag is informational here; do not inflate strides on top of it.
    (void)floating_base;
    for(int k = 0; k < MAX_TIMESTEPS; k++){
        for (int ind = 0; ind < grid::NUM_JOINTS; ind++) {
            T val = getRand<double>();
            hd_data->h_q_qd_u[k*(3*grid::NUM_JOINTS) + ind] = val;
            hd_data->h_q_qd[k*(2*grid::NUM_JOINTS) + ind] = val;
            hd_data->h_q[k*(grid::NUM_JOINTS) + ind] = val;
        }
        for(int ind = 0; ind < grid::NUM_JOINTS; ind++){
            T val2 = getRand<double>(); T val3 = getRand<double>();
            hd_data->h_q_qd_u[k*(3*grid::NUM_JOINTS) + grid::NUM_JOINTS + ind] = val2;
            hd_data->h_q_qd_u[k*(3*grid::NUM_JOINTS) + 2*grid::NUM_JOINTS + ind] = val3;
            hd_data->h_q_qd[k*(2*grid::NUM_JOINTS) + grid::NUM_JOINTS + ind] = val2;
            hd_data->h_qdd[k*(grid::NUM_JOINTS) + ind] = val3;
        }
    }
    gpuErrchk(cudaMemcpy(hd_data->d_q_qd_u,hd_data->h_q_qd_u,3*grid::NUM_JOINTS*MAX_TIMESTEPS*sizeof(T),cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(hd_data->d_q_qd,hd_data->h_q_qd,2*grid::NUM_JOINTS*MAX_TIMESTEPS*sizeof(T),cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(hd_data->d_q,hd_data->h_q,grid::NUM_JOINTS*MAX_TIMESTEPS*sizeof(T),cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(hd_data->d_qdd,hd_data->h_qdd,grid::NUM_JOINTS*MAX_TIMESTEPS*sizeof(T),cudaMemcpyHostToDevice));
    gpuErrchk(cudaDeviceSynchronize());

    // GPU warmup: burn the GPU up to its SUSTAINED boost clock before timing, so the numbers do not
    // depend on the GPU's power/clock state at process start.
    //
    // ⚠ WHY TIME-BASED, NOT A FIXED ITERATION COUNT. This box cannot lock clocks (no root), and it idles
    // at 180 MHz vs a ~2415 MHz sustained boost — a 13x range. The old "5 iterations" warmup was
    // microseconds on a small robot and never left 180 MHz, so a MONOLITHIC binary (one long process)
    // drifted up to boost across its many algos while an ISOLATED per-algo binary measured its small
    // early batches cold — a systematic ~8% slowdown, uniform across algos (measured 2026-07-15). A
    // sustained burn reaches steady-state boost in ~0.66s here; we burn WARMUP_SECONDS (default 1.5s,
    // comfortable margin) so every process — monolithic or isolated-per-algo — times at the same clock.
    // Override at compile time with -DGRID_BENCH_WARMUP_SECONDS=<float>.
#ifndef GRID_BENCH_WARMUP_SECONDS
#define GRID_BENCH_WARMUP_SECONDS 1.5
#endif
    dim3 dimms = grid_timing_dimms();
    {
        struct timespec _w0, _wn;
        clock_gettime(CLOCK_MONOTONIC, &_w0);
        double _elapsed = 0.0;
        do {
#if GRID_HAS_INVERSE_DYNAMICS
            grid::inverse_dynamics<T,false,true>(hd_data,d_robotModel,nullptr,GRAVITY,MAX_TIMESTEPS,dim3(MAX_TIMESTEPS,1,1),dimms,streams);
#elif GRID_HAS_CRBA
            grid::crba<T>(hd_data,d_robotModel,MAX_TIMESTEPS,dim3(MAX_TIMESTEPS,1,1),dimms,streams);
#else
            (void)dimms; break;   // no core algo in this subset: nothing to warm with
#endif
            gpuErrchk(cudaDeviceSynchronize());
            clock_gettime(CLOCK_MONOTONIC, &_wn);
            _elapsed = (_wn.tv_sec - _w0.tv_sec) + (_wn.tv_nsec - _w0.tv_nsec) * 1e-9;
        } while (_elapsed < (double)(GRID_BENCH_WARMUP_SECONDS));
    }
    gpuErrchk(cudaDeviceSynchronize());

    do_timings(streams, d_robotModel, hd_data);

    // Silent-launch-failure guard (audit trail). A kernel that fails to LAUNCH
    // (e.g. register-limited above its occupancy cap at a high autotuned thread
    // count, or any "too many resources requested") does NOT abort — the timing
    // wrappers sync but don't check the error, so they would record a bogus-fast
    // time that the autotune argmin could then wrongly pick as "best". The
    // benchmarked kernels carry __launch_bounds__ (compiler fits registers), so
    // this should be rare, but surface ANY pending CUDA error LOUDLY here — on
    // stdout (in the per-cell log) and stderr (in the sweep log) with a distinct
    // [GRID_LAUNCH_ERROR] token — so the post-sweep silent-error audit can flag
    // and exclude this (robot,base,tier,threads) cell. Log-only: we do NOT change
    // the exit code (that would drop the cell's GOOD algos too) or any timing.
    cudaDeviceSynchronize();
    cudaError_t grid_launch_err = cudaGetLastError();
    if (grid_launch_err != cudaSuccess) {
        printf("[GRID_LAUNCH_ERROR] a kernel launch/exec failed during timing: %s "
               "(timings in this cell may be bogus — flagged for audit)\n",
               cudaGetErrorString(grid_launch_err));
        fflush(stdout);
        fprintf(stderr, "[GRID_LAUNCH_ERROR] %s\n", cudaGetErrorString(grid_launch_err));
    }

    grid::close_grid<T>(streams,d_robotModel,hd_data);
}

// Overload taking an explicit kernel-attr registration functor. A per-algo TU
// passes a functor that registers ONLY its own kernel (grid::init_grid_kernel_attr_<algo>),
// so the TU instantiates just that kernel instead of the whole ~35-kernel set the
// monolith init_grid_kernel_attrs forces (the OOM on big-humanoid solo compiles).
// Streams come from init_grid_streams (no attr registration).
template <typename T, int MAX_TIMESTEPS, typename DispatcherFn, typename AttrInitFn>
__host__ void run_all_tests(bool floating_base, DispatcherFn do_timings, AttrInitFn init_kernel_attrs){
    init_kernel_attrs();
    cudaStream_t *streams = grid::init_grid_streams<T>();
    grid::robotModel<T> *d_robotModel = grid::init_robotModel<T>();
    run_all_tests_body<T, MAX_TIMESTEPS>(floating_base, do_timings, streams, d_robotModel);
}

// Default: register EVERY algorithm kernel (the monolith path) -- used by the
// full batch/single bench TUs that launch all algos.
template <typename T, int MAX_TIMESTEPS, typename DispatcherFn>
__host__ void run_all_tests(bool floating_base, DispatcherFn do_timings){
    cudaStream_t *streams = grid::init_grid<T>();
    grid::robotModel<T> *d_robotModel = grid::init_robotModel<T>();
    run_all_tests_body<T, MAX_TIMESTEPS>(floating_base, do_timings, streams, d_robotModel);
}

inline bool parse_floating_base_arg(int argc, const char **argv){
    bool floating_base = false;
    if (argc > 1 && argv[1][0] == 'T') {floating_base = true; printf("Floating Base = True\n");}
    else {printf("Floating Base = False\n");}
    return floating_base;
}
