// Compile-only probes of the template arguments of the host wrappers
// (test_cuda_mujoco_flag_slots.py). Each -DPROBE_* adds calls. Together they either compile
// to the instantiations the test names or fail with one static_assert per call.
#include "grid.cuh"
using T = float;
constexpr auto ALL = grid::GRID_DATA_ALL;
// Taking the address of an instantiation keeps its symbol in the object, where the test reads
// the template arguments nvcc gave it.
template <typename F> void keep(F f) { static volatile F kept; kept = f; }
// A wrapper in its three forms: batched, compute-only (no streams) and timing. The template
// arguments after T are the caller's.
#define EACH(F, ...) keep(&grid::F<T, __VA_ARGS__>); keep(&grid::F##_compute_only<T, __VA_ARGS__>); keep(&grid::F##_single_timing<T, __VA_ARGS__>);
#define FORCE(F, ...) EACH(F, __VA_ARGS__) \
    grid::F<T, __VA_ARGS__>(d, m, nullptr, g, 1, blocks, threads, s); \
    grid::F##_compute_only<T, __VA_ARGS__>(d, m, nullptr, g, 1, blocks, threads); \
    grid::F##_single_timing<T, __VA_ARGS__>(d, m, nullptr, g, 1, blocks, threads, s);
#define GRAVITY(F, ...) EACH(F, __VA_ARGS__) \
    grid::F<T, __VA_ARGS__>(d, m, g, 1, blocks, threads, s); \
    grid::F##_compute_only<T, __VA_ARGS__>(d, m, g, 1, blocks, threads); \
    grid::F##_single_timing<T, __VA_ARGS__>(d, m, g, 1, blocks, threads, s);
#define PLAIN(F, ...) EACH(F, __VA_ARGS__) \
    grid::F<T, __VA_ARGS__>(d, m, 1, blocks, threads, s); \
    grid::F##_compute_only<T, __VA_ARGS__>(d, m, 1, blocks, threads); \
    grid::F##_single_timing<T, __VA_ARGS__>(d, m, 1, blocks, threads, s);

void probe(grid::gridData<T> *d, const grid::robotModel<T> *m, cudaStream_t *s) {
    const dim3 blocks(1), threads(64);
    const T g = T(-9.81);
#ifdef PROBE_FIRST_ORDER_MUJOCO
    // The call of the 0.7.8 review. Without the flag in the template its `true` was RESOURCE_TIER 1.
    FORCE(inverse_dynamics_gradient, true, false, ALL, true)
#endif
#ifdef PROBE_FORWARD_MUJOCO
    FORCE(forward_dynamics_gradient, false, ALL, true)
#endif
#ifdef PROBE_SECOND_ORDER_MUJOCO
    FORCE(idsva_so, ALL, true)
    FORCE(fdsva_so, ALL, true)
#endif
#ifdef PROBE_TIERS
    // Every way to name a tier, each after the flag, and the default of both.
    FORCE(inverse_dynamics, true, false, ALL, false, 1)
    keep(&grid::inverse_dynamics<T, true, false, ALL, true, grid::TIER_MINIMAL>);
    keep(&grid::inverse_dynamics_compute_only<T, true, false, ALL, true, grid::launch_cfg<grid::GRID_ALGO_INVERSE_DYNAMICS>::TIER>);
    keep(&grid::inverse_dynamics<T>);
    keep(&grid::inverse_dynamics<T, true, false, ALL, true>);
    grid::inverse_dynamics<T, true, false, ALL, true>(d, m, nullptr, g, 1, blocks, threads, s);
    void (*address)(grid::gridData<T> *, const grid::robotModel<T> *, T *, const T, const int, const dim3, const dim3, cudaStream_t *)
        = &grid::inverse_dynamics<T, false, false, ALL, false, 2>;
    keep(address);
    address(d, m, nullptr, g, 1, blocks, threads, s);
#endif
#ifdef PROBE_WRONG_KIND
    // An integer where the flag goes. Before 0.7.8 this is how a tier was passed to a wrapper
    // that left the flag out, and a 1 there selected the MuJoCo convention where the flag was.
    keep(&grid::inverse_dynamics<T, true, false, ALL, 1>);
    keep(&grid::inverse_dynamics_compute_only<T, true, false, ALL, grid::TIER_LITE>);
    keep(&grid::f_ext_gradient<T, false, ALL, grid::TIER_MINIMAL>);
    keep(&grid::idsva_so_single_timing<T, ALL, grid::launch_cfg<grid::GRID_ALGO_IDSVA_SO>::TIER>);
    // A Boolean where the tier goes.
    keep(&grid::forward_dynamics_gradient<T, false, ALL, false, true>);
    keep(&grid::fdsva_so_compute_only<T, ALL, false, false>);
#endif
#ifdef PROBE_UNCONVERTED_MUJOCO
    // No robot has a MuJoCo kernel for these.
    PLAIN(f_ext_gradient, false, ALL, true)
    PLAIN(f_ext_gradient_dq, false, ALL, true)
    GRAVITY(inverse_dynamics_regressor_gradient, false, ALL, true)
#endif
}
