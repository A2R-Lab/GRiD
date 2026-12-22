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
#ifdef PROBE_UNCONVERTED_MUJOCO
    // No robot has a MuJoCo kernel for these.
    PLAIN(f_ext_gradient, false, ALL, true)
    PLAIN(f_ext_gradient_dq, false, ALL, true)
    GRAVITY(inverse_dynamics_regressor_gradient, false, ALL, true)
#endif
}
