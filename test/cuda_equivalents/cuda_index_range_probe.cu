// Compile-only probes of the end-effector index of the plant cost templates
// (test_cuda_index_range_probe.py). -DPROBE_EE=<index> with -DPROBE_KERNEL or -DPROBE_DEVICE.
// A valid index compiles; an index the header has no end effector for stops at a static_assert.
#include "grid.cuh"
using T = float;
template <typename F> void keep(F f) { static volatile F kept; kept = f; }
// The device templates are instantiated from a kernel of the probe's own.
template <int E>
__global__ void probe_device(T *out, const T *q, const T *p_des, const T *w, T *pose, T *jacobian, T *scratch, const grid::robotModel<T> *model) {
#ifdef PROBE_DEVICE
    grid_plant::ee_pos_cost<T, E>(out, q, p_des, w, pose, scratch, model);
    grid_plant::ee_pos_cost_gradient<T, E>(out, q, p_des, w, pose, jacobian, scratch, model);
    grid_plant::ee_pos_cost_hessian<T, E, false, true>(out, q, p_des, w, pose, jacobian, nullptr, scratch, model);
#endif
}
void probe() {
#ifdef PROBE_KERNEL
    keep(&grid_plant::ee_pos_cost_kernel<T, PROBE_EE>);
#endif
#ifdef PROBE_DEVICE
    keep(&probe_device<PROBE_EE>);
#endif
}
