// A timing wrapper against the batched wrapper of the same operation, same flag, same input, one state,
// one repetition, float64. Repetition 0 of a timing kernel writes 0 to the first entry of each input it
// reloads, so the inputs have 0 there and both wrappers compute on the same numbers.
// rows.inc is written by test_cuda_timing_kernels.py: one CMP(...) line per wrapper and flag.
// The comparison is from lane V4b's reproducer of December 23, 2026.
#include "grid.cuh"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
using T = double; using namespace grid; constexpr auto ALL = GRID_DATA_ALL;
// The wrappers launch with the kernel's dynamic shared memory; allow it for every kernel here.
extern "C" cudaError_t __real___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void **, size_t, cudaStream_t);
extern "C" cudaError_t __wrap___cudaLaunchKernel(cudaKernel_t k, dim3 b, dim3 t, void **a, size_t s, cudaStream_t q) {
    if (s) cudaFuncSetAttribute((const void *)k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)s);
    return __real___cudaLaunchKernel(k, b, t, a, s, q);
}
int main() {
    auto *s = init_grid_streams<T>(); auto *m = init_robotModel<T>(); auto *d = init_gridData<T>(1);
    srand(3); auto r = [] { return 1.6 * rand() / RAND_MAX - .8; };
    std::vector<T> x(3 * NUM_JOINTS), a(NUM_JOINTS);
    for (auto &v : x) v = r();
    for (auto &v : a) v = r();
    x[0] = 0; a[0] = 0;
#ifdef FLOATING_BASE
    double n = 0; for (int i = 3; i < 7; i++) n += x[i] * x[i];
    for (int i = 3; i < 7; i++) x[i] /= sqrt(n);
#endif
    x[2 * NUM_JOINTS - 1] = x[3 * NUM_JOINTS - 1] = 0; a[NUM_JOINTS - 1] = 0;
    memcpy(d->h_q_qd_u, x.data(), x.size() * sizeof(T)); memcpy(d->h_q_qd, x.data(), 2 * NUM_JOINTS * sizeof(T));
    memcpy(d->h_q, x.data(), NUM_JOINTS * sizeof(T)); memcpy(d->h_qdd, a.data(), NUM_JOINTS * sizeof(T));
    const dim3 one(1, 1, 1), th(64, 1, 1); T *const none = nullptr;
    auto get = [&](const char *what, T *p, size_t c, auto call) {
        cudaMemset(p, 255, c * sizeof(T)); call(); cudaDeviceSynchronize();
        cudaError_t e = cudaGetLastError(); if (e) { printf("ERROR %s %s\n", what, cudaGetErrorString(e)); exit(1); }
        std::vector<T> v(c); cudaMemcpy(v.data(), p, c * sizeof(T), cudaMemcpyDeviceToHost); return v; };
    auto far = [](const std::vector<T> &u, const std::vector<T> &w, double &g) {
        double e = 0; g = 0;
        for (size_t i = 0; i < u.size(); i++) { e = fmax(e, fabs(u[i] - w[i])); g = fmax(g, fabs(w[i])); if (!(u[i] == u[i]) || !(w[i] == w[i])) e = INFINITY; }
        return e; };
#define X(...) __VA_ARGS__
#define NO
#define CMP(F, p, c, T1, A1, FLAG) { \
    auto want = get(#F, p, c, [&] { F<T, T1 ALL, FLAG>(d, m, A1 1, one, th, s); }); \
    auto got = get(#F "_single_timing", p, c, [&] { F##_single_timing<T, T1 ALL, FLAG>(d, m, A1 1, one, th, s); }); \
    double g; double e = far(got, want, g); \
    printf("ROW %s %s entries %zu difference %.3e largest %.3e\n", #F, #FLAG, (size_t)(c), e, g); }
#include "rows.inc"
    return 0;
}
