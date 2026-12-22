// First-order gradient kernels at every resource tier. usage: <out> <id|fd> <tier> <threads> <input> <states>
// Input rows hold q, qd and u at 0, nq and 2 nq; output is one column-major nv x 2nv matrix per state.
#include "grid.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using T = TEST_SCALAR;
constexpr int NV = grid::NUM_VEL, ROW = 3 * grid::NUM_POS;
using Kernel = void (*)(T *, unsigned char *, const T *, int, const grid::robotModel<T> *, T *, T, int);

static void ok(cudaError_t e, const char *what) {
    if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); exit(2); }
}

template <int TIER> void launch(bool fd, int states, int threads, T *out, unsigned char *workspace, const T *x, const grid::robotModel<T> *model) {
    const size_t bytes = fd ? grid::FORWARD_DYNAMICS_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T, TIER>()
                            : grid::INVERSE_DYNAMICS_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T, TIER>();
    Kernel kernel = fd ? (Kernel)grid::forward_dynamics_gradient_kernel<T, TIER> : (Kernel)grid::inverse_dynamics_gradient_kernel<T, TIER>;
    ok(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes), "shared memory");
    kernel<<<states, threads, bytes>>>(out, workspace, x, ROW, model, nullptr, T(-9.81), states);
    ok(cudaGetLastError(), "launch"); ok(cudaDeviceSynchronize(), "run");
}

int main(int argc, char **argv) {
    if (argc != 7) return 1;
    const bool fd = !strcmp(argv[2], "fd"); const int tier = atoi(argv[3]), threads = atoi(argv[4]), states = atoi(argv[6]);
    std::vector<T> in((size_t)states * ROW), result((size_t)states * 2 * NV * NV);
    FILE *f = fopen(argv[5], "rb"); if (!f || fread(in.data(), sizeof(T), in.size(), f) != in.size()) return 1; fclose(f);
    T *x, *out; unsigned char *workspace; const size_t scratch = (size_t)states * grid::GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>();
    ok(cudaMalloc(&x, in.size() * sizeof(T)), "alloc"); ok(cudaMalloc(&out, result.size() * sizeof(T)), "alloc"); ok(cudaMalloc(&workspace, scratch), "alloc");
    ok(cudaMemset(out, 0xff, result.size() * sizeof(T)), "poison"); ok(cudaMemset(workspace, 0xff, scratch), "poison");
    ok(cudaMemcpy(x, in.data(), in.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    grid::robotModel<T> *model = nullptr; ok(grid::init_robotModel_checked<T>(&model), "model");
    if (tier == 0) launch<0>(fd, states, threads, out, workspace, x, model);
    else if (tier == 1) launch<1>(fd, states, threads, out, workspace, x, model);
    else launch<2>(fd, states, threads, out, workspace, x, model);
    ok(cudaMemcpy(result.data(), out, result.size() * sizeof(T), cudaMemcpyDeviceToHost), "copy");
    ok(cudaFree(x), "free"); ok(cudaFree(out), "free"); ok(cudaFree(workspace), "free"); grid::free_robotModel(model);
    f = fopen(argv[1], "wb"); if (!f || fwrite(result.data(), sizeof(T), result.size(), f) != result.size()) return 1;
    return fclose(f);
}
