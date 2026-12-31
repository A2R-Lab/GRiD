// Both integrator-gradient host wrappers at every resource tier, one block per
// state, on an arena whose slot count the environment caps
// (GRID_WORKSPACE_TIMESTEP_SLOTS). Writes one record per case, in case order.
#include "grid.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
using T = GRID_T;
constexpr int B = GRID_BATCH;
// Every host wrapper takes the output convention before the tier. Of the kernels, only those
// of a floating base have the parameter.
#define WRAPPER_ARGS T, IT, grid::GRID_DATA_ALL, MJX, TIER
#ifdef WITH_MJX
#define KERNEL_ARGS T, IT, TIER, MJX
#else
#define KERNEL_ARGS T, IT, TIER
#endif

struct Run {
    grid::gridData<T> *data;
    grid::robotModel<T> *model;
    cudaStream_t *streams;
    FILE *out;
    unsigned threads;
    int cases = 0;
};

static void save(Run &r, const T *values, size_t n) {
    if (fwrite(values, sizeof(T), n, r.out) != n) { fprintf(stderr, "short write\n"); exit(3); }
}

template <grid::IntegratorType IT, bool MJX, int TIER>
void both(Run &r) {
    const dim3 blocks(B, 1, 1), threads(r.threads, 1, 1);
    const T gravity = static_cast<T>(-9.81), dt = static_cast<T>(0.01);
    const size_t dab = (size_t)6 * grid::NUM_VEL * grid::NUM_VEL * B;
    const size_t x = (size_t)(grid::NUM_POS + grid::NUM_VEL) * B;
    // The header registers the default tier only.
    const size_t shared = grid::INTEGRATOR_DU_DYNAMIC_SHARED_MEM_BYTES<T, TIER>();
    gpuErrchk(cudaFuncSetAttribute((const void *)&grid::integrator_gradient_kernel<KERNEL_ARGS>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    gpuErrchk(cudaFuncSetAttribute((const void *)&grid::integrator_with_gradient_kernel<KERNEL_ARGS>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    // NaN bytes first: a kernel that never ran cannot pass for one that did.
    std::memset(r.data->h_dAB, 0xff, dab * sizeof(T));
    grid::integrator_gradient<WRAPPER_ARGS>(r.data, r.model, nullptr, gravity, dt, B, blocks, threads, r.streams);
    gpuErrchk(cudaDeviceSynchronize());
    save(r, r.data->h_dAB, dab);
    std::memset(r.data->h_dAB, 0xff, dab * sizeof(T));
    std::memset(r.data->h_x_kp1, 0xff, x * sizeof(T));
    grid::integrator_with_gradient<WRAPPER_ARGS>(r.data, r.model, nullptr, gravity, dt, B, blocks, threads, r.streams);
    gpuErrchk(cudaDeviceSynchronize());
    save(r, r.data->h_dAB, dab);
    save(r, r.data->h_x_kp1, x);
    ++r.cases;
}

template <grid::IntegratorType IT, bool MJX>
void tiers(Run &r) {
    both<IT, MJX, grid::TIER_SHARED>(r);
    both<IT, MJX, grid::TIER_LITE>(r);
    both<IT, MJX, grid::TIER_MINIMAL>(r);
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    Run r;
    r.threads = (unsigned)atoi(argv[3]);
    r.streams = grid::init_grid_streams<T>();
    r.model = grid::init_robotModel<T>();
    r.data = grid::init_gridData<T, B>();
    r.out = fopen(argv[2], "wb");
    FILE *in = fopen(argv[1], "rb");
    const size_t n = (size_t)3 * grid::NUM_JOINTS * B;
    if (!in || !r.out || fread(r.data->h_q_qd_u, sizeof(T), n, in) != n) return 4;
    fclose(in);
    tiers<grid::IntegratorType::VARIANT, WITH_CONVENTION>(r);
    fclose(r.out);
    printf("OK cases=%d slots=%d uses_workspace=%d\n", r.cases, r.data->workspace_timestep_slots,
           grid::GRID_INTEGRATOR_GRADIENT_USES_WORKSPACE);
    grid::close_grid<T>(r.streams, r.model, r.data);
    return 0;
}
