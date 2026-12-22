// A launch the runtime refuses must reach the caller; a later sync does not report it. A
// block of zero threads is refused by every device, so no fault injection is needed.
#include "grid.cuh"
#include <cmath>
#include <cstring>
using T = float;
constexpr int N = 4;

static bool filled(const T *x, int n, T value) { for (int i = 0; i < n; i++) if (x[i] != value) return false; return true; }

int main(int argc, char **argv) {
    const bool fk_only = argc > 1 && !strcmp(argv[1], "fk_refused");
    cudaStream_t *streams = grid::init_grid<T>();
    grid::robotModel<T> *robot = grid::init_robotModel<T>();
    grid::gridData<T> *data = grid::init_gridData<T, N>();
    const int nq = grid::NUM_POS, pose = 7*N;
    for (int k = 0; k < N; k++) for (int j = 0; j < nq; j++) data->h_q_qd_u[3*grid::NUM_JOINTS*k + j] = T(0.1)*(j + 1) - T(0.05)*k;
    T *d_q, *d_pose, h_q[N*grid::NUM_POS], want[pose], got[pose];
    for (int k = 0; k < N; k++) for (int j = 0; j < nq; j++) h_q[k*nq + j] = data->h_q_qd_u[3*grid::NUM_JOINTS*k + j];
    cudaMalloc(&d_q, sizeof(h_q)); cudaMalloc(&d_pose, sizeof(want));
    cudaMemcpy(d_q, h_q, sizeof(h_q), cudaMemcpyHostToDevice);
    auto fk = [&](int threads, T *out) {
        for (int i = 0; i < pose; i++) out[i] = T(-77);
        cudaMemcpy(d_pose, out, sizeof(want), cudaMemcpyHostToDevice);
        grid::ee_pose_fk_batched<T>(d_pose, d_q, N, robot, threads);
        const int recorded = (int)grid_last_error(), sync = (int)cudaDeviceSynchronize();
        const int consumed = (int)grid_consume_last_error();
        cudaMemcpy(out, d_pose, sizeof(want), cudaMemcpyDeviceToHost);
        printf("fk threads=%d recorded=%d sync=%d consumed=%d poison=%d\n", threads, recorded, sync, consumed, filled(out, pose, T(-77)));
        fflush(stdout);
    };
    if (fk_only) { fk(0, got); printf("survived\n"); return 0; }

    fk(32, want);
    fk(5000, got); printf("fk_wide_same=%d\n", !memcmp(want, got, sizeof(want)));
    fk(0, got); fk(32, got); printf("fk_same=%d\n", !memcmp(want, got, sizeof(want)));
    return 0;
}
