// Test runner for the CUDA FD parameter-gradient kernel (dqdd/dpi = -Minv . Y).
//
// Mirrors `cuda_regressor_smoke_runner.cu` and invokes
// `forward_dynamics_parameter_gradient` (host launcher). R2: the output
// d_dqdd_dpi is now a gridData field (hd_data->d_dqdd_dpi, nv x 10*NUM_BODIES);
// the host copies it back into hd_data->h_dqdd_dpi, which this runner reads
// directly. Used by `test_cuda_fd_parameter_gradient` to validate the CUDA
// emission against `RBDReference.forward_dynamics_parameter_gradient` (numpy reference).
//
// Input block is q|qd|u (positions, velocities, torques) packed into the
// q_qd_u host buffer in the standard floating-aware layout.

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "grid.cuh"

#ifndef GRID_CUDA_FPG_TEST_THREADS
#define GRID_CUDA_FPG_TEST_THREADS 64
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
void print_flat(const std::string &name, const T *data, int rows, int cols) {
    std::cout << "BEGIN " << name << " " << rows << " " << cols << "\n";
    std::cout << std::setprecision(10);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (c) std::cout << " ";
            std::cout << static_cast<double>(data[r * cols + c]);
        }
        std::cout << "\n";
    }
    std::cout << "END " << name << "\n";
}

template <typename T>
int run(const int _req_threads) {
    const T gravity = static_cast<T>(-9.81);
    const dim3 block_dimms(1, 1, 1);
    const int _nthreads = _req_threads < grid::MAX_PERF_LEVEL_THREADS ? _req_threads : grid::MAX_PERF_LEVEL_THREADS;
    const dim3 thread_dimms(_nthreads, 1, 1);

    const int nv = grid::NUM_VEL;
    const int nb = grid::NUM_BODIES;
    const int out_rows = nv;
    const int out_cols = 10 * nb;
    const int out_size = out_rows * out_cols;

    // R1 (2026-10-12): streams + only the kernels this runner launches (the
    // aggregate init_grid<T>() address-took, i.e. compiled, every kernel in the header).
    cudaStream_t *streams = grid::init_grid_streams<T>();
    gpuErrchk(grid::init_grid_kernel_attr_forward_dynamics_parameter_gradient_checked<T>());
    grid::robotModel<T> *d_robot_model = grid::init_robotModel<T>();
    grid::gridData<T> *hd_data = grid::init_gridData<T, 1>();

    // q|qd|u into the q_qd_u host buffer. Canonical layout (Q_QD_U_STRIDE == 3*NUM_POS):
    // each field gets a NUM_POS(=nq)-wide slot -> q@0, qd@nq, u@2*nq (the kernel reads
    // s_u at 2*NUM_POS). Fixed-base nq==nv makes this byte-identical to the old nv-based
    // u@nq+nv; FLOATING nq>nv needs the nq-based 2*NUM_POS offset (else u is read shifted
    // by nq-nv -> wrong torque input -> globally wrong dqdd/dpi).
    read_vector(hd_data->h_q_qd_u, grid::NUM_POS);
    read_vector(&hd_data->h_q_qd_u[grid::NUM_POS], grid::NUM_VEL);
    read_vector(&hd_data->h_q_qd_u[2 * grid::NUM_POS], grid::NUM_VEL);

    // R2: output lives in gridData (hd_data->d_dqdd_dpi / hd_data->h_dqdd_dpi);
    // the host launcher copies device->host into hd_data->h_dqdd_dpi.
    grid::forward_dynamics_parameter_gradient<T>(
        hd_data, d_robot_model, nullptr, gravity, 1, block_dimms, thread_dimms, streams
    );
    gpuErrchk(cudaPeekAtLastError());
    const T *h_out = hd_data->h_dqdd_dpi;

    int first_bad = -1;
    for (int i = 0; i < out_size; ++i) {
        if (first_bad < 0 && !std::isfinite(static_cast<double>(h_out[i]))) first_bad = i;
    }
    if (first_bad >= 0) {
        std::cerr << "Non-finite FD param-grad output at " << first_bad << std::endl;
    }

    T config[5];
    config[0] = static_cast<T>(grid::NUM_POS);
    config[1] = static_cast<T>(grid::NUM_VEL);
    config[2] = static_cast<T>(grid::NUM_BODIES);
    config[3] = static_cast<T>(grid::NUM_JOINTS);
    config[4] = static_cast<T>(grid::FORWARD_DYNAMICS_PARAMETER_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>());

    print_flat("fpg_config", config, 1, 5);
    print_flat("forward_dynamics_parameter_gradient", h_out, out_rows, out_cols);

    grid::close_grid<T>(streams, d_robot_model, hd_data);
    return 0;
}

int main(int argc, char **argv) {
    // Optional argv[1] = requested block thread count, so the test can vary it
    // without changing the compile command. Absent or non-positive: the default.
    int req_threads = GRID_CUDA_FPG_TEST_THREADS;
    if (argc > 1) {
        const int requested = std::atoi(argv[1]);
        if (requested > 0) {
            req_threads = requested;
        }
    }
    return run<float>(req_threads);
}
