// CUDA equivalence runner for the inertial-parameter identification family on a
// robot with a SPHERICAL (ball) joint: the joint-torque regressor Y, its state
// derivative dY/dx and the forward-dynamics parameter gradient dqdd/dpi.
//
// Input on stdin (one value stream, whitespace separated):
//   gravity  use_f_ext(0|1)
//   q (NUM_POS)  qd (NUM_VEL)  qdd (NUM_VEL)  u (NUM_VEL)  f_ext (6*NUM_BODIES)
// The q|qd|x host block has three NUM_POS-wide slots (Q_QD_U_STRIDE == 3*NUM_POS):
// a ball joint has four position coordinates and three velocity slots, so
// NUM_POS > NUM_VEL on a FIXED base and a velocity-width offset would misplace
// the third vector. f_ext is link-frame [angular; linear] per body and only
// reaches the parameter gradient (when use_f_ext is 1).
//
// Output blocks:
//   regressor_config                     1 x 4  (NUM_POS, NUM_VEL, NUM_BODIES, NUM_JOINTS)
//   regressor                            NUM_VEL x 10*NUM_BODIES (row-major)
//   regressor_gradient                   2*NUM_VEL*NUM_VEL x 10*NUM_BODIES (dq half, dqd half)
//   forward_dynamics_parameter_gradient  NUM_VEL x 10*NUM_BODIES (row-major)
// The scalar type is selected at run time from GRID_EQUIV_T (float | double).
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "grid.cuh"

int g_num_threads = 0;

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
    std::cout << std::setprecision(17);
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
void require_finite(const std::string &name, const T *data, int count) {
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(static_cast<double>(data[i]))) {
            std::cerr << "Non-finite " << name << " output at " << i << std::endl;
            std::exit(3);
        }
    }
}

template <typename T>
int run() {
    const int nq = grid::NUM_POS;
    const int nv = grid::NUM_VEL;
    const int nb = grid::NUM_BODIES;
    const int cols = 10 * nb;

    const dim3 block_dimms(1, 1, 1);
    const int requested = g_num_threads > 0 ? g_num_threads : 64;
    const int threads = requested < grid::MAX_PERF_LEVEL_THREADS ? requested : grid::MAX_PERF_LEVEL_THREADS;
    const dim3 thread_dimms(threads, 1, 1);

    cudaStream_t *streams = grid::init_grid_streams<T>();
    gpuErrchk(grid::init_grid_kernel_attr_inverse_dynamics_regressor_checked<T>());
    gpuErrchk(grid::init_grid_kernel_attr_inverse_dynamics_regressor_gradient_checked<T>());
    gpuErrchk(grid::init_grid_kernel_attr_forward_dynamics_parameter_gradient_checked<T>());
    grid::robotModel<T> *d_robot_model = grid::init_robotModel<T>();
    grid::gridData<T> *hd_data = grid::init_gridData<T, 1>();

    T header[2];
    read_vector(header, 2);
    const T gravity = header[0];
    const bool use_f_ext = header[1] != static_cast<T>(0);
    std::vector<T> q(nq), qd(nv), qdd(nv), u(nv), f_ext(6 * nb);
    read_vector(q.data(), nq);
    read_vector(qd.data(), nv);
    read_vector(qdd.data(), nv);
    read_vector(u.data(), nv);
    read_vector(f_ext.data(), 6 * nb);

    auto load_state = [&](const std::vector<T> &third) {
        for (int i = 0; i < 3 * nq; ++i) hd_data->h_q_qd_u[i] = static_cast<T>(0);
        for (int i = 0; i < nq; ++i) hd_data->h_q_qd_u[i] = q[i];
        for (int i = 0; i < nv; ++i) hd_data->h_q_qd_u[nq + i] = qd[i];
        for (int i = 0; i < nv; ++i) hd_data->h_q_qd_u[2 * nq + i] = third[i];
    };

    T config[4] = {static_cast<T>(nq), static_cast<T>(nv), static_cast<T>(nb),
                   static_cast<T>(grid::NUM_JOINTS)};
    print_flat("regressor_config", config, 1, 4);

    load_state(qdd);
    grid::inverse_dynamics_regressor<T>(
        hd_data, d_robot_model, gravity, 1, block_dimms, thread_dimms, streams);
    gpuErrchk(cudaPeekAtLastError());
    require_finite("regressor", hd_data->h_Y, nv * cols);
    print_flat("regressor", hd_data->h_Y, nv, cols);

    load_state(qdd);
    grid::inverse_dynamics_regressor_gradient<T>(
        hd_data, d_robot_model, gravity, 1, block_dimms, thread_dimms, streams);
    gpuErrchk(cudaPeekAtLastError());
    require_finite("regressor_gradient", hd_data->h_dY_dx, 2 * nv * nv * cols);
    print_flat("regressor_gradient", hd_data->h_dY_dx, 2 * nv * nv, cols);

    T *d_f_ext = nullptr;
    if (use_f_ext) {
        gpuErrchk(cudaMalloc(&d_f_ext, 6 * nb * sizeof(T)));
        gpuErrchk(cudaMemcpy(d_f_ext, f_ext.data(), 6 * nb * sizeof(T), cudaMemcpyHostToDevice));
    }
    load_state(u);
    grid::forward_dynamics_parameter_gradient<T>(
        hd_data, d_robot_model, d_f_ext, gravity, 1, block_dimms, thread_dimms, streams);
    gpuErrchk(cudaPeekAtLastError());
    require_finite("forward_dynamics_parameter_gradient", hd_data->h_dqdd_dpi, nv * cols);
    print_flat("forward_dynamics_parameter_gradient", hd_data->h_dqdd_dpi, nv, cols);
    if (d_f_ext != nullptr) {
        gpuErrchk(cudaFree(d_f_ext));
    }

    grid::close_grid<T>(streams, d_robot_model, hd_data);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1) {
        const int requested = std::atoi(argv[1]);
        g_num_threads = requested > 0 ? requested : 0;
    }
    const char *equiv_t = std::getenv("GRID_EQUIV_T");
    if (equiv_t != nullptr && std::string(equiv_t) == "double") {
        return run<double>();
    }
    return run<float>();
}
