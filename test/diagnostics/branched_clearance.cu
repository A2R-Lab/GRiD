#include "grid.cuh"

// Three independent sliders, one sphere per body. Every lane enters the same
// generated distance-and-gradient call; the input and outputs are on device.
__global__ void clearance(const grid::robotModel<float>* model, const float* q,
                          float* distance, float* normal, int* partner, float* gradient) {
    constexpr int n = grid_collision::NUM_COLLISION_SPHERES;
    static_assert(n == 3 && grid::NUM_VEL == 3);
    __shared__ float centres[3*n], radii[n], jacobian[3*n*grid::NUM_VEL];
    grid_collision::self_collision_distance_gradient(distance, gradient, q, model,
                                                      centres, radii, normal, partner, jacobian);
}

extern "C" __attribute__((visibility("default"))) int evaluate(
        const float* q, float* distance, float* normal, int* partner, float* gradient) {
    grid::robotModel_owner<float> model;
    auto err = model.init();
    if (err != cudaSuccess) return int(err);
    clearance<<<1, 128>>>(model.get(), q, distance, normal, partner, gradient);
    err = cudaGetLastError();
    return int(err == cudaSuccess ? cudaDeviceSynchronize() : err);
}
