#include "grid.cuh"

namespace gc = grid_collision;
constexpr int spheres = gc::NUM_COLLISION_SPHERES;
constexpr int row_size = 1 + 3 * spheres;  // minimum clearance, then world centres

// Each block owns one pose. Every thread enters the cooperative GRiD operation.
__global__ void clearance(const grid::robotModel<float>* model, const float* q, float* rows) {
    __shared__ float distance[spheres], normal[3 * spheres], centres[3 * spheres], radii[spheres];
    __shared__ int partner[spheres];
    gc::self_collision_distance<float, grid::TIER_SHARED>(
        distance, normal, partner, q + blockIdx.x * grid::NUM_POS, model, centres, radii);

    float* row = rows + blockIdx.x * row_size;
    if (threadIdx.x == 0) {
        float nearest = distance[0];
        for (int i = 1; i < spheres; ++i) nearest = fminf(nearest, distance[i]);
        row[0] = nearest;
    }
    for (int i = threadIdx.x; i < 3 * spheres; i += blockDim.x) row[1 + i] = centres[i];
}

// Plain C interface for NumPy-owned host arrays. Return a CUDA error message on failure.
extern "C" __attribute__((visibility("default"))) const char* go2_clearance(
        const float* q, int batch, int nq, int ns, float* rows) {
    if (batch < 1 || nq != grid::NUM_POS || ns != spheres)
        return "pose or sphere count disagrees with the compiled model";

    grid::robotModel_owner<float> model;
    cudaError_t error = model.init();
    if (error != cudaSuccess) return cudaGetErrorString(error);

    const size_t inputs = size_t(batch) * nq;
    const size_t outputs = size_t(batch) * row_size;
    float* buffer = nullptr;
    error = cudaMalloc(&buffer, (inputs + outputs) * sizeof(float));
    if (error != cudaSuccess) return cudaGetErrorString(error);
    error = cudaMemcpy(buffer, q, inputs * sizeof(float), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) {
        constexpr size_t shared = grid::MULTI_TARGET_POSITION_DYNAMIC_SHARED_MEM_BYTES<float, grid::TIER_SHARED>();
        clearance<<<batch, 128, shared>>>(model.get(), buffer, buffer + inputs);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess)
        error = cudaMemcpy(rows, buffer + inputs, outputs * sizeof(float), cudaMemcpyDeviceToHost);
    cudaError_t cleanup = cudaFree(buffer);
    if (error == cudaSuccess) error = cleanup;
    return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}
