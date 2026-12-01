// Public sphere declarations from the 0.7.4 candidate, slider_fixed_tool fixture.
constexpr int NUM_COLLISION_SPHERES = 2;
__device__ __constant__ int   sphere_anchor[2] = {0, 0};
__device__ __constant__ float sphere_offset[6] = {0.0f, 0.0f, 0.0f, 0.04f, 0.01f, 0.02f};
__device__ __constant__ float sphere_radius[2] = {0.031f, 0.031f};
