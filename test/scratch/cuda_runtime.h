#pragma once
// Host-only types for runtime.h and the instrumented header. Never linked to CUDA.
#include <cstddef>
#define CUDART_VERSION 13020  // exercise the opt-in shared-memory limit
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) double2 { double x, y; };
struct uint3 { unsigned x, y, z; };
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x=1, unsigned y=1, unsigned z=1) : x(x), y(y), z(z) {}
};
using cudaStream_t = void *;
enum cudaError_t { cudaSuccess, cudaErrorInvalidValue, cudaErrorMemoryAllocation,
                   cudaErrorInvalidConfiguration=9, cudaErrorInvalidDevice, cudaErrorLaunchFailure };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
enum cudaDeviceAttr { cudaDevAttrMaxSharedMemoryPerBlock, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                      cudaDevAttrMaxAccessPolicyWindowSize, cudaDevAttrMaxPersistingL2CacheSize };
enum cudaLimit { cudaLimitPersistingL2CacheSize };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize };
struct cudaFuncAttributes { int maxThreadsPerBlock; };
enum cudaMemoryType { cudaMemoryTypeHost, cudaMemoryTypeDevice };
struct cudaPointerAttributes { cudaMemoryType type; int device = 0; void *devicePointer; };
constexpr unsigned cudaStreamDefault = 0, cudaStreamNonBlocking = 1;
enum cudaStreamAttrID { cudaStreamAttributeAccessPolicyWindow };
enum cudaAccessProperty { cudaAccessPropertyPersisting, cudaAccessPropertyStreaming };
struct cudaStreamAttrValue {
    struct { void *base_ptr; size_t num_bytes; float hitRatio; cudaAccessProperty hitProp, missProp; }
        accessPolicyWindow;
};
