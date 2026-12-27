#pragma once
#define __host__
#define __device__
#define __global__
#define __shared__
#include <cuda_runtime.h>
#undef __forceinline__
#define __forceinline__ inline
#undef __noinline__
#define __noinline__
#undef __launch_bounds__
#define __launch_bounds__(...)
#undef __maxnreg__
#define __maxnreg__(...)
#undef __align__
#define __align__(n)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
#include <cassert>

// One CPU thread executes each block. The plain pass preserves the original
// offsets. The second pass inserts aligned gaps between adjacent scratch slots.
namespace emu {
constexpr unsigned char poison = 0xa5;
constexpr size_t pad = 65536;
alignas(256) unsigned char dyn[4 << 20];
unsigned char *workspace;
size_t stride, slots, bands[3], reserved, gap, launches, copies;
std::map<void *, size_t> allocations;
cudaError_t launch_error, sync_error, query_error;
bool inject_launch, inject_sync, inject_input, inject_output;
size_t outputs;
const unsigned char *base;
std::vector<size_t> gaps;

void untouched(const char *region, const unsigned char *p, size_t n) {
    while (n && p[n - 1] == poison) --n;
    if (n) {
        fprintf(stderr, "launch %zu wrote %zu bytes into %s\n", launches, n, region);
        abort();
    }
}
void check_slots() {
    for (size_t pos : gaps) untouched("scratch gap", dyn + pos, gap);
    gaps.clear();
}
struct Off {
    size_t physical, logical;
    Off(size_t x) : physical(x), logical(x) { check_slots(); }
    operator size_t() const { return physical; }
    Off &operator=(size_t x) { logical += x - physical; physical = x; return *this; }
    Off &operator+=(size_t n) {
        physical += n;
        logical += n;
        if (base == dyn) {
            assert(logical <= reserved && physical + gap <= sizeof dyn);
            if (gap) {
                // A second layout may reuse storage written by the first.
                memset(dyn + physical, poison, gap);
                gaps.push_back(physical);
            }
            physical += gap;
        }
        return *this;
    }
};
cudaError_t alloc(void **p, size_t n) {
    auto *mem = static_cast<unsigned char *>(calloc(1, n + pad));
    if (!mem) return cudaErrorMemoryAllocation;
    memset(mem + n, poison, pad);
    allocations[mem] = n;
    *p = mem;
    return cudaSuccess;
}
}
uint3 threadIdx{}, blockIdx{};
dim3 blockDim(1), gridDim(1);
template <class U> inline U *emu_arena_ptr(unsigned char *base, size_t off) { emu::base = base; return reinterpret_cast<U *>(base + off); }
inline void __syncthreads() {}
inline void __syncwarp(unsigned = 0xffffffffu) {}
template <class V> inline V __shfl_sync(unsigned, V v, int, int = 32) { return v; }
template <class V> inline V __shfl_down_sync(unsigned, V v, unsigned, int = 32) { return v; }
template <class V> inline V __shfl_up_sync(unsigned, V v, unsigned, int = 32) { return v; }
template <class V> inline V __shfl_xor_sync(unsigned, V v, int, int = 32) { return v; }
inline double __fma_rn(double a, double b, double c) { return std::fma(a, b, c); }
inline float __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline double rsqrt(double x) { return 1.0 / std::sqrt(x); }
template <class V, class W> inline V atomicAdd(V *p, W v) { V o = *p; *p += (V)v; return o; }

namespace emu {
struct Run {
    unsigned i = 0;
    Run(dim3 grid, dim3, size_t bytes = 0, cudaStream_t = nullptr) {
        ++launches;
        gridDim = grid;
        reserved = bytes;
        assert(grid.z == 1 && grid.x && grid.y && bytes <= sizeof dyn);
        if (inject_launch) launch_error = cudaErrorInvalidConfiguration;
        if (inject_sync) sync_error = cudaErrorLaunchFailure;
    }
    bool next() {
        if (i) {
            check_slots();
            if (!gap) untouched("dynamic reservation", dyn + reserved, sizeof dyn - reserved);
            for (auto [ptr,n] : allocations)
                untouched("allocation tail", static_cast<unsigned char *>(ptr) + n, pad);
            for (size_t slot = 0; slot < slots; ++slot) {
                auto *p = workspace + slot * stride;
                if (slot != i - 1) untouched("foreign workspace slot", p, stride);
                for (size_t end : bands) untouched("workspace band", p + end - pad, pad);
            }
        }
        if (launch_error || i == gridDim.x * gridDim.y) return false;
        blockIdx = {i % gridDim.x, i / gridDim.x, 0};
        ++i;
        memset(dyn, poison, sizeof dyn);
        memset(workspace, poison, slots * stride);
        return true;
    }
};
}

// Host implementations only. No CUDA runtime is linked.
cudaError_t cudaMalloc(void **p, size_t n) { return emu::alloc(p, n); }
cudaError_t cudaMallocHost(void **p, size_t n) { return emu::alloc(p, n); }
cudaError_t cudaFree(void *p) { if (p) { emu::allocations.erase(p); free(p); } return cudaSuccess; }
cudaError_t cudaFreeHost(void *p) { return cudaFree(p); }
cudaError_t cudaMemcpy(void *d, const void *s, size_t n, cudaMemcpyKind kind) {
    ++emu::copies;
    if (kind == cudaMemcpyHostToDevice && emu::inject_input) return cudaErrorInvalidValue;
    if (kind == cudaMemcpyDeviceToHost) {
        ++emu::outputs;
        if (emu::inject_output) return cudaErrorInvalidValue;
    }
    if (n) memmove(d, s, n);
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void *d, const void *s, size_t n, cudaMemcpyKind kind, cudaStream_t) {
    return cudaMemcpy(d, s, n, kind);
}
cudaError_t cudaMemset(void *d, int v, size_t n) { memset(d, v, n); return cudaSuccess; }
cudaError_t cudaMemsetAsync(void *d, int v, size_t n, cudaStream_t) { memset(d, v, n); return cudaSuccess; }
cudaError_t cudaGetLastError(void) { auto e = emu::launch_error; emu::launch_error = cudaSuccess; return e; }
cudaError_t cudaPeekAtLastError(void) { return emu::launch_error; }
const char *cudaGetErrorString(cudaError_t e) { static char b[64]; snprintf(b, sizeof b, "emulated cuda error %d", (int)e); return b; }
const char *cudaGetErrorName(cudaError_t e) { return cudaGetErrorString(e); }
cudaError_t cudaDeviceSynchronize(void) { return emu::sync_error; }
cudaError_t cudaDeviceReset(void) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamCreate(cudaStream_t *s) { *s = (cudaStream_t)malloc(8); return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *s, unsigned) { return cudaStreamCreate(s); }
cudaError_t cudaStreamCreateWithPriority(cudaStream_t *s, unsigned, int) { return cudaStreamCreate(s); }
cudaError_t cudaStreamDestroy(cudaStream_t s) { free(s); return cudaSuccess; }
cudaError_t cudaStreamSetAttribute(cudaStream_t, cudaStreamAttrID, const cudaStreamAttrValue *) { return cudaSuccess; }
cudaError_t cudaDeviceGetStreamPriorityRange(int *lo, int *hi) { if (lo) *lo = 0; if (hi) *hi = 0; return cudaSuccess; }
cudaError_t cudaGetDevice(int *d) { *d = 0; return emu::query_error; }
cudaError_t cudaMemGetInfo(size_t *f, size_t *t) { *f = size_t(8) << 30; *t = size_t(32) << 30; return cudaSuccess; }
cudaError_t cudaDeviceSetLimit(cudaLimit, size_t) { return cudaSuccess; }

cudaError_t cudaDeviceGetAttribute(int *v, cudaDeviceAttr a, int) {
    *v = a == cudaDevAttrMaxSharedMemoryPerBlockOptin ? 101376 : 49152;
    return cudaSuccess;
}
cudaError_t cudaFuncSetAttribute(const void *, cudaFuncAttribute, int) { return cudaSuccess; }
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes *a, const void *) {
    a->maxThreadsPerBlock = 1024;
    return cudaSuccess;
}
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes *a, const void *p) {
    a->type = cudaMemoryTypeDevice;
    a->devicePointer = const_cast<void *>(p);
    return cudaSuccess;
}
