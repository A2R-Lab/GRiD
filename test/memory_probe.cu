// Runs the generated constructors with every allocator replaced by a recorder, so the
// compiled size arithmetic can be read at any capacity without memory or a GPU.
// usage: probe <states> <workspace slots, 0 = auto-fit> <free device bytes>
// One "kind bytes address" line per allocation or release, in order.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#if defined(__has_include)
#if __has_include(<cub/cub.cuh>)
#include <cub/cub.cuh>
#endif
#endif

namespace probe {
size_t free_bytes = 0;
char *next = (char *)(size_t(1) << 40);   // distinct addresses that nothing reads or writes
template <typename P> cudaError_t take(const char *kind, P **out, size_t bytes) {
    std::printf("%s %zu %p\n", kind, bytes, (void *)next);
    *out = (P *)next; next += 4096;
    return cudaSuccess;
}
void *zeroed(size_t count, size_t size) {
    void *p = std::calloc(count, size);
    std::printf("pageable %zu %p\n", count * size, p);
    return p;
}
void release(void *p) { std::printf("pageable_free 0 %p\n", p); std::free(p); }
cudaError_t info(size_t *free_now, size_t *total) { *free_now = *total = free_bytes; return cudaSuccess; }
bool allocates(const char *call) {
    for (const char *name : {"cudaMalloc(", "grid_device_alloc(", "cudaMemGetInfo("}) {
        if (std::strncmp(call, name, std::strlen(name)) == 0) { return true; }
    }
    return false;
}
}  // namespace probe
#define GRID_CUDA_CALL(...) (probe::allocates(#__VA_ARGS__) ? (__VA_ARGS__) : cudaSuccess)
#define cudaMalloc(p, n) probe::take("device", p, n)
#define cudaMallocHost(p, n) probe::take("pinned", p, n)
#define cudaMemGetInfo(f, t) probe::info(f, t)
#define calloc(c, s) probe::zeroed(c, s)
#define free(p) probe::release(p)
#include "grid.cuh"
#undef calloc
#undef free

int main(int argc, char **argv) {
    if (argc != 4) { return 2; }
    const int states = std::atoi(argv[1]);
    probe::free_bytes = std::strtoull(argv[3], nullptr, 10);
    grid::grid_device_pool_t pool = {nullptr, 0, 0, std::atoi(argv[2])};
    grid::robotModel<PROBE_T> *robot = nullptr;
    grid::gridData<PROBE_T> *data = nullptr;
    if (grid::init_robotModel_checked<PROBE_T>(&robot) != cudaSuccess) { return 3; }
    if (grid::init_gridData_checked<PROBE_T>(states, &data, nullptr, &pool) != cudaSuccess) { return 4; }
    std::printf("slots %d\n", data->workspace_timestep_slots);
    if (states == 4096) { std::printf("slab %zu\n", grid::gridData_device_bytes<PROBE_T, 4096>(data->workspace_timestep_slots)); }
    if (states == 16384) { std::printf("slab %zu\n", grid::gridData_device_bytes<PROBE_T, 16384>(data->workspace_timestep_slots)); }
    return 0;
}
