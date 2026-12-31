// Runs the generated constructors with every allocator replaced by a recorder, so the
// compiled size arithmetic can be read at any capacity without memory or a GPU.
// usage: probe <states> <workspace slots, 0 = auto-fit> <free device bytes> [<bytes cudaMalloc may hand out> [<slab bytes>]]
// One "kind bytes address" line per allocation, in order. With the fourth argument cudaMalloc refuses a request
// above what is left of that many bytes, as a device that has no more would. With the fifth the arena is carved
// from a slab of that size, which the caller was granted before, and only the tables go through cudaMalloc.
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
size_t free_bytes = 0, left = 0;
bool arena = false, limited = false;
char *next = (char *)(size_t(1) << 40);   // distinct addresses that nothing reads or writes
template <typename P> cudaError_t take(const char *kind, P **out, size_t bytes) {
    if (limited && kind[0] == 'd') {
        if (bytes > left) { std::printf("refused %zu %zu\n", bytes, left); return cudaErrorMemoryAllocation; }
        left -= bytes;
    }
    std::printf("%s %zu %p\n", kind, bytes, (void *)next);
    *out = (P *)next; next += 4096;
    return cudaSuccess;
}
void *zeroed(size_t count, size_t size) {
    void *p = std::calloc(count, size);
    if (arena) { std::printf("pageable %zu %p\n", count * size, p); }   // the robot tables free their staging arrays
    return p;
}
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
#include "grid.cuh"
#undef calloc

int main(int argc, char **argv) {
    if (argc < 4 || argc > 6) { return 2; }
    const int states = std::atoi(argv[1]);
    probe::free_bytes = std::strtoull(argv[3], nullptr, 10);
    if (argc > 4) { probe::limited = true; probe::left = std::strtoull(argv[4], nullptr, 10); }
    const size_t slab = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 0;
    // the same order as a runtime context: the tables, then the arena
    grid::grid_device_pool_t pool = {slab ? (void *)(size_t(1) << 41) : nullptr, slab, 0, std::atoi(argv[2])};
    grid::robotModel<PROBE_T> *robot = nullptr;
    grid::gridData<PROBE_T> *data = nullptr;
    const char *failed = nullptr;
    if (grid::init_robotModel_checked<PROBE_T>(&robot, &failed) != cudaSuccess) { std::printf("failed %s\n", failed ? failed : "?"); return 3; }
    probe::arena = true;
    if (grid::init_gridData_checked<PROBE_T>(states, &data, &failed, &pool) != cudaSuccess) { return 4; }
    std::printf("slots %d\n", data->workspace_timestep_slots);
    if (probe::limited) { std::printf("left %zu\n", probe::left); }
    if (slab) { std::printf("used %zu\n", pool.used); }
    if (states == 8) { std::printf("slab %zu\n", grid::gridData_device_bytes<PROBE_T, 8>(data->workspace_timestep_slots)); }
    if (states == 4096) { std::printf("slab %zu\n", grid::gridData_device_bytes<PROBE_T, 4096>(data->workspace_timestep_slots)); }
    if (states == 16384) { std::printf("slab %zu\n", grid::gridData_device_bytes<PROBE_T, 16384>(data->workspace_timestep_slots)); }
    return 0;
}
