// Exact, insufficient and separately allocated arenas for the operations whose
// buffers are easiest to miss: the opt-in armature gradient output and the
// regressor gradient scratch. Marked regions on both sides of every caller slab
// must survive construction, launch, failure and release.
//
// WANT_ARMATURE / WANT_REGRESSOR (0/1) say which operations this build allocates.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace probe {
int calls = 0, fail_at = -1;            // guarded CUDA calls in this attempt
int hosts = 0, host_fail_at = -1;       // guarded host allocations in this attempt
int device_live = 0, pinned_live = 0;   // successful allocations minus releases
const size_t *cursor = nullptr;         // pool cursor to sample after each call
std::vector<size_t> cursors;

bool starts(const char *text, const char *prefix) { return std::strncmp(text, prefix, std::strlen(prefix)) == 0; }
bool refuse(const char *) { return calls++ == fail_at; }
bool refuse_host(const char *) { return hosts++ == host_fail_at; }
cudaError_t record(const char *text, cudaError_t e) {
    if (e == cudaSuccess && (starts(text, "grid_device_alloc") || starts(text, "cudaMalloc("))) { ++device_live; }
    if (e == cudaSuccess && (starts(text, "grid_device_free") || starts(text, "cudaFree("))) { --device_live; }
    if (cursor != nullptr && (cursors.empty() || cursors.back() != *cursor)) { cursors.push_back(*cursor); }
    return e;
}
template <typename P> cudaError_t pinned_alloc(P *p, size_t n) {
    cudaError_t e = cudaMallocHost(p, n); if (e == cudaSuccess) { ++pinned_live; } return e;
}
cudaError_t pinned_free(void *p) { cudaError_t e = cudaFreeHost(p); if (e == cudaSuccess) { --pinned_live; } return e; }
void reset(int cuda_call = -1, int host_call = -1) {
    calls = hosts = 0; fail_at = cuda_call; host_fail_at = host_call; cursor = nullptr; cursors.clear();
}
}  // namespace probe
#define GRID_CUDA_CALL(expr) (probe::refuse(#expr) ? cudaErrorMemoryAllocation : probe::record(#expr, (expr)))
#define GRID_HOST_ALLOC(expr) (probe::refuse_host(#expr) ? nullptr : (expr))
#define cudaMallocHost(...) probe::pinned_alloc(__VA_ARGS__)
#define cudaFreeHost(...) probe::pinned_free(__VA_ARGS__)
#include "grid.cuh"
#undef cudaMallocHost
#undef cudaFreeHost
using namespace grid;

#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL line %d: %s\n", __LINE__, #cond); std::fflush(stdout); std::exit(1); } } while (0)
#define CK(...) CHECK((__VA_ARGS__) == cudaSuccess)

constexpr int B = 7;               // odd, so three slots do not divide it
constexpr size_t MARGIN = 4096;    // marked bytes on each side of a slab
constexpr unsigned char MARK = 0x5A;

template <typename T, gridDataKind KIND>
cudaError_t construct(bool runtime, gridData<T, KIND> **out, const char **op, grid_device_pool_t *pool) {
    return runtime ? init_gridData_checked<T, KIND>(B, out, op, pool)
                   : init_gridData_checked<T, B, KIND>(out, op, pool);
}

struct Slab {
    unsigned char *base = nullptr;
    size_t total;
    explicit Slab(size_t bytes) : total(bytes + 2 * MARGIN) { CK(cudaMalloc((void **)&base, total)); fill(); }
    ~Slab() { cudaFree(base); }
    void fill() { CK(cudaMemset(base, MARK, total)); CK(cudaDeviceSynchronize()); }
    // Everything outside [MARGIN, MARGIN + bytes) must still hold the mark.
    void check(size_t bytes) {
        std::vector<unsigned char> host(total);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(host.data(), base, total, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < total; ++i) {
            if ((i < MARGIN || i >= MARGIN + bytes) && host[i] != MARK) {
                std::printf("FAIL marked byte %zu changed, slab holds [%zu, %zu)\n", i, MARGIN, MARGIN + bytes);
                std::exit(1);
            }
        }
    }
};

template <typename T>
void append(std::vector<T> &out, const T *values, size_t count) {
    size_t nonzero = 0;
    for (size_t i = 0; i < count; ++i) { CHECK(std::isfinite(values[i])); nonzero += values[i] != T(0); }
    CHECK(nonzero > 0);
    out.insert(out.end(), values, values + count);
}

// Launch through the generated host calls at the tier that spills the most.
template <typename T>
std::vector<T> launch(gridData<T> *d, robotModel<T> *model, int slots) {
    CHECK(d->d_workspace != nullptr && d->workspace_timestep_slots == slots);
    cudaStream_t streams[3] = {};
    for (int i = 0; i < B; ++i) {
        T *q = d->h_q_qd_u + i * 3 * NUM_JOINTS;
        for (int j = 0; j < 3 * NUM_JOINTS; ++j) { q[j] = T(.12 * std::sin(.35 * i + .41 * j)); }
        const double half = .13 * (i + 1);
        q[3] = T(0); q[4] = T(0); q[5] = T(std::sin(half)); q[6] = T(std::cos(half));
    }
    CK(cudaMemset(d->d_workspace, 0xAB, slots * GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()));
    std::vector<T> out;
#if WANT_REGRESSOR
    CHECK(d->d_dY_dx != nullptr && d->h_dY_dx != nullptr);
    inverse_dynamics_regressor_gradient<T, false, GRID_DATA_ALL, false, TIER_MINIMAL>(
        d, model, T(-9.81), B, dim3(B, 1, 1), dim3(128, 1, 1), streams);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    append(out, d->h_dY_dx, size_t(2) * NUM_VEL * NUM_VEL * 10 * NUM_BODIES * B);
#endif
#if WANT_ARMATURE
    CHECK(d->d_dqdd_da != nullptr && d->h_dqdd_da != nullptr);
    forward_dynamics_armature_gradient<T, GRID_DATA_ALL, false, TIER_MINIMAL>(
        d, model, nullptr, T(-9.81), B, dim3(B, 1, 1), dim3(128, 1, 1), streams);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    append(out, d->h_dqdd_da, size_t(NUM_VEL) * NUM_ARMATURE_PARAMS * B);
#endif
    CK(cudaDeviceSynchronize());
    return out;
}

template <typename T, gridDataKind KIND>
void release(gridData<T, KIND> *d) {
    const char *op = nullptr;
    CK(release_gridData_members(d, &op));
    CHECK(op == nullptr);
    std::free(d);
    CHECK(probe::device_live == 0 && probe::pinned_live == 0);
}

// An attempt that must fail: nothing published, everything released.
template <typename T, gridDataKind KIND>
void expect_failure(bool runtime, grid_device_pool_t *pool) {
    gridData<T, KIND> *d = reinterpret_cast<gridData<T, KIND> *>(size_t(1));
    const char *op = nullptr;
    CHECK((construct<T, KIND>(runtime, &d, &op, pool)) == cudaErrorMemoryAllocation);
    CHECK(d == nullptr && op != nullptr);
    CHECK(probe::device_live == 0 && probe::pinned_live == 0);
}

template <typename T, gridDataKind KIND>
void construction(bool runtime, int slots) {
    const size_t bytes = gridData_device_bytes<T, B, KIND>(slots);
    Slab slab(bytes);
    gridData<T, KIND> *d = nullptr;
    const char *op = nullptr;

    // Exact size: every byte is used and the marked regions survive.
    grid_device_pool_t pool{slab.base + MARGIN, bytes, 0, slots};
    probe::reset(); probe::cursor = &pool.used;
    const cudaError_t rc = construct<T, KIND>(runtime, &d, &op, &pool);
    if (rc != cudaSuccess) { std::printf("exact pool of %zu bytes refused at %s\n", bytes, op); }
    CK(rc);
    CHECK(d != nullptr && op == nullptr && pool.used == bytes);
    const std::vector<size_t> ends = probe::cursors;   // cursor after each allocation
    const int cuda_calls = probe::calls, host_calls = probe::hosts;
    release(d);
    slab.check(bytes);
    CHECK(ends.back() == bytes);

    // One allocation unit short of each buffer in turn, down to an empty slab.
    int refused = 0;
    for (size_t end : ends) {
        if (end == 0) { continue; }
        slab.fill();
        pool = {slab.base + MARGIN, end - 1, 0, slots};
        probe::reset();
        expect_failure<T, KIND>(runtime, &pool);
        CHECK(pool.used < end);
        slab.check(end - 1);
        ++refused;
    }

    // Each guarded CUDA call and each host allocation fails once, from the slab
    // and with one cudaMalloc per buffer.
    for (bool separate : {false, true}) {
        for (int k = 0; k < cuda_calls + host_calls; ++k) {
            if (!separate) { slab.fill(); }
            pool = {separate ? nullptr : slab.base + MARGIN, separate ? 0 : bytes, 0, slots};
            probe::reset(k < cuda_calls ? k : -1, k < cuda_calls ? -1 : k - cuda_calls);
            expect_failure<T, KIND>(runtime, &pool);
            if (!separate) { slab.check(bytes); }
        }
    }

    // The caller rewinds its slab after a failure and the same slab then works.
    pool = {slab.base + MARGIN, bytes, 0, slots};
    probe::reset(); d = nullptr; op = nullptr;
    CK((construct<T, KIND>(runtime, &d, &op, &pool)));
    CHECK(d != nullptr && pool.used == bytes);
    release(d);
    slab.check(bytes);
    std::printf("construct fp=%zu kind=%d runtime=%d slots=%d bytes=%zu buffers=%d cuda_calls=%d host_allocs=%d\n",
                8 * sizeof(T), int(KIND), int(runtime), slots, bytes, refused, cuda_calls, host_calls);
}

template <typename T>
void run() {
    for (bool runtime : {false, true}) {
        for (int slots : {1, 3}) {
            construction<T, GRID_DATA_ALL>(runtime, slots);
            construction<T, GRID_DATA_DYNAMICS>(runtime, slots);
            construction<T, GRID_DATA_KINEMATICS>(runtime, slots);
        }
    }
    // Outputs do not depend on the constructor, the slot count or the allocator.
    probe::reset();
    robotModel<T> *model = nullptr;
    CK(init_robotModel_checked<T>(&model));
    const int model_live = probe::device_live;
    probe::device_live = 0;
    std::vector<T> first;
    int launches = 0;
    for (bool runtime : {false, true}) for (int slots : {1, 3, B}) for (bool separate : {false, true}) {
        const size_t bytes = gridData_device_bytes<T, B>(slots);
        Slab slab(bytes);
        grid_device_pool_t pool{separate ? nullptr : slab.base + MARGIN, separate ? 0 : bytes, 0, slots};
        gridData<T> *d = nullptr;
        probe::reset();
        CK((construct<T, GRID_DATA_ALL>(runtime, &d, nullptr, &pool)));
        const std::vector<T> out = launch<T>(d, model, slots);
        if (first.empty()) { first = out; }
        CHECK(out.size() == first.size() && std::memcmp(out.data(), first.data(), out.size() * sizeof(T)) == 0);
        slab.check(separate ? 0 : bytes);
        release(d);
        ++launches;
    }
    probe::device_live = model_live;
    CK(free_robotModel_checked<T>(model));
    std::printf("launch fp=%zu arenas=%d values=%zu\n", 8 * sizeof(T), launches, first.size());
}

int main() { run<float>(); run<double>(); std::puts("OK"); return 0; }
