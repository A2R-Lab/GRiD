// Preloaded recorder of the memory a process really asks for. CUPTI reports every driver
// allocation, whichever copy of the CUDA runtime a library links. The calloc wrapper reports
// the pageable arrays that a robot library asks for itself, and free reports their release.
#include <cupti.h>
#include <dlfcn.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

extern "C" void *__libc_calloc(size_t, size_t);
extern "C" void __libc_free(void *);

namespace {
struct Event { const char *op; unsigned long long bytes, address, caller; };   // caller: offset in the robot library
std::mutex lock;
std::vector<Event> events;
// free() also runs for Python and the compiler before any robot exists.
// A short list keeps tree bookkeeping out of the process-wide allocator hooks.
std::vector<void *> pageable;
std::atomic<bool> recording{false};
struct StopBeforeTeardown {
    ~StopBeforeTeardown() { recording = false; }
} stop_before_teardown;
CUpti_SubscriberHandle subscriber;
thread_local bool inside = false;           // the recorder's own calls to calloc and free are not events

struct Inside {
    bool before = inside;
    Inside() { inside = true; }
    ~Inside() { inside = before; }
};

void add(const char *op, unsigned long long bytes, unsigned long long address, unsigned long long caller = 0) {
    Inside guard;                           // a growing list frees its old storage while the lock is held
    std::lock_guard<std::mutex> hold(lock);
    if (recording) { events.push_back({op, bytes, address, caller}); }
}

void CUPTIAPI on_driver_call(void *, CUpti_CallbackDomain, CUpti_CallbackId id, const void *data) {
    const auto *call = static_cast<const CUpti_CallbackData *>(data);
    if (call->callbackSite == CUPTI_API_ENTER) {   // a freed address is only known before the call
        if (id == CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2) { add("device_free", 0, static_cast<const cuMemFree_v2_params *>(call->functionParams)->dptr); }
        if (id == CUPTI_DRIVER_TRACE_CBID_cuMemFreeHost) { add("pinned_free", 0, (unsigned long long)static_cast<const cuMemFreeHost_params *>(call->functionParams)->p); }
        return;
    }
    if (*static_cast<CUresult *>(call->functionReturnValue) != CUDA_SUCCESS) { return; }
    if (id == CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2) {
        const auto *p = static_cast<const cuMemAlloc_v2_params *>(call->functionParams); add("device", p->bytesize, *p->dptr);
    } else if (id == CUPTI_DRIVER_TRACE_CBID_cuMemHostAlloc) {
        const auto *p = static_cast<const cuMemHostAlloc_params *>(call->functionParams); add("pinned", p->bytesize, (unsigned long long)*p->pp);
    } else if (id == CUPTI_DRIVER_TRACE_CBID_cuMemAllocHost_v2) {
        const auto *p = static_cast<const cuMemAllocHost_v2_params *>(call->functionParams); add("pinned", p->bytesize, (unsigned long long)*p->pp);
    } else if (std::strncmp(call->functionName, "cuMemAlloc", 10) == 0 || std::strncmp(call->functionName, "cuMemCreate", 11) == 0
               || std::strncmp(call->functionName, "cuArrayCreate", 13) == 0) {
        add("other", 0, 0);    // an allocator this recorder does not size must not pass unseen
    }
}
}  // namespace

extern "C" void *calloc(size_t count, size_t size) {
    void *p = __libc_calloc(count, size);
    if (p && recording && !inside) {
        Inside guard;
        Dl_info from;
        if (dladdr(__builtin_return_address(0), &from) && from.dli_fname && std::strstr(from.dli_fname, "robot.so")) {
            add("pageable", (unsigned long long)count * size, (unsigned long long)p,
                (unsigned long long)__builtin_return_address(0) - (unsigned long long)from.dli_fbase);
            std::lock_guard<std::mutex> hold(lock);
            pageable.push_back(p);
        }
    }
    return p;
}

extern "C" void free(void *p) {
    if (recording && p != nullptr && !inside) {
        Inside guard;
        bool ours = false;
        {
            std::lock_guard<std::mutex> hold(lock);
            if (!pageable.empty()) {
                auto it = std::find(pageable.begin(), pageable.end(), p);
                ours = it != pageable.end();
                if (ours) pageable.erase(it);
            }
        }
        if (ours) { add("pageable_free", 0, (unsigned long long)p); }
    }
    __libc_free(p);
}

extern "C" int memory_trace_start() {
    CUptiResult e = cuptiSubscribe(&subscriber, on_driver_call, nullptr);
    if (e == CUPTI_SUCCESS) { e = cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API); }
    recording = e == CUPTI_SUCCESS;
    return (int)e;
}

// Append every event since the last call to `path` as "op bytes address caller" lines.
extern "C" int memory_trace_write(const char *path) {
    Inside guard;
    std::vector<Event> taken;
    { std::lock_guard<std::mutex> hold(lock); taken.swap(events); }
    FILE *f = std::fopen(path, "w");
    if (f == nullptr) { return 1; }
    for (const Event &e : taken) { std::fprintf(f, "%s %llu %llu %llu\n", e.op, e.bytes, e.address, e.caller); }
    return std::fclose(f);
}
