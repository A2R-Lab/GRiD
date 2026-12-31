#include "runtime.h"
#include "grid.cuh"
#include <thread>
using namespace grid;
using T = SCALAR;
constexpr int batch = 5;

unsigned tiers;

template<int tier>
void run(gridData<T> *d, robotModel<T> *model, cudaStream_t *streams) {
    // Five states, three slots. All three tiers exercise the same wrapper API.
    const dim3 grid(batch), threads(1);
    tiers |= 1u << tier;
    // Exercise the repeated-state kernel directly, without the host timer.
    for (emu::Run block(1, 1, INVERSE_DYNAMICS_DYNAMIC_SHARED_MEM_BYTES<T>()); block.next();)
        inverse_dynamics_kernel_single_timing<T, tier>(
            d->d_c, d->d_q_qd_u, 3 * NUM_JOINTS, model, nullptr, T(-9.81), 2);
#ifdef GRID_HAS_CONTACT_RUNTIME
    // The Python tool binding calls this device function, not a generated host wrapper.
    const T wrench[6]{}, offset[3]{};
    for (emu::Run block(1, 1, F_EXT_CONTACT_RUNTIME_DYNAMIC_SHARED_MEM_BYTES<T>()); block.next();)
        f_ext_body_runtime_device<T>(d->d_f_ext, wrench, 0, offset, d->d_q_qd_u, model,
                                     reinterpret_cast<T *>(d->d_workspace));
#endif
    const auto before = emu::launches;
    aba<T, GRID_DATA_ALL, false, tier>(
        d, model, nullptr, -9.81, batch, grid, threads, streams);
#if GRID_RBD_WITH_MUJOCO
    fdsva_so<T, GRID_DATA_ALL, true, tier>(
        d, model, nullptr, -9.81, batch, grid, threads, streams);
#endif
    frame_acceleration<T, false, GRID_DATA_ALL, false, tier>(
        d, model, batch, grid, threads, streams);
    inverse_dynamics<T, false, false, GRID_DATA_ALL, false, tier>(
        d, model, nullptr, -9.81, batch, grid, threads, streams);
    idsva_so<T, GRID_DATA_ALL, false, tier>(
        d, model, nullptr, -9.81, batch, grid, threads, streams);
    fdsva_so<T, GRID_DATA_ALL, false, tier>(
        d, model, nullptr, -9.81, batch, grid, threads, streams);
    integrator_gradient<T, IntegratorType::RK4, GRID_DATA_ALL, false, tier>(
        d, model, nullptr, -9.81, 0.01, batch, grid, threads, streams);
    assert(grid_consume_last_error() == cudaSuccess && emu::launches >= before + 6);
}

void check_errors(gridData<T> *d, robotModel<T> *model, cudaStream_t *streams) {
    for (size_t size : {101375, 101376, 101377}) {
        const auto error = grid_check_dynamic_shared_memory_bytes("boundary", size);
        assert(error == (size <= 101376 ? cudaSuccess : cudaErrorInvalidConfiguration));
    }
    const auto refusal = grid_last_smem_refusal();
    assert(refusal.need == 101377 && refusal.limit == 101376);
    emu::query_error = cudaErrorInvalidDevice;
    assert(grid_check_dynamic_shared_memory_bytes("query", 1) == cudaErrorInvalidDevice);
    emu::query_error = cudaSuccess;

    // Force a second caller to consume its own error between our record and read.
    gpuErrchk(cudaErrorInvalidConfiguration);
    cudaError_t other = cudaSuccess;
    const auto count = grid_error_count();
    std::thread worker([&] {
        assert(grid_last_smem_refusal().need == 0);
        gpuErrchk(cudaErrorInvalidValue);
        other = grid_consume_last_error();
    });
    worker.join();
    assert(grid_error_count() == count);
    const bool isolated = other == cudaErrorInvalidValue &&
                          grid_consume_last_error() == cudaErrorInvalidConfiguration;
    if (!isolated) fprintf(stderr, "caller error lost\n");

    auto invoke = [&] {
        forward_dynamics_parameter_gradient<T, false, GRID_DATA_ALL, false, TIER_LITE>(
            d, model, nullptr, -9.81, batch, dim3(batch), dim3(1), streams);
    };
    // Leave the first launch error unread. It must neither suppress a healthy
    // call nor hide a second failure of the same kind from the copy-back guard.
    for (bool fail : {true, false, true}) {
        d->h_dqdd_dpi[0] = -123;
        d->d_dqdd_dpi[0] = 456;
        emu::inject_launch = fail;
        invoke();
        assert(grid_last_error() == cudaErrorInvalidConfiguration);
        assert((d->h_dqdd_dpi[0] == -123) == fail);
    }
    emu::inject_launch = false;
    emu::inject_sync = true;
    invoke();
    assert(d->h_dqdd_dpi[0] == -123);
    emu::inject_sync = false;
    emu::sync_error = cudaSuccess;
    assert(grid_consume_last_error() == cudaErrorInvalidConfiguration);

    bool preserved = true;
    for (bool launch : {true, false}) {
        const auto before = emu::launches;
        d->h_dqdd_dpi[0] = -123;
        d->d_dqdd_dpi[0] = 456;
        emu::inject_launch = launch;
        emu::inject_sync = !launch;
        invoke();
        assert(emu::launches == before + 1);
        assert(grid_consume_last_error() == (launch ? cudaErrorInvalidConfiguration : cudaErrorLaunchFailure));
        if (d->h_dqdd_dpi[0] != -123) {
            fprintf(stderr, "stale copy after %s failure\n", launch ? "launch" : "sync");
            preserved = false;
        }
        emu::inject_launch = emu::inject_sync = false;
        emu::sync_error = cudaSuccess;
        d->h_dqdd_dpi[0] = -123;
        invoke();
        assert(grid_consume_last_error() == cudaSuccess && d->h_dqdd_dpi[0] != -123);
    }
    // A failed output transfer is reported by this call. Only a failure
    // before transfer guarantees that no bytes of the destination changed.
    emu::inject_output = true;
    d->h_dqdd_dpi[0] = -123;
    invoke();
    assert(grid_consume_last_error() == cudaErrorInvalidValue && d->h_dqdd_dpi[0] == -123);
    emu::inject_output = false;
    invoke();
    assert(grid_consume_last_error() == cudaSuccess && d->h_dqdd_dpi[0] != -123);
    assert(isolated && preserved);
}

unsigned failures;
// Drive the generated inventory, including timing and device-only forms.
template<class Call>
void exercise(const char *name, bool transfers, Call call) {
    for (auto error : {cudaErrorInvalidValue, cudaErrorInvalidConfiguration, cudaErrorLaunchFailure, cudaSuccess}) {
        if (emu::gap && error != cudaSuccess) continue;
        if (!transfers && error == cudaErrorInvalidValue) continue;
        emu::inject_input = error == cudaErrorInvalidValue;
        emu::inject_launch = error == cudaErrorInvalidConfiguration;
        emu::inject_sync = error == cudaErrorLaunchFailure;
        const auto launches = emu::launches, outputs = emu::outputs;
        call();
        auto got = grid_consume_last_error();
        emu::sync_error = cudaSuccess;
        if (got != error || emu::launches != launches + !emu::inject_input ||
            (emu::outputs != outputs) != (transfers && error == cudaSuccess)) {
            fprintf(stderr, "bad wrapper %s error=%d got=%d launches=%zu copies=%zu\n",
                    name, error, got, emu::launches-launches, emu::outputs-outputs);
            ++failures;
        }
    }
}

int main() {
    auto *streams = init_grid_streams<T>();
    auto *model = init_robotModel<T>();
    auto *d = init_gridData<T, GRID_DATA_ALL>(batch);
    emu::workspace = d->d_workspace;
    emu::slots = d->workspace_timestep_slots;
    assert(emu::slots == 3);
    emu::bands[0] = GRID_GRAD_WORKSPACE_BYTES_PER_TIMESTEP<T>();
    emu::bands[1] = emu::bands[0] + GRID_SO_WORKSPACE_BYTES_PER_TIMESTEP<T>();
    emu::bands[2] = emu::stride = GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>();
    assert(emu::stride * emu::slots == emu::allocations.at(emu::workspace));
    for (int i = 0; i < batch * 3 * NUM_JOINTS; ++i) d->h_q_qd_u[i] = T(0.1 + i * 0.001);
    check_errors(d, model, streams);

    for (size_t gap : {emu::pad, size_t(0)}) {
        emu::gap = gap;
#include "inventory.inc"
        assert(!failures);
#ifdef GRID_HAS_CONTACT_FRAMES
        // Use the binding kernel and its actual reservation, with more states than slots.
        const T contacts[batch * 6 * NUM_CONTACT_FRAMES]{};
        for (emu::Run block(3, 1, F_EXT_CONTACT_DYNAMIC_SHARED_MEM_BYTES<T>()); block.next();)
            grid_rbd_contact_fext_kernel(d->d_q_qd_u, 3 * NUM_JOINTS, contacts, model, d->d_workspace, d->d_f_ext, batch);
        constexpr int nx = NUM_JOINTS + NUM_VEL;
        T *next = nullptr;
        assert(cudaMalloc((void **)&next, batch * nx * sizeof(T)) == cudaSuccess);
        for (emu::Run block(3, 1, grid_plant::PLANT_STEP_DYNAMIC_SHARED_MEM_BYTES<T>()); block.next();)
            grid_plant::plant_step_kernel<T>(next, d->d_q_qd_u, d->d_q, nx, NUM_VEL, model, nullptr, T(-9.81), T(0.01), batch);
        cudaFree(next);
        T *grad = nullptr;
        assert(cudaMalloc((void **)&grad, batch * 6 * NUM_VEL * NUM_VEL * sizeof(T)) == cudaSuccess);
        for (emu::Run block(3, 1, grid_plant::PLANT_STEP_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>()); block.next();)
            grid_plant::plant_step_gradient_kernel<T>(grad, d->d_q_qd_u, d->d_q, nx, NUM_VEL, model, nullptr, T(-9.81), T(0.01), batch);
        cudaFree(grad);
#endif
        tiers = 0;
        run<0>(d, model, streams);
        run<1>(d, model, streams);
        run<2>(d, model, streams);
        assert(tiers == 7);
    }
}
