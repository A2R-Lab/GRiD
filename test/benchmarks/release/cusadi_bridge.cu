// Consumers see the same one dense input row and one dense output row on
// either boundary. All coordinate transforms are in the symbolic program.
#include "cusadi2.h"
#include <memory>

struct DensePlan {
    cusadi2::Program program;
    float *input = nullptr, *output = nullptr;
    size_t in_bytes, out_bytes;
    int batch;
    ~DensePlan() { cudaFree(input); cudaFree(output); }
};

extern "C" void *cusadi_create(const char *file, int batch, int width, int output) {
    if (!file || batch < 1 || batch > 16384 || width < 1 || output < 1) return nullptr;
    try {
        auto plan = cusadi2::load_plan(file);
        if (plan.n_in() != 1 || plan.n_out() != 1 ||
            plan.in[0].len(batch) != size_t(batch)*width ||
            plan.out[0].len(batch) != size_t(batch)*output) return nullptr;
        auto p = std::make_unique<DensePlan>();
        p->batch = batch;
        p->in_bytes = sizeof(float)*plan.in[0].len(batch);
        p->out_bytes = sizeof(float)*plan.out[0].len(batch);
        p->program.upload(plan);
        p->program.reserve(batch);
        if (cudaMalloc(&p->input, p->in_bytes) || cudaMalloc(&p->output, p->out_bytes)) return nullptr;
        return p.release();
    } catch (const std::exception &e) {
        fprintf(stderr, "cuSADi2 setup failed: %s\n", e.what());
        return nullptr;
    }
}

extern "C" int cusadi_eval(void *ctx, const float *x, float *y, int batch, bool device) {
    auto *p = static_cast<DensePlan*>(ctx);
    if (!p || !x || !y || p->batch != batch) return -1;
    const float *in = device ? x : p->input;
    float *out = device ? y : p->output;
    if (!device && cudaMemcpyAsync(p->input, x, p->in_bytes, cudaMemcpyHostToDevice)) return -2;
    int rc = p->program.evaluate_ptrs(&in, &out, batch);
    if (rc) return rc;
    if (!device && cudaMemcpyAsync(y, p->output, p->out_bytes, cudaMemcpyDeviceToHost)) return -3;
    return int(cudaStreamSynchronize(0));
}

extern "C" void cusadi_close(void *ctx) { delete static_cast<DensePlan*>(ctx); }
