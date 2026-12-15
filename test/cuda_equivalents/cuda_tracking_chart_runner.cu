// FP64 tracking-preset probe. One caller-owned packed buffer per model.
#include <cstdio>
#include "grid.cuh"

using T = double;
constexpr int nq = grid::NUM_POS, nv = grid::NUM_VEL, nx = 2*nv;
struct Inputs {
    T x[nq+nv], xd[nq+nv], u[nv], ud[nv], target[3], Q[nx], R[nv], W[3];
    T qlo[nq], qhi[nq], vlo[nv], vhi[nv], ulo[nv], uhi[nv];
};
struct Outputs {
    T value, grad[nx], gu[nv], hess[nx*nx], huu[nv*nv];
};
__global__ void evaluate(const Inputs *p, Outputs *o, const grid::robotModel<T> *model) {
    extern __shared__ __align__(16) T arena[];
    __shared__ T pose[6*grid::NUM_EES], jac[6*grid::NUM_EES*nv];
    const T mu = T(0.1);
    grid_plant::tracking_cost<T>(&o->value, p->x,p->u,p->xd,p->ud,p->target,
        p->Q,p->R,p->W,p->qlo,p->qhi,mu,p->vlo,p->vhi,mu,p->ulo,p->uhi,mu,pose,arena,model);
    __syncthreads();
    grid_plant::tracking_cost_gradient<T>(o->grad,o->gu,p->x,p->u,p->xd,p->ud,p->target,
        p->Q,p->R,p->W,p->qlo,p->qhi,mu,p->vlo,p->vhi,mu,p->ulo,p->uhi,mu,pose,jac,arena,model);
    __syncthreads();
    grid_plant::tracking_cost_hessian<T>(o->hess,o->huu,p->x,p->u,p->xd,
        p->Q,p->R,p->W,p->qlo,p->qhi,mu,p->vlo,p->vhi,mu,p->ulo,p->uhi,mu,jac,arena,model);
}
int main() {
    Inputs *in;
    Outputs *out;
    gpuErrchk(cudaMallocManaged(&in,sizeof(Inputs)));
    gpuErrchk(cudaMallocManaged(&out,sizeof(Outputs)));
    if (fread(in,sizeof(Inputs),1,stdin) != 1) return 2;
    auto model = grid::init_robotModel<T>();
    const auto bytes = grid::END_EFFECTOR_POSE_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>();
    gpuErrchk(cudaFuncSetAttribute(evaluate,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    evaluate<<<1,64,bytes>>>(in,out,model);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());
    return fwrite(out,sizeof(Outputs),1,stdout) == 1 ? 0 : 3;
}
