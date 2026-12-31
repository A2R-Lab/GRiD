// Direct device calls with an existing output-frame buffer. The host test
// checks each addition against an independent dense change of basis.
#include "grid.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace p = grid_plant;
constexpr int V = grid::NUM_VEL, X = grid::NUM_POS + V, E = grid::NUM_EES;
constexpr int STRIDE = X + X*X, TERMS = 5;

#define CHECK(call) do { auto rc = (call); if (rc != cudaSuccess) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, cudaGetErrorString(rc)); exit(1); } } while (0)

template<class T, bool MJ, bool ADD>
__global__ void costs(const grid::robotModel<T> *model, T *out, T *pose, T *J, T *H, bool zero) {
    extern __shared__ __align__(16) unsigned char arena[];
    T *scratch = reinterpret_cast<T *>(arena);
    __shared__ T x[X], target[X], w[X];
    const int t = threadIdx.x;
    if (t < X) {
        x[t] = (t >= 3 && t < 7) ? T(t-2)/sqrt(T(30)) : T(t-7)/T(32);
        target[t] = t == 6 ? T(1) : T(0);
        w[t] = zero ? T(0) : T(t+1)/T(4);
    }
    __syncthreads();
    for (int k = 0; k < TERMS; ++k) {
        T *g = out + k*STRIDE, *B = g + X;
        if (k == 0) {
            p::quadratic_state_cost_gradient<T,ADD,MJ>(g,x,target,w,x);
            __syncthreads();
            p::quadratic_state_cost_hessian<T,ADD,MJ>(B,w,x);
        } else if (k == 1) {
            p::com_cost_gradient<T,ADD,MJ>(g,x,target,w,scratch,model);
            __syncthreads();
            p::com_cost_hessian<T,ADD,MJ>(B,x,w,scratch,model);
        } else {
            p::ee_pos_cost_gradient<T,0,ADD,MJ>(g,x,target,w,pose,J,scratch,model);
            __syncthreads();
            if (k == 2)
                p::ee_pos_cost_hessian<T,0,ADD,true,MJ>(B,x,nullptr,w,nullptr,J,nullptr,scratch,model);
            else if (k == 3)
                p::ee_pos_cost_hessian<T,0,ADD,false,MJ>(B,x,target,w,pose,J,H,scratch,model);
            else
                p::ee_pos_cost_hessian<T,0,ADD,false,MJ,true>(B,x,target,w,pose,J,H,scratch,model,T(0.01));
        }
        __syncthreads();
    }
}

template<class T> void run() {
    auto *model = grid::init_robotModel<T>();
    const size_t bytes = std::max({grid::COM_DYNAMIC_SHARED_MEM_BYTES<T>(),
        grid::END_EFFECTOR_POSE_HESSIAN_DYNAMIC_SHARED_MEM_BYTES<T>(),
        (3*V*V + 2*V + 4)*sizeof(T)});
    T *out, *pose, *J, *H;
    CHECK(cudaMallocManaged(&out, TERMS*STRIDE*sizeof(T)));
    CHECK(cudaMalloc(&pose, 6*E*sizeof(T)));
    CHECK(cudaMalloc(&J, 6*E*V*sizeof(T)));
    CHECK(cudaMalloc(&H, 6*E*V*V*sizeof(T)));
    for (auto kernel : {costs<T,false,false>, costs<T,true,false>, costs<T,true,true>})
        CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    for (bool zero : {true, false}) {
        for (int mode = 0; mode < 4; ++mode) {
            // One overwrite in each frame, then add twice into the same asymmetric seed.
            if (mode < 3)
                for (int i = 0; i < TERMS*STRIDE; ++i) out[i] = T(i%17-8)/T(16);
            if (mode == 0) costs<T,false,false><<<1,128,bytes>>>(model,out,pose,J,H,zero);
            else if (mode == 1) costs<T,true,false><<<1,128,bytes>>>(model,out,pose,J,H,zero);
            else costs<T,true,true><<<1,128,bytes>>>(model,out,pose,J,H,zero);
            CHECK(cudaDeviceSynchronize());
            if (fwrite(out, sizeof(T), TERMS*STRIDE, stdout) != TERMS*STRIDE) exit(2);
        }
    }
    CHECK(cudaFree(out)); CHECK(cudaFree(pose)); CHECK(cudaFree(J)); CHECK(cudaFree(H));
    grid::close_grid<T, grid::GRID_DATA_ALL>(nullptr, model, nullptr);
}

int main() { run<float>(); run<double>(); }
