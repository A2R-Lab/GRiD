// Every kernel that hands a caller-sized scratch region to another inner, on a
// fixed base with mimic joints: inverse_dynamics, crba, aba, minv,
// forward_dynamics, nonlinear_effects, generalized_gravity and the plant's
// gravity_torque on an arena of exactly its published size.
// argv: input.bin output.bin threads. Input rows are [q | qd | u].
#include "grid.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
using T=float;
constexpr int N=grid::NUM_VEL, NJ=grid::NUM_JOINTS, B=4;
#define CK(x) do {auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));exit(2);}}while(0)

__global__ void gravity_torque_probe(T*out,const T*z,const grid::robotModel<T>*model) {
    extern __shared__ __align__(16) unsigned char raw[];
    __shared__ T s_q[grid::NUM_POS],s_g[N];
    const int t=threadIdx.x,nt=blockDim.x,b=blockIdx.x;
    for(int i=t;i<grid::NUM_POS;i+=nt) s_q[i]=z[b*3*NJ+i];
    __syncthreads();
    grid_plant::gravity_torque<T>(s_g,s_q,reinterpret_cast<T*>(raw),model,T(-9.81));
    __syncthreads();
    for(int i=t;i<N;i+=nt) out[b*N+i]=s_g[i];
}

int main(int argc,char**argv) {
    if(argc!=4)return 1;
    static_assert(grid::NUM_POS==N && NJ==N,"fixture is a fixed base");
    const int threads=atoi(argv[3]);
    CK(grid::init_grid_kernel_attr_inverse_dynamics_checked<T>());
    CK(grid::init_grid_kernel_attr_crba_checked<T>());
    CK(grid::init_grid_kernel_attr_aba_checked<T>());
    CK(grid::init_grid_kernel_attr_minv_checked<T>());
    CK(grid::init_grid_kernel_attr_forward_dynamics_checked<T>());
    CK(grid::init_grid_kernel_attr_nonlinear_effects_checked<T>());
    CK(grid::init_grid_kernel_attr_generalized_gravity_checked<T>());
    cudaStream_t*streams=grid::init_grid_streams<T>();
    grid::robotModel<T>*model=grid::init_robotModel<T>();
    grid::gridData<T>*data=grid::init_gridData<T,B>();
    std::vector<T> z(B*3*NJ),out;
    FILE*f=fopen(argv[1],"rb");if(!f||fread(z.data(),sizeof(T),z.size(),f)!=z.size())return 3;fclose(f);
    for(int b=0;b<B;b++) for(int i=0;i<3*NJ;i++) {
        data->h_q_qd_u[b*3*NJ+i]=z[b*3*NJ+i];
        if(i<2*NJ) data->h_q_qd[b*2*NJ+i]=z[b*3*NJ+i];
        if(i<NJ) data->h_q[b*NJ+i]=z[b*3*NJ+i];
    }
    CK(cudaMemcpy(data->d_q_qd_u,data->h_q_qd_u,3*NJ*B*sizeof(T),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(data->d_q_qd,data->h_q_qd,2*NJ*B*sizeof(T),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(data->d_q,data->h_q,NJ*B*sizeof(T),cudaMemcpyHostToDevice));
    const dim3 blocks(B,1,1),width(threads,1,1);
    auto keep=[&](const T*values,int count) {
        CK(cudaDeviceSynchronize());CK(cudaGetLastError());
        out.insert(out.end(),values,values+count);
    };
    // Output order, each B rows: bias with velocity, M, aba, Minv, forward
    // dynamics, nonlinear effects, generalized gravity, gravity_torque.
    grid::inverse_dynamics<T,false,false>(data,model,nullptr,T(-9.81),B,blocks,width,streams); keep(data->h_c,B*NJ);
    grid::crba<T>(data,model,B,blocks,width,streams); keep(data->h_M,B*N*N);
    grid::aba<T>(data,model,nullptr,T(-9.81),B,blocks,width,streams); keep(data->h_qdd,B*NJ);
    grid::minv<T,false>(data,model,B,blocks,width,streams); keep(data->h_Minv,B*N*N);
    grid::forward_dynamics<T>(data,model,nullptr,T(-9.81),B,blocks,width,streams); keep(data->h_qdd,B*NJ);
    grid::nonlinear_effects<T>(data,model,nullptr,T(-9.81),B,blocks,width,streams); keep(data->h_c,B*N);
    grid::generalized_gravity<T>(data,model,T(-9.81),B,blocks,width,streams); keep(data->h_c,B*N);
    T*dg;CK(cudaMalloc(&dg,B*N*sizeof(T)));
    const size_t bytes=grid_plant::GRAVITY_TORQUE_DYNAMIC_SHARED_MEM_BYTES<T>();
    CK(cudaFuncSetAttribute(gravity_torque_probe,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)bytes));
    gravity_torque_probe<<<blocks,width,bytes>>>(dg,data->d_q_qd_u,model);
    CK(cudaGetLastError());CK(cudaDeviceSynchronize());
    std::vector<T> g(B*N);CK(cudaMemcpy(g.data(),dg,g.size()*sizeof(T),cudaMemcpyDeviceToHost));
    out.insert(out.end(),g.begin(),g.end());
    f=fopen(argv[2],"wb");if(!f||fwrite(out.data(),sizeof(T),out.size(),f)!=out.size())return 5;fclose(f);
    CK(cudaFree(dg));
    grid::close_grid<T>(streams,model,data);
    printf("OK\n");
}
