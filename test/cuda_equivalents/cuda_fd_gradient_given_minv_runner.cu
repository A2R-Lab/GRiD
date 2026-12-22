// forward_dynamics_gradient from the caller's acceleration and inverse mass matrix, against the
// same gradient from the applied force. argv: states. Prints the worst relative error of each state.
#include "grid.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using T=float;
#define CK(x) do {auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));exit(2);}}while(0)

int main(int,char**argv) {
    const int n=atoi(argv[1]);
    constexpr size_t NJ=grid::NUM_JOINTS,NV=grid::NUM_VEL,ROW=2*NV*NV;
    CK(grid::init_grid_kernel_attr_forward_dynamics_checked<T>());
    CK(grid::init_grid_kernel_attr_minv_checked<T>());
    CK(grid::init_grid_kernel_attr_forward_dynamics_gradient_checked<T>());
    cudaStream_t*streams=grid::init_grid_streams<T>();
    auto*model=grid::init_robotModel<T>();
    auto*data=grid::init_gridData<T>(n);
    if(!data)return 3;
    for(int k=0;k<n;k++) {
        T*x=&data->h_q_qd_u[3*NJ*k];
        for(size_t i=0;i<3*NJ;i++)x[i]=T(.3*std::sin(.7*k+1.3*i));
        if(grid::NUM_POS!=grid::NUM_VEL) {const T a=T(.2*(k+1));x[3]=x[4]=0;x[5]=std::sin(a);x[6]=std::cos(a);}
        for(size_t i=0;i<NJ;i++)data->h_q[NJ*k+i]=x[i];
        for(size_t i=0;i<2*NJ;i++)data->h_q_qd[2*NJ*k+i]=x[i];
    }
    const dim3 grid_dim(n,1,1),width(64,1,1);
    grid::forward_dynamics_gradient<T>(data,model,nullptr,T(-9.81),n,grid_dim,width,streams);
    const std::vector<T> want(data->h_df_du,data->h_df_du+n*ROW);
    grid::forward_dynamics<T>(data,model,nullptr,T(-9.81),n,grid_dim,width,streams);
    grid::minv<T>(data,model,n,grid_dim,width,streams);
    // The results of those two calls are the inputs of this one. Nothing else may supply them.
    CK(cudaMemset(data->d_df_du,255,n*ROW*sizeof(T)));
    CK(cudaMemset(data->d_Minv,255,n*NV*NV*sizeof(T)));
    CK(cudaMemset(data->d_workspace,255,grid::GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()*size_t(data->workspace_timestep_slots)));
    grid::forward_dynamics_gradient<T,true>(data,model,nullptr,T(-9.81),n,grid_dim,width,streams);
    CK(cudaGetLastError());
    for(int k=0;k<n;k++) {
        T scale=0,error=0;
        for(size_t i=0;i<ROW;i++) {
            const T a=data->h_df_du[k*ROW+i],b=want[k*ROW+i];
            scale=std::max(scale,std::abs(b));
            error=std::isfinite(a)?std::max(error,std::abs(a-b)):T(INFINITY);
        }
        printf("state %d %g\n",k,double(error/scale));
    }
    grid::close_grid<T>(streams,model,data);
    printf("OK\n");
}
