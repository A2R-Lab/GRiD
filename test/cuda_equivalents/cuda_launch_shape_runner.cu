// Launch shapes of the generated host wrappers, one case per process.
// argv: case blocks_x blocks_y blocks_z slots output.bin threads
// The host and device output are poisoned before the call and both written out after it,
// so a refused call and a state that was never computed are visible.
#include "grid.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using T=float;
constexpr int B=7;
#define CK(x) do {auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));exit(2);}}while(0)

int main(int argc,char**argv) {
    if(argc!=8)return 1;
    const char *which=argv[1];
    const dim3 blocks(atoi(argv[2]),atoi(argv[3]),atoi(argv[4])),width(atoi(argv[7]),1,1);
    setenv("GRID_WORKSPACE_TIMESTEP_SLOTS",argv[5],1);
    CK(grid::init_grid_kernel_attr_forward_dynamics_armature_gradient_checked<T>());
    CK(grid::init_grid_kernel_attr_forward_dynamics_checked<T>());
    CK(grid::init_grid_kernel_attr_inverse_dynamics_checked<T>());
    CK(cudaFuncSetAttribute(grid::forward_dynamics_kernel_single_timing<T>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)grid::FORWARD_DYNAMICS_DYNAMIC_SHARED_MEM_BYTES<T>()));
    cudaStream_t*streams=grid::init_grid_streams<T>();
    grid::robotModel<T>*model=grid::init_robotModel<T>();
    grid::gridData<T>*data=grid::init_gridData<T,B>();
    if(!data||!data->d_workspace||data->workspace_timestep_slots!=atoi(argv[5]))return 3;
    for(int k=0;k<B;k++) {
        T *q=data->h_q_qd_u+k*grid::Q_QD_U_STRIDE;
        for(int i=0;i<grid::Q_QD_U_STRIDE;i++) q[i]=T(.12*std::sin(.35*k+.41*i));
        if(grid::NUM_POS!=grid::NUM_VEL) {
            const double angle=.13*(k+1);
            q[3]=q[4]=T(0);q[5]=T(std::sin(angle));q[6]=T(std::cos(angle));
        }
    }
    T *device=nullptr,*host=nullptr;size_t row=0,used=0;  // values per state, and how many a kernel writes
    if(!strcmp(which,"armature")) {device=data->d_dqdd_da;host=data->h_dqdd_da;used=row=size_t(grid::NUM_VEL)*grid::NUM_ARMATURE_PARAMS;}
    else if(!strcmp(which,"inverse_dynamics")) {device=data->d_c;host=data->h_c;used=row=grid::NUM_JOINTS;}
    else if(!strncmp(which,"forward_dynamics",16)) {device=data->d_qdd;host=data->h_qdd;row=grid::NUM_JOINTS;used=grid::NUM_VEL;}
    else return 4;
    CK(cudaMemset(device,255,row*B*sizeof(T)));
    memset(host,255,row*B*sizeof(T));
    constexpr grid::gridDataKind K=grid::GRID_DATA_ALL;
    if(!strcmp(which,"armature"))
        grid::forward_dynamics_armature_gradient<T,K,false,grid::TIER_MINIMAL>(data,model,nullptr,T(-9.81),B,blocks,width,streams);
    else if(!strcmp(which,"inverse_dynamics"))
        grid::inverse_dynamics<T>(data,model,nullptr,T(-9.81),B,blocks,width,streams);
    else if(!strcmp(which,"forward_dynamics"))
        grid::forward_dynamics<T>(data,model,nullptr,T(-9.81),B,blocks,width,streams);
    else
        grid::forward_dynamics_single_timing<T>(data,model,nullptr,T(-9.81),2,blocks,width,streams);
    CK(cudaGetLastError());CK(cudaDeviceSynchronize());
    // This build defines GRID_GPUERRCHK_NO_EXIT, so a refusal comes back here.
    printf("\nrow=%zu used=%zu error=%d\n",row,used,(int)grid_consume_last_error());
    std::vector<T> out(2*row*B);
    memcpy(out.data(),host,row*B*sizeof(T));
    CK(cudaMemcpy(out.data()+row*B,device,row*B*sizeof(T),cudaMemcpyDeviceToHost));
    FILE*f=fopen(argv[6],"wb");if(!f||fwrite(out.data(),sizeof(T),out.size(),f)!=out.size())return 5;fclose(f);
    grid::close_grid<T>(streams,model,data);
    printf("OK\n");
}
