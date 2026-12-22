// The two frame-gradient wrappers in the MuJoCo convention, for the three reference frames.
// argv: inputs.bin output.bin states. One input row per state: q | qd | qdd, NUM_JOINTS each.
// Writes the batched and then the compute-only result of each frame, velocity before acceleration.
#include "grid.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using T=GRID_TEST_REAL;
#define CK(x) do {auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));exit(2);}}while(0)
constexpr auto ALL=grid::GRID_DATA_ALL;
// One row registers the kernel of one operation and launches its two batched forms.
#define LAUNCH(F,blocks6) \
    CK(grid::init_grid_kernel_attr_##F##_checked<T>()); \
    run(d->d_##F,blocks6*block*n,[&]{grid::F<T,false,ALL,true>(d,m,n,blocks,threads,s,-1,frame);}); \
    run(d->d_##F,blocks6*block*n,[&]{grid::F##_compute_only<T,false,ALL,true>(d,m,n,blocks,threads,-1,frame);});

int main(int argc,char**argv) {
    if(argc!=4)return 1;
    const int n=atoi(argv[3]);
    const size_t NJ=grid::NUM_JOINTS,block=6*grid::NUM_VEL;
    cudaStream_t*s=grid::init_grid_streams<T>();
    auto*m=grid::init_robotModel<T>();
    auto*d=grid::init_gridData<T>(n);
    if(!d)return 3;
    FILE*in=fopen(argv[1],"rb"),*out=fopen(argv[2],"wb");
    if(!in||!out||fread(d->h_q_qd_u,sizeof(T),3*NJ*n,in)!=3*NJ*n)return 4;
    CK(cudaMemcpy(d->d_q_qd_u,d->h_q_qd_u,3*NJ*n*sizeof(T),cudaMemcpyHostToDevice));
    const dim3 blocks(n,1,1),threads(64,1,1);
    // The result is read from the device, where every form leaves it, over a NaN fill.
    auto run=[&](T*result,size_t count,auto call) {
        CK(cudaMemset(result,255,count*sizeof(T)));CK(cudaDeviceSynchronize());
        call();
        CK(cudaDeviceSynchronize());CK(cudaGetLastError());
        std::vector<T> y(count);
        CK(cudaMemcpy(y.data(),result,count*sizeof(T),cudaMemcpyDeviceToHost));
        fwrite(y.data(),sizeof(T),count,out);
    };
    for(int frame=0;frame<3;frame++) {
        LAUNCH(frame_velocity_gradient,2)
        LAUNCH(frame_acceleration_gradient,3)
    }
    fclose(in);fclose(out);
    grid::close_grid<T>(s,m,d);
    printf("OK\n");
}
