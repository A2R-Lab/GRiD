// The first-order dynamics wrappers in the MuJoCo convention: batched, compute-only and timing.
// argv: inputs.bin output.bin states. One input row per state: q | qd | u | qdd, NUM_JOINTS each.
// Writes each launch's output. The timing launches repeat state 0 once, then twice.
// -DREFUSED instead instantiates the calls that no MuJoCo kernel serves: it must not compile.
#include "grid.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifndef REAL
#define REAL float
#endif
using T=REAL;
#define CK(x) do {auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));exit(2);}}while(0)
constexpr auto ALL=grid::GRID_DATA_ALL;
// One row registers and launches the MuJoCo kernel of one family; the arguments after the
// counts are the flags before KIND.
#define BATCHED(F,result,width,...) \
    CK(grid::init_grid_kernel_attr_##F##_mjx_checked<T>()); \
    run(#F,result,size_t(width)*n,[&]{grid::F<T,__VA_ARGS__,ALL,true>(d,m,none,g,n,blocks,threads,s);}); \
    run(#F "_compute_only",result,size_t(width)*n,[&]{grid::F##_compute_only<T,__VA_ARGS__,ALL,true>(d,m,none,g,n,blocks,threads);});
#define TIMING(F,result,width,reps,...) \
    run(#F "_single_timing",result,width,[&]{grid::F##_single_timing<T,__VA_ARGS__,ALL,true>(d,m,none,g,reps,one,threads,s);});
// The per-family registration leaves the benchmark kernels out, and past 48 KB of shared memory
// a launch needs it.
using WithQdd=void(*)(T*,unsigned char*,const T*,const int,const T*,const grid::robotModel<T>*,T*,const T,const int);
using Applied=void(*)(T*,unsigned char*,const T*,const int,const grid::robotModel<T>*,T*,const T,const int);
#define OPT_IN(F,Signature,bytes) CK(cudaFuncSetAttribute(static_cast<Signature>(&grid::F##_kernel_single_timing<T,grid::GRID_DEFAULT_RESOURCE_TIER,true>), \
    cudaFuncAttributeMaxDynamicSharedMemorySize,(int)grid::bytes##_DYNAMIC_SHARED_MEM_BYTES<T>()));
constexpr size_t NJ=grid::NUM_JOINTS,NV=grid::NUM_VEL;

int main(int argc,char**argv) {
    if(argc!=4)return 1;
    const int n=atoi(argv[3]);
    cudaStream_t*s=grid::init_grid_streams<T>();
    auto*m=grid::init_robotModel<T>();
    auto*d=grid::init_gridData<T>(n);
    if(!d)return 3;
    std::vector<T> x(4*NJ*n);
    FILE*in=fopen(argv[1],"rb"),*out=fopen(argv[2],"wb");
    if(!in||!out||fread(x.data(),sizeof(T),x.size(),in)!=x.size())return 4;
    for(int k=0;k<n;k++) {
        memcpy(d->h_q_qd_u+3*NJ*k,&x[4*NJ*k],3*NJ*sizeof(T));
        memcpy(d->h_q_qd+2*NJ*k,&x[4*NJ*k],2*NJ*sizeof(T));
        memcpy(d->h_qdd+NJ*k,&x[4*NJ*k+3*NJ],NJ*sizeof(T));
    }
    CK(cudaMemcpy(d->d_q_qd_u,d->h_q_qd_u,3*NJ*n*sizeof(T),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d->d_q_qd,d->h_q_qd,2*NJ*n*sizeof(T),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d->d_qdd,d->h_qdd,NJ*n*sizeof(T),cudaMemcpyHostToDevice));
    const dim3 blocks(n,1,1),one(1,1,1),threads(64,1,1);
    const T g=T(-9.81);
    T*const none=nullptr;
    // The result is read from the device, where every form leaves it, over a NaN fill.
    auto run=[&](const char*name,T*result,size_t count,auto call) {
        CK(cudaMemset(result,255,count*sizeof(T)));CK(cudaDeviceSynchronize());
        call();
        CK(cudaDeviceSynchronize());CK(cudaGetLastError());
        std::vector<T> y(count);
        CK(cudaMemcpy(y.data(),result,count*sizeof(T),cudaMemcpyDeviceToHost));
        fwrite(y.data(),sizeof(T),count,out);
        printf("\nlaunched %s %zu\n",name,count);
    };
#ifdef REFUSED
    BATCHED(inverse_dynamics,d->d_c,1,false,true)
    TIMING(inverse_dynamics,d->d_c,1,1,true,true)
    BATCHED(inverse_dynamics_gradient,d->d_dc_du,1,false,true)
    TIMING(inverse_dynamics_gradient,d->d_dc_du,1,1,false,true)
    BATCHED(forward_dynamics_gradient,d->d_df_du,1,true)
    TIMING(forward_dynamics_gradient,d->d_df_du,1,1,true)
#else
    const size_t gradient=2*NV*NV;
    BATCHED(inverse_dynamics,d->d_c,NJ,true,true)
    BATCHED(inverse_dynamics_gradient,d->d_dc_du,gradient,true,true)
    BATCHED(forward_dynamics_gradient,d->d_df_du,gradient,false)
    OPT_IN(inverse_dynamics_gradient,WithQdd,INVERSE_DYNAMICS_GRADIENT)
    OPT_IN(forward_dynamics_gradient,Applied,FORWARD_DYNAMICS_GRADIENT)
    for(int reps:{1,2}) {
        TIMING(inverse_dynamics_gradient,d->d_dc_du,gradient,reps,true,true)
        TIMING(forward_dynamics_gradient,d->d_df_du,gradient,reps,false)
    }
#endif
    fclose(in);fclose(out);
    grid::close_grid<T>(s,m,d);
    printf("OK\n");
}
