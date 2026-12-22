// One family of generated kernels, launched through its _single_timing wrapper (repetitions
// of state 0) or its batched wrapper (one repetition of each state).
// argv: family single|batched counts capacity threads guard fill|zero inputs.bin output.bin
//   counts    comma separated: repetitions of each single launch, or states of the batched one
//   guard     elements before and after the output. 0 uses the buffer init_gridData allocated.
//   fill      every byte of the output buffer, guards included, starts at 255 (NaN), or 0
//   inputs    one row per state: q|qd|u|qdd, NUM_JOINTS values each, then NUM_VEL^2 of Minv.
//             The _qdd families launch the overload that reads the last two.
// Each launch refills the output buffer first and appends the whole of it to output.bin.
#include "grid.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#ifndef SCALAR
#define SCALAR float
#endif
using T=SCALAR;
#define CK(x) do {auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));exit(2);}}while(0)

using Data=grid::gridData<T>;
using Model=grid::robotModel<T>;
struct Family {
    const char *name;size_t row;T *Data::*device;
    std::function<void()> attributes;
    std::function<void(Data*,Model*,int,dim3,cudaStream_t*)> single,batched;
};
const dim3 ONE(1,1,1);
#define FAMILY(name,...) OVERLOAD(,name,(T),__VA_ARGS__)
#define TARGS(...) __VA_ARGS__
#define OVERLOAD(suffix,name,targs,row,device,...) {#name #suffix,size_t(row),&Data::device, \
    []{CK(grid::init_grid_kernel_attr_##name##_checked<T>());}, \
    [](Data*d,Model*m,int n,dim3 w,cudaStream_t*s){auto call=[&](auto...a){grid::name##_single_timing<TARGS targs>(d,m,a...,n,ONE,w,s);};call(__VA_ARGS__);}, \
    [](Data*d,Model*m,int n,dim3 w,cudaStream_t*s){auto call=[&](auto...a){grid::name<TARGS targs>(d,m,a...,n,ONE,w,s);};call(__VA_ARGS__);}}

const T G=T(-9.81);
T *const NO_FORCE=nullptr;
constexpr size_t NV=grid::NUM_VEL,NQ=grid::NUM_POS,NB=grid::NUM_BODIES;

int main(int argc,char**argv) {
    const std::vector<Family> families={
#if GRID_HAS_FORWARD_DYNAMICS
        FAMILY(forward_dynamics,NQ,d_qdd,NO_FORCE,G),
#endif
#ifdef GRID_HAS_ENERGY
        FAMILY(energy,3,d_energy,G),
#endif
#if GRID_HAS_END_EFFECTOR_POSE_HESSIAN
        FAMILY(end_effector_pose_hessian,6*grid::NUM_EES*NV*NV,d_end_effector_pose_hessian),
#endif
#ifdef GRID_HAS_OSC_INERTIA
        FAMILY(osc_inertia,36,d_osc_inertia),
#endif
#ifdef FEEDBACK_ALL_FAMILIES
        FAMILY(end_effector_pose,6*grid::NUM_EES,d_end_effector_pose),
        FAMILY(end_effector_pose_gradient,6*grid::NUM_EES*NV,d_end_effector_pose_gradient),
        FAMILY(inverse_dynamics,NV,d_c,NO_FORCE,G),
        FAMILY(minv,NV*NV,d_Minv),
        FAMILY(aba,NQ,d_qdd,NO_FORCE,G),
        FAMILY(crba,NV*NV,d_M),
        FAMILY(inverse_dynamics_gradient,2*NV*NV,d_dc_du,NO_FORCE,G),
        FAMILY(forward_dynamics_gradient,2*NV*NV,d_df_du,NO_FORCE,G),
        OVERLOAD(_qdd,inverse_dynamics,(T,true),NV,d_c,NO_FORCE,G),
        OVERLOAD(_qdd,inverse_dynamics_gradient,(T,true),2*NV*NV,d_dc_du,NO_FORCE,G),
        OVERLOAD(_qdd,forward_dynamics_gradient,(T,true),2*NV*NV,d_df_du,NO_FORCE,G),
        FAMILY(inverse_dynamics_regressor_gradient,20*NB*NV*NV,d_dY_dx,G),
        FAMILY(f_ext_gradient,6*NB*NV,d_dtau_dfext),
        FAMILY(f_ext_gradient_dq,6*NB*NV*NV,d_f_ext_gradient_dq),
        FAMILY(integrator,NQ+NV,d_x_kp1,NO_FORCE,G,T(.01)),
        FAMILY(integrator_gradient,6*NV*NV,d_dAB,NO_FORCE,G,T(.01)),
        FAMILY(integrator_with_gradient,6*NV*NV,d_dAB,NO_FORCE,G,T(.01)),
        FAMILY(generalized_gravity,NV,d_c,G),
        FAMILY(nonlinear_effects,NV,d_c,NO_FORCE,G),
        FAMILY(com,3+3*NV,d_com),
        FAMILY(ccrba,6*NV+6,d_ccrba),
        FAMILY(cmm_time_variation,6*NV,d_cmm_time_variation),
        FAMILY(frame_jacobian,6*NV,d_frame_jacobian),
        FAMILY(frame_jacobian_dot,6*NV,d_frame_jacobian_dot),
        FAMILY(frame_velocity,6,d_frame_velocity),
        FAMILY(frame_acceleration,6,d_frame_acceleration),
        FAMILY(frame_velocity_gradient,12*NV,d_frame_velocity_gradient),
        FAMILY(frame_acceleration_gradient,18*NV,d_frame_acceleration_gradient),
        FAMILY(end_effector_pose_runtime,6,d_eePose),
        FAMILY(end_effector_pose_gradient_runtime,6*NV,d_eePoseGrad),
        FAMILY(multi_target_position,3*grid::NUM_MULTI_TARGETS,d_multi_target_position),
        FAMILY(multi_target_position_gradient,3*NV*grid::NUM_MULTI_TARGETS,d_multi_target_position_gradient),
#endif
    };
    if(argc==2&&!strcmp(argv[1],"list")) {for(auto&f:families)printf("family %s %zu\n",f.name,f.row);return 0;}
    if(argc!=10)return 1;
    const Family *family=nullptr;
    for(auto&f:families) if(!strcmp(f.name,argv[1])) family=&f;
    if(!family)return 4;
    const bool single=!strcmp(argv[2],"single");
    std::vector<int> counts;
    for(char*at=argv[3];*at;) {counts.push_back(int(strtol(at,&at,10)));if(*at==',')++at;}
    const int capacity=atoi(argv[4]);
    const dim3 width(atoi(argv[5]),1,1);
    const size_t guard=atol(argv[6]),used=family->row*capacity,total=used+2*guard;
    const int fill=strcmp(argv[7],"fill")?0:255;

    setenv("GRID_WORKSPACE_TIMESTEP_SLOTS","1",1);
    family->attributes();
    cudaStream_t*streams=grid::init_grid_streams<T>();
    Model*model=grid::init_robotModel<T>();
    Data*data=grid::init_gridData<T>(capacity);
    if(!data)return 3;
    constexpr size_t NJ=grid::NUM_JOINTS,STRIDE=4*NJ+NV*NV;
    std::vector<T> inputs(STRIDE*capacity);
    FILE*in=fopen(argv[8],"rb");
    const size_t rows=in?fread(inputs.data(),sizeof(T)*STRIDE,capacity,in):0;
    if(in)fclose(in);
    if(rows<size_t(single?1:counts.back()))return 5;
    for(size_t k=0;k<rows;k++) {
        const T*row=&inputs[k*STRIDE];
        memcpy(data->h_q_qd_u+k*3*NJ,row,3*NJ*sizeof(T));
        memcpy(data->h_q_qd+k*2*NJ,row,2*NJ*sizeof(T));
        memcpy(data->h_q+k*NJ,row,NJ*sizeof(T));
        memcpy(data->h_qdd+k*NJ,row+3*NJ,NJ*sizeof(T));
        memcpy(data->h_Minv+k*NV*NV,row+4*NJ,NV*NV*sizeof(T));
    }
    T *own=data->*family->device,*buffer=own;
    if(guard) {CK(cudaMalloc(&buffer,total*sizeof(T)));data->*family->device=buffer+guard;}
    std::vector<T> out(total);
    FILE*f=fopen(argv[9],"wb");if(!f)return 6;
    for(int n:counts) {
        CK(cudaMemset(buffer,fill,total*sizeof(T)));
        CK(cudaDeviceSynchronize());
        (single?family->single:family->batched)(data,model,n,width,streams);
        CK(cudaDeviceSynchronize());CK(cudaGetLastError());
        CK(cudaMemcpy(out.data(),buffer,total*sizeof(T),cudaMemcpyDeviceToHost));
        if(fwrite(out.data(),sizeof(T),total,f)!=total)return 6;
        printf("\nlaunched %s %s %d\n",argv[1],argv[2],n);
    }
    fclose(f);
    data->*family->device=own;
    if(guard)CK(cudaFree(buffer));
    grid::close_grid<T>(streams,model,data);
    printf("OK\n");
}
