// Compile-only probes of kernels launched directly with MUJOCO_OUTPUT=true
// (test_cuda_mujoco_flag_slots.py). A kernel's template is kernel<T, RESOURCE_TIER, MUJOCO_OUTPUT>,
// which is not the order of the host wrappers. Each -DPROBE_* takes the address of some
// instantiations, as a launch or a cudaFuncSetAttribute call does. Together they either
// compile, or fail with one static_assert per kernel.
#include "grid.cuh"
using T = float;
template <typename F> void keep(F f) { static volatile F kept; kept = f; }
using Model = const grid::robotModel<T> *;
// The overloads of the kernels that have two: with qdd, without it, and with qdd and Minv.
using IdQdd = void (*)(T *, const T *, const int, const T *, Model, T *, const T, const int);
using IdPlain = void (*)(T *, const T *, const int, Model, T *, const T, const int);
using GradQdd = void (*)(T *, unsigned char *, const T *, const int, const T *, Model, T *, const T, const int);
using Loaded = void (*)(T *, unsigned char *, const T *, const int, Model, T *, const T, const int);
using GradGiven = void (*)(T *, unsigned char *, const T *, const int, const T *, const T *, Model, T *, const T, const int);
#define MUJOCO(K) grid::K<T, grid::TIER_SHARED, true>

void probe() {
#ifdef PROBE_KERNEL_VALUES
    keep(static_cast<IdQdd>(&MUJOCO(inverse_dynamics_kernel)));
    keep(&MUJOCO(crba_kernel));
    keep(&MUJOCO(minv_kernel));
    keep(&MUJOCO(forward_dynamics_kernel));
#endif
#ifdef PROBE_KERNEL_GRADIENTS
    // With a mimic joint these were the Pinocchio kernels under another name.
    keep(static_cast<GradQdd>(&MUJOCO(inverse_dynamics_gradient_kernel)));
    keep(static_cast<Loaded>(&MUJOCO(forward_dynamics_gradient_kernel)));
    keep(static_cast<GradQdd>(&MUJOCO(inverse_dynamics_gradient_kernel_single_timing)));
    keep(static_cast<Loaded>(&MUJOCO(forward_dynamics_gradient_kernel_single_timing)));
#endif
#ifdef PROBE_KERNEL_SECOND_ORDER
    // The launch of the 0.7.8 review is the first of these.
    keep(&MUJOCO(fdsva_so_kernel));
    keep(&MUJOCO(idsva_so_world_frame_kernel));
    keep(&MUJOCO(fdsva_so_kernel_single_timing));
    keep(&MUJOCO(idsva_so_world_frame_kernel_single_timing));
#endif
#ifdef PROBE_KERNEL_WITHOUT_QDD
    // No robot converts in these overloads.
    keep(static_cast<IdPlain>(&MUJOCO(inverse_dynamics_kernel)));
    keep(static_cast<Loaded>(&MUJOCO(inverse_dynamics_gradient_kernel)));
    keep(static_cast<GradGiven>(&MUJOCO(forward_dynamics_gradient_kernel)));
#endif
#ifdef PROBE_KERNEL_TIMING
    keep(static_cast<IdQdd>(&MUJOCO(inverse_dynamics_kernel_single_timing)));
    keep(&MUJOCO(crba_kernel_single_timing));
    keep(&MUJOCO(minv_kernel_single_timing));
    keep(&MUJOCO(forward_dynamics_kernel_single_timing));
#endif
#ifdef PROBE_KERNEL_INPUT_COST
    // The same numbers in both conventions: accepted on every robot.
    keep(&grid_plant::quadratic_input_cost_kernel<T, true>);
#endif
#ifdef PROBE_REGISTER_EVERY_KERNEL
    // Registers, and so instantiates, every kernel of the header that a launch may name.
    grid::init_grid_kernel_attrs<T>();
#endif
#ifdef PROBE_REGISTER_GRADIENT_MUJOCO
    grid::init_grid_kernel_attr_inverse_dynamics_gradient_mjx<T>();
#endif
#ifdef PROBE_OWN_ORDER_TIER_AS_FLAG
    // The kernels with a template order of their own. Most have no tier and one takes the flag
    // before it, so a tier written where the other kernels take theirs lands on the flag.
    // TIER_LITE is 1, which was `true`.
    keep(&grid_plant::momentum_cost_kernel<T, grid::TIER_LITE>);
    keep(&grid_plant::quadratic_state_cost_kernel<T, grid::TIER_LITE>);
    keep(&grid_plant::quadratic_input_cost_kernel<T, grid::TIER_LITE>);
    keep(&grid_plant::com_cost_kernel<T, grid::TIER_LITE>);
    keep(&grid_plant::ee_pos_cost_kernel<T, 0, grid::TIER_LITE>);
    keep(&grid_plant::plant_step_kernel<T, grid::IntegratorType::EULER, grid::TIER_LITE>);
    keep(&grid_plant::plant_step_gradient_kernel<T, grid::IntegratorType::EULER, grid::TIER_LITE>);
    keep(&grid_plant::plant_step_hessian_kernel<T, grid::IntegratorType::EULER, grid::TIER_SHARED, 1>);
#endif
#ifdef PROBE_OWN_ORDER_TIER_AS_FLAG_FLOATING
    keep(&grid::ee_pose_fk_batched_kernel<T, false, grid::TIER_LITE>);
#endif
#ifdef PROBE_OWN_ORDER_FLAG_AS_TIER
    keep(&grid_plant::momentum_cost_kernel<T, false, true>);
    keep(&grid_plant::plant_step_hessian_kernel<T, grid::IntegratorType::EULER, true>);
#endif
#ifdef PROBE_OWN_ORDER_AS_DECLARED
    // Each in its own order, with a tier as a constant, as a launch profile's constant and by default.
    keep(&grid_plant::momentum_cost_kernel<T>);
    keep(&grid_plant::momentum_cost_kernel<T, true, grid::TIER_LITE>);
    keep(&grid_plant::momentum_cost_kernel<T, false, grid::launch_cfg<grid::GRID_ALGO_DCCRBA>::TIER>);
    keep(&grid_plant::quadratic_state_cost_kernel<T, true>);
    keep(&grid_plant::com_cost_kernel<T, true>);
    keep(&grid_plant::ee_pos_cost_kernel<T, 0, true>);
    keep(&grid_plant::plant_step_kernel<T, grid::IntegratorType::EULER, true>);
    keep(&grid_plant::plant_step_hessian_kernel<T, grid::IntegratorType::EULER, grid::GRID_DEFAULT_RESOURCE_TIER, false>);
#endif
#ifdef PROBE_BATCHED_FK_WRAPPER
    // The wrapper without KIND or tier: the same call on a fixed and a floating base.
    grid::ee_pose_fk_batched<T, false, true>(nullptr, nullptr, 1, nullptr);
    grid::ee_pose_fk_batched<T>(nullptr, nullptr, 1, nullptr);
#endif
#ifdef PROBE_BATCHED_FK_WRAPPER_TIER
    grid::ee_pose_fk_batched<T, false, grid::TIER_LITE>(nullptr, nullptr, 1, nullptr);
#endif
#ifdef PROBE_KERNEL_WITHOUT_THE_PARAMETER
    // A kernel that never converts has two template parameters, and no place for the flag.
    keep(&grid::f_ext_gradient_kernel<T, grid::TIER_SHARED, true>);
#endif
}
