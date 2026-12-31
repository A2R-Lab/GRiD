// grid_rbd._core — pybind11 Runner that dlopens a per-robot .so and
// dispatches numpy arrays through its C ABI.
//
// The per-robot .so is built at register_robot() time by
// grid_rbd._compile.compile_sources() from a generated grid.cuh plus
// the robot-agnostic wrapper.cu (see grid_rbd/wrapper_template.cu). It
// exports `extern "C"` symbols like:
//
//   int grid_rbd_init();
//   int grid_rbd_num_joints();
//   int grid_rbd_inverse_dynamics(const CT* q, const CT* qd, const CT* qdd_opt,
//                     CT* c_out, int batch, CT gravity,
//                     const CT* f_ext_opt);  // f_ext_opt may be nullptr
//   ... etc ...
//
// The Runner constructor dlopens the .so and resolves every symbol it
// knows about. Algorithms whose symbols are missing from a given .so
// (e.g. an old build before a method was added) raise a clear error
// at call time.
//
// Multiple runners can share a loaded robot image and its default context.
// Use the dlopen handle as the identity, including for hard-linked paths.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <optional>

#include <dlfcn.h>
#include <cstring>
#include <stdexcept>
#include <string>
#include <mutex>
#include <unordered_map>
#include <climits>
#include <limits>
#include <cstdlib>
#include <utility>
#include <tuple>
#include <vector>

// ── allocate-once host round trip (2026-10-01) ────────────────────────────────
// Generated methods flagged py_out_param in abi_specs take an optional caller-
// owned `out` (shape (batch, cols), the .so's dtype, C-contiguous, writeable) that
// the C ABI fills directly — pair with Runner.pinned_empty for a page-locked
// destination. Validated, never copied, returned as-is; None allocates as before.
template <typename CT>
static pybind11::array_t<CT> grid_py_out(pybind11::object out_opt, int batch, int cols, const char* name) {
    namespace py = pybind11;
    if (out_opt.is_none()) return py::array_t<CT>({batch, cols});
    if (!py::isinstance<py::array>(out_opt))
        throw std::invalid_argument(std::string(name) + ": out must be a numpy array");
    auto out = py::reinterpret_borrow<py::array>(out_opt);
    if (!out.dtype().is(py::dtype::of<CT>()))
        throw std::invalid_argument(std::string(name) + ": out has the wrong dtype for this robot .so");
    if (out.ndim() != 2 || out.shape(0) != batch || out.shape(1) != cols)
        throw std::invalid_argument(std::string(name) + ": out must have shape (" + std::to_string(batch)
                                    + ", " + std::to_string(cols) + ")");
    if (!(out.flags() & py::array::c_style) || !out.writeable())
        throw std::invalid_argument(std::string(name) + ": out must be C-contiguous and writeable");
    return py::reinterpret_borrow<py::array_t<CT>>(out);
}

// Matrix-shaped rows (the gradients): None allocates (batch, rows, cols) as before; a
// caller-owned `out` is the FLAT per-item buffer (batch, rows*cols) in the C ABI's raw
// layout — the handle returns the public (batch, rows, cols) array as a view of it.
template <typename CT>
static pybind11::array_t<CT> grid_py_out(pybind11::object out_opt, int batch, int rows, int cols, const char* name) {
    if (out_opt.is_none()) return pybind11::array_t<CT>({batch, rows, cols});
    return grid_py_out<CT>(out_opt, batch, rows * cols, name);
}

namespace py = pybind11;

// codex follow-up (2026-09-24): a native wait that can block behind a REPLAY ADMISSION
// TOKEN — held across Python code by another thread (GraphCallable.replay) — must not
// hold the GIL, or that thread can never reach its graph_end(): exclusive admission
// (runtime-parameter setters, launch overrides), context close / arena drain, and the
// token bracket itself. No Python object is touched inside a released section (array
// data pointers are taken before it). Guarded: a call from a thread without the GIL
// (never expected) is a no-op instead of an abort.
struct GridNoGil {
    std::optional<py::gil_scoped_release> r;
    GridNoGil() { if (PyGILState_Check()) r.emplace(); }
};


// Every host method on a context shares staging buffers, including calls via
// another Runner. Preserve the previous serialization of NumPy calls without
// holding the GIL. A local static inside the template would split the lock by
// signature. Device-native backends and context admission keep their own locks.
static std::mutex grid_staging_mutex;

template <class Fn, class... Args>
static int grid_staged_call(Fn fn, Args... args) {
    GridNoGil nogil;
    std::lock_guard<std::mutex> lock(grid_staging_mutex);
    return fn(args...);  // release staging before reacquiring the GIL
}

// ─── C ABI function signatures (must match wrapper_template.cu) ──────────────
//
// fp64 (Phase 8): the per-robot .so's `extern "C"` symbols take `const CT*` /
// `CT*` where CT == float (default) or CT == double (a .so built with
// -DGRID_WRAPPER_T_DOUBLE). dlsym carries no type, so the Runner must declare
// its function-pointer typedefs AND its numpy buffers in the SAME element type
// as the .so it dlopen'd. We therefore template the whole signature set + Runner
// on the buffer C-type CT and register one pybind class per dtype (Runner =
// float, RunnerF64 = double). The float path is unchanged.
// By-value gravity, dt and barrier weights use the same scalar type as the
// buffers throughout Python, the function pointers and the C ABI.
template <class CT>
struct CAbi {
    using fn_int_v_t        = int (*)();
    using fn_int_i_t        = int (*)(int);
    using fn_int_s_t        = int (*)(const char*);   // kernel_max_threads(algo)
    using fn_int_ii_t       = int (*)(int, int);      // set_threads_for(algo, n)
    using fn_int_iii_t      = int (*)(int, int, int); // set_threads_for_n(algo, threshold, n_small)
    using fn_int_ipp_t      = int (*)(int, int*, int*); // get_batch_switch(algo, &threshold, &n_small)
    using fn_ll_i_t         = long long (*)(int);       // device_pool_bytes(ws_slots)
    using fn_int_pulli_t    = int (*)(void*, unsigned long long, int); // set_device_pool(base, bytes, ws_slots)
    using fn_ll_v_t         = long long (*)();          // device_pool_used()
    using fn_dyn_t         = int (*)(long long, const CT*, const CT*, const CT*,
                                      CT*, int, CT, const CT*);
    using fn_dyn_no_fext_t = int (*)(long long, const CT*, const CT*, const CT*,
                                      CT*, int, CT);
    using fn_fk_batched_t   = int (*)(long long, const CT*, CT*, int, int);
    using fn_loaded_bias_t = int (*)(long long, const CT*, const CT*, CT*, int, CT, const CT*);
    using fn_integrator_t   = int (*)(long long, const CT*, const CT*, const CT*,
                                      CT*, int, const CT*, CT, CT, int);
    using fn_plant_cost_t   = int (*)(long long, const CT*, const CT*, const CT*,
                                      CT*, CT*, CT*, int);
    using fn_plant_barrier_t = int (*)(long long, const CT*, const CT*, const CT*, CT,
                                       CT*, CT*, CT*, int);
    using fn_plant_step_t   = int (*)(long long, const CT*, const CT*, CT*,
                                      int, const CT*, CT, CT, int);
    using fn_plant_mom_t    = int (*)(long long, const CT*, const CT*, const CT*, const CT*,
                                      CT*, CT*, CT*, int);
    using fn_q_out_t        = int (*)(long long, const CT*, CT*, int);
    using fn_q_qd_out_t     = int (*)(long long, const CT*, const CT*, CT*, int);
    using fn_frame_jac_t    = int (*)(long long, const CT*, CT*, int, int, int);
    using fn_frame_jac_dot_t = int (*)(long long, const CT*, const CT*, CT*, int, int, int);
    using fn_frame_acc_t    = int (*)(long long, const CT*, const CT*, const CT*, CT*, int, int, int);
    using fn_ee_runtime_t   = int (*)(long long, const CT*, CT*, int, int, const CT*);
    using fn_tool_fext_t    = int (*)(long long, const CT*, const CT*, int, const CT*, CT*, int);  // grid_rbd_tool_fext
    using fn_contact_fext_t = int (*)(long long, const CT*, const CT*, CT*, int);                   // grid_rbd_contact_fext
    using fn_wrench_point_t = int (*)(long long, const CT*, const CT*, const CT*, CT*, int);        // grid_rbd_world_wrench_{gradient,hessian}_point
    using fn_q_qd_out_grav_t = int (*)(long long, const CT*, const CT*, CT*, int, CT);
    using fn_q_out_grav_t   = int (*)(long long, const CT*, CT*, int, CT);
    using fn_set_params_t   = int (*)(long long, const CT*);   // set_{inertia,transform,joint_dynamics}_params
    using fn_get_params_t   = int (*)(long long, CT*);
    using fn_validate_params_t = int (*)(const long double*, int);
    // W04-B B1 runtime contexts: id-taking launch-override setters + the context API
    using fn_ctx_int_v_t    = int (*)(long long);                    // threads_per_block(ctx)
    using fn_ctx_int_i_t    = int (*)(long long, int);               // set_threads_per_block(ctx, n)
    using fn_ctx_int_ii_t   = int (*)(long long, int, int);          // set_threads_for(ctx, algo, n)
    using fn_ctx_int_iii_t  = int (*)(long long, int, int, int);     // set_threads_for_n(ctx, algo, threshold, n_small)
    using fn_ctx_int_ipp_t  = int (*)(long long, int, int*, int*);   // get_batch_switch(ctx, algo, &threshold, &n_small)
    using fn_ctx_create_t   = int (*)(void*, unsigned long long, int, long long*);  // ctx_create(base, bytes, ws_slots, &id)
    using fn_ctx_close_t    = int (*)(long long);                    // ctx_close(id)
    using fn_ctx_idp_t      = int (*)(long long*);                   // ctx_default_id(&id)
    using fn_ctx_profile_t  = int (*)(long long, void*);             // ctx_profile(id, GridDeviceProfile*)
    using fn_ctx_version_t  = int (*)(long long, unsigned long long*);  // ctx_version(id, &version)  (B2)
    using fn_graph_begin_t  = int (*)(long long, unsigned long long, long long*);  // graph_begin(id, version, &token) (R5)
    using fn_graph_end_t    = int (*)(long long);                    // graph_end(token)
    using fn_ctx_count_t    = int (*)();                             // ctx_count()
};


// ─── Runner ──────────────────────────────────────────────────────────────────

template <class CT>
class RunnerT {
    // C-ABI function-pointer typedefs (parameterized on the buffer dtype CT).
    using fn_int_v_t = typename CAbi<CT>::fn_int_v_t;
    using fn_int_i_t = typename CAbi<CT>::fn_int_i_t;
    using fn_int_s_t = typename CAbi<CT>::fn_int_s_t;
    using fn_int_ii_t = typename CAbi<CT>::fn_int_ii_t;
    using fn_int_iii_t = typename CAbi<CT>::fn_int_iii_t;
    using fn_int_ipp_t = typename CAbi<CT>::fn_int_ipp_t;
    using fn_ll_i_t = typename CAbi<CT>::fn_ll_i_t;
    using fn_int_pulli_t = typename CAbi<CT>::fn_int_pulli_t;
    using fn_ll_v_t = typename CAbi<CT>::fn_ll_v_t;
    using fn_dyn_t = typename CAbi<CT>::fn_dyn_t;
    using fn_dyn_no_fext_t = typename CAbi<CT>::fn_dyn_no_fext_t;
    using fn_fk_batched_t = typename CAbi<CT>::fn_fk_batched_t;
    using fn_loaded_bias_t = typename CAbi<CT>::fn_loaded_bias_t;
    using fn_integrator_t = typename CAbi<CT>::fn_integrator_t;
    using fn_plant_cost_t = typename CAbi<CT>::fn_plant_cost_t;
    using fn_plant_barrier_t = typename CAbi<CT>::fn_plant_barrier_t;
    using fn_plant_step_t = typename CAbi<CT>::fn_plant_step_t;
    using fn_plant_mom_t = typename CAbi<CT>::fn_plant_mom_t;
    using fn_q_out_t = typename CAbi<CT>::fn_q_out_t;
    using fn_q_qd_out_t = typename CAbi<CT>::fn_q_qd_out_t;
    using fn_frame_jac_t = typename CAbi<CT>::fn_frame_jac_t;
    using fn_frame_jac_dot_t = typename CAbi<CT>::fn_frame_jac_dot_t;
    using fn_frame_acc_t = typename CAbi<CT>::fn_frame_acc_t;
    using fn_ee_runtime_t = typename CAbi<CT>::fn_ee_runtime_t;
    using fn_tool_fext_t = typename CAbi<CT>::fn_tool_fext_t;
    using fn_contact_fext_t = typename CAbi<CT>::fn_contact_fext_t;
    using fn_wrench_point_t = typename CAbi<CT>::fn_wrench_point_t;
    using fn_q_qd_out_grav_t = typename CAbi<CT>::fn_q_qd_out_grav_t;
    using fn_q_out_grav_t = typename CAbi<CT>::fn_q_out_grav_t;
    using fn_set_params_t = typename CAbi<CT>::fn_set_params_t;
    using fn_get_params_t = typename CAbi<CT>::fn_get_params_t;
    using fn_validate_params_t = typename CAbi<CT>::fn_validate_params_t;
    using fn_ctx_int_v_t = typename CAbi<CT>::fn_ctx_int_v_t;
    using fn_ctx_int_i_t = typename CAbi<CT>::fn_ctx_int_i_t;
    using fn_ctx_int_ii_t = typename CAbi<CT>::fn_ctx_int_ii_t;
    using fn_ctx_int_iii_t = typename CAbi<CT>::fn_ctx_int_iii_t;
    using fn_ctx_int_ipp_t = typename CAbi<CT>::fn_ctx_int_ipp_t;
    using fn_ctx_create_t = typename CAbi<CT>::fn_ctx_create_t;
    using fn_ctx_close_t = typename CAbi<CT>::fn_ctx_close_t;
    using fn_ctx_idp_t = typename CAbi<CT>::fn_ctx_idp_t;
    using fn_ctx_profile_t = typename CAbi<CT>::fn_ctx_profile_t;
    using fn_ctx_version_t = typename CAbi<CT>::fn_ctx_version_t;
    using fn_graph_begin_t = typename CAbi<CT>::fn_graph_begin_t;
    using fn_graph_end_t = typename CAbi<CT>::fn_graph_end_t;
    using fn_ctx_count_t = typename CAbi<CT>::fn_ctx_count_t;
    // Per-dtype numpy array alias: an input is force-cast to CT, outputs are CT.
    using arr_t = py::array_t<CT, py::array::c_style | py::array::forcecast>;
public:
    explicit RunnerT(const std::string& so_path) {
        handle_ = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle_) {
            throw std::runtime_error(
                std::string("dlopen failed for ") + so_path + ": " + dlerror());
        }

        // Metadata symbols — required.
        plant_shared_bytes_ = reinterpret_cast<decltype(plant_shared_bytes_)>(opt_sym("grid_rbd_plant_shared_bytes"));
        fn_num_joints_       = reinterpret_cast<fn_int_v_t>(require_sym("grid_rbd_num_joints"));
        fn_num_vel_          = reinterpret_cast<fn_int_v_t>(require_sym("grid_rbd_num_vel"));
        fn_num_ees_          = reinterpret_cast<fn_int_v_t>(require_sym("grid_rbd_num_ees"));
        fn_num_bodies_       = reinterpret_cast<fn_int_v_t>(require_sym("grid_rbd_num_bodies"));
        fn_max_batch_        = reinterpret_cast<fn_int_v_t>(require_sym("grid_rbd_max_batch"));
        fn_max_perf_level_threads_ = reinterpret_cast<fn_int_v_t>(require_sym("grid_rbd_max_perf_level_threads"));
        fn_threads_per_block_ = reinterpret_cast<fn_ctx_int_v_t>(require_sym("grid_rbd_threads_per_block"));
        fn_set_threads_per_block_ = reinterpret_cast<fn_ctx_int_i_t>(require_sym("grid_rbd_set_threads_per_block"));
        fn_ctx_create_       = reinterpret_cast<fn_ctx_create_t>(require_sym("grid_rbd_ctx_create"));
        fn_ctx_close_        = reinterpret_cast<fn_ctx_close_t>(require_sym("grid_rbd_ctx_close"));
        fn_ctx_default_id_   = reinterpret_cast<fn_ctx_idp_t>(require_sym("grid_rbd_ctx_default_id"));
        fn_ctx_profile_      = reinterpret_cast<fn_ctx_profile_t>(require_sym("grid_rbd_ctx_profile"));
        fn_ctx_version_      = reinterpret_cast<fn_ctx_version_t>(require_sym("grid_rbd_ctx_version"));
        fn_graph_begin_      = reinterpret_cast<fn_graph_begin_t>(require_sym("grid_rbd_graph_begin"));
        fn_graph_end_        = reinterpret_cast<fn_graph_end_t>(require_sym("grid_rbd_graph_end"));
        fn_ctx_count_        = reinterpret_cast<fn_ctx_count_t>(require_sym("grid_rbd_ctx_count"));
        // E1 kernel ceiling + E6 per-algo/batch-regime overlays.
        fn_kernel_max_threads_ = reinterpret_cast<fn_int_s_t>(require_sym("grid_rbd_kernel_max_threads"));
        fn_set_threads_for_  = reinterpret_cast<fn_ctx_int_ii_t>(require_sym("grid_rbd_set_threads_for"));
        fn_algo_count_       = reinterpret_cast<fn_int_v_t>(require_sym("grid_rbd_algo_count"));
        fn_set_threads_for_n_ = reinterpret_cast<fn_ctx_int_iii_t>(require_sym("grid_rbd_set_threads_for_n"));
        fn_get_batch_switch_ = reinterpret_cast<fn_ctx_int_ipp_t>(require_sym("grid_rbd_get_batch_switch"));
        fn_device_pool_bytes_ = reinterpret_cast<fn_ll_i_t>(require_sym("grid_rbd_device_pool_bytes"));
        fn_set_device_pool_  = reinterpret_cast<fn_int_pulli_t>(require_sym("grid_rbd_set_device_pool"));
        fn_device_pool_used_ = reinterpret_cast<fn_ll_v_t>(require_sym("grid_rbd_device_pool_used"));
        fn_init_             = reinterpret_cast<fn_int_v_t>(require_sym("grid_rbd_init"));
        fn_close_            = reinterpret_cast<fn_int_v_t>(require_sym("grid_rbd_close"));

        // Algorithm symbols — required for v1 surface.
        fn_inverse_dynamics_             = reinterpret_cast<fn_dyn_t>(require_sym("grid_rbd_inverse_dynamics"));
        // MuJoCo output-convention ID kernel: optional symbol — present ONLY in a
        // mjx-capable .so (floating, non-mimic, non-skew; gated on GRID_RBD_WITH_MUJOCO
        // in the wrapper). nullptr on fixed-base / mimic / older .so, in which case
        // the mjx method raises.
        fn_inverse_dynamics_mujoco_      = reinterpret_cast<fn_dyn_t>(opt_sym("grid_rbd_inverse_dynamics_mujoco"));
        fn_minv_             = reinterpret_cast<fn_q_out_t>(require_sym("grid_rbd_minv"));
        fn_fd_               = reinterpret_cast<fn_dyn_t>  (require_sym("grid_rbd_forward_dynamics"));
        fn_fd_armature_       = reinterpret_cast<fn_dyn_t>(opt_sym("grid_rbd_forward_dynamics_armature_gradient"));
        auto armature_count = reinterpret_cast<fn_int_v_t>(opt_sym("grid_rbd_num_armature_params"));
        num_armature_params_ = armature_count ? armature_count() : 0;
        fn_aba_              = reinterpret_cast<fn_dyn_t>  (require_sym("grid_rbd_aba"));
        fn_crba_             = reinterpret_cast<fn_q_out_t>(require_sym("grid_rbd_crba"));
        fn_crba_mujoco_      = reinterpret_cast<fn_q_out_t>(opt_sym("grid_rbd_crba_mujoco"));  // floating only
        // floating-base mjx value kernels (optional; present only on a floating .so)
        fn_fd_mujoco_        = reinterpret_cast<fn_dyn_t>(opt_sym("grid_rbd_forward_dynamics_mujoco"));
        fn_aba_mujoco_       = reinterpret_cast<fn_dyn_t>(opt_sym("grid_rbd_aba_mujoco"));
        fn_coriolis_matrix_mujoco_ = reinterpret_cast<fn_q_qd_out_t>(opt_sym("grid_rbd_coriolis_matrix_mujoco"));
        fn_frame_jacobian_mujoco_  = reinterpret_cast<fn_frame_jac_t>(opt_sym("grid_rbd_frame_jacobian_mujoco"));
        fn_frame_jacobian_dot_mujoco_ = reinterpret_cast<fn_frame_jac_dot_t>(opt_sym("grid_rbd_frame_jacobian_dot_mujoco"));
        fn_frame_velocity_mujoco_     = reinterpret_cast<fn_frame_jac_dot_t>(opt_sym("grid_rbd_frame_velocity_mujoco"));
        fn_frame_acceleration_mujoco_ = reinterpret_cast<fn_frame_acc_t>(opt_sym("grid_rbd_frame_acceleration_mujoco"));
        fn_frame_velocity_gradient_mujoco_     = reinterpret_cast<fn_frame_jac_dot_t>(opt_sym("grid_rbd_frame_velocity_gradient_mujoco"));
        fn_frame_acceleration_gradient_mujoco_ = reinterpret_cast<fn_frame_acc_t>(opt_sym("grid_rbd_frame_acceleration_gradient_mujoco"));
        fn_osc_inertia_mujoco_     = reinterpret_cast<fn_q_out_t>(opt_sym("grid_rbd_osc_inertia_mujoco"));
        // floating-base mjx value kernels (optional; present only on a floating .so)
        fn_minv_mujoco_      = reinterpret_cast<fn_q_out_t>(opt_sym("grid_rbd_minv_mujoco"));
        fn_com_mujoco_       = reinterpret_cast<fn_q_out_t>(opt_sym("grid_rbd_com_mujoco"));
        fn_ccrba_mujoco_     = reinterpret_cast<fn_q_qd_out_t>(opt_sym("grid_rbd_ccrba_mujoco"));
        fn_energy_mujoco_    = reinterpret_cast<fn_q_qd_out_grav_t>(opt_sym("grid_rbd_energy_mujoco"));
        fn_kinetic_energy_regressor_mujoco_   = reinterpret_cast<fn_q_qd_out_t>(opt_sym("grid_rbd_kinetic_energy_regressor_mujoco"));
        fn_potential_energy_regressor_mujoco_ = reinterpret_cast<fn_q_out_grav_t>(opt_sym("grid_rbd_potential_energy_regressor_mujoco"));
        fn_ee_pose_          = reinterpret_cast<fn_q_out_t>  (require_sym("grid_rbd_end_effector_pose"));
        fn_ee_pose_grad_     = reinterpret_cast<fn_q_out_t>  (require_sym("grid_rbd_end_effector_pose_gradient"));
        // floating-base mjx EE kernels (optional; present only on a floating .so)
        fn_ee_pose_mujoco_      = reinterpret_cast<fn_q_out_t>(opt_sym("grid_rbd_end_effector_pose_mujoco"));
        fn_ee_pose_grad_mujoco_ = reinterpret_cast<fn_q_out_t>(opt_sym("grid_rbd_end_effector_pose_gradient_mujoco"));
        fn_inverse_dynamics_gradient_        = reinterpret_cast<fn_dyn_t>(require_sym("grid_rbd_inverse_dynamics_gradient"));
        fn_inverse_dynamics_gradient_mujoco_ = reinterpret_cast<fn_dyn_t>(opt_sym("grid_rbd_inverse_dynamics_gradient_mujoco"));  // floating only
        fn_fd_grad_          = reinterpret_cast<fn_dyn_t>  (require_sym("grid_rbd_forward_dynamics_gradient"));
        fn_fd_grad_mujoco_   = reinterpret_cast<fn_dyn_t>  (opt_sym("grid_rbd_forward_dynamics_gradient_mujoco"));  // floating only
        // Phase-C extension: hessian + SO. Required for v0.1+ .so files.
        fn_ee_pose_hessian_  = reinterpret_cast<fn_q_out_t>  (require_sym("grid_rbd_end_effector_pose_hessian"));
        fn_ee_pose_hessian_mujoco_ = reinterpret_cast<fn_q_out_t>(opt_sym("grid_rbd_end_effector_pose_hessian_mujoco"));  // floating only
        fn_idsva_so_         = reinterpret_cast<fn_dyn_t>(require_sym("grid_rbd_idsva_so"));
        fn_idsva_so_mujoco_  = reinterpret_cast<fn_dyn_t>(opt_sym("grid_rbd_idsva_so_mujoco"));  // floating only
        fn_id_regressor_        = reinterpret_cast<fn_dyn_no_fext_t>(require_sym("grid_rbd_inverse_dynamics_regressor"));
        fn_id_regressor_mujoco_ = reinterpret_cast<fn_dyn_no_fext_t>(opt_sym("grid_rbd_inverse_dynamics_regressor_mujoco"));  // floating only
        fn_fdsva_so_         = reinterpret_cast<fn_dyn_t>  (require_sym("grid_rbd_fdsva_so"));
        fn_fdsva_so_mujoco_  = reinterpret_cast<fn_dyn_t>  (opt_sym("grid_rbd_fdsva_so_mujoco"));  // floating only
        // page-locked host buffers (2026-10-01; optional: an older .so lacks them)
        fn_pinned_alloc_ = reinterpret_cast<fn_pinned_alloc_t>(opt_sym("grid_rbd_pinned_alloc"));
        fn_pinned_free_  = reinterpret_cast<fn_pinned_free_t>(opt_sym("grid_rbd_pinned_free"));
        fn_is_pinned_    = reinterpret_cast<fn_is_pinned_t>(opt_sym("grid_rbd_is_pinned"));
        fn_integrator_       = reinterpret_cast<fn_integrator_t>(require_sym("grid_rbd_integrator"));
        fn_integrator_mujoco_ = reinterpret_cast<fn_integrator_t>(opt_sym("grid_rbd_integrator_mujoco"));  // floating only
        fn_integrator_grad_  = reinterpret_cast<fn_integrator_t>(require_sym("grid_rbd_integrator_gradient"));
        fn_integrator_grad_mujoco_ = reinterpret_cast<fn_integrator_t>(opt_sym("grid_rbd_integrator_gradient_mujoco"));  // floating only

        // grid_plant C ABI (G1). The quadratic costs + barriers are always
        // exported; step/gradient/hessian and the ee/com/momentum costs are
        // feature-gated in the wrapper (GRID_PLANT_HAS_*), so those stay
        // optional and the handle methods raise a clear error when null.
        fn_plant_state_cost_ = reinterpret_cast<fn_plant_cost_t>(require_sym("grid_plant_quadratic_state_cost"));
        fn_plant_input_cost_ = reinterpret_cast<fn_plant_cost_t>(require_sym("grid_plant_quadratic_input_cost"));
        fn_plant_pos_barrier_ = reinterpret_cast<fn_plant_barrier_t>(require_sym("grid_plant_joint_position_barrier"));
        fn_plant_vel_barrier_ = reinterpret_cast<fn_plant_barrier_t>(require_sym("grid_plant_joint_velocity_barrier"));
        fn_plant_tor_barrier_ = reinterpret_cast<fn_plant_barrier_t>(require_sym("grid_plant_joint_torque_barrier"));
        fn_plant_step_       = reinterpret_cast<fn_plant_step_t>(opt_sym("grid_plant_step"));
        fn_plant_step_mujoco_ = reinterpret_cast<fn_plant_step_t>(opt_sym("grid_plant_step_mujoco"));  // floating only
        fn_plant_ee_cost_    = reinterpret_cast<fn_plant_cost_t>(opt_sym("grid_plant_ee_pos_cost"));
        fn_plant_com_cost_   = reinterpret_cast<fn_plant_cost_t>(opt_sym("grid_plant_com_cost"));
        fn_plant_mom_cost_   = reinterpret_cast<fn_plant_mom_t>(opt_sym("grid_plant_momentum_cost"));
        fn_plant_ee_cost_mujoco_  = reinterpret_cast<fn_plant_cost_t>(opt_sym("grid_rbd_ee_pos_cost_mujoco"));   // floating only
        fn_plant_com_cost_mujoco_ = reinterpret_cast<fn_plant_cost_t>(opt_sym("grid_rbd_com_cost_mujoco"));      // floating only
        fn_plant_mom_cost_mujoco_ = reinterpret_cast<fn_plant_mom_t>(opt_sym("grid_rbd_momentum_cost_mujoco")); // floating only
        fn_plant_state_cost_mujoco_ = reinterpret_cast<fn_plant_cost_t>(opt_sym("grid_rbd_quadratic_state_cost_mujoco")); // floating only
        fn_plant_step_grad_  = reinterpret_cast<fn_plant_step_t>(opt_sym("grid_plant_step_gradient"));
        fn_plant_step_grad_mujoco_ = reinterpret_cast<fn_plant_step_t>(opt_sym("grid_plant_step_gradient_mujoco"));  // floating only
        fn_plant_step_hess_  = reinterpret_cast<fn_plant_step_t>(opt_sym("grid_plant_step_hessian"));
        fn_plant_step_hess_mujoco_ = reinterpret_cast<fn_plant_step_t>(opt_sym("grid_plant_step_hessian_mujoco"));  // floating only

        // G2 batched FK (pos+quat) — returns rc=3 on floating-base/mimic robots.
        fn_fk_batched_      = reinterpret_cast<fn_fk_batched_t>(require_sym("grid_rbd_fk_batched"));

        // F2 centroidal / energy / general-frame kinematics. com/ccrba/energy/
        // gg/nle are always emitted with the "all" profile; frame_jacobian* /
        // osc_inertia are opt-in codegen (the C-ABI returns rc=3 if the family
        // wasn't generated).
        fn_com_                = reinterpret_cast<fn_q_out_t>(require_sym("grid_rbd_com"));
        fn_ccrba_              = reinterpret_cast<fn_q_qd_out_t>(require_sym("grid_rbd_ccrba"));
        fn_energy_             = reinterpret_cast<fn_q_qd_out_grav_t>(require_sym("grid_rbd_energy"));
        fn_generalized_gravity_ = reinterpret_cast<fn_q_out_grav_t>(require_sym("grid_rbd_generalized_gravity"));
        fn_generalized_gravity_mujoco_ = reinterpret_cast<fn_q_out_grav_t>(opt_sym("grid_rbd_generalized_gravity_mujoco"));  // floating only
        fn_nonlinear_effects_  = reinterpret_cast<fn_loaded_bias_t>(require_sym("grid_rbd_nonlinear_effects"));
        fn_nonlinear_effects_mujoco_ = reinterpret_cast<fn_loaded_bias_t>(opt_sym("grid_rbd_nonlinear_effects_mujoco"));  // floating only
        fn_frame_jacobian_     = reinterpret_cast<fn_frame_jac_t>(require_sym("grid_rbd_frame_jacobian"));
        fn_frame_jacobian_dot_ = reinterpret_cast<fn_frame_jac_dot_t>(require_sym("grid_rbd_frame_jacobian_dot"));
        fn_frame_velocity_     = reinterpret_cast<fn_frame_jac_dot_t>(require_sym("grid_rbd_frame_velocity"));
        fn_frame_acceleration_ = reinterpret_cast<fn_frame_acc_t>(require_sym("grid_rbd_frame_acceleration"));
        fn_frame_velocity_gradient_     = reinterpret_cast<fn_frame_jac_dot_t>(require_sym("grid_rbd_frame_velocity_gradient"));
        fn_frame_acceleration_gradient_ = reinterpret_cast<fn_frame_acc_t>(require_sym("grid_rbd_frame_acceleration_gradient"));
        fn_osc_inertia_        = reinterpret_cast<fn_q_out_t>(require_sym("grid_rbd_osc_inertia"));
        fn_ee_pose_runtime_      = reinterpret_cast<fn_ee_runtime_t>(require_sym("grid_rbd_end_effector_pose_runtime"));
        fn_ee_pose_grad_runtime_ = reinterpret_cast<fn_ee_runtime_t>(require_sym("grid_rbd_end_effector_pose_gradient_runtime"));
        fn_ee_pose_runtime_mujoco_      = reinterpret_cast<fn_ee_runtime_t>(opt_sym("grid_rbd_end_effector_pose_runtime_mujoco"));            // floating only
        fn_ee_pose_grad_runtime_mujoco_ = reinterpret_cast<fn_ee_runtime_t>(opt_sym("grid_rbd_end_effector_pose_gradient_runtime_mujoco")); // floating only
        fn_tool_fext_            = reinterpret_cast<fn_tool_fext_t>(opt_sym("grid_rbd_tool_fext"));  // enable_tool only
        fn_contact_fext_         = reinterpret_cast<fn_contact_fext_t>(opt_sym("grid_rbd_contact_fext"));           // contact_frames only
        fn_num_contact_frames_   = reinterpret_cast<fn_int_v_t>(opt_sym("grid_rbd_num_contact_frames"));
        fn_xfrc_to_link_wrench_  = reinterpret_cast<fn_contact_fext_t>(opt_sym("grid_rbd_xfrc_to_link_wrench"));  // world-wrench family
        fn_integrator_world_wrench_ = reinterpret_cast<fn_integrator_t>(opt_sym("grid_rbd_integrator_world_wrench"));
        fn_world_wrench_gradient_ = reinterpret_cast<fn_contact_fext_t>(opt_sym("grid_rbd_world_wrench_gradient"));
        fn_world_wrench_hessian_ = reinterpret_cast<fn_contact_fext_t>(opt_sym("grid_rbd_world_wrench_hessian"));
        fn_world_wrench_jacobian_ = reinterpret_cast<fn_contact_fext_t>(opt_sym("grid_rbd_world_wrench_jacobian"));
        fn_world_wrench_gradient_point_ = reinterpret_cast<fn_wrench_point_t>(opt_sym("grid_rbd_world_wrench_gradient_point"));
        fn_world_wrench_hessian_point_ = reinterpret_cast<fn_wrench_point_t>(opt_sym("grid_rbd_world_wrench_hessian_point"));
        if (fn_num_contact_frames_) num_contact_frames_ = fn_num_contact_frames_();

        // PS5 value ops.
        // coriolis_matrix / kinetic_energy_regressor / potential_energy_regressor
        // are always emitted with the "all" profile (mimic-safe). dccrba /
        // cmm_time_variation are skipped for mimic robots (the per-body Jacobian
        // fold isn't mimic-reduced), so their C-ABI symbol returns rc=3 there.
        fn_coriolis_matrix_    = reinterpret_cast<fn_q_qd_out_t>(require_sym("grid_rbd_coriolis_matrix"));
        fn_kinetic_energy_regressor_   = reinterpret_cast<fn_q_qd_out_t>(require_sym("grid_rbd_kinetic_energy_regressor"));
        fn_potential_energy_regressor_ = reinterpret_cast<fn_q_out_grav_t>(require_sym("grid_rbd_potential_energy_regressor"));
        fn_dccrba_             = reinterpret_cast<fn_q_out_t>(require_sym("grid_rbd_dccrba"));
        fn_dccrba_mujoco_      = reinterpret_cast<fn_q_out_t>(opt_sym("grid_rbd_dccrba_mujoco"));  // floating only
        fn_cmm_time_variation_ = reinterpret_cast<fn_q_qd_out_t>(require_sym("grid_rbd_cmm_time_variation"));
        // floating-base mjx variant (optional; present only on a floating .so)
        fn_cmm_time_variation_mujoco_ = reinterpret_cast<fn_q_qd_out_t>(opt_sym("grid_rbd_cmm_time_variation_mujoco"));

        // D.4 / Phase 5 runtime-mutable inertia — OPTIONAL: present only in a .so
        // built with runtime_inertia=True (compiled with -DGRID_RBD_RUNTIME_INERTIA).
        // set_inertia_params() raises a clear error if this symbol is null.
        fn_set_inertia_params_ = reinterpret_cast<fn_set_params_t>(opt_sym("grid_rbd_set_inertia_params"));

        // runtime_transform — OPTIONAL: present only in a .so built with
        // runtime_transform=True (-DGRID_RBD_RUNTIME_TRANSFORM). set_transform_params()
        // raises a clear error if this symbol is null.
        fn_set_transform_params_ = reinterpret_cast<fn_set_params_t>(opt_sym("grid_rbd_set_transform_params"));

        // runtime_joint_dynamics — OPTIONAL: present only in a .so built with
        // runtime_joint_dynamics=True (-DGRID_RBD_RUNTIME_JOINT_DYNAMICS).
        // set_joint_dynamics_params() raises a clear error if this symbol is null.
        fn_set_jd_params_ = reinterpret_cast<fn_set_params_t>(opt_sym("grid_rbd_set_joint_dynamics_params"));
        // The table length (2*nv, or 3*nv under the tanh friction model) is exported
        // next to the setter; it sizes the params check below.
        fn_jd_params_size_ = reinterpret_cast<fn_int_v_t>(opt_sym("grid_rbd_joint_dynamics_params_size"));

        // runtime_armature — OPTIONAL: present only in a .so built with
        // runtime_armature=True (-DGRID_RBD_RUNTIME_ARMATURE). set_armature_params()
        // raises a clear error if this symbol is null.
        fn_set_armature_params_ = reinterpret_cast<fn_set_params_t>(opt_sym("grid_rbd_set_armature_params"));
        fn_get_armature_params_ = reinterpret_cast<fn_get_params_t>(opt_sym("grid_rbd_get_armature_params"));
        fn_validate_armature_params_ = reinterpret_cast<fn_validate_params_t>(opt_sym("grid_rbd_validate_armature_params"));

        // Cache constants (avoid the indirect-function-call cost on every read).
        num_joints_ = fn_num_joints_();
        num_vel_    = fn_num_vel_();
        num_ees_    = fn_num_ees_();
        max_batch_  = fn_max_batch_();
        num_bodies_ = fn_num_bodies_();

        // Runtime allocation is lazy: framework views must be able to install
        // their slab BEFORE init, without closing/resetting a live shared model.
        // Algorithm calls and parameter setters initialize through the C ABI.
        bool closing, retained;
        {
            GridNoGil nogil;
            std::lock_guard<std::mutex> lk(owners_mutex());
            auto &owner = owners()[handle_];
            closing = owner.closing;
            // A refused uninstall kept one dlopen reference until this reopen.
            retained = !closing && owner.count == 0 && owner.pool;
            if (!closing) ++owner.count;
        }
        if (retained) dlclose(handle_);  // this Runner owns its own reference
        // Never wait for a drain here. The thread opening the image may be
        // needed to complete work that the old owner is waiting for.
        if (closing) {
            dlclose(handle_);
            throw std::runtime_error("robot runtime is closing; retry after close completes");
        }
    }

    // ── shared-runtime ownership (audit W04 increment A, 2026-09-19) ──────
    // The .so owns ONE runtime (g_data / g_robot / streams / runtime parameter
    // tables) and dlopen() of the same image shares its runtime.
    // Each destructor used to call grid_rbd_close() unconditionally, so closing
    // handle B freed the runtime handle A was still using (A's next call
    // re-initialized with baked defaults — live inertia updates lost). The
    // runtime now closes only when the LAST Runner on that path releases it;
    // release() is idempotent (close() then the destructor is fine).
    static std::mutex& owners_mutex() { static std::mutex m; return m; }
    struct RuntimeOwner {
        int count = 0;
        bool closing = false;
        // Own one Python reference until the last Runner closes. A framework can
        // retain a Runner through interpreter shutdown. In that case the static
        // map must not decref its pool after CPython has finalized.
        PyObject *pool = nullptr;
    };
    static std::unordered_map<void*, RuntimeOwner>& owners() {
        static std::unordered_map<void*, RuntimeOwner> m; return m;
    }
    void release() {
        if (!handle_) return;
        // Decide under the owners mutex, DRAIN outside it and without the GIL: the
        // last-owner close waits for admitted work (incl. replay tokens held by other
        // Python threads), so neither the GIL nor the owners mutex may be held meanwhile.
        PyObject *pool_raw = nullptr;
        bool last = false;
        {
            GridNoGil nogil;
            std::lock_guard<std::mutex> lk(owners_mutex());
            auto it = owners().find(handle_);
            if (it != owners().end() && --(it->second.count) <= 0) {
                last = true;
                pool_raw = it->second.pool;
                // Keep the image reserved until both close and pool removal
                // finish. A new default context could otherwise reuse the slab.
                it->second.closing = true;
            }
        }
        if (last) {
            GridNoGil nogil;
            if (fn_close_) fn_close_();      // last owner: free the runtime
            // The library may stay loaded through Torch/JAX registrations.
            // Never leave its pool pointing at a released framework tensor.
            const bool removed = !fn_set_device_pool_ || fn_set_device_pool_(nullptr, 0, 0) == 0;
            std::lock_guard<std::mutex> lk(owners_mutex());
            if (!removed && pool_raw) {
                // A live context still uses the slab. Retain both its Python
                // owner and the image until the next last close can retry.
                owners().at(handle_).closing = false;
                handle_ = nullptr;
                return;
            }
            owners().erase(handle_);
        }
        py::object pool = py::reinterpret_steal<py::object>(pool_raw);   // dropped under the GIL
        dlclose(handle_);
        handle_ = nullptr;
    }
    ~RunnerT() { release(); }

    int num_joints() const { return num_joints_; }
    int num_vel()    const { return num_vel_; }
    int num_ees()    const { return num_ees_; }
    int num_bodies() const { return num_bodies_; }
    int max_batch()  const { return max_batch_; }
    int max_perf_level_threads() const { return fn_max_perf_level_threads_(); }
    // E1: real compiled __launch_bounds__ ceiling of the baked kernel for `algo`
    // (cudaFuncGetAttributes maxThreadsPerBlock). -1 if the key is
    // unknown/not-built; the FFI autotune treats -1 as "infer".
    int kernel_max_threads(const std::string& algo) const {
        GridNoGil nogil; return fn_kernel_max_threads_(algo.c_str());
    }
    // E6 per-algo threads overlay: force `n` threads for the GridAlgo at index `algo`
    // (n==0 clears it back to the baked launch_cfg<ALGO>::THREADS). The global
    // set_threads_per_block override still wins when set.
    void set_threads_for(int algo, int n) {
        if (n < 0) throw std::invalid_argument("set_threads_for: n must be >= 0");
        int rc; { GridNoGil nogil; rc = fn_set_threads_for_(ctx_id_, algo, n); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "set_threads_for", nullptr));
    }
    int algo_count() const { return fn_algo_count_(); }
    // E6 batch-switch: when a call's batch <= threshold, launch `algo` with
    // n_small threads (threshold==0 clears the switch for that algo).
    void set_threads_for_n(int algo, int threshold, int n_small) {
        int rc; { GridNoGil nogil; rc = fn_set_threads_for_n_(ctx_id_, algo, threshold, n_small); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "set_threads_for_n", nullptr));
    }
    py::tuple get_batch_switch(int algo) const {
        int threshold = 0, n_small = -1;
        int rc; { GridNoGil nogil; rc = fn_get_batch_switch_(ctx_id_, algo, &threshold, &n_small); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "get_batch_switch", nullptr));
        return py::make_tuple(threshold, n_small);
    }
    // Device-pool (slab) mode: carve GRiD's gridData VRAM from a caller-owned
    // framework-allocator buffer instead of cudaMalloc (see wrapper docs).
    long long device_pool_bytes(int ws_slots) const { return fn_device_pool_bytes_(ws_slots); }
    void set_device_pool(unsigned long long base_ptr, unsigned long long bytes, int ws_slots) {
        int rc; {
            GridNoGil nogil;
            rc = fn_set_device_pool_(reinterpret_cast<void *>(static_cast<uintptr_t>(base_ptr)), bytes, ws_slots);
        }
        if (rc != 0) throw std::runtime_error(
            "set_device_pool: arena already initialized — install the device pool "
            "before the first kernel call (or close() first; the slab must outlive the arena)");
    }
    long long device_pool_used() const { GridNoGil nogil; return fn_device_pool_used_(); }
    // ── W04-B B1 runtime contexts ────────────────────────────────────────
    long long ctx_id() const { return ctx_id_; }
    void bind_context(long long id) { ctx_id_ = id; }
    long long ctx_create(unsigned long long base_ptr, unsigned long long bytes, int ws_slots) {
        long long id = 0;
        int rc; { GridNoGil nogil; rc = fn_ctx_create_(reinterpret_cast<void *>(static_cast<uintptr_t>(base_ptr)), bytes, ws_slots, &id); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "ctx_create", nullptr));
        return id;
    }
    void ctx_close(long long id) {
        int rc; { GridNoGil nogil; rc = fn_ctx_close_(id); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "ctx_close", nullptr));
    }
    long long ctx_default_id() {
        long long id = 0;
        int rc; { GridNoGil nogil; rc = fn_ctx_default_id_(&id); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "ctx_default_id", nullptr));
        return id;
    }
    unsigned long long ctx_version(long long id) {
        unsigned long long v = 0;
        int rc; { GridNoGil nogil; rc = fn_ctx_version_(id, &v); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "ctx_version", nullptr));
        return v;
    }
    // codex R5: replay admission bracket (see grid_rbd_graph_begin in the wrapper).
    long long graph_begin(long long id, unsigned long long version) {
        long long tok = 0;
        int rc; { GridNoGil nogil; rc = fn_graph_begin_(id, version, &tok); }
        if (rc == 15) throw std::runtime_error(
            "graph replay refused: the model was mutated since this graph was captured (recapture it)");
        if (rc != 0) throw std::runtime_error(rc_message(rc, "graph_begin", nullptr));
        return tok;
    }
    void graph_end(long long token) {
        int rc; { GridNoGil nogil; rc = fn_graph_end_(token); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "graph_end", nullptr));
    }
    int ctx_count() const { GridNoGil nogil; return fn_ctx_count_(); }
    py::dict ctx_profile(long long id) {
        struct P { int device_cc, artifact_cc; long long total_bytes, free_bytes, arena_bytes; int workspace_slots, max_batch; long long smem_optin_bytes; int slab_installed; } prof{};
        int rc; { GridNoGil nogil; rc = fn_ctx_profile_(id, &prof); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "ctx_profile", nullptr));
        py::dict d;
        d["device_cc"] = prof.device_cc; d["artifact_cc"] = prof.artifact_cc; d["total_bytes"] = prof.total_bytes;
        d["free_bytes_at_init"] = prof.free_bytes; d["arena_bytes"] = prof.arena_bytes; d["workspace_slots"] = prof.workspace_slots;
        d["max_batch"] = prof.max_batch; d["smem_optin_bytes"] = prof.smem_optin_bytes; d["slab_installed"] = bool(prof.slab_installed);
        return d;
    }
    bool has_owned_device_pool() const {
        GridNoGil nogil;
        std::lock_guard<std::mutex> lk(owners_mutex());
        const auto it = owners().find(handle_);
        return it != owners().end() && static_cast<bool>(it->second.pool);
    }
    bool install_owned_device_pool(unsigned long long ptr, unsigned long long bytes,
                                   int slots, py::object pool) {
        if (pool.is_none() || ptr == 0 || bytes == 0)
            throw std::invalid_argument("device pool requires a nonempty buffer and owner");
        // Keep the pool alive while waiting. Drop it under the GIL on
        // failure, after releasing the ownership lock.
        PyObject *raw = pool.ptr();
        {
            GridNoGil nogil;
            std::lock_guard<std::mutex> lk(owners_mutex());
            auto &owner = owners().at(handle_);
            if (owner.pool) return false;
            if (fn_set_device_pool_(reinterpret_cast<void *>(static_cast<uintptr_t>(ptr)), bytes, slots))
                return false;  // cannot migrate a live arena
            owner.pool = raw;
        }
        pool.release();
        return true;
    }
    void close_arena() {
        // grid_rbd_close: free the device/host arena (attached tools + runtime
        // parameter tables reset with it); the next call re-inits lazily.
        // Explicit resets retain any owned slab, but cannot reset a sibling's state.
        {
            GridNoGil nogil;
            std::lock_guard<std::mutex> lk(owners_mutex());
            if (owners().at(handle_).count > 1)
                throw std::runtime_error("cannot reset an arena shared by multiple handles");
        }
        GridNoGil nogil;   // the drain waits for admitted work, incl. replay tokens
        if (fn_close_) fn_close_();
    }
    int threads_per_block() const { GridNoGil nogil; return fn_threads_per_block_(ctx_id_); }
    void set_threads_per_block(int n) {
        // Override the per-block thread count for all subsequent kernel
        // launches. Default is the per-algo autotuned launch_cfg<ALGO>::THREADS;
        // n==0 resets to that autotuned default, n>=1 forces one count for all
        // algos. The codegen no longer pins launch_bounds (cuBLASDx removed in
        // v2.0), so any n that fits per-block (≤1024 on current GPUs) is valid.
        if (n < 0) {
            throw std::invalid_argument(
                "set_threads_per_block: n must be >= 0 (0 resets to autotuned default), got " + std::to_string(n));
        }
        int rc; { GridNoGil nogil; rc = fn_set_threads_per_block_(ctx_id_, n); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "set_threads_per_block", nullptr));
    }












































    // ── allocate-once host round trip (2026-10-01) ──────────────────────────
    // pinned_empty(shape) -> page-locked numpy array (owned by the array; freed
    // through the .so's cudaFreeHost when it is collected; the array keeps this
    // Runner — and so the dlopened .so — alive). Pass it as `out=` to the
    // py_out_param methods so the host wrapper's D2H lands in it at the PCIe rate.
    py::array_t<CT> pinned_empty(std::vector<ssize_t> shape) {
        if (!fn_pinned_alloc_ || !fn_pinned_free_)
            throw std::runtime_error("pinned_empty: this robot .so predates the pinned-host exports; "
                                     "re-register with force_rebuild=True");
        size_t n = 1;
        for (auto s : shape) {
            if (s < 0) throw std::invalid_argument("pinned_empty: negative dimension");
            n *= (size_t)s;
        }
        void* p;
        { GridNoGil nogil; p = fn_pinned_alloc_(n * sizeof(CT) + (n == 0 ? 1 : 0)); }
        if (!p) throw std::runtime_error("pinned_empty: cudaMallocHost failed (page-locked pool exhausted?) — "
                                         "use numpy.empty for this buffer");
        struct Block { void* p; fn_pinned_free_t free; py::object keepalive; };
        auto* blk = new Block{p, fn_pinned_free_, py::cast(this)};
        py::capsule owner(blk, [](void* raw) {
            auto* b = static_cast<Block*>(raw);
            { GridNoGil nogil; b->free(b->p); }
            delete b;  // drops the Runner reference last
        });
        return py::array_t<CT>(shape, static_cast<CT*>(p), owner);
    }
    bool is_pinned(py::array arr) const {
        if (!fn_is_pinned_ || arr.size() == 0) return false;
        const auto* data = arr.data();
        GridNoGil nogil;
        return fn_is_pinned_(data) == 1;
    }

    // ── BEGIN GENERATED PYBIND METHOD BODIES (grid_codegen/core_body_gen.py — do not hand-edit) ──
    // Regenerate: .venv/bin/python -m grid_codegen.core_body_gen
    // Table: grid_codegen/abi_specs.py (ABI_SPECS: inputs/py_out_dims/
    // py_rc3_msg/py_twin_guard); drift-gated by test/test_core_generated_block.py.
    //
    // Shared input contract: q is (batch, NUM_JOINTS) and qd/qdd/u are
    // (batch, NUM_VEL), C-contiguous in the .so dtype. Value vector outputs
    // (c, qdd) are NUM_VEL wide; matrix/Jacobian outputs are tangent-space
    // (nv-sized). The NUM_JOINTS-pitched padding is internal to the .so.

    // crba(q) -> (batch, num_vel_, num_vel_)
    py::array_t<CT> crba(arr_t q)
    {
        int batch = check_q(q, "crba");
        py::array_t<CT> out({batch, num_vel_, num_vel_});
        int rc = grid_staged_call(fn_crba_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "crba",
            "crba not built into this robot .so — add 'crba' to algorithm_list "
            "in register_robot() and rebuild"));
        return out;
    }

    bool has_crba_mujoco() const { return fn_crba_mujoco_ != nullptr; }
    // crba_mujoco(q) -> (batch, num_vel_, num_vel_)
    py::array_t<CT> crba_mujoco(arr_t q)
    {
        if (!fn_crba_mujoco_) throw std::runtime_error(
            "crba_mujoco unavailable: this .so has no mjx CRBA kernel (only "
            "floating-base robots export grid_rbd_crba_mujoco)");
        int batch = check_q(q, "crba_mujoco");
        py::array_t<CT> out({batch, num_vel_, num_vel_});
        int rc = grid_staged_call(fn_crba_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "crba_mujoco",
            nullptr));
        return out;
    }

    // inverse_dynamics(q, qd, qdd_opt, gravity, f_ext_opt) -> (batch, num_vel_)
    py::array_t<CT> inverse_dynamics(arr_t q, arr_t qd, py::object qdd_opt, CT gravity, py::object f_ext_opt)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        const CT* qdd_ptr = nullptr;
        if (!qdd_opt.is_none()) {
            auto qdd = qdd_opt.cast<arr_t>();
            check_array_2d(qdd, batch, num_vel_, "qdd");
            qdd_ptr = qdd.data();
        }
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, num_vel_});
        int rc = grid_staged_call(fn_inverse_dynamics_, ctx_id_, q.data(), qd.data(), qdd_ptr, out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "inverse_dynamics",
            "inverse_dynamics not built into this robot .so — add "
            "'inverse_dynamics' to algorithm_list in register_robot() and "
            "rebuild"));
        return out;
    }

    bool has_inverse_dynamics_mujoco() const { return fn_inverse_dynamics_mujoco_ != nullptr; }
    // inverse_dynamics_mujoco(q, qd, qdd, gravity, f_ext_opt) -> (batch, num_vel_)
    py::array_t<CT> inverse_dynamics_mujoco(arr_t q, arr_t qd, arr_t qdd, CT gravity, py::object f_ext_opt)
    {
        if (!fn_inverse_dynamics_mujoco_) throw std::runtime_error(
            "inverse_dynamics_mujoco unavailable: this .so has no mjx ID kernel "
            "(only floating-base robots export "
            "grid_rbd_inverse_dynamics_mujoco)");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(qdd, batch, num_vel_, "qdd");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, num_vel_});
        int rc = grid_staged_call(fn_inverse_dynamics_mujoco_, ctx_id_, q.data(), qd.data(), qdd.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "inverse_dynamics_mujoco",
            nullptr));
        return out;
    }

    // integrator(q, qd, u, it, gravity, f_ext_opt) -> (batch, num_joints_ + num_vel_)
    py::array_t<CT> integrator(arr_t q, arr_t qd, arr_t u, CT dt, int it, CT gravity, py::object f_ext_opt)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, num_joints_ + num_vel_});
        int rc = grid_staged_call(fn_integrator_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, fe_ptr, gravity, dt, it);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "integrator",
            "integrator not built into this robot .so — add 'integrator' to "
            "algorithm_list in register_robot() and rebuild"));
        return out;
    }

    bool has_integrator_mujoco() const { return fn_integrator_mujoco_ != nullptr; }
    // integrator_mujoco(q, qd, u, it, gravity, f_ext_opt) -> (batch, num_joints_ + num_vel_)
    py::array_t<CT> integrator_mujoco(arr_t q, arr_t qd, arr_t u, CT dt, int it, CT gravity, py::object f_ext_opt)
    {
        if (!fn_integrator_mujoco_) throw std::runtime_error(
            "integrator_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, num_joints_ + num_vel_});
        int rc = grid_staged_call(fn_integrator_mujoco_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, fe_ptr, gravity, dt, it);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "integrator_mujoco",
            "integrator_mujoco: unsupported integrator_type for this build"));
        return out;
    }

    // minv(q) -> (batch, num_vel_, num_vel_)
    py::array_t<CT> minv(arr_t q)
    {
        int batch = check_q(q, "minv");
        py::array_t<CT> out({batch, num_vel_, num_vel_});
        int rc = grid_staged_call(fn_minv_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "minv",
            "minv not built into this robot .so — add 'minv' to algorithm_list "
            "in register_robot() and rebuild"));
        return out;
    }

    bool has_minv_mujoco() const { return fn_minv_mujoco_ != nullptr; }
    // minv_mujoco(q) -> (batch, num_vel_, num_vel_)
    py::array_t<CT> minv_mujoco(arr_t q)
    {
        if (!fn_minv_mujoco_) throw std::runtime_error(
            "minv_mujoco unavailable: this .so has no mjx Minv kernel (only "
            "floating-base robots export grid_rbd_minv_mujoco)");
        int batch = check_q(q, "minv_mujoco");
        py::array_t<CT> out({batch, num_vel_, num_vel_});
        int rc = grid_staged_call(fn_minv_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "minv_mujoco",
            nullptr));
        return out;
    }

    // forward_dynamics(q, qd, u, gravity, f_ext_opt) -> (batch, num_vel_)
    py::array_t<CT> forward_dynamics(arr_t q, arr_t qd, arr_t u, CT gravity, py::object f_ext_opt)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, num_vel_});
        int rc = grid_staged_call(fn_fd_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "forward_dynamics",
            "forward_dynamics not built into this robot .so — add "
            "'forward_dynamics' to algorithm_list in register_robot() and "
            "rebuild"));
        return out;
    }

    bool has_forward_dynamics_mujoco() const { return fn_fd_mujoco_ != nullptr; }
    // forward_dynamics_mujoco(q, qd, u, gravity, f_ext_opt) -> (batch, num_vel_)
    py::array_t<CT> forward_dynamics_mujoco(arr_t q, arr_t qd, arr_t u, CT gravity, py::object f_ext_opt)
    {
        if (!fn_fd_mujoco_) throw std::runtime_error(
            "forward_dynamics_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, num_vel_});
        int rc = grid_staged_call(fn_fd_mujoco_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "forward_dynamics_mujoco",
            nullptr));
        return out;
    }

    // forward_dynamics_armature_gradient(q, qd, u, gravity, f_ext_opt) -> (batch, num_vel_, num_armature_params_)
    py::array_t<CT> forward_dynamics_armature_gradient(arr_t q, arr_t qd, arr_t u, CT gravity, py::object f_ext_opt)
    {
        if (!fn_fd_armature_) throw std::runtime_error(
            "armature sensitivity unavailable in this artifact; rebuild with "
            "its algorithm_list entry");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, num_vel_, num_armature_params_});
        int rc = grid_staged_call(fn_fd_armature_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "forward_dynamics_armature_gradient",
            "forward_dynamics_armature_gradient requires its algorithm_list entry"));
        return out;
    }

    // aba(q, qd, u, gravity, f_ext_opt) -> (batch, num_vel_)
    py::array_t<CT> aba(arr_t q, arr_t qd, arr_t u, CT gravity, py::object f_ext_opt)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, num_vel_});
        int rc = grid_staged_call(fn_aba_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "aba",
            "aba not built into this robot .so — add 'aba' to algorithm_list in "
            "register_robot() and rebuild"));
        return out;
    }

    bool has_aba_mujoco() const { return fn_aba_mujoco_ != nullptr; }
    // aba_mujoco(q, qd, u, gravity, f_ext_opt) -> (batch, num_vel_)
    py::array_t<CT> aba_mujoco(arr_t q, arr_t qd, arr_t u, CT gravity, py::object f_ext_opt)
    {
        if (!fn_aba_mujoco_) throw std::runtime_error(
            "aba_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, num_vel_});
        int rc = grid_staged_call(fn_aba_mujoco_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "aba_mujoco",
            nullptr));
        return out;
    }

    // inverse_dynamics_gradient(q, qd, qdd_opt, gravity, f_ext_opt, out_opt) -> (batch, num_vel_, 2 * num_vel_)
    py::array_t<CT> inverse_dynamics_gradient(arr_t q, arr_t qd, py::object qdd_opt, CT gravity, py::object f_ext_opt, py::object out_opt)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        const CT* qdd_ptr = nullptr;
        if (!qdd_opt.is_none()) {
            auto qdd = qdd_opt.cast<arr_t>();
            check_array_2d(qdd, batch, num_vel_, "qdd");
            qdd_ptr = qdd.data();
        }
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out = grid_py_out<CT>(out_opt, batch, num_vel_, 2 * num_vel_, "inverse_dynamics_gradient");
        int rc = grid_staged_call(fn_inverse_dynamics_gradient_, ctx_id_, q.data(), qd.data(), qdd_ptr, out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "inverse_dynamics_gradient",
            "inverse_dynamics_gradient not built into this robot .so — add "
            "'inverse_dynamics_gradient' to algorithm_list in register_robot() "
            "and rebuild"));
        return out;
    }

    bool has_inverse_dynamics_gradient_mujoco() const { return fn_inverse_dynamics_gradient_mujoco_ != nullptr; }
    // inverse_dynamics_gradient_mujoco(q, qd, qdd, gravity, f_ext_opt, out_opt) -> (batch, num_vel_, 2 * num_vel_)
    py::array_t<CT> inverse_dynamics_gradient_mujoco(arr_t q, arr_t qd, arr_t qdd, CT gravity, py::object f_ext_opt, py::object out_opt)
    {
        if (!fn_inverse_dynamics_gradient_mujoco_) throw std::runtime_error(
            "inverse_dynamics_gradient_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(qdd, batch, num_vel_, "qdd");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out = grid_py_out<CT>(out_opt, batch, num_vel_, 2 * num_vel_, "inverse_dynamics_gradient_mujoco");
        int rc = grid_staged_call(fn_inverse_dynamics_gradient_mujoco_, ctx_id_, q.data(), qd.data(), qdd.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "inverse_dynamics_gradient_mujoco",
            nullptr));
        return out;
    }

    // forward_dynamics_gradient(q, qd, u, gravity, f_ext_opt, out_opt) -> (batch, num_vel_, 2 * num_vel_)
    py::array_t<CT> forward_dynamics_gradient(arr_t q, arr_t qd, arr_t u, CT gravity, py::object f_ext_opt, py::object out_opt)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out = grid_py_out<CT>(out_opt, batch, num_vel_, 2 * num_vel_, "forward_dynamics_gradient");
        int rc = grid_staged_call(fn_fd_grad_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "forward_dynamics_gradient",
            "forward_dynamics_gradient not built into this robot .so — add "
            "'forward_dynamics_gradient' to algorithm_list in register_robot() "
            "and rebuild"));
        return out;
    }

    bool has_forward_dynamics_gradient_mujoco() const { return fn_fd_grad_mujoco_ != nullptr; }
    // forward_dynamics_gradient_mujoco(q, qd, u, gravity, f_ext_opt, out_opt) -> (batch, num_vel_, 2 * num_vel_)
    py::array_t<CT> forward_dynamics_gradient_mujoco(arr_t q, arr_t qd, arr_t u, CT gravity, py::object f_ext_opt, py::object out_opt)
    {
        if (!fn_fd_grad_mujoco_) throw std::runtime_error(
            "forward_dynamics_gradient_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out = grid_py_out<CT>(out_opt, batch, num_vel_, 2 * num_vel_, "forward_dynamics_gradient_mujoco");
        int rc = grid_staged_call(fn_fd_grad_mujoco_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "forward_dynamics_gradient_mujoco",
            nullptr));
        return out;
    }

    // idsva_so(q, qd, qdd_opt, second_order_tensor_size, gravity, f_ext_opt, out_opt) -> (batch, second_order_tensor_size)
    py::array_t<CT> idsva_so(arr_t q, arr_t qd, py::object qdd_opt, int second_order_tensor_size, CT gravity, py::object f_ext_opt, py::object out_opt)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        const CT* qdd_ptr = nullptr;
        if (!qdd_opt.is_none()) {
            auto qdd = qdd_opt.cast<arr_t>();
            check_array_2d(qdd, batch, num_vel_, "qdd");
            qdd_ptr = qdd.data();
        }
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out = grid_py_out<CT>(out_opt, batch, second_order_tensor_size, "idsva_so");
        int rc = grid_staged_call(fn_idsva_so_, ctx_id_, q.data(), qd.data(), qdd_ptr, out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "idsva_so",
            "idsva_so not built into this robot .so — add 'idsva_so_body_frame' "
            "to algorithm_list in register_robot() and rebuild"));
        return out;
    }

    bool has_idsva_so_mujoco() const { return fn_idsva_so_mujoco_ != nullptr; }
    // idsva_so_mujoco(q, qd, qdd_opt, second_order_tensor_size, gravity, f_ext_opt, out_opt) -> (batch, second_order_tensor_size)
    py::array_t<CT> idsva_so_mujoco(arr_t q, arr_t qd, py::object qdd_opt, int second_order_tensor_size, CT gravity, py::object f_ext_opt, py::object out_opt)
    {
        if (!fn_idsva_so_mujoco_) throw std::runtime_error(
            "idsva_so_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        const CT* qdd_ptr = nullptr;
        if (!qdd_opt.is_none()) {
            auto qdd = qdd_opt.cast<arr_t>();
            check_array_2d(qdd, batch, num_vel_, "qdd");
            qdd_ptr = qdd.data();
        }
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out = grid_py_out<CT>(out_opt, batch, second_order_tensor_size, "idsva_so_mujoco");
        int rc = grid_staged_call(fn_idsva_so_mujoco_, ctx_id_, q.data(), qd.data(), qdd_ptr, out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "idsva_so_mujoco",
            nullptr));
        return out;
    }

    // fdsva_so(q, qd, u, second_order_tensor_size, gravity, f_ext_opt, out_opt) -> (batch, second_order_tensor_size)
    py::array_t<CT> fdsva_so(arr_t q, arr_t qd, arr_t u, int second_order_tensor_size, CT gravity, py::object f_ext_opt, py::object out_opt)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out = grid_py_out<CT>(out_opt, batch, second_order_tensor_size, "fdsva_so");
        int rc = grid_staged_call(fn_fdsva_so_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "fdsva_so",
            "fdsva_so not built into this robot .so — add 'fdsva_so' to "
            "algorithm_list in register_robot() and rebuild"));
        return out;
    }

    bool has_fdsva_so_mujoco() const { return fn_fdsva_so_mujoco_ != nullptr; }
    // fdsva_so_mujoco(q, qd, u, second_order_tensor_size, gravity, f_ext_opt, out_opt) -> (batch, second_order_tensor_size)
    py::array_t<CT> fdsva_so_mujoco(arr_t q, arr_t qd, arr_t u, int second_order_tensor_size, CT gravity, py::object f_ext_opt, py::object out_opt)
    {
        if (!fn_fdsva_so_mujoco_) throw std::runtime_error(
            "fdsva_so_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out = grid_py_out<CT>(out_opt, batch, second_order_tensor_size, "fdsva_so_mujoco");
        int rc = grid_staged_call(fn_fdsva_so_mujoco_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "fdsva_so_mujoco",
            nullptr));
        return out;
    }

    // inverse_dynamics_regressor(q, qd, qdd_opt, gravity) -> (batch, num_vel_ * 10 * num_bodies_)
    py::array_t<CT> inverse_dynamics_regressor(arr_t q, arr_t qd, py::object qdd_opt, CT gravity)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        const CT* qdd_ptr = nullptr;
        if (!qdd_opt.is_none()) {
            auto qdd = qdd_opt.cast<arr_t>();
            check_array_2d(qdd, batch, num_vel_, "qdd");
            qdd_ptr = qdd.data();
        }
        py::array_t<CT> out({batch, num_vel_ * 10 * num_bodies_});
        int rc = grid_staged_call(fn_id_regressor_, ctx_id_, q.data(), qd.data(), qdd_ptr, out.mutable_data(), batch, gravity);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "inverse_dynamics_regressor",
            "inverse_dynamics_regressor not built into this robot .so — add "
            "'inverse_dynamics_regressor' to algorithm_list in register_robot() "
            "and rebuild"));
        return out;
    }

    bool has_inverse_dynamics_regressor_mujoco() const { return fn_id_regressor_mujoco_ != nullptr; }
    // inverse_dynamics_regressor_mujoco(q, qd, qdd_opt, gravity) -> (batch, num_vel_ * 10 * num_bodies_)
    py::array_t<CT> inverse_dynamics_regressor_mujoco(arr_t q, arr_t qd, py::object qdd_opt, CT gravity)
    {
        if (!fn_id_regressor_mujoco_) throw std::runtime_error(
            "inverse_dynamics_regressor_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        const CT* qdd_ptr = nullptr;
        if (!qdd_opt.is_none()) {
            auto qdd = qdd_opt.cast<arr_t>();
            check_array_2d(qdd, batch, num_vel_, "qdd");
            qdd_ptr = qdd.data();
        }
        py::array_t<CT> out({batch, num_vel_ * 10 * num_bodies_});
        int rc = grid_staged_call(fn_id_regressor_mujoco_, ctx_id_, q.data(), qd.data(), qdd_ptr, out.mutable_data(), batch, gravity);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "inverse_dynamics_regressor_mujoco",
            nullptr));
        return out;
    }

    // integrator_gradient(q, qd, u, it, gravity, f_ext_opt) -> (batch, 2 * num_vel_ * 3 * num_vel_)
    py::array_t<CT> integrator_gradient(arr_t q, arr_t qd, arr_t u, CT dt, int it, CT gravity, py::object f_ext_opt)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, 2 * num_vel_ * 3 * num_vel_});
        int rc = grid_staged_call(fn_integrator_grad_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, fe_ptr, gravity, dt, it);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "integrator_gradient",
            "integrator_gradient not built into this robot .so — add "
            "'integrator_gradient' to algorithm_list in register_robot() and "
            "rebuild"));
        return out;
    }

    bool has_integrator_gradient_mujoco() const { return fn_integrator_grad_mujoco_ != nullptr; }
    // integrator_gradient_mujoco(q, qd, u, it, gravity, f_ext_opt) -> (batch, 2 * num_vel_ * 3 * num_vel_)
    py::array_t<CT> integrator_gradient_mujoco(arr_t q, arr_t qd, arr_t u, CT dt, int it, CT gravity, py::object f_ext_opt)
    {
        if (!fn_integrator_grad_mujoco_) throw std::runtime_error(
            "integrator_gradient_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, 2 * num_vel_ * 3 * num_vel_});
        int rc = grid_staged_call(fn_integrator_grad_mujoco_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch, fe_ptr, gravity, dt, it);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "integrator_gradient_mujoco",
            "integrator_gradient_mujoco: only EULER/SI-EULER supported"));
        return out;
    }

    // kinetic_energy_regressor(q, qd) -> (batch, 10 * num_bodies_)
    py::array_t<CT> kinetic_energy_regressor(arr_t q, arr_t qd)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 10 * num_bodies_});
        int rc = grid_staged_call(fn_kinetic_energy_regressor_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "kinetic_energy_regressor",
            nullptr));
        return out;
    }

    bool has_kinetic_energy_regressor_mujoco() const { return fn_kinetic_energy_regressor_mujoco_ != nullptr; }
    // kinetic_energy_regressor_mujoco(q, qd) -> (batch, 10 * num_bodies_)
    py::array_t<CT> kinetic_energy_regressor_mujoco(arr_t q, arr_t qd)
    {
        if (!fn_kinetic_energy_regressor_mujoco_) throw std::runtime_error(
            "kinetic_energy_regressor_mujoco unavailable: floating-base .so "
            "only (re-register with force_rebuild=True)");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 10 * num_bodies_});
        int rc = grid_staged_call(fn_kinetic_energy_regressor_mujoco_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "kinetic_energy_regressor_mujoco",
            nullptr));
        return out;
    }

    // potential_energy_regressor(q, gravity) -> (batch, 10 * num_bodies_)
    py::array_t<CT> potential_energy_regressor(arr_t q, CT gravity)
    {
        int batch = check_q(q, "potential_energy_regressor");
        py::array_t<CT> out({batch, 10 * num_bodies_});
        int rc = grid_staged_call(fn_potential_energy_regressor_, ctx_id_, q.data(), out.mutable_data(), batch, gravity);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "potential_energy_regressor",
            nullptr));
        return out;
    }

    bool has_potential_energy_regressor_mujoco() const { return fn_potential_energy_regressor_mujoco_ != nullptr; }
    // potential_energy_regressor_mujoco(q, gravity) -> (batch, 10 * num_bodies_)
    py::array_t<CT> potential_energy_regressor_mujoco(arr_t q, CT gravity)
    {
        if (!fn_potential_energy_regressor_mujoco_) throw std::runtime_error(
            "potential_energy_regressor_mujoco unavailable: floating-base .so "
            "only (re-register with force_rebuild=True)");
        int batch = check_q(q, "potential_energy_regressor_mujoco");
        py::array_t<CT> out({batch, 10 * num_bodies_});
        int rc = grid_staged_call(fn_potential_energy_regressor_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch, gravity);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "potential_energy_regressor_mujoco",
            nullptr));
        return out;
    }

    // energy(q, qd, gravity) -> (batch, 3)
    py::array_t<CT> energy(arr_t q, arr_t qd, CT gravity)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 3});
        int rc = grid_staged_call(fn_energy_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch, gravity);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "energy",
            "energy not available for this robot: it is not generated for mimic "
            "robots (the per-body Jacobian fold is not yet mimic-reduced)"));
        return out;
    }

    bool has_energy_mujoco() const { return fn_energy_mujoco_ != nullptr; }
    // energy_mujoco(q, qd, gravity) -> (batch, 3)
    py::array_t<CT> energy_mujoco(arr_t q, arr_t qd, CT gravity)
    {
        if (!fn_energy_mujoco_) throw std::runtime_error(
            "energy_mujoco unavailable: floating-base .so with energy only "
            "(re-register with force_rebuild=True)");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 3});
        int rc = grid_staged_call(fn_energy_mujoco_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch, gravity);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "energy_mujoco",
            nullptr));
        return out;
    }

    // end_effector_pose(q) -> (batch, 6 * num_ees_)
    py::array_t<CT> end_effector_pose(arr_t q)
    {
        int batch = check_q(q, "end_effector_pose");
        py::array_t<CT> out({batch, 6 * num_ees_});
        int rc = grid_staged_call(fn_ee_pose_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "end_effector_pose",
            "end_effector_pose not built into this robot .so — add "
            "'end_effector_pose' to algorithm_list in register_robot() and "
            "rebuild"));
        return out;
    }

    bool has_end_effector_pose_mujoco() const { return fn_ee_pose_mujoco_ != nullptr; }
    // end_effector_pose_mujoco(q) -> (batch, 6 * num_ees_)
    py::array_t<CT> end_effector_pose_mujoco(arr_t q)
    {
        if (!fn_ee_pose_mujoco_) throw std::runtime_error(
            "end_effector_pose_mujoco unavailable: floating-base .so only");
        int batch = check_q(q, "end_effector_pose_mujoco");
        py::array_t<CT> out({batch, 6 * num_ees_});
        int rc = grid_staged_call(fn_ee_pose_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "end_effector_pose_mujoco",
            nullptr));
        return out;
    }

    // end_effector_pose_gradient(q) -> (batch, 6 * num_ees_, num_vel_)
    py::array_t<CT> end_effector_pose_gradient(arr_t q)
    {
        int batch = check_q(q, "end_effector_pose_gradient");
        py::array_t<CT> out({batch, 6 * num_ees_, num_vel_});
        int rc = grid_staged_call(fn_ee_pose_grad_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "end_effector_pose_gradient",
            "end_effector_pose_gradient not built into this robot .so — add "
            "'end_effector_pose_gradient' to algorithm_list in register_robot() "
            "and rebuild"));
        return out;
    }

    bool has_end_effector_pose_gradient_mujoco() const { return fn_ee_pose_grad_mujoco_ != nullptr; }
    // end_effector_pose_gradient_mujoco(q) -> (batch, 6 * num_ees_, num_vel_)
    py::array_t<CT> end_effector_pose_gradient_mujoco(arr_t q)
    {
        if (!fn_ee_pose_grad_mujoco_) throw std::runtime_error(
            "end_effector_pose_gradient_mujoco unavailable: floating-base .so only");
        int batch = check_q(q, "end_effector_pose_gradient_mujoco");
        py::array_t<CT> out({batch, 6 * num_ees_, num_vel_});
        int rc = grid_staged_call(fn_ee_pose_grad_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "end_effector_pose_gradient_mujoco",
            nullptr));
        return out;
    }

    // end_effector_pose_hessian(q) -> (batch, 6 * num_ees_, num_vel_, num_vel_)
    py::array_t<CT> end_effector_pose_hessian(arr_t q)
    {
        int batch = check_q(q, "end_effector_pose_hessian");
        py::array_t<CT> out({batch, 6 * num_ees_, num_vel_, num_vel_});
        int rc = grid_staged_call(fn_ee_pose_hessian_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "end_effector_pose_hessian",
            "end_effector_pose_hessian not built into this robot .so — add "
            "'end_effector_pose_hessian' to algorithm_list in register_robot() "
            "and rebuild"));
        return out;
    }

    bool has_end_effector_pose_hessian_mujoco() const { return fn_ee_pose_hessian_mujoco_ != nullptr; }
    // end_effector_pose_hessian_mujoco(q) -> (batch, 6 * num_ees_, num_vel_, num_vel_)
    py::array_t<CT> end_effector_pose_hessian_mujoco(arr_t q)
    {
        if (!fn_ee_pose_hessian_mujoco_) throw std::runtime_error(
            "end_effector_pose_hessian_mujoco unavailable: floating-base .so only");
        int batch = check_q(q, "end_effector_pose_hessian_mujoco");
        py::array_t<CT> out({batch, 6 * num_ees_, num_vel_, num_vel_});
        int rc = grid_staged_call(fn_ee_pose_hessian_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "end_effector_pose_hessian_mujoco",
            nullptr));
        return out;
    }

    // fk_batched(q, use_warp) -> (batch, 7)
    py::array_t<CT> fk_batched(arr_t q, bool use_warp)
    {
        int batch = check_q(q, "fk_batched");
        py::array_t<CT> out({batch, 7});
        int rc = grid_staged_call(fn_fk_batched_, ctx_id_, q.data(), out.mutable_data(), batch, use_warp ? 1 : 0);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "fk_batched",
            "fk_batched: not supported for this robot (floating-base / mimic)"));
        return out;
    }

    // frame_jacobian(q, target_jid, reference_frame) -> (batch, 6 * num_vel_)
    py::array_t<CT> frame_jacobian(arr_t q, int target_jid, int reference_frame)
    {
        int batch = check_q(q, "frame_jacobian");
        py::array_t<CT> out({batch, 6 * num_vel_});
        int rc = grid_staged_call(fn_frame_jacobian_, ctx_id_, q.data(), out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_jacobian",
            "frame_jacobian not built into this robot .so — add "
            "'frame_jacobian' to algorithm_list in register_robot() and rebuild"));
        return out;
    }

    bool has_frame_jacobian_mujoco() const { return fn_frame_jacobian_mujoco_ != nullptr; }
    // frame_jacobian_mujoco(q, target_jid, reference_frame) -> (batch, 6 * num_vel_)
    py::array_t<CT> frame_jacobian_mujoco(arr_t q, int target_jid, int reference_frame)
    {
        if (!fn_frame_jacobian_mujoco_) throw std::runtime_error(
            "frame_jacobian_mujoco unavailable: floating-base .so with "
            "frame_jacobian only");
        int batch = check_q(q, "frame_jacobian_mujoco");
        py::array_t<CT> out({batch, 6 * num_vel_});
        int rc = grid_staged_call(fn_frame_jacobian_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_jacobian_mujoco",
            nullptr));
        return out;
    }

    // frame_jacobian_dot(q, qd, target_jid, reference_frame) -> (batch, 6 * num_vel_)
    py::array_t<CT> frame_jacobian_dot(arr_t q, arr_t qd, int target_jid, int reference_frame)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 6 * num_vel_});
        int rc = grid_staged_call(fn_frame_jacobian_dot_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_jacobian_dot",
            "frame_jacobian_dot not built into this robot .so — add "
            "'frame_jacobian_dot' to algorithm_list in register_robot() and "
            "rebuild"));
        return out;
    }

    bool has_frame_jacobian_dot_mujoco() const { return fn_frame_jacobian_dot_mujoco_ != nullptr; }
    // frame_jacobian_dot_mujoco(q, qd, target_jid, reference_frame) -> (batch, 6 * num_vel_)
    py::array_t<CT> frame_jacobian_dot_mujoco(arr_t q, arr_t qd, int target_jid, int reference_frame)
    {
        if (!fn_frame_jacobian_dot_mujoco_) throw std::runtime_error(
            "frame_jacobian_dot_mujoco unavailable: floating-base .so with "
            "frame_jacobian only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 6 * num_vel_});
        int rc = grid_staged_call(fn_frame_jacobian_dot_mujoco_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_jacobian_dot_mujoco",
            nullptr));
        return out;
    }

    // osc_inertia(q) -> (batch, 36)
    py::array_t<CT> osc_inertia(arr_t q)
    {
        int batch = check_q(q, "osc_inertia");
        py::array_t<CT> out({batch, 36});
        int rc = grid_staged_call(fn_osc_inertia_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "osc_inertia",
            "osc_inertia not built into this robot .so — add 'osc_inertia' to "
            "algorithm_list in register_robot() and rebuild"));
        return out;
    }

    bool has_osc_inertia_mujoco() const { return fn_osc_inertia_mujoco_ != nullptr; }
    // osc_inertia_mujoco(q) -> (batch, 36)
    py::array_t<CT> osc_inertia_mujoco(arr_t q)
    {
        if (!fn_osc_inertia_mujoco_) throw std::runtime_error(
            "osc_inertia_mujoco unavailable: floating-base .so with "
            "frame_jacobian only");
        int batch = check_q(q, "osc_inertia_mujoco");
        py::array_t<CT> out({batch, 36});
        int rc = grid_staged_call(fn_osc_inertia_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "osc_inertia_mujoco",
            nullptr));
        return out;
    }

    // frame_velocity(q, qd, target_jid, reference_frame) -> (batch, 6)
    py::array_t<CT> frame_velocity(arr_t q, arr_t qd, int target_jid, int reference_frame)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 6});
        int rc = grid_staged_call(fn_frame_velocity_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_velocity",
            "frame_velocity not built into this robot .so — add "
            "'frame_velocity' to algorithm_list in register_robot() and rebuild"));
        return out;
    }

    bool has_frame_velocity_mujoco() const { return fn_frame_velocity_mujoco_ != nullptr; }
    // frame_velocity_mujoco(q, qd, target_jid, reference_frame) -> (batch, 6)
    py::array_t<CT> frame_velocity_mujoco(arr_t q, arr_t qd, int target_jid, int reference_frame)
    {
        if (!fn_frame_velocity_mujoco_) throw std::runtime_error(
            "frame_velocity_mujoco unavailable: floating-base .so with "
            "frame_jacobian only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 6});
        int rc = grid_staged_call(fn_frame_velocity_mujoco_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_velocity_mujoco",
            nullptr));
        return out;
    }

    // frame_acceleration(q, qd, qdd_opt, target_jid, reference_frame) -> (batch, 6)
    py::array_t<CT> frame_acceleration(arr_t q, arr_t qd, py::object qdd_opt, int target_jid, int reference_frame)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        const CT* qdd_ptr = nullptr;
        if (!qdd_opt.is_none()) {
            auto qdd = qdd_opt.cast<arr_t>();
            check_array_2d(qdd, batch, num_vel_, "qdd");
            qdd_ptr = qdd.data();
        }
        py::array_t<CT> out({batch, 6});
        int rc = grid_staged_call(fn_frame_acceleration_, ctx_id_, q.data(), qd.data(), qdd_ptr, out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_acceleration",
            "frame_acceleration not built into this robot .so — add "
            "'frame_acceleration' to algorithm_list in register_robot() and "
            "rebuild"));
        return out;
    }

    bool has_frame_acceleration_mujoco() const { return fn_frame_acceleration_mujoco_ != nullptr; }
    // frame_acceleration_mujoco(q, qd, qdd_opt, target_jid, reference_frame) -> (batch, 6)
    py::array_t<CT> frame_acceleration_mujoco(arr_t q, arr_t qd, py::object qdd_opt, int target_jid, int reference_frame)
    {
        if (!fn_frame_acceleration_mujoco_) throw std::runtime_error(
            "frame_acceleration_mujoco unavailable: floating-base .so with "
            "frame_jacobian only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        const CT* qdd_ptr = nullptr;
        if (!qdd_opt.is_none()) {
            auto qdd = qdd_opt.cast<arr_t>();
            check_array_2d(qdd, batch, num_vel_, "qdd");
            qdd_ptr = qdd.data();
        }
        py::array_t<CT> out({batch, 6});
        int rc = grid_staged_call(fn_frame_acceleration_mujoco_, ctx_id_, q.data(), qd.data(), qdd_ptr, out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_acceleration_mujoco",
            nullptr));
        return out;
    }

    // frame_velocity_gradient(q, qd, target_jid, reference_frame) -> (batch, 12 * num_vel_)
    py::array_t<CT> frame_velocity_gradient(arr_t q, arr_t qd, int target_jid, int reference_frame)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 12 * num_vel_});
        int rc = grid_staged_call(fn_frame_velocity_gradient_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_velocity_gradient",
            "frame_velocity_gradient not built into this robot .so — add "
            "'frame_velocity_gradient' to algorithm_list in register_robot() "
            "and rebuild"));
        return out;
    }

    bool has_frame_velocity_gradient_mujoco() const { return fn_frame_velocity_gradient_mujoco_ != nullptr; }
    // frame_velocity_gradient_mujoco(q, qd, target_jid, reference_frame) -> (batch, 12 * num_vel_)
    py::array_t<CT> frame_velocity_gradient_mujoco(arr_t q, arr_t qd, int target_jid, int reference_frame)
    {
        if (!fn_frame_velocity_gradient_mujoco_) throw std::runtime_error(
            "frame_velocity_gradient_mujoco unavailable: floating-base .so with "
            "frame_jacobian only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 12 * num_vel_});
        int rc = grid_staged_call(fn_frame_velocity_gradient_mujoco_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_velocity_gradient_mujoco",
            nullptr));
        return out;
    }

    // frame_acceleration_gradient(q, qd, qdd_opt, target_jid, reference_frame) -> (batch, 18 * num_vel_)
    py::array_t<CT> frame_acceleration_gradient(arr_t q, arr_t qd, py::object qdd_opt, int target_jid, int reference_frame)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        const CT* qdd_ptr = nullptr;
        if (!qdd_opt.is_none()) {
            auto qdd = qdd_opt.cast<arr_t>();
            check_array_2d(qdd, batch, num_vel_, "qdd");
            qdd_ptr = qdd.data();
        }
        py::array_t<CT> out({batch, 18 * num_vel_});
        int rc = grid_staged_call(fn_frame_acceleration_gradient_, ctx_id_, q.data(), qd.data(), qdd_ptr, out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_acceleration_gradient",
            "frame_acceleration_gradient not built into this robot .so — add "
            "'frame_acceleration_gradient' to algorithm_list in "
            "register_robot() and rebuild"));
        return out;
    }

    bool has_frame_acceleration_gradient_mujoco() const { return fn_frame_acceleration_gradient_mujoco_ != nullptr; }
    // frame_acceleration_gradient_mujoco(q, qd, qdd_opt, target_jid, reference_frame) -> (batch, 18 * num_vel_)
    py::array_t<CT> frame_acceleration_gradient_mujoco(arr_t q, arr_t qd, py::object qdd_opt, int target_jid, int reference_frame)
    {
        if (!fn_frame_acceleration_gradient_mujoco_) throw std::runtime_error(
            "frame_acceleration_gradient_mujoco unavailable: floating-base .so "
            "with frame_jacobian only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        const CT* qdd_ptr = nullptr;
        if (!qdd_opt.is_none()) {
            auto qdd = qdd_opt.cast<arr_t>();
            check_array_2d(qdd, batch, num_vel_, "qdd");
            qdd_ptr = qdd.data();
        }
        py::array_t<CT> out({batch, 18 * num_vel_});
        int rc = grid_staged_call(fn_frame_acceleration_gradient_mujoco_, ctx_id_, q.data(), qd.data(), qdd_ptr, out.mutable_data(), batch, target_jid, reference_frame);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "frame_acceleration_gradient_mujoco",
            nullptr));
        return out;
    }

    // generalized_gravity(q, gravity) -> (batch, num_vel_)
    py::array_t<CT> generalized_gravity(arr_t q, CT gravity)
    {
        int batch = check_q(q, "generalized_gravity");
        py::array_t<CT> out({batch, num_vel_});
        int rc = grid_staged_call(fn_generalized_gravity_, ctx_id_, q.data(), out.mutable_data(), batch, gravity);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "generalized_gravity",
            nullptr));
        return out;
    }

    bool has_generalized_gravity_mujoco() const { return fn_generalized_gravity_mujoco_ != nullptr; }
    // generalized_gravity_mujoco(q, gravity) -> (batch, num_vel_)
    py::array_t<CT> generalized_gravity_mujoco(arr_t q, CT gravity)
    {
        if (!fn_generalized_gravity_mujoco_) throw std::runtime_error(
            "generalized_gravity_mujoco unavailable: floating-base .so only");
        int batch = check_q(q, "generalized_gravity_mujoco");
        py::array_t<CT> out({batch, num_vel_});
        int rc = grid_staged_call(fn_generalized_gravity_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch, gravity);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "generalized_gravity_mujoco",
            nullptr));
        return out;
    }

    // nonlinear_effects(q, qd, gravity, f_ext_opt) -> (batch, num_vel_)
    py::array_t<CT> nonlinear_effects(arr_t q, arr_t qd, CT gravity, py::object f_ext_opt)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, num_vel_});
        int rc = grid_staged_call(fn_nonlinear_effects_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "nonlinear_effects",
            nullptr));
        return out;
    }

    bool has_nonlinear_effects_mujoco() const { return fn_nonlinear_effects_mujoco_ != nullptr; }
    // nonlinear_effects_mujoco(q, qd, gravity, f_ext_opt) -> (batch, num_vel_)
    py::array_t<CT> nonlinear_effects_mujoco(arr_t q, arr_t qd, CT gravity, py::object f_ext_opt)
    {
        if (!fn_nonlinear_effects_mujoco_) throw std::runtime_error(
            "nonlinear_effects_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        arr_t fe_hold;
        const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);
        py::array_t<CT> out({batch, num_vel_});
        int rc = grid_staged_call(fn_nonlinear_effects_mujoco_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch, gravity, fe_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "nonlinear_effects_mujoco",
            nullptr));
        return out;
    }

    // coriolis_matrix(q, qd) -> (batch, num_vel_ * num_vel_)
    py::array_t<CT> coriolis_matrix(arr_t q, arr_t qd)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, num_vel_ * num_vel_});
        int rc = grid_staged_call(fn_coriolis_matrix_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "coriolis_matrix",
            nullptr));
        return out;
    }

    bool has_coriolis_matrix_mujoco() const { return fn_coriolis_matrix_mujoco_ != nullptr; }
    // coriolis_matrix_mujoco(q, qd) -> (batch, num_vel_ * num_vel_)
    py::array_t<CT> coriolis_matrix_mujoco(arr_t q, arr_t qd)
    {
        if (!fn_coriolis_matrix_mujoco_) throw std::runtime_error(
            "coriolis_matrix_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, num_vel_ * num_vel_});
        int rc = grid_staged_call(fn_coriolis_matrix_mujoco_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "coriolis_matrix_mujoco",
            nullptr));
        return out;
    }

    // com(q) -> (batch, 3 + 3 * num_vel_)
    py::array_t<CT> com(arr_t q)
    {
        int batch = check_q(q, "com");
        py::array_t<CT> out({batch, 3 + 3 * num_vel_});
        int rc = grid_staged_call(fn_com_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "com",
            "com not available for this robot: it is not generated for mimic "
            "robots (the per-body Jacobian fold is not yet mimic-reduced)"));
        return out;
    }

    bool has_com_mujoco() const { return fn_com_mujoco_ != nullptr; }
    // com_mujoco(q) -> (batch, 3 + 3 * num_vel_)
    py::array_t<CT> com_mujoco(arr_t q)
    {
        if (!fn_com_mujoco_) throw std::runtime_error(
            "com_mujoco unavailable: floating-base .so with com only "
            "(re-register with force_rebuild=True)");
        int batch = check_q(q, "com_mujoco");
        py::array_t<CT> out({batch, 3 + 3 * num_vel_});
        int rc = grid_staged_call(fn_com_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "com_mujoco",
            nullptr));
        return out;
    }

    // ccrba(q, qd) -> (batch, 6 * num_vel_ + 6)
    py::array_t<CT> ccrba(arr_t q, arr_t qd)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 6 * num_vel_ + 6});
        int rc = grid_staged_call(fn_ccrba_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "ccrba",
            "ccrba not available for this robot: it is not generated for mimic "
            "robots (the per-body Jacobian fold is not yet mimic-reduced)"));
        return out;
    }

    bool has_ccrba_mujoco() const { return fn_ccrba_mujoco_ != nullptr; }
    // ccrba_mujoco(q, qd) -> (batch, 6 * num_vel_ + 6)
    py::array_t<CT> ccrba_mujoco(arr_t q, arr_t qd)
    {
        if (!fn_ccrba_mujoco_) throw std::runtime_error(
            "ccrba_mujoco unavailable: floating-base .so with ccrba only "
            "(re-register with force_rebuild=True)");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 6 * num_vel_ + 6});
        int rc = grid_staged_call(fn_ccrba_mujoco_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "ccrba_mujoco",
            nullptr));
        return out;
    }

    // dccrba(q) -> (batch, 6 * num_vel_ * num_vel_)
    py::array_t<CT> dccrba(arr_t q)
    {
        int batch = check_q(q, "dccrba");
        py::array_t<CT> out({batch, 6 * num_vel_ * num_vel_});
        int rc = grid_staged_call(fn_dccrba_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "dccrba",
            "dccrba not generated for this robot .so (reduced codegen profile "
            "or missing centroidal family) — add 'dccrba' to algorithm_list in "
            "register_robot() and rebuild"));
        return out;
    }

    bool has_dccrba_mujoco() const { return fn_dccrba_mujoco_ != nullptr; }
    // dccrba_mujoco(q) -> (batch, 6 * num_vel_ * num_vel_)
    py::array_t<CT> dccrba_mujoco(arr_t q)
    {
        if (!fn_dccrba_mujoco_) throw std::runtime_error(
            "dccrba_mujoco unavailable: floating-base .so only");
        int batch = check_q(q, "dccrba_mujoco");
        py::array_t<CT> out({batch, 6 * num_vel_ * num_vel_});
        int rc = grid_staged_call(fn_dccrba_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "dccrba_mujoco",
            nullptr));
        return out;
    }

    // cmm_time_variation(q, qd) -> (batch, 6 * num_vel_)
    py::array_t<CT> cmm_time_variation(arr_t q, arr_t qd)
    {
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 6 * num_vel_});
        int rc = grid_staged_call(fn_cmm_time_variation_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "cmm_time_variation",
            "cmm_time_variation not available for this robot: it is not "
            "generated for mimic robots (the per-body Jacobian fold is not yet "
            "mimic-reduced)"));
        return out;
    }

    bool has_cmm_time_variation_mujoco() const { return fn_cmm_time_variation_mujoco_ != nullptr; }
    // cmm_time_variation_mujoco(q, qd) -> (batch, 6 * num_vel_)
    py::array_t<CT> cmm_time_variation_mujoco(arr_t q, arr_t qd)
    {
        if (!fn_cmm_time_variation_mujoco_) throw std::runtime_error(
            "cmm_time_variation_mujoco unavailable: floating-base .so only");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        py::array_t<CT> out({batch, 6 * num_vel_});
        int rc = grid_staged_call(fn_cmm_time_variation_mujoco_, ctx_id_, q.data(), qd.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "cmm_time_variation_mujoco",
            nullptr));
        return out;
    }

    // end_effector_pose_runtime(q, target_jid, offset) -> (batch, 6)
    py::array_t<CT> end_effector_pose_runtime(arr_t q, int target_jid, arr_t offset)
    {
        int batch = check_q(q, "end_effector_pose_runtime");
        const CT* off_ptr = nullptr;
        if (offset.size() == 16) off_ptr = offset.data();
        else if (offset.size() != 0) throw std::invalid_argument("end_effector_pose_runtime: offset must be length-16 (4x4 col-major) or empty");
        py::array_t<CT> out({batch, 6});
        int rc = grid_staged_call(fn_ee_pose_runtime_, ctx_id_, q.data(), out.mutable_data(), batch, target_jid, off_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "end_effector_pose_runtime",
            "end_effector_pose_runtime not built into this robot .so — add "
            "'end_effector_pose_runtime' to algorithm_list in register_robot() "
            "and rebuild"));
        return out;
    }

    bool has_end_effector_pose_runtime_mujoco() const { return fn_ee_pose_runtime_mujoco_ != nullptr; }
    // end_effector_pose_runtime_mujoco(q, target_jid, offset) -> (batch, 6)
    py::array_t<CT> end_effector_pose_runtime_mujoco(arr_t q, int target_jid, arr_t offset)
    {
        if (!fn_ee_pose_runtime_mujoco_) throw std::runtime_error(
            "end_effector_pose_runtime_mujoco unavailable: floating-base .so only");
        int batch = check_q(q, "end_effector_pose_runtime_mujoco");
        const CT* off_ptr = nullptr;
        if (offset.size() == 16) off_ptr = offset.data();
        else if (offset.size() != 0) throw std::invalid_argument("end_effector_pose_runtime_mujoco: offset must be length-16 (4x4 col-major) or empty");
        py::array_t<CT> out({batch, 6});
        int rc = grid_staged_call(fn_ee_pose_runtime_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch, target_jid, off_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "end_effector_pose_runtime_mujoco",
            "end_effector_pose_runtime_mujoco not generated for this robot .so"));
        return out;
    }

    // end_effector_pose_gradient_runtime(q, target_jid, offset) -> (batch, 6 * num_vel_)
    py::array_t<CT> end_effector_pose_gradient_runtime(arr_t q, int target_jid, arr_t offset)
    {
        int batch = check_q(q, "end_effector_pose_gradient_runtime");
        const CT* off_ptr = nullptr;
        if (offset.size() == 16) off_ptr = offset.data();
        else if (offset.size() != 0) throw std::invalid_argument("end_effector_pose_gradient_runtime: offset must be length-16 (4x4 col-major) or empty");
        py::array_t<CT> out({batch, 6 * num_vel_});
        int rc = grid_staged_call(fn_ee_pose_grad_runtime_, ctx_id_, q.data(), out.mutable_data(), batch, target_jid, off_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "end_effector_pose_gradient_runtime",
            "end_effector_pose_gradient_runtime not built into this robot .so — "
            "add 'end_effector_pose_gradient_runtime' to algorithm_list in "
            "register_robot() and rebuild"));
        return out;
    }

    bool has_end_effector_pose_gradient_runtime_mujoco() const { return fn_ee_pose_grad_runtime_mujoco_ != nullptr; }
    // end_effector_pose_gradient_runtime_mujoco(q, target_jid, offset) -> (batch, 6 * num_vel_)
    py::array_t<CT> end_effector_pose_gradient_runtime_mujoco(arr_t q, int target_jid, arr_t offset)
    {
        if (!fn_ee_pose_grad_runtime_mujoco_) throw std::runtime_error(
            "end_effector_pose_gradient_runtime_mujoco unavailable: "
            "floating-base .so only");
        int batch = check_q(q, "end_effector_pose_gradient_runtime_mujoco");
        const CT* off_ptr = nullptr;
        if (offset.size() == 16) off_ptr = offset.data();
        else if (offset.size() != 0) throw std::invalid_argument("end_effector_pose_gradient_runtime_mujoco: offset must be length-16 (4x4 col-major) or empty");
        py::array_t<CT> out({batch, 6 * num_vel_});
        int rc = grid_staged_call(fn_ee_pose_grad_runtime_mujoco_, ctx_id_, q.data(), out.mutable_data(), batch, target_jid, off_ptr);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "end_effector_pose_gradient_runtime_mujoco",
            "end_effector_pose_gradient_runtime_mujoco not generated for this "
            "robot .so"));
        return out;
    }

    // ── END GENERATED PYBIND METHOD BODIES ──

    // ─── grid_plant surface (G1 binding layer) ───────────────────────────────
    //
    // Each returns a tuple (value, grad, hess[/hess_diag]). value is (batch,);
    // grad/hess shapes depend on the cost. The plant kernels are emitted in the
    // grid_plant namespace; symbols are optional (raise if the .so lacks them).

    void require_plant(void* fn, const char* name) const {
        if (!fn) throw std::runtime_error(
            std::string("this robot .so does not export ") + name +
            " (grid_plant surface not generated for it). Re-register with a "
            "build that includes the plant namespace.");
    }

    // quadratic cost (state or input). var/des/w are (batch, N).
    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    plant_quadratic_cost(fn_plant_cost_t fn, const char* name,
        arr_t var,
        arr_t des,
        arr_t w,
        int N)
    {
        require_plant((void*)fn, name);
        int batch = check_2d(var, N, name, "var");
        check_array_2d(des, batch, N, "des");
        check_array_2d(w, batch, N, "weight");
        py::array_t<CT> out({batch});
        py::array_t<CT> grad({batch, N});
        py::array_t<CT> hess({batch, N, N});
        int rc = grid_staged_call(fn, ctx_id_, var.data(), des.data(), w.data(),
                    out.mutable_data(), grad.mutable_data(), hess.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, name, nullptr));
        return {out, grad, hess};
    }

    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    quadratic_state_cost(
        arr_t x,
        arr_t x_des,
        arr_t Q)
    { return plant_quadratic_cost(fn_plant_state_cost_, "quadratic_state_cost", x, x_des, Q, num_joints_ + num_vel_); }

    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    quadratic_input_cost(
        arr_t u,
        arr_t u_des,
        arr_t R)
    { return plant_quadratic_cost(fn_plant_input_cost_, "quadratic_input_cost", u, u_des, R, num_vel_); }

    // MuJoCo-convention quadratic_state_cost. Floating-base only. x = [q; qd] is
    // mjx-native; the kernel input-converts the qd base-linear block and reframes
    // the qd-block grad/hess. The value is convention-DEPENDENT.
    bool has_quadratic_state_cost_mujoco() const { return fn_plant_state_cost_mujoco_ != nullptr; }
    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    quadratic_state_cost_mujoco(
        arr_t x,
        arr_t x_des,
        arr_t Q)
    { return plant_quadratic_cost(fn_plant_state_cost_mujoco_, "quadratic_state_cost_mujoco", x, x_des, Q, num_joints_ + num_vel_); }

    // barrier (position/velocity/torque). var/lower/upper are (batch, N).
    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    plant_barrier(fn_plant_barrier_t fn, const char* name,
        arr_t var,
        arr_t lower,
        arr_t upper,
        CT mu, int N)
    {
        require_plant((void*)fn, name);
        int batch = check_2d(var, N, name, "var");
        check_array_2d(lower, batch, N, "lower");
        check_array_2d(upper, batch, N, "upper");
        py::array_t<CT> out({batch});
        py::array_t<CT> grad({batch, N});
        py::array_t<CT> hess_diag({batch, N});
        int rc = grid_staged_call(fn, ctx_id_, var.data(), lower.data(), upper.data(), mu,
                    out.mutable_data(), grad.mutable_data(), hess_diag.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, name, nullptr));
        return {out, grad, hess_diag};
    }

    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    joint_position_barrier(
        arr_t var,
        arr_t lower,
        arr_t upper, CT mu)
    { return plant_barrier(fn_plant_pos_barrier_, "joint_position_barrier", var, lower, upper, mu, num_joints_); }

    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    joint_velocity_barrier(
        arr_t var,
        arr_t lower,
        arr_t upper, CT mu)
    { return plant_barrier(fn_plant_vel_barrier_, "joint_velocity_barrier", var, lower, upper, mu, num_vel_); }

    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    joint_torque_barrier(
        arr_t var,
        arr_t lower,
        arr_t upper, CT mu)
    { return plant_barrier(fn_plant_tor_barrier_, "joint_torque_barrier", var, lower, upper, mu, num_vel_); }

    // plant_step: x (batch, NX), u (batch, NV) -> x_kp1 (batch, NX).
    // Shared body for the plant step / step_gradient / step_hessian surfaces
    // (pin + mjx): validate x (batch, NX) and u (batch, NV), call
    // fn(x, u, out, batch, gravity, dt, it) into an out of shape (batch,
    // trailing...). `rc3_msg`, when non-null, maps rc==3 to a clear
    // integrator-support error (the mjx twins only implement EULER/SI-EULER).
    py::array_t<CT> plant_step_call(fn_plant_step_t fn, const char* name,
                                    arr_t x, arr_t u, CT dt, int it, CT gravity, py::object f_ext_opt,
                                    std::vector<py::ssize_t> trailing,
                                    const char* rc3_msg = nullptr)
    {
        require_plant((void*)fn, name);
        int nx = num_joints_ + num_vel_;
        int batch = check_2d(x, nx, name, "x");
        check_array_2d(u, batch, num_vel_, "u");
        trailing.insert(trailing.begin(), batch);
        py::array_t<CT> out(trailing);
        arr_t fe_hold;
        const CT* force = f_ext_ptr(f_ext_opt, fe_hold, batch);
        int rc = grid_staged_call(fn, ctx_id_, x.data(), u.data(), out.mutable_data(), batch, force, gravity, dt, it);
        if (rc == 3 && rc3_msg)
            throw std::runtime_error(std::string(name) + ": " + rc3_msg);
        if (rc != 0) throw std::runtime_error(rc_message(rc, name, nullptr));
        return out;
    }

    py::array_t<CT> plant_step(
        arr_t x,
        arr_t u,
        CT dt, int it, CT gravity, py::object f_ext_opt)
    {
        return plant_step_call(fn_plant_step_, "plant_step", x, u, dt, it, gravity, f_ext_opt,
                               {num_joints_ + num_vel_});
    }

    // MuJoCo-convention plant_step -> (batch, NX). Floating-base only; EULER/SI-EULER.
    bool has_plant_step_mujoco() const { return fn_plant_step_mujoco_ != nullptr; }
    py::array_t<CT> plant_step_mujoco(arr_t x, arr_t u, CT dt, int it, CT gravity, py::object f_ext_opt)
    {
        return plant_step_call(fn_plant_step_mujoco_, "plant_step_mujoco", x, u, dt, it, gravity, f_ext_opt,
                               {num_joints_ + num_vel_}, "only EULER/SI-EULER supported");
    }

    // Shared body for the point-tracking costs (ee_pos / com, pin + mjx):
    // q (batch, NQ), p_des (batch, 3), W (batch, 3)
    // -> (value (batch,), grad_x (batch, NX), hess_x (batch, NX, NX)).
    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    plant_point_cost(fn_plant_cost_t fn, const char* name,
                     arr_t q, arr_t p_des, arr_t W)
    {
        require_plant((void*)fn, name);
        int nx = 2 * num_vel_;
        int batch = check_q(q, name);
        check_array_2d(p_des, batch, 3, "p_des");
        check_array_2d(W, batch, 3, "W");
        py::array_t<CT> out({batch});
        py::array_t<CT> grad({batch, nx});
        py::array_t<CT> hess({batch, nx, nx});
        int rc = grid_staged_call(fn, ctx_id_, q.data(), p_des.data(), W.data(),
                    out.mutable_data(), grad.mutable_data(), hess.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, name, nullptr));
        return {out, grad, hess};
    }

    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    ee_pos_cost(arr_t q, arr_t p_des, arr_t W)
    { return plant_point_cost(fn_plant_ee_cost_, "ee_pos_cost", q, p_des, W); }

    // CoM-tracking cost (same shapes as ee_pos_cost).
    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    com_cost(arr_t q, arr_t p_des, arr_t W)
    { return plant_point_cost(fn_plant_com_cost_, "com_cost", q, p_des, W); }

    // momentum_cost: q (batch, NQ), qd (batch, NV), h_des (batch, 6), W (batch, 6)
    // -> (value (batch,), grad (batch, 2*NV), GN hess (batch, 2*NV, 2*NV)) in tangent
    // [dq | dv] order, configuration and cross blocks included. Centroidal-momentum tracking.
    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    momentum_cost(
        arr_t q,
        arr_t qd,
        arr_t h_des,
        arr_t W)
    {
        require_plant((void*)fn_plant_mom_cost_, "momentum_cost");
        int nt = 2 * num_vel_;   // tangent state [dq | dv]
        int batch = check_q(q, "momentum_cost");
        check_array_2d(qd, batch, num_vel_, "qd");
        check_array_2d(h_des, batch, 6, "h_des");
        check_array_2d(W, batch, 6, "W");
        py::array_t<CT> out({batch});
        py::array_t<CT> grad({batch, nt});
        py::array_t<CT> hess({batch, nt, nt});
        int rc = grid_staged_call(fn_plant_mom_cost_, ctx_id_, q.data(), qd.data(), h_des.data(), W.data(),
                                    out.mutable_data(), grad.mutable_data(), hess.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "momentum_cost", nullptr));
        return {out, grad, hess};
    }

    // MuJoCo-convention tracking costs (floating base only): value invariant; the
    // active grad block reframes as a covector (G·) and the GN hess block by
    // congruence (G·G^T), all baked in-kernel (q/qd input-converted internally).
    bool has_ee_pos_cost_mujoco() const { return fn_plant_ee_cost_mujoco_ != nullptr; }
    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    ee_pos_cost_mujoco(arr_t q, arr_t p_des, arr_t W)
    { return plant_point_cost(fn_plant_ee_cost_mujoco_, "ee_pos_cost_mujoco", q, p_des, W); }

    bool has_com_cost_mujoco() const { return fn_plant_com_cost_mujoco_ != nullptr; }
    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    com_cost_mujoco(arr_t q, arr_t p_des, arr_t W)
    { return plant_point_cost(fn_plant_com_cost_mujoco_, "com_cost_mujoco", q, p_des, W); }

    bool has_momentum_cost_mujoco() const { return fn_plant_mom_cost_mujoco_ != nullptr; }
    std::tuple<py::array_t<CT>, py::array_t<CT>, py::array_t<CT>>
    momentum_cost_mujoco(arr_t q, arr_t qd, arr_t h_des, arr_t W)
    {
        require_plant((void*)fn_plant_mom_cost_mujoco_, "momentum_cost_mujoco");
        int nt = 2 * num_vel_;   // tangent state [dq | dv]
        int batch = check_q(q, "momentum_cost_mujoco");
        check_array_2d(qd, batch, num_vel_, "qd");
        check_array_2d(h_des, batch, 6, "h_des");
        check_array_2d(W, batch, 6, "W");
        py::array_t<CT> out({batch}); py::array_t<CT> grad({batch, nt}); py::array_t<CT> hess({batch, nt, nt});
        int rc = grid_staged_call(fn_plant_mom_cost_mujoco_, ctx_id_, q.data(), qd.data(), h_des.data(), W.data(),
                                           out.mutable_data(), grad.mutable_data(), hess.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "momentum_cost_mujoco", nullptr));
        return {out, grad, hess};
    }

    // plant_step_gradient: x (batch, NX), u (batch, NV) -> dAB (batch, 2*NV, 3*NV).
    py::array_t<CT> plant_step_gradient(
        arr_t x,
        arr_t u,
        CT dt, int it, CT gravity, py::object f_ext_opt)
    {
        return plant_step_call(fn_plant_step_grad_, "plant_step_gradient", x, u, dt, it, gravity, f_ext_opt,
                               {2 * num_vel_, 3 * num_vel_});
    }

    // MuJoCo-convention plant_step_gradient -> (batch, 2*NV, 3*NV). Floating; EULER/SI.
    bool has_plant_step_gradient_mujoco() const { return fn_plant_step_grad_mujoco_ != nullptr; }
    py::array_t<CT> plant_step_gradient_mujoco(arr_t x, arr_t u, CT dt, int it, CT gravity, py::object f_ext_opt)
    {
        return plant_step_call(fn_plant_step_grad_mujoco_, "plant_step_gradient_mujoco", x, u, dt, it, gravity, f_ext_opt,
                               {2 * num_vel_, 3 * num_vel_}, "only EULER/SI-EULER supported");
    }

    // plant_step_hessian: x (batch, NX), u (batch, NV) -> d2AB (batch, 2*NV, 3*NV*3*NV).
    // The C-ABI fills a row-major (2*NV x 3*NV x 3*NV) Hessian per timestep; this
    // surface returns it as (batch, 2*NV, 3*NV*3*NV) and the Python handle reshapes
    // the trailing 9*NV^2 into (3*NV, 3*NV). Only EULER / SI-EULER (rc=3 otherwise).
    py::array_t<CT> plant_step_hessian(
        arr_t x,
        arr_t u,
        CT dt, int it, CT gravity, py::object f_ext_opt)
    {
        return plant_step_call(fn_plant_step_hess_, "plant_step_hessian", x, u, dt, it, gravity, f_ext_opt,
                               {2 * num_vel_, 3 * num_vel_ * 3 * num_vel_});
    }

    // MuJoCo-convention plant_step_hessian -> (batch, 2*NV, 3*NV*3*NV). Floating; EULER/SI.
    bool has_plant_step_hessian_mujoco() const { return fn_plant_step_hess_mujoco_ != nullptr; }
    py::array_t<CT> plant_step_hessian_mujoco(arr_t x, arr_t u, CT dt, int it, CT gravity, py::object f_ext_opt)
    {
        return plant_step_call(fn_plant_step_hess_mujoco_, "plant_step_hessian_mujoco", x, u, dt, it, gravity, f_ext_opt,
                               {2 * num_vel_, 3 * num_vel_ * 3 * num_vel_}, "only EULER/SI-EULER supported");
    }

    // ─── shared input validators ─────────────────────────────────────────────

    // Validate a 2-D (batch, last_dim) input and return batch. `arr` names the
    // array in the shape error ("<name>: <arr> must be (batch, N)").
    int check_2d(const py::array_t<CT>& a, int last_dim,
                 const char* name, const char* arr) const {
        if (a.ndim() != 2 || a.shape(1) != last_dim)
            throw std::invalid_argument(
                std::string(name) + ": " + arr + " must be (batch, " + std::to_string(last_dim) + ")");
        int batch = (int)a.shape(0);
        if (batch < 1)   // W03: an empty batch is an argument error, not a launch error
            throw std::invalid_argument(std::string(name) + ": " + arr + ": batch must be >= 1 (got "
                                        + std::to_string(batch) + ")");
        if (batch > max_batch_)
            throw std::invalid_argument(
                std::string(name) + ": batch=" + std::to_string(batch)
                + " > max_batch=" + std::to_string(max_batch_)
                + " (compiled-in limit; pass max_batch_size= at register_robot time to raise it)");
        return batch;
    }

    int check_q(const py::array_t<CT>& q, const char* name) const {
        return check_2d(q, num_joints_, name, "q");
    }

    // ─── C-ABI return-code decoder ───────────────────────────────────────────

    // Name the cudaError_t values users actually hit (this TU is deliberately
    // CUDA-free — dlopen only — so no cudaGetErrorString; unknown codes stay
    // numeric and the message points at the enum).
    static std::string cuda_err(int e) {
        const char* name =
            e == 1   ? "cudaErrorInvalidValue" :
            e == 2   ? "cudaErrorMemoryAllocation" :
            e == 9   ? "cudaErrorInvalidConfiguration" :
            e == 98  ? "cudaErrorInvalidDeviceFunction" :
            e == 700 ? "cudaErrorIllegalAddress" :
            e == 701 ? "cudaErrorLaunchOutOfResources" :
            e == 719 ? "cudaErrorLaunchFailure" : nullptr;
        return std::to_string(e) + (name ? std::string(" = ") + name
                                         : std::string(" (see cudaError_t)"));
    }

    // Decode a nonzero grid_rbd_* C-ABI return code into ONE actionable message.
    // rc contract (bindings/grid_rbd/wrapper_template.cu): 1 bad argument or
    // failed runtime-arena init; 2 batch > compiled max_batch; 3 algorithm not
    // in this .so (rc3_hint carries the per-algo advice and is returned
    // VERBATIM — subset errors must keep the "not built into this robot .so"
    // wording, with no "failed: rc=" prefix, per the wrapper subset tests);
    // 4 missing required input (the mjx derivative surfaces need an explicit
    // qdd) or a device scratch alloc failure; 5 cudaMemcpy failure;
    // 6 cudaMalloc failure; 16 target_jid outside the robot's joints;
    // 100+e cudaError_t e from context creation, a copy
    // or the sync (2000+e for e >= 100, which would otherwise read as a launch error);
    // 200+e cudaError_t e at kernel LAUNCH time.
    // 100+e is also what a launch refused INSIDE a generated host wrapper returns: the
    // wrapper records the error (its shared-memory check, or the launch) and the sync
    // reports it. This decoder cannot tell those stages apart and has neither the
    // shared-memory request nor the device limit on older builds. Fall back to stderr
    // that does. A remedy is named only where it holds for every robot that can raise
    // the code: the driver sizes a kernel's thread stacks for every thread the GPU can
    // run, and a kernel's shared-memory request is a constant of its tier and precision,
    // so the block size changes neither.
    static constexpr const char* kThreadStacks =
        "the driver could not reserve memory for the launch, usually the kernel's thread "
        "stacks, which it sizes for every thread the GPU can run and not for the block, so "
        "set_threads_per_block(n) does not help";
    std::string rc_message(int rc, const char* fn, const char* rc3_hint) const {
        if (rc == 3)
            return rc3_hint ? std::string(rc3_hint)
                            : std::string(fn) + " not built into this robot .so "
                              "(subset algorithm_list, or unsupported for this "
                              "robot class) — re-register with it in "
                              "algorithm_list and rebuild";
        std::string m = std::string(fn) + " failed: rc=" + std::to_string(rc);
        if ((rc == 109 || rc == 209) && plant_shared_bytes_) {
            size_t limit = 0;
            size_t need = plant_shared_bytes_(fn, &limit);
            if (need > limit) {
                m += " (CUDA error " + cuda_err(9) + " at kernel LAUNCH: needs "
                    + std::to_string(need) + " bytes of shared memory per block, this GPU allows "
                    + std::to_string(limit) + ". Nothing was computed. "
                    "set_threads_per_block(n) does not change the request. ";
                if (std::strncmp(fn, "plant_step_gradient", 19) == 0)
                    m += "This kernel has no resource tiers. Try integrator_gradient(q, qd, u, dt) "
                         "for the same matrices if its tier fits. ";
                else
                    m += "Where supported, rebuild with a resource tier that fits. ";
                return m + "For a double-precision build, float32 may fit if its precision is adequate. "
                           "Otherwise use a device with sufficient shared memory or a smaller model.)";
            }
        }
        if (rc == 1)
            m += " (bad argument, or the .so's runtime arena failed to initialize)";
        else if (rc == 2)
            m += " (batch exceeds the compiled-in max_batch="
                 + std::to_string(max_batch_)
                 + "; pass a larger max_batch_size= at register_robot time)";
        else if (rc == 4)
            m += " (missing required input — the mjx derivative surfaces need an "
                 "explicit qdd — or a device scratch allocation failed)";
        else if (rc == 5)
            m += " (cudaMemcpy failed)";
        else if (rc == 6)
            m += " (cudaMalloc failed)";
        else if (rc == 10)
            m += " (unknown context id, or a context of another robot artifact)";
        else if (rc == 11)
            m += " (context is closed)";
        else if (rc == 12)
            m += " (context is closing)";
        else if (rc == 13)
            m += " (GPU architecture mismatch. If stderr shows sm_0, CUDA could not identify a GPU. "
                 "Check CUDA_VISIBLE_DEVICES and nvidia-smi before rebuilding.)";
        else if (rc == 15)
            m += " (model mutated between forward and backward; recompute the forward)";
        else if (rc == 16)
            m += " (target_jid must be a joint id from 0 to " + std::to_string(num_bodies_ - 1)
                 + ": this robot has " + std::to_string(num_bodies_) + " joints"
                 + (std::strncmp(fn, "frame_", 6) == 0
                    ? "; -1 selects the default end-effector joint)" : ")");
        else if (rc >= 2000)
            m += " (CUDA error " + cuda_err(rc - 2000) + (rc == 2701 ?
                 " at kernel LAUNCH: dynamic shared memory above the device cap, or too "
                 "many registers for the thread count — lower the threads or build with "
                 "a smaller resource tier)" : ")");
        else if (rc == 202)
            m += " (CUDA error " + cuda_err(2) + " at kernel LAUNCH: " + kThreadStacks
                 + " — free device memory and call again)";
        else if (rc == 209 && std::strncmp(fn, "plant_step_gradient", 19) == 0)
            // grid_plant::plant_step_gradient_kernel keeps its whole scratch in shared
            // memory: PLANT_STEP_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>() has no tier.
            m += " (CUDA error " + cuda_err(9) + " at kernel LAUNCH: nothing was computed. "
                 "If stderr has 'GRID shared-memory request for plant_step_gradient ... is N "
                 "bytes, but this device supports M bytes per block', this kernel needs more "
                 "shared memory per block than this GPU allows. It has no resource tiers and "
                 "set_threads_per_block(n) does not change the request, which depends only on "
                 "the robot and the precision. integrator_gradient(q, qd, u, dt) returns the "
                 "same matrices from a tiered kernel that can keep less in shared memory; if it "
                 "is refused as well, the step gradient of this robot does not fit this GPU)";
        else if (rc >= 200)
            m += " (CUDA error " + cuda_err(rc - 200) + " at kernel LAUNCH: "
                 "usually threads above the kernel's __launch_bounds__ or dynamic "
                 "shared memory above the device cap — lower the threads with "
                 "set_threads_per_block(n) or build with a smaller resource tier)";
        else if (rc == 102 && std::strcmp(fn, "ctx_create") == 0)
            m += " (CUDA error " + cuda_err(2) + " at context creation: a device memory "
                 "allocation failed, and the 'grid_rbd context create:' line on stderr names "
                 "the buffer — free device memory and call again)";
        else if (rc == 102)
            m += " (CUDA error " + cuda_err(2) + ": a device memory allocation failed, at "
                 "one of two stages. At context creation — a handle's first call — the "
                 "'grid_rbd context create:' line on stderr names the buffer. At the kernel "
                 "launch there is no such line and stderr has 'GPUassert: out of memory': "
                 + kThreadStacks + ". In both cases free device memory and call again)";
        else if (rc == 109)
            m += " (CUDA error " + cuda_err(9) + " at context creation, kernel launch or sync. "
                 "If stderr has 'GRID shared-memory request for <kernel> is N bytes, but this "
                 "device supports M bytes per block', the launch was refused and nothing was "
                 "computed: the kernel needs more shared memory per block than this GPU allows. "
                 "set_threads_per_block(n) does not change N, which the kernel's resource tier "
                 "and the precision fix when the robot is built. A tier that keeps less in "
                 "shared memory lowers N for some kernels; where every tier asks for more than "
                 "M, this algorithm does not fit this GPU at this precision)";
        else if (rc >= 100)
            m += " (CUDA error " + cuda_err(rc - 100) + " at context creation, kernel launch or sync)";
        return m;
    }












    // xfrc_to_link_wrench(q, xfrc) -> (batch, 6*NUM_BODIES) link-frame [angular; linear]
    // wrenches at the link origins from MuJoCo xfrc_applied rows (world-aligned
    // [force; torque] at each body centre of mass), converted on the GPU at q.
    bool has_xfrc_to_link_wrench() const { return fn_xfrc_to_link_wrench_ != nullptr; }
    py::array_t<CT> xfrc_to_link_wrench(arr_t q, arr_t xfrc)
    {
        if (!fn_xfrc_to_link_wrench_) throw std::runtime_error(
            "xfrc_to_link_wrench is not in this robot .so; rebuild it with register_robot(..., force_rebuild=True)");
        int batch = check_q(q, "xfrc_to_link_wrench");
        check_array_2d(xfrc, batch, 6 * num_bodies_, "xfrc");
        py::array_t<CT> out({batch, 6 * num_bodies_});
        int rc = grid_staged_call(fn_xfrc_to_link_wrench_, ctx_id_, q.data(), xfrc.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "xfrc_to_link_wrench",
            "xfrc_to_link_wrench not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild"));
        return out;
    }

    // world_wrench_gradient(q, xfrc) -> (batch, num_vel_ * num_vel_): C = d tau_ext / dq of the
    // generalized force of world-fixed xfrc rows, column-major NUM_VEL x NUM_VEL per item.
    bool has_world_wrench_gradient() const { return fn_world_wrench_gradient_ != nullptr; }
    py::array_t<CT> world_wrench_gradient(arr_t q, arr_t xfrc)
    {
        if (!fn_world_wrench_gradient_) throw std::runtime_error(
            "world_wrench_gradient is not in this robot .so; rebuild it with register_robot(..., force_rebuild=True)");
        int batch = check_q(q, "world_wrench_gradient");
        check_array_2d(xfrc, batch, 6 * num_bodies_, "xfrc");
        py::array_t<CT> out({batch, num_vel_ * num_vel_});
        int rc = grid_staged_call(fn_world_wrench_gradient_, ctx_id_, q.data(), xfrc.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "world_wrench_gradient",
            "world_wrench_gradient not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild"));
        return out;
    }

    // world_wrench_hessian(q, xfrc) -> (batch, num_vel_^3): H = d2 tau_ext / dq2 of the generalized
    // force of world-fixed xfrc rows; entry [k + NV*(m + NV*l)] is d/dq_l (d tau_ext[k] / dq_m).
    bool has_world_wrench_hessian() const { return fn_world_wrench_hessian_ != nullptr; }
    py::array_t<CT> world_wrench_hessian(arr_t q, arr_t xfrc)
    {
        if (!fn_world_wrench_hessian_) throw std::runtime_error(
            "world_wrench_hessian is not in this robot .so; rebuild it with register_robot(..., force_rebuild=True)");
        int batch = check_q(q, "world_wrench_hessian");
        check_array_2d(xfrc, batch, 6 * num_bodies_, "xfrc");
        py::array_t<CT> out({batch, num_vel_ * num_vel_ * num_vel_});
        int rc = grid_staged_call(fn_world_wrench_hessian_, ctx_id_, q.data(), xfrc.data(), out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "world_wrench_hessian",
            "world_wrench_hessian not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild"));
        return out;
    }

    // The three world-form maps with a runtime point of application. `point` is None (the
    // baked centres of mass) or (batch, 3*NUM_BODIES): one link-frame point per body and sample.
    const CT *point_data(const py::object &point, int batch, py::array_t<CT> &keep) const
    {
        if (point.is_none()) return nullptr;
        keep = py::array_t<CT>::ensure(point);
        if (!keep) throw std::invalid_argument("point must be an array of the robot .so dtype");
        check_array_2d(keep, batch, 3 * num_bodies_, "point");
        if (!(keep.flags() & py::array::c_style)) throw std::invalid_argument("point must be C-contiguous");
        return keep.data();
    }

    // world_wrench_jacobian(q, point) -> (batch, num_vel_ * 6 * num_bodies_): G = d tau_ext / d xfrc,
    // column-major NUM_VEL x 6*NUM_BODIES per item.
    bool has_world_wrench_jacobian() const { return fn_world_wrench_jacobian_ != nullptr; }
    py::array_t<CT> world_wrench_jacobian(arr_t q, py::object point)
    {
        if (!fn_world_wrench_jacobian_) throw std::runtime_error(
            "world_wrench_jacobian is not in this robot .so; rebuild it with register_robot(..., force_rebuild=True)");
        int batch = check_q(q, "world_wrench_jacobian");
        py::array_t<CT> keep;
        const CT *pt = point_data(point, batch, keep);
        py::array_t<CT> out({batch, num_vel_ * 6 * num_bodies_});
        int rc = grid_staged_call(fn_world_wrench_jacobian_, ctx_id_, q.data(), pt, out.mutable_data(), batch);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "world_wrench_jacobian",
            "world_wrench_jacobian not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild"));
        return out;
    }

    py::array_t<CT> world_wrench_point_call(fn_wrench_point_t fn, const char *name, int width,
                                            arr_t q, arr_t xfrc, py::object point)
    {
        if (!fn) throw std::runtime_error(std::string(name)
            + " is not in this robot .so; rebuild it with register_robot(..., force_rebuild=True)");
        int batch = check_q(q, name);
        check_array_2d(xfrc, batch, 6 * num_bodies_, "xfrc");
        py::array_t<CT> keep;
        const CT *pt = point_data(point, batch, keep);
        py::array_t<CT> out({batch, width});
        int rc = grid_staged_call(fn, ctx_id_, q.data(), xfrc.data(), pt, out.mutable_data(), batch);
        const std::string hint = std::string(name)
            + " not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild";
        if (rc != 0) throw std::runtime_error(rc_message(rc, name, hint.c_str()));
        return out;
    }
    // world_wrench_gradient_point(q, xfrc, point) / world_wrench_hessian_point(q, xfrc, point):
    // C and H as above, the rows acting at `point`.
    py::array_t<CT> world_wrench_gradient_point(arr_t q, arr_t xfrc, py::object point)
    {
        return world_wrench_point_call(fn_world_wrench_gradient_point_, "world_wrench_gradient_point",
                                       num_vel_ * num_vel_, q, xfrc, point);
    }

    py::array_t<CT> world_wrench_hessian_point(arr_t q, arr_t xfrc, py::object point)
    {
        return world_wrench_point_call(fn_world_wrench_hessian_point_, "world_wrench_hessian_point",
                                       num_vel_ * num_vel_ * num_vel_, q, xfrc, point);
    }

    // integrator_world_wrench(q, qd, u, dt, it, gravity, xfrc) -> (batch, num_joints_ + num_vel_):
    // one step under MuJoCo xfrc_applied rows held fixed in the world; the kernel
    // converts them to link wrenches at every stage configuration.
    bool has_integrator_world_wrench() const { return fn_integrator_world_wrench_ != nullptr; }
    py::array_t<CT> integrator_world_wrench(arr_t q, arr_t qd, arr_t u, CT dt, int it, CT gravity, arr_t xfrc)
    {
        if (!fn_integrator_world_wrench_) throw std::runtime_error(
            "integrator_world_wrench is not in this robot .so; rebuild it with register_robot(..., force_rebuild=True)");
        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);
        check_array_2d(u, batch, num_vel_, "u");
        check_array_2d(xfrc, batch, 6 * num_bodies_, "xfrc");
        py::array_t<CT> out({batch, num_joints_ + num_vel_});
        int rc = grid_staged_call(fn_integrator_world_wrench_, ctx_id_, q.data(), qd.data(), u.data(), out.mutable_data(), batch,
                                             xfrc.data(), gravity, dt, it);
        if (rc != 0) throw std::runtime_error(rc_message(rc, "integrator_world_wrench",
            "integrator_world_wrench not built into this robot .so — add 'integrator' and "
            "'inverse_dynamics' to algorithm_list in register_robot() and rebuild"));
        return out;
    }

    // tool_fext(q, wrench, jid, rc) -> (batch, 6*NUM_BODIES) joint-local f_ext from a
    // world-aligned tool-tip wrench at runtime (body jid, offset rc). Feed to
    // inverse_dynamics(f_ext=...). Present only on an enable_tool .so.
    bool has_tool_fext() const { return fn_tool_fext_ != nullptr; }
    py::array_t<CT> tool_fext(arr_t q, arr_t wrench, int jid, arr_t rc)
    {
        if (!fn_tool_fext_) throw std::runtime_error("tool_fext not available in this .so (register with enable_tool=True, force_rebuild=True)");
        if (jid < 0 || jid >= num_bodies_)
            throw std::invalid_argument("tool_fext: jid must identify a body in this robot");
        int batch = check_q(q, "tool_fext");
        if (wrench.size() != (py::ssize_t)6 * batch)
            throw std::invalid_argument("tool_fext: wrench must be (batch, 6)");
        if (rc.size() != 3) throw std::invalid_argument("tool_fext: rc must be length-3");
        py::array_t<CT> out({batch, 6 * num_bodies_});
        int rc0 = grid_staged_call(fn_tool_fext_, ctx_id_, q.data(), wrench.data(), jid, rc.data(), out.mutable_data(), batch);
        if (rc0 != 0) throw std::runtime_error(rc_message(rc0, "tool_fext",
            "tool_fext not built into this robot .so — re-register with enable_tool=True, force_rebuild=True"));
        return out;
    }





    // contact_fext(q, f_c) -> (batch, 6*NUM_BODIES) joint-local f_ext from
    // per-registered-contact-frame world-aligned [n_w; f_w] wrenches
    // (f_c is (batch, 6*num_contact_frames), frames in registration order).
    // Present only on a .so built with contact_frames=[...].
    bool has_contact_fext() const { return fn_contact_fext_ != nullptr; }
    int num_contact_frames() const { return num_contact_frames_; }
    py::array_t<CT> contact_fext(arr_t q, arr_t f_c)
    {
        if (!fn_contact_fext_) throw std::runtime_error("contact_fext not available in this .so (register with contact_frames=[...], force_rebuild=True)");
        int batch = check_q(q, "contact_fext");
        if (f_c.size() != (py::ssize_t)6 * num_contact_frames_ * batch)
            throw std::invalid_argument("contact_fext: f_c must be (batch, 6*num_contact_frames)");
        py::array_t<CT> out({batch, 6 * num_bodies_});
        int rc0 = grid_staged_call(fn_contact_fext_, ctx_id_, q.data(), f_c.data(), out.mutable_data(), batch);
        if (rc0 != 0) throw std::runtime_error(rc_message(rc0, "contact_fext",
            "contact_fext not built into this robot .so — re-register with contact_frames=[...], force_rebuild=True"));
        return out;
    }

    // set_inertia_params(params) — D.4 / Phase 5 runtime-mutable inertia.
    // params is a flat (10*num_bodies,) array, body-indexed bodies 1..N, each a
    // length-10 [m, h(3), I_O(6)] vector. Copies it into the device d_inertia_params
    // table; all subsequent kernel calls rebuild the per-link spatial inertia from
    // it (no recompile). Only available on a .so built with runtime_inertia=True.
    //
    // The table is sized by NUM_BODIES (the inertia-body count), NOT NUM_JOINTS:
    // for a FIXED base they coincide, but for a FLOATING base (or a mimic robot)
    // NUM_JOINTS == NUM_POS > NUM_BODIES, and the device d_inertia_params table is
    // 10*NUM_BODIES. Validating against 10*NUM_JOINTS used to reject the only
    // correct (NUM_BODIES,10) table on floating-base robots.
    void set_inertia_params(arr_t params) {
        if (!fn_set_inertia_params_) throw std::runtime_error(
            "set_inertia_params not available in this .so: register the robot with "
            "runtime_inertia=True (and force_rebuild=True) to enable the mutable "
            "inertia table.");
        // num_bodies_ is the device-table body count (grid::NUM_BODIES). It is
        // resolved from the optional grid_rbd_num_bodies symbol; for any
        // runtime_inertia .so it is present (that surface postdates num_bodies).
        const int n_bodies = num_bodies_ > 0 ? num_bodies_ : num_joints_;
        const int want = 10 * n_bodies;
        if (params.ndim() != 1 || (int)params.shape(0) != want) {
            throw std::runtime_error(
                "set_inertia_params: params must be a flat (" + std::to_string(want) +
                ",) array = 10 * num_bodies (bodies 1..N, [m, h(3), I_O(6)] each); got "
                "ndim=" + std::to_string(params.ndim()) +
                ", size=" + std::to_string(params.size()));
        }
        const CT *pdata = params.data();
        int rc; { GridNoGil nogil; rc = fn_set_inertia_params_(ctx_id_, pdata); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "set_inertia_params", nullptr));
    }

    // set_transform_params(params) — runtime-mutable joint-frame transform.
    // params is a flat (6*num_bodies,) array, joint-indexed ALL joints 0..NB-1,
    // each a [x,y,z,roll,pitch,yaw] raw URDF <origin> vector. Copies it into the
    // device d_transform_params table; all subsequent kernel calls rebuild each
    // joint's constant Xfixed from it (no recompile). Only available on a .so
    // built with runtime_transform=True. The table is sized by NUM_BODIES (one
    // origin per joint, independent of the configuration width).
    void set_transform_params(arr_t params) {
        if (!fn_set_transform_params_) throw std::runtime_error(
            "set_transform_params not available in this .so: register the robot with "
            "runtime_transform=True (and force_rebuild=True) to enable the mutable "
            "joint-origin table.");
        const int want = 6 * num_bodies_;
        if (params.ndim() != 1 || (int)params.shape(0) != want) {
            throw std::runtime_error(
                "set_transform_params: params must be a flat (" + std::to_string(want) +
                ",) array = 6 * num_bodies ([x,y,z,roll,pitch,yaw] each); got "
                "ndim=" + std::to_string(params.ndim()) +
                ", size=" + std::to_string(params.size()));
        }
        const CT *pdata = params.data();
        int rc; { GridNoGil nogil; rc = fn_set_transform_params_(ctx_id_, pdata); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "set_transform_params", nullptr));
    }

    // set_armature_params(params) — runtime-mutable rotor armature. params is a flat
    // (num_vel,) array in the reduced coordinates (v-slot indexed); the floating
    // root's six slots and spherical blocks must be zero. Copies it into the device
    // d_armature_params table; id (with qdd), crba, minv, aba, fd and everything built
    // on them read it (no recompile). Only available on a .so built with runtime_armature=True.
    void set_armature_params(py::array input) {
        if (!fn_set_armature_params_ || !fn_validate_armature_params_) throw std::runtime_error(
            "set_armature_params not available in this .so: register the robot with "
            "runtime_armature=True (and force_rebuild=True) to enable the mutable armature table.");
        if (input.ndim() != 1 || input.shape(0) != num_vel_) {
            throw std::runtime_error(
                "set_armature_params: params must be a flat (" + std::to_string(num_vel_) +
                ",) array (one entry per v-slot); got ndim=" + std::to_string(input.ndim()) +
                ", size=" + std::to_string(input.size()));
        }
        if (std::string("biuf").find(input.dtype().kind()) == std::string::npos)
            throw py::value_error("armature must contain real numbers");
        auto wide = py::array_t<long double, py::array::c_style | py::array::forcecast>::ensure(input);
        if (!wide || fn_validate_armature_params_(wide.data(), num_vel_) != 0)
            throw py::value_error("armature must be finite, nonnegative and zero on unsupported slots");
        for (int i = 0; i < num_vel_; ++i) {
            if (wide.data()[i] > static_cast<long double>(std::numeric_limits<CT>::max()))
                throw py::value_error("armature must remain finite in the kernel precision");
            if (wide.data()[i] > 0 &&
                wide.data()[i] < static_cast<long double>(std::numeric_limits<CT>::min()))
                throw py::value_error("armature is too small to preserve in the kernel precision");
        }
        auto params = arr_t::ensure(input);
        if (!params) throw py::value_error("armature cannot be converted to the kernel precision");
        const CT *pdata = params.data();
        int rc; { GridNoGil nogil; rc = fn_set_armature_params_(ctx_id_, pdata); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "set_armature_params", nullptr));
    }

    arr_t get_armature_params() {
        if (!fn_get_armature_params_) throw std::runtime_error(
            "get_armature_params not available: rebuild with runtime_armature=True");
        arr_t result({num_vel_});
        CT *data = result.mutable_data();
        int rc; { GridNoGil nogil; rc = fn_get_armature_params_(ctx_id_, data); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "get_armature_params", nullptr));
        return result;
    }

    // set_joint_dynamics_params(params) — runtime-mutable damping/friction (C5).
    // params is a flat (2*num_vel,) array = [damping(nv) || friction(nv)], v-slot
    // indexed and alpha-folded (matching init_joint_dynamics_params); a tanh friction
    // build carries a third row [friction_width(nv)] (3*num_vel; the .so exports the
    // length as grid_rbd_joint_dynamics_params_size). Copies it into the device
    // d_joint_dynamics_params table; all subsequent id/fd/aba/*_gradient calls read
    // the biased coefficients from it (no recompile). Bit-identical to the baked
    // literal until poked. Only available on a .so built with runtime_joint_dynamics=True.
    void set_joint_dynamics_params(arr_t params) {
        if (!fn_set_jd_params_) throw std::runtime_error(
            "set_joint_dynamics_params not available in this .so: register the robot with "
            "runtime_joint_dynamics=True (and force_rebuild=True) to enable the mutable "
            "damping/friction table.");
        const int want = fn_jd_params_size_ ? fn_jd_params_size_() : 2 * num_vel_;
        if (params.ndim() != 1 || (int)params.shape(0) != want) {
            throw std::runtime_error(
                "set_joint_dynamics_params: params must be a flat (" + std::to_string(want) +
                ",) array = [damping(nv) || friction(nv)" +
                std::string(want == 3 * num_vel_ ? " || friction_width(nv)" : "") + "]; got "
                "ndim=" + std::to_string(params.ndim()) +
                ", size=" + std::to_string(params.size()));
        }
        const CT *pdata = params.data();
        int rc; { GridNoGil nogil; rc = fn_set_jd_params_(ctx_id_, pdata); }
        if (rc != 0) throw std::runtime_error(rc_message(rc, "set_joint_dynamics_params", nullptr));
    }

private:
    void* require_sym(const char* name) {
        dlerror();  // clear errors
        void* sym = dlsym(handle_, name);
        const char* err = dlerror();
        if (err) {
            throw std::runtime_error(
                std::string("missing symbol ") + name + " in robot .so: " + err);
        }
        return sym;
    }

    // Optional symbol: returns nullptr if absent (no throw). Used for the
    // grid_plant ABI, which an older .so may not export.
    void* opt_sym(const char* name) {
        dlerror();
        void* sym = dlsym(handle_, name);
        (void)dlerror();
        return sym;
    }

    // q is (batch, nq) and qd is (batch, nv): the physical widths (nq == nv on a
    // scalar-joint fixed base; nq = nv + 1 per quaternion joint otherwise).
    int check_inputs_2d(const py::array_t<CT>& q,
                        const py::array_t<CT>& qd, int q_dim, int qd_dim) const
    {
        if (q.ndim() != 2 || qd.ndim() != 2) {
            throw std::invalid_argument(
                "inputs must be 2D: q (batch, " + std::to_string(q_dim) + "), qd (batch, "
                + std::to_string(qd_dim) + ")");
        }
        if (q.shape(0) != qd.shape(0) || q.shape(1) != q_dim || qd.shape(1) != qd_dim) {
            throw std::invalid_argument(
                "q must be (batch, " + std::to_string(q_dim) + ") and qd (batch, "
                + std::to_string(qd_dim) + ") with matching batch dim; got q "
                + std::to_string(q.shape(0)) + "x" + std::to_string(q.shape(1)) + ", qd "
                + std::to_string(qd.shape(0)) + "x" + std::to_string(qd.shape(1)));
        }
        int batch = (int)q.shape(0);
        if (batch < 1) {   // W03: an empty batch is an argument error, not a launch error
            throw std::invalid_argument("q: batch must be >= 1 (got " + std::to_string(batch) + ")");
        }
        if (batch > max_batch_) {
            throw std::invalid_argument(
                "batch=" + std::to_string(batch) + " > max_batch=" + std::to_string(max_batch_)
                + " (compiled-in limit; pass max_batch_size= at register_robot time to raise it)");
        }
        return batch;
    }

    void check_array_2d(const py::array_t<CT>& a, int batch, int last_dim,
                        const char* name) const
    {
        if (batch < 1)   // W03: an empty batch is an argument error, not a launch error
            throw std::invalid_argument(std::string(name) + ": batch must be >= 1 (got "
                                        + std::to_string(batch) + ")");
        if (a.ndim() != 2 || a.shape(0) != batch || a.shape(1) != last_dim) {
            throw std::invalid_argument(
                std::string(name) + " must be (batch=" + std::to_string(batch)
                + ", " + std::to_string(last_dim) + ")");
        }
    }

    // Validate the optional f_ext kwarg and return its data pointer (or nullptr
    // if None). f_ext is (batch, 6*NUM_BODIES) float32 C-contiguous, body-major,
    // [angular; linear] in each body's LOCAL frame — same layout as the kernel's
    // d_f_ext / RBDReference.apply_external_forces. The caller must keep the
    // py::array alive across the C-ABI call (hold it in a local).
    const CT* f_ext_ptr(py::object f_ext_opt,
                           arr_t& hold,
                           int batch) const
    {
        if (f_ext_opt.is_none()) return nullptr;
        if (num_bodies_ <= 0) {
            throw std::runtime_error(
                "f_ext: this robot .so does not export grid_rbd_num_bodies "
                "(built before the external-force surface). Re-register with "
                "force_rebuild=True.");
        }
        hold = f_ext_opt.cast<
            arr_t>();
        check_array_2d(hold, batch, 6 * num_bodies_, "f_ext");
        return hold.data();
    }

    size_t (*plant_shared_bytes_)(const char*, size_t*) = nullptr;
    void* handle_ = nullptr;

    fn_int_v_t fn_num_joints_ = nullptr;
    fn_int_v_t fn_num_vel_    = nullptr;
    fn_int_v_t fn_num_ees_    = nullptr;
    fn_int_v_t fn_num_bodies_ = nullptr;
    fn_int_v_t fn_max_batch_  = nullptr;
    fn_int_v_t fn_max_perf_level_threads_      = nullptr;
    fn_ctx_int_v_t fn_threads_per_block_      = nullptr;
    fn_ctx_int_i_t fn_set_threads_per_block_  = nullptr;
    fn_int_s_t fn_kernel_max_threads_     = nullptr;
    fn_ctx_int_ii_t fn_set_threads_for_ = nullptr;
    fn_ctx_create_t fn_ctx_create_ = nullptr;
    fn_ctx_close_t fn_ctx_close_ = nullptr;
    fn_ctx_idp_t fn_ctx_default_id_ = nullptr;
    fn_ctx_profile_t fn_ctx_profile_ = nullptr;
    fn_ctx_version_t fn_ctx_version_ = nullptr;
    fn_graph_begin_t fn_graph_begin_ = nullptr;
    fn_graph_end_t fn_graph_end_ = nullptr;
    fn_ctx_count_t fn_ctx_count_ = nullptr;
    long long ctx_id_ = 0;  // 0 = this artifact's default context; explicit contexts hold their salted id
    fn_int_v_t fn_algo_count_             = nullptr;
    fn_ctx_int_iii_t fn_set_threads_for_n_    = nullptr;
    fn_ctx_int_ipp_t fn_get_batch_switch_     = nullptr;
    fn_ll_i_t fn_device_pool_bytes_       = nullptr;
    fn_int_pulli_t fn_set_device_pool_    = nullptr;
    fn_ll_v_t fn_device_pool_used_        = nullptr;
    fn_int_v_t fn_init_       = nullptr;
    fn_int_v_t fn_close_      = nullptr;
    fn_dyn_t  fn_inverse_dynamics_           = nullptr;
    fn_dyn_t  fn_inverse_dynamics_mujoco_    = nullptr;  // floating-base mjx ID (optional)
    fn_q_out_t  fn_minv_           = nullptr;
    fn_dyn_t    fn_fd_             = nullptr;
    fn_dyn_t    fn_fd_armature_    = nullptr;
    fn_dyn_t    fn_aba_            = nullptr;
    fn_q_out_t  fn_crba_           = nullptr;
    fn_q_out_t  fn_crba_mujoco_    = nullptr;  // floating-base mjx CRBA (optional)
    // floating-base mjx value kernels (optional symbols; nullptr on fixed base)
    fn_dyn_t    fn_fd_mujoco_      = nullptr;
    fn_dyn_t    fn_aba_mujoco_     = nullptr;
    fn_q_qd_out_t fn_coriolis_matrix_mujoco_ = nullptr;
    fn_frame_jac_t     fn_frame_jacobian_mujoco_  = nullptr;
    fn_frame_jac_dot_t fn_frame_jacobian_dot_mujoco_ = nullptr;
    fn_frame_jac_dot_t fn_frame_velocity_mujoco_     = nullptr;
    fn_frame_acc_t     fn_frame_acceleration_mujoco_ = nullptr;
    fn_frame_jac_dot_t fn_frame_velocity_gradient_mujoco_     = nullptr;
    fn_frame_acc_t     fn_frame_acceleration_gradient_mujoco_ = nullptr;
    fn_q_out_t         fn_osc_inertia_mujoco_     = nullptr;
    fn_q_out_t          fn_minv_mujoco_            = nullptr;
    fn_q_out_t         fn_com_mujoco_             = nullptr;
    fn_q_qd_out_t      fn_ccrba_mujoco_           = nullptr;
    fn_q_qd_out_grav_t fn_energy_mujoco_          = nullptr;
    fn_q_qd_out_t fn_kinetic_energy_regressor_mujoco_   = nullptr;
    fn_q_out_grav_t    fn_potential_energy_regressor_mujoco_ = nullptr;
    fn_q_out_t    fn_ee_pose_        = nullptr;
    fn_q_out_t    fn_ee_pose_grad_   = nullptr;
    fn_q_out_t    fn_ee_pose_mujoco_      = nullptr;  // floating-base mjx EE pose (optional)
    fn_q_out_t    fn_ee_pose_grad_mujoco_ = nullptr;  // floating-base mjx EE-pose grad (optional)
    fn_dyn_t  fn_inverse_dynamics_gradient_      = nullptr;
    fn_dyn_t  fn_inverse_dynamics_gradient_mujoco_ = nullptr;  // floating mjx (optional)
    fn_dyn_t    fn_fd_grad_        = nullptr;
    fn_dyn_t    fn_fd_grad_mujoco_ = nullptr;  // floating mjx (optional)
    fn_q_out_t    fn_ee_pose_hessian_ = nullptr;
    fn_q_out_t    fn_ee_pose_hessian_mujoco_ = nullptr;  // floating-base mjx EE-pose hessian (optional)
    fn_fk_batched_t fn_fk_batched_ = nullptr;
    fn_dyn_t fn_idsva_so_ = nullptr;
    using fn_pinned_alloc_t = void* (*)(size_t);
    using fn_pinned_free_t  = void (*)(void*);
    using fn_is_pinned_t    = int (*)(const void*);
    fn_pinned_alloc_t fn_pinned_alloc_ = nullptr;
    fn_pinned_free_t  fn_pinned_free_  = nullptr;
    fn_is_pinned_t    fn_is_pinned_    = nullptr;
    fn_dyn_t fn_idsva_so_mujoco_ = nullptr;  // floating mjx (optional)
    fn_dyn_no_fext_t fn_id_regressor_ = nullptr;         // (q, qd, qdd) -> Y (optional)
    fn_dyn_no_fext_t fn_id_regressor_mujoco_ = nullptr;  // floating mjx (optional)
    fn_dyn_t   fn_fdsva_so_ = nullptr;
    fn_dyn_t   fn_fdsva_so_mujoco_ = nullptr;  // floating mjx (optional)
    fn_integrator_t fn_integrator_      = nullptr;
    fn_integrator_t fn_integrator_mujoco_ = nullptr;  // floating-base mjx integrator (optional)
    fn_integrator_t fn_integrator_grad_ = nullptr;
    fn_integrator_t fn_integrator_grad_mujoco_ = nullptr;  // floating mjx (optional)
    // grid_plant surface (optional symbols)
    fn_plant_cost_t    fn_plant_state_cost_  = nullptr;
    fn_plant_cost_t    fn_plant_input_cost_  = nullptr;
    fn_plant_barrier_t fn_plant_pos_barrier_ = nullptr;
    fn_plant_barrier_t fn_plant_vel_barrier_ = nullptr;
    fn_plant_barrier_t fn_plant_tor_barrier_ = nullptr;
    fn_plant_step_t    fn_plant_step_        = nullptr;
    fn_plant_step_t    fn_plant_step_mujoco_ = nullptr;  // floating mjx (optional)
    fn_plant_cost_t      fn_plant_ee_cost_     = nullptr;
    fn_plant_cost_t      fn_plant_com_cost_    = nullptr;
    fn_plant_mom_t     fn_plant_mom_cost_    = nullptr;
    fn_plant_cost_t      fn_plant_ee_cost_mujoco_  = nullptr;  // floating mjx (optional)
    fn_plant_cost_t      fn_plant_com_cost_mujoco_ = nullptr;  // floating mjx (optional)
    fn_plant_mom_t     fn_plant_mom_cost_mujoco_ = nullptr;  // floating mjx (optional)
    fn_plant_cost_t    fn_plant_state_cost_mujoco_ = nullptr;  // floating mjx (optional)
    fn_plant_step_t fn_plant_step_grad_ = nullptr;
    fn_plant_step_t fn_plant_step_grad_mujoco_ = nullptr;  // floating mjx (optional)
    fn_plant_step_t fn_plant_step_hess_ = nullptr;
    fn_plant_step_t fn_plant_step_hess_mujoco_ = nullptr;  // floating mjx (optional)
    // F2 centroidal / energy / general-frame kinematics (optional symbols)
    fn_q_out_t         fn_com_                 = nullptr;
    fn_q_qd_out_t      fn_ccrba_               = nullptr;
    fn_q_qd_out_grav_t fn_energy_              = nullptr;
    fn_q_out_grav_t    fn_generalized_gravity_ = nullptr;
    fn_q_out_grav_t    fn_generalized_gravity_mujoco_ = nullptr;  // floating mjx (optional)
    fn_loaded_bias_t fn_nonlinear_effects_   = nullptr;
    fn_loaded_bias_t fn_nonlinear_effects_mujoco_ = nullptr;  // floating mjx (optional)
    fn_frame_jac_t     fn_frame_jacobian_      = nullptr;
    fn_frame_jac_dot_t fn_frame_jacobian_dot_  = nullptr;
    fn_frame_jac_dot_t fn_frame_velocity_      = nullptr;
    fn_frame_acc_t     fn_frame_acceleration_  = nullptr;
    fn_frame_jac_dot_t fn_frame_velocity_gradient_     = nullptr;
    fn_frame_acc_t     fn_frame_acceleration_gradient_ = nullptr;
    fn_q_out_t         fn_osc_inertia_         = nullptr;
    fn_ee_runtime_t    fn_ee_pose_runtime_      = nullptr;
    fn_ee_runtime_t    fn_ee_pose_grad_runtime_ = nullptr;
    fn_tool_fext_t     fn_tool_fext_            = nullptr;
    fn_contact_fext_t  fn_contact_fext_         = nullptr;
    fn_contact_fext_t  fn_xfrc_to_link_wrench_  = nullptr;  // (ctx, q, xfrc, out, batch)
    fn_integrator_t    fn_integrator_world_wrench_ = nullptr;  // (ctx, q, qd, u, out, batch, xfrc, gravity, dt, it)
    fn_contact_fext_t  fn_world_wrench_gradient_ = nullptr;  // (ctx, q, xfrc, out, batch)
    fn_contact_fext_t  fn_world_wrench_hessian_ = nullptr;   // (ctx, q, xfrc, out, batch)
    fn_contact_fext_t  fn_world_wrench_jacobian_ = nullptr;  // (ctx, q, point-or-null, out, batch)
    fn_wrench_point_t  fn_world_wrench_gradient_point_ = nullptr;  // (ctx, q, xfrc, point-or-null, out, batch)
    fn_wrench_point_t  fn_world_wrench_hessian_point_ = nullptr;
    fn_int_v_t         fn_num_contact_frames_   = nullptr;
    int                num_contact_frames_      = 0;
    fn_ee_runtime_t    fn_ee_pose_runtime_mujoco_      = nullptr;  // floating mjx (optional)
    fn_ee_runtime_t    fn_ee_pose_grad_runtime_mujoco_ = nullptr;  // floating mjx (optional)
    // PS5 value ops (optional symbols)
    fn_q_qd_out_t fn_coriolis_matrix_            = nullptr;
    fn_q_qd_out_t fn_kinetic_energy_regressor_   = nullptr;
    fn_q_out_grav_t    fn_potential_energy_regressor_ = nullptr;
    fn_q_out_t         fn_dccrba_                      = nullptr;
    fn_q_out_t         fn_dccrba_mujoco_               = nullptr;  // floating mjx (optional)
    fn_q_qd_out_t      fn_cmm_time_variation_          = nullptr;
    fn_q_qd_out_t      fn_cmm_time_variation_mujoco_   = nullptr;  // floating-base mjx (optional)
    fn_set_params_t   fn_set_inertia_params_          = nullptr;
    fn_set_params_t fn_set_transform_params_        = nullptr;
    fn_set_params_t        fn_set_jd_params_               = nullptr;
    fn_int_v_t             fn_jd_params_size_              = nullptr;  // table length (2*nv or 3*nv)
    fn_set_params_t        fn_set_armature_params_         = nullptr;  // runtime_armature (optional)
    fn_get_params_t        fn_get_armature_params_         = nullptr;
    fn_validate_params_t   fn_validate_armature_params_    = nullptr;

    int num_joints_ = 0;
    int num_vel_    = 0;
    int num_ees_    = 0;
    int num_bodies_ = 0;
    int num_armature_params_ = 0;
    int max_batch_  = 0;
};


// Register a Runner specialization (float -> "Runner", double -> "RunnerF64").
// Both classes expose the IDENTICAL Python surface; the only difference is the
// numpy element type of inputs/outputs (float32 vs float64) and the dtype of
// the per-robot .so each one dlopens (the build flag -DGRID_WRAPPER_T_DOUBLE).
template <class CT>
static void register_runner(py::module_& m, const char* cls_name) {
    using R = RunnerT<CT>;
    py::class_<R>(m, cls_name)
        .def(py::init<const std::string&>(), py::arg("so_path"),
             "Open the per-robot .so at so_path and resolve its C ABI symbols.")
        .def_property_readonly("num_joints", &R::num_joints)
        .def_property_readonly("num_vel",    &R::num_vel)
        .def_property_readonly("num_ees",    &R::num_ees)
        .def_property_readonly("num_bodies", &R::num_bodies,
            "Number of bodies/links (incl. base for floating-base). f_ext is "
            "(batch, 6*num_bodies). 0 if the .so predates the f_ext surface.")
        .def_property_readonly("max_batch",  &R::max_batch)
        .def_property_readonly("max_perf_level_threads", &R::max_perf_level_threads,
            "Codegen-time thread-count hint (DOF-aware, warp-rounded). "
            "The default block size for kernel launches; not enforced since v2.0.")
        .def_property_readonly("threads_per_block", &R::threads_per_block,
            "Current per-block thread count used by kernel launches.")
        .def("set_threads_per_block", &R::set_threads_per_block,
            py::arg("n"),
            "Override the per-block thread count. Default is max_perf_level_threads. "
            "Smaller block sizes work (SIMT helpers use block-stride loops) but may be slower; "
            "larger sizes are valid up to the per-block max (1024 on current GPUs).")
        .def("kernel_max_threads", &R::kernel_max_threads,
            py::arg("algo"),
            "Real compiled __launch_bounds__ ceiling (cudaFuncGetAttributes "
            "maxThreadsPerBlock) of the baked kernel for the short autotune key "
            "(id, minv, fd, aba, crba, id_du, fd_du, ee_pose, ee_pose_gradient, "
            "ee_pose_hessian, idsva_so, fdsva_so). -1 if the key is unknown/not-built "
            "or the .so predates this symbol; the FFI autotune treats -1 as 'infer'.")
        .def("set_threads_for", &R::set_threads_for, py::arg("algo"), py::arg("n"),
            "E6 per-algo threads overlay: force n threads for the GridAlgo at index "
            "`algo` (n=0 clears to the baked default). Raises if the .so predates the "
            "overlay. The global set_threads_per_block override still takes precedence.")
        .def("algo_count", &R::algo_count,
            "GridAlgo enum size (per-algo overlay index bound); 0 if the .so predates it.")
        .def("set_threads_for_n", &R::set_threads_for_n,
            py::arg("algo"), py::arg("threshold"), py::arg("n_small"),
            "E6 batch-switch: launch `algo` with n_small threads whenever a call's "
            "batch is <= threshold (threshold=0 clears). Stateless per call; the "
            "global override and the switch both beat the per-algo overlay.")
        .def("get_batch_switch", &R::get_batch_switch, py::arg("algo"),
            "(threshold, n_small) for the batch-switch on `algo`; threshold 0 = unarmed.")
        .def("device_pool_bytes", &R::device_pool_bytes, py::arg("ws_slots") = 0,
            "Device bytes a pool-mode init will carve at the given workspace slot "
            "count (<1 = max_batch slots): size the framework-allocator slab with this.")
        .def("has_owned_device_pool", &R::has_owned_device_pool)
        .def("install_owned_device_pool", &R::install_owned_device_pool,
             py::arg("base_ptr"), py::arg("bytes"), py::arg("ws_slots"), py::arg("owner"),
             "Install and retain a framework slab on the shared runtime owner. "
             "Returns false if a pool or live arena already exists; never resets it.")
        .def("set_device_pool", &R::set_device_pool,
            py::arg("base_ptr"), py::arg("bytes"), py::arg("ws_slots") = 0,
            "Install a caller-owned device slab (raw pointer as int) that the arena "
            "init carves from instead of cudaMalloc — jax/torch allocator integration. "
            "Must run before the first kernel call; base_ptr=0 uninstalls. The slab "
            "must stay alive until close.")
        .def("close_arena", &R::close_arena,
            "Free the device/host arena (grid_rbd_close; tools/runtime tables "
            "reset); the next call re-inits lazily. Retains any owned slab and "
            "rejects resets while multiple handles share the runtime.")
        .def("device_pool_used", &R::device_pool_used,
            "Bytes carved from the installed device pool so far (0 = cudaMalloc mode "
            "or not yet initialized); equals device_pool_bytes(ws_slots) after a "
            "pool-mode init — the no-drift referee.")
        .def("ctx_id", &R::ctx_id, "The runtime-context id this runner dispatches to (0 = the artifact's default context).")
        .def("bind_context", &R::bind_context, py::arg("id"), "Dispatch every later call to the given context id.")
        .def("ctx_create", &R::ctx_create, py::arg("base_ptr") = 0, py::arg("bytes") = 0, py::arg("ws_slots") = 0,
             "Create a NEW runtime context on this artifact (optional caller-owned slab), returning its salted id.")
        .def("ctx_close", &R::ctx_close, py::arg("id"), "Close a context: refuse new admissions, drain, free.")
        .def("ctx_default_id", &R::ctx_default_id, "The default context's real id (created if absent).")
        .def("ctx_profile", &R::ctx_profile, py::arg("id"), "The device-profile record captured when the context was created.")
        .def("ctx_version", &R::ctx_version, py::arg("id"), "The context's model version (bumps on every runtime-parameter mutation).")
        .def("graph_begin", &R::graph_begin, py::arg("id"), py::arg("version"), "Take a replay admission on a context at a captured model version; returns a token (R5).")
        .def("graph_end", &R::graph_end, py::arg("token"), "Release a replay admission token (R5).")
        .def("ctx_count", &R::ctx_count, "Number of live runtime contexts of this artifact.")
        .def("inverse_dynamics", &R::inverse_dynamics,
             py::arg("q"), py::arg("qd"),
             py::arg("qdd") = py::none(),
             py::arg("gravity") = -9.81,
             py::arg("f_ext") = py::none())
        .def_property_readonly("has_inverse_dynamics_mujoco", &R::has_inverse_dynamics_mujoco,
            "True if this .so exports the native MuJoCo-convention ID kernel "
            "(floating-base robots only).")
        .def("inverse_dynamics_mujoco", &R::inverse_dynamics_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("qdd"),
             py::arg("gravity") = -9.81,
             py::arg("f_ext") = py::none())
        .def("minv", &R::minv,
             py::arg("q"))
        .def("forward_dynamics", &R::forward_dynamics,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("gravity") = -9.81,
             py::arg("f_ext") = py::none())
        .def("aba", &R::aba,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("gravity") = -9.81,
             py::arg("f_ext") = py::none())
        .def("crba", &R::crba,
             py::arg("q"))
        .def_property_readonly("has_crba_mujoco", &R::has_crba_mujoco,
            "True if this .so exports the native MuJoCo-convention CRBA kernel "
            "(floating-base robots only).")
        .def("crba_mujoco", &R::crba_mujoco,
             py::arg("q"))
        // mjx value kernels (floating base only)
        .def_property_readonly("has_forward_dynamics_mujoco", &R::has_forward_dynamics_mujoco)
        .def("forward_dynamics_mujoco", &R::forward_dynamics_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def_property_readonly("has_aba_mujoco", &R::has_aba_mujoco)
        .def("aba_mujoco", &R::aba_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def_property_readonly("has_coriolis_matrix_mujoco", &R::has_coriolis_matrix_mujoco)
        .def("coriolis_matrix_mujoco", &R::coriolis_matrix_mujoco,
             py::arg("q"), py::arg("qd"))
        .def_property_readonly("has_frame_jacobian_mujoco", &R::has_frame_jacobian_mujoco)
        .def("frame_jacobian_mujoco", &R::frame_jacobian_mujoco,
             py::arg("q"), py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def_property_readonly("has_frame_jacobian_dot_mujoco", &R::has_frame_jacobian_dot_mujoco)
        .def("frame_jacobian_dot_mujoco", &R::frame_jacobian_dot_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def_property_readonly("has_frame_velocity_mujoco", &R::has_frame_velocity_mujoco)
        .def("frame_velocity_mujoco", &R::frame_velocity_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def_property_readonly("has_frame_acceleration_mujoco", &R::has_frame_acceleration_mujoco)
        .def("frame_acceleration_mujoco", &R::frame_acceleration_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("qdd"),
             py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def_property_readonly("has_frame_velocity_gradient_mujoco", &R::has_frame_velocity_gradient_mujoco)
        .def("frame_velocity_gradient_mujoco", &R::frame_velocity_gradient_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def_property_readonly("has_frame_acceleration_gradient_mujoco", &R::has_frame_acceleration_gradient_mujoco)
        .def("frame_acceleration_gradient_mujoco", &R::frame_acceleration_gradient_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("qdd"),
             py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def_property_readonly("has_osc_inertia_mujoco", &R::has_osc_inertia_mujoco)
        .def("osc_inertia_mujoco", &R::osc_inertia_mujoco, py::arg("q"))
        .def_property_readonly("has_minv_mujoco", &R::has_minv_mujoco,
            "True if this .so exports the native MuJoCo-convention Minv kernel "
            "(floating-base robots only).")
        .def("minv_mujoco", &R::minv_mujoco, py::arg("q"))
        .def_property_readonly("has_com_mujoco", &R::has_com_mujoco)
        .def("com_mujoco", &R::com_mujoco, py::arg("q"))
        .def_property_readonly("has_ccrba_mujoco", &R::has_ccrba_mujoco)
        .def("ccrba_mujoco", &R::ccrba_mujoco, py::arg("q"), py::arg("qd"))
        .def_property_readonly("has_energy_mujoco", &R::has_energy_mujoco)
        .def("energy_mujoco", &R::energy_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("gravity") = -9.81)
        .def_property_readonly("has_kinetic_energy_regressor_mujoco", &R::has_kinetic_energy_regressor_mujoco)
        .def("kinetic_energy_regressor_mujoco", &R::kinetic_energy_regressor_mujoco,
             py::arg("q"), py::arg("qd"))
        .def_property_readonly("has_potential_energy_regressor_mujoco", &R::has_potential_energy_regressor_mujoco)
        .def("potential_energy_regressor_mujoco", &R::potential_energy_regressor_mujoco,
             py::arg("q"), py::arg("gravity") = -9.81)
        .def_property_readonly("has_end_effector_pose_mujoco", &R::has_end_effector_pose_mujoco)
        .def("end_effector_pose_mujoco", &R::end_effector_pose_mujoco, py::arg("q"))
        .def_property_readonly("has_end_effector_pose_gradient_mujoco", &R::has_end_effector_pose_gradient_mujoco)
        .def("end_effector_pose_gradient_mujoco", &R::end_effector_pose_gradient_mujoco, py::arg("q"))
        .def_property_readonly("has_end_effector_pose_hessian_mujoco", &R::has_end_effector_pose_hessian_mujoco)
        .def("end_effector_pose_hessian_mujoco", &R::end_effector_pose_hessian_mujoco, py::arg("q"))
        .def("end_effector_pose", &R::end_effector_pose,
             py::arg("q"))
        .def("fk_batched", &R::fk_batched,
             py::arg("q"), py::arg("use_warp") = false)
        .def("end_effector_pose_gradient", &R::end_effector_pose_gradient,
             py::arg("q"))
        .def("inverse_dynamics_gradient", &R::inverse_dynamics_gradient,
             py::arg("q"), py::arg("qd"), py::arg("qdd") = py::none(),
             py::arg("gravity") = -9.81,
             py::arg("f_ext") = py::none(),
             py::arg("out") = py::none())
        .def_property_readonly("has_inverse_dynamics_gradient_mujoco", &R::has_inverse_dynamics_gradient_mujoco)
        .def("inverse_dynamics_gradient_mujoco", &R::inverse_dynamics_gradient_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("qdd"),
             py::arg("gravity") = -9.81, py::arg("f_ext") = py::none(),
             py::arg("out") = py::none())
        .def("forward_dynamics_gradient", &R::forward_dynamics_gradient,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("gravity") = -9.81,
             py::arg("f_ext") = py::none(),
             py::arg("out") = py::none())
        .def_property_readonly("has_forward_dynamics_gradient_mujoco", &R::has_forward_dynamics_gradient_mujoco)
        .def("forward_dynamics_gradient_mujoco", &R::forward_dynamics_gradient_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("gravity") = -9.81, py::arg("f_ext") = py::none(),
             py::arg("out") = py::none())
        .def("end_effector_pose_hessian", &R::end_effector_pose_hessian,
             py::arg("q"))
        .def("pinned_empty", &R::pinned_empty, py::arg("shape"))
        .def("is_pinned", &R::is_pinned, py::arg("arr"))
        .def("idsva_so", &R::idsva_so,
             py::arg("q"), py::arg("qd"), py::arg("qdd") = py::none(),
             py::arg("second_order_tensor_size"),
             py::arg("gravity") = -9.81,
             py::arg("f_ext") = py::none(),
             py::arg("out") = py::none())
        .def_property_readonly("has_idsva_so_mujoco", &R::has_idsva_so_mujoco)
        .def("idsva_so_mujoco", &R::idsva_so_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("qdd") = py::none(),
             py::arg("second_order_tensor_size"),
             py::arg("gravity") = -9.81,
             py::arg("f_ext") = py::none(),
             py::arg("out") = py::none())
        .def("inverse_dynamics_regressor", &R::inverse_dynamics_regressor,
             py::arg("q"), py::arg("qd"), py::arg("qdd") = py::none(),
             py::arg("gravity") = -9.81)
        .def("forward_dynamics_armature_gradient", &R::forward_dynamics_armature_gradient,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def_property_readonly("has_inverse_dynamics_regressor_mujoco", &R::has_inverse_dynamics_regressor_mujoco)
        .def("inverse_dynamics_regressor_mujoco", &R::inverse_dynamics_regressor_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("qdd") = py::none(),
             py::arg("gravity") = -9.81)
        .def("fdsva_so", &R::fdsva_so,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("second_order_tensor_size"),
             py::arg("gravity") = -9.81,
             py::arg("f_ext") = py::none(),
             py::arg("out") = py::none())
        .def_property_readonly("has_fdsva_so_mujoco", &R::has_fdsva_so_mujoco)
        .def("fdsva_so_mujoco", &R::fdsva_so_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("second_order_tensor_size"),
             py::arg("gravity") = -9.81,
             py::arg("f_ext") = py::none(),
             py::arg("out") = py::none())
        .def("integrator", &R::integrator,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("dt"), py::arg("it") = 0, py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def_property_readonly("has_integrator_mujoco", &R::has_integrator_mujoco)
        .def("integrator_mujoco", &R::integrator_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("dt"), py::arg("it") = 0, py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def("integrator_gradient", &R::integrator_gradient,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("dt"), py::arg("it") = 0, py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def_property_readonly("has_integrator_gradient_mujoco", &R::has_integrator_gradient_mujoco)
        .def("integrator_gradient_mujoco", &R::integrator_gradient_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("u"),
             py::arg("dt"), py::arg("it") = 0, py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        // ─── grid_plant surface (G1) ──────────────────────────────────────
        .def("quadratic_state_cost", &R::quadratic_state_cost,
             py::arg("x"), py::arg("x_des"), py::arg("Q"))
        .def("quadratic_input_cost", &R::quadratic_input_cost,
             py::arg("u"), py::arg("u_des"), py::arg("R"))
        .def_property_readonly("has_quadratic_state_cost_mujoco", &R::has_quadratic_state_cost_mujoco)
        .def("quadratic_state_cost_mujoco", &R::quadratic_state_cost_mujoco,
             py::arg("x"), py::arg("x_des"), py::arg("Q"))
        .def("joint_position_barrier", &R::joint_position_barrier,
             py::arg("var"), py::arg("lower"), py::arg("upper"), py::arg("mu"))
        .def("joint_velocity_barrier", &R::joint_velocity_barrier,
             py::arg("var"), py::arg("lower"), py::arg("upper"), py::arg("mu"))
        .def("joint_torque_barrier", &R::joint_torque_barrier,
             py::arg("var"), py::arg("lower"), py::arg("upper"), py::arg("mu"))
        .def("plant_step", &R::plant_step,
             py::arg("x"), py::arg("u"), py::arg("dt"),
             py::arg("it") = 0, py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def_property_readonly("has_plant_step_mujoco", &R::has_plant_step_mujoco)
        .def("plant_step_mujoco", &R::plant_step_mujoco,
             py::arg("x"), py::arg("u"), py::arg("dt"),
             py::arg("it") = 0, py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def("plant_step_gradient", &R::plant_step_gradient,
             py::arg("x"), py::arg("u"), py::arg("dt"),
             py::arg("it") = 0, py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def_property_readonly("has_plant_step_gradient_mujoco", &R::has_plant_step_gradient_mujoco)
        .def("plant_step_gradient_mujoco", &R::plant_step_gradient_mujoco,
             py::arg("x"), py::arg("u"), py::arg("dt"),
             py::arg("it") = 0, py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def("plant_step_hessian", &R::plant_step_hessian,
             py::arg("x"), py::arg("u"), py::arg("dt"),
             py::arg("it") = 0, py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def_property_readonly("has_plant_step_hessian_mujoco", &R::has_plant_step_hessian_mujoco)
        .def("plant_step_hessian_mujoco", &R::plant_step_hessian_mujoco,
             py::arg("x"), py::arg("u"), py::arg("dt"),
             py::arg("it") = 0, py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def("ee_pos_cost", &R::ee_pos_cost,
             py::arg("q"), py::arg("p_des"), py::arg("W"))
        .def("com_cost", &R::com_cost,
             py::arg("q"), py::arg("p_des"), py::arg("W"))
        .def("momentum_cost", &R::momentum_cost,
             py::arg("q"), py::arg("qd"), py::arg("h_des"), py::arg("W"))
        .def_property_readonly("has_ee_pos_cost_mujoco", &R::has_ee_pos_cost_mujoco)
        .def("ee_pos_cost_mujoco", &R::ee_pos_cost_mujoco,
             py::arg("q"), py::arg("p_des"), py::arg("W"))
        .def_property_readonly("has_com_cost_mujoco", &R::has_com_cost_mujoco)
        .def("com_cost_mujoco", &R::com_cost_mujoco,
             py::arg("q"), py::arg("p_des"), py::arg("W"))
        .def_property_readonly("has_momentum_cost_mujoco", &R::has_momentum_cost_mujoco)
        .def("momentum_cost_mujoco", &R::momentum_cost_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("h_des"), py::arg("W"))
        // ─── centroidal / energy / general-frame kinematics (F2) ───────────
        .def("com", &R::com, py::arg("q"))
        .def("ccrba", &R::ccrba, py::arg("q"), py::arg("qd"))
        .def("energy", &R::energy,
             py::arg("q"), py::arg("qd"), py::arg("gravity") = -9.81)
        .def("generalized_gravity", &R::generalized_gravity,
             py::arg("q"), py::arg("gravity") = -9.81)
        .def_property_readonly("has_generalized_gravity_mujoco", &R::has_generalized_gravity_mujoco)
        .def("generalized_gravity_mujoco", &R::generalized_gravity_mujoco,
             py::arg("q"), py::arg("gravity") = -9.81)
        .def("nonlinear_effects", &R::nonlinear_effects,
             py::arg("q"), py::arg("qd"), py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def_property_readonly("has_nonlinear_effects_mujoco", &R::has_nonlinear_effects_mujoco)
        .def("nonlinear_effects_mujoco", &R::nonlinear_effects_mujoco,
             py::arg("q"), py::arg("qd"), py::arg("gravity") = -9.81, py::arg("f_ext") = py::none())
        .def("frame_jacobian", &R::frame_jacobian,
             py::arg("q"), py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def("frame_jacobian_dot", &R::frame_jacobian_dot,
             py::arg("q"), py::arg("qd"),
             py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def("frame_velocity", &R::frame_velocity,
             py::arg("q"), py::arg("qd"),
             py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def("frame_acceleration", &R::frame_acceleration,
             py::arg("q"), py::arg("qd"), py::arg("qdd"),
             py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def("frame_velocity_gradient", &R::frame_velocity_gradient,
             py::arg("q"), py::arg("qd"),
             py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def("frame_acceleration_gradient", &R::frame_acceleration_gradient,
             py::arg("q"), py::arg("qd"), py::arg("qdd"),
             py::arg("target_jid") = -1, py::arg("reference_frame") = -1)
        .def("osc_inertia", &R::osc_inertia, py::arg("q"))
        .def("end_effector_pose_runtime", &R::end_effector_pose_runtime,
             py::arg("q"), py::arg("target_jid") = -1,
             py::arg("offset") = py::array_t<float>())
        .def("end_effector_pose_gradient_runtime", &R::end_effector_pose_gradient_runtime,
             py::arg("q"), py::arg("target_jid") = -1,
             py::arg("offset") = py::array_t<float>())
        .def_property_readonly("has_xfrc_to_link_wrench", &R::has_xfrc_to_link_wrench)
        .def("xfrc_to_link_wrench", &R::xfrc_to_link_wrench,
             py::arg("q"), py::arg("xfrc"))
        .def_property_readonly("has_world_wrench_gradient", &R::has_world_wrench_gradient)
        .def("world_wrench_gradient", &R::world_wrench_gradient,
             py::arg("q"), py::arg("xfrc"))
        .def_property_readonly("has_world_wrench_hessian", &R::has_world_wrench_hessian)
        .def("world_wrench_hessian", &R::world_wrench_hessian,
             py::arg("q"), py::arg("xfrc"))
        .def_property_readonly("has_world_wrench_jacobian", &R::has_world_wrench_jacobian)
        .def("world_wrench_jacobian", &R::world_wrench_jacobian,
             py::arg("q"), py::arg("point") = py::none())
        .def("world_wrench_gradient_point", &R::world_wrench_gradient_point,
             py::arg("q"), py::arg("xfrc"), py::arg("point") = py::none())
        .def("world_wrench_hessian_point", &R::world_wrench_hessian_point,
             py::arg("q"), py::arg("xfrc"), py::arg("point") = py::none())
        .def_property_readonly("has_integrator_world_wrench", &R::has_integrator_world_wrench)
        .def("integrator_world_wrench", &R::integrator_world_wrench,
             py::arg("q"), py::arg("qd"), py::arg("u"), py::arg("dt"), py::arg("it"),
             py::arg("gravity"), py::arg("xfrc"))
        .def_property_readonly("has_tool_fext", &R::has_tool_fext)
        .def("tool_fext", &R::tool_fext,
             py::arg("q"), py::arg("wrench"), py::arg("jid"), py::arg("rc"))
        .def_property_readonly("has_contact_fext", &R::has_contact_fext)
        .def_property_readonly("num_contact_frames", &R::num_contact_frames)
        .def("contact_fext", &R::contact_fext,
             py::arg("q"), py::arg("f_c"))
        .def_property_readonly("has_end_effector_pose_runtime_mujoco", &R::has_end_effector_pose_runtime_mujoco)
        .def("end_effector_pose_runtime_mujoco", &R::end_effector_pose_runtime_mujoco,
             py::arg("q"), py::arg("target_jid") = -1,
             py::arg("offset") = py::array_t<float>())
        .def_property_readonly("has_end_effector_pose_gradient_runtime_mujoco", &R::has_end_effector_pose_gradient_runtime_mujoco)
        .def("end_effector_pose_gradient_runtime_mujoco", &R::end_effector_pose_gradient_runtime_mujoco,
             py::arg("q"), py::arg("target_jid") = -1,
             py::arg("offset") = py::array_t<float>())
        .def("coriolis_matrix", &R::coriolis_matrix,
             py::arg("q"), py::arg("qd"))
        .def("kinetic_energy_regressor", &R::kinetic_energy_regressor,
             py::arg("q"), py::arg("qd"))
        .def("potential_energy_regressor", &R::potential_energy_regressor,
             py::arg("q"), py::arg("gravity") = -9.81)
        .def("dccrba", &R::dccrba, py::arg("q"))
        .def_property_readonly("has_dccrba_mujoco", &R::has_dccrba_mujoco)
        .def("dccrba_mujoco", &R::dccrba_mujoco, py::arg("q"))
        .def("cmm_time_variation", &R::cmm_time_variation,
             py::arg("q"), py::arg("qd"))
        .def_property_readonly("has_cmm_time_variation_mujoco", &R::has_cmm_time_variation_mujoco)
        .def("cmm_time_variation_mujoco", &R::cmm_time_variation_mujoco,
             py::arg("q"), py::arg("qd"))
        .def("set_inertia_params", &R::set_inertia_params,
             py::arg("params"),
             "Update the device-resident mutable inertia table. "
             "params is a flat (10*num_joints,) array, bodies 1..N, each a length-10 "
             "[m, h(3), I_O(6)] vector. Only available on a .so built with "
             "runtime_inertia=True; raises otherwise.")
        .def("set_transform_params", &R::set_transform_params,
             py::arg("params"),
             "Update the device-resident mutable joint-origin transform table "
             "(runtime_transform). params is a flat (6*num_joints,) array, joints "
             "0..NB-1, each a [x,y,z,roll,pitch,yaw] raw URDF <origin> vector. Only "
             "available on a .so built with runtime_transform=True; raises otherwise.")
        .def("set_joint_dynamics_params", &R::set_joint_dynamics_params,
             py::arg("params"),
             "Update the device-resident mutable damping/friction table (C5 "
             "runtime_joint_dynamics). params is a flat (2*num_vel,) array = "
             "[damping(nv) || friction(nv)], v-slot indexed (alpha-folded), or "
             "(3*num_vel,) with a trailing friction_width(nv) row on a tanh friction build. "
             "Only available on a .so built with runtime_joint_dynamics=True; raises otherwise.")
        .def("get_armature_params", &R::get_armature_params,
             "Read a copy of the current context's native armature table.")
        .def("set_armature_params", &R::set_armature_params,
             py::arg("params"),
             "Update the device-resident mutable rotor-armature table (runtime_armature). "
             "params is a flat (num_vel,) array in the reduced coordinates; the floating "
             "root's six slots and spherical blocks must be zero. Only available on a .so "
             "built with runtime_armature=True; raises otherwise.");
}


PYBIND11_MODULE(_core, m) {
    m.doc() = "grid-rbd internal: pybind11 Runner that dlopens a per-robot "
              "compiled .so and dispatches numpy calls through its C ABI. "
              "Runner = fp32 buffers; RunnerF64 = fp64 buffers (loads a "
              ".so built with -DGRID_WRAPPER_T_DOUBLE).";
    register_runner<float>(m, "Runner");
    register_runner<double>(m, "RunnerF64");
}
