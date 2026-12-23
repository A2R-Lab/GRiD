from grid_codegen.helpers._call_arguments import call_arguments, ordered_arguments
import numpy as np
from ._gpu_err import legacy_wrapper_lines
import sympy as sp
from ._expr_printer import expr_T

def gen_get_XI_size(self, include_base_inertia = False, include_homogenous_transforms = False):
    n = self.robot.get_num_joints()
    Xhom_size, dXhom_size, d2Xhom_size = self.gen_get_Xhom_size()
    base_size = 36*2*n + (36 if include_base_inertia else 0)
    return base_size + (Xhom_size + dXhom_size + d2Xhom_size if include_homogenous_transforms else 0)

def gen_get_Xhom_size(self):
    n = self.robot.get_num_pos()
    NJ = self.robot.get_num_joints()
    nfj = self.robot.get_num_fixed_joints() if self.include_fixed_kinematic_targets else 0
    Xhom_size = 16*(NJ+nfj) # one homogeneous transform per joint plus optional fixed kinematic targets
    # The fixed-base dXhom/d2Xhom are stored PER-BODY (one 4x4 per joint id):
    # both gen_init_XImats (host) and gen_load_update_XImats_helpers (device)
    # write len(get_d2Xmats_hom_ordered_by_id()) == NUM_BODIES matrices. Budget
    # by NUM_BODIES so a mimic robot (NB > nq) doesn't overflow h_XImats. For
    # non-mimic robots NB == nq, so this is byte-identical to the legacy 16*n.
    NB = self.robot.get_num_bodies()
    body_count = NB if not self.robot.floating_base else n
    # dXhom is written PER-Q-SLOT by _global_hom_derivative_matrices_by_q (n =
    # num_pos entries). For every non-spherical robot n <= body_count (mimic:
    # NB > nq; plain: NB == nq; floating: body_count == n), so max() is
    # byte-identical there. A fixed-base robot with a SPHERICAL joint has
    # nq > NB (the 4-wide quaternion block), so budget by n to keep the
    # per-q writers in bounds.
    dXhom_size = 16*max(body_count, n) # kinematic targets are fixed so don't include (gradient is 0)
    d2Xhom_size = 16*(n*n if self.robot.floating_base else NB) # floating root has dense local quaternion second derivatives
    return Xhom_size, dXhom_size, d2Xhom_size

def _qinds_to_list(self, inds):
    if isinstance(inds, (list, tuple, np.ndarray)):
        return list(inds)
    return [inds]

def _global_hom_derivative_matrices_by_q(self):
    n = self.robot.get_num_pos()
    mats = [sp.zeros(4, 4) for _ in range(n)]
    owners = [None for _ in range(n)]
    for jid in range(self.robot.get_num_joints()):
        if self._alpha_for_jid(jid) == 0.0:
            continue  # A constant body's dense placeholder owns no q slot.
        qinds = _qinds_to_list(self, self.robot.get_joint_index_q(jid))
        for local_ind, qind in enumerate(qinds):
            mats[qind] = self.robot.get_dXmat_hom_local_by_id(jid, local_ind)
            owners[qind] = jid
    return mats, owners

def _global_hom_second_derivative_matrices(self):
    n = self.robot.get_num_pos()
    if not self.robot.floating_base:
        # mats has one entry per JOINT (length NJ); owners maps each entry to
        # its joint's q-index. NJ != n_pos when fixed sub-joints are present
        # (e.g. h1_2 has 51 joints but 39 DoF positions); the prior `list(
        # range(n))` form length-mismatched, raising IndexError on the
        # zero-d2Xhom fixed-joint entries. The None sentinel for non-DoF
        # joints is handled by the consumer's `owner_jid if owner_jid is not
        # None else ind` fallback (the d2Xhom for fixed joints is the zero
        # matrix, so the inner code is dead anyway — owner is unread).
        mats = self.robot.get_d2Xmats_hom_ordered_by_id()
        owners = [None] * len(mats)
        for jid in range(self.robot.get_num_joints()):
            qinds = _qinds_to_list(self, self.robot.get_joint_index_q(jid))
            if qinds:
                # owners must be JOINT ids: the consumer feeds them to
                # replace_hom_config_symbols, which calls joint_is_spherical(ind)
                # / get_joint_index_q(ind) / the mimic s_temp[ind] fold — all
                # jid-indexed. The previous qinds[0] was only correct where
                # qind == jid (every plain fixed-base robot -> byte-identical);
                # on a spherical (nq > NJ) or mimic (NJ > nq) model it routed
                # the wrong joint's q substitution into the (unused-at-runtime)
                # d2Xhom loader table.
                owners[jid] = jid
        return mats, owners

    mats = [sp.zeros(4, 4) for _ in range(n*n)]
    owners = [None for _ in range(n*n)]
    for jid in range(self.robot.get_num_joints()):
        if self._alpha_for_jid(jid) == 0.0:
            continue  # Do not overwrite another joint's quaternion/q block.
        qinds = _qinds_to_list(self, self.robot.get_joint_index_q(jid))
        for local_i, qind_i in enumerate(qinds):
            for local_j, qind_j in enumerate(qinds):
                pair_ind = qind_i*n + qind_j
                mats[pair_ind] = self.robot.get_d2Xmat_hom_local_by_id(jid, local_i, local_j)
                owners[pair_ind] = jid
    return mats, owners

def custom_is_constant(self, val):
    # Memoize per codegen instance. sympy `is_constant()` is expensive (it
    # runs simplify → cancel → factor_terms internally) and gets called on
    # every cell of every Xmat / Xhom / dXhom / d2Xhom matrix — many cells
    # are duplicate expressions (literal 0, 1, sin(q_k), etc.) so caching
    # collapses tens of thousands of calls to a few hundred unique ones.
    # On g1_floating: dropped ~22min codegen by ~Nx (see Phase 7a profile).
    if not hasattr(val, 'is_constant'):
        return isinstance(val, (int, float, complex, np.number))
    cache = getattr(self, '_is_constant_cache', None)
    if cache is None:
        cache = {}
        self._is_constant_cache = cache
    try:
        if val in cache:
            return cache[val]
        # Fast refutation (hygiene 10, 2026-09-24): sympy's is_constant() falls into
        # simplify() on the floating-base quaternion cells (rational functions of
        # q1..q4_fb, ~0.2 s EACH, 195 of them on g1 = 23 of the remaining 25 s of a
        # g1 generation). An expression whose value differs at two fixed real points
        # is provably not constant, and that is exactly the answer is_constant()
        # returns for it — so only the "looks constant numerically" cases (a few
        # hundred, e.g. sin²+cos²) still pay for the symbolic proof. Byte-identical.
        result = False if _varies_numerically(val) else val.is_constant()
        cache[val] = result
        return result
    except TypeError:
        # Unhashable expression — fall back to uncached call.
        return val.is_constant()


def _varies_numerically(val):
    """True only when `val` provably is NOT constant: two fixed pseudo-random real
    substitutions (away from zero, so quaternion-norm denominators stay regular)
    give different finite values. False means "undecided" — defer to sympy."""
    symbols = getattr(val, "free_symbols", None)
    if not symbols:
        return False
    import math, random
    rng = random.Random(0x5EED)
    values = []
    for _ in range(2):
        point = {s: rng.uniform(0.3, 1.7) for s in sorted(symbols, key=str)}
        try:
            v = complex(val.subs(point).evalf())
        except Exception:
            return False
        if not (math.isfinite(v.real) and math.isfinite(v.imag)):
            return False
        values.append(v)
    return abs(values[0] - values[1]) > 1e-6 * (1.0 + abs(values[0]) + abs(values[1]))


def gen_checked_table_tail(self, h_name, d_name, size_expr, ctype, host_freed=True, *, wait_before_publish=False):
    """Tail of a `*_checked` table initializer: guarded cudaMalloc + cudaMemcpy
    of `h_name` (size_expr elements of ctype) into a fresh device buffer; on
    any failure every resource acquired by THIS call is released and the
    failed operation is recorded; `*out` is published on success only."""
    # memory_plan reads the same size expression that the allocation below uses.
    self.table_sizes = {**getattr(self, "table_sizes", {}), d_name: size_expr + "*sizeof(" + ctype + ")"}
    free_h = ("free(" + h_name + "); ") if host_freed else ""
    self.gen_add_code_lines([
        ctype + " *" + d_name + " = nullptr;",
        "cudaError_t _e = GRID_CUDA_CALL(cudaMalloc((void**)&" + d_name + "," + self.table_sizes[d_name] + "));",
        "if (_e != cudaSuccess) { " + free_h + "return grid_fail(failed_op, \"cudaMalloc(" + d_name + ")\", _e); }",
        "_e = GRID_CUDA_CALL(cudaMemcpy(" + d_name + "," + h_name + "," + size_expr + "*sizeof(" + ctype + "),cudaMemcpyHostToDevice));",
        free_h.strip() if free_h else "",
        "if (_e != cudaSuccess) { grid_cleanup_free(" + d_name + ", \"cudaFree(" + d_name + ")\", nullptr, nullptr); return grid_fail(failed_op, \"cudaMemcpy(" + d_name + ")\", _e); }",
    ])
    if wait_before_publish:
        self.gen_add_code_lines([
            "_e = GRID_CUDA_CALL(cudaStreamSynchronize(0));",
            f'if (_e != cudaSuccess) {{ grid_cleanup_free({d_name}, "cudaFree({d_name})", nullptr, nullptr); return grid_fail(failed_op, "cudaStreamSynchronize({d_name})", _e); }}',
        ])
    self.gen_add_code_lines([
        "*out = " + d_name + ";",
        "return cudaSuccess;",
    ])
    self.gen_add_end_function()


def gen_legacy_init_wrapper(self, name, ctype):
    """`ctype* name()` = the historical spelling: calls `name_checked` and
    applies the legacy policy (fail-fast exit, or sticky first error + nullptr
    return under GRID_GPUERRCHK_NO_EXIT)."""
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line(ctype + "* " + name + "() {", True)
    self.gen_add_code_lines(legacy_wrapper_lines(ctype + " *d = nullptr; const char *op = nullptr;",
                                                 name + "_checked<T>(&d, &op)", ret="d"))
    self.gen_add_end_function()


def gen_checked_host_alloc(self, h_name, size_expr, ctype):
    self.gen_add_code_line("*out = nullptr;")
    self.gen_add_code_line(ctype + " *" + h_name + " = (" + ctype + " *)GRID_HOST_ALLOC(calloc(" + size_expr + ",sizeof(" + ctype + ")));")
    self.gen_add_code_line("if (" + h_name + " == nullptr) { return grid_fail(failed_op, \"calloc(" + h_name + ")\", cudaErrorMemoryAllocation); }")

def gen_init_XImats(self, include_base_inertia = False, include_homogenous_transforms = False):
    # add function description
    if include_base_inertia:
        desc = "Memory order is X[0...N], Ibase, I[0...N]"
    else:
        desc = "Memory order is X[0...N], I[0...N]"
    if include_homogenous_transforms:
        desc += ", Xhom[0...N]"
    self.gen_add_func_doc("Initializes the Xmats and Imats in GPU memory", \
            [desc], \
            [],"A pointer to the XI memory in the GPU")
    # add the function start boilerplate
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("cudaError_t init_XImats_checked(T **out, const char **failed_op = nullptr) {", True)
    # allocate CPU memory (checked; the table is filled below, then copied)
    n = self.robot.get_num_pos()
    XI_size = self.gen_get_XI_size(include_base_inertia,include_homogenous_transforms)
    baseXI_size = self.gen_get_XI_size(include_base_inertia,include_homogenous_transforms = False) #just base XI_size to know where Xhom starts in XI (if needed)
    self.gen_checked_host_alloc("h_XImats", str(XI_size), "T")
    # loop through Xmats and add all constant values from the sp matrix (initialize non-constant to 0)
    Xmats = self.robot.get_Xmats_ordered_by_id()
    # The loader evaluates a root translation joint at zero (_root_at_origin), which
    # leaves its whole transform constant and never written at run time, so the
    # table must hold that transform: the cells that vary with the coordinate are
    # baked at zero here too. A zero placeholder there leaves a lower-left block
    # that is no longer -E rx when the joint origin is off its parent's, and the
    # kernels that compose transforms down the tree (second order) read it.
    root_translation_joints = _root_translation_joints(self.robot, len(Xmats))
    for ind in range(len(Xmats)):
        self.gen_add_code_line("// X[" + str(ind) + "]")
        for col in range(6):
            for row in range(6):
                val = Xmats[ind][row,col]
                if ind in root_translation_joints:
                    val = _root_at_origin(val, prismatic=True)
                if not self.custom_is_constant(val): # initialize to 0
                    val = 0
                str_val = expr_T(val)
                cpp_ind = self.gen_static_array_ind_3d(ind,col,row)
                self.gen_add_code_line("h_XImats[" + str(cpp_ind) + "] = static_cast<T>(" + str_val + ");")
    # loop through Imats and add all values (inertias are always constant and stored as np arrays)
    Imats = self.robot.get_Imats_ordered_by_id()
    if not include_base_inertia:
        Imats = Imats[1:]
    mem_offset = len(Xmats)
    for ind in range(len(Imats)):
        if include_base_inertia and ind == 0:
            self.gen_add_code_line("// Base Inertia")
        else:
            self.gen_add_code_line("// I[" + str(ind-int(include_base_inertia)) + "]")
        for col in range(6):
            for row in range(6):
                str_val = str(Imats[ind][row,col])
                cpp_ind = str(self.gen_static_array_ind_3d(ind + mem_offset,col,row))
                self.gen_add_code_line("h_XImats[" + cpp_ind + "] = static_cast<T>(" + str_val + ");")
    # add the X_hom if asked (follow the method from Xmats)
    if (include_homogenous_transforms):
        Xmats_hom = self.robot.get_Xmats_hom_ordered_by_id(include_fixed_joints = self.include_fixed_kinematic_targets)
        generated_algorithms = getattr(self, "generated_algorithms", set())
        include_hom_gradients = ("end_effector_pose_gradient" in generated_algorithms) or ("end_effector_pose_hessian" in generated_algorithms)
        include_hom_hessians = "end_effector_pose_hessian" in generated_algorithms
        dXmats_hom, _ = _global_hom_derivative_matrices_by_q(self) if include_hom_gradients else ([], [])
        d2Xmats_hom, _ = _global_hom_second_derivative_matrices(self) if include_hom_hessians else ([], [])
        Xhom_size, dXhom_size, d2Xhom_size = self.gen_get_Xhom_size()
        for ind in range(len(Xmats_hom)):
            self.gen_add_code_line("// Xhom[" + str(ind) + "]")
            for col in range(4):
                for row in range(4):
                    val = Xmats_hom[ind][row,col]
                    if not self.custom_is_constant(val): # initialize to 0
                        val = 0
                    str_val = expr_T(val)
                    cpp_ind = baseXI_size + self.gen_static_array_ind_3d(ind,col,row,ind_stride=16,col_stride=4)
                    self.gen_add_code_line("h_XImats[" + str(cpp_ind) + "] = static_cast<T>(" + str_val + ");")
        # and the gradients
        if include_hom_gradients:
            for ind in range(len(dXmats_hom)):
                self.gen_add_code_line("// dXhom[" + str(ind) + "]")
                for col in range(4):
                    for row in range(4):
                        val = dXmats_hom[ind][row,col]
                        if not self.custom_is_constant(val): # initialize to 0
                            val = 0
                        str_val = expr_T(val)
                        cpp_ind = baseXI_size + Xhom_size + self.gen_static_array_ind_3d(ind,col,row,ind_stride=16,col_stride=4)
                        self.gen_add_code_line("h_XImats[" + str(cpp_ind) + "] = static_cast<T>(" + str_val + ");")
        # and the 2nd derivatives
        if include_hom_hessians:
            for ind in range(len(d2Xmats_hom)):
                self.gen_add_code_line("// d2Xhom[" + str(ind) + "]")
                for col in range(4):
                    for row in range(4):
                        val = d2Xmats_hom[ind][row,col]
                        if not self.custom_is_constant(val): # initialize to 0
                            val = 0
                        str_val = expr_T(val)
                        cpp_ind = baseXI_size + Xhom_size + dXhom_size + self.gen_static_array_ind_3d(ind,col,row,ind_stride=16,col_stride=4)
                        self.gen_add_code_line("h_XImats[" + str(cpp_ind) + "] = static_cast<T>(" + str_val + ");")
    # guarded device alloc + copy, free CPU memory, publish on success only
    self.gen_checked_table_tail("h_XImats", "d_XImats", str(XI_size), "T")
    self.gen_legacy_init_wrapper("init_XImats", "T")

def gen_get_inertia_params_size(self, include_base_inertia = False):
    # 10 standard inertial parameters per body, body-indexed, mirroring the
    # I-region layout of gen_init_XImats: bodies 1..N by default (Imats[1:]),
    # or all N+1 bodies when include_base_inertia.
    n = self.robot.get_num_joints()
    return 10 * (n + (1 if include_base_inertia else 0))

def gen_init_inertia_params(self, include_base_inertia = False):
    # D.4 / Phase 5: host-side init of the flag-gated mutable inertia table.
    # Fills d_inertia_params from the SAME URDF (frozen regressor basis), so
    # init_robotModel reproduces the baked answer until set_inertia_params is
    # called. Layout mirrors the I-region of gen_init_XImats exactly: bodies
    # 1..N by default (the base inertia is dropped just like Imats[1:]).
    self.gen_add_func_doc("Initializes the mutable inertia parameter table in GPU memory",
            ["Memory order is pi[0...N-1], each pi_i = [m, h(3)=m*c, I_O(6)=[Ixx,Ixy,Ixz,Iyy,Iyz,Izz]]"],
            [], "A pointer to the inertia-params memory in the GPU")
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("cudaError_t init_inertia_params_checked(T **out, const char **failed_op = nullptr) {", True)
    size = self.gen_get_inertia_params_size(include_base_inertia)
    self.gen_checked_host_alloc("h_inertia_params", str(size), "T")
    params = self.robot.get_inertia_params_ordered_by_id()
    if not include_base_inertia:
        params = params[1:]
    for ind in range(len(params)):
        self.gen_add_code_line("// pi[" + str(ind) + "]")
        for k in range(10):
            self.gen_add_code_line("h_inertia_params[" + str(10*ind + k) + "] = static_cast<T>(" + str(params[ind][k]) + ");")
    self.gen_checked_table_tail("h_inertia_params", "d_inertia_params", str(size), "T")
    self.gen_legacy_init_wrapper("init_inertia_params", "T")

def gen_set_inertia_params(self, include_base_inertia = False):
    # D.4 / Phase 5: public mutator. Thin cudaMemcpy of the 10*NB (or 10*(NB+1))
    # param table into d_inertia_params. The sysID / domain-randomization /
    # payload entry point. h_params must be in the frozen regressor basis
    # (see Robot.get_inertia_params), body-indexed, bodies 1..N (or 0..N when
    # include_base_inertia).
    size = self.gen_get_inertia_params_size(include_base_inertia)
    self.gen_add_func_doc("Updates the mutable inertia parameter table on the GPU at runtime (no recompile)",
            ["h_params is the host array of " + str(size) + " floats, body-indexed 10-vectors [m, h(3), I_O(6)]"],
            [], None)
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("void set_inertia_params(robotModel<T> *d_robotModel, const T *h_params) {", True)
    # d_inertia_params is an inner pointer inside the device-resident struct; read
    # it back to host so we can memcpy into the buffer it points at.
    self.gen_add_code_line("robotModel<T> h_robotModel;")
    self.gen_add_code_line("gpuErrchk(cudaMemcpy(&h_robotModel,d_robotModel,sizeof(robotModel<T>),cudaMemcpyDeviceToHost));")
    self.gen_add_code_line("gpuErrchk(cudaMemcpy(h_robotModel.d_inertia_params,h_params," + str(size) + "*sizeof(T),cudaMemcpyHostToDevice));")
    self.gen_add_code_line("gpuErrchk(cudaStreamSynchronize(0));")
    self.gen_add_end_function()

def gen_get_transform_params_size(self):
    # runtime_transform: 6 raw URDF origin scalars [x,y,z,roll,pitch,yaw] per
    # JOINT (joint-indexed, ALL joints), mirroring the X-region body order.
    return 6 * self.robot.get_num_joints()

def gen_init_transform_params(self):
    # runtime_transform (mirror of gen_init_inertia_params): host-side init of
    # the flag-gated mutable origin-param table. Fills d_transform_params from
    # the SAME URDF (frozen [x,y,z,r,p,y] basis) so init_robotModel reproduces
    # the baked Xfixed bit-for-bit until set_transform_params is called.
    self.gen_add_func_doc("Initializes the mutable joint-origin transform parameter table in GPU memory",
            ["Memory order is op[0...NB-1], each op_i = [x, y, z, roll, pitch, yaw] (raw URDF <origin>)"],
            [], "A pointer to the transform-params memory in the GPU")
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("cudaError_t init_transform_params_checked(T **out, const char **failed_op = nullptr) {", True)
    size = self.gen_get_transform_params_size()
    self.gen_checked_host_alloc("h_transform_params", str(size), "T")
    params = self.robot.get_origin_params_ordered_by_id()
    for ind in range(len(params)):
        self.gen_add_code_line("// op[" + str(ind) + "]")
        for k in range(6):
            self.gen_add_code_line("h_transform_params[" + str(6*ind + k) + "] = static_cast<T>(" + repr(float(params[ind][k])) + ");")
    self.gen_checked_table_tail("h_transform_params", "d_transform_params", str(size), "T")
    self.gen_legacy_init_wrapper("init_transform_params", "T")

def gen_set_transform_params(self):
    # runtime_transform (mirror of gen_set_inertia_params): public mutator. Thin
    # cudaMemcpy of the 6*NB origin table into d_transform_params. h_params must
    # be joint-indexed 6-vectors [x,y,z,roll,pitch,yaw] (raw URDF origin basis).
    size = self.gen_get_transform_params_size()
    self.gen_add_func_doc("Updates the mutable joint-origin transform table on the GPU at runtime (no recompile)",
            ["h_params is the host array of " + str(size) + " floats, joint-indexed 6-vectors [x,y,z,roll,pitch,yaw]"],
            [], None)
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("void set_transform_params(robotModel<T> *d_robotModel, const T *h_params) {", True)
    self.gen_add_code_line("robotModel<T> h_robotModel;")
    self.gen_add_code_line("gpuErrchk(cudaMemcpy(&h_robotModel,d_robotModel,sizeof(robotModel<T>),cudaMemcpyDeviceToHost));")
    self.gen_add_code_line("gpuErrchk(cudaMemcpy(h_robotModel.d_transform_params,h_params," + str(size) + "*sizeof(T),cudaMemcpyHostToDevice));")
    self.gen_add_code_line("gpuErrchk(cudaStreamSynchronize(0));")
    self.gen_add_end_function()

def _joint_dynamics_folded_by_vslot(self):
    """runtime_joint_dynamics: the SINGLE source of truth for the alpha-FOLDED
    per-v-slot damping/friction table (length nv each).

    Reuses the EXACT jid->v-slot fold the baked bias emitters use
    (gen_inverse_dynamics_joint_dynamics_bias / _idg_damping_diag_cpp): iterate
    joints, skip the floating root, map jid->v-slot via _v_slot_cpp /
    get_joint_index_v, and ACCUMULATE alpha^2*b / |alpha|*fr into the shared
    slot (the congruence G^T B G of the follower's own damping, and the
    follower's Coulomb torque alpha*f*sign(alpha*qd_l); user ruling 2026-11-03)
    so several mimic joints feeding one reduced coordinate fold to a single
    fused coefficient. A polynomial follower has no constant fold, so a robot
    with a damped or frictional polynomial follower refuses the runtime table
    (its baked bias evaluates alpha(q) in the kernel instead). Returning the folded vectors here (rather than re-deriving the
    fold in init_joint_dynamics_params, _compile meta, and the bias read) keeps
    the device-table init, the persisted meta, and the bias reads agreeing BY
    CONSTRUCTION — the bit-identity invariant in C5 plan §3.4.

    Returns (damping_by_vslot, friction_by_vslot): two length-nv python float
    lists, v-slot indexed (slot k == s_qd[k]/s_c[k]). Zero in every slot the
    URDF leaves undamped (incl. the floating root's slots 0..5).
    """
    nv = self.robot.get_num_vel()
    b_vslot  = [0.0] * nv
    f_vslot  = [0.0] * nv
    if not getattr(self, "USE_JOINT_DYNAMICS", False):
        # The URDF values are applied only with USE_JOINT_DYNAMICS. Without it the
        # table starts at zero: the build has no joint dynamics until the setter is
        # called, and what the handle reports is what the kernels apply.
        return b_vslot, f_vslot
    HAS_DAMP = self.robot.robot_has_joint_damping()
    HAS_FRIC = self.robot.robot_has_joint_friction()
    HAS_MIMIC = self.robot_has_mimic_joints()
    fb = self.robot.floating_base
    for jid in range(self.robot.get_num_joints()):
        if fb and jid == 0:
            continue  # floating root carries no damping/friction
        b  = float(self.robot.get_damping_by_id(jid))  if HAS_DAMP else 0.0
        fr = float(self.robot.get_friction_by_id(jid)) if HAS_FRIC else 0.0
        if b == 0.0 and fr == 0.0:
            continue
        if HAS_MIMIC:
            if self._alpha_is_variable(jid):
                raise NotImplementedError(
                    "runtime_joint_dynamics: joint " + str(self.robot.get_joint_by_id(jid).get_name())
                    + " is a polynomial follower with damping or friction; its fold multiplier varies "
                    "with the leader, so no per-slot table entry exists (bake the joint dynamics instead)")
            vs = self._v_slot_cpp(jid)
            alpha = float(self._alpha_for_jid(jid))
        else:
            vs = self.robot.get_joint_index_v(jid)
            alpha = 1.0
        b_fold, f_fold = _jd_alpha_fold(alpha, b, fr)
        b_vslot[vs] += b_fold
        f_vslot[vs] += f_fold
    return b_vslot, f_vslot


def _jd_alpha_fold(alpha, b, fr):
    """The reduced-coordinate coefficients of a joint's damping b and Coulomb
    friction fr when the joint's velocity is alpha times the reduced slot's:
    (alpha^2 b, |alpha| fr). The follower's torque b*qd_f + fr*sign(qd_f) with
    qd_f = alpha qd_l projects onto the leader through alpha, which gives
    alpha^2 b qd_l + |alpha| fr sign(qd_l) (the sign of alpha cancels in the
    Coulomb term). Under the tanh model the smoothing width belongs to the
    reduced slot, so the shape stays tanh(qd_l / w). Dissipation is then
    non-negative for every sign of alpha (user ruling 2026-11-03; the earlier
    single-alpha fold injected energy on a negative ratio)."""
    return alpha * alpha * b, abs(alpha) * fr

def gen_get_joint_dynamics_params_size(self):
    # runtime_joint_dynamics: nv damping + nv friction = 2*nv scalars, v-slot
    # indexed (damping in [0,nv), friction in [nv,2nv)). Damping/friction are
    # pure per-DOF scalars (NOT in any sparsity pattern), so this is the
    # simplest of the three runtime tables. Under the tanh friction model a
    # third row holds the per-slot width w (in [2nv,3nv)).
    rows = 3 if self._jd_tanh_active() else 2
    return rows * self.robot.get_num_vel()

def gen_init_joint_dynamics_params(self):
    # runtime_joint_dynamics (mirror of gen_init_inertia_params): host-side init
    # of the flag-gated mutable [damping||friction] table. Fills
    # d_joint_dynamics_params from the SAME URDF (the alpha-FOLDED per-v-slot
    # coefficient, _joint_dynamics_folded_by_vslot) so init_robotModel reproduces
    # the baked bias BIT-FOR-BIT until set_joint_dynamics_params is called. Unlike
    # runtime_transform there is no on-device sin/cos rebuild and no sparsity
    # change, so the runtime path is bit-identical (not merely float-identical).
    self.gen_add_func_doc("Initializes the mutable joint-dynamics (damping/friction) table in GPU memory",
            ["Memory order is jd[0..nv-1]=damping[v], jd[nv..2nv-1]=friction[v] (v-slot indexed, alpha-folded)"],
            [], "A pointer to the joint-dynamics-params memory in the GPU")
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("cudaError_t init_joint_dynamics_params_checked(T **out, const char **failed_op = nullptr) {", True)
    nv   = self.robot.get_num_vel()
    size = self.gen_get_joint_dynamics_params_size()
    self.gen_checked_host_alloc("h_joint_dynamics_params", str(size), "T")
    b_vslot, f_vslot = self._joint_dynamics_folded_by_vslot()
    for vs in range(nv):
        b = b_vslot[vs]; fr = f_vslot[vs]
        if b == 0.0 and fr == 0.0:
            continue  # leave calloc'd zero (incl. the floating root's slots 0..5)
        self.gen_add_code_line("// v-slot " + str(vs))
        if b != 0.0:
            self.gen_add_code_line("h_joint_dynamics_params[" + str(vs) + "] = static_cast<T>(" + repr(float(b)) + ");")
        if fr != 0.0:
            self.gen_add_code_line("h_joint_dynamics_params[" + str(nv + vs) + "] = static_cast<T>(" + repr(float(fr)) + ");")
    if self._jd_tanh_active():
        # tanh friction: the third row is the per-slot width w (always positive,
        # written for every slot so a later friction poke on a slot the URDF left
        # friction-free still has a valid width).
        self.gen_add_code_line("// tanh friction width per v-slot")
        for vs, w in enumerate(self.get_friction_width_baked()):
            self.gen_add_code_line("h_joint_dynamics_params[" + str(2 * nv + vs) + "] = static_cast<T>(" + repr(float(w)) + ");")
    self.gen_checked_table_tail("h_joint_dynamics_params", "d_joint_dynamics_params", str(size), "T")
    self.gen_legacy_init_wrapper("init_joint_dynamics_params", "T")

def gen_get_armature_params_size(self):
    # runtime_armature: one scalar per v-slot (the floating root's and spherical
    # blocks' entries exist for indexing and stay zero).
    return self.robot.get_num_vel()

def gen_init_armature_params(self):
    # Every new model uses the immutable artifact initializer, never live state.
    initial = "artifact initializer" if any(self.initial_armature) else "all zero"
    self.gen_add_func_doc("Initializes the mutable rotor-armature table in GPU memory (" + initial + ")",
            ["Memory order is armature[0..nv-1], v-slot indexed (reduced coordinates); floating-root and spherical slots stay zero"],
            [], "A pointer to the armature-params memory in the GPU")
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("cudaError_t init_armature_params_checked(T **out, const char **failed_op = nullptr) {", True)
    size = self.gen_get_armature_params_size()
    self.gen_checked_host_alloc("h_armature_params", str(size), "T")
    for slot, value in enumerate(self.initial_armature):
        if value != 0:
            self.gen_add_code_line(f"h_armature_params[{slot}] = static_cast<T>({value!r});")
    self.gen_checked_table_tail("h_armature_params", "d_armature_params", str(size), "T")
    self.gen_legacy_init_wrapper("init_armature_params", "T")

def gen_set_armature_params(self):
    # Native consumers and Python use the same validation and checked copies.
    # Native callers must quiesce prior readers. The setter completes its own write.
    size = self.gen_get_armature_params_size()
    allowed = " || ".join(f"i == {slot}" for slot in self._armature_vslots()) or "false"
    self.gen_add_code_line("// Host-only validation. Reject before changing device bytes or model epochs.")
    self.gen_add_code_line("template <typename T> __host__")
    self.gen_add_code_line("cudaError_t validate_armature_params(const T *h_params, size_t count) {", True)
    self.gen_add_code_lines([
        f"if (count != {size} || (count && !h_params)) return cudaErrorInvalidValue;",
        "for (size_t i = 0; i < count; ++i) {",
        "    if (!isfinite(h_params[i]) || h_params[i] < T(0)) return cudaErrorInvalidValue;",
        "    if (h_params[i] != T(0) && !std::isnormal(h_params[i])) return cudaErrorInvalidValue;",
        f"    if (!({allowed}) && h_params[i] != T(0)) return cudaErrorInvalidValue;",
        "}",
        "return cudaSuccess;",
    ])
    self.gen_add_end_function()
    self.gen_add_code_line("template <typename T> __host__")
    self.gen_add_code_line("cudaError_t set_armature_params_checked(robotModel<T> *d_robotModel, const T *h_params, size_t count) {", True)
    self.gen_add_code_lines([
        "cudaError_t err = validate_armature_params(h_params, count);",
        "if (err != cudaSuccess) return err;",
        "if (!d_robotModel) return cudaErrorInvalidValue;",
        "if (!count) return cudaSuccess;",
        "robotModel<T> h_robotModel;",
        "err = cudaMemcpy(&h_robotModel, d_robotModel, sizeof(robotModel<T>), cudaMemcpyDeviceToHost);",
        "if (err != cudaSuccess) return err;",
        "err = cudaMemcpy(h_robotModel.d_armature_params, h_params, count*sizeof(T), cudaMemcpyHostToDevice);",
        "if (err != cudaSuccess) { return err; }",
        "return cudaStreamSynchronize(0);",
    ])
    self.gen_add_end_function()
    self.gen_add_code_line("template <typename T> __host__")
    self.gen_add_code_line("cudaError_t get_armature_params_checked(const robotModel<T> *d_robotModel, T *h_params, size_t count) {", True)
    self.gen_add_code_lines([
        f"if (count != {size} || !d_robotModel || (count && !h_params)) return cudaErrorInvalidValue;",
        "if (!count) return cudaSuccess;",
        "robotModel<T> h_robotModel;",
        "cudaError_t err = cudaMemcpy(&h_robotModel, d_robotModel, sizeof(robotModel<T>), cudaMemcpyDeviceToHost);",
        "if (err != cudaSuccess) return err;",
        "return cudaMemcpy(h_params, h_robotModel.d_armature_params, count*sizeof(T), cudaMemcpyDeviceToHost);",
    ])
    self.gen_add_end_function()
    # Keep the existing pointer-only convenience API for C++ callers. Callers
    # with dynamic buffer lengths should use the checked API above.
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("void set_armature_params(robotModel<T> *d_robotModel, const T *h_params) {", True)
    self.gen_add_code_line(f"gpuErrchk(set_armature_params_checked(d_robotModel, h_params, {size}));")
    self.gen_add_end_function()

def gen_set_joint_dynamics_params(self):
    # runtime_joint_dynamics (mirror of gen_set_inertia_params): public mutator.
    # Thin cudaMemcpy of the 2*nv [damping||friction] table into
    # d_joint_dynamics_params. The sysID / domain-randomization entry point for
    # joint dynamics. h_params must be the alpha-FOLDED per-v-slot coefficients
    # (same basis as init_joint_dynamics_params); passing the baked values back
    # reproduces the baked result bit-for-bit.
    size = self.gen_get_joint_dynamics_params_size()
    layout = "[damping(nv) || friction(nv) || friction_width(nv)]" if self._jd_tanh_active() else "[damping(nv) || friction(nv)]"
    self.gen_add_func_doc("Updates the mutable joint-dynamics table on the GPU at runtime (no recompile)",
            ["h_params is the host array of " + str(size) + " floats: " + layout + ", v-slot indexed"],
            [], None)
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("void set_joint_dynamics_params(robotModel<T> *d_robotModel, const T *h_params) {", True)
    # d_joint_dynamics_params is an inner pointer inside the device-resident
    # struct; read it back to host so we can memcpy into the buffer it points at.
    self.gen_add_code_line("robotModel<T> h_robotModel;")
    self.gen_add_code_line("gpuErrchk(cudaMemcpy(&h_robotModel,d_robotModel,sizeof(robotModel<T>),cudaMemcpyDeviceToHost));")
    self.gen_add_code_line("gpuErrchk(cudaMemcpy(h_robotModel.d_joint_dynamics_params,h_params," + str(size) + "*sizeof(T),cudaMemcpyHostToDevice));")
    self.gen_add_code_line("gpuErrchk(cudaStreamSynchronize(0));")
    self.gen_add_end_function()

def _emit_runtime_transform_rebuild(self, n):
    """runtime_transform: rebuild each joint's constant 6x6 Xfixed scratch from
    d_transform_params, once per launch (mirror of _emit_runtime_inertia_rebuild).

    Emitted only inside the `if constexpr (RUNTIME_TRANSFORM)` path. For joint
    `ind` the 6 raw params [x,y,z,r,p,y] recompute Xfixed = rot(E(rpy)) *
    xlt(skew(xyz)) into s_temp[XFIXED_OFF + 36*ind + 6*col + row] (X-region
    col-major 6x6). Xfixed has the block structure
        [[ E,        0 ],
         [ -E*skew(t), E ]]
    so TL==BR==E, TR==0, BL==-E*skew(t). One thread per joint writes its 36
    entries; n is tiny and this runs once per kernel on the cold XImats load.
    The hot loop then loads these xf_* cells instead of inline origin literals,
    so the rebuilt Xfixed (numerically == the baked origin) makes the runtime
    path BIT-IDENTICAL to the baked path until set_transform_params mutates it.
    """
    xoff = _runtime_transform_xfixed_offset(self)
    def off(row, col):
        return 6 * col + row
    self.gen_add_code_line("if constexpr (RUNTIME_TRANSFORM) {", True)
    self.gen_add_sync()
    self.gen_add_parallel_loop("rtj", str(n))
    self.gen_add_code_line("const T *op = &d_robotModel->d_transform_params[6*rtj];")
    self.gen_add_code_line("T tx = op[0]; T ty = op[1]; T tz = op[2];")
    self.gen_add_code_line("T cr = static_cast<T>(cos(op[3])); T sr = static_cast<T>(sin(op[3]));")
    self.gen_add_code_line("T cp = static_cast<T>(cos(op[4])); T sp = static_cast<T>(sin(op[4]));")
    self.gen_add_code_line("T cy = static_cast<T>(cos(op[5])); T sy = static_cast<T>(sin(op[5]));")
    # E = rx(r)*ry(p)*rz(y), GRiD frame-rotation convention (see SpatialAlgebra
    # Rotation.{rx,ry,rz} and the closed form derived from build_fixed_transform).
    E = {
        (0, 0): "cp*cy", (0, 1): "sy*cp", (0, 2): "-sp",
        (1, 0): "sp*sr*cy - sy*cr", (1, 1): "sp*sr*sy + cr*cy", (1, 2): "sr*cp",
        (2, 0): "sp*cr*cy + sr*sy", (2, 1): "sp*sy*cr - sr*cy", (2, 2): "cp*cr",
    }
    for (i, j), e in E.items():
        self.gen_add_code_line("T E" + str(i) + str(j) + " = " + e + ";")
    self.gen_add_code_line("int b = " + str(xoff) + " + 36*rtj;")
    # TL = E (rows 0-2, cols 0-2), BR = E (rows 3-5, cols 3-5)
    for i in range(3):
        for j in range(3):
            self.gen_add_code_line("s_temp[b + " + str(off(i, j)) + "] = E" + str(i) + str(j) + ";")          # TL
            self.gen_add_code_line("s_temp[b + " + str(off(i + 3, j + 3)) + "] = E" + str(i) + str(j) + ";")  # BR
    # TR = 0 (rows 0-2, cols 3-5)
    for i in range(3):
        for j in range(3):
            self.gen_add_code_line("s_temp[b + " + str(off(i, j + 3)) + "] = static_cast<T>(0);")
    # BL = -E*skew(t) (rows 3-5, cols 0-2); skew(t)=[[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]]
    # BL[i,j] = -sum_k E[i,k]*skew[k,j]
    skew = [["0", "-tz", "ty"], ["tz", "0", "-tx"], ["-ty", "tx", "0"]]
    for i in range(3):
        for j in range(3):
            terms = []
            for k in range(3):
                sk = skew[k][j]
                if sk == "0":
                    continue
                terms.append("E" + str(i) + str(k) + "*(" + sk + ")")
            expr = " + ".join(terms) if terms else "static_cast<T>(0)"
            self.gen_add_code_line("s_temp[b + " + str(off(i + 3, j)) + "] = -(" + expr + ");")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_control_flow()

def _runtime_transform_xfixed_offset(self):
    # Base offset into s_temp where the per-joint Xfixed scratch (s_Xfixed)
    # begins, i.e. the size of the existing sin/cos region. Must match the
    # region the non-runtime path uses so the hot-loop sin/cos reads are
    # byte-identical; s_Xfixed is appended AFTER it under runtime_transform.
    if self.robot_has_mimic_joints():
        return 3 * self.robot.get_num_joints()
    return 2 * self.robot.get_num_pos()

_ROOT_POSITION_SYMBOLS = ("x_fb", "y_fb", "z_fb")


def _root_translation_joints(robot, n):
    """Prismatic joints joined to the world through prismatic joints only.

    Such a joint translates its whole subtree without rotating it, so its
    coordinate is a base position in the sense of _root_at_origin. A planar or
    translation root, which the parser emits as a chain of prismatic joints
    followed by the rest of the robot, is the usual case; a robot on a rail at
    the world is another.
    """
    found = set()
    for ind in range(n):
        if getattr(robot.get_joint_by_id(ind), "jtype", None) != "prismatic":
            continue
        parent = robot.get_parent_id(ind)
        if parent == -1 or parent in found:
            found.add(ind)
    return found


def _root_at_origin(val, prismatic=False):
    """A floating root's or a root translation joint's spatial transform with the
    base position set to zero (``prismatic`` selects the joint coordinate).

    Every kernel fed by the 6x6 transforms returns quantities that do not depend
    on where the base is: velocities, forces and their derivatives are expressed
    in body frames (the planar root's linear velocity is a world-frame vector,
    which a translation does not change either). The transform itself carries
    the position in its lower-left block, and kernels that compose it down the
    tree (the second-order derivatives) then work about the world origin, where
    terms of size mass times distance squared cancel. In float32 that
    cancellation costs accuracy with the square of the distance from the origin.
    Evaluating with the position at zero gives the same result in exact
    arithmetic and removes the large terms. The homogeneous transforms, which
    give world positions, and the integrator's position update keep the true
    position.
    """
    if not hasattr(val, "free_symbols"):
        return val
    names = _ROOT_POSITION_SYMBOLS + (("theta",) if prismatic else ())
    position = {s: 0 for s in val.free_symbols if s.name in names}
    return val.subs(position) if position else val


def _config_symbol_subst(self, str_val, ind, spherical):
    """Substitute the configuration symbols of body `ind`'s transform cell string
    (hygiene 11, 2026-09-24: ONE copy of the chain the XImats and XmatsHom loaders
    each carried). Branches, in order: Tier-C spherical (the joint's own 4-wide
    quaternion block); floating base (the
    root's x/y/z + q1..q4 into s_q[0..6]; single-DoF bodies read sin/cos at
    s_temp[ind+6] / s_temp[ind+num_pos+6], or the folded s_q_eff layout
    (NB | sin | cos) when the robot has mimic joints); fixed mimic (the folded
    layout); fixed single-DoF (sin/cos at the joint's OWN q-slot — the §1e q-slot
    rule, so a downstream-of-spherical joint reads the right angle)."""
    if spherical:
        return _xi_spherical_quat_subst(self, str_val, ind)
    if self.robot.floating_base:
        if self.robot_has_mimic_joints():
            NB = self.robot.get_num_joints()
            str_val = str_val.replace("sin(theta)","s_temp[" + str(ind + NB) + "]")
            str_val = str_val.replace("cos(theta)","s_temp[" + str(ind + 2*NB) + "]")
            str_val = str_val.replace("theta","s_temp[" + str(ind) + "]")
        else:
            n_pos = self.robot.get_num_pos()
            # A single-DoF body's q-slot is ind+6 behind a free-flyer root unless a
            # ball joint (four coordinates, one body) precedes it; then read the
            # parser's q-map (the fixed-base branch's rule). ind+6 is kept verbatim
            # for all-cardinal floating robots.
            qslot = ind + 6
            if self.robot.robot_has_spherical():
                qslot = self.robot.get_joint_index_q(ind)
                if isinstance(qslot, (list, tuple)):
                    qslot = qslot[0]
            str_val = str_val.replace("sin(theta)","s_temp[" + str(qslot) + "]")
            str_val = str_val.replace("cos(theta)","s_temp[" + str(qslot + n_pos) + "]")
            str_val = str_val.replace("theta","s_q[" + str(qslot) + "]")
        str_val = str_val.replace("x_fb", "s_q[0]")
        str_val = str_val.replace("y_fb", "s_q[1]")
        str_val = str_val.replace("z_fb", "s_q[2]")
        str_val = str_val.replace("q1_fb", "s_q[3]")
        str_val = str_val.replace("q2_fb", "s_q[4]")
        str_val = str_val.replace("q3_fb", "s_q[5]")
        str_val = str_val.replace("q4_fb", "s_q[6]")
        return str_val
    if self.robot_has_mimic_joints():
        NB = self.robot.get_num_joints()
        str_val = str_val.replace("sin(theta)","s_temp[" + str(ind + NB) + "]")
        str_val = str_val.replace("cos(theta)","s_temp[" + str(ind + 2*NB) + "]")
        return str_val.replace("theta","s_temp[" + str(ind) + "]")
    nq = self.robot.get_num_pos()
    qslot = self.robot.get_joint_index_q(ind)
    if isinstance(qslot, (list, tuple)):
        qslot = qslot[0]
    str_val = str_val.replace("sin(theta)","s_temp[" + str(qslot) + "]")
    str_val = str_val.replace("cos(theta)","s_temp[" + str(qslot + nq) + "]")
    return str_val.replace("theta","s_q[" + str(qslot) + "]")


def gen_load_update_XImats_helpers_temp_mem_size(self):
    # runtime_transform (mirror of runtime_inertia): append a per-joint Xfixed
    # scratch (36*NB floats, X-region 6x6 col-major layout) AFTER the existing
    # sin/cos region. The on-device prologue rebuilds each joint's constant
    # origin transform here once per launch; the hot loop then loads origin
    # coefficients from s_Xfixed instead of inline literals. Gated on the flag so
    # the baked arena/header stays byte-identical.
    if self.robot_has_mimic_joints():
        # Mimic path needs per-BODY scratch: s_q_eff[NB] (the folded angle
        # alpha*q[target]+offset) plus per-body sin/cos (2*NB). Non-mimic
        # robots keep the legacy 2*nq so their arena/header stays byte-identical.
        NB = self.robot.get_num_joints()
        base = 3*NB
    else:
        n = self.robot.get_num_pos()
        base = 2*n
    if getattr(self, "runtime_transform", False):
        base += 36 * self.robot.get_num_joints()
    return base

def gen_load_update_XImats_helpers_function_call(self, updated_var_names = None,
                                                 skip_floating_base_X = False):
    """Emit a call to load_update_XImats_helpers.

    skip_floating_base_X (CRBA-only surgical lever, A.3): when True AND the robot
    has a floating base, the called specialization elides the per-call
    recomputation of the floating root spatial transform X[0] (the heavy
    quaternion->rotation block emitted on the single-thread serial path).
    CRBA never dereferences s_XImats[0..35] (Phase-1 BFS starts at level 1, and
    Phase-2's chain walk only reads X[X_id] for X_id in {jid} ∪ ancestors[:-1]
    — the root 0 only appears as `anc`, never as `X_id`), so the work is dead
    for CRBA. Other algorithms (ID/FD/Minv/ABA/integrator/IDSVA-SO/EE-pose)
    keep the default False — they walk the root X. Has no effect on fixed-base
    robots.
    """
    var_names = call_arguments(
        updated_var_names, "s_XImats", "d_robotModel", "s_q", "s_temp", "s_topology_helpers")
    # D.4 / Phase 5: thread RUNTIME_INERTIA (3rd tparam) through every call-site
    # when self.runtime_inertia. SKIP_FLOATING_BASE_X (2nd tparam) must then be
    # spelled explicitly so the 3rd can be set. Baked default keeps the legacy
    # <T> / <T,true> tparams byte-identical (the 3rd param doesn't exist).
    # runtime_transform threads RUNTIME_TRANSFORM (4th tparam). When set it also
    # forces RUNTIME_INERTIA (3rd) to be spelled (its actual value follows the
    # inertia flag). All explicit-tparam spellings degrade to the legacy
    # <T>/<T,true> when no runtime flag is active (byte-identical baked header).
    skip_val = "true" if (skip_floating_base_X and self.robot.floating_base) else "false"
    runtime_inertia = getattr(self, "runtime_inertia", False)
    runtime_transform = getattr(self, "runtime_transform", False)
    if runtime_transform:
        ri_val = "true" if runtime_inertia else "false"
        tparams = "<T, " + skip_val + ", " + ri_val + ", true>"
    elif runtime_inertia:
        tparams = "<T, " + skip_val + ", true>"
    else:
        tparams = "<T, true>" if (skip_floating_base_X and self.robot.floating_base) else "<T>"
    code_start = "load_update_XImats_helpers" + tparams + "(" + ordered_arguments(var_names, "s_XImats", "s_q") + ", "
    code_end = ordered_arguments(var_names, "d_robotModel", "s_temp") + ");"
    n = self.robot.get_num_pos()
    # Always pass s_topology_helpers (uniform signature; nullptr for serial chains).
    code_start += var_names["s_topology_helpers_name"] + ", "
    self.gen_add_code_line(code_start + code_end)

def _helpers_sincos_temp_floor(self):
    """Floats the XImats / XmatsHom helpers write into s_temp BEFORE any inner
    runs: sin and cos per position (2*num_pos), or the folded per-body table
    (3*NB) on mimic robots — the base of gen_load_update_XImats_helpers_temp_mem_size
    without the runtime_transform band (the band is added separately by
    _resolve_arena_layout, so adding it here would double count and change
    runtime_transform builds byte-for-byte).

    An arena whose inner scratch is smaller than this lets the helper's cos
    block overrun the next region: g1 end_effector_pose (2026-09-25) carved
    s_temp[32] from the inner's 2x16 need while the helper wrote 72 floats,
    so cos(q[k]) and s_topology_helpers[k-32] raced (racecheck: WAW hazards)
    and a topology sentinel landing last read back as a NaN cosine — whole
    NaN pose rows, nondeterministic per block, on every surface. The
    dynamics inners only escaped because their scratch is always larger."""
    if self.robot_has_mimic_joints():
        return 3 * self.robot.get_num_joints()
    return 2 * self.robot.get_num_pos()


def gen_XImats_helpers_temp_shared_memory_code(self, temp_mem_size = 0, include_base_inertia = False,
                                               include_homogenous_transforms = False, extra_t_buffers = None,
                                               tier_workspace_expr = None, arena_base_expr = None):
    """Carve the XImats-domain arena. ``arena_base_expr`` (default None: the
    kernel's own ``extern __shared__`` arena) names a caller pointer to carve
    from instead, for caller-scratch inners callable from another kernel's
    block (the grid_plant raw evaluators). Returns the resolved ArenaLayout so a
    caller can size the arena it must be handed."""
    n = self.robot.get_num_pos()
    XI_size = self.gen_get_XI_size(include_base_inertia,include_homogenous_transforms)
    if extra_t_buffers is None:
        extra_t_buffers = []
    # The helper's sin/cos table must fit whatever the inner asked for — only
    # where a NON-ZERO temp slot is carved from SHARED memory. A zero request
    # (the global-temp spill rungs) or a tier workspace means the slot is a
    # pointer into the per-block global workspace, sized by the descriptor
    # composer (always >= the table); carving a shared region for it pushed
    # the arena past the launch-size macro (2026-09-26: OOB shared writes in
    # the lite/minimal-tier gradient and world-frame Hessian kernels of g1/go2).
    if tier_workspace_expr is None and int(temp_mem_size or 0) > 0:
        temp_mem_size = max(int(temp_mem_size), _helpers_sincos_temp_floor(self))
    # runtime_transform: the XImats helper rebuilds each joint's constant 6x6
    # Xfixed into s_temp at offset _runtime_transform_xfixed_offset (= 2*num_pos
    # non-mimic / 3*NB mimic), occupying 36*NB extra floats. That block is DEAD
    # after the helper returns (the hot loop consumes it to build s_XImats), so
    # the algorithm's inner scratch may reuse [0, inner) afterward. The s_temp
    # region must hold max(inner, xfixed_offset + 36*NB) during the helper. We
    # reserve a purely-additive 36*NB band ON TOP of the algorithm's inner scratch
    # — [inner, inner+36*NB) — which is always >= the helper's xfixed peak because
    # every XImats kernel's inner scratch is >= xfixed_offset (the RNEA/ABA/CRBA
    # inners stash >= 6 floats per body >= 2*num_pos). This matches the per-algo
    # arena t_count reserve (also +36*NB) byte-for-byte so the layout assert and
    # the launched smem agree. Baked path keeps temp_mem_size byte-identical (no
    # growth, no Xfixed block). The Xfixed write at offset 2*num_pos still lands
    # inside [0, inner+36*NB) since inner >= 2*num_pos.
    layout = self._resolve_arena_layout(
        extra_t_buffers, temp_mem_size,
        include_topology_helpers = self.gen_topology_helpers_size() > 0,
        ximat_size = XI_size,
        apply_runtime_transform_band = (getattr(self, "runtime_transform", False) and not include_homogenous_transforms))
    self.gen_declare_shared_arena(layout.t_buffers, layout.temp_mem_size,
                                  include_topology_helpers = (layout.topology_count > 0),
                                  ximat_name = "s_XImats",
                                  ximat_size = layout.ximat_size,
                                  temp_name = "s_temp",
                                  topology_name = "s_topology_helpers",
                                  tier_workspace_expr = tier_workspace_expr,
                                  arena_base_expr = arena_base_expr)
    return layout

def _emit_mimic_q_fold(self):
    """Emit the per-BODY effective-angle q-fold scratch used by every
    mimic-aware transform path. Layout in s_temp:
        [0, NB)   s_q_eff   [NB, 2NB) sin   [2NB, 3NB) cos
    For body `ind` (single-DoF revolute/prismatic) the effective angle is
    s_q_eff[ind] = alpha_ind * s_q[q_slot(ind)] + offset_ind, mirroring
    RBDReference.q_for_joint. A mimic body and its target both evaluate their
    transform at the prescribed scaled+offset coordinate. For NON-mimic bodies
    alpha==1, offset==0, and q_slot(ind) is the body's own dense q-offset
    (== ind on a fixed base, == ind+6 on a floating base), so this reduces to a
    plain copy. The floating root (ind 0, a multi-DoF joint with no `theta`) is
    skipped — its quaternion transform reads the raw s_q[0..6] directly. This
    one emit supports BOTH fixed-base and floating-base mimic models."""
    NB = self.robot.get_num_joints()
    self.gen_add_serial_ops()
    for ind in range(NB):
        qslot = self.robot.get_joint_index_q(ind)
        if isinstance(qslot, (list, tuple)):
            if len(qslot) != 1:
                # Multi-DoF root (floating base): no scalar theta to fold; the
                # quaternion substitution path reads s_q[0..6] directly. Still
                # initialize the scratch slot so a stray read is well-defined.
                self.gen_add_code_line("s_temp[" + str(ind) + "] = static_cast<T>(0);")
                continue
            qslot = qslot[0]
        j = self.robot.get_joint_by_id(ind)
        if getattr(j, "is_mimic", False) and not j.is_linear_coupling():
            self.gen_add_code_line("s_temp[" + str(ind) + "] = " + self._coupling_value_cpp(ind) + ";")
        elif getattr(j, "is_mimic", False):
            mult = j.get_mimic_multiplier()
            off = j.get_mimic_offset()
            if j.get_mimic_target_id() == -1 or mult == 0.0:
                # Constant mimics have no input coordinate, including when
                # nq==0. Zero times an invalid/poisoned read is not safe.
                expr = "static_cast<T>(" + repr(off) + ")"
            else:
                expr = "static_cast<T>(" + repr(mult) + ") * s_q[" + str(qslot) + "]"
                if off != 0.0:
                    expr += " + static_cast<T>(" + repr(off) + ")"
            self.gen_add_code_line("s_temp[" + str(ind) + "] = " + expr + ";")
        else:
            self.gen_add_code_line("s_temp[" + str(ind) + "] = s_q[" + str(qslot) + "];")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_parallel_loop("k", str(NB))
    self.gen_add_code_line("s_temp[k+" + str(NB) + "] = static_cast<T>(sin(s_temp[k]));")
    self.gen_add_code_line("s_temp[k+" + str(2*NB) + "] = static_cast<T>(cos(s_temp[k]));")
    self.gen_add_end_control_flow()
    self.gen_add_sync()

def _xi_fixed_sincos_subst(self, str_val, ind):
    """Substitute sin/cos/theta for fixed-base body `ind` into a transform
    cell. Mimic-aware: on a model with mimic joints, body `ind` reads its
    folded angle and per-body sin/cos from the s_q_eff layout
    (s_q_eff[NB] | sin[NB] | cos[NB]); otherwise it reads the legacy
    s_temp[ind]/s_temp[ind+nq]/s_q[ind] (byte-identical to pre-mimic).

    Tier-C spherical bodies carry quaternion symbols (q1_sph..q4_sph) instead of
    a single `theta`; they're substituted via _xi_spherical_quat_subst BEFORE the theta passes, which then
    no-op (no `theta` token remains). Byte-identical for non-spherical robots."""
    if self.robot.joint_is_spherical(ind):
        return _xi_spherical_quat_subst(self, str_val, ind)
    if self.robot_has_mimic_joints():
        NB = self.robot.get_num_joints()
        str_val = str_val.replace("sin(theta)", "s_temp[" + str(ind + NB) + "]")
        str_val = str_val.replace("cos(theta)", "s_temp[" + str(ind + 2*NB) + "]")
        str_val = str_val.replace("theta", "s_temp[" + str(ind) + "]")
        return str_val
    # sincos fill is over q in [0,nq); read this body's OWN q-slot (== ind on an
    # all-cardinal fixed robot, where nq==NB -> byte-identical; shifted when a
    # multi-DoF spherical joint precedes this body).
    nq = self.robot.get_num_pos()
    qslot = self.robot.get_joint_index_q(ind)
    if isinstance(qslot, (list, tuple)):
        qslot = qslot[0]
    str_val = str_val.replace("sin(theta)", "s_temp[" + str(qslot) + "]")
    str_val = str_val.replace("cos(theta)", "s_temp[" + str(qslot + nq) + "]")
    str_val = str_val.replace("theta", "s_q[" + str(qslot) + "]")
    return str_val

def _xi_spherical_quat_subst(self, str_val, ind):
    """Substitute a SPHERICAL (ball) joint's unit-quaternion symbols
    (q1_sph..q4_sph = x,y,z,w) into a transform cell for body `ind`.

    A spherical joint owns a CONTIGUOUS 4-wide q-block at `get_joint_index_q(ind)`
    (e.g. spherical_arm's joint_1 owns s_q[0..3]); a mid-chain spherical shifts
    every downstream joint's q-offset by +1 vs its v-offset (nq>nv), so we read
    the offset from the parser's dense q-map rather than from `ind`. This mirrors
    the floating-root q1_fb..q4_fb substitution but parameterized on the joint's
    own q-block start (the root is hardcoded to s_q[3..6]).

    The cell comes from `expr_T`, which prints powers as products and the squared
    norm as a call of `grid_quat_norm2`, so only bare symbols remain to replace."""
    qoff = self.robot.get_joint_index_q(ind)
    if isinstance(qoff, (list, tuple)):
        qoff = qoff[0]
    for k, s in enumerate(["q1_sph", "q2_sph", "q3_sph", "q4_sph"]):
        str_val = str_val.replace(s, "s_q[" + str(qoff + k) + "]")
    return str_val

def _emit_runtime_inertia_rebuild(self, n):
    """D.4 / Phase 5: rebuild the I-region of s_XImats from d_inertia_params.

    Emitted only inside the `if constexpr (RUNTIME_INERTIA)` path. The I-region
    holds bodies 1..N at static slot `ind` in [0,n): base offset 36*(n+ind),
    element (row,col) at 36*(n+ind)+6*col+row (column-major 6x6). Each body's
    10-vector p = [m, hx,hy,hz, Ixx,Ixy,Ixz,Iyy,Iyz,Izz] is scattered into the
    6x6 as
        I = [[ I_O,        skew(h) ],
             [ skew(h)^T,  m*I3    ]]
    a pure divide-free scatter of the SAME numbers the baked path stored (read
    out verbatim by Robot.get_inertia_params) -> BIT-IDENTICAL to the baked path.
    One thread per body writes its 36 entries; n is tiny and this runs once per
    kernel on the cold XImats load.
    """
    # (within-6x6 col-major offset, expr-in-terms-of m,h,IO) for all 36 entries.
    # Zeros are written explicitly because the bulk copy skipped the I-region.
    def off(row, col):
        return 6 * col + row
    entries = {}
    for r in range(6):
        for c in range(6):
            entries[off(r, c)] = "static_cast<T>(0)"
    IO_names = {  # (row,col within top-left 3x3) -> param index for symmetric I_O
        (0, 0): 4, (1, 1): 7, (2, 2): 9,
        (0, 1): 5, (1, 0): 5, (0, 2): 6, (2, 0): 6, (1, 2): 8, (2, 1): 8,
    }
    for (r, c), k in IO_names.items():
        entries[off(r, c)] = "IO" + str(k - 4)  # IO0..IO5
    # TR = skew(h) at rows0-2, cols3-5 ; BL = skew(h)^T at rows3-5, cols0-2
    # skew(h) = [[0,-hz,hy],[hz,0,-hx],[-hy,hx,0]]
    skew = {(0, 1): "-hz", (0, 2): "hy", (1, 0): "hz",
            (1, 2): "-hx", (2, 0): "-hy", (2, 1): "hx"}
    for (r, c), e in skew.items():
        entries[off(r, c + 3)] = e          # TR
        entries[off(r + 3, c)] = e          # BL = skew^T -> transpose (r<->c) but skew^T[i,j]=skew[j,i]
    # Correct BL = skew(h)^T: BL[i,j] = skew(h)[j,i]
    for (r, c), e in skew.items():
        entries[off(c + 3, r)] = e
    # BR = m*I3
    entries[off(3, 3)] = "m"
    entries[off(4, 4)] = "m"
    entries[off(5, 5)] = "m"
    # NB: the syncs and the loop all live INSIDE the if-constexpr so the baked
    # path (RUNTIME_INERTIA=false) emits NOTHING here -> byte-identical.
    self.gen_add_code_line("if constexpr (RUNTIME_INERTIA) {", True)
    self.gen_add_sync()
    self.gen_add_parallel_loop("rib", str(n))
    self.gen_add_code_line("const T *p = &d_robotModel->d_inertia_params[10*rib];")
    self.gen_add_code_line("T m = p[0]; T hx = p[1]; T hy = p[2]; T hz = p[3];")
    self.gen_add_code_line("T IO0 = p[4]; T IO1 = p[5]; T IO2 = p[6]; T IO3 = p[7]; T IO4 = p[8]; T IO5 = p[9];")
    self.gen_add_code_line("int base = 36*(" + str(n) + " + rib);")
    for o in range(36):
        self.gen_add_code_line("s_XImats[base + " + str(o) + "] = " + entries[o] + ";")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_control_flow()

def gen_load_update_XImats_helpers(self, include_base_inertia = False, include_homogenous_transforms = False):
    n = self.robot.get_num_joints()
    XI_size = self.gen_get_XI_size(include_base_inertia,include_homogenous_transforms)
    baseXI_size = self.gen_get_XI_size(include_base_inertia,include_homogenous_transforms=False) # just base XI size (for homogenous if needed)
    # add function description
    func_def_start = "void load_update_XImats_helpers("
    func_def_middle = "T *s_XImats, const T *s_q, "
    func_def_end = "const robotModel<T> *d_robotModel, T *s_temp) {"
    func_params = ["s_XImats is the (shared) memory destination location for the XImats",\
        "s_q is the (shared) memory location of the current configuration",\
        "d_robotModel is the pointer to the initialized model specific helpers (XImats, mxfuncs, topology_helpers, etc.)", \
        "s_temp is temporary (shared) memory used to compute sin and cos if needed of size: " + \
                str(self.gen_load_update_XImats_helpers_temp_mem_size())]
    # Always emit s_topology_helpers for a uniform signature; serial chains with
    # identical Ss don't read it (they pass nullptr and skip the topology-copy body
    # below). -Wunused-parameter is off in our builds.
    func_def_middle += "int *s_topology_helpers, "
    func_params.insert(-2,"s_topology_helpers is the (shared) memory location for the topology_helpers (nullptr/unused for serial chains with identical Ss)")
    func_def = func_def_start + func_def_middle + func_def_end
    # then genearte the code
    self.gen_add_func_doc("Updates the Xmats in (shared) GPU memory acording to the configuration",[],func_params,None)
    # SKIP_FLOATING_BASE_X: A.3 surgical lever. When true AND the robot has a
    # floating base, elide the per-call recomputation of X[0] (the floating
    # root spatial transform's heavy quaternion->rotation block). CRBA never
    # reads s_XImats[0..35] (the BFS body recursion starts at level 1 and the
    # M-fill chain walk only uses X[X_id] for X_id != 0). Fixed-base robots
    # ignore the flag (X[0] is a regular joint). Default false keeps every
    # other algorithm (ID/FD/Minv/ABA/IDSVA-SO/integrator/EE-pose) unchanged.
    # RUNTIME_INERTIA (D.4 / Phase 5): when true, the I-region of s_XImats is
    # reconstructed on-device from the mutable d_inertia_params table instead of
    # streamed verbatim from the baked d_XImats. The rebuild is a divide-free
    # scatter of the SAME 10 numbers the baked path stored (Robot.get_inertia_params
    # reads them out of the baked 6x6), so the runtime path is BIT-IDENTICAL to the
    # baked path until set_inertia_params mutates the table. The whole template
    # param + branch is emitted ONLY under self.runtime_inertia so a baked header
    # stays byte-identical (the param doesn't even appear in the signature).
    # RUNTIME_TRANSFORM (runtime_transform): when true the joint-origin block of
    # each X[ind] is rebuilt on-device from the mutable d_transform_params table
    # in a once-per-launch prologue (Xfixed scratch in s_temp) and the hot
    # sin/cos(q) loop loads the origin coefficients from that scratch instead of
    # inline literals (with the GENERAL-rpy DENSE pattern baked so rpy can move).
    # Bit-identical to the baked path until set_transform_params mutates it. The
    # template param + branches are emitted ONLY under self.runtime_transform.
    runtime_inertia = getattr(self, "runtime_inertia", False)
    runtime_transform = getattr(self, "runtime_transform", False)
    tparam_line = "template <typename T, bool SKIP_FLOATING_BASE_X = false"
    if runtime_inertia or runtime_transform:
        # RUNTIME_INERTIA must exist (3rd) so RUNTIME_TRANSFORM (4th) is reachable.
        tparam_line += ", bool RUNTIME_INERTIA = false"
    if runtime_transform:
        tparam_line += ", bool RUNTIME_TRANSFORM = false"
    tparam_line += ">"
    self.gen_add_code_line(tparam_line)
    self.gen_add_code_line("__device__ __forceinline__")
    self.gen_add_code_line(func_def, True)
    # test to see if we need to compute any trig functions
    Xmats = self.robot.get_Xmats_ordered_by_id()
    use_trig = False
    for mat in Xmats:
        if len(mat.atoms(sp.sin, sp.cos)) > 0:
            use_trig = True
            break
    # if trig is needed, compute sin/cos while loading XImats from global to shared
    # D.4 / Phase 5: the I-region of s_XImats lives at [36*n, 36*2*n). Under
    # RUNTIME_INERTIA it is NOT streamed from the baked d_XImats (it is rebuilt
    # below from d_inertia_params); under the default it is copied verbatim.
    i_region_lo = 36 * n
    i_region_hi = 36 * 2 * n
    if use_trig:
        self.gen_add_parallel_loop("ind",str(XI_size))
        if runtime_inertia:
            self.gen_add_code_line("if constexpr (RUNTIME_INERTIA) { if (ind >= " + str(i_region_lo) + " && ind < " + str(i_region_hi) + ") { continue; } }")
        self.gen_add_code_line("s_XImats[ind] = d_robotModel->d_XImats[ind];")
        self.gen_add_end_control_flow()
        if runtime_inertia:
            _emit_runtime_inertia_rebuild(self, n)
        if runtime_transform:
            _emit_runtime_transform_rebuild(self, n)
        if self.gen_topology_helpers_size() > 0:
            self.gen_add_parallel_loop("ind",str(self.gen_topology_helpers_size()))
            self.gen_add_code_line("s_topology_helpers[ind] = d_robotModel->d_topology_helpers[ind];")
            self.gen_add_end_control_flow()
        if self.robot_has_mimic_joints():
            # Mimic q-fold: build per-BODY effective angle s_q_eff[ind] =
            # alpha_ind * s_q[q_slot(ind)] + offset_ind (mirrors RBDReference's
            # q_for_joint), then compute per-body sin/cos against it. Supports
            # both fixed-base and floating-base (the floating root's quaternion
            # transform reads raw s_q[0..6]; only single-DoF bodies are folded).
            _emit_mimic_q_fold(self)
        else:
            self.gen_add_parallel_loop("k",str(self.robot.get_num_pos()))
            self.gen_add_code_line("s_temp[k] = static_cast<T>(sin(s_q[k]));")
            self.gen_add_code_line("s_temp[k+" + str(self.robot.get_num_pos()) + "] = static_cast<T>(cos(s_q[k]));")
            self.gen_add_end_control_flow()
            self.gen_add_sync()
    # else just load in XI from global to shared efficiently
    else:
        # Block-wide typed element copy, the same loader as the trig branch.
        self.gen_add_parallel_loop("ind", str(XI_size))
        if runtime_inertia:
            self.gen_add_code_line("if constexpr (RUNTIME_INERTIA) { if (ind >= " + str(i_region_lo) + " && ind < " + str(i_region_hi) + ") { continue; } }")
        self.gen_add_code_line("s_XImats[ind] = d_robotModel->d_XImats[ind];")
        self.gen_add_end_control_flow()
        if self.gen_topology_helpers_size() > 0:
            self.gen_add_parallel_loop("ind", str(self.gen_topology_helpers_size()))
            self.gen_add_code_line("s_topology_helpers[ind] = d_robotModel->d_topology_helpers[ind];")
            self.gen_add_end_control_flow()
        self.gen_add_sync()
        if runtime_inertia:
            _emit_runtime_inertia_rebuild(self, n)
        if runtime_transform:
            _emit_runtime_transform_rebuild(self, n)
        if self.robot_has_mimic_joints():
            _emit_mimic_q_fold(self)
    # loop through Xmats and update all non-constant values serially
    # runtime_transform: source the X cells from the symbolic-Xfixed transforms
    # (dense rpy pattern, origin carried as xf_* symbols) so the origin literals
    # become s_Xfixed scratch loads below; the baked path keeps the folded Xmats.
    if runtime_transform:
        Xmats_serial = self.robot.get_runtime_transform_mats_ordered_by_id()
        xfixed_off = _runtime_transform_xfixed_offset(self)
        xf_cells = self.robot.get_joint_by_id(0)._runtime_xfixed_symbol_cells() \
            if hasattr(self.robot.get_joint_by_id(0), "_runtime_xfixed_symbol_cells") else {}
    else:
        Xmats_serial = Xmats
    self.gen_add_serial_ops()
    root_translation_joints = _root_translation_joints(self.robot, n)
    for ind in range(n):
        # A.3 lever: skip the floating-base root X[0] block under
        # SKIP_FLOATING_BASE_X. The quat->rot expansion below is the bulk of
        # this serial section; it's dead for CRBA (see function docstring).
        # Includes the X_hom / dX_hom / d2X_hom emits below for ind==0 since
        # CRBA doesn't request hom transforms anyway, and skipping them all
        # together keeps the elision a single contiguous if-constexpr block.
        wrap_skip = self.robot.floating_base and ind == 0
        # A floating or planar root translates the whole robot: see _root_at_origin.
        root_position_free = wrap_skip or ind in root_translation_joints
        if wrap_skip:
            self.gen_add_code_line("if constexpr (!SKIP_FLOATING_BASE_X) {", True)
        self.gen_add_code_line("// X[" + str(ind) + "]")
        for col in range(3): # TL and BR are identical so only update TL and BL serially
            for row in range(6):
                val = Xmats_serial[ind][row,col]
                if root_position_free:
                    val = _root_at_origin(val, prismatic=not wrap_skip)
                if not self.custom_is_constant(val):
                    # parse the symbolic value into the appropriate array access
                    str_val = expr_T(val)

                    _jt = getattr(self.robot.get_joint_by_id(ind), "jtype", None)
                    str_val = _config_symbol_subst(self, str_val, ind, spherical = (_jt == "spherical"))
                    # runtime_transform: replace the joint-origin xf_* symbols with
                    # s_Xfixed scratch loads (rebuilt in the prologue). Only the TL
                    # (xf_TL_*) and BL (xf_BL_*) symbols appear in cols 0-2; BR is the
                    # TL copy below. No-op for the floating/planar/spherical root
                    # (its runtime mat is the baked Xmat_sp, no xf_* symbols).
                    if runtime_transform:
                        for sym, (sr, sc) in xf_cells.items():
                            slot = "s_temp[" + str(xfixed_off + 36*ind + 6*sc + sr) + "]"
                            str_val = str_val.replace(sym, slot)
                    # then output the code
                    cpp_ind = str(self.gen_static_array_ind_3d(ind,col,row))
                    self.gen_add_code_line("s_XImats[" + cpp_ind + "] = static_cast<T>(" + str_val + ");")
        # also replace in homogenous ones
        if (include_homogenous_transforms):
            Xmats_hom = self.robot.get_Xmats_hom_ordered_by_id(include_fixed_joints = self.include_fixed_kinematic_targets)
            dXmats_hom = self.robot.get_dXmats_hom_ordered_by_id()
            d2Xmats_hom = self.robot.get_d2Xmats_hom_ordered_by_id()
            Xhom_size, dXhom_size, d2Xhom_size = self.gen_get_Xhom_size()
            self.gen_add_code_line("// X_hom[" + str(ind) + "]")
            for col in range(4):
                for row in range(4):
                    val = Xmats_hom[ind][row,col]
                    if not self.custom_is_constant(val):
                        # parse the symbolic value into the appropriate array access
                        str_val = expr_T(val)
                        # sin/cos (revolute) + theta (prismatic), mimic-aware
                        str_val = _xi_fixed_sincos_subst(self, str_val, ind)
                        # then output the code
                        cpp_ind = str(baseXI_size + self.gen_static_array_ind_3d(ind,col,row,ind_stride=16,col_stride=4))
                        self.gen_add_code_line("s_XImats[" + cpp_ind + "] = static_cast<T>(" + str_val + ");")
            # and gradients
            self.gen_add_code_line("// dX_hom[" + str(ind) + "]")
            for col in range(4):
                for row in range(4):
                    val = dXmats_hom[ind][row,col]
                    if not self.custom_is_constant(val):
                        # parse the symbolic value into the appropriate array access
                        str_val = expr_T(val)
                        # sin/cos (revolute) + theta (prismatic), mimic-aware
                        str_val = _xi_fixed_sincos_subst(self, str_val, ind)
                        # then output the code
                        cpp_ind = str(baseXI_size + Xhom_size + self.gen_static_array_ind_3d(ind,col,row,ind_stride=16,col_stride=4))
                        self.gen_add_code_line("s_XImats[" + cpp_ind + "] = static_cast<T>(" + str_val + ");")
            # and 2nd derivatives
            self.gen_add_code_line("// d2X_hom[" + str(ind) + "]")
            for col in range(4):
                for row in range(4):
                    val = d2Xmats_hom[ind][row,col]
                    if not self.custom_is_constant(val):
                        # parse the symbolic value into the appropriate array access
                        str_val = expr_T(val)
                        # sin/cos (revolute) + theta (prismatic), mimic-aware
                        str_val = _xi_fixed_sincos_subst(self, str_val, ind)
                        # then output the code
                        cpp_ind = str(baseXI_size + Xhom_size + dXhom_size + self.gen_static_array_ind_3d(ind,col,row,ind_stride=16,col_stride=4))
                        self.gen_add_code_line("s_XImats[" + cpp_ind + "] = static_cast<T>(" + str_val + ");")
        if wrap_skip:
            # close A.3 SKIP_FLOATING_BASE_X if-constexpr block (opened above)
            self.gen_add_end_control_flow()

    # end the serial section
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    # then copy the TL to BR in parallel across all 6x6 X.
    # CRBA also never reads s_XImats[21..35] (X[0] BR block) but the parallel
    # loop is a thin coalesced shared->shared copy (negligible cost) and
    # keeping it joint-uniform avoids per-tier branching; intentionally not
    # gated by SKIP_FLOATING_BASE_X.
    self.gen_add_parallel_loop("kcr",str(9*self.robot.get_num_joints()))
    self.gen_add_code_line("int k = kcr / 9; int cr = kcr % 9; int c = cr / 3; int r = cr % 3;")
    self.gen_add_code_line("int srcInd = k*36 + c*6 + r; int dstInd = srcInd + 21; // 3 more rows and cols")
    self.gen_add_code_line("s_XImats[dstInd] = s_XImats[srcInd];")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    # add the function end
    self.gen_add_end_function()

def gen_load_update_XmatsHom_helpers_function_call(self, updated_var_names = None, include_gradients = False, include_hessians = False):
    var_names = call_arguments(
        updated_var_names, "s_XmatsHom", "s_dXmatsHom", "s_d2XmatsHom", "d_robotModel", "s_q", "s_temp",
        "s_topology_helpers")
    code_start = "load_update_XmatsHom_helpers<T>(" + var_names["s_XmatsHom_name"] + ", "
    code_end = ordered_arguments(var_names, "s_q", "d_robotModel", "s_temp") + ");"
    n = self.robot.get_num_pos()
    if include_gradients:
        code_start += var_names["s_dXmatsHom_name"] + ", "
    if include_hessians:
        code_start += var_names["s_d2XmatsHom_name"] + ", "
    # Always pass s_topology_helpers (uniform signature; nullptr for serial chains
    # with identical Ss — see load_update_XImats_helpers / gen_declare_shared_arena).
    code_start += var_names["s_topology_helpers_name"] + ", "
    self.gen_add_code_line(code_start + code_end)

def gen_XmatsHom_helpers_temp_shared_memory_code(self, temp_mem_size = 0, include_gradients = False,
                                                 include_hessians = False, extra_t_buffers = None,
                                                 include_dxhom_shared = True,
                                                 include_d2xhom_shared = True,
                                                 arena_base_expr = None,
                                                 tier_workspace_expr = None):
    n = self.robot.get_num_pos()
    Xhom_size, dXhom_size, d2Xhom_size = self.gen_get_Xhom_size()
    if extra_t_buffers is None:
        extra_t_buffers = []
    # The helper's sin/cos table must fit whatever the inner asked for (the
    # end_effector_pose inner needs only 2x16 floats; g1 needs 72 here) — only
    # where the temp slot is carved from shared memory (see the XImats twin).
    if tier_workspace_expr is None and int(temp_mem_size or 0) > 0:
        temp_mem_size = max(int(temp_mem_size), _helpers_sincos_temp_floor(self))
    hom_buffers = [("s_XmatsHom", Xhom_size)]
    if include_gradients and include_dxhom_shared:
        hom_buffers.append(("s_dXmatsHom", dXhom_size))
    if include_hessians and include_d2xhom_shared:
        hom_buffers.append(("s_d2XmatsHom", d2Xhom_size))
    # Always declare s_topology_helpers (nullptr for serial chains with
    # identical Ss) so the uniform load_update_XmatsHom_helpers signature
    # always has the arg in scope. Mirrors load_update_XImats_helpers.
    layout = self._resolve_arena_layout(
        extra_t_buffers + hom_buffers, temp_mem_size,
        include_topology_helpers = True,
        ximat_size = 0)
    self.gen_declare_shared_arena(layout.t_buffers, layout.temp_mem_size,
                                  include_topology_helpers = (layout.topology_count > 0),
                                  ximat_name = "",
                                  ximat_size = layout.ximat_size,
                                  temp_name = "s_temp",
                                  topology_name = "s_topology_helpers",
                                  tier_workspace_expr = tier_workspace_expr,
                                  arena_base_expr = arena_base_expr)
    return layout

def gen_load_topology_helpers(self):
    """Emit a standalone ``load_topology_helpers(s_topology_helpers, d_robotModel)``
    device helper that cooperatively fills a caller-provided shared topology buffer
    from the model (then syncs). For external / inline-CUDA callers that drive the
    generated ``*_inner`` functions directly (e.g. a generic multi-robot solver):
    those inners TAKE a pre-filled ``s_topology_helpers``, so the caller needs to
    surface it from ``d_robotModel->d_topology_helpers`` first. Serial chains with
    identical Ss (TOPOLOGY_HELPERS_COUNT == 0) make this a no-op (the loop is empty),
    so it is safe to call unconditionally with a nullptr buffer. Emitted for EVERY
    robot for a uniform interface."""
    count = self.gen_topology_helpers_size()
    self.gen_add_func_doc(
        "Cooperatively fill s_topology_helpers from the model (no-op when "
        "TOPOLOGY_HELPERS_COUNT == 0); for external callers of the *_inner functions",
        [],
        ["s_topology_helpers is the (shared) int buffer to fill (size TOPOLOGY_HELPERS_COUNT; nullptr/unused when 0)",
         "d_robotModel holds d_topology_helpers"],
        None)
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__device__ __forceinline__")
    self.gen_add_code_line("void load_topology_helpers(int *s_topology_helpers, const robotModel<T> *d_robotModel) {", True)
    self.gen_add_parallel_loop("ind", str(count))
    self.gen_add_code_line("s_topology_helpers[ind] = d_robotModel->d_topology_helpers[ind];")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

def gen_load_update_XmatsHom_helpers(self, include_base_inertia = False, include_gradients = False, include_hessians = False):
    n = self.robot.get_num_pos()
    NJ = self.robot.get_num_joints()
    Xhom_size, dXhom_size, d2Xhom_size = self.gen_get_Xhom_size()
    baseXI_size = self.gen_get_XI_size(include_base_inertia,include_homogenous_transforms=False) # need to know where the Xhom starts in XI to load from global to shared
    # add function description
    func_def_start = "void load_update_XmatsHom_helpers("
    func_def_middle = "T *s_XmatsHom, "
    func_def_middle2 = "const T *s_q, "
    func_def_end = "const robotModel<T> *d_robotModel, T *s_temp) {"
    func_params = ["s_XmatsHom is the (shared) memory destination location for the XmatsHom",\
        "s_q is the (shared) memory location of the current configuration",\
        "d_robotModel is the pointer to the initialized model specific helpers (XImats, mxfuncs, topology_helpers, etc.)", \
        # this helper writes the sin/cos table only: the runtime_transform band of
        # the XImats helper is not carved for it (gen_XmatsHom_helpers_temp_shared_memory_code)
        "s_temp is temporary (shared) memory used to compute sin and cos if needed of size: " + \
                str(_helpers_sincos_temp_floor(self))]
    if include_gradients:
        func_params.insert(1,"s_dXmatsHom is the (shared) memory destination location for the dXmatsHom")
        func_def_middle += "T *s_dXmatsHom, "
    if include_hessians:
        func_params.insert(1,"s_d2XmatsHom is the (shared) memory destination location for the d2XmatsHom")
        func_def_middle += "T *s_d2XmatsHom, "
    # Always emit s_topology_helpers for a uniform signature across ALL robots
    # (mirrors load_update_XImats_helpers). Serial chains with identical Ss pass
    # nullptr and skip the topology-copy body below; a generic caller (e.g. a
    # Parallel-DDP-style solver driving many robots through one entry) no longer
    # hits per-robot overload drift. -Wunused-parameter is off in our builds.
    func_def_middle += "int *s_topology_helpers, "
    func_params.insert(-2,"s_topology_helpers is the (shared) memory location for the topology_helpers (nullptr/unused for serial chains with identical Ss)")
    func_def = func_def_start + func_def_middle + func_def_middle2 + func_def_end
    # then genearte the code
    self.gen_add_func_doc("Updates the (d)XmatsHom in (shared) GPU memory acording to the configuration",[],func_params,None)
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__device__ __forceinline__")
    self.gen_add_code_line(func_def, True)
    # test to see if we need to compute any trig functions
    Xmats_hom = self.robot.get_Xmats_hom_ordered_by_id(include_fixed_joints = self.include_fixed_kinematic_targets)
    use_trig = False
    for mat in Xmats_hom:
        # Movable transforms are symbolic; fixed tool transforms can be NumPy
        # arrays. Normalize for the scan without changing their stored values.
        if len(sp.Matrix(mat).atoms(sp.sin, sp.cos)) > 0:
            use_trig = True
            break
    # if trig is needed, compute sin/cos while loading XImats from global to shared
    if use_trig:
        self.gen_add_parallel_loop("ind",str(Xhom_size))
        self.gen_add_code_line("s_XmatsHom[ind] = d_robotModel->d_XImats[ind+" + str(baseXI_size) + "];")
        self.gen_add_end_control_flow()
        if include_gradients:
            self.gen_add_parallel_loop("ind",str(dXhom_size))
            self.gen_add_code_line("s_dXmatsHom[ind] = d_robotModel->d_XImats[ind+" + str(baseXI_size + Xhom_size) + "];")
            self.gen_add_end_control_flow()
        if include_hessians:
            self.gen_add_parallel_loop("ind",str(d2Xhom_size))
            self.gen_add_code_line("s_d2XmatsHom[ind] = d_robotModel->d_XImats[ind+" + str(baseXI_size + Xhom_size + dXhom_size) + "];")
            self.gen_add_end_control_flow()
        if self.gen_topology_helpers_size() > 0:
            self.gen_add_parallel_loop("ind",str(self.gen_topology_helpers_size()))
            self.gen_add_code_line("s_topology_helpers[ind] = d_robotModel->d_topology_helpers[ind];")
            self.gen_add_end_control_flow()
        if self.robot_has_mimic_joints():
            # Mimic q-fold (same scheme as gen_load_update_XImats_helpers):
            # s_temp = [s_q_eff(NB) | sin(NB) | cos(NB)] so body `ind`'s Xhom
            # reads its folded angle/sincos. Avoids the OOB s_q[ind>=nq] the
            # legacy per-joint substitution would emit for NB > nq. Supports
            # both fixed-base and floating-base mimic models.
            _emit_mimic_q_fold(self)
        else:
            self.gen_add_parallel_loop("k",str(self.robot.get_num_pos()))
            self.gen_add_code_line("s_temp[k] = static_cast<T>(sin(s_q[k]));")
            self.gen_add_code_line("s_temp[k+" + str(self.robot.get_num_pos()) + "] = static_cast<T>(cos(s_q[k]));")
            self.gen_add_end_control_flow()
            self.gen_add_sync()
    # else just load in XI from global to shared efficiently
    else:
        self.gen_add_parallel_loop("ind",str(Xhom_size))
        self.gen_add_code_line("s_XmatsHom[ind] = d_robotModel->d_XImats[ind+" + str(baseXI_size) + "];")
        self.gen_add_end_control_flow()
        if include_gradients:
            self.gen_add_parallel_loop("ind",str(dXhom_size))
            self.gen_add_code_line("s_dXmatsHom[ind] = d_robotModel->d_XImats[ind+" + str(baseXI_size + Xhom_size) + "];")
            self.gen_add_end_control_flow()
        if include_hessians:
            self.gen_add_parallel_loop("ind",str(d2Xhom_size))
            self.gen_add_code_line("s_d2XmatsHom[ind] = d_robotModel->d_XImats[ind+" + str(baseXI_size + Xhom_size + dXhom_size) + "];")
            self.gen_add_end_control_flow()
        if self.gen_topology_helpers_size() > 0:
            self.gen_add_parallel_loop("ind",str(self.gen_topology_helpers_size()))
            self.gen_add_code_line("s_topology_helpers[ind] = d_robotModel->d_topology_helpers[ind];")
            self.gen_add_end_control_flow()
        self.gen_add_sync()
        if self.robot_has_mimic_joints():
            _emit_mimic_q_fold(self)
    # loop through Xmats and update all non-constant values serially
    def replace_hom_config_symbols(str_val, ind):
        return _config_symbol_subst(self, str_val, ind, spherical = self.robot.joint_is_spherical(ind))

    # Split the per-matrix updates into separate serial sections (one each
    # for X_hom, dX_hom, d2X_hom) with a __syncthreads() between each.
    # WHY: nvcc allocates registers per-region; one giant `if(tid==0) {...}`
    # containing hundreds of `static_cast<T>(expr)` writes (esp. when the
    # Hessian is included — O(NJ × n²) entries × 16 cells each) pushes
    # peak per-thread register usage above the __launch_bounds__ cap that
    # bigger robots impose (140+ regs vs cap of 128 at MAX_PERF_LEVEL_THREADS=512).
    # Three smaller serial sections drop peak per-thread reg usage to a
    # function of the largest individual matrix group, not the sum.
    # FUTURE: this serial section could be parallelized by fanning each per-matrix
    # block across threads via parallel_loop (let any thread count consume it, not
    # just thread 0).
    self.gen_add_serial_ops()
    for ind in range(NJ):
        self.gen_add_code_line("// X_hom[" + str(ind) + "]")
        for col in range(4):
            for row in range(4):
                val = Xmats_hom[ind][row,col]
                if not self.custom_is_constant(val):
                    # parse the symbolic value into the appropriate array access
                    str_val = replace_hom_config_symbols(expr_T(val), ind)
                    # then output the code
                    cpp_ind = str(self.gen_static_array_ind_3d(ind,col,row,ind_stride=16,col_stride=4))
                    self.gen_add_code_line("s_XmatsHom[" + cpp_ind + "] = static_cast<T>(" + str_val + ");")
    self.gen_add_end_control_flow()
    # The three serial sections are all thread-0 work on disjoint outputs: one barrier after
    # the last of them publishes everything (barrier audit 2026-10-03). They stay separate
    # blocks (not one) to keep the per-thread register peak of the largest group only.
    if not (include_gradients or include_hessians):
        self.gen_add_sync()
    if include_gradients:
        self.gen_add_serial_ops()
        dXmats_hom, dXhom_owners = _global_hom_derivative_matrices_by_q(self)
        for ind in range(n):
            owner_jid = dXhom_owners[ind]
            self.gen_add_code_line("// dX_hom[" + str(ind) + "]")
            for col in range(4):
                for row in range(4):
                    val = dXmats_hom[ind][row,col]
                    if not self.custom_is_constant(val):
                        # parse the symbolic value into the appropriate array access
                        str_val = replace_hom_config_symbols(expr_T(val), owner_jid if owner_jid is not None else ind)
                        # then output the code
                        cpp_ind = str(self.gen_static_array_ind_3d(ind,col,row,ind_stride=16,col_stride=4))
                        self.gen_add_code_line("s_dXmatsHom[" + cpp_ind + "] = static_cast<T>(" + str_val + ");")
        self.gen_add_end_control_flow()
        if not include_hessians:
            self.gen_add_sync()
    if include_hessians:
        self.gen_add_serial_ops()
        d2Xmats_hom, d2Xhom_owners = _global_hom_second_derivative_matrices(self)
        for ind in range(len(d2Xmats_hom)):
            owner_jid = d2Xhom_owners[ind]
            self.gen_add_code_line("// d2X_hom[" + str(ind) + "]")
            for col in range(4):
                for row in range(4):
                    val = d2Xmats_hom[ind][row,col]
                    if not self.custom_is_constant(val):
                        # parse the symbolic value into the appropriate array access
                        str_val = replace_hom_config_symbols(expr_T(val), owner_jid if owner_jid is not None else ind)
                        # then output the code
                        cpp_ind = str(self.gen_static_array_ind_3d(ind,col,row,ind_stride=16,col_stride=4))
                        self.gen_add_code_line("s_d2XmatsHom[" + cpp_ind + "] = static_cast<T>(" + str_val + ");")
        self.gen_add_end_control_flow()
        self.gen_add_sync()
    self.gen_add_end_function()

def gen_topology_helpers_size(self):
    # The topology-helper sections (parent_inds, num_ancestors, num_subtree,
    # running sums, S_inds) are BUILT NJ-wide in gen_init_topology_helpers
    # (n = get_num_joints()), but this size historically used get_num_pos().
    # For a non-mimic fixed-base chain NJ == nq so they agree. For floating
    # non-mimic nq > NJ (the floating root's 7 quat coords inflate nq), so the
    # array was over-allocated-but-correct. For a MIMIC model NJ > nq, so the
    # old nq sizing UNDER-allocates and the NJ-wide build overflows / the device
    # reads the wrong parent/S-index at multi-joint BFS levels (h1_2 fixed AND
    # floating). Size on max(nq, NJ): byte-identical for every non-mimic robot
    # (nq >= NJ there), and never shrinks (so Gate A is preserved), while
    # covering the NJ-wide build for mimic robots. The floating read path is
    # already NJ-consistent (go2/g1 floating build NJ-wide and pass), so a
    # not-under-allocated array is sufficient for the ID value path.
    n = max(self.robot.get_num_pos(), self.robot.get_num_joints())
    size = 0
    if not self.robot.is_serial_chain():
        size += 5*n + 1
    # Subspaces belong to joints, not configuration coordinates: a spherical
    # joint contributes four q entries but only one subspace. Match the builder's
    # body set, including mimic/constant bodies. The allocation width above
    # stays n.
    query_count = self.robot.get_num_joints()
    if not self.robot.are_Ss_identical(list(range(query_count))):
        # A floating root emits six signed indices, not one. With multiple
        # followers even max(nq, NJ) may be smaller than this actual section.
        # Preserve historical padding while covering every emitted entry.
        size += max(n, len(self.robot.get_S_inds(query_count)))
    return size

def gen_topology_sparsity_helpers_python(self, INIT_MODE = False):
    NJ = self.robot.get_num_joints()
    n = self.robot.get_num_vel()
    num_ancestors = [len(self.robot.get_ancestors_by_id(jid)) for jid in range(NJ)]
    num_subtree = [len(self.robot.get_subtree_by_id(jid)) for jid in range(NJ)]
    running_sum_num_ancestors = [sum(num_ancestors[0:jid]) for jid in range(NJ+1)] # for the loops that check < jid+1
    running_sum_num_subtree = [sum(num_subtree[0:jid]) for jid in range(NJ)]

    if self.robot.floating_base:
        dva_cols_per_partial = n*NJ
        df_cols_per_partial = n*NJ
    else:
        dva_cols_per_partial = self.robot.get_total_ancestor_count() + NJ
        df_cols_per_partial = self.robot.get_total_ancestor_count() + self.robot.get_total_subtree_count()

    dva_cols_per_jid = [num_ancestors[jid] + 1 for jid in range(NJ)]
    df_cols_per_jid = [num_ancestors[jid] + num_subtree[jid] for jid in range(NJ)]
    df_col_that_is_jid = num_ancestors
    
    running_sum_dva_cols_per_jid = [running_sum_num_ancestors[jid] + jid for jid in range(NJ+1)] # for the loops that check < jid+1
    running_sum_df_cols_per_jid = [running_sum_num_ancestors[jid] + running_sum_num_subtree[jid] for jid in range(NJ)]

    if INIT_MODE:
        return [str(val) for val in num_ancestors], [str(val) for val in num_subtree], \
               [str(val) for val in running_sum_num_ancestors], [str(val) for val in running_sum_num_subtree]
    else:
        return dva_cols_per_partial, dva_cols_per_jid, running_sum_dva_cols_per_jid, \
                df_cols_per_partial,  df_cols_per_jid,  running_sum_df_cols_per_jid,  df_col_that_is_jid

def gen_init_topology_helpers(self):
    """
    S_ind is either the actual index of the 1 in the S matrix, or points to the index in cpp memory.
    It accounts for the floating base offset, so any operations with the floating base S indices will
    require an offset elsewhere in the code
    """
    n = self.robot.get_num_joints()
    if self.robot.is_serial_chain() and self.robot.are_Ss_identical(list(range(n))):
        self.gen_add_code_lines(["//", \
                                 "// Topology Helpers not needed!", \
                                 "//", \
                                 "template <typename T>", \
                                 "__host__", \
                                 "cudaError_t init_topology_helpers_checked(int **out, const char **failed_op = nullptr){ (void)failed_op; *out = nullptr; return cudaSuccess; }", \
                                 "template <typename T>", \
                                 "__host__", \
                                 "int *init_topology_helpers(){return nullptr;}"])
        return
    # add function description
    self.gen_add_func_doc("Initializes the topology_helpers in GPU memory", \
        [], [],"A pointer to the topology_helpers memory in the GPU")
    # add the function start boilerplate
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("cudaError_t init_topology_helpers_checked(int **out, const char **failed_op = nullptr) {", True)
    # add the helpers needed
    code = []
    # The upload copies the full capacity, including floating/mimic padding.
    # An explicit extent zero-initializes that padding instead of over-reading
    # an inferred-size host array.
    capacity = self.gen_topology_helpers_size()
    if not self.robot.is_serial_chain():
        parent_inds = [str(self.robot.get_parent_id(jid)) for jid in range(n)]
        # generate sparsity helpers
        num_ancestors, num_subtree, running_sum_num_ancestors, running_sum_num_subtree = self.gen_topology_sparsity_helpers_python(True)
        _, _, running_sum_dva_cols_per_jid, _, _, running_sum_df_cols_per_jid, _ = self.gen_topology_sparsity_helpers_python()
        code.extend([f"int h_topology_helpers[{capacity}] = {{" + ",".join(parent_inds) + ", // parent_inds",
                     "                            " + ",".join(num_ancestors) + ", // num_ancestors",
                     "                            " + ",".join(num_subtree) + ", // num_subtree",
                     "                            " + ",".join(running_sum_num_ancestors) + ", // running_sum_num_ancestors",
                     "                            " + ",".join(running_sum_num_subtree) + "}; // running_sum_num_subtree"])
        if not self.robot.are_Ss_identical(list(range(n))):
            S_inds = self.robot.get_S_inds(n)
            code.insert(-4,"                            " + ",".join(S_inds) + ", // S_inds")
    elif not self.robot.are_Ss_identical(list(range(n))):
            S_inds = self.robot.get_S_inds(n)
            code.append(f"int h_topology_helpers[{capacity}] = {{" + ",".join(S_inds) + "}; // S_inds")
    self.gen_add_code_lines(code)
    
    # allocate and transfer data to the GPU and return the pointer to the memory
    self.gen_add_code_line("*out = nullptr;")
    self.gen_checked_table_tail("h_topology_helpers", "d_topology_helpers", str(self.gen_topology_helpers_size()), "int", host_freed=False)
    self.gen_legacy_init_wrapper("init_topology_helpers", "int")

def _s_inds_stride(self):
    """Offset of body ``jid``'s signed S index in the topology-helper table,
    read as ``s_topology_helpers[stride + jid]``.

    gen_init_topology_helpers builds parent_inds NJ-wide, then S_inds via
    get_S_inds(NJ), where a floating root contributes six entries (one per base
    DoF) before one entry per remaining body. Body jid's entry therefore sits at
    NJ + 5 + jid on a floating base and NJ + jid on a fixed one. That equals
    get_num_vel() for every non-mimic robot (byte-identical to the historic
    ``n + jid``) and NJ for fixed-base mimic (the existing special case). For a
    floating mimic robot nv is smaller by the number of mimic joints, so the
    historic nv stride read another body's axis and sign (h1_2, 2026-09-29).
    """
    NJ = self.robot.get_num_joints()
    return NJ + 5 if self.robot.floating_base else NJ

def gen_topology_helpers_pointers_for_cpp(self, inds = None, updated_var_names = None, NO_GRAD_FLAG = False, OFFSET = True):
    """
    Floating-base correct as-is: the 'OFFSET' input shifts the helper-pointer
    indexing for the floating root, and every floating-supporting algorithm
    threads it. (A stale "needs to be rewritten for floating base" note lived
    here long after the OFFSET plumbing landed — registry item C3, cleared
    2026-07-30.)
    """
    var_names = call_arguments(
        updated_var_names, "jid", "s_topology_helpers")
    n = self.robot.get_num_vel()
    NJ = self.robot.get_num_joints()
    # Fixed-base mimic/spherical: helper sections are built NJ-wide, but the
    # OFFSET=True section strides below use `n` (= get_num_vel()). For a mimic
    # model NJ differs from nv, so the device would read parent/S-index at the wrong stride
    # at multi-joint BFS levels. Use NJ as the stride here (the algorithms also
    # iterate over NJ bodies for mimic-fixed). Floating-base uses the nv
    # stride; its sections and reads are NJ-consistent through the
    # floating-specific path.
    if (self.robot_has_mimic_joints() or self.robot.robot_has_spherical()) and not self.robot.floating_base:
        n = NJ
    if inds == None:
        inds = list(range(NJ))
    IDENTICAL_S_FLAG_INDS = self.robot.are_Ss_identical(inds)
    IDENTICAL_S_FLAG_GLOBAL = self.robot.are_Ss_identical(list(range(NJ)))

    # check for one ind
    if len(inds) == 1:
        parent_ind = str(self.robot.get_parent_id(inds[0]))
        dva_cols_per_partial, _, running_sum_dva_cols_per_jid, _, _, running_sum_df_cols_per_jid, df_col_that_is_jid = self.gen_topology_sparsity_helpers_python()
        dva_col_offset_for_jid = str(running_sum_dva_cols_per_jid[inds[0]])
        df_col_offset_for_jid = str(running_sum_df_cols_per_jid[inds[0]])
        dva_col_offset_for_parent = str(running_sum_dva_cols_per_jid[self.robot.get_parent_id(inds[0])])
        df_col_offset_for_parent = str(running_sum_df_cols_per_jid[self.robot.get_parent_id(inds[0])])
        dva_col_offset_for_jid_p1 = str(running_sum_dva_cols_per_jid[inds[0] + 1])
        df_col_that_is_jid = str(df_col_that_is_jid[inds[0]])

        if self.robot.floating_base:
            if 0 in inds: S_ind = '-1'
            else: S_ind = str(self.robot.get_S_index_by_id(inds[0]))
    
    # else branch based on type of robot
    else:
    
        # special case for serial chain
        if self.robot.is_serial_chain():
            parent_ind = "(" + var_names["jid_name"] + "-1" + ")"
            dva_col_offset_for_jid = var_names["jid_name"] + "*(" + var_names["jid_name"] + "+1)/2"
            df_col_offset_for_jid = str(n) + "*" + var_names["jid_name"]
            dva_col_offset_for_parent = var_names["jid_name"] + "*(" + var_names["jid_name"] + "-1)/2"
            df_col_offset_for_parent = str(n) + "*(" + var_names["jid_name"] + "-1)"
            dva_col_offset_for_jid_p1 = "(" + var_names["jid_name"] + "+1)*(" + var_names["jid_name"] + "+2)/2"
            df_col_that_is_jid = var_names["jid_name"]
            if not IDENTICAL_S_FLAG_INDS:
                S_id = var_names["s_topology_helpers_name"] + "[" + var_names["jid_name"] + "]"
                S_ind = "((" + S_id + ") > 0 ? (" + S_id + ") - 1 : -(" + S_id + ") - 1)"
    
        # generic robot
        else:
            parent_ind = var_names["s_topology_helpers_name"] + "[" + var_names["jid_name"] + "]"
            if not IDENTICAL_S_FLAG_INDS: # this set of inds can be optimized if all S are the same
                if OFFSET:
                    S_id = var_names["s_topology_helpers_name"] + "[" + str(self._s_inds_stride()) + " + " + var_names["jid_name"] +  "]"
                else: S_id = var_names["s_topology_helpers_name"] + "[" + str(NJ) + " + " + var_names["jid_name"] +  "]"
                S_ind = "((" + S_id + ") > 0 ? (" + S_id + ") - 1 : -(" + S_id + ") - 1)"
            if not IDENTICAL_S_FLAG_GLOBAL: # ofset is based on any S different at all
                if OFFSET: ancestor_offset = 2*n
                else: ancestor_offset = NJ+n
            else:
                ancestor_offset = NJ
            
            if OFFSET:
                subtree_offset = ancestor_offset + n
                running_sum_ancestor_offset = subtree_offset + n
                running_sum_subtree_offset = running_sum_ancestor_offset + n + 1
            else:
                subtree_offset = ancestor_offset + NJ
                running_sum_ancestor_offset = subtree_offset + NJ
                running_sum_subtree_offset = running_sum_ancestor_offset + NJ + 1

            dva_col_offset_for_jid = "(" + var_names["s_topology_helpers_name"] + "[" + str(running_sum_ancestor_offset) + " + " + var_names["jid_name"] + "]" + \
                                     " + " + var_names["jid_name"] + ")"
            df_col_offset_for_jid = "(" + var_names["s_topology_helpers_name"] + "[" + str(running_sum_ancestor_offset) + " + " + var_names["jid_name"] + "]" + \
                                    " + " + var_names["s_topology_helpers_name"] + "[" + str(running_sum_subtree_offset) + " + " + var_names["jid_name"] + "])"

            dva_col_offset_for_parent = "(" + var_names["s_topology_helpers_name"] + "[" + str(running_sum_ancestor_offset) + " + " + parent_ind + "]" + \
                                        " + " + parent_ind + ")"
            df_col_offset_for_parent = "(" + var_names["s_topology_helpers_name"] + "[" + str(running_sum_ancestor_offset) + " + " + parent_ind + "]" + \
                                       " + " + var_names["s_topology_helpers_name"] + "[" + str(running_sum_subtree_offset) + " + " + parent_ind + "])"

            dva_col_offset_for_jid_p1 = "(" + var_names["s_topology_helpers_name"] + "[" + str(running_sum_ancestor_offset) + " + " + var_names["jid_name"] + " + 1]" + \
                                        " + " + var_names["jid_name"] + " + 1)"

            df_col_that_is_jid = var_names["s_topology_helpers_name"] + "[" + str(ancestor_offset) + " + " + var_names["jid_name"] + "]"

    if IDENTICAL_S_FLAG_INDS: # always true for one ind
        # Tier-B (skew) joints have no signed unit index. Callers that need S
        # for a skew joint (RNEA forward/c-extract) take a Tier-B branch BEFORE
        # consuming this; the S-independent callers (backward f-update) just
        # discard S_ind. Emit a "0" placeholder so those S-free uses don't trip
        # the cardinal guard. Cardinal robots are unaffected (byte-identical).
        if self.robot.S_is_cardinal_by_id(inds[0]):
            S_ind = str(self.robot.get_S_index_by_id(inds[0]))
        else:
            S_ind = "0"

    if NO_GRAD_FLAG:
        return parent_ind, S_ind
    else:
        return parent_ind, S_ind, dva_col_offset_for_jid, df_col_offset_for_jid, dva_col_offset_for_parent, df_col_offset_for_parent, dva_col_offset_for_jid_p1, df_col_that_is_jid

def gen_topology_S_sign_for_cpp(self, inds = None, updated_var_names = None, OFFSET = True):
    var_names = call_arguments(
        updated_var_names, "jid", "s_topology_helpers")
    n = self.robot.get_num_vel()
    NJ = self.robot.get_num_joints()
    # FIXED-BASE MIMIC: S_inds section is NJ-wide; use NJ stride (see the matching
    # note in gen_topology_helpers_pointers_for_cpp).
    if self.robot_has_mimic_joints() and not self.robot.floating_base:
        n = NJ
    if inds == None:
        inds = list(range(n))

    if self.robot.floating_base and len(inds) == 1 and inds[0] != 0:
        return str(self.robot.get_S_sign_by_id(inds[0]))

    if self.robot.are_Ss_identical(inds):
        return str(self.robot.get_S_sign_by_id(inds[0]))

    if self.robot.is_serial_chain():
        S_id = var_names["s_topology_helpers_name"] + "[" + var_names["jid_name"] + "]"
        return "((" + S_id + ") > 0 ? 1 : -1)"

    if OFFSET:
        S_id = var_names["s_topology_helpers_name"] + "[" + str(self._s_inds_stride()) + " + " + var_names["jid_name"] + "]"
    else:
        S_id = var_names["s_topology_helpers_name"] + "[" + str(NJ) + " + " + var_names["jid_name"] + "]"
    return "((" + S_id + ") > 0 ? 1 : -1)"

def gen_insert_helpers_function_call(self, updated_var_names = None, NO_XI_FLAG = False):
    # Canonical builder for the shared helper ARGS of an inner-function call. Mirror
    # of gen_insert_helpers_func_def_params so def + call can never drift: pass
    # NO_XI_FLAG=True for inners that take s_Xhom (homogeneous transforms) instead of
    # s_XImats (e.g. the end_effector_pose family) — same as the def helper.
    var_names = call_arguments(
        updated_var_names, "s_XImats", "s_topology_helpers")
    func_call = ""
    if not NO_XI_FLAG:
        func_call += var_names["s_XImats_name"] + ", "
    # Always pass s_topology_helpers for a uniform inner-function signature across
    # robots; it is nullptr (and unused) for serial chains with identical Ss, where
    # the topology is hardcoded into the generated indices.
    func_call += var_names["s_topology_helpers_name"] + ", "
    return func_call

def gen_insert_helpers_func_def_params(self, func_def, func_params, param_insert_position = -1, updated_var_names = None, NO_XI_FLAG = False):
    n = self.robot.get_num_pos()
    var_names = call_arguments(
        updated_var_names, "s_XImats", "s_topology_helpers")
    n = self.robot.get_num_pos()
    if not NO_XI_FLAG:
        func_def += "T *" + var_names["s_XImats_name"] + ", "
        func_params.insert(param_insert_position,"s_XImats is the (shared) memory holding the updated XI matricies for the given s_q")
    # Always emit s_topology_helpers for a uniform signature across robots. It is
    # nullptr and unused for serial chains with identical Ss (they hardcode the
    # topology into the generated indices); -Wunused-parameter is off in our builds.
    func_def += "int *" + var_names["s_topology_helpers_name"] + ", "
    func_params.insert(param_insert_position,"s_topology_helpers is the (shared) memory location for the topology_helpers (nullptr/unused for serial chains with identical Ss)")
    # DEBUG_MODE: the inner whose head this builds reads the helpers whenever the
    # robot has any, so its first body line asserts the pointer is not null (a
    # consumer that passes nullptr to a branching or non-+Z robot reads garbage
    # silently in release). gen_add_code_line emits the assert right after the
    # head line that carries this parameter name; release headers are untouched.
    if getattr(self, "DEBUG_MODE", False) and self.gen_topology_helpers_size() > 0:
        self._pending_helpers_assert = var_names["s_topology_helpers_name"]
    return func_def, func_params

def _robotModel_members(self):
    """Owned device members of robotModel<T> in construction order:
    (member, init_checked function, ctype)."""
    members = [("d_XImats", "init_XImats_checked<T>", "T"),
               ("d_topology_helpers", "init_topology_helpers_checked<T>", "int")]
    if getattr(self, "runtime_inertia", False):
        members.append(("d_inertia_params", "init_inertia_params_checked<T>", "T"))
    if getattr(self, "runtime_transform", False):
        members.append(("d_transform_params", "init_transform_params_checked<T>", "T"))
    if getattr(self, "runtime_joint_dynamics", False):
        members.append(("d_joint_dynamics_params", "init_joint_dynamics_params_checked<T>", "T"))
    if getattr(self, "runtime_armature", False):
        members.append(("d_armature_params", "init_armature_params_checked<T>", "T"))
    return members

def gen_init_robotModel(self):
    members = self._robotModel_members()
    # Best-effort release of whatever nested members a HOST-side struct owns
    # (reverse construction order; nullptr members are skipped; the first
    # cleanup error is reported through the out-params, never thrown/exited).
    # Shared by the construction rollback and by free_robotModel_checked.
    self.gen_add_func_doc("Releases the nested device arrays a host-side robotModel<T> owns (best effort, reverse order; null members skipped)",
                          [], ["h_robotModel is the host copy of the struct; members are nulled as they are released"], "the first cudaFree error (cudaSuccess if none); the failing member is named in *cleanup_op")
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("cudaError_t release_robotModel_members(robotModel<T> &h_robotModel, const char **cleanup_op = nullptr) {", True)
    self.gen_add_code_line("cudaError_t first = cudaSuccess;")
    for member, _, _ in reversed(members):
        self.gen_add_code_line("grid_cleanup_free(h_robotModel." + member + ", \"cudaFree(" + member + ")\", &first, cleanup_op); h_robotModel." + member + " = nullptr;")
    self.gen_add_code_line("return first;")
    self.gen_add_end_function()

    self.gen_add_func_doc("Library-safe initialization of the robotModel helpers in GPU memory: every owned pointer is null before the first fallible call, construction stops at the first failure, everything acquired by this attempt is released, and *out is published only on complete success (never exit/abort/cudaDeviceReset)",
                          ["The allocating device must be current; the model is bound to it (see free_robotModel_checked)"],
                          ["out receives the device-resident struct pointer (nullptr on failure)",
                           "failed_op (optional) receives a static string naming the failed operation"],
                          "cudaSuccess, or the first CUDA error (cudaErrorMemoryAllocation also stands for a failed host allocation)")
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("cudaError_t init_robotModel_checked(robotModel<T> **out, const char **failed_op = nullptr) {", True)
    self.gen_add_code_lines(["*out = nullptr;",
                             "robotModel<T> h_robotModel = {};  // every owned pointer null before any fallible work",
                             "cudaError_t e = cudaSuccess;"])
    for member, fn, _ in members:
        self.gen_add_code_line("e = " + fn + "(&h_robotModel." + member + ", failed_op);")
        self.gen_add_code_line("if (e != cudaSuccess) { release_robotModel_members<T>(h_robotModel); return e; }")
    self.gen_add_code_lines(["robotModel<T> *d_robotModel = nullptr;",
                             "e = GRID_CUDA_CALL(cudaMalloc((void**)&d_robotModel,sizeof(robotModel<T>)));",
                             "if (e != cudaSuccess) { release_robotModel_members<T>(h_robotModel); return grid_fail(failed_op, \"cudaMalloc(d_robotModel)\", e); }",
                             "e = GRID_CUDA_CALL(cudaMemcpy(d_robotModel,&h_robotModel,sizeof(robotModel<T>),cudaMemcpyHostToDevice));",
                             "if (e != cudaSuccess) { grid_cleanup_free(d_robotModel, \"cudaFree(d_robotModel)\", nullptr, nullptr); release_robotModel_members<T>(h_robotModel); return grid_fail(failed_op, \"cudaMemcpy(d_robotModel)\", e); }",
                             "e = GRID_CUDA_CALL(cudaStreamSynchronize(0));",
                             "if (e != cudaSuccess) { grid_cleanup_free(d_robotModel, \"cudaFree(d_robotModel)\", nullptr, nullptr); release_robotModel_members<T>(h_robotModel); return grid_fail(failed_op, \"cudaStreamSynchronize(robotModel)\", e); }",
                             "*out = d_robotModel;",
                             "return cudaSuccess;"])
    self.gen_add_end_function()

    # Legacy spelling: historical policy (fail-fast exit; sticky + nullptr under NO_EXIT).
    self.gen_add_func_doc("Initializes the robotModel helpers in GPU memory (legacy policy: exit on failure, or sticky first error + nullptr under GRID_GPUERRCHK_NO_EXIT; prefer init_robotModel_checked in library code)", \
                           [], [],"A pointer to the robotModel struct")
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("robotModel<T>* init_robotModel() {", True)
    self.gen_add_code_lines(legacy_wrapper_lines("robotModel<T> *d_robotModel = nullptr; const char *op = nullptr;",
                                                 "init_robotModel_checked<T>(&d_robotModel, &op)", ret="d_robotModel"))
    self.gen_add_end_function()

def gen_free_robotModel(self):
    self.gen_add_func_doc(
        "Library-safe destruction of a robotModel allocated by init_robotModel[_checked]: frees the NESTED device arrays "
        "(d_XImats / d_topology_helpers [+ any flag-gated runtime parameter tables]) AND the struct itself, without exit/abort/"
        "cudaDeviceReset. nullptr is a no-op (cudaSuccess). The struct is copied back to recover the nested pointers; if THAT "
        "copy fails nothing further is touched (documented limitation: the nested arrays cannot be recovered and leak) and the "
        "copy error is returned. Device affinity: the model must be freed with its allocating device current — a mismatch "
        "returns cudaErrorInvalidDevice and frees nothing. Cleanup continues past a failed cudaFree; the FIRST error is returned.",
        [], ["d_robotModel is a pointer returned by init_robotModel[_checked] (or nullptr)",
             "failed_op (optional) receives a static string naming the failed operation"], "cudaSuccess or the first error")
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("cudaError_t free_robotModel_checked(robotModel<T> *d_robotModel, const char **failed_op = nullptr) {", True)
    self.gen_add_code_lines([
        "if (d_robotModel == nullptr) { return cudaSuccess; }",
        "cudaPointerAttributes attr; int current_device = -1;",
        "cudaError_t e = GRID_CUDA_CALL(cudaPointerGetAttributes(&attr, d_robotModel));",
        "if (e != cudaSuccess) { return grid_fail(failed_op, \"cudaPointerGetAttributes(d_robotModel)\", e); }",
        "e = GRID_CUDA_CALL(cudaGetDevice(&current_device));",
        "if (e != cudaSuccess) { return grid_fail(failed_op, \"cudaGetDevice\", e); }",
        "if (attr.type != cudaMemoryTypeDevice || attr.device != current_device) { return grid_fail(failed_op, \"device affinity (d_robotModel was allocated on another device)\", cudaErrorInvalidDevice); }",
        "robotModel<T> h_robotModel = {};",
        "e = GRID_CUDA_CALL(cudaMemcpy(&h_robotModel, d_robotModel, sizeof(robotModel<T>), cudaMemcpyDeviceToHost));",
        "if (e != cudaSuccess) { return grid_fail(failed_op, \"cudaMemcpy(robotModel D2H; nested arrays unrecoverable)\", e); }",
        "const char *cleanup_op = nullptr;",
        "cudaError_t first = release_robotModel_members<T>(h_robotModel, &cleanup_op);",
        "if (first != cudaSuccess) { grid_fail(failed_op, cleanup_op, first); }",
        "grid_cleanup_free(d_robotModel, \"cudaFree(d_robotModel)\", &first, failed_op != nullptr && *failed_op == nullptr ? failed_op : nullptr);",
        "return first;",
    ])
    self.gen_add_end_function()

    self.gen_add_func_doc(
        "Frees a robotModel allocated by init_robotModel (legacy policy: exit on failure, or sticky first error under "
        "GRID_GPUERRCHK_NO_EXIT; prefer free_robotModel_checked in library code). A bare cudaFree(d_robotModel) frees ONLY the "
        "struct and leaks the nested arrays; this recovers them by copying the struct back to host first.",
        [], ["d_robotModel is a pointer returned by init_robotModel"], None)
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("void free_robotModel(robotModel<T> *d_robotModel) {", True)
    self.gen_add_code_lines(legacy_wrapper_lines("const char *op = nullptr;",
                                                 "free_robotModel_checked<T>(d_robotModel, &op)"))
    self.gen_add_end_function()

    # Optional owning handle: noncopyable, movable, destroys on scope exit
    # (best effort — a destructor cannot report; use release()+free_robotModel_checked
    # to observe cleanup errors).
    self.gen_add_code_lines([
        "// Owning handle for a robotModel<T>: noncopyable, movable; init() constructs via",
        "// init_robotModel_checked, free() destroys via free_robotModel_checked (reportable),",
        "// the destructor destroys best-effort, release() transfers ownership to the caller.",
        "template <typename T>",
        "struct robotModel_owner {",
        "    robotModel<T> *model = nullptr;",
        "    robotModel_owner() = default;",
        "    robotModel_owner(const robotModel_owner&) = delete;",
        "    robotModel_owner& operator=(const robotModel_owner&) = delete;",
        "    robotModel_owner(robotModel_owner &&o) noexcept : model(o.model) { o.model = nullptr; }",
        "    robotModel_owner& operator=(robotModel_owner &&o) noexcept { if (this != &o) { free(); model = o.model; o.model = nullptr; } return *this; }",
        "    ~robotModel_owner() { free(); }",
        "    __host__ cudaError_t init(const char **failed_op = nullptr) { free(); return init_robotModel_checked<T>(&model, failed_op); }",
        "    __host__ cudaError_t free(const char **failed_op = nullptr) { robotModel<T> *m = model; model = nullptr; return free_robotModel_checked<T>(m, failed_op); }",
        "    __host__ robotModel<T>* release() { robotModel<T> *m = model; model = nullptr; return m; }",
        "    __host__ robotModel<T>* get() const { return model; }",
        "};",
        "",
    ])

def gen_joint_limits_size(self):
    n = self.robot.get_num_pos()
    return 2 * n

def gen_init_joint_limits(self):
    n = self.robot.get_num_pos()

    # Walk joints tracking each one's TRUE q-offset. The old code kept only
    # revolute joints and wrote limits at the FILTERED index — on a floating
    # robot the leg limits landed on the base q-slots (0..6) and the tail
    # stayed uninitialized malloc (silent wrong-memory; GATO BUG 5, 2026-08-09).
    # Slots without a limited joint (floating base 0..6, spherical quaternions,
    # continuous, unlimited) default to +/-inf.
    limits_by_qslot = {}
    q_cursor = 0
    for j in self.robot.get_joints_ordered_by_id():
        jt = j.get_type() if hasattr(j, "get_type") else j.jtype
        if getattr(j, "is_mimic", False):
            continue  # mimics share the target joint's coordinate: no own q slot
        if jt == "floating":
            q_cursor += 7  # base pose block [xyz + quaternion], no limits
            continue
        if jt == "spherical":
            q_cursor += 4  # quaternion block, no scalar limits
            continue
        if jt == "fixed":
            continue
        # revolute / prismatic / continuous each own exactly one q slot
        if jt in ("revolute", "prismatic"):
            lims = j.get_joint_limits() if hasattr(j, "get_joint_limits") else getattr(j, "joint_limits", [])
            if lims and len(lims) >= 2:
                lo, hi = lims[0], lims[1]
            else:
                lo, hi = -float("inf"), float("inf")
            if lo is None: lo = -float("inf")
            if hi is None: hi =  float("inf")
            limits_by_qslot[q_cursor] = (lo, hi)
        q_cursor += 1
    assert q_cursor == n, (
        f"joint-limits q walk covered {q_cursor} slots but nq={n} — "
        f"a joint type is missing from the walk")

    self.gen_add_func_doc(
        "Initializes joint limits (lower/upper) in GPU memory",
        ["Memory order is lower[0..n-1], upper[0..n-1]"],
        [],
        "A device pointer to the joint limits array"
    )
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line("cudaError_t init_joint_limits_checked(T **out, const char **failed_op = nullptr) {", True)

    total_size = self.gen_joint_limits_size()
    # 2*nq scalars: a stack array — the unchecked host malloc is gone (HJCD ask).
    self.gen_add_code_line("*out = nullptr;")
    self.gen_add_code_line(f"T h_joint_limits[{total_size}];")

    for i in range(n):
        lo, hi = limits_by_qslot.get(i, (-float("inf"), float("inf")))
        # INFINITY from <math.h> (already in the emitted include block) -- grid.cuh
        # deliberately has no <limits>, and equivalence runner TUs compile it standalone.
        lo_str = ("static_cast<T>(-INFINITY)" if (lo is None or lo == -float('inf'))
                  else f"static_cast<T>({lo})")
        hi_str = ("static_cast<T>( INFINITY)" if (hi is None or hi ==  float('inf'))
                  else f"static_cast<T>({hi})")
        self.gen_add_code_line(f"h_joint_limits[{i}] = {lo_str};")
        self.gen_add_code_line(f"h_joint_limits[{i + n}] = {hi_str};")

    self.gen_checked_table_tail("h_joint_limits", "d_joint_limits", str(total_size), "T", host_freed=False,
                                wait_before_publish=True)
    self.gen_legacy_init_wrapper("init_joint_limits", "T")
