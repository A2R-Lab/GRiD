"""World-fixed MuJoCo wrench (``xfrc_applied``) for the MuJoCo interfaces.

Reference and oracle: ``RBDReference/equivalents/mujoco_wrench.py``.

Input, per body ``i``: ``xfrc[i] = [F_i; T_i]``, world-aligned, acting at the
point ``x_i = p_i + R_i c_i`` and held fixed in the world. ``c_i`` is a
link-frame constant baked here: the centre of mass of the project body (links
joined by fixed joints are already merged into it), which is where MuJoCo
applies ``xfrc_applied`` on a model loaded from the same URDF.

Conversion to the link-frame ``[angular; linear]`` wrench at the link origin
that every force-consuming inner already reads through ``d_f_ext``:

    f_l = R_i^T F_i,    t_l = R_i^T T_i + c_i x f_l,    f_link[i] = [t_l; f_l]

``R_i^T`` is the product of the rotation blocks of the spatial transforms on
the path from the root to body ``i``; those blocks are the top-left 3x3 of the
``X`` matrices already in ``s_XImats`` for the current configuration. One
thread owns one body and walks a baked ancestor list, so the conversion needs
no scratch memory, has one writer per output and may run in place.

Because it only reads ``s_XImats``, an integrator can call it again after each
stage's transform update, which is what keeps the force fixed in the world
across the stages (``integrator_world_wrench_*`` in ``_integrator.py``).
"""
import numpy as np

from grid_codegen.kernel_sigs import kernel_definition


def world_wrench_points(robot):
    """Link-frame application point of each project body: its centre of mass,
    read from the spatial inertia exactly as the reference does."""
    points = []
    for body in range(robot.get_num_bodies()):
        inertia = np.asarray(robot.get_Imat_by_id(body), dtype=np.float64)
        mass = float(inertia[5, 5])
        point = [0.0, 0.0, 0.0]
        if mass > 0.0:
            mcx = inertia[:3, 3:]   # m * skew(c)
            point = [float(mcx[2, 1]) / mass, float(mcx[0, 2]) / mass, float(mcx[1, 0]) / mass]
        points.extend(point)
    return points


def world_wrench_chains(robot):
    """Baked ancestor lists: for body ``b`` the joint ids from the root down to
    ``b`` are ``chain[start[b]:start[b + 1]]``."""
    start, chain = [0], []
    for body in range(robot.get_num_bodies()):
        path, joint = [], body
        while joint != -1:
            path.append(int(joint))
            joint = robot.get_parent_id(joint)
        chain.extend(reversed(path))
        start.append(len(chain))
    return start, chain


def _emit_tables(self):
    start, chain = world_wrench_chains(self.robot)
    self.gen_add_code_line("// application point per body, link frame: the centre of mass of the project body")
    self.gen_bake_const_array("ww_point", world_wrench_points(self.robot), "T")
    self.gen_add_code_line("// joints from the root down to each body: ww_chain[ww_chain_start[b] .. ww_chain_start[b+1])")
    self.gen_bake_const_array("ww_chain_start", start, "int")
    self.gen_bake_const_array("ww_chain", chain, "int")


def _emit_rotate_into_link(self, names):
    """Rotate world 3-vectors held in registers into body ``b``'s frame."""
    first = "ww_chain_start[b]"
    if self.robot.floating_base:
        # Every chain starts at the free joint, whose X slot keeps the base rotation
        # R (link to world) in its upper-left block (the dynamics sweeps read that
        # slot through their own root special case): apply R^T, then walk the rest.
        self.gen_add_code_line("{ const T *E = &s_XImats[0];   // free joint: upper-left block is R (link to world); apply R^T")
        for v in names:
            self.gen_add_code_lines([
                "  { const T r0 = fma(E[0], " + v + "0, fma(E[1], " + v + "1, E[2] * " + v + "2));",
                "    const T r1 = fma(E[6], " + v + "0, fma(E[7], " + v + "1, E[8] * " + v + "2));",
                "    const T r2 = fma(E[12], " + v + "0, fma(E[13], " + v + "1, E[14] * " + v + "2));",
                "    " + v + "0 = r0; " + v + "1 = r1; " + v + "2 = r2; }",
            ])
        self.gen_add_code_line("}")
        first = "ww_chain_start[b] + 1"
    self.gen_add_code_line("for (int a = " + first + "; a < ww_chain_start[b + 1]; a++) {", True)
    self.gen_add_code_line("const T *E = &s_XImats[36 * ww_chain[a]];   // rotation block of X, column-major")
    for v in names:
        self.gen_add_code_lines([
            "{ const T r0 = fma(E[0], " + v + "0, fma(E[6], " + v + "1, E[12] * " + v + "2));",
            "  const T r1 = fma(E[1], " + v + "0, fma(E[7], " + v + "1, E[13] * " + v + "2));",
            "  const T r2 = fma(E[2], " + v + "0, fma(E[8], " + v + "1, E[14] * " + v + "2));",
            "  " + v + "0 = r0; " + v + "1 = r1; " + v + "2 = r2; }",
        ])
    self.gen_add_end_control_flow()


def gen_xfrc_to_link_wrench_inner(self):
    NB = self.robot.get_num_bodies()
    self.gen_add_func_doc(
        "World-fixed MuJoCo wrench (xfrc_applied) -> link-frame wrench at the link origin",
        ["f_l = R^T F, t_l = R^T T + c x f_l, output [t_l; f_l], with c the baked centre of mass of the body",
         "Assumes s_XImats is updated for the configuration the wrench is applied at",
         "One thread per body and no scratch: d_f_link may alias d_xfrc (in-place conversion)"],
        ["d_f_link is the output, GLOBAL, body-major 6*NUM_BODIES = " + str(6 * NB) + ", [angular; linear] in each link frame",
         "d_xfrc is the input, body-major 6*NUM_BODIES, [force; torque] world-aligned at each body centre of mass",
         "s_XImats is the (shared) memory holding the updated XI matricies for the configuration"], None)
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void xfrc_to_link_wrench_inner(T *d_f_link, const T *d_xfrc, const T *s_XImats) {", True)
    _emit_tables(self)
    self.gen_add_parallel_loop("b", str(NB))
    self.gen_add_code_lines([
        "T f0 = d_xfrc[6*b + 0], f1 = d_xfrc[6*b + 1], f2 = d_xfrc[6*b + 2];",
        "T t0 = d_xfrc[6*b + 3], t1 = d_xfrc[6*b + 4], t2 = d_xfrc[6*b + 5];",
    ])
    _emit_rotate_into_link(self, ("f", "t"))
    self.gen_add_code_lines([
        "const T c0 = ww_point[3*b + 0], c1 = ww_point[3*b + 1], c2 = ww_point[3*b + 2];",
        "// move the torque from the application point to the link origin",
        "d_f_link[6*b + 0] = t0 + fma(c1, f2, -(c2 * f1));",
        "d_f_link[6*b + 1] = t1 + fma(c2, f0, -(c0 * f2));",
        "d_f_link[6*b + 2] = t2 + fma(c0, f1, -(c1 * f0));",
        "d_f_link[6*b + 3] = f0;",
        "d_f_link[6*b + 4] = f1;",
        "d_f_link[6*b + 5] = f2;",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()


def gen_xfrc_to_link_wrench_kernel(self):
    nq = self.robot.get_num_pos()
    NB = self.robot.get_num_bodies()
    self.gen_add_func_doc(
        "Converts a batch of world-fixed MuJoCo wrenches to link-frame wrenches, in place",
        ["Row k of d_f_ext holds xfrc for sample k on entry and the link-frame wrench on exit"],
        ["d_f_ext is the GLOBAL force buffer, 6*NUM_BODIES = " + str(6 * NB) + " per sample",
         "d_q is the vector of joint positions per sample",
         "stride_q is the stride between each q",
         "d_robotModel is the pointer to the initialized model specific helpers on the GPU (XImats, topology_helpers, etc.)",
         "NUM_TIMESTEPS is the number of samples"], None)
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__global__")
    self.gen_add_code_line(kernel_definition("xfrc_to_link_wrench"), True)
    layout = self.gen_XImats_helpers_temp_shared_memory_code(
        self.gen_load_update_XImats_helpers_temp_mem_size(), extra_t_buffers=[("s_q", nq)])
    self.gen_add_parallel_loop("k", "NUM_TIMESTEPS", block_level=True)
    self.gen_kernel_load_inputs("q", str(nq), stride="stride_q")
    self.gen_load_update_XImats_helpers_function_call()
    self.gen_add_sync()
    self.gen_add_code_line("T *d_f_ext_k = d_f_ext + static_cast<size_t>(k) * 6 * NUM_BODIES;")
    self.gen_add_code_line("xfrc_to_link_wrench_inner<T>(d_f_ext_k, d_f_ext_k, s_XImats);")
    self.gen_add_end_control_flow()
    self.gen_add_end_function()
    t_count = sum(int(n) for _, n in layout.t_buffers) + int(layout.ximat_size) + int(layout.temp_mem_size)
    self.gen_add_code_line(
        "template <typename T> __host__ __device__ constexpr size_t XFRC_TO_LINK_WRENCH_DYNAMIC_SHARED_MEM_BYTES() { "
        "return grid_shared_arena_bytes<T>(" + str(t_count) + ", " + str(int(layout.topology_count)) + "); }")


# ---------------------------------------------------------------------------
# First order: C = d(tau_ext)/dq for a wrench held fixed in the world, with
# tau = ID - tau_ext. World-frame closed form (reference:
# mujoco_wrench.applied_force_world_form, order 1). Spatial vectors are
# [angular; linear] about one common point with world-aligned axes: the world
# origin on a fixed base, the base origin on a floating base. The pairings
# below do not depend on that point, and positions measured from the base keep
# single precision independent of the distance of the base from the world
# origin (moments about the world origin lose it in proportion to that
# distance).
#
#   column a on body b(a):   s_a = [R S_w ; R S_v + p x (R S_w)]
#   W_a = sum over bodies i at or below b(a) of [T_i + x_i x F_i ; F_i]
#   moving column m turns every column at or below it, D_m s_a = crm(s_m) s_a,
#   and carries every point at or below it, D_m x_i = w_m x x_i + v_m
#   C[a, m] = (D_m s_a) . W_a + s_a . (D_m W_a)
#
# Columns are physical joint axes; mimic joints fold into their tangent slot
# with their constant multiplier, once per index.
# ---------------------------------------------------------------------------
def world_wrench_columns(robot):
    """One column per physical joint axis: (body, tangent slot, multiplier, S[6])."""
    columns = []
    for body in range(robot.get_num_bodies()):
        joint = robot.get_joint_by_id(body)
        alpha = float(joint.get_mimic_multiplier()) if getattr(joint, "is_mimic", False) else 1.0
        slots = robot.get_joint_index_v(body)
        slots = [int(k) for k in slots] if isinstance(slots, (list, tuple, np.ndarray)) else [int(slots)]
        S = np.asarray(robot.get_S_by_id(body), dtype=np.float64)
        S = S.reshape(-1, 1) if S.ndim == 1 else S
        if S.shape[1] != len(slots):
            raise NotImplementedError(f"joint {body}: {S.shape[1]} motion columns for {len(slots)} tangent slots")
        for col, slot in enumerate(slots):
            columns.append((body, slot, alpha, [float(v) for v in S[:, col]]))
    return columns


def world_wrench_gradient_supported(robot):
    """The closed form covers constant motion subspaces and constant mimic
    multipliers; polynomial couplings are outside it (as on the reference)."""
    for body in range(robot.get_num_bodies()):
        joint = robot.get_joint_by_id(body)
        if getattr(joint, "is_mimic", False) and not joint.is_linear_coupling():
            return False
    try:
        world_wrench_columns(robot)
    except NotImplementedError:
        return False
    return True


def _emit_world_form_prologue(self, key, *, runtime_point=False, wrench=True):
    """Open kernel ``key`` and fill, per sample, the world-aligned frame of every
    body (``s_frame``, ``s_x``; positions from the world origin on a fixed base
    and from the base origin on a floating base) and the motion vector and
    subtree wrench of every joint column (``s_col``, ``s_W``). Leaves the sample
    loop open and returns the arena layout. Shared by the first- and
    second-order kernels.

    ``runtime_point`` reads the application points from the kernel's
    ``d_point`` argument when it is not null (the baked centres of mass
    otherwise). ``wrench=False`` leaves out the applied rows and ``s_W`` for a
    kernel that needs the frames and the motion vectors only."""
    pt = "ww_pt" if runtime_point else "ww_point"
    robot = self.robot
    nq, nv, NB = robot.get_num_pos(), robot.get_num_vel(), robot.get_num_bodies()
    columns = world_wrench_columns(robot)
    nc = len(columns)
    start, chain = world_wrench_chains(robot)
    ancestors = [set(chain[start[b]:start[b + 1]]) for b in range(NB)]
    below = [1 if j in ancestors[i] else 0 for i in range(NB) for j in range(NB)]   # [NB*i + j]: i at or below j
    sub_start, sub = [0], []
    for b in range(NB):
        sub.extend(i for i in range(NB) if b in ancestors[i])
        sub_start.append(len(sub))
    slot_start, slot_cols = [0], []
    for k in range(nv):
        slot_cols.extend(a for a, col in enumerate(columns) if col[1] == k)
        slot_start.append(len(slot_cols))
    floating = bool(robot.floating_base)

    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__global__")
    self.gen_add_code_line(kernel_definition(key), True)
    layout = self.gen_XImats_helpers_temp_shared_memory_code(
        self.gen_load_update_XImats_helpers_temp_mem_size(),
        extra_t_buffers=[("s_q", nq), ("s_frame", 12 * NB), ("s_x", 3 * NB), ("s_col", 6 * nc)]
        + ([("s_W", 6 * nc)] if wrench else []))
    _emit_tables(self)
    self.gen_bake_const_array("wc_body", [c[0] for c in columns], "int")
    self.gen_bake_const_array("wc_alpha", [c[2] for c in columns], "T")
    self.gen_bake_const_array("wc_S", [v for c in columns for v in c[3]], "T")
    self.gen_add_code_line("// wb_below[NUM_BODIES*i + j]: body i is body j or one of its descendants")
    self.gen_bake_const_array("wb_below", below, "int")
    self.gen_bake_const_array("wb_sub_start", sub_start, "int")
    self.gen_bake_const_array("wb_sub", sub, "int")
    self.gen_add_code_line("// physical columns folded into each tangent slot")
    self.gen_bake_const_array("ws_col_start", slot_start, "int")
    self.gen_bake_const_array("ws_col", slot_cols, "int")
    self.gen_add_parallel_loop("k", "NUM_TIMESTEPS", block_level=True)
    self.gen_kernel_load_inputs("q", str(nq), stride="stride_q")
    self.gen_load_update_XImats_helpers_function_call()
    self.gen_add_sync()
    if wrench:
        self.gen_add_code_line("const T *d_xfrc_k = d_xfrc + static_cast<size_t>(k) * 6 * NUM_BODIES;")
    if runtime_point:
        self.gen_add_code_line("// a caller's table (3 per body, one table per sample) replaces the baked points")
        self.gen_add_code_line("const T *ww_pt = d_point ? d_point + static_cast<size_t>(k) * 3 * NUM_BODIES : ww_point;")
    # frame of every body: R (link to world, row-major) and origin p; application point x
    self.gen_add_code_line("// world rotation R (link to world), origin p and application point x of every body"
                           + (", positions measured from the base origin" if floating else ""))
    self.gen_add_parallel_loop("b", str(NB))
    self.gen_add_code_lines([
        "T R[9] = {static_cast<T>(1), static_cast<T>(0), static_cast<T>(0), static_cast<T>(0), static_cast<T>(1), static_cast<T>(0), static_cast<T>(0), static_cast<T>(0), static_cast<T>(1)};",
        "T p[3] = {static_cast<T>(0), static_cast<T>(0), static_cast<T>(0)};",
        "for (int a = ww_chain_start[b]; a < ww_chain_start[b + 1]; a++) {", True,
        "const T *X = &s_XImats[36 * ww_chain[a]];   // [E 0; -E rx E], column-major, E = child-from-parent rotation",
    ])
    if floating:
        self.gen_add_code_lines([
            "if (ww_chain[a] == 0) {", True,
            "// free joint: the X slot keeps the base rotation R (link to world) itself in its",
            "// upper-left block. The origin stays at the base (p = 0), not at the world origin:",
            "// every output pairs motion vectors with wrenches about one common point and does",
            "// not depend on that point, so the base position is left out and the result is the",
            "// same bits wherever the base is",
            "for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) { R[3*i + j] = X[6*j + i]; } }",
            "continue;",
        ])
        self.gen_add_end_control_flow()
    self.gen_add_code_lines([
        "// r = vee(-E^T B) with B the lower-left block: the child origin in the parent frame, r = (m21, m02, m10)",
        "const T m21 = -(X[12]*X[9] + X[13]*X[10] + X[14]*X[11]);",
        "const T m02 = -(X[0]*X[15] + X[1]*X[16] + X[2]*X[17]);",
        "const T m10 = -(X[6]*X[3] + X[7]*X[4] + X[8]*X[5]);",
        "p[0] += R[0]*m21 + R[1]*m02 + R[2]*m10;",
        "p[1] += R[3]*m21 + R[4]*m02 + R[5]*m10;",
        "p[2] += R[6]*m21 + R[7]*m02 + R[8]*m10;",
    ])
    self.gen_add_code_lines([
        "// R <- R E^T",
        "T Rn[9];",
        "for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) {",
        "    Rn[3*i + j] = R[3*i + 0]*X[j + 0] + R[3*i + 1]*X[j + 6] + R[3*i + 2]*X[j + 12];",
        "} }",
        "for (int i = 0; i < 9; i++) { R[i] = Rn[i]; }",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_code_lines([
        "for (int i = 0; i < 9; i++) { s_frame[12*b + i] = R[i]; }",
        "for (int i = 0; i < 3; i++) {", True,
        "s_frame[12*b + 9 + i] = p[i];",
        "s_x[3*b + i] = p[i] + R[3*i + 0]*" + pt + "[3*b + 0] + R[3*i + 1]*" + pt + "[3*b + 1] + R[3*i + 2]*" + pt + "[3*b + 2];",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    # world motion vector and subtree wrench of every column
    self.gen_add_code_line("// world motion vector s and subtree wrench W of every joint column" if wrench
                           else "// world motion vector s of every joint column")
    self.gen_add_parallel_loop("a", str(nc))
    self.gen_add_code_lines([
        "const int b = wc_body[a];",
        "const T *R = &s_frame[12*b]; const T *p = &s_frame[12*b + 9]; const T *S = &wc_S[6*a];",
        "T w[3], v[3];",
        "for (int i = 0; i < 3; i++) {", True,
        "w[i] = R[3*i + 0]*S[0] + R[3*i + 1]*S[1] + R[3*i + 2]*S[2];",
        "v[i] = R[3*i + 0]*S[3] + R[3*i + 1]*S[4] + R[3*i + 2]*S[5];",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_code_lines([
        "s_col[6*a + 0] = w[0]; s_col[6*a + 1] = w[1]; s_col[6*a + 2] = w[2];",
        "s_col[6*a + 3] = v[0] + (p[1]*w[2] - p[2]*w[1]);",
        "s_col[6*a + 4] = v[1] + (p[2]*w[0] - p[0]*w[2]);",
        "s_col[6*a + 5] = v[2] + (p[0]*w[1] - p[1]*w[0]);",
    ])
    if wrench:
        self.gen_add_code_lines([
            "T acc[6] = {static_cast<T>(0), static_cast<T>(0), static_cast<T>(0), static_cast<T>(0), static_cast<T>(0), static_cast<T>(0)};",
            "for (int t = wb_sub_start[b]; t < wb_sub_start[b + 1]; t++) {", True,
            "const int i = wb_sub[t]; const T *F = &d_xfrc_k[6*i]; const T *x = &s_x[3*i];",
            "acc[0] += F[3] + (x[1]*F[2] - x[2]*F[1]);",
            "acc[1] += F[4] + (x[2]*F[0] - x[0]*F[2]);",
            "acc[2] += F[5] + (x[0]*F[1] - x[1]*F[0]);",
            "acc[3] += F[0]; acc[4] += F[1]; acc[5] += F[2];",
        ])
        self.gen_add_end_control_flow()
        self.gen_add_code_line("for (int i = 0; i < 6; i++) { s_W[6*a + i] = acc[i]; }")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    return layout


def _emit_arena_constant(self, name, layout):
    t_count = sum(int(n) for _, n in layout.t_buffers) + int(layout.ximat_size) + int(layout.temp_mem_size)
    self.gen_add_code_line(
        "template <typename T> __host__ __device__ constexpr size_t " + name + "_DYNAMIC_SHARED_MEM_BYTES() { "
        "return grid_shared_arena_bytes<T>(" + str(t_count) + ", " + str(int(layout.topology_count)) + "); }")


_POINT_DOC = "d_point is the application point of each body in its link frame, 3*NUM_BODIES per sample; null selects the baked centres of mass"


def gen_world_wrench_gradient_kernel(self, runtime_point=False):
    nv, NB = self.robot.get_num_vel(), self.robot.get_num_bodies()
    key = "world_wrench_gradient" + ("_point" if runtime_point else "")
    self.gen_add_func_doc(
        "Configuration derivative of the generalized force of a world-fixed MuJoCo wrench"
        + (", with a runtime point of application" if runtime_point else ""),
        ["C[k + NUM_VEL*m] = d tau_ext[k] / dq_m in the configuration tangent, with tau = ID - tau_ext",
         "dtau/dq = dID/dq - C and dqdd/dq = -Minv (dID/dq at the loaded qdd - C), dID/dq being the unloaded gradient; velocity blocks unchanged",
         "C is not symmetric when torques are present"],
        ["d_C is the output, NUM_VEL*NUM_VEL = " + str(nv * nv) + " per sample, column-major",
         "d_q is the vector of joint positions per sample",
         "stride_q is the stride between each q",
         "d_xfrc is the world-fixed wrench, 6*NUM_BODIES per sample, [force; torque] world-aligned at each body centre of mass"
         + (" or at d_point" if runtime_point else "")]
        + ([_POINT_DOC] if runtime_point else [])
        + ["d_robotModel is the pointer to the initialized model specific helpers on the GPU (XImats, topology_helpers, etc.)",
           "NUM_TIMESTEPS is the number of samples"], None)
    layout = _emit_world_form_prologue(self, key, runtime_point=runtime_point)
    # C, folded onto tangent slots: one thread per output entry
    self.gen_add_code_line("// C folded onto the tangent slots: one writer per entry, fixed-order sums")
    self.gen_add_code_line("T *d_C_k = &d_C[static_cast<size_t>(k) * " + str(nv * nv) + "];")
    self.gen_add_parallel_loop("ind", str(nv * nv))
    self.gen_add_code_lines([
        "const int row = ind % " + str(nv) + "; const int col = ind / " + str(nv) + ";",
        "T total = static_cast<T>(0);",
        "for (int ta = ws_col_start[row]; ta < ws_col_start[row + 1]; ta++) {", True,
        "const int a = ws_col[ta]; const int ba = wc_body[a];",
        "const T *sa = &s_col[6*a]; const T *Wa = &s_W[6*a];",
        "for (int tm = ws_col_start[col]; tm < ws_col_start[col + 1]; tm++) {", True,
        "const int m = ws_col[tm]; const int bm = wc_body[m];",
        "const T *sm = &s_col[6*m];",
        "T val = static_cast<T>(0);",
        "if (wb_below[" + str(NB) + "*ba + bm]) {", True,
        "// (D_m s_a) . W_a with D_m s_a = crm(s_m) s_a",
        "const T dw0 = sm[1]*sa[2] - sm[2]*sa[1], dw1 = sm[2]*sa[0] - sm[0]*sa[2], dw2 = sm[0]*sa[1] - sm[1]*sa[0];",
        "const T dv0 = (sm[4]*sa[2] - sm[5]*sa[1]) + (sm[1]*sa[5] - sm[2]*sa[4]);",
        "const T dv1 = (sm[5]*sa[0] - sm[3]*sa[2]) + (sm[2]*sa[3] - sm[0]*sa[5]);",
        "const T dv2 = (sm[3]*sa[1] - sm[4]*sa[0]) + (sm[0]*sa[4] - sm[1]*sa[3]);",
        "val += dw0*Wa[0] + dw1*Wa[1] + dw2*Wa[2] + dv0*Wa[3] + dv1*Wa[4] + dv2*Wa[5];",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_code_lines([
        "// s_a . (D_m W_a): the points below both columns move with column m",
        "const int lower = wb_below[" + str(NB) + "*ba + bm] ? ba : (wb_below[" + str(NB) + "*bm + ba] ? bm : -1);",
        "if (lower >= 0) {", True,
        "T g0 = static_cast<T>(0), g1 = static_cast<T>(0), g2 = static_cast<T>(0);",
        "for (int t = wb_sub_start[lower]; t < wb_sub_start[lower + 1]; t++) {", True,
        "const int i = wb_sub[t]; const T *F = &d_xfrc_k[6*i]; const T *x = &s_x[3*i];",
        "const T d0 = (sm[1]*x[2] - sm[2]*x[1]) + sm[3], d1 = (sm[2]*x[0] - sm[0]*x[2]) + sm[4], d2 = (sm[0]*x[1] - sm[1]*x[0]) + sm[5];",
        "g0 += d1*F[2] - d2*F[1]; g1 += d2*F[0] - d0*F[2]; g2 += d0*F[1] - d1*F[0];",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_code_line("val += sa[0]*g0 + sa[1]*g1 + sa[2]*g2;")
    self.gen_add_end_control_flow()
    self.gen_add_code_line("total += wc_alpha[a] * wc_alpha[m] * val;")
    self.gen_add_end_control_flow()
    self.gen_add_end_control_flow()
    self.gen_add_code_line("d_C_k[ind] = total;")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_control_flow()
    self.gen_add_end_function()
    _emit_arena_constant(self, key.upper(), layout)


# ---------------------------------------------------------------------------
# Second order: H[k, m, l] = d C[k, m] / dq_l for a wrench held fixed in the
# world, so that d2tau/dq2 = (unloaded) - H; the other second-order blocks of
# inverse dynamics do not change (reference:
# mujoco_wrench.applied_force_world_form, order 2). With D_m s_a and D_m x_i
# as above and D_m W_a = sum_i [(D_m x_i) x F_i ; 0] over bodies below both,
#
#   H[a, m, l] = (D_l D_m s_a) . W_a + (D_m s_a) . (D_l W_a)
#              + (D_l s_a) . (D_m W_a) + s_a . (D_l D_m W_a)
#   D_l D_m s_a = crm(D_l s_m) s_a + crm(s_m) D_l s_a      (a at or below m)
#   D_l D_m x_i = (D_l w_m) x x_i + w_m x (D_l x_i) + D_l v_m   (i at or below m)
#
# H is not symmetric in (m, l) when a free or spherical joint is present: the
# tangent directions of a rotation do not commute.
# ---------------------------------------------------------------------------
def gen_world_wrench_hessian_kernel(self, runtime_point=False):
    nv, NB = self.robot.get_num_vel(), self.robot.get_num_bodies()
    key = "world_wrench_hessian" + ("_point" if runtime_point else "")
    if not runtime_point:
        self.gen_add_func_doc(
            "Spatial motion cross product crm(a) b for [angular; linear] vectors", [],
            ["out is the 6-vector result", "a, b are the 6-vector operands"], None)
        self.gen_add_code_lines([
            "template <typename T>",
            "__device__ __forceinline__",
            "void world_wrench_crm(T *out, const T *a, const T *b) {", True,
            "out[0] = a[1]*b[2] - a[2]*b[1]; out[1] = a[2]*b[0] - a[0]*b[2]; out[2] = a[0]*b[1] - a[1]*b[0];",
            "out[3] = (a[4]*b[2] - a[5]*b[1]) + (a[1]*b[5] - a[2]*b[4]);",
            "out[4] = (a[5]*b[0] - a[3]*b[2]) + (a[2]*b[3] - a[0]*b[5]);",
            "out[5] = (a[3]*b[1] - a[4]*b[0]) + (a[0]*b[4] - a[1]*b[3]);",
        ])
        self.gen_add_end_function()
    self.gen_add_func_doc(
        "Second configuration derivative of the generalized force of a world-fixed MuJoCo wrench"
        + (", with a runtime point of application" if runtime_point else ""),
        ["H[k + NUM_VEL*(m + NUM_VEL*l)] = d/dq_l (d tau_ext[k] / dq_m) in the configuration tangent, with tau = ID - tau_ext",
         "d2tau/dq2 = (unloaded d2ID/dq2) - H; the velocity, mixed and dM/dq blocks do not change",
         "H is not symmetric in (m, l) when a free or spherical joint is present"],
        ["d_H is the output, NUM_VEL^3 = " + str(nv ** 3) + " per sample",
         "d_q is the vector of joint positions per sample",
         "stride_q is the stride between each q",
         "d_xfrc is the world-fixed wrench, 6*NUM_BODIES per sample, [force; torque] world-aligned at each body centre of mass"
         + (" or at d_point" if runtime_point else "")]
        + ([_POINT_DOC] if runtime_point else [])
        + ["d_robotModel is the pointer to the initialized model specific helpers on the GPU (XImats, topology_helpers, etc.)",
           "NUM_TIMESTEPS is the number of samples"], None)
    layout = _emit_world_form_prologue(self, key, runtime_point=runtime_point)
    below = lambda i, j: "wb_below[" + str(NB) + "*" + i + " + " + j + "]"
    zero3 = "{static_cast<T>(0), static_cast<T>(0), static_cast<T>(0)}"
    zero6 = "{static_cast<T>(0), static_cast<T>(0), static_cast<T>(0), static_cast<T>(0), static_cast<T>(0), static_cast<T>(0)}"
    self.gen_add_code_line("// H folded onto the tangent slots: one writer per entry, fixed-order sums")
    self.gen_add_code_line("T *d_H_k = &d_H[static_cast<size_t>(k) * " + str(nv ** 3) + "];")
    self.gen_add_parallel_loop("ind", str(nv ** 3))
    self.gen_add_code_lines([
        "const int row = ind % " + str(nv) + "; const int cm = (ind / " + str(nv) + ") % " + str(nv) + "; const int cl = ind / " + str(nv * nv) + ";",
        "T total = static_cast<T>(0);",
        "for (int ta = ws_col_start[row]; ta < ws_col_start[row + 1]; ta++) {", True,
        "const int a = ws_col[ta]; const int ba = wc_body[a];",
        "const T *sa = &s_col[6*a]; const T *Wa = &s_W[6*a];",
        "for (int tm = ws_col_start[cm]; tm < ws_col_start[cm + 1]; tm++) {", True,
        "const int m = ws_col[tm]; const int bm = wc_body[m];",
        "const T *sm = &s_col[6*m];",
        "const int a_below_m = " + below("ba", "bm") + ";",
        "for (int tl = ws_col_start[cl]; tl < ws_col_start[cl + 1]; tl++) {", True,
        "const int l = ws_col[tl]; const int bl = wc_body[l];",
        "const T *sl = &s_col[6*l];",
        "// first derivatives of the motion vectors: D_m s_a, D_l s_a, D_l s_m",
        "T dam[6] = " + zero6 + "; T dal[6] = " + zero6 + "; T dml[6] = " + zero6 + ";",
        "if (a_below_m) { world_wrench_crm<T>(dam, sm, sa); }",
        "if (" + below("ba", "bl") + ") { world_wrench_crm<T>(dal, sl, sa); }",
        "if (" + below("bm", "bl") + ") { world_wrench_crm<T>(dml, sl, sm); }",
        "T val = static_cast<T>(0);",
        "if (a_below_m) {", True,
        "// (D_l D_m s_a) . W_a",
        "T t1[6]; T t2[6];",
        "world_wrench_crm<T>(t1, dml, sa); world_wrench_crm<T>(t2, sm, dal);",
        "for (int i = 0; i < 6; i++) { val += (t1[i] + t2[i]) * Wa[i]; }",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_code_lines([
        "// moments of the point motions over the bodies at or below column a:",
        "// gl = D_l W_a, gm = D_m W_a, gg = D_l D_m W_a (angular parts; the linear parts vanish)",
        "T gl[3] = " + zero3 + "; T gm[3] = " + zero3 + "; T gg[3] = " + zero3 + ";",
        "for (int t = wb_sub_start[ba]; t < wb_sub_start[ba + 1]; t++) {", True,
        "const int i = wb_sub[t]; const T *F = &d_xfrc_k[6*i]; const T *x = &s_x[3*i];",
        "T dxl[3] = " + zero3 + ";",
        "if (" + below("i", "bl") + ") {", True,
        "dxl[0] = (sl[1]*x[2] - sl[2]*x[1]) + sl[3]; dxl[1] = (sl[2]*x[0] - sl[0]*x[2]) + sl[4]; dxl[2] = (sl[0]*x[1] - sl[1]*x[0]) + sl[5];",
        "gl[0] += dxl[1]*F[2] - dxl[2]*F[1]; gl[1] += dxl[2]*F[0] - dxl[0]*F[2]; gl[2] += dxl[0]*F[1] - dxl[1]*F[0];",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_code_lines([
        "if (" + below("i", "bm") + ") {", True,
        "const T d0 = (sm[1]*x[2] - sm[2]*x[1]) + sm[3], d1 = (sm[2]*x[0] - sm[0]*x[2]) + sm[4], d2 = (sm[0]*x[1] - sm[1]*x[0]) + sm[5];",
        "gm[0] += d1*F[2] - d2*F[1]; gm[1] += d2*F[0] - d0*F[2]; gm[2] += d0*F[1] - d1*F[0];",
        "// D_l D_m x_i = (D_l w_m) x x_i + w_m x (D_l x_i) + D_l v_m",
        "const T e0 = (dml[1]*x[2] - dml[2]*x[1]) + (sm[1]*dxl[2] - sm[2]*dxl[1]) + dml[3];",
        "const T e1 = (dml[2]*x[0] - dml[0]*x[2]) + (sm[2]*dxl[0] - sm[0]*dxl[2]) + dml[4];",
        "const T e2 = (dml[0]*x[1] - dml[1]*x[0]) + (sm[0]*dxl[1] - sm[1]*dxl[0]) + dml[5];",
        "gg[0] += e1*F[2] - e2*F[1]; gg[1] += e2*F[0] - e0*F[2]; gg[2] += e0*F[1] - e1*F[0];",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_end_control_flow()
    self.gen_add_code_lines([
        "val += dam[0]*gl[0] + dam[1]*gl[1] + dam[2]*gl[2];",
        "val += dal[0]*gm[0] + dal[1]*gm[1] + dal[2]*gm[2];",
        "val += sa[0]*gg[0] + sa[1]*gg[1] + sa[2]*gg[2];",
        "total += wc_alpha[a] * wc_alpha[m] * wc_alpha[l] * val;",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_end_control_flow()
    self.gen_add_end_control_flow()
    self.gen_add_code_line("d_H_k[ind] = total;")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_control_flow()
    self.gen_add_end_function()
    _emit_arena_constant(self, key.upper(), layout)


# ---------------------------------------------------------------------------
# The map from the applied rows to the generalized force, G = d tau_ext / d xfrc
# (tau_ext = G xfrc, linear in the rows): for a column a on body b(a) and a
# body i at or below b(a),
#
#   G[a, F_i] = v_a + w_a x x_i        G[a, T_i] = w_a
#
# with s_a = [w_a; v_a] the world motion vector and x_i the application point.
# This is the power pairing F . (velocity of the point) + T . (angular
# velocity). Its transpose pulls a joint-space cotangent back onto the rows,
# which is what differentiating through a world-fixed load needs. Reference:
# mujoco_wrench.xfrc_gradient, dtau_dxfrc = -G.
# ---------------------------------------------------------------------------
def gen_world_wrench_jacobian_kernel(self):
    nv, NB = self.robot.get_num_vel(), self.robot.get_num_bodies()
    self.gen_add_func_doc(
        "Generalized force of a world-fixed MuJoCo wrench per unit applied row",
        ["G[k + NUM_VEL*(6*i + r)] = d tau_ext[k] / d xfrc[i][r], with tau_ext = G xfrc and tau = ID - tau_ext",
         "force columns hold the world velocity of the application point per unit joint velocity, torque columns the angular velocity",
         "one writer per entry, fixed-order sums"],
        ["d_G is the output, NUM_VEL*6*NUM_BODIES = " + str(nv * 6 * NB) + " per sample, column-major",
         "d_q is the vector of joint positions per sample",
         "stride_q is the stride between each q",
         _POINT_DOC,
         "d_robotModel is the pointer to the initialized model specific helpers on the GPU (XImats, topology_helpers, etc.)",
         "NUM_TIMESTEPS is the number of samples"], None)
    layout = _emit_world_form_prologue(self, "world_wrench_jacobian", runtime_point=True, wrench=False)
    self.gen_add_code_line("// G folded onto the tangent slots: one writer per entry, fixed-order sums")
    self.gen_add_code_line("T *d_G_k = &d_G[static_cast<size_t>(k) * " + str(nv * 6 * NB) + "];")
    self.gen_add_parallel_loop("ind", str(nv * 6 * NB))
    self.gen_add_code_lines([
        "const int row = ind % " + str(nv) + "; const int i = (ind / " + str(nv) + ") / 6; const int r = (ind / " + str(nv) + ") % 6;",
        "const T *x = &s_x[3*i];",
        "T total = static_cast<T>(0);",
        "for (int ta = ws_col_start[row]; ta < ws_col_start[row + 1]; ta++) {", True,
        "const int a = ws_col[ta];",
        "if (!wb_below[" + str(NB) + "*i + wc_body[a]]) { continue; }",
        "const T *sa = &s_col[6*a];",
        "T val;",
        "if (r == 0) { val = sa[3] + (sa[1]*x[2] - sa[2]*x[1]); }",
        "else if (r == 1) { val = sa[4] + (sa[2]*x[0] - sa[0]*x[2]); }",
        "else if (r == 2) { val = sa[5] + (sa[0]*x[1] - sa[1]*x[0]); }",
        "else { val = sa[r - 3]; }",
        "total += wc_alpha[a] * val;",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_code_line("d_G_k[ind] = total;")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_control_flow()
    self.gen_add_end_function()
    _emit_arena_constant(self, "WORLD_WRENCH_JACOBIAN", layout)


def gen_world_wrench(self):
    """Emit the world-wrench conversion family (needs only the XImats helpers)."""
    self.gen_add_code_line("")
    self.gen_add_code_line("// ---- world-fixed MuJoCo wrench (xfrc_applied): conversion to the link-frame force path")
    self.gen_add_code_line("#define GRID_HAS_WORLD_WRENCH 1")
    gen_xfrc_to_link_wrench_inner(self)
    gen_xfrc_to_link_wrench_kernel(self)
    if world_wrench_gradient_supported(self.robot):
        self.gen_add_code_line("#define GRID_HAS_WORLD_WRENCH_GRADIENT 1")
        gen_world_wrench_gradient_kernel(self)
        self.gen_add_code_line("#define GRID_HAS_WORLD_WRENCH_HESSIAN 1")
        gen_world_wrench_hessian_kernel(self)
        self.gen_add_code_line("// ---- world-fixed MuJoCo wrench: the map from the rows to the generalized force, and")
        self.gen_add_code_line("// the two derivative kernels with a runtime point of application")
        self.gen_add_code_line("#define GRID_HAS_WORLD_WRENCH_JACOBIAN 1")
        gen_world_wrench_jacobian_kernel(self)
        gen_world_wrench_gradient_kernel(self, runtime_point=True)
        gen_world_wrench_hessian_kernel(self, runtime_point=True)
