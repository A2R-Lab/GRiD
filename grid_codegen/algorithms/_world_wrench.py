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


def gen_world_wrench(self):
    """Emit the world-wrench conversion family (needs only the XImats helpers)."""
    self.gen_add_code_line("")
    self.gen_add_code_line("// ---- world-fixed MuJoCo wrench (xfrc_applied): conversion to the link-frame force path")
    self.gen_add_code_line("#define GRID_HAS_WORLD_WRENCH 1")
    gen_xfrc_to_link_wrench_inner(self)
    gen_xfrc_to_link_wrench_kernel(self)
