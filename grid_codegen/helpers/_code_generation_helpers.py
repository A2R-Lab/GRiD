import os
import re
from typing import NamedTuple

# GRID_NO_LICM_BARRIER=1 suppresses the anti-LICM machinery (volatile input
# reload, rep-stomp, output->input feedback, syncthreads-protected output write)
# emitted by gen_anti_licm_input_reload + gen_anti_licm_output_write. Use this
# when ptxas hangs on floating-base kernels on older toolkits/GPUs (we've seen
# this on sm_86 with stock CUDA). Batch timings (N=16..256) are unaffected;
# single-call timings on _single_timing kernels may LICM-elide and report
# sub-microsecond nonsense values for ABA/FD/MINV/CRBA/ID/EE_POSE.
# Read at call time, not import time, so CLI flags in grid/run.py can set it
# after this module is already imported.
def _no_licm_barrier() -> bool:
    return os.environ.get("GRID_NO_LICM_BARRIER", "0") == "1"


def robot_has_mimic_joints(self):
    """True if the model has any URDF ``<mimic>`` joint.

    This is the master gate for every mimic-aware codegen branch: when False,
    every emit site below MUST produce character-identical CUDA to the legacy
    (pre-mimic) codegen, so non-mimic robots' generated headers are byte-
    identical (=> identical PTX => no perf regression). When True, the codegen
    folds mimic joints into their target's velocity slot exactly as the
    mimic-aware RBDReference does.
    """
    return any(getattr(j, "is_mimic", False) for j in self.robot.joints)

def gen_vaf_band_size(self, width):
    """Element count of a caller-placed s_vaf band (v, a and f, six scalars each).

    inverse_dynamics_inner indexes the band by body. A robot with follower
    joints has more bodies than coordinates, so its band holds 18 per body;
    any other robot keeps 18 per `width` (the coordinate count the wrapper
    already carried, never smaller than its body count). The kernels carve the
    band with this count and the device documentation prints the same count."""
    return 18 * (self.robot.get_num_joints() if self.robot_has_mimic_joints() else width)

def gen_vaf_band_doc(self, width, width_name):
    """The size clause of a caller-placed s_vaf band: its symbolic form in the
    header's constants and the count gen_vaf_band_size carves."""
    label = "18*NUM_BODIES" if self.robot_has_mimic_joints() else "18*" + width_name
    return "size " + label + " = " + str(self.gen_vaf_band_size(width))

def _v_slot_cpp(self, jid):
    """Return the (single) reduced velocity-space slot index for body ``jid``.

    For a non-mimic joint this is its own dense v-offset, which equals ``jid``
    for fixed-base single-DoF chains and ``jid + 5`` for floating-base ones —
    i.e. byte-identical to the legacy hardcoded index. For a mimic joint it is
    the mimicked target's v-slot (mimic + target share one generalized
    coordinate). Asserts single-DoF: multi-DoF mimic joints don't exist in the
    URDF spec, and the floating root (the only multi-DoF joint) is never mimic.
    """
    inds = self.robot.get_joint_index_v(jid)
    if isinstance(inds, (list, tuple)):
        assert len(inds) == 1, (
            "_v_slot_cpp assumes a single-DoF joint; got multi-DoF v-index "
            + str(inds) + " for jid " + str(jid)
        )
        return inds[0]
    return inds

def _alpha_for_jid(self, jid):
    """Return body ``jid``'s mimic multiplier (1.0 for non-mimic joints).

    Mirrors RBDReference._mimic_multiplier: a mimic joint's generalized
    velocity is ``multiplier * v_target``, so every ``qd``/``qdd`` read and
    every ``c``/``M`` write for the body is scaled by this factor.
    """
    j = self.robot.get_joint_by_id(jid)
    if getattr(j, "is_mimic", False):
        if not j.is_linear_coupling():
            # A polynomial follower's multiplier varies with its leader: no
            # literal exists. The sizing walks (arena layout, temp sizes, job
            # tables) only need "owns a column" (nonzero), so they get a unit
            # VariableAlpha; sites that EMIT arithmetic test _alpha_is_variable
            # and read alpha(q) through _coupling_alpha_cpp. Algorithms whose
            # emitters still bake the literal are refused in gen_all_code.
            return VariableAlpha(1.0)
        return float(j.get_mimic_multiplier())
    return 1.0


class VariableAlpha(float):
    """Placeholder multiplier of a polynomial follower (value 1.0 for sizing);
    never a valid literal to bake. Test with _alpha_is_variable."""
    variable = True


def _alpha_is_variable(self, jid):
    return isinstance(self._alpha_for_jid(jid), VariableAlpha)


def robot_has_variable_couplings(self):
    """True if any follower joint's fold multiplier varies with its leader
    (the polynomial coupling kind, 2026-11-03). Every emit site below this
    gate keeps the linear (literal alpha) path byte-identical and evaluates
    alpha(q), alpha'(q), alpha''(q) at runtime from the leader's q only when
    this is True."""
    return any(getattr(j, "is_mimic", False) and not j.is_linear_coupling()
               for j in self.robot.joints)


def _coupling_leader_qslot(self, jid):
    j = self.robot.get_joint_by_id(jid)
    slot = self.robot.get_joint_index_q(int(j.get_mimic_target_id()))
    if isinstance(slot, (list, tuple)):
        slot = slot[0]
    return int(slot)


def _coupling_alpha_cpp(self, jid, q_name="s_q", order=0):
    """C expression for body jid's fold multiplier dq_jid/dq_leader (order 0)
    or its first/second derivative against the leader coordinate (orders 1,
    2): a literal for non-mimic and linear followers, a call of the baked
    polynomial evaluator (gen_coupling_evaluators) for a polynomial follower."""
    j = self.robot.get_joint_by_id(jid)
    if not getattr(j, "is_mimic", False):
        return "static_cast<T>(1)" if order == 0 else "static_cast<T>(0)"
    if j.is_linear_coupling():
        return ("static_cast<T>(" + repr(float(j.get_mimic_multiplier())) + ")") if order == 0 else "static_cast<T>(0)"
    suffix = ("", "_d", "_dd")[order]
    return "grid_coupling_alpha" + suffix + "_" + str(jid) + "<T>(" + q_name + ")"


def _jd_fold_cpp(self, jid, alpha, b, fr, q_name="s_q"):
    """C expressions (damping, friction) of body jid's joint-dynamics
    coefficients in its reduced slot: alpha^2 b and |alpha| fr
    (_jd_alpha_fold). A linear follower or an independent joint gets the
    folded literal; a polynomial follower evaluates alpha(q_l) through the
    baked evaluator, so the expressions read q_name."""
    if not self._alpha_is_variable(jid):
        from ._topology_helpers import _jd_alpha_fold
        b_fold, f_fold = _jd_alpha_fold(alpha, b, fr)
        return ("static_cast<T>(" + repr(float(b_fold)) + ")",
                "static_cast<T>(" + repr(float(f_fold)) + ")")
    al = self._coupling_alpha_cpp(jid, q_name)
    return ("(" + al + " * " + al + " * static_cast<T>(" + repr(float(b)) + "))",
            "(fabs(" + al + ") * static_cast<T>(" + repr(float(fr)) + "))")


def _coupling_value_cpp(self, jid, q_name="s_q"):
    """C expression for a follower's coordinate from the reduced q."""
    j = self.robot.get_joint_by_id(jid)
    if j.is_linear_coupling():
        mult = float(j.get_mimic_multiplier()); off = float(j.get_mimic_offset())
        if j.get_mimic_target_id() == -1 or mult == 0.0:
            return "static_cast<T>(" + repr(off) + ")"
        expr = "static_cast<T>(" + repr(mult) + ") * " + q_name + "[" + str(self._coupling_leader_qslot(jid)) + "]"
        if off != 0.0:
            expr += " + static_cast<T>(" + repr(off) + ")"
        return "(" + expr + ")"
    return "grid_coupling_value_" + str(jid) + "<T>(" + q_name + ")"


def gen_alpha_table(self, name, jids, order=0):
    """Per-entry fold multipliers of the joints ``jids`` (order 0: alpha, 1:
    alpha', 2: alpha''): a baked ``static const`` table when every entry is a
    constant (byte-identical to the legacy bake), else a shared table filled
    at runtime from the leader coordinates in ``s_q`` (one thread, then a
    sync) because a polynomial follower's multiplier varies with q."""
    if not any(self._alpha_is_variable(int(j)) for j in jids):
        vals = [float(self._alpha_for_jid(int(j))) if order == 0 else 0.0 for j in jids]
        self.gen_bake_const_array(name, vals, "T")
        return
    self.gen_add_code_line("__shared__ T " + name + "[" + str(max(1, len(jids))) + "];")
    self.gen_add_serial_ops()
    for t, j in enumerate(jids):
        self.gen_add_code_line(name + "[" + str(t) + "] = " + self._coupling_alpha_cpp(int(j), order=order) + ";")
    self.gen_add_end_control_flow()
    self.gen_add_sync()


def gen_coupling_evaluators(self):
    """Emit, once per polynomial follower, the device evaluators of its
    coordinate q = sum_i c_i (q_l - q0)^i and of alpha = dq/dq_l, alpha' and
    alpha'' (Horner on the baked coefficients, reading the leader's reduced q
    slot). Emits nothing on robots without variable couplings."""
    if not self.robot_has_variable_couplings():
        return
    self.gen_add_code_line("// polynomial coupling evaluators (closed loops by constraint embedding): q_f(q_l) and dq_f/dq_l with derivatives")
    for j in self.robot.get_joints_ordered_by_id():
        if not (getattr(j, "is_mimic", False) and not j.is_linear_coupling()):
            continue
        jid = int(j.get_id())
        c = [float(v) for v in j.get_coupling_coefficients()]
        slot = self._coupling_leader_qslot(jid)
        q0 = float(j.get_coupling_q0())
        d = "(s_q[" + str(slot) + "] - static_cast<T>(" + repr(q0) + "))"
        def lit(v):
            return "static_cast<T>(" + repr(float(v)) + ")"
        forms = {
            "value": lit(c[0]) + " + d * (" + lit(c[1]) + " + d * (" + lit(c[2]) + " + d * (" + lit(c[3]) + " + d * " + lit(c[4]) + ")))",
            "alpha": lit(c[1]) + " + d * (" + lit(2 * c[2]) + " + d * (" + lit(3 * c[3]) + " + d * " + lit(4 * c[4]) + "))",
            "alpha_d": lit(2 * c[2]) + " + d * (" + lit(6 * c[3]) + " + d * " + lit(12 * c[4]) + ")",
            "alpha_dd": lit(6 * c[3]) + " + d * " + lit(24 * c[4]),
        }
        for name, expr in forms.items():
            self.gen_add_code_line("template <typename T>")
            self.gen_add_code_line("__device__ __forceinline__")
            self.gen_add_code_line("T grid_coupling_" + name + "_" + str(jid) + "(const T *s_q) {", True)
            self.gen_add_code_line("const T d = " + d + ";")
            self.gen_add_code_line("return " + expr + ";")
            self.gen_add_end_function()


def _id_S_desc(self, jid):
    """Classify body ``jid``'s 1-DoF motion subspace for codegen dispatch.

    Returns one of:
      ("A", s_ind, s_sign) -- Tier A cardinal axis (single signed unit index);
                              the byte-identical fast path every current robot
                              takes.
      ("B", S_vec)         -- Tier B skew/general axis (dense 6-vector column,
                              >=2 nonzero entries). Consumers emit dense
                              dot/axpy/GEMV ops instead of an indexed scale.

    Only single-column (1-DoF) joints are classified here; multi-column
    planar/spherical (Tier C) is rejected upstream by _assert_single_axis_S.
    """
    if self.robot.S_is_cardinal_by_id(jid):
        return ("A", self.robot.get_S_index_by_id(jid), self.robot.get_S_sign_by_id(jid))
    return ("B", [float(v) for v in self.robot._get_flat_S_by_id(jid)])


def gen_add_code_line(self, new_code_line, add_indent_after = False):
    # In generated void wrappers a failed launch or sync must stop before
    # copy-back. Keep the public macro usable in callers with other return types.
    if new_code_line == "gpuErrchkKernel();":
        new_code_line += " if (grid_error_count() != _errors_before) { return; }"
    self._append_code(self.indent_level * "    " + new_code_line + "\n")
    if add_indent_after:
        self.indent_level += 1
    # DEBUG_MODE topology-helper null check (set by gen_insert_helpers_func_def_params
    # for the inner head being emitted): the line that opens that body is followed by
    # the assert, once.
    pending = getattr(self, "_pending_helpers_assert", None)
    if pending and new_code_line.rstrip().endswith("{") and ("int *" + pending) in new_code_line:
        self._pending_helpers_assert = None
        self._append_code(self.indent_level * "    " + "assert(" + pending + " != nullptr);  // DEBUG_MODE: TOPOLOGY_HELPERS_COUNT > 0, the caller fills the topology helpers\n")


# ── per-algorithm header fragments (M3 F0, design doc
# docs/open-tasks/header_fragments_design_2026-09-14.md) ──────────────────────
# gen_all_code drops a SENTINEL COMMENT LINE at each top-level fragment
# boundary. Sentinels (not offsets) survive the whole-file post-passes
# (_apply_host_thread_clamp_pass inserts lines, which would invalidate
# offsets). After the passes, split_fragment_sentinels() slices the stream on
# the sentinels and STRIPS them, so the final grid.cuh is byte-identical to
# the pre-F0 emission — enforced by tools/byte_gate.py and the fragment
# referee. The slice before the first sentinel is the "_prologue" fragment
# (file doc + includes, outside namespace grid).

FRAGMENT_SENTINEL = "//__GRID_FRAGMENT__ "


def gen_add_fragment_mark(self, name):
    # raw append (no indent): the sentinel is matched by lstrip().startswith,
    # but keeping it column-0 makes the stripped/kept invariant trivial.
    self._append_code(FRAGMENT_SENTINEL + name + "\n")


def split_fragment_sentinels(code_str):
    """(fragments, stripped) — fragments is an ORDERED list of (name, text)
    slices with the sentinel lines removed (an unselected group's fragment is
    the empty string); stripped is the full source minus exactly the sentinel
    LINES (built by line filtering, so it is the pre-F0 emission verbatim —
    naive re-concatenation of fragment texts is NOT the invariant: adjacent
    empty fragments would each contribute a joining newline)."""
    frags = []
    cur_name, cur = "_prologue", []
    kept = []
    for ln in code_str.split("\n"):
        if ln.lstrip().startswith(FRAGMENT_SENTINEL):
            frags.append((cur_name, "\n".join(cur)))
            cur_name, cur = ln.lstrip()[len(FRAGMENT_SENTINEL):].strip(), []
        else:
            cur.append(ln)
            kept.append(ln)
    frags.append((cur_name, "\n".join(cur)))
    names = [n for n, _ in frags]
    assert len(names) == len(set(names)), f"duplicate fragment names: {names}"
    return frags, "\n".join(kept)


# M3 F1: which fragment carries each algorithm_list key's emission. A subset
# consumer's fragment set = {_prologue, core} ∪ fragments of the CLOSURE of its
# algos (closure = GRiDCodeGenerator._normalize_codegen_algorithms — the same
# dependency expansion the emitter itself uses) ∪ {combinations, init_close}
# (+ grid_plant/collision when those namespaces are wanted). Kinematics keys
# share the ee_kinematics fragment (interleaved emission); the SO family
# shares second_order; regressor keys share regressors; centroidal quick-wins
# share centroidal. Referee: test/test_header_fragments.py keeps this map
# honest against the emitted fragments.
ALGO_TO_FRAGMENT = {
    "inverse_dynamics": "inverse_dynamics",
    "inverse_dynamics_regressor": "regressors",
    "kinetic_energy_regressor": "regressors",
    "potential_energy_regressor": "regressors",
    "minv": "minv",
    "forward_dynamics": "forward_dynamics",
    "forward_dynamics_parameter_gradient": "forward_dynamics_parameter_gradient",
    "inverse_dynamics_gradient": "inverse_dynamics_gradient",
    "inverse_dynamics_regressor_gradient": "inverse_dynamics_regressor_gradient",
    "forward_dynamics_gradient": "forward_dynamics_gradient",
    "f_ext_gradient": "f_ext_gradient",
    "aba": "aba",
    "crba": "crba",
    "integrator": "integrator",
    "integrator_gradient": "integrator",
    "integrator_with_gradient": "integrator",
    "integrator_hessian": "second_order",
    "idsva_so_body_frame": "second_order",
    "idsva_so_world_frame": "second_order",
    "fdsva_so": "second_order",
    "generalized_gravity": "centroidal",
    "nonlinear_effects": "centroidal",
    "com": "centroidal",
    "ccrba": "centroidal",
    "energy": "centroidal",
    "cmm_time_variation": "centroidal",
    "dccrba": "centroidal",
    "frame_jacobian": "frame_jacobian_family",
    "frame_jacobian_dot": "frame_jacobian_family",
    "frame_velocity": "frame_jacobian_family",
    "frame_acceleration": "frame_jacobian_family",
    "frame_velocity_gradient": "frame_jacobian_family",
    "frame_acceleration_gradient": "frame_jacobian_family",
    "osc_inertia": "frame_jacobian_family",
    "end_effector_pose": "ee_kinematics",
    "end_effector_pose_gradient": "ee_kinematics",
    "end_effector_pose_hessian": "ee_kinematics",
    "end_effector_pose_runtime": "ee_runtime",
    "end_effector_pose_gradient_runtime": "ee_runtime",
}

def gen_bake_const_array(self, name, vals, elem="int"):
    """Emit a baked compile-time constant array: `static const <elem> NAME[] = { ... };`.

    The single chokepoint for baking robot-topology constants into a kernel. `elem`:
      * "int"  -> plain integer elements (`str(int(v))`).
      * else   -> a scalar type name (usually "T"); each element is wrapped
                  `static_cast<elem>(<v:.17g>)` (full float64 round-trip precision).
    An empty `vals` emits a 1-element `{ 0 }` placeholder (a zero-size array is illegal).

    ALWAYS `static const` -> the array lives in constant/global memory, NOT the per-thread
    STACK. A non-static local `const T[]` is stack-resident, so a big robot's baked arrays
    inflate the stack frame and `cudaLaunchKernel` OOMs reserving device-wide local memory
    (agent_debugging_guide §1v). Routing every baker through here makes that trap unrepeatable."""
    if len(vals) == 0:
        vals = [0]
    if elem == "int":
        body = "{ " + ", ".join(str(int(v)) for v in vals) + " }"
        self.gen_add_code_line("static const int " + name + "[] = " + body + ";")
    else:
        body = "{ " + ", ".join("static_cast<" + elem + ">({:.17g})".format(float(v)) for v in vals) + " }"
        self.gen_add_code_line("static const " + elem + " " + name + "[] = " + body + ";")


def gen_add_code_lines(self, new_code_lines, add_indent_after = False):
    """Emit a list of code lines.

    Items are emitted in order via `gen_add_code_line`. A literal `True`
    immediately following a line is consumed and treated as that line's
    `add_indent_after` flag (i.e., opens a new indented block). This lets
    callers write `[\"if (cond) {\", True, ...]` inline rather than splitting
    out a separate `gen_add_code_line(line, True)` call.

    The trailing `add_indent_after` parameter still controls whether the
    overall block indents one more level after all lines are emitted.
    """
    i = 0
    while i < len(new_code_lines):
        line = new_code_lines[i]
        opens = (i + 1 < len(new_code_lines)) and (new_code_lines[i + 1] is True)
        if opens:
            self.gen_add_code_line(line, True)
            i += 2
        else:
            self.gen_add_code_line(line)
            i += 1
    if add_indent_after:
        self.indent_level += 1

def gen_add_end_control_flow(self):
    self.indent_level -= 1
    self.gen_add_code_line("}")

def gen_add_end_function(self):
    self.indent_level -= 1
    self.gen_add_code_line("}\n")

def gen_add_func_doc(self, func_desc, notes = [], params = [], return_val = None):
    self.gen_add_code_line("/**")
    self.gen_add_code_line(" * " + func_desc)
    self.gen_add_code_line(" *")
    if len(notes) > 0:
        self.gen_add_code_line(" * Notes:")
        for note in notes:
            self.gen_add_code_line(" *   " + note)
        self.gen_add_code_line(" *")
    for param in params:
        self.gen_add_code_line(" * @param " + param)
    if return_val is not None:
        self.gen_add_code_line(" * @return " + return_val)
    self.gen_add_code_line(" */")

def gen_add_serial_ops(self):
    self.gen_add_code_line("if(threadIdx.x == 0 && threadIdx.y == 0){", True)

def gen_add_parallel_loop(self, var_name, max_val, block_level = False):
    if block_level:
        code = "for(int " + var_name + " = blockIdx.x + blockIdx.y*gridDim.x; " + \
                    var_name + " < " + max_val + "; " + var_name + " += gridDim.x*gridDim.y){"
    else:
        code = "for(int " + var_name + " = threadIdx.x + threadIdx.y*blockDim.x; " + \
                    var_name + " < " + max_val + "; " + var_name + " += blockDim.x*blockDim.y){"
    self.gen_add_code_line(code, True)

def gen_minv_apply(self, n, out_name, rhs_expr, loop_var = "row", loop_max = None,
                   pre_lines = None, comment_in_loop = True, negate = False):
    """Emit `out = (+/-) Minv @ rhs` over a parallel loop, exploiting that Minv
    is stored SYMMETRIC_UPPER (only the upper triangle is materialized; the
    lower triangle is read transposed via the `(row<=col)`/`(row>col)` index).

    Shared core of forward_dynamics_finish (`qdd = Minv*(u-c)`, n*1, not negated)
    and forward_dynamics_gradient's df/du finish (`df_du = -Minv*dc_du`, n*2n,
    negated). The reduction over `col`, the symmetric-upper `int index = ...`
    line, and the `val +=` accumulation are identical; the call differs only in
    the loop bound, the per-iteration index decode (`pre_lines`), the rhs slice
    expression, the output target, and the sign — all parameters here.

    Parameters
    ----------
    n            : reduced velocity dim (matrix is n x n).
    out_name     : C++ lvalue (indexed by `loop_var`) receiving the result.
    rhs_expr     : C++ expression for the rhs column `col` (a function of `col`).
    loop_var     : parallel-loop induction var (default "row").
    loop_max     : parallel-loop bound expr (default str(n) => one column).
    pre_lines    : extra C++ lines emitted at the top of the loop body, before
                   `T val` (e.g. row/offset decode for the n x 2n case).
    comment_in_loop : True  -> the SYMMETRIC_UPPER comment sits inside the `col`
                              loop, just above `int index` (forward_dynamics).
                      False -> the comment sits in the loop body before `T val`
                              (forward_dynamics_gradient).
    negate       : negate the accumulated result on the output write.
    """
    if loop_max is None:
        loop_max = str(n)
    comment = "// account for the fact that Minv is an SYMMETRIC_UPPER triangular matrix"
    index_line = "int index = (row <= col) * (col * " + str(n) + " + row) + (row > col) * (row * " + str(n) + " + col);"
    self.gen_add_parallel_loop(loop_var, loop_max)
    if pre_lines is not None:
        for line in pre_lines:
            self.gen_add_code_line(line)
    if not comment_in_loop:
        self.gen_add_code_line(comment)
    self.gen_add_code_line("T val = static_cast<T>(0);")
    self.gen_add_code_line("for(int col = 0; col < " + str(n) + "; col++) {", True)
    if comment_in_loop:
        self.gen_add_code_line(comment)
    self.gen_add_code_line(index_line)
    self.gen_add_code_line("val += s_Minv[index] * " + rhs_expr + ";")
    self.gen_add_end_control_flow()
    self.gen_add_code_line(out_name + " = " + ("-val;" if negate else "val;"))
    self.gen_add_end_control_flow()


def gen_static_array_ind_3d(self, ind, col, row, ind_stride = 36, col_stride = 6):
    return ind_stride*ind + col_stride*col + row

def gen_add_sync(self):
    self.gen_add_code_line("__syncthreads();")


# ---------------------------------------------------------------------------
# MuJoCo / mjx output-convention emit helpers (shared across floating algorithms)
# ---------------------------------------------------------------------------
#
# These emit the small base-block corner math that converts a GRiD/pinocchio
# floating-base result to the MuJoCo/mjx convention (quaternion order wxyz<->xyzw
# and the free-joint base-LINEAR velocity frame G = blockdiag(R, I); R = base
# orientation). They are the CUDA mirror of `RBDReference/equivalents/
# mujoco_convention.py` (the validated oracle). Each is emitted ONLY when the
# robot is floating AND inside a compile-time `if constexpr (MUJOCO_OUTPUT)` block,
# so the default pin PTX is byte-identical and fixed-base headers never contain it.
#
# Design: every transform runs on a single thread over the <=6x6 base block (the
# work is trivially small), building the 3x3 rotation `R` from the configuration
# quaternion in registers (so NO new shared memory is needed and we never depend
# on the internal s_XImats[0] spatial-transform layout, which CRBA leaves stale).
# Bracket with `gen_add_sync()` so the rest of the block sees the converted data.
# Matrices are COLUMN-MAJOR: `mat[r + n_rows*c]` is element (row r, col c).
#
# `q_name` defaults to the per-kernel configuration buffer (`s_q`), whose layout
# is [pos(3), quat_xyzw(4), joints]; the tangent buffers (`s_qd`/`s_qdd`/`s_c`/...)
# are [lin(3), ang(3), joints]. Pass custom names for kernels that buffer elsewhere.

def _gen_mjx_build_R_lines(q_name="s_q", out="R"):
    """Emit (as a list) the 3x3 row-major base rotation (``R[3*i+j]``) from the xyzw
    quaternion at ``q_name[3..6]``, through the header's one ``grid_base_rotation``.
    ``out="R"`` declares a register array ``R``; any other name is an existing buffer."""
    declare = "T R[9]; " if out == "R" else ""
    return [f"{declare}grid_base_rotation<T>(&{q_name}[3], {out});"]


def gen_base_quaternion_helpers(self):
    """The two helpers every use of a quaternion (floating base or spherical joint) goes through."""
    if not (self.robot.floating_base or self.robot.robot_has_spherical()):
        return
    unit = bool(getattr(self, "assume_unit_quaternions", False))
    self.gen_add_code_lines([
        "// Quaternions (xyzw) of the floating base and of spherical joints. Every rotation is built through",
        "// these two helpers. " + ("This header was generated with assume_unit_quaternions:" if unit
                                    else "The quaternion is normalised here, so callers may pass any"),
        "// " + ("the caller passes unit quaternions and no normalisation is computed." if unit
                 else "nonzero quaternion (generate with assume_unit_quaternions to skip it)."),
        "template <typename T>",
        "__host__ __device__ __forceinline__ T grid_quat_norm2(T qx, T qy, T qz, T qw) {",
        ("    (void)qx; (void)qy; (void)qz; (void)qw; return static_cast<T>(1);" if unit
         else "    return fma(qx, qx, fma(qy, qy, fma(qz, qz, qw*qw)));"),
        "}",
        "// Row-major 3x3 rotation, R[3*i+j], of the quaternion q = (x, y, z, w).",
        "template <typename T>",
        "__host__ __device__ __forceinline__ void grid_base_rotation(const T *q, T *R) {",
        "    const T qx = q[0], qy = q[1], qz = q[2], qw = q[3];",
        "    const T s = static_cast<T>(2)/grid_quat_norm2<T>(qx, qy, qz, qw);",
        "    const T xx = qx*qx, yy = qy*qy, zz = qz*qz;",
        "    const T xy = qx*qy, xz = qx*qz, yz = qy*qz, wx = qw*qx, wy = qw*qy, wz = qw*qz;",
        "    R[0] = static_cast<T>(1) - s*(yy+zz); R[1] = s*(xy-wz);                    R[2] = s*(xz+wy);",
        "    R[3] = s*(xy+wz);                    R[4] = static_cast<T>(1) - s*(xx+zz); R[5] = s*(yz-wx);",
        "    R[6] = s*(xz-wy);                    R[7] = s*(yz+wx);                    R[8] = static_cast<T>(1) - s*(xx+yy);",
        "}",
        ""
    ])


# ----------------------------------------------------------------------------
# d_workspace spill-repoint emitters
# ----------------------------------------------------------------------------
# Every spilled buffer repoint in the kernels is one of two byte-shapes:
#   reinterpret_cast<T *>(&d_workspace[INDEX])   (indexed into the workspace)
#   reinterpret_cast<T *>(d_workspace)           (bare base pointer, INDEX == 0)
# where INDEX is optionally prefixed by the per-timestep batch slot
# ``grid_workspace_slot()*GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()`` (batched
# kernel paths, where ``k`` is in scope) joined to a byte-offset macro
# expression with `` + ``. These two emitters are the single source of that
# string shape; call sites pass only the variation axes.

_WORKSPACE_SLOT_EXPR = "grid_workspace_slot()*GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()"


def gen_workspace_cast_expr(offset_expr=None, batch_indexed=False):
    """Return the ``reinterpret_cast<T *>`` d_workspace EXPRESSION (no assignment)
    for a spilled buffer. ``offset_expr`` is the byte-offset macro expression (or
    None); ``batch_indexed`` prefixes the per-timestep slot term. With neither,
    the bare-base-pointer form is returned."""
    parts = ([_WORKSPACE_SLOT_EXPR] if batch_indexed else []) + \
            ([offset_expr] if offset_expr else [])
    if parts:
        return "reinterpret_cast<T *>(&d_workspace[" + " + ".join(parts) + "])"
    return "reinterpret_cast<T *>(d_workspace)"


def gen_workspace_repoint_line(var, offset_expr=None, batch_indexed=False, declare=False):
    """Return the single spill-repoint STATEMENT line
    ``[T *]var = reinterpret_cast<T *>(...);`` (see gen_workspace_cast_expr for
    the cast shape; ``declare`` prefixes the ``T *`` declaration)."""
    return ("T *" if declare else "") + var + " = " + \
        gen_workspace_cast_expr(offset_expr, batch_indexed) + ";"


# ----------------------------------------------------------------------------
# gen_*_host shared scaffold fragments
# ----------------------------------------------------------------------------
# Every gen_*_host wrapper shares the same copy-pasted skeleton: the mode
# decode, the _single_timing/_compute_only name mangles, the standard doc
# parameter list, the USE_COMPRESSED_MEM q_qd input transfer, and the
# single-call timing wrap. These helpers are the single source of those
# fragments; hosts with genuinely different shapes keep their own inline copy.

def host_mode_flags(mode):
    """Decode a gen_*_host ``mode`` argument: returns the standard
    (single_call_timing, compute_only) pair (mode 1 / mode 2)."""
    single_call_timing = True if mode == 1 else False
    compute_only = True if mode == 2 else False
    return single_call_timing, compute_only


def host_std_func_params(with_gravity=True):
    """The standard gen_*_host doc-comment parameter list (fresh list per call).
    ``with_gravity=False`` drops the gravity line (kinematics-only hosts)."""
    func_params = ["hd_data is the packaged input and output pointers",
                   "d_robotModel is the pointer to the initialized model specific helpers on the GPU (XImats, topology_helpers, etc.)"]
    if with_gravity:
        func_params.append("gravity is the gravity constant,")
    func_params += ["num_timesteps is the length of the trajectory points we need to compute over (or overloaded as test_iters for timing)",
                    "streams are pointers to CUDA streams for async memory transfers (if needed)"]
    return func_params


def mangle_host_func_defs(func_def_start, func_def_end, single_call_timing, compute_only):
    """Apply the standard host-wrapper name mangles to the (start, end) def
    strings: ``_single_timing`` re-indents the tail; ``_compute_only``
    additionally drops the trailing ``cudaStream_t *streams`` parameter."""
    if single_call_timing:
        func_def_start = func_def_start.replace("(", "_single_timing(")
        func_def_end = "              " + func_def_end
    if compute_only:
        func_def_start = func_def_start.replace("(", "_compute_only(")
        func_def_end = "             " + func_def_end.replace(", cudaStream_t *streams", "")
    return func_def_start, func_def_end


def host_q_qd_input_transfer_lines(single_call_timing):
    """The standard USE_COMPRESSED_MEM q_qd host->device input transfer block
    (comment + stride decl + the two async memcpy branches)."""
    nt = "size_t(num_timesteps)*" if not single_call_timing else ""
    return ["// start code with memory transfer",
            "int stride_q_qd;",
            "if (USE_COMPRESSED_MEM) {stride_q_qd = 2*NUM_JOINTS; " +
            "gpuErrchk(cudaMemcpyAsync(hd_data->d_q_qd,hd_data->h_q_qd,stride_q_qd*" +
            nt + "sizeof(T),cudaMemcpyHostToDevice,streams[0]));}",
            "else {stride_q_qd = 3*NUM_JOINTS; " +
            "gpuErrchk(cudaMemcpyAsync(hd_data->d_q_qd_u,hd_data->h_q_qd_u,stride_q_qd*" +
            nt + "sizeof(T),cudaMemcpyHostToDevice,streams[0]));}",
            "if (grid_error_count() != _errors_before) { return; }"]


def host_q_input_transfer_lines(single_call_timing):
    """The standard q-only host->device input transfer block (comment + stride
    decl + async memcpy). q-only mirror of host_q_qd_input_transfer_lines."""
    return ["// start code with memory transfer", "int stride_q = NUM_JOINTS;",
            "gpuErrchk(cudaMemcpyAsync(hd_data->d_q,hd_data->h_q,stride_q*" +
            ("size_t(num_timesteps)*" if not single_call_timing else "") + "sizeof(T),cudaMemcpyHostToDevice,streams[0]));",
            "if (grid_error_count() != _errors_before) { return; }"]


def gen_emit_host_result_transfer(self, h_buf, d_buf, size_expr, single_call_timing):
    """Emit the canonical host D2H result tail: comment + blocking
    cudaMemcpy(hd_data->h_buf <- hd_data->d_buf, size_expr [size_t(num_timesteps)*]
    sizeof(T)) + gpuErrchkKernel(). ``size_expr`` is the per-timestep
    element-count C expression WITH its trailing ``*`` (e.g. "NUM_VEL*NUM_VEL*").
    Sites whose emission deliberately deviates (idsva_so's sizeof(T)-first
    int-overflow ordering, the descriptive-comment regressor/coriolis tails)
    keep their bespoke blocks — do not force them through this helper."""
    self.gen_add_code_lines(["// finally transfer the result back",
                             "gpuErrchk(cudaMemcpy(hd_data->" + h_buf + ",hd_data->" + d_buf + "," + size_expr +
                             ("size_t(num_timesteps)*" if not single_call_timing else "") + "sizeof(T),cudaMemcpyDeviceToHost));",
                             "gpuErrchkKernel();"])


# Timing kernels that do not convert to the MuJoCo convention. Their wrappers refuse
# MUJOCO_OUTPUT. A kernel leaves this list when it converts its inputs in the repetition
# loop and its result as the batched kernel does (test/test_mujoco_flag_forwarding.py).
_PINOCCHIO_TIMING_KERNELS = frozenset({
    "aba", "coriolis_matrix", "crba", "dccrba", "end_effector_pose_hessian", "forward_dynamics",
    "forward_dynamics_parameter_gradient", "frame_acceleration", "frame_acceleration_gradient",
    "frame_jacobian", "frame_jacobian_dot", "frame_velocity", "frame_velocity_gradient",
    "generalized_gravity", "integrator", "inverse_dynamics", "inverse_dynamics_regressor",
    "kinetic_energy_regressor", "minv", "nonlinear_effects", "osc_inertia", "potential_energy_regressor"})


def gen_mjx_refusals(self, name, host_name, mujoco_needs=None, served=True):
    """Refuse at compile time each MUJOCO_OUTPUT call that no kernel serves.

    ``mujoco_needs`` is ``(condition, message)``: the flag combination under which the
    wrapper launches a converting kernel, and the supported call to name otherwise.
    ``served`` is False for a wrapper none of whose kernels takes the flag on this robot."""
    if self.robot.robot_has_spherical():
        self.gen_add_code_line(f'static_assert(!MUJOCO_OUTPUT, "{host_name}: the kernels do not reorder the quaternion of a ball joint. '
                               f'Call {host_name}<...> without MUJOCO_OUTPUT and convert its inputs and outputs.");')
    elif not self.robot.floating_base:
        # The two conventions differ in the free root and in ball joints only. Without either
        # the flag changes nothing, as on the Python handles (_surface_common._mjx_active,
        # test/python_wrappers/test_mjx_fixed_base_noop.py), and the kernels are the same.
        return
    elif not served:
        self.gen_add_code_line(f'static_assert(!MUJOCO_OUTPUT, "{host_name}: no kernel of this wrapper returns the MuJoCo convention '
                               f'on this robot. Call {host_name}<...> with MUJOCO_OUTPUT=false and convert its inputs and outputs.");')
    elif host_name.endswith("_single_timing") and name in _PINOCCHIO_TIMING_KERNELS:
        batched = host_name.removesuffix("_single_timing")
        self.gen_add_code_line(f'static_assert(!MUJOCO_OUTPUT, "{host_name}: this timing kernel has no MuJoCo convention. '
                               f'Call {batched}<...> or {batched}_compute_only<...> with MUJOCO_OUTPUT.");')
    elif mujoco_needs is not None:
        condition, message = mujoco_needs
        self.gen_add_code_line(f'static_assert(!MUJOCO_OUTPUT || {condition}, "{host_name}: {message}");')


def gen_kernel_argument_checks(self, kernel, order):
    """First statements of a kernel that declares MUJOCO_OUTPUT, RESOURCE_TIER or both ``auto``.

    The kernels of grid_plant do not share one template order: the flag follows T in most,
    and in momentum_cost_kernel it comes before the tier. As ``bool`` and ``int`` parameters
    each took the other without a diagnostic, so ``kernel<T, grid::TIER_LITE>`` was the
    MuJoCo convention (TIER_LITE is 1) and ``kernel<T, IT, true>`` a tier. ``auto`` keeps the
    type the caller wrote, as in the host wrappers (gen_host_wrapper_head), and the checks
    name the kernel's own order. ``order`` is the list of template parameter names."""
    spelled = f"{kernel}<{', '.join(order)}>"
    if "MUJOCO_OUTPUT" in order:
        self.gen_add_code_line(f'static_assert(grid::grid_template_argument_is<decltype(MUJOCO_OUTPUT), bool>::value, "{kernel}: MUJOCO_OUTPUT takes '
                               f'true or false, and was given a value of another type. The template arguments are {spelled}.");')
    if "RESOURCE_TIER" in order:
        self.gen_add_code_line(f'static_assert(grid::grid_template_argument_is<decltype(RESOURCE_TIER), int>::value, "{kernel}: RESOURCE_TIER takes '
                               f'an int (TIER_SHARED, TIER_LITE or TIER_MINIMAL), and was given a value of another type. The template arguments are {spelled}.");')


def host_declares_mujoco(self, mujoco=None):
    """Whether a host wrapper of this robot has the MUJOCO_OUTPUT template parameter.

    ``mujoco`` is the argument of gen_host_wrapper. A wrapper that forwards its template
    arguments to another one passes the flag exactly when this holds for the callee.
    Every wrapper has it, on a fixed base too, so that one call is spelled the same for
    every robot."""
    return True


def gen_host_wrapper(self, spec, single_call_timing, compute_only, *, kind_rule="dynamics",
                     extra_tparams="", compressed=True, tier=True, mujoco=None, mujoco_needs=None,
                     target_check=None):
    """Emit the shared declaration of a host wrapper from its kernel specification."""
    from grid_codegen.algo_registry import descriptor_for
    from grid_codegen.kernel_attrs import _tier_variant_bytes

    start, end = spec.declaration(single_call_timing, compute_only)
    mjx_host = gen_host_wrapper_head(self, spec.key, start, end, kind_rule, extra_tparams,
                                     compressed=compressed, tier=tier, mujoco=mujoco, mujoco_needs=mujoco_needs)
    if target_check:
        self.gen_add_code_line(target_check)
    # The idsva_so dispatcher delegates to a checked wrapper except in its timing form.
    if spec.name != "idsva_so" or single_call_timing:
        size = _tier_variant_bytes(descriptor_for(spec.key).bytes_macro, "RESOURCE_TIER")
        self.gen_add_code_line(f'{{ const cudaError_t _smem = grid_check_dynamic_shared_memory_bytes("{spec.key}", {size}); '
                               'if (_smem != cudaSuccess) { gpuErrchk(_smem); return; } }')
    return mjx_host


def gen_host_wrapper_head(self, name, func_def_start, func_def_end, kind_rule="dynamics",
                          extra_tparams="", *, compressed=True, tier=True, mujoco=None, mujoco_needs=None):
    """Write template parameters in ABI order and enforce the requested gridData kind.

    ``mujoco`` says whether the kernels of this wrapper take MUJOCO_OUTPUT, and is returned.
    Every wrapper declares the flag, between KIND and RESOURCE_TIER, so that
    ``wrapper<..., KIND, true>`` asks for the MuJoCo convention on each of them. On a floating
    base one whose kernels do not take it refuses the flag: without the declaration the
    ``true`` was read as RESOURCE_TIER 1 and the call returned the Pinocchio convention. On a
    fixed base the flag changes nothing, unless a ball joint refuses it (gen_mjx_refusals)."""
    mjx_host = self.robot.floating_base if mujoco is None else mujoco
    declared = host_declares_mujoco(self, mujoco)
    params = "typename T, " + extra_tparams
    if compressed:
        params += "bool USE_COMPRESSED_MEM = false, "
    params += "gridDataKind KIND = GRID_DATA_ALL"
    # `auto` keeps the type the caller wrote, so that the body can refuse an integer in the
    # flag's place and a Boolean in the tier's: as `bool` and `int` each converts to the other
    # without a diagnostic. The cast gives the default the type int (nvcc reads the bare
    # constant as a reference to it).
    if declared:
        params += ", auto MUJOCO_OUTPUT = false"
    if tier:
        params += ", auto RESOURCE_TIER = int(GRID_DEFAULT_RESOURCE_TIER)"
    self.gen_add_code_line(f"template <{params}>")
    self.gen_add_code_line("__host__")
    self.gen_add_code_line(func_def_start)
    self.gen_add_code_line(func_def_end, True)
    host = func_def_start.split("(")[0].split()[-1]
    order = f'{host}<{", ".join(p.split("=")[0].split()[-1] for p in params.split(", "))}>'
    if declared:
        self.gen_add_code_line(f'static_assert(grid_template_argument_is<decltype(MUJOCO_OUTPUT), bool>::value, "{host}: MUJOCO_OUTPUT takes '
                               f'true or false, and was given a value of another type. The template arguments are {order}'
                               + ('. A tier comes after the flag: write false before it to keep the Pinocchio convention.");' if tier else '.");'))
    if tier:
        self.gen_add_code_line(f'static_assert(grid_template_argument_is<decltype(RESOURCE_TIER), int>::value, "{host}: RESOURCE_TIER takes '
                               f'an int (TIER_SHARED, TIER_LITE or TIER_MINIMAL), and was given a value of another type. The template arguments are {order}.");')
    if kind_rule is not None:
        kind = {"dynamics": "GRID_DATA_DYNAMICS", "kinematics": "GRID_DATA_KINEMATICS"}[kind_rule]
        self.gen_add_code_line(f'static_assert(KIND == GRID_DATA_ALL || KIND == {kind}, "{name} requires all-data or {kind_rule} gridData");')
    if declared:
        gen_mjx_refusals(self, name, func_def_start.split("(")[0].split()[-1], mujoco_needs, served=mjx_host)
    # Before any transfer or launch, so a refused call leaves the buffers alone also under
    # GRID_GPUERRCHK_NO_EXIT, where gpuErrchk records the error and returns.
    host_name = func_def_start.split("(")[0].split()[-1]
    check = "grid_check_single_block" if host_name.endswith("_single_timing") else "grid_check_launch_shape"
    self.gen_add_code_line("[[maybe_unused]] const unsigned _errors_before = grid_error_count();")
    self.gen_add_code_line(f'{{ const cudaError_t _shape = {check}("{host_name}", block_dimms); '
                           'if (_shape != cudaSuccess) { gpuErrchk(_shape); return; } }')
    return mjx_host


def host_q_compressed_input_transfer_lines(single_call_timing, errcheck=True):
    """The q-only USE_COMPRESSED_MEM host->device transfer block (hygiene 2026-09-24,
    folded from 11 sites, byte-identical): comment, stride decl, compressed
    branch (d_q from h_q at NUM_JOINTS) / packed branch (d_q_qd_u at
    3*NUM_JOINTS), and the launch-error check. A thin string helper: it encodes
    today's hd_data->h_* staging only (the W04-B lease design replaces the
    staging, not this helper's shape)."""
    nt = "size_t(num_timesteps)*" if not single_call_timing else ""
    lines = ["// start code with memory transfer",
             "int stride_q;",
             "if (USE_COMPRESSED_MEM) {stride_q = NUM_JOINTS; " +
             "gpuErrchk(cudaMemcpyAsync(hd_data->d_q,hd_data->h_q,stride_q*" + nt + "sizeof(T),cudaMemcpyHostToDevice,streams[0]));}",
             "else {stride_q = 3*NUM_JOINTS; " +
             "gpuErrchk(cudaMemcpyAsync(hd_data->d_q_qd_u,hd_data->h_q_qd_u,stride_q*" + nt + "sizeof(T),cudaMemcpyHostToDevice,streams[0]));}"]
    if errcheck:
        lines.append("gpuErrchkKernel();")
    return lines


def gen_launch_pair(func_call, compressed_sym, indent=""):
    """The USE_COMPRESSED_MEM launch pair every host wrapper emits: the
    compressed launch reads the compact input buffer the call names
    (``compressed_sym``: ``hd_data->d_q`` / ``hd_data->d_q_qd``, or with a
    trailing ``,`` where the call also names another ``d_q*`` buffer); the
    else branch retargets exactly that token onto the packed ``d_q_qd_u``
    staging block. Returns the (if, else) line pair."""
    head = "hd_data->d_q_qd" if compressed_sym.startswith("hd_data->d_q_qd") else "hd_data->d_q"
    full = "hd_data->d_q_qd_u" + compressed_sym[len(head):]
    return (indent + "if (USE_COMPRESSED_MEM) {" + func_call + "}",
            indent + "else                    {" + func_call.replace(compressed_sym, full) + "}")


def wrap_host_single_call_timing(func_call_code, kernel_errcheck=False):
    """Wrap the host launch-line list in the single-call timing scaffold, IN
    PLACE: clock_gettime start prepended, [optional gpuErrchkKernel,] clock_
    gettime end appended. Call only under ``if single_call_timing:``."""
    func_call_code.insert(0, "struct timespec start, end; clock_gettime(CLOCK_MONOTONIC,&start);")
    if kernel_errcheck:
        func_call_code.append("gpuErrchkKernel();")
    func_call_code.append("clock_gettime(CLOCK_MONOTONIC,&end);")


def gen_mjx_input_convert(self, q_name="s_q", qd_name="s_qd", qdd_name=None, u_name=None):
    """Convert the mjx-frame INPUTS to the pin frame, in place, before the kernel
    body runs. Emitted right after `gen_kernel_load_inputs` + sync, BEFORE the
    XImats build (so X[0] is built from the correctly-ordered quaternion).

    Steps (single thread): (1) reorder the base quaternion wxyz->xyzw in
    ``q_name[3..6]``; (2) build R; (3) ``qd[0:3] = R^T qd[0:3]`` (mjx global base
    velocity -> pin local); (4) if ``qdd_name``: ``qdd[0:3] = R^T qdd[0:3] -
    omega x v_local`` (the acceleration is NOT a plain rotation -- see the oracle);
    (5) if ``u_name``: ``u[0:3] = R^T u[0:3]`` (covector force). Steps 3-5 use the
    base-angular block (``qd[3:6]``, frame-invariant) and the just-converted local
    linear velocity."""
    self.gen_add_code_lines([
        "// mjx input convert: quaternion wxyz->xyzw, base-linear velocity/accel/force -> pin frame",
        "if (threadIdx.x == 0 && threadIdx.y == 0) {", True,
        # quaternion wxyz (mjx, scalar-first) -> xyzw (pin, scalar-last)
        f"T qw_in = {q_name}[3];",
        f"{q_name}[3] = {q_name}[4]; {q_name}[4] = {q_name}[5]; {q_name}[5] = {q_name}[6]; {q_name}[6] = qw_in;",
    ])
    self.gen_add_code_lines(_gen_mjx_build_R_lines(q_name))
    self.gen_add_code_lines([
        # v_pin_lin = R^T v_mjx_lin
        f"T vlx = {qd_name}[0], vly = {qd_name}[1], vlz = {qd_name}[2];",
        f"{qd_name}[0] = R[0]*vlx + R[3]*vly + R[6]*vlz;",
        f"{qd_name}[1] = R[1]*vlx + R[4]*vly + R[7]*vlz;",
        f"{qd_name}[2] = R[2]*vlx + R[5]*vly + R[8]*vlz;",
    ])
    if qdd_name is not None:
        # a_pin_lin = R^T a_mjx_lin - omega x v_local  (v_local = converted qd[0:3])
        self.gen_add_code_lines([
            f"T alx = {qdd_name}[0], aly = {qdd_name}[1], alz = {qdd_name}[2];",
            f"T wx_ = {qd_name}[3], wy_ = {qd_name}[4], wz_ = {qd_name}[5];",
            f"T vx_ = {qd_name}[0], vy_ = {qd_name}[1], vz_ = {qd_name}[2];",
            f"{qdd_name}[0] = (R[0]*alx + R[3]*aly + R[6]*alz) - (wy_*vz_ - wz_*vy_);",
            f"{qdd_name}[1] = (R[1]*alx + R[4]*aly + R[7]*alz) - (wz_*vx_ - wx_*vz_);",
            f"{qdd_name}[2] = (R[2]*alx + R[5]*aly + R[8]*alz) - (wx_*vy_ - wy_*vx_);",
        ])
    if u_name is not None:
        self.gen_add_code_lines([
            f"T ufx = {u_name}[0], ufy = {u_name}[1], ufz = {u_name}[2];",
            f"{u_name}[0] = R[0]*ufx + R[3]*ufy + R[6]*ufz;",
            f"{u_name}[1] = R[1]*ufx + R[4]*ufy + R[7]*ufz;",
            f"{u_name}[2] = R[2]*ufx + R[5]*ufy + R[8]*ufz;",
        ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()


def gen_mjx_quat_reorder(self, q_name="s_q"):
    """Reorder ONLY the base quaternion mjx wxyz (scalar-first) -> pin xyzw
    (scalar-last) in place at ``q_name[3..6]``, then sync. This is the q-only
    subset of :func:`gen_mjx_input_convert` (no velocity/accel/force conversion) for
    functions that read just ``q`` (crba, minv, com, end_effector_pose,
    generalized_gravity): the value is base-orientation-independent in body frame,
    so only the OUTPUT epilogue's R (built from the xyzw quaternion) needs it.
    Emitted right after `gen_kernel_load_inputs` + sync, BEFORE the XImats build so
    a non-`skip_floating_base_X` kernel builds X[0] from the correct quaternion."""
    self.gen_add_code_lines([
        "// mjx input convert: base quaternion wxyz->xyzw (q-only; value frame-independent)",
        "if (threadIdx.x == 0 && threadIdx.y == 0) {", True,
        f"T qw_in = {q_name}[3];",
        f"{q_name}[3] = {q_name}[4]; {q_name}[4] = {q_name}[5]; {q_name}[5] = {q_name}[6]; {q_name}[6] = qw_in;",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()


def gen_mjx_base_rotate(self, buf, q_name="s_q"):
    """Covector/contravector OUTPUT row map ``out[0:3] = R out[0:3]`` (the
    ``base_rotate`` family: generalized_gravity, inverse_dynamics tau, and -- via
    the regressors' row-major variant `_emit_mjx_base_rotate_rows_rowmajor`).
    Single thread + sync."""
    self.gen_add_code_lines([
        f"// mjx output: base-linear rows of {buf} <- R * rows",
        "if (threadIdx.x == 0 && threadIdx.y == 0) {", True,
    ])
    self.gen_add_code_lines(_gen_mjx_build_R_lines(q_name))
    self.gen_add_code_lines([
        f"T b0 = {buf}[0], b1 = {buf}[1], b2 = {buf}[2];",
        f"{buf}[0] = R[0]*b0 + R[1]*b1 + R[2]*b2;",
        f"{buf}[1] = R[3]*b0 + R[4]*b1 + R[5]*b2;",
        f"{buf}[2] = R[6]*b0 + R[7]*b1 + R[8]*b2;",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()




def gen_mjx_symmetrize_full(self, mat, n):
    """Fully populate a SYMMETRIC_UPPER-stored ``n x n`` COLUMN-MAJOR matrix by
    mirroring the upper triangle into the lower (``mat[r,c]=mat[c,r]`` for ``r>c``),
    so a subsequent :func:`gen_mjx_congruence` reads complete base rows/cols. Used by
    minv (stored upper-triangular). After the congruence the result is fully
    symmetric, so the host symmetrize step becomes a no-op. Single thread + sync.
    NOTE: assumes the UPPER triangle (``mat[i + n*j]`` for ``i<=j``) holds the data;
    if the kernel stores the LOWER triangle instead, swap the copy direction."""
    self.gen_add_code_lines([
        f"// mjx: mirror upper->lower of SYMMETRIC_UPPER {mat} before the congruence",
        "if (threadIdx.x == 0 && threadIdx.y == 0) {", True,
        f"for (int c = 0; c < {n}; c++) {{ for (int r = c + 1; r < {n}; r++) {{ {mat}[r + {n}*c] = {mat}[c + {n}*r]; }} }}",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()


def gen_mjx_accel_out(self, qdd_buf, qd_buf, q_name="s_q"):
    """Forward-dynamics acceleration OUTPUT pin->mjx:
    ``qdd[0:3] = R (qdd[0:3] + omega x v_local)`` where ``omega = qd[3:6]`` and
    ``v_local = qd[0:3]`` are the PIN-frame velocity (the kernel's own buffers,
    pre-output). The ``omega x v`` term is what makes the acceleration not a plain
    rotation. Single thread + sync."""
    self.gen_add_code_lines([
        f"// mjx output: forward-dynamics accel {qdd_buf}[0:3] <- R (qdd + omega x v_local)",
        "if (threadIdx.x == 0 && threadIdx.y == 0) {", True,
    ])
    self.gen_add_code_lines(_gen_mjx_build_R_lines(q_name))
    self.gen_add_code_lines([
        f"T wx_ = {qd_buf}[3], wy_ = {qd_buf}[4], wz_ = {qd_buf}[5];",
        f"T vx_ = {qd_buf}[0], vy_ = {qd_buf}[1], vz_ = {qd_buf}[2];",
        f"T c0 = {qdd_buf}[0] + (wy_*vz_ - wz_*vy_);",
        f"T c1 = {qdd_buf}[1] + (wz_*vx_ - wx_*vz_);",
        f"T c2 = {qdd_buf}[2] + (wx_*vy_ - wy_*vx_);",
        f"{qdd_buf}[0] = R[0]*c0 + R[1]*c1 + R[2]*c2;",
        f"{qdd_buf}[1] = R[3]*c0 + R[4]*c1 + R[5]*c2;",
        f"{qdd_buf}[2] = R[6]*c0 + R[7]*c1 + R[8]*c2;",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()


def gen_mjx_congruence(self, mat, n, q_name="s_q"):
    """Congruence / similarity ``X_mjx = G X G^T`` for an ``n x n`` COLUMN-MAJOR
    matrix (mass matrix, Minv, coriolis): base-linear ROWS 0:3 <- R . rows, then
    base-linear COLS 0:3 <- cols . R^T (the corner becomes ``R X00 R^T``). Works
    for non-symmetric C (it is a true similarity, identical code). Single thread +
    sync. NOTE for SYMMETRIC_UPPER storage (Minv): re-mirror the base block after."""
    self.gen_add_code_lines([
        f"// mjx output: congruence G {mat} G^T (base rows then base cols)",
        "if (threadIdx.x == 0 && threadIdx.y == 0) {", True,
    ])
    self.gen_add_code_lines(_gen_mjx_build_R_lines(q_name))
    self.gen_add_code_lines([
        # rows 0:3 <- R . rows, for every column c
        f"for (int c = 0; c < {n}; c++) {{ T m0 = {mat}[0 + {n}*c], m1 = {mat}[1 + {n}*c], m2 = {mat}[2 + {n}*c];"
        f" {mat}[0 + {n}*c] = R[0]*m0 + R[1]*m1 + R[2]*m2; {mat}[1 + {n}*c] = R[3]*m0 + R[4]*m1 + R[5]*m2; {mat}[2 + {n}*c] = R[6]*m0 + R[7]*m1 + R[8]*m2; }}",
        # cols 0:3 <- cols . R^T, for every row r:  newcol[j] = sum_k M[r,k] R[j][k]
        f"for (int r = 0; r < {n}; r++) {{ T m0 = {mat}[r + {n}*0], m1 = {mat}[r + {n}*1], m2 = {mat}[r + {n}*2];"
        f" {mat}[r + {n}*0] = m0*R[0] + m1*R[1] + m2*R[2]; {mat}[r + {n}*1] = m0*R[3] + m1*R[4] + m2*R[5]; {mat}[r + {n}*2] = m0*R[6] + m1*R[7] + m2*R[8]; }}",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()


def gen_mjx_column_reframe(self, mat, n_rows, n_cols, q_name="s_q"):
    """Jacobian column reframe ``J_mjx = J G^{-1}`` for an ``n_rows x n_cols``
    COLUMN-MAJOR matrix: base-linear COLS 0:3 <- cols . R^T (right-multiply only;
    the output rows are frame-invariant). Covers frame_jacobian/_dot, jacobian_com,
    the CCRBA matrix A, cmm_time_variation, end_effector_pose_gradient and dh/dqd.
    Single thread + sync."""
    self.gen_add_code_lines([
        f"// mjx output: column reframe {mat} G^{{-1}} (base-linear cols . R^T)",
        "if (threadIdx.x == 0 && threadIdx.y == 0) {", True,
    ])
    self.gen_add_code_lines(_gen_mjx_build_R_lines(q_name))
    self.gen_add_code_lines([
        f"for (int r = 0; r < {n_rows}; r++) {{ T j0 = {mat}[r + {n_rows}*0], j1 = {mat}[r + {n_rows}*1], j2 = {mat}[r + {n_rows}*2];"
        f" {mat}[r + {n_rows}*0] = j0*R[0] + j1*R[1] + j2*R[2]; {mat}[r + {n_rows}*1] = j0*R[3] + j1*R[4] + j2*R[5]; {mat}[r + {n_rows}*2] = j0*R[6] + j1*R[7] + j2*R[8]; }}",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()


def gen_mjx_retract(self, q_out, q_in, qd, dt_expr):
    """mjx free-joint retract for the integrator: the base POSITION takes a GLOBAL
    additive step ``q_out[0:3] = q_in[0:3] + dt * qd[0:3]`` (vs pin's SE(3) V(phi)
    coupling, which is O(dt^2) wrong for MuJoCo). The base quaternion and all
    internal joints integrate exactly as pin -- the caller emits those normally and
    this helper OVERWRITES only the base-linear position block. ``qd[0:3]`` is the
    mjx (global) base-linear velocity. Single thread + sync."""
    self.gen_add_code_lines([
        f"// mjx retract: base position global additive step (q_out[0:3] = q_in[0:3] + dt*qd[0:3])",
        "if (threadIdx.x == 0 && threadIdx.y == 0) {", True,
        f"{q_out}[0] = {q_in}[0] + ({dt_expr}) * {qd}[0];",
        f"{q_out}[1] = {q_in}[1] + ({dt_expr}) * {qd}[1];",
        f"{q_out}[2] = {q_in}[2] + ({dt_expr}) * {qd}[2];",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()


def gen_mjx_integrator_output(self, x_kp1, q_name, qd_name, dt_expr, si_expr, nq):
    """MuJoCo-convention OUTPUT of the single-stage integrators, in place on the
    pin result ``x_kp1 = [q_{k+1} (nq); qd_{k+1,pin} (nv)]`` computed from the
    pin-converted inputs (``q_name`` the original xyzw configuration of step k,
    ``qd_name`` its pin velocity, both untouched by the out-of-place integrate):
      * velocity: MuJoCo steps the world-frame velocity with the MuJoCo-frame
        acceleration, ``qvel_{k+1} = qvel + dt qacc``, whose base-linear block is
        ``R (a + omega x v)``; with ``qd_{k+1,pin} = v + dt a`` this is
        ``R (qd_{k+1,pin}[0:3] + dt omega x v)`` (not ``R qd_{k+1,pin}``: the two
        differ by ``dt R (omega x v)``);
      * base position: the GLOBAL additive step ``q + dt W`` with ``W`` the
        world-frame linear velocity of step k (euler, ``R v``) or of step k+1
        (semi-implicit, the velocity just written);
      * base quaternion xyzw -> wxyz (the inverse of the input reorder).
    The base quaternion and the joints integrate as pin. Single thread + sync.
    Mirrors RBDReference/tests/test_mujoco_convention._mjx_integrator_value."""
    x, q, qd, dt = x_kp1, q_name, qd_name, "(" + dt_expr + ")"
    o = str(nq)
    self.gen_add_code_lines([
        f"// mjx output: velocity step qd_{{k+1}} = qvel + dt qacc (world-linear, omega x v), base position global add, quaternion wxyz",
        "if (threadIdx.x == 0 && threadIdx.y == 0) {", True,
    ])
    self.gen_add_code_lines(_gen_mjx_build_R_lines(q))
    self.gen_add_code_lines([
        f"T wx_ = {qd}[3], wy_ = {qd}[4], wz_ = {qd}[5];",
        f"T vx_ = {qd}[0], vy_ = {qd}[1], vz_ = {qd}[2];",
        f"T c0 = {x}[{o}+0] + {dt}*(wy_*vz_ - wz_*vy_);",
        f"T c1 = {x}[{o}+1] + {dt}*(wz_*vx_ - wx_*vz_);",
        f"T c2 = {x}[{o}+2] + {dt}*(wx_*vy_ - wy_*vx_);",
        f"{x}[{o}+0] = R[0]*c0 + R[1]*c1 + R[2]*c2;",
        f"{x}[{o}+1] = R[3]*c0 + R[4]*c1 + R[5]*c2;",
        f"{x}[{o}+2] = R[6]*c0 + R[7]*c1 + R[8]*c2;",
        f"T w0_, w1_, w2_;",
        f"if ({si_expr}) {{ w0_ = {x}[{o}+0]; w1_ = {x}[{o}+1]; w2_ = {x}[{o}+2]; }}",
        f"else {{ w0_ = R[0]*vx_ + R[1]*vy_ + R[2]*vz_; w1_ = R[3]*vx_ + R[4]*vy_ + R[5]*vz_; w2_ = R[6]*vx_ + R[7]*vy_ + R[8]*vz_; }}",
        f"{x}[0] = {q}[0] + {dt}*w0_; {x}[1] = {q}[1] + {dt}*w1_; {x}[2] = {q}[2] + {dt}*w2_;",
        f"T qw_out = {x}[6];",
        f"{x}[6] = {x}[5]; {x}[5] = {x}[4]; {x}[4] = {x}[3]; {x}[3] = qw_out;",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()


def gen_var_in_list(self, var_name, option_list):
    if len(option_list) == 1:
        return "(" + var_name + " == " + option_list[0] + ")"
    else:
        return "(" + " || ".join(["(" + var_name + " == " + option + ")" for option in option_list]) + ")"

def gen_var_not_in_list(self, var_name, option_list):
    if len(option_list) == 1:
        return "(" + var_name + " != " + option_list[0] + ")"
    else:
        return "(" + " && ".join(["(" + var_name + " != " + option + ")" for option in option_list]) + ")"

def gen_add_multi_threaded_select(self, loop_counter, comparator, counts, select_tuples, USE_NON_BRANCH_ALWAYS = False):
    # first find the resulting type and variable name
    dst_code = []
    for (dst_type, dst_var, select_list) in select_tuples:
        if dst_type is None:
            dst_code.append(dst_var)
        elif "|" in dst_type:
            dst_type_parts = dst_type.split("|")
            dst_code.append(dst_type_parts[0] + dst_var + ")" + dst_type_parts[1])
        else:
            dst_code.append(dst_type + " " + dst_var)
    # then if many things to select gen it and branch
    if len(select_tuples) > 1 and not USE_NON_BRANCH_ALWAYS:
        self.gen_add_code_line("// branch to get pointer locations")
        # init pointers outside of select
        self.gen_add_code_line("; ".join(dst_code)  + ";")
        # if / else if / else to select pointers
        n = len(counts)
        code_end = "}"
        for ind in range(n):
            if ind == 0:
                code_start = "     if (" + loop_counter + " " + comparator + " " + counts[ind] + "){ "
            elif ind < n-1:
                code_start = "else if (" + loop_counter + " " + comparator + " " + counts[ind] + "){ "
            else:
                code_start = "else              { "
            code_middle = ""
            for (dst_type, dst_var, select_list) in select_tuples:
                code_middle += dst_var + " = " + select_list[ind] + "; "
            self.gen_add_code_line(code_start + code_middle + code_end)
    # else use a non-branching selector
    else:
        self.gen_add_code_line("// non-branching pointer selector")
        # get the inverse comparator
        n = len(counts)
        inverse_comparator = comparator.replace("<",">") if "<" in comparator else comparator.replace(">","<")
        inverse_comparator = inverse_comparator + "=" if len(inverse_comparator) == 1 else (inverse_comparator[0] if inverse_comparator != "==" else inverse_comparator)
        for tuple_i in range(len(select_tuples)):
            branch_code = ""
            for ind in range(n):
                if ind == 0 or comparator == "==":
                    if comparator == "==" and ind > 0:
                        branch_code += " + "
                    branch_code += "(" + loop_counter + " " + comparator + " " + counts[ind] + ")" 
                elif ind < n-1:
                    branch_code += " + (" + loop_counter + " " + comparator + " " + counts[ind] + " && " + loop_counter + " " + inverse_comparator + " " + counts[ind-1] + ")"
                else:
                    branch_code += " + (" + loop_counter + " " + inverse_comparator + " " + counts[ind-1] + ")"
                branch_code += " * " + select_tuples[tuple_i][2][ind]
            self.gen_add_code_line(dst_code[tuple_i] + " = " + branch_code + ";")

def gen_kernel_load_inputs(self, name, amount, name2=None, amount2=1, name3=None, amount3=1,
                                 stride=None, stride2=None, stride3=None):
    """Emit a load-inputs-to-shared block for up to 3 (name, amount) pairs.

    Batched-k kernels pass `stride{,2,3}` to address each timestep's slot via
    `&d_<name>[size_t(k)*stride]`. Single-timing kernels omit strides; the load reads
    `d_<name>` directly.
    """
    def _emit(nm, amt, st):
        if st is None:
            src = "d_" + nm
        else:
            self.gen_add_code_line("const T *d_" + nm + "_k = &d_" + nm + "[size_t(k)*" + st + "];")
            src = "d_" + nm + "_k"
        self.gen_add_parallel_loop("ind", amt)
        self.gen_add_code_line("s_" + nm + "[ind] = " + src + "[ind];")
        self.gen_add_end_control_flow()
    self.gen_add_code_line("// load to shared mem")
    _emit(name, amount, stride)
    if name2 is not None:
        _emit(name2, amount2, stride2)
    if name3 is not None:
        _emit(name3, amount3, stride3)
    self.gen_add_sync()

def gen_kernel_save_result(self, store_to_name, amount, load_from_name=None, stride=None, sync=True):
    """Emit a save-result-from-shared block. Batched-k kernels pass `stride`
    to address each timestep's slot via `&d_<store_to_name>[size_t(k)*stride]`;
    single-timing kernels omit it. `sync=False` drops the trailing barrier: use it
    for the first of two back-to-back saves of DIFFERENT buffers (the copies are
    independent, so one barrier after the second covers both — barrier audit
    2026-10-03)."""
    if load_from_name is None:
        load_from_name = "s_" + store_to_name
    self.gen_add_code_line("// save down to global")
    if stride is None:
        dst = "d_" + store_to_name
    else:
        self.gen_add_code_line("T *d_" + store_to_name + "_k = &d_" + store_to_name + "[size_t(k)*" + stride + "];")
        dst = "d_" + store_to_name + "_k"
    self.gen_add_parallel_loop("ind", amount)
    self.gen_add_code_line(dst + "[ind] = " + load_from_name + "[ind];")
    self.gen_add_end_control_flow()
    if sync:
        self.gen_add_sync()

def gen_anti_licm_input_reload(self, name, amount, \
                                     name2 = None, amount2 = 1, name3 = None, amount3 = 1, \
                                     feedback_from = None, feedback_count = None):
    """Inside a `for (rep ...)` single_timing loop, reload all inputs from
    device memory via a `const volatile T *` cast, stomp one slot of each
    input with `static_cast<T>(rep)`, and (when `feedback_from` is given)
    add earlier reps' outputs to the first input. This creates a
    true loop-carried data dependency that no LICM pass can hoist.

    The feedback chain is the strongest defense: input[N] := f(d_input,
    rep, d_output[(rep-k) % count]) with that output slot written by rep N-k.
    Because input N depends on output N-1, output N depends on input
    N, and so on, ptxas would need to symbolically execute every iteration
    to find a fixed point — far beyond any LICM pass's budget.

    Earlier defenses tried in order of failure:
      1. `__noinline__ grid_licm_barrier()` — defeated when ptxas stripped
         the function as no-op self-stores.
      2. Rep-stomp alone (`s_input[rep % N] = static_cast<T>(rep)`) — kept
         in this helper as the first line of defense, but ptxas can still
         prove subsets of work loop-invariant via partial value-range analysis
         (observed for end_effector_pose_gradient on sm_86 / CUDA 12.6).

    `feedback_from` is the name of the output buffer (matching
    `gen_anti_licm_output_write`'s `store_to_name`) and `feedback_count` the
    number of elements the kernel writes for ONE state. A caller may allocate
    exactly that much, so it bounds every index. Rep r stores element
    r % count. The first k reps have no k-th predecessor and add zero, so no
    rep reads a slot this launch has not written.

    The fed back value y enters as y/(1+|y|). Added unscaled, an acceleration
    that is quadratic in the velocity it is fed into overflows to NaN within
    tens of reps. The map is not constant anywhere, and a NaN stays a NaN.
    """
    if _no_licm_barrier():
        # Opt-out path: emit nothing. Inputs were loaded before the rep loop;
        # the rep body runs against stable data and nvcc is free to LICM-elide.
        # Trade-off documented at the top of this module.
        self.gen_add_code_line(
            "// anti-LICM suppressed (GRID_NO_LICM_BARRIER=1); single-call may elide"
        )
        return
    # Both sides are volatile: read forces re-load from global; write to shared
    # via `volatile T *` cast forces nvcc to emit each store and prevents CSE
    # across iterations. The volatile reload alone is insufficient (compiler
    # can prove d_* contents are loop-invariant when no kernel writes them) —
    # the rep-stomp below provides the actual LICM defense.
    self.gen_add_code_line("// anti-LICM: volatile reload of inputs each rep")
    self.gen_add_parallel_loop("_aopt_i", amount)
    self.gen_add_code_line(
        "reinterpret_cast<volatile T *>(s_" + name + ")[_aopt_i] = "
        "reinterpret_cast<const volatile T *>(d_" + name + ")[_aopt_i];"
    )
    self.gen_add_end_control_flow()
    if name2 is not None:
        self.gen_add_parallel_loop("_aopt_i", amount2)
        self.gen_add_code_line(
            "reinterpret_cast<volatile T *>(s_" + name2 + ")[_aopt_i] = "
            "reinterpret_cast<const volatile T *>(d_" + name2 + ")[_aopt_i];"
        )
        self.gen_add_end_control_flow()
    if name3 is not None:
        self.gen_add_parallel_loop("_aopt_i", amount3)
        self.gen_add_code_line(
            "reinterpret_cast<volatile T *>(s_" + name3 + ")[_aopt_i] = "
            "reinterpret_cast<const volatile T *>(d_" + name3 + ")[_aopt_i];"
        )
        self.gen_add_end_control_flow()
    self.gen_add_sync()
    # anti-LICM defense (1/2): stomp one input slot with `rep`. First line
    # of defense. The compiler cannot fold the loop induction variable, so
    # at minimum one input slot provably varies per rep.
    self.gen_add_code_line("// anti-LICM (1/2): stomp one input slot with `rep`")
    self.gen_add_code_line("if ((threadIdx.x | threadIdx.y | threadIdx.z) == 0) {")
    self.gen_add_code_line(
        "    reinterpret_cast<volatile T *>(s_" + name + ")[rep % (" + str(amount) + ")] = "
        "static_cast<T>(rep);"
    )
    if name2 is not None:
        self.gen_add_code_line(
            "    reinterpret_cast<volatile T *>(s_" + name2 + ")[rep % (" + str(amount2) + ")] = "
            "static_cast<T>(rep);"
        )
    if name3 is not None:
        self.gen_add_code_line(
            "    reinterpret_cast<volatile T *>(s_" + name3 + ")[rep % (" + str(amount3) + ")] = "
            "static_cast<T>(rep);"
        )
    self.gen_add_code_line("}")
    # anti-LICM defense (2/2): output→input feedback. Reads previous reps'
    # output values from d_<feedback_from> and adds them into input slots.
    # Combined with the output write at end of rep, this creates a closed
    # loop-carried dependency cycle: ptxas would need to symbolically
    # execute all NUM_TIMESTEPS iterations to find any fixed point, far
    # beyond any LICM budget. Reading 3 staggered slots ensures even
    # aggressive cycle analysis can't collapse the chain.
    if feedback_from is not None:
        assert feedback_count is not None, "feedback needs the length of one state's output"
        self.gen_add_code_line(
            "// anti-LICM (2/2): feedback prev reps' d_" + feedback_from
            + " into s_" + name + " (true loop-carried dep)"
        )
        self.gen_add_code_line("if ((threadIdx.x | threadIdx.y | threadIdx.z) == 0) {")
        for back in ("1", "2", "3"):
            self.gen_add_code_line(
                "    T _aopt_fb" + back + " = rep < " + back + " ? static_cast<T>(0) : "
                "reinterpret_cast<const volatile T *>(d_" + feedback_from
                + ")[(rep - " + back + ") % (" + str(feedback_count) + ")];"
            )
        for back in ("1", "2", "3"):
            fb = "_aopt_fb" + back
            self.gen_add_code_line(
                "    reinterpret_cast<volatile T *>(s_" + name + ")[(rep + " + back + ") % (" + str(amount) + ")] += "
                + fb + " / (static_cast<T>(1) + (" + fb + " < static_cast<T>(0) ? -" + fb + " : " + fb + "));"
            )
        self.gen_add_code_line("}")
    self.gen_add_sync()

def gen_anti_licm_output_write(self, store_to_name, count, load_from_name = None):
    """Inside a `for (rep ...)` single_timing loop, write one element of the
    per-iter output to a varying global address. Companion to
    `gen_anti_licm_input_reload`: the input reload prevents LICM in the SIMT
    path, but aggressively optimized paths can still prove invariance (this
    originally bit the since-removed cuBLASDx backend) unless we also force
    a per-iter side effect that depends on the iter's work.

    `count` is the number of elements both buffers hold for one state. Rep r
    copies element r % count to its own place, so a kernel that computes
    straight into d_<store_to_name> (`load_from_name` names it or an alias)
    keeps its result.
    """
    if load_from_name is None:
        load_from_name = "s_" + store_to_name
    if _no_licm_barrier():
        self.gen_add_code_line(
            "// anti-LICM output write suppressed (GRID_NO_LICM_BARRIER=1)"
        )
        return
    # __syncthreads() so thread 0 sees other threads' writes to s_<output>.
    # Without this, thread 0 only sees its own writes (or stale init-load values),
    # and if the inner algo doesn't have thread 0 personally write the element read,
    # the value is invariant across reps and LICM elides the entire algo. The second
    # one orders the store before any other thread's write to the same element: the
    # next rep's in a kernel that computes in place, the final save in the others.
    slot = ")[rep % (" + str(count) + ")]"
    self.gen_add_code_line("__syncthreads();")
    self.gen_add_code_line(
        "if ((threadIdx.x | threadIdx.y | threadIdx.z) == 0) { "
        "reinterpret_cast<volatile T *>(d_" + store_to_name + slot + " = "
        "reinterpret_cast<const volatile T *>(" + load_from_name + slot + "; }"
    )
    self.gen_add_code_line("__syncthreads();")


def gen_add_shared_memory_helpers(self):
    self.gen_add_code_lines([
        "__host__ __device__ constexpr size_t grid_align_up(size_t offset, size_t alignment) {",
        "    return (offset + alignment - 1) / alignment * alignment;",
        "}",
        "",
        "template <typename U>",
        "__device__ U *grid_arena_ptr(unsigned char *arena, size_t byte_offset) {",
        "    return reinterpret_cast<U *>(arena + byte_offset);",
        "}",
        "",
        "template <typename T>",
        "__host__ __device__ constexpr size_t grid_shared_arena_bytes(size_t t_count, size_t int_count = 0, size_t extra_byte_count = 0) {",
        "    size_t offset = 0;",
        "    offset = grid_align_up(offset, alignof(T));",
        "    offset += sizeof(T) * t_count;",
        "    if (int_count > 0) {",
        "        offset = grid_align_up(offset, alignof(int));",
        "        offset += sizeof(int) * int_count;",
        "    }",
        "    if (extra_byte_count > 0) {",
        "        offset = grid_align_up(offset, static_cast<size_t>(16));",
        "        offset += extra_byte_count;",
        "    }",
        "    return grid_align_up(offset, static_cast<size_t>(16));",
        "}",
        "",
        "#ifndef GRID_CUDA_TARGET_SHARED_MEM_BYTES",
        "#define GRID_CUDA_TARGET_SHARED_MEM_BYTES 98304",
        "#endif",
        "",
        "#ifndef GRID_WORKSPACE_SLOTS",
        "#define GRID_WORKSPACE_SLOTS 1",
        "#endif",
        "",
        "enum gridDataKind { GRID_DATA_ALL = 0, GRID_DATA_DYNAMICS = 1, GRID_DATA_KINEMATICS = 2 };",
        "enum gridSharedTier { GRID_SHARED_FULL = 0, GRID_SPILL_DA_DF_OUTPUT = 1, GRID_SPILL_DV_DA_DF_OUTPUT = 2 };",
        "// Time integrator family selected by integrator kernels at compile time.",
        "// EULER / SEMI_IMPLICIT_EULER / CONSTANT_ACCELERATION are single-stage; MIDPOINT / TRAPEZOIDAL / RK4",
        "// are multi-stage (driven inline from integrator_inner). TRAPEZOIDAL = 5 (NOT MIDPOINT=2).",
        "enum class IntegratorType { EULER = 0, SEMI_IMPLICIT_EULER = 1, MIDPOINT = 2, RK4 = 3, TRAPEZOIDAL = 4, CONSTANT_ACCELERATION = 5 };",
        "",
        "#ifndef GRID_CUDA_ENABLE_L2_PERSISTING",
        # Default-OFF since 2026-09-15: the measured A/B (rtx5090/sm_120,
        # results/l2pin_ab_20260915 — spilling algos + shared controls on
        # iiwa14-fixed/g1-floating/h1_2-floating, 4 ABBA reps, spreads
        # <=0.7%) found the persisting window NEVER helps and HURTS 17/51
        # cells (up to 23%: integrator family, h1_2 crba -18% — even
        # shared-tier cells regress, the window engages whenever a workspace
        # ptr is passed). The original "spilled workspace is hot -> pin it"
        # rationale (Phase 3a/b/c) did not survive measurement: the hitRatio
        # 0.6 persisting carve evicts more general L2 traffic than it saves.
        # Opt back in per-build with -DGRID_CUDA_ENABLE_L2_PERSISTING=1
        # (the begin/end helpers below keep full support).
        "#define GRID_CUDA_ENABLE_L2_PERSISTING 0",
        "#endif",
        "",
        "__host__ inline cudaError_t grid_get_max_dynamic_shared_memory_bytes(size_t *bytes) {",
        "    int device = 0;",
        "    cudaError_t err = cudaGetDevice(&device);",
        "    if (err != cudaSuccess) { return err; }",
        "    int max_per_block = 0;",
        "    err = cudaDeviceGetAttribute(&max_per_block, cudaDevAttrMaxSharedMemoryPerBlock, device);",
        "    if (err != cudaSuccess) { return err; }",
        "    int max_optin = 0;",
        "#if CUDART_VERSION >= 9000",
        "    err = cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);",
        "    if (err != cudaSuccess) { cudaGetLastError(); max_optin = 0; }",
        "#endif",
        "    *bytes = static_cast<size_t>(max_optin > max_per_block ? max_optin : max_per_block);",
        "    return cudaSuccess;",
        "}",
        "",
        "struct grid_smem_refusal { size_t need, limit; };",
        "__host__ inline grid_smem_refusal &grid_last_smem_refusal() {",
        "    static thread_local grid_smem_refusal failure{};",
        "    return failure;",
        "}",
        "__host__ inline cudaError_t grid_check_dynamic_shared_memory_bytes(const char *kernel_name, size_t bytes) {",
        "    size_t max_bytes = 0;",
        "    cudaError_t err = grid_get_max_dynamic_shared_memory_bytes(&max_bytes);",
        "    if (err != cudaSuccess) { return err; }",
        "    if (bytes > max_bytes) {",
        "        grid_last_smem_refusal() = {bytes, max_bytes};",
        "        fprintf(stderr, \"GRID shared-memory request for %s is %zu bytes, but this device supports %zu bytes per block\\n\",",
        "                kernel_name, bytes, max_bytes);",
        "        return cudaErrorInvalidConfiguration;",
        "    }",
        "    return cudaSuccess;",
        "}",
        "",
        "// Whether a host wrapper's template argument has the type its parameter is for. The wrappers",
        "// declare MUJOCO_OUTPUT and RESOURCE_TIER `auto` and check them with this, because a Boolean",
        "// converts to a tier and a tier to a Boolean without a diagnostic.",
        "template <typename GIVEN, typename WANTED> struct grid_template_argument_is { static constexpr bool value = false; };",
        "template <typename WANTED> struct grid_template_argument_is<WANTED, WANTED> { static constexpr bool value = true; };",
        "template <typename WANTED> struct grid_template_argument_is<const WANTED, WANTED> { static constexpr bool value = true; };",
        "template <typename WANTED> struct grid_template_argument_is<const WANTED &, WANTED> { static constexpr bool value = true; };",
        "",
        "// Launch shapes. A kernel numbers its blocks blockIdx.x + blockIdx.y*gridDim.x and strides over the",
        "// states by gridDim.x*gridDim.y, so x and y may be anything but every z layer repeats all states.",
        "__host__ inline cudaError_t grid_check_launch_shape(const char *host_name, dim3 blocks) {",
        "    if (blocks.z > 1) {",
        "        fprintf(stderr, \"GRID %s takes a grid of blocks in x and y, got %u x %u x %u: z must be 1\\n\",",
        "                host_name, blocks.x, blocks.y, blocks.z);",
        "        return cudaErrorInvalidConfiguration;",
        "    }",
        "    return cudaSuccess;",
        "}",
        "// A _single_timing kernel computes state 0 in every block, with one output and one workspace slot.",
        "__host__ inline cudaError_t grid_check_single_block(const char *host_name, dim3 blocks) {",
        "    if (blocks.x != 1 || blocks.y != 1 || blocks.z != 1) {",
        "        fprintf(stderr, \"GRID %s times one state in one block, got a grid of %u x %u x %u blocks\\n\",",
        "                host_name, blocks.x, blocks.y, blocks.z);",
        "        return cudaErrorInvalidConfiguration;",
        "    }",
        "    return cudaSuccess;",
        "}",
        "// The requested grid, or `limit` blocks in a row where it has more than that. The product is formed",
        "// in 64 bits: 65536 x 32768 blocks is negative as an int. No states still takes one (idle) block:",
        "// CUDA refuses an empty grid.",
        "__host__ inline dim3 grid_fit_blocks(dim3 blocks, int limit) {",
        "    const unsigned long long most = limit > 0 ? limit : 1;",
        "    return static_cast<unsigned long long>(blocks.x)*blocks.y > most ? dim3(static_cast<unsigned>(most),1,1) : blocks;",
        "}",
        "",
        "__host__ inline cudaError_t grid_begin_l2_persisting(cudaStream_t stream, void *ptr, size_t bytes) {",
        "#if GRID_CUDA_ENABLE_L2_PERSISTING && CUDART_VERSION >= 11000",
        "    if (ptr == nullptr || bytes == 0) { return cudaSuccess; }",
        "    int device = 0;",
        "    cudaError_t err = cudaGetDevice(&device);",
        "    if (err != cudaSuccess) { return err; }",
        "    int max_window = 0;",
        "    err = cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, device);",
        "    if (err != cudaSuccess || max_window <= 0) { cudaGetLastError(); return cudaSuccess; }",
        "    int max_persisting_l2 = 0;",
        "    err = cudaDeviceGetAttribute(&max_persisting_l2, cudaDevAttrMaxPersistingL2CacheSize, device);",
        "    if (err == cudaSuccess && max_persisting_l2 > 0) {",
        "        size_t l2_bytes = bytes < static_cast<size_t>(max_persisting_l2) ? bytes : static_cast<size_t>(max_persisting_l2);",
        "        cudaError_t limit_err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2_bytes);",
        "        if (limit_err != cudaSuccess) { cudaGetLastError(); }",
        "    }",
        "    else { cudaGetLastError(); }",
        "    cudaStreamAttrValue attr;",
        "    memset(&attr, 0, sizeof(attr));",
        "    attr.accessPolicyWindow.base_ptr = ptr;",
        "    attr.accessPolicyWindow.num_bytes = bytes < static_cast<size_t>(max_window) ? bytes : static_cast<size_t>(max_window);",
        "    attr.accessPolicyWindow.hitRatio = 0.60;",
        "    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;",
        "    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;",
        "    return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);",
        "#else",
        "    (void)stream; (void)ptr; (void)bytes;",
        "    return cudaSuccess;",
        "#endif",
        "}",
        "",
        "__host__ inline cudaError_t grid_end_l2_persisting(cudaStream_t stream) {",
        "#if GRID_CUDA_ENABLE_L2_PERSISTING && CUDART_VERSION >= 11000",
        "    cudaStreamAttrValue attr;",
        "    memset(&attr, 0, sizeof(attr));",
        "    attr.accessPolicyWindow.num_bytes = 0;",
        "    return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);",
        "#else",
        "    (void)stream;",
        "    return cudaSuccess;",
        "#endif",
        "}",
        ""
    ])
    self.gen_add_code_lines([
        "// Workspace slots: at large batch sizes the per-timestep device WORKSPACE (not",
        "// the outputs) is what overflows device RAM on big robots. init_gridData auto-fits",
        "// the arena to hd_data->workspace_timestep_slots slots (cudaMemGetInfo; override",
        "// with the GRID_WORKSPACE_TIMESTEP_SLOTS env var), kernels index the arena by",
        "// BLOCK slot -- constant per block across its grid-stride timesteps, so a block",
        "// reuses one slot sequentially and slots never alias across live blocks -- and",
        "// every workspace-using host wrapper clamps its launch grid to the slot count.",
        "// Memory-comfortable case: slots == num_timesteps and launches are unchanged.",
        "__device__ __forceinline__ int grid_workspace_slot() {",
        "    return blockIdx.x + blockIdx.y*gridDim.x;",
        "}",
        ""
    ])

def gen_add_workspace_slot_count(self, count_var = "num_timesteps"):
    """Emit `_grid_ws_n` = the number of workspace slots this call may touch:
    min(num_timesteps, hd_data->workspace_timestep_slots), with slots==0 (a
    gridData whose init never allocated the arena) treated as unclamped. Callers
    use it to size per-call L2 pins and (via gen_add_workspace_clamped_launch)
    to clamp the launch grid."""
    self.gen_add_code_line(
        "const int _grid_ws_n = (hd_data->workspace_timestep_slots > 0 && "
        "hd_data->workspace_timestep_slots < " + count_var + ") ? "
        "hd_data->workspace_timestep_slots : " + count_var + ";")

def _gen_add_fitted_launch(self, launch_lines, grid_name, limit):
    """Emit kernel-launch line(s) on `block_dimms` capped to `limit` blocks. Each
    `<<<block_dimms,` becomes `<<<grid_name,`; other lines (sync, timing) pass through."""
    subbed = [line.replace("<<<block_dimms,", "<<<" + grid_name + ",") for line in launch_lines]
    if subbed == list(launch_lines):
        raise RuntimeError("fitted launch: no `<<<block_dimms,` launch found in launch_lines")
    self.gen_add_code_line(f"dim3 {grid_name} = grid_fit_blocks(block_dimms, {limit});")
    self.gen_add_code_lines(subbed)

def gen_add_workspace_clamped_launch(self, launch_lines, emit_count = True, count_var = "num_timesteps"):
    """Emit batch kernel-launch line(s) with the grid clamped to the workspace
    slot count. Kernels index the workspace arena per-BLOCK (grid_workspace_slot),
    so correctness requires gridDim <= workspace_timestep_slots; the grid-stride
    loop then covers all num_timesteps with fewer concurrent blocks. In the
    memory-comfortable default (slots == num_timesteps) the clamp is a no-op and
    the launch shape is exactly the caller's block_dimms. emit_count=False when the
    caller already emitted _grid_ws_n via gen_add_workspace_slot_count (e.g. for an
    L2 pin)."""
    if emit_count:
        self.gen_add_workspace_slot_count(count_var)
    _gen_add_fitted_launch(self, launch_lines, "_ws_grid", "_grid_ws_n")

def gen_add_host_launch(self, launch_lines, single_call_timing):
    """Emit the launch line(s) of a kernel that uses no workspace. A batch launch is
    capped to one block per timestep: further blocks have no work, and a stride above
    INT_MAX would wrap the kernel's int timestep counter."""
    if single_call_timing:
        self.gen_add_code_lines(launch_lines)
    else:
        _gen_add_fitted_launch(self, launch_lines, "_batch_grid", "num_timesteps")

class ArenaLayout(NamedTuple):
    """The FINAL resolved inputs a shared-arena emission receives.

    Produced only by _resolve_arena_layout so the kernel arena
    (gen_declare_shared_arena) and the namespace-scope carve struct
    (gen_arena_carve_struct) are guaranteed to walk the same layout."""
    t_buffers: list
    temp_mem_size: int
    topology_count: int
    ximat_size: int


def _resolve_arena_layout(self, extra_t_buffers, temp_mem_size,
                          include_topology_helpers, ximat_size,
                          apply_runtime_transform_band = False):
    """Resolve the FINAL (t_buffers, temp_mem_size, topology_count,
    ximat_size) that gen_declare_shared_arena receives.

    apply_runtime_transform_band folds the XImats-flavor runtime_transform
    +36*NB temp reserve (see gen_XImats_helpers_temp_shared_memory_code's
    comment for the full rationale); callers pass the same condition they
    previously applied inline. Single source of truth shared with
    gen_arena_carve_struct."""
    t_buffers = list(extra_t_buffers) if extra_t_buffers is not None else []
    if apply_runtime_transform_band:
        temp_mem_size = int(temp_mem_size or 0) + 36 * self.robot.get_num_joints()
    topology_count = self.gen_topology_helpers_size() if include_topology_helpers else 0
    return ArenaLayout(t_buffers, temp_mem_size, topology_count, ximat_size)


def gen_declare_shared_arena(self, t_buffers, temp_mem_size, include_topology_helpers = True,
                             ximat_name = "s_XImats", ximat_size = 0,
                             temp_name = "s_temp", topology_name = "s_topology_helpers",
                             tier_workspace_expr = None,
                             arena_base_expr = None):
    """Emit the shared-memory arena layout.

    When ``tier_workspace_expr`` is non-None, the ``s_temp`` slot becomes
    tier-aware: at TIER_SHARED the slot is allocated from the arena as usual;
    at TIER_LITE+/MINIMAL the slot is sourced from the supplied workspace
    pointer expression (e.g. ``"d_workspace"``) and the arena allocation
    skips the temp slot entirely, freeing that smem for the caller's outer
    kernel. The arena_offset variable accumulates conditionally so trailing
    slots (topology) shift up at LITE+/MINIMAL.

    The caller must declare ``RESOURCE_TIER`` as a template parameter and
    expose ``tier_workspace_expr`` as a function argument.

    When ``arena_base_expr`` is non-None the arena is sourced from a CALLER
    pointer (e.g. ``"s_scratch"``) instead of the kernel's ``extern __shared__``
    dynamic-smem block. This lets an `_inner` lay out the same sub-buffers from
    memory the caller already owns -- so it can be invoked from another kernel
    (e.g. GATO's BSQP) without the ``extern __shared__`` aliasing the caller's
    live arena. The base must be at least 16-byte aligned (it is reinterpreted
    to ``unsigned char *`` and the per-slot grid_align_up handles the rest).
    Default None preserves the ``extern __shared__`` declaration verbatim, so
    every existing caller is byte-identical.
    """
    topology_count = self.gen_topology_helpers_size() if include_topology_helpers else 0
    # A t_buffer count may be a C++ constexpr expression string (e.g. a per-tier
    # slot size like "REGRESSOR_Y_OUTPUT_SLOT") rather than a Python int; such slots are
    # tier-routed and excluded from the (debug-only) Python fixed-size accounting.
    def _int_or_zero(v):
        try:
            return int(v)
        except (TypeError, ValueError):
            return 0
    fixed_t_region_count = sum(_int_or_zero(count) for _, count in t_buffers)
    if ximat_size:
        fixed_t_region_count += int(ximat_size)
    temp_size_int = int(temp_mem_size) if temp_mem_size is not None else 0
    t_region_count = fixed_t_region_count + temp_size_int
    # If any t_buffer count is a C++ constexpr-string (tier-routed slot like a
    # per-tier spilled buffer), the Python int sum above undercounts it. Build a
    # C++ sum expression so the (debug-only) layout assert stays exact at every
    # tier. has_expr_count => the t_region_count int is incomplete; use the expr.
    has_expr_count = any(not isinstance(count, int) for _, count in t_buffers)
    # What was carved, and where in the stream: the emitter of a launch-size constant reads this
    # (shared_arena_counts) so that the constant is the layout, not a second computation of it.
    if not hasattr(self, "shared_arena_log"):
        self.shared_arena_log = []
    # the function being emitted: its "void name(" is the last one in the stream, a few lines up
    owner = re.findall(r"\bvoid\s+(\w+)\s*\(", self.code_str[-8000:])
    self.shared_arena_log.append((owner[-1] if owner else None, arena_base_expr,
                                  None if has_expr_count or tier_workspace_expr is not None else t_region_count,
                                  topology_count, getattr(self, "shared_arena_branch", None)))
    t_region_count_expr = " + ".join(["0"] + [str(count) for _, count in t_buffers]
                                     + ([str(int(ximat_size))] if ximat_size else [])
                                     + ([str(temp_size_int)] if temp_size_int else []))
    self.gen_add_code_line("// GRID shared arena layout")
    for name, count in t_buffers:
        self.gen_add_code_line("//   T " + name + "[" + str(count) + "]")
    if ximat_size:
        self.gen_add_code_line("//   T " + ximat_name + "[" + str(ximat_size) + "]")
    if temp_size_int != 0:
        if tier_workspace_expr is not None:
            self.gen_add_code_line("//   T " + temp_name + "[" + str(temp_mem_size) + "] (TIER_SHARED only; LITE/MINIMAL route to " + tier_workspace_expr + ")")
        else:
            self.gen_add_code_line("//   T " + temp_name + "[" + str(temp_mem_size) + "]")
    if topology_count > 0:
        self.gen_add_code_line("//   int " + topology_name + "[" + str(topology_count) + "]")
    if arena_base_expr is None:
        self.gen_add_code_line("extern __shared__ __align__(16) unsigned char s_arena[];")
    else:
        self.gen_add_code_line("unsigned char *s_arena = reinterpret_cast<unsigned char *>(" + arena_base_expr + ");")
    self.gen_add_code_line("size_t s_arena_offset = 0;")
    for name, count in t_buffers:
        self.gen_add_code_line("s_arena_offset = grid_align_up(s_arena_offset, alignof(T));")
        self.gen_add_code_line("T *" + name + " = grid_arena_ptr<T>(s_arena, s_arena_offset);")
        self.gen_add_code_line("s_arena_offset += sizeof(T) * static_cast<size_t>(" + str(count) + ");")
    if ximat_size:
        self.gen_add_code_line("s_arena_offset = grid_align_up(s_arena_offset, alignof(T));")
        self.gen_add_code_line("T *" + ximat_name + " = grid_arena_ptr<T>(s_arena, s_arena_offset);")
        self.gen_add_code_line("s_arena_offset += sizeof(T) * static_cast<size_t>(" + str(ximat_size) + ");")
    if temp_size_int != 0:
        if tier_workspace_expr is not None:
            self.gen_add_code_line("T *" + temp_name + ";")
            self.gen_add_code_line("if constexpr (RESOURCE_TIER == TIER_SHARED) {", True)
            self.gen_add_code_line("(void)" + tier_workspace_expr + ";")
            self.gen_add_code_line("s_arena_offset = grid_align_up(s_arena_offset, alignof(T));")
            self.gen_add_code_line(temp_name + " = grid_arena_ptr<T>(s_arena, s_arena_offset);")
            self.gen_add_code_line("s_arena_offset += sizeof(T) * static_cast<size_t>(" + str(temp_mem_size) + ");")
            self.gen_add_end_control_flow()
            self.gen_add_code_line("else {", True)
            self.gen_add_code_line(temp_name + " = " + tier_workspace_expr + ";")
            self.gen_add_end_control_flow()
        else:
            self.gen_add_code_line("s_arena_offset = grid_align_up(s_arena_offset, alignof(T));")
            self.gen_add_code_line("T *" + temp_name + " = grid_arena_ptr<T>(s_arena, s_arena_offset);")
            self.gen_add_code_line("s_arena_offset += sizeof(T) * static_cast<size_t>(" + str(temp_mem_size) + ");")
    else:
        self.gen_add_code_line("T *" + temp_name + " = nullptr;")
    if topology_count > 0:
        self.gen_add_code_line("s_arena_offset = grid_align_up(s_arena_offset, alignof(int));")
        self.gen_add_code_line("int *" + topology_name + " = grid_arena_ptr<int>(s_arena, s_arena_offset);")
        self.gen_add_code_line("s_arena_offset += sizeof(int) * static_cast<size_t>(" + str(topology_count) + ");")
    else:
        # Always declare the pointer (nullptr) so inner-function call sites can pass
        # it uniformly even when this robot allocates no topology helpers.
        self.gen_add_code_line("int *" + topology_name + " = nullptr;")
    self.gen_add_code_line("#ifdef GRID_CUDA_DEBUG_LAYOUT")
    # The size authority includes trailing 16-byte padding, whereas the carve
    # stops after the final live slot. Compare like-for-like without relaxing
    # the equality or adding any release-mode allocation/work.
    self.gen_add_code_line("s_arena_offset = grid_align_up(s_arena_offset, 16);")
    if tier_workspace_expr is not None and temp_size_int != 0:
        # Different t_region_count per tier: PERF includes temp; LITE+ excludes it
        self.gen_add_code_line("if constexpr (RESOURCE_TIER == TIER_SHARED) {", True)
        self.gen_add_code_line("assert(s_arena_offset == grid_shared_arena_bytes<T>(" + str(t_region_count) + ", " + str(topology_count) + "));")
        self.gen_add_end_control_flow()
        self.gen_add_code_line("else {", True)
        self.gen_add_code_line("assert(s_arena_offset == grid_shared_arena_bytes<T>(" + str(fixed_t_region_count) + ", " + str(topology_count) + "));")
        self.gen_add_end_control_flow()
    elif has_expr_count:
        # Tier-routed slot present: the C++ slot-size expression is exact per tier.
        self.gen_add_code_line("assert(s_arena_offset == grid_shared_arena_bytes<T>(static_cast<size_t>(" + t_region_count_expr + "), " + str(topology_count) + "));")
    else:
        self.gen_add_code_line("assert(s_arena_offset == grid_shared_arena_bytes<T>(" + str(t_region_count) + ", " + str(topology_count) + "));")
    self.gen_add_code_line("#endif")
    self.gen_add_code_line("(void)s_arena_offset;")

def shared_arena_counts(self, functions, base = None, without = ()):
    """The largest arena the named, already emitted functions carve: ``(T count, int count)``.

    ``without`` names branches to leave out: an emitter sets ``self.shared_arena_branch`` while it
    writes a carve that only some template arguments instantiate, and a kernel that never
    passes those arguments does not reserve for it.

    ``base`` None selects the carves of the kernel's own dynamic block (``extern __shared__``);
    a name selects the carves from that caller-provided pointer. A launch-size constant built
    from this is the layout itself. Raises when a function carved nothing, or carved an arena
    whose size depends on the tier: such a kernel needs a per-tier constant."""
    found = {}
    for owner, carved_from, t_count, int_count, branch in getattr(self, "shared_arena_log", []):
        if owner not in functions or carved_from != base or branch in without:
            continue
        if t_count is None:
            raise RuntimeError(owner + ": its shared arena is sized per tier; no single launch size covers it")
        found.setdefault(owner, []).append((t_count, int_count))
    missing = [name for name in functions if name not in found]
    if missing:
        raise RuntimeError("no shared-arena layout was recorded for " + ", ".join(missing)
                           + "; a launch size cannot be derived from it")
    counts = [c for group in found.values() for c in group]
    if len({int_count for _, int_count in counts}) != 1:
        raise RuntimeError("the arenas of " + ", ".join(functions) + " hold different integer counts")
    return max(t for t, _ in counts), counts[0][1]

def gen_arena_carve_struct(self, struct_name, layout, sizer_expr,
                           expected_t_count = None,
                           ximat_name = "s_XImats", temp_name = "s_temp",
                           topology_name = "s_topology_helpers", doc = None,
                           helper_ns = "", host_device = False, checked_bind = False):
    """Emit a NAMESPACE-scope carve struct mirroring one kernel's shared-arena
    layout (TIER_SHARED shape only, no tier branch), so an external caller
    (e.g. GATO's BSQP) can allocate <sizer_expr> bytes and carve the exact
    sub-buffer layout the kernel/device path expects — without depending on
    the arena internals.

    `layout` MUST come from _resolve_arena_layout (the same call the kernel's
    arena emission uses) so the two walks cannot drift. carve() replays
    gen_declare_shared_arena's exact sequence: per-T-slot align alignof(T),
    ximats, temp, align alignof(int) topology, align-16 byte regions.

    The device-side assert is `total <= sizer_expr` (the allocation-safety
    contract; the sizer rounds its final total up to 16 bytes so equality is
    not the invariant). Exactness is enforced HERE at emission time instead:
    pass expected_t_count = the t-count baked into the sizer and codegen fails
    loudly on any mismatch."""
    fixed_t_count = sum(int(c) for _, c in layout.t_buffers if isinstance(c, int))
    if any(not isinstance(c, int) for _, c in layout.t_buffers):
        raise RuntimeError("gen_arena_carve_struct(" + struct_name + "): expr-string t_buffer "
                           "counts are not supported (tier-routed slots have no single "
                           "TIER_SHARED shape)")
    total_t_count = fixed_t_count + int(layout.ximat_size or 0) + int(layout.temp_mem_size or 0)
    if expected_t_count is not None and total_t_count != int(expected_t_count):
        raise RuntimeError("gen_arena_carve_struct(" + struct_name + "): resolved t-count "
                           + str(total_t_count) + " != sizer t-count " + str(int(expected_t_count))
                           + " — carve layout would not match the launched smem")
    if doc:
        self.gen_add_func_doc(doc, [], [], None)
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("struct " + struct_name + " {", True)
    for name, _count in layout.t_buffers:
        self.gen_add_code_line("T *" + name + ";")
    if layout.ximat_size:
        self.gen_add_code_line("T *" + ximat_name + ";")
    self.gen_add_code_line("T *" + temp_name + ";")
    self.gen_add_code_line("int *" + topology_name + ";")
    if checked_bind:
        self.gen_add_code_line("// Checked arena interface begins.")
        for name, count in layout.t_buffers:
            self.gen_add_code_line(f"static constexpr size_t {name}_count = {count};")
        self.gen_add_code_line(f"static constexpr size_t {temp_name}_count = {layout.temp_mem_size};")
        self.gen_add_code_line(f"static constexpr size_t {ximat_name}_count = {layout.ximat_size};")
        self.gen_add_code_line(f"static constexpr size_t {topology_name}_count = {layout.topology_count};")
        self.gen_add_code_line("static __host__ __device__ constexpr size_t bytes() { return " + sizer_expr + "; }")
        self.gen_add_code_line("static __host__ __device__ constexpr size_t alignment() { return 16; }")
        qual = "__host__ __device__" if host_device else "__device__"
        self.gen_add_code_line("static " + qual + " bool bind(void *base, size_t capacity, " + struct_name + " &out) {", True)
        self.gen_add_code_line("if (!base || capacity < bytes() || reinterpret_cast<uintptr_t>(base) % alignment()) return false;")
        self.gen_add_code_line("out = carve(base); return true;")
        self.gen_add_end_control_flow()
        self.gen_add_code_line("// Checked arena interface ends.")
    qualifier = "__host__ __device__" if host_device else "__device__"
    def pointer(kind):
        if host_device:
            return "reinterpret_cast<" + kind + " *>(s_arena + s_arena_offset)"
        return helper_ns + "grid_arena_ptr<" + kind + ">(s_arena, s_arena_offset)"
    self.gen_add_code_line("static " + qualifier + " " + struct_name + "<T> carve(void *base) {", True)
    self.gen_add_code_line("unsigned char *s_arena = reinterpret_cast<unsigned char *>(base);")
    self.gen_add_code_line("size_t s_arena_offset = 0;")
    self.gen_add_code_line(struct_name + "<T> a;")
    for name, count in layout.t_buffers:
        self.gen_add_code_line("s_arena_offset = " + helper_ns + "grid_align_up(s_arena_offset, alignof(T));")
        self.gen_add_code_line("a." + name + " = " + pointer("T") + ";")
        self.gen_add_code_line("s_arena_offset += sizeof(T) * static_cast<size_t>(" + str(count) + ");")
    if layout.ximat_size:
        self.gen_add_code_line("s_arena_offset = " + helper_ns + "grid_align_up(s_arena_offset, alignof(T));")
        self.gen_add_code_line("a." + ximat_name + " = " + pointer("T") + ";")
        self.gen_add_code_line("s_arena_offset += sizeof(T) * static_cast<size_t>(" + str(int(layout.ximat_size)) + ");")
    if int(layout.temp_mem_size or 0) != 0:
        self.gen_add_code_line("s_arena_offset = " + helper_ns + "grid_align_up(s_arena_offset, alignof(T));")
        self.gen_add_code_line("a." + temp_name + " = " + pointer("T") + ";")
        self.gen_add_code_line("s_arena_offset += sizeof(T) * static_cast<size_t>(" + str(int(layout.temp_mem_size)) + ");")
    else:
        self.gen_add_code_line("a." + temp_name + " = nullptr;")
    if layout.topology_count > 0:
        self.gen_add_code_line("s_arena_offset = " + helper_ns + "grid_align_up(s_arena_offset, alignof(int));")
        self.gen_add_code_line("a." + topology_name + " = " + pointer("int") + ";")
        self.gen_add_code_line("s_arena_offset += sizeof(int) * static_cast<size_t>(" + str(layout.topology_count) + ");")
    else:
        self.gen_add_code_line("a." + topology_name + " = nullptr;")
    self.gen_add_code_line("#ifdef GRID_CUDA_DEBUG_LAYOUT")
    # Parenthesize template commas so the preprocessor sees one assert argument.
    self.gen_add_code_line("assert((s_arena_offset <= " + sizer_expr + "));")
    self.gen_add_code_line("#endif")
    self.gen_add_code_line("(void)s_arena_offset;")
    self.gen_add_code_line("return a;")
    self.gen_add_end_control_flow()  # closes carve()
    self.indent_level -= 1
    self.gen_add_code_line("};\n")   # closes the struct (mirror gen_add_end_function spacing)



def gen_device_wrapper(self, func_desc, func_def, shared_mem_size, inner_call_fn,
                       template_line = "template <typename T>",
                       func_notes = None, func_params = None,
                       extra_t_buffers = None,
                       tier_workspace_expr = None, skip_floating_base_X = False,
                       xmats_hom = False, include_gradients = False, include_hessians = False):
    """Emit the shared `__device__` wrapper skeleton common to the simple
    inline-CUDA device entry points (id / fd / aba / crba / minv /
    idsva_so / integrator, and — with ``xmats_hom=True`` — the kinematics
    wrappers end_effector_pose / _gradient / _hessian whose arena is the
    XmatsHom layout and whose loader is load_update_XmatsHom_helpers;
    hygiene 6/9, 2026-09-24, byte-identical). Each of these repeats the
    identical sequence:

        gen_add_func_doc(...)
        gen_add_code_line(<template line>)
        gen_add_code_line("__device__")
        gen_add_code_line(func_def, True)
        gen_XImats_helpers_temp_shared_memory_code(shared_mem_size, ...)
        gen_load_update_XImats_helpers_function_call(...)
        <per-algo inner call(s)>
        gen_add_end_function()

    The genuinely per-algo parts are kept as parameters, NOT erased:
      - `func_def`        : the full signature string (built by the caller).
      - `template_line`   : `<typename T>` vs the tier-aware /
                            IntegratorType variants.
      - `extra_t_buffers` : the algo's extra smem t-regions (default none).
      - `tier_workspace_expr` : the LITE/MINIMAL whole-arena repoint target
                            (only the tier-aware device paths set this).
      - `skip_floating_base_X` : CRBA-only surgical lever on the XImats load.
      - `xmats_hom` / `include_gradients` / `include_hessians` : the
                            XmatsHom-arena variant (kinematics wrappers): arena +
                            loader come from the XmatsHom helpers.
      - `inner_call_fn`   : a 0-arg closure that emits the per-algo inner
                            call(s) between the XImats load and the function
                            end (the irreducibly per-algo body).

    The (B+C §1.1) consolidation: every matching `gen_*_device` shrinks to
    building its `func_def`/params then ONE call here. Output is byte-identical
    to the pre-collapse hand-rolled wrappers."""
    self.gen_add_func_doc(func_desc, func_notes if func_notes is not None else [],
                          func_params if func_params is not None else [], None)
    self.gen_add_code_line(template_line)
    self.gen_add_code_line("__device__")
    self.gen_add_code_line(func_def, True)
    if xmats_hom:
        self.gen_XmatsHom_helpers_temp_shared_memory_code(
            shared_mem_size, include_gradients = include_gradients, include_hessians = include_hessians,
            extra_t_buffers = extra_t_buffers)
        self.gen_load_update_XmatsHom_helpers_function_call(include_gradients = include_gradients,
                                                            include_hessians = include_hessians)
    else:
        self.gen_XImats_helpers_temp_shared_memory_code(
            shared_mem_size, extra_t_buffers = extra_t_buffers,
            tier_workspace_expr = tier_workspace_expr)
        self.gen_load_update_XImats_helpers_function_call(skip_floating_base_X = skip_floating_base_X)
    inner_call_fn()
    self.gen_add_end_function()

def gen_tier_dispatch(self, picks, emit_body_fn):
    """Emit the per-tier spill-pick dispatch scaffolding shared by 12 kernel
    emitters (crba / fd / forward_dynamics_gradient / aba / fdsva_so / integrator / minv / inverse_dynamics_gradient /
    end_effector_pose_gradient / d2ee / idsva_so body+world). Every site repeated the identical
    scaffolding (B+C §1.2):

        picks = getattr(self, "<algo>_spill_tier_3way", (...))
        if picks[0] == picks[1] == picks[2]:
            <emit body for picks[0]>
        else:
            tier_names = ("TIER_SHARED", "TIER_LITE", "TIER_MINIMAL")
            for tier_idx, (tier_name, pick) in enumerate(zip(tier_names, picks)):
                head = "if constexpr (RESOURCE_TIER == "+tier_name+") {" if tier_idx==0
                       else "else if constexpr (RESOURCE_TIER == "+tier_name+") {"
                self.gen_add_code_line(head, True)
                <emit body for pick>
                self.gen_add_end_control_flow()

    `picks` is the (perf, lite, minimal) 3-tuple. `emit_body_fn(pick)` is the
    per-algo closure that unpacks `pick` (e.g. `bool(pick)`, or
    `_<ALGO>_PICK_FLAGS[pick]`) and emits that tier's
    `_emit_<algo>_kernel_body_for_flags(...)`. When all three picks agree the
    body is emitted once with no if-constexpr guard (byte-identical to the
    collapsed-single-body original); otherwise the three-branch constexpr
    ladder is emitted. The tier-name tuple is single-sourced here (T5's
    TIER_SHARED/TIER_LITE/TIER_MINIMAL symbols)."""
    if picks[0] == picks[1] == picks[2]:
        emit_body_fn(picks[0])
    else:
        tier_names = ("TIER_SHARED", "TIER_LITE", "TIER_MINIMAL")
        for tier_idx, (tier_name, pick) in enumerate(zip(tier_names, picks)):
            head = "if constexpr (RESOURCE_TIER == " + tier_name + ") {" if tier_idx == 0 else \
                   "else if constexpr (RESOURCE_TIER == " + tier_name + ") {"
            self.gen_add_code_line(head, True)
            emit_body_fn(pick)
            self.gen_add_end_control_flow()


def ident_suffix(name):
    """The suffix that names a target-specific emitted symbol: "_<name>" with
    every character that is not legal in a C identifier replaced by an
    underscore, or "" when there is no name. The raw name stays the key for
    looking the joint up in the robot tree; only the emitted symbol changes.
    A hyphenated fixed-joint name (UR5e: "tool0-flange") used to be pasted
    into function and kernel names and broke the compile (2026-10-16)."""
    if not name:
        return ""
    import re
    return "_" + re.sub(r"[^0-9A-Za-z_]", "_", str(name))
