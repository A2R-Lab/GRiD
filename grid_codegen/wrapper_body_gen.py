"""Generate C-ABI wrapper bodies from ABI_SPECS (P1, increment 1).

Emits the TIGHT-STYLE family of numpy C-ABI bodies in
bindings/grid_rbd/wrapper_template.cu from their AbiSpec rows. The generated
text lives CHECKED-IN between BEGIN/END markers in the template (same pattern
as the baked launch configs): regenerate with

    .venv/bin/python -m grid_codegen.wrapper_body_gen        # rewrites the block
    .venv/bin/python -m grid_codegen.wrapper_body_gen --check # drift check (CI)

test/test_wrapper_generated_block.py runs --check so the block can never
drift from the table. Emission is CANONICAL (uniform formatting; stub voids
every param — two hand bodies were less consistent, reviewed 2026-08-29);
semantic equivalence to the replaced hand bodies was proven by the offline
diff harness before the swap (see auto_dispatch_design_2026-08-28.md).

Emitter rules worth knowing:
- out_size_expr is ALWAYS emitted parenthesized — additive expressions are
  precedence-load-bearing inside `(size_t)batch * <expr> * sizeof(T)` (a stripped
  paren here was the bug class the offline harness caught).
- Three generated regions (REGIONS): the C-ABI bodies, the kernel_max_threads
  branch table (incr-4a), and the mjx twin bodies (incr-4b — 30 twins from the
  same spec rows; the 4 plant cost twins and tool_fext/fk_batched stay
  hand-written by design).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from .abi_specs import ABI_SPECS, AbiSpec, VJP_FORWARD_KEYS, VJP_GRAD_KEYS, surface_signature


# Increment-1 scope: the tight-style family (no sig-fork, no qdd fork, no
# IT dispatch, no body_override).
GENERATED_KEYS: tuple[str, ...] = (
    "forward_dynamics_armature_gradient",
    # increment 1: tight style
    "nonlinear_effects", "generalized_gravity", "coriolis_matrix",
    "energy", "com", "ccrba", "dccrba", "cmm_time_variation",
    "kinetic_energy_regressor", "potential_energy_regressor",
    "frame_jacobian", "frame_jacobian_dot", "osc_inertia",
    "frame_velocity", "frame_acceleration",
    "frame_velocity_gradient", "frame_acceleration_gradient",
    # increment 2a: expanded style (sig-fork; std5/so4 template shapes).
    # Canonicalized vs the hand originals: no nj/nv locals (grid:: names
    # inline) and a uniform (size_t)batch cast — both meaning-preserving,
    # verified by the relaxed semantic harness before the swap.
    "minv", "crba", "end_effector_pose", "end_effector_pose_gradient",
    "end_effector_pose_hessian", "idsva_so", "fdsva_so",
    # increment 2b: f_ext-epilogue class (apply/reset around the sync) and the
    # qdd flag-fork pair; two more template shapes (qdd6, fdgrad5). The sig
    # comment is emitted ONCE above a qdd fork (hand originals repeated it in
    # both branches — comment-only canonicalization).
    "forward_dynamics", "aba", "inverse_dynamics",
    "inverse_dynamics_gradient", "forward_dynamics_gradient",
    # increment 3: IT-dispatch bodies (integrator family — launch via the
    # GRID_RBD_IT_DISPATCH macro into the template <IntegratorType> launchers,
    # post-dispatch 200+e consume), the regressor (pure tight style), and the
    # runtime-EE pair (XTOOL_STAGING feature). Only tool_fext + fk_batched
    # remain hand-written (bespoke by design).
    "integrator", "integrator_gradient", "inverse_dynamics_regressor",
    "end_effector_pose_runtime", "end_effector_pose_gradient_runtime",
)

# IT-dispatch rows: the C-ABI body forwards to a hand-written host launcher
# (above the block) that owns the <IntegratorType> template switch.
IT_LAUNCHER: dict[str, str] = {
    "integrator": "launch_integrator_host",
    "integrator_gradient": "launch_integrator_grad_host",
}

# Runtime-EE rows stage the 4x4 col-major SE(3) tool transform to the device
# before launch (identity when offset==nullptr => frame origin).
XTOOL_STAGING: frozenset[str] = frozenset(
    {"end_effector_pose_runtime", "end_effector_pose_gradient_runtime"})
XTOOL_BLOCK = (
    "    // stage the runtime offset (frame origin when offset==nullptr):\n"
    "    // offset is the 4x4 col-major SE(3) tool/tip transform (16 floats); identity => frame origin.\n"
    "    T Xtool[16] = {static_cast<T>(1),0,0,0, 0,static_cast<T>(1),0,0,\n"
    "                   0,0,static_cast<T>(1),0, 0,0,0,static_cast<T>(1)};\n"
    "    if (offset) { for (int i = 0; i < 16; ++i) Xtool[i] = offset[i]; }\n"
    "    if (cudaMemcpy(g_data->d_eepose_runtime_offset, Xtool, 16*sizeof(T),\n"
    "                   cudaMemcpyHostToDevice) != cudaSuccess) return grid_rbd_fail(101);")

BEGIN = "// ── BEGIN GENERATED C-ABI BODIES (grid_codegen/wrapper_body_gen.py — do not hand-edit) ──"
END = "// ── END GENERATED C-ABI BODIES ──"

# ── kernel_max_threads branch table (P1 incr-4a) ─────────────────────────────
# The grid_rbd_kernel_max_threads switch is generated between these markers.
# Row data: (autotune_key, algo_short) in the emitted (= historical) order;
# gate/kernel/enum derive uniformly from algo_short, and the overload cast
# comes from _kernel_attrs.KERNEL_OVERLOADS (the LAST non-single_timing entry
# — for the qdd-forked kernels that is the no-qdd overload; both share
# __launch_bounds__ so either reports the same ceiling), reformatted to the
# switch's compact spelling. The idsva_so frame dispatcher and the batch-2
# divider comment are positioned literals.
CEIL_BEGIN = ("// ── BEGIN GENERATED KERNEL_MAX_THREADS BRANCHES "
              "(grid_codegen/wrapper_body_gen.py — do not hand-edit) ──")
CEIL_END = "// ── END GENERATED KERNEL_MAX_THREADS BRANCHES ──"

_CEIL_DISPATCH = "__idsva_so_dispatch__"
_CEIL_DIVIDER = "__divider__"
CEIL_ROWS: tuple[tuple[str, str], ...] = (
    ("id", "inverse_dynamics"),
    ("minv", "minv"),
    ("fd", "forward_dynamics"),
    ("aba", "aba"),
    ("crba", "crba"),
    ("id_du", "inverse_dynamics_gradient"),
    ("fd_du", "forward_dynamics_gradient"),
    ("ee_pose", "end_effector_pose"),
    ("ee_pose_gradient", "end_effector_pose_gradient"),
    ("ee_pose_hessian", "end_effector_pose_hessian"),
    ("idsva_so", _CEIL_DISPATCH),
    ("fdsva_so", "fdsva_so"),
    ("", _CEIL_DIVIDER),
    ("f_ext_gradient", "f_ext_gradient"),
    ("f_ext_gradient_dq", "f_ext_gradient_dq"),
    ("inverse_dynamics_regressor", "inverse_dynamics_regressor"),
    ("forward_dynamics_parameter_gradient", "forward_dynamics_parameter_gradient"),
    ("kinetic_energy_regressor", "kinetic_energy_regressor"),
    ("potential_energy_regressor", "potential_energy_regressor"),
    ("frame_jacobian", "frame_jacobian"),
    ("frame_jacobian_dot", "frame_jacobian_dot"),
    ("osc_inertia", "osc_inertia"),
    ("frame_velocity", "frame_velocity"),
    ("frame_acceleration", "frame_acceleration"),
    ("frame_velocity_gradient", "frame_velocity_gradient"),
    ("frame_acceleration_gradient", "frame_acceleration_gradient"),
    ("generalized_gravity", "generalized_gravity"),
    ("nonlinear_effects", "nonlinear_effects"),
    ("energy", "energy"),
    ("com", "com"),
    ("ccrba", "ccrba"),
    ("coriolis_matrix", "coriolis_matrix"),
    ("dccrba", "dccrba"),
    ("cmm_time_variation", "cmm_time_variation"),
)
# The EE kernels are baked behind static/runtime selector macros — the branch
# takes the macro's address so it queries whichever kernel this .so baked.
CEIL_KERNEL_OVERRIDE: dict[str, str] = {
    "end_effector_pose": "GRID_RBD_EE_POSE_KERNEL",
    "end_effector_pose_gradient": "GRID_RBD_EE_POSE_GRADIENT_KERNEL",
    "end_effector_pose_hessian": "GRID_RBD_EE_POSE_HESSIAN_KERNEL",
}
_CEIL_DISPATCH_BLOCK = """\
    if (std::strcmp(algo, "idsva_so") == 0) {
        // Dispatcher: the codegen emits EXACTLY ONE concrete frame kernel per robot
        // (world for floating/spherical, body for cardinal fixed). Query whichever
        // variant is present, at its frame-specific tier. Frame-specific ceilings can
        // differ (different register footprints) — correct, we want the one that runs.
#if GRID_HAS_IDSVA_SO_WORLD_FRAME
        return GRID_KERNEL_CEIL(idsva_so_world_frame_kernel, GRID_ALGO_IDSVA_SO_WORLD_FRAME,
                                void(*)(T*, unsigned char*, const T*, const int, RM, T*, const T, const int));
#elif GRID_HAS_IDSVA_SO_BODY_FRAME
        return GRID_KERNEL_CEIL(idsva_so_body_frame_kernel, GRID_ALGO_IDSVA_SO_BODY_FRAME,
                                void(*)(T*, unsigned char*, const T*, const int, RM, T*, const T, const int));
#else
        return -1;
#endif
    }"""
_CEIL_DIVIDER_LINE = ("    // ─ batch-2 coverage extension (2026-08-26): "
                      "keys are the FULL symbol names ─")


def _ceil_sig(short: str) -> str:
    """The branch's compact cast: the LAST non-single_timing overload for this
    kernel from KERNEL_OVERLOADS, reformatted (robotModel first — it contains
    'T *'; then the pointer-spacing collapses)."""
    from .kernel_attrs import KERNEL_OVERLOADS
    cands = [sig for name, sig in KERNEL_OVERLOADS[short]
             if not name.startswith(short + "_kernel_single_timing")]
    sig = cands[-1]
    sig = sig.replace("void (*)", "void(*)")
    sig = sig.replace("const robotModel<T> *", "RM")
    sig = sig.replace("unsigned char *", "unsigned char*")
    return sig.replace("T *", "T*")


def _ceil_family(short: str) -> str:
    from .abi_specs import FAMILY_OF
    if short == _CEIL_DISPATCH:
        return FAMILY_OF["idsva_so"]
    return FAMILY_OF[short]


def gen_ceil_block() -> str:
    """Per-family `grid_rbd_family_<f>_kernel_ceiling(algo)` (each address-takes
    only its own family's kernels, fenced into that family's unit; -2 = not my
    key) + the exported core dispatcher. Row order/content as CEIL_ROWS."""
    from .abi_specs import FAMILIES
    parts = [CEIL_BEGIN,
             "// Regenerate: .venv/bin/python -m grid_codegen.wrapper_body_gen",
             "// Rows: CEIL_ROWS (keys crosschecked against the descriptor table's",
             "// autotune_keys by test/test_abi_spec_crosscheck.py), grouped by build family."]
    rows_by_family: dict[str, list[str]] = {f: [] for f in FAMILIES}
    for key, short in CEIL_ROWS:
        if short == _CEIL_DIVIDER:
            continue  # positioned comment, emitted in the dispatcher below
        if short == _CEIL_DISPATCH:
            rows_by_family[_ceil_family(short)].append(_CEIL_DISPATCH_BLOCK)
            continue
        kern = CEIL_KERNEL_OVERRIDE.get(short, short + "_kernel")
        up = short.upper()
        rows_by_family[_ceil_family(short)].append(f"""\
#if GRID_HAS_{up}
    if (std::strcmp(algo, "{key}") == 0)
        return GRID_KERNEL_CEIL({kern}, GRID_ALGO_{up},
                                {_ceil_sig(short)});
#endif""")
    for fam in FAMILIES:
        parts.append(f"// [[unit: {fam}]]")
        parts.append(f"int grid_rbd_family_{fam}_kernel_ceiling(const char* algo) {{")
        parts.append("    using RM = const grid::robotModel<T>*;")
        parts.extend(rows_by_family[fam])
        parts.append("    (void)algo; (void)sizeof(RM);")
        parts.append("    return -2;  // not this family's key")
        parts.append("}")
        parts.append("// [[unit: end]]")
    for fam in FAMILIES:
        parts.append(f"int grid_rbd_family_{fam}_kernel_ceiling(const char* algo);")
    parts.append('extern "C" int grid_rbd_kernel_max_threads(const char* algo) {')
    parts.append("    if (!algo) return -1;")
    parts.append(_CEIL_DIVIDER_LINE)
    for fam in FAMILIES:
        parts.append(f"    {{ int r = grid_rbd_family_{fam}_kernel_ceiling(algo); if (r != -2) return r; }}")
    parts.append("    return -1;  // unknown / not-built algo key")
    parts.append("}")
    parts.append(CEIL_END)
    return "\n".join(parts) + "\n"


# Load-bearing per-body comments preserved from the hand-written originals.
# The standard signature-switch comment (verbatim from the hand originals).
SIG_COMMENT = (
    "// signature switch: the host template carries MUJOCO_OUTPUT on floating\n"
    "// builds regardless of enable_mujoco_kernels — keyed on the per-fn\n"
    "// GRID_RBD_SIG_MJX_* flag _compile.py derives from the generated header\n"
    "// (NOT on GRID_RBD_WITH_MUJOCO, the mjx-KERNELS gate).")

# Load-bearing per-row comments preserved from the hand originals.
PRE_PACK_COMMENTS: dict[str, str] = {
    "idsva_so": (
        "    // idsva_so reads the joint acceleration from the u-slot of d_q_qd_u (s_qdd);\n"
        "    // pack qdd there so the second-order tensors use the requested acceleration."),
}
PRE_LAUNCH_COMMENTS: dict[str, str] = {
    "idsva_so": (
        "// RESOURCE_TIER must match the tier the autotuned thread count was picked for —\n"
        "// the default-tier instantiation with a LITE-tuned count exceeded the default\n"
        "// kernel's register-limited thread cap and failed the launch (invalid argument)."),
    "fdsva_so": (
        "// RESOURCE_TIER must match the autotuned tier (see idsva_so note)."),
}
PRE_COPY_COMMENTS: dict[str, str] = {}

NO_EXIT_COMMENT = (
    "    // NO_EXIT builds: a LAUNCH-time failure inside a generated host wrapper is\n"
    "    // recorded in the sticky slot (the stream stays empty, so the sync above\n"
    "    // returns success — the silent stale-buffer class). Consume it here so the\n"
    "    // caller gets a loud rc instead of plausible garbage.")

BODY_COMMENTS: dict[str, str] = {
    "frame_jacobian": (
        "    // -1 per arg => \"use default\" (leaf-EE / LWA); the host resolves each\n"
        "    // INDEPENDENTLY, so a default target with an explicit frame is honored."),
    "frame_jacobian_dot": (
        "    // -1 per arg => \"use default\" (leaf-EE / LWA); the host resolves each\n"
        "    // INDEPENDENTLY, so a default target with an explicit frame is honored."),
    "frame_velocity": (
        "    // -1 per arg => \"use default\" (leaf-EE / LWA); the host resolves each\n"
        "    // INDEPENDENTLY, so a default target with an explicit frame is honored."),
    "frame_acceleration": (
        "    // -1 per arg => \"use default\" (leaf-EE / LWA); the host resolves each\n"
        "    // INDEPENDENTLY, so a default target with an explicit frame is honored."),
    "frame_velocity_gradient": (
        "    // -1 per arg => \"use default\" (leaf-EE / LWA); the host resolves each\n"
        "    // INDEPENDENTLY, so a default target with an explicit frame is honored."),
    "frame_acceleration_gradient": (
        "    // -1 per arg => \"use default\" (leaf-EE / LWA); the host resolves each\n"
        "    // INDEPENDENTLY, so a default target with an explicit frame is honored."),
}

_PACK = {
    "q_qd_null": "    pack_q_qd_u(g_ctx, q, qd, nullptr, batch, grid::NUM_JOINTS, grid::NUM_VEL);",
    "q_q_null": "    pack_q_qd_u(g_ctx, q, /*qd=*/q, /*u=*/nullptr, batch, grid::NUM_JOINTS, grid::NUM_VEL);",
    "q_qd_u": "    pack_q_qd_u(g_ctx, q, qd, u, batch, grid::NUM_JOINTS, grid::NUM_VEL);",
    "qdd_u_slot": "    pack_q_qd_u(g_ctx, q, qd, qdd, batch, grid::NUM_JOINTS, grid::NUM_VEL);",
    "pack_q": "    pack_q(g_ctx, q, batch, grid::NUM_JOINTS);",
}

_STUB_MSG = {
    "subset": "not built into this .so (subset profile)",
    "reduced": "not generated for this robot (reduced codegen profile)",
    "bare": "not built",
}


def _paren(expr: str) -> str:
    e = expr.strip()
    return e if (e.startswith("(") and e.endswith(")")) or ("+" not in e and "-" not in e) else f"({e})"


def _clamp_target(key, ksym, targs):
    """Select overloaded kernels explicitly when taking their attribute address."""
    target = f"grid::{ksym}<{targs}>"
    # ID uses the supplied acceleration. FD gradients compute their own.
    overload = {"inverse_dynamics": 0, "inverse_dynamics_gradient": 0,
                "forward_dynamics_gradient": 1}
    if key in overload:
        from .kernel_sigs import SIGNATURES
        pointer = SIGNATURES[key][overload[key]].pointer().replace("robotModel<T>", "grid::robotModel<T>")
        target = f"static_cast<{pointer}>({target})"
    return target


# The return code of a joint id outside the robot (_core.cpp rc_message names the range).
RC_BAD_JOINT_ID = 16


def _target_jid_check(spec: AbiSpec) -> str:
    """Refuse an id outside the kernels' per-joint tables. They have one entry per
    joint, which is NUM_BODIES: a mimic joint has an id and a body but no coordinate,
    and a floating base or a ball joint has more coordinates than joints, so
    NUM_JOINTS (the configuration width) is not the joint count.

    W03: the frame_jacobian family (has reference_frame) accepts -1 = the baked
    leaf-EE default (mapped by the grid.cuh host wrapper); the runtime EE ops take a
    resolved joint id only."""
    lo = -1 if "reference_frame" in spec.trailing_runtime_args else 0
    return f"    if (target_jid < {lo} || target_jid >= grid::NUM_BODIES) return {RC_BAD_JOINT_ID};"


def gen_body(spec: AbiSpec) -> str:
    stem = spec.abi_stem or spec.key
    gate = spec.gate_macro or ("GRID_HAS_" + spec.key.upper())
    launch = spec.launch_algo or ("GRID_ALGO_" + spec.key.upper())
    sym = spec.grid_symbol or ("grid::" + spec.key)
    pnames = surface_signature(spec, "cabi")
    out_name = next(n for n in pnames if n.endswith("out") or n == "out")
    sig = ", ".join(f"{t} {n}" for (n, t) in spec.inputs)
    L = [f'extern "C" int grid_rbd_{stem}(long long ctx_id, {sig}) {{',
         f"#{spec.gate_form} {gate}",
         "    GRID_RBD_CTX_OR_RETURN(ctx_id);",
         "    if (batch < 1) return 1;",          # W03: zero batch is an argument error
         "    if (batch > kMaxBatch) return 2;"]
    if "target_jid" in spec.trailing_runtime_args:
        L.append(_target_jid_check(spec))
    if spec.key in PRE_PACK_COMMENTS:
        L.append(PRE_PACK_COMMENTS[spec.key])
    L.append(_PACK[spec.pack_mode])
    if spec.key in XTOOL_STAGING:
        L.append(XTOOL_BLOCK)
    if _mirror_swap(spec):
        L.extend(_mirror_swap_pre(spec, out_name))
    if spec.template_shape != "plain":
        return _gen_expanded(spec, L)
    if spec.key in BODY_COMMENTS:
        L.append(BODY_COMMENTS[spec.key])
    load = ""
    if spec.f_ext_mode == "optional":
        L.append("    T *force = f_ext ? g_data->d_f_ext : nullptr;")
        L.append("    GridForceOutput restore(force, batch);")
        L.extend(_stage_force(spec, "cabi"))
        load = "force, "
    if spec.it_dispatch:
        # the gradient names only the single-stage cases on a model whose gradient
        # kernels support no multi-stage scheme (GRID_RBD_IT_DISPATCH_GRAD)
        macro = "GRID_RBD_IT_DISPATCH_GRAD" if spec.key == "integrator_gradient" else "GRID_RBD_IT_DISPATCH"
        L.append(f"    {macro}(it, {IT_LAUNCHER[spec.key]}, batch, force, gravity, dt);")
    else:
        grav = "gravity, " if spec.takes_gravity else ""
        trail = "".join(", " + a for a in spec.trailing_runtime_args)
        dims = f"grid_rbd_launch_threads_n<grid::{launch}>(g_ctx, batch)"
        if spec.clamp_kernel:
            dims = f"grid_clamp_threads_for({spec.clamp_kernel}, {dims})"
        L.append(f"    {sym}<T>(g_data, g_robot, {load}{grav}batch, "
                 f"dim3((unsigned)batch, 1, 1), {dims}, g_streams{trail});")
    if spec.pre_launch_check:
        L.append("    { cudaError_t _le = cudaGetLastError(); if (_le != cudaSuccess) return grid_rbd_fail(200 + (int)_le); }")
    L.append("    if (int rc = grid_rbd_sync_consume()) return rc;")
    L.extend(_out_copy_lines(spec, out_name, _paren(spec.out_size_expr), gpuerr=True))
    msg = _STUB_MSG.get(spec.not_built_msg, spec.not_built_msg)
    L += [_final_return(spec),
          "#else",
          "    " + " ".join(f"(void){n};" for n in pnames),
          f"    return 3;  // {stem} {msg}",
          "#endif",
          "}"]
    return "\n".join(L) + "\n"


def _mirror_swap(spec: AbiSpec) -> bool:
    """True when the C-ABI body retargets the generated host wrapper's D2H copy at the
    caller's buffer instead of memcpy-ing the pinned h_* mirror afterwards (2026-10-01).
    The host wrapper copies the whole slab into g_data->h_<out>; pointing that member at
    `out` for the duration of the call makes the D2H land in the caller's array directly
    (page-locked when it came from handle.pinned_empty), which removes a second
    full-size host copy (28 ms of a 67 ms g1 idsva_so@1024 call). OPT-IN per spec
    (cabi_direct): only where the wrapper's D2H is proven to copy EXACTLY batch *
    out_size elements (test_cabi_direct_mirror_sizes.py) — a NUM_JOINTS-strided mirror
    on a floating base copies more than the public row and would overflow the caller's
    buffer. The row-pitched vector buffers (h_c/h_qdd) need unpack_rows and stay as they were."""
    return (spec.cabi_direct and spec.out_copy in ("memcpy_h", "cudaMemcpy_d")
            and not spec.out_pitch_expr and bool(spec.out_buffer))


def _mirror_name(spec: AbiSpec) -> str:
    """The pinned host mirror the generated host wrapper downloads into. A memcpy_h row
    names it directly; a cudaMemcpy_d row names the DEVICE buffer (d_X) whose mirror is h_X
    — those C-ABI bodies used to download d_X a second time into the caller's array after
    the wrapper had already downloaded it into h_X."""
    buf = spec.out_buffer
    return buf if buf.startswith("h_") else "h_" + buf[2:]


def _mirror_swap_pre(spec: AbiSpec, out_name: str) -> list[str]:
    """The RAII retarget: GridMirrorRetarget (wrapper_template.cu hand region) points
    g_data->h_<out> at the caller's buffer and its destructor restores the mirror on
    EVERY exit path — the launch-check and sync early returns included — so an error
    can never leave the context aimed at a numpy buffer the caller may free."""
    buf = _mirror_name(spec)
    size = _size_c(spec.out_size_expr)
    return [f"    // D2H straight into the caller's buffer: the host wrapper copies into g_data->{buf};",
            f"    // retarget it at `{out_name}` for this call (scope-restored). See _mirror_swap.",
            f"    GridMirrorRetarget _retarget_{buf}(&g_data->{buf}, {out_name});  "
            f"// (size_t)batch * {size} elements"]


def _mirror_swap_post(spec: AbiSpec) -> list[str]:
    return []  # restored by the guard's destructor


def _out_copy_lines(spec: AbiSpec, out_name: str, size: str, *, gpuerr: bool) -> list[str]:
    """The out-buffer -> caller copy. A row-pitched spec (out_pitch_expr: the
    NUM_JOINTS-strided vector buffers behind NUM_VEL-wide outputs) copies `size`
    elements per row at that pitch; everything else is one contiguous copy."""
    buf = f"g_data->{spec.out_buffer}"
    if spec.out_pitch_expr:
        pitch = _size_c(spec.out_pitch_expr)
        if spec.out_copy == "memcpy_h":
            return [f"    unpack_rows({out_name}, {buf}, batch, {size}, {pitch});"]
        call = (f"cudaMemcpy2D({out_name}, {size} * sizeof(T), {buf}, {pitch} * sizeof(T), "
                f"{size} * sizeof(T), batch, cudaMemcpyDeviceToHost)")
        return [f"    gpuErrchk({call});" if gpuerr else f"    {call};"]
    if _mirror_swap(spec):
        return _mirror_swap_post(spec)
    if spec.out_copy == "memcpy_h":
        return [f"    std::memcpy({out_name}, {buf}, (size_t)batch * {size} * sizeof(T));"]
    call = f"cudaMemcpy({out_name}, {buf}, (size_t)batch * {size} * sizeof(T), cudaMemcpyDeviceToHost)"
    return [f"    gpuErrchk({call});" if gpuerr else f"    {call};"]


def _final_return(spec: AbiSpec) -> str:
    """A body that copies device memory to the caller itself reports that copy's error."""
    copies = spec.out_copy != "memcpy_h" and not _mirror_swap(spec)
    return "    return grid_rbd_copy_consume();" if copies else "    return 0;"


def _size_c(expr: str) -> str:
    """Spell an out_size_expr with fully-qualified names (canonical style)."""
    import re as _re
    e = _re.sub(r"\bnv\b", "grid::NUM_VEL", expr)
    e = _re.sub(r"\bnj\b", "grid::NUM_JOINTS", e)
    return _paren(e)


def _gen_expanded(spec: AbiSpec, L: list[str]) -> str:
    stem = spec.abi_stem or spec.key
    launch = spec.launch_algo or ("GRID_ALGO_" + spec.key.upper())
    sym = spec.grid_symbol or ("grid::" + spec.key)
    pnames = surface_signature(spec, "cabi")
    out_name = next(n for n in pnames if n.endswith("out") or n == "out")
    tier = f"/*RESOURCE_TIER=*/grid::launch_cfg<grid::{launch}>::TIER"

    def mid(qdd_flag=None):
        if spec.template_shape == "std5":
            return "/*USE_COMPRESSED_MEM=*/false, /*KIND=*/grid::GRID_DATA_ALL"
        if spec.template_shape == "qdd6":
            return (f"/*USE_QDD_FLAG=*/{qdd_flag}, /*USE_COMPRESSED_MEM=*/false, "
                    "/*KIND=*/grid::GRID_DATA_ALL")
        if spec.template_shape == "fdgrad5":
            return "/*USE_QDD_MINV_FLAG=*/false, /*KIND=*/grid::GRID_DATA_ALL"
        return "/*KIND=*/grid::GRID_DATA_ALL"  # so4

    grav = "gravity, " if spec.takes_gravity else ""

    load = "f_ext ? g_data->d_f_ext : nullptr, " if spec.f_ext_mode == "optional" else ""
    def launch_lines(qdd_flag=None, indent="    "):
        out = ([f"#if defined({spec.sig_mjx_macro})",
               f"{indent}{sym}<T, {mid(qdd_flag)}, /*MUJOCO_OUTPUT=*/false, {tier}>(",
               "#else"] if spec.sig_mjx_macro else []) + [
               f"{indent}{sym}<T, {mid(qdd_flag)}, {tier}>(",
               ] + (["#endif"] if spec.sig_mjx_macro else []) + [
               f"{indent}    g_data, g_robot, {load}{grav}batch, dim3((unsigned)batch, 1, 1), "
               f"grid_rbd_launch_threads_n<grid::{launch}>(g_ctx, batch), g_streams);"]
        return out

    L.extend(_stage_force(spec, "cabi"))
    L.append("")
    L.append(SIG_COMMENT)
    if spec.key in PRE_LAUNCH_COMMENTS:
        L.append(PRE_LAUNCH_COMMENTS[spec.key])
    if spec.qdd_route == "flag_fork":
        L.append("    if (qdd_opt) {")
        L.append("        // NUM_VEL-wide rows into the NUM_JOINTS-pitched h_qdd (host wrapper copies h_qdd->d_qdd).")
        L.append("        pack_qdd(g_ctx, qdd_opt, batch);")
        L.extend(launch_lines("true", indent="        "))
        L.append("    } else {")
        L.extend(launch_lines("false", indent="        "))
        L.append("    }")
    else:
        L.extend(launch_lines())
    L.append("")
    if spec.f_ext_mode == "optional":
        # reset_f_ext must run BETWEEN the sync and the return — the epilogue
        # sync_consume cannot express (the 11-site class from the audit).
        L.append("    cudaError_t e = cudaDeviceSynchronize();")
        L.append(NO_EXIT_COMMENT)
        L.append("    if (e == cudaSuccess) e = grid_rbd_take_error();")
        L.extend(_reset_force(spec, "cabi"))
        L.append("    if (e != cudaSuccess) return grid_rbd_rc(e);")
    else:
        L.append("    if (int rc = grid_rbd_sync_consume()) return rc;")
    L.append("")
    if spec.key in PRE_COPY_COMMENTS:
        L.append(PRE_COPY_COMMENTS[spec.key])
    L.extend(_out_copy_lines(spec, out_name, _size_c(spec.out_size_expr), gpuerr=False))
    msg = _STUB_MSG.get(spec.not_built_msg, spec.not_built_msg)
    L += [_final_return(spec),
          "#else",
          "    " + " ".join(f"(void){n};" for n in pnames),
          f"    return 3;  // {stem} {msg}",
          "#endif",
          "}"]
    return "\n".join(L) + "\n"


def gen_block() -> str:
    parts = [BEGIN,
             "// Regenerate: .venv/bin/python -m grid_codegen.wrapper_body_gen",
             "// Table: grid_codegen/abi_specs.py (ABI_SPECS); drift-gated by",
             "// test/test_wrapper_generated_block.py.",
             ""]
    for key in GENERATED_KEYS:
        parts.append(_fenced(key, gen_body(ABI_SPECS[key])))
    parts.append(END)
    return "\n".join(parts) + "\n"


# ── world-fixed MuJoCo wrench bodies ─────────────────────────────────────────
# The family's kernels are launched here directly: the C-ABI signature comes
# from the spec row and the kernel pointer from kernel_sigs, so neither is
# written by hand. Launch threads are untuned (GRID_ALGO_COUNT), clamped to the
# kernel's compiled ceiling; the arena constant is the family's own.
WW_BEGIN = ("// ── BEGIN GENERATED WORLD-WRENCH BODIES "
            "(grid_codegen/wrapper_body_gen.py — do not hand-edit) ──")
WW_END = "// ── END GENERATED WORLD-WRENCH BODIES ──"


def _ww_kernel(key, targs="T"):
    from .kernel_sigs import WORLD_WRENCH_SIGNATURES
    pointer = WORLD_WRENCH_SIGNATURES[key][0].pointer().replace("robotModel<T>", "grid::robotModel<T>")
    return f"static_cast<{pointer}>(&grid::{key}_kernel<{targs}>)"


def _ww_smem(kernel):
    if kernel == "integrator_world_wrench":
        expr = "INTEGRATOR_DYNAMIC_SHARED_MEM_BYTES<T, grid::launch_cfg<grid::GRID_ALGO_INTEGRATOR>::TIER>"
    else:
        expr = f"{kernel.upper()}_DYNAMIC_SHARED_MEM_BYTES<T>"
    return f"    const size_t smem = grid::{expr}();"


def _ww_head(spec: AbiSpec) -> list[str]:
    sig = ", ".join(f"{t} {n}" for (n, t) in spec.inputs)
    return [f'extern "C" int grid_rbd_{spec.abi_stem or spec.key}(long long ctx_id, {sig}) {{',
            f"#{spec.gate_form} {spec.gate_macro}",
            "    GRID_RBD_CTX_OR_RETURN(ctx_id);",
            "    if (batch < 1) return 1;",
            "    if (batch > kMaxBatch) return 2;",
            _ww_smem(spec.key),
            f'    if (cudaError_t err = grid::grid_check_dynamic_shared_memory_bytes("{spec.key}", smem); err != cudaSuccess) return grid_rbd_rc(err);']


def _ww_tail(spec: AbiSpec) -> list[str]:
    names = [n for n, _ in spec.inputs]
    return ["#else",
            "    " + " ".join(f"(void){n};" for n in ["ctx_id"] + names),
            f"    return 3;  // {spec.key} not built into this .so",
            "#endif",
            "}"]


def gen_xfrc_to_link_wrench_body() -> str:
    spec = ABI_SPECS["xfrc_to_link_wrench"]
    L = _ww_head(spec) + [
        "    if (!xfrc) return 4;",
        "    pack_q_qd_u(g_ctx, q, /*qd=*/q, /*u=*/nullptr, batch, grid::NUM_JOINTS, grid::NUM_VEL);",
        "    const int stride_q = 3 * grid::NUM_JOINTS;",
        "    if (cudaMemcpy(g_data->d_q_qd_u, g_data->h_q_qd_u, (size_t)batch * stride_q * sizeof(T),",
        "                   cudaMemcpyHostToDevice) != cudaSuccess) return grid_rbd_fail(5);",
        "    // the world rows are staged into the force buffer and converted there, in place",
        "    if (int rc = apply_f_ext(g_ctx, xfrc, batch)) return rc;",
        f"    auto kernel = {_ww_kernel('xfrc_to_link_wrench')};",
        "    cudaError_t e = grid_rbd_allow_smem(kernel, smem);",
        "    if (e == cudaSuccess) {",
        "        kernel<<<grid_rbd_grid_for(g_ctx, batch), grid_clamp_threads_for(kernel, grid_rbd_launch_threads_n<grid::GRID_ALGO_COUNT>(g_ctx, batch)), smem>>>(",
        "            g_data->d_f_ext, g_data->d_q_qd_u, stride_q, g_robot, batch);",
        "        e = cudaGetLastError();",
        "    }",
        "    if (e == cudaSuccess) e = cudaDeviceSynchronize();",
        "    if (e == cudaSuccess) e = grid_rbd_take_error();",
        "    if (e == cudaSuccess) e = cudaMemcpy(out, g_data->d_f_ext, (size_t)batch * 6 * grid::NUM_BODIES * sizeof(T),",
        "                                         cudaMemcpyDeviceToHost);",
        "    reset_f_ext(g_ctx, xfrc, batch, e);",
        "    return grid_rbd_rc(e);",
    ] + _ww_tail(spec)
    return "\n".join(L) + "\n"


def gen_integrator_world_wrench_body() -> str:
    """Launches integrator_world_wrench_kernel the way the generated integrator
    host launches integrator_kernel: same arena constant, tier, thread count and
    workspace-clamped grid. The world rows live in a device buffer of their own
    for the call; the force buffer is the per-stage link-frame scratch."""
    spec = ABI_SPECS["integrator_world_wrench"]
    tier = "grid::launch_cfg<grid::GRID_ALGO_INTEGRATOR>::TIER"
    L = [f"#{spec.gate_form} {spec.gate_macro}",
         "template <grid::IntegratorType IT>",
         "// One launcher for the three surfaces: the C-ABI body passes the default stream, the",
         "// JAX handler and the torch op their own. *status carries the attribute call's result.",
         "static void launch_integrator_world_wrench(GridCtx *ctx, cudaStream_t stream, int batch, const T *d_xfrc, T gravity, T dt, cudaError_t *status) {",
         "    GRID_RBD_CTX_LOCALS(ctx);",
         f"    auto kernel = {_ww_kernel('integrator_world_wrench', 'T, IT, ' + tier)};",
         _ww_smem(spec.key),
         "    *status = grid_rbd_allow_smem(kernel, smem);",
         "    if (*status != cudaSuccess) return;",
         "    kernel<<<grid_rbd_grid_for(g_ctx, batch), grid_clamp_threads_for(kernel, grid_rbd_launch_threads_n<grid::GRID_ALGO_INTEGRATOR>(g_ctx, batch)), smem, stream>>>(",
         "        g_data->d_x_kp1, g_data->d_workspace, g_data->d_q_qd_u, 3 * grid::NUM_JOINTS, g_robot,",
         "        g_data->d_f_ext, d_xfrc, gravity, dt, batch);",
         "}",
         "#endif"]
    L += _ww_head(spec) + [
        "    if (!xfrc) return 4;",
        "    if (it < 0 || it > 5) return 3;",
        "    pack_q_qd_u(g_ctx, q, qd, u, batch, grid::NUM_JOINTS, grid::NUM_VEL);",
        "    const size_t force_bytes = (size_t)batch * 6 * grid::NUM_BODIES * sizeof(T);",
        "    if (cudaMemcpy(g_data->d_q_qd_u, g_data->h_q_qd_u, (size_t)batch * 3 * grid::NUM_JOINTS * sizeof(T),",
        "                   cudaMemcpyHostToDevice) != cudaSuccess) return grid_rbd_fail(5);",
        "    T *d_xfrc = nullptr;",
        "    if (cudaMalloc(&d_xfrc, force_bytes) != cudaSuccess) return grid_rbd_fail(6);",
        "    // the force buffer is the per-stage link-frame scratch; leave it zero for later calls",
        "    GridForceOutput restore(g_data->d_f_ext, batch);",
        "    cudaError_t e = cudaMemcpy(d_xfrc, xfrc, force_bytes, cudaMemcpyHostToDevice);",
        "    if (e == cudaSuccess) {",
        "        cudaError_t attribute = cudaSuccess;",
        "        GRID_RBD_IT_DISPATCH(it, launch_integrator_world_wrench, (cudaStream_t)0, batch, d_xfrc, gravity, dt, &attribute);",
        "        e = attribute != cudaSuccess ? attribute : cudaGetLastError();",
        "    }",
        "    if (e == cudaSuccess) e = cudaDeviceSynchronize();",
        "    if (e == cudaSuccess) e = grid_rbd_take_error();",
        "    if (e == cudaSuccess) e = cudaMemcpy(x_kp1_out, g_data->d_x_kp1,",
        "                                         (size_t)batch * (grid::NUM_POS + grid::NUM_VEL) * sizeof(T), cudaMemcpyDeviceToHost);",
        "    cudaFree(d_xfrc);",
        "    return grid_rbd_rc(e);",
    ] + _ww_tail(spec)
    return "\n".join(L) + "\n"


_WW_THREADS = "grid_clamp_threads_for(kernel, grid_rbd_launch_threads_n<grid::GRID_ALGO_COUNT>(g_ctx, batch))"


def _gen_world_wrench_derivative_body(key: str, out_name: str, out_count: str) -> str:
    """The world-form kernels share one launch shape: the world rows (when the
    kernel reads them) ride the force buffer, the output is a device buffer of
    the call, and a per-sample point table (when the row takes one, null for
    the baked centres of mass) is a second device buffer of the call."""
    spec = ABI_SPECS[key]
    names = [n for n, _ in spec.inputs]
    rows, point = "xfrc" in names, "point" in names
    L = _ww_head(spec)
    if rows:
        L.append("    if (!xfrc) return 4;")
    L += [
        "    pack_q_qd_u(g_ctx, q, /*qd=*/q, /*u=*/nullptr, batch, grid::NUM_JOINTS, grid::NUM_VEL);",
        "    const int stride_q = 3 * grid::NUM_JOINTS;",
        f"    const size_t out_bytes = (size_t)batch * {out_count} * sizeof(T);",
        "    if (cudaMemcpy(g_data->d_q_qd_u, g_data->h_q_qd_u, (size_t)batch * stride_q * sizeof(T),",
        "                   cudaMemcpyHostToDevice) != cudaSuccess) return grid_rbd_fail(5);",
        f"    T *{out_name} = nullptr;",
        f"    if (cudaMalloc(&{out_name}, out_bytes) != cudaSuccess) return grid_rbd_fail(6);",
    ]
    free = f"cudaFree({out_name});"
    if point:
        L += [
            "    // a caller's application points, one table per sample; null keeps the baked ones",
            "    T *d_point = nullptr;",
            "    const size_t point_bytes = (size_t)batch * 3 * grid::NUM_BODIES * sizeof(T);",
            f"    if (point && cudaMalloc(&d_point, point_bytes) != cudaSuccess) {{ {free} return grid_rbd_fail(6); }}",
        ]
        free += " cudaFree(d_point);"
    if rows:
        L += ["    // the world rows ride the force buffer as a read-only input",
              f"    if (int rc = apply_f_ext(g_ctx, xfrc, batch)) {{ {free} return rc; }}"]
    L += [f"    auto kernel = {_ww_kernel(key)};",
          "    cudaError_t e = grid_rbd_allow_smem(kernel, smem);"]
    if point:
        L.append("    if (e == cudaSuccess && point) e = cudaMemcpy(d_point, point, point_bytes, cudaMemcpyHostToDevice);")
    args = [out_name, "g_data->d_q_qd_u", "stride_q"] + (["g_data->d_f_ext"] if rows else []) \
        + (["d_point"] if point else []) + ["g_robot", "batch"]
    L += ["    if (e == cudaSuccess) {",
          f"        kernel<<<grid_rbd_grid_for(g_ctx, batch), {_WW_THREADS}, smem>>>(",
          f"            {', '.join(args)});",
          "        e = cudaGetLastError();",
          "    }",
          "    if (e == cudaSuccess) e = cudaDeviceSynchronize();",
          "    if (e == cudaSuccess) e = grid_rbd_take_error();",
          f"    if (e == cudaSuccess) e = cudaMemcpy(out, {out_name}, out_bytes, cudaMemcpyDeviceToHost);"]
    if rows:
        L.append("    reset_f_ext(g_ctx, xfrc, batch, e);")
    L += [f"    {free}",
          "    return grid_rbd_rc(e);"] + _ww_tail(spec)
    return "\n".join(L) + "\n"


def gen_world_wrench_gradient_body() -> str:
    return _gen_world_wrench_derivative_body("world_wrench_gradient", "d_C", "grid::NUM_VEL * grid::NUM_VEL")


def gen_world_wrench_hessian_body() -> str:
    return _gen_world_wrench_derivative_body("world_wrench_hessian", "d_H",
                                             "grid::NUM_VEL * grid::NUM_VEL * grid::NUM_VEL")


_NV2 = "grid::NUM_VEL * grid::NUM_VEL"
_NV3 = "grid::NUM_VEL * grid::NUM_VEL * grid::NUM_VEL"
_NVF = "grid::NUM_VEL * 6 * grid::NUM_BODIES"

WW_BODIES = (("xfrc_to_link_wrench", gen_xfrc_to_link_wrench_body),
             ("world_wrench_gradient", gen_world_wrench_gradient_body),
             ("world_wrench_hessian", gen_world_wrench_hessian_body),
             ("integrator_world_wrench", gen_integrator_world_wrench_body),
             ("world_wrench_jacobian",
              lambda: _gen_world_wrench_derivative_body("world_wrench_jacobian", "d_G", _NVF)),
             ("world_wrench_gradient_point",
              lambda: _gen_world_wrench_derivative_body("world_wrench_gradient_point", "d_C", _NV2)),
             ("world_wrench_hessian_point",
              lambda: _gen_world_wrench_derivative_body("world_wrench_hessian_point", "d_H", _NV3)))


def gen_world_wrench_block() -> str:
    parts = [WW_BEGIN,
             "// Regenerate: .venv/bin/python -m grid_codegen.wrapper_body_gen",
             "// Tables: grid_codegen/abi_specs.py (ABI_SPECS) and grid_codegen/kernel_sigs.py",
             "// (WORLD_WRENCH_SIGNATURES).",
             ""]
    for key, gen in WW_BODIES:
        parts.append(_fenced(key, gen()))
    parts.append(WW_END)
    return "\n".join(parts) + "\n"


# ── world-wrench family on the JAX and torch surfaces ────────────────────────
# Device-resident: the kernels read the framework's own device buffers (q at its
# natural pitch, the world rows, an optional per-sample point table) and write
# the framework's result buffer, on the framework's stream. Five operators:
# the conversion, the integrator step with the load converted at every stage,
# and the three world-form maps G, C and H. The last three launch the
# point-capable kernels with a null table when the caller gives no point.
WW_JAX_BEGIN = ("// ── BEGIN GENERATED WORLD-WRENCH JAX HANDLERS "
                "(grid_codegen/wrapper_body_gen.py — do not hand-edit) ──")
WW_JAX_END = "// ── END GENERATED WORLD-WRENCH JAX HANDLERS ──"
WW_TORCH_BEGIN = ("// ── BEGIN GENERATED WORLD-WRENCH TORCH OPS "
                  "(grid_codegen/wrapper_body_gen.py — do not hand-edit) ──")
WW_TORCH_END = "// ── END GENERATED WORLD-WRENCH TORCH OPS ──"

# surface operator -> (kernel key, reads the world rows, output count, gate macro)
WW_SURFACE_MAPS = {
    "world_wrench_jacobian": ("world_wrench_jacobian", False, "nv * 6 * nb", "GRID_HAS_WORLD_WRENCH_JACOBIAN"),
    "world_wrench_gradient": ("world_wrench_gradient_point", True, "nv * nv", "GRID_HAS_WORLD_WRENCH_JACOBIAN"),
    "world_wrench_hessian": ("world_wrench_hessian_point", True, "nv * nv * nv", "GRID_HAS_WORLD_WRENCH_JACOBIAN"),
}
_WW_SWITCH = ("EULER", "SEMI_IMPLICIT_EULER", "MIDPOINT", "RK4", "TRAPEZOIDAL", "CONSTANT_ACCELERATION")
_BUF = "ffi::Buffer<GRID_FFI_T>"


# B2 stamps of the world-form operators a backward pass launches. The force
# ``tau_ext = G xfrc`` is an operator of its own: its forward is the Jacobian
# (``stamped``) and its backward the gradient (``checked``). The link-load
# cotangent of the dynamics launches the Jacobian and the conversion under the
# stamp of the dynamics forward (``checked``). The multistage step is a forward.
WW_STAMP_ROLES = {
    "xfrc_to_link_wrench": ("checked",),
    "world_wrench_jacobian": ("stamped", "checked"),
    "world_wrench_gradient": ("checked",),
    "integrator_world_wrench": ("stamped",),
}


def _ww_jax_head(name, buffers, out, attrs):
    sig = ["    cudaStream_t stream"] + [f"    {_BUF} {b}" for b in buffers] \
        + [f"    ffi::ResultBuffer<GRID_FFI_T> {out}"] + [f"    {t} {n}" for t, n in attrs] + ["    int64_t ctx_id"]
    if name in WW_STAMP_ROLES:
        # one body under the caller's admission, as for the generated role keys
        sig = ["    GridCtx *ctx, cudaStream_t stream"] + sig[1:-1]
        open_ = [f"static ffi::Error grid_rbd_jax_{name}_body(", ",\n".join(sig) + ")", "{",
                 "    GRID_RBD_CTX_LOCALS(ctx);"]
    else:
        open_ = [f"static ffi::Error grid_rbd_jax_{name}_impl(", ",\n".join(sig) + ")", "{",
                 "    GRID_RBD_CTX_OR_FFI(ctx_id);"]
    return open_ + [
            f'    GRID_RBD_FFI_VALIDATE_2D(q, "{name}: q", grid::NUM_JOINTS);',
            "    int batch = (int)q.dimensions()[0];",
            f'    if (batch < 1) return ffi::Error::InvalidArgument("{name}: batch must be >= 1");',
            f'    if (batch > kMaxBatch) return ffi::Error::InvalidArgument("{name}: batch > max_batch");']


def _ww_jax_bind(name, n_buffers, attrs, role=""):
    tail = "".join(f'.Attr<{t}>("{n}")' for t, n in attrs)
    suffix = "_" + role if role else ""
    return (f"XLA_FFI_DEFINE_HANDLER_SYMBOL(grid_rbd_jax_{name}{suffix}, GRID_RBD_FFI_HANDLER(grid_rbd_jax_{name}{suffix}_impl), ffi::Ffi::Bind()\n"
            "    GRID_RBD_JAX_CTX_ " + ("GRID_RBD_JAX_STAMP_ARG_ " if role == "checked" else "")
            + "GRID_RBD_JAX_ARG_ " * n_buffers + "GRID_RBD_JAX_RET_"
            + (" GRID_RBD_JAX_STAMP_RET_" if role == "stamped" else "") + "\n"
            f'    {tail}.Attr<int64_t>("ctx_id"));')


def _ww_jax_entries(name, buffers, out, attrs):
    """The plain entry of a stamped operator and its ``_stamped`` / ``_checked``
    twins, with their registrations: the stamp write or check sits in the same
    admission scope as the launch."""
    operands = [f"    {_BUF} {b}" for b in buffers]
    result = [f"    ffi::ResultBuffer<GRID_FFI_T> {out}"]
    tail = [f"    {t} {n}" for t, n in attrs] + ["    int64_t ctx_id"]
    call = f"grid_rbd_jax_{name}_body(g_ctx, stream, {', '.join([*buffers, out, *(n for _, n in attrs)])})"
    stamp_in, stamp_out = ["    ffi::Buffer<ffi::S32> stamp"], ["    ffi::ResultBuffer<ffi::S32> stamp"]
    L = []
    for role in ("", *WW_STAMP_ROLES[name]):
        sig = ["    cudaStream_t stream"] + (stamp_in if role == "checked" else []) + operands + result \
            + (stamp_out if role == "stamped" else []) + tail
        if role == "stamped":
            L.append("// B2 `_stamped` twin (a differentiable forward): value + int32 version stamp.")
        elif role == "checked":
            L.append("// B2 `_checked` twin (a backward): refuses a stale forward stamp.")
        L += [f"static ffi::Error grid_rbd_jax_{name}{'_' + role if role else ''}_impl(", ",\n".join(sig) + ")", "{",
              "    GRID_RBD_CTX_OR_FFI(ctx_id);"]
        if role == "checked":
            L.append("    GRID_RBD_FFI_STAMP_CHECK(stamp);")
        if role == "stamped":
            L += [f"    ffi::Error e = {call};",
                  "    if (e.failure()) return e;",
                  f'    if (grid_rbd_stamp_write(g_ctx, stream, stamp->typed_data()) != cudaSuccess) return ffi::Error::Internal("{name}: stamp launch failed");',
                  "    return ffi::Error::Success();"]
        else:
            L.append(f"    return {call};")
        L += ["}", _ww_jax_bind(name, len(buffers), attrs, role)]
    return L


def gen_ww_jax_conversion() -> str:
    name = "xfrc_to_link_wrench"
    L = ["#ifdef GRID_HAS_WORLD_WRENCH",
         "// xfrc_to_link_wrench(q, xfrc) -> link-frame wrenches (B, 6*NUM_BODIES): the rows are copied",
         "// into the result buffer and converted there, in place."]
    L += _ww_jax_head(name, ["q", "xfrc"], "out", [])
    L += [f'    GRID_RBD_FFI_VALIDATE_ROWS(xfrc, "{name}: xfrc", 6 * grid::NUM_BODIES, batch);',
          f"    auto kernel = {_ww_kernel(name)};",
          _ww_smem(name),
          f'    GRID_RBD_FFI_CHECK_SMEM("{name}", smem);',
          "    if (cudaError_t err = grid_rbd_allow_smem(kernel, smem); err != cudaSuccess)",
          f'        return ffi::Error::Internal(grid_rbd_launch_refusal("{name}", err, smem));',
          "    cudaMemcpyAsync(out->typed_data(), xfrc.typed_data(), (size_t)batch * 6 * grid::NUM_BODIES * sizeof(T),",
          "                    cudaMemcpyDeviceToDevice, stream);",
          f"    kernel<<<grid_rbd_grid_for(g_ctx, batch), {_WW_THREADS}, smem, stream>>>(",
          "        out->typed_data(), q.typed_data(), grid::NUM_JOINTS, g_robot, batch);",
          f'    GRID_RBD_FFI_CHECK_LAUNCH("{name}_kernel");',
          "    return ffi::Error::Success();", "}",
          *_ww_jax_entries(name, ["q", "xfrc"], "out", []),
          "#endif  // GRID_HAS_WORLD_WRENCH"]
    return "\n".join(L) + "\n"


def gen_ww_jax_map(name: str) -> str:
    kernel, rows, _count, gate = WW_SURFACE_MAPS[name]
    buffers = ["q"] + (["xfrc"] if rows else []) + ["point"]
    L = [f"#ifdef {gate}",
         f"// {name}({', '.join(buffers)}; use_point) -> (B, {_count}). use_point = 0 ignores the point",
         "// buffer and takes the baked centres of mass."]
    L += _ww_jax_head(name, buffers, "out", [("int64_t", "use_point")])
    if rows:
        L.append(f'    GRID_RBD_FFI_VALIDATE_ROWS(xfrc, "{name}: xfrc", 6 * grid::NUM_BODIES, batch);')
    args = ["out->typed_data()", "q.typed_data()", "grid::NUM_JOINTS"] + (["xfrc.typed_data()"] if rows else []) \
        + ["use_point ? point.typed_data() : nullptr", "g_robot", "batch"]
    L += [f'    GRID_RBD_FFI_VALIDATE_ROWS(point, "{name}: point", 3 * grid::NUM_BODIES, batch);',
          f"    auto kernel = {_ww_kernel(kernel)};",
          _ww_smem(kernel),
          f'    GRID_RBD_FFI_CHECK_SMEM("{name}", smem);',
          "    if (cudaError_t err = grid_rbd_allow_smem(kernel, smem); err != cudaSuccess)",
          f'        return ffi::Error::Internal(grid_rbd_launch_refusal("{name}", err, smem));',
          f"    kernel<<<grid_rbd_grid_for(g_ctx, batch), {_WW_THREADS}, smem, stream>>>(",
          f"        {', '.join(args)});",
          f'    GRID_RBD_FFI_CHECK_LAUNCH("{kernel}_kernel");',
          "    return ffi::Error::Success();", "}",
          *(_ww_jax_entries(name, buffers, "out", [("int64_t", "use_point")]) if name in WW_STAMP_ROLES
            else [_ww_jax_bind(name, len(buffers), [("int64_t", "use_point")])]),
          f"#endif  // {gate}"]
    return "\n".join(L) + "\n"


def _ww_step_switch(indent, bad):
    L = [f"{indent}switch ((int)it) {{"]
    for code, scheme in enumerate(_WW_SWITCH):
        L.append(f"{indent}    case {code}: launch_integrator_world_wrench<grid::IntegratorType::{scheme}>("
                 "g_ctx, stream, batch, d_xfrc, (T)gravity, (T)dt, &attribute); break;")
    L += [f"{indent}    default: {bad}", f"{indent}}}"]
    return L


def gen_ww_jax_step() -> str:
    name = "integrator_world_wrench"
    L = ["#ifdef GRID_HAS_INTEGRATOR_WORLD_WRENCH",
         "// integrator_world_wrench(q, qd, u, xfrc; dt, it, gravity) -> x_kp1 (B, NUM_POS + NUM_VEL), the world",
         "// rows converted at every stage. The context's force buffer is the per-stage link-frame scratch."]
    L += _ww_jax_head(name, ["q", "qd", "u", "xfrc"], "x_kp1_out", [("T", "dt"), ("int64_t", "it"), ("T", "gravity")])
    L += [f'    GRID_RBD_FFI_VALIDATE_ROWS(xfrc, "{name}: xfrc", 6 * grid::NUM_BODIES, batch);',
          _ww_smem(name),
          f'    GRID_RBD_FFI_CHECK_SMEM("{name}", smem);',
          "    { ffi::Error _pe = grid_rbd_jax_pack_qqdu(g_ctx, stream, batch, grid::NUM_JOINTS, q, qd, u); if (_pe.failure()) return _pe; }",
          "    const T *d_xfrc = xfrc.typed_data();",
          "    cudaError_t attribute = cudaSuccess;"]
    L += _ww_step_switch("    ", f'return ffi::Error::InvalidArgument("{name}: bad it code");')
    L += [f'    if (attribute != cudaSuccess) return ffi::Error::Internal(grid_rbd_launch_refusal("{name}", attribute, smem));',
          f'    GRID_RBD_FFI_CHECK_LAUNCH("{name}_kernel");',
          "    cudaMemcpyAsync(x_kp1_out->typed_data(), g_data->d_x_kp1,",
          "                    (size_t)batch * (grid::NUM_POS + grid::NUM_VEL) * sizeof(T), cudaMemcpyDeviceToDevice, stream);",
          "    // leave the force buffer zero for later calls",
          "    cudaMemsetAsync(g_data->d_f_ext, 0, (size_t)batch * 6 * grid::NUM_BODIES * sizeof(T), stream);",
          "    return ffi::Error::Success();", "}",
          *_ww_jax_entries(name, ["q", "qd", "u", "xfrc"], "x_kp1_out", [("T", "dt"), ("int64_t", "it"), ("T", "gravity")]),
          "#endif  // GRID_HAS_INTEGRATOR_WORLD_WRENCH"]
    return "\n".join(L) + "\n"


def gen_world_wrench_jax_block() -> str:
    parts = [WW_JAX_BEGIN,
             "// Regenerate: .venv/bin/python -m grid_codegen.wrapper_body_gen",
             ""]
    parts.append(_fenced("xfrc_to_link_wrench", gen_ww_jax_conversion(), "jax"))
    for name in WW_SURFACE_MAPS:
        parts.append(_fenced(name, gen_ww_jax_map(name), "jax"))
    parts.append(_fenced("integrator_world_wrench", gen_ww_jax_step(), "jax"))
    parts.append(WW_JAX_END)
    return "\n".join(parts) + "\n"


def _ww_torch_rows(name, tensor, width):
    return [f'    grid_torch_check({tensor}, "{name}: {tensor}", {width});',
            f'    grid_torch_check_rows({tensor}, batch, "{tensor}");']


def _ww_torch_attribute(name):
    return ["    cudaError_t attribute = grid_rbd_allow_smem(kernel, smem);",
            f'    TORCH_CHECK(attribute == cudaSuccess, grid_rbd_launch_refusal("{name}", attribute, smem));']


def _ww_torch_stamps(name, *, schema=False):
    """The optional stamp arguments of a world-form torch op, after ``ctx_id``."""
    names = {"stamped": "stamp_out", "checked": "stamp_expect"}
    return "".join(", " + _torch_parameter(names[role], schema=schema) for role in WW_STAMP_ROLES.get(name, ()))


def _ww_torch_stream(name):
    L = ["    cudaStream_t stream = at::cuda::getCurrentCUDAStream();"]
    if "checked" in WW_STAMP_ROLES.get(name, ()):
        L.append("    grid_torch_stamp_check(g_ctx, stream, stamp_expect);")
    return L


def _ww_torch_return(name):
    L = []
    if "stamped" in WW_STAMP_ROLES.get(name, ()):
        L.append("    grid_torch_stamp_write(g_ctx, stream, stamp_out);")
    return L + ["    return out;", "}"]


def gen_ww_torch_conversion() -> str:
    name = "xfrc_to_link_wrench"
    L = ["#ifdef GRID_HAS_WORLD_WRENCH",
         f"static torch::Tensor torch_{name}(torch::Tensor q, torch::Tensor xfrc, int64_t ctx_id{_ww_torch_stamps(name)}) {{",
         "    GRID_RBD_CTX_OR_THROW(ctx_id);",
         "    const int nj = grid::NUM_JOINTS, nb = grid::NUM_BODIES;",
         f'    grid_torch_check(q, "{name}: q", nj);',
         "    int batch = grid_torch_batch(q);"]
    L += _ww_torch_rows(name, "xfrc", "6 * nb")
    L += [*_ww_torch_stream(name),
          _ww_smem(name),
          f'    grid_torch_check_smem("{name}", smem);',
          "    auto out = grid_torch_empty(batch, 6 * nb, q);",
          f"    auto kernel = {_ww_kernel(name)};"]
    L += _ww_torch_attribute(name)
    L += ["    cudaMemcpyAsync(out.data_ptr<T>(), xfrc.data_ptr<T>(), (size_t)batch * 6 * nb * sizeof(T), cudaMemcpyDeviceToDevice, stream);",
          f"    kernel<<<grid_rbd_grid_for(g_ctx, batch), {_WW_THREADS}, smem, stream>>>(",
          "        out.data_ptr<T>(), q.data_ptr<T>(), nj, g_robot, batch);",
          f'    grid_torch_check_launch("{name}_kernel");',
          *_ww_torch_return(name),
          "#endif  // GRID_HAS_WORLD_WRENCH"]
    return "\n".join(L) + "\n"


def gen_ww_torch_map(name: str) -> str:
    kernel, rows, count, gate = WW_SURFACE_MAPS[name]
    args = "torch::Tensor q, " + ("torch::Tensor xfrc, " if rows else "") \
        + "c10::optional<torch::Tensor> point, int64_t ctx_id" + _ww_torch_stamps(name)
    L = [f"#ifdef {gate}",
         f"static torch::Tensor torch_{name}({args}) {{",
         "    GRID_RBD_CTX_OR_THROW(ctx_id);",
         "    const int nj = grid::NUM_JOINTS, nv = grid::NUM_VEL, nb = grid::NUM_BODIES;",
         f'    grid_torch_check(q, "{name}: q", nj);',
         "    int batch = grid_torch_batch(q);"]
    if rows:
        L += _ww_torch_rows(name, "xfrc", "6 * nb")
    L += ["    const T *d_point = nullptr;",
          "    if (point.has_value()) {",
          f'        grid_torch_check(*point, "{name}: point", 3 * nb);',
          '        grid_torch_check_rows(*point, batch, "point");',
          "        d_point = point->data_ptr<T>();",
          "    }",
          *_ww_torch_stream(name),
          _ww_smem(kernel),
          f'    grid_torch_check_smem("{name}", smem);',
          f"    auto out = grid_torch_empty(batch, {count}, q);",
          f"    auto kernel = {_ww_kernel(kernel)};"]
    L += _ww_torch_attribute(name)
    launch = ["out.data_ptr<T>()", "q.data_ptr<T>()", "nj"] + (["xfrc.data_ptr<T>()"] if rows else []) \
        + ["d_point", "g_robot", "batch"]
    L += [f"    kernel<<<grid_rbd_grid_for(g_ctx, batch), {_WW_THREADS}, smem, stream>>>(",
          f"        {', '.join(launch)});",
          f'    grid_torch_check_launch("{kernel}_kernel");',
          *_ww_torch_return(name),
          f"#endif  // {gate}"]
    return "\n".join(L) + "\n"


def gen_ww_torch_step() -> str:
    name = "integrator_world_wrench"
    L = ["#ifdef GRID_HAS_INTEGRATOR_WORLD_WRENCH",
         f"static torch::Tensor torch_{name}(torch::Tensor q, torch::Tensor qd, torch::Tensor u, torch::Tensor xfrc,",
         "                                             double dt, int64_t it, double gravity, int64_t ctx_id) {",
         "    GRID_RBD_CTX_OR_THROW(ctx_id);",
         "    const int nj = grid::NUM_JOINTS, nv = grid::NUM_VEL, nb = grid::NUM_BODIES;",
         f'    grid_torch_check(q, "{name}: q", nj); grid_torch_check(qd, "{name}: qd", nv); grid_torch_check(u, "{name}: u", nv);',
         "    int batch = grid_torch_batch(q);"]
    L += _ww_torch_rows(name, "xfrc", "6 * nb")
    L += ["    cudaStream_t stream = at::cuda::getCurrentCUDAStream();",
          _ww_smem(name),
          f'    grid_torch_check_smem("{name}", smem);',
          "    grid_torch_pack(g_ctx, stream, batch, nj, nv, &q, &qd, &u);",
          "    auto out = grid_torch_empty(batch, grid::NUM_POS + grid::NUM_VEL, q);",
          "    const T *d_xfrc = xfrc.data_ptr<T>();",
          "    cudaError_t attribute = cudaSuccess;"]
    L += _ww_step_switch("    ", f'TORCH_CHECK(false, "{name}: bad integrator-type code");')
    L += [f'    TORCH_CHECK(attribute == cudaSuccess, grid_rbd_launch_refusal("{name}", attribute, smem));',
          f'    grid_torch_check_launch("{name}_kernel");',
          "    cudaMemcpyAsync(out.data_ptr<T>(), g_data->d_x_kp1, (size_t)batch * (grid::NUM_POS + grid::NUM_VEL) * sizeof(T), cudaMemcpyDeviceToDevice, stream);",
          "    // leave the force buffer zero for later calls",
          "    cudaMemsetAsync(g_data->d_f_ext, 0, (size_t)batch * 6 * nb * sizeof(T), stream);",
          "    return out;", "}",
          "#endif  // GRID_HAS_INTEGRATOR_WORLD_WRENCH"]
    return "\n".join(L) + "\n"


def gen_world_wrench_torch_block() -> str:
    parts = [WW_TORCH_BEGIN,
             "// Regenerate: .venv/bin/python -m grid_codegen.wrapper_body_gen",
             ""]
    parts.append(_fenced("xfrc_to_link_wrench", gen_ww_torch_conversion(), "torch"))
    for name in WW_SURFACE_MAPS:
        parts.append(_fenced(name, gen_ww_torch_map(name), "torch"))
    parts.append(_fenced("integrator_world_wrench", gen_ww_torch_step(), "torch"))
    parts.append(WW_TORCH_END)
    return "\n".join(parts) + "\n"


# ── mjx twin bodies (P1 incr-4b) ─────────────────────────────────────────────
# The grid_rbd_<stem>_mujoco C-ABI twins, generated from the SAME spec rows as
# their pin siblings plus the mjx_* fields. Twin-vs-pin deltas the emitter
# models: the GRID_RBD_WITH_MUJOCO gate is OUTSIDE the function (symbol absent
# on a non-mjx build — the python surface probes by symbol presence), the host
# template always carries /*MUJOCO_OUTPUT=*/true (no SIG_MJX fork — the twin
# only compiles where the mjx signature exists), qdd-required rows replace the
# pin flag-fork with an rc=4 prologue + unconditional qdd path, mjx_omits_tier
# rows launch the DEFAULT-tier instantiation (ported hand behavior — such
# twins never pass launch_cfg tier), and the runtime-EE pair keeps its inner
# HAS-gate + rc=3 stub so the symbol exists on every mjx build.
MJX_BEGIN = ("// ── BEGIN GENERATED MJX TWIN BODIES "
             "(grid_codegen/wrapper_body_gen.py — do not hand-edit) ──")
MJX_END = "// ── END GENERATED MJX TWIN BODIES ──"

MJX_KEYS: tuple[str, ...] = tuple(
    k for k in GENERATED_KEYS if ABI_SPECS[k].has_mjx_twin)

# Twins whose function keeps an INNER gate + rc=3 stub (symbol present on any
# mjx build). Everyone else gates the whole function away.
MJX_INNER_GATE: frozenset[str] = XTOOL_STAGING

_MJX_QDD_REQ = "    if (!qdd_opt) return 4;  // mjx requires an explicit qdd"
_MJX_QDD_COPY = (
    "    // NUM_VEL-wide rows into the NUM_JOINTS-pitched h_qdd (host wrapper copies h_qdd->d_qdd).\n"
    "    pack_qdd(g_ctx, qdd_opt, batch);")
_POST_LAUNCH = "    { cudaError_t _le = cudaGetLastError(); if (_le != cudaSuccess) return grid_rbd_fail(200 + (int)_le); }"


def _mjx_mid(spec: AbiSpec) -> str:
    if spec.template_shape == "qdd6":
        return "/*USE_QDD_FLAG=*/true, /*USE_COMPRESSED_MEM=*/false, /*KIND=*/grid::GRID_DATA_ALL"
    if spec.template_shape == "fdgrad5":
        return "/*USE_QDD_MINV_FLAG=*/false, /*KIND=*/grid::GRID_DATA_ALL"
    if spec.template_shape == "so4":
        return "/*KIND=*/grid::GRID_DATA_ALL"
    # std5 — and every "plain" pin row's twin, which calls the expanded
    # template form (the tight <T> spelling has no MUJOCO_OUTPUT slot).
    return "/*USE_COMPRESSED_MEM=*/false, /*KIND=*/grid::GRID_DATA_ALL"


def gen_mjx_body(spec: AbiSpec) -> str:
    from .wrapper_mjx_docs import MJX_DOC
    stem = spec.abi_stem or spec.key
    gate = spec.gate_macro or ("GRID_HAS_" + spec.key.upper())
    launch = spec.launch_algo or ("GRID_ALGO_" + spec.key.upper())
    sym = spec.grid_symbol or ("grid::" + spec.key)
    pnames = surface_signature(spec, "cabi")
    out_name = next(n for n in pnames if n.endswith("out") or n == "out")
    sig = ", ".join(f"{t} {n}" for (n, t) in spec.inputs)
    inner = spec.key in MJX_INNER_GATE

    L = []
    if inner:
        L.append("#ifdef GRID_RBD_WITH_MUJOCO")
    else:
        L.append(f"#if defined(GRID_RBD_WITH_MUJOCO) && {gate}")
    if stem in MJX_DOC:
        L.append(MJX_DOC[stem])
    # codex R1 (2026-09-24): the twin takes the SAME leading context id as its
    # primary (the guard below names ctx_id; 30 twins failed to compile without it —
    # invisible to fixed-base smokes, where the twins are #ifdef'd out).
    L.append(f'extern "C" int grid_rbd_{stem}_mujoco(long long ctx_id, {sig}) {{')
    if inner:
        L.append(f"#{spec.gate_form} {gate}")
    if spec.mjx_requires_qdd:
        L.append(_MJX_QDD_REQ)
    L.append("    GRID_RBD_CTX_OR_RETURN(ctx_id);")
    L.append("    if (batch < 1) return 1;")
    L.append("    if (batch > kMaxBatch) return 2;")
    if "target_jid" in spec.trailing_runtime_args:
        L.append(_target_jid_check(spec))
    L.append(_PACK[spec.pack_mode])
    if spec.key in XTOOL_STAGING:
        L.append(XTOOL_BLOCK)
    L.extend(_stage_force(spec, "cabi"))
    if spec.mjx_requires_qdd:
        L.append(_MJX_QDD_COPY)
    if _mirror_swap(spec):
        # the twin launches the SAME host wrapper (MUJOCO_OUTPUT=true), so its D2H is
        # retargeted exactly like the primary's; _out_copy_lines emits no copy for it.
        L.extend(_mirror_swap_pre(spec, out_name))

    if spec.it_dispatch or spec.mjx_it_dispatch:
        # Every MuJoCo-convention integration path (values and gradients) is
        # single-stage: Euler / semi-implicit Euler only (2026-09-26 contract; the
        # generated mjx kernels static_assert the multi-stage schemes out).
        L.append("    T *force = f_ext ? g_data->d_f_ext : nullptr;")
        L.append("    GridForceOutput restore(force, batch);")
        L.append(f"    GRID_RBD_IT_DISPATCH_SS(it, {IT_LAUNCHER[spec.key]}_mujoco, batch, force, gravity, dt);   // MuJoCo: Euler / SI only")
    else:
        grav = "gravity, " if spec.takes_gravity else ""
        trail = "".join(", " + a for a in spec.trailing_runtime_args)
        tier = ("" if spec.mjx_omits_tier
                else f", /*RESOURCE_TIER=*/grid::launch_cfg<grid::{launch}>::TIER")
        load = "f_ext ? g_data->d_f_ext : nullptr, " if spec.f_ext_mode == "optional" else ""
        L.append(f"    {sym}<T, {_mjx_mid(spec)}, /*MUJOCO_OUTPUT=*/true{tier}>(")
        L.append(f"        g_data, g_robot, {load}{grav}batch, dim3((unsigned)batch, 1, 1), "
                 f"grid_rbd_launch_threads_n<grid::{launch}>(g_ctx, batch), g_streams{trail});")
    if spec.pre_launch_check or spec.mjx_post_launch_check:
        L.append(_POST_LAUNCH)

    if spec.f_ext_mode == "optional" and not spec.it_dispatch:
        L.append("    cudaError_t e = cudaDeviceSynchronize();")
        L.append(NO_EXIT_COMMENT)
        L.append("    if (e == cudaSuccess) e = grid_rbd_take_error();")
        L.extend(_reset_force(spec, "cabi"))
        L.append("    if (e != cudaSuccess) return grid_rbd_rc(e);")
    else:
        L.append("    if (int rc = grid_rbd_sync_consume()) return rc;")

    L.extend(_out_copy_lines(spec, out_name, _size_c(spec.out_size_expr), gpuerr=False))
    L.append(_final_return(spec))
    if inner:
        L += ["#else",
              "    " + " ".join(f"(void){n};" for n in pnames),
              "    return 3;",
              "#endif"]
    L.append("}")
    if inner:
        L.append("#endif  // GRID_RBD_WITH_MUJOCO")
    else:
        L.append(f"#endif  // GRID_RBD_WITH_MUJOCO && {gate}")
    return "\n".join(L) + "\n"


def gen_mjx_block() -> str:
    parts = [MJX_BEGIN,
             "// Regenerate: .venv/bin/python -m grid_codegen.wrapper_body_gen",
             "// Table: grid_codegen/abi_specs.py (mjx_* fields); docs verbatim from",
             "// grid_codegen/wrapper_mjx_docs.py. The 4 plant cost twins stay hand-written.",
             ""]
    for key in MJX_KEYS:
        parts.append(_fenced(key, gen_mjx_body(ABI_SPECS[key])))
    parts.append(MJX_END)
    return "\n".join(parts) + "\n"


# ── torch/jax surface regions (#4-6, A2 2026-09-11) ─────────────────────────
# The torch op bodies, the jax FFI handlers (+ their BIND registrations), and
# the torch X-macro op table, generated from the same ABI_SPECS rows (A1's
# kernel_args / kernel_symbol / jax_buffer_inputs / hoist_out_size fields plus
# the registry's tier_blind_bytes for the smem-call tier spelling, A3).
# Emitters were proven offline 2026-09-10 against the hand-written units
# (torch 24/24 byte-identical, jax 26/26 semantically equal under the
# documented canonicalization); the region landing normalizes the enumerated
# hand quirks (per-op local-decl layout, one misaligned wrap column, jax
# per-op formatting/local-naming variance, the id handler's tautological
# last-dim check) — every delta reviewed at the swap, receipts re-proven by
# the wrapper-domain refresh. Bespoke surface bodies (torch id/id_grad qdd
# forks, both integrators, idsva_so, runtime-EE pair; jax idsva_so, both
# integrators, runtime-EE pair; all plant ops) stay hand-written OUTSIDE the
# regions.
from .abi_specs import (
    jax_buffer_inputs_for, jax_substitution_keys,
    kernel_launch_args, kernel_symbol_for, smem_bytes_call,
    torch_substitution_keys, torch_tensor_args)
from .wrapper_surface_docs import (
    JAX_OP_DOCS, JAX_TWIN_BIND_DOC_OPS, SECTION_BANNERS, TORCH_OP_DOCS)

TORCH_BODIES_BEGIN = ("// ── BEGIN GENERATED TORCH OP BODIES "
                      "(grid_codegen/wrapper_body_gen.py — do not hand-edit) ──")
TORCH_BODIES_END = "// ── END GENERATED TORCH OP BODIES ──"
JAX_HANDLERS_BEGIN = ("// ── BEGIN GENERATED JAX FFI HANDLERS "
                      "(grid_codegen/wrapper_body_gen.py — do not hand-edit) ──")
JAX_HANDLERS_END = "// ── END GENERATED JAX FFI HANDLERS ──"
TORCH_OPS_BEGIN = ("// ── BEGIN GENERATED TORCH OP TABLE "
                   "(grid_codegen/wrapper_body_gen.py — do not hand-edit) ──")
TORCH_OPS_END = "// ── END GENERATED TORCH OP TABLE ──"

# Region order = the hand-written file order at the swap (banners keyed to the
# op they preceded). jax additionally emits id/id_grad (substitution there,
# bespoke qdd-fork bodies on torch).
TORCH_SURFACE_KEYS: tuple[str, ...] = (
    "forward_dynamics_armature_gradient",
    "minv", "forward_dynamics", "aba", "crba", "end_effector_pose",
    "end_effector_pose_gradient", "end_effector_pose_hessian",
    "forward_dynamics_gradient", "fdsva_so", "inverse_dynamics_regressor",
    "forward_dynamics_parameter_gradient", "generalized_gravity",
    "nonlinear_effects", "coriolis_matrix", "kinetic_energy_regressor",
    "potential_energy_regressor", "energy", "com", "ccrba",
    "cmm_time_variation", "dccrba", "frame_jacobian", "frame_jacobian_dot",
    "osc_inertia", "frame_velocity", "frame_acceleration",
    "frame_velocity_gradient", "frame_acceleration_gradient")
JAX_SURFACE_KEYS: tuple[str, ...] = (
    "forward_dynamics_armature_gradient",
    "inverse_dynamics", "minv", "forward_dynamics", "aba", "crba",
    "end_effector_pose", "end_effector_pose_gradient",
    "end_effector_pose_hessian", "inverse_dynamics_gradient",
    "forward_dynamics_gradient", "fdsva_so", "inverse_dynamics_regressor",
    "forward_dynamics_parameter_gradient", "generalized_gravity",
    "nonlinear_effects", "coriolis_matrix", "kinetic_energy_regressor",
    "potential_energy_regressor", "energy", "com", "ccrba",
    "cmm_time_variation", "dccrba", "frame_jacobian", "frame_jacobian_dot",
    "osc_inertia", "frame_velocity", "frame_acceleration",
    "frame_velocity_gradient", "frame_acceleration_gradient")
_TORCH_REGION_BANNERS = {"inverse_dynamics_regressor": "torch_sysid",
                         "generalized_gravity": "torch_ptier1"}
_JAX_REGION_BANNERS = {"inverse_dynamics_regressor": "jax_regressor",
                       "generalized_gravity": "jax_ptier1",
                       "energy": "jax_wave2",
                       "frame_jacobian": "jax_wave3"}

# Load-bearing per-op comments inside the torch bodies (verbatim from the hand
# originals; same preserved-comment pattern as the C-ABI emitters above).
TORCH_PRE_PACK_COMMENTS: dict[str, str] = {
    "inverse_dynamics_regressor":
        "// qdd occupies the u-slot (read as the acceleration; mirrors the JAX handler).",
}
TORCH_PRE_ALLOC_COMMENTS: dict[str, str] = {
    "minv": (
        "// Minv is nv x nv (tangent-space); the kernel writes d_Minv nv*nv-strided.\n"
        "    // Size the output + copy at nv*nv (unified with numpy/JAX). FIXED base: nv == nj."),
    "crba": (
        "// M is nv x nv (tangent-space); the kernel writes d_M nv*nv-strided. Size the\n"
        "    // output + copy at nv*nv (unified with numpy/JAX). FIXED base: nv == nj."),
    "forward_dynamics_gradient": (
        "// df_du is nv x 2nv (tangent-space); the kernel writes d_df_du 2*nv*nv-strided.\n"
        "    // Size + copy at 2*nv*nv (unified with numpy/JAX). FIXED base: nv == nj."),
}

_SURF_DIM_ORDER = (("grid::NUM_JOINTS", "nj"), ("grid::NUM_VEL", "nv"),
                   ("grid::NUM_BODIES", "nb"), ("GRID_RBD_NUM_EES", "nee"))


def _surface_gate(spec: AbiSpec) -> tuple[str, str]:
    """(opener, closer) preprocessor lines of one surface unit. gate_requires
    flattens the old nested frame-family blocks into composite gates."""
    gate = spec.gate_macro or ("GRID_HAS_" + spec.key.upper())
    if spec.gate_requires:
        macros = (*spec.gate_requires, gate)
        cond = " && ".join(f"defined({m})" for m in macros)
        return f"#if {cond}", f"#endif  // {' && '.join(macros)}"
    if spec.gate_form == "ifdef":
        return f"#ifdef {gate}", f"#endif  // {gate}"
    return f"#if {gate}", f"#endif  // {gate}"


def _surface_size(spec: AbiSpec) -> tuple[str, str, list[str]]:
    """(alloc_size, copy_size, local dims used): out_size_expr with dims as
    locals — memcpy keeps the original parenthesization, alloc strips an outer
    paren pair. SECOND_ORDER-sized ops keep the constant inline; hoisted ops
    route through `out_size` (handled by the callers)."""
    e = spec.out_size_expr
    if "SECOND_ORDER" in e:
        return e, e, []
    dims = []
    for full, loc in _SURF_DIM_ORDER:
        if full in e:
            e = e.replace(full, loc)
            dims.append(loc)
    e = " ".join(e.replace("*", " * ").split())
    alloc = e[1:-1].strip() if e.startswith("(") and e.endswith(")") else e
    return alloc, e, dims


def emit_torch_body(key: str) -> str:
    spec = ABI_SPECS[key]
    tensors = list(torch_tensor_args(spec))
    templated = spec.has_mjx_twin
    args = [_torch_parameter(name, schema=False) for name in surface_signature(spec, "torch")]
    role = ("fwd" if key in VJP_FORWARD_KEYS else "grad" if key in VJP_GRAD_KEYS else None)
    prefix = ("template <bool MUJOCO>\n" if templated else "") + \
        f"static torch::Tensor torch_{key}("
    if any(a.startswith("c10::optional") for a in args):
        # the optional f_ext alone wraps, aligned to the open paren
        col = len(prefix.rsplit("\n", 1)[-1])
        sig = prefix + ", ".join(args[:-1]) + ",\n" + " " * col + args[-1] + ") {"
    else:
        sig = prefix + ", ".join(args) + ") {"
    alloc_size, copy_size, size_dims = _surface_size(spec)
    if spec.hoist_out_size:
        alloc_size = copy_size = "out_size"
        size_dims = []
    # nj and nv are always declared: q is checked at nj, every velocity-like
    # operand at nv, and the pack helper takes both widths.
    dims = [("grid::NUM_JOINTS", "nj"), ("grid::NUM_VEL", "nv")] + [
        (f, l) for f, l in _SURF_DIM_ORDER if l in size_dims and l not in ("nj", "nv")]
    decls = "    const int " + ", ".join(f"{l} = {f}" for f, l in dims) + ";"
    checks = [f'grid_torch_check({n}, "{key}: {n}", {"nj" if i == 0 else "nv"});'
              for i, n in enumerate(tensors)]
    joined = "    " + " ".join(checks)
    check_lines = [joined] if len(joined) <= 140 else ["    " + c for c in checks]
    pack = ["&" + n for n in tensors[:3]] + ["nullptr"] * (3 - len(tensors))
    algo = spec.launch_algo or ("GRID_ALGO_" + key.upper())
    ksym = kernel_symbol_for(spec)
    targs = (f"T, grid::launch_cfg<grid::{algo}>::TIER, /*MUJOCO_OUTPUT=*/MUJOCO"
             if templated else "T")
    L = [sig, "    GRID_RBD_CTX_OR_THROW(ctx_id);", decls, *check_lines,
         "    int batch = grid_torch_batch(q);",
         f'    grid_torch_check_smem("{key}", {smem_bytes_call(spec)});',
         "    cudaStream_t stream = at::cuda::getCurrentCUDAStream();"]
    if role == "grad":
        L.append("    grid_torch_stamp_check(g_ctx, stream, stamp_expect);")
    if key in TORCH_PRE_PACK_COMMENTS:
        L.append("    " + TORCH_PRE_PACK_COMMENTS[key])
    L.append(f"    grid_torch_pack(g_ctx, stream, batch, nj, nv, {', '.join(pack)});")
    L.extend(_stage_force(spec, "torch"))
    if key in TORCH_PRE_ALLOC_COMMENTS:
        L.append("    " + TORCH_PRE_ALLOC_COMMENTS[key])
    if spec.hoist_out_size:
        L.append(f"    const int out_size = {spec.out_size_expr};")
    kargs = ", ".join(kernel_launch_args(spec, "torch"))
    L += [f"    auto out = grid_torch_empty(batch, {alloc_size}, q);",
          "    constexpr int stride = 3 * grid::NUM_JOINTS;",
          f"    grid::{ksym}<{targs}><<<grid_rbd_grid_for(g_ctx, batch), "
          f"grid_clamp_threads_for({_clamp_target(key, ksym, targs)}, grid_rbd_launch_threads_n<grid::{algo}>(g_ctx, batch)), {smem_bytes_call(spec)}, stream>>>(",
          f"        {kargs});",
          f'    grid_torch_check_launch("{ksym}", {smem_bytes_call(spec)});']
    out_arg = kernel_launch_args(spec, "torch")[0]
    if spec.out_pitch_expr:
        pitch = _surface_size(spec.__class__(**{**spec.__dict__, "out_size_expr": spec.out_pitch_expr}))[1]
        L.append(f"    cudaMemcpy2DAsync(out.data_ptr<T>(), {copy_size} * sizeof(T), {out_arg}, "
                 f"{pitch} * sizeof(T), {copy_size} * sizeof(T), batch, cudaMemcpyDeviceToDevice, stream);")
    else:
        L.append(f"    cudaMemcpyAsync(out.data_ptr<T>(), {out_arg}, "
                 f"(size_t)batch * {copy_size} * sizeof(T), cudaMemcpyDeviceToDevice, stream);")
    L.extend(_reset_force(spec, "torch"))
    if role == "fwd":
        L.append("    grid_torch_stamp_write(g_ctx, stream, stamp_out);")
    L += ["    return out;", "}"]
    return "\n".join(L) + "\n"


def gen_torch_bodies_block() -> str:
    parts = [TORCH_BODIES_BEGIN,
             "// Regenerate: .venv/bin/python -m grid_codegen.wrapper_body_gen",
             "// Table: grid_codegen/abi_specs.py (kernel_args et al.); docs verbatim",
             "// from grid_codegen/wrapper_surface_docs.py.",
             ""]
    assert set(TORCH_SURFACE_KEYS) == set(torch_substitution_keys())
    for key in TORCH_SURFACE_KEYS:
        if key in _TORCH_REGION_BANNERS:
            parts.append(SECTION_BANNERS[_TORCH_REGION_BANNERS[key]])
        opener, closer = _surface_gate(ABI_SPECS[key])
        doc = TORCH_OP_DOCS.get(key)
        parts.append(_fenced(key, opener + "\n" + (doc if doc else "")
                             + emit_torch_body(key) + closer + "\n", "torch"))
    parts.append(TORCH_BODIES_END)
    return "\n".join(parts) + "\n"


def _stage_force(spec, surface):
    """Use each ABI's existing transfer semantics: host copy, optional tensor, or FFI buffer."""
    if surface == "jax":
        if "f_ext" not in jax_buffer_inputs_for(spec):
            return []
        # The state batch sizes the copy. A broadcast must already have been materialized.
        return [
            f'    GRID_RBD_FFI_VALIDATE_2D(f_ext, "{spec.key}: f_ext", 6 * grid::NUM_BODIES);',
            f'    if ((int)f_ext.dimensions()[0] != batch) return ffi::Error::InvalidArgument("{spec.key}: f_ext batch must equal the q batch");',
            "    cudaMemcpyAsync(g_data->d_f_ext, f_ext.typed_data(), "
            "(size_t)batch * 6 * grid::NUM_BODIES * sizeof(T), cudaMemcpyDeviceToDevice, stream);",
        ]
    if spec.f_ext_mode != "optional":
        return []
    line = {"cabi": "if (int rc = apply_f_ext(g_ctx, f_ext, batch)) return rc;",
            "torch": "T *force_ptr = grid_torch_force_ptr(batch, f_ext);"}[surface]
    return ["    " + line]


def _reset_force(spec, surface):
    if surface == "jax":
        if "f_ext" not in jax_buffer_inputs_for(spec):
            return []
        return ["    cudaMemsetAsync(g_data->d_f_ext, 0, "
                "(size_t)batch * 6 * grid::NUM_BODIES * sizeof(T), stream);"]
    if spec.f_ext_mode == "optional" and surface == "cabi":
        return ["    reset_f_ext(g_ctx, f_ext, batch, e);"]
    return []


def emit_jax_handler(key: str) -> str:
    spec = ABI_SPECS[key]
    bufs = list(jax_buffer_inputs_for(spec))
    kargs_tokens = spec.jax_kernel_args or spec.kernel_args
    staged_qdd = "QDD" in kargs_tokens
    packed = [b for b in bufs if b != "f_ext" and not (b == "qdd" and staged_qdd)]
    templated = spec.has_mjx_twin
    signature = surface_signature(spec, "jax")
    types = {"stream": "cudaStream_t", "out": "ffi::ResultBuffer<GRID_FFI_T>", "gravity": "T"}
    types.update((b, "ffi::Buffer<GRID_FFI_T>") for b in bufs)
    sig = [f"    {types.get(name, 'int64_t')} {name}" for name in signature[:-1]]
    role = ("fwd" if key in VJP_FORWARD_KEYS else "grad" if key in VJP_GRAD_KEYS else None)
    _alloc, copy_size, size_dims = _surface_size(spec)
    dims = [("grid::NUM_JOINTS", "nj")] + [
        (f, l) for f, l in _SURF_DIM_ORDER if l in size_dims and l != "nj"]
    L = []
    if role is None:
        sig.append("    int64_t ctx_id")  # W04-B B1: the Bind chain's LAST attr
        if templated:
            L.append("template <bool MUJOCO>")
        L.append(f"static ffi::Error grid_rbd_jax_{key}_impl(")
        L.append(",\n".join(sig) + ")")
        L.append("{")
        L.append("    GRID_RBD_CTX_OR_FFI(ctx_id);")
    else:
        # B2 (K4): the role keys split into ONE body (context passed in) and the
        # plain / `_stamped` (forward) or `_checked` (gradient) entry shims, so the
        # stamp write / check sits inside the SAME admission scope as the launch.
        body_sig = ["    GridCtx *ctx, cudaStream_t stream"] + sig[1:]
        if templated:
            L.append("template <bool MUJOCO>")
        L.append(f"static ffi::Error grid_rbd_jax_{key}_body(")
        L.append(",\n".join(body_sig) + ")")
        L.append("{")
        L.append("    GRID_RBD_CTX_LOCALS(ctx);")
    L.append(f'    GRID_RBD_FFI_VALIDATE_2D(q, "{key}: q", grid::NUM_JOINTS);')
    L.append("    int batch = (int)q.dimensions()[0];")
    L.append("    int " + ", ".join(f"{l} = {f}" for f, l in dims) + ";")
    L.append(f'    if (batch < 1) return ffi::Error::InvalidArgument("{key}: batch must be >= 1");')
    L.append(f'    if (batch > kMaxBatch) return ffi::Error::InvalidArgument("{key}: batch > max_batch");')
    # W03: every operand after the leading one must carry q's batch (the copies
    # below are sized by it).
    # Width contract: q is NUM_JOINTS wide, every velocity-like operand NUM_VEL wide;
    # the padded NUM_JOINTS-pitched staging rows receive NUM_VEL entries (leading slots).
    for b in packed[1:] + (["qdd"] if staged_qdd else []):
        L.append(f'    GRID_RBD_FFI_VALIDATE_ROWS({b}, "{key}: {b}", grid::NUM_VEL, batch);')
    L.append(f'    GRID_RBD_FFI_CHECK_SMEM("{key}", {smem_bytes_call(spec)});')
    L.append("    const size_t q_bytes = nj * sizeof(T), v_bytes = grid::NUM_VEL * sizeof(T);")
    L.append("    const size_t dst_pitch = 3 * nj * sizeof(T);")
    slots = ["0", "nj", "2*nj"]
    for i, b in enumerate(packed):
        w = "q_bytes" if i == 0 else "v_bytes"
        L.append(f"    cudaMemcpy2DAsync(&g_data->d_q_qd_u[{slots[i]}], dst_pitch, "
                 f"{b}.typed_data(), {w}, {w}, batch, cudaMemcpyDeviceToDevice, stream);")
    if staged_qdd:
        L.append("    cudaMemcpy2DAsync(g_data->d_qdd, q_bytes, qdd.typed_data(), "
                 "v_bytes, v_bytes, batch, cudaMemcpyDeviceToDevice, stream);")
    L.extend(_stage_force(spec, "jax"))
    L.append("    constexpr int stride = 3 * grid::NUM_JOINTS;")
    algo = spec.launch_algo or ("GRID_ALGO_" + key.upper())
    ksym = kernel_symbol_for(spec)
    targs = (f"T, grid::launch_cfg<grid::{algo}>::TIER, /*MUJOCO_OUTPUT=*/MUJOCO"
             if templated else "T")
    kargs = ", ".join(kernel_launch_args(spec, "jax"))
    clamp_target = _clamp_target(key, ksym, targs)
    L.append(f"    grid::{ksym}<{targs}><<<")
    L.append(f"        grid_rbd_grid_for(g_ctx, batch), grid_clamp_threads_for({clamp_target}, grid_rbd_launch_threads_n<grid::{algo}>(g_ctx, batch)), {smem_bytes_call(spec)}, stream>>>(")
    L.append(f"            {kargs});")
    L.append(f'    GRID_RBD_FFI_CHECK_LAUNCH("{ksym}", {smem_bytes_call(spec)});')
    out_arg = kernel_launch_args(spec, "jax")[0]
    if spec.hoist_out_size:
        L.append(f"    const int out_size = {spec.out_size_expr};")
        L.append(f"    cudaMemcpyAsync(out->typed_data(), {out_arg}, "
                 f"(size_t)batch * out_size * sizeof(T), cudaMemcpyDeviceToDevice, stream);")
    elif spec.out_pitch_expr:
        pitch = _surface_size(spec.__class__(**{**spec.__dict__, "out_size_expr": spec.out_pitch_expr}))[1]
        L.append(f"    cudaMemcpy2DAsync(out->typed_data(), {copy_size} * sizeof(T), {out_arg}, "
                 f"{pitch} * sizeof(T), {copy_size} * sizeof(T), batch, cudaMemcpyDeviceToDevice, stream);")
    else:
        L.append(f"    cudaMemcpyAsync(out->typed_data(), {out_arg}, "
                 f"(size_t)batch * {copy_size} * sizeof(T), cudaMemcpyDeviceToDevice, stream);")
    L.extend(_reset_force(spec, "jax"))
    L.append("    return ffi::Error::Success();")
    L.append("}")
    if role is not None:
        names = signature[1:-1]
        tmpl = "template <bool MUJOCO>\n" if templated else ""
        call = f"grid_rbd_jax_{key}_body{'<MUJOCO>' if templated else ''}(g_ctx, stream, {', '.join(names)})"
        plain = sig + ["    int64_t ctx_id"]
        L.append(f"{tmpl}static ffi::Error grid_rbd_jax_{key}_impl(")
        L.append(",\n".join(plain) + ")")
        L.append("{")
        L.append("    GRID_RBD_CTX_OR_FFI(ctx_id);")
        L.append(f"    return {call};")
        L.append("}")
        if role == "fwd":
            out_i = sig.index("    ffi::ResultBuffer<GRID_FFI_T> out")
            stamped = sig[:out_i + 1] + ["    ffi::ResultBuffer<ffi::S32> stamp"] + sig[out_i + 1:] + ["    int64_t ctx_id"]
            L.append(f"// B2 `_stamped` twin (the custom_vjp / autograd forward): value + int32 version stamp.")
            L.append(f"{tmpl}static ffi::Error grid_rbd_jax_{key}_stamped_impl(")
            L.append(",\n".join(stamped) + ")")
            L.append("{")
            L.append("    GRID_RBD_CTX_OR_FFI(ctx_id);")
            L.append(f"    ffi::Error e = {call};")
            L.append("    if (e.failure()) return e;")
            L.append(f'    if (grid_rbd_stamp_write(g_ctx, stream, stamp->typed_data()) != cudaSuccess) return ffi::Error::Internal("{key}: stamp launch failed");')
            L.append("    return ffi::Error::Success();")
            L.append("}")
        else:
            checked = sig[:1] + ["    ffi::Buffer<ffi::S32> stamp"] + sig[1:] + ["    int64_t ctx_id"]
            L.append(f"// B2 `_checked` twin (the custom_vjp / autograd backward): refuses a stale forward stamp.")
            L.append(f"{tmpl}static ffi::Error grid_rbd_jax_{key}_checked_impl(")
            L.append(",\n".join(checked) + ")")
            L.append("{")
            L.append("    GRID_RBD_CTX_OR_FFI(ctx_id);")
            L.append("    GRID_RBD_FFI_STAMP_CHECK(stamp);")
            L.append(f"    return {call};")
            L.append("}")
    return "\n".join(L) + "\n"


def _jax_bind(name: str, impl: str, spec: AbiSpec, stamp: str | None = None) -> str:
    signature = surface_signature(spec, "jax")
    out_index = signature.index("out")
    buffers, attributes = signature[1:out_index], signature[out_index + 1:-1]
    if spec.trailing_runtime_args or stamp is not None:
        # raw registration: int64 attrs / the B2 stamp slot have no BIND_* macro shape
        args = "".join("        .Arg<ffi::Buffer<GRID_FFI_T>>()\n"
                       for _ in buffers)
        if stamp == "arg":
            args = "        .Arg<ffi::Buffer<ffi::S32>>()\n" + args
        attr_lines = []
        for attr in attributes:
            if attr == "dt":  # The dt and it attributes share one emitted line.
                attr_lines.append('        .Attr<T>("dt").Attr<int64_t>("it")\n')
            elif attr != "it":
                ctype = "T" if attr == "gravity" else "int64_t"
                attr_lines.append(f'        .Attr<{ctype}>("{attr}")\n')
        attrs = "".join(attr_lines)
        return ("XLA_FFI_DEFINE_HANDLER_SYMBOL(\n"
                f"    {name},\n"
                f"    GRID_RBD_FFI_HANDLER({impl}),\n"
                "    ffi::Ffi::Bind()\n"
                "        .Ctx<ffi::PlatformStream<cudaStream_t>>()\n"
                f"{args}"
                "        .Ret<ffi::Buffer<GRID_FFI_T>>()\n"
                + ("        .Ret<ffi::Buffer<ffi::S32>>()\n" if stamp == "ret" else "")
                + attrs
                + '        .Attr<int64_t>("ctx_id")\n'
                ");")
    macro = (f"GRID_RBD_JAX_BIND_{len(buffers)}IN"
             + ("_DT_IT" if "dt" in attributes else "")
             + ("_GRAV" if "gravity" in attributes else ""))
    return f"{macro}({name}, {impl});"


def _jax_unit(key: str) -> str:
    spec = ABI_SPECS[key]
    opener, closer = _surface_gate(spec)
    name = f"grid_rbd_jax_{key}"
    impl = name + "_impl"
    doc = JAX_OP_DOCS.get(key)
    parts = [opener + "\n" + (doc if doc else "") + emit_jax_handler(key)]
    # B2 (K4): the role keys also register a `_stamped` (forward) / `_checked`
    # (gradient) symbol next to the plain one (and `_mujoco_stamped` / `_mujoco_checked`).
    role = ("ret", "_stamped") if key in VJP_FORWARD_KEYS else ("arg", "_checked") if key in VJP_GRAD_KEYS else None

    def binds(suffix: str, targs: str) -> list[str]:
        out = [_jax_bind(name + suffix, impl + targs, spec)]
        if role is not None:
            out.append(_jax_bind(name + suffix + role[1],
                                 f"grid_rbd_jax_{key}{role[1]}_impl" + targs, spec, stamp=role[0]))
        return out

    if spec.has_mjx_twin:
        parts.append("\n" + "\n".join(binds("", "<false>")) + "\n")
        twin = ["\n#ifdef GRID_RBD_WITH_MUJOCO"]
        if key in JAX_TWIN_BIND_DOC_OPS:
            twin.append(f"// MuJoCo-convention {key} (floating only): identical "
                        "plumbing, kernel launched with MUJOCO_OUTPUT=true.")
        twin += binds("_mujoco", "<true>")
        twin.append("#endif  // GRID_RBD_WITH_MUJOCO")
        parts.append("\n".join(twin) + "\n")
    else:
        parts.append("\n" + "\n".join(binds("", "")) + "\n")
    parts.append(closer + "\n")
    return "".join(parts)


def gen_jax_handlers_block() -> str:
    parts = [JAX_HANDLERS_BEGIN,
             "// Regenerate: .venv/bin/python -m grid_codegen.wrapper_body_gen",
             "// Table: grid_codegen/abi_specs.py (kernel_args / jax_buffer_inputs",
             "// et al.); docs verbatim from grid_codegen/wrapper_surface_docs.py.",
             ""]
    assert set(JAX_SURFACE_KEYS) == set(jax_substitution_keys())
    for key in JAX_SURFACE_KEYS:
        if key in _JAX_REGION_BANNERS:
            parts.append(SECTION_BANNERS[_JAX_REGION_BANNERS[key]])
        parts.append(_fenced(key, _jax_unit(key), "jax"))
    parts.append(JAX_HANDLERS_END)
    return "\n".join(parts) + "\n"


# ── torch X-macro op table (region #4) ───────────────────────────────────────
# Row order is the checked-in order; the coverage referee in
# test_abi_spec_crosscheck.py asserts the row SET equals the spec-derived one.
# The four cost rows have no spec rows yet (Wave D) — side table below.
TORCH_TABLE_ORDER: tuple[str, ...] = (
    "inverse_dynamics", "minv", "forward_dynamics", "aba", "crba",
    "end_effector_pose", "end_effector_pose_gradient",
    "end_effector_pose_hessian", "inverse_dynamics_gradient",
    "forward_dynamics_gradient", "idsva_so", "fdsva_so",
    "inverse_dynamics_regressor", "integrator", "integrator_gradient",
    "generalized_gravity", "nonlinear_effects", "coriolis_matrix",
    "kinetic_energy_regressor", "potential_energy_regressor", "energy",
    "com", "ccrba", "cmm_time_variation", "dccrba", "frame_jacobian",
    "frame_jacobian_dot", "osc_inertia", "frame_velocity", "frame_acceleration",
    "frame_velocity_gradient", "frame_acceleration_gradient",
    "end_effector_pose_runtime", "end_effector_pose_gradient_runtime",
    # Wave D 2026-09-12: the plant cost quartet are REAL spec rows now (the
    # old COST side table dissolved); their table names de-prefix in
    # _torch_table_row (historical torch op naming).
    "plant_quadratic_state_cost",
    "plant_step", "plant_step_gradient",
    "plant_ee_pos_cost", "plant_com_cost", "plant_momentum_cost",
)

_TORCH_TABLE_HEADER = """\
// ── def/impl op table (X-macro) ──────────────────────────────────────────────
// One row per op that has a <bool MUJOCO> impl template AND (on floating
// builds) a _mujoco twin — i.e. every torch op except the pin-only stragglers
// def'd/impl'd by hand after each table expansion below
// (forward_dynamics_parameter_gradient, quadratic_input_cost, the three
// barriers). Each row macro expands to X(name, sig) when its algorithm gate is
// on and to NOTHING otherwise, so the def / impl / mjx-def / mjx-impl blocks
// share ONE gate per op by construction (a schema def'd without its impl
// throws a confusing error at call time; gating the def makes the op absent
// instead, matching the numpy rc=3 / missing-symbol subset pattern — this also
// fixes the formerly UNGATED energy/com/ccrba/cmm/dccrba/frame-family/
// ee-runtime schema defs). The gate FORM is load-bearing: core-algo GRID_HAS_*
// macros are always defined (to 1/0) -> #if; opt-in ones are defined-or-absent
// -> #ifdef / defined().
"""

def _torch_parameter(name, *, schema):
    types = {
        "gravity": ("double", "float"), "dt": ("double", "float"),
        "mu": ("double", "float"),
        "it": ("int64_t", "int"), "target_jid": ("int64_t", "int"),
        "reference_frame": ("int64_t", "int"), "ctx_id": ("int64_t", "int"),
    }
    if name in ("qdd_opt", "f_ext", "stamp_out", "stamp_expect"):
        public_name = "qdd" if name == "qdd_opt" else name
        if schema:
            return f"Tensor? {public_name}=None"
        return f"c10::optional<torch::Tensor> {public_name}"
    native_type, schema_type = types.get(name, ("torch::Tensor", "Tensor"))
    default = "=0" if schema and name == "ctx_id" else ""
    return f"{schema_type if schema else native_type} {name}{default}"


def _torch_table_gate(key: str, spec: AbiSpec) -> str:
    if spec.gate_macro:
        return spec.gate_macro
    if spec.surface_class == "plant":
        return "GRID_PLANT_HAS_" + key.removeprefix("plant_").upper()
    return "GRID_HAS_" + key.upper()


def _torch_schema(spec: AbiSpec) -> str:
    """Torch schema from the C-ABI input row. Uniform rule (reproduces both
    historical 'exceptions'): tensors before the out slot in order (minus the
    flag-fork qdd_opt), then dt/it if takes_dt_it, then gravity, then the
    non-scalar trailing args, then `Tensor? qdd=None` (flag_fork) and
    `Tensor? f_ext=None` (optional f_ext)."""
    args = [_torch_parameter(name, schema=True) for name in surface_signature(spec, "torch")]
    return '"(' + ", ".join(args) + ') -> Tensor"'


def _torch_table_row(key: str) -> str:
    spec = ABI_SPECS[key]
    # Wave D: the plant COST rows (plant_returns) register their torch ops
    # under the historical de-prefixed names; schema = the const T* tensor
    # inputs -> Tensor[] (multi-output out/grad/hess). quadratic_state_cost
    # is the one deliberately ALWAYS-emitted row (no plant gate).
    if spec.plant_returns:
        name = key.removeprefix("plant_")
        macro = "GRID_TORCH_ROW_" + name.upper()
        args = [_torch_parameter(n, schema=True) for n in surface_signature(spec, "torch")]
        schema = '"(' + ", ".join(args) + ') -> Tensor[]"'
        if spec.gate_macro is None:
            return f"#define {macro}(X) X({name}, {schema})  // always emitted\n"
        return (f"#ifdef {spec.gate_macro}\n"
                f"#define {macro}(X) X({name}, {schema})\n"
                f"#else\n#define {macro}(X)\n#endif\n")
    macro = "GRID_TORCH_ROW_" + key.upper()
    gate = _torch_table_gate(key, spec)
    if spec.gate_requires:
        cond = " && ".join(f"defined({m})" for m in (*spec.gate_requires, gate))
        opener = f"#if {cond}"
    elif spec.gate_form == "ifdef" or spec.surface_class == "plant":
        opener = f"#ifdef {gate}"
    else:
        opener = f"#if {gate}"
    return (f"{opener}\n"
            f"#define {macro}(X) X({key}, {_torch_schema(spec)})\n"
            f"#else\n#define {macro}(X)\n#endif\n")


def _torch_table_name(key: str) -> str:
    """Registered torch-op name of a table row: plant COST rows (the ones
    with plant_returns) drop the plant_ prefix (historical naming); the
    plant_step family and every rbd op keep their key."""
    return key.removeprefix("plant_") if ABI_SPECS[key].plant_returns else key


# pin-only stragglers (non-template impls, no mjx twin): (def schema, impl symbol, gate macro or None)
_TORCH_STRAGGLERS: dict[str, list[tuple[str, str, str | None]]] = {
    "regressors": [('"forward_dynamics_armature_gradient(Tensor q, Tensor qd, Tensor u, float gravity, Tensor? f_ext=None, int ctx_id=0) -> Tensor"',
                    "torch_forward_dynamics_armature_gradient", "GRID_HAS_FORWARD_DYNAMICS_ARMATURE_GRADIENT"),
                   ('"forward_dynamics_parameter_gradient(Tensor q, Tensor qd, Tensor u, float gravity, Tensor? f_ext=None, int ctx_id=0, Tensor? stamp_expect=None) -> Tensor"',
                    "torch_forward_dynamics_parameter_gradient", "GRID_HAS_FORWARD_DYNAMICS_PARAMETER_GRADIENT")],
    "dyn_values": [('"xfrc_to_link_wrench(Tensor q, Tensor xfrc, int ctx_id=0, Tensor? stamp_expect=None) -> Tensor"',
                    "torch_xfrc_to_link_wrench", "defined(GRID_HAS_WORLD_WRENCH)")],
    "dyn_gradients": [('"world_wrench_jacobian(Tensor q, Tensor? point=None, int ctx_id=0, Tensor? stamp_out=None, Tensor? stamp_expect=None) -> Tensor"',
                       "torch_world_wrench_jacobian", "defined(GRID_HAS_WORLD_WRENCH_JACOBIAN)"),
                      ('"world_wrench_gradient(Tensor q, Tensor xfrc, Tensor? point=None, int ctx_id=0, Tensor? stamp_expect=None) -> Tensor"',
                       "torch_world_wrench_gradient", "defined(GRID_HAS_WORLD_WRENCH_JACOBIAN)"),
                      ('"world_wrench_hessian(Tensor q, Tensor xfrc, Tensor? point=None, int ctx_id=0) -> Tensor"',
                       "torch_world_wrench_hessian", "defined(GRID_HAS_WORLD_WRENCH_JACOBIAN)")],
    "integrator": [('"integrator_world_wrench(Tensor q, Tensor qd, Tensor u, Tensor xfrc, float dt, int it, float gravity, int ctx_id=0) -> Tensor"',
                    "torch_integrator_world_wrench", "defined(GRID_HAS_INTEGRATOR_WORLD_WRENCH)")],
    "plant_costs": [('"quadratic_input_cost(Tensor u, Tensor u_des, Tensor R, int ctx_id=0) -> Tensor[]"', "torch_quadratic_input_cost", None),
                    ('"joint_position_barrier(Tensor var, Tensor lower, Tensor upper, float mu, int ctx_id=0) -> Tensor[]"', "torch_joint_position_barrier", None),
                    ('"joint_velocity_barrier(Tensor var, Tensor lower, Tensor upper, float mu, int ctx_id=0) -> Tensor[]"', "torch_joint_velocity_barrier", None),
                    ('"joint_torque_barrier(Tensor var, Tensor lower, Tensor upper, float mu, int ctx_id=0) -> Tensor[]"', "torch_joint_torque_barrier", None)],
}


def _torch_family_registration(fam: str, rows: list[str]) -> str:
    """One family's op registration as two plain functions taking the library,
    `grid_rbd_torch_def_<fam>(torch::Library&)` (schemas) and
    `grid_rbd_torch_impl_<fam>(torch::Library&)` (CUDA impls), fenced into the
    family's unit so every `m.impl(name, torch_x<false>)` address-take — which
    instantiates the kernel launch — stays in the unit that owns the kernel.
    The core's TORCH_LIBRARY / TORCH_LIBRARY_IMPL call them (gen_torch_ops_table):
    the op NAMESPACE (-DGRID_RBD_TORCH_KEY, the store key) is therefore baked into
    the core object only, and a family object depends on nothing but its sources
    and flags — the per-unit object cache (M4) can share it across store entries.
    Mirrors the historical single TORCH_LIBRARY/IMPL pair row for row (table
    rows, then the pin-only stragglers, then the mjx twins)."""
    ops = f"GRID_RBD_TORCH_OPS_{fam.upper()}"
    L = [f"// [[unit: {fam}; surface: torch]]",
         f"#define {ops}(X) \\"]
    L.append(" \\\n".join(f"    GRID_TORCH_ROW_{r}(X)" for r in rows) if rows else "    /* no table rows */")
    L += [f"void grid_rbd_torch_def_{fam}(torch::Library &m) {{",
          "#define GRID_TORCH_X_DEF(name, sig) m.def(#name sig);",
          f"    {ops}(GRID_TORCH_X_DEF)",
          "#undef GRID_TORCH_X_DEF"]
    for schema, impl, gate in _TORCH_STRAGGLERS.get(fam, []):
        if gate: L.append(f"#if {gate}")
        L.append(f"    m.def({schema});")
        if gate: L.append(f"#endif  // {gate}")
    L += ["#ifdef GRID_RBD_WITH_MUJOCO",
          '#define GRID_TORCH_X_DEF_MJX(name, sig) m.def(#name "_mujoco" sig);',
          f"    {ops}(GRID_TORCH_X_DEF_MJX)",
          "#undef GRID_TORCH_X_DEF_MJX",
          "#endif  // GRID_RBD_WITH_MUJOCO",
          "}",
          f"void grid_rbd_torch_impl_{fam}(torch::Library &m) {{",
          "#define GRID_TORCH_X_IMPL(name, sig) m.impl(#name, GRID_TORCH_OP(torch_##name<false>));",
          f"    {ops}(GRID_TORCH_X_IMPL)",
          "#undef GRID_TORCH_X_IMPL"]
    for schema, impl, gate in _TORCH_STRAGGLERS.get(fam, []):
        name = schema.split("(", 1)[0].strip('"')
        if gate: L.append(f"#if {gate}")
        L.append(f'    m.impl("{name}", GRID_TORCH_OP({impl}));')
        if gate: L.append(f"#endif  // {gate}")
    L += ["#ifdef GRID_RBD_WITH_MUJOCO",
          '#define GRID_TORCH_X_IMPL_MJX(name, sig) m.impl(#name "_mujoco", GRID_TORCH_OP(torch_##name<true>));',
          f"    {ops}(GRID_TORCH_X_IMPL_MJX)",
          "#undef GRID_TORCH_X_IMPL_MJX",
          "#endif  // GRID_RBD_WITH_MUJOCO",
          "}",
          "// [[unit: end]]"]
    return "\n".join(L) + "\n"


def _torch_core_library(fams: list[str]) -> str:
    """The core unit's library definition: exactly one TORCH_LIBRARY (schemas)
    + TORCH_LIBRARY_IMPL (CUDA) per op namespace, each delegating to the
    family functions above. Unfenced (core text) by construction."""
    L = ["// The library itself (core unit — the ONLY text that names the op namespace",
         "// GRID_RBD_TORCH_LIB / -DGRID_RBD_TORCH_KEY; family objects are namespace-free",
         "// and reusable across store entries by the per-unit object cache)."]
    L += [f"void grid_rbd_torch_def_{f}(torch::Library &m);" for f in fams]
    L += [f"void grid_rbd_torch_impl_{f}(torch::Library &m);" for f in fams]
    L.append("GRID_RBD_TORCH_LIBRARY(GRID_RBD_TORCH_LIB, m) {")
    L += [f"    grid_rbd_torch_def_{f}(m);" for f in fams]
    L += ["}", "GRID_RBD_TORCH_LIBRARY_IMPL(GRID_RBD_TORCH_LIB, CUDA, m) {"]
    L += [f"    grid_rbd_torch_impl_{f}(m);" for f in fams]
    L.append("}")
    return "\n".join(L) + "\n"


def gen_torch_ops_table() -> str:
    from .abi_specs import FAMILIES, FAMILY_OF
    parts = [TORCH_OPS_BEGIN + "\n",
             "// Regenerate: .venv/bin/python -m grid_codegen.wrapper_body_gen\n",
             "// [[unit: prelude; surface: torch]]\n",   # the row macros: every family unit expands its own rows
             _TORCH_TABLE_HEADER]
    parts += [_torch_table_row(k) for k in TORCH_TABLE_ORDER]
    parts.append("\n#define GRID_RBD_TORCH_OPS(X) \\\n")
    parts.append(" \\\n".join(
        f"    GRID_TORCH_ROW_{_torch_table_name(k).upper()}(X)"
        for k in TORCH_TABLE_ORDER))
    parts.append("\n// [[unit: end]]\n")
    parts.append("// Per-family registration (multi-TU build): each family unit defines + impls ITS\n"
                 "// rows in grid_rbd_torch_def_<family> / grid_rbd_torch_impl_<family>; the core\n"
                 "// unit's library (below) calls them. Same rows, same order as GRID_RBD_TORCH_OPS.\n")
    rows_by_family: dict[str, list[str]] = {f: [] for f in FAMILIES}
    for k in TORCH_TABLE_ORDER:
        rows_by_family[FAMILY_OF[k]].append(_torch_table_name(k).upper())
    fams = [f for f in FAMILIES if rows_by_family[f] or f in _TORCH_STRAGGLERS]
    for fam in fams:
        parts.append(_torch_family_registration(fam, rows_by_family[fam]))
    parts.append(_torch_core_library(fams))
    parts.append(TORCH_OPS_END + "\n")
    return "".join(parts)


def template_path() -> Path:
    return Path(__file__).resolve().parents[1] / "bindings" / "grid_rbd" / "wrapper_template.cu"


# ── per-family kernel-attribute registration (multi-TU arc, 2026-10-09) ──────
# One `grid_rbd_family_<f>_init_attrs` per build family (abi_specs.FAMILIES),
# calling the header's library-safe `init_grid_kernel_attr_<short>_checked`
# twins for the manifest shorts that family owns (+ the `_mjx_checked` twin
# under GRID_RBD_WITH_MUJOCO), and the aggregator the context constructor
# calls instead of the header's all-kernel `init_grid_kernel_attrs_checked`.
# Same registrations as the aggregate for everything the bindings launch
# (minus the bench-only `_single_timing` twins and the never-launched shorts in
# NOT_LAUNCHED_BY_BINDINGS); failed_op naming unchanged. In the single-unit
# build these are `static`; M2 moves each family's function into its own unit.
FAMILY_BEGIN = ("// ── BEGIN GENERATED FAMILY KERNEL ATTRS "
                "(grid_codegen/wrapper_body_gen.py — do not hand-edit) ──")
FAMILY_END = "// ── END GENERATED FAMILY KERNEL ATTRS ──"


def _attr_gate(short: str) -> str:
    from .abi_specs import OPT_IN_GATE_SHORTS
    gate = "GRID_HAS_" + short.upper()
    return f"#ifdef {gate}" if short in OPT_IN_GATE_SHORTS else f"#if {gate}"


def gen_family_attr_block() -> str:
    from .abi_specs import FAMILIES, FAMILY_ATTR_SHORTS
    from .kernel_attrs import MJX_KERNEL_OVERLOADS
    parts = [FAMILY_BEGIN,
             "// Regenerate: .venv/bin/python -m grid_codegen.wrapper_body_gen",
             "// Tables: abi_specs.FAMILIES / FAMILY_ATTR_SHORTS (crosschecked against",
             "// kernel_attrs.KERNEL_OVERLOADS by test/test_abi_spec_crosscheck.py)."]
    for fam in FAMILIES:
        parts.append(f"// [[unit: {fam}]]")
        parts.append(f"cudaError_t grid_rbd_family_{fam}_init_attrs(const char **failed_op) {{")
        for short in FAMILY_ATTR_SHORTS[fam]:
            parts.append(_attr_gate(short))
            parts.append(f"    {{ cudaError_t _e = grid::init_grid_kernel_attr_{short}_checked<T>(failed_op); "
                         "if (_e != cudaSuccess) return _e; }")
            if short in MJX_KERNEL_OVERLOADS:
                parts.append("#ifdef GRID_RBD_WITH_MUJOCO")
                parts.append(f"    {{ cudaError_t _e = grid::init_grid_kernel_attr_{short}_mjx_checked<T>(failed_op); "
                             "if (_e != cudaSuccess) return _e; }")
                parts.append("#endif")
            parts.append("#endif")
        parts.append("    (void)failed_op;")
        parts.append("    return cudaSuccess;")
        parts.append("}")
        parts.append("// [[unit: end]]")
    for fam in FAMILIES:
        parts.append(f"cudaError_t grid_rbd_family_{fam}_init_attrs(const char **failed_op);")
    parts.append("static cudaError_t grid_rbd_init_kernel_attrs_checked(const char **failed_op) {")
    for fam in FAMILIES:
        parts.append(f"    {{ cudaError_t _e = grid_rbd_family_{fam}_init_attrs(failed_op); if (_e != cudaSuccess) return _e; }}")
    parts.append("    return cudaSuccess;")
    parts.append("}")
    parts.append(FAMILY_END)
    return "\n".join(parts) + "\n"


def _fenced(key: str, text: str, surface: str | None = None) -> str:
    """Wrap one key's generated text in the multi-TU unit fence (comment lines
    the single-unit compile ignores; bindings/grid_rbd/_units.py splits on them).
    Keys with no wrapper family (python_only) are emitted unfenced (core)."""
    from .abi_specs import FAMILY_OF
    fam = FAMILY_OF.get(key)
    if fam is None:
        return text
    attr = f"; surface: {surface}" if surface else ""
    body = text if text.endswith("\n") else text + "\n"
    return f"// [[unit: {fam}{attr}]]\n{body}// [[unit: end]]\n"


# Every generated region of the template: (begin marker, end marker, generator).
def _guarded(generate):
    """A region generator whose launches carry the assertion that the launch reserves what its
    kernel lays out (shared_memory_rules.guard_wrapper_launches)."""
    import functools
    from .shared_memory_rules import guard_wrapper_launches

    @functools.wraps(generate)
    def guarded():
        return guard_wrapper_launches(generate())
    return guarded


gen_mjx_block = _guarded(gen_mjx_block)
gen_torch_bodies_block = _guarded(gen_torch_bodies_block)
gen_jax_handlers_block = _guarded(gen_jax_handlers_block)
gen_world_wrench_block = _guarded(gen_world_wrench_block)
gen_world_wrench_jax_block = _guarded(gen_world_wrench_jax_block)
gen_world_wrench_torch_block = _guarded(gen_world_wrench_torch_block)

REGIONS = (
    (BEGIN, END, gen_block),
    (CEIL_BEGIN, CEIL_END, gen_ceil_block),
    (MJX_BEGIN, MJX_END, gen_mjx_block),
    (TORCH_OPS_BEGIN, TORCH_OPS_END, gen_torch_ops_table),
    (TORCH_BODIES_BEGIN, TORCH_BODIES_END, gen_torch_bodies_block),
    (JAX_HANDLERS_BEGIN, JAX_HANDLERS_END, gen_jax_handlers_block),
    (FAMILY_BEGIN, FAMILY_END, gen_family_attr_block),
    (WW_BEGIN, WW_END, gen_world_wrench_block),
    (WW_JAX_BEGIN, WW_JAX_END, gen_world_wrench_jax_block),
    (WW_TORCH_BEGIN, WW_TORCH_END, gen_world_wrench_torch_block),
)


def render_specialized_signatures(text):
    """Emit the public signatures of operators with dedicated native bodies.

    The template owns comments, line wrapping and implementation. The ABI table
    owns each argument's type and position, including the position of a stamp.
    """
    torch_keys = ("inverse_dynamics", "inverse_dynamics_gradient", "idsva_so",
                  "integrator", "integrator_gradient")
    jax_keys = ("idsva_so", "integrator", "integrator_stamped",
                "integrator_gradient", "integrator_gradient_checked")
    signatures = {}
    for key in torch_keys:
        names = surface_signature(ABI_SPECS[key], "torch")
        signatures["torch_" + key] = [_torch_parameter(n, schema=False) for n in names]
    for handler in jax_keys:
        key = handler.removesuffix("_checked").removesuffix("_stamped")
        spec = ABI_SPECS[key]
        names = list(surface_signature(spec, "jax"))
        output = {"integrator": "x_kp1_out", "integrator_gradient": "dAB_out"}.get(key, "out")
        types = {"stream": "cudaStream_t", "gravity": "T", "dt": "T",
                 "it": "int64_t", "ctx_id": "int64_t", output: "ffi::ResultBuffer<GRID_FFI_T>"}
        names[names.index("out")] = output
        if handler.endswith("_stamped"):
            names.insert(names.index(output) + 1, "stamp")
            types["stamp"] = "ffi::ResultBuffer<ffi::S32>"
        elif handler.endswith("_checked"):
            names.insert(1, "stamp")
            types["stamp"] = "ffi::Buffer<ffi::S32>"
        signatures["grid_rbd_jax_" + handler + "_impl"] = [
            f"{types.get(n, 'ffi::Buffer<GRID_FFI_T>')} {n}" for n in names]

    for symbol, declarations in signatures.items():
        pattern = rf"(static (?:torch::Tensor|ffi::Error) {symbol}\()([^()]*)(\)\s*\{{)"
        def replace(match):
            spaces = [re.match(r"\s*", part)[0] for part in match[2].split(",")]
            args = ",".join((spaces[i] if i < len(spaces) else " ") + decl
                            for i, decl in enumerate(declarations))
            return match[1] + args + match[3]
        text, count = re.subn(pattern, replace, text)
        if count != 1:
            raise ValueError(f"expected one definition of {symbol}, found {count}")
    return text


def main() -> int:
    check = "--check" in sys.argv
    p = template_path()
    src = p.read_text()
    new = src
    for begin, end, gen in REGIONS:
        if begin not in new or end not in new:
            print(f"markers not found in wrapper_template.cu: {begin[:60]}...",
                  file=sys.stderr)
            return 2
        head, rest = new.split(begin, 1)
        _old, tail = rest.split(end, 1)
        new = head + gen().rstrip("\n") + tail
    new = render_specialized_signatures(new)
    # the hand-written launches get the same assertion as the generated ones
    from .shared_memory_rules import guard_wrapper_launches
    new = guard_wrapper_launches(new)
    if check:
        if new != src:
            print("GENERATED BLOCK DRIFT: rerun python -m grid_codegen.wrapper_body_gen",
                  file=sys.stderr)
            return 1
        print("generated blocks up to date")
        return 0
    p.write_text(new)
    print(f"rewrote generated regions ({len(GENERATED_KEYS)} bodies + "
          f"{len(CEIL_ROWS)} ceiling branches + {len(TORCH_SURFACE_KEYS)} torch ops + "
          f"{len(JAX_SURFACE_KEYS)} jax handlers + {len(TORCH_TABLE_ORDER)}-row op table)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
