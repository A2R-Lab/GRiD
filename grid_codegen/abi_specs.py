"""Per-algorithm C-ABI body metadata (P0 of the table-driven wrapper collapse).

AbiSpec rows drive generated C ABI bodies, framework handlers, pybind bodies,
and shared Python shape/VJP metadata. Bespoke rows are explicitly marked.
CPU cross-checks and generated-region drift gates keep the table and emitted
surfaces aligned; see grid_codegen/README.md for regeneration commands.

Width contract (2026-09-26 clean break): on EVERY public surface — C ABI, pybind/NumPy,
JAX FFI, torch ops — `q` is NUM_POS (== NUM_JOINTS) wide and `qd`/`qdd`/`u` are NUM_VEL
wide; vector dynamics outputs (c, qdd) are NUM_VEL wide. The NUM_JOINTS-strided
`d_q_qd_u` / `d_qdd` staging buffers (leading NUM_VEL entries, trailing pad) are an
INTERNAL layout of the .so: the pack helpers copy NUM_VEL entries per row into the
padded slots and the out copies read NUM_VEL entries per NUM_JOINTS-pitched row.

Vocabulary (observed variance, 2026-08-28 wrapper audit):
- pack_mode:  how q/qd/u map onto pack_q_qd_u
    "q_qd_u"     pack_q_qd_u(q, qd, u, ...)
    "q_qd_null"  pack_q_qd_u(q, qd, nullptr, ...)
    "q_q_null"   pack_q_qd_u(q, q, nullptr, ...)   (dummy-qd kinematics path)
    "qdd_u_slot" pack_q_qd_u(q, qd, qdd, ...)      (qdd rides the u slot)
    "pack_q"     pack_q(q, ...)                     (compressed single-input)
    "custom"     bespoke staging (body_override rows)
- qdd_route:  none | u_slot | flag_fork (USE_QDD_FLAG if/else launch fork)
- f_ext_mode: none | optional (apply_f_ext + reset epilogue) | produces
- it_dispatch: None | "FULL" (cases 0-5) | "HESSIAN" (EULER/SI-E only)
- out_copy:   "memcpy_h" (sync + std::memcpy from h_*) |
              "cudaMemcpy_d" (device-direct D2H from d_*). A cabi_direct row of
              either kind emits NO copy: the body retargets the wrapper's own
              D2H at the caller's buffer (see cabi_direct below)
- body_override=True: the body is genuinely bespoke (S-cases from the audit);
  P1 keeps it literal and the cross-check only validates identity fields.
"""
from __future__ import annotations

from dataclasses import dataclass

from .kernel_sigs import SIGNATURES


@dataclass(frozen=True)
class VjpSpec:
    """A4-1 vjp_ops (user-approved 2026-09-09): the five facts a differentiable
    op's backward needs, previously duplicated (divergently) between the jax
    custom_vjp closures and the torch autograd.Function backwards. ONE driver
    (bindings/grid_rbd/_vjp_common.vjp_backward) consumes these; the surfaces
    keep only their registration shells + shaped-gradient-op callables.

    - residuals: forward inputs saved for backward.
    - grad_op:   ABI_SPECS key of the analytic gradient whose SHAPED output
                 (its out_layout applied) is the contraction matrix. Its last
                 dim must be len(wrt)*NV: ct·[A|B|…] splits into the per-input
                 cotangents exactly as contracting each block separately.
    - wrt:       inputs receiving those block cotangents, in block order.
    - u_via_minv:     extra ∂out/∂u = M⁻¹ contraction for the "u" input.
    - qdd_via_mass:   extra ∂out/∂qdd = M(q) contraction for the "qdd" input
                 of inverse dynamics, with M from the crba kernel in the
                 convention of the call (the MuJoCo-coordinate mass matrix on a
                 floating base under the MuJoCo convention).
    - param_grad_op:  extra ∂out/∂π op (regressor / -M⁻¹Y) for "params".
    - f_ext_via:      how a link-frame load enters, which fixes its cotangent.
                 The load acts through its generalized force J(q)ᵀ f_ext, with
                 J the stacked link-frame body Jacobians. "output": the output
                 is a joint torque that the force is subtracted from (inverse
                 dynamics), cotangent -J·ct. "u": the force adds to the input
                 u of one evaluation of the dynamics (forward dynamics, a
                 one-evaluation step), cotangent J·(cotangent of u). The
                 surfaces supply J from the world-form kernels. A multistage
                 step applies the load at every stage and has no such closed
                 form: the surfaces refuse its cotangent.
    - nondiff:   inputs whose cotangent is None.
    - fixed_base_only: the recipe is undefined on a floating base (no recipe
                 sets it since 2026-11-03; the integrator's state cotangent is
                 pulled onto its tangent rows by the surfaces)."""
    residuals: tuple[str, ...]
    grad_op: str
    wrt: tuple[str, ...]
    u_via_minv: bool = False
    qdd_via_mass: bool = False
    param_grad_op: str | None = None
    f_ext_via: str | None = None
    nondiff: tuple[str, ...] = ()
    fixed_base_only: bool = False


@dataclass(frozen=True)
class AbiSpec:
    key: str                                  # join to AlgoDescriptor.key
    # ── identity & gating ───────────────────────────────────────────────
    abi_stem: str | None = None               # extern "C" grid_rbd_<stem>; None -> key
    grid_symbol: str | None = None            # host callee; None -> "grid::"+key; may be a macro
    gate_macro: str | None = None             # None -> GRID_HAS_<KEY>
    gate_form: str = "if"                     # "if" | "ifdef"
    sig_mjx_macro: str | None = None          # GRID_RBD_SIG_MJX_* when host template has MUJOCO_OUTPUT
    not_built_msg: str = "subset"             # "subset" | "reduced" | "bare" | literal stub text
                                              # (3 rows carry bespoke phrasings — see D1 notes)
    # Which kind of body/surface the row describes (drives which referee checks
    # apply and which emitter, if any, consumes it):
    #   "cabi"        generated extern "C" grid_rbd_<stem> body (the default;
    #                 full referee validation + wrapper_body_gen emission)
    #   "plant"       hand-written extern "C" grid_plant_<stem> body (PlantBuffers
    #                 section; python-surface fields only, body stays literal)
    #   "ffi_only"    no C-ABI body — surfaces ONLY through the jax FFI handler
    #                 + torch op (forward_dynamics_parameter_gradient)
    #   "kernel_only" grid.cuh kernel with NO binding surface at all yet
    #                 (f_ext_gradient[_dq]; registry + kernel ceiling only)
    #   "world_wrench" generated extern "C" body of the world-fixed MuJoCo wrench
    #                 family (wrapper_body_gen.gen_world_wrench_block): its kernels
    #                 are not launch-tuned registry algorithms, and the pybind
    #                 methods are hand-written beside tool_fext
    surface_class: str = "cabi"
    # ── inputs ──────────────────────────────────────────────────────────
    inputs: tuple[tuple[str, str], ...] = ()  # ordered (c_name, c_type) of the extern "C" params
    pack_mode: str = "q_qd_null"
    qdd_route: str = "none"
    f_ext_mode: str = "none"
    takes_gravity: bool = False
    takes_dt_it: bool = False
    it_dispatch: str | None = None
    trailing_runtime_args: tuple[str, ...] = ()
    # ── launch ──────────────────────────────────────────────────────────
    launch_algo: str | None = None            # GRID_ALGO_* name; None -> from key; "GRID_ALGO_COUNT" = untuned
    clamp_kernel: str | None = None           # grid_clamp_threads_for target, when used
    template_shape: str = "plain"             # "plain" (tight <T>) | "std5" (COMPRESSED+KIND[+MJX]+TIER) | "so4" (KIND[+MJX]+TIER)
    pre_launch_check: bool = False            # the pre-launch sticky-error 200+ block
    # ── output ──────────────────────────────────────────────────────────
    out_buffer: str | None = None             # gridData member (h_c / d_M / ...)
    out_copy: str = "memcpy_h"
    out_size_expr: str | None = None          # per-batch-item element count, C expression
    # Row pitch of out_buffer when it is WIDER than the public row (the padded
    # NUM_JOINTS-strided vector buffers h_c / h_qdd behind NUM_VEL-wide outputs):
    # the emitters copy out_size_expr elements per row at this pitch.
    out_pitch_expr: str | None = None
    # ── mjx twin ────────────────────────────────────────────────────────
    has_mjx_twin: bool = False
    mjx_omits_tier: bool = False
    mjx_requires_qdd: bool = False            # `if (!qdd_opt) return 4;`
    mjx_it_dispatch: str | None = None        # twin's IT dispatch when it differs
    mjx_post_launch_check: bool = False       # twin's 200+e cudaGetLastError block
    # The mjx kernel twins do NOT reframe external wrenches: dispatching a twin
    # with a caller f_ext returns silently wrong torques/Jacobians (2026-09-09
    # layout audit). The jax/torch surfaces refuse f_ext under the ACTIVE mjx
    # convention for every row flagged here (numpy falls back to the validated
    # pin-kernel + host-rotation path instead). Referee invariant: True exactly
    # when f_ext_mode == "optional" and has_mjx_twin — flip per-row if a future
    # twin learns to reframe.
    mjx_rejects_f_ext: bool = False
    # ── allocate-once host round trip (2026-10-01) ──────────────────────────
    # py_out_param: the pybind method accepts an optional caller-owned `out`
    # array (shape (batch, *py_out_dims), the .so's dtype, C-contiguous,
    # writeable) that the C ABI fills directly — pair with handle.pinned_empty
    # for a page-locked destination. `out` is the FLAT per-item buffer
    # (batch, prod(py_out_dims)) in the C ABI's raw layout; the handle returns
    # views of it, so only rows whose out_layout is a pure view qualify:
    # so_slabs (slices) and grad_concat (two col-major nv x nv halves ==
    # one col-major nv x 2nv matrix == a transposed view).
    py_out_param: bool = False
    # cabi_direct: the C-ABI body retargets the generated host wrapper's D2H copy at the
    # caller's buffer (GridMirrorRetarget) instead of copying a second time (memcpy_h rows
    # memcpy'd the pinned mirror; cudaMemcpy_d rows downloaded the device buffer AGAIN
    # after the wrapper had already downloaded it into the mirror). OPT-IN
    # per row, set only where test/test_cabi_direct_mirror_sizes.py proves the wrapper
    # copies EXACTLY batch * out_size_expr elements into the mirror: three wrappers
    # (generalized_gravity, nonlinear_effects, integrator_gradient) copy NUM_JOINTS-strided
    # rows on a floating base and would overflow a caller's NUM_VEL-sized buffer; five
    # (frame_jacobian{,_dot}, osc_inertia, the runtime EE ops) copy by another pattern.
    # The baked EE-pose family is excluded for a different reason: its public size is the
    # WRAPPER-side GRID_RBD_NUM_EES, which a named-target build sets to 1 while the
    # generated host function still downloads all grid::NUM_EES leaves — a retargeted copy
    # overran the caller's array (segfault in the 2026-10-02 receipt). A direct row's
    # out_size_expr may name header constants only.
    cabi_direct: bool = False
    # ── python (pybind _core.cpp) surface — C4 arc, one field/many consumers ──
    # py_out_dims: trailing per-batch-item out dims as the VERBATIM C++ exprs the
    # pybind method allocates ({batch, *py_out_dims}); the jax/torch reshape
    # collapse derives python dims from the same tuple by token substitution
    # (num_joints_->nj, num_vel_->nv, num_ees_->nee, num_bodies_->nb,
    # second_order_tensor_size->so_size).
    py_out_dims: tuple[str, ...] | None = None
    # out_layout: HOW the flat per-item buffer is ordered / what transform the
    # python surfaces must apply (A3 slice 4, from the 2026-09-09 layout audit).
    # ⚠py_out_dims describes the ALLOCATION only — for the col-major rows a
    # naive reshape(py_out_dims) silently transposes Jacobians. Classes (see
    # bindings/grid_rbd/_out_transform.py, the ONE implementation all surfaces
    # share): "flat" (pass-through), ("reshape", dims) row-major,
    # ("colmajor", rows, cols) reshape(cols,rows)+swap, ("split_colmajor",
    # head, rows, cols) com/ccrba 2-tuples, ("grad_concat",) id_du/fd_du,
    # ("colmajor_whole", rows, cols) integrator_gradient, ("ee_grad",),
    # ("dccrba",), ("so_slabs",), ("minv",) pin-symmetrize/mjx-dense.
    # dim entries are py_dim_tokens tokens or int literals.
    out_layout: tuple | str | None = None
    # which python surfaces expose the method ("numpy","jax","torch"); None =
    # all three. fk_batched is numpy-only BY DESIGN (_surface_common table).
    py_surfaces: tuple[str, ...] | None = None
    # jax PLANT ops are deliberately 2-D-only (hard-coded ShapeDtypeStruct —
    # not vmap-able); a table-driven emitter must not silently make them
    # vmap-able (changes FFI dispatch). The integrator pair became vmap-able
    # 2026-09-09 (routed through _out + broadcast_all like everything else).
    py_vmap_ok: bool = True
    py_rc3_msg: str | None = None             # _core's rc==3 message (differs from the wrapper stub)
    py_twin_guard: str | None = None          # the *_mujoco method's null-fn guard message
    vjp: "VjpSpec | None" = None              # analytic-VJP recipe (A4-1); see VjpSpec
    # ── torch/jax surface-emitter fields (A1, 2026-09-11) ───────────────
    # Proven by the 2026-09-10 offline emitter drafts (torch bodies 24/24
    # byte-identical, jax handlers 26/26 semantically equal). A row with
    # kernel_args set is SUBSTITUTION-emitted on torch; kernel_args OR
    # jax_kernel_args set -> substitution-emitted on jax. Rows with neither
    # keep bespoke hand-written surface bodies (id/id_grad torch qdd forks,
    # integrator pair, idsva_so frame fork, runtime-EE offset staging).
    # kernel_args: ordered launch-arg tokens (OUT/WS/QQDU/STRIDE/…); the
    # SAME tuple drives both surfaces except where jax_kernel_args overrides
    # (id/id_grad: jax always passes d_qdd, no flag fork on that surface).
    kernel_args: tuple[str, ...] | None = None
    jax_kernel_args: tuple[str, ...] | None = None
    kernel_symbol: str | None = None          # None -> key+"_kernel"; EE trio = macros
    # jax handler ffi::Buffer inputs in order; None -> the packed tensor args
    # (torch_tensor_args). Trailing "qdd" stages via cudaMemcpy to d_qdd (NOT
    # a pack slot); trailing "f_ext" stages to d_f_ext + memset-after epilogue.
    jax_buffer_inputs: tuple[str, ...] | None = None
    gate_requires: tuple[str, ...] = ()       # extra macros AND-ed into the op-table
                                              # row gate (fjd/osc need FRAME_JACOBIAN)
    hoist_out_size: bool = False              # hoist `const int out_size` + (size_t)batch
                                              # memcpy cast (id_regressor, fdpg)
    # ── plant-surface fields (Wave D, 2026-09-12) ───────────────────────
    # The plant cost/barrier twins are named grid_rbd_<key-minus-plant_>_mujoco
    # (NOT grid_plant_*_mujoco like the plant_step family) — referee override.
    mjx_twin_symbol: str | None = None
    # Ordered (buffer, per-item dims) of a multi-output plant op's returns;
    # dim tokens: "1", "3", "6", "nq", "nv", "nx" (nx = nq + nv), "2nv" (tangent
    # state, the full-state momentum cost). The buffer
    # names must match the C out-param names (referee-checked).
    plant_returns: tuple = ()
    # ── escape hatch ────────────────────────────────────────────────────
    body_override: bool = False


# Seed rows: the four representatives from the 2026-08-28 wrapper audit.
# (Agents transcribe the remainder; the cross-check test is the referee.)
ABI_SPECS: dict[str, AbiSpec] = {
    "crba": AbiSpec(
        "crba",
        inputs=(("q", "const T*"), ("m_out", "T*"), ("batch", "int")),
        pack_mode="q_q_null",
        sig_mjx_macro="GRID_RBD_SIG_MJX_CRBA",
        template_shape="std5",
        out_buffer="d_M", out_copy="cudaMemcpy_d", out_size_expr="grid::NUM_VEL*grid::NUM_VEL",
        cabi_direct=True,
        has_mjx_twin=True,
        py_out_dims=('num_vel_', 'num_vel_'),
        out_layout=("reshape", ("num_vel_", "num_vel_")),
        py_rc3_msg="crba not built into this robot .so — add 'crba' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='crba_mujoco unavailable: this .so has no mjx CRBA kernel (only floating-base robots export grid_rbd_crba_mujoco)',
    ),
    "inverse_dynamics": AbiSpec(
        "inverse_dynamics",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("qdd_opt", "const T*"),
                ("c_out", "T*"), ("batch", "int"), ("gravity", "T"),
                ("f_ext", "const T*")),
        pack_mode="q_qd_null",
        qdd_route="flag_fork",
        f_ext_mode="optional",
        takes_gravity=True,
        sig_mjx_macro="GRID_RBD_SIG_MJX_INVERSE_DYNAMICS",
        template_shape="qdd6",
        out_buffer="h_c", out_copy="memcpy_h", out_size_expr="grid::NUM_VEL", out_pitch_expr="grid::NUM_JOINTS",
        has_mjx_twin=True,
        mjx_rejects_f_ext=True, mjx_requires_qdd=True,
        py_out_dims=('num_vel_',),
        out_layout="flat",
        py_rc3_msg="inverse_dynamics not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='inverse_dynamics_mujoco unavailable: this .so has no mjx ID kernel (only floating-base robots export grid_rbd_inverse_dynamics_mujoco)',
    ),
    "integrator": AbiSpec(
        "integrator",
        cabi_direct=True,
        inputs=(("q", "const T*"), ("qd", "const T*"), ("u", "const T*"),
                ("x_kp1_out", "T*"), ("batch", "int"), ("f_ext", "const T*"), ("gravity", "T"),
                ("dt", "T"), ("it", "int")),
        pack_mode="q_qd_u",
        takes_gravity=True, f_ext_mode="optional", mjx_rejects_f_ext=True,
        takes_dt_it=True, it_dispatch="FULL",
        pre_launch_check=True,
        # Consumed by the hand-written launch_integrator_host sig fork (NOT by
        # the generated body — plain/IT rows emit no fork) and by _compile.py's
        # SIG_MJX flag derivation. Was missing until 2026-09-06 (H6): the
        # _compile dict and this table disagreed about the same header.
        sig_mjx_macro="GRID_RBD_SIG_MJX_INTEGRATOR",
        out_buffer="h_x_kp1", out_copy="memcpy_h",
        out_size_expr="(grid::NUM_POS + grid::NUM_VEL)",
        has_mjx_twin=True,
        py_out_dims=('num_joints_ + num_vel_',),
        out_layout="flat",
        py_rc3_msg="integrator not built into this robot .so — add 'integrator' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='integrator_mujoco unavailable: floating-base .so only',
    ),
    "f_ext_contact": AbiSpec(
        "f_ext_contact",
        abi_stem="tool_fext",
        gate_macro="GRID_HAS_CONTACT_RUNTIME", gate_form="ifdef",
        inputs=(("q", "const T*"), ("wrench", "const T*"), ("jid", "int"),
                ("rc", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="custom",
        f_ext_mode="produces",
        launch_algo="GRID_ALGO_COUNT",
        pre_launch_check=True,
        out_buffer="d_f_ext", out_copy="cudaMemcpy_d",
        out_size_expr="6*NUM_BODIES",
        body_override=True,       # bespoke kernel + malloc/smem/funcattr + memset-after
    ),

    # ── world-fixed MuJoCo wrench family. The bodies are generated by
    # wrapper_body_gen.gen_world_wrench_block from these rows and
    # kernel_sigs.WORLD_WRENCH_SIGNATURES (their own region; body_override keeps
    # them out of the launch-tuned GENERATED_KEYS shapes). ─────────────
    "xfrc_to_link_wrench": AbiSpec(
        "xfrc_to_link_wrench",
        gate_macro="GRID_HAS_WORLD_WRENCH", gate_form="ifdef",
        inputs=(("q", "const T*"), ("xfrc", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="custom",
        f_ext_mode="produces",
        launch_algo="GRID_ALGO_COUNT",
        pre_launch_check=True,
        out_buffer="d_f_ext", out_copy="cudaMemcpy_d",
        out_size_expr="6*NUM_BODIES",
        surface_class="world_wrench",
        py_out_dims=('6 * num_bodies_',),
        out_layout=("reshape", ("num_bodies_", "6")),
        py_surfaces=("numpy",),
        py_rc3_msg="xfrc_to_link_wrench not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild",
        body_override=True,
    ),

    "world_wrench_gradient": AbiSpec(
        "world_wrench_gradient",
        gate_macro="GRID_HAS_WORLD_WRENCH_GRADIENT", gate_form="ifdef",
        inputs=(("q", "const T*"), ("xfrc", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="custom",
        launch_algo="GRID_ALGO_COUNT",
        pre_launch_check=True,
        out_copy="cudaMemcpy_d",
        out_size_expr="grid::NUM_VEL*grid::NUM_VEL",
        surface_class="world_wrench",
        py_out_dims=('num_vel_ * num_vel_',),
        out_layout=("colmajor", "num_vel_", "num_vel_"),
        py_surfaces=("numpy",),
        py_rc3_msg="world_wrench_gradient not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild",
        body_override=True,
    ),

    "world_wrench_hessian": AbiSpec(
        "world_wrench_hessian",
        gate_macro="GRID_HAS_WORLD_WRENCH_HESSIAN", gate_form="ifdef",
        inputs=(("q", "const T*"), ("xfrc", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="custom",
        launch_algo="GRID_ALGO_COUNT",
        pre_launch_check=True,
        out_copy="cudaMemcpy_d",
        out_size_expr="grid::NUM_VEL*grid::NUM_VEL*grid::NUM_VEL",
        surface_class="world_wrench",
        py_out_dims=('num_vel_ * num_vel_ * num_vel_',),
        out_layout=("reshape", ("num_vel_", "num_vel_", "num_vel_")),
        py_surfaces=("numpy",),
        py_rc3_msg="world_wrench_hessian not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild",
        body_override=True,
    ),

    "integrator_world_wrench": AbiSpec(
        "integrator_world_wrench",
        gate_macro="GRID_HAS_INTEGRATOR_WORLD_WRENCH", gate_form="ifdef",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("u", "const T*"),
                ("x_kp1_out", "T*"), ("batch", "int"), ("xfrc", "const T*"), ("gravity", "T"),
                ("dt", "T"), ("it", "int")),
        pack_mode="q_qd_u",
        takes_gravity=True, takes_dt_it=True, it_dispatch="FULL",
        launch_algo="GRID_ALGO_INTEGRATOR",
        pre_launch_check=True,
        out_buffer="d_x_kp1", out_copy="cudaMemcpy_d",
        out_size_expr="(grid::NUM_POS + grid::NUM_VEL)",
        surface_class="world_wrench",
        py_out_dims=('num_joints_ + num_vel_',),
        out_layout="flat",
        py_surfaces=("numpy",),
        py_rc3_msg="integrator_world_wrench not built into this robot .so — add 'integrator' and 'inverse_dynamics' to algorithm_list in register_robot() and rebuild",
        body_override=True,
    ),

    # The map from the rows to the generalized force and the two derivative
    # kernels with a runtime point of application (a per-sample table; null
    # selects the baked centres of mass). The JAX and torch operators of the
    # family (wrapper_body_gen.WW_SURFACE_MAPS) launch these three kernels.
    "world_wrench_jacobian": AbiSpec(
        "world_wrench_jacobian",
        gate_macro="GRID_HAS_WORLD_WRENCH_JACOBIAN", gate_form="ifdef",
        inputs=(("q", "const T*"), ("point", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="custom",
        launch_algo="GRID_ALGO_COUNT",
        pre_launch_check=True,
        out_copy="cudaMemcpy_d",
        out_size_expr="grid::NUM_VEL*6*grid::NUM_BODIES",
        surface_class="world_wrench",
        py_out_dims=('num_vel_ * 6 * num_bodies_',),
        out_layout=("colmajor", "num_vel_", "6 * num_bodies_"),
        py_surfaces=("numpy",),
        py_rc3_msg="world_wrench_jacobian not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild",
        body_override=True,
    ),

    "world_wrench_gradient_point": AbiSpec(
        "world_wrench_gradient_point",
        gate_macro="GRID_HAS_WORLD_WRENCH_JACOBIAN", gate_form="ifdef",
        inputs=(("q", "const T*"), ("xfrc", "const T*"), ("point", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="custom",
        launch_algo="GRID_ALGO_COUNT",
        pre_launch_check=True,
        out_copy="cudaMemcpy_d",
        out_size_expr="grid::NUM_VEL*grid::NUM_VEL",
        surface_class="world_wrench",
        py_out_dims=('num_vel_ * num_vel_',),
        out_layout=("colmajor", "num_vel_", "num_vel_"),
        py_surfaces=("numpy",),
        py_rc3_msg="world_wrench_gradient_point not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild",
        body_override=True,
    ),

    "world_wrench_hessian_point": AbiSpec(
        "world_wrench_hessian_point",
        gate_macro="GRID_HAS_WORLD_WRENCH_JACOBIAN", gate_form="ifdef",
        inputs=(("q", "const T*"), ("xfrc", "const T*"), ("point", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="custom",
        launch_algo="GRID_ALGO_COUNT",
        pre_launch_check=True,
        out_copy="cudaMemcpy_d",
        out_size_expr="grid::NUM_VEL*grid::NUM_VEL*grid::NUM_VEL",
        surface_class="world_wrench",
        py_out_dims=('num_vel_ * num_vel_ * num_vel_',),
        out_layout=("reshape", ("num_vel_", "num_vel_", "num_vel_")),
        py_surfaces=("numpy",),
        py_rc3_msg="world_wrench_hessian_point not built into this robot .so — add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild",
        body_override=True,
    ),

    # ── dynamics/derivatives half (agent-transcribed 2026-08-28) ──────

    "minv": AbiSpec(
        "minv",
        inputs=(("q", "const T*"), ("minv_out", "T*"), ("batch", "int")),
        template_shape="std5",
        pack_mode="q_q_null",     # pack_q_qd_u(q, /*qd=*/q, /*u=*/nullptr) — qd/u unused
        sig_mjx_macro="GRID_RBD_SIG_MJX_MINV",
        out_buffer="d_Minv", out_copy="cudaMemcpy_d", out_size_expr="grid::NUM_VEL*grid::NUM_VEL",
        cabi_direct=True,
        has_mjx_twin=True,
        # NOTE: no gravity param at all (unlike crba, which accepts-but-ignores one).
        py_out_dims=('num_vel_', 'num_vel_'),
        out_layout=("minv",),
        py_rc3_msg="minv not built into this robot .so — add 'minv' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='minv_mujoco unavailable: this .so has no mjx Minv kernel (only floating-base robots export grid_rbd_minv_mujoco)',
    ),

    "forward_dynamics": AbiSpec(
        "forward_dynamics",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("u", "const T*"),
                ("qdd_out", "T*"), ("batch", "int"), ("gravity", "T"),
                ("f_ext", "const T*")),
        pack_mode="q_qd_u",
        f_ext_mode="optional",
        takes_gravity=True,
        sig_mjx_macro="GRID_RBD_SIG_MJX_FORWARD_DYNAMICS",
        template_shape="so4",
        out_buffer="h_qdd", out_copy="memcpy_h", out_size_expr="grid::NUM_VEL", out_pitch_expr="grid::NUM_JOINTS",
        has_mjx_twin=True,
        mjx_rejects_f_ext=True,
        # Twin note (no field): _mujoco path only valid for null f_ext (kernel does
        # not reframe f_ext); enforced by the python dispatch, NOT by a return-4 here.
        py_out_dims=('num_vel_',),
        out_layout="flat",
        py_rc3_msg="forward_dynamics not built into this robot .so — add 'forward_dynamics' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='forward_dynamics_mujoco unavailable: floating-base .so only',
    ),

    "forward_dynamics_armature_gradient": AbiSpec(
        "forward_dynamics_armature_gradient",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("u", "const T*"),
                ("out", "T*"), ("batch", "int"), ("gravity", "T"),
                ("f_ext", "const T*")),
        pack_mode="q_qd_u", f_ext_mode="optional", takes_gravity=True,
        launch_algo="GRID_ALGO_COUNT", template_shape="so4",
        sig_mjx_macro="GRID_RBD_SIG_MJX_FORWARD_DYNAMICS_ARMATURE_GRADIENT",
        out_buffer="h_dqdd_da", out_copy="memcpy_h",
        out_size_expr="grid::NUM_VEL * grid::NUM_ARMATURE_PARAMS",
        py_out_dims=('num_vel_', 'num_armature_params_'),
        out_layout=("reshape", ("num_vel_", "num_armature_params_")),
        kernel_args=SIGNATURES["forward_dynamics_armature_gradient"][0].roles,
        jax_buffer_inputs=("q", "qd", "u", "f_ext"),
        py_rc3_msg="forward_dynamics_armature_gradient requires its algorithm_list entry",
    ),

    "aba": AbiSpec(
        "aba",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("u", "const T*"),
                ("qdd_out", "T*"), ("batch", "int"), ("gravity", "T"),
                ("f_ext", "const T*")),
        pack_mode="q_qd_u",
        f_ext_mode="optional",
        takes_gravity=True,
        sig_mjx_macro="GRID_RBD_SIG_MJX_ABA",
        template_shape="so4",
        out_buffer="h_qdd", out_copy="memcpy_h", out_size_expr="grid::NUM_VEL", out_pitch_expr="grid::NUM_JOINTS",
        has_mjx_twin=True,
        mjx_rejects_f_ext=True,
        py_out_dims=('num_vel_',),
        out_layout="flat",
        py_rc3_msg="aba not built into this robot .so — add 'aba' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='aba_mujoco unavailable: floating-base .so only',
    ),

    "inverse_dynamics_gradient": AbiSpec(
        "inverse_dynamics_gradient",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("qdd_opt", "const T*"),
                ("dc_du_out", "T*"), ("batch", "int"), ("gravity", "T"),
                ("f_ext", "const T*")),
        pack_mode="q_qd_null",
        qdd_route="flag_fork",    # USE_QDD_FLAG=true/false launch fork on qdd_opt
        f_ext_mode="optional",
        takes_gravity=True,
        sig_mjx_macro="GRID_RBD_SIG_MJX_INVERSE_DYNAMICS_GRADIENT",
        template_shape="qdd6",
        out_buffer="d_dc_du", out_copy="cudaMemcpy_d",
        out_size_expr="2*grid::NUM_VEL*grid::NUM_VEL",  # code: (size_t)batch * 2 * nv * nv * sizeof(T)
        cabi_direct=True, py_out_param=True,
        has_mjx_twin=True,
        mjx_rejects_f_ext=True, mjx_requires_qdd=True,
        py_out_dims=('num_vel_', '2 * num_vel_'),
        out_layout=("grad_concat",),
        py_rc3_msg="inverse_dynamics_gradient not built into this robot .so — add 'inverse_dynamics_gradient' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='inverse_dynamics_gradient_mujoco unavailable: floating-base .so only',
    ),

    "forward_dynamics_gradient": AbiSpec(
        "forward_dynamics_gradient",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("u", "const T*"),
                ("df_du_out", "T*"), ("batch", "int"), ("gravity", "T"),
                ("f_ext", "const T*")),
        pack_mode="q_qd_u",
        # host template hard-codes USE_QDD_MINV_FLAG=false in BOTH forks; no qdd
        # input at all -> qdd_route="none".
        f_ext_mode="optional",
        takes_gravity=True,
        sig_mjx_macro="GRID_RBD_SIG_MJX_FORWARD_DYNAMICS_GRADIENT",
        template_shape="fdgrad5",
        out_buffer="d_df_du", out_copy="cudaMemcpy_d", out_size_expr="2*grid::NUM_VEL*grid::NUM_VEL",
        cabi_direct=True, py_out_param=True,
        has_mjx_twin=True,
        mjx_rejects_f_ext=True,
        py_out_dims=('num_vel_', '2 * num_vel_'),
        out_layout=("grad_concat",),
        py_rc3_msg="forward_dynamics_gradient not built into this robot .so — add 'forward_dynamics_gradient' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='forward_dynamics_gradient_mujoco unavailable: floating-base .so only',
    ),

    "idsva_so": AbiSpec(
        "idsva_so",
        cabi_direct=True,
        inputs=(("q", "const T*"), ("qd", "const T*"), ("qdd", "const T*"),
                ("out", "T*"), ("batch", "int"), ("gravity", "T"), ("f_ext", "const T*")),
        pack_mode="qdd_u_slot",   # pack_q_qd_u(q, qd, qdd): kernel reads s_qdd from u-slot
        qdd_route="u_slot",       # qdd is REQUIRED positional (no null fork, no return-4)
        takes_gravity=True, f_ext_mode="optional", mjx_rejects_f_ext=True,
        sig_mjx_macro="GRID_RBD_SIG_MJX_IDSVA_SO",
        template_shape="so4",
        out_buffer="h_idsva_so", out_copy="memcpy_h",
        out_size_expr="grid::SECOND_ORDER_TENSOR_SIZE",
        py_out_param=True,
        has_mjx_twin=True, mjx_post_launch_check=True,
        # VOCAB GAP (no field): the MJX TWIN ONLY has the post-launch
        # `cudaGetLastError() -> return 200+e` check (register-heavy kernel,
        # pre_launch_check stays False.
        py_out_dims=('second_order_tensor_size',),
        out_layout=("so_slabs",),
        py_rc3_msg="idsva_so not built into this robot .so — add 'idsva_so_body_frame' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='idsva_so_mujoco unavailable: floating-base .so only',
    ),

    "fdsva_so": AbiSpec(
        "fdsva_so",
        cabi_direct=True,
        inputs=(("q", "const T*"), ("qd", "const T*"), ("u", "const T*"),
                ("out", "T*"), ("batch", "int"), ("gravity", "T"), ("f_ext", "const T*")),
        pack_mode="q_qd_u",
        takes_gravity=True, f_ext_mode="optional", mjx_rejects_f_ext=True,
        sig_mjx_macro="GRID_RBD_SIG_MJX_FDSVA_SO",
        template_shape="so4",
        out_buffer="h_df2", out_copy="memcpy_h",
        out_size_expr="grid::SECOND_ORDER_TENSOR_SIZE",
        py_out_param=True,
        has_mjx_twin=True, mjx_post_launch_check=True,
        # VOCAB GAP (no field): mjx-twin-only 200+ post-launch check
        # (wrapper_template.cu:1601-1602); pin body has none.
        py_out_dims=('second_order_tensor_size',),
        out_layout=("so_slabs",),
        py_rc3_msg="fdsva_so not built into this robot .so — add 'fdsva_so' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='fdsva_so_mujoco unavailable: floating-base .so only',
    ),

    "inverse_dynamics_regressor": AbiSpec(
        "inverse_dynamics_regressor",
        cabi_direct=True,
        inputs=(("q", "const T*"), ("qd", "const T*"), ("qdd", "const T*"),
                ("out", "T*"), ("batch", "int"), ("gravity", "T")),
        pack_mode="qdd_u_slot",   # qdd rides the u-slot (like idsva_so)
        qdd_route="u_slot",
        takes_gravity=True,
        out_buffer="h_Y", out_copy="memcpy_h",
        out_size_expr="grid::NUM_VEL * 10 * grid::NUM_BODIES",
        has_mjx_twin=True, mjx_omits_tier=True, mjx_post_launch_check=True,  # twin: <T,false,GRID_DATA_ALL,true>, no TIER
        # No GRID_RBD_SIG_MJX_* fork in either body (sig_mjx_macro=None).
        # VOCAB GAP (no field): mjx-twin-only 200+ post-launch check
        # (wrapper_template.cu:1544-1545).
        py_out_dims=('num_vel_ * 10 * num_bodies_',),
        out_layout=("reshape", ("num_vel_", "10*num_bodies_")),
        py_rc3_msg="inverse_dynamics_regressor not built into this robot .so — add 'inverse_dynamics_regressor' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='inverse_dynamics_regressor_mujoco unavailable: floating-base .so only',
    ),

    "integrator_gradient": AbiSpec(
        "integrator_gradient",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("u", "const T*"),
                ("dAB_out", "T*"), ("batch", "int"), ("f_ext", "const T*"), ("gravity", "T"),
                ("dt", "T"), ("it", "int")),
        pack_mode="q_qd_u",
        takes_gravity=True, f_ext_mode="optional", mjx_rejects_f_ext=True,
        takes_dt_it=True, it_dispatch="FULL",   # GRID_RBD_IT_DISPATCH cases 0-5
                                  # (no TIER, no SIG_MJX fork — UNLIKE the integrator's
                                  # launcher, which passes TIER and forks on
                                  # GRID_RBD_SIG_MJX_INTEGRATOR)
        pre_launch_check=True,    # { cudaGetLastError() -> return 200+e } after dispatch
        out_buffer="h_dAB", out_copy="memcpy_h",
        out_size_expr="(2 * grid::NUM_VEL) * (3 * grid::NUM_VEL)",
        has_mjx_twin=True,
        mjx_it_dispatch="HESSIAN",  # twin dispatches GRID_RBD_IT_DISPATCH_HESSIAN
                                    # (EULER / SEMI_IMPLICIT_EULER only)
        # Twin host helper launch_integrator_grad_host_mujoco DOES pass TIER +
        # MUJOCO_OUTPUT=true (mjx_omits_tier=False).
        py_out_dims=('2 * num_vel_ * 3 * num_vel_',),
        out_layout=("colmajor_whole", ("2*num_vel_", "3*num_vel_")),
        py_rc3_msg="integrator_gradient not built into this robot .so — add 'integrator_gradient' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='integrator_gradient_mujoco unavailable: floating-base .so only',
    ),

    "kinetic_energy_regressor": AbiSpec(
        "kinetic_energy_regressor",
        cabi_direct=True,
        inputs=(("q", "const T*"), ("qd", "const T*"), ("out", "T*"),
                ("batch", "int")),
        pack_mode="q_qd_null",
        out_buffer="h_ke_regressor", out_copy="memcpy_h",
        out_size_expr="10*grid::NUM_BODIES",
        has_mjx_twin=True, mjx_omits_tier=True,
        py_out_dims=('10 * num_bodies_',),
        out_layout="flat",
        py_twin_guard='kinetic_energy_regressor_mujoco unavailable: floating-base .so only (re-register with force_rebuild=True)',
    ),

    "potential_energy_regressor": AbiSpec(
        "potential_energy_regressor",
        cabi_direct=True,
        inputs=(("q", "const T*"), ("out", "T*"), ("batch", "int"),
                ("gravity", "T")),
        pack_mode="pack_q",       # COMPRESSED input layout (h_q / d_q), like com
        takes_gravity=True,
        out_buffer="h_pe_regressor", out_copy="memcpy_h",
        out_size_expr="10*grid::NUM_BODIES",
        has_mjx_twin=True, mjx_omits_tier=True,
        py_out_dims=('10 * num_bodies_',),
        out_layout="flat",
        py_twin_guard='potential_energy_regressor_mujoco unavailable: floating-base .so only (re-register with force_rebuild=True)',
    ),

    "energy": AbiSpec(
        "energy",
        cabi_direct=True,
        gate_form="ifdef",        # `#ifdef GRID_HAS_ENERGY` (macro is the default name)
        not_built_msg="reduced",  # "not generated for this robot (reduced codegen profile)"
        inputs=(("q", "const T*"), ("qd", "const T*"), ("out", "T*"),
                ("batch", "int"), ("gravity", "T")),
        pack_mode="q_qd_null",
        takes_gravity=True,
        out_buffer="h_energy", out_copy="memcpy_h", out_size_expr="3",
        has_mjx_twin=True,
        # VOCAB GAP (no field): INVERTED tier asymmetry — the pin host call omits
        # TIER but the MJX TWIN PASSES it (wrapper_template.cu:1743-1745).
        # mjx_omits_tier=False is literally true of the twin, but no field records
        # that the twin ADDS a tier the main body lacks.
        # Also: the rc=3 stub voids only (q, qd, out, batch) — gravity un-voided.
        py_out_dims=('3',),
        out_layout="flat",
        py_rc3_msg='energy not available for this robot: it is not generated for mimic robots (the per-body Jacobian fold is not yet mimic-reduced)',
        py_twin_guard='energy_mujoco unavailable: floating-base .so with energy only (re-register with force_rebuild=True)',
    ),

    # ── kinematics/centroidal/runtime half (agent-transcribed 2026-08-28) ─

    # ── EE pose family (baked targets; macro callee + SIG_MJX signature fork) ──
    "end_effector_pose": AbiSpec(
        "end_effector_pose",
        grid_symbol="grid::GRID_RBD_EE_POSE_FN",              # [D7] macro callee
        sig_mjx_macro="GRID_RBD_SIG_MJX_EE_POSE",
        template_shape="std5",
        inputs=(("q", "const T*"), ("ee_out", "T*"), ("batch", "int")),
        pack_mode="q_q_null",
        out_buffer="h_end_effector_pose", out_copy="memcpy_h",
        out_size_expr="6*GRID_RBD_NUM_EES",
        has_mjx_twin=True,                                     # twin keeps explicit TIER
        py_out_dims=('6 * num_ees_',),
        out_layout="flat",
        py_rc3_msg="end_effector_pose not built into this robot .so — add 'end_effector_pose' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='end_effector_pose_mujoco unavailable: floating-base .so only',
    ),
    "end_effector_pose_gradient": AbiSpec(
        "end_effector_pose_gradient",
        grid_symbol="grid::GRID_RBD_EE_POSE_GRADIENT_FN",     # [D7]
        sig_mjx_macro="GRID_RBD_SIG_MJX_EE_POSE_GRADIENT",
        template_shape="std5",
        inputs=(("q", "const T*"), ("dee_out", "T*"), ("batch", "int")),
        pack_mode="q_q_null",
        out_buffer="h_end_effector_pose_gradient", out_copy="memcpy_h",
        out_size_expr="6*GRID_RBD_NUM_EES*grid::NUM_VEL",
        has_mjx_twin=True,
        py_out_dims=('6 * num_ees_', 'num_vel_'),
        out_layout=("ee_grad",),
        py_rc3_msg="end_effector_pose_gradient not built into this robot .so — add 'end_effector_pose_gradient' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='end_effector_pose_gradient_mujoco unavailable: floating-base .so only',
    ),
    "end_effector_pose_hessian": AbiSpec(
        "end_effector_pose_hessian",
        grid_symbol="grid::GRID_RBD_EE_POSE_HESSIAN_FN",      # [D7]
        sig_mjx_macro="GRID_RBD_SIG_MJX_EE_POSE_HESSIAN",
        template_shape="std5",
        inputs=(("q", "const T*"), ("d2ee_out", "T*"), ("batch", "int")),
        pack_mode="q_q_null",
        out_buffer="h_end_effector_pose_hessian", out_copy="memcpy_h",
        out_size_expr="6*GRID_RBD_NUM_EES*grid::NUM_VEL*grid::NUM_VEL",
        has_mjx_twin=True,
        py_out_dims=('6 * num_ees_', 'num_vel_', 'num_vel_'),
        out_layout=("reshape", ("6*num_ees_", "num_vel_", "num_vel_")),
        py_rc3_msg="end_effector_pose_hessian not built into this robot .so — add 'end_effector_pose_hessian' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='end_effector_pose_hessian_mujoco unavailable: floating-base .so only',
    ),

    # ── batched FK (no registry row yet — flagged in the report) ──────────────
    "fk_batched": AbiSpec(
        "fk_batched",
        grid_symbol="grid::ee_pose_fk_batched",
        gate_form="ifdef",                                     # #ifdef GRID_HAS_FK_BATCHED
        not_built_msg="not supported for this robot (floating-base / spherical; mimic supported since 2026-08-01)",  # [D1]
        inputs=(("q", "const T*"), ("pose7_out", "T*"),
                ("batch", "int"), ("use_warp", "int")),
        pack_mode="custom",                                    # cudaMemcpy q -> static d_q_fk (stride NUM_POS)
        launch_algo="GRID_ALGO_COUNT",
        out_buffer="d_pose7",                                  # [D4] static scratch, not gridData
        out_copy="cudaMemcpy_d",
        out_size_expr="7",
        body_override=True,   # static cudaMalloc scratch + use_warp template fork
                              # (USE_WARP=true clamps threads.x to >=32) + no g_data launch shape
        py_out_dims=('7',),
        out_layout="flat",
        py_surfaces=("numpy",),
        py_rc3_msg='fk_batched: not supported for this robot (floating-base / mimic)',
    ),

    # ── frame_jacobian family (opt-in codegen; runtime frame trailing args) ───
    "frame_jacobian": AbiSpec(
        "frame_jacobian",
        gate_form="ifdef",                                     # #ifdef GRID_HAS_FRAME_JACOBIAN
        not_built_msg="not generated for this .so",            # [D1]
        inputs=(("q", "const T*"), ("out", "T*"), ("batch", "int"),
                ("target_jid", "int"), ("reference_frame", "int")),
        pack_mode="q_q_null",
        trailing_runtime_args=("target_jid", "reference_frame"),
        out_buffer="h_frame_jacobian", out_copy="memcpy_h",
        out_size_expr="6*grid::NUM_VEL",
        has_mjx_twin=True, mjx_omits_tier=True,  # [D6] nested twin block
        py_out_dims=('6 * num_vel_',),
        out_layout=("colmajor", ("6", "num_vel_")),
        py_rc3_msg="frame_jacobian not built into this robot .so — add 'frame_jacobian' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='frame_jacobian_mujoco unavailable: floating-base .so with frame_jacobian only',
    ),
    "frame_jacobian_dot": AbiSpec(
        "frame_jacobian_dot",
        gate_form="ifdef",                                     # #ifdef GRID_HAS_FRAME_JACOBIAN_DOT
        not_built_msg="bare",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("out", "T*"),
                ("batch", "int"), ("target_jid", "int"), ("reference_frame", "int")),
        pack_mode="q_qd_null",
        trailing_runtime_args=("target_jid", "reference_frame"),
        out_buffer="h_frame_jacobian_dot", out_copy="memcpy_h",
        out_size_expr="6*grid::NUM_VEL",
        has_mjx_twin=True, mjx_omits_tier=True,  # [D6] inner #ifdef in FJ twin block
        py_out_dims=('6 * num_vel_',),
        out_layout=("colmajor", ("6", "num_vel_")),
        py_rc3_msg="frame_jacobian_dot not built into this robot .so — add 'frame_jacobian_dot' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='frame_jacobian_dot_mujoco unavailable: floating-base .so with frame_jacobian only',
    ),
    "osc_inertia": AbiSpec(
        "osc_inertia",
        gate_form="ifdef",                                     # #ifdef GRID_HAS_OSC_INERTIA
        not_built_msg="bare",
        inputs=(("q", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="q_q_null",
        out_buffer="h_osc_inertia", out_copy="memcpy_h",
        out_size_expr="36",
        has_mjx_twin=True, mjx_omits_tier=True,  # frame bakes at codegen; no trailing args
        py_out_dims=('36',),
        out_layout=("reshape", ("6", "6")),
        py_rc3_msg="osc_inertia not built into this robot .so — add 'osc_inertia' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='osc_inertia_mujoco unavailable: floating-base .so with frame_jacobian only',
    ),
    # Item C (2026-11-03): frame twist J qd and frame acceleration J qdd + Jdot qd
    # on the frame_jacobian inners; 6 entries per item ([linear; angular]) in the
    # runtime reference frame. The acceleration packs qdd into the u slot.
    "frame_velocity": AbiSpec(
        "frame_velocity",
        gate_form="ifdef",                                     # #ifdef GRID_HAS_FRAME_VELOCITY
        not_built_msg="bare",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("out", "T*"),
                ("batch", "int"), ("target_jid", "int"), ("reference_frame", "int")),
        pack_mode="q_qd_null",
        trailing_runtime_args=("target_jid", "reference_frame"),
        out_buffer="h_frame_velocity", out_copy="memcpy_h",
        out_size_expr="6",
        has_mjx_twin=True, mjx_omits_tier=True,  # [D6] inner #ifdef in FJ twin block
        py_out_dims=('6',),
        out_layout="flat",
        py_rc3_msg="frame_velocity not built into this robot .so — add 'frame_velocity' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='frame_velocity_mujoco unavailable: floating-base .so with frame_jacobian only',
    ),
    "frame_acceleration": AbiSpec(
        "frame_acceleration",
        gate_form="ifdef",                                     # #ifdef GRID_HAS_FRAME_ACCELERATION
        not_built_msg="bare",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("qdd", "const T*"), ("out", "T*"),
                ("batch", "int"), ("target_jid", "int"), ("reference_frame", "int")),
        pack_mode="qdd_u_slot",   # qdd rides the u slot (like inverse_dynamics_regressor)
        qdd_route="u_slot",
        trailing_runtime_args=("target_jid", "reference_frame"),
        out_buffer="h_frame_acceleration", out_copy="memcpy_h",
        out_size_expr="6",
        has_mjx_twin=True, mjx_omits_tier=True,
        py_out_dims=('6',),
        out_layout="flat",
        py_rc3_msg="frame_acceleration not built into this robot .so — add 'frame_acceleration' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='frame_acceleration_mujoco unavailable: floating-base .so with frame_jacobian only',
    ),
    # Item C derivatives: [dv/dq | dv/dqd] (6 x 2 NV) and [da/dq | da/dqd | da/dqdd]
    # (6 x 3 NV), column-major, in the runtime reference frame.
    "frame_velocity_gradient": AbiSpec(
        "frame_velocity_gradient",
        gate_form="ifdef",                                     # #ifdef GRID_HAS_FRAME_VELOCITY_GRADIENT
        not_built_msg="bare",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("out", "T*"),
                ("batch", "int"), ("target_jid", "int"), ("reference_frame", "int")),
        pack_mode="q_qd_null",
        trailing_runtime_args=("target_jid", "reference_frame"),
        out_buffer="h_frame_velocity_gradient", out_copy="memcpy_h",
        out_size_expr="12*grid::NUM_VEL",
        has_mjx_twin=True, mjx_omits_tier=True,
        py_out_dims=('12 * num_vel_',),
        out_layout=("colmajor", ("6", "2*num_vel_")),
        py_rc3_msg="frame_velocity_gradient not built into this robot .so — add 'frame_velocity_gradient' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='frame_velocity_gradient_mujoco unavailable: floating-base .so with frame_jacobian only',
    ),
    "frame_acceleration_gradient": AbiSpec(
        "frame_acceleration_gradient",
        gate_form="ifdef",                                     # #ifdef GRID_HAS_FRAME_ACCELERATION_GRADIENT
        not_built_msg="bare",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("qdd", "const T*"), ("out", "T*"),
                ("batch", "int"), ("target_jid", "int"), ("reference_frame", "int")),
        pack_mode="qdd_u_slot",
        qdd_route="u_slot",
        trailing_runtime_args=("target_jid", "reference_frame"),
        out_buffer="h_frame_acceleration_gradient", out_copy="memcpy_h",
        out_size_expr="18*grid::NUM_VEL",
        has_mjx_twin=True, mjx_omits_tier=True,
        py_out_dims=('18 * num_vel_',),
        out_layout=("colmajor", ("6", "3*num_vel_")),
        py_rc3_msg="frame_acceleration_gradient not built into this robot .so — add 'frame_acceleration_gradient' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='frame_acceleration_gradient_mujoco unavailable: floating-base .so with frame_jacobian only',
    ),

    # ── RNEA-derived centroidal/bias quantities ───────────────────────────────
    "generalized_gravity": AbiSpec(
        "generalized_gravity",
        # #if GRID_HAS_GENERALIZED_GRAVITY (value-test form, defaults)
        inputs=(("q", "const T*"), ("out", "T*"), ("batch", "int"), ("gravity", "T")),
        pack_mode="q_q_null",                                  # qd unused (zeroed internally)
        takes_gravity=True,
        out_buffer="h_c", out_copy="memcpy_h",
        out_size_expr="grid::NUM_VEL",
        has_mjx_twin=True, mjx_omits_tier=True,  # twin <T,false,GRID_DATA_ALL,true>, no tier
        py_out_dims=('num_vel_',),
        out_layout="flat",
        py_twin_guard='generalized_gravity_mujoco unavailable: floating-base .so only',
    ),
    "nonlinear_effects": AbiSpec(
        "nonlinear_effects",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("out", "T*"),
                ("batch", "int"), ("gravity", "T"), ("f_ext", "const T*")),
        pack_mode="q_qd_null",
        takes_gravity=True, f_ext_mode="optional", mjx_rejects_f_ext=True,
        out_buffer="h_c", out_copy="memcpy_h",
        out_size_expr="grid::NUM_VEL",
        has_mjx_twin=True, mjx_omits_tier=True,
        py_out_dims=('num_vel_',),
        out_layout="flat",
        py_twin_guard='nonlinear_effects_mujoco unavailable: floating-base .so only',
    ),
    "coriolis_matrix": AbiSpec(
        "coriolis_matrix",
        cabi_direct=True,
        inputs=(("q", "const T*"), ("qd", "const T*"), ("out", "T*"),
                ("batch", "int")),
        pack_mode="q_qd_null",
        out_buffer="h_coriolis", out_copy="memcpy_h",
        out_size_expr="grid::NUM_VEL*grid::NUM_VEL",
        has_mjx_twin=True, mjx_omits_tier=True,
        py_out_dims=('num_vel_ * num_vel_',),
        out_layout=("reshape", ("num_vel_", "num_vel_")),
        py_twin_guard='coriolis_matrix_mujoco unavailable: floating-base .so only',
    ),

    # ── centroidal (compressed pack_q on com/dccrba; clamped launches) ────────
    "com": AbiSpec(
        "com",
        cabi_direct=True,
        gate_form="ifdef",                                     # #ifdef GRID_HAS_COM
        not_built_msg="reduced",
        inputs=(("q", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="pack_q",                                    # compressed h_q layout
        out_buffer="h_com", out_copy="memcpy_h",
        out_size_expr="(3 + 3 * grid::NUM_VEL)",
        has_mjx_twin=True,
        py_out_dims=('3 + 3 * num_vel_',),
        out_layout=("vec_then_colmajor", "3", ("3", "num_vel_")),
        py_rc3_msg='com not available for this robot: it is not generated for mimic robots (the per-body Jacobian fold is not yet mimic-reduced)',
        py_twin_guard='com_mujoco unavailable: floating-base .so with com only (re-register with force_rebuild=True)',
    ),
    "ccrba": AbiSpec(
        "ccrba",
        cabi_direct=True,
        gate_form="ifdef",                                     # #ifdef GRID_HAS_CCRBA
        not_built_msg="reduced",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="q_qd_null",
        clamp_kernel="grid::ccrba_kernel<T>",                  # pin only [D3]
        out_buffer="h_ccrba", out_copy="memcpy_h",
        out_size_expr="(6 * grid::NUM_VEL + 6)",
        has_mjx_twin=True,
        py_out_dims=('6 * num_vel_ + 6',),
        out_layout=("colmajor_then_vec", ("6", "num_vel_"), "6"),
        py_rc3_msg='ccrba not available for this robot: it is not generated for mimic robots (the per-body Jacobian fold is not yet mimic-reduced)',
        py_twin_guard='ccrba_mujoco unavailable: floating-base .so with ccrba only (re-register with force_rebuild=True)',
    ),
    "dccrba": AbiSpec(
        "dccrba",
        cabi_direct=True,
        gate_form="ifdef",                                     # #ifdef GRID_HAS_DCCRBA
        not_built_msg="reduced",
        inputs=(("q", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="pack_q",                                    # compressed h_q layout
        clamp_kernel="grid::dccrba_kernel<T>",                 # pin only [D3]
        out_buffer="h_dccrba", out_copy="memcpy_h",
        out_size_expr="6*grid::NUM_VEL*grid::NUM_VEL",
        has_mjx_twin=True, mjx_omits_tier=True,
        py_out_dims=('6 * num_vel_ * num_vel_',),
        out_layout=("dccrba",),
        py_rc3_msg='dccrba not generated for this robot .so (reduced codegen profile or missing centroidal family) — add \'dccrba\' to algorithm_list in register_robot() and rebuild',
        py_twin_guard='dccrba_mujoco unavailable: floating-base .so only',
    ),
    "cmm_time_variation": AbiSpec(
        "cmm_time_variation",
        cabi_direct=True,
        gate_form="ifdef",                                     # #ifdef GRID_HAS_CMM_TIME_VARIATION
        not_built_msg="not generated for this robot (mimic)",  # [D1]
        inputs=(("q", "const T*"), ("qd", "const T*"), ("out", "T*"), ("batch", "int")),
        pack_mode="q_qd_null",
        clamp_kernel="grid::cmm_time_variation_kernel<T>",     # pin only [D3]
        out_buffer="h_cmm_time_variation", out_copy="memcpy_h",
        out_size_expr="6*grid::NUM_VEL",
        has_mjx_twin=True, mjx_omits_tier=True,
        py_out_dims=('6 * num_vel_',),
        out_layout=("colmajor", ("6", "num_vel_")),
        py_rc3_msg='cmm_time_variation not available for this robot: it is not generated for mimic robots (the per-body Jacobian fold is not yet mimic-reduced)',
        py_twin_guard='cmm_time_variation_mujoco unavailable: floating-base .so only',
    ),

    # ── runtime-target EE pose (Xtool staging → body_override [D5]) ───────────
    "end_effector_pose_runtime": AbiSpec(
        "end_effector_pose_runtime",
        gate_form="ifdef",                          # #ifdef GRID_HAS_END_EFFECTOR_POSE_RUNTIME
        not_built_msg="bare",
        inputs=(("q", "const T*"), ("out", "T*"), ("batch", "int"),
                ("target_jid", "int"), ("offset", "const T*")),
        pack_mode="q_q_null",                                  # qd/u unused
        trailing_runtime_args=("target_jid",),                 # offset goes via device staging, not the call
        launch_algo="GRID_ALGO_COUNT",                         # untuned
        out_buffer="h_eePose", out_copy="memcpy_h",
        out_size_expr="6",
        has_mjx_twin=True, mjx_omits_tier=True,  # [D6] twin nested in #ifdef GRID_RBD_WITH_MUJOCO, own #ifdef+stub inside
        # Xtool staging (16-float identity/copy + cudaMemcpy->d_eepose_runtime_offset,
        # rc=101) is emitted by the XTOOL_STAGING feature in wrapper_body_gen.py.
        py_out_dims=('6',),
        out_layout="flat",
        py_rc3_msg="end_effector_pose_runtime not built into this robot .so — add 'end_effector_pose_runtime' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='end_effector_pose_runtime_mujoco unavailable: floating-base .so only',
    ),
    "end_effector_pose_gradient_runtime": AbiSpec(
        "end_effector_pose_gradient_runtime",
        gate_form="ifdef",                 # #ifdef GRID_HAS_END_EFFECTOR_POSE_GRADIENT_RUNTIME
        not_built_msg="bare",
        inputs=(("q", "const T*"), ("out", "T*"), ("batch", "int"),
                ("target_jid", "int"), ("offset", "const T*")),
        pack_mode="q_q_null",
        trailing_runtime_args=("target_jid",),
        launch_algo="GRID_ALGO_COUNT",
        out_buffer="h_eePoseGrad", out_copy="memcpy_h",
        out_size_expr="6*grid::NUM_VEL",
        has_mjx_twin=True, mjx_omits_tier=True,
        # Same XTOOL_STAGING emission as the pose variant.
        py_out_dims=('6 * num_vel_',),
        out_layout=("colmajor", ("6", "num_vel_")),
        py_rc3_msg="end_effector_pose_gradient_runtime not built into this robot .so — add 'end_effector_pose_gradient_runtime' to algorithm_list in register_robot() and rebuild",
        py_twin_guard='end_effector_pose_gradient_runtime_mujoco unavailable: floating-base .so only',
    ),

    # ── non-"cabi" rows (wave-2 item 5, 2026-09-09): python-surface metadata
    # for the hand-written plant section, the FFI-only param gradient, and the
    # two surface-less kernels — referee checks branch on surface_class. ──────

    "forward_dynamics_parameter_gradient": AbiSpec(
        "forward_dynamics_parameter_gradient",
        surface_class="ffi_only",             # no C-ABI body: jax FFI handler
                                              # + torch op only (sysID ∂qdd/∂π)
        # A1 2026-09-11: real inputs/out for the surface emitters — the row is
        # spelled as the C-ABI body WOULD be (tensors, out slot, batch,
        # gravity) so torch_tensor_args/jax_buffer_inputs_for derive uniformly;
        # the referee validates against the jax handler + torch op instead of
        # a (nonexistent) extern "C" signature.
        inputs=(("q", "const T*"), ("qd", "const T*"), ("u", "const T*"),
                ("dqdd_dpi_out", "T*"), ("batch", "int"), ("gravity", "T"), ("f_ext", "const T*")),
        takes_gravity=True, f_ext_mode="optional",
        out_buffer="d_dqdd_dpi", out_copy="cudaMemcpy_d",
        out_size_expr="grid::NUM_VEL * 10 * grid::NUM_BODIES",
        py_out_dims=('num_vel_', '10 * num_bodies_'),
        out_layout=("reshape", ("num_vel_", "10*num_bodies_")),
        py_surfaces=("jax", "torch"),
        py_rc3_msg="forward_dynamics_parameter_gradient not built into this robot .so — add 'forward_dynamics_parameter_gradient' to algorithm_list in register_robot() and rebuild",
    ),
    "f_ext_gradient": AbiSpec(
        "f_ext_gradient",
        surface_class="kernel_only",          # grid.cuh kernel + registry +
        py_surfaces=(),                       # ceiling entry; NO binding yet
    ),
    "f_ext_gradient_dq": AbiSpec(
        "f_ext_gradient_dq",
        surface_class="kernel_only",
        py_surfaces=(),
    ),
    "plant_step": AbiSpec(
        "plant_step",
        surface_class="plant",
        gate_macro="GRID_PLANT_HAS_STEP", gate_form="ifdef",
        py_vmap_ok=False,                # extern "C" grid_plant_step —
                                              # hand-written PlantBuffers body
        inputs=(("x", "const T*"), ("u", "const T*"), ("x_kp1", "T*"),
                ("batch", "int"), ("f_ext", "const T*"), ("gravity", "float"), ("dt", "float"),
                ("it", "int")),
        f_ext_mode="optional", mjx_rejects_f_ext=True, takes_gravity=True, takes_dt_it=True,
        has_mjx_twin=True,
        py_out_dims=('num_joints_ + num_vel_',),
        out_layout="flat",
    ),
    "plant_step_gradient": AbiSpec(
        "plant_step_gradient",
        surface_class="plant",
        gate_macro="GRID_PLANT_HAS_STEP_GRADIENT", gate_form="ifdef",
        py_vmap_ok=False,
        inputs=(("x", "const T*"), ("u", "const T*"), ("dAB", "T*"),
                ("batch", "int"), ("f_ext", "const T*"), ("gravity", "float"), ("dt", "float"),
                ("it", "int")),
        f_ext_mode="optional", mjx_rejects_f_ext=True, takes_gravity=True, takes_dt_it=True,
        has_mjx_twin=True,
        py_out_dims=('2 * num_vel_ * 3 * num_vel_',),
        out_layout=("colmajor_whole", ("2*num_vel_", "3*num_vel_")),
    ),
    "plant_step_hessian": AbiSpec(
        "plant_step_hessian",
        surface_class="plant",
        gate_macro="GRID_PLANT_HAS_STEP_HESSIAN", gate_form="ifdef",
        py_vmap_ok=False,
        inputs=(("x", "const T*"), ("u", "const T*"), ("d2AB", "T*"),
                ("batch", "int"), ("f_ext", "const T*"), ("gravity", "float"), ("dt", "float"),
                ("it", "int")),
        f_ext_mode="optional", mjx_rejects_f_ext=True, takes_gravity=True, takes_dt_it=True,
        has_mjx_twin=True,
        py_out_dims=('2 * num_vel_ * 3 * num_vel_ * 3 * num_vel_',),
        # row-major already (H is C-order) — reshape only, no transpose.
        out_layout=("reshape", ("2*num_vel_", "3*num_vel_", "3*num_vel_")),
        py_surfaces=("numpy",),               # jax/torch don't expose it yet
    ),

    # ── plant cost/barrier rows (Wave D, 2026-09-12) — transcription of the
    # hand-written PlantBuffers bodies (wrapper_template.cu; quadratic pair
    # shares plant_quadratic_cost_impl<STATE>, barriers share
    # plant_barrier_impl(which)). Bodies stay literal (body_override); the
    # rows drive the torch op-table emission + the referee (incl. the
    # GRID_PLANT_HAS_* gate coverage that was previously UNCHECKED).
    # M2 (2026-09-14): the GATED per-op jax/torch wrapper tails (plant_step,
    # plant_step_gradient, ee/com/momentum cost) are now EMITTED by
    # grid_codegen/wrapper_plant_gen.py (one table row per op, both
    # surfaces; drift referee test/test_wrapper_plant_block.py). The C-ABI
    # PlantBuffers bodies and the quadratic/barrier shared impls remain
    # hand-written — body_override still describes those. ─────────────────
    "plant_quadratic_state_cost": AbiSpec(
        "plant_quadratic_state_cost",
        surface_class="plant", py_vmap_ok=False,
        # ALWAYS emitted — deliberately NO GRID_PLANT_HAS_* gate.
        inputs=(("x", "const T*"), ("x_des", "const T*"), ("Q", "const T*"),
                ("out", "T*"), ("grad", "T*"), ("hess", "T*"), ("batch", "int")),
        has_mjx_twin=True,
        mjx_twin_symbol="grid_rbd_quadratic_state_cost_mujoco",
        plant_returns=(("out", ("1",)), ("grad", ("nx",)), ("hess", ("nx", "nx"))),
        body_override=True,
    ),
    "plant_quadratic_input_cost": AbiSpec(
        "plant_quadratic_input_cost",
        surface_class="plant", py_vmap_ok=False,
        inputs=(("u", "const T*"), ("u_des", "const T*"), ("R", "const T*"),
                ("out", "T*"), ("grad", "T*"), ("hess", "T*"), ("batch", "int")),
        # input cost is convention-invariant: NO mjx twin.
        plant_returns=(("out", ("1",)), ("grad", ("nv",)), ("hess", ("nv", "nv"))),
        body_override=True,
    ),
    "plant_joint_position_barrier": AbiSpec(
        "plant_joint_position_barrier",
        surface_class="plant", py_vmap_ok=False,
        inputs=(("var", "const T*"), ("lower", "const T*"), ("upper", "const T*"),
                ("mu", "float"), ("out", "T*"), ("grad", "T*"),
                ("hess_diag", "T*"), ("batch", "int")),
        plant_returns=(("out", ("1",)), ("grad", ("nq",)), ("hess_diag", ("nq",))),
        body_override=True,   # shared plant_barrier_impl(POSITION)
    ),
    "plant_joint_velocity_barrier": AbiSpec(
        "plant_joint_velocity_barrier",
        surface_class="plant", py_vmap_ok=False,
        inputs=(("var", "const T*"), ("lower", "const T*"), ("upper", "const T*"),
                ("mu", "float"), ("out", "T*"), ("grad", "T*"),
                ("hess_diag", "T*"), ("batch", "int")),
        plant_returns=(("out", ("1",)), ("grad", ("nv",)), ("hess_diag", ("nv",))),
        body_override=True,
    ),
    "plant_joint_torque_barrier": AbiSpec(
        "plant_joint_torque_barrier",
        surface_class="plant", py_vmap_ok=False,
        inputs=(("var", "const T*"), ("lower", "const T*"), ("upper", "const T*"),
                ("mu", "float"), ("out", "T*"), ("grad", "T*"),
                ("hess_diag", "T*"), ("batch", "int")),
        plant_returns=(("out", ("1",)), ("grad", ("nv",)), ("hess_diag", ("nv",))),
        body_override=True,
    ),
    "plant_ee_pos_cost": AbiSpec(
        "plant_ee_pos_cost",
        surface_class="plant", py_vmap_ok=False,
        gate_macro="GRID_PLANT_HAS_EE_COST", gate_form="ifdef",
        inputs=(("q", "const T*"), ("p_des", "const T*"), ("W", "const T*"),
                ("out", "T*"), ("grad", "T*"), ("hess", "T*"), ("batch", "int")),
        has_mjx_twin=True,
        mjx_twin_symbol="grid_rbd_ee_pos_cost_mujoco",
        plant_returns=(("out", ("1",)), ("grad", ("2nv",)), ("hess", ("2nv", "2nv"))),
        body_override=True,   # GN J^T W J; smem proxy = EE_POSE_GRADIENT bytes
    ),
    "plant_com_cost": AbiSpec(
        "plant_com_cost",
        surface_class="plant", py_vmap_ok=False,
        gate_macro="GRID_PLANT_HAS_COM_COST", gate_form="ifdef",
        inputs=(("q", "const T*"), ("p_des", "const T*"), ("W", "const T*"),
                ("out", "T*"), ("grad", "T*"), ("hess", "T*"), ("batch", "int")),
        has_mjx_twin=True,
        mjx_twin_symbol="grid_rbd_com_cost_mujoco",
        plant_returns=(("out", ("1",)), ("grad", ("2nv",)), ("hess", ("2nv", "2nv"))),
        body_override=True,   # smem proxy = COM bytes; clamp com_cost_kernel
    ),
    "plant_momentum_cost": AbiSpec(
        "plant_momentum_cost",
        surface_class="plant", py_vmap_ok=False,
        gate_macro="GRID_PLANT_HAS_MOMENTUM_COST", gate_form="ifdef",
        inputs=(("q", "const T*"), ("qd", "const T*"), ("h_des", "const T*"),
                ("W", "const T*"), ("out", "T*"), ("grad", "T*"),
                ("hess", "T*"), ("batch", "int")),
        has_mjx_twin=True,
        mjx_twin_symbol="grid_rbd_momentum_cost_mujoco",
        plant_returns=(("out", ("1",)), ("grad", ("2nv",)), ("hess", ("2nv", "2nv"))),
        body_override=True,   # h_des/W pack d_in_c halves; fused dccrba kernel: DCCRBA
                              # arena at dccrba's tier + shared workspace; clamp (register-heavy)
    ),
}

# ── transcription deviation notes (2026-08-28 agents) ──────────────────
#
# out_size_expr spelling follows the seed-row convention: the code's per-item
# element-count expression with whitespace around '*' collapsed (seed "crba"
# spells `nv * nv` as "nv*nv").
# AbiSpec transcription — kinematics/centroidal/runtime half of
# bindings/grid_rbd/wrapper_template.cu (P0 table-driven wrapper refactor).
#
# VOCABULARY DEVIATIONS (flagged, not force-fit — see final report):
#   [D1] not_built_msg: three stubs use phrasings outside the subset|reduced|bare
#        vocabulary; the literal comment text is stored instead:
#          - fk_batched  : "not supported for this robot (floating-base / spherical; mimic supported since 2026-08-01)"
#          - cmm_time_variation : "not generated for this robot (mimic)"
#          - frame_jacobian     : "not generated for this .so"   (no profile parenthetical)
#        Pure `return 3;` stubs with NO comment (frame_jacobian_dot, osc_inertia,
#        both runtime-EE fns) are recorded as "bare".
#   [D2] mjx ADDS tier (inverse of mjx_omits_tier, no field for it): the pin
#        launches of com/ccrba use plain grid::com<T>/grid::ccrba<T> (NO explicit
#        RESOURCE_TIER — template_shape="plain"), but their _mujoco twins DO
#        pass /*RESOURCE_TIER=*/grid::launch_cfg<GRID_ALGO_{COM,CCRBA}>::TIER
#        explicitly. mjx_omits_tier stays False everywhere in this half (no row
#        has pin-with-explicit-tier + twin-without).
#   [D3] clamp asymmetry (no field): ccrba/dccrba/cmm_time_variation clamp via
#        grid_clamp_threads_for(<kernel>, ...) in the PIN launch only; their
#        _mujoco twins launch with the UNclamped grid_rbd_launch_threads_n value.
#   [D4] fk_batched out_buffer "d_pose7" is a function-local static cudaMalloc
#        scratch, NOT a gridData member (field doc says gridData member);
#        likewise its input staging cudaMemcpy's into static d_q_fk. body_override.
#   [D5] runtime-EE offset staging: `offset` (16-float col-major SE(3) Xtool,
#        nullptr => identity) is staged host->device into
#        g_data->d_eepose_runtime_offset with rc=101 on cudaMemcpy failure —
#        no pack/trailing-arg vocabulary covers it, so both rows (and their
#        twins, which repeat the staging verbatim) are body_override=True with
#        the standard-shaped fields still filled faithfully.
#   [D6] twin gate forms vary and have no field: `#if defined(GRID_RBD_WITH_MUJOCO)
#        && GRID_HAS_X` (ee_pose family, generalized_gravity, nonlinear_effects,
#        coriolis_matrix), `#if defined(GRID_HAS_X) && defined(GRID_RBD_WITH_MUJOCO)`
#        (com, ccrba, dccrba, cmm), one nested block for the frame_jacobian family
#        (outer `#if defined(GRID_HAS_FRAME_JACOBIAN) && defined(GRID_RBD_WITH_MUJOCO)`,
#        inner #ifdef for _dot/osc), and the runtime-EE twins sit in a bare
#        `#ifdef GRID_RBD_WITH_MUJOCO` with the GRID_HAS_* #ifdef + rc=3 stub
#        INSIDE the twin body.
#   [D7] ee_pose family grid_symbol is a compile-time #define macro
#        (grid::GRID_RBD_EE_POSE*_FN, resolved by _compile.py from the generated
#        header) — allowed by the docstring ("may be a macro"), noted for P1.
# from grid_codegen.abi_specs import AbiSpec



# ── python-side out-dim expansion (H6-w2 item 6 / A2, 2026-09-09) ────────────
# py_out_dims holds VERBATIM C++ trailing-dim expressions; python consumers
# (handle.capabilities(), the coming jax/torch reshape collapse) expand them by
# token substitution. ONE table so the token set can't drift per consumer.
# `second_order_tensor_size` = the C++ SECOND_ORDER_TENSOR_SIZE constant
# (four rank-3 nv tensors: 4 * nv^3).

# The ONE spelling of the f_ext-under-mjx refusal (see AbiSpec.mjx_rejects_f_ext;
# raised by BaseDelegateMixin._refuse_mjx_f_ext on the jax/torch surfaces).
MJX_F_EXT_REFUSAL = (
    "mjx-convention {name} does not accept f_ext on the jax/torch surfaces: "
    "the mjx kernel twins do not reframe external wrenches yet, and dispatching "
    "them with f_ext would return silently wrong torques (found in the "
    "2026-09-09 layout audit). Use the numpy handle (which falls back to the "
    "validated pin-kernel + host-rotation path), or pass f_ext in pinocchio "
    "convention.")


def py_dim_tokens(nq: int, nv: int, nee: int, nb: int, na: int | None = None) -> dict[str, int]:
    """The substitution table for expanding an AbiSpec.py_out_dims entry."""
    return {
        "num_joints_": nq,
        "num_vel_": nv,
        "num_ees_": nee,
        "num_bodies_": nb,
        "num_armature_params_": na,
        "second_order_tensor_size": 4 * nv ** 3,
    }


def expand_py_out_dims(spec: "AbiSpec", nq: int, nv: int, nee: int, nb: int, na: int | None = None):
    """Expand spec.py_out_dims to concrete ints, or None when dims are absent
    or reference an unavailable token value (e.g. nb unknown on an old .so)."""
    if not spec.py_out_dims:
        return None
    toks = py_dim_tokens(nq, nv, nee, nb, na)
    out = []
    for d in spec.py_out_dims:
        expr = d
        for tok, val in toks.items():
            if val is not None:
                expr = expr.replace(tok, str(val))
        try:
            out.append(int(eval(expr, {"__builtins__": {}})))  # arithmetic-only exprs
        except Exception:
            return None
    return tuple(out)


# ── VJP recipes (A4-1, user-approved 2026-09-09) ────────────────────────────
# Attached via dataclasses.replace so the big rows above stay focused on the C
# surface; this is THE list of differentiable ops. The two *_wrt_params
# entries are python-surface pseudo-rows (no C body of their own — they are
# the sysID linearizations of id/fd, π entering only through the backward).
from dataclasses import replace as _replace

_FD_VJP = VjpSpec(
    residuals=("q", "qd", "u", "f_ext"),
    grad_op="forward_dynamics_gradient",   # halves → (gq, gqd)
    wrt=("q", "qd"),
    u_via_minv=True,                       # ∂qdd/∂u = M⁻¹ (pin symmetrize / mjx dense)
    f_ext_via="u",                         # ∂qdd/∂f_ext = M⁻¹ Jᵀ
)
_VJPS = {
    "forward_dynamics": _FD_VJP,
    "aba": _FD_VJP,                        # same output, same analytic backward
    "inverse_dynamics": VjpSpec(
        residuals=("q", "qd", "qdd", "f_ext"),  # differentiate at the saved acceleration/force
        grad_op="inverse_dynamics_gradient",
        wrt=("q", "qd"),
        qdd_via_mass=True,                 # ∂tau/∂qdd = M(q): M·ct by the forward operator
        f_ext_via="output",                # ∂tau/∂f_ext = -Jᵀ
    ),
    "end_effector_pose": VjpSpec(
        residuals=("q",),
        grad_op="end_effector_pose_gradient",
        wrt=("q",),
    ),
    "integrator": VjpSpec(
        residuals=("q", "qd", "u", "f_ext"),
        f_ext_via="u",                     # one-evaluation schemes only (see VjpSpec)
        grad_op="integrator_gradient",     # (2NV, 3NV) dAB → thirds (gq, gqd, gu)
        wrt=("q", "qd", "u"),              # the state cotangent is pulled onto the
                                           # tangent rows first (integrator_state_cotangent)
    ),
}
for _k, _v in _VJPS.items():
    ABI_SPECS[_k] = _replace(ABI_SPECS[_k], vjp=_v)

ABI_SPECS["inverse_dynamics_wrt_params"] = AbiSpec(
    "inverse_dynamics_wrt_params",
    surface_class="python_only",
    py_surfaces=("jax", "torch"),
    vjp=VjpSpec(
        residuals=("q", "qd"),             # bias linearization: qdd = 0
        grad_op="inverse_dynamics_gradient",
        wrt=("q", "qd"),
        param_grad_op="inverse_dynamics_regressor",   # ∂c/∂π = Y(q, qd, 0)
        f_ext_via="output",
    ),
)
ABI_SPECS["forward_dynamics_wrt_params"] = AbiSpec(
    "forward_dynamics_wrt_params",
    surface_class="python_only",
    py_surfaces=("jax", "torch"),
    vjp=VjpSpec(
        residuals=("q", "qd", "u"),
        grad_op="forward_dynamics_gradient",
        wrt=("q", "qd"),
        u_via_minv=True,                   # wrt_params is pin-only: always symmetrize
        param_grad_op="forward_dynamics_parameter_gradient",  # ∂qdd/∂π = -M⁻¹Y
        f_ext_via="u",
    ),
)


# ── torch/jax surface-emitter tables (A1, 2026-09-11) ───────────────────────
# Transcribed 1:1 from the PROVEN offline drafts (torch bodies 24/24
# byte-identical, jax handlers 26/26 semantically equal —
# docs/open-tasks/archive/surface_gen_drafts_2026-09-10). Applied onto the rows via
# dataclasses.replace (the _VJPS pattern) so the draft tables stay visibly
# what landed. Error-string prefixes are CANONICALIZED to the full op key
# (user decision 2026-09-11) — there is deliberately NO err_prefix field, and
# the three abbreviated sites (torch fd/fd_grad, jax fd) were edited in
# wrapper_template.cu the same day.

# Launch-arg token vocabulary. OUT expands per-row from out_buffer; GRAV is
# the one per-surface difference ((T)gravity on torch, gravity on jax — the
# jax impl signature already types it T).
# Binding bodies with a generated direct launch. The FD gradient uses its
# internally computed acceleration. JAX ID always supplies a qdd buffer.
_KERNEL_ARGS = {key: SIGNATURES[key][-1].roles for key in (
    "crba",
    "minv",
    "forward_dynamics",
    "forward_dynamics_armature_gradient",
    "aba",
    "forward_dynamics_gradient",
    "fdsva_so",
    "inverse_dynamics_regressor",
    "kinetic_energy_regressor",
    "potential_energy_regressor",
    "energy",
    "end_effector_pose",
    "end_effector_pose_gradient",
    "end_effector_pose_hessian",
    "frame_jacobian",
    "frame_jacobian_dot",
    "osc_inertia",
    "frame_velocity",
    "frame_acceleration",
    "frame_velocity_gradient",
    "frame_acceleration_gradient",
    "generalized_gravity",
    "nonlinear_effects",
    "coriolis_matrix",
    "com",
    "ccrba",
    "dccrba",
    "cmm_time_variation",
    "forward_dynamics_parameter_gradient",
)}
_JAX_KERNEL_ARGS = {key: SIGNATURES[key][0].roles for key in (
    "inverse_dynamics", "inverse_dynamics_gradient",
)}

_KERNEL_SYMBOL = {
    "end_effector_pose": "GRID_RBD_EE_POSE_KERNEL",
    "end_effector_pose_gradient": "GRID_RBD_EE_POSE_GRADIENT_KERNEL",
    "end_effector_pose_hessian": "GRID_RBD_EE_POSE_HESSIAN_KERNEL",
}

# Only the rows whose jax buffer list is NOT the packed tensor args: the value
# ops AND their analytic gradients take REQUIRED f_ext buffers (audit W02,
# 2026-09-19: the gradient handlers used to launch with whatever d_f_ext held —
# zeros — so a jax q/qd gradient under a nonzero body-local force was the
# zero-force gradient; a fixed body-local wrench still has q-dependent effects),
# and id/id_grad take a required qdd buffer.
_JAX_BUFFER_INPUTS = {
    "nonlinear_effects": ("q", "qd", "f_ext"),
    "fdsva_so": ("q", "qd", "u", "f_ext"),
    "idsva_so": ("q", "qd", "qdd", "f_ext"),
    "forward_dynamics_parameter_gradient": ("q", "qd", "u", "f_ext"),
    "inverse_dynamics": ("q", "qd", "qdd", "f_ext"),
    "inverse_dynamics_gradient": ("q", "qd", "qdd", "f_ext"),
    "forward_dynamics": ("q", "qd", "u", "f_ext"),
    "forward_dynamics_gradient": ("q", "qd", "u", "f_ext"),
    "aba": ("q", "qd", "u", "f_ext"),
    "integrator": ("q", "qd", "u", "f_ext"),
    "integrator_gradient": ("q", "qd", "u", "f_ext"),
}

_GATE_REQUIRES = {
    "frame_jacobian_dot": ("GRID_HAS_FRAME_JACOBIAN",),
    "osc_inertia": ("GRID_HAS_FRAME_JACOBIAN",),
    "frame_velocity": ("GRID_HAS_FRAME_JACOBIAN",),
    "frame_acceleration": ("GRID_HAS_FRAME_JACOBIAN", "GRID_HAS_FRAME_JACOBIAN_DOT"),
    "frame_velocity_gradient": ("GRID_HAS_FRAME_JACOBIAN",),
    "frame_acceleration_gradient": ("GRID_HAS_FRAME_JACOBIAN",),
}

_HOIST_OUT_SIZE = ("inverse_dynamics_regressor",
                   "forward_dynamics_parameter_gradient")

for _k, _v in _KERNEL_ARGS.items():
    ABI_SPECS[_k] = _replace(ABI_SPECS[_k], kernel_args=_v)
for _k, _v in _JAX_KERNEL_ARGS.items():
    ABI_SPECS[_k] = _replace(ABI_SPECS[_k], jax_kernel_args=_v)
for _k, _v in _KERNEL_SYMBOL.items():
    ABI_SPECS[_k] = _replace(ABI_SPECS[_k], kernel_symbol=_v)
for _k, _v in _JAX_BUFFER_INPUTS.items():
    ABI_SPECS[_k] = _replace(ABI_SPECS[_k], jax_buffer_inputs=_v)
for _k, _v in _GATE_REQUIRES.items():
    ABI_SPECS[_k] = _replace(ABI_SPECS[_k], gate_requires=_v)
for _k in _HOIST_OUT_SIZE:
    ABI_SPECS[_k] = _replace(ABI_SPECS[_k], hoist_out_size=True)

def kernel_symbol_for(spec: "AbiSpec") -> str:
    return spec.kernel_symbol or (spec.key + "_kernel")


def torch_tensor_args(spec: "AbiSpec") -> tuple[str, ...]:
    """Tensor args of the torch op: the C inputs before the out slot (the
    entry immediately preceding `batch`), minus the flag-fork qdd_opt."""
    names = [n for n, _t in spec.inputs]
    bi = names.index("batch")
    return tuple(n for n in names[:bi - 1] if n != "qdd_opt")


def jax_buffer_inputs_for(spec: "AbiSpec") -> tuple[str, ...]:
    return spec.jax_buffer_inputs or torch_tensor_args(spec)


def _vjp_roles() -> tuple[frozenset[str], frozenset[str]]:
    """W04-B B2 (K4): the ops whose native handlers get a model-version STAMP.
    Forward-role = every op with a vjp row (the custom_vjp / autograd forward);
    gradient-role = every op a vjp row's backward calls (grad_op, param_grad_op,
    minv when u_via_minv, crba when qdd_via_mass). Derived from the one vjp table
    so a new differentiable op picks up its stamps by construction."""
    fwd = {k for k, s in ABI_SPECS.items() if s.vjp is not None}
    grad: set[str] = set()
    for k in fwd:
        v = ABI_SPECS[k].vjp
        grad.add(v.grad_op)
        if v.param_grad_op:
            grad.add(v.param_grad_op)
        if v.u_via_minv:
            grad.add("minv")
        if v.qdd_via_mass:
            grad.add("crba")
    return frozenset(fwd), frozenset(grad)


VJP_FORWARD_KEYS, VJP_GRAD_KEYS = _vjp_roles()

def surface_signature(spec, surface, *, mujoco=False):
    """Ordered argument names for a binding. Types and validation belong to its renderer."""
    names = tuple(name for name, _ in spec.inputs)
    if surface == "cabi":
        return names
    if surface == "torch" and spec.plant_returns:
        return tuple(n for n, t in spec.inputs if t in ("const T*", "float")) + ("ctx_id",)
    batch = names.index("batch")
    state = names[:batch - 1]
    after_batch = names[batch + 1:]
    if surface == "pybind":
        scalars = [name for name in after_batch if name != "gravity" or not spec.takes_dt_it]
        if spec.takes_dt_it:
            scalars.insert(scalars.index("it") + 1, "gravity")
            if "f_ext" in scalars:
                scalars.remove("f_ext")
                scalars.append("f_ext")
        if "second_order_tensor_size" in (spec.py_out_dims or ()):
            scalars.insert(scalars.index("gravity"), "second_order_tensor_size")
        inputs = ["qdd" if name == "qdd_opt" and mujoco and spec.mjx_requires_qdd
                  else name for name in state]
        return tuple(inputs + scalars + (["out_opt"] if spec.py_out_param else []))
    if surface == "jax":
        attrs = (("dt", "it") if spec.takes_dt_it else ()) + spec.trailing_runtime_args
        if spec.takes_gravity:
            attrs += ("gravity",)
        return ("stream", *jax_buffer_inputs_for(spec), "out", *attrs, "ctx_id")
    if surface == "torch":
        args = [n for n in state if n != "qdd_opt" or spec.qdd_route != "flag_fork"]
        if spec.takes_dt_it:
            args.extend(("dt", "it"))
        if spec.takes_gravity:
            args.append("gravity")
        args.extend(n for n in after_batch if n not in ("gravity", "f_ext", "dt", "it"))
        if spec.qdd_route == "flag_fork":
            args.append("qdd_opt")
        if spec.f_ext_mode == "optional":
            args.append("f_ext")
        args.append("ctx_id")
        if spec.key in VJP_FORWARD_KEYS:
            args.append("stamp_out")
        elif spec.key in VJP_GRAD_KEYS:
            args.append("stamp_expect")
        return tuple(args)
    raise ValueError(f"unknown ABI surface {surface!r}")


def torch_substitution_keys() -> tuple[str, ...]:
    return tuple(k for k, s in ABI_SPECS.items() if s.kernel_args is not None)


def jax_substitution_keys() -> tuple[str, ...]:
    return tuple(k for k, s in ABI_SPECS.items()
                 if s.kernel_args is not None or s.jax_kernel_args is not None)


def kernel_launch_args(spec: "AbiSpec", surface: str) -> tuple[str, ...]:
    """Expand the row's launch-arg tokens to the C expressions of one surface
    ("torch" | "jax"). ONE implementation shared by the wrapper_body_gen
    emitters and the cross-check referee."""
    table = spec.kernel_args
    if surface == "jax" and spec.jax_kernel_args is not None:
        table = spec.jax_kernel_args
    assert table is not None, f"{spec.key}: no kernel_args for {surface}"
    dout = "d_" + (spec.out_buffer or spec.key).removeprefix("h_").removeprefix("d_")
    exp = {
        "OUT": f"g_data->{dout}", "WS": "g_data->d_workspace",
        "QQDU": "g_data->d_q_qd_u", "STRIDE": "stride",
        "QDD": "g_data->d_qdd", "FEXT": "force_ptr" if surface == "torch" and spec.f_ext_mode == "optional" else "g_data->d_f_ext",
        "IDSVA": "g_data->d_idsva_so",
        "EEGRAD": "g_data->d_end_effector_pose_gradient",
        "JID": "(int)target_jid", "FRAME": "(int)reference_frame",
        "ROBOT": "g_robot",
        "GRAV": "(T)gravity" if surface == "torch" else "gravity",
        "BATCH": "batch",
    }
    return tuple(exp[t] for t in table)


def smem_bytes_call(spec: "AbiSpec") -> str:
    """The launch's dynamic-smem argument. Stem comes from the ALGO REGISTRY
    (bytes_macro_stem — gg/nle share INVERSE_DYNAMICS_BIAS); tier spelling
    follows the registry's tier_blind_bytes (A3, finding #2): a tier-aware
    macro is instantiated at the LAUNCH tier — <T>() under a TIER-tuned
    thread count requests the DEFAULT tier's byte count, the same
    size-mismatch class the idsva_so launch note documents. Tier-blind
    macros are emitted template<typename T> only, so <T>() is exact there
    (passing a TIER would not compile)."""
    from grid_codegen.algo_registry import ALGO_DESCRIPTORS
    d = next(d for d in ALGO_DESCRIPTORS if d.key == spec.key)
    stem = d.bytes_macro_stem or (spec.key.upper() + "_DYNAMIC_SHARED_MEM_BYTES")
    algo = spec.launch_algo or ("GRID_ALGO_" + spec.key.upper())
    if not d.tier_blind_bytes:
        return f"grid::{stem}<T, grid::launch_cfg<grid::{algo}>::TIER>()"
    return f"grid::{stem}<T>()"


# ── Multi-TU build families (arc 2026-10-09; ledger docs/open-tasks/archive/multi_tu_arc_2026-10-09.md) ──
# The robot.so is built from one core unit plus one unit per family; a family
# unit compiles ONLY its algorithms' wrapper bodies, so it instantiates only
# their kernels. FAMILIES is ordered heavy-first (the build schedules in this
# order). FAMILY_ATTR_SHORTS maps each family to the kernel_attrs manifest
# shorts whose dynamic-smem registration that family's unit owns (the
# bindings' per-family `grid_rbd_family_<f>_init_attrs`, generated by
# wrapper_body_gen). Manifest shorts the wrapper never launches are listed in
# NOT_LAUNCHED_BY_BINDINGS and are registered by nobody in a bindings build
# (address-taking them would only instantiate + compile them, like the
# `_single_timing` bench twins). test_abi_spec_crosscheck keeps the three
# tables and kernel_attrs.KERNEL_OVERLOADS consistent.
FAMILIES: tuple[str, ...] = (
    "plant_hessian", "integrator_gradient", "integrator", "plant_step_gradient", "plant_step",
    "fdsva_so", "idsva_so", "dyn_values", "dyn_gradients", "regressors", "kinematics",
    "centroidal", "plant_costs",
)
FAMILY_ATTR_SHORTS: dict[str, tuple[str, ...]] = {
    "plant_hessian": (),
    "integrator_gradient": ("integrator_gradient",),
    "integrator": ("integrator",),
    "plant_step_gradient": (),
    "plant_step": (),
    "fdsva_so": ("fdsva_so",),
    "idsva_so": ("idsva_so_body_frame", "idsva_so_world_frame"),
    "dyn_values": ("inverse_dynamics", "minv", "forward_dynamics", "aba", "crba",
                   "generalized_gravity", "nonlinear_effects", "coriolis_matrix", "energy"),
    "dyn_gradients": ("inverse_dynamics_gradient", "forward_dynamics_gradient",
                      "f_ext_gradient", "f_ext_gradient_dq"),
    "regressors": ("inverse_dynamics_regressor", "forward_dynamics_parameter_gradient", "forward_dynamics_armature_gradient",
                   "kinetic_energy_regressor", "potential_energy_regressor"),
    "kinematics": ("end_effector_pose", "end_effector_pose_gradient", "end_effector_pose_hessian",
                   "frame_jacobian", "frame_jacobian_dot", "osc_inertia",
                   "frame_velocity", "frame_acceleration",
                   "frame_velocity_gradient", "frame_acceleration_gradient",
                   "end_effector_pose_runtime", "end_effector_pose_gradient_runtime"),
    "centroidal": ("com", "ccrba", "dccrba", "cmm_time_variation"),
    "plant_costs": (),
}
NOT_LAUNCHED_BY_BINDINGS: frozenset[str] = frozenset(
    {"integrator_with_gradient", "multi_target_position", "multi_target_position_gradient",
     # codegen/CUDA-only surface (CODEGEN_ONLY_HAS_MACROS): no wrapper body launches it
     "inverse_dynamics_regressor_gradient"})
# Manifest shorts whose GRID_HAS_<SHORT> gate is defined-or-absent (emitted
# inside the opt-in algorithm's own block) rather than always defined to 1/0.
OPT_IN_GATE_SHORTS: frozenset[str] = frozenset(
    {"frame_jacobian", "frame_jacobian_dot", "osc_inertia",
     "frame_velocity", "frame_acceleration",
     "frame_velocity_gradient", "frame_acceleration_gradient",
     "end_effector_pose_runtime", "end_effector_pose_gradient_runtime"})
# Build family of every ABI key (multi-TU arc). `python_only` rows have no
# wrapper body and no family. Hand-written owners (tool/contact fext kernels,
# integrator host launchers, plant impls, runtime-EE / idsva_so / integrator
# JAX + torch bodies) carry hand-placed fences in wrapper_template.cu with the
# same family names (see bindings/grid_rbd/_units.py).
FAMILY_OF: dict[str, str] = {
    **{k: "dyn_values" for k in ("crba", "inverse_dynamics", "minv", "forward_dynamics", "aba",
                                 "generalized_gravity", "nonlinear_effects", "coriolis_matrix", "energy",
                                 "xfrc_to_link_wrench")},
    **{k: "dyn_gradients" for k in ("inverse_dynamics_gradient", "forward_dynamics_gradient",
                                    "f_ext_gradient", "f_ext_gradient_dq", "f_ext_contact",
                                    "world_wrench_gradient", "world_wrench_hessian", "world_wrench_jacobian",
                                    "world_wrench_gradient_point", "world_wrench_hessian_point")},
    **{k: "regressors" for k in ("inverse_dynamics_regressor", "forward_dynamics_parameter_gradient", "forward_dynamics_armature_gradient",
                                 "kinetic_energy_regressor", "potential_energy_regressor")},
    **{k: "kinematics" for k in ("end_effector_pose", "end_effector_pose_gradient", "end_effector_pose_hessian",
                                 "fk_batched", "frame_jacobian", "frame_jacobian_dot", "osc_inertia",
                                 "frame_velocity", "frame_acceleration",
                                 "frame_velocity_gradient", "frame_acceleration_gradient",
                                 "end_effector_pose_runtime", "end_effector_pose_gradient_runtime")},
    **{k: "centroidal" for k in ("com", "ccrba", "dccrba", "cmm_time_variation")},
    "integrator": "integrator",
    "integrator_world_wrench": "integrator",
    "integrator_gradient": "integrator_gradient",
    "idsva_so": "idsva_so",
    "fdsva_so": "fdsva_so",
    "plant_step": "plant_step",
    "plant_step_gradient": "plant_step_gradient",
    "plant_step_hessian": "plant_hessian",
    **{k: "plant_costs" for k in ("plant_quadratic_state_cost", "plant_quadratic_input_cost",
                                  "plant_joint_position_barrier", "plant_joint_velocity_barrier",
                                  "plant_joint_torque_barrier", "plant_ee_pos_cost", "plant_com_cost",
                                  "plant_momentum_cost")},
}
