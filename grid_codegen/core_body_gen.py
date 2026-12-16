"""Generate the pybind method bodies of bindings/src/_core.cpp from ABI_SPECS.

C4 arc, slice 2 (2026-09-08). Mirrors grid_codegen/wrapper_body_gen.py: the
same AbiSpec table that drives the wrapper's generated C-ABI regions also
drives the numpy Runner's pybind methods — one row, every surface. The
generated region covers the 30 spec-backed value/gradient/SO methods, their
mjx twins, and the twins' has_* accessors (61 methods + 29 accessors). The
hand-written remainder of _core.cpp: metadata/overlay surface, plant family
(helper-folded), tool_fext, the check_*/f_ext_ptr helpers, load_so, pybind
defs for the remaining metadata/plant/overlay methods. Registered algorithm
arguments, pointer aliases, symbol loads and member types are table-driven.

Regenerate:  .venv/bin/python -m grid_codegen.core_body_gen
Check drift: .venv/bin/python -m grid_codegen.core_body_gen --check
(the CI gate lives in test/test_core_generated_block.py).

Emission contract (shared input-stride semantics, documented once here and in
the region banner): q/qd/qdd/u are (batch, NUM_JOINTS) — for a FLOATING base
the 6-dof base velocity occupies the leading slots and the +1 quaternion
offset is a padded slot, so qd/qdd stay nq-wide on this surface. Value vector
outputs are likewise nq-wide; matrix/Jacobian outputs are tangent-space
(nv-dimensioned).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from .abi_specs import ABI_SPECS, surface_signature

CORE_PATH = Path(__file__).resolve().parents[1] / "bindings" / "src" / "_core.cpp"

BEGIN = "    // ── BEGIN GENERATED PYBIND METHOD BODIES (grid_codegen/core_body_gen.py — do not hand-edit) ──"
END = "    // ── END GENERATED PYBIND METHOD BODIES ──"

# Rows with a bespoke hand-written python surface (kept out of the region).
EXCLUDE = frozenset({"f_ext_contact"})  # -> the tool_fext method (custom staging)

# Runner fn-pointer members (transcribed from the load block; a rename there
# shows up as a compile error here, which is the drift gate we want).
FN_MEMBER = {
    "crba": "fn_crba_", "inverse_dynamics": "fn_inverse_dynamics_",
    "integrator": "fn_integrator_", "minv": "fn_minv_",
    "forward_dynamics": "fn_fd_", "aba": "fn_aba_",
    "forward_dynamics_armature_gradient": "fn_fd_armature_",
    "inverse_dynamics_gradient": "fn_inverse_dynamics_gradient_",
    "forward_dynamics_gradient": "fn_fd_grad_",
    "idsva_so": "fn_idsva_so_", "fdsva_so": "fn_fdsva_so_",
    "inverse_dynamics_regressor": "fn_id_regressor_",
    "integrator_gradient": "fn_integrator_grad_",
    "kinetic_energy_regressor": "fn_kinetic_energy_regressor_",
    "potential_energy_regressor": "fn_potential_energy_regressor_",
    "energy": "fn_energy_", "end_effector_pose": "fn_ee_pose_",
    "end_effector_pose_gradient": "fn_ee_pose_grad_",
    "end_effector_pose_hessian": "fn_ee_pose_hessian_",
    "fk_batched": "fn_fk_batched_", "frame_jacobian": "fn_frame_jacobian_",
    "frame_jacobian_dot": "fn_frame_jacobian_dot_",
    "osc_inertia": "fn_osc_inertia_",
    "frame_velocity": "fn_frame_velocity_",
    "frame_acceleration": "fn_frame_acceleration_",
    "frame_velocity_gradient": "fn_frame_velocity_gradient_",
    "frame_acceleration_gradient": "fn_frame_acceleration_gradient_",
    "generalized_gravity": "fn_generalized_gravity_",
    "nonlinear_effects": "fn_nonlinear_effects_",
    "coriolis_matrix": "fn_coriolis_matrix_", "com": "fn_com_",
    "ccrba": "fn_ccrba_", "dccrba": "fn_dccrba_",
    "cmm_time_variation": "fn_cmm_time_variation_",
    "end_effector_pose_runtime": "fn_ee_pose_runtime_",
    "end_effector_pose_gradient_runtime": "fn_ee_pose_grad_runtime_",
}

# Twin-side rc==3 messages. The integrator twins map it to an integrator-type
# message; the opt-in runtime-EE twins keep the "not generated" phrasing (their
# family is opt-in codegen, so rc=3 is reachable in the twin too). Every other
# twin has no reachable rc==3 (the twin symbol only exists when the algo was
# generated — the C0 dead-branch audit).
MJX_RC3 = {
    "integrator": "integrator_mujoco: unsupported integrator_type for this build",
    "integrator_gradient": "integrator_gradient_mujoco: only EULER/SI-EULER supported",
    "end_effector_pose_runtime":
        "end_effector_pose_runtime_mujoco not generated for this robot .so",
    "end_effector_pose_gradient_runtime":
        "end_effector_pose_gradient_runtime_mujoco not generated for this robot .so",
}


def _cxx_str(text: str, indent: str) -> str:
    """A C++ string literal (split across lines like the hand code when long)."""
    esc = text.replace("\\", "\\\\").replace('"', '\\"')
    if len(esc) <= 70:
        return f'"{esc}"'
    words = esc.split(" ")
    lines, cur = [], ""
    for w in words:
        cand = (cur + " " + w) if cur else w
        if len(cand) > 66 and cur:
            lines.append(cur + " ")
            cur = w
        else:
            cur = cand
    lines.append(cur)
    return ('\n' + indent).join(f'"{ln}"' for ln in lines)


def _signature_and_call(spec, mjx: bool):
    """Derive (pybind params, prelude lines, C-ABI call args) from spec.inputs."""
    params, prelude, call = {}, [], []
    name = spec.key + ("_mujoco" if mjx else "")
    for n, _t in spec.inputs:
        if n in ("q", "qd", "u"):
            params[n] = f"arr_t {n}"
            call.append(f"{n}.data()")
            if n == "u":
                prelude.append('check_array_2d(u, batch, num_vel_, "u");')
        elif n in ("qdd_opt", "qdd"):  # nullable C-ABI qdd -> py::object surface
            if mjx and spec.mjx_requires_qdd:
                params["qdd"] = "arr_t qdd"
                prelude.append('check_array_2d(qdd, batch, num_vel_, "qdd");')
                call.append("qdd.data()")
            else:
                params[n] = "py::object qdd_opt"
                prelude += [
                    "const CT* qdd_ptr = nullptr;",
                    "if (!qdd_opt.is_none()) {",
                    "    auto qdd = qdd_opt.cast<arr_t>();",
                    '    check_array_2d(qdd, batch, num_vel_, "qdd");',
                    "    qdd_ptr = qdd.data();",
                    "}",
                ]
                call.append("qdd_ptr")
        elif n.endswith("_out") or n == "out":
            call.append("out.mutable_data()")
        elif n == "batch":
            call.append("batch")
        elif n == "gravity":
            params["second_order_tensor_size"] = "int second_order_tensor_size"
            params[n] = "CT gravity"
            call.append("gravity")
        elif n == "dt":
            params[n] = "CT dt"
            call.append(n)
        elif n == "it":
            params[n] = "int it"
            call.append(n)
        elif n == "f_ext":
            params[n] = "py::object f_ext_opt"
            prelude += ["arr_t fe_hold;",
                        "const CT* fe_ptr = f_ext_ptr(f_ext_opt, fe_hold, batch);"]
            call.append("fe_ptr")
        elif n == "target_jid":
            params[n] = "int target_jid"
            call.append("target_jid")
        elif n == "reference_frame":
            params[n] = "int reference_frame"
            call.append("reference_frame")
        elif n == "offset":
            params[n] = "arr_t offset"
            prelude += [
                "const CT* off_ptr = nullptr;",
                "if (offset.size() == 16) off_ptr = offset.data();",
                f'else if (offset.size() != 0) throw std::invalid_argument("{name}: offset must be length-16 (4x4 col-major) or empty");',
            ]
            call.append("off_ptr")
        elif n == "use_warp":
            params[n] = "bool use_warp"
            call.append("use_warp ? 1 : 0")
        else:
            raise ValueError(f"{spec.key}: unhandled C-ABI input {n!r}")
    if spec.py_out_param:
        # allocate-once host round trip (2026-10-01): trailing optional caller-owned out
        # 1 dim: grid_py_out(out, batch, n); 2 dims: the (batch, rows, cols) overload,
        # whose caller-owned form is still the flat (batch, rows*cols) raw buffer.
        assert spec.py_out_dims and len(spec.py_out_dims) in (1, 2), spec.key
        params["out_opt"] = "py::object out_opt"
    order = surface_signature(spec, "pybind", mujoco=mjx)
    return [params[n] for n in order], prelude, call


def gen_method(spec, mjx: bool) -> str:
    key = spec.key
    name = key + ("_mujoco" if mjx else "")
    fn = FN_MEMBER[key] + "mujoco_" if mjx else FN_MEMBER[key]
    params, prelude, call = _signature_and_call(spec, mjx)
    has_qd = any(n == "qd" for n, _ in spec.inputs)
    dims = ", ".join(spec.py_out_dims)
    L = []
    sig = ", ".join(params)
    # Historical integrator comments label the dt/it pair by its selector.
    comment_args = [p.split()[-1] for p in params if p != "CT dt"]
    L.append(f"    // {name}({', '.join(comment_args)}) -> (batch, {dims})")
    L.append(f"    py::array_t<CT> {name}({sig})")
    L.append("    {")
    if mjx or key == "forward_dynamics_armature_gradient":
        guard = spec.py_twin_guard or f"{name} unavailable: floating-base .so only"
        if not mjx:
            guard = "armature sensitivity unavailable in this artifact; rebuild with its algorithm_list entry"
        L.append(f"        if (!{fn}) throw std::runtime_error(")
        L.append(f"            {_cxx_str(guard, '            ')});")
    if has_qd:
        L.append("        int batch = check_inputs_2d(q, qd, num_joints_, num_vel_);")
    else:
        L.append(f'        int batch = check_q(q, "{name}");')
    for p in prelude:
        L.append("        " + p)
    if spec.py_out_param:
        L.append(f'        py::array_t<CT> out = grid_py_out<CT>(out_opt, batch, {dims}, "{name}");')
    else:
        L.append(f"        py::array_t<CT> out({{batch, {dims}}});")
    if key == "forward_dynamics_armature_gradient":
        # Admission may wait for a concurrent Python setter. Capture Python
        # buffers before releasing the GIL; keep their owners alive until return.
        L.append("        const CT *q_ptr = q.data(), *qd_ptr = qd.data(), *u_ptr = u.data();")
        L.append("        CT *out_ptr = out.mutable_data();")
        native_call = [dict(zip(("q.data()", "qd.data()", "u.data()", "out.mutable_data()"),
                               ("q_ptr", "qd_ptr", "u_ptr", "out_ptr"))).get(c, c) for c in call]
        L.append("        int rc;")
        L.append(f"        {{ GridNoGil nogil; rc = {fn}(ctx_id_, {', '.join(native_call)}); }}")
    else:
        L.append(f"        int rc = {fn}(ctx_id_, {', '.join(call)});")
    # A1 (2026-09-08): ONE throw per method through the rc_message decoder
    # (defined beside the shared validators in the hand region). rc==3 returns
    # the per-algo hint VERBATIM (the wrapper subset tests key on its "not
    # built into this robot .so" wording, no "failed: rc=" prefix); every other
    # rc gets the decoded actionable message (max_batch advice, cudaError
    # names, launch-config guidance).
    rc3 = MJX_RC3.get(key) if mjx else spec.py_rc3_msg
    hint = _cxx_str(rc3, "            ") if rc3 else "nullptr"
    L.append(f'        if (rc != 0) throw std::runtime_error(rc_message(rc, "{name}",')
    L.append(f"            {hint}));")
    L.append("        return out;")
    L.append("    }")
    return "\n".join(L)


def gen_accessor(spec) -> str:
    fn = FN_MEMBER[spec.key] + "mujoco_"
    return (f"    bool has_{spec.key}_mujoco() const {{ return {fn} != nullptr; }}")


def generated_keys():
    # only "cabi" rows have generated pybind bodies — plant/ffi_only/kernel_only
    # rows carry python-surface metadata for hand-written or FFI-only paths.
    return [k for k in ABI_SPECS
            if k not in EXCLUDE and ABI_SPECS[k].py_out_dims
            and ABI_SPECS[k].surface_class == "cabi"]


def gen_region() -> str:
    L = [BEGIN,
         "    // Regenerate: .venv/bin/python -m grid_codegen.core_body_gen",
         "    // Table: grid_codegen/abi_specs.py (ABI_SPECS: inputs/py_out_dims/",
         "    // py_rc3_msg/py_twin_guard); drift-gated by test/test_core_generated_block.py.",
         "    //",
         "    // Shared input contract: q is (batch, NUM_JOINTS) and qd/qdd/u are",
         "    // (batch, NUM_VEL), C-contiguous in the .so dtype. Value vector outputs",
         "    // (c, qdd) are NUM_VEL wide; matrix/Jacobian outputs are tangent-space",
         "    // (nv-sized). The NUM_JOINTS-pitched padding is internal to the .so.",
         ""]
    for key in generated_keys():
        spec = ABI_SPECS[key]
        L.append(gen_method(spec, mjx=False))
        L.append("")
        if spec.has_mjx_twin:
            L.append(gen_accessor(spec))
            L.append(gen_method(spec, mjx=True))
            L.append("")
    L.append(END)
    return "\n".join(L)


# Preserve the existing C++ line wrapping around the generated pybind arguments.
# Missing or duplicate registrations are errors, even when no text matched.
_ARG_EXPR = r'py::arg\("[^"]+"\)(?: = (?:py::none\(\)|py::array_t<float>\(\)|[-.\w]+))?'
_REGISTER = re.compile(
    r'(?P<head>\.def\("(?P<name>\w+)", &R::(?P=name),)'
    rf'(?P<args>\s*{_ARG_EXPR}(?:,\s*{_ARG_EXPR})*)\)'
)
_PY_DEFAULTS = {
    "qdd_opt": "py::none()", "gravity": "-9.81", "out_opt": "py::none()",
    "f_ext": "py::none()", "it": "0", "use_warp": "false",
    "target_jid": "-1", "reference_frame": "-1", "offset": "py::array_t<float>()",
}


# Each public function-pointer alias is named for one existing ABI. Operators
# with the same ordered native parameter types can load through the same alias.
_NATIVE_ALIASES = {
    "fn_dyn_t": "inverse_dynamics", "fn_dyn_no_fext_t": "inverse_dynamics_regressor",
    "fn_q_out_grav_t": "generalized_gravity", "fn_q_qd_out_grav_t": "energy",
    "fn_loaded_bias_t": "nonlinear_effects",
    "fn_integrator_t": "integrator", "fn_q_out_t": "minv", "fn_q_qd_out_t": "ccrba",
    "fn_fk_batched_t": "fk_batched", "fn_frame_jac_t": "frame_jacobian",
    "fn_frame_jac_dot_t": "frame_jacobian_dot", "fn_frame_acc_t": "frame_acceleration",
    "fn_ee_runtime_t": "end_effector_pose_runtime",
}


def _native_types(spec):
    types = dict(spec.inputs)
    return ("long long", *(types[n].replace("T", "CT") for n in surface_signature(spec, "cabi")))


def render_native_registrations(text):
    aliases = {_native_types(ABI_SPECS[key]): alias for alias, key in _NATIVE_ALIASES.items()}
    if len(aliases) != len(_NATIVE_ALIASES):
        raise ValueError("ambiguous native function-pointer alias")
    def rewrite(pattern, replacement):
        nonlocal text
        text, count = re.subn(pattern, replacement, text)
        if count != 1:
            raise ValueError(f"expected one native declaration matching {pattern}, found {count}")
    for types, alias in aliases.items():
        def pointer(match):
            spacing = [re.match(r"\s*", part)[0] for part in match[2].split(",")]
            return match[1] + ",".join((spacing[i] if i < len(spacing) else " ") + item
                                        for i, item in enumerate(types)) + ");"
        rewrite(rf"(using {alias}\s*= int \(\*\)\()([^;]+)\);", pointer)
    for key in generated_keys():
        spec = ABI_SPECS[key]
        alias = aliases[_native_types(spec)]
        for suffix in (("", "_mujoco") if spec.has_mjx_twin else ("",)):
            member = FN_MEMBER[key] + ("mujoco_" if suffix else "")
            symbol = "grid_rbd_" + (spec.abi_stem or key) + suffix
            lookup = "opt_sym" if suffix or key == "forward_dynamics_armature_gradient" else "require_sym"
            rewrite(rf'(\b{member}\s*=\s*reinterpret_cast<)\w+(>\s*\()\w+\("\w+"\)\)',
                    rf'\g<1>{alias}\g<2>{lookup}("{symbol}"))')
            rewrite(rf'\bfn_\w+_t(\s+{member}\s*= nullptr;)', rf'{alias}\g<1>')
    return text


def render_registration_args(text):
    expected = {k for k in generated_keys()}
    expected.update(k + "_mujoco" for k in generated_keys() if ABI_SPECS[k].has_mjx_twin)
    seen = set()

    def render(match):
        name = match["name"]
        if name not in expected:
            return match[0]
        if name in seen:
            raise ValueError(f"duplicate pybind registration: {name}")
        seen.add(name)
        key = name.removesuffix("_mujoco")
        args = surface_signature(ABI_SPECS[key], "pybind", mujoco=(key != name))
        spacing = re.findall(r'(\s*)py::arg', match["args"])
        result = []
        for i, arg in enumerate(args):
            public = {"qdd_opt": "qdd", "out_opt": "out"}.get(arg, arg)
            default = _PY_DEFAULTS.get(arg)
            if arg == "qdd" and key in ("idsva_so", "inverse_dynamics_regressor"):
                default = "py::none()"
            result.append((spacing[i] if i < len(spacing) else " ") + f'py::arg("{public}")'
                          + (f" = {default}" if default else ""))
        return match["head"] + ",".join(result) + ")"

    result = _REGISTER.sub(render, text)
    if expected != seen:
        raise ValueError(f"missing pybind registrations: {sorted(expected - seen)}")
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    text = CORE_PATH.read_text()
    if BEGIN not in text or END not in text:
        print("core_body_gen: no generated-region markers in _core.cpp yet — "
              "printing the region to stdout (offline-proof mode)")
        print(gen_region())
        return 0
    start = text.index(BEGIN)
    end = text.index(END) + len(END)
    new = text[:start] + gen_region() + text[end:]
    new = render_native_registrations(render_registration_args(new))
    if "--check" in argv:
        if new != text:
            print("core_body_gen --check: DRIFT — regenerate with "
                  ".venv/bin/python -m grid_codegen.core_body_gen")
            return 1
        print("core_body_gen --check: clean")
        return 0
    CORE_PATH.write_text(new)
    print(f"core_body_gen: region rewritten ({len(gen_region().splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
