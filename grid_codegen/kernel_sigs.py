"""Typed CUDA kernel parameters shared by definitions, attribute registration and binding launches."""
from dataclasses import dataclass

PARAM_TYPES = {
    "BATCH": "const int",
    "DT": "const T",
    "EEGRAD": "T *",
    "FD_FORCE": "T *",
    "FEXT": "T *",
    "FRAME": "const int",
    "GRAV": "const T",
    "IDSVA": "T *",
    "JID": "const int",
    "MINV": "const T *",
    "NEXT": "T *",
    "OUT": "T *",
    "POINT": "const T *",
    "QDD": "const T *",
    "QQDU": "const T *",
    "ROBOT": "const robotModel<T> *",
    "STRIDE": "const int",
    "WS": "unsigned char *",
    "XFRC": "const T *",
    "XTOOL": "const T *",
}

@dataclass(frozen=True)
class KernelSig:
    roles: tuple[str, ...]
    names: tuple[str, ...]
    mutable_scalars: bool = False

    def types(self):
        types = tuple(PARAM_TYPES[role] for role in self.roles)
        if self.mutable_scalars:
            return tuple(t.removeprefix("const ") if t in ("const T", "const int") else t for t in types)
        return types

    def pointer(self):
        return "void (*)(" + ", ".join(self.types()) + ")"

    def definition(self, symbol):
        params = [t + ("" if t.endswith("*") else " ") + name
                  for t, name in zip(self.types(), self.names, strict=True)]
        return f"void {symbol}(" + ", ".join(params) + ")"


POSITION = ("OUT", "QQDU", "STRIDE", "ROBOT", "BATCH")
WORKSPACE = ("OUT", "WS", "QQDU", "STRIDE", "ROBOT", "BATCH")
GRAVITY = ("OUT", "WS", "QQDU", "STRIDE", "ROBOT", "GRAV", "BATCH")
LOADED = ("OUT", "WS", "QQDU", "STRIDE", "ROBOT", "FEXT", "GRAV", "BATCH")
LOADED_ID = ("OUT", "QQDU", "STRIDE", "ROBOT", "FEXT", "GRAV", "BATCH")
ID_WITH_QDD = ("OUT", "QQDU", "STRIDE", "QDD", "ROBOT", "FEXT", "GRAV", "BATCH")
ID_GRAD_WITH_QDD = ("OUT", "WS", "QQDU", "STRIDE", "QDD", "ROBOT", "FEXT", "GRAV", "BATCH")
FD_GRAD_WITH_INPUTS = ("OUT", "WS", "QQDU", "STRIDE", "QDD", "MINV", "ROBOT", "FEXT", "GRAV", "BATCH")
FORCE_GRAD = ("OUT", "FD_FORCE", "WS", "QQDU", "STRIDE", "ROBOT", "BATCH")
ENERGY_REGRESSOR = ("OUT", "QQDU", "STRIDE", "ROBOT", "GRAV", "BATCH")
FD_SECOND_ORDER = ("OUT", "WS", "QQDU", "STRIDE", "IDSVA", "ROBOT", "FEXT", "GRAV", "BATCH")
STEP = ("OUT", "WS", "QQDU", "STRIDE", "ROBOT", "FEXT", "GRAV", "DT", "BATCH")
STEP_PAIR = ("OUT", "NEXT", "WS", "QQDU", "STRIDE", "ROBOT", "FEXT", "GRAV", "DT", "BATCH")
POSE_HESSIAN = ("OUT", "EEGRAD", "WS", "QQDU", "STRIDE", "ROBOT", "BATCH")
FRAME_KINEMATICS = ("OUT", "QQDU", "STRIDE", "JID", "FRAME", "ROBOT", "BATCH")
RUNTIME_POSE = ("OUT", "QQDU", "STRIDE", "JID", "XTOOL", "ROBOT", "BATCH")
# World-fixed MuJoCo wrench (xfrc_applied). FEXT is the link-frame buffer the
# existing force path reads; XFRC is the world-layout input held fixed.
WRENCH_IN_PLACE = ("FEXT", "QQDU", "STRIDE", "ROBOT", "BATCH")
STEP_WORLD = ("OUT", "WS", "QQDU", "STRIDE", "ROBOT", "FEXT", "XFRC", "GRAV", "DT", "BATCH")
WRENCH_GRADIENT = ("OUT", "QQDU", "STRIDE", "XFRC", "ROBOT", "BATCH")
# POINT is a per-body application point table shared by the batch (null: baked).
WRENCH_GRADIENT_POINT = ("OUT", "QQDU", "STRIDE", "XFRC", "POINT", "ROBOT", "BATCH")
WRENCH_JACOBIAN = ("OUT", "QQDU", "STRIDE", "POINT", "ROBOT", "BATCH")

_DEFAULT_NAMES = {
    "WS": "d_workspace",
    "ROBOT": "d_robotModel",
    "BATCH": "NUM_TIMESTEPS",
    "FEXT": "d_f_ext",
    "GRAV": "gravity",
    "DT": "dt",
    "JID": "target_jid",
    "FRAME": "reference_frame",
    "XTOOL": "d_Xtool",
    "QDD": "d_qdd",
    "MINV": "d_Minv",
    "IDSVA": "d_idsva_so",
    "EEGRAD": "d_end_effector_pose_gradient",
    "NEXT": "d_x_kp1",
    "FD_FORCE": "d_dqdd_dfext",
    "XFRC": "d_xfrc",
    "POINT": "d_point",
}

def _sig(roles, out, state, *, stride=None, mutable_scalars=False):
    names = dict(_DEFAULT_NAMES, OUT=out, QQDU=state, STRIDE=stride or "stride_" + state.removeprefix("d_"))
    return KernelSig(roles, tuple(names[r] for r in roles), mutable_scalars)


# Order is the attribute-registration order. Multi-overload rows put the
# supplied-acceleration variant before the internally computed variant.
SIGNATURES = {
    "forward_dynamics_armature_gradient": (_sig(LOADED, "out", "d_q_qd_u", mutable_scalars=True),),
    "inverse_dynamics": (
        _sig(ID_WITH_QDD, "d_c", "d_q_qd"),
        _sig(LOADED_ID, "d_c", "d_q_qd"),
    ),
    "minv": (_sig(WORKSPACE, "d_Minv", "d_q"),),
    "forward_dynamics": (_sig(LOADED, "d_qdd", "d_q_qd_u"),),
    "aba": (_sig(LOADED, "d_qdd", "d_q_qd_tau", stride="stride_q_qd"),),
    "crba": (_sig(WORKSPACE, "d_M", "d_q_qd"),),
    "end_effector_pose": (_sig(POSITION, "d_end_effector_pose", "d_q"),),
    "end_effector_pose_gradient": (_sig(WORKSPACE, "d_end_effector_pose_gradient", "d_q"),),
    "inverse_dynamics_gradient": (
        _sig(ID_GRAD_WITH_QDD, "d_dc_du", "d_q_qd"),
        _sig(LOADED, "d_dc_du", "d_q_qd"),
    ),
    "forward_dynamics_gradient": (
        _sig(FD_GRAD_WITH_INPUTS, "d_df_du", "d_q_qd"),
        _sig(LOADED, "d_df_du", "d_q_qd_u"),
    ),
    "f_ext_gradient": (_sig(FORCE_GRAD, "d_dtau_dfext", "d_q"),),
    "f_ext_gradient_dq": (_sig(WORKSPACE, "d_f_ext_gradient_dq", "d_q"),),
    "inverse_dynamics_regressor": (_sig(GRAVITY, "d_Y", "d_q_qd_qdd"),),
    "inverse_dynamics_regressor_gradient": (_sig(GRAVITY, "d_dY_dx", "d_q_qd_qdd"),),
    "kinetic_energy_regressor": (_sig(POSITION, "d_y_ke", "d_q_qd"),),
    "potential_energy_regressor": (_sig(ENERGY_REGRESSOR, "d_y_pe", "d_q"),),
    "forward_dynamics_parameter_gradient": (_sig(LOADED, "d_dqdd_dpi", "d_q_qd_u"),),
    "idsva_so_body_frame": (_sig(LOADED, "d_idsva_so", "d_q_qd_u"),),
    "idsva_so_world_frame": (_sig(LOADED, "d_idsva_so", "d_q_qd_u"),),
    "fdsva_so": (_sig(FD_SECOND_ORDER, "d_df2", "d_q_qd_u"),),
    "integrator": (_sig(STEP, "d_x_kp1", "d_q_qd_u"),),
    "integrator_gradient": (_sig(STEP, "d_dAB", "d_q_qd_u"),),
    "integrator_with_gradient": (_sig(STEP_PAIR, "d_dAB", "d_q_qd_u"),),
    "end_effector_pose_hessian": (_sig(POSE_HESSIAN, "d_end_effector_pose_hessian", "d_q"),),
    "generalized_gravity": (_sig(GRAVITY, "d_out", "d_q_qd"),),
    "nonlinear_effects": (_sig(LOADED, "d_out", "d_q_qd"),),
    "coriolis_matrix": (_sig(WORKSPACE, "d_coriolis", "d_q_qd"),),
    "cmm_time_variation": (_sig(WORKSPACE, "d_out", "d_q_qd"),),
    "dccrba": (_sig(WORKSPACE, "d_dccrba", "d_q"),),
    "frame_jacobian": (_sig(FRAME_KINEMATICS, "d_frame_jacobian", "d_q"),),
    "frame_jacobian_dot": (_sig(FRAME_KINEMATICS, "d_frame_jacobian_dot", "d_q_qd"),),
    "frame_velocity": (_sig(FRAME_KINEMATICS, "d_frame_velocity", "d_q_qd"),),
    "frame_acceleration": (_sig(FRAME_KINEMATICS, "d_frame_acceleration", "d_q_qd"),),
    "frame_velocity_gradient": (_sig(FRAME_KINEMATICS, "d_frame_velocity_gradient", "d_q_qd"),),
    "frame_acceleration_gradient": (_sig(FRAME_KINEMATICS, "d_frame_acceleration_gradient", "d_q_qd"),),
    "osc_inertia": (_sig(WORKSPACE, "d_osc_inertia", "d_q"),),
    "end_effector_pose_runtime": (_sig(RUNTIME_POSE, "d_eePose", "d_q"),),
    "end_effector_pose_gradient_runtime": (_sig(RUNTIME_POSE, "d_eePoseGrad", "d_q"),),
    "multi_target_position": (_sig(WORKSPACE, "d_multi_target_position", "d_q"),),
    "multi_target_position_gradient": (_sig(WORKSPACE, "d_multi_target_position_gradient", "d_q"),),
    "com": (_sig(WORKSPACE, "d_out", "d_q"),),
    "ccrba": (_sig(WORKSPACE, "d_out", "d_q_qd"),),
    "energy": (_sig(GRAVITY, "d_out", "d_q_qd"),),
}

# Kernels of the world-wrench family. They are launched by their own generated
# C-ABI bodies (wrapper_body_gen.gen_world_wrench_block) and keep out of
# SIGNATURES, whose rows are the launch-tuned registry.
WORLD_WRENCH_SIGNATURES = {
    "xfrc_to_link_wrench": (_sig(WRENCH_IN_PLACE, "", "d_q"),),
    "integrator_world_wrench": (_sig(STEP_WORLD, "d_x_kp1", "d_q_qd_u"),),
    "world_wrench_gradient": (_sig(WRENCH_GRADIENT, "d_C", "d_q"),),
    "world_wrench_hessian": (_sig(WRENCH_GRADIENT, "d_H", "d_q"),),
    "world_wrench_jacobian": (_sig(WRENCH_JACOBIAN, "d_G", "d_q"),),
    "world_wrench_gradient_point": (_sig(WRENCH_GRADIENT_POINT, "d_C", "d_q"),),
    "world_wrench_hessian_point": (_sig(WRENCH_GRADIENT_POINT, "d_H", "d_q"),),
}

INTEGRATOR_TYPES = ("EULER", "SEMI_IMPLICIT_EULER", "MIDPOINT", "RK4", "TRAPEZOIDAL", "CONSTANT_ACCELERATION")
_INTEGRATORS = {"integrator", "integrator_gradient", "integrator_with_gradient"}
# Value is the overload index enabled for the MuJoCo convention.
_MUJOCO = {
    "inverse_dynamics": 0,
    "minv": 0,
    "forward_dynamics": 0,
    "aba": 0,
    "crba": 0,
    "end_effector_pose": 0,
    "osc_inertia": 0,
    "end_effector_pose_gradient": 0,
    "end_effector_pose_hessian": 0,
    "inverse_dynamics_gradient": 0,
    "forward_dynamics_gradient": 1,
    "inverse_dynamics_regressor": 0,
    "coriolis_matrix": 0,
    "dccrba": 0,
    "cmm_time_variation": 0,
    "energy": 0,
    "generalized_gravity": 0,
    "nonlinear_effects": 0,
    "kinetic_energy_regressor": 0,
    "com": 0,
    "ccrba": 0,
    "forward_dynamics_parameter_gradient": 0,
    "integrator_with_gradient": 0,
    "idsva_so_world_frame": 0,
    "fdsva_so": 0,
    "integrator": 0,
    "integrator_gradient": 0,
}


def kernel_definition(key, *, single_call_timing=False, overload=0, symbol=None):
    symbol = symbol or key + "_kernel"
    if single_call_timing:
        symbol += "_single_timing"
    brace = "{" if key == "minv" else " {"
    table = SIGNATURES if key in SIGNATURES else WORLD_WRENCH_SIGNATURES
    return table[key][overload].definition(symbol) + brace


def attribute_overloads(*, mujoco=False):
    rows = {}
    for key in (_MUJOCO if mujoco else SIGNATURES):
        signatures = SIGNATURES[key]
        suffixes = ("", "_single_timing")
        if mujoco or key == "forward_dynamics_armature_gradient":
            suffixes = ("",)
        schemes = ("",)
        if key in _INTEGRATORS:
            schemes = INTEGRATOR_TYPES[:2] if mujoco else INTEGRATOR_TYPES
        if mujoco:
            signatures = (signatures[_MUJOCO[key]],)
        variants = []
        for suffix in suffixes:
            for scheme in schemes:
                args = ["T"]
                if scheme:
                    args.append("IntegratorType::" + scheme)
                if mujoco:
                    args.extend(("GRID_DEFAULT_RESOURCE_TIER", "true"))
                symbol = f"{key}_kernel{suffix}<" + ", ".join(args) + ">"
                variants.extend((symbol, sig.pointer()) for sig in signatures)
        rows[key] = variants
    return rows


@dataclass(frozen=True)
class HostSpec:
    """Public host overload and its associated kernel. Tail indentation is part of the header."""
    key: str
    indent: int = 22
    name: str | None = None
    trailing: str = ""

    def declaration(self, single_call_timing, compute_only):
        # idsva_so dispatches to the body/world implementation selected at generation.
        kernel = "idsva_so_body_frame" if self.key == "idsva_so" else self.key
        roles = SIGNATURES[kernel][0].roles
        name = self.name or self.key
        args = ["gridData<T, KIND> *hd_data", "const robotModel<T> *d_robotModel"]
        if "FEXT" in roles:
            args.append("T *d_f_ext")
        if "GRAV" in roles:
            args.append("const T gravity")
        if "DT" in roles:
            args.append("const T dt")
        args.append("const int num_timesteps")
        tail = "const dim3 block_dimms, const dim3 thread_dimms"
        indent = self.indent
        if single_call_timing:
            name += "_single_timing"
            indent += 14
        if compute_only:
            name += "_compute_only"
            indent += 13
            if self.trailing:
                # Runtime-frame hosts rebuild the tail when removing streams.
                indent = self.indent + 13
        else:
            tail += ", cudaStream_t *streams"
        return f"void {name}(" + ", ".join(args) + ",", " " * indent + tail + self.trailing + ") {"
