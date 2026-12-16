"""Model options shared by header generation and the Python compilation surfaces."""
from collections.abc import Iterable
from dataclasses import dataclass


# Both public build paths expose the plant Hessian and frame operations by default.
DEFAULT_ALGORITHMS = (
    "all", "frame_jacobian", "frame_jacobian_dot", "osc_inertia", "frame_velocity",
    "frame_acceleration", "frame_velocity_gradient", "frame_acceleration_gradient",
    "end_effector_pose_runtime", "end_effector_pose_gradient_runtime", "integrator_hessian",
)


def split_algorithm_list(selection):
    if isinstance(selection, str):
        selection = selection.replace(";", ",").split(",")
    return [str(item).strip() for item in selection if str(item).strip()]


@dataclass(frozen=True)
class BuildOptions:
    floating_base: bool = False
    planar_base: bool = False
    algorithm_list: str | Iterable[str] | None = None
    enable_mujoco_kernels: bool = True
    use_joint_dynamics: bool = False
    friction_model: str = "sign"
    friction_width: float | Iterable[float] | None = None
    runtime_inertia: bool = False
    runtime_transform: bool = False
    runtime_joint_dynamics: bool = False
    runtime_armature: bool = False
    armature: float | Iterable[float] | None = None

    def validate_base(self):
        if type(self.planar_base) is not bool:
            raise TypeError("planar_base must be bool")
        if self.floating_base and self.planar_base:
            raise ValueError("floating_base and planar_base are mutually exclusive")

    def code_options(self):
        """Options included in artifact identity. Historically absent keys stay absent."""
        self.validate_base()
        opts = {"floating_base": bool(self.floating_base)}
        for field in ("planar_base", "runtime_inertia", "runtime_transform",
                      "runtime_joint_dynamics", "runtime_armature", "use_joint_dynamics"):
            if getattr(self, field):
                opts[field] = True
        if self.algorithm_list is not None:
            algorithms = split_algorithm_list(self.algorithm_list)
            if not algorithms:
                raise ValueError("algorithm_list must name at least one algorithm or profile")
            opts["algorithm_list"] = sorted(set(algorithms))
        if not self.enable_mujoco_kernels:
            opts["enable_mujoco_kernels"] = False
        if self.armature is not None:
            from .armature import option_vector
            opts["armature"] = option_vector(self.armature)
        if self.friction_model not in ("sign", "tanh"):
            raise ValueError(f"friction_model must be 'sign' or 'tanh', got {self.friction_model!r}")
        if self.friction_model == "tanh" or self.friction_width is not None:
            if not self.use_joint_dynamics:
                raise ValueError("friction_model='tanh' / friction_width require use_joint_dynamics=True")
            if self.friction_model != "tanh":
                raise ValueError("friction_width applies to friction_model='tanh' only")
            opts["friction_model"] = "tanh"
            if self.friction_width is not None:
                try:
                    opts["friction_width"] = [float(w) for w in self.friction_width]
                except TypeError:
                    opts["friction_width"] = float(self.friction_width)
        return opts
