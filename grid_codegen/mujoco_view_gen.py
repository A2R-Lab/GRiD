"""Generate the shared Python MuJoCo view forwards from the registered ABI.

The classes retain their signatures and help text in source, so IDEs and help()
see ordinary Python methods. Cost methods without an ABI row stay handwritten.
"""
import ast
from pathlib import Path
import sys

from .abi_specs import ABI_SPECS, surface_signature

VIEW_PATH = Path(__file__).resolve().parents[1] / "bindings/grid_rbd/_surface_common.py"
VALUE_KEYS = ("inverse_dynamics", "forward_dynamics", "aba", "crba", "minv",
              "com", "ccrba", "energy", "kinetic_energy_regressor", "potential_energy_regressor")
DERIVATIVE_KEYS = ("end_effector_pose", "end_effector_pose_gradient", "end_effector_pose_hessian",
                   "inverse_dynamics_regressor", "inverse_dynamics_gradient", "forward_dynamics_gradient",
                   "idsva_so", "fdsva_so", "integrator", "integrator_gradient", "plant_step",
                   "plant_step_gradient")
_FORCE_INPUTS = {"inverse_dynamics", "forward_dynamics", "aba", "integrator", "plant_step",
                 "inverse_dynamics_gradient", "forward_dynamics_gradient", "idsva_so", "fdsva_so",
                 "integrator_gradient", "plant_step_gradient"}


def view_method(key, doc):
    spec = ABI_SPECS[key]
    cabi = surface_signature(spec, "cabi")
    inputs = cabi[:cabi.index("batch") - 1]
    aliases = {"q": "qpos", "qd": "qvel", "qdd": "qacc", "qdd_opt": "qacc",
               "u": "u" if "x" in inputs else "qfrc"}
    args = [aliases.get(name, name) for name in inputs]
    params = ["qacc=None" if name == "qacc" else name for name in args]
    if spec.takes_dt_it:
        args.append("dt")
        params.append("dt")
    keywords = []
    if spec.takes_dt_it:
        keywords.append(("integrator_type", 'integrator_type: str = "euler"'))
    if spec.takes_gravity:
        keywords.append(("gravity", "gravity: float = -9.81"))
    if key in _FORCE_INPUTS:
        keywords.append(("f_ext", "f_ext=None"))
        keywords.append(("wrench_convention", 'wrench_convention: str = "mujoco_world_com"'))
        keywords.append(("point", "point=None"))
    if keywords:
        params += ["*", *(decl for _, decl in keywords)]
    args += [f"{name}={name}" for name, _ in keywords] + ['_convention="mujoco"']
    return (f"    def {key}(self, {', '.join(params)}):\n"
            f'        """{doc}"""\n'
            f"        return self._h.{key}({', '.join(args)})\n")


def render(text):
    lines = text.splitlines(keepends=True)
    edits = []
    classes = {node.name: node for node in ast.parse(text).body if isinstance(node, ast.ClassDef)}
    for cls, keys in (("MujocoViewBase", VALUE_KEYS), ("MujocoDerivativeViewMixin", DERIVATIVE_KEYS)):
        methods = {node.name: node for node in classes[cls].body if isinstance(node, ast.FunctionDef)}
        for key in keys:
            method = methods[key]
            edits.append((method.lineno - 1, method.end_lineno,
                          view_method(key, ast.get_docstring(method, clean=False))))
    for start, end, body in sorted(edits, reverse=True):
        lines[start:end] = [body]
    return "".join(lines)


if __name__ == "__main__":
    original = VIEW_PATH.read_text()
    generated = render(original)
    if "--check" in sys.argv:
        if original != generated:
            sys.exit("The MuJoCo view has drifted. Regenerate with make gen.")
    elif original != generated:
        VIEW_PATH.write_text(generated)
