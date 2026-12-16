"""Shared header for the Newton and PSD-clamped end-effector cost checks."""
import contextlib
import os

from grid_codegen import GRiDCodeGenerator


def generate_ee_cost_header(project_model, build_dir):
    # Both runners need the end-effector pose, gradient and analytic Hessian.
    header = build_dir / "grid.cuh"
    codegen = GRiDCodeGenerator(project_model.robot, FILE_NAMESPACE="grid")
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        codegen.gen_all_code(codegen_profile="kinematics-derivatives", output_path=str(header))
    return header
