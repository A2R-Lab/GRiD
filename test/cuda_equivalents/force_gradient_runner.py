"""Shared CUDA runner for external force derivatives."""
from __future__ import annotations

from grid_codegen.nvcc_flags import kernel_flags
import os
import shutil
import subprocess
from pathlib import Path
import pytest
from test.cuda_equivalents.model_codegen import generator_for
from test.cuda_equivalents.command_cache import cached_nvcc_run
from test.cuda_equivalents.cuda_harness import _detect_cuda_arch, GPU_UNAVAILABLE_PATTERNS


RUNNER_SOURCE = Path(__file__).with_name("cuda_f_ext_gradient_runner.cu")

def _gen_and_compile(proj, build_dir, floating_base, codegen_profile="all"):
    header = build_dir / "grid.cuh"
    codegen = generator_for(
        proj.robot, DEBUG_MODE=False, NEED_PRINT_MAT=True, FILE_NAMESPACE="grid"
    )
    import contextlib
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        codegen.gen_all_code(include_homogenous_transforms=True, output_path=str(header),
                             codegen_profile=codegen_profile)
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).exists():
        pytest.skip("nvcc not found; install CUDA Toolkit to run CUDA equivalence tests.")
    arch = _detect_cuda_arch()
    runner_copy = build_dir / RUNNER_SOURCE.name
    shutil.copyfile(RUNNER_SOURCE, runner_copy)
    exe = build_dir / "cuda_f_ext_gradient_runner.exe"
    cmd = [
        nvcc, *kernel_flags(),
        f"-DGRID_CUDA_FLOATING_BASE={1 if floating_base else 0}",
        "-DGRID_CUDA_LINALG_BACKEND=GRID_LINALG_GLASS",
        "-I", str(Path(__file__).resolve().parents[2]),
        "-gencode", f"arch=compute_{arch},code=sm_{arch}",
        "-gencode", f"arch=compute_{arch},code=compute_{arch}",
        "-o", str(exe), str(runner_copy),
    ]
    result = cached_nvcc_run(cmd, cwd=build_dir, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.fail(f"compile failed:\n{' '.join(cmd)}\n{result.stdout}\n{result.stderr}")
    return exe


def _run(exe, stdin_text):
    result = subprocess.run(
        [str(exe)], input=stdin_text, cwd=exe.parent, capture_output=True, text=True,
    )
    combined = f"{result.stdout}\n{result.stderr}".lower()
    if result.returncode != 0:
        if any(p in combined for p in GPU_UNAVAILABLE_PATTERNS):
            pytest.skip("CUDA runtime unavailable.")
        if "shared-memory request" in combined and "this device supports" in combined:
            pytest.skip("Kernel smem request exceeds this GPU's per-block cap.")
        pytest.fail(f"runner failed:\n{result.stdout}\n{result.stderr}")
    return result.stdout
