"""Shared CUDA runner for frame Jacobians and operational-space inertia."""
from __future__ import annotations

from grid_codegen.nvcc_flags import kernel_flags
import contextlib
import os
import shutil
from pathlib import Path
import numpy as np
import pytest
from test.cuda_equivalents.model_codegen import generator_for
from test.cuda_equivalents.command_cache import cached_nvcc_run
from test.cuda_equivalents.cuda_harness import _detect_cuda_arch


RUNNER_SOURCE = Path(__file__).with_name("cuda_frame_jacobian_smoke_runner.cu")
_ALGO_KEYS = ["frame_jacobian", "frame_jacobian_dot", "osc_inertia"]

def _generate_header(project_model, build_dir):
    header = build_dir / "grid.cuh"
    codegen = generator_for(project_model.robot, FILE_NAMESPACE="grid")
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        codegen.gen_all_code(algorithm_list=_ALGO_KEYS, output_path=str(header))
    return header


def _compile_runner(build_dir):
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).exists() and shutil.which("nvcc") is None:
        pytest.skip("nvcc not found; install CUDA Toolkit to run CUDA tests.")
    runner_copy = build_dir / RUNNER_SOURCE.name
    shutil.copyfile(RUNNER_SOURCE, runner_copy)
    arch = _detect_cuda_arch()
    executable = build_dir / "cuda_frame_jacobian_smoke_runner.exe"
    glass_inc = Path(__file__).resolve().parents[2] / "external" / "GLASS" / "include"
    cmd = [
        nvcc, *kernel_flags(),
        "-gencode", f"arch=compute_{arch},code=sm_{arch}",
        f"-I{glass_inc}", "-o", str(executable), str(runner_copy),
    ]
    result = cached_nvcc_run(cmd, cwd=build_dir, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.fail(
            "CUDA frame_jacobian smoke runner compilation failed.\n"
            f"Command: {' '.join(cmd)}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return executable, cmd


def _stdin(target_jid, q, qd):
    rows = [str(int(target_jid)),
            " ".join(f"{v:.9g}" for v in np.asarray(q, dtype=np.float32)),
            " ".join(f"{v:.9g}" for v in np.asarray(qd, dtype=np.float32))]
    return "\n".join(rows) + "\n"
