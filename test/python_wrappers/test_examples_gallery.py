"""Runs every shipped example script the way a reader runs it.

Each script is started as its own process from an empty directory and must exit
with status zero. The scripts end on their own check, so a zero status means the
example's claim held on this GPU, and a script that writes into its working
directory fails.

``INVENTORY`` names every file under ``examples/`` and what stands behind it.
``test/test_examples_inventory.py`` (CPU) fails when a file has no entry, when an
entry has no file, or when the lane an entry names does not mention the file.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.python_wrappers

ROOT = Path(__file__).resolve().parents[2]

# kind, detail:
#   "run", [arguments]   this module runs the file in a fresh process
#   "lane", test file    that test runs the file and names it
#   "notebook", None     the notebook lane runs it (examples/notebooks/conftest.py)
#   "part", owner        a source or helper that the example `owner` reads; `owner` is run by a lane
#   "text", None         documentation or repository metadata
INVENTORY = {
    "examples/README.md": ("text", None),
    "examples/preview_go2.py": ("lane", "docs/test_doc_examples.py"),
    "examples/first_result_iiwa14.py": ("lane", "test/python_wrappers/test_first_result_examples.py"),
    "examples/first_result_go2.py": ("lane", "test/python_wrappers/test_first_result_examples.py"),

    "examples/python/named_ee_targets.py": ("run", []),
    "examples/python/tool_payload.py": ("run", []),
    "examples/python/runtime_params.py": ("run", []),
    "examples/python/system_identification.py": ("run", []),
    "examples/python/torch_cuda_graphs.py": ("run", []),
    "examples/python/ik_gradient_descent.py": ("run", []),
    "examples/python/armature_identification.py": ("run", []),
    "examples/python/mujoco_convention.py": ("lane", "test/python_wrappers/test_examples_gallery_new.py"),
    "examples/python/joint_dynamics_and_armature.py": ("lane", "test/python_wrappers/test_examples_gallery_new.py"),
    "examples/python/mimic_and_ball_joints.py": ("lane", "test/python_wrappers/test_examples_gallery_new.py"),
    "examples/python/performance_knobs.py": ("lane", "test/python_wrappers/test_examples_gallery_new.py"),
    "examples/python/go2_self_clearance.py": ("run", []),
    "examples/python/go2_self_clearance.cu": ("part", "examples/python/go2_self_clearance.py"),

    "examples/cuda/README.md": ("text", None),
    "examples/cuda/wrapper_types.md": ("text", None),
    "examples/cuda/.gitignore": ("text", None),
    "examples/cuda/build_and_validate.sh": ("run", []),
    "examples/cuda/inverse_dynamics_kernel_example.cu": ("part", "examples/cuda/build_and_validate.sh"),
    "examples/cuda/idsva_so_host_example.cu": ("part", "examples/cuda/build_and_validate.sh"),
    "examples/cuda/validate.py": ("part", "examples/cuda/build_and_validate.sh"),
    "examples/cuda/validate_so.py": ("part", "examples/cuda/build_and_validate.sh"),
    # Check both implementations once, even when the GPU is shared.
    "examples/cuda/fused_control_step/build_and_time.sh": ("run", ["--batch", "16", "--correctness-only"]),
    "examples/cuda/fused_control_step/fused_control_step.cu":
        ("part", "examples/cuda/fused_control_step/build_and_time.sh"),

    "examples/codegen/README.md": ("lane", "test/test_codegen_examples.py"),
    "examples/codegen/generate_multi_target.py": ("lane", "test/test_codegen_examples.py"),

    "examples/notebooks/README.md": ("text", None),
    "examples/notebooks/conftest.py": ("text", None),
    "examples/notebooks/01_quickstart_iiwa14.ipynb": ("notebook", None),
    "examples/notebooks/02_kinematics.ipynb": ("notebook", None),
    "examples/notebooks/03_gradients_secondorder.ipynb": ("notebook", None),
    "examples/notebooks/04_jax_backend.ipynb": ("notebook", None),
    "examples/notebooks/05_autograd_torch.ipynb": ("notebook", None),
    # Also run by test_examples_gallery_new.py, with the two negative controls of its closing check.
    "examples/notebooks/06_floating_base_contacts.ipynb": ("notebook", None),
    "examples/notebooks/07_plant_control.ipynb": ("notebook", None),
    "examples/notebooks/08_inline_cuda.ipynb": ("notebook", None),
}

SCRIPTS = sorted(path for path, (kind, _) in INVENTORY.items() if kind == "run")


def test_gallery_is_not_empty():
    assert len(SCRIPTS) >= 10, SCRIPTS


@pytest.mark.parametrize("script", SCRIPTS)
def test_example_runs(script, tmp_path):
    arguments = INVENTORY[script][1]
    program = ["bash"] if script.endswith(".sh") else [sys.executable]
    environment = {**os.environ, "PYTHON": sys.executable}   # the shell scripts default to .venv/bin/python
    result = subprocess.run([*program, str(ROOT / script), *arguments], cwd=tmp_path, env=environment,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    if "--correctness-only" in arguments:
        assert "correctness: fused vs layered" in result.stdout
        assert "timing:" not in result.stdout
    assert not any(tmp_path.iterdir()), "the example wrote into its working directory"
