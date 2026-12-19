"""Runs the gallery commands the way a reader runs it.

Each script is started as its own process from an empty directory and must exit
with status zero. The scripts end on their own check, so a zero status means the
example's claim held on this GPU, and a script that writes into its working
directory fails.

Only commands executed here belong in this file. The CPU inventory in
test/test_examples_inventory.py also accounts for files run by other lanes.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.python_wrappers

ROOT = Path(__file__).resolve().parents[2]

# Keep the fused example in correctness-only mode on shared GPUs.
COMMANDS = {
    "examples/python/named_ee_targets.py": [],
    "examples/python/tool_payload.py": [],
    "examples/python/runtime_params.py": [],
    "examples/python/system_identification.py": [],
    "examples/python/torch_cuda_graphs.py": [],
    "examples/python/ik_gradient_descent.py": [],
    "examples/python/armature_identification.py": [],
    "examples/python/go2_self_clearance.py": [],
    "examples/cuda/build_and_validate.sh": [],
    "examples/cuda/fused_control_step/build_and_time.sh": ["--batch", "16", "--correctness-only"],
}
SCRIPTS = sorted(COMMANDS)


def test_gallery_is_not_empty():
    assert len(SCRIPTS) >= 10, SCRIPTS


@pytest.mark.parametrize("script", SCRIPTS)
def test_example_runs(script, tmp_path):
    arguments = COMMANDS[script]
    program = ["bash"] if script.endswith(".sh") else [sys.executable]
    environment = {**os.environ, "PYTHON": sys.executable}   # the shell scripts default to .venv/bin/python
    result = subprocess.run([*program, str(ROOT / script), *arguments], cwd=tmp_path, env=environment,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    if "--correctness-only" in arguments:
        assert "correctness: fused vs layered" in result.stdout
        assert "timing:" not in result.stdout
    assert not any(tmp_path.iterdir()), "the example wrote into its working directory"
