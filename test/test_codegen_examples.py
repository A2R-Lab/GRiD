"""Runs the documented ``grid-generate`` commands of examples/codegen/README.md (CPU, no compiler).

The README table replaced five scripts that each wrapped one generator call. Every
command in it is executed here as written, and each must produce a header that holds
what its row promises. A row without an expectation fails, so the table cannot grow
an untested command.
"""
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "examples/codegen/README.md"
COMMANDS = re.findall(r"\| `(grid-generate [^`]+)` \|", README.read_text())

# Distinguishing arguments of a row, then the text its header must (True) or must not (False) hold.
EXPECTED = {
    "-t iiwa_joint_ee": {"end_effector_pose_kernel_iiwa_joint_ee": True, "const int NUM_JOINTS = 7;": True},
    "-f --algorithm-list dynamics ": {"forward_dynamics_gradient_kernel": True, "end_effector_pose_kernel": False,
                                      "const int NUM_JOINTS = 19;": True},   # floating go2: 7 base + 12 joints
    "-f --algorithm-list kinematics-derivatives": {"end_effector_pose_hessian_kernel": True,
                                                   "forward_dynamics_kernel": False,
                                                   "const int NUM_JOINTS = 19;": True},
    "-c --collision-res 0.1,0.05": {"config_free": True, "end_effector_pose_kernel_iiwa_joint_ee": False},
    "--runtime-inertia --runtime-transform": {"set_inertia_params": True, "set_transform_params": True,
                                              "config_free": False},
    "--algorithm-list inverse_dynamics_regressor_gradient": {"inverse_dynamics_regressor_gradient_kernel": True,
                                                             "forward_dynamics_kernel": False},
}


def _run(arguments, cwd):
    return subprocess.run([sys.executable, *arguments], cwd=cwd, capture_output=True, text=True)


def test_table_is_found_and_every_row_has_an_expectation():
    assert len(COMMANDS) == len(EXPECTED) == 6
    for command in COMMANDS:
        assert sum(key in command + " " for key in EXPECTED) >= 1, command
    for key in EXPECTED:
        assert sum(key in command + " " for command in COMMANDS) == 1, key


@pytest.mark.parametrize("command", COMMANDS)
def test_documented_command_generates_its_header(command, tmp_path):
    words = shlex.split(command)
    assert words[0] == "grid-generate" and words[-2:] == ["-o", "grid.cuh"]
    arguments = [str(ROOT / word) if word.startswith("grid_assets/") else word for word in words[1:]]
    result = _run(["-m", "grid_codegen.cli", *arguments], tmp_path)   # the module behind the console script
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    header = (tmp_path / "grid.cuh").read_text()
    assert "namespace grid" in header
    checks = [expected for key, expected in EXPECTED.items() if key in command + " "]
    assert checks
    for expected in checks:
        for text, present in expected.items():
            assert (text in header) is present, (command, text)


def test_console_script_is_the_tested_module():
    script = re.search(r'^grid-generate = "([\w.]+):main"$', (ROOT / "pyproject.toml").read_text(), re.M)
    assert script and script.group(1) == "grid_codegen.cli"


def test_multi_target_script_generates_its_header(tmp_path):
    result = _run([str(ROOT / "examples/codegen/generate_multi_target.py"), "--output", "grid.cuh"], tmp_path)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    header = (tmp_path / "grid.cuh").read_text()
    assert "NUM_MULTI_TARGETS = 3" in header and "multi_target_position_gradient_kernel" in header
