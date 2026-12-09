"""The two first-result scripts the documentation shows run as written.

Each is executed as its own process from an empty directory, as a reader
would run it: it loads the model shipped inside grid_rbd, computes forward
dynamics on the GPU and asserts M(q) qdd + c(q, qd) = u itself. The same two
files are run from an installed wheel by tools/check_first_result_wheel.sh.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.python_wrappers

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('script', ['first_result_iiwa14.py', 'first_result_go2.py'])
def test_first_result_script_runs(script, tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / 'examples' / script)], cwd=tmp_path,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'qdd[0] =' in result.stdout and 'max |M qdd + c - u| =' in result.stdout, result.stdout
    assert not any(tmp_path.iterdir()), 'the script wrote into its working directory'
