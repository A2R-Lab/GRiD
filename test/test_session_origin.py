"""Who calls the import-origin guard: the test session and the receipt launcher. CPU only."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from test import run_validation as launcher

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def wheel(tmp_path):
    """Enough of an installed grid_rbd to be found. The session check imports nothing."""
    site = tmp_path / "site"
    (site / "grid_rbd").mkdir(parents=True)
    (site / "grid_rbd/__init__.py").write_text("raise SystemExit('the check imported it')\n")
    (site / "grid_rbd-0.0.1.dist-info").mkdir()
    return site


def session(first="", declared=""):
    path = os.pathsep.join(filter(None, (str(first), os.environ.get("PYTHONPATH", ""))))
    env = {**os.environ, "PYTHONPATH": path, "GRID_TEST_DECLARED_ORIGINS": declared, "PYTHONDONTWRITEBYTECODE": "1"}
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--collect-only", "test/test_suite_floor.py"],
                         cwd=ROOT, env=env, capture_output=True, text=True)
    return run.returncode, run.stdout + run.stderr


def test_a_session_from_one_checkout_says_where_grid_comes_from():
    rc, out = session()
    assert rc == 0 and f"grid_rbd would load from {ROOT / 'bindings/grid_rbd'}" in out and "grid_rbd._core sha256" in out, out


def test_a_session_that_mixes_two_installations_is_refused_unless_declared(wheel):
    rc, out = session(wheel)
    assert rc == pytest.ExitCode.USAGE_ERROR and "more than one installation" in out and str(wheel) in out, out
    rc, out = session(wheel, declared=f"grid_rbd={wheel}")
    assert rc == 0 and f"grid_rbd declared from {wheel}" in out, out


@pytest.mark.parametrize("entry", ["grid_rbd", "grid_rbd=", "=/some/where"])
def test_a_malformed_declaration_is_a_usage_error(entry):
    rc, out = session(declared=entry)
    assert rc == pytest.ExitCode.USAGE_ERROR and f"has the entry {entry!r}" in out, out
    assert "INTERNALERROR" not in out and "Traceback" not in out, out


def test_the_launcher_asks_the_guard_for_a_rebuild(tmp_path, monkeypatch):
    """Stand-in scripts in a stand-in checkout: this checks what is run and what is passed on."""
    (tmp_path / "test").mkdir()
    (tmp_path / "tools").mkdir()
    first, second = tmp_path / "test/installed_extension.py", tmp_path / "tools/check_import_origin.py"
    first.write_text("")
    second.write_text("import os, sys\n"
                      "assert sys.argv[1:4] == ['--root', os.getcwd(), '--rebuild-in'] and os.listdir(sys.argv[4]) == []\n")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    assert launcher.installed_extension_problems() == ""
    second.write_text("print('FAIL rebuild: another pybind11')\nraise SystemExit(1)\n")
    assert launcher.installed_extension_problems() == "FAIL rebuild: another pybind11"
    first.write_text("print('lacks 1 binding')\nraise SystemExit(1)\n")
    assert launcher.installed_extension_problems() == "lacks 1 binding\nFAIL rebuild: another pybind11"
