"""Every CUDA test takes its memcheck command from the shared helper, so none runs unpadded (CPU only)."""
from pathlib import Path

import pytest

from test.cuda_equivalents import sanitizer

TESTS = Path(__file__).resolve().parent
RACECHECK_GATE = "test_cuda_racecheck_floating.py"  # finds the tool beside nvcc and handles unsupported GPUs


def test_memcheck_is_padded_and_fails_the_process(monkeypatch):
    monkeypatch.setattr(sanitizer.shutil, "which", lambda name: f"/tools/{name}")
    command = sanitizer.sanitizer_command()
    assert command[command.index("--padding") + 1] == "4096"
    for tool in ("memcheck", "racecheck", "synccheck"):
        command = sanitizer.sanitizer_command(tool)
        assert command[command.index("--tool") + 1] == tool
        assert int(command[command.index("--error-exitcode") + 1]) != 0
        assert ("--padding" in command) == (tool == "memcheck")


@pytest.mark.parametrize("log, clean", [
    ("========= ERROR SUMMARY: 0 errors", True), ("========= ERROR SUMMARY: 10 errors", False),
    ("========= ERROR SUMMARY: 1 error", False), ("OK", False), ("", False)])
def test_only_an_explicit_clean_summary_passes(log, clean):
    assert (sanitizer.clean_summary() in log) is clean


def test_no_test_builds_its_own_sanitizer_command():
    found = sorted(path.name for path in TESTS.rglob("*.py")
                   if "--error-exitcode" in path.read_text() or '"compute-sanitizer"' in path.read_text()
                   or "'compute-sanitizer'" in path.read_text())
    assert found == sorted([RACECHECK_GATE, "sanitizer.py", Path(__file__).name])
