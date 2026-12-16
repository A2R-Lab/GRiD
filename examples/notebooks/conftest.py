"""The notebook lane: every notebook in this directory, executed end to end.

Run it with ``pytest --nbval-lax examples/notebooks/`` (``make test-notebooks``).
Each notebook starts a fresh kernel and ends on an ``assert`` cell. The lane
needs a CUDA GPU, ``nvcc`` on PATH, ``grid_rbd`` and ``nbval``.

The lane does not skip. A missing prerequisite is an error, a notebook that
reports a skip fails the session, and a run of the whole directory fails when a
notebook file on disk was not collected or when ``-k`` or ``-m`` deselected one
of its cells. To run one notebook, name its file. ``REQUIRED`` is the set the
release checklist expects; the directory must hold exactly those.
"""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REQUIRED = (
    "01_quickstart_iiwa14.ipynb",
    "02_kinematics.ipynb",
    "03_gradients_secondorder.ipynb",
    "04_jax_backend.ipynb",
    "05_autograd_torch.ipynb",
    "06_floating_base_contacts.ipynb",
    "07_plant_control.ipynb",
    "08_inline_cuda.ipynb",
)
_skipped: list[str] = []
_deselected: list[str] = []
_whole_directory = False


def _is_notebook(node) -> bool:
    return str(getattr(node, "fspath", "")).endswith(".ipynb")


def _missing():
    reasons = []
    if importlib.util.find_spec("grid_rbd") is None:
        reasons.append("grid_rbd is not installed (pip install -e .)")
    if shutil.which("nvcc") is None:
        reasons.append("nvcc is not on PATH")
    return reasons


def pytest_collectstart(collector):
    if _is_notebook(collector) and _missing():
        raise pytest.UsageError("the notebook lane cannot run: " + "; ".join(_missing()))


def pytest_collection_modifyitems(config, items):
    collected = set()
    for item in items:
        if _is_notebook(item):
            item.add_marker(pytest.mark.notebooks)
            collected.add(Path(str(item.fspath)).name)
    if not collected:
        return
    on_disk = {path.name for path in HERE.glob("*.ipynb")}
    if on_disk != set(REQUIRED):
        raise pytest.UsageError(f"notebooks on disk {sorted(on_disk)} differ from REQUIRED {sorted(REQUIRED)}")
    global _whole_directory
    _whole_directory = any(Path(str(arg).split("::")[0]).resolve() in (HERE, *HERE.parents) for arg in config.args)
    if _whole_directory and collected != on_disk:
        raise pytest.UsageError(f"notebooks not collected: {sorted(on_disk - collected)}")


def pytest_deselected(items):
    _deselected.extend(item.nodeid for item in items if _is_notebook(item))


def pytest_runtest_logreport(report):
    if report.skipped and str(report.nodeid).split("::")[0].endswith(".ipynb"):
        _skipped.append(report.nodeid)


def pytest_sessionfinish(session, exitstatus):
    problems = []
    if _skipped:
        problems.append(f"{len(_skipped)} notebook cells were skipped, first {_skipped[0]}")
    if _whole_directory and _deselected:
        problems.append(f"{len(_deselected)} notebook cells were deselected in a run of the whole directory")
    if problems and session.exitstatus == 0:
        print("\nnotebook lane: " + "; ".join(problems))
        session.exitstatus = 1
