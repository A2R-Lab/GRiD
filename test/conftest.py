"""GRiD test-suite conftest.

Wires pytest-gpu-proof into the CUDA/wrapper suites without touching every test:
any item already carrying the ``cuda_equivalence`` or ``python_wrappers`` marker
is auto-tagged ``gpu_proof`` so its outcome lands in the signed receipt
(``[tool.gpu_proof] required_marker = "gpu_proof"``). See test/run_gpu_proof.sh.
Items carrying ``fp64_alpha`` are the exception: the fp64 (double precision) tier
is an alpha feature (2026-10-15), its tests run through ``make test-fp64`` and
stay outside the receipt by collection, so they never receive ``gpu_proof``.

The plugin now ships from PyPI (``pytest-gpu-proof`` in install/requirements-dev.txt); it
was previously a vendored ``test/pytest-gpu-proof`` submodule.

★ THE SUITE FLOOR (2026-07-14). The GPU suite has 219 `pytest.skip` sites, ~61 of them a per-file
"nvcc not found" / "not in manifest" / "URDF parse failed" guard. Individually reasonable; collectively
they mean that if nvcc falls off PATH or the model manifest breaks, EVERY CUDA test skips, pytest exits
0, and CI is GREEN while nothing was actually tested. There was no floor. This adds one: when the box is
CAPABLE (nvcc on PATH AND a GPU visible), an environment-guard skip is treated as a HARD FAILURE — a
capable box skipping for "nvcc not found" is a real breakage, not an absent environment. On a genuinely
incapable box (no nvcc / no GPU) the guards skip freely, as before. Escape hatch for a deliberate partial
run: `GRID_TEST_NO_FLOOR=1`.
"""

import os
import re
import shutil
import subprocess

import pytest

from tools.loaded_origin import MixedInstallation, require_one_installation

# XLA's default allocator PREALLOCATES 75% of GPU memory at first backend init
# (24.6 GiB on a 32 GiB card, measured 2026-08-27) — with torch's caching
# allocator on top that was the "accumulation SIGABRT" abort class (~28.0 GiB
# ceiling, re-measured 2026-09-13 under prealloc=ON: guide §7.z9). The old
# mitigation here was PREALLOCATE=false; since the device-pool slab landed
# (GRiD's gridData arena is carved OUT OF XLA's pool — _install_xla_device_pool,
# 2026-09-09) the proper fix is to keep XLA's fast preallocating allocator ON
# but BOUNDED: 35% of a 32 GiB card = 11.2 GiB, comfortably above the measured
# jax working sets (humanoid armD peak 4.2 GiB total process) while leaving
# torch's allocator the rest of the card. Must be set before the first jax
# import anywhere in the process; conftest import is the earliest hook we own.
# setdefault so an explicit caller choice still wins.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.35")

_GPU_PROOF_SOURCE_MARKERS = ("cuda_equivalence", "python_wrappers")

# Skip reasons that CANNOT legitimately fire on a capable box — they mean the toolchain, the model
# manifest, or a VENDORED asset broke. (Hardware-limit skips like "shared-memory request > cap" or
# "too many resources requested for launch" are REAL even when capable, use different wording, and are
# deliberately NOT matched here.)
_ENV_GUARD_SKIP = re.compile(
    # Keep in step with the harness's own wording (test/test_suite_floor.py pins the real strings).
    r"nvcc (was )?not found|nvcc not on PATH|nvcc (is )?(unavailable|not available)|"
    r"CUDA runtime (is )?unavailable|"
    r"not (found )?in (the )?(robot )?manifest|Could not resolve manifest|"
    r"URDF (parse failed|fixture not present|not present)|\.urdf not (found|vendored)",
    re.IGNORECASE,
)


def _box_is_capable() -> bool:
    """nvcc on PATH AND at least one GPU visible. Cached on first call."""
    if getattr(_box_is_capable, "_cached", None) is None:
        capable = shutil.which("nvcc") is not None
        if capable:
            try:
                out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
                capable = out.returncode == 0 and "GPU" in out.stdout
            except Exception:
                capable = False
        _box_is_capable._cached = capable
    return _box_is_capable._cached


def pytest_configure(config):
    """Refuse a session that takes GRiD from two places, and say in the header where it comes from.

    pytest puts this checkout first on its own path, so an installed wheel or another checkout can
    supply grid_rbd while grid_codegen comes from here. A mix that is meant is declared as
    GRID_TEST_DECLARED_ORIGINS=grid_assets=/path/to/checkout (more entries separated by a colon)."""
    entries = [e for e in os.environ.get("GRID_TEST_DECLARED_ORIGINS", "").split(os.pathsep) if e]
    for entry in entries:
        name, _, place = entry.partition("=")
        if not name or not place:
            raise pytest.UsageError(f"GRID_TEST_DECLARED_ORIGINS has the entry {entry!r}. Each entry is a package and the "
                                    "folder it is meant to come from, as in grid_assets=/path/to/checkout")
    try:
        config._grid_origins = require_one_installation(dict(e.split("=", 1) for e in entries))
    except MixedInstallation as error:
        raise pytest.UsageError(str(error)) from None


def pytest_report_header(config):
    return config._grid_origins


def pytest_collection_modifyitems(config, items):
    """Auto-apply the ``gpu_proof`` marker to every CUDA/wrapper equivalence item.

    Keeps the receipt's membership in lockstep with the existing marker taxonomy:
    add a new cuda_equivalence/python_wrappers test and it is covered automatically,
    with no per-test ``@pytest.mark.gpu_proof`` to remember. An item that carries
    ``fp64_alpha`` (the alpha-tier fp64 lane, ``make test-fp64``) is left alone, so
    the receipt excludes the lane by collection rather than by a skip.
    """
    for item in items:
        if item.get_closest_marker("fp64_alpha"):
            continue
        if any(item.get_closest_marker(name) for name in _GPU_PROOF_SOURCE_MARKERS):
            item.add_marker(pytest.mark.gpu_proof)


def pytest_runtest_logreport(report):
    """Record environment-guard skips so the session-floor can fail on them (capable box only)."""
    if report.when != "setup" and report.when != "call":
        return
    if report.skipped and isinstance(report.longrepr, tuple):
        # longrepr for a skip is (path, lineno, "Skipped: <reason>")
        reason = report.longrepr[2]
        if _ENV_GUARD_SKIP.search(reason):
            _ENV_GUARD_SKIPS.append(f"{report.nodeid}: {reason}")


_ENV_GUARD_SKIPS: list[str] = []


def pytest_sessionfinish(session, exitstatus):
    """THE FLOOR: on a capable box, any environment-guard skip fails the session."""
    if os.environ.get("GRID_TEST_NO_FLOOR") == "1":
        return
    if not _ENV_GUARD_SKIPS or not _box_is_capable():
        return
    n = len(_ENV_GUARD_SKIPS)
    session.exitstatus = 1
    shown = "\n  ".join(_ENV_GUARD_SKIPS[:15])
    more = f"\n  ... and {n - 15} more" if n > 15 else ""
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_sep("=", "SUITE FLOOR VIOLATED", red=True, bold=True)
        reporter.write_line(
            f"{n} test(s) skipped for an ENVIRONMENT-GUARD reason on a CAPABLE box (nvcc + GPU present).\n"
            f"On a capable box these guards must not fire — they mean the toolchain, the model manifest, "
            f"or a vendored asset is broken, and a green run would be testing NOTHING. Fix the breakage "
            f"(or set GRID_TEST_NO_FLOOR=1 for a deliberate partial run):\n  {shown}{more}"
        )


@pytest.fixture(autouse=True, scope="session")
def _no_machine_build_record(tmp_path_factory):
    """Tests of the split driver must not read this machine's record of past
    wrapper builds (test/build_ledger.py): point it at an empty place."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_ledger
    original = build_ledger.LEDGER_PATH
    build_ledger.LEDGER_PATH = tmp_path_factory.mktemp("build_ledger") / "wrapper_builds.json"
    yield
    build_ledger.LEDGER_PATH = original
