"""CPU-only guard: the cuda harness header cache is one-writer-per-key.

Until 2026-10-01 the harness caches had no writer locking, so the split driver
ran GPU shards strictly one at a time. `_cache_key_lock` (a per-key flock, the
executable_cache idiom) is what makes GRID_SPLIT_SHARD_JOBS>1 sound: two shards
arriving at the same missing key must produce ONE generation, and the second
must read the first's result. The test drives the real `_generate_grid_header`
with the generator stubbed out (no nvcc, no robot) and two contending threads
(flock is per open file description, so threads contend like processes).
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from test.cuda_equivalents import cuda_harness


def test_header_cache_generates_once_under_contention(tmp_path, monkeypatch):
    monkeypatch.setenv("GRID_CUDA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("GRID_CUDA_PROGRESS", "0")
    monkeypatch.delenv("GRID_CUDA_DISABLE_CACHE", raising=False)
    generations = []

    def fake_gen(codegen, project_model, header_path, include_homogenous_transforms,
                 codegen_algorithm_list=None):
        generations.append(threading.get_ident())
        time.sleep(0.4)                         # long enough for the second thread to arrive
        Path(header_path).write_text("// stub header\n")

    monkeypatch.setattr(cuda_harness, "_run_gen_all_code", fake_gen)
    monkeypatch.setattr(cuda_harness, "GRiDCodeGenerator", lambda *a, **k: object())
    monkeypatch.setattr(cuda_harness, "_header_cache_key", lambda *a, **k: "0" * 64)
    model = SimpleNamespace(spec=SimpleNamespace(robot_id="stub"), base_mode="fixed", robot=None)

    results = []

    def worker(i):
        build_dir = tmp_path / f"build{i}"
        build_dir.mkdir()
        results.append(cuda_harness._generate_grid_header(model, None, build_dir, None))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(generations) == 1, "two contenders generated the same key twice (lock not held)"
    assert len(results) == 2
    assert all(path.read_text() == "// stub header\n" for path, _key in results)
    assert (tmp_path / "cache" / "headers" / ("0" * 64) / "grid.cuh").exists()
    assert (tmp_path / "cache" / "headers" / ("0" * 64 + ".lock")).exists()


def test_interrupted_header_write_is_not_reused(tmp_path, monkeypatch):
    """A kill or a full disk in the middle of the write must not leave a header a later run trusts."""
    monkeypatch.setenv("GRID_CUDA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("GRID_CUDA_PROGRESS", "0")
    monkeypatch.delenv("GRID_CUDA_DISABLE_CACHE", raising=False)
    full = [True]

    def fake_gen(codegen, project_model, header_path, include_homogenous_transforms,
                 codegen_algorithm_list=None):
        if full[0]:
            Path(header_path).write_text("// half a hea")
            raise OSError(28, "No space left on device")
        Path(header_path).write_text("// stub header\n")

    monkeypatch.setattr(cuda_harness, "_run_gen_all_code", fake_gen)
    monkeypatch.setattr(cuda_harness, "GRiDCodeGenerator", lambda *a, **k: object())
    monkeypatch.setattr(cuda_harness, "_header_cache_key", lambda *a, **k: "0" * 64)
    model = SimpleNamespace(spec=SimpleNamespace(robot_id="stub"), base_mode="fixed", robot=None)

    with pytest.raises(OSError, match="No space left"):
        cuda_harness._generate_grid_header(model, None, tmp_path, None)
    full[0] = False
    path, _key = cuda_harness._generate_grid_header(model, None, tmp_path, None)
    assert path.read_text() == "// stub header\n"


def test_cache_key_lock_is_exclusive(tmp_path, monkeypatch):
    monkeypatch.setenv("GRID_CUDA_CACHE_DIR", str(tmp_path / "cache"))
    order = []

    def holder():
        with cuda_harness._cache_key_lock("runners", "abc"):
            order.append("a-in")
            time.sleep(0.3)
            order.append("a-out")

    def waiter():
        time.sleep(0.05)
        with cuda_harness._cache_key_lock("runners", "abc"):
            order.append("b-in")

    a, b = threading.Thread(target=holder), threading.Thread(target=waiter)
    a.start(); b.start(); a.join(); b.join()
    assert order == ["a-in", "a-out", "b-in"]


def test_both_header_caches_follow_resolved_sources(tmp_path, monkeypatch):
    """Exercise actual lookups, without compiling or timing a benchmark."""
    import sys

    # The standalone benchmark prepends checkout paths on import.
    monkeypatch.setattr(sys, "path", list(sys.path))
    from test.cuda_equivalents import header_sources as sources
    from test.benchmarks.baselines.grid import run

    monkeypatch.setattr(run, "CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setenv("GRID_BENCH_RECOMPILE", "0")
    monkeypatch.delenv("GRID_BENCH_ALGORITHM_LIST", raising=False)
    urdf = tmp_path / "arm.urdf"
    urdf.write_text('<robot name="arm"/>')
    resolved = SimpleNamespace(urdf_path=urdf, revision="same")
    model = SimpleNamespace(spec=SimpleNamespace(robot_id="arm"), base_mode="fixed",
                            nq=1, nv=1, robot=SimpleNamespace(joints=[]))
    parser = tmp_path / "parser"
    parser.mkdir()
    codegen = tmp_path / "codegen"
    codegen.mkdir()
    monkeypatch.setattr(sources.resources, "package_dir",
                        lambda name: {"URDFParser": parser, "grid_codegen": codegen}[name])
    adapter = tmp_path / "reference_backend.py"
    monkeypatch.setattr(sources.reference_backend, "__file__", str(adapter))
    monkeypatch.setattr(sources.glass, "_glass_root", lambda: tmp_path)
    monkeypatch.setattr(sources.glass, "_GLASS_BASE_FILES", ["vendored.cuh"])
    monkeypatch.setattr(sources.glass, "_glass_commit", lambda: "rev1")
    tables = tmp_path / "tables" / "probe"
    tables.mkdir(parents=True)
    monkeypatch.setattr(sources, "_launch_configs_dir", lambda: tables.parent)
    files = (codegen / "emit.py", parser / "links.py", adapter, tmp_path / "vendored.cuh",
             tables / "device.json", tables.parent / "sources.json")
    for path in files:
        path.write_text("original")
    generated = []

    def generate(**options):
        generated.append(options["algorithm_list"])
        Path(options["output_path"]).write_text(str(len(generated)))

    monkeypatch.setattr(run, "strict_parse_robot", lambda *a, **k: (object(), ""))
    monkeypatch.setattr(run, "GRiDCodeGenerator", lambda *a, **k: SimpleNamespace(gen_all_code=generate))

    def lookup():
        header = run.generate_header(str(urdf), "arm", "fixed", "tip", tmp_path)
        return cuda_harness._header_cache_key(model, resolved, True), header.read_text()

    original = lookup()
    assert lookup() == original and len(generated) == 1
    for path in files:
        path.write_text("modified")
        key, body = lookup()
        assert key != original[0] and body != original[1]
        path.write_text("original")
        assert lookup() == original
    monkeypatch.setattr(sources.glass, "_glass_commit", lambda: "rev2")
    key, body = lookup()
    assert key != original[0] and body != original[1]
    assert len(generated) == len(files) + 2
    monkeypatch.setenv("GRID_BENCH_ALGORITHM_LIST", "inverse_dynamics")
    assert lookup()[1] != body
    assert generated[-1] == ["inverse_dynamics"]
