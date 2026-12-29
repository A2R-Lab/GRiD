"""Two-stage bindings cache: key completeness + stage-1 hit validation
(audit W05, 2026-09-22) and manifest lost-update (W06).

CPU-only: ``generate_sources`` / ``compile_sources`` are replaced by stubs that
write the files the store expects, so every case runs without nvcc or a GPU.
The stubs COUNT their calls — that is the whole assertion surface:

    stage-1 hit   -> neither called
    stage-1 miss, identical bytes -> generate called, compile NOT called
    stage-1 miss, new bytes       -> both called
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import grid_rbd
from grid_rbd import _cache

from test.wrapper_build_stubs import (ARCH, URDF, _HandleStub, _clean_generation_env, _warm, stubs)


def _bykey_entries(cache_dir):
    return sorted(p.name for p in (cache_dir / "bykey").iterdir()
                  if not p.name.startswith("."))


# ─── the three reuse regimes ────────────────────────────────────────────────

def test_cold_then_warm_hit_skips_both_halves(stubs):
    key, so, meta = _warm(stubs)
    assert (stubs.generate_calls, stubs.compile_calls) == (1, 1)
    assert so.exists() and (so.parent / _cache.BUILD_INPUTS_FILE).exists()
    key2, so2, _ = _warm(stubs)
    assert (key2, so2) == (key, so)
    assert (stubs.generate_calls, stubs.compile_calls) == (1, 1)


@pytest.mark.parametrize("name,value", [
    ("CPATH", "include"), ("C_INCLUDE_PATH", ""), ("CPLUS_INCLUDE_PATH", "a:b"),
    ("NVCC_PREPEND_FLAGS", "-Irelative"), ("NVCC_APPEND_FLAGS", "--include-path=/headers"),
])
def test_implicit_include_environment_registers_fresh_named_artifacts(stubs, monkeypatch, name, value):
    original, original_path, _ = _warm(stubs)
    pointers = _bykey_entries(stubs.cache_dir)
    monkeypatch.setenv(name, value)
    plan = _warm(stubs, plan_only=True)
    assert not plan["cached"] and plan["content_key"] is None
    assert plan["stale_reasons"] == [f"untracked compiler environment: {name}"]
    assert (stubs.generate_calls, stubs.compile_calls) == (1, 1)
    first, first_path, _ = _warm(stubs)
    second, second_path, _ = _warm(stubs)
    assert len({original, first, second}) == 3
    assert all(path.is_file() for path in (original_path, first_path, second_path))
    assert _get(stubs, monkeypatch).so_path == str(second_path)
    assert _bykey_entries(stubs.cache_dir) == pointers
    monkeypatch.delenv(name)
    assert _warm(stubs)[:2] == (original, original_path)
    assert (stubs.generate_calls, stubs.compile_calls) == (3, 3)


@pytest.mark.parametrize("name", _cache._NVCC_FLAG_ENV)
def test_nvcc_scalar_flags_reuse_and_rekey_registration_and_content(stubs, monkeypatch, name):
    keys = []
    for value in ("-DVALUE=1 -O2", "-DVALUE=2 -O2"):
        monkeypatch.setenv(name, value)
        before = _warm(stubs, plan_only=True)
        assert before["build_identity"]["nvcc_flag_environment"][name] == value
        assert not before["cached"]
        key, so, _ = _warm(stubs)
        assert _warm(stubs)[:2] == (key, so)
        keys.append(key)
    assert keys[0] != keys[1]
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 2)


def test_build_key_epoch_preserves_named_loads_but_rebuilds_on_registration(stubs, monkeypatch):
    with monkeypatch.context() as previous:
        previous.setattr(_cache, "_WRAPPER_BUILD_KEY_EPOCH", b"old")
        old, old_path, _ = _warm(stubs)
    assert _get(stubs, monkeypatch).so_path == str(old_path)
    assert not _warm(stubs, plan_only=True)["cached"]
    assert _warm(stubs)[0] != old
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 2)


def test_codegen_edit_with_identical_bytes_skips_nvcc(stubs, monkeypatch):
    key, so, _ = _warm(stubs)
    # A codegen-tree edit rotates the stage-1 key (source-tree hash) but the
    # emitted bytes are unchanged -> generation-only reuse of the same entry.
    monkeypatch.setattr(_cache, "_codegen_source_hash", lambda: "edited-tree")
    key2, so2, _ = _warm(stubs)
    assert (key2, so2) == (key, so)
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 1)


def test_emission_change_rebuilds(stubs, monkeypatch):
    key, so, _ = _warm(stubs)
    monkeypatch.setattr(_cache, "_codegen_source_hash", lambda: "edited-tree")
    stubs.emitted = "// grid.cuh v2\n"
    key2, so2, _ = _warm(stubs)
    assert key2 != key and so2 != so
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 2)


# ─── W05: every identity input rotates the stage-1 key ──────────────────────

IDENTITY_KNOBS = [
    ("nvcc", lambda mp: mp.setattr(_cache, "_nvcc_identity", lambda: "/other/nvcc:99.0")),
    ("host_cxx", lambda mp: mp.setattr(_cache, "_wrapper_host_tag", lambda: "/other/c++:1.0")),
    ("glass_content", lambda mp: mp.setattr(_cache, "_glass_content_hash", lambda: "dirty" * 8)),
    ("compile_py", lambda mp: mp.setattr(_cache, "_compile_source_hash", lambda: "edited")),
    ("wrapper_template", lambda mp: mp.setattr(_cache, "_wrapper_template_hash", lambda: "edited")),
    ("torch_abi", lambda mp: mp.setattr(_cache, "_torch_abi_tag", lambda: "torch=0.0,cxxabi=0")),
    ("jax_ffi", lambda mp: mp.setattr(_cache, "_jax_ffi_tag", lambda: "jaxffi=0.0")),
    ("env:GRID_CUDA_TARGET_SHARED_MEM_BYTES",
     lambda mp: mp.setenv("GRID_CUDA_TARGET_SHARED_MEM_BYTES", "65536")),
    ("env:GRID_CUDA_TARGET_LITE_SHARED_MEM_BYTES",
     lambda mp: mp.setenv("GRID_CUDA_TARGET_LITE_SHARED_MEM_BYTES", "32768")),
    ("env:GRID_CUDA_SHARED_MEM_TYPE_SIZE_BYTES",
     lambda mp: mp.setenv("GRID_CUDA_SHARED_MEM_TYPE_SIZE_BYTES", "8")),
    ("env:GRID_NO_LICM_BARRIER", lambda mp: mp.setenv("GRID_NO_LICM_BARRIER", "1")),
    ("env:GRID_RBD_CUDA_ARCHS", lambda mp: mp.setenv(_cache.CUDA_ARCHS_ENV, "86,120")),   # multi-arch build
]


@pytest.mark.parametrize("label,mutate", IDENTITY_KNOBS, ids=[k for k, _ in IDENTITY_KNOBS])
def test_identity_input_rotates_stage1_key(stubs, monkeypatch, label, mutate):
    key, so, _ = _warm(stubs)
    before = _bykey_entries(stubs.cache_dir)
    mutate(monkeypatch)
    _warm(stubs)
    after = _bykey_entries(stubs.cache_dir)
    assert len(after) == len(before) + 1, f"{label}: stage-1 key did not rotate"
    assert stubs.generate_calls == 2, f"{label}: the warm pointer was reused"


# ─── W05: a stage-1 pointer is validated, never trusted blindly ─────────────

def test_stale_pointer_is_rejected_not_returned(stubs, monkeypatch):
    """Simulate a pointer recorded by ANOTHER toolchain: same stage-1 key on
    disk (as an older key schema would have produced), but the entry's
    build_inputs.json disagrees with the current identity."""
    key, so, _ = _warm(stubs)
    rec = json.loads((so.parent / _cache.BUILD_INPUTS_FILE).read_text())
    rec["nvcc"] = "/old/nvcc:11.0"
    (so.parent / _cache.BUILD_INPUTS_FILE).write_text(json.dumps(rec))
    _warm(stubs)
    assert stubs.generate_calls == 2, "stale pointer handed back the old .so"
    # The regenerated bytes are identical -> content key re-hits the entry,
    # no nvcc, and the sidecar is left as the entry's own record.
    assert stubs.compile_calls == 1


def _get(stubs, monkeypatch, name="probe", arch=ARCH):
    monkeypatch.setattr(grid_rbd, "RobotHandle", _HandleStub)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: arch)
    h = grid_rbd.get_robot(name, cache_dir=stubs.cache_dir)
    return h


def test_get_robot_loads_a_registered_entry_and_refuses_an_incompatible_one(stubs, monkeypatch):
    """get_robot validates the LOAD subset of the identity (2026-09-24): a
    provenance change (nvcc) still loads; a wrapper/ABI/arch change or a
    missing sidecar raises StaleRobotError with the reasons, never an
    undefined-symbol crash from a stale .so."""
    key, so, _ = _warm(stubs)
    assert _get(stubs, monkeypatch).so_path == str(so)
    sidecar = so.parent / _cache.BUILD_INPUTS_FILE
    rec = json.loads(sidecar.read_text())
    sidecar.write_text(json.dumps(dict(rec, nvcc="/old/nvcc:11.0")))
    assert _get(stubs, monkeypatch).so_path == str(so), "provenance is not a load blocker"
    sidecar.write_text(json.dumps(dict(rec, wrapper_template="deadbeef")))
    with pytest.raises(grid_rbd.StaleRobotError) as ei:
        _get(stubs, monkeypatch)
    assert ei.value.reasons == [f"wrapper_template: recorded 'deadbeef' != current {rec['wrapper_template']!r}"]
    assert "register_robot" in str(ei.value)
    sidecar.unlink()
    with pytest.raises(grid_rbd.StaleRobotError, match="predates"):
        _get(stubs, monkeypatch)
    assert stubs.generate_calls == 1, "get_robot never builds"


def test_multi_arch_entry_loads_on_every_embedded_arch(stubs, monkeypatch):
    """GRID_RBD_CUDA_ARCHS (2026-10-15): an entry built fat records the embedded
    list beside its tuning arch; get_robot on a box whose GPU is in that list
    loads it (the loading box sets no env), another arch is refused."""
    monkeypatch.setenv(_cache.CUDA_ARCHS_ENV, "120,86")
    key, so, _ = _warm(stubs)
    rec = json.loads((so.parent / _cache.BUILD_INPUTS_FILE).read_text())
    assert rec["cuda_arch"] == ARCH and rec["cuda_archs"] == [86, 120]
    monkeypatch.delenv(_cache.CUDA_ARCHS_ENV)
    assert _get(stubs, monkeypatch, arch=86).so_path == str(so)
    assert _get(stubs, monkeypatch, arch=120).so_path == str(so)
    with pytest.raises(grid_rbd.StaleRobotError) as ei:
        _get(stubs, monkeypatch, arch=75)
    assert ei.value.reasons == ["cuda_arch: recorded 120 != current 75"]
    assert stubs.generate_calls == 1, "get_robot never builds"


def test_multi_arch_build_with_explicit_arch_never_probes_the_gpu(stubs, monkeypatch):
    """A GPU-less build box (the Docker image build): an explicit cuda_arch plus
    the env list reaches the compile with no nvidia-smi probe, and the fat
    build keys apart from the single-arch build of the same inputs."""
    def _no_probe():
        raise AssertionError("detect_cuda_arch must not run when cuda_arch is explicit")
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", _no_probe)
    _warm(stubs)
    monkeypatch.setenv(_cache.CUDA_ARCHS_ENV, "86,89,90,120")
    key_fat, so_fat, _ = _warm(stubs)
    assert len(_bykey_entries(stubs.cache_dir)) == 2 and stubs.compile_calls == 2
    plan = grid_rbd.build_plan("probe", urdf_string=URDF, cache_dir=stubs.cache_dir, cuda_arch=ARCH)
    assert plan["cached"] and plan["build_identity"]["cuda_archs"] == [86, 89, 90, 120]


def test_pointer_without_sidecar_is_a_miss(stubs):
    key, so, _ = _warm(stubs)
    (so.parent / _cache.BUILD_INPUTS_FILE).unlink()
    _warm(stubs)
    assert stubs.generate_calls == 2
    assert stubs.compile_calls == 2
    assert (so.parent / _cache.BUILD_INPUTS_FILE).exists()


@pytest.mark.parametrize("missing", ["robot.so", "meta.json", "grid.cuh"])
def test_incomplete_entry_rebuilds(stubs, missing):
    key, so, _ = _warm(stubs)
    (so.parent / missing).unlink()
    _warm(stubs)
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 2)
    assert so.is_file() and (so.parent / missing).is_file()


def test_corrupt_metadata_rebuilds(stubs):
    _, so, _ = _warm(stubs)
    (so.parent / "meta.json").write_text("{broken")
    _warm(stubs)
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 2)
    assert isinstance(json.loads((so.parent / "meta.json").read_text()), dict)


def test_concurrent_wrapper_builds_keep_private_staging(stubs, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    barrier = threading.Barrier(2)
    paths = []
    original = stubs.generate_sources

    def generate(urdf, options, out):
        meta = original(urdf, options, out)
        paths.append(out)
        barrier.wait(timeout=10)
        assert (out / "grid.cuh").is_file()
        return meta

    monkeypatch.setattr(grid_rbd, "generate_sources", generate)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: _warm(stubs), range(2)))
    assert len(set(paths)) == 2
    assert results[0][:2] == results[1][:2]
    assert results[0][1].is_file()


def test_stale_reasons_are_readable(tmp_path):
    ident = _cache.build_identity(ARCH)
    entry = tmp_path / "entry"; entry.mkdir()
    assert _cache.stale_hit_reasons(entry, ident) == [
        "the entry predates the build-identity record (no build_inputs.json beside it)"]
    _cache.write_build_inputs(entry, ident)
    assert _cache.stale_hit_reasons(entry, ident) == []
    other = dict(ident, glass_content="x" * 64, glass_commit="label-only")
    reasons = _cache.stale_hit_reasons(entry, other)
    assert len(reasons) == 1 and reasons[0].startswith("glass_content:")


# ─── option isolation + cross-process stability ─────────────────────────────

def test_material_options_rotate_key(stubs):
    base = {"floating_base": False, "max_batch": 256, "ee_joint_names": []}
    k0 = _cache.compute_cache_key(URDF.encode(), base, ARCH)
    for change in ({"max_batch": 64}, {"dtype": "float64"}, {"floating_base": True},
                   {"contact_frames": ["foot"]}, {"algorithm_list": ["crba"]},
                   {"enable_mujoco_kernels": False}):
        assert _cache.compute_cache_key(URDF.encode(), {**base, **change}, ARCH) != k0, change
    assert _cache.compute_cache_key(URDF.encode(), base, ARCH + 1) != k0
    assert _cache.compute_cache_key(URDF.encode() + b" ", base, ARCH) != k0


def test_key_is_stable_across_processes():
    code = ("import json,sys; from grid_rbd import _cache as c; "
            "print(c.compute_cache_key(b'<robot/>', {'floating_base': False, "
            "'max_batch': 256, 'ee_joint_names': []}, 120))")
    env = {k: v for k, v in os.environ.items() if k not in _cache.GENERATION_ENV_KNOBS}
    outs = {subprocess.check_output([sys.executable, "-c", code], text=True,
                                    env=env).strip() for _ in range(2)}
    assert len(outs) == 1 and len(next(iter(outs))) == 64


# ─── W06: concurrent manifest registrations never lose a binding ────────────

def test_manifest_register_is_lost_update_safe(tmp_path):
    cache_dir = tmp_path / "cache"
    names = [f"robot_{i}" for i in range(24)]
    barrier = threading.Barrier(len(names))

    def reg(n):
        barrier.wait()
        _cache.manifest_register(cache_dir, n, "k" * 64, {"NUM_JOINTS": 1})

    threads = [threading.Thread(target=reg, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    registered = {e["name"] for e in _cache.list_registered(cache_dir)}
    assert registered == set(names)


# ─── abandoned staging dirs from killed builds are swept ─────────────────────

def test_dead_staging_dirs_are_swept_live_ones_kept(stubs):
    store = stubs.cache_dir / "store"
    store.mkdir(parents=True)
    dead = store / ".gen_999999999_deadbeef"; dead.mkdir()
    (dead / "grid.cuh").write_text("// orphan\n")
    live = store / f".gen_{os.getpid()}_cafebabe"; live.mkdir()
    _warm(stubs)
    assert not dead.exists(), "orphaned staging dir from a dead pid survived"
    assert live.exists(), "a live builder's staging dir was removed"


# ─── W10: build_plan resolves everything and touches nothing ────────────────

def test_build_plan_is_read_only_and_tracks_the_cache(stubs):
    plan = grid_rbd.build_plan("probe", urdf_string=URDF, cache_dir=stubs.cache_dir, cuda_arch=ARCH)
    assert plan["cached"] is False and plan["content_key"] is None and plan["would"].startswith("generate")
    assert plan["build_identity"]["cuda_arch"] == ARCH and len(plan["input_key"]) == 64
    assert (stubs.generate_calls, stubs.compile_calls) == (0, 0), "a plan must not build"
    assert not (stubs.cache_dir / "bykey").exists(), "a plan must not record a pointer"
    key, so, _ = _warm(stubs)
    plan = grid_rbd.build_plan("probe", urdf_string=URDF, cache_dir=stubs.cache_dir, cuda_arch=ARCH)
    assert plan["cached"] is True and plan["content_key"] == key and plan["would"] == "load"
    assert plan["input_key"] == _bykey_entries(stubs.cache_dir)[0]
    # a stale pointer is reported with its reasons, not silently reused
    rec = json.loads((so.parent / _cache.BUILD_INPUTS_FILE).read_text()); rec["nvcc"] = "/old/nvcc:11.0"
    (so.parent / _cache.BUILD_INPUTS_FILE).write_text(json.dumps(rec))
    plan = grid_rbd.build_plan("probe", urdf_string=URDF, cache_dir=stubs.cache_dir, cuda_arch=ARCH)
    assert plan["cached"] is False and plan["stale_reasons"] and plan["stale_reasons"][0].startswith("nvcc:")
    assert (stubs.generate_calls, stubs.compile_calls) == (1, 1)


def test_deployed_store_without_file_lock_support(stubs, monkeypatch):
    import errno
    import fcntl

    _, so, _ = _warm(stubs)

    def unavailable(fd, operation):
        raise OSError(errno.ENOLCK, "locks unavailable")

    monkeypatch.setattr(fcntl, "flock", unavailable)
    assert _warm(stubs, plan_only=True)["cached"]
    assert _get(stubs, monkeypatch).so_path == str(so)
    with pytest.raises(OSError, match="locks unavailable"):
        _warm(stubs)


def test_precompile_numpy_builds_without_a_handle(stubs, monkeypatch):
    def _no_handle(*a, **k):
        raise AssertionError("precompile(backends=['numpy']) must not construct a RobotHandle")
    monkeypatch.setattr(grid_rbd, "RobotHandle", _no_handle)
    out = grid_rbd.precompile("probe", urdf_string=URDF, cache_dir=stubs.cache_dir, cuda_arch=ARCH,
                              backends=["numpy"])
    assert (stubs.generate_calls, stubs.compile_calls) == (1, 1)
    assert out and out[0]["name"] == "probe" and out[0]["backend"] == "numpy" and "cache_key" in out[0]


# ─── R2: an in-process GLASS/toolchain change is noticed on the next query ───

def test_glass_edit_in_the_same_process_changes_the_identity(tmp_path, monkeypatch):
    root = tmp_path / "GLASS"; (root / "src" / "base").mkdir(parents=True)
    hdr = root / "src" / "base" / "gemm.cuh"; hdr.write_text("// v1\n")
    (root / "glass.cuh").write_text("#include \"src/base/gemm.cuh\"\n")
    monkeypatch.setattr(_cache, "_glass_root", lambda: root)
    _cache.refresh_build_identity()
    h1 = _cache._glass_content_hash()
    assert h1 == _cache._glass_content_hash(), "memo must hold while nothing changed"
    hdr.write_text("// v2 — a REAL edit after the first query\n")
    h2 = _cache._glass_content_hash()
    assert h2 != h1, "an in-process GLASS edit was not noticed"
    k1 = _cache.compute_cache_key(b"<robot/>", {"floating_base": False, "max_batch": 256, "ee_joint_names": []}, ARCH)
    hdr.write_text("// v3\n")
    k2 = _cache.compute_cache_key(b"<robot/>", {"floating_base": False, "max_batch": 256, "ee_joint_names": []}, ARCH)
    assert k1 != k2, "the stage-1 key did not follow the in-process edit"
    # explicit escape hatch for what metadata cannot see
    _cache.refresh_build_identity()
    assert _cache._glass_content_hash() == _cache._glass_content_hash()


def test_toolchain_path_change_in_the_same_process_refreshes_the_tags(tmp_path, monkeypatch):
    fake = tmp_path / "bin"; fake.mkdir()
    nv = fake / "nvcc"; nv.write_text("#!/bin/sh\necho 'fake nvcc 1.0'\n"); nv.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    _cache.refresh_build_identity()
    t1 = _cache._nvcc_identity()
    assert "fake nvcc 1.0" in t1
    nv.write_text("#!/bin/sh\necho 'fake nvcc 2.0 with a longer banner'\n")  # size + mtime change
    t2 = _cache._nvcc_identity()
    assert "fake nvcc 2.0" in t2 and t2 != t1, "a replaced compiler binary was not noticed"
    _cache.refresh_build_identity()


# ─── R3: build_plan leaves an absent cache root absent ──────────────────────

def test_build_plan_does_not_create_the_cache_root(stubs, tmp_path):
    root = tmp_path / "never_created"
    assert not root.exists()
    plan = grid_rbd.build_plan("probe", urdf_string=URDF, cache_dir=root, cuda_arch=ARCH)
    assert plan["cached"] is False and not root.exists(), "build_plan created the cache root"
    _warm(stubs)  # a build still creates its own root
    assert stubs.cache_dir.exists()


def test_plant_menu_options_key_the_cache(stubs):
    """friction_model="tanh" (with its width) and cost_frames are codegen inputs:
    each lands in the generated-sources options, keys its own entry, and the
    default build keeps the entry it had (the inject-only-when-non-default
    contract of the other build knobs)."""
    key0, so0, _ = _warm(stubs)
    seen = {}
    real = stubs.generate_sources
    def spy(urdf_path, options, out_dir):
        seen.update(options)
        return real(urdf_path, options, out_dir)
    stubs.generate_sources = spy
    import grid_rbd as _g
    _g.generate_sources = spy
    _warm(stubs, use_joint_dynamics=True, friction_model="tanh", friction_width=0.05)
    assert seen.get("friction_model") == "tanh" and seen.get("friction_width") == 0.05 and seen.get("use_joint_dynamics") is True
    _warm(stubs, cost_frames=["elbow", "tool"])
    assert seen.get("cost_frames") == ["elbow", "tool"]
    # the stage-1 input keys differ (the stub emits identical bytes, so the content key may not)
    def input_key(**kw):
        return grid_rbd.build_plan("probe", urdf_string=URDF, cache_dir=stubs.cache_dir, cuda_arch=ARCH, **kw)["input_key"]
    keys = {input_key(), input_key(use_joint_dynamics=True, friction_model="tanh", friction_width=0.05),
            input_key(use_joint_dynamics=True), input_key(cost_frames=["elbow", "tool"])}
    assert len(keys) == 4
    key3, so3, _ = _warm(stubs)
    assert (key3, so3) == (key0, so0)
    with pytest.raises(ValueError):
        _warm(stubs, friction_model="tanh")              # needs use_joint_dynamics
    with pytest.raises(ValueError):
        _warm(stubs, use_joint_dynamics=True, friction_width=0.1)   # width needs the tanh model
    with pytest.raises(ValueError):
        _warm(stubs, use_joint_dynamics=True, friction_model="huber")


def test_warm_collision_registration_replays_named_pose_evidence(stubs, tmp_path, monkeypatch):
    from grid_rbd._compile import generate_sources
    from test._sphere_cover_fixture import gen3_fixture

    src = gen3_fixture(tmp_path / "gen3.urdf")
    monkeypatch.setattr(grid_rbd, "generate_sources", generate_sources)
    kwargs = dict(cuda_arch=ARCH, cache_dir=tmp_path / "wrapper_cache",
                  algorithm_list=["kinematics"], collision_res=.15, exclude_always_overlapping=True)
    pose = {"calibration": [.13] * 7}
    key, _, meta = grid_rbd.warm_robot("gen3", src, overlap_named_poses=pose, **kwargs)
    restored_key, _, restored = grid_rbd.warm_robot("gen3", src, overlap_named_poses=pose, **kwargs)
    assert key == restored_key and stubs.compile_calls == 1
    evidence = meta["sphere_overlap"]
    assert restored["sphere_overlap"] == evidence
    assert evidence["sampled_poses"][evidence["named_poses"]["calibration"]] == [.13] * 7
    assert len(evidence["excluded_pairs"]) == 4
    changed_key, _, changed = grid_rbd.warm_robot("gen3", src, **kwargs)
    assert changed_key != key
    assert "calibration" not in changed["sphere_overlap"]["named_poses"]

def test_host_compiler_name_tracks_path_and_in_place_replacement(stubs, tmp_path, monkeypatch):
    before = os.environ["PATH"]
    monkeypatch.setenv("NVCC_CCBIN", "chosen")
    hosts = [tmp_path / name / "chosen" for name in ("a", "b")]
    for compiler in hosts:
        compiler.parent.mkdir()
        compiler.write_text("#!/bin/sh\necho V1 # a\n")
        compiler.chmod(0o755)
    monkeypatch.setenv("PATH", f"{hosts[0].parent}:{before}")
    a = _warm(stubs)[0]
    assert _warm(stubs)[0] == a and stubs.compile_calls == 1
    monkeypatch.setenv("PATH", f"{hosts[1].parent}:{before}")
    b = _warm(stubs)[0]
    assert b != a and stubs.compile_calls == 2

    ts = hosts[1].stat()
    hosts[1].write_text("#!/bin/sh\necho V1 # b\n")
    os.utime(hosts[1], ns=(ts.st_atime_ns, ts.st_mtime_ns))
    assert _warm(stubs)[0] not in (a, b) and stubs.compile_calls == 3


def test_nvcc_relative_host_directory_tracks_both_drivers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVCC_CCBIN", ".")
    for name in ("gcc", "g++"):
        driver = tmp_path / name
        driver.write_text("#!/bin/sh\necho driver\n")
        driver.chmod(0o755)
    recorded = json.loads(_cache._wrapper_host_tag())
    assert [r[0] for r in recorded] == [str(tmp_path / name) for name in ("gcc", "g++")]
    (tmp_path / "g++").write_text("#!/bin/sh\necho linker\n")
    assert json.loads(_cache._wrapper_host_tag())[1] != recorded[1]


def test_forwarded_host_version_invalidates_warm_registration(stubs, tmp_path, monkeypatch):
    driver = tmp_path / "compiler"
    driver.write_text('#!/bin/sh\n[ "$1" = "--version" ] && echo "$BACKEND_VERSION"\n')
    driver.chmod(0o755)
    monkeypatch.setenv("NVCC_CCBIN", str(driver))
    monkeypatch.setenv("BACKEND_VERSION", "first compiler")
    first = _warm(stubs)[0]
    assert _warm(stubs)[0] == first and stubs.compile_calls == 1
    monkeypatch.setenv("BACKEND_VERSION", "second compiler")
    second = _warm(stubs)[0]
    assert second != first and stubs.compile_calls == 2
    assert _warm(stubs)[0] == second and stubs.compile_calls == 2


def test_unreported_host_version_bypasses_wrapper_reuse(stubs, tmp_path, monkeypatch):
    driver = tmp_path / "compiler"
    driver.write_text("#!/bin/sh\nexit 1\n")
    driver.chmod(0o755)
    monkeypatch.setenv("NVCC_CCBIN", str(driver))
    _warm(stubs)
    _warm(stubs)
    assert stubs.compile_calls == 2
    assert not any((stubs.cache_dir / "bykey").glob("*"))


def test_convention_resolves_joint_dynamics_before_build_identity(stubs):
    def key(convention, **options):
        return grid_rbd.build_plan("probe", urdf_string=URDF, cache_dir=stubs.cache_dir,
                                   cuda_arch=ARCH, output_convention=convention,
                                   **options)["input_key"]

    standard = key("pinocchio")
    mujoco = key("mujoco")
    assert standard != mujoco
    for convention in ("pinocchio", "mujoco"):
        assert key(convention, use_joint_dynamics=True) == mujoco
        assert key(convention, use_joint_dynamics=False) == standard


def test_cpp_standard_separates_identical_generated_sources(stubs, monkeypatch):
    # A stage-1 miss alone is insufficient. The content store must not
    # return an earlier binary when the generated sources did not change.
    keys = []
    for std in ("c++17", "c++20", "c++17"):
        monkeypatch.setenv("GRID_RBD_CXX_STD", std)
        keys.append(_warm(stubs)[0])
        assert _warm(stubs, plan_only=True)["cached"]
    assert keys[0] != keys[1]
    assert keys[0] == keys[2]
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 2)


@pytest.mark.parametrize("opts,message", [
    ({"dtype": "float16"}, "dtype must be"),
    ({"output_convention": "unknown"}, "output_convention must be"),
    ({"floating_base": True, "output_convention": "mujoco", "enable_mujoco_kernels": False},
     "enable_mujoco_kernels=False"),
])
def test_registration_and_planning_reject_the_same_invalid_build(stubs, opts, message):
    for fn in (grid_rbd.register_robot, grid_rbd.build_plan, grid_rbd.warm_robot):
        with pytest.raises(ValueError, match=message):
            fn("probe", urdf_string=URDF, cache_dir=stubs.cache_dir, cuda_arch=ARCH, **opts)
    assert (stubs.generate_calls, stubs.compile_calls) == (0, 0)


def test_identical_sphere_headers_keep_source_identity_per_registration(stubs, tmp_path, monkeypatch):
    import hashlib
    from grid_rbd._compile import generate_sources
    from test._sphere_cover_fixture import gen3_fixture

    src = gen3_fixture(tmp_path / "gen3.urdf")
    a = src.read_bytes()
    versions = {"original": a, "annotated": a + b"\n<!-- same geometry -->\n"}
    monkeypatch.setattr(grid_rbd, "generate_sources", generate_sources)
    kwargs = dict(cuda_arch=ARCH, cache_dir=stubs.cache_dir,
                  algorithm_list=["kinematics"], collision=True, collision_res=.15)

    def identity(meta):
        return meta["sphere_overlap"]["artifact_identity"]

    keys, headers = set(), set()
    for name in ("original", "annotated", "annotated", "original"):
        src.write_bytes(versions[name])
        key, so, meta = grid_rbd.warm_robot(name, src, **kwargs)
        keys.add(key)
        headers.add(identity(meta)["header_sha256"])
        assert identity(meta)["urdf_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert len(keys) == len(headers) == stubs.compile_calls == 1
    for name, source in versions.items():
        registered = _cache.manifest_lookup(stubs.cache_dir, name)
        assert identity(registered)["urdf_sha256"] == hashlib.sha256(source).hexdigest()
    # The original compile record remains the identity of the publishing source.
    published = json.loads((so.parent / "meta.json").read_text())
    assert identity(published)["urdf_sha256"] == hashlib.sha256(a).hexdigest()


@pytest.mark.parametrize("first", ["inline", "file"])
def test_inline_and_file_bake_the_same_planned_launch_profile(stubs, monkeypatch, first):
    """A shared input key must give the same launch table in either cold order."""
    from grid_rbd._compile import generate_sources

    monkeypatch.setattr(grid_rbd, "generate_sources", generate_sources)
    path = Path(grid_rbd.example_urdf("iiwa14"))
    inputs = {"file": {"urdf_path": path}, "inline": {"urdf_string": path.read_text()}}
    opts = dict(cuda_arch=ARCH, cache_dir=stubs.cache_dir, algorithm_list=["inverse_dynamics"])
    plans = [grid_rbd.build_plan("iiwa14", **src, **opts) for src in inputs.values()]
    assert plans[0]["code_options"]["launch_config"]
    assert plans[0]["input_key"] == plans[1]["input_key"]

    other = "file" if first == "inline" else "inline"
    key, so, meta = grid_rbd.warm_robot("iiwa14", **inputs[first], **opts)
    assert meta["launch_config_robot"] == "iiwa14"
    assert grid_rbd.warm_robot("iiwa14", **inputs[other], **opts)[:2] == (key, so)
    assert stubs.compile_calls == 1
    # Generate independently so the shared pointer cannot hide a different bake.
    opts["cache_dir"] = stubs.cache_dir / "independent"
    cold_key, cold_so, cold_meta = grid_rbd.warm_robot("iiwa14", **inputs[other], **opts)
    assert cold_meta["launch_config_robot"] == "iiwa14"
    assert cold_key == key
    assert (cold_so.parent / "grid.cuh").read_bytes() == (so.parent / "grid.cuh").read_bytes()


def test_splitter_edit_rechecks_generation_without_forcing_nvcc(stubs, tmp_path, monkeypatch):
    # Model a splitter-only source edit in an editable installation.
    monkeypatch.setattr(_cache, "__file__", str(tmp_path / "_cache.py"))
    splitter = tmp_path / "_units.py"
    splitter.write_text("# first revision\n")
    key = _warm(stubs)[0]
    splitter.write_text("# refactor with identical emitted units\n")
    assert not _warm(stubs, plan_only=True)["cached"]
    assert _warm(stubs)[0] == key
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 1)


def test_content_key_tracks_emitted_units_in_link_order(tmp_path, monkeypatch):
    from grid_rbd import _compile

    def key():
        return _cache.compute_content_key(tmp_path, {}, ARCH, 8)

    for name in ("wrapper.cu", "grid.cuh", "wrapper_common.cuh", "wrapper_core.cu", "wrapper_misc.cu"):
        (tmp_path / name).write_text("// " + name)
    original = key()
    unit = tmp_path / "wrapper_core.cu"
    unit.write_text("int changed_by_splitter;")
    assert key() != original
    unit.write_text("// wrapper_core.cu")
    assert key() == original
    order = _compile._unit_order
    monkeypatch.setattr(_compile, "_unit_order", lambda paths: order(paths)[::-1])
    assert key() != original


@pytest.mark.parametrize("change", ["torch", "jax", "standard", "include", "link"])
def test_framework_command_changes_invalidate_both_cache_stages(stubs, monkeypatch, tmp_path, change):
    """Same Python package versions, different compiler-visible SDK configuration."""
    from grid_rbd import _compile
    monkeypatch.delenv("GRID_RBD_CXX_STD", raising=False)
    inc = tmp_path / "torch"
    (inc / "ATen").mkdir(parents=True)
    guard = inc / "ATen" / "ATen.h"
    guard.write_text("#if __cplusplus < 201703L\n")
    jax = tmp_path / "jax"
    jax.mkdir()
    torch = {"includes": [inc], "libdirs": [tmp_path], "cxx11_abi": 1}
    monkeypatch.setattr(_compile, "_jax_ffi_include_dir", lambda: jax)
    monkeypatch.setattr(_compile, "_torch_build_flags", lambda: torch)
    monkeypatch.setattr(_compile, "find_nvcc", lambda: "nvcc")
    commands = []
    monkeypatch.setattr(_compile, "_build_units", lambda cmd, *a, **kw: commands.append(cmd))

    def build():
        _compile.compile_so(tmp_path / "wrapper.cu", tmp_path / "robot.so", ARCH)
        return _warm(stubs)[0]

    old = build()
    if change == "torch":
        torch = None
    elif change == "jax":
        jax.rmdir()
    elif change == "standard":
        guard.write_text("#if __cplusplus < 202002L\n")
    elif change == "include":
        torch["includes"].append(tmp_path / "more")
    else:
        torch["libdirs"] = [tmp_path / "elsewhere"]
    new = build()
    assert commands[0] != commands[1]
    assert old != new
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 2)
    assert _warm(stubs)[0] == new
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 2)


def test_registration_uses_one_sdk_snapshot_and_named_load_needs_none(stubs, monkeypatch, tmp_path):
    from grid_rbd import _compile

    def unexpected(*args):
        pytest.fail("rediscovered SDK flags after building the input key")

    def discover():
        monkeypatch.setattr(_compile, "_torch_build_flags", unexpected)
        return {"includes": [tmp_path], "libdirs": [], "cxx11_abi": 0}

    def capture(cmd, directory, output, arch, **kwargs):
        assert f"-I{tmp_path}" in cmd and "-D_GLIBCXX_USE_CXX11_ABI=0" in cmd
        output.write_bytes(b"stub")

    monkeypatch.setattr(_compile, "_torch_build_flags", discover)
    monkeypatch.setattr(_compile, "find_nvcc", lambda: "nvcc")
    monkeypatch.setattr(_compile, "_build_units", capture)
    monkeypatch.setattr(grid_rbd, "compile_sources", _compile.compile_sources)
    _, so, _ = _warm(stubs)
    assert f"-I{tmp_path}" in _cache.read_build_inputs(so.parent)["wrapper_flags"]["sdk"]
    monkeypatch.setattr(_cache, "_nvcc_identity", unexpected)
    assert _get(stubs, monkeypatch).so_path == str(so)


@pytest.mark.parametrize("value", [None, "older", True, "lie-series-1", "workspace-slots-1", "workspace-slots-2", "workspace-slots-3", "workspace-slots-4"])
def test_stale_numerics_refused_before_loading_and_repaired(stubs, monkeypatch, value):
    key, so, _ = _warm(stubs)
    sidecar = so.parent / _cache.BUILD_INPUTS_FILE
    record = json.loads(sidecar.read_text())
    if value is None:
        record.pop("numerics", None)
    else:
        record["numerics"] = value
    sidecar.write_text(json.dumps(record))
    with pytest.raises(grid_rbd.StaleRobotError, match="numerics.*register_robot") as exc:
        _get(stubs, monkeypatch)
    assert "full rebuild" in str(exc.value)
    assert "usually quick" not in str(exc.value)
    assert "recorded None" not in str(exc.value)
    assert exc.value.reasons[0].startswith("numerics:")
    assert not _warm(stubs, plan_only=True)["cached"]
    assert _warm(stubs)[0] == key
    assert stubs.compile_calls == 2
    assert _get(stubs, monkeypatch).so_path == str(so)


def test_changed_numerics_invalidates_wrapper_without_a_toolchain_on_load(stubs, monkeypatch):
    key, so, _ = _warm(stubs)
    monkeypatch.setattr(_cache, "_NUMERICS", "future")
    with monkeypatch.context() as runtime:
        runtime.setattr(_cache, "build_identity", lambda *_: pytest.fail("build on lookup"))
        with pytest.raises(grid_rbd.StaleRobotError, match="numerics"):
            _get(stubs, runtime)
    assert not _warm(stubs, plan_only=True)["cached"]
    assert _warm(stubs)[0] != key
    assert so.exists() and stubs.compile_calls == 2


def test_force_plan_distinguishes_available_artifact_from_requested_rebuild(stubs):
    key, _, _ = _warm(stubs)
    plan = _warm(stubs, plan_only=True, force_rebuild=True)
    assert plan["cached"] and plan["content_key"] == key
    assert plan["would"] == "generate+compile (force_rebuild=True)"
    assert (stubs.generate_calls, stubs.compile_calls) == (1, 1)
    _warm(stubs, force_rebuild=True)
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 2)


@pytest.mark.parametrize("missing", ["robot.so", "meta.json"])
def test_plan_and_warm_agree_on_incomplete_pointer(stubs, missing):
    _, so, _ = _warm(stubs)
    (so.parent / missing).unlink()
    plan = _warm(stubs, plan_only=True)
    assert not plan["cached"] and "entry incomplete" in plan["stale_reasons"][0]
    assert stubs.generate_calls == 1
    _warm(stubs)
    assert stubs.generate_calls == 2
    assert _warm(stubs, plan_only=True)["cached"]


# ─── the library is checked against its record before it is loaded ───────────

def _damage(so, how):
    record = so.parent / "meta.json"
    if how == "swapped":
        so.write_bytes(b"\x7fELF-from another entry")
    elif how == "cut":
        so.write_bytes(so.read_bytes()[:4])
    elif how == "empty":
        so.write_bytes(b"")
    elif how == "no digest":
        record.write_text(json.dumps({k: v for k, v in json.loads(record.read_text()).items() if k != "library_sha256"}))
    elif how == "no record":
        record.unlink()
    elif how == "older pair":  # library and meta.json of an older build that already recorded digests
        so.write_bytes(b"\x7fELF-older")
        record.write_text(json.dumps({**json.loads(record.read_text()), "numerics": "workspace-slots-1",
                                      "library_sha256": _cache.library_sha256(so)}))
    elif how == "unbound":  # an entry written before the record named its store entry
        record.write_text(json.dumps({k: v for k, v in json.loads(record.read_text()).items() if k != "content_key"}))
    elif how == "other entry":  # a current library and meta.json that agree with each other, from another entry
        so.write_bytes(b"\x7fELF-other robot")
        record.write_text(json.dumps({**json.loads(record.read_text()), "content_key": "0" * 64, "NUM_JOINTS": 19,
                                      "library_sha256": _cache.library_sha256(so)}))


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("how", ["swapped", "cut", "empty", "no digest", "no record", "older pair", "unbound", "other entry"])
def test_library_that_does_not_match_its_record_is_refused_and_rebuilt(stubs, monkeypatch, how, backend):
    from importlib import import_module
    opened = []

    def handle(name, so_path, entry):
        assert Path(so_path).read_bytes() == b"\x7fELF-stub", "opened a library that does not match its record"
        opened.append(so_path)
        return _HandleStub(name, so_path, entry)

    monkeypatch.setattr(grid_rbd, "RobotHandle", handle)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)
    if backend != "numpy":
        framework = import_module(f"grid_rbd.{backend}")
        monkeypatch.setattr(framework, f"_require_{backend}", lambda: None)
        monkeypatch.setattr(framework, "_from_base", lambda base, convention: base)
    opts = dict(cache_dir=stubs.cache_dir, backend=backend)
    register = lambda: grid_rbd.register_robot("probe", urdf_string=URDF, cuda_arch=ARCH, **opts)
    so = Path(register().so_path)
    _damage(so, how)
    opened.clear()
    with pytest.raises(grid_rbd.StaleRobotError, match="robot.so.*register_robot") as exc:
        grid_rbd.get_robot("probe", **opts)
    assert len(exc.value.reasons) == 1 and not opened
    assert not _warm(stubs, plan_only=True)["cached"]
    assert register().so_path == str(so) and stubs.compile_calls == 2
    assert grid_rbd.get_robot("probe", **opts).so_path == str(so)
    assert register().so_path == str(so) and stubs.compile_calls == 2


@pytest.mark.parametrize("how", ["swapped", "older pair", "unbound", "other entry"])
def test_damaged_library_is_rebuilt_when_only_the_content_key_finds_it(stubs, monkeypatch, how):
    """A codegen edit with identical output reaches the entry without the fast pointer."""
    key, so, _ = _warm(stubs)
    _damage(so, how)
    monkeypatch.setattr(_cache, "_codegen_source_hash", lambda: "edited-tree")
    assert _warm(stubs)[0] == key and stubs.compile_calls == 2
    assert so.read_bytes() == b"\x7fELF-stub"


def test_library_digest_is_recorded_once_and_leaves_the_keys_alone(stubs):
    import hashlib
    key, so, meta = _warm(stubs)
    digest = hashlib.sha256(so.read_bytes()).hexdigest()
    assert meta["library_sha256"] == json.loads((so.parent / "meta.json").read_text())["library_sha256"] == digest
    assert _cache.manifest_lookup(stubs.cache_dir, "probe")["library_sha256"] == digest
    assert "library_sha256" not in json.loads((so.parent / _cache.BUILD_INPUTS_FILE).read_text())


# ─── the library and its record are bound to the store entry they sit in ─────

OTHER_URDF = "<robot name='other_probe'><link name='base'/><link name='tip'/></robot>"
UNBOUND = "robot.so: its record (meta.json) does not say which store entry it was built for (written by an earlier grid_rbd)"
ANOTHER_ENTRY = "robot.so: it and its record (meta.json) were built for another store entry (copied from a different robot or build)"
ANOTHER_BUILD = ("robot.so: it is not the build that was registered under this name (the store entry was replaced or "
                 "copied in afterwards; registering the name again binds it to the entry)")


def _two_robots(stubs):
    """An arm and a larger robot in one store, with different sources, libraries and sizes."""
    arm = _warm(stubs, "arm")
    stubs.emitted, stubs.library, stubs.joints = "// grid.cuh of the other robot\n", b"\x7fELF-other robot", 19
    other = grid_rbd.warm_robot("other", urdf_string=OTHER_URDF, cache_dir=stubs.cache_dir, cuda_arch=ARCH)
    stubs.emitted, stubs.library, stubs.joints = "// grid.cuh v1\n", b"\x7fELF-stub", 1
    assert arm[0] != other[0] and (stubs.generate_calls, stubs.compile_calls) == (2, 2)
    return arm, other


def _copy_in(source, target, what):
    import shutil
    names = ["robot.so", "meta.json"] if what == "pair" else [p.name for p in source.iterdir() if p.is_file()]
    for name in names:
        shutil.copyfile(source / name, target / name)


def test_record_names_its_store_entry_and_the_keys_stay_the_same(stubs):
    key, so, meta = _warm(stubs)
    assert so.parent.name == key == meta["content_key"] == json.loads((so.parent / "meta.json").read_text())["content_key"]
    assert _cache.manifest_lookup(stubs.cache_dir, "probe")["content_key"] == key
    assert "content_key" not in json.loads((so.parent / _cache.BUILD_INPUTS_FILE).read_text())
    assert _cache.library_reasons(so.parent) == []


@pytest.mark.parametrize("what", ["pair", "whole entry"])
def test_library_and_record_of_another_robot_are_refused_at_lookup_plan_and_reuse(stubs, monkeypatch, what):
    """Review finding 3: both files copied together agree with each other, so only the entry can tell."""
    (key, so, _), (_, other_so, _) = _two_robots(stubs)
    opened = []

    def handle(name, so_path, entry):
        expected = {"arm": b"\x7fELF-stub", "other": b"\x7fELF-other robot"}[name]
        assert Path(so_path).read_bytes() == expected, "opened the library of another robot"
        opened.append(so_path)
        return _HandleStub(name, so_path, entry)

    monkeypatch.setattr(grid_rbd, "RobotHandle", handle)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)
    get = lambda: grid_rbd.get_robot("arm", cache_dir=stubs.cache_dir)
    # 1. named lookup
    _copy_in(other_so.parent, so.parent, what)
    assert json.loads((so.parent / "meta.json").read_text())["NUM_JOINTS"] == 19
    with pytest.raises(grid_rbd.StaleRobotError, match="robot.so.*register_robot") as exc:
        get()
    assert exc.value.reasons == [ANOTHER_ENTRY] and not opened
    assert all(word in str(exc.value) for word in ("another store entry", "nvcc", "copied here"))
    # 2. the plan, and registration through the fast pointer
    plan = _warm(stubs, "arm", plan_only=True)
    assert not plan["cached"] and plan["content_key"] is None and plan["stale_reasons"] == [ANOTHER_ENTRY]
    assert (stubs.generate_calls, stubs.compile_calls) == (2, 2)
    assert _warm(stubs, "arm")[:2] == (key, so) and (stubs.generate_calls, stubs.compile_calls) == (3, 3)
    assert so.read_bytes() == b"\x7fELF-stub" and get().entry["NUM_JOINTS"] == 1
    # 3. reuse when only the content key finds the entry
    _copy_in(other_so.parent, so.parent, what)
    monkeypatch.setattr(_cache, "_codegen_source_hash", lambda: "edited-tree")
    assert _warm(stubs, "arm")[:2] == (key, so) and (stubs.generate_calls, stubs.compile_calls) == (4, 4)
    assert so.read_bytes() == b"\x7fELF-stub" and get().entry["NUM_JOINTS"] == 1
    # the other robot was never touched
    assert grid_rbd.get_robot("other", cache_dir=stubs.cache_dir).entry["NUM_JOINTS"] == 19
    assert other_so.read_bytes() == b"\x7fELF-other robot"


def test_pair_relabelled_for_the_entry_is_still_refused_by_the_registration(stubs, monkeypatch):
    """The manifest keeps the digest outside the entry, so editing the copied record is not enough for a named lookup."""
    (key, so, _), (_, other_so, _) = _two_robots(stubs)
    _copy_in(other_so.parent, so.parent, "pair")
    record = so.parent / "meta.json"
    record.write_text(json.dumps(dict(json.loads(record.read_text()), content_key=key)))
    # The entry was proved for its request with the arm's library: that alone refuses the pair now.
    assert "not the library this entry was proved with" in _cache.library_reasons(so.parent)[0]
    with pytest.raises(grid_rbd.StaleRobotError, match="robot.so.*register_robot"):
        _get(stubs, monkeypatch, "arm")
    # An entry written before proofs has none, and there the manifest is what refuses it.
    import shutil
    shutil.rmtree(so.parent / "requests")
    assert _cache.library_reasons(so.parent) == []
    with pytest.raises(grid_rbd.StaleRobotError, match="robot.so.*register_robot") as exc:
        _get(stubs, monkeypatch, "arm")
    assert exc.value.reasons == [ANOTHER_BUILD]
    assert "force_rebuild=True" in str(exc.value)
    assert _get(stubs, monkeypatch, "other").so_path == str(other_so)
    _warm(stubs, "arm", force_rebuild=True)
    assert so.read_bytes() == b"\x7fELF-stub"
    assert _get(stubs, monkeypatch, "arm").entry["NUM_JOINTS"] == 1


@pytest.mark.parametrize("relocate", ["copy", "move"])
def test_relocated_store_is_accepted_without_recompiling(stubs, monkeypatch, tmp_path, relocate):
    """A prepared store is shipped as a directory: nothing in it may depend on where it sits."""
    import shutil
    key, so, _ = _warm(stubs)
    _warm(stubs, "twin")
    counts = (stubs.generate_calls, stubs.compile_calls)
    original, stubs.cache_dir = stubs.cache_dir, tmp_path / "elsewhere" / "store-copy"
    stubs.cache_dir.parent.mkdir()
    (shutil.copytree if relocate == "copy" else shutil.move)(original, stubs.cache_dir)
    moved = _cache.store_dir(stubs.cache_dir, key) / "robot.so"
    assert moved != so and _cache.library_reasons(moved.parent) == []
    with monkeypatch.context() as runtime:
        runtime.setattr(_cache, "build_identity", lambda *_: pytest.fail("build on lookup"))
        assert _get(stubs, runtime).so_path == _get(stubs, runtime, "twin").so_path == str(moved)
    plan = _warm(stubs, plan_only=True)
    assert plan["cached"] and plan["content_key"] == key and plan["stale_reasons"] == []
    assert _warm(stubs)[:2] == (key, moved)
    assert (stubs.generate_calls, stubs.compile_calls) == counts


def test_same_content_under_two_names_survives_a_rebuild_under_one_of_them(stubs, monkeypatch):
    """Two compiles of one content key differ in bytes, so a rebuild in place must not strand the other name."""
    key, so, _ = _warm(stubs, "first")
    assert _warm(stubs, "second")[:2] == (key, so) and stubs.compile_calls == 1
    assert _get(stubs, monkeypatch, "first").so_path == _get(stubs, monkeypatch, "second").so_path == str(so)
    stubs.library = b"\x7fELF-stub, compiled again"
    assert _warm(stubs, "first", force_rebuild=True)[:2] == (key, so) and stubs.compile_calls == 2
    digest = _cache.library_sha256(so)
    for name in ("first", "second"):
        assert _cache.manifest_lookup(stubs.cache_dir, name)["library_sha256"] == digest
        assert _get(stubs, monkeypatch, name).so_path == str(so)
    assert _warm(stubs, "second")[:2] == (key, so) and stubs.compile_calls == 2


def test_registration_records_the_build_on_disk_when_a_concurrent_rebuild_won(stubs, monkeypatch):
    """Two processes replace one entry; the first to publish registers last, with the digest of its own lost build."""
    key, so, lost = _warm(stubs)
    stubs.library = b"\x7fELF-stub, the build that won"
    _warm(stubs, "winner", force_rebuild=True)
    _cache.manifest_register(stubs.cache_dir, "probe", key, lost)
    digest = _cache.library_sha256(so)
    assert lost["library_sha256"] != digest
    for name in ("probe", "winner"):
        assert _cache.manifest_lookup(stubs.cache_dir, name)["library_sha256"] == digest
        assert _get(stubs, monkeypatch, name).so_path == str(so)


def test_concurrent_rebuilds_of_one_content_leave_every_name_loadable(stubs, monkeypatch):
    """Every rebuild publishes different bytes. Whichever lands last is what both names must record."""
    from concurrent.futures import ThreadPoolExecutor
    from itertools import count
    serial, original = count(), stubs.compile_sources

    def compile_sources(gen_dir, meta, *args, **kwargs):
        out = original(gen_dir, meta, *args, **kwargs)
        (Path(gen_dir) / "robot.so").write_bytes(b"\x7fELF-stub, build %d" % next(serial))
        return out

    monkeypatch.setattr(grid_rbd, "compile_sources", compile_sources)
    key, so, _ = _warm(stubs, "first")
    assert _warm(stubs, "second")[:2] == (key, so)
    for _ in range(5):
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda name: _warm(stubs, name, force_rebuild=True), ["first", "second"] * 2))
        assert {result[:2] for result in results} == {(key, so)}
        digest = _cache.library_sha256(so)
        for name in ("first", "second"):
            assert _cache.manifest_lookup(stubs.cache_dir, name)["library_sha256"] == digest
            assert _get(stubs, monkeypatch, name).so_path == str(so)
    assert stubs.compile_calls == 21


@pytest.mark.parametrize("how", ["unbound", "other entry", "swapped"])
def test_repair_that_landed_during_the_compile_is_adopted_not_displaced(stubs, monkeypatch, how):
    """Two processes find the same unusable entry. The second to publish must keep the first one's repair:
    displacing it again changes the bytes under a library that may already be loaded by path."""
    from concurrent.futures import ThreadPoolExecutor
    from itertools import count
    key, so, _ = _warm(stubs)
    _damage(so, how)
    serial, original = count(), stubs.compile_sources
    both_compiling, first_done = threading.Barrier(2), threading.Event()

    def compile_sources(gen_dir, meta, *args, **kwargs):
        out, mine = original(gen_dir, meta, *args, **kwargs), next(serial)
        (Path(gen_dir) / "robot.so").write_bytes(b"\x7fELF-stub, repair %d" % mine)
        both_compiling.wait(timeout=10)
        if mine:
            assert first_done.wait(timeout=10)
        return out

    def warm(_):
        try:
            return _warm(stubs)
        finally:
            first_done.set()

    monkeypatch.setattr(grid_rbd, "compile_sources", compile_sources)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(warm, range(2)))
    assert stubs.compile_calls == 3 and so.read_bytes() == b"\x7fELF-stub, repair 0"
    assert {result[2]["library_sha256"] for result in results} == {_cache.library_sha256(so)}
    assert _get(stubs, monkeypatch).so_path == str(so)


def test_registration_of_another_build_is_refused_on_named_lookup_and_bound_again_without_compiling(stubs, monkeypatch, tmp_path):
    """A store entry copied in over a manifest from another build of the same content: sound, but not what was registered."""
    import shutil
    key, so, _ = _warm(stubs)
    here, stubs.cache_dir, stubs.library = stubs.cache_dir, tmp_path / "another machine", b"\x7fELF-stub, built elsewhere"
    other_key, other_so, _ = _warm(stubs)       # the same request built there: the same key, other bytes
    stubs.cache_dir, stubs.library = here, b"\x7fELF-stub"
    assert other_key == key and (stubs.generate_calls, stubs.compile_calls) == (2, 2)
    shutil.rmtree(so.parent)
    shutil.copytree(other_so.parent, so.parent)     # the whole entry, with its record and the proof of its request
    with pytest.raises(grid_rbd.StaleRobotError, match="robot.so.*register_robot") as exc:
        _get(stubs, monkeypatch)
    assert exc.value.reasons == [ANOTHER_BUILD]
    assert "force_rebuild=True" in str(exc.value)
    assert _warm(stubs, plan_only=True)["cached"]
    assert _warm(stubs)[:2] == (key, so) and (stubs.generate_calls, stubs.compile_calls) == (2, 2)
    assert _get(stubs, monkeypatch).so_path == str(so) and so.read_bytes() == b"\x7fELF-stub, built elsewhere"


def test_library_replaced_in_an_entry_with_its_digest_rewritten_is_refused_and_rebuilt(stubs, monkeypatch):
    """Not a copied entry: one file put into this one, and the record edited to agree with it. The
    entry was proved for its request with another library, so it is rebuilt, not bound again."""
    key, so, _ = _warm(stubs)
    so.write_bytes(b"\x7fELF-stub, from somewhere")
    record = so.parent / "meta.json"
    record.write_text(json.dumps(dict(json.loads(record.read_text()), library_sha256=_cache.library_sha256(so))))
    with pytest.raises(grid_rbd.StaleRobotError, match="robot.so.*register_robot") as exc:
        _get(stubs, monkeypatch)
    assert "not the library this entry was proved with" in exc.value.reasons[0]
    assert not _warm(stubs, plan_only=True)["cached"]
    assert _warm(stubs)[:2] == (key, so) and (stubs.generate_calls, stubs.compile_calls) == (2, 2)
    assert so.read_bytes() == b"\x7fELF-stub" and _get(stubs, monkeypatch).so_path == str(so)


def test_entry_from_before_the_binding_is_refused_with_the_reason_and_rebuilt_once(stubs, monkeypatch):
    key, so, _ = _warm(stubs)
    _warm(stubs, "twin")
    _damage(so, "unbound")
    assert _cache.load_incompat_reasons(so.parent, _cache.load_identity(ARCH)) == []
    for name in ("probe", "twin"):
        with pytest.raises(grid_rbd.StaleRobotError, match="robot.so.*register_robot") as exc:
            _get(stubs, monkeypatch, name)
        assert exc.value.reasons == [UNBOUND]
    plan = _warm(stubs, plan_only=True)
    assert not plan["cached"] and plan["stale_reasons"] == [UNBOUND]
    assert _warm(stubs)[:2] == (key, so) and stubs.compile_calls == 2
    assert _get(stubs, monkeypatch).so_path == _get(stubs, monkeypatch, "twin").so_path == str(so)
    assert _warm(stubs, "twin")[:2] == (key, so) and stubs.compile_calls == 2
