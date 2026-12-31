"""bindings/grid_rbd/_compile._build_units: the per-unit object cache (M4).

CPU-only: nvcc is replaced by a fake that writes the requested object / .so
and records every `-c` compile; the assertions are WHICH units got compiled.
"""
from __future__ import annotations
from pathlib import Path
import pytest
from grid_rbd import _compile, _cache


class FakeNvcc:
    def __init__(self):
        self.compiled: list[str] = []   # unit stems, in call order
        self.links = 0

    def __call__(self, cmd, *a, **k):
        if "-c" in cmd:
            unit = Path(cmd[cmd.index("-c") + 1])
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"OBJ:" + unit.read_bytes())
            self.compiled.append(unit.stem)
        else:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"SO")
            self.links += 1

        class R:
            returncode = 0
        return R()


@pytest.fixture
def env(monkeypatch, tmp_path):
    for key in ("NVCC_CCBIN", *_cache._IMPLICIT_INCLUDE_ENV, *_cache._NVCC_FLAG_ENV):
        monkeypatch.delenv(key, raising=False)
    fake = FakeNvcc()
    monkeypatch.setattr(_cache, "_host_driver_version", lambda exe: "fixture compiler")
    monkeypatch.setattr(_compile.subprocess, "run", fake)
    for fn in ("_nvcc_identity", "_glass_content_hash", "_torch_abi_tag", "_jax_ffi_tag"):
        monkeypatch.setattr(_cache, fn, lambda fn=fn: fn)
    monkeypatch.setenv("GRID_RBD_BUILD_JOBS", "2")
    src = tmp_path / "store" / ".gen_1"
    src.mkdir(parents=True)
    (src / "grid.cuh").write_text("// header v1\n")
    (src / "wrapper_common.cuh").write_text("// common v1\n")
    (src / "wrapper_core.cu").write_text("// core v1\n")
    (src / "wrapper_kinematics.cu").write_text("// kinematics v1\n")
    (src / "wrapper_dyn_values.cu").write_text("// dyn_values v1\n")
    return fake, src, tmp_path / "objects"


def _build(src, objects, *, reuse=True, core_flags=None, flags=()):
    cmd = ["/fake/nvcc", "-O3", "-I" + str(src), "-ltorch", "-Xlinker", "-rpath,/x", *flags]
    _compile._build_units(cmd, src, src / "robot.so", "sm_120", core_flags=core_flags,
                          object_cache_dir=objects, reuse_objects=reuse)


def test_cold_build_compiles_every_unit_and_fills_the_cache(env):
    fake, src, objects = env
    _build(src, objects)
    assert sorted(fake.compiled) == ["wrapper_core", "wrapper_dyn_values", "wrapper_kinematics"]
    assert fake.links == 1
    assert len(list(objects.glob("*.o"))) == 3
    assert not list((src / "build").glob("*.o")), "cached objects are moved out of the staging dir"
    log = (src / "robot.build.log").read_text()
    assert "[wrapper_core] rc=0" in log


def test_warm_build_links_without_compiling(env):
    fake, src, objects = env
    _build(src, objects)
    fake.compiled.clear()
    _build(src, objects)
    assert fake.compiled == [] and fake.links == 2
    assert "[wrapper_kinematics] cached wrapper_kinematics-" in (src / "robot.build.log").read_text()


@pytest.mark.parametrize("key", ["CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"])
def test_implicit_header_build_neither_reads_nor_populates_shared_objects(env, monkeypatch, key):
    fake, src, objects = env
    _build(src, objects)
    before = {path: path.read_bytes() for path in objects.glob("*.o")}
    monkeypatch.setenv(key, "/untracked/headers")
    fake.compiled.clear()
    _build(src, objects)
    assert len(fake.compiled) == 3
    (src / "wrapper_core.cu").write_text("// changed while using implicit includes")
    fake.compiled.clear()
    _build(src, objects, reuse=False)
    assert len(fake.compiled) == 3
    assert {path: path.read_bytes() for path in objects.glob("*.o")} == before
    monkeypatch.delenv(key)
    fake.compiled.clear()
    _build(src, objects)
    assert fake.compiled == ["wrapper_core"]


@pytest.mark.parametrize("name", _cache._NVCC_FLAG_ENV)
def test_nvcc_scalar_flags_reuse_and_rekey_objects(env, monkeypatch, name):
    fake, src, objects = env
    for value in ("-D VALUE=10", "-D VALUE=20"):
        monkeypatch.setenv(name, value)
        _build(src, objects)
        assert len(fake.compiled) == 3
        fake.compiled.clear()
        _build(src, objects)
        assert not fake.compiled


@pytest.mark.parametrize("option", [
    "-Iheaders", "--include-path=headers", "-isystem /headers", "-include cfg.h",
    "-Xcompiler=-Iheaders", "--options-file options", "-DHEADER=cfg.h", "-DHEADER=\"cfg.h\"",
])
def test_file_bearing_nvcc_options_leave_shared_objects_untouched(env, monkeypatch, option):
    fake, src, objects = env
    monkeypatch.setenv("NVCC_APPEND_FLAGS", option)
    _build(src, objects)
    _build(src, objects)
    assert len(fake.compiled) == 6
    assert not objects.exists()


def test_changed_build_epoch_rejects_every_prewarmed_object(env, monkeypatch):
    fake, src, objects = env
    with monkeypatch.context() as previous:
        previous.setattr(_cache, "_WRAPPER_BUILD_KEY_EPOCH", b"old")
        _build(src, objects)
    fake.compiled.clear()
    _build(src, objects)
    assert len(fake.compiled) == 3 and len(list(objects.glob("*.o"))) == 6


def test_unit_edit_recompiles_only_that_unit(env):
    fake, src, objects = env
    _build(src, objects)
    fake.compiled.clear()
    (src / "wrapper_kinematics.cu").write_text("// kinematics v2\n")
    _build(src, objects)
    assert fake.compiled == ["wrapper_kinematics"]
    assert len(list(objects.glob("*.o"))) == 4


@pytest.mark.parametrize("shared", ["grid.cuh", "wrapper_common.cuh"])
def test_shared_header_edit_recompiles_every_unit(env, shared):
    fake, src, objects = env
    _build(src, objects)
    fake.compiled.clear()
    (src / shared).write_text(f"// {shared} v2\n")
    _build(src, objects)
    assert len(fake.compiled) == 3


def test_flag_change_recompiles_every_unit(env):
    fake, src, objects = env
    _build(src, objects)
    fake.compiled.clear()
    _build(src, objects, flags=("-DGRID_RBD_MAX_BATCH=8",))
    assert len(fake.compiled) == 3


def test_torch_namespace_key_touches_only_the_core_object(env):
    """The store key (torch op namespace) is a core-only flag: two store
    entries differing only in that key share every family object."""
    fake, src, objects = env
    _build(src, objects, core_flags=["-DGRID_RBD_TORCH_KEY=kaaa"])
    fake.compiled.clear()
    _build(src, objects, core_flags=["-DGRID_RBD_TORCH_KEY=kbbb"])
    assert fake.compiled == ["wrapper_core"]


def test_staging_dir_path_is_not_part_of_the_key(env, tmp_path):
    """Every build generates into a fresh .gen_<pid> dir; the same sources
    elsewhere must hit."""
    fake, src, objects = env
    _build(src, objects)
    fake.compiled.clear()
    other = tmp_path / "store" / ".gen_2"
    other.mkdir()
    for f in src.glob("*.cu*"):
        (other / f.name).write_bytes(f.read_bytes())
    _build(other, objects)
    assert fake.compiled == []


def test_force_rebuild_recompiles_but_refreshes_the_cache(env):
    fake, src, objects = env
    _build(src, objects)
    fake.compiled.clear()
    _build(src, objects, reuse=False)
    assert len(fake.compiled) == 3
    assert len(list(objects.glob("*.o"))) == 3, "same keys, overwritten in place"


def test_no_cache_dir_deletes_objects_after_link(env):
    fake, src, objects = env
    _build(src, None)
    assert len(fake.compiled) == 3
    assert not list((src / "build").glob("*.o")) and (src / "robot.so").exists()


def test_object_prune_is_opt_in_and_hits_refresh_mtime(env, monkeypatch):
    import os, time
    fake, src, objects = env
    _build(src, objects)
    objs = sorted(objects.glob("*.o"))
    old = time.time() - 30 * 86400
    for o in objs:
        os.utime(o, (old, old))
    # default: keep forever — nothing is pruned, however old
    stale = objects / "wrapper_kinematics-deadbeef.o"
    stale.write_bytes(b"x"); os.utime(stale, (old, old))
    fake.compiled.clear()
    _build(src, objects)
    assert fake.compiled == [] and stale.exists() and len(list(objects.glob("*.o"))) == 4
    # opt-in knob: a hit refreshes the object it links from, so the three live
    # objects survive and only the unreferenced stale one ages out
    monkeypatch.setenv("GRID_RBD_OBJECT_CACHE_DAYS", "14")
    _build(src, objects)
    assert not stale.exists() and sorted(objects.glob("*.o")) == objs


def test_split_compile_knob_targets_only_the_named_units(env, monkeypatch):
    """GRID_RBD_SPLIT_COMPILE=N adds --split-compile=N to the named family units
    only (default integrator_gradient); off by default; a unit's object key
    changes with it (its flags are hashed)."""
    fake, src, objects = env
    (src / "wrapper_integrator_gradient.cu").write_text("// ig v1\n")
    seen = {}
    orig = fake.__call__

    def spy(cmd, *a, **k):
        if "-c" in cmd:
            seen[Path(cmd[cmd.index("-c") + 1]).stem] = [f for f in cmd if f.startswith("--split-compile")]
        return orig(cmd, *a, **k)
    monkeypatch.setattr(_compile.subprocess, "run", spy)
    _build(src, objects)
    assert all(v == [] for v in seen.values()), seen
    seen.clear(); fake.compiled.clear()
    monkeypatch.setenv("GRID_RBD_SPLIT_COMPILE", "8")
    _build(src, objects)
    assert fake.compiled == ["wrapper_integrator_gradient"], "only the targeted unit re-keys"
    assert seen == {"wrapper_integrator_gradient": ["--split-compile=8"]}
    monkeypatch.setenv("GRID_RBD_SPLIT_COMPILE_UNITS", "kinematics,dyn_values")
    seen.clear(); fake.compiled.clear()
    _build(src, objects)
    # integrator_gradient drops back to its flag-free key, whose object is still cached
    assert sorted(fake.compiled) == ["wrapper_dyn_values", "wrapper_kinematics"]
    assert seen["wrapper_kinematics"] == ["--split-compile=8"] and "wrapper_integrator_gradient" not in seen

def test_explicit_host_selector_follows_nvcc_precedence_through_link(env, tmp_path, monkeypatch):
    fake, src, objects = env
    hosts = [tmp_path / name for name in "abcd"]
    for host in hosts:
        host.write_text("driver")
        host.chmod(0o755)
    monkeypatch.setenv("NVCC_CCBIN", str(hosts[0]))
    monkeypatch.setenv("NVCC_PREPEND_FLAGS", f"--compiler-bindir={hosts[1]}")
    flags = ("-ccbin", str(hosts[2]))
    _build(src, objects, flags=flags)
    assert f"-ccbin={hosts[2]}" in (src / "robot.build.log").read_text().splitlines()[1]
    fake.compiled.clear()
    hosts[1].write_text("ignored prepend tool")
    monkeypatch.setenv("NVCC_CCBIN", str(hosts[3]))
    _build(src, objects, flags=flags)
    assert not fake.compiled
    hosts[2].write_text("changed effective command-line host")
    _build(src, objects, flags=flags)
    assert len(fake.compiled) == 3
    monkeypatch.setenv("NVCC_APPEND_FLAGS", f"-ccbin {hosts[3]}")
    _build(src, objects, flags=flags)
    fake.compiled.clear()
    hosts[2].write_text("ignored command-line host")
    _build(src, objects, flags=flags)
    assert not fake.compiled


def test_changing_compiler_during_compilation_does_not_publish_the_object(env, tmp_path, monkeypatch):
    fake, src, objects = env
    host = tmp_path / "host"
    host.write_text("original")
    host.chmod(0o755)
    monkeypatch.setenv("NVCC_CCBIN", str(host))
    for unit in ("wrapper_dyn_values.cu", "wrapper_kinematics.cu"):
        (src / unit).unlink()

    def replace_while_compiling(cmd, **kw):
        result = fake(cmd, **kw)
        if "-c" in cmd:
            host.write_text("replacement host")  # size changes even on coarse timestamp filesystems
        return result

    monkeypatch.setattr(_compile.subprocess, "run", replace_while_compiling)
    with pytest.raises(RuntimeError, match="host compiler changed"):
        _build(src, objects)
    assert not list(objects.glob("*.o"))


def test_numerics_change_recompiles_all_units(env, monkeypatch):
    fake, src, objects = env
    _build(src, objects)
    fake.compiled.clear()
    monkeypatch.setattr(_cache, "_NUMERICS", "future")
    _build(src, objects)
    assert len(fake.compiled) == 3


def test_build_reports_actual_units_after_link_in_callers_context(env):
    from grid_rbd._cache_events import observe_wrapper
    _, src, objects = env
    with observe_wrapper() as outer:
        _build(src, objects)
        with observe_wrapper() as inner:
            _build(src, objects)
        (src / "wrapper_core.cu").write_text("// changed")
        _build(src, objects)
        _build(src, objects, reuse=False)
    assert outer == [(3, 0), (1, 2), (3, 0)]
    assert inner == [(0, 3)]


@pytest.mark.parametrize("link,rc", [(False, 1), (False, -9), (True, 1)])
def test_build_advice_at_failure_site(env, monkeypatch, link, rc):
    from types import SimpleNamespace
    fake, src, objects = env

    def fail(cmd, **kwargs):
        if ("-c" not in cmd) == link:
            return SimpleNamespace(returncode=rc)
        return fake(cmd, **kwargs)

    monkeypatch.setattr(_compile.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="linker failed" if link else "compiler failed") as raised:
        _build(src, objects)
    assert ("force_rebuild=True" in str(raised.value)) == link
    assert ("GRID_RBD_BUILD_JOBS=1" in str(raised.value)) == (rc == -9)
