"""get_robot's just-in-time path + the one-time build notice (CPU-only: the
compile halves are stubbed)."""
from __future__ import annotations
from importlib import import_module
import logging
import multiprocessing
from pathlib import Path
import pytest
import grid_rbd
from test.wrapper_build_stubs import (ARCH, URDF, BuildStubs, _HandleStub, _clean_generation_env, _warm, stubs)


def test_miss_without_urdf_raises_with_the_three_ways_out(tmp_path):
    with pytest.raises(grid_rbd.RobotNotRegisteredError) as ei:
        grid_rbd.get_robot("nope", cache_dir=tmp_path)
    msg = str(ei.value)
    assert "register_robot" in msg and "get_robot('nope', urdf_path=...)" in msg and "load_robot" in msg


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_register_opts_without_urdf_is_an_error(tmp_path, monkeypatch, backend):
    if backend != "numpy":
        framework = import_module(f"grid_rbd.{backend}")
        monkeypatch.setattr(framework, f"_require_{backend}", lambda: None)
    with pytest.raises(TypeError, match="floating_base.*but no urdf_path"):
        grid_rbd.get_robot("nope", cache_dir=tmp_path, backend=backend, floating_base=True)


def test_miss_with_urdf_registers_then_hit_ignores_it(stubs, monkeypatch):
    calls = []

    def rec(name, urdf_path=None, **kw):
        calls.append((name, urdf_path, kw))
        _warm(stubs, name=name)
        return _HandleStub(name, None, None)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)
    monkeypatch.setattr(grid_rbd, "register_robot", rec)
    monkeypatch.setattr(grid_rbd, "RobotHandle", _HandleStub)
    h = grid_rbd.get_robot("jit", cache_dir=stubs.cache_dir, urdf_path="/robots/jit.urdf", floating_base=True)
    assert calls == [("jit", "/robots/jit.urdf", {"cache_dir": stubs.cache_dir, "floating_base": True,
                                               "output_convention": "pinocchio", "_profile_overlay": "pybind"})]
    assert h.name == "jit"
    # a hit never re-registers, even with a urdf_path
    grid_rbd.get_robot("jit", cache_dir=stubs.cache_dir, urdf_path="/elsewhere.urdf")
    assert len(calls) == 1


def test_build_notice_is_a_warning_only_when_compiling(stubs, caplog, monkeypatch):
    caplog.set_level(logging.WARNING, logger="grid_rbd")
    monkeypatch.delenv("GRID_RBD_QUIET", raising=False)
    _warm(stubs)
    msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("compiling the dynamics of" in m and "one-time" in m for m in msgs)
    assert any(m.startswith("grid_rbd: built") for m in msgs)
    caplog.clear()
    _warm(stubs)          # warm hit: silent
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
    caplog.clear()
    monkeypatch.setenv("GRID_RBD_QUIET", "1")
    stubs.emitted = "// grid.cuh v2\n"
    monkeypatch.setattr(grid_rbd._cache, "_codegen_source_hash", lambda: "edited")
    _warm(stubs)          # recompiles, but quiet
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_build_notices_explain_repeated_implicit_include_builds(stubs, caplog, monkeypatch):
    monkeypatch.delenv("GRID_RBD_QUIET", raising=False)
    monkeypatch.setenv("CPATH", "headers")
    for _ in range(2):
        caplog.clear()
        _warm(stubs)
        assert "a fresh nvcc build" in caplog.text and "CPATH" in caplog.text
        assert "one-time" not in caplog.text
        assert f"get_robot('probe', cache_dir={str(stubs.cache_dir)!r})" in caplog.text


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("operation", ["register_robot", "get_robot"])
def test_framework_handle_keeps_base_artifact_if_registration_changes(stubs, monkeypatch, backend, operation):
    """Rebind the name after opening the base and before resolving framework ops."""

    class Base(_HandleStub):
        def __init__(self, name, so, meta):
            super().__init__(name, so, meta)
            self._so_path = so
            self.dtype = meta["dtype"]

        def apply_batch_overlay(self, profile):
            pass

    mod = import_module(f"grid_rbd.{backend}")
    pool_setup = "_install_xla_device_pool" if backend == "jax" else "_install_torch_device_pool"
    handle_class = "JaxRobotHandle" if backend == "jax" else "TorchRobotHandle"
    monkeypatch.setattr(mod, f"_require_{backend}", lambda: None)
    monkeypatch.setattr(grid_rbd, "RobotHandle", Base)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)

    def rebind(base):
        new, _, _ = _warm(stubs, max_batch_size=257)
        assert new != Path(base._so_path).parent.name

    monkeypatch.setattr(mod, pool_setup, rebind)
    monkeypatch.setattr(mod, handle_class, lambda base, key, path, **kw: (base, key, path))
    args = dict(name="probe", backend=backend, cache_dir=stubs.cache_dir)
    if operation == "get_robot":
        _warm(stubs)
    else:
        args.update(urdf_string=URDF, cuda_arch=ARCH)
    base, key, path = getattr(grid_rbd, operation)(**args)
    assert path == base._so_path
    assert key == Path(base._so_path).parent.name
    assert grid_rbd.manifest_lookup(stubs.cache_dir, "probe")["cache_key"] != key


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("convention,override,expected", [
    ("pinocchio", None, False), ("mujoco", None, True),
    ("mujoco", False, False), ("pinocchio", True, True),
])
def test_get_robot_miss_matches_registration_physics(tmp_path, monkeypatch, backend, convention, override, expected):
    """Stop at the resolved generation options, before toolchain discovery."""
    if backend != "numpy":
        framework = import_module(f"grid_rbd.{backend}")
        monkeypatch.setattr(framework, f"_require_{backend}", lambda: None)

    class Captured(Exception):
        pass

    def capture(urdf, options, arch, *, identity):
        raise Captured(options)

    monkeypatch.setattr(grid_rbd, "build_identity", lambda arch: {})
    monkeypatch.setattr(grid_rbd, "compute_cache_key", capture)
    opts = dict(backend=backend, urdf_path=grid_rbd.example_urdf("iiwa14"),
                cache_dir=tmp_path, cuda_arch=ARCH, output_convention=convention)
    if override is not None:
        opts["use_joint_dynamics"] = override
    for build in (grid_rbd.register_robot, grid_rbd.get_robot):
        with pytest.raises(Captured) as exc:
            build("arm", **opts)
        assert exc.value.args[0].get("use_joint_dynamics", False) is expected


def test_named_hit_keeps_the_build_when_convention_and_options_change(stubs, monkeypatch):
    monkeypatch.setattr(grid_rbd, "RobotHandle", _HandleStub)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)
    opts = dict(urdf_path=grid_rbd.example_urdf("iiwa14"), cache_dir=stubs.cache_dir, cuda_arch=ARCH)
    grid_rbd.get_robot("arm", output_convention="mujoco", **opts)
    original = grid_rbd.manifest_lookup(stubs.cache_dir, "arm")
    assert grid_rbd.build_plan("arm", use_joint_dynamics=True, **opts)["cached"]
    for override in (None, False, True):
        extra = {} if override is None else {"use_joint_dynamics": override}
        handle = grid_rbd.get_robot("arm", output_convention="pinocchio", **opts, **extra)
        assert handle.output_convention == "pinocchio"
        assert grid_rbd.manifest_lookup(stubs.cache_dir, "arm") == original
    assert not grid_rbd.build_plan("arm", use_joint_dynamics=False, **opts)["cached"]
    assert (stubs.generate_calls, stubs.compile_calls) == (1, 1)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_miss_does_not_reopen_another_registration(tmp_path, monkeypatch, backend):
    """Another thread can rebind the name before register_robot returns."""
    opened = _HandleStub("arm", None, None)
    looked_up = []
    monkeypatch.setattr(grid_rbd, "manifest_lookup", lambda *a: looked_up.append(a))
    overlay = {"numpy": "pybind", "jax": None, "torch": "torch"}[backend]
    if backend != "numpy":
        mod = import_module(f"grid_rbd.{backend}")
        monkeypatch.setattr(mod, f"_require_{backend}", lambda: None)
        monkeypatch.setattr(mod, "_from_base", lambda base, convention: base)

    def register(name, path, **kw):
        assert kw["_profile_overlay"] == overlay
        assert kw["output_convention"] == "mujoco"
        return opened

    # Enter the public lookup first so only the miss calls the stub.
    monkeypatch.setattr(grid_rbd, "register_robot", register)
    got = grid_rbd.get_robot("arm", tmp_path, backend=backend, urdf_path="arm.urdf",
                             output_convention="mujoco")
    assert got is opened and len(looked_up) == 1


def _replace_registration(cache_dir, path):
    """A separate interpreter rebinds the name while the first call is returning."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(grid_rbd, "compile_sources", BuildStubs().compile_sources)
        patch.setattr(grid_rbd, "RobotHandle", _HandleStub)
        handle = grid_rbd.register_robot("shared", path, cuda_arch=ARCH, cache_dir=cache_dir,
                                         max_batch_size=17)
        assert handle.entry["max_batch"] == 17


def test_two_processes_rebinding_one_name_return_their_own_build(tmp_path, monkeypatch):
    """Exercise real generation and publication. Only native compile/load are stubbed."""

    path = grid_rbd.example_urdf("iiwa14")
    publish = grid_rbd.manifest_register

    def publish_then_replace(*args):
        publish(*args)
        # Deterministically put a second publication between the first one and
        # get_robot returning. A name lookup after registration would lose here.
        child = multiprocessing.get_context("spawn").Process(
            target=_replace_registration, args=(tmp_path, path))
        child.start()
        child.join(timeout=90)
        if child.is_alive():
            child.terminate()
            child.join()
            pytest.fail("the competing registration did not finish")
        assert child.exitcode == 0

    monkeypatch.setattr(grid_rbd, "manifest_register", publish_then_replace)
    monkeypatch.setattr(grid_rbd, "compile_sources", BuildStubs().compile_sources)
    monkeypatch.setattr(grid_rbd, "RobotHandle", _HandleStub)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)
    first = grid_rbd.get_robot("shared", tmp_path, urdf_path=path, max_batch_size=11)
    latest = grid_rbd.get_robot("shared", tmp_path)
    assert (first.entry["max_batch"], latest.entry["max_batch"]) == (11, 17)
    assert first.so_path != latest.so_path
    assert Path(first.so_path).is_file() and Path(latest.so_path).is_file()
    assert Path(latest.so_path).parent.name == latest.entry["cache_key"]
