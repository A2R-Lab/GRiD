"""Six messages, each raised through the call a user makes and read as the user receives it.

CPU only. A test that looks for a quoted string in the source passes whether or not the
product ever raises it, so every case here goes through the real call:

* a closed handle and a failing native call use the real RobotHandle and the compiled
  decoder of return codes. The robot library is a stand-in built here with the host C
  compiler: it exports every symbol the loader requires and returns the code the test sets,
  so the injected failure sits at the C ABI;
* the build notice comes from the real register_robot and the real unit build, run over a
  stand-in compiler in the staging directory that register_robot chose;
* the missing file and the wrong end-effector name go through load_robot and
  register_robot with the real parser and generator.

test/python_wrappers/test_runtime_contexts.py closes real handles on the three surfaces.
"""
from __future__ import annotations

import ctypes
import logging
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import grid_rbd
from grid_rbd import _cache, _compile
from grid_rbd._handle import RobotHandle

from test.wrapper_build_stubs import ARCH, stubs  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]

URDF_OK = """<robot name="okbot">
  <link name="base"/>
  <link name="l1">
    <inertial><mass value="1"/><origin xyz="0 0 0.1"/>
      <inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="l1"/>
    <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="10" velocity="1"/>
  </joint>
</robot>
"""

# ─── a stand-in robot library for the real loader and decoder ────────────────

_SIZES = {"grid_rbd_num_joints": 2, "grid_rbd_num_vel": 2, "grid_rbd_num_ees": 1, "grid_rbd_num_bodies": 2,
          "grid_rbd_max_batch": 8, "grid_rbd_max_perf_level_threads": 64, "grid_rbd_algo_count": 0}
_ALWAYS_OK = {"grid_rbd_init", "grid_rbd_close", "grid_rbd_ctx_close", "grid_rbd_threads_per_block",
              "grid_rbd_set_threads_per_block", "grid_rbd_kernel_max_threads"}


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    """(path, set_rc): every other exported call returns the code given to set_rc."""
    required = sorted(set(re.findall(r'require_sym\("(\w+)"\)', (ROOT / "bindings/src/_core.cpp").read_text())))
    assert len(required) > 40 and set(_SIZES) | _ALWAYS_OK <= set(required)
    lines = ["static int code = 0;", "void stand_in_set_rc(int rc) { code = rc; }"]
    for name in required:
        value = str(_SIZES[name]) if name in _SIZES else "0" if name in _ALWAYS_OK else "code"
        lines.append(f"long long {name}(void) {{ return {value}; }}")
    folder = tmp_path_factory.mktemp("stand_in_robot")
    (folder / "robot.c").write_text("\n".join(lines) + "\n")
    subprocess.run([shutil.which("cc") or shutil.which("gcc"), "-shared", "-fPIC", str(folder / "robot.c"),
                    "-o", str(folder / "robot.so")], check=True)
    set_rc = ctypes.CDLL(str(folder / "robot.so")).stand_in_set_rc
    yield folder / "robot.so", set_rc
    set_rc(0)


def _handle(library):
    return RobotHandle("stand_in", str(library[0]), {"num_joints": 2, "num_vel": 2, "num_ees": 1})


STATE = np.zeros((4, 2), np.float32)


# ─── 1. a closed handle ──────────────────────────────────────────────────────

def test_a_closed_handle_says_that_it_is_closed(library):
    handle = _handle(library)
    assert handle.inverse_dynamics(STATE, STATE, STATE).shape == (4, 2)
    handle.close()
    uses = {"a call": lambda: handle.inverse_dynamics(STATE, STATE, STATE), "num_joints": lambda: handle.num_joints,
            "nq": lambda: handle.nq, "ctx_id": lambda: handle.ctx_id, "model_version": lambda: handle.model_version,
            "set_threads_per_block": lambda: handle.set_threads_per_block(64), "device_profile": lambda: handle.device_profile}
    messages = set()
    for what, use in uses.items():
        with pytest.raises(RuntimeError) as raised:
            use()
        messages.add(str(raised.value))
        assert "closed robot handle" in str(raised.value) and "close()" in str(raised.value), what
        assert "NoneType" not in str(raised.value), what
    assert len(messages) == 1, "one message, whatever the handle was asked"
    handle.close()   # still idempotent


def test_a_handle_used_after_its_with_block_says_that_it_is_closed(library):
    with _handle(library) as handle:
        handle.forward_dynamics(STATE, STATE, STATE)
    with pytest.raises(RuntimeError, match="closed robot handle") as raised:
        handle.forward_dynamics(STATE, STATE, STATE)
    assert "'with' block" in str(raised.value)


def test_the_armature_of_a_closed_handle_keeps_its_own_message(library):
    handle = _handle(library)
    handle.close()
    with pytest.raises(RuntimeError, match="Cannot read armature from a closed robot handle"):
        _ = handle.armature
    with pytest.raises(RuntimeError, match="Cannot set armature on a closed robot handle"):
        handle.set_armature([0.0, 0.0])


# ─── 2. a failed allocation at context creation ──────────────────────────────

def _failure(library, rc, call):
    handle = _handle(library)
    library[1](rc)
    try:
        with pytest.raises(RuntimeError) as raised:
            call(handle)
    finally:
        library[1](0)
        handle.close()
    return str(raised.value)


@pytest.mark.parametrize("call, name", [(lambda h: h.inverse_dynamics(STATE, STATE, STATE), "inverse_dynamics"),
                                        (lambda h: h.context(), "ctx_create")])
def test_a_failed_allocation_names_context_creation(library, call, name):
    """Context creation returns 100 + cudaErrorMemoryAllocation when its arena does not fit:
    on the first call of a handle, and in context()."""
    message = _failure(library, 102, call)
    assert message.startswith(f"{name} failed: rc=102 (CUDA error 2 = cudaErrorMemoryAllocation")
    assert "context" in message and "allocat" in message and "stderr" in message
    assert "kernel sync" not in message and "launch or sync" not in message


def test_other_errors_of_that_range_list_context_creation_as_a_stage(library):
    message = _failure(library, 101, lambda h: h.inverse_dynamics(STATE, STATE, STATE))
    assert message.endswith("(CUDA error 1 = cudaErrorInvalidValue at context creation, kernel launch or sync)")


# ─── 3. the hint after a refused launch ──────────────────────────────────────

@pytest.mark.parametrize("rc", [201, 901])
def test_the_launch_hint_names_a_public_method(library, rc):
    message = _failure(library, rc, lambda h: h.integrator(STATE, STATE, STATE, 0.01))
    assert "at kernel LAUNCH" in message
    named = set(re.findall(r"\b(?:handle\.)?(set_\w+)", message))
    assert named == {"set_threads_per_block"}
    import grid_rbd._surface_common as surfaces
    owners = [RobotHandle] + [cls for cls in vars(surfaces).values() if isinstance(cls, type) and "close" in vars(cls)]
    assert len(owners) == 2
    for owner in owners:
        assert callable(getattr(owner, "set_threads_per_block")), owner


# ─── 4. the build notice ─────────────────────────────────────────────────────

class _Compiler:
    """Stands in for nvcc; at every unit it looks for each file the notice named."""

    def __init__(self, notices, fail=False):
        self.notices, self.fail, self.present = notices, fail, []

    def named(self):
        (start,) = [n for n in self.notices if "compiling the dynamics" in n]
        return [Path(p) for p in re.findall(r"(/\S*robot\.build\.log)", start)]

    def __call__(self, cmd, *args, **kwargs):
        out = Path(cmd[cmd.index("-o") + 1])
        if "-c" in cmd:
            self.present.append([p.is_file() for p in self.named()])
        out.write_bytes(b"stand-in")

        class Result:
            returncode = 1 if self.fail and "-c" in cmd else 0
        return Result()


@pytest.fixture
def notices(monkeypatch):
    seen = []

    class Collect(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    handler = Collect()
    logging.getLogger("grid_rbd").addHandler(handler)
    monkeypatch.delenv("GRID_RBD_QUIET", raising=False)
    yield seen
    logging.getLogger("grid_rbd").removeHandler(handler)


def _unit_build(compiler, monkeypatch, stubs):
    """Generation stays the stub; the units are built by the real _build_units."""
    def generate(urdf_path, options, out_dir):
        meta = stubs.generate_sources(urdf_path, options, out_dir)
        for unit in ("wrapper_core", "wrapper_kinematics", "wrapper_dyn_values"):
            (Path(out_dir) / f"{unit}.cu").write_text(f"// {unit}\n")
        return meta

    def compile_sources(gen_dir, meta, options, *, cuda_arch, max_batch, object_cache_dir=None, reuse_objects=True, **_):
        _compile._build_units(["/stand-in/nvcc", "-O3"], Path(gen_dir), Path(gen_dir) / "robot.so", f"sm_{cuda_arch}",
                              object_cache_dir=object_cache_dir, reuse_objects=reuse_objects)
        return stubs.compile_sources(gen_dir, meta, options, cuda_arch=cuda_arch, max_batch=max_batch,
                                     torch_op_key=None, build_inputs=None)

    monkeypatch.setattr(_compile.subprocess, "run", compiler)
    monkeypatch.setattr(_cache, "_host_driver_version", lambda exe: "stand-in compiler")
    monkeypatch.setattr(grid_rbd, "generate_sources", generate)
    monkeypatch.setattr(grid_rbd, "compile_sources", compile_sources)


def test_the_build_notice_names_a_log_that_exists_while_the_build_runs(stubs, notices, monkeypatch):
    compiler = _Compiler(notices)
    _unit_build(compiler, monkeypatch, stubs)
    _, so_path, _ = grid_rbd.warm_robot("noticed", urdf_string=URDF_OK, cache_dir=stubs.cache_dir, cuda_arch=ARCH)
    (start,) = [n for n in notices if "compiling the dynamics" in n]
    assert "robot.build.log" in start
    assert len(compiler.present) == 3 and all(present == [True] for present in compiler.present), \
        "the notice names no file that is there to read while the build runs"
    (log,) = compiler.named()
    # what the notice says happens to it afterwards
    assert not log.exists() and "[wrapper_core] rc=0" in (so_path.parent / "robot.build.log").read_text()
    assert "cache entry" in start and "succe" in start


def test_the_log_named_by_the_build_notice_goes_with_a_failed_build(stubs, notices, monkeypatch):
    compiler = _Compiler(notices, fail=True)
    _unit_build(compiler, monkeypatch, stubs)
    with pytest.raises(RuntimeError, match="The CUDA compiler failed"):
        grid_rbd.warm_robot("noticed", urdf_string=URDF_OK, cache_dir=stubs.cache_dir, cuda_arch=ARCH)
    assert compiler.present and all(present == [True] for present in compiler.present), \
        "the notice names no file that is there to read while the build runs"
    (log,) = compiler.named()
    assert not log.exists() and not list(stubs.cache_dir.glob("store/*/robot.build.log"))
    (start,) = [n for n in notices if "compiling the dynamics" in n]
    assert re.search(r"removed if (the build|it) fails", start)


# ─── 5. load_robot on a missing file ─────────────────────────────────────────

def test_load_robot_explains_a_missing_file_as_register_robot_does(tmp_path, monkeypatch):
    missing = tmp_path / "nowhere" / "robot.urdf"
    with pytest.raises(FileNotFoundError) as registered:
        grid_rbd.register_robot("missing", str(missing), cache_dir=tmp_path / "cache", cuda_arch=ARCH)
    with pytest.raises(FileNotFoundError) as loaded:
        grid_rbd.load_robot(str(missing), cache_dir=tmp_path / "untouched", cuda_arch=ARCH)
    assert type(loaded.value) is FileNotFoundError
    message = str(loaded.value)
    assert message == str(registered.value)
    assert "URDF file not found" in message and str(missing) in message and "urdf_path=" in message
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError) as relative:
        grid_rbd.load_robot("robot.urdf", backend="jax", floating_base=True)
    assert str(relative.value).startswith(f"URDF file not found: {tmp_path / 'robot.urdf'}. ")
    assert not (tmp_path / "untouched").exists(), "load_robot creates nothing for a file that is not there"


# ─── 6. a wrong ee_joint_names entry ─────────────────────────────────────────

def _wrong_name(tmp_path, **names):
    with pytest.raises(ValueError) as raised:
        grid_rbd.register_robot("wrong_name", urdf_string=URDF_OK, cache_dir=tmp_path / "cache", cuda_arch=ARCH, **names)
    return str(raised.value)


def test_a_wrong_end_effector_name_is_reported_under_the_argument_that_carried_it(tmp_path):
    message = _wrong_name(tmp_path, ee_joint_names=["l1"])          # a link, not a joint
    assert message == "ee_joint_names entry 'l1' is neither a joint nor a fixed joint of this URDF"
    message = _wrong_name(tmp_path, ee_joint_names=["j1"], cost_frames=["l1"])
    assert message == "cost frame 'l1' is neither a joint nor a fixed joint of this URDF"
    assert not list((tmp_path / "cache").glob("store/*/robot.so"))
