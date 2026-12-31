"""Host-only lock checks against the actual extension. No device or CUDA runtime."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import time
import weakref
from pathlib import Path
import re
import subprocess
import threading

import numpy as np
import pytest

from grid_rbd import _core
from grid_rbd._handle import RobotHandle, SecondOrderFD, SecondOrderID, _consistent_load

# Make a wait observable without risking an unbounded deadlock. A competing
# native operation gets a chance to enter while the first has dropped the GIL.
LIBRARY = r"""
#include <atomic>
#include <chrono>
#include <thread>
extern "C" int PyGILState_Check();
static std::atomic<int> inside{0}, overlaps{0}, held{0}, entries{0};
static int check() {
    if (PyGILState_Check()) ++held;
    ++entries;
    return 0;
}
static int staged() {
    if (++inside != 1) ++overlaps;
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    --inside;
    return check();
}
extern "C" {
static std::atomic<int> close_state{0}, closes{0};
void hold_close(int state) { close_state = state; }
int closing() { return close_state.load(); }
int close_count() { return closes.load(); }
int grid_rbd_close() {
    ++closes;
    if (close_state == 1) {
        close_state = 2;
        for (int i = 0; i < 3000 && close_state == 2; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return 0;
}
int errors() { return held.exchange(0) + overlaps.exchange(0); }
int count() { return entries.exchange(0); }
int grid_rbd_forward_dynamics(long long, const float*, const float*, const float*,
                              float*, int, float, const float*) { return staged(); }
int grid_rbd_forward_dynamics_armature_gradient(long long, const float*, const float*,
                              const float*, float*, int, float, const float*) { return staged(); }
int grid_rbd_minv(long long, const float*, float*, int) { return staged(); }
int grid_rbd_ctx_version(long long, unsigned long long*) { return check(); }
int grid_rbd_ctx_default_id(long long *id) { *id = 47; return check(); }
int grid_rbd_set_inertia_params(long long, const float*) { return check(); }
int grid_rbd_ctx_profile(long long, void*) { return check(); }
int grid_rbd_threads_per_block(long long) { return check(); }
static std::atomic<int> refuse{0};
void refuse_removal() { refuse = 1; }
int grid_rbd_set_device_pool(void* p, unsigned long long, int) {
    return p ? 0 : refuse.exchange(0);
}
"""


@pytest.fixture(scope="module")
def robot(tmp_path_factory):
    folder = tmp_path_factory.mktemp("host")
    src = Path(__file__).resolve().parents[1] / "bindings/src/_core.cpp"
    names = set(re.findall(r'(?:require|opt)_sym\("(\w+)"', src.read_text()))
    dims = dict(num_joints=7, num_vel=7, num_bodies=7, num_ees=1, max_batch=16,
                num_armature_params=7)
    stubs = [f"int {n}() {{ return {dims.get(n.removeprefix('grid_rbd_'), 0)}; }}"
             for n in sorted(names) if f"int {n}(" not in LIBRARY]
    path = str(folder / "robot.so")
    subprocess.run(["g++", "-x", "c++", "-std=c++17", "-shared", "-fPIC", "-pthread",
                    "-o", path, "-"], input=LIBRARY + "\n".join(stubs) + "}", text=True, check=True)
    return path, ctypes.CDLL(path)


def test_queries_release_interpreter_lock(robot):
    path, lib = robot
    runner = _core.Runner(path)
    runner.ctx_default_id()
    runner.ctx_version(0)
    runner.ctx_profile(0)
    _ = runner.threads_per_block
    runner.set_inertia_params(np.zeros(70, np.float32))
    assert lib.count() == 5
    assert lib.errors() == 0


@pytest.mark.parametrize("alias,ctx", [(False, 0), (True, 0), (True, 23)])
def test_shared_staging_across_signatures(robot, alias, ctx):
    path, lib = robot
    first = _core.Runner(path)
    other = _core.Runner(path) if alias else first
    for runner in first, other:
        runner.bind_context(ctx)
    q = np.zeros((2, 7), np.float32)
    calls = [lambda: first.forward_dynamics(q, q, q, -9.81, None),
             lambda: other.minv(q),
             lambda: other.forward_dynamics_armature_gradient(q, q, q, -9.81, None)]
    barrier = threading.Barrier(len(calls), timeout=5)

    def submit(fn):
        for _ in range(5):
            barrier.wait()
            fn()

    with ThreadPoolExecutor(len(calls)) as workers:
        list(workers.map(submit, calls))
    assert lib.count() == 15
    assert lib.errors() == 0


@pytest.mark.parametrize("key", ["inverse_dynamics_gradient", "forward_dynamics_gradient",
                                 "idsva_so", "fdsva_so"])
def test_changed_model_does_not_publish_partial_output(key):
    class Model:
        num_vel = num_joints = num_bodies = 2
        num_ees = 1
        epoch = 1

        def ctx_id(self):
            return 0

        def ctx_default_id(self):
            return 19

        def ctx_version(self, ctx):
            assert ctx == 19
            return self.epoch

    handle = RobotHandle.__new__(RobotHandle)
    handle._runner = Model()
    handle._dt = np.float32
    handle._output_convention = "mujoco"
    out = np.full((2, 32 if key.endswith("_so") else 8), -1, np.float32)

    def compose(self, q, *, out, f_ext, mutate):
        out.fill(3)
        if mutate:
            self._runner.epoch += 1
        if key.endswith("_so"):
            kind = SecondOrderFD if key == "fdsva_so" else SecondOrderID
            return kind(*self._shape_out(key, out))
        return self._grad_out(key, out, out)

    compose.__name__ = key
    call = _consistent_load(compose)
    args = dict(f_ext=np.ones((2, 12)), out=out)
    with pytest.raises(RuntimeError, match="model changed"):
        call(handle, np.ones((2, 2)), **args, mutate=True)
    assert np.all(out == -1)
    result = call(handle, np.ones((2, 2)), **args, mutate=False)
    assert np.all(out == 3)
    assert np.shares_memory(result[0], out)


def test_hard_link_shares_native_owner(robot, tmp_path):
    path, lib = robot
    alias = tmp_path / "alias.so"
    os.link(path, alias)
    a = _core.Runner(path)
    b = _core.Runner(str(alias))
    before = lib.close_count()
    del b
    after_alias = lib.close_count()
    del a
    assert after_alias == before
    assert lib.close_count() == before + 1


def test_cannot_reopen_during_last_close(robot):
    path, lib = robot
    owners = [_core.Runner(path)]
    with ThreadPoolExecutor(1) as pool:
        lib.hold_close(1)
        future = pool.submit(owners.clear)
        try:
            deadline = time.monotonic() + 2
            while lib.closing() != 2 and time.monotonic() < deadline:
                time.sleep(0.001)
            assert lib.closing() == 2
            with pytest.raises(RuntimeError, match="closing"):
                owners.append(_core.Runner(path))
            assert not future.done()
        finally:
            lib.hold_close(0)
            future.result(timeout=5)
    _core.Runner(path)


def test_refused_pool_removal_keeps_owner_until_successful_retry(robot):
    path, lib = robot
    a, b = _core.Runner(path), _core.Runner(path)
    data = np.empty(256, np.uint8)
    ref = weakref.ref(data)
    assert a.install_owned_device_pool(data.ctypes.data, data.nbytes, 1, data)
    del data, a
    assert b.has_owned_device_pool() and ref() is not None
    for _ in range(2):
        lib.refuse_removal()
        before = lib.close_count()
        del b
        assert lib.close_count() == before + 1
        assert ref() is not None
        b = _core.Runner(path)
        assert b.has_owned_device_pool()
    del b
    assert ref() is None


@pytest.mark.parametrize("ctx", [0, 23])
def test_jax_captures_concrete_context(robot, monkeypatch, ctx):
    jax = pytest.importorskip("jax")
    from grid_rbd.jax import JaxRobotHandle

    base = RobotHandle.__new__(RobotHandle)
    base._runner = _core.Runner(robot[0])
    base._runner.bind_context(ctx)
    base._owns_context = False
    view = JaxRobotHandle.__new__(JaxRobotHandle)
    view._base, view._np_dt = base, np.float32
    monkeypatch.setattr(jax.ffi, "ffi_call", lambda *a, **k: lambda **attrs: attrs["ctx_id"])
    call = view._ffi("test", None)
    assert base.ctx_id == ctx
    base.close()
    assert call() == (ctx or 47)
    robot[1].count()


def test_failed_context_teardown_still_closes_handle():
    # Native teardown can report a CUDA error after removing the context.
    import weakref

    class Runner:
        def ctx_id(self):
            return 41

        def ctx_close(self, ctx):
            raise RuntimeError("teardown failed")

    h = RobotHandle.__new__(RobotHandle)
    h._runner, h._owns_context = Runner(), True
    h._ctx_finalizer = weakref.finalize(h, lambda: None)
    with pytest.raises(RuntimeError, match="teardown failed"):
        h.close()
    with pytest.raises(RuntimeError, match="closed robot handle"):
        _ = h.ctx_id
    h.close()


def test_concurrent_close_keeps_explicit_runner():
    h = RobotHandle.__new__(RobotHandle)
    closed = []

    class Runner:
        def ctx_id(self):
            return 41

        def ctx_close(self, ctx):
            closed.append(ctx)

    class Finalizer:
        detached = False

        def detach(self):
            if self.detached:
                return None
            self.detached = True
            h.close()  # second closer after the first claimed the finalizer
            return self

    h._runner, h._ctx_finalizer, h._owns_context = Runner(), Finalizer(), True
    h.close()
    assert closed == [41]


@pytest.mark.parametrize("name", [
    "inverse_dynamics", "forward_dynamics", "forward_dynamics_armature_gradient",
    "aba", "inverse_dynamics_gradient", "forward_dynamics_gradient", "idsva_so",
    "fdsva_so", "integrator", "integrator_gradient", "plant_step",
    "plant_step_gradient", "plant_step_hessian", "nonlinear_effects",
])
def test_world_load_checks_model_before_computing(name):
    class Checked(Exception):
        pass

    class Runner:
        num_joints = num_vel = 1

        def ctx_id(self):
            return 42

        def ctx_version(self, ctx):
            assert ctx == 42
            raise Checked

    h = RobotHandle.__new__(RobotHandle)
    h._meta = {"floating_base": False}
    h._runner, h._output_convention = Runner(), "mujoco"
    with pytest.raises(Checked):
        getattr(h, name)(f_ext=np.ones((1, 6)))


@pytest.mark.parametrize("failure", ["load", "output"])
def test_failed_load_traceback_releases_last_runner(robot, failure):
    """An exception retained by an interactive session must not pin a mutated model."""
    handle = RobotHandle.__new__(RobotHandle)
    handle._runner, handle._owns_context = _core.Runner(robot[0]), False
    ref = weakref.ref(handle._runner)

    @_consistent_load
    def xfrc_gradient(self, **kwargs):
        raise ValueError("invalid load")

    with pytest.raises((ValueError, KeyError)) as saved:
        xfrc_gradient(handle, **({"out": np.empty(1)} if failure == "output" else {}))
    handle.close()
    assert saved.value.__traceback__ is not None
    assert ref() is None
    robot[1].count()


def test_torch_dispatch_uses_concrete_context(robot, monkeypatch):
    torch = pytest.importorskip("torch")
    from grid_rbd import torch as binding
    from types import SimpleNamespace

    base = RobotHandle.__new__(RobotHandle)
    base._runner, base._owns_context = _core.Runner(robot[0]), False
    base._meta = {"floating_base": False}
    monkeypatch.setattr(binding, "_load_ops", lambda *args: "test_context")
    monkeypatch.setattr(torch.ops, "test_context", SimpleNamespace(query=lambda ctx: ctx))
    monkeypatch.setattr(binding, "_make_autograd", lambda *a, **kw: kw["ctx_id_fn"])
    view = binding.TorchRobotHandle(base, "test", robot[0])
    assert view._ops.query() == view._fns() == 47
    base.close()
    with pytest.raises(RuntimeError, match="closed robot handle"):
        view._ops.query()
    robot[1].count()


def test_rejected_direct_call_releases_last_runner(robot):
    handle = RobotHandle.__new__(RobotHandle)
    handle._runner, handle._owns_context = _core.Runner(robot[0]), False
    handle._dt, handle._output_convention = np.float32, "pinocchio"
    ref = weakref.ref(handle._runner)
    with pytest.raises(ValueError) as saved:
        handle.com(np.zeros((1, 8), np.float32))
    handle.close()
    assert saved.value.__traceback__ is not None
    assert ref() is None
