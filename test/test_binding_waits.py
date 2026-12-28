"""Host-only lock checks against the actual extension. No device or CUDA runtime."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import time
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
int grid_rbd_ctx_default_id(long long*) { return check(); }
int grid_rbd_ctx_profile(long long, void*) { return check(); }
int grid_rbd_threads_per_block(long long) { return check(); }
int grid_rbd_set_device_pool(void*, unsigned long long, int) { return 0; }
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
    assert lib.count() == 4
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
