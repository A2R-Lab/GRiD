"""A JAX or PyTorch handle answers ``capabilities()`` for the build it holds.

The documented route was ``grid_rbd.get_robot(h.name).capabilities()``. That
looks the name up in the default cache directory, so it answers for whatever
the name means there now, and the lookup applies the NumPy launch profile to
the default runtime context, which every handle on that library shares.

CPU only. Generation, the cache, the manifest, ``register_robot``, ``get_robot``
and the three handle classes are real. The compile step writes a stand-in
library, and the native runner is a stand-in whose launch settings can be read
in full: the C ABI has no getter for the width ``set_threads_for`` stores, so
on a compiled library a test can only watch the setters.
test/python_wrappers/test_capabilities_held_build.py does that on compiled
libraries.
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import grid_rbd
from grid_codegen import launch_config
from grid_rbd import _handle
from grid_rbd.jax import JaxRobotHandle
from grid_rbd.torch import TorchRobotHandle
from test.wrapper_build_stubs import ARCH, _clean_generation_env  # noqa: F401  (autouse fixture)

NAME = "held_build_probe"
# What each algorithm_list builds of the three methods the tests read.
ONLY_ID = ["inverse_dynamics"]       # inverse_dynamics
ONLY_MINV = ["minv"]                 # minv
WIDER = ["forward_dynamics"]         # forward_dynamics, and with it inverse_dynamics and minv
BUILT = {
    "inverse_dynamics": {"inverse_dynamics": True, "minv": False, "forward_dynamics": False},
    "minv": {"inverse_dynamics": False, "minv": True, "forward_dynamics": False},
    "forward_dynamics": {"inverse_dynamics": True, "minv": True, "forward_dynamics": True},
}
_PROFILE_WIDTH = {"ffi": 128, "pybind": 64, "torch": 96}


class _Library:
    """One loaded robot library: the launch overrides of its default context
    (``LaunchOverrides`` in wrapper_common.cuh), shared by every runner on it."""

    def __init__(self, path):
        meta = json.loads((Path(path).parent / "meta.json").read_text())
        self.sizes = {k: meta[k] for k in ("num_joints", "num_vel", "num_ees", "num_bodies")}
        self.count = len(meta["launch_symbols"])
        self.override = -1
        self.width = [-1] * self.count
        self.small_width = [-1] * self.count
        self.threshold = [0] * self.count
        self.setter_calls = []

    def settings(self):
        return (self.override, tuple(self.width), tuple(self.small_width), tuple(self.threshold))


class _Runner:
    """What a handle asks of ``_core.Runner`` in these tests, on context 0."""

    def __init__(self, library):
        self._library = library
        for key, value in library.sizes.items():
            setattr(self, key, value)

    def ctx_id(self):
        return 0

    def algo_count(self):
        return self._library.count

    def kernel_max_threads(self, algo):
        return 256

    @property
    def threads_per_block(self):
        return self._library.override

    def get_batch_switch(self, index):
        return self._library.threshold[index], self._library.small_width[index]

    def set_threads_per_block(self, n):
        self._library.setter_calls.append(("set_threads_per_block", n))
        self._library.override = -1 if n == 0 else n

    def set_threads_for(self, index, n):
        self._library.setter_calls.append(("set_threads_for", index, n))
        self._library.width[index] = -1 if n == 0 else n

    def set_threads_for_n(self, index, threshold, n):
        self._library.setter_calls.append(("set_threads_for_n", index, threshold, n))
        self._library.threshold[index] = threshold
        self._library.small_width[index] = -1 if threshold == 0 else n


@pytest.fixture
def native(monkeypatch, tmp_path):
    """Stand-ins for nvcc, dlopen and the frameworks; a launch table for the
    builds; an empty default cache directory. Returns the libraries opened."""
    rows = {profile: {"fixed": {algo: {"tier": "shared", "threads": width} for algo in ("id", "minv", "fd")}}
            for profile, width in _PROFILE_WIDTH.items()}
    table = tmp_path / "launch" / "custom" / "rtx5090_sm120.json"
    table.parent.mkdir(parents=True)
    table.write_text(json.dumps({
        "ffi_bases": rows["ffi"], "pybind_bases": rows["pybind"], "torch_bases": rows["torch"],
        "ffi_bases_by_n": {"16": {"fixed": {algo: {"tier": "shared", "threads": 32} for algo in ("id", "minv", "fd")}}},
        "ffi_by_n_threshold": 24,
    }))
    monkeypatch.setattr(launch_config, "_launch_configs_dir", lambda: str(tmp_path / "launch"))

    def compile_sources(gen_dir, meta, options, *, cuda_arch, max_batch, torch_op_key, **_):
        (Path(gen_dir) / "robot.so").write_bytes(b"\x7fELF stand-in " + torch_op_key.encode())
        return dict(meta, cuda_arch=cuda_arch, max_batch=max_batch)

    opened = SimpleNamespace(libraries={}, loads=[])

    def load(path, runner_class):
        opened.loads.append(str(path))
        return _Runner(opened.libraries.setdefault(str(path), _Library(path)))

    monkeypatch.setattr(grid_rbd, "compile_sources", compile_sources)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)
    monkeypatch.setattr(_handle, "_load_artifact", load)
    monkeypatch.setenv("GRID_RBD_CACHE_DIR", str(tmp_path / "default"))
    # The framework halves that need a GPU: the device pool and the operator library.
    monkeypatch.setattr(grid_rbd.jax, "_require_jax", lambda: None)
    monkeypatch.setattr(grid_rbd.jax, "_require_gpu_backend", lambda: None)
    monkeypatch.setattr(grid_rbd.jax, "_install_xla_device_pool", lambda base: 0)
    monkeypatch.setattr(grid_rbd.torch, "_require_torch", lambda: None)
    monkeypatch.setattr(grid_rbd.torch, "_install_torch_device_pool", lambda base: 0)
    monkeypatch.setattr(grid_rbd.torch, "_load_ops", lambda path, key: "stand_in")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(ops=SimpleNamespace(stand_in=object())))
    opened.other_store = tmp_path / "other"
    return opened


def _options(algorithms):
    return dict(urdf_path=grid_rbd.example_urdf("iiwa14"), cuda_arch=ARCH, max_batch_size=16,
                launch_config_robot="custom", algorithm_list=algorithms)


def _load(backend, algorithms, cache_dir=None):
    return grid_rbd.register_robot(NAME, backend=backend, cache_dir=cache_dir, **_options(algorithms))


def _bind_name(algorithms):
    """Register the name in the default cache directory. No handle, nothing loaded."""
    return grid_rbd.warm_robot(NAME, **_options(algorithms))[0]


def _held_key(handle):
    return Path(handle._base._so_path).parent.name


def _assert_reports_held_build(native, handle, algorithms):
    """capabilities() describes the handle's own library and touches nothing."""
    path = handle._base._so_path
    library = native.libraries[path]
    settings, calls, loads = library.settings(), list(library.setter_calls), list(native.loads)
    everything = {p: lib.settings() for p, lib in native.libraries.items()}

    report = handle.capabilities()

    assert library.settings() == settings          # global override, every width, every batch switch
    assert library.setter_calls == calls
    assert {p: lib.settings() for p, lib in native.libraries.items()} == everything
    assert native.loads == loads                   # no library opened, so nothing looked up and loaded
    stored = json.loads((Path(path).parent / "meta.json").read_text())
    assert {key: row["built"] for key, row in report.items()} == {
        key: stored["built_surfaces"].get(key) for key in report}
    assert {key: report[key]["built"] for key in BUILT[algorithms[0]]} == BUILT[algorithms[0]]
    for key, row in report.items():
        if row["built"] is False:
            assert row["tier"] is row["threads"] is None
    # The same answer as a NumPy handle on this library and context.
    assert report == grid_rbd.RobotHandle(handle.name, path, handle._base._meta).capabilities()
    return report


@pytest.mark.parametrize("handle_class", [JaxRobotHandle, TorchRobotHandle])
def test_capabilities_has_the_numpy_signature(handle_class):
    assert inspect.signature(handle_class.capabilities) == inspect.signature(grid_rbd.RobotHandle.capabilities)


@pytest.mark.parametrize("held,elsewhere", [(ONLY_ID, ONLY_MINV), (ONLY_ID, WIDER), (WIDER, ONLY_ID)])
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_two_cache_directories_hold_one_name(native, backend, held, elsewhere):
    handle = _load(backend, held, cache_dir=native.other_store)

    # The default cache directory does not know the name at all.
    _assert_reports_held_build(native, handle, held)
    with pytest.raises(grid_rbd.RobotNotRegisteredError):
        grid_rbd.get_robot(handle.name)

    # Now it knows the name, for another build.
    assert _bind_name(elsewhere) != _held_key(handle)
    report = _assert_reports_held_build(native, handle, held)
    by_name = grid_rbd.get_robot(handle.name).capabilities()
    assert {key: by_name[key]["built"] for key in BUILT[elsewhere[0]]} == BUILT[elsewhere[0]]
    assert by_name != report


@pytest.mark.parametrize("held,again", [(ONLY_ID, ONLY_MINV), (ONLY_ID, WIDER), (WIDER, ONLY_ID)])
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_name_registered_again_after_the_handle_was_made(native, backend, held, again):
    handle = _load(backend, held)
    assert grid_rbd.manifest_lookup(grid_rbd.default_cache_dir(), NAME)["cache_key"] == _held_key(handle)
    _assert_reports_held_build(native, handle, held)

    assert _bind_name(again) != _held_key(handle)
    assert grid_rbd.manifest_lookup(grid_rbd.default_cache_dir(), NAME)["cache_key"] != _held_key(handle)
    report = _assert_reports_held_build(native, handle, held)
    by_name = grid_rbd.get_robot(handle.name).capabilities()
    assert {key: by_name[key]["built"] for key in BUILT[again[0]]} == BUILT[again[0]]
    assert by_name != report


@pytest.mark.parametrize("order", [("jax", "torch"), ("torch", "jax")])
def test_both_load_orders_share_one_library_and_change_nothing(native, order):
    first, second = (_load(backend, ONLY_ID) for backend in order)
    path = first._base._so_path
    assert second._base._so_path == path and len(native.libraries) == 1
    library = native.libraries[path]
    index = first._base._launch_indices()

    # What loading set, whichever came first: the PyTorch profile and the JAX batch switch.
    for key in ("inverse_dynamics", "minv", "forward_dynamics"):
        assert library.width[index[key]] == _PROFILE_WIDTH["torch"]
        assert (library.threshold[index[key]], library.small_width[index[key]]) == (24, 32)
    assert library.override == -1

    reports = [_assert_reports_held_build(native, handle, ONLY_ID) for handle in (first, second, first)]
    assert reports[0] == reports[1] == reports[2]
    row = reports[0]["inverse_dynamics"]
    assert (row["tier"], row["threads"]) == ("TIER_SHARED", _PROFILE_WIDTH["ffi"])   # the build's own choice
    assert (row["batch_threshold"], row["threads_small"]) == (24, 32)

    # For contrast, the lookup by name: the right build here, and the NumPy profile
    # written over the widths both framework handles launch with.
    settings = library.settings()
    assert grid_rbd.get_robot(first.name).capabilities() == reports[0]
    assert library.settings() != settings
    assert library.width[index["inverse_dynamics"]] == _PROFILE_WIDTH["pybind"]


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_capabilities_is_read_when_it_is_called(native, backend):
    """Not a copy made earlier: a launch setting changed between two calls shows in the second."""
    handle = _load(backend, ONLY_ID)
    index = handle._base._launch_indices()["inverse_dynamics"]
    first = handle.capabilities()["inverse_dynamics"]
    handle._base._runner.set_threads_for_n(index, 5, 48)
    second = handle.capabilities()["inverse_dynamics"]
    assert (second["batch_threshold"], second["threads_small"]) == (5, 48)
    assert (first["batch_threshold"], first["threads_small"]) != (5, 48)
    handle._base._runner.set_threads_for_n(index, 0, 0)
    third = handle.capabilities()["inverse_dynamics"]
    assert third["batch_threshold"] is third["threads_small"] is None
