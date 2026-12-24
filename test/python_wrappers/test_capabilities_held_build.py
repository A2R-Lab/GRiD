"""``capabilities()`` of a JAX or PyTorch handle, on compiled libraries.

The handle answers for the library it holds: when its name means another build
in the default cache directory, when the name was registered again after the
handle was made, for a build restricted by ``algorithm_list``, and with the two
frameworks loaded in either order on one library. The call changes no launch
setting: none of the runner's launch setters is called and everything the
runner lets a caller read is the same before and after, both before the first
kernel runs and with the runtime context live. The answer is checked against
what the handle computes and what it refuses.

The C ABI has no getter for the width ``set_threads_for`` stores, so the full
state comparison is in test/test_capabilities_on_held_handle.py, on a stand-in
runner. Each case runs in a child process: a library stays loaded for the life
of a process, and the cases need a fresh one.

Status, December 23, 2026: written with the change and not yet run. Its three builds
waited in the queue and the run was withdrawn. The same cases ran as separate
processes on compiled libraries (lane w3-p3's report). Run it once before it is
added to the GPU list.

Run with:
    pytest test/python_wrappers/test_capabilities_held_build.py -m python_wrappers -v
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("grid_rbd", reason="grid-rbd not installed")
pytest.importorskip("jax", reason="jax not installed (pip install grid-rbd[jax])")
pytest.importorskip("torch", reason="torch not installed")
from grid_assets import robot_urdf  # noqa: E402

if shutil.which("nvcc") is None:
    pytest.skip("nvcc not on PATH; grid-rbd register_robot requires it", allow_module_level=True)

pytestmark = pytest.mark.python_wrappers

_CHILD = r"""
import json, sys
from pathlib import Path
import numpy as np
import grid_rbd
from grid_rbd import _core

urdf, other_store, scenario, order = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
NAME = "iiwa14_capabilities_held_build_pytest"
ONLY_ID = dict(max_batch_size=4, algorithm_list=["inverse_dynamics"], enable_mujoco_kernels=False)
ONLY_MINV = dict(max_batch_size=4, algorithm_list=["minv"], enable_mujoco_kernels=False)

# Every launch setter of the native runner, recorded from here on.
setter_calls = []
for runner_class in (_core.Runner, _core.RunnerF64):
    for method in ("set_threads_per_block", "set_threads_for", "set_threads_for_n"):
        def recorded(original, method):
            def call(self, *args):
                setter_calls.append([method, int(self.ctx_id()), *map(int, args)])
                return original(self, *args)
            return call
        setattr(runner_class, method, recorded(getattr(runner_class, method), method))


def load(backend, cache_dir):
    return grid_rbd.register_robot(NAME, urdf, cache_dir=cache_dir, backend=backend, **ONLY_ID)


def name_means():
    return grid_rbd.manifest_lookup(grid_rbd.default_cache_dir(), NAME)["cache_key"]


def readable(handle):
    runner = handle._base._runner
    return dict(threads_per_block=int(runner.threads_per_block),
                batch_switch=[list(map(int, runner.get_batch_switch(i))) for i in range(runner.algo_count())],
                context=int(runner.ctx_id()), default_context=int(runner.ctx_default_id()),
                contexts=int(runner.ctx_count()), metadata=json.dumps(handle._base._meta, sort_keys=True, default=str))


def computes(backend, handle):
    q = np.linspace(-1.0, 1.0, 4 * handle.nq, dtype=np.float32).reshape(4, handle.nq)
    if backend == "torch":
        import torch
        q = torch.as_tensor(q, device="cuda")
    out = {}
    for method, args in (("inverse_dynamics", (q, q, q)), ("minv", (q,))):
        try:
            value = getattr(handle, method)(*args)
            value = value.detach().cpu().numpy() if backend == "torch" else np.asarray(value)
            out[method] = bool(np.all(np.isfinite(value)) and np.any(value != 0))
        except Exception as exc:
            out[method] = type(exc).__name__ + ": " + str(exc)
    return out


def call(handle):
    # capabilities() with the launch state around it.
    before, calls = readable(handle), len(setter_calls)
    report = handle.capabilities()
    return report, dict(setter_calls=setter_calls[calls:], unchanged=readable(handle) == before)


if scenario == "two_stores":
    grid_rbd.warm_robot(NAME, urdf, **ONLY_MINV)          # the default store: the name means the Minv build
    handles = [load(backend, other_store) for backend in order]
else:
    handles = [load(backend, None) for backend in order]  # the name means the held build ...
    held_then = name_means()
    grid_rbd.warm_robot(NAME, urdf, **ONLY_MINV)          # ... until it is registered again
library = handles[0]._base._so_path
held = Path(library).parent.name
out = dict(one_library=all(h._base._so_path == library for h in handles), library=library, held=held, name_means=name_means(),
           held_before_rebinding=None if scenario == "two_stores" else held_then, cases=[])
for backend, handle in zip(order, handles):
    case = dict(backend=backend)
    report, case["before_first_kernel"] = call(handle)
    case["computes"] = computes(backend, handle)              # creates the default context
    again, case["context_live"] = call(handle)
    case["same_answer_twice"] = again == report
    case["built"] = {key: report[key]["built"] for key in ("inverse_dynamics", "minv")}
    stored = json.loads((Path(library).parent / "meta.json").read_text())["built_surfaces"]
    case["built_as_stored"] = {key: row["built"] for key, row in report.items()} == {key: stored.get(key) for key in report}
    case["numpy_on_this_library"] = grid_rbd.RobotHandle(handle.name, library, handle._base._meta).capabilities() == again
    out["cases"].append(case)
out["answers_agree"] = all(h.capabilities() == handles[0].capabilities() for h in handles)

# A handle on its own runtime context reports that context's batch switch.
view = handles[0].context()
index = view._base._launch_indices()["inverse_dynamics"]
view._base._runner.set_threads_for_n(index, 3, 48)
mine, _ = call(view)
out["own_context"] = [mine["inverse_dynamics"]["batch_threshold"], mine["inverse_dynamics"]["threads_small"]]
out["default_context"] = [handles[0].capabilities()["inverse_dynamics"][k] for k in ("batch_threshold", "threads_small")]
out["default_context_unarmed_or_other"] = out["default_context"] != out["own_context"]
view.close()

# For contrast, the lookup by name: it answers for the other build.
by_name = grid_rbd.get_robot(NAME)
out["by_name"] = dict(library=by_name._so_path,
                      built={key: by_name.capabilities()[key]["built"] for key in ("inverse_dynamics", "minv")})
print("REPORT " + json.dumps(out))
"""


@pytest.mark.parametrize("order", ["jax,torch", "torch,jax"])
@pytest.mark.parametrize("scenario", ["two_stores", "registered_again"])
def test_framework_handle_reports_the_build_it_holds(tmp_path_factory, scenario, order):
    # One pair of stores for the four cases: three small builds in all.
    root = Path(tmp_path_factory.getbasetemp()) / "capabilities_held_build"
    default_store, other_store = root / "default", root / "other"
    run = subprocess.run(
        [sys.executable, "-c", _CHILD, str(robot_urdf("iiwa14")), str(other_store), scenario, order],
        capture_output=True, text=True, cwd=str(_REPO_ROOT),
        env=dict(os.environ, GRID_RBD_CACHE_DIR=str(default_store)))
    assert run.returncode == 0, run.stderr[-4000:]
    out = json.loads(next(l for l in run.stdout.splitlines() if l.startswith("REPORT "))[len("REPORT "):])

    # The scenario is what it claims: the name no longer means the held build.
    assert out["one_library"] and out["name_means"] != out["held"]
    if scenario == "two_stores":
        assert out["library"].startswith(str(other_store)) and out["by_name"]["library"].startswith(str(default_store))
    else:
        assert out["held_before_rebinding"] == out["held"]

    assert [case["backend"] for case in out["cases"]] == order.split(",")
    for case in out["cases"]:
        # The answer is the held build's: inverse dynamics only, as stored and as it runs.
        assert case["built"] == {"inverse_dynamics": True, "minv": False}
        assert case["built_as_stored"] and case["numpy_on_this_library"] and case["same_answer_twice"]
        assert case["computes"]["inverse_dynamics"] is True
        assert isinstance(case["computes"]["minv"], str) and "not built" in case["computes"]["minv"]
        # No launch setting moved, before the first kernel or with the context live.
        for phase in ("before_first_kernel", "context_live"):
            assert case[phase] == {"setter_calls": [], "unchanged": True}, phase
    assert out["answers_agree"]
    assert out["own_context"] == [3, 48] and out["default_context_unarmed_or_other"]
    # The lookup by name answers for the Minv build.
    assert Path(out["by_name"]["library"]).parent.name == out["name_means"]
    assert out["by_name"]["built"] == {"inverse_dynamics": False, "minv": True}
