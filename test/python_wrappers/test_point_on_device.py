"""``point=`` given as a CUDA tensor to the PyTorch methods composed on the host.

The value methods convert ``point`` on the device. The methods the NumPy handle
composes on the host took it as given, and ``np.asarray`` of a CUDA tensor
raises a bare ``TypeError``. Each must give what the same table gives as a
NumPy array.

Run with:
    pytest test/python_wrappers/test_point_on_device.py -m python_wrappers -v
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

pytest.importorskip("grid_rbd", reason="grid-rbd not installed")
torch = pytest.importorskip("torch", reason="torch not installed")
from grid_assets import robot_urdf  # noqa: E402

if shutil.which("nvcc") is None:
    pytest.skip("nvcc not on PATH; grid-rbd register_robot requires it", allow_module_level=True)

pytestmark = pytest.mark.python_wrappers

BATCH = 3


@pytest.fixture(scope="module")
def handle():
    import grid_rbd.torch as grid_torch
    # The build of test_iiwa14_torch_smoke: the same options, so no second compile.
    return grid_torch.register_robot(name="iiwa14_point_on_device", urdf_path=str(robot_urdf("iiwa14")),
                                     floating_base=False, max_batch_size=64)


def _flatten(value):
    if isinstance(value, dict):
        return [x for key in sorted(value) for x in _flatten(value[key])]
    if isinstance(value, (tuple, list)):
        return [x for item in value for x in _flatten(item)]
    return [value.detach().cpu().numpy()]


@pytest.mark.parametrize("method", ["link_wrench_to_xfrc", "xfrc_gradient", "inverse_dynamics_gradient under a world-fixed load"])
def test_device_point_equals_host_point(handle, method):
    rng = np.random.default_rng(3)
    cuda = lambda *shape: torch.as_tensor(rng.uniform(-1.0, 1.0, shape).astype(np.float32), device="cuda")   # noqa: E731
    q, qd, qdd, rows = cuda(BATCH, handle.nq), cuda(BATCH, handle.nv), cuda(BATCH, handle.nv), cuda(BATCH, handle.nb, 6)
    points = rng.uniform(-0.1, 0.1, (handle.nb, 3))
    import grid_rbd
    mujoco = grid_rbd.get_robot(handle.name, backend="torch")       # xfrc_gradient belongs to the MuJoCo interface
    mujoco.output_convention = "mujoco"
    calls = {
        "link_wrench_to_xfrc": lambda point: handle.link_wrench_to_xfrc(q, rows, point=point),
        "xfrc_gradient": lambda point: mujoco.xfrc_gradient(q, point=point),
        "inverse_dynamics_gradient under a world-fixed load":
            lambda point: handle.mujoco.inverse_dynamics_gradient(q, qd, qdd, f_ext=rows, point=point),
    }
    on_host = _flatten(calls[method](points))
    on_device = _flatten(calls[method](torch.as_tensor(points, device="cuda")))
    baked = _flatten(calls[method](None))
    assert len(on_host) == len(on_device) >= 1
    assert all(np.array_equal(a, b) for a, b in zip(on_host, on_device))
    # The point is used: the result differs from the one at the baked centres of mass.
    assert any(not np.array_equal(a, b) for a, b in zip(on_host, baked))
