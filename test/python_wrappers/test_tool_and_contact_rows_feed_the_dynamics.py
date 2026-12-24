"""``f_ext=handle.tool_fext(...)`` and ``f_ext=handle.contact_fext(...)`` are right in both conventions.

The two methods return their rows in the layout the same handle's ``f_ext=``
reads by default: link-frame wrenches in the standard convention, MuJoCo
``xfrc_applied`` rows under ``output_convention="mujoco"``. So the documented
two-call use needs no other argument. Checked on go2 (floating base) in float32
and float64, for inverse and forward dynamics, on NumPy and through the JAX and
PyTorch handles: the result under the MuJoCo convention equals the
standard-convention result of the same physical state and load, transformed by
the documented rule (``grid_rbd.conventions``).

Run with:
    pytest test/python_wrappers/test_tool_and_contact_rows_feed_the_dynamics.py -m python_wrappers -v
"""
from __future__ import annotations

import contextlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

grid_rbd = pytest.importorskip("grid_rbd", reason="grid-rbd not installed")
from grid_assets import robot_urdf  # noqa: E402
from grid_rbd import conventions  # noqa: E402

if shutil.which("nvcc") is None:
    pytest.skip("nvcc not on PATH; grid-rbd register_robot requires it", allow_module_level=True)

pytestmark = pytest.mark.python_wrappers

FEET = ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"]
OPTIONS = dict(
    floating_base=True, max_batch_size=8, enable_tool=True, contact_frames=FEET,
    algorithm_list=["end_effector_pose", "forward_dynamics", "inverse_dynamics", "inverse_dynamics_regressor",
                    "forward_dynamics_parameter_gradient", "inverse_dynamics_gradient", "forward_dynamics_gradient"],
)
NAMES = {"float64": "go2_mujoco_convention_coverage_f64_pytest", "float32": "go2_mujoco_convention_coverage_pytest"}
TOOL = dict(joint="FR_calf_joint", offset=[0.0, 0.0, -0.2])
BATCH = 2
# Worst entry, in units of the largest entry of the reference.
LIMIT = {"float64": 1e-9, "float32": 1e-5}      # measured: 6e-16 and 1.8e-7


@pytest.fixture(scope="module", params=["float64", "float32"])
def robot(request):
    dtype = request.param
    options = dict(OPTIONS, dtype=dtype) if dtype == "float64" else OPTIONS
    standard = grid_rbd.register_robot(NAMES[dtype], str(robot_urdf("go2")), **options)
    real = np.dtype(dtype).type
    descriptor = standard.model_descriptor
    rng = np.random.default_rng(77)
    q = 0.4 * rng.standard_normal((BATCH, standard.nq))
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q = q.astype(real).astype(np.float64)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    v, a, f = (rng.standard_normal((BATCH, standard.nv)) for _ in range(3))
    rows = lambda fn, *arguments: np.stack([fn(*row, descriptor=descriptor) for row in zip(*arguments)])   # noqa: E731
    state = dict(q=q, v=v, a=a, f=3.0 * f, qpos=rows(conventions.q_to_mujoco, q), qvel=rows(conventions.v_to_mujoco, q, v),
                 qacc=rows(conventions.a_to_mujoco, q, v, a), qfrc=rows(conventions.v_to_mujoco, q, 3.0 * f),
                 wrench=rng.uniform(-5.0, 5.0, (BATCH, 6)), f_c=rng.uniform(-5.0, 5.0, (BATCH, 6 * len(FEET))))
    return dict(dtype=dtype, real=real, standard=standard, rows=rows, **state)


def _device(backend, real, *arrays):
    arrays = [np.asarray(a, dtype=real) for a in arrays]
    if backend == "torch":
        import torch
        return [torch.as_tensor(a, device="cuda") for a in arrays]
    if backend == "jax":
        import jax.numpy as jnp
        return [jnp.asarray(a) for a in arrays]
    return arrays


def _host(value):
    return (value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)).astype(np.float64)


@pytest.mark.parametrize("method", ["tool_fext", "contact_fext"])
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_rows_fed_as_f_ext_give_the_standard_dynamics_in_mujoco_coordinates(robot, backend, method):
    if backend != "numpy":
        pytest.importorskip(backend)
    real, standard = robot["real"], robot["standard"]
    scope = contextlib.nullcontext()
    if backend == "jax" and robot["dtype"] == "float64":
        import jax
        scope = jax.enable_x64()
    with scope:
        mujoco = grid_rbd.get_robot(NAMES[robot["dtype"]], backend=backend)
        mujoco.output_convention = "mujoco"
        load = (robot["wrench"].astype(real), TOOL) if method == "tool_fext" else (robot["f_c"].astype(real), {})
        q32, qpos32 = robot["q"].astype(real), robot["qpos"].astype(real)
        link_rows = getattr(standard, method)(q32, load[0], **load[1])            # the standard two-call use
        rows = getattr(mujoco, method)(qpos32, load[0], **load[1])                # the same under the convention
        assert np.asarray(rows).shape == np.asarray(link_rows).shape
        (device_rows,) = _device(backend, real, np.asarray(rows))

        torque = _host(standard.inverse_dynamics(q32, robot["v"].astype(real), robot["a"].astype(real), f_ext=link_rows))
        unloaded = _host(standard.inverse_dynamics(q32, robot["v"].astype(real), robot["a"].astype(real)))
        answer = robot["rows"](conventions.v_to_mujoco, robot["q"], torque)
        scale = np.abs(answer).max()
        assert np.abs(torque - unloaded).max() > 1e-2 * np.abs(torque).max()      # the load matters at this state
        got = _host(mujoco.inverse_dynamics(*_device(backend, real, robot["qpos"], robot["qvel"], robot["qacc"]),
                                            f_ext=device_rows))
        worst = np.abs(got - answer).max() / scale
        print(f"MEASURED {backend} {robot['dtype']} {method} inverse dynamics: {worst:.3g}")
        assert worst <= LIMIT[robot["dtype"]]

        qdd = _host(standard.forward_dynamics(q32, robot["v"].astype(real), robot["f"].astype(real), f_ext=link_rows))
        answer = robot["rows"](conventions.a_to_mujoco, robot["q"], robot["v"], qdd)
        got = _host(mujoco.forward_dynamics(*_device(backend, real, robot["qpos"], robot["qvel"], robot["qfrc"]),
                                            f_ext=device_rows))
        worst = np.abs(got - answer).max() / np.abs(answer).max()
        print(f"MEASURED {backend} {robot['dtype']} {method} forward dynamics: {worst:.3g}")
        assert worst <= LIMIT[robot["dtype"]]


@pytest.mark.parametrize("method", ["tool_fext", "contact_fext"])
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_the_same_through_the_mujoco_view_of_a_standard_handle(robot, backend, method):
    """``handle.mujoco.inverse_dynamics(..., f_ext=handle.mujoco.tool_fext(...))``, the handle itself left standard."""
    if backend != "numpy":
        pytest.importorskip(backend)
    real, standard = robot["real"], robot["standard"]
    scope = contextlib.nullcontext()
    if backend == "jax" and robot["dtype"] == "float64":
        import jax
        scope = jax.enable_x64()
    with scope:
        handle = grid_rbd.get_robot(NAMES[robot["dtype"]], backend=backend)
        load = (robot["wrench"].astype(real), TOOL) if method == "tool_fext" else (robot["f_c"].astype(real), {})
        q, qpos = robot["q"].astype(real), robot["qpos"].astype(real)
        link_rows = getattr(standard, method)(q, load[0], **load[1])
        torque = _host(standard.inverse_dynamics(q, robot["v"].astype(real), robot["a"].astype(real), f_ext=link_rows))
        answer = robot["rows"](conventions.v_to_mujoco, robot["q"], torque)
        (rows,) = _device(backend, real, np.asarray(getattr(handle.mujoco, method)(qpos, load[0], **load[1])))
        got = _host(handle.mujoco.inverse_dynamics(*_device(backend, real, robot["qpos"], robot["qvel"], robot["qacc"]), f_ext=rows))
        assert handle.output_convention == "pinocchio"
        worst = np.abs(got - answer).max() / np.abs(answer).max()
        print(f"MEASURED view {backend} {robot['dtype']} {method}: {worst:.3g}")
        assert worst <= LIMIT[robot["dtype"]]


@pytest.mark.parametrize("method", ["tool_fext", "contact_fext"])
def test_the_rows_agree_on_values_and_not_on_gradients_in_the_configuration(robot, method):
    """What the docstrings say: a gradient in ``q`` holds the rows fixed, link-frame rows in the
    link and ``xfrc_applied`` rows in the world. The joint block needs no change of coordinates."""
    real, standard, joints = robot["real"], robot["standard"], slice(6, None)
    load = (robot["wrench"].astype(real), TOOL) if method == "tool_fext" else (robot["f_c"].astype(real), {})
    arrays = [robot[name].astype(real) for name in ("q", "v", "a")]
    mapped = [robot[name].astype(real) for name in ("qpos", "qvel", "qacc")]
    block = lambda gradient: _host(gradient)[:, joints, :standard.nv][:, :, joints]      # noqa: E731
    unloaded = block(standard.inverse_dynamics_gradient(*arrays))
    linked = block(standard.inverse_dynamics_gradient(*arrays, f_ext=getattr(standard, method)(arrays[0], load[0], **load[1])))
    view = standard.mujoco
    assert np.abs(block(view.inverse_dynamics_gradient(*mapped)) - unloaded).max() <= LIMIT[robot["dtype"]] * np.abs(unloaded).max()
    world = block(view.inverse_dynamics_gradient(*mapped, f_ext=getattr(view, method)(mapped[0], load[0], **load[1])))
    contribution = np.abs(linked - unloaded).max()
    print(f"MEASURED {robot['dtype']} {method}: gradients differ by {np.abs(world - linked).max():.3g}, the load contributes {contribution:.3g}")
    assert np.abs(world - linked).max() > 0.1 * contribution > 0


# ── moving code written before the rows followed the convention ──────────────

@pytest.mark.parametrize("method", ["tool_fext", "contact_fext"])
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_forms_from_before_the_change(robot, backend, method):
    """Under ``output_convention="mujoco"`` the rows used to be link-frame wrenches, and code
    had to say so or convert them. They are ``xfrc_applied`` rows now, so both steps must go:

        f_ext=h.tool_fext(qpos, w)                                                      right
        f_ext=h.xfrc_to_link_wrench(qpos, h.tool_fext(qpos, w)),
              wrench_convention="grid_link_origin"                                      right, if link-frame rows are wanted
        f_ext=h.tool_fext(qpos, w), wrench_convention="grid_link_origin"                was right, applies the wrong load now
        f_ext=h.link_wrench_to_xfrc(qpos, h.tool_fext(qpos, w))                         was right, converts twice now

    The old forms raise nothing on NumPy: a row is a plain array of six numbers per body
    in either layout. JAX and PyTorch take no link-frame load under the convention on a
    floating base, so there the selector raises, and the second conversion is as silent.
    This test records that the old forms are not equivalent to the new one."""
    if backend != "numpy":
        pytest.importorskip(backend)
    real, standard = robot["real"], robot["standard"]
    scope = contextlib.nullcontext()
    if backend == "jax" and robot["dtype"] == "float64":
        import jax
        scope = jax.enable_x64()
    with scope:
        _compare_the_forms(robot, backend, method, real, standard)


def _compare_the_forms(robot, backend, method, real, standard):
    handle = grid_rbd.get_robot(NAMES[robot["dtype"]], backend=backend)
    handle.output_convention = "mujoco"
    load = (robot["wrench"].astype(real), TOOL) if method == "tool_fext" else (robot["f_c"].astype(real), {})
    q, v, a, qpos, qvel, qacc = (robot[name].astype(real) for name in ("q", "v", "a", "qpos", "qvel", "qacc"))
    torque = _host(standard.inverse_dynamics(q, v, a, f_ext=getattr(standard, method)(q, load[0], **load[1])))
    answer = robot["rows"](conventions.v_to_mujoco, robot["q"], torque)
    host = standard.mujoco                       # the conversions, on host arrays
    rows = np.asarray(getattr(handle, method)(qpos, load[0], **load[1]))
    link = dict(wrench_convention="grid_link_origin")
    forms = {
        "rows as they are": dict(f_ext=rows),
        "rows converted to the link layout, with the selector": dict(f_ext=host.xfrc_to_link_wrench(qpos, rows), **link),
        "old: the selector alone": dict(f_ext=rows, **link),
        "old: converted again": dict(f_ext=host.link_wrench_to_xfrc(qpos, rows)),
    }
    for form, options in forms.items():
        options = dict(options, f_ext=_device(backend, real, options["f_ext"])[0])
        call = lambda: _host(handle.inverse_dynamics(*_device(backend, real, qpos, qvel, qacc), **options))   # noqa: E731
        if backend != "numpy" and "wrench_convention" in options:
            with pytest.raises(NotImplementedError):
                call()
            continue
        error = np.abs(call() - answer).max() / np.abs(answer).max()
        print(f"MEASURED {backend} {robot['dtype']} {method}, {form}: {error:.3g}")
        assert error > 1e-2 if form.startswith("old") else error <= LIMIT[robot["dtype"]], form
