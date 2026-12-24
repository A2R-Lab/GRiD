"""``handle.mujoco`` offers the six methods that read their arrays in the handle's convention.

``fk_batched``, ``tool_fext``, ``contact_fext`` and the three inertial-parameter
operators convert under ``output_convention="mujoco"``, but the view did not have
them. A caller of the view then took the rows from the handle,
``handle.mujoco.inverse_dynamics(qpos, ..., f_ext=handle.tool_fext(qpos, w))``,
which reads ``qpos`` in the standard order and hands link-frame rows to a call that
reads ``xfrc_applied``: a wrong torque and no error. The view forwards them as it
forwards every other method, on each backend that has them.

CPU only, with recording handles. The same comparison on compiled kernels is in
test/python_wrappers/test_mujoco_convention_coverage.py and
test_tool_and_contact_rows_feed_the_dynamics.py.
"""
from __future__ import annotations

import inspect

import pytest

# method -> (operands of the view, options)
METHODS = {
    "fk_batched": (("qpos",), dict(use_warp=True)),
    "tool_fext": (("qpos", "wrench"), dict(joint="wrist", offset=[0.0, 0.0, 0.1])),
    "contact_fext": (("qpos", "f_c"), {}),
    "forward_dynamics_parameter_gradient": (("qpos", "qvel", "qfrc"), dict(gravity=-1.6)),
    "inverse_dynamics_wrt_params": (("qpos", "qvel", "params"), dict(gravity=-1.6)),
    "forward_dynamics_wrt_params": (("qpos", "qvel", "qfrc", "params"), dict(gravity=-1.6)),
}
FRAMEWORK_ONLY = {"forward_dynamics_parameter_gradient", "inverse_dynamics_wrt_params", "forward_dynamics_wrt_params"}
OFFERED = [(backend, method) for backend in ("numpy", "jax", "torch") for method in METHODS
           if not (backend == "numpy" and method in FRAMEWORK_ONLY) and not (backend != "numpy" and method == "fk_batched")]


def _classes(backend):
    from grid_rbd import _handle
    if backend == "numpy":
        return _handle.RobotHandle, _handle._MujocoView
    pytest.importorskip(backend, reason=f"{backend} not installed")
    if backend == "jax":
        from grid_rbd.jax import JaxRobotHandle, _JaxMujocoView
        return JaxRobotHandle, _JaxMujocoView
    from grid_rbd.torch import TorchRobotHandle, _TorchMujocoView
    return TorchRobotHandle, _TorchMujocoView


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_the_view_has_a_method_exactly_where_the_handle_has_it(backend):
    handle, view = _classes(backend)
    for method in METHODS:
        assert hasattr(view, method) == hasattr(handle, method) == ((backend, method) in OFFERED), method


@pytest.mark.parametrize("backend,method", OFFERED)
def test_the_view_forwards_the_call_with_the_mujoco_convention(backend, method):
    handle_class, view_class = _classes(backend)
    calls = []

    class Handle:
        def __getattr__(self, name):
            return lambda *args, **kwargs: calls.append((name, args, kwargs)) or "result"

    operands, options = METHODS[method]
    assert getattr(view_class(Handle()), method)(*operands, **options) == "result"
    ((name, args, kwargs),) = calls
    # The call as the handle receives it: every operand in its place and every option unchanged.
    target = inspect.signature(getattr(handle_class, method))
    bound = target.bind(None, *args, **kwargs).arguments
    assert name == method and bound.pop("_convention") == "mujoco"
    assert [bound.pop(p) for p in list(target.parameters)[1:1 + len(operands)]] == list(operands)
    del bound["self"]
    # A load defaults to MuJoCo's layout, as in the view's other methods.
    assert bound.pop("wrench_convention", "mujoco_world_com") == "mujoco_world_com" and bound.pop("f_ext", None) is None
    assert bound == options


@pytest.mark.parametrize("backend,method", OFFERED)
def test_the_view_takes_the_options_of_the_handle(backend, method):
    """The defaults too, so that leaving an option out means the same on both."""
    handle_class, view_class = _classes(backend)
    keywords = [{p.name: p.default for p in inspect.signature(getattr(cls, method)).parameters.values()
                 if p.kind is inspect.Parameter.KEYWORD_ONLY} for cls in (handle_class, view_class)]
    assert keywords[0].pop("_convention") is None
    if "wrench_convention" in keywords[0]:
        assert (keywords[0].pop("wrench_convention"), keywords[1].pop("wrench_convention")) == (None, "mujoco_world_com")
    assert keywords[0] == keywords[1]
