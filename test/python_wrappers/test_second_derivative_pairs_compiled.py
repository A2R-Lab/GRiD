"""Every ordered pair of inputs of every differentiable operator, differentiated twice on a compiled robot.

test/test_second_derivative_pairs.py states the rule and checks it on stand-in
kernels. This runs the compiled operators of iiwa14 on a free base in float64, in
both conventions, without a load, with a link-frame load and with a world-fixed
load. For each pair the second derivative either equals the central finite
difference of the handle's own first derivative or is refused with an error. The
finite difference in ``params`` moves the inertia table of the library, which is
what the operators read.

Run with:
    pytest test/python_wrappers/test_second_derivative_pairs_compiled.py -m python_wrappers -v
"""
from __future__ import annotations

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

NAME = "iiwa14_floating_second_derivative_pairs_f64_pytest"
OPTIONS = dict(
    floating_base=True, max_batch_size=8, enable_tool=True, dtype="float64",
    algorithm_list=["end_effector_pose", "end_effector_pose_gradient", "forward_dynamics", "aba", "crba", "minv",
                    "inverse_dynamics", "inverse_dynamics_regressor", "forward_dynamics_parameter_gradient",
                    "inverse_dynamics_gradient", "forward_dynamics_gradient", "integrator", "integrator_gradient"],
)
BATCH = 2
STEP = {"params": 1e-7}             # in units of the table direction; every other input: 1e-6
TOLERANCE = 1e-5                    # relative; measured: 1.4e-7 at most

# operator -> (state inputs, call)
OPERATORS = {
    "inverse_dynamics": (("q", "qd", "qdd"), lambda h, d: h.inverse_dynamics(d["q"], d["qd"], d["qdd"], f_ext=d.get("f_ext"))),
    "forward_dynamics": (("q", "qd", "u"), lambda h, d: h.forward_dynamics(d["q"], d["qd"], d["u"], f_ext=d.get("f_ext"))),
    "aba": (("q", "qd", "u"), lambda h, d: h.aba(d["q"], d["qd"], d["u"], f_ext=d.get("f_ext"))),
    "integrator": (("q", "qd", "u"), lambda h, d: h.integrator(d["q"], d["qd"], d["u"], 0.01, f_ext=d.get("f_ext"))),
    "end_effector_pose": (("q",), lambda h, d: h.end_effector_pose(d["q"])),
    "inverse_dynamics_wrt_params": (("q", "qd", "params"), lambda h, d: h.inverse_dynamics_wrt_params(
        d["q"], d["qd"], d["params"], f_ext=d.get("f_ext"))),
    "forward_dynamics_wrt_params": (("q", "qd", "u", "params"), lambda h, d: h.forward_dynamics_wrt_params(
        d["q"], d["qd"], d["u"], d["params"], f_ext=d.get("f_ext"))),
}
NO_LOAD_OPERATOR = {"end_effector_pose"}
NO_WORLD_LOAD = NO_LOAD_OPERATOR | {"inverse_dynamics_wrt_params", "forward_dynamics_wrt_params"}
CASES = [(operator, convention, load) for operator in OPERATORS
         for convention, load in (("standard", None), ("standard", "link"), ("mujoco", None), ("mujoco", "world"))
         if not (load and operator in NO_LOAD_OPERATOR) and not (load == "world" and operator in NO_WORLD_LOAD)]

# PyTorch: (operator, first input) -> the second inputs that are differentiated, as in
# test/test_second_derivative_pairs.py. ``f_ext`` counts only where a load is given.
TORCH_ALLOWED = {
    ("inverse_dynamics", "qdd"): {"qd", "qdd", "f_ext"}, ("inverse_dynamics", "f_ext"): {"qd", "qdd", "f_ext"},
    ("forward_dynamics", "u"): {"qd", "u", "f_ext"}, ("forward_dynamics", "f_ext"): {"qd", "u", "f_ext"},
    ("aba", "u"): {"qd", "u", "f_ext"}, ("aba", "f_ext"): {"qd", "u", "f_ext"},
    ("inverse_dynamics_wrt_params", "params"): {"params"},
    ("inverse_dynamics_wrt_params", "f_ext"): {"qd", "params", "f_ext"},
    ("forward_dynamics_wrt_params", "u"): {"qd", "u", "f_ext"}, ("forward_dynamics_wrt_params", "f_ext"): {"qd", "u", "f_ext"},
}
# A world-fixed load is an operator of its own, added to the torque outside the
# inverse dynamics, whose velocity gradient therefore does not see it.
TORCH_ALLOWED_WORLD = {("inverse_dynamics", "qd"): {"f_ext"}}


@pytest.fixture(scope="module")
def robot():
    """The NumPy handle that owns the inertia table, and one state in both conventions."""
    handle = grid_rbd.register_robot(NAME, str(robot_urdf("iiwa14")), **OPTIONS)
    descriptor, rng = handle.model_descriptor, np.random.default_rng(41)
    rows = lambda fn, *a: np.stack([fn(*r, descriptor=descriptor) for r in zip(*a)])      # noqa: E731
    q = 0.6 * rng.standard_normal((BATCH, handle.nq))
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    v, a, u = (scale * rng.standard_normal((BATCH, handle.nv)) for scale in (1.5, 2.0, 5.0))
    table = np.array(handle.inertia_params, dtype=np.float64)
    shared = dict(params=np.tile(table.reshape(1, -1), (BATCH, 1)), f_ext=5.0 * rng.standard_normal((BATCH, 6 * handle.nb)))
    states = {
        "standard": dict(q=q, qd=v, qdd=a, u=u, **shared),
        "mujoco": dict(q=rows(conventions.q_to_mujoco, q), qd=rows(conventions.v_to_mujoco, q, v),
                       qdd=rows(conventions.a_to_mujoco, q, v, a), u=rows(conventions.v_to_mujoco, q, u), **shared),
    }
    along = {name: rng.standard_normal(x.shape) for name, x in states["standard"].items()}
    direction = rng.standard_normal(table.size) * np.maximum(np.abs(table.reshape(-1)), 1e-3)
    along["params"] = np.tile(direction, (BATCH, 1))
    yield dict(handle=handle, table=table, states=states, along=along)
    handle.set_inertia_params(table)


def _inputs(robot, operator, convention, load):
    names = OPERATORS[operator][0] + (("f_ext",) if load else ())
    return {name: robot["states"][convention][name] for name in names}


def _difference(robot, arrays, second, first_derivative):
    """Central difference of ``first_derivative(arrays)`` in ``second``; ``params`` moves the library's table."""
    step, along, values = STEP.get(second, 1e-6), robot["along"][second], []
    for sign in (1, -1):
        moved = dict(arrays)
        if second == "params":
            robot["handle"].set_inertia_params(robot["table"] + sign * step * along[0].reshape(robot["table"].shape))
        else:
            moved[second] = arrays[second] + sign * step * along
        try:
            values.append(first_derivative(moved))
        finally:
            robot["handle"].set_inertia_params(robot["table"])
    return (values[0] - values[1]) / (2 * step)


def _handle(backend, convention):
    handle = grid_rbd.get_robot(NAME, backend=backend)
    if convention == "mujoco":
        handle.output_convention = "mujoco"
    return handle


# ── PyTorch ──────────────────────────────────────────────────────────────────

def _torch_first(handle, call, arrays, first, along, curved, wants, create_graph=False):
    import torch
    tensors = {name: torch.tensor(a, device="cuda", requires_grad=name in wants) for name, a in arrays.items()}
    value = call(handle, tensors)
    weights = torch.linspace(-1.0, 2.0, value.numel(), dtype=value.dtype, device="cuda").reshape(value.shape)
    loss = (weights * value).sum() + (0.5 * ((2.5 - weights) * value ** 2).sum() if curved else 0.0)
    (gradient,) = torch.autograd.grad(loss, tensors[first], create_graph=create_graph)
    return (gradient * torch.as_tensor(along, device="cuda")).sum(), tensors


@pytest.mark.parametrize("curved", [False, True], ids=["linear loss", "curved loss"])
@pytest.mark.parametrize("operator,convention,load", CASES)
def test_torch_pairs_are_right_or_refused(robot, operator, convention, load, curved):
    torch = pytest.importorskip("torch", reason="torch not installed")
    handle, call, along = _handle("torch", convention), OPERATORS[operator][1], robot["along"]
    arrays = _inputs(robot, operator, convention, load)
    failures = []
    for first in arrays:
        for second in arrays:
            allowed = second in (TORCH_ALLOWED.get((operator, first), set())
                                 | (TORCH_ALLOWED_WORLD.get((operator, first), set()) if load == "world" else set()))
            for wants in ({first, second}, set(arrays)):
                value, tensors = _torch_first(handle, call, arrays, first, along[first], curved, wants, create_graph=True)
                try:
                    product = None
                    if value.requires_grad:
                        (product,) = torch.autograd.grad(value, tensors[second], allow_unused=True)
                except NotImplementedError as refusal:
                    if allowed or "first derivatives only" not in str(refusal):
                        failures.append(f"{first} then {second}: refused ({refusal})")
                    continue
                got = 0.0 if product is None else float((product * torch.as_tensor(along[second], device="cuda")).sum())
                want = _difference(robot, arrays, second, lambda moved: float(
                    _torch_first(handle, call, moved, first, along[first], curved, {first})[0]))
                error = abs(got - want) / max(abs(want), 1e-3 * abs(float(value.detach())), 1e-12)
                print(f"MEASURED torch {operator} {convention} {load} {first} then {second}: {got:.7g} against {want:.7g}, {error:.2g}")
                if not allowed or error > TOLERANCE:
                    failures.append(f"{first} then {second}: returned {got:.7g}, finite differences give {want:.7g}")
    assert not failures, "\n".join(failures)


# ── JAX ──────────────────────────────────────────────────────────────────────

# (operator, first input, load) -> second inputs whose derivative JAX returns. JAX refuses every
# derivative of an FFI input by itself; the rest is what never reaches a kernel: ``params``
# in the inverse form under a loss that is linear in the value (an exact zero, the bias being
# linear in params), and a world-fixed load against the velocity and the acceleration of the
# inverse dynamics, to which it is added outside the kernels. Twice in that load is refused,
# though its value would be exact: the backward launches a kernel that reads the load.
JAX_RETURNS_LINEAR = {("inverse_dynamics_wrt_params", "params"): {"params"}, ("inverse_dynamics_wrt_params", "f_ext"): {"params"}}
JAX_RETURNS_WORLD = {("inverse_dynamics", "qd"): {"f_ext"}, ("inverse_dynamics", "qdd"): {"f_ext"},
                     ("inverse_dynamics", "f_ext"): {"qd", "qdd"}}


@pytest.mark.parametrize("curved", [False, True], ids=["linear loss", "curved loss"])
@pytest.mark.parametrize("operator,convention,load", CASES)
def test_jax_pairs_are_right_or_refused(robot, operator, convention, load, curved):
    jax = pytest.importorskip("jax", reason="jax not installed")
    import jax.numpy as jnp
    call = OPERATORS[operator][1]
    arrays = _inputs(robot, operator, convention, load)
    failures = []
    with jax.enable_x64():
        handle = _handle("jax", convention)
        along = {name: jnp.asarray(a) for name, a in robot["along"].items()}
        weights = jnp.linspace(-1.0, 2.0, BATCH * (6 * handle.num_ees if operator == "end_effector_pose" else
                                                  handle.nv + (handle.nq if operator == "integrator" else 0)))

        def loss(d):
            value = call(handle, d).reshape(-1)
            return (weights * value).sum() + (0.5 * ((2.5 - weights) * value ** 2).sum() if curved else 0.0)

        def scalar(d, first):
            return (jax.grad(lambda x: loss({**d, first: x}))(d[first]) * along[first]).sum()

        state = {name: jnp.asarray(a) for name, a in arrays.items()}
        for first in arrays:
            size = abs(float(scalar(state, first)))
            for second in arrays:
                returns = second in ((set() if curved else JAX_RETURNS_LINEAR.get((operator, first), set()))
                                     | (JAX_RETURNS_WORLD.get((operator, first), set()) if load == "world" else set()))
                try:
                    product = jax.grad(lambda x: scalar({**state, second: x}, first))(state[second])
                except (NotImplementedError, ValueError) as refusal:
                    clear = "first derivatives only" if second == "params" else "cannot be differentiated"
                    if returns or clear not in str(refusal):
                        failures.append(f"{first} then {second}: refused ({refusal})")
                    continue
                got = float((product * along[second]).sum())
                want = _difference(robot, arrays, second, lambda moved: float(
                    scalar({name: jnp.asarray(a) for name, a in moved.items()}, first)))
                error = abs(got - want) / max(abs(want), 1e-3 * size, 1e-12)
                print(f"MEASURED jax {operator} {convention} {load} {first} then {second}: {got:.7g} against {want:.7g}, {error:.2g}")
                if not returns or error > TOLERANCE:
                    failures.append(f"{first} then {second}: returned {got:.7g}, finite differences give {want:.7g}")
    assert not failures, "\n".join(failures)
