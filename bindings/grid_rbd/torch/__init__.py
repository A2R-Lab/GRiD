"""grid_rbd.torch — PyTorch backend (D.3).

Mirrors the standard grid_rbd API but returns a :py:class:`TorchRobotHandle`
whose methods are autograd-aware torch ops returning ``torch.Tensor`` and
running on the current torch CUDA stream. The differentiable algorithms
(inverse_dynamics / forward_dynamics / aba / integrator, plus the inertial-param
sysID ops inverse_dynamics_wrt_params / forward_dynamics_wrt_params) carry
analytic backward passes that reuse the existing ``*_gradient`` / regressor
kernels; the rest are forward-only ops. A forward-only method raises when grad
mode is enabled and an input requires a gradient, instead of returning a
result that drops it (``FORWARD_ONLY_METHODS``); under ``torch.no_grad()`` or
on detached inputs it returns the value.

The forward-only centroidal / energy / kinematics surface mirrors the numpy
handle: ``generalized_gravity``, ``nonlinear_effects``, ``energy``, ``com``,
``ccrba``, ``dccrba``, ``cmm_time_variation``, ``coriolis_matrix``,
``kinetic_energy_regressor``, ``potential_energy_regressor``, ``frame_jacobian``,
``frame_jacobian_dot``, ``osc_inertia``, ``frame_velocity``,
``frame_acceleration``, ``frame_velocity_gradient``,
``frame_acceleration_gradient``, ``end_effector_pose_runtime``,
``end_effector_pose_gradient_runtime`` (the gated ones raise an actionable
"not generated for this robot" error when their kernel is absent from the .so).

The grid_plant cost / barrier / plant-step surface is also exposed
(``plant_step``, ``plant_step_gradient``, ``quadratic_state_cost``,
``quadratic_input_cost``, ``ee_pos_cost``, ``joint_position_barrier``,
``joint_velocity_barrier``, ``joint_torque_barrier``, ``com_cost``,
``momentum_cost``) as forward-only ops matching the numpy handle's shapes; the
ops needing a gated kernel (plant_step[_gradient], ee/com/momentum cost) are
registered only when the per-robot ``.so`` was built with that kernel.

Usage:

    import grid_rbd
    h = grid_rbd.register_robot("iiwa14", urdf_path="iiwa.urdf", backend="torch")
    qdd = h.forward_dynamics(q, qd, u)   # torch.Tensor, autograd-aware
    qdd.sum().backward()                 # gradients flow to q, qd, u

The underlying ``.so`` is shared with the plain / JAX surfaces (same content-
addressed cache); the torch op block is compiled into it behind
``-DGRID_RBD_WITH_TORCH`` when torch is installed at register time.

CUDA-Graphs: ``h.capture(method, *example_inputs, **kw)`` returns a
``GraphCallable`` for fixed-batch, low-launch-overhead replay (MPC / training).
A mandatory off-graph warmup runs the one-time device-global setup (the >48 KB
dynamic-smem opt-in via grid_rbd_init) BEFORE capture, since those calls are
illegal during stream capture.

GPU/torch compatibility: the backward VJP contractions (bmm / eye) and tensor
allocation run torch's own CUDA kernels, so the installed torch must support the
GPU's compute capability. On an RTX 5090 (sm_120) you need a cu128 (or newer)
torch build — a cu124 wheel (max sm_90) cannot launch any CUDA kernel on
sm_120 ("no kernel image is available for execution on the device"). The
grid_plant/grid kernels themselves are always nvcc-built for the detected arch
and are unaffected; only torch's own kernels carry this requirement.
"""
from __future__ import annotations

import ctypes
import functools
import inspect
import threading
from pathlib import Path
from typing import Any

import grid_rbd as _grid_rbd
from grid_rbd._handle import RobotHandle, SecondOrderID, SecondOrderFD, _check_params_shape, _integrator_code
from .._out_transform import apply_out_layout
from .._surface_common import BaseDelegateMixin, MujocoDerivativeViewMixin, MujocoParameterViewMixin, MujocoViewBase, _external_force_rows, _registered_artifact

# 2026-11-03: the MuJoCo-convention integrator_gradient twin's velocity rows
# (d qd_{k+1} / dq, d qd_{k+1} / dqd) disagree with finite differences of the
# twin's own value on go2 (angular columns by 7e-2, joint columns by 1e-4, the
# qd block by 1e-2) while its configuration rows are exact; the pin kernel passes
# the same check. Until the twin is fixed its backward is refused rather than
# returning a wrong gradient (docs/open-tasks plan, item D; guide 7.z84).

# ─── forward-only methods ───────────────────────────────────────────────────
#
# The methods of the torch handle with no backward pass. Each launches a raw
# kernel op, whose result carries no gradient, so a call inside a larger
# differentiated computation would drop the gradient without a word. With grad
# mode enabled and an input that requires a gradient the call raises instead
# (``_refuse_gradient``), as jax does when one of the same methods is
# differentiated ("The FFI call to ... cannot be differentiated"). The value is
# the differentiable method that returns the same quantity, where there is one.
FORWARD_ONLY_METHODS = {
    "minv": None,
    "crba": None,
    "generalized_gravity": "inverse_dynamics(q, qd) at qd = 0 returns the same torque and is differentiable",
    "nonlinear_effects": "inverse_dynamics(q, qd) returns the same bias and is differentiable",
    "energy": None,
    "com": None,
    "ccrba": None,
    "dccrba": None,
    "cmm_time_variation": None,
    "coriolis_matrix": None,
    "kinetic_energy_regressor": None,
    "potential_energy_regressor": None,
    "frame_jacobian": None,
    "frame_jacobian_dot": None,
    "frame_velocity": None,
    "frame_acceleration": None,
    "frame_velocity_gradient": None,
    "frame_acceleration_gradient": None,
    "osc_inertia": None,
    "end_effector_pose_gradient": None,
    "end_effector_pose_hessian": None,
    "end_effector_pose_runtime": "end_effector_pose(q) is differentiable for the end effectors of the build",
    "end_effector_pose_gradient_runtime": None,
    "inverse_dynamics_gradient": None,
    "forward_dynamics_gradient": None,
    "inverse_dynamics_regressor": None,
    "forward_dynamics_parameter_gradient": None,
    "forward_dynamics_armature_gradient": None,
    "idsva_so": None,
    "fdsva_so": None,
    "integrator_gradient": None,
    "quadratic_state_cost": None,
    "quadratic_input_cost": None,
    "joint_position_barrier": None,
    "joint_velocity_barrier": None,
    "joint_torque_barrier": None,
    "plant_step": "integrator(q, qd, u, dt) returns the same step and is differentiable",
    "plant_step_gradient": None,
    "ee_pos_cost": None,
    "com_cost": None,
    "momentum_cost": None,
    "xfrc_to_link_wrench": None,
    "world_wrench_jacobian": None,
    "world_wrench_gradient": None,
    "world_wrench_hessian": None,
}
# Differentiable under a world-fixed load (in the load for the bias, in every
# input for the step), so these two check on their unloaded path themselves.
_GUARDED_IN_BODY = frozenset({"nonlinear_effects", "plant_step"})


def _live_gradient_input(args=(), kwargs=None):
    """The position (an index into ``args`` or a key of ``kwargs``) of the first
    tensor input that is part of a differentiated computation, or None.

    Reverse mode respects no_grad. Forward-mode tangents remain live
    even inside that context and must not be lost in a scalar or host copy."""
    import torch
    reverse = torch.is_grad_enabled()

    def live(value, position):
        # Lists of scalar tensors lose their tangents when converted to arrays.
        if isinstance(value, (list, tuple)):
            return any(live(item, position) for item in value)
        if not torch.is_tensor(value):
            return False
        if torch.autograd.forward_ad.unpack_dual(value).tangent is not None:
            raise NotImplementedError(
                f"Forward-mode differentiation through input {position!r} is unsupported. "
                "Pass the primal tensor without its tangent.")
        return reverse and value.requires_grad

    for position, value in (*enumerate(args), *(kwargs or {}).items()):
        if live(value, position):
            return position
    return None


def _check_constants(**values):
    """These inputs become ordinary scalars or NumPy buffers outside autograd."""
    if not any(isinstance(x, (list, tuple)) or hasattr(x, "requires_grad") for x in values.values()):
        return
    key = _live_gradient_input(kwargs=values)
    if key is not None:
        raise NotImplementedError(
            f"{key} has no backward pass. Detach it or evaluate under torch.no_grad().")


def _refuse_gradient(name, fn, args, kwargs):
    """Raise when a forward-only method is called inside a differentiated
    computation. Reverse mode respects ``torch.no_grad()``, but live forward
    tangents still require a refusal. ``args`` excludes ``self``."""
    position = _live_gradient_input(args, kwargs)
    if position is None:
        return
    if isinstance(position, int):
        parameters = list(inspect.signature(fn).parameters)[1:]
        position = parameters[position] if position < len(parameters) else f"argument {position}"
    advice = FORWARD_ONLY_METHODS[name]
    raise NotImplementedError(
        f"{name} has no backward pass on the torch handle and cannot be differentiated: its input "
        f"{position!r} requires a gradient and the result would not carry it. "
        + (f"{advice}. " if advice else "")
        + "To take the value alone, detach the inputs or call it under torch.no_grad().")


def _forward_only(name, fn):
    """Wrap one forward-only method with the gradient refusal."""
    @functools.wraps(fn)
    def method(self, *args, **kwargs):
        _refuse_gradient(name, fn, args, kwargs)
        return fn(self, *args, **kwargs)
    return method


# ─── op-library registry (process-global, idempotent) ───────────────────────

# Maps cache_key → the torch op namespace (e.g. "grid_rbd_torch_k03e0c8d05d7e").
# torch.ops.load_library is idempotent per .so path, but we guard so a later
# notebook cell calling a method never re-loads.
_LOADED: dict[str, str] = {}
_LOCK = threading.Lock()


def _require_torch():
    """Import + return the ``torch`` module, or raise a clear, actionable error.

    Routed through the surface entry points (register_robot / get_robot /
    _load_ops) so a missing optional dep gives install guidance instead of a
    bare ``ModuleNotFoundError`` from deep inside a method."""
    try:
        import torch
    except ImportError as e:
        raise ImportError(
            "grid_rbd.torch requires PyTorch, which is not installed in this "
            "environment. Install it with pip install \"grid-rbd[torch]\" (from a "
            "checkout: pip install -e \".[torch]\"), or pip install torch with the CUDA "
            "build that matches your GPU (an RTX 5090 / sm_120 needs a cu128 or newer "
            "wheel). The numpy and jax backends work without torch."
        ) from e
    return torch


def _torch_op_namespace(cache_key: str) -> str:
    """Mirror _compile.compile_sources's torch_op_key = 'k' + key[:12]."""
    return f"grid_rbd_torch_k{cache_key[:12]}"


# A torch op that is ALWAYS registered when the torch surface compiles (an ungated
# plant cost op — not behind any per-algo `#if GRID_HAS_*`). Used to tell a
# SUBSET-omitted CORE algo (this present, the requested op absent) apart from a
# never-built op, so the clean "not built — add to algorithm_list" error only fires
# for a genuine subset gap.
_TORCH_SURFACE_SENTINEL = "quadratic_input_cost"


def _resolve_core_op(ops, name: str):
    """Resolve a CORE torch op (id/fd/minv/.../regressor/integrator/...), mapping a
    missing op to the clean subset error the numpy rc=3 path raises. A core op is
    absent only on a SUBSET build (algorithm_list) that omitted it — distinguished
    from a whole-surface-missing .so via the always-present sentinel op."""
    try:
        return getattr(ops, name)
    except AttributeError as e:
        # mjx-suffixed names that resolve through here strip the suffix for the msg.
        base = name[:-len("_mujoco")] if name.endswith("_mujoco") else name
        if hasattr(ops, _TORCH_SURFACE_SENTINEL):
            raise RuntimeError(
                f"{base!r} not built into this robot .so: the robot was registered with "
                f"an algorithm_list that leaves it out. Add {base!r} to algorithm_list "
                f"in register_robot() and rebuild with force_rebuild=True."
            ) from e
        raise


def _load_ops(so_path: Path, cache_key: str) -> str:
    """Load the .so's torch ops (once per cache_key); return the op namespace."""
    torch = _require_torch()
    ns = _torch_op_namespace(cache_key)
    with _LOCK:
        if _LOADED.get(cache_key):
            return ns
        # Sanity: the .so must export the torch op block. If it was built
        # without torch (torch installed after register), raise a clear error.
        try:
            lib = ctypes.CDLL(str(so_path))
            del lib
        except OSError as e:
            raise RuntimeError(
                f"Could not load the compiled robot library {so_path}: {e}. The cache "
                f"entry may be damaged or built on another machine; rebuild it with "
                f"register_robot(..., force_rebuild=True).") from e
        torch.ops.load_library(str(so_path))
        # torch.ops.<ns> is created lazily, so its mere existence proves nothing;
        # probe for the ALWAYS-PRESENT sentinel op (an ungated plant cost op) to
        # confirm the TORCH_LIBRARY block registered. Probing a core op (e.g.
        # inverse_dynamics) would FALSELY fail a SUBSET .so that omits that core,
        # so use the sentinel which every torch surface emits.
        try:
            getattr(getattr(torch.ops, ns), _TORCH_SURFACE_SENTINEL)
        except AttributeError as e:
            raise RuntimeError(
                f"This robot's compiled library has no PyTorch surface: it was built "
                f"while torch was not installed ({so_path}). Now that torch is "
                f"importable, rebuild it with register_robot(..., force_rebuild=True)."
            ) from e
        _LOADED[cache_key] = ns
    return ns


# ─── autograd Functions (backward = batched VJP via the *_gradient kernels) ──
#
# GRiD emits the FULL analytic per-timestep Jacobian; torch autograd needs vᵀJ.
# Each backward calls the gradient op (forward of the gradient), reshapes to the
# row-major convention, then bmm's the upstream grad against it — on-GPU and
# itself graph-capturable.


class _CtxOps:
    """A view of ``torch.ops.<ns>`` whose every op appends the runtime-context id
    (the schema's LAST argument, ``int ctx_id=0``). The id is read
    at call time so a handle made by RobotHandle.context() dispatches to its own
    context; ``None`` is never appended (the schema requires an int)."""

    def __init__(self, ops, ctx_id_fn):
        self._ops = ops
        self._ctx_id_fn = ctx_id_fn

    def __getattr__(self, name):
        op = getattr(self._ops, name)
        ctx_id_fn = self._ctx_id_fn
        def _call(*args, **kwargs):
            return op(*args, int(ctx_id_fn()), **kwargs)
        _call.__name__ = name
        return _call


def _batch_params(params, q, num_bodies):
    """One inertial parameter vector for the whole batch, ``(W,)`` or ``(1, W)``,
    as ``(B, W)`` rows. Autograd sums the rows of the gradient back onto it, which
    is the gradient of the shared vector. Any other shape is left for the check."""
    if q.ndim != 2:
        raise RuntimeError(f"q must be a 2D tensor (batch, positions), got {tuple(q.shape)}")
    shape = tuple(getattr(params, "shape", ()))
    shared = len(shape) == 1 or (len(shape) == 2 and shape[0] == 1)
    if shared and shape[-1] == 10 * num_bodies and hasattr(params, "expand"):
        return params.expand(q.shape[0], shape[-1])
    return params


_SECOND_DIFFERENTIATION = (
    "{name}: the torch handle provides first derivatives only. Differentiating this gradient again with "
    "respect to an input of the operator needs the derivative of its analytic gradient kernel. Autograd "
    "cannot take it and would treat the kernel result as a constant, which gives a wrong number. Use the "
    "explicit second-order methods (idsva_so, fdsva_so, end_effector_pose_hessian, plant_step_hessian) or "
    "finite differences of the first gradient. The first gradient and its derivative in the cotangent "
    "alone (torch.autograd.functional.jvp) are unaffected.")


def _first_order_only(name, backward, depends):
    """Guard the backward of one autograd Function against a second differentiation.

    A backward contracts the cotangent with the result of a gradient kernel,
    and that result has no graph. Under ``create_graph=True`` autograd would
    differentiate the backward as if the kernel result did not depend on the
    operator's inputs. The guard adds to each gradient a zero that depends on
    the inputs its kernel factor was evaluated at and raises when it is
    differentiated. A second differentiation that needs the derivative of a
    kernel result therefore raises instead of dropping a term; one that does
    not is untouched and exact: in the cotangent alone, or in an input the
    operator is affine in (``u`` of forward dynamics, ``qdd`` of inverse
    dynamics, a link-frame load) while the configuration is data. For
    ``forward_dynamics_wrt_params`` the inertial parameters must be data too:
    they enter the inverse mass.
    ``torch.autograd.function.once_differentiable`` does not do this: its error
    node hangs on a new leaf, which ``torch.autograd.grad(..., inputs=...)``
    never reaches.

    ``depends(ctx)`` gives, for each gradient the backward returns, the tensors
    its kernel factor depends on. An ordinary backward (grad mode off) is
    returned untouched."""
    import torch

    class _FirstOrderOnly(torch.autograd.Function):
        @staticmethod
        def forward(ctx, like, *inputs):
            return like.new_zeros(())

        @staticmethod
        def backward(ctx, ct):
            raise NotImplementedError(_SECOND_DIFFERENTIATION.format(name=name))

    def guarded(ctx, *cotangents):
        grads = backward(ctx, *cotangents)
        if not torch.is_grad_enabled():
            return grads
        single = not isinstance(grads, tuple)
        out = []
        for grad, inputs in zip((grads,) if single else grads, depends(ctx), strict=True):
            tied = [t for t in inputs if t.requires_grad]
            if grad is not None and tied:
                grad = grad + _FirstOrderOnly.apply(grad.detach(), *tied)
            out.append(grad)
        return out[0] if single else tuple(out)

    guarded._first_order_only = True
    return guarded


def _make_autograd(ns, nv, mujoco=False, nee=0, configuration_layout=None, ctx_id_fn=lambda: 0,
                   load_jacobian=None):
    import torch

    ops = _CtxOps(getattr(torch.ops, ns), ctx_id_fn)

    def _op(name):
        # In mjx mode every forward/backward op dispatches to its _mujoco
        # variant (kernel launched with MUJOCO_OUTPUT=true): mjx-convention
        # forward + mjx-convention analytic Jacobian, so backward stays
        # self-consistent. mjx is FLOATING-base only (the _mujoco symbols are
        # #ifdef'd out of fixed .so). A CORE op absent on a SUBSET build maps to
        # the clean "not built — add to algorithm_list" error (not a bare
        # AttributeError) via _resolve_core_op.
        return _resolve_core_op(ops, (name + "_mujoco") if mujoco else name)

    # A4-1 vjp_ops: each backward is a SHELL — the recipe (grad op, per-input
    # cotangents, the quaternion configuration pull-back) lives in
    # ABI_SPECS[key].vjp and runs through the shared _vjp_common.vjp_backward
    # driver, identical to the jax surface.
    from grid_codegen.abi_specs import ABI_SPECS
    from .._vjp_common import integrator_state_cotangent, mass_kernel_missing, vjp_backward


    # B2 (K4): every forward allocates an int32 model-version stamp that the op
    # fills at execution time (`stamp_out`); the backward hands it back to each
    # gradient op (`stamp_expect`), which refuses to run if the model was mutated
    # in between ("model mutated between forward and backward").
    def _stamp(q):
        return torch.zeros(1, dtype=torch.int32, device=q.device)

    def make_vjp(key, backward):
        """Keep the native argument order, optional tensors and model stamp in one place."""
        from grid_codegen.abi_specs import surface_signature

        native = key.removesuffix("_wrt_params")
        recipe = ABI_SPECS[key].vjp
        signature = surface_signature(ABI_SPECS[native], "torch")
        native_names = tuple("qdd" if n == "qdd_opt" else n
                             for n in signature[:signature.index("ctx_id")])
        # the optional acceleration and load ride on ctx (either may be None), not in the saved state
        state = tuple(n for n in recipe.residuals if n not in ("qdd", "f_ext"))
        names = (*state, "params", "gravity", "f_ext") if recipe.param_grad_op else native_names

        def wanted(ctx):
            """The inputs autograd asks a gradient for, by name."""
            return frozenset(n for n, need in zip(names, ctx.needs_input_grad, strict=True) if need)

        class NativeVjp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *args):
                ctx.operator_inputs = {n: a for n, a in zip(names, args, strict=True) if isinstance(a, torch.Tensor)}
                values = dict(zip(names, args, strict=True))
                if recipe.param_grad_op and native == "inverse_dynamics":
                    values["qdd"] = None  # bias linearization
                for name in ("gravity", "f_ext", "qdd", "it", "dt"):
                    if name in values:
                        setattr(ctx, name, values[name])
                stamp = _stamp(values["q"])
                result = _op(native)(*(values[n] for n in native_names), stamp_out=stamp)
                saved = tuple(values[n] for n in state) + (stamp,)
                if native == "integrator":
                    saved += (result,)
                ctx.save_for_backward(*saved)
                return result

        def depends(ctx):
            """Per returned gradient, the inputs its kernel factor was evaluated at."""
            inputs = ctx.operator_inputs
            everything, configuration = list(inputs.values()), [inputs["q"]]
            # Minv and the parameter gradient of the forward form are functions of the inertial
            # parameters too. The operator reads the library's table, not ``params``, so nothing
            # else ties them to it. Twice in ``params`` is refused with them: the part autograd
            # can give (Gauss-Newton) is the second derivative of the linearization, not of the
            # dynamics. The inverse form is linear in the parameters and needs none of this.
            model = [inputs["params"]] if "params" in inputs and recipe.u_via_minv else []
            rows = []
            for n in names:
                if (n == "u" and recipe.u_via_minv) or (n == "qdd" and recipe.qdd_via_mass):
                    rows.append(configuration + model)   # ct Minv(q; params); ct M(q)
                elif n == "f_ext" and (recipe.f_ext_via == "output" or recipe.u_via_minv):
                    rows.append(configuration + model)   # ct J(q)^T; ct Minv(q; params) J(q)^T
                elif n == "params":
                    rows.append([t for k, t in inputs.items() if k != "params"] + model)
                else:
                    rows.append(everything)
            return rows

        NativeVjp.backward = staticmethod(_first_order_only(
            key, lambda ctx, ct: backward(ctx, ct, wanted(ctx)), depends))
        return NativeVjp

    def dynamics_vjp(key):
        recipe = ABI_SPECS[key].vjp

        def backward(ctx, ct, wanted):
            *state, stamp = ctx.saved_tensors
            q = state[0]
            scalars = (ctx.gravity, ctx.f_ext) if recipe.u_via_minv else (ctx.gravity, ctx.qdd, ctx.f_ext)
            terms = {"grad": lambda: apply_out_layout(
                _op(recipe.grad_op)(*state, *scalars, stamp_expect=stamp),
                ("grad_concat",), None, nv=nv)}
            if recipe.u_via_minv:
                terms["minv"] = lambda: apply_out_layout(
                    _op("minv")(q, stamp_expect=stamp), ("minv",), None, nv=nv, mjx=mujoco,
                    eye=torch.eye(nv, dtype=q.dtype, device=q.device))
            if recipe.qdd_via_mass:
                # d tau / d qdd = M(q) in the convention of the call: the crba
                # kernel (its MuJoCo twin on a floating base under that convention).
                def mass():
                    try:
                        op = _op("crba")
                    except RuntimeError as exc:
                        raise mass_kernel_missing(key, exc) from exc
                    return op(q, stamp_expect=stamp).reshape(q.shape[0], nv, nv)
                terms["mass"] = mass
            terms["load"] = lambda: load_jacobian(key, q, stamp=stamp)
            grads = vjp_backward(recipe, ct, terms, nv=nv, nq=q.shape[1], q=q,
                                 mjx=mujoco, configuration_layout=configuration_layout, wanted=wanted)
            if recipe.u_via_minv:
                return grads["q"], grads["qd"], grads["u"], None, grads["f_ext"]
            return grads["q"], grads["qd"], None, grads["qdd"], grads["f_ext"]

        return make_vjp(key, backward)

    InverseDynamicsFn = dynamics_vjp("inverse_dynamics")
    FDFn = dynamics_vjp("forward_dynamics")
    AbaFn = dynamics_vjp("aba")

    # ── inertial-parameter (sysID) VJPs ──
    # The forward op is independent of the `params` (π) VALUE (the compiled .so
    # carries the baked-in inertia); π exists so autograd can flow the analytic
    # ∂(·)/∂π to it — the linearization of the bias / qdd around the compiled
    # model (mirrors the JAX idyn_pi / fd_pi custom_vjp). q/qd[/u] cotangents
    # flow exactly as the plain id / fd VJPs above.

    def inverse_dynamics_wrt_params_backward(ctx, grad_c, wanted):
        q, qd, stamp = ctx.saved_tensors
        # sysID is the bias linearization (qdd=0): None/zeros thread into
        # the grad op's qdd slot and the regressor.
        g = vjp_backward(ABI_SPECS["inverse_dynamics_wrt_params"].vjp, grad_c, {
            "grad": lambda: apply_out_layout(
                _op("inverse_dynamics_gradient")(q, qd, ctx.gravity, None, ctx.f_ext, stamp_expect=stamp),
                ("grad_concat",), None, nv=nv),
            # Zero acceleration in the coordinates of the call, as in the forward.
            "param_grad": lambda: _op("inverse_dynamics_regressor")(
                q, qd, torch.zeros_like(qd), ctx.gravity, stamp_expect=stamp).reshape(q.shape[0], nv, -1),
            "load": lambda: load_jacobian("inverse_dynamics_wrt_params", q, stamp=stamp),
        }, nv=nv, nq=q.shape[1], q=q, mjx=mujoco, configuration_layout=configuration_layout, wanted=wanted)
        return g["q"], g["qd"], g["params"], None, g["f_ext"]

    IDWrtParamsFn = make_vjp("inverse_dynamics_wrt_params", inverse_dynamics_wrt_params_backward)

    def forward_dynamics_wrt_params_backward(ctx, grad_qdd, wanted):
        q, qd, u, stamp = ctx.saved_tensors

        def minv():
            return apply_out_layout(
                _op("minv")(q, stamp_expect=stamp), ("minv",), None, nv=nv, mjx=mujoco,
                eye=torch.eye(nv, dtype=q.dtype, device=q.device))

        def param_grad():
            if not mujoco:
                return _op("forward_dynamics_parameter_gradient")(
                    q, qd, u, ctx.gravity, ctx.f_ext, stamp_expect=stamp).reshape(q.shape[0], nv, -1)
            # The parameter gradient has no MuJoCo kernel: -Minv Y(qpos, qvel, qacc)
            # from the twins that exist, qacc being the forward dynamics of the call.
            qacc = _op("forward_dynamics")(q, qd, u, ctx.gravity, ctx.f_ext)
            regressor = _op("inverse_dynamics_regressor")(
                q, qd, qacc, ctx.gravity, stamp_expect=stamp).reshape(q.shape[0], nv, -1)
            return -(minv()[:, :, :, None] * regressor[:, None, :, :]).sum(-2)

        g = vjp_backward(ABI_SPECS["forward_dynamics_wrt_params"].vjp, grad_qdd, {
            "grad": lambda: apply_out_layout(
                _op("forward_dynamics_gradient")(q, qd, u, ctx.gravity, ctx.f_ext, stamp_expect=stamp),
                ("grad_concat",), None, nv=nv),
            "minv": minv,
            "param_grad": param_grad,
            "load": lambda: load_jacobian("forward_dynamics_wrt_params", q, stamp=stamp),
        }, nv=nv, nq=q.shape[1], q=q, mjx=mujoco, configuration_layout=configuration_layout, wanted=wanted)
        return g["q"], g["qd"], g["u"], g["params"], None, g["f_ext"]

    FDWrtParamsFn = make_vjp("forward_dynamics_wrt_params", forward_dynamics_wrt_params_backward)

    def integrator_backward(ctx, grad_x, wanted):
        q, qd, u, stamp, out = ctx.saved_tensors
        # nq != nv (floating root or spherical joints): the (nq+nv)-wide x
        # cotangent is chained to the tangent (2nv-wide) Jacobian through
        # the chart's output map (2026-11-03; refused before that).
        ct = integrator_state_cotangent(grad_x, out, nq=q.shape[1], nv=nv, mjx=mujoco,
                                        layout=configuration_layout)
        g = vjp_backward(ABI_SPECS["integrator"].vjp, ct, {
            # h_dAB is (2*NV x 3*NV) column-major per ts → shared out-layout
            # (colmajor_whole → row-major (B, 2NV, 3NV)); thirds = gq/gqd/gu.
            "grad": lambda: apply_out_layout(
                _op("integrator_gradient")(q, qd, u, ctx.dt, ctx.it, ctx.gravity, ctx.f_ext, stamp_expect=stamp),
                ("colmajor_whole", None), (2 * nv, 3 * nv), nv=nv),
            "load": lambda: load_jacobian("integrator", q, int(ctx.it), stamp=stamp),
        }, nv=nv, nq=q.shape[1], q=q, mjx=mujoco, configuration_layout=configuration_layout, wanted=wanted)
        return g["q"], g["qd"], g["u"], None, None, None, g["f_ext"]

    IntegratorFn = make_vjp("integrator", integrator_backward)

    def end_effector_pose_backward(ctx, grad_pose, wanted):
        q, stamp = ctx.saved_tensors
        g = vjp_backward(ABI_SPECS["end_effector_pose"].vjp, grad_pose, {
            "grad": lambda: apply_out_layout(
                _op("end_effector_pose_gradient")(q, stamp_expect=stamp), ("ee_grad",), (nee,), nv=nv,
                mjx=mujoco, eye=torch.eye(nv, dtype=q.dtype, device=q.device)),
        }, nv=nv, nq=q.shape[1], q=q, mjx=mujoco, configuration_layout=configuration_layout, wanted=wanted)
        return (g["q"],)

    EndEffectorPoseFn = make_vjp("end_effector_pose", end_effector_pose_backward)

    fns = {"inverse_dynamics": InverseDynamicsFn, "fd": FDFn, "aba": AbaFn,
           "integrator": IntegratorFn, "ee_pose": EndEffectorPoseFn}
    # The same closures serve both conventions: the bias and its regressor have
    # MuJoCo twins, and the forward form composes its parameter gradient from twins.
    fns["id_wrt_params"] = IDWrtParamsFn
    fns["fd_wrt_params"] = FDWrtParamsFn
    return fns


# ─── CUDA-Graphs callable ───────────────────────────────────────────────────


def _storage_span(tensor):
    # A DLPack view may start inside another storage with a different base.
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    return start, start + storage.nbytes()


class GraphCallable:
    """A CUDA-Graphs-captured op for fixed-batch replay.

    ``static_in`` are the captured input tensors (``.copy_()`` new data in);
    ``static_out`` is the captured output; ``replay()`` re-runs the graph.

    Two usage modes, with different costs:

    * ``replay()`` — re-runs the captured graph on the CURRENT contents of
      ``static_in`` (write new data into those buffers in place, or reuse the
      captured inputs). One ``cudaGraphLaunch``: CPU submission cost collapses
      to ~2 us regardless of how many kernels/memcpys were captured.
    * ``__call__(*inputs)`` — convenience: copies each input D->D into
      ``static_in`` first, then replays. The copy-in adds one fused foreach
      launch (or one per tensor on older torch) of REAL GPU + CPU work per
      call, so for identical repeated inputs prefer ``replay()``.

    Performance note: a CUDA graph removes CPU launch overhead; it does not
    speed up the kernels themselves. If the captured op is GPU-execution-bound
    (large batch and/or a heavy kernel), replay wall time ~= eager wall time
    and the win is the freed CPU time (submission drops from ~10-15 us of
    per-op dispatch to ~2 us), which matters when the python thread has other
    work (RL/training loops) or when many small ops are captured together.
    """

    def __init__(self, op, example_inputs, kwargs, *, handle=None):
        import threading
        import torch
        self._torch = torch
        self.static_in = [t.detach().clone() for t in example_inputs]
        self._kwargs = kwargs
        # codex R5 (2026-09-24): a captured graph bypasses the native entry-point
        # guards, so every replay is bracketed by a replay ADMISSION on the
        # context at the captured model epoch (refused after a mutation or a
        # close; ordered against a concurrent mutator/close like any compute
        # call). The GraphCallable also owns a strong reference to the handle so
        # the context cannot be finalized under a live graph. Replays are
        # serialized per graph (one lock covers copy-in + replay).
        self._handle = handle
        # A failed capture must not leave a partially built graph owning the
        # default runner through the exception traceback.
        try:
            self._runner = handle._base._runner if handle is not None else None
            self._ctx_id = handle._base._dispatch_id() if handle is not None else 0
            self._lock = threading.Lock()
            v0 = int(handle.model_version) if handle is not None else 0
            # 1. WARMUP off-graph: forces grid_rbd_init (>48KB smem opt-in) + first
            #    allocs. These device-global registrations are illegal during capture.
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    out = op(*self.static_in, **kwargs)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            # 2. CAPTURE: only the memcpy-repack + kernel launch + memcpy-out remain,
            #    all stream-ordered / capturable.
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_out = op(*self.static_in, **kwargs)
            self._op = op
            if handle is not None and int(handle.model_version) != v0:
                raise RuntimeError("model mutated during capture; capture again")
            self._version = v0
        finally:
            del self

    def _replay_admitted(self):
        if self._runner is None:
            self.graph.replay()
            return self.static_out
        tok = self._runner.graph_begin(self._ctx_id, self._version)
        try:
            self.graph.replay()
        finally:
            self._runner.graph_end(tok)
        return self.static_out

    def replay(self):
        """Re-run the captured graph on the current contents of ``static_in``.
        Refused (``RuntimeError``) once the model was mutated since capture or the
        context was closed — capture again. ``static_out`` is an OWNED tensor whose
        value is overwritten by the next replay: clone it to keep a value, and order
        a reader on another stream with ``wait_stream`` before the next replay."""
        with self._lock:
            return self._replay_admitted()

    def replay_into(self, host):
        """Replay, then copy ``static_out`` into ``host`` (a page-locked CPU tensor
        or tuple of them from :func:`pinned_host_like`) with ``non_blocking=True``
        and synchronize the current stream. The allocate-once host round trip:
        measured 2026-10-01 at 39.5 ms vs 238 ms for ``.cpu()`` on g1 idsva_so
        @1024 (702 MB), i.e. the box's pinned D2H rate instead of a pageable
        staged copy. ``host`` must match ``static_out`` in shape and dtype."""
        with self._lock:
            out = self._replay_admitted()
            copy_to_host(host, out, sync=True)
            return host

    def __call__(self, *inputs):
        try:
            if len(inputs) != len(self.static_in):
                raise ValueError(f"expected {len(self.static_in)} inputs, got {len(inputs)}")
            with self._lock:
                # copy_ accepts broadcasts and casts. Check all inputs before changing any.
                for i, (src, dst) in enumerate(zip(inputs, self.static_in)):
                    if (not self._torch.is_tensor(src) or src.shape != dst.shape
                            or src.dtype != dst.dtype or src.device != dst.device):
                        raise ValueError(f"graph input {i} must match {tuple(dst.shape)}, {dst.dtype}, {dst.device}")
                # A permutation or view of the capture buffers can overwrite a later source.
                buffers = [_storage_span(t) for t in self.static_in]
                for i, (src, dst) in enumerate(zip(inputs, self.static_in)):
                    if src is dst:
                        continue
                    start, stop = _storage_span(src)
                    if any(start < hi and lo < stop for lo, hi in buffers):
                        raise ValueError(f"graph input {i} must not alias a capture buffer, clone it first")
                # Reject an already stale graph before copying. Admission below checks
                # again in case of a concurrent update during the copies.
                if self._runner is not None and self._runner.ctx_version(self._ctx_id) != self._version:
                    raise RuntimeError("model changed since capture, capture again")
                with self._torch.no_grad():
                    # Fused copy-in: one dispatcher hop for all inputs (falls back to a
                    # per-tensor loop on torch builds without _foreach_copy_).
                    foreach = getattr(self._torch, "_foreach_copy_", None)
                    if foreach is not None:
                        foreach(self.static_in, list(inputs))
                    else:
                        for dst, src in zip(self.static_in, inputs):
                            dst.copy_(src)
                return self._replay_admitted()
        finally:
            # A saved input error must not keep a discarded graph alive.
            del self


# ─── mjx view ────────────────────────────────────────────────────────────────


class _TorchMujocoView(MujocoDerivativeViewMixin, MujocoParameterViewMixin, MujocoViewBase):
    """MuJoCo-native, autograd-aware view over a :class:`TorchRobotHandle`
    (``handle.mujoco``). Method surface shared with the jax view via
    grid_rbd._surface_common; the differentiable methods (inverse_dynamics/
    forward_dynamics/aba/integrator) stay autograd-aware (the backward uses the
    mjx-convention analytic Jacobian)."""

    __slots__ = ()


# ─── TorchRobotHandle ───────────────────────────────────────────────────────


class TorchRobotHandle(BaseDelegateMixin):
    """Torch-flavored wrapper. Methods return ``torch.Tensor`` (autograd-aware
    for inverse_dynamics / forward_dynamics / aba / integrator)."""

    def _direct_call(self, key, convention, *inputs, gravity=None, frame=None, shape_output=False):
        from grid_codegen.abi_specs import ABI_SPECS
        from .._handle import _resolve_frame_args
        scalars = _resolve_frame_args(self._base._meta, *frame, self._base.num_bodies) if frame is not None else ()
        if ABI_SPECS[key].takes_gravity:
            scalars += (float(gravity),)
        raw = self._op(convention, key)(*inputs, *scalars)
        return self._shape_out(key, raw) if shape_output else raw

    def __init__(self, base: RobotHandle, cache_key: str, so_path: str,
                 output_convention: str = "pinocchio"):
        self._base = base
        self._cache_key = cache_key
        self._so_path = Path(so_path)
        self._ns = _load_ops(self._so_path, cache_key)
        import torch
        self._ops = _CtxOps(getattr(torch.ops, self._ns), self._base._dispatch_id)
        # Per-convention registry of autograd Functions, built lazily. mjx mode
        # binds every op to its _mujoco variant (floating-base only).
        self._fns_cache: dict[str, dict] = {}
        # Route through the BaseDelegateMixin setter: validates the value AND,
        # on a floating base, mjx-twin presence (fixed base: "mujoco" = no-op).
        self.output_convention = output_convention
        self._mjx_view = None

    # ─── runtime context (W04-B B1) ─────────────────────────────────────
    @property
    def model_version(self) -> int:
        """See :py:attr:`grid_rbd.RobotHandle.model_version`. Every autograd
        forward stamps this version on device (``stamp_out``) and its backward
        passes the stamp back (``stamp_expect``): a backward after a mutation
        raises instead of differentiating the new model."""
        return self._base.model_version

    def context(self, *, workspace_slots: int = 0):
        """A view over a NEW runtime context of the same artifact (see
        :py:meth:`grid_rbd.RobotHandle.context`): its own arena/streams/tables,
        independent of the default context; closing the returned handle closes
        the context. Every op call on the view carries that context's id."""
        return type(self)(self._base.context(workspace_slots=workspace_slots), self._cache_key,
                          str(self._so_path), output_convention=self.output_convention)

    def _inertia_eye(self, raw):
        import torch
        return torch.eye(self.nv, dtype=raw.dtype, device=raw.device)

    def _fns_for(self, convention):
        """Per-convention autograd Function registry (lazily built + cached).
        ``convention="mujoco"`` builds the SAME closures but every op is the
        ``_mujoco`` variant; mjx is floating-base only."""
        conv = self._resolve_convention(convention)
        if conv not in ("pinocchio", "mujoco"):
            raise ValueError(
                f"output_convention must be 'pinocchio' or 'mujoco'; got {conv!r}")
        cache = self._fns_cache
        if conv not in cache:
            # mjx closures only when ACTIVE (floating base) — on a fixed base the
            # pin closures ARE the mjx closures (the conventions coincide).
            cache[conv] = _make_autograd(self._ns, self._base.num_vel,
                                         mujoco=self._mjx_active(conv), nee=self._base.num_ees,
                                         configuration_layout=self._base.configuration_layout,
                                         ctx_id_fn=self._base._dispatch_id,
                                         load_jacobian=self._link_force_jacobian)
        return cache[conv]

    @property
    def _fns(self):
        """The pinocchio-convention autograd registry (existing pin call sites)."""
        return self._fns_for("pinocchio")

    def _op(self, conv, name):
        """Resolve a DIRECT (non-autograd) op, dispatching to the ``_mujoco``
        variant when the mjx convention is ACTIVE (resolved "mujoco" AND floating
        base — fixed base: the pin op is the correct no-op).

        Missing-op handling is driven by ``ABI_SPECS[name].gate_form`` (the same
        field the C emitter uses) instead of a per-call-site chooser:
        - ``"if"`` (core subset-gated): resolve via ``_resolve_core_op`` → the
          clean "not built — add to algorithm_list" error.
        - ``"ifdef"`` (emitted-when-present: the centroidal / kinematics family
          com / ccrba / energy / dccrba / cmm_time_variation /
          frame_jacobian[_dot] / osc_inertia / runtime-EE pair): resolve the raw
          op and, when absent, raise the per-algo advice from
          ``ABI_SPECS.py_rc3_msg`` (same table the numpy rc==3 path uses)."""
        resolved = (name + "_mujoco") if self._mjx_active(conv) else name
        try:
            from grid_codegen.abi_specs import ABI_SPECS
            spec = ABI_SPECS.get(name)
        except Exception:
            spec = None
        if spec is None or spec.gate_form != "ifdef":
            return _resolve_core_op(self._ops, resolved)
        try:
            return getattr(self._ops, resolved)
        except AttributeError as e:
            raise AttributeError(
                spec.py_rc3_msg
                or (f"{name} not generated for this robot .so "
                    f"(subset algorithm_list, or unsupported for this robot class)")
            ) from e

    @property
    def mujoco(self) -> "_TorchMujocoView":
        """MuJoCo-native view (``handle.mujoco.inverse_dynamics(qpos, qvel, qacc)``):
        forwards a per-call ``_convention="mujoco"`` WITHOUT mutating the shared
        ``output_convention`` default, so it is safe alongside pinocchio calls."""
        v = self._mjx_view
        if v is None:
            v = self._mjx_view = _TorchMujocoView(self)
        return v

    # ─── differentiable algorithms ───────────────────────────────────────

    def _concrete(self, key, *arrays, point=None):
        torch = _require_torch()
        _check_constants(point=point)
        if _live_gradient_input(arrays) is not None:
            raise NotImplementedError(
                f"{key} is composed on the host from several kernels under this load, as on the numpy "
                "handle, so it has no backward pass: detach the inputs or call it under torch.no_grad(). "
                "The value methods "
                "(inverse_dynamics, forward_dynamics, aba, integrator, plant_step) are autograd-aware.")
        return [None if t is None else torch.as_tensor(t).detach().cpu().numpy() for t in arrays]

    def _host_result(self, value, like):
        torch = _require_torch()
        return torch.as_tensor(value, dtype=getattr(torch, self.dtype), device=like.device).contiguous()

    def _surface_array(self, value, like):
        torch = _require_torch()
        if isinstance(value, (list, tuple)) and _live_gradient_input((value,)) is not None:
            raise NotImplementedError(
                "A sequence of tensors would lose gradients. Use torch.stack to pass one tensor.")
        return torch.as_tensor(value, dtype=like.dtype, device=like.device).contiguous()

    # ─── world-fixed load: this surface's operators (see BaseDelegateMixin) ──
    def _world_q(self, q):
        torch = _require_torch()
        if not torch.is_tensor(q):
            raise TypeError("q must be a CUDA tensor in the robot .so dtype")
        return q.contiguous()

    def _world_rows(self, q, xfrc):
        return self._prep_f_ext(q, self._surface_array(xfrc, q))

    def _world_points(self, q, point):
        torch = _require_torch()
        if point is None:
            return None
        if torch.is_tensor(point):
            point = point.detach().cpu().numpy()
        table = self._point_table(point)
        if table.shape[0] not in (1, q.shape[0]):
            raise ValueError(f"point has {table.shape[0]} tables for a batch of {q.shape[0]}")
        table = torch.as_tensor(table, dtype=q.dtype, device=q.device)
        return table.expand(q.shape[0], table.shape[1]).contiguous()

    def _world_op(self, name):
        try:
            return getattr(self._ops, name)
        except AttributeError as exc:
            raise NotImplementedError(
                f"{name} is not in this robot's library: a world-fixed load "
                "(wrench_convention='mujoco_world_com') needs 'inverse_dynamics' in the "
                "algorithm_list ('integrator' too for a multistage step), no polynomial joint "
                "coupling, and a build by this version of grid_rbd; rebuild it with "
                "register_robot(..., force_rebuild=True).") from exc

    def _world_form(self, name, q, rows, points, *, stamp=None, stamp_out=None):
        """One world-form kernel. ``stamp`` is the model-version stamp of a forward
        whose backward launches this kernel (checked, ``stamp_expect``);
        ``stamp_out`` receives the version of a Jacobian that is itself a forward."""
        nv, nb = self.num_vel, int(self.num_bodies)
        batch = q.shape[0]
        q = q.detach().contiguous()
        if name == "world_wrench_jacobian":
            return self._world_op(name)(q, points, stamp_out=stamp_out, stamp_expect=stamp).reshape(
                batch, 6 * nb, nv).transpose(1, 2)
        if name == "world_wrench_gradient":
            raw = self._world_op(name)(q, rows.detach().contiguous(), points, stamp_expect=stamp)
            return raw.reshape(batch, nv, nv).transpose(1, 2)
        # the kernel writes entry [k + NV*(m + NV*l)]
        raw = self._world_op(name)(q, rows.detach().contiguous(), points)
        return raw.reshape(batch, nv, nv, nv).transpose(1, 3)

    def _world_convert(self, q, rows, *, stamp=None):
        return self._world_op("xfrc_to_link_wrench")(q.detach().contiguous(), rows.detach().contiguous(),
                                                     stamp_expect=stamp)

    def _world_force_fn(self):
        """``tau_ext = G xfrc`` as one autograd Function: value on the device from the
        world-form kernel ``G``; backward ``C^T ct`` in the configuration (``C`` is the
        whole configuration derivative of the applied force) and ``G^T ct`` in the rows.
        The forward stamps the model version and the backward checks it, as every
        other differentiable operator does."""
        fn = getattr(self, "_world_force_cache", None)
        if fn is not None:
            return fn
        torch = _require_torch()
        from .._vjp_common import _configuration_cotangent, _contract
        handle, nq, nv = self, self.num_joints, self.num_vel
        layout = self._base.configuration_layout

        class WorldForce(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, rows, points):
                stamp = torch.zeros(1, dtype=torch.int32, device=q.device)
                jacobian = handle._world_form("world_wrench_jacobian", q, None, points, stamp_out=stamp)
                ctx.points = points
                ctx.operator_inputs = (q, rows)
                ctx.save_for_backward(q, rows, jacobian, stamp)
                return _contract(rows, jacobian.transpose(1, 2))

        def backward(ctx, ct):
            q, rows, jacobian, stamp = ctx.saved_tensors
            g = _contract(ct, handle._world_form("world_wrench_gradient", q, rows, ctx.points, stamp=stamp))
            if nq != nv:
                g = _configuration_cotangent(g, q, mjx=False, layout=layout)
            return g, _contract(ct, jacobian), None

        # The configuration gradient is ct C(q, rows); the gradient in the rows is ct G(q).
        WorldForce.backward = staticmethod(_first_order_only(
            "a world-fixed load (wrench_convention='mujoco_world_com')", backward,
            lambda ctx: (list(ctx.operator_inputs), [ctx.operator_inputs[0]], [])))

        self._world_force_cache = WorldForce
        return WorldForce

    def _world_force_pin(self, q, rows, points):
        return self._world_force_fn().apply(q, rows, points)

    def _world_step_multistage(self, key, q, qd, u, dt, name, gravity, rows, points):
        if points is not None or _live_gradient_input((q, qd, u, rows)) is not None:
            # the stage-wise kernel converts at the baked points and has no backward
            # pass: take the same recurrence from this surface's operators
            return self._world_step_composed(key, q, qd, u, dt, name, gravity, rows, points)
        return self._world_op("integrator_world_wrench")(
            q.contiguous(), qd.contiguous(), u.contiguous(), rows.contiguous(), float(dt),
            _integrator_code(name), float(gravity))

    def _prep_f_ext(self, q, f_ext):
        if f_ext is None:
            return None
        torch = _require_torch()
        return _external_force_rows(f_ext, self.num_bodies, q.shape, torch.broadcast_to).contiguous()

    def inverse_dynamics(self, q, qd, qdd=None, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None,
                         _convention=None):
        """Inverse dynamics (RNEA) τ = M·qdd + h − g, returned (B, NV). Autograd-aware wrt (q, qd, qdd, f_ext).

        ``q`` is ``(B, NQ)``; ``qd`` and the optional ``qdd`` are ``(B, NV)`` (tangent
        width, as in Pinocchio and MuJoCo). CUDA tensors in the .so dtype. With
        ``qdd=None`` (default) returns the bias c = h − g; a nonzero ``qdd`` adds
        the M·qdd inertial term (USE_QDD overload). The autograd backward threads
        the saved qdd through, so the q/qd Jacobian includes ∂(M·qdd)/∂q for a
        nonzero-qdd call. ``∂τ/∂qdd = M(q)`` comes from the ``crba`` kernel in the
        convention of the call (an omitted ``qdd`` is a constant zero) and
        ``∂τ/∂f_ext = -Jᵀ`` for a link-frame load from the world-form kernels. The
        backward launches only the kernels of the inputs that require a gradient
        and raises, naming the kernel, when the build lacks one.

        ``f_ext`` (optional): per-body external forces, a CUDA tensor in the
        handle dtype, ``(B, num_bodies, 6)`` or ``(B, 6*num_bodies)``, body-major,
        each ``[angular; linear]`` in the body's local frame (subtracted from the
        per-body force; matches the numpy handle and
        ``RBDReference.inverse_dynamics(..., f_ext=...)``). One load, given
        without the batch dimension or with a batch of one, is broadcast to
        every sample.

        With ``output_convention="mujoco"`` (floating base) inputs/outputs are
        MuJoCo-convention and the autograd VJP uses the mjx-convention Jacobian.

        ``wrench_convention`` (keyword-only; MuJoCo interfaces, i.e. ``handle.mujoco`` or
        ``output_convention="mujoco"``): ``"mujoco_world_com"`` (the default there) reads
        ``f_ext`` as MuJoCo ``xfrc_applied`` rows, per body ``[force; torque]``,
        world-aligned at the body centre of mass and held fixed in the world;
        ``"grid_link_origin"`` is the link-frame layout above. ``point`` (keyword-only)
        replaces the baked centres of mass by one link-frame point per body. A
        world-fixed load is applied on the device through its generalized force
        ``tau_ext = G(q) xfrc`` (:py:meth:`world_wrench_jacobian`), so the call traces
        and differentiates to first order with the load held fixed in the world, in
        ``q``, ``qd`` and the load itself. A floating base needs the MuJoCo kernel twins."""
        _check_constants(gravity=gravity, point=point)
        if self._world_load("inverse_dynamics", f_ext, wrench_convention, _convention, point):
            return self._world_value("inverse_dynamics", (q, qd, qdd), gravity, f_ext, point, _convention)
        f_ext = self._prep_f_ext(q, f_ext)
        self._refuse_mjx_f_ext("inverse_dynamics", f_ext, _convention)
        return self._fns_for(_convention)["inverse_dynamics"].apply(
            q, qd, float(gravity), qdd, f_ext)

    def forward_dynamics(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None,
                         _convention=None):
        """qdd = M⁻¹(τ − c), returned (B, NV); ``qd``/``u`` are (B, NV). Autograd-aware wrt (q, qd, u, f_ext).

        ``f_ext`` (optional): per-body external forces ``(B, 6*num_bodies)``
        CUDA float32 (see :py:meth:`inverse_dynamics`).

        With ``output_convention="mujoco"`` (floating base) inputs/outputs are
        MuJoCo-convention and the autograd VJP uses the mjx-convention Jacobian.

        ``wrench_convention``: layout of ``f_ext`` on the MuJoCo interfaces, as in
        :py:meth:`inverse_dynamics` (world-fixed ``xfrc_applied`` rows by default there)."""
        _check_constants(gravity=gravity, point=point)
        if self._world_load("forward_dynamics", f_ext, wrench_convention, _convention, point):
            return self._world_value("forward_dynamics", (q, qd, u), gravity, f_ext, point, _convention)
        f_ext = self._prep_f_ext(q, f_ext)
        self._refuse_mjx_f_ext("forward_dynamics", f_ext, _convention)
        return self._fns_for(_convention)["fd"].apply(q, qd, u, float(gravity), f_ext)

    def aba(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """qdd via ABA, returned (B, NV); ``qd``/``u`` are (B, NV). Autograd-aware wrt (q, qd, u, f_ext).

        ``f_ext`` (optional): per-body external forces ``(B, 6*num_bodies)``
        CUDA float32 (see :py:meth:`inverse_dynamics`).

        With ``output_convention="mujoco"`` (floating base) inputs/outputs are
        MuJoCo-convention.

        ``wrench_convention``: layout of ``f_ext`` on the MuJoCo interfaces, as in
        :py:meth:`inverse_dynamics` (world-fixed ``xfrc_applied`` rows by default there)."""
        _check_constants(gravity=gravity, point=point)
        if self._world_load("aba", f_ext, wrench_convention, _convention, point):
            return self._world_value("aba", (q, qd, u), gravity, f_ext, point, _convention)
        f_ext = self._prep_f_ext(q, f_ext)
        self._refuse_mjx_f_ext("aba", f_ext, _convention)
        return self._fns_for(_convention)["aba"].apply(q, qd, u, float(gravity), f_ext)

    def inverse_dynamics_wrt_params(self, q, qd, params, *, gravity: float = -9.81, f_ext=None, wrench_convention=None,
                                    _convention=None):
        """Inverse-dynamics bias c = ID(q, qd, qdd=0) (B, NV), differentiable wrt
        the per-link inertial parameters ``params`` (π) AND ``q``/``qd``.

        ``params``: (B, 10*num_bodies) — per-link [m, m*c(3), I_O(6)] in the
        parser's origin-frame basis (same as ``inverse_dynamics_regressor`` Y and
        ``RBDReference._regressor``). The FORWARD value is independent of
        ``params`` (the compiled ``.so`` carries the baked-in inertia); the op
        exists so ``torch.autograd`` flows the analytic ``∂c/∂π = Y(q,qd,qdd=0)``
        (regressor) to ``params`` — the outer-loop system-ID gradient.
        ``q``/``qd`` gradients are unchanged. Mirrors the JAX
        ``inverse_dynamics_wrt_params`` custom_vjp.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention, the value is :py:meth:`inverse_dynamics` at zero MuJoCo
        acceleration and every gradient is in MuJoCo coordinates. A load is not
        accepted there."""
        _check_constants(gravity=gravity)
        convention = self._resolve_convention(_convention)
        self._refuse_world_wrench("inverse_dynamics_wrt_params", f_ext, wrench_convention, convention)
        params = _batch_params(params, q, self.num_bodies)
        _check_params_shape("inverse_dynamics_wrt_params", q.shape, getattr(params, "shape", ()), self.num_bodies)
        f_ext = self._prep_f_ext(q, f_ext)
        self._refuse_mjx_f_ext("inverse_dynamics", f_ext, convention)
        return self._fns_for(convention)["id_wrt_params"].apply(q, qd, params, float(gravity), f_ext)

    def forward_dynamics_wrt_params(self, q, qd, u, params, *, gravity: float = -9.81, f_ext=None, wrench_convention=None,
                                    _convention=None):
        """Forward dynamics qdd = FD(q, qd, u) (B, NV), differentiable wrt the
        per-link inertial parameters ``params`` (π) AND ``q``/``qd``/``u``.

        ``params``: (B, 10*num_bodies) — see :py:meth:`inverse_dynamics_wrt_params`.
        The forward value is independent of ``params`` (baked-in inertia); the VJP
        flows the analytic ``∂qdd/∂π = -M⁻¹·Y`` (the
        ``forward_dynamics_parameter_gradient`` kernel) to ``params``.
        ``q``/``qd``/``u`` gradients are unchanged. Mirrors the JAX
        ``forward_dynamics_wrt_params`` custom_vjp.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``u`` are
        MuJoCo-convention, the value is :py:meth:`forward_dynamics` there and every
        gradient is in MuJoCo coordinates. A load is not accepted there."""
        _check_constants(gravity=gravity)
        convention = self._resolve_convention(_convention)
        self._refuse_world_wrench("forward_dynamics_wrt_params", f_ext, wrench_convention, convention)
        params = _batch_params(params, q, self.num_bodies)
        _check_params_shape("forward_dynamics_wrt_params", q.shape, getattr(params, "shape", ()), self.num_bodies)
        f_ext = self._prep_f_ext(q, f_ext)
        self._refuse_mjx_f_ext("forward_dynamics", f_ext, convention)
        return self._fns_for(convention)["fd_wrt_params"].apply(q, qd, u, params, float(gravity), f_ext)

    def integrator(self, q, qd, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81,
                   f_ext=None, wrench_convention=None, point=None, _convention=None):
        """x_{k+1} (B, NP+NV). Autograd-aware wrt (q, qd, u), and wrt a link-frame
        ``f_ext`` for the schemes that evaluate the dynamics once (``euler``,
        ``semi_implicit_euler``, ``constant_acceleration``); a multistage scheme
        raises when that cotangent is requested.

        With ``output_convention="mujoco"`` (floating base) inputs/outputs are
        MuJoCo-convention (global-additive base retract + reframed base velocity).

        ``wrench_convention``: layout of ``f_ext`` on the MuJoCo interfaces, as in
        :py:meth:`inverse_dynamics`. A world-fixed load is converted again at every
        stage configuration, on the device, and the step is differentiable to first
        order with the load held fixed in the world (a multistage scheme on scalar
        joints only)."""
        _check_constants(dt=dt, gravity=gravity, point=point)
        if self._world_load("integrator", f_ext, wrench_convention, _convention, point):
            return self._world_step("integrator", q, qd, u, dt, integrator_type, gravity, f_ext, point, _convention)
        self._refuse_mjx_f_ext("integrator", f_ext, _convention)
        it = _integrator_code(integrator_type)
        return self._fns_for(_convention)["integrator"].apply(
            q, qd, u, float(dt), it, float(gravity), self._prep_f_ext(q, f_ext))

    # ─── forward-only algorithms (raw kernel ops; reshapes mirror _handle) ──

    def minv(self, q, *, _convention=None):
        """Minv(q) (B, NV, NV), symmetrized (the pin kernel writes the UPPER triangle, lower zero).

        Tangent-space (pinocchio) inverse mass matrix. FIXED base: NV == NJ
        (shape unchanged); FLOATING base: NV < NJ.

        With ``output_convention="mujoco"`` (floating base) the returned Minv is the
        mjx-frame inverse mass matrix (G^-T Minv G^-1); the ``minv_mujoco`` kernel
        writes it FULL DENSE so no host symmetrize is applied."""
        import torch
        conv = self._resolve_convention(_convention)
        nv = self.num_vel
        raw = self._op(conv, "minv")(q)
        # "minv" in the shared out-layout module: pin = UPPER-triangle
        # symmetrize, mjx twin = full dense pass-through.
        return self._shape_out("minv", raw, mjx=self._mjx_active(conv))

    def crba(self, q, *, _convention=None):
        """Mass matrix M(q) (B, NV, NV), tangent-space (pinocchio) convention.
        FIXED base: NV == NJ (unchanged); FLOATING base: NV < NJ.

        With ``output_convention="mujoco"`` (floating base) the returned M is the
        mjx-frame mass matrix (G M G^T congruence, written full dense)."""
        return self._shape_out("crba", self._op(_convention, "crba")(q))

    # ─── centroidal / energy / kinematics value methods (numpy-handle parity) ──
    #
    # Mirror the numpy RobotHandle's centroidal / energy / regressor / frame
    # methods exactly (same torch op names, same gravity/int args, shared
    # out-layout module). Forward-only (no autograd). Every method calls `_op`;
    # missing-op behavior (subset "not built" vs the actionable "not generated
    # for this robot" advice) is chosen by ABI_SPECS[name].gate_form — the same
    # field that gates the C emit.

    def generalized_gravity(self, q, *, gravity: float = -9.81, _convention=None):
        """Generalized gravity torque g(q) = RNEA(q, 0, 0). Returns (B, NV).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned g is in the mjx frame (base rows rotated in-kernel)."""
        return self._op(_convention, "generalized_gravity")(q, float(gravity))

    def nonlinear_effects(self, q, qd, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Nonlinear (bias) effects c(q,qd) = RNEA(q, qd, 0). Returns (B, NV).
        Forward only: ``inverse_dynamics(q, qd)`` returns the same bias and is
        differentiable. Under a world-fixed load, with grad mode enabled, a ``q``
        or ``qd`` that requires a gradient raises, because the result would carry
        the gradient of the applied force alone; under ``torch.no_grad()`` the
        value is returned.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention and the returned bias matches MuJoCo's ``qfrc_bias``."""
        _check_constants(gravity=gravity, point=point)
        if self._world_load("nonlinear_effects", f_ext, wrench_convention, _convention, point):
            if _live_gradient_input((q, qd)) is not None:
                # The bias kernel has no backward pass and the applied force has one:
                # their difference would carry the force term of the gradient alone.
                raise NotImplementedError(
                    "nonlinear_effects has no backward pass in q or qd. inverse_dynamics(q, qd) returns "
                    "the same bias and is differentiable; to differentiate in the load alone, detach q "
                    "and qd. To take the value alone, call it under torch.no_grad().")
            return self._world_value("nonlinear_effects", (q, qd), gravity, f_ext, point, _convention)
        _refuse_gradient("nonlinear_effects", TorchRobotHandle.nonlinear_effects, (q, qd), {"f_ext": f_ext})
        self._refuse_mjx_f_ext("nonlinear_effects", f_ext, _convention)
        return self._op(_convention, "nonlinear_effects")(q, qd, float(gravity), self._prep_f_ext(q, f_ext))

    def energy(self, q, qd, *, gravity: float = -9.81, _convention=None):
        """Kinetic / potential / mechanical energy. Returns (B, 3) = [KE, PE, KE+PE].

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention; the energies are frame-INVARIANT (inputs converted in-kernel)."""
        return self._direct_call(
            "energy", _convention, q, qd, gravity=gravity)

    def com(self, q, *, _convention=None):
        """Center-of-mass world position p_com and CoM Jacobian J_com.

        Returns ``(p_com, J_com)`` where ``p_com`` is ``(B, 3)`` and ``J_com`` is
        ``(B, 3, NV)``. The op returns one flat ``(B, 3 + 3*NV)`` buffer
        ``[p_com(3); J_com(3 x NV col-major)]`` (split mirrors the numpy handle).

        With ``output_convention="mujoco"`` (floating base) ``p_com`` is invariant
        and the ``J_com`` columns are reframed (computed in-kernel)."""
        return self._direct_call(
            "com", _convention, q, shape_output=True)

    def ccrba(self, q, qd, *, _convention=None):
        """Centroidal momentum matrix A (6 x NV) and momentum h = A·qd (6,).

        Returns ``(A, h)`` where ``A`` is ``(B, 6, NV)`` and ``h`` is ``(B, 6)``.
        The op returns one flat ``(B, 6*NV + 6)`` buffer ``[A(6 x NV col-major); h(6)]``.

        With ``output_convention="mujoco"`` (floating base) ``h`` is invariant and
        the ``A`` columns are reframed (computed in-kernel)."""
        return self._direct_call(
            "ccrba", _convention, q, qd, shape_output=True)

    def dccrba(self, q, *, _convention=None):
        """dCCRBA tensor ∂A/∂q, shape ``(B, 6, NV, NV)`` indexed
        ``[:, :, k, i] = ∂A[:, k]/∂q_i`` (Pinocchio centroidal convention).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned tensor is the dA/dq of the mjx CMM (same layout)."""
        return self._direct_call(
            "dccrba", _convention, q, shape_output=True)

    def cmm_time_variation(self, q, qd, *, _convention=None):
        """Centroidal-momentum-matrix time variation Ȧ = dA(q(t))/dt, shape
        ``(B, 6, NV)`` = ``Σ_i (∂A/∂q_i)·qd_i``.

        On a floating base the MuJoCo interface returns ``Ȧ G⁻¹``, omitting
        the rate of the coordinate transform. For the full time derivative
        of ``ccrba``, contract the last axis of ``dccrba`` with ``qvel``."""
        return self._direct_call(
            "cmm_time_variation", _convention, q, qd, shape_output=True)

    def coriolis_matrix(self, q, qd, *, _convention=None):
        """Coriolis matrix C(q, qd), shape ``(B, NV, NV)``, row-major.

        In standard coordinates ``C·qd + g(q) = nonlinear_effects(q, qd)``.
        On a floating base the MuJoCo interface returns ``G C Gᵀ``, omitting
        the rate of the coordinate transform. When the base turns, call
        ``nonlinear_effects`` directly for the bias."""
        return self._direct_call(
            "coriolis_matrix", _convention, q, qd, shape_output=True)

    def kinetic_energy_regressor(self, q, qd, *, _convention=None):
        """Kinetic-energy regressor y_KE, length ``10*num_bodies``, with
        ``KE = y_KE · π + 0.5 * sum(armature * qd**2)``. The regressor
        excludes the separate armature term.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention; the regressor is frame-INVARIANT (inputs converted in-kernel)."""
        return self._direct_call(
            "kinetic_energy_regressor", _convention, q, qd)

    def potential_energy_regressor(self, q, *, gravity: float = -9.81, _convention=None):
        """Potential-energy regressor y_PE, length ``10*num_bodies``, with
        ``PE = y_PE · π`` (PE uses ``gravity``). Returns ``(B, 10*num_bodies)``.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        the regressor is frame-INVARIANT (input converted in-kernel)."""
        return self._direct_call(
            "potential_energy_regressor", _convention, q, gravity=gravity)

    def frame_jacobian(self, q, *, target_jid=None, reference_frame=None, _convention=None):
        """Geometric Jacobian (6 x NV, ``[linear; angular]``) of a frame.
        Returns ``(B, 6, NV)``.

        ``target_jid`` selects the frame's joint id (default: the leaf
        end-effector joint baked at codegen time). ``reference_frame`` is
        ``'LOCAL'`` (0), ``'WORLD'`` (1), or ``'LOCAL_WORLD_ALIGNED'`` (2, the
        default), or the equivalent int — passed as int op args.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned Jacobian is column-reframed ``J G⁻¹`` (mjx frame)."""
        return self._direct_call(
            "frame_jacobian", _convention, q, frame=(target_jid, reference_frame), shape_output=True)

    def frame_jacobian_dot(self, q, qd, *, target_jid=None, reference_frame=None, _convention=None):
        """Time derivative Jdot of :py:meth:`frame_jacobian` along v = qd
        (6 x NV, ``[linear; angular]``). Returns ``(B, 6, NV)``.

        ``target_jid`` / ``reference_frame`` are runtime int op args (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``); see :py:meth:`frame_jacobian`.

        On a floating base the MuJoCo interface returns ``J̇ G⁻¹``, omitting
        the rate of the coordinate transform. When the base turns, use
        ``frame_acceleration`` directly for acceleration."""
        return self._direct_call(
            "frame_jacobian_dot", _convention, q, qd, frame=(target_jid, reference_frame), shape_output=True)

    def frame_velocity(self, q, qd, *, target_jid=None, reference_frame=None, _convention=None):
        """Frame twist ``v = J(q) qd`` (``[linear; angular]``) in the chosen
        reference frame. Returns ``(B, 6)``.

        ``target_jid`` / ``reference_frame`` are runtime int op args (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``); see :py:meth:`frame_jacobian`.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention inputs; the twist is a frame quantity, so it is not
        reframed."""
        return self._direct_call(
            "frame_velocity", _convention, q, qd, frame=(target_jid, reference_frame), shape_output=True)

    def frame_acceleration(self, q, qd, qdd, *, target_jid=None, reference_frame=None, _convention=None):
        """Frame acceleration ``a = J(q) qdd + Jdot(q, qd) qd`` (``[linear;
        angular]``), the time derivative of the twist measured in the chosen
        reference frame (classical acceleration in ``LOCAL_WORLD_ALIGNED``).
        Returns ``(B, 6)``. ``qdd`` is required.

        ``target_jid`` / ``reference_frame`` are runtime int op args (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``); see :py:meth:`frame_jacobian`.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``qdd``
        are MuJoCo-convention inputs; the acceleration is not reframed."""
        return self._direct_call(
            "frame_acceleration", _convention, q, qd, qdd, frame=(target_jid, reference_frame), shape_output=True)

    def frame_velocity_gradient(self, q, qd, *, target_jid=None, reference_frame=None, _convention=None):
        """``[dv/dq | dv/dqd]`` of :py:meth:`frame_velocity` as ``(B, 6, 2*NV)``
        (the second block is the frame Jacobian), in the local tangent chart;
        forward only. See the NumPy handle for the frame conventions.

        ``target_jid`` / ``reference_frame`` are runtime int op args (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``)."""
        return self._direct_call(
            "frame_velocity_gradient", _convention, q, qd, frame=(target_jid, reference_frame), shape_output=True)

    def frame_acceleration_gradient(self, q, qd, qdd, *, target_jid=None, reference_frame=None, _convention=None):
        """``[da/dq | da/dqd | da/dqdd]`` of :py:meth:`frame_acceleration` as
        ``(B, 6, 3*NV)`` (the last block is the frame Jacobian), in the local
        tangent chart; forward only. ``qdd`` is required.

        ``target_jid`` / ``reference_frame`` are runtime int op args (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``)."""
        return self._direct_call(
            "frame_acceleration_gradient", _convention, q, qd, qdd, frame=(target_jid, reference_frame), shape_output=True)

    def osc_inertia(self, q, *, _convention=None):
        """Operational-space (task) inertia Lambda = (J·M⁻¹·Jᵀ)⁻¹ (6 x 6) for
        the leaf-EE frame (LWA). Returns ``(B, 6, 6)``.

        With ``output_convention="mujoco"`` the MuJoCo ``q`` is reordered before the
        kinematics build (Lambda is otherwise frame-INVARIANT).

        Near singular poses, float32 rounding can amplify inversion errors.
        See the known limits on the CUDA support page.
        """
        return self._direct_call(
            "osc_inertia", _convention, q, shape_output=True)

    def end_effector_pose(self, q, *, _convention=None):
        """EE pose [xyz, rpy] per EE (B, 6*NUM_EES). Differentiable w.r.t. ``q``
        (backward = the analytic EE-pose Jacobian; on a floating base the q
        cotangent is pulled back to the ``[pos, quat, joints]`` layout).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention."""
        return self._fns_for(_convention)["ee_pose"].apply(q)

    def end_effector_pose_gradient(self, q, *, _convention=None):
        """EE pose Jacobian d/dv (B, 6*NEE, NV), pinocchio tangent convention.
        On a floating base the first six columns are the base velocity
        ``[v; omega]`` (linear 0:3, angular 3:6), the order of ``qd``.

        With ``output_convention="mujoco"`` (floating base) the base-velocity
        Jacobian columns are reframed to the mjx free-joint tangent (J·G^-1)."""
        nee, nv = self.num_ees, self.num_vel
        raw = self._op(_convention, "end_effector_pose_gradient")(q)
        return self._shape_out("end_effector_pose_gradient", raw)

    def end_effector_pose_hessian(self, q, *, _convention=None):
        """EE pose Hessian d²/dv² (B, 6*NEE, NV, NV).

        With ``output_convention="mujoco"`` (floating base) the base-tangent indices
        are reframed to the mjx free-joint convention."""
        nee, nv = self.num_ees, self.num_vel
        return self._shape_out("end_effector_pose_hessian", self._op(_convention, "end_effector_pose_hessian")(q))

    def end_effector_pose_runtime(self, q, ee_joint_names=None, ee_offsets=None,
                                  *, _convention=None):
        """Runtime-target multi-EE pose ``[xyz; rpy]`` at an offset point.

        Mirrors :py:meth:`grid_rbd.RobotHandle.end_effector_pose_runtime`:
        ``ee_joint_names`` (None => all leaf joints, or a str / list of joint
        names) selects the EE frames; ``ee_offsets`` (None => frame origin, or one
        ``[x,y,z]`` / ``[x,y,z,1]`` per EE) shifts the measurement point. The
        single-target op is looped over the resolved jid list and stacked.

        Returns ``(B, NUM_EE, 6)``. Forward-only (no autograd).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        the world pose VALUE is frame-invariant."""
        import torch
        jids = self._base._resolve_ee_jids(ee_joint_names)
        offsets = self._base._normalize_ee_offsets(ee_offsets, len(jids))
        op = self._op(_convention, "end_effector_pose_runtime")
        per_ee = []
        for jid, off in zip(jids, offsets):
            # off is the 16-float col-major X_tool from _normalize_ee_offsets;
            # the op wants ALL 16 (translation lives at [12..14], not [0..2]).
            off_t = torch.as_tensor(off, dtype=q.dtype, device=q.device).reshape(-1).contiguous()
            per_ee.append(op(q, int(jid), off_t))  # (B, 6)
        return torch.stack(per_ee, dim=1)  # (B, NUM_EE, 6)

    def end_effector_pose_gradient_runtime(self, q, ee_joint_names=None, ee_offsets=None,
                                           *, _convention=None):
        """Runtime-target multi-EE pose gradient ``d[xyz; rpy]/dv`` (6 x NV) at an
        offset point. Same ``ee_joint_names`` / ``ee_offsets`` semantics as
        :py:meth:`end_effector_pose_runtime`; mirrors
        :py:meth:`grid_rbd.RobotHandle.end_effector_pose_gradient_runtime`.

        The kernel writes column-major ``(B, 6*NV)`` per target; we reshape
        ``(B, NV, 6)`` then transpose to ``(B, 6, NV)`` and stack.

        Returns ``(B, NUM_EE, 6, NV)``. Forward-only (no autograd).

        With ``output_convention="mujoco"`` (floating base) the base-linear columns
        are reframed by R^T in-kernel (column-reframe class)."""
        import torch
        nv = self.num_vel
        jids = self._base._resolve_ee_jids(ee_joint_names)
        offsets = self._base._normalize_ee_offsets(ee_offsets, len(jids))
        op = self._op(_convention, "end_effector_pose_gradient_runtime")
        per_ee = []
        for jid, off in zip(jids, offsets):
            off_t = torch.as_tensor(off, dtype=q.dtype, device=q.device).reshape(-1).contiguous()
            raw = op(q, int(jid), off_t)  # (B, 6*NV) col-major
            per_ee.append(self._shape_out("end_effector_pose_gradient_runtime", raw))
        return torch.stack(per_ee, dim=1)  # (B, NUM_EE, 6, NV)

    def inverse_dynamics_gradient(self, q, qd, qdd=None, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None,
                                  _convention=None):
        """∂c/∂(q,qd) (B, NV, 2*NV) = [dc_dq | dc_dqd], tangent-space (pinocchio)
        convention. FIXED base: NV == NJ (unchanged); FLOATING base: NV < NJ.

        ``qdd`` (optional): joint acceleration ``(B, NV)``. With ``qdd=None``
        (default) this is the bias gradient ∂(h−g)/∂(q,qd); a nonzero ``qdd``
        adds ∂(M·qdd)/∂q (USE_QDD overload).

        ``f_ext`` (optional): per-body external forces ``(B, 6*num_bodies)``;
        the coefficients multiplying the load depend on the configuration,
        so even a constant wrench can change this Jacobian.

        With ``output_convention="mujoco"`` (floating base) the gradient is the
        mjx-convention Jacobian (rows base-rotated, columns base-reframed).

        ``wrench_convention``: layout of ``f_ext`` on the MuJoCo interfaces. Under the
        default ``"mujoco_world_com"`` there the load is held fixed in the world and the
        result is the numpy handle's world-fixed gradient, composed on the host on
        concrete inputs on both bases (a traced or gradient-carrying call raises).
        ``point`` moves the point of application."""
        if self._world_load("inverse_dynamics_gradient", f_ext, wrench_convention, _convention, point):
            return self._world_delegate(
                "inverse_dynamics_gradient", (q, qd) if qdd is None else (q, qd, qdd), f_ext,
                lambda *a: self._base.inverse_dynamics_gradient(*a[:-1], gravity=gravity, f_ext=a[-1],
                                            wrench_convention="mujoco_world_com", point=point, _convention="mujoco"))
        f_ext = self._prep_f_ext(q, f_ext)
        self._refuse_mjx_f_ext("inverse_dynamics_gradient", f_ext, _convention)
        nv = self.num_vel
        raw = self._op(_convention, "inverse_dynamics_gradient")(q, qd, float(gravity), qdd, f_ext)
        return self._shape_out("inverse_dynamics_gradient", raw)

    def forward_dynamics_gradient(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None,
                                  _convention=None):
        """∂qdd/∂(q,qd) (B, NV, 2*NV), tangent-space (pinocchio) convention.
        FIXED base: NV == NJ (unchanged); FLOATING base: NV < NJ.

        ``f_ext`` (optional): per-body external forces ``(B, 6*num_bodies)``;
        the coefficients multiplying the load depend on the configuration,
        so even a constant wrench can change this Jacobian.

        With ``output_convention="mujoco"`` (floating base) the gradient is the
        mjx-convention Jacobian.

        ``wrench_convention``: layout of ``f_ext`` on the MuJoCo interfaces, as in
        :py:meth:`inverse_dynamics_gradient`.

        On lightly loaded floating robots, float32 rounding can exceed
        the gradient error bound. See the CUDA support page's known limits.
        """
        if self._world_load("forward_dynamics_gradient", f_ext, wrench_convention, _convention, point):
            return self._world_delegate(
                "forward_dynamics_gradient", (q, qd, u), f_ext,
                lambda *a: self._base.forward_dynamics_gradient(*a[:-1], gravity=gravity, f_ext=a[-1],
                                            wrench_convention="mujoco_world_com", point=point, _convention="mujoco"))
        f_ext = self._prep_f_ext(q, f_ext)
        self._refuse_mjx_f_ext("forward_dynamics_gradient", f_ext, _convention)
        nv = self.num_vel
        raw = self._op(_convention, "forward_dynamics_gradient")(q, qd, u, float(gravity), f_ext)
        return self._shape_out("forward_dynamics_gradient", raw)

    def inverse_dynamics_regressor(self, q, qd, qdd=None, *, gravity: float = -9.81,
                                   _convention=None):
        """Joint-torque regressor Y with τ = Y·π (∂τ/∂π). Returns
        (B, NV, 10*num_bodies), row-major (NV, 10*NB) per sample. ``qdd=None`` ⇒
        zeros (the bias regressor used by :py:meth:`inverse_dynamics_wrt_params`).
        Per-link basis [m, m*c(3), I_O(6)].

        With ``output_convention="mujoco"`` (floating base) the base-linear rows are
        rotated to the mjx frame (same covector transform as the τ value)."""
        import torch
        nv, npar = self.num_vel, 10 * self.num_bodies
        if qdd is None:
            qd = torch.as_tensor(qd)
            qdd = torch.zeros_like(qd)
        return self._op(_convention, "inverse_dynamics_regressor")(
            q, qd, qdd, float(gravity)).reshape(-1, nv, npar)

    def forward_dynamics_parameter_gradient(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None,
                                            _convention=None):
        """FD inertial-parameter gradient ∂qdd/∂π = -M⁻¹·Y. Returns
        (B, NV, 10*num_bodies), row-major (NV, 10*NB) per sample.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``u`` are
        MuJoCo-convention and the rows are those of ``qacc``: the base-linear rows
        are in the world frame. A load is not accepted there."""
        convention = self._resolve_convention(_convention)
        self._refuse_world_wrench("forward_dynamics_parameter_gradient", f_ext, wrench_convention, convention)
        if self._mjx_active(convention):
            self._refuse_mjx_f_ext("forward_dynamics", f_ext, convention)
            return self._parameter_gradient_mujoco(q, qd, u, gravity, convention)
        op = _resolve_core_op(self._ops, "forward_dynamics_parameter_gradient")
        return self._shape_out("forward_dynamics_parameter_gradient",
                               op(q, qd, u, float(gravity), self._prep_f_ext(q, f_ext)))

    def armature_regressor(self, qdd):
        """Compact diag(qdd) S on the input device; differentiable in qdd."""
        import torch
        if qdd.ndim < 1 or qdd.shape[-1] != self.num_vel:
            raise ValueError("qdd must have final dimension num_vel")
        selection = torch.eye(self.num_vel, dtype=qdd.dtype, device=qdd.device)[:, list(self.armature_slots)]
        return qdd[..., :, None] * selection

    def forward_dynamics_armature_gradient(self, q, qd, u, *, gravity=-9.81, f_ext=None, wrench_convention=None):
        """Explicit pin-frame dqdd/dalpha, (B,nv,n_a), one admitted model version.

        Higher derivatives through this explicit sensitivity are not provided.
        """
        self._refuse_world_wrench("forward_dynamics_armature_gradient", f_ext, wrench_convention, None)
        f_ext = self._prep_f_ext(q, f_ext)
        if self._mjx_active(None):
            raise NotImplementedError("armature sensitivity requires pinocchio convention")
        flat = _resolve_core_op(self._ops, "forward_dynamics_armature_gradient")(q, qd, u, float(gravity), f_ext)
        return flat.reshape(flat.shape[0], self.num_vel, self.num_armature_params)

    def idsva_so(self, q, qd, qdd=None, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Second-order ID at joint acceleration ``qdd``. Returns a
        :class:`grid_rbd.SecondOrderID` NamedTuple of 4 tensors each
        (B, NV, NV, NV) (a plain tuple — positional unpacking / indexing work).

        ``qdd=None`` ⇒ zero acceleration (explicit zeros are passed so the
        result never depends on a stale device buffer from a prior call).

        With ``output_convention="mujoco"`` (floating base) all four tensors are in
        the mjx convention (the kernel transforms every slab)."""
        if self._world_load("idsva_so", f_ext, wrench_convention, _convention, point):
            return self._world_delegate(
                "idsva_so", (q, qd) if qdd is None else (q, qd, qdd), f_ext,
                lambda *a: self._base.idsva_so(*a[:-1], gravity=gravity, f_ext=a[-1],
                                            wrench_convention="mujoco_world_com", point=point, _convention="mujoco"))
        import torch
        nv = self.num_vel
        if qdd is None:
            qd = torch.as_tensor(qd)
            qdd = torch.zeros_like(qd)
        self._refuse_mjx_f_ext("idsva_so", f_ext, _convention)
        flat = self._op(_convention, "idsva_so")(q, qd, qdd, float(gravity), self._prep_f_ext(q, f_ext))
        return SecondOrderID(*self._shape_out("idsva_so", flat))

    def fdsva_so(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Second-order FD. Returns a :class:`grid_rbd.SecondOrderFD` NamedTuple
        of 4 tensors each (B, NV, NV, NV) (a plain tuple, positional-compatible).

        With ``output_convention="mujoco"`` (floating base) all four tensors are in
        the mjx convention.

        In float32, accumulated rounding can exceed the second derivative error bound.
        See the known limits on the CUDA support page.
        """
        if self._world_load("fdsva_so", f_ext, wrench_convention, _convention, point):
            return self._world_delegate(
                "fdsva_so", (q, qd, u), f_ext,
                lambda *a: self._base.fdsva_so(*a[:-1], gravity=gravity, f_ext=a[-1],
                                            wrench_convention="mujoco_world_com", point=point, _convention="mujoco"))
        nv = self.num_vel
        # mjx fdsva_so LANDED: _op routes to fdsva_so_mujoco (MUJOCO_OUTPUT=true kernel;
        # epilogue recomputes Minv/qdd/dqdd_du fresh into a disjoint scratch band — the
        # §1g/§1h liveness bug is fixed).
        self._refuse_mjx_f_ext("fdsva_so", f_ext, _convention)
        flat = self._op(_convention, "fdsva_so")(q, qd, u, float(gravity), self._prep_f_ext(q, f_ext))
        return SecondOrderFD(*self._shape_out("fdsva_so", flat))

    def integrator_gradient(self, q, qd, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81,
                            f_ext=None, wrench_convention=None, point=None, _convention=None):
        """dAB (B, 2*NV, 3*NV) = [d/dq | d/dqd | d/du] tangent.

        With ``output_convention="mujoco"`` (floating base) the state-transition
        Jacobian is in the mjx convention (retract tangent + reframed velocity)."""
        if self._world_load("integrator_gradient", f_ext, wrench_convention, _convention, point):
            return self._world_delegate(
                "integrator_gradient", (q, qd, u), f_ext,
                lambda *a: self._base.integrator_gradient(*a[:-1], dt, integrator_type=integrator_type, gravity=gravity, f_ext=a[-1],
                                            wrench_convention="mujoco_world_com", point=point, _convention="mujoco"))
        self._refuse_mjx_f_ext("integrator_gradient", f_ext, _convention)
        nv = self.num_vel
        it = _integrator_code(integrator_type)
        raw = self._op(_convention, "integrator_gradient")(q, qd, u, float(dt), it, float(gravity), self._prep_f_ext(q, f_ext))
        return self._shape_out("integrator_gradient", raw)

    # ─── field-standard short aliases ────────────────────────────────────────
    # `rnea`/`fd` are the names roboticists reach for (pinocchio / frax / bard);
    # bind them to the long-named methods (aba / crba / minv already match).
    rnea = inverse_dynamics
    fd = forward_dynamics

    # ─── grid_plant surface (cost / barrier / plant-step) ────────────────────
    #
    # Mirror the numpy RobotHandle plant methods (shapes / fields / gravity /
    # integrator_type). Cost methods return (value, grad, hess); barriers return
    # (value, grad, hess_diag). value is squeezed to (B,) to match numpy.

    def quadratic_state_cost(self, x, x_des, Q, *, _convention=None):
        """1/2 sum_i Q_i (x_i - x_des_i)^2 over x=[q;qd]. Returns
        (value (B,), grad (B, NX), hess=diag(Q) (B, NX, NX)).

        With ``output_convention="mujoco"`` (floating base) ``x`` is MuJoCo-convention;
        the value is invariant, the grad base-rotates (covector) and the GN hess is
        the mjx congruence."""
        nx = self.num_joints + self.num_vel
        out, grad, hess = self._op(_convention, "quadratic_state_cost")(x, x_des, Q)
        return out[:, 0], grad, hess.reshape(-1, nx, nx)

    def quadratic_input_cost(self, u, u_des, R):
        """1/2 sum_i R_i (u_i - u_des_i)^2 over u (NV). Returns
        (value (B,), grad (B, NV), hess=diag(R) (B, NV, NV))."""
        nv = self.num_vel
        out, grad, hess = self._ops.quadratic_input_cost(u, u_des, R)
        return out[:, 0], grad, hess.reshape(-1, nv, nv)

    def joint_position_barrier(self, var, lower, upper, mu):
        """Log-barrier over NUM_POS positions. Returns
        (value (B,), grad (B, NUM_POS), hess_diag (B, NUM_POS))."""
        out, grad, hdiag = self._ops.joint_position_barrier(var, lower, upper, float(mu))
        return out[:, 0], grad, hdiag

    def joint_velocity_barrier(self, var, lower, upper, mu):
        """Log-barrier over NUM_VEL velocities. See joint_position_barrier."""
        out, grad, hdiag = self._ops.joint_velocity_barrier(var, lower, upper, float(mu))
        return out[:, 0], grad, hdiag

    def joint_torque_barrier(self, var, lower, upper, mu):
        """Log-barrier over NUM_VEL torques. See joint_position_barrier."""
        out, grad, hdiag = self._ops.joint_torque_barrier(var, lower, upper, float(mu))
        return out[:, 0], grad, hdiag

    def plant_step(self, x, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81,
                   f_ext=None, wrench_convention=None, point=None, _convention=None):
        """x_{k+1} = integrator(x_k, u_k, dt). x (B, NX); u (B, NV). Returns (B, NX).

        With ``output_convention="mujoco"`` (floating base) ``x`` is MuJoCo-convention
        and the returned next state is mjx-convention (global-additive base retract).

        ``wrench_convention``: layout of ``f_ext`` on the MuJoCo interfaces, as in
        :py:meth:`integrator`."""
        _check_constants(dt=dt, gravity=gravity, point=point)
        if self._world_load("plant_step", f_ext, wrench_convention, _convention, point):
            x = self._world_q(x)
            nq = self.num_joints
            return self._world_step("plant_step", x[..., :nq], x[..., nq:], u, dt, integrator_type, gravity,
                                    f_ext, point, _convention)
        _refuse_gradient("plant_step", TorchRobotHandle.plant_step, (x, u), {"f_ext": f_ext})
        self._refuse_mjx_f_ext("plant_step", f_ext, _convention)
        it = _integrator_code(integrator_type)
        return self._op(_convention, "plant_step")(x, u, float(dt), it, float(gravity), self._prep_f_ext(x, f_ext))

    def plant_step_gradient(self, x, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81,
                            f_ext=None, wrench_convention=None, point=None, _convention=None):
        """[A|B] = d x_{k+1}/d(x,u). x (B, NX); u (B, NV). Returns (B, 2*NV, 3*NV)
        with column blocks [d/dq | d/dqd | d/du] (tangent space).

        With ``output_convention="mujoco"`` (floating base) the state-transition
        Jacobian is in the mjx convention."""
        if self._world_load("plant_step_gradient", f_ext, wrench_convention, _convention, point):
            return self._world_delegate(
                "plant_step_gradient", (x, u), f_ext,
                lambda *a: self._base.plant_step_gradient(*a[:-1], dt, integrator_type=integrator_type, gravity=gravity, f_ext=a[-1],
                                            wrench_convention="mujoco_world_com", point=point, _convention="mujoco"))
        self._refuse_mjx_f_ext("plant_step_gradient", f_ext, _convention)
        nv = self.num_vel
        it = _integrator_code(integrator_type)
        raw = self._op(_convention, "plant_step_gradient")(x, u, float(dt), it, float(gravity), self._prep_f_ext(x, f_ext))
        # (2*NV x 3*NV) column-major per timestep → shared out-layout.
        return self._shape_out("plant_step_gradient", raw)

    def plant_step_hessian(self, x, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81,
                           f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Second-order sensitivity of the step, ``(B, 2*NV, 3*NV, 3*NV)``, with or
        without a load, for Euler and semi-implicit Euler. Computed by the numpy handle
        on concrete arrays and returned as an array of this surface: it has no
        derivative rule here, and a traced or gradient-carrying call raises.
        See :py:meth:`grid_rbd.RobotHandle.plant_step_hessian`.

        In float32, accumulated rounding can exceed the second derivative error bound.
        See the known limits on the CUDA support page.
        """
        _check_constants(dt=dt, gravity=gravity, point=point)
        return self._plant_step_hessian(x, u, dt, integrator_type, gravity, f_ext, wrench_convention, point, _convention)

    def ee_pos_cost(self, q, p_des, W, *, _convention=None):
        """End-effector position cost (EE 0). q (B, NQ); p_des/W (B, 3). Returns
        (value (B,), grad_x (B, 2*NV), GN hess_x (B, 2*NV, 2*NV)).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        value invariant, grad covector-rotated, GN hess the mjx congruence."""
        nx = 2 * self.num_vel
        out, grad, hess = self._op(_convention, "ee_pos_cost")(q, p_des, W)
        return out[:, 0], grad, hess.reshape(-1, nx, nx)

    def com_cost(self, q, p_des, W, *, _convention=None):
        """Center-of-mass tracking cost. q (B, NQ); p_des/W (B, 3). Returns
        (value (B,), grad_x (B, 2*NV), GN hess_x (B, 2*NV, 2*NV)).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        value invariant, grad covector-rotated, GN hess the mjx congruence."""
        nx = 2 * self.num_vel
        out, grad, hess = self._op(_convention, "com_cost")(q, p_des, W)
        return out[:, 0], grad, hess.reshape(-1, nx, nx)

    def momentum_cost(self, q, qd, h_des, W, *, _convention=None):
        """Centroidal-momentum tracking cost. q (B, NQ); qd (B, NV); h_des/W (B, 6).
        Returns (value (B,), grad (B, 2*NV), GN hess (B, 2*NV, 2*NV)) in tangent
        ``[dq | dv]`` order: the full Gauss-Newton derivatives of the residual
        ``A(q)·qd − h_des``, configuration and cross blocks included (built on
        ``dccrba``). An exact cost Hessian is not implied.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention; the value is invariant and the derivatives are pulled
        back through the full input-state Jacobian in-kernel."""
        nt = 2 * self.num_vel
        out, grad, hess = self._op(_convention, "momentum_cost")(q, qd, h_des, W)
        return out[:, 0], grad, hess.reshape(-1, nt, nt)

    # ─── CUDA-Graphs capture ─────────────────────────────────────────────

    def capture(self, method: str, *example_inputs, **kwargs) -> GraphCallable:
        """Capture ``method`` at the example inputs' fixed batch into a
        replayable CUDA graph. A mandatory off-graph warmup runs the >48 KB
        dynamic-smem opt-in (grid_rbd_init) before capture.

        Returns a :py:class:`GraphCallable` — call it with new inputs (same
        shapes, dtypes and devices) to ``.copy_()`` + ``.replay()``, or use ``.static_in`` /
        ``.replay()`` directly.
        """
        op = getattr(self, method)
        return GraphCallable(op, example_inputs, kwargs, handle=self)

    # ─── lifecycle ───────────────────────────────────────────────────────────


    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return (f"TorchRobotHandle(name={self.name!r}, num_joints={self.num_joints}, "
                f"num_vel={self.num_vel}, num_ees={self.num_ees}, "
                f"floating_base={self.floating_base})")


for _name in FORWARD_ONLY_METHODS.keys() - _GUARDED_IN_BODY:
    setattr(TorchRobotHandle, _name, _forward_only(_name, getattr(TorchRobotHandle, _name)))
del _name


# ─── public API ─────────────────────────────────────────────────────────────


def pinned_host_like(tensors):
    """Allocate page-locked CPU mirrors for ``tensors`` (one tensor or a tuple/list
    of them, e.g. an op's output or ``GraphCallable.static_out``). Allocate ONCE and
    reuse: ``cudaMallocHost`` is millisecond-scale, the copy into pinned memory runs
    at the PCIe rate (~17-21 GB/s here) while ``.cpu()`` on a device tensor goes
    through a pageable staged copy at ~3 GB/s for large outputs."""
    torch = _require_torch()
    if isinstance(tensors, (tuple, list)):
        mirrors = [pinned_host_like(t) for t in tensors]
        # NamedTuple outputs (SecondOrderID / SecondOrderFD) take positional fields
        return type(tensors)(*mirrors) if hasattr(tensors, "_fields") else type(tensors)(mirrors)
    return torch.empty(tuple(tensors.shape), dtype=tensors.dtype, device="cpu", pin_memory=True)


def copy_to_host(host, device_out, *, sync=True):
    """Copy ``device_out`` (tensor or tuple) into the pinned ``host`` mirrors with
    ``non_blocking=True``; ``sync=True`` synchronizes the current CUDA stream before
    returning so ``host`` is readable. Returns ``host``."""
    torch = _require_torch()
    if isinstance(device_out, (tuple, list)):
        if len(host) != len(device_out):
            raise ValueError(f"host has {len(host)} mirrors, device_out has {len(device_out)} tensors")
        for h, d in zip(host, device_out):
            h.copy_(d, non_blocking=True)
    else:
        host.copy_(device_out, non_blocking=True)
    if sync:
        torch.cuda.current_stream().synchronize()
    return host


def register_robot(
    name: str,
    urdf_path: str | None = None,
    *,
    urdf_string: str | None = None,
    floating_base: bool = False,
    planar_base: bool = False,
    ee_joint_names: list[str] | tuple[str, ...] | None = None,
    max_batch_size: int = 256,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
    cuda_arch: int | None = None,
    output_convention: str = "pinocchio",
    collision: bool = False,
    collision_res: float = 0.05,
    exclude_always_overlapping: bool = False,
    overlap_named_poses=None, overlap_margin_m: float | None = None,
    algorithm_list: list[str] | str | None = None,
    use_joint_dynamics: bool | None = None,
    runtime_joint_dynamics: bool = False,
    runtime_armature: bool = False,
    armature=None,
    runtime_inertia: bool = False,
    runtime_transform: bool = False,
    enable_tool: bool = False,
    contact_frames: list[str] | tuple[str, ...] | None = None,
    launch_config_robot: str | None = None,
    enable_mujoco_kernels: bool = True,
    assume_unit_quaternions: bool = False,
    dtype: str = "float32",
    friction_model: str = "sign",
    friction_width=None,
    cost_frames: list[str] | tuple[str, ...] | None = None,
) -> TorchRobotHandle:
    """Register a robot for the torch backend (same cache as the plain/JAX
    surfaces). Returns a :py:class:`TorchRobotHandle`.

    ``dtype="float64"`` builds/loads the fp64 .so — the torch ops then
    take and return float64 CUDA tensors (fp32 tensors are rejected by the op's
    dtype check, and vice versa for the default fp32 build).

    ``algorithm_list`` (subset build) is supported: only the requested cores + their
    transitive deps are compiled into the torch op surface; calling a method that
    was excluded raises a clean "not built into this robot .so — add to
    algorithm_list and rebuild" error. ``None`` ⇒ the full default profile."""
    _require_torch()  # fail early with install guidance if torch is missing
    base = _grid_rbd.register_robot(
        name=name, urdf_path=urdf_path, _profile_overlay="torch",
        **_grid_rbd._registration_options(locals()),
    )
    return _from_base(base, output_convention)


def _from_base(base, output_convention):
    _install_torch_device_pool(base)  # arena carved from torch's caching allocator
    cache_key, so_path = _registered_artifact(base)
    return TorchRobotHandle(base, cache_key, so_path,
                            output_convention=output_convention)


def _install_torch_device_pool(base):
    """Carve GRiD's gridData device arena out of torch's caching allocator (a
    uint8 CUDA tensor held by the shared runtime owner) instead of raw cudaMalloc —
    same framework-allocator integration as the jax surface (see
    RobotHandle.install_device_pool). Falls back to the cudaMalloc path when
    the arena is already initialized or the allocation does not fit."""
    import torch

    def _alloc(nbytes):
        buf = torch.empty(int(nbytes), dtype=torch.uint8, device="cuda")
        return buf, buf.data_ptr()

    return base.install_device_pool(_alloc)


def get_robot(name: str, cache_dir: str | Path | None = None, *,
              output_convention: str = "pinocchio",
              urdf_path: str | None = None, **register_opts) -> TorchRobotHandle:
    """Look up a previously-registered robot (same cache as grid_rbd.get_robot).
    ``output_convention`` ('pinocchio' or 'mujoco') mirrors register_robot and
    can also be set later via the handle's ``output_convention`` property."""
    _require_torch()  # fail early with install guidance if torch is missing
    base = _grid_rbd.get_robot(name, cache_dir=cache_dir, urdf_path=urdf_path,
                               output_convention=output_convention, _profile_overlay="torch",
                               **register_opts)
    return _from_base(base, output_convention)


__all__ = ["TorchRobotHandle", "GraphCallable", "register_robot", "get_robot",
           "pinned_host_like", "copy_to_host", "FORWARD_ONLY_METHODS"]
