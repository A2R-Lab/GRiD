"""grid_rbd.jax — JAX FFI integration.

Mirrors the standard grid_rbd API but returns a :py:class:`JaxRobotHandle`
whose methods are JAX-callable, `jax.jit`-compatible, and run on
JAX-managed CUDA streams.

Usage:

    import grid_rbd.jax as grid_jax
    import jax

    handle = grid_jax.register_robot(name="iiwa14", urdf_path="iiwa.urdf")

    @jax.jit
    def step(q, qd):
        return handle.inverse_dynamics(q, qd)

The underlying ``.so`` is shared with the plain ``grid_rbd.register_robot``
cache — registering the same name from both APIs uses the same compiled
library and doesn't trigger a recompile.

Surface (parity with the plain ``RobotHandle``):
  ``inverse_dynamics``, ``minv``, ``forward_dynamics``, ``aba``, ``crba``,
  ``generalized_gravity``, ``nonlinear_effects``, ``energy``, ``com``, ``ccrba``,
  ``dccrba``, ``cmm_time_variation``, ``coriolis_matrix``,
  ``kinetic_energy_regressor``, ``potential_energy_regressor``,
  ``frame_jacobian``, ``frame_jacobian_dot``, ``osc_inertia``,
  ``frame_velocity``, ``frame_acceleration``,
  ``frame_velocity_gradient``, ``frame_acceleration_gradient``,
  ``end_effector_pose``, ``end_effector_pose_gradient``,
  ``end_effector_pose_hessian``, ``end_effector_pose_runtime``,
  ``end_effector_pose_gradient_runtime``,
  ``inverse_dynamics_gradient``, ``forward_dynamics_gradient``,
  ``idsva_so``, ``fdsva_so``,
  ``inverse_dynamics_regressor``, ``forward_dynamics_parameter_gradient``,
  ``inverse_dynamics_wrt_params``, ``forward_dynamics_wrt_params``,
  ``integrator``, ``integrator_gradient``, plus the grid_plant cost / barrier / plant-step
  surface (``plant_step``, ``plant_step_gradient``, ``quadratic_state_cost``,
  ``quadratic_input_cost``, ``ee_pos_cost``, ``joint_position_barrier``,
  ``joint_velocity_barrier``, ``joint_torque_barrier``, ``com_cost``,
  ``momentum_cost``). All run device-resident on JAX-supplied streams. The
  cost/barrier/step ops that require a gated kernel (plant_step[_gradient],
  ee/com/momentum cost) are only available when the per-robot ``.so`` was built
  with that kernel (raises a clear "symbol missing" error otherwise).
"""
from __future__ import annotations

import ctypes
import functools
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .._handle import _check_params_shape, _integrator_code, _resolve_frame_args
from .._surface_common import BaseDelegateMixin, MujocoDerivativeViewMixin, MujocoParameterViewMixin, MujocoViewBase, _registered_artifact, _external_force_rows

# 2026-11-03: the MuJoCo-convention integrator_gradient twin's velocity rows
# (d qd_{k+1} / dq, d qd_{k+1} / dqd) disagree with finite differences of the
# twin's own value on go2 (angular columns by 7e-2, joint columns by 1e-4, the
# qd block by 1e-2) while its configuration rows are exact; the pin kernel passes
# the same check. Until the twin is fixed its backward is refused rather than
# returning a wrong gradient (docs/open-tasks plan, item D; guide 7.z84).
import grid_rbd as _grid_rbd
from grid_rbd._handle import RobotHandle, SecondOrderID, SecondOrderFD


# ─── handler registry ───────────────────────────────────────────────────────

# Maps (cache_key, method_name) → bool indicating whether the FFI target has
# been registered with JAX. Registration is process-global (JAX maintains the
# target table), so we only need to do it once per (cache_key, method).
_REGISTERED: dict[tuple[str, str], bool] = {}
_LOCK = threading.Lock()


def _require_jax():
    """Import + return the ``jax`` module, or raise a clear, actionable error.

    Routed through the surface entry points (register_robot /
    _register_method_target) so a missing optional dep gives install guidance
    instead of a bare ``ModuleNotFoundError`` from deep inside a method."""
    try:
        import jax
    except ImportError as e:
        raise ImportError(
            "grid_rbd.jax requires JAX, which is not installed in this environment. "
            "Install it with pip install \"grid-rbd[jax]\" (from a checkout: "
            "pip install -e \".[jax]\"), then the CUDA wheel for your toolkit, for "
            "example pip install \"jax[cuda12]\". The numpy and torch backends work "
            "without JAX."
        ) from e
    return jax


# A JAX FFI handler that is ALWAYS emitted when the jax surface compiles (an
# ungated plant cost handler — not behind any per-algo `#if GRID_HAS_*`). Used by
# `_register_method_target` to tell a SUBSET-omitted core algo (this present but
# the requested handler absent) apart from a .so with NO jax surface at all.
_JAX_SURFACE_SENTINEL = "grid_rbd_jax_plant_quadratic_input_cost"


def _ffi_target_name(cache_key: str, method: str) -> str:
    """JAX FFI target names are global. Key by cache_key (.so identity) so
    different robots → different targets, and so re-registering the same
    robot doesn't collide."""
    return f"grid_rbd_{method}_{cache_key[:12]}"


def _register_method_target(
    so_path: Path,
    cache_key: str,
    method: str,
    symbol: str,
) -> str:
    """Register one FFI target with JAX, returning the target name."""
    jax = _require_jax()
    target_name = _ffi_target_name(cache_key, method)
    with _LOCK:
        if _REGISTERED.get((cache_key, method)):
            return target_name
        # Load the .so and grab the handler symbol as a void*.
        lib = ctypes.CDLL(str(so_path))
        try:
            fn_ptr = getattr(lib, symbol)
        except AttributeError as e:
            # Two distinct causes for a missing JAX handler symbol:
            #   (a) the WHOLE jax FFI surface wasn't compiled into this .so
            #       (jax absent at register_robot time → no GRID_RBD_WITH_JAX), or
            #   (b) a SUBSET build (algorithm_list=...) that omitted this core algo —
            #       its `#if GRID_HAS_<ALGO>` handler dropped out, but the rest of the
            #       jax surface is present.
            # Distinguish via a SENTINEL symbol that is ALWAYS emitted whenever the
            # jax surface compiled at all (an ungated plant handler — not behind any
            # GRID_HAS_* gate). Present ⇒ subset gap (b); absent ⇒ no surface (a).
            try:
                getattr(lib, _JAX_SURFACE_SENTINEL)
                surface_present = True
            except AttributeError:
                surface_present = False
            if surface_present:
                # the algorithm, not the handler variant that was looked up
                algorithm = method
                for suffix in ("_checked", "_stamped", "_mujoco"):
                    algorithm = algorithm.removesuffix(suffix)
                raise RuntimeError(
                    f"{algorithm!r} not built into this robot .so: the robot was registered "
                    f"with an algorithm_list that leaves it out. Add {algorithm!r} to "
                    f"algorithm_list in register_robot() and rebuild with "
                    f"force_rebuild=True."
                ) from e
            raise RuntimeError(
                f"This robot's compiled library has no JAX surface: it was built "
                f"while jax was not installed ({so_path}). Now that jax is importable, "
                f"rebuild it with register_robot(..., force_rebuild=True)."
            ) from e
        # ctypes function objects are valid void*; wrap as a PyCapsule that
        # JAX accepts. ``jax.ffi.pycapsule`` builds the correct capsule from a
        # raw function pointer.
        capsule = jax.ffi.pycapsule(ctypes.cast(fn_ptr, ctypes.c_void_p).value)
        jax.ffi.register_ffi_target(target_name, capsule, platform="CUDA")
        _REGISTERED[(cache_key, method)] = True
    return target_name


# ─── second differentiation in the inertial parameters ───────────────────────

_SECOND_DIFFERENTIATION_IN_PARAMS = (
    "{name}: the jax handle provides first derivatives only. Differentiating this gradient again with "
    "respect to params needs the derivative of the value, or of an analytic gradient kernel, in the "
    "inertial parameters. The kernels read the inertia table of the library and not the params array, so "
    "JAX would return zero, which is a wrong number. Use finite differences of the first gradient in the "
    "table (set_inertia_params). The first gradient and its derivative in the cotangent alone are "
    "unaffected.")


@functools.lru_cache(maxsize=None)
def _params_guard():
    """``guard(name, value, params)``: ``value`` unchanged, with a derivative in ``params`` that raises.

    A kernel result carries no trace of ``params``, so differentiating it in ``params``
    gives a silent zero. (In any other input JAX itself refuses: the input reaches an
    FFI call.) The guard gives the result a tangent that depends on ``params`` and
    cannot be evaluated or transposed. It is a primitive so that this happens only
    where the derivative is used: a reverse pass that sends no cotangent here returns
    its exact zero, and a derivative in the cotangent alone passes through in both
    modes. Forward mode outside ``jit`` evaluates every tangent as it goes, so there
    the refusal comes as soon as a guarded result is differentiated in ``params``."""
    import jax
    from jax.extend.core import Primitive
    from jax.interpreters import ad, batching, mlir

    def refuse(*_, name, **__):
        raise NotImplementedError(_SECOND_DIFFERENTIATION_IN_PARAMS.format(name=name))

    def transpose(cotangent, tangent, *, name, shape):
        if isinstance(cotangent, ad.Zero):
            return [None]
        refuse(name=name)

    def batch(operands, axes, *, name, shape):
        (tangent,), (axis,) = operands, axes
        return missing.bind(tangent, name=name, shape=(tangent.shape[axis], *shape)), 0

    missing = Primitive("grid_rbd_missing_derivative_in_params")
    missing.def_impl(refuse)
    missing.def_abstract_eval(lambda tangent, *, name, shape: jax.core.ShapedArray(shape, tangent.dtype))
    ad.primitive_jvps[missing] = refuse
    ad.primitive_transposes[missing] = transpose
    batching.primitive_batchers[missing] = batch
    mlir.register_lowering(missing, refuse)

    @functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
    def guard(name, value, params):
        return value

    @functools.partial(guard.defjvp, symbolic_zeros=True)
    def guard_jvp(name, primals, tangents):
        (value, _), (d_value, d_params) = primals, tangents
        zero = jax.custom_derivatives.SymbolicZero
        if isinstance(d_params, zero):
            return value, d_value
        lost = missing.bind(d_params, name=name, shape=value.shape)
        return value, lost if isinstance(d_value, zero) else d_value + lost

    return guard


# ─── mjx view ────────────────────────────────────────────────────────────────


class _JaxMujocoView(MujocoDerivativeViewMixin, MujocoParameterViewMixin, MujocoViewBase):
    """MuJoCo-native, differentiable view over a :class:`JaxRobotHandle`
    (``handle.mujoco``). Method surface shared with the torch view via
    grid_rbd._surface_common; each method stays ``jax.grad``/``jax.vmap``-able
    (the VJP uses the mjx-convention analytic Jacobian)."""

    __slots__ = ()


# ─── JaxRobotHandle ─────────────────────────────────────────────────────────


def _require_gpu_backend() -> None:
    """GRiD's FFI targets are registered for the CUDA platform only. A CPU-only jax
    (the plain `jax` wheel the `[jax]` extra pins) fails deep inside the first call
    with "No FFI handler registered ... on a platform Host"; say it at handle
    construction instead (release check 2026-09-24, clean checkout)."""
    jax = _require_jax()
    backend = jax.default_backend()
    if backend != "gpu":
        raise RuntimeError(
            f"grid_rbd.jax needs a CUDA-enabled jax; the installed jax runs on {backend!r}. "
            "Install the CUDA wheel matching your CUDA version, e.g. "
            "pip install \"jax[cuda12]\"  (or jax[cuda13]), then retry.")


class JaxRobotHandle(BaseDelegateMixin):
    """JAX-flavored wrapper. Methods return ``jax.Array`` and are jittable.

    Wraps an underlying :py:class:`grid_rbd.RobotHandle` (which dlopens the
    same .so used by the plain Python wrapper) plus per-method JAX FFI
    target registrations.
    """

    def _direct_call(self, key, convention, *inputs, width, gravity=None, frame=None, shape_output=False):
        from grid_codegen.abi_specs import ABI_SPECS
        attrs = {}
        if frame is not None:   # checked first: nothing is registered or launched for an invalid frame
            tj, rf = _resolve_frame_args(self._base._meta, *frame, self._base.num_bodies)
            attrs.update(target_jid=np.int64(tj), reference_frame=np.int64(rf))
        target = self._mt(convention, key, "grid_rbd_jax_" + key)
        if ABI_SPECS[key].takes_gravity:
            attrs["gravity"] = self._np_dt(gravity)
        arrays = self._prep_2d(key, *inputs)
        call = self._ffi(target, self._out(arrays[0], width), vmap_method="broadcast_all")
        raw = call(*arrays, **attrs)
        return self._shape_out(key, raw) if shape_output else raw

    def __init__(self, base: RobotHandle, cache_key: str, so_path: str,
                 output_convention: str = "pinocchio"):
        _require_gpu_backend()
        self._base = base
        self._cache_key = cache_key
        self._so_path = Path(so_path)
        # Route through the BaseDelegateMixin setter: validates the value AND,
        # on a floating base, mjx-twin presence (fixed base: "mujoco" = no-op).
        self.output_convention = output_convention
        self._mjx_view = None
        # Wave 2a: the element dtype tracks the .so (fp64 build => float64 arrays
        # + float64 gravity/dt attrs, matching the C++ GRID_FFI_T / .Attr<T>).
        # mu / xtool stay np.float32 by C++ contract (Span<const float> / float mu).
        self._np_dt = np.float64 if base.dtype == "float64" else np.float32

    # ─── runtime context (W04-B B1) ─────────────────────────────────────
    # Every FFI call carries the context id as an int64 attribute (the handler's
    # LAST attr); the id is read at CALL time from the base handle so a view of a
    # handle made by RobotHandle.context() dispatches to that context.
    @property
    def ctx_id(self) -> int:
        return self._base.ctx_id

    @property
    def device_profile(self) -> dict:
        return self._base.device_profile

    def capabilities(self):
        """What the build this handle holds can do: the dictionary that
        :py:meth:`grid_rbd.RobotHandle.capabilities` returns, with the same keys
        and values, read from the library and the runtime context this handle
        calls.

        Nothing is looked up by name, no other library is opened and no launch
        setting is changed. The answer therefore describes this handle even
        when it was loaded from another cache directory or its name has been
        registered again since. A key is a native operation of the build: a few
        have no method on this handle (``fk_batched`` is NumPy only), and
        ``built`` says nothing about differentiability."""
        return self._base.capabilities()

    @property
    def model_version(self) -> int:
        """See :py:attr:`grid_rbd.RobotHandle.model_version`. A custom_vjp forward
        stamps this version ON DEVICE (a data dependency of its backward, so a
        jitted function reads it at execution time, not at trace time) and the
        backward raises if the model was mutated in between."""
        return self._base.model_version

    def context(self, *, workspace_slots: int = 0):
        """A view over a NEW runtime context of the same artifact (see
        :py:meth:`grid_rbd.RobotHandle.context`): its own arena/streams/tables,
        independent of the default context; closing the returned handle closes
        the context. Every call on the view carries that context's id."""
        return type(self)(self._base.context(workspace_slots=workspace_slots), self._cache_key,
                          str(self._so_path), output_convention=self.output_convention)

    def _ffi(self, target, out, *, vmap_method=None):
        import jax
        call = jax.ffi.ffi_call(target, out, vmap_method=vmap_method)
        cid = np.int64(self._base.ctx_id)
        def _bound(*args, **attrs):
            return call(*args, ctx_id=cid, **attrs)
        return _bound

    def _inertia_eye(self, raw):
        import jax.numpy as jnp
        return jnp.eye(self.nv, dtype=raw.dtype)

    def _mt(self, convention, method, symbol):
        """Register (and return) the FFI target for a DIRECT (non-custom_vjp) method,
        dispatching to the ``_mujoco`` variant when the mjx convention is ACTIVE
        (resolved "mujoco" AND floating base — on a fixed base mjx coincides with
        pinocchio, so the pin target is the correct no-op)."""
        if self._mjx_active(convention):
            method, symbol = method + "_mujoco", symbol + "_mujoco"
        return _register_method_target(self._so_path, self._cache_key, method, symbol)

    @property
    def mujoco(self) -> "_JaxMujocoView":
        """MuJoCo-native view (``handle.mujoco.inverse_dynamics(qpos, qvel, qacc)``):
        forwards a per-call ``_convention="mujoco"`` WITHOUT mutating the shared
        ``output_convention`` default, so it is safe alongside pinocchio calls."""
        v = self._mjx_view
        if v is None:
            v = self._mjx_view = _JaxMujocoView(self)
        return v

    # ─── small helpers ───────────────────────────────────────────────────

    def _prep_2d(self, name: str, *arrays):
        """Cast to the handle dtype (fp32, or fp64 for a dtype="float64" build),
        validate widths, enforce one batch. The FIRST array is ``q`` at the
        configuration width ``nq``; every later array (``qd``/``qdd``/``u``) is
        at the tangent width ``nv`` (Pinocchio / MuJoCo convention; identical
        on a scalar-joint fixed base). Wrong widths raise, never auto-pad.

        Also accepts the per-sample 1-D shape so the ops compose with
        ``jax.vmap``: under a vmap the mapped slice is 1D, and the FFI calls
        carry ``vmap_method="broadcast_all"`` which re-adds the mapped axis and
        dispatches a single native batched kernel.
        """
        import jax.numpy as jnp
        cast = [jnp.asarray(a, dtype=self._np_dt) for a in arrays]
        nq, nv = self.num_joints, self.num_vel
        for i, a in enumerate(cast):
            want = nq if i == 0 else nv
            if a.ndim not in (1, 2) or a.shape[-1] != want:
                if i > 0 and a.ndim in (1, 2) and a.shape[-1] == nq != nv:
                    raise ValueError(
                        f"{name}: arg{i} last dim is {a.shape[-1]} (= nq); GRiD takes "
                        f"velocity, acceleration and force inputs at the tangent width "
                        f"nv={nv} (Pinocchio / MuJoCo convention). Drop the trailing "
                        f"padding slot: pass an nv-wide array.")
                what = "q (B, nq)" if i == 0 else "(B, nv)"
                raise ValueError(
                    f"{name}: arg{i} must be {what} = (B, {want}) or ({want},) under vmap; "
                    f"got {a.shape}")
        ndim0 = cast[0].ndim
        for i, a in enumerate(cast[1:], start=1):
            if a.ndim != ndim0:
                raise ValueError(
                    f"{name}: arg{i} ndim={a.ndim} != arg0 ndim={ndim0}")
        if ndim0 == 1:
            return cast  # per-sample (vmap) — batch handled by broadcast_all
        B = cast[0].shape[0]
        for i, a in enumerate(cast[1:], start=1):
            if a.shape[0] != B:
                raise ValueError(
                    f"{name}: arg{i} batch={a.shape[0]} != arg0 batch={B}")
        if B > self.max_batch:
            raise ValueError(
                f"{name}: batch={B} > max_batch={self.max_batch}")
        return cast

    def _out(self, lead_from, *trailing):
        """Build a ShapeDtypeStruct whose leading dims mirror ``lead_from``
        (the prepped input) and whose trailing dims are ``trailing``.

        For a normal ``(B, NJ)`` input the leading dim is ``(B,)``; under a
        ``jax.vmap`` the prepped slice is ``(NJ,)`` so the leading dim is
        empty — ``vmap_method="broadcast_all"`` re-adds the mapped axis.
        """
        import jax
        import jax.numpy as jnp
        lead = lead_from.shape[:-1]  # drop the NJ axis
        return jax.ShapeDtypeStruct(lead + tuple(trailing), self._np_dt)

    # ─── differentiable-op registry (lazy, per-handle) ───────────────────
    #
    # GRiD emits ANALYTIC gradients, so there is no autodiff tape — the VJP of
    # a forward op is a matvec of the cotangent with the analytic Jacobian
    # (itself an FFI call). We wrap the core forwards with ``jax.custom_vjp``
    # whose ``bwd`` contracts the cotangent with the matching analytic-gradient
    # FFI op. ``vmap_method="broadcast_all"`` on every ffi_call makes the same
    # ops compose with ``jax.vmap`` (a no-op for direct (B,NJ) calls; under a
    # vmap it re-adds the mapped axis and dispatches one native batched call).
    #
    # ``gravity`` is a static (non-differentiated) scalar attribute, declared
    # ``nondiff_argnums=(0,)`` so it is threaded through as a plain Python
    # float (never a JAX tracer) and baked into the FFI attribute. The bwd
    # therefore returns no cotangent for it.
    def _differentiable(self, convention: str = "pinocchio"):
        # Per-convention registry of custom_vjp ops. ``convention="mujoco"`` builds
        # the SAME closures but every FFI target is the ``_mujoco`` variant (kernel
        # launched with MUJOCO_OUTPUT=true): the forward returns mjx-convention
        # outputs and the analytic-gradient VJP is the mjx-convention Jacobian, so
        # jax.grad through an mjx forward stays self-consistent. mjx is FLOATING-base
        # only, non-mimic/non-skew (the _mujoco symbols are #ifdef GRID_RBD_WITH_MUJOCO
        # out of fixed/mimic/skew .so).
        if convention not in ("pinocchio", "mujoco"):
            raise ValueError(
                f"output_convention must be 'pinocchio' or 'mujoco'; got {convention!r}")
        # mjx engages only on a floating base (fixed base: pin closures ARE the
        # mjx closures — the conventions coincide, uniform-interface no-op).
        mjx = (convention == "mujoco") and self.floating_base
        cache = getattr(self, "_diff_cache", None)
        if cache is None:
            cache = self._diff_cache = {}
        if convention in cache:
            return cache[convention]
        import functools
        import jax
        import jax.numpy as jnp
        nj, nv, nee = self.num_joints, self.num_vel, self.num_ees
        configuration_layout = self._base.configuration_layout

        def _t(method, symbol):
            # In mjx mode dispatch to the _mujoco-suffixed target/symbol.
            if mjx:
                method, symbol = method + "_mujoco", symbol + "_mujoco"
            return _register_method_target(self._so_path, self._cache_key, method, symbol)

        def _tv(method, symbol, suffix):
            # B2 (K4) twins: `<symbol>[_mujoco]_stamped` (forward: value + int32
            # model-version stamp) / `<symbol>[_mujoco]_checked` (backward: takes
            # the stamp as its FIRST operand and refuses a stale one).
            if mjx:
                method, symbol = method + "_mujoco", symbol + "_mujoco"
            return _register_method_target(self._so_path, self._cache_key, method + suffix, symbol + suffix)

        VM = "broadcast_all"
        # The stamp is an int32 slot (no x64 mode needed); under vmap it gains the
        # mapped axis like every other output and the handler reads element 0.
        STAMP = jax.ShapeDtypeStruct((1,), jnp.int32)

        # A4-1 vjp_ops: the backward recipes live in ABI_SPECS[key].vjp and run
        # through the ONE shared driver (incl. the floating-base nv-slice /
        # quaternion pull-back). Each shell below supplies SHAPED gradient-op
        # callables and maps the driver's {name: cotangent} onto its own
        # argument order.
        from grid_codegen.abi_specs import ABI_SPECS, jax_buffer_inputs_for
        from .._vjp_common import integrator_state_cotangent, mass_kernel_missing, vjp_backward


        nb = self._base.num_bodies
        npar = 10 * nb

        def make_vjp(key, width, backward, *, scalars=()):
            """Bind the value target and its stamped forward to one operand packer."""
            native = key.removesuffix("_wrt_params")
            recipe = ABI_SPECS[key].vjp
            symbol = "grid_rbd_jax_" + native
            operands = (*recipe.residuals, *(("f_ext", "params") if recipe.param_grad_op else ()))

            def evaluate(stamped, args):
                scalar_args = dict(zip(scalars, args[:len(scalars)], strict=True))
                attrs = {name: (np.int64(value) if name == "it" else self._np_dt(value))
                         for name, value in scalar_args.items()}
                # Inertial parameters affect only the backward around the baked model.
                buffers = args[len(scalars):]
                saved = buffers[:-2] if recipe.param_grad_op else buffers
                values = dict(zip(recipe.residuals, saved, strict=True))
                q = values["q"]
                if recipe.param_grad_op:
                    if native == "inverse_dynamics":
                        values["qdd"] = jnp.zeros_like(values["qd"])
                    values["f_ext"] = buffers[-2]
                operands = [values[name] for name in jax_buffer_inputs_for(ABI_SPECS[native])]
                target = _tv(native, symbol, "_stamped") if stamped else _t(native, symbol)
                shape = self._out(q, width)
                ffi = self._ffi(target, (shape, STAMP) if stamped else shape, vmap_method=VM)
                result = ffi(*operands, **attrs)
                if not stamped:
                    return result
                out, stamp = result
                residual = (*saved, values["f_ext"], stamp) if recipe.param_grad_op else (*saved, stamp)
                if native == "integrator":
                    residual += (out,)  # Pull the cotangent back at the returned configuration.
                return out, residual

            @functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(len(scalars))))
            def value(*args):
                return evaluate(False, args)

            # symbolic_zeros: the forward rule sees which operands carry a tangent.
            # That set rides to the backward rule in the STRUCTURE of the residual
            # (an empty tuple against None, no array), so it stays static under
            # jit and vmap: the backward launches only the kernels of the inputs
            # that are differentiated, and a build is asked only for those.
            def forward(*args):
                head, primals = args[:len(scalars)], args[len(scalars):]
                out, residual = evaluate(True, (*head, *(p.value for p in primals)))
                if recipe.param_grad_op:
                    params = primals[-1].value
                    out, residual = _params_guard()(key, out, params), (*residual, params)
                return out, (residual, tuple(() if p.perturbed else None for p in primals))

            def pullback(*args):
                *head, (residual, marks), ct = args
                if isinstance(ct, jax.custom_derivatives.SymbolicZero):
                    ct = jnp.zeros(ct.shape, ct.dtype)
                wanted = frozenset(n for n, mark in zip(operands, marks, strict=True) if mark is not None)
                if not recipe.param_grad_op:
                    return backward(*head, residual, ct, wanted)
                *residual, params = residual
                grads = backward(*head, tuple(residual), ct, wanted)
                # The state gradients depend on the inertial parameters, and in the forward form
                # (Minv is a factor) every gradient does. In the inverse form the regressor and
                # the load map do not: what is left is the cotangent, guarded with the value.
                return tuple(_params_guard()(key, g, params)
                             if g is not None and (recipe.u_via_minv or n in recipe.wrt) else g
                             for n, g in zip(operands, grads, strict=True))

            value.defvjp(forward, pullback, symbolic_zeros=True)
            return value

        def checked(key, width, stamp, q, *buffers, **attrs):
            """Launch one gradient-role kernel with the forward stamp. The target is
            resolved here, when the role is called, so a build is asked only for
            the kernels of the inputs that are differentiated."""
            target = _tv(key, "grid_rbd_jax_" + key, "_checked")
            return self._ffi(target, self._out(q, width), vmap_method=VM)(stamp, q, *buffers, **attrs)

        def dynamics_vjp(key):
            recipe = ABI_SPECS[key].vjp

            def backward(gravity, residual, ct, wanted):
                *buffers, stamp = residual
                q = buffers[0]
                grad_key = recipe.grad_op
                terms = {"grad": lambda: self._shape_out(grad_key, checked(
                    grad_key, 2 * nv * nv, stamp, *buffers, gravity=self._np_dt(gravity)))}
                if recipe.u_via_minv:
                    terms["minv"] = lambda: self._shape_out("minv", checked("minv", nv * nv, stamp, q), mjx=mjx)
                if recipe.qdd_via_mass:
                    # d tau / d qdd = M(q) in the convention of the call: the crba
                    # kernel (its MuJoCo twin on a floating base under that convention).
                    def mass():
                        try:
                            _tv("crba", "grid_rbd_jax_crba", "_checked")
                        except RuntimeError as exc:
                            raise mass_kernel_missing(key, exc) from exc
                        return self._shape_out("crba", checked("crba", nv * nv, stamp, q))
                    terms["mass"] = mass
                terms["load"] = lambda: self._link_force_jacobian(key, q, stamp=stamp)
                grads = vjp_backward(recipe, ct, terms, nv=nv, nq=nj, q=q, mjx=mjx,
                                     configuration_layout=configuration_layout, wanted=wanted)
                return tuple(grads[name] for name in recipe.residuals)

            return make_vjp(key, nv, backward, scalars=("gravity",))

        fd = dynamics_vjp("forward_dynamics")
        idyn = dynamics_vjp("inverse_dynamics")

        # ── end_effector_pose: pose(q) (6*NEE);  ∂pose/∂q via the EE-pose
        #    gradient FFI (TANGENT-space Jacobian, pinocchio convention). ─────
        def ee_bwd(res, ct, wanted):
            q, stamp = res
            g = vjp_backward(ABI_SPECS["end_effector_pose"].vjp, ct, {
                "grad": lambda: self._shape_out(
                    "end_effector_pose_gradient",
                    checked("end_effector_pose_gradient", 6 * nee * nv, stamp, q)),
            }, nv=nv, nq=nj, q=q, mjx=mjx, configuration_layout=configuration_layout, wanted=wanted)
            return (g["q"],)

        eepose = make_vjp("end_effector_pose", 6 * nee, ee_bwd)


        # ── inverse_dynamics w.r.t. inertial params pi (sysID): the forward op
        #    is the bias c = ID(q,qd,qdd=0), which is AFFINE in pi with Jacobian
        #    the joint-torque regressor Y(q,qd,qdd=0). pi enters as a
        #    differentiable input whose VALUE the forward pass ignores (the .so
        #    carries the baked-in inertia); its cotangent is Yᵀ·ct. This is the
        #    linearization around the compiled model — exactly the outer-loop
        #    sysID gradient. q/qd cotangents still flow via id_gradient. ───────
        def id_pi_bwd(gravity, res, ct, wanted):
            q, qd, fe, stamp = res
            # sysID is the bias linearization (qdd=0): zeros thread into both
            # the grad FFI's explicit qdd buffer and the regressor.
            zq = jnp.zeros_like(qd)
            g = vjp_backward(ABI_SPECS["inverse_dynamics_wrt_params"].vjp, ct, {
                "grad": lambda: self._shape_out(
                    "inverse_dynamics_gradient",
                    checked("inverse_dynamics_gradient", 2 * nv * nv, stamp, q, qd, zq, fe,
                            gravity=self._np_dt(gravity))),
                "param_grad": lambda: self._shape_out(
                    "inverse_dynamics_regressor",
                    checked("inverse_dynamics_regressor", nv * npar, stamp, q, qd, zq,
                            gravity=self._np_dt(gravity))),
                "load": lambda: self._link_force_jacobian("inverse_dynamics_wrt_params", q, stamp=stamp),
            }, nv=nv, nq=nj, q=q, mjx=mjx, configuration_layout=configuration_layout, wanted=wanted)
            return (g["q"], g["qd"], g["f_ext"], g["params"])

        idyn_pi = make_vjp("inverse_dynamics_wrt_params", nv, id_pi_bwd, scalars=("gravity",))

        # ── forward_dynamics w.r.t. inertial params pi: qdd = FD(q,qd,u);
        #    ∂qdd/∂pi = -Minv · Y(q,qd,qdd_actual) (the analytic
        #    forward_dynamics_parameter_gradient kernel). q/qd/u cotangents flow
        #    exactly as the plain fd VJP. ───────────────────────────────────────
        def fd_pi_bwd(gravity, res, ct, wanted):
            q, qd, u, fe, stamp = res

            def param_grad():
                if not mjx:
                    return self._shape_out(
                        "forward_dynamics_parameter_gradient",
                        checked("forward_dynamics_parameter_gradient", nv * npar, stamp, q, qd, u, fe,
                                gravity=self._np_dt(gravity)))
                # The parameter gradient has no MuJoCo kernel: -Minv Y(qpos, qvel, qacc)
                # from the twins that exist, qacc being the forward dynamics of the call.
                state = dict(q=q, qd=qd, u=u, f_ext=fe)
                qacc = self._ffi(_t("forward_dynamics", "grid_rbd_jax_forward_dynamics"), self._out(q, nv),
                                 vmap_method=VM)(*(state[n] for n in jax_buffer_inputs_for(ABI_SPECS["forward_dynamics"])),
                                                 gravity=self._np_dt(gravity))
                regressor = self._shape_out(
                    "inverse_dynamics_regressor",
                    checked("inverse_dynamics_regressor", nv * npar, stamp, q, qd, qacc, gravity=self._np_dt(gravity)))
                minv = self._shape_out("minv", checked("minv", nv * nv, stamp, q), mjx=True)
                return -(minv[..., :, :, None] * regressor[..., None, :, :]).sum(-2)

            g = vjp_backward(ABI_SPECS["forward_dynamics_wrt_params"].vjp, ct, {
                "grad": lambda: self._shape_out(
                    "forward_dynamics_gradient",
                    checked("forward_dynamics_gradient", 2 * nv * nv, stamp, q, qd, u, fe,
                            gravity=self._np_dt(gravity))),
                # minv declares NO gravity attr (BIND_1IN) — do not pass one.
                "minv": lambda: self._shape_out("minv", checked("minv", nv * nv, stamp, q), mjx=mjx),
                "param_grad": param_grad,
                "load": lambda: self._link_force_jacobian("forward_dynamics_wrt_params", q, stamp=stamp),
            }, nv=nv, nq=nj, q=q, mjx=mjx, configuration_layout=configuration_layout, wanted=wanted)
            return (g["q"], g["qd"], g["u"], g["f_ext"], g["params"])

        fd_pi = make_vjp("forward_dynamics_wrt_params", nv, fd_pi_bwd, scalars=("gravity",))

        # ── integrator: x_{k+1} = step(q, qd, u; dt, it). NEW 2026-09-09:
        #    torch had this VJP, jax did not — the vjp table made the
        #    asymmetry visible. Since 2026-11-03 the quaternion models go
        #    through it too: the state cotangent is pulled onto the gradient
        #    kernel's tangent rows at q_{k+1} (integrator_state_cotangent). ──
        def integ_bwd(gravity, dt, it, res, ct, wanted):
            q, qd, u, fe, stamp, out = res
            ct = integrator_state_cotangent(ct, out, nq=nj, nv=nv, mjx=mjx,
                                            layout=configuration_layout)
            g = vjp_backward(ABI_SPECS["integrator"].vjp, ct, {
                "grad": lambda: self._shape_out(
                    "integrator_gradient",
                    checked("integrator_gradient", 2 * nv * 3 * nv, stamp, q, qd, u, fe,
                            dt=self._np_dt(dt), it=np.int64(it), gravity=self._np_dt(gravity))),
                "load": lambda: self._link_force_jacobian("integrator", q, int(it), stamp=stamp),
            }, nv=nv, nq=nj, q=q, mjx=mjx, configuration_layout=configuration_layout, wanted=wanted)
            return (g["q"], g["qd"], g["u"], g["f_ext"])

        integ = make_vjp("integrator", nj + nv, integ_bwd, scalars=("gravity", "dt", "it"))

        d = {"forward_dynamics": fd, "inverse_dynamics": idyn, "end_effector_pose": eepose,
             "inverse_dynamics_wrt_params": idyn_pi, "forward_dynamics_wrt_params": fd_pi,
             "integrator": integ, "aba": dynamics_vjp("aba")}
        cache[convention] = d
        return d

    # ─── algorithm methods ───────────────────────────────────────────────

    def _concrete(self, key, *arrays):
        import jax
        import numpy as np
        if any(isinstance(a, jax.core.Tracer) for a in arrays):
            raise NotImplementedError(
                f"{key} is composed on the host from several kernels under this load, as on the numpy "
                "handle, so it runs on concrete arrays only: it is not available under jax.jit, "
                "jax.grad or jax.vmap. Call it eagerly. The value methods (inverse_dynamics, "
                "forward_dynamics, aba, integrator, plant_step) trace and differentiate.")
        return [None if a is None else np.asarray(a, dtype=self._np_dt) for a in arrays]

    def _surface_array(self, value, like):
        import jax.numpy as jnp
        return jnp.asarray(value, dtype=self._np_dt)

    # ─── world-fixed load: this surface's operators (see BaseDelegateMixin) ──
    def _world_q(self, q):
        import jax.numpy as jnp
        return jnp.asarray(q, dtype=self._np_dt)

    def _world_rows(self, q, xfrc):
        return self._f_ext_or_zeros(q, xfrc)

    def _world_points(self, q, point):
        import jax.numpy as jnp
        if point is None:
            return None
        table = self._point_table(point)
        lead = q.shape[:-1]
        if table.shape[0] == 1:
            table = table[0]
        elif lead != (table.shape[0],):
            raise ValueError(f"point has {table.shape[0]} tables for a batch of shape {lead}")
        return jnp.broadcast_to(jnp.asarray(table, dtype=self._np_dt), (*lead, table.shape[-1]))

    def _world_ops(self):
        """The world-form operators of this handle, built once: FFI calls on the
        device, and the differentiable ``tau_ext`` and multistage step."""
        ops = getattr(self, "_world_ops_cache", None)
        if ops is not None:
            return ops
        import functools
        import jax
        import jax.numpy as jnp
        from .._vjp_common import _configuration_cotangent, _contract
        nq, nv, nb = self.num_joints, self.num_vel, int(self.num_bodies)
        layout = self._base.configuration_layout
        VM = "broadcast_all"
        STAMP = jax.ShapeDtypeStruct((1,), jnp.int32)

        def call(name, q, width, *buffers, stamped=False, stamp=None, **attrs):
            """One world-form kernel. ``stamped`` returns the model-version stamp next
            to the value (a forward); ``stamp`` is the stamp of a forward whose backward
            launches this kernel, which then refuses a model that changed since."""
            suffix = "_stamped" if stamped else "_checked" if stamp is not None else ""
            try:
                target = _register_method_target(self._so_path, self._cache_key, name + suffix,
                                                 "grid_rbd_jax_" + name + suffix)
            except RuntimeError as exc:
                raise NotImplementedError(
                    f"{name} is not in this robot's library: a world-fixed load "
                    "(wrench_convention='mujoco_world_com') needs 'inverse_dynamics' in the "
                    "algorithm_list ('integrator' too for a multistage step), no polynomial joint "
                    "coupling, and a build by this version of grid_rbd; rebuild it with "
                    "register_robot(..., force_rebuild=True).") from exc
            out = self._out(q, width)
            ffi = self._ffi(target, (out, STAMP) if stamped else out, vmap_method=VM)
            return ffi(*(() if stamp is None else (stamp,)), q, *buffers, **attrs)

        def with_point(q, points):
            if points is None:
                return jnp.zeros((*q.shape[:-1], 3 * nb), dtype=q.dtype), np.int64(0)
            return points, np.int64(1)

        def jacobian(q, points, stamp=None, stamped=False):
            buffer, flag = with_point(q, points)
            raw = call("world_wrench_jacobian", q, nv * 6 * nb, buffer, use_point=flag, stamp=stamp, stamped=stamped)
            raw, version = raw if stamped else (raw, None)
            transposed = raw.reshape(*raw.shape[:-1], 6 * nb, nv)   # [column, row]: G transposed
            return (transposed, version) if stamped else transposed

        def gradient(q, rows, points, stamp=None):
            buffer, flag = with_point(q, points)
            raw = call("world_wrench_gradient", q, nv * nv, rows, buffer, use_point=flag, stamp=stamp)
            return jnp.swapaxes(raw.reshape(*raw.shape[:-1], nv, nv), -1, -2)

        def hessian(q, rows, points):
            buffer, flag = with_point(q, points)
            raw = call("world_wrench_hessian", q, nv ** 3, rows, buffer, use_point=flag)
            # the kernel writes entry [k + NV*(m + NV*l)]
            return jnp.swapaxes(raw.reshape(*raw.shape[:-1], nv, nv, nv), -1, -3)

        def convert(q, rows, stamp=None):
            return call("xfrc_to_link_wrench", q, 6 * nb, rows, stamp=stamp)

        # tau_ext = G xfrc. use_point is static; a missing point rides as zeros.
        @functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
        def force(use_point, q, rows, points):
            return _contract(rows, jacobian(q, points if use_point else None))

        # The forward stamps the model version and the backward checks it, as every
        # other differentiable operator does. Each cotangent is read from a checked
        # kernel (the rows from the Jacobian launched again under the stamp, not from
        # a saved copy), so the refusal reaches whichever cotangent is asked for.
        def force_cotangents(q, rows, points, stamp, ct):
            g = _contract(ct, gradient(q, rows, points, stamp=stamp))
            if nq != nv:
                g = _configuration_cotangent(g, q, mjx=False, layout=layout)
            return g, (jacobian(q, points, stamp=stamp) * ct[..., None, :]).sum(-1)

        def force_forward(use_point, q, rows, points):
            transposed, stamp = jacobian(q, points if use_point else None, stamped=True)
            return _contract(rows, transposed), (q, rows, points, stamp)

        def force_backward(use_point, residual, ct):
            q, rows, points, stamp = residual
            return (*force_cotangents(q, rows, points if use_point else None, stamp, ct), jnp.zeros_like(points))

        force.defvjp(force_forward, force_backward)

        # The same force inside the backward of a forward that already holds a stamp
        # (the multistage step): value and cotangents from kernels checked against it.
        @jax.custom_vjp
        def force_under(q, rows, stamp):
            return _contract(rows, jacobian(q, None, stamp=stamp))

        def force_under_forward(q, rows, stamp):
            return force_under(q, rows, stamp), (q, rows, stamp)

        def force_under_backward(residual, ct):
            q, rows, stamp = residual
            return (*force_cotangents(q, rows, None, stamp, ct), np.zeros(stamp.shape, jax.dtypes.float0))

        force_under.defvjp(force_under_forward, force_under_backward)

        def force_pin(q, rows, points):
            buffer, flag = with_point(q, points)
            return force(int(flag), q, rows, buffer)

        # Multistage step: the stage-wise kernel gives the value; the derivative is
        # that of the same recurrence composed from this surface's operators.
        @functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2))
        def step(gravity, dt, name, q, qd, u, rows):
            return call("integrator_world_wrench", q, nq + nv, qd, u, rows, dt=self._np_dt(dt),
                        it=np.int64(_integrator_code(name)), gravity=self._np_dt(gravity))

        def step_forward(gravity, dt, name, q, qd, u, rows):
            out, stamp = call("integrator_world_wrench", q, nq + nv, qd, u, rows, stamped=True, dt=self._np_dt(dt),
                              it=np.int64(_integrator_code(name)), gravity=self._np_dt(gravity))
            return out, (q, qd, u, rows, stamp)

        def step_backward(gravity, dt, name, residual, ct):
            *state, stamp = residual
            # The recurrence is evaluated again here, at the model of the backward
            # pass: its applied force at every stage comes from kernels checked
            # against the stamp of the forward, so a model that changed since is refused.
            composed = lambda q, qd, u, rows: self._world_step_composed(
                "integrator", q, qd, u, dt, name, gravity, rows, None,
                force=lambda q_s, rows_s, _points: force_under(q_s, rows_s, stamp))
            return jax.vjp(composed, *state)[1](ct)

        step.defvjp(step_forward, step_backward)
        ops = self._world_ops_cache = dict(jacobian=jacobian, gradient=gradient, hessian=hessian,
                                           convert=convert, force=force_pin, step=step)
        return ops

    def _world_force_pin(self, q, rows, points):
        return self._world_ops()["force"](q, rows, points)

    def _world_convert(self, q, rows, *, stamp=None):
        return self._world_ops()["convert"](q, rows, stamp)

    def _world_form(self, name, q, rows, points, *, stamp=None):
        """One world-form kernel; ``stamp`` is the model-version stamp of a forward
        whose backward launches it (checked)."""
        import jax.numpy as jnp
        ops = self._world_ops()
        if name == "world_wrench_jacobian":
            return jnp.swapaxes(ops["jacobian"](q, points, stamp), -1, -2)
        if name == "world_wrench_gradient":
            return ops["gradient"](q, rows, points, stamp)
        return ops["hessian"](q, rows, points)

    def _world_step_multistage(self, key, q, qd, u, dt, name, gravity, rows, points):
        if points is not None:
            # the stage-wise kernel converts at the baked points
            return self._world_step_composed(key, q, qd, u, dt, name, gravity, rows, points)
        return self._world_ops()["step"](float(gravity), float(dt), name, q, qd, u, rows)

    def _f_ext_or_zeros(self, like, f_ext):
        """Materialize an f_ext buffer (B/…, 6*NUM_BODIES) — JAX FFI has no
        optional-buffer support, so an absent f_ext is passed as explicit zeros
        (the no-f_ext path is then byte-identical). ``like`` is a prepped (…, NJ)
        input whose leading dims + dtype the buffer mirrors."""
        import jax.numpy as jnp
        if f_ext is None:
            return jnp.zeros((*like.shape[:-1], 6 * self.num_bodies), dtype=like.dtype)
        return _external_force_rows(jnp.asarray(f_ext, dtype=self._np_dt), self.num_bodies, like.shape, jnp.broadcast_to)

    def inverse_dynamics(self, q, qd, qdd=None, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None,
                         _convention=None):
        """Inverse dynamics (RNEA): τ = M(q)·qdd + h(q,qd) − g(q).

        ``q``: jax.Array shape (B, NQ); ``qd`` (and ``qdd``): (B, NV), the tangent
        width. With ``qdd=None`` (default) returns the bias c = h − g; pass a nonzero
        ``qdd`` for the full RNEA torque (the acceleration is plumbed through).
        Returns shape (B, NV).

        ``f_ext`` (optional): per-body external forces ``(B, 6*num_bodies)`` (see
        the numpy handle); JAX has no optional buffers, so ``None`` is passed as
        explicit zeros internally.

        Differentiable (``jax.grad`` / ``jax.jacobian`` / ``jax.vjp``) in ``q``
        and ``qd`` via GRiD's analytic ``inverse_dynamics_gradient`` (the
        backward threads the actual ``qdd`` through, so the Jacobian includes
        ∂(M·qdd)/∂q for a nonzero-qdd call), in ``qdd`` (``∂τ/∂qdd = M(q)``, the
        ``crba`` kernel in the convention of the call; an omitted ``qdd`` is a
        constant zero) and in a link-frame ``f_ext`` (``∂τ/∂f_ext = -Jᵀ``, from
        the world-form kernels). The backward launches only the kernels of the
        inputs that are differentiated and raises, naming the kernel, when the
        build lacks one. ``jax.vmap``-able over the leading batch axis.

        ``wrench_convention`` (keyword-only; MuJoCo interfaces, i.e. ``handle.mujoco`` or
        ``output_convention="mujoco"``): ``"mujoco_world_com"`` (the default there) reads
        ``f_ext`` as MuJoCo ``xfrc_applied`` rows, per body ``[force; torque]``,
        world-aligned at the body centre of mass and held fixed in the world;
        ``"grid_link_origin"`` is the link-frame layout above. ``point`` (keyword-only)
        replaces the baked centres of mass by one link-frame point per body. A
        world-fixed load is applied on the device through its generalized force
        ``tau_ext = G(q) xfrc`` (:py:meth:`world_wrench_jacobian`), so the call traces
        and differentiates to first order with the load held fixed in the world, in
        ``q``, ``qd`` and the load itself. A floating base needs the MuJoCo kernel twins.
        """
        if self._world_load("inverse_dynamics", f_ext, wrench_convention, _convention, point):
            return self._world_value("inverse_dynamics", (q, qd, qdd), gravity, f_ext, point, _convention)
        self._refuse_mjx_f_ext("inverse_dynamics", f_ext, _convention)
        import jax.numpy as jnp
        if qdd is None:
            (q, qd) = self._prep_2d("inverse_dynamics", q, qd)
            qdd_b = jnp.zeros_like(qd)
        else:
            (q, qd, qdd_b) = self._prep_2d("inverse_dynamics", q, qd, qdd)
        fe = self._f_ext_or_zeros(q, f_ext)
        return self._differentiable(self._resolve_convention(_convention))["inverse_dynamics"](
            gravity, q, qd, qdd_b, fe)

    def minv(self, q, *, _convention=None):
        """Direct mass-matrix inverse Minv(q). Returns (B, NV, NV).

        Minv is the tangent-space (pinocchio-convention) inverse mass matrix:
        NV x NV. FIXED base: NV == NJ (shape unchanged); FLOATING base: NV < NJ
        (the kernel writes NUM_VEL*NUM_VEL). The pin kernel writes the UPPER
        triangle (lower zero); we symmetrize inside the JAX graph so callers see a full SPD
        matrix. (The plain numpy wrapper does the same.)

        With ``output_convention="mujoco"`` (floating base) the returned Minv is the
        mjx-frame inverse mass matrix (G^-T Minv G^-1); the ``minv_mujoco`` kernel
        writes it FULL DENSE so no host symmetrize is applied.
        """
        import jax
        import jax.numpy as jnp
        conv = self._resolve_convention(_convention)
        target = self._mt(conv, "minv", "grid_rbd_jax_minv")
        (q,) = self._prep_2d("minv", q)
        nv = self.num_vel
        flat = self._ffi(target, self._out(q, nv * nv), vmap_method="broadcast_all")(q)
        # "minv" in the shared out-layout module: pin = UPPER-triangle
        # symmetrize (M + Mᵀ − diag), mjx twin = full dense pass-through.
        return self._shape_out("minv", flat, mjx=self._mjx_active(_convention))

    def forward_dynamics(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None,
                         _convention=None):
        """qdd = forward_dynamics(q, qd, u). ``q`` is (B, NQ), ``qd``/``u`` (B, NV). Returns (B, NV).

        ``f_ext`` (optional): per-body external forces ``(B, 6*num_bodies)`` (see
        the numpy handle); ``None`` is passed as explicit zeros internally.

        Differentiable (``jax.grad`` / ``jax.jacobian`` / ``jax.vjp`` w.r.t.
        ``q``, ``qd``, ``u``) via GRiD's analytic ``forward_dynamics_gradient``
        (for ∂qdd/∂q, ∂qdd/∂qd) and ``minv`` (∂qdd/∂u = M⁻¹), and
        ``jax.vmap``-able over the leading batch axis. A link-frame ``f_ext`` is
        differentiated too (``∂qdd/∂f_ext = M⁻¹ Jᵀ``).

        ``wrench_convention``: layout of ``f_ext`` on the MuJoCo interfaces, as in
        :py:meth:`inverse_dynamics` (world-fixed ``xfrc_applied`` rows by default there).
        """
        if self._world_load("forward_dynamics", f_ext, wrench_convention, _convention, point):
            return self._world_value("forward_dynamics", (q, qd, u), gravity, f_ext, point, _convention)
        (q, qd, u) = self._prep_2d("forward_dynamics", q, qd, u)
        self._refuse_mjx_f_ext("forward_dynamics", f_ext, _convention)
        fe = self._f_ext_or_zeros(q, f_ext)
        return self._differentiable(self._resolve_convention(_convention))["forward_dynamics"](
            gravity, q, qd, u, fe)

    def inverse_dynamics_wrt_params(self, q, qd, params, *, gravity: float = -9.81, f_ext=None, wrench_convention=None,
                                    _convention=None):
        """Inverse-dynamics bias c = ID(q, qd, qdd=0), differentiable w.r.t. the
        per-link inertial parameters ``params`` (π) as well as ``q``/``qd``.

        ``params``: (B, 10*NUM_BODIES) — per-link [m, m*c(3), I_O(6)] in the
        parser's origin-frame basis (same as ``RBDReference._regressor`` and the
        ``inverse_dynamics_regressor`` Y). The FORWARD value is independent of
        ``params`` (the compiled ``.so`` carries the baked-in inertia); the op
        exists so ``jax.grad``/``jax.vjp`` can flow the analytic
        ``∂c/∂π = Y(q,qd,qdd=0)`` (regressor) to ``params``. This is the
        linearization of the bias around the compiled model — the outer-loop
        system-ID gradient. ``q``/``qd`` gradients are unchanged. First derivatives
        only: a second differentiation that needs the derivative of a kernel result
        in ``params`` raises ``NotImplementedError``.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention, the value is :py:meth:`inverse_dynamics` at zero MuJoCo
        acceleration and every cotangent is in MuJoCo coordinates. A load is not
        accepted there.

        Returns (B, NV). ``jax.vmap``-able over the leading batch axis.
        """
        convention = self._resolve_convention(_convention)
        self._refuse_world_wrench("inverse_dynamics_wrt_params", f_ext, wrench_convention, convention)
        self._refuse_mjx_f_ext("inverse_dynamics", f_ext, convention)
        (q, qd) = self._prep_2d("inverse_dynamics_wrt_params", q, qd)
        import jax.numpy as jnp
        params = jnp.asarray(params, dtype=self._np_dt)
        _check_params_shape("inverse_dynamics_wrt_params", q.shape, params.shape, self.num_bodies)
        return self._differentiable(convention)["inverse_dynamics_wrt_params"](
            gravity, q, qd, self._f_ext_or_zeros(q, f_ext), params)

    def forward_dynamics_wrt_params(self, q, qd, u, params, *, gravity: float = -9.81, f_ext=None, wrench_convention=None,
                                    _convention=None):
        """Forward dynamics qdd = FD(q, qd, u), differentiable w.r.t. the per-link
        inertial parameters ``params`` (π) as well as ``q``/``qd``/``u``.

        ``params``: (B, 10*NUM_BODIES) — see :meth:`inverse_dynamics_wrt_params`.
        The forward value is independent of ``params`` (baked-in inertia); the
        VJP flows the analytic ``∂qdd/∂π = -M⁻¹·Y`` (the
        ``forward_dynamics_parameter_gradient`` kernel) to ``params``.
        ``q``/``qd``/``u`` gradients are unchanged. First derivatives only: a second
        differentiation that needs the derivative of a kernel result in ``params``
        raises ``NotImplementedError``.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``u`` are
        MuJoCo-convention, the value is :py:meth:`forward_dynamics` there and every
        cotangent is in MuJoCo coordinates. A load is not accepted there.

        Returns (B, NV). ``jax.vmap``-able over the leading batch axis.
        """
        convention = self._resolve_convention(_convention)
        self._refuse_world_wrench("forward_dynamics_wrt_params", f_ext, wrench_convention, convention)
        self._refuse_mjx_f_ext("forward_dynamics", f_ext, convention)
        (q, qd, u) = self._prep_2d("forward_dynamics_wrt_params", q, qd, u)
        import jax.numpy as jnp
        params = jnp.asarray(params, dtype=self._np_dt)
        _check_params_shape("forward_dynamics_wrt_params", q.shape, params.shape, self.num_bodies)
        return self._differentiable(convention)["forward_dynamics_wrt_params"](
            gravity, q, qd, u, self._f_ext_or_zeros(q, f_ext), params)

    def inverse_dynamics_regressor(self, q, qd, qdd=None, *, gravity: float = -9.81,
                                   _convention=None):
        """Joint-torque regressor Y with τ = Y·π (∂τ/∂π). Returns
        (B, NV, 10*NUM_BODIES). ``qdd=None`` ⇒ zeros (the bias regressor used by
        :meth:`inverse_dynamics_wrt_params`). Row-major (NV, 10*NB) per sample;
        the per-link basis is [m, m*c(3), I_O(6)].

        With ``output_convention="mujoco"`` (floating base) the base-linear rows are
        rotated to the mjx frame (same covector transform as the τ value)."""
        import jax
        import jax.numpy as jnp
        target = self._mt(_convention,
            "inverse_dynamics_regressor", "grid_rbd_jax_inverse_dynamics_regressor")
        if qdd is None:
            qdd = jnp.zeros_like(jnp.asarray(qd, dtype=self._np_dt))
        (q, qd, qdd) = self._prep_2d("inverse_dynamics_regressor", q, qd, qdd)
        nv, npar = self.num_vel, 10 * self.num_bodies
        flat = self._ffi(target, self._out(q, nv * npar), vmap_method="broadcast_all")(
            q, qd, qdd, gravity=self._np_dt(gravity))
        return self._shape_out("inverse_dynamics_regressor", flat)

    def forward_dynamics_parameter_gradient(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None,
                                            _convention=None):
        """FD inertial-parameter gradient ∂qdd/∂π = -M⁻¹·Y. Returns
        (B, NV, 10*NUM_BODIES), row-major (NV, 10*NB) per sample.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``u`` are
        MuJoCo-convention and the rows are those of ``qacc``: the base-linear rows
        are in the world frame. A load is not accepted there."""
        convention = self._resolve_convention(_convention)
        self._refuse_world_wrench("forward_dynamics_parameter_gradient", f_ext, wrench_convention, convention)
        if self._mjx_active(convention):
            self._refuse_mjx_f_ext("forward_dynamics", f_ext, convention)
            return self._parameter_gradient_mujoco(q, qd, u, gravity, convention)
        import jax
        import jax.numpy as jnp
        target = _register_method_target(
            self._so_path, self._cache_key,
            "forward_dynamics_parameter_gradient",
            "grid_rbd_jax_forward_dynamics_parameter_gradient")
        (q, qd, u) = self._prep_2d("forward_dynamics_parameter_gradient", q, qd, u)
        nv, npar = self.num_vel, 10 * self.num_bodies
        flat = self._ffi(target, self._out(q, nv * npar), vmap_method="broadcast_all")(
            q, qd, u, self._f_ext_or_zeros(q, f_ext), gravity=self._np_dt(gravity))
        return self._shape_out("forward_dynamics_parameter_gradient", flat)

    def armature_regressor(self, qdd):
        """Compact diag(qdd) S; JIT-compatible and differentiable in qdd."""
        import jax.numpy as jnp
        qdd = jnp.asarray(qdd, dtype=self._np_dt)
        if qdd.ndim < 1 or qdd.shape[-1] != self.num_vel:
            raise ValueError("qdd must have final dimension num_vel")
        return qdd[..., :, None] * jnp.eye(self.num_vel, dtype=qdd.dtype)[:, jnp.asarray(self.armature_slots, dtype=jnp.int32)]

    def forward_dynamics_armature_gradient(self, q, qd, u, *, gravity=-9.81, f_ext=None, wrench_convention=None):
        """Explicit pin-frame dqdd/dalpha from one model admission, (...,nv,n_a).

        Higher derivatives through this explicit sensitivity are not provided.
        """
        self._refuse_world_wrench("forward_dynamics_armature_gradient", f_ext, wrench_convention, None)
        if self._mjx_active(None):
            raise NotImplementedError("armature sensitivity requires pinocchio convention")
        target = _register_method_target(self._so_path, self._cache_key,
            "forward_dynamics_armature_gradient", "grid_rbd_jax_forward_dynamics_armature_gradient")
        q, qd, u = self._prep_2d("forward_dynamics_armature_gradient", q, qd, u)
        forces = self._f_ext_or_zeros(q, f_ext)
        flat = self._ffi(target, self._out(q, self.num_vel * self.num_armature_params),
                         vmap_method="broadcast_all")(q, qd, u, forces, gravity=self._np_dt(gravity))
        return flat.reshape(flat.shape[:-1] + (self.num_vel, self.num_armature_params))

    def aba(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """qdd = aba(q, qd, u) via the articulated body algorithm. Returns (B, NV).

        ``f_ext`` (optional): per-body external forces ``(B, 6*num_bodies)`` (see
        the numpy handle); ``None`` is passed as explicit zeros internally.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``u`` are
        MuJoCo-convention and the returned ``qdd`` is in the mjx frame.

        ``wrench_convention``: layout of ``f_ext`` on the MuJoCo interfaces, as in
        :py:meth:`inverse_dynamics` (world-fixed ``xfrc_applied`` rows by default there)."""
        if self._world_load("aba", f_ext, wrench_convention, _convention, point):
            return self._world_value("aba", (q, qd, u), gravity, f_ext, point, _convention)
        (q, qd, u) = self._prep_2d("aba", q, qd, u)
        self._refuse_mjx_f_ext("aba", f_ext, _convention)
        return self._differentiable(self._resolve_convention(_convention))["aba"](
            gravity, q, qd, u, self._f_ext_or_zeros(q, f_ext))

    def crba(self, q, *, _convention=None):
        """Mass matrix M(q) via composite rigid body algorithm. Returns (B, NV, NV).

        Tangent-space (pinocchio-convention) mass matrix. FIXED base: NV == NJ
        (shape unchanged); FLOATING base: NV < NJ (the kernel writes NUM_VEL*NUM_VEL).

        With ``output_convention="mujoco"`` (floating base) the returned M is the
        mjx-frame mass matrix (G M G^T congruence, written full dense)."""
        import jax
        import jax.numpy as jnp
        target = self._mt(_convention, "crba", "grid_rbd_jax_crba")
        (q,) = self._prep_2d("crba", q)
        nv = self.num_vel
        flat = self._ffi(target, self._out(q, nv * nv), vmap_method="broadcast_all")(
            q)
        return self._shape_out("crba", flat)

    # ─── centroidal / energy / kinematics value methods (numpy-handle parity) ──
    #
    # Mirror the numpy RobotHandle's centroidal / energy / regressor / frame
    # methods exactly (same FFI symbols `grid_rbd_jax_<method>`, same
    # gravity/int attrs, same output reshape). Forward-only (no custom_vjp),
    # matching the numpy surface. The reshapes are copied VERBATIM from
    # `_handle.py` (the oracle) with the leading batch dim taken from
    # ``q.shape[:-1]`` so they also compose under ``jax.vmap``.

    def generalized_gravity(self, q, *, gravity: float = -9.81, _convention=None):
        """Generalized gravity torque g(q) = RNEA(q, 0, 0). Returns (B, NV).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned g is in the mjx frame (base rows rotated in-kernel)."""
        import jax
        target = self._mt(_convention, "generalized_gravity", "grid_rbd_jax_generalized_gravity")
        (q,) = self._prep_2d("generalized_gravity", q)
        nv = self.num_vel
        return self._ffi(target, self._out(q, nv), vmap_method="broadcast_all")(
            q, gravity=self._np_dt(gravity))

    def nonlinear_effects(self, q, qd, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Nonlinear (bias) effects c(q,qd) = RNEA(q, qd, 0). Returns (B, NV).
        Forward only: ``inverse_dynamics(q, qd)`` returns the same bias and is
        differentiable.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention and the returned bias matches MuJoCo's ``qfrc_bias``."""
        if self._world_load("nonlinear_effects", f_ext, wrench_convention, _convention, point):
            return self._world_value("nonlinear_effects", (q, qd), gravity, f_ext, point, _convention)
        self._refuse_mjx_f_ext("nonlinear_effects", f_ext, _convention)
        import jax
        target = self._mt(_convention, "nonlinear_effects", "grid_rbd_jax_nonlinear_effects")
        (q, qd) = self._prep_2d("nonlinear_effects", q, qd)
        nv = self.num_vel
        return self._ffi(target, self._out(q, nv), vmap_method="broadcast_all")(
            q, qd, self._f_ext_or_zeros(q, f_ext), gravity=self._np_dt(gravity))

    def energy(self, q, qd, *, gravity: float = -9.81, _convention=None):
        """Kinetic / potential / mechanical energy. Returns (B, 3) = [KE, PE, KE+PE].

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention; the energies are frame-INVARIANT (inputs converted in-kernel)."""
        return self._direct_call(
            "energy", _convention, q, qd, gravity=gravity, width=3)

    def com(self, q, *, _convention=None):
        """Center-of-mass world position p_com and CoM Jacobian J_com.

        Returns ``(p_com, J_com)`` where ``p_com`` is ``(B, 3)`` and ``J_com``
        is ``(B, 3, NV)`` = ``d(p_com)/dv``. The FFI returns one flat ``(B, 3 + 3*NV)``
        buffer ``[p_com(3); J_com(3 x NV col-major)]`` (split mirrors the numpy handle).

        With ``output_convention="mujoco"`` (floating base) ``p_com`` is invariant
        and the ``J_com`` columns are reframed (computed in-kernel)."""
        return self._direct_call(
            "com", _convention, q, width=3 + 3 * self.num_vel, shape_output=True)

    def ccrba(self, q, qd, *, _convention=None):
        """Centroidal momentum matrix A (6 x NV) and momentum h = A·qd (6,).

        Returns ``(A, h)`` where ``A`` is ``(B, 6, NV)`` and ``h`` is ``(B, 6)``.
        The FFI returns one flat ``(B, 6*NV + 6)`` buffer ``[A(6 x NV col-major); h(6)]``.

        With ``output_convention="mujoco"`` (floating base) ``h`` is invariant and
        the ``A`` columns are reframed (computed in-kernel)."""
        return self._direct_call(
            "ccrba", _convention, q, qd, width=6 * self.num_vel + 6, shape_output=True)

    def dccrba(self, q, *, _convention=None):
        """dCCRBA tensor ∂A/∂q, shape ``(B, 6, NV, NV)`` indexed
        ``[:, :, k, i] = ∂A[:, k]/∂q_i`` (Pinocchio centroidal convention).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned tensor is the dA/dq of the mjx CMM (same layout)."""
        return self._direct_call(
            "dccrba", _convention, q, width=6 * self.num_vel * self.num_vel, shape_output=True)

    def cmm_time_variation(self, q, qd, *, _convention=None):
        """Centroidal-momentum-matrix time variation Ȧ = dA(q(t))/dt, shape
        ``(B, 6, NV)`` = ``Σ_i (∂A/∂q_i)·qd_i``.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention and Ȧ has its columns reframed (computed in-kernel)."""
        return self._direct_call(
            "cmm_time_variation", _convention, q, qd, width=6 * self.num_vel, shape_output=True)

    def coriolis_matrix(self, q, qd, *, _convention=None):
        """Coriolis matrix C(q,qd). Returns ``(B, NV, NV)`` row-major, with
        ``C·qd + g(q) = nonlinear_effects(q, qd)`` (gravity unused by C; the
        kwarg mirrors the host wrapper signature).

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention and the returned ``C`` is the mjx-frame Coriolis matrix."""
        return self._direct_call(
            "coriolis_matrix", _convention, q, qd, width=self.num_vel * self.num_vel, shape_output=True)

    def kinetic_energy_regressor(self, q, qd, *, _convention=None):
        """Kinetic-energy regressor y_KE, length ``10*num_bodies``, with
        ``KE = y_KE · π``. Returns ``(B, 10*num_bodies)`` (gravity unused).

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention; the regressor is frame-INVARIANT (inputs converted in-kernel)."""
        return self._direct_call(
            "kinetic_energy_regressor", _convention, q, qd, width=10 * self.num_bodies)

    def potential_energy_regressor(self, q, *, gravity: float = -9.81, _convention=None):
        """Potential-energy regressor y_PE, length ``10*num_bodies``, with
        ``PE = y_PE · π`` (PE uses ``gravity``). Returns ``(B, 10*num_bodies)``.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        the regressor is frame-INVARIANT (input converted in-kernel)."""
        return self._direct_call(
            "potential_energy_regressor", _convention, q, gravity=gravity, width=10 * self.num_bodies)

    def frame_jacobian(self, q, *, target_jid=None, reference_frame=None, _convention=None):
        """Geometric Jacobian (6 x NV, ``[linear; angular]``) of a frame.
        Returns ``(B, 6, NV)``.

        ``target_jid`` selects the frame's joint id (default: the leaf
        end-effector joint baked at codegen time). ``reference_frame`` is
        ``'LOCAL'`` (0), ``'WORLD'`` (1), or ``'LOCAL_WORLD_ALIGNED'`` (2, the
        default), or the equivalent int — passed as int64 FFI attrs.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned Jacobian is column-reframed ``J G⁻¹`` (mjx frame)."""
        return self._direct_call(
            "frame_jacobian", _convention, q, frame=(target_jid, reference_frame), width=6 * self.num_vel, shape_output=True)

    def frame_jacobian_dot(self, q, qd, *, target_jid=None, reference_frame=None, _convention=None):
        """Time derivative Jdot of :py:meth:`frame_jacobian` along v = qd
        (6 x NV, ``[linear; angular]``). Returns ``(B, 6, NV)``.

        ``target_jid`` / ``reference_frame`` are runtime int64 FFI attrs (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``); see :py:meth:`frame_jacobian`.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention and Jdot is column-reframed (mjx frame)."""
        return self._direct_call(
            "frame_jacobian_dot", _convention, q, qd, frame=(target_jid, reference_frame), width=6 * self.num_vel, shape_output=True)

    def frame_velocity(self, q, qd, *, target_jid=None, reference_frame=None, _convention=None):
        """Frame twist ``v = J(q) qd`` (``[linear; angular]``) in the chosen
        reference frame. Returns ``(B, 6)``.

        ``target_jid`` / ``reference_frame`` are runtime int64 FFI attrs (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``); see :py:meth:`frame_jacobian`.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention inputs; the twist is a frame quantity, so it is not
        reframed."""
        return self._direct_call(
            "frame_velocity", _convention, q, qd, frame=(target_jid, reference_frame), width=6, shape_output=True)

    def frame_acceleration(self, q, qd, qdd, *, target_jid=None, reference_frame=None, _convention=None):
        """Frame acceleration ``a = J(q) qdd + Jdot(q, qd) qd`` (``[linear;
        angular]``), the time derivative of the twist measured in the chosen
        reference frame (classical acceleration in ``LOCAL_WORLD_ALIGNED``).
        Returns ``(B, 6)``. ``qdd`` is required.

        ``target_jid`` / ``reference_frame`` are runtime int64 FFI attrs (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``); see :py:meth:`frame_jacobian`.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``qdd``
        are MuJoCo-convention inputs; the acceleration is not reframed."""
        return self._direct_call(
            "frame_acceleration", _convention, q, qd, qdd, frame=(target_jid, reference_frame), width=6, shape_output=True)

    def frame_velocity_gradient(self, q, qd, *, target_jid=None, reference_frame=None, _convention=None):
        """``[dv/dq | dv/dqd]`` of :py:meth:`frame_velocity` as ``(B, 6, 2*NV)``
        (the second block is the frame Jacobian), in the local tangent chart;
        forward only. See the NumPy handle for the frame conventions.

        ``target_jid`` / ``reference_frame`` are runtime int64 FFI attrs (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``)."""
        return self._direct_call(
            "frame_velocity_gradient", _convention, q, qd, frame=(target_jid, reference_frame), width=12 * self.num_vel, shape_output=True)

    def frame_acceleration_gradient(self, q, qd, qdd, *, target_jid=None, reference_frame=None, _convention=None):
        """``[da/dq | da/dqd | da/dqdd]`` of :py:meth:`frame_acceleration` as
        ``(B, 6, 3*NV)`` (the last block is the frame Jacobian), in the local
        tangent chart; forward only. ``qdd`` is required.

        ``target_jid`` / ``reference_frame`` are runtime int64 FFI attrs (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``)."""
        return self._direct_call(
            "frame_acceleration_gradient", _convention, q, qd, qdd, frame=(target_jid, reference_frame), width=18 * self.num_vel, shape_output=True)

    def osc_inertia(self, q, *, _convention=None):
        """Operational-space (task) inertia Lambda = (J·M⁻¹·Jᵀ)⁻¹ (6 x 6) for
        the leaf-EE frame (LWA). Returns ``(B, 6, 6)``.

        With ``output_convention="mujoco"`` the MuJoCo ``q`` is reordered before the
        kinematics build (Lambda is otherwise frame-INVARIANT)."""
        return self._direct_call(
            "osc_inertia", _convention, q, width=36, shape_output=True)

    def end_effector_pose(self, q, *, _convention=None):
        """End-effector pose [xyz, rpy] per EE. Returns (B, 6*NUM_EES).

        Differentiable (``jax.grad`` / ``jax.jacobian`` / ``jax.vjp`` w.r.t.
        ``q``) via GRiD's analytic ``end_effector_pose_gradient`` (tangent-space
        Jacobian), and ``jax.vmap``-able over the leading batch axis.
        """
        (q,) = self._prep_2d("end_effector_pose", q)
        return self._differentiable(self._resolve_convention(_convention))["end_effector_pose"](q)

    def end_effector_pose_gradient(self, q, *, _convention=None):
        """End-effector pose Jacobian d/dv (TANGENT space, pinocchio convention).

        Returns (B, 6*NUM_EES, NV). On a floating base the first six columns
        are the base velocity ``[v; omega]`` (linear 0:3, angular 3:6), the
        order of ``qd``, not derivatives in the quaternion components.
        Fixed-base shape is unchanged (NV == NJ).

        The kernel writes a column-major (6, NEE*NV) buffer per timestep;
        we mirror the plain wrapper's reshape/transpose to the row-major
        (6*NEE, NV) convention.

        With ``output_convention="mujoco"`` (floating base) the base-velocity
        Jacobian columns are reframed to the mjx free-joint tangent (J·G^-1)."""
        import jax
        import jax.numpy as jnp
        target = self._mt(_convention,
            "end_effector_pose_gradient", "grid_rbd_jax_end_effector_pose_gradient")
        (q,) = self._prep_2d("end_effector_pose_gradient", q)
        nee = self.num_ees
        nv = self.num_vel
        out_type = self._out(q, 6 * nee * nv)
        raw = self._ffi(target, out_type, vmap_method="broadcast_all")(q)
        return self._shape_out("end_effector_pose_gradient", raw)

    def end_effector_pose_hessian(self, q, *, _convention=None):
        """End-effector pose Hessian d^2(pose)/dv^2 (tangent space, pinocchio convention).
        Returns (B, 6*NUM_EES, NV, NV). For fixed-base NV == NJ; for floating-base
        the (NV, NV) block indexes spatial twist components.

        With ``output_convention="mujoco"`` (floating base) the base-tangent indices
        are reframed to the mjx free-joint convention."""
        import jax
        import jax.numpy as jnp
        target = self._mt(_convention,
            "end_effector_pose_hessian", "grid_rbd_jax_end_effector_pose_hessian")
        (q,) = self._prep_2d("end_effector_pose_hessian", q)
        nee = self.num_ees
        nv = self.num_vel
        out_type = self._out(q, 6 * nee * nv * nv)
        flat = self._ffi(target, out_type, vmap_method="broadcast_all")(q)
        return self._shape_out("end_effector_pose_hessian", flat)

    def end_effector_pose_runtime(self, q, ee_joint_names=None, ee_offsets=None,
                                  *, _convention=None):
        """Runtime-target multi-EE pose ``[xyz; rpy]`` at an offset point.

        Mirrors :py:meth:`grid_rbd.RobotHandle.end_effector_pose_runtime`:
        ``ee_joint_names`` (None => all leaf joints, or a str / list of joint
        names) selects the EE frames; ``ee_offsets`` (None => frame origin, or one
        ``[x,y,z]`` / ``[x,y,z,1]`` / 4x4 SE(3) tool transform per EE) shifts the
        measurement point. The single-target FFI op is looped over the resolved
        jid list (``target_jid`` + the 16-float col-major ``xtool`` are static FFI
        attrs) and stacked.

        Returns ``(..., NUM_EE, 6)``. Forward-only (no autograd).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        the world pose VALUE is frame-invariant."""
        import jax
        import jax.numpy as jnp
        target = self._mt(_convention,
            "end_effector_pose_runtime", "grid_rbd_jax_end_effector_pose_runtime")
        jids = self._base._resolve_ee_jids(ee_joint_names)
        offsets = self._base._normalize_ee_offsets(ee_offsets, len(jids))
        (q,) = self._prep_2d("end_effector_pose_runtime", q)
        out_type = self._out(q, 6)
        per_ee = []
        for jid, off in zip(jids, offsets):
            # off is the 16-float col-major X_tool from _normalize_ee_offsets;
            # pass ALL 16 (translation lives at [12..14], not [0..2]).
            xtool = np.ascontiguousarray(np.asarray(off, dtype=np.float32).reshape(-1))
            raw = self._ffi(target, out_type, vmap_method="broadcast_all")(
                q, target_jid=np.int64(int(jid)), xtool=xtool)
            per_ee.append(raw)  # (..., 6)
        return jnp.stack(per_ee, axis=-2)  # (..., NUM_EE, 6)

    def end_effector_pose_gradient_runtime(self, q, ee_joint_names=None, ee_offsets=None,
                                           *, _convention=None):
        """Runtime-target multi-EE pose gradient ``d[xyz; rpy]/dv`` (6 x NV) at an
        offset point. Same ``ee_joint_names`` / ``ee_offsets`` semantics as
        :py:meth:`end_effector_pose_runtime`; mirrors
        :py:meth:`grid_rbd.RobotHandle.end_effector_pose_gradient_runtime`.

        The kernel writes a column-major ``(B, 6*NV)`` per target; we reshape
        ``(..., NV, 6)`` then transpose to ``(..., 6, NV)`` and stack.

        Returns ``(..., NUM_EE, 6, NV)``. Forward-only (no autograd).

        With ``output_convention="mujoco"`` (floating base) the base-linear columns
        are reframed by R^T in-kernel (column-reframe class)."""
        import jax
        import jax.numpy as jnp
        target = self._mt(_convention, "end_effector_pose_gradient_runtime",
            "grid_rbd_jax_end_effector_pose_gradient_runtime")
        jids = self._base._resolve_ee_jids(ee_joint_names)
        offsets = self._base._normalize_ee_offsets(ee_offsets, len(jids))
        (q,) = self._prep_2d("end_effector_pose_gradient_runtime", q)
        nv = self.num_vel
        out_type = self._out(q, 6 * nv)
        per_ee = []
        for jid, off in zip(jids, offsets):
            xtool = np.ascontiguousarray(np.asarray(off, dtype=np.float32).reshape(-1))
            raw = self._ffi(target, out_type, vmap_method="broadcast_all")(
                q, target_jid=np.int64(int(jid)), xtool=xtool)
            per_ee.append(self._shape_out("end_effector_pose_gradient_runtime", raw))
        return jnp.stack(per_ee, axis=-3)  # (..., NUM_EE, 6, NV)

    def inverse_dynamics_gradient(self, q, qd, qdd=None, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None,
                                  _convention=None):
        """∂c/∂(q, qd) — concatenated [dc_dq | dc_dqd]. Returns (B, NV, 2*NV),
        tangent-space (pinocchio) convention. FIXED base: NV == NJ (unchanged);
        FLOATING base: NV < NJ (the kernel writes nv x 2nv).

        Matches the plain wrapper layout: GRiD writes (2, NV, NV) column-major
        blocks; we reshape/transpose/concat to row-major (NV, 2*NV).

        ``qdd=None`` (default) ⇒ the bias gradient ∂(h−g)/∂(q,qd); pass a nonzero
        ``qdd`` to include ∂(M·qdd)/∂q. JAX has no optional buffers, so ``None``
        is passed as explicit zeros internally (byte-identical to the bias path).

        ``f_ext`` (optional, ``(B, 6*num_bodies)`` body-local wrenches, same as
        the numpy/torch surfaces): the Jacobian is taken AT that force.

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
        import jax
        import jax.numpy as jnp
        self._refuse_mjx_f_ext("inverse_dynamics_gradient", f_ext, _convention)
        target = self._mt(_convention,
            "inverse_dynamics_gradient", "grid_rbd_jax_inverse_dynamics_gradient")
        if qdd is None:
            (q, qd) = self._prep_2d("inverse_dynamics_gradient", q, qd)
            qdd_b = jnp.zeros_like(qd)
        else:
            (q, qd, qdd_b) = self._prep_2d("inverse_dynamics_gradient", q, qd, qdd)
        nv = self.num_vel
        out_type = self._out(q, 2 * nv * nv)
        raw = self._ffi(target, out_type, vmap_method="broadcast_all")(
            q, qd, qdd_b, self._f_ext_or_zeros(q, f_ext), gravity=self._np_dt(gravity))
        return self._shape_out("inverse_dynamics_gradient", raw)

    def forward_dynamics_gradient(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None,
                                  _convention=None):
        """∂qdd/∂(q, qd) — concatenated [df_dq | df_dqd]. Returns (B, NV, 2*NV),
        tangent-space (pinocchio) convention. FIXED base: NV == NJ (unchanged);
        FLOATING base: NV < NJ (the kernel writes nv x 2nv).

        ``f_ext`` (optional, ``(B, 6*num_bodies)`` body-local wrenches, same as
        the numpy/torch surfaces): the Jacobian is taken AT that force.

        With ``output_convention="mujoco"`` (floating base) the gradient is the
        mjx-convention Jacobian.

        ``wrench_convention``: layout of ``f_ext`` on the MuJoCo interfaces, as in
        :py:meth:`inverse_dynamics_gradient`."""
        if self._world_load("forward_dynamics_gradient", f_ext, wrench_convention, _convention, point):
            return self._world_delegate(
                "forward_dynamics_gradient", (q, qd, u), f_ext,
                lambda *a: self._base.forward_dynamics_gradient(*a[:-1], gravity=gravity, f_ext=a[-1],
                                            wrench_convention="mujoco_world_com", point=point, _convention="mujoco"))
        import jax
        import jax.numpy as jnp
        self._refuse_mjx_f_ext("forward_dynamics_gradient", f_ext, _convention)
        target = self._mt(_convention,
            "forward_dynamics_gradient", "grid_rbd_jax_forward_dynamics_gradient")
        (q, qd, u) = self._prep_2d("forward_dynamics_gradient", q, qd, u)
        nv = self.num_vel
        out_type = self._out(q, 2 * nv * nv)
        raw = self._ffi(target, out_type, vmap_method="broadcast_all")(
            q, qd, u, self._f_ext_or_zeros(q, f_ext), gravity=self._np_dt(gravity))
        return self._shape_out("forward_dynamics_gradient", raw)

    def idsva_so(self, q, qd, qdd=None, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Second-order inverse dynamics at joint acceleration ``qdd``.

        Returns a :class:`grid_rbd.SecondOrderID` NamedTuple of 4 jax.Arrays
        each shape (B, NV, NV, NV): (d2tau_dqdq, d2tau_dvdq, d2tau_dvdv, dM_dq).
        (A plain tuple — positional unpacking / indexing still work.) Uses the
        codegen-time dispatcher (body-frame fixed-base, world-frame floating-base).

        ``qdd=None`` ⇒ zero acceleration (explicit zeros are passed so the
        result never depends on a stale device buffer from a prior call).

        With ``output_convention="mujoco"`` (floating base) all four tensors are in
        the mjx convention (the kernel transforms every slab).
        """
        if self._world_load("idsva_so", f_ext, wrench_convention, _convention, point):
            return self._world_delegate(
                "idsva_so", (q, qd) if qdd is None else (q, qd, qdd), f_ext,
                lambda *a: self._base.idsva_so(*a[:-1], gravity=gravity, f_ext=a[-1],
                                            wrench_convention="mujoco_world_com", point=point, _convention="mujoco"))
        import jax
        import jax.numpy as jnp
        self._refuse_mjx_f_ext("idsva_so", f_ext, _convention)
        target = self._mt(_convention, "idsva_so", "grid_rbd_jax_idsva_so")
        if qdd is None:
            qdd = jnp.zeros_like(jnp.asarray(qd, dtype=self._np_dt))
        (q, qd, qdd) = self._prep_2d("idsva_so", q, qd, qdd)
        nv = self.num_vel
        out_type = self._out(q, 4 * nv ** 3)
        flat = self._ffi(target, out_type, vmap_method="broadcast_all")(
            q, qd, qdd, self._f_ext_or_zeros(q, f_ext), gravity=self._np_dt(gravity))
        return SecondOrderID(*self._shape_out("idsva_so", flat))

    def fdsva_so(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Second-order forward dynamics.

        Returns a :class:`grid_rbd.SecondOrderFD` NamedTuple of 4 jax.Arrays
        each shape (B, NV, NV, NV) (a plain tuple, so positional unpacking /
        indexing still work). Uses the same scratch buffer (``d_idsva_so``) as
        ``idsva_so``, so the two methods cannot run concurrently on the same handle.

        With ``output_convention="mujoco"`` (floating base) all four tensors are in
        the mjx convention.
        """
        if self._world_load("fdsva_so", f_ext, wrench_convention, _convention, point):
            return self._world_delegate(
                "fdsva_so", (q, qd, u), f_ext,
                lambda *a: self._base.fdsva_so(*a[:-1], gravity=gravity, f_ext=a[-1],
                                            wrench_convention="mujoco_world_com", point=point, _convention="mujoco"))
        import jax
        import jax.numpy as jnp
        # mjx fdsva_so LANDED: _mt routes to grid_rbd_jax_fdsva_so_mujoco (the
        # MUJOCO_OUTPUT=true kernel; epilogue recomputes Minv/qdd/dqdd_du fresh into a
        # disjoint scratch band — the §1g/§1h liveness bug is fixed).
        self._refuse_mjx_f_ext("fdsva_so", f_ext, _convention)
        target = self._mt(_convention, "fdsva_so", "grid_rbd_jax_fdsva_so")
        (q, qd, u) = self._prep_2d("fdsva_so", q, qd, u)
        nv = self.num_vel
        out_type = self._out(q, 4 * nv ** 3)
        flat = self._ffi(target, out_type, vmap_method="broadcast_all")(
            q, qd, u, self._f_ext_or_zeros(q, f_ext), gravity=self._np_dt(gravity))
        return SecondOrderFD(*self._shape_out("fdsva_so", flat))

    def integrator(self, q, qd, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81,
                   f_ext=None, wrench_convention=None, point=None, _convention=None):
        """One integration step. Returns (B, NUM_POS + NUM_VEL).

        ``dt`` and the integrator type are passed as FFI attributes (runtime
        scalars); gravity is the signed gravitational acceleration (default -9.81).

        Differentiable in ``q``, ``qd`` and ``u``, and in a link-frame ``f_ext``
        for the schemes that evaluate the dynamics once (``euler``,
        ``semi_implicit_euler``, ``constant_acceleration``); a multistage scheme
        raises when that cotangent is requested.

        With ``output_convention="mujoco"`` (floating base) inputs/outputs are
        MuJoCo-convention (global-additive base retract + reframed base velocity).

        ``wrench_convention``: layout of ``f_ext`` on the MuJoCo interfaces, as in
        :py:meth:`inverse_dynamics`. A world-fixed load is converted again at every
        stage configuration, on the device, and the step is differentiable to first
        order with the load held fixed in the world (a multistage scheme on scalar
        joints only).
        """
        if self._world_load("integrator", f_ext, wrench_convention, _convention, point):
            return self._world_step("integrator", q, qd, u, dt, integrator_type, gravity, f_ext, point, _convention)
        self._refuse_mjx_f_ext("integrator", f_ext, _convention)
        import jax
        import jax.numpy as jnp
        (q, qd, u) = self._prep_2d("integrator", q, qd, u)
        # Differentiable route (A4-1 vjp table): custom_vjp backed by the
        # analytic integrator_gradient, on every base (the floating and
        # spherical charts since 2026-11-03). Primal path = the same FFI call.
        return self._differentiable(self._resolve_convention(_convention))["integrator"](
            float(gravity), float(dt), int(_integrator_code(integrator_type)), q, qd, u, self._f_ext_or_zeros(q, f_ext))

    def integrator_gradient(self, q, qd, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81,
                            f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Gradient of the integrator step. Returns (B, 2*NV, 3*NV) — column
        blocks [d/dq | d/dqd | d/du] in tangent space.

        With ``output_convention="mujoco"`` (floating base) the state-transition
        Jacobian is in the mjx convention (retract tangent + reframed velocity)."""
        if self._world_load("integrator_gradient", f_ext, wrench_convention, _convention, point):
            return self._world_delegate(
                "integrator_gradient", (q, qd, u), f_ext,
                lambda *a: self._base.integrator_gradient(*a[:-1], dt, integrator_type=integrator_type, gravity=gravity, f_ext=a[-1],
                                            wrench_convention="mujoco_world_com", point=point, _convention="mujoco"))
        self._refuse_mjx_f_ext("integrator_gradient", f_ext, _convention)
        import jax
        import jax.numpy as jnp
        target = self._mt(_convention,
            "integrator_gradient", "grid_rbd_jax_integrator_gradient")
        (q, qd, u) = self._prep_2d("integrator_gradient", q, qd, u)
        nv = self.num_vel
        # vmap-able since 2026-09-09 (was a hard-coded 2-D ShapeDtypeStruct).
        out_type = self._out(q, 2 * nv * 3 * nv)
        flat = self._ffi(target, out_type, vmap_method="broadcast_all")(
            q, qd, u, self._f_ext_or_zeros(q, f_ext), dt=self._np_dt(dt), it=np.int64(_integrator_code(integrator_type)),
            gravity=self._np_dt(gravity))
        # h_dAB is (2*NV x 3*NV) column-major per timestep → shared out-layout.
        return self._shape_out("integrator_gradient", flat)

    # ─── field-standard short aliases ────────────────────────────────────────
    # `rnea`/`fd` are the names roboticists reach for (pinocchio / frax / bard);
    # bind them to the long-named methods (aba / crba / minv already match).
    rnea = inverse_dynamics
    fd = forward_dynamics

    # ─── grid_plant surface (cost / barrier / plant-step) ────────────────────
    #
    # Mirror the numpy RobotHandle plant methods exactly (shapes / fields /
    # gravity / integrator_type). Cost methods return (value, grad, hess);
    # barriers return (value, grad, hess_diag). value is squeezed to (B,) to
    # match the numpy surface.

    def _prep_plant(self, name, **arrays):
        """Cast to the handle dtype, enforce 2D + same batch + max_batch.
        Unlike _prep_2d this allows arbitrary last dims (the plant inputs are
        not all (B, NJ))."""
        import jax.numpy as jnp
        cast = {k: jnp.asarray(v, dtype=self._np_dt) for k, v in arrays.items()}
        first = next(iter(cast.values()))
        if first.ndim != 2:
            raise ValueError(f"{name}: inputs must be 2D (B, N)")
        B = first.shape[0]
        for k, a in cast.items():
            if a.ndim != 2 or a.shape[0] != B:
                raise ValueError(f"{name}: {k} must be 2D with batch={B}; got {a.shape}")
        if B > self.max_batch:
            raise ValueError(f"{name}: batch={B} > max_batch={self.max_batch}")
        # (cast, B): every plant call site unpacks both. This returned only
        # `cast` until 2026-09-09 — `cast, B = ...` silently unpacked the DICT
        # KEYS for 2-input methods and raised for 3-input ones, so the whole
        # jax plant surface was latently broken and provably uncalled; the
        # items-2-4 gate + the plant cross-surface checks now cover it.
        return cast, B

    def _cost_out_types(self, B, n_grad, n_hess):
        import jax
        import jax.numpy as jnp
        return (
            jax.ShapeDtypeStruct((B, 1), self._np_dt),
            jax.ShapeDtypeStruct((B, n_grad), self._np_dt),
            jax.ShapeDtypeStruct((B, n_hess), self._np_dt),
        )

    def quadratic_state_cost(self, x, x_des, Q, *, _convention=None):
        """1/2 sum_i Q_i (x_i - x_des_i)^2 over x=[q;qd]. Returns
        (value (B,), grad (B, NX), hess=diag(Q) (B, NX, NX)).

        With ``output_convention="mujoco"`` (floating base) ``x`` is MuJoCo-convention;
        the value is invariant, the grad base-rotates (covector) and the GN hess is
        the mjx congruence."""
        import jax
        target = self._mt(_convention,
            "plant_quadratic_state_cost", "grid_rbd_jax_plant_quadratic_state_cost")
        cast, B = self._prep_plant("quadratic_state_cost", x=x, x_des=x_des, Q=Q)
        nx = self.num_joints + self.num_vel
        out, grad, hess = self._ffi(target, self._cost_out_types(B, nx, nx * nx))(
            cast["x"], cast["x_des"], cast["Q"])
        return out[:, 0], grad, hess.reshape(B, nx, nx)

    def quadratic_input_cost(self, u, u_des, R):
        """1/2 sum_i R_i (u_i - u_des_i)^2 over u (NV). Returns
        (value (B,), grad (B, NV), hess=diag(R) (B, NV, NV))."""
        import jax
        target = _register_method_target(
            self._so_path, self._cache_key,
            "plant_quadratic_input_cost", "grid_rbd_jax_plant_quadratic_input_cost")
        cast, B = self._prep_plant("quadratic_input_cost", u=u, u_des=u_des, R=R)
        nv = self.num_vel
        out, grad, hess = self._ffi(target, self._cost_out_types(B, nv, nv * nv))(
            cast["u"], cast["u_des"], cast["R"])
        return out[:, 0], grad, hess.reshape(B, nv, nv)

    def _barrier(self, name, symbol, var, lower, upper, mu, n):
        import jax
        import jax.numpy as jnp
        target = _register_method_target(self._so_path, self._cache_key, name, symbol)
        cast, B = self._prep_plant(name, var=var, lower=lower, upper=upper)
        out_types = (
            jax.ShapeDtypeStruct((B, 1), self._np_dt),
            jax.ShapeDtypeStruct((B, n), self._np_dt),
            jax.ShapeDtypeStruct((B, n), self._np_dt),
        )
        out, grad, hdiag = self._ffi(target, out_types)(
            cast["var"], cast["lower"], cast["upper"], mu=np.float32(mu))
        return out[:, 0], grad, hdiag

    def joint_position_barrier(self, var, lower, upper, mu):
        """Log-barrier over NUM_POS positions. Returns
        (value (B,), grad (B, NUM_POS), hess_diag (B, NUM_POS))."""
        return self._barrier("plant_joint_position_barrier",
                             "grid_rbd_jax_plant_joint_position_barrier",
                             var, lower, upper, mu, self.num_joints)

    def joint_velocity_barrier(self, var, lower, upper, mu):
        """Log-barrier over NUM_VEL velocities. See joint_position_barrier."""
        return self._barrier("plant_joint_velocity_barrier",
                             "grid_rbd_jax_plant_joint_velocity_barrier",
                             var, lower, upper, mu, self.num_vel)

    def joint_torque_barrier(self, var, lower, upper, mu):
        """Log-barrier over NUM_VEL torques. See joint_position_barrier."""
        return self._barrier("plant_joint_torque_barrier",
                             "grid_rbd_jax_plant_joint_torque_barrier",
                             var, lower, upper, mu, self.num_vel)

    def plant_step(self, x, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81,
                   f_ext=None, wrench_convention=None, point=None, _convention=None):
        """x_{k+1} = integrator(x_k, u_k, dt). x (B, NX); u (B, NV). Returns (B, NX).

        With ``output_convention="mujoco"`` (floating base) ``x`` is MuJoCo-convention
        and the returned next state is mjx-convention (global-additive base retract).

        ``wrench_convention``: layout of ``f_ext`` on the MuJoCo interfaces, as in
        :py:meth:`integrator`."""
        if self._world_load("plant_step", f_ext, wrench_convention, _convention, point):
            x = self._world_q(x)
            nq = self.num_joints
            return self._world_step("plant_step", x[..., :nq], x[..., nq:], u, dt, integrator_type, gravity,
                                    f_ext, point, _convention)
        self._refuse_mjx_f_ext("plant_step", f_ext, _convention)
        import jax
        import jax.numpy as jnp
        target = self._mt(_convention, "plant_step", "grid_rbd_jax_plant_step")
        cast, B = self._prep_plant("plant_step", x=x, u=u)
        nx = self.num_joints + self.num_vel
        out_type = jax.ShapeDtypeStruct((B, nx), self._np_dt)
        return self._ffi(target, out_type)(
            cast["x"], cast["u"], self._f_ext_or_zeros(cast["x"], f_ext), dt=self._np_dt(dt),
            it=np.int64(_integrator_code(integrator_type)), gravity=self._np_dt(gravity))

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
        import jax
        import jax.numpy as jnp
        target = self._mt(_convention,
            "plant_step_gradient", "grid_rbd_jax_plant_step_gradient")
        cast, B = self._prep_plant("plant_step_gradient", x=x, u=u)
        nv = self.num_vel
        out_type = jax.ShapeDtypeStruct((B, 2 * nv * 3 * nv), self._np_dt)
        flat = self._ffi(target, out_type)(
            cast["x"], cast["u"], self._f_ext_or_zeros(cast["x"], f_ext), dt=self._np_dt(dt),
            it=np.int64(_integrator_code(integrator_type)), gravity=self._np_dt(gravity))
        # (2*NV x 3*NV) column-major per timestep → shared out-layout.
        return self._shape_out("plant_step_gradient", flat)

    def plant_step_hessian(self, x, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81,
                           f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Second-order sensitivity of the step, ``(B, 2*NV, 3*NV, 3*NV)``, with or
        without a load, for Euler and semi-implicit Euler. Computed by the numpy handle
        on concrete arrays and returned as an array of this surface: it has no
        derivative rule here, and a traced or gradient-carrying call raises.
        See :py:meth:`grid_rbd.RobotHandle.plant_step_hessian`."""
        return self._plant_step_hessian(x, u, dt, integrator_type, gravity, f_ext, wrench_convention, point, _convention)

    def ee_pos_cost(self, q, p_des, W, *, _convention=None):
        """End-effector position cost (EE 0). q (B, NQ); p_des/W (B, 3). Returns
        (value (B,), grad_x (B, 2*NV), GN hess_x (B, 2*NV, 2*NV)).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        value invariant, grad covector-rotated, GN hess the mjx congruence."""
        import jax
        target = self._mt(_convention, "plant_ee_pos_cost", "grid_rbd_jax_plant_ee_pos_cost")
        cast, B = self._prep_plant("ee_pos_cost", q=q, p_des=p_des, W=W)
        nx = 2 * self.num_vel
        out, grad, hess = self._ffi(target, self._cost_out_types(B, nx, nx * nx))(
            cast["q"], cast["p_des"], cast["W"])
        return out[:, 0], grad, hess.reshape(B, nx, nx)

    def com_cost(self, q, p_des, W, *, _convention=None):
        """Center-of-mass tracking cost. q (B, NQ); p_des/W (B, 3). Returns
        (value (B,), grad_x (B, 2*NV), GN hess_x (B, 2*NV, 2*NV)).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        value invariant, grad covector-rotated, GN hess the mjx congruence."""
        import jax
        target = self._mt(_convention, "plant_com_cost", "grid_rbd_jax_plant_com_cost")
        cast, B = self._prep_plant("com_cost", q=q, p_des=p_des, W=W)
        nx = 2 * self.num_vel
        out, grad, hess = self._ffi(target, self._cost_out_types(B, nx, nx * nx))(
            cast["q"], cast["p_des"], cast["W"])
        return out[:, 0], grad, hess.reshape(B, nx, nx)

    def momentum_cost(self, q, qd, h_des, W, *, _convention=None):
        """Centroidal-momentum tracking cost. q (B, NQ); qd (B, NV); h_des/W (B, 6).
        Returns (value (B,), grad (B, 2*NV), GN hess (B, 2*NV, 2*NV)) in tangent
        ``[dq | dv]`` order: the full Gauss-Newton derivatives of the residual
        ``A(q)·qd − h_des``, configuration and cross blocks included (built on
        ``dccrba``). An exact cost Hessian is not implied.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention; the value is invariant and the derivatives are pulled
        back through the full input-state Jacobian in-kernel."""
        import jax
        target = self._mt(_convention, "plant_momentum_cost", "grid_rbd_jax_plant_momentum_cost")
        cast, B = self._prep_plant("momentum_cost", q=q, qd=qd, h_des=h_des, W=W)
        nt = 2 * self.num_vel
        out, grad, hess = self._ffi(target, self._cost_out_types(B, nt, nt * nt))(
            cast["q"], cast["qd"], cast["h_des"], cast["W"])
        return out[:, 0], grad, hess.reshape(B, nt, nt)

    # ─── lifecycle ───────────────────────────────────────────────────────────


    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ─── public API ─────────────────────────────────────────────────────────────


def _install_xla_device_pool(base):
    """Carve GRiD's gridData device arena out of XLA's memory pool: allocate
    the slab as a plain ``jnp`` uint8 buffer (held by the shared runtime owner) and
    hand its device address to the .so (RobotHandle.install_device_pool).
    With the slab inside XLA's pool, ``XLA_PYTHON_CLIENT_PREALLOCATE`` can
    stay ON without starving GRiD's allocations (the h1_2 "launch failed"
    class). Falls back to the cudaMalloc path (returning 0) when the arena is
    already initialized or XLA cannot fit the slab."""
    import jax.numpy as jnp

    def _alloc(nbytes):
        buf = jnp.zeros((int(nbytes),), dtype=jnp.uint8)
        buf.block_until_ready()
        try:
            ptr = buf.unsafe_buffer_pointer()
        except AttributeError:
            ptr = buf.__cuda_array_interface__["data"][0]
        return buf, ptr

    return base.install_device_pool(_alloc)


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
) -> JaxRobotHandle:
    """Register a robot for use with JAX.

    ``dtype="float64"`` builds/loads the fp64 .so — methods then take
    and return float64 jax arrays. Requires ``jax.config.update("jax_enable_x64",
    True)`` (checked here; without it jax would silently downcast inputs).

    Compiles + caches the same per-robot ``.so`` that
    :py:func:`grid_rbd.register_robot` uses (cache hit if already
    compiled). Additionally registers JAX FFI targets so the methods
    are callable inside ``jax.jit``.

    ``algorithm_list`` (subset build) is supported: only the requested cores +
    their transitive deps are compiled into the jax surface; calling a method that
    was excluded raises a clean "not built into this robot .so — add to
    algorithm_list and rebuild" error. ``None`` ⇒ the full default profile.

    Returns a :py:class:`JaxRobotHandle`.
    """
    _require_jax()  # fail early with install guidance if jax is missing
    if dtype == "float64":
        import jax as _jax
        if not _jax.config.jax_enable_x64:
            raise RuntimeError(
                "dtype='float64' on the jax backend requires x64 mode: call "
                "jax.config.update('jax_enable_x64', True) before register_robot "
                "(without it jax silently downcasts float64 arrays to float32).")
    base = _grid_rbd.register_robot(
        name=name, urdf_path=urdf_path, _profile_overlay=None,
        **_grid_rbd._registration_options(locals()),
    )
    return _from_base(base, output_convention)


def _from_base(base, output_convention):
    # E6 batch-switch: arm the small-batch regime from ffi_bases_by_n (no-op
    # when the config has no by-n block or the .so predates the switch).
    base.apply_batch_overlay("ffi")
    # Allocator integration: carve GRiD's device arena out of XLA's pool so
    # XLA preallocation and GRiD's cudaMallocs stop fighting.
    _install_xla_device_pool(base)
    cache_key, so_path = _registered_artifact(base)
    return JaxRobotHandle(base, cache_key, so_path,
                          output_convention=output_convention)


def get_robot(
    name: str,
    cache_dir: str | Path | None = None,
    *,
    output_convention: str = "pinocchio",
    urdf_path: str | None = None,
    **register_opts,
) -> JaxRobotHandle:
    """Look up a previously-registered robot. Same cache as
    :py:func:`grid_rbd.get_robot`. ``output_convention`` ('pinocchio' or
    'mujoco') mirrors :py:func:`register_robot` and can also be set later
    via the handle's ``output_convention`` property."""
    _require_jax()  # fail early with install guidance if jax is missing
    base = _grid_rbd.get_robot(name, cache_dir=cache_dir, urdf_path=urdf_path,
                               output_convention=output_convention, _profile_overlay=None,
                               **register_opts)
    return _from_base(base, output_convention)


# Leaves at least this large take the pinned_host route in to_host(pinned="auto").
# Measured 2026-10-02 (RTX 5090, fresh device result per sample): the pinned route costs
# ~20 us more per leaf than jax.device_get below ~256 KiB and wins above it (1.3x at
# 512 KiB, 1.5-2x at 1-4 MiB, 4.3x on four 16 MiB leaves).
_PINNED_MIN_BYTES = 256 * 1024
_PINNED_SHARDINGS: dict = {}


def _pinned_sharding(device):
    """SingleDeviceSharding(device, pinned_host), or None when the device has no such
    memory kind (CPU backend, older runtimes). Cached per device."""
    if device not in _PINNED_SHARDINGS:
        sharding = None
        try:
            from jax.sharding import SingleDeviceSharding
            if "pinned_host" in {m.kind for m in device.addressable_memories()}:
                sharding = SingleDeviceSharding(device, memory_kind="pinned_host")
        except (AttributeError, TypeError, ValueError):
            sharding = None
        _PINNED_SHARDINGS[device] = sharding
    return _PINNED_SHARDINGS[device]


def to_host(outputs, *, pinned="auto"):
    """Bring jax outputs (an array or any pytree of them) to host as numpy arrays.

    Large leaves are copied device->host through XLA's ``pinned_host`` memory kind: the
    transfer runs at the PCIe rate and the returned numpy arrays are zero-copy, read-only
    views of the page-locked buffers (g1 idsva_so @1024, 702 MB: 41 ms vs 141 ms for
    ``jax.device_get``). That route has a fixed cost of ~20 us per leaf, so with the
    default ``pinned="auto"`` only leaves of at least 256 KiB take it and smaller ones
    go through ``jax.device_get`` — the call is never the slower choice. ``pinned=True``
    forces the pinned route for every leaf, ``pinned=False`` is plain ``device_get``.
    Falls back to ``device_get`` when the device has no ``pinned_host`` memory. Copy the
    result if you need to write to it. Prefer keeping data resident when the next
    consumer is on the GPU."""
    import jax
    import numpy as np
    leaves, treedef = jax.tree_util.tree_flatten(outputs)
    if pinned is False or not leaves:
        return jax.device_get(outputs)
    try:
        sharding = _pinned_sharding(next(iter(leaves[0].devices())))
    except (AttributeError, TypeError, ValueError, StopIteration):
        sharding = None
    if sharding is None:
        return jax.device_get(outputs)
    floor = 0 if pinned is True else _PINNED_MIN_BYTES
    big = [i for i, leaf in enumerate(leaves) if getattr(leaf, "nbytes", 0) >= floor]
    if not big:
        return jax.device_get(outputs)
    host = list(leaves)
    moved = jax.block_until_ready(jax.device_put([leaves[i] for i in big], sharding))
    for i, array in zip(big, moved):
        host[i] = np.asarray(array)
    small = sorted(set(range(len(leaves))) - set(big))
    if small:
        for i, array in zip(small, jax.device_get([leaves[i] for i in small])):
            host[i] = array
    return treedef.unflatten(host)


__all__ = ["JaxRobotHandle", "register_robot", "get_robot", "to_host"]
