"""RobotHandle — Python-facing wrapper around a compiled per-robot .so.

The handle is what users actually interact with after register_robot()
returns. It bridges the pybind11 Runner (which dlopens the .so and calls
its C ABI) to numpy/Python conventions, and adds shape validation +
helpful error messages.

Axis 0 indexes the batch. Results may be vectors, matrices or higher
derivatives per sample. Methods wrapped with ``_accept_1d`` also accept
a single unbatched vector and return unbatched results.

Gravity convention
------------------
`gravity` is the **signed** gravitational acceleration along world +z, default
``-9.81`` (standard downward gravity) — the same convention as pinocchio and
``RBDReference`` (``gravity=-9.81``). Pass the same value to both for matching
results; the default already matches.
"""
from __future__ import annotations

import functools
import mmap
import os
import re
import threading
from typing import Any, NamedTuple

import numpy as np

from grid_codegen.armature import validated_armature
from ._surface_common import ConventionMixin, MujocoDerivativeViewMixin, MujocoViewBase, _external_force_rows


def _world_fd_qq(minv, id_qq, dM_dq, fd_dq):
    """Configuration block of forward dynamics with a world-fixed load.

    id_qq already includes the load Hessian. The two product-rule terms
    exchange the q directions, but id_qq itself need not be symmetric.
    Keep each caller's working precision until its own output conversion.
    """
    coupling = np.einsum("bilk,blj->bijk", dM_dq, fd_dq)
    rhs = id_qq + coupling + coupling.transpose(0, 1, 3, 2)
    return -np.einsum("bil,bljk->bijk", minv, rhs)


def _unbatch(out):
    """Squeeze a leading batch dim of size 1 off a method result — an array,
    ``None``, or a (possibly named) tuple of arrays. Used by ``_accept_1d`` to
    return single-sample outputs for single-sample inputs."""
    if out is None:
        return None
    if isinstance(out, tuple):
        vals = [_unbatch(o) for o in out]
        try:
            return type(out)(*vals)          # namedtuple (e.g. SecondOrderID)
        except TypeError:
            return tuple(vals)               # plain tuple
    arr = np.asarray(out)
    return arr[0] if (arr.ndim >= 1 and arr.shape[0] == 1) else out


def _accept_1d(method):
    """Friction 6: let a numpy value/kinematic method take a SINGLE unbatched
    sample — a 1-D ``q`` of shape ``(nq,)`` (and matching 1-D ``qd``/``qdd``/``u``
    /``f_ext``) — and return correspondingly unbatched outputs. An already-batched
    ``(B, nq)`` input passes through completely unchanged (purely additive). Only
    the leading positional DOF arrays and the ``f_ext`` kwarg are reshaped to
    ``(1, -1)``; scalars (``dt``, ``gravity``), strings (``_convention``), and any
    ndim>=2 input are untouched. The reshape happens BEFORE the method body, so
    ``_check_nv_width`` still fires on a wrong-width floating-base velocity. The jax/torch surfaces already accept 1-D via
    ``vmap``; this brings the numpy surface to parity."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if not args or np.asarray(args[0]).ndim != 1:
            return method(self, *args, **kwargs)
        new_args = []
        for a in args:
            if a is None:
                new_args.append(a)
                continue
            aa = np.asarray(a)
            new_args.append(aa.reshape(1, -1) if aa.ndim == 1 else a)
        fe = kwargs.get("f_ext")
        if fe is not None and np.asarray(fe).ndim == 1:
            kwargs = {**kwargs, "f_ext": np.asarray(fe).reshape(1, -1)}
        return _unbatch(method(self, *new_args, **kwargs))
    return wrapper


# ─── structured second-order return types (shared across numpy/jax/torch) ─────
#
# Each result holds four slabs of shape (B, NV, NV, NV). NumPy, Torch,
# and JAX use these same field names for the corresponding device output.


class SecondOrderID(NamedTuple):
    """Second-order inverse-dynamics tensors, each shape ``(B, NV, NV, NV)``.

    Matches ``RBDReference.idsva_so_body_frame`` / ``idsva_so_world_frame``:
    ``(d2tau_dqdq, d2tau_dvdq, d2tau_dvdv, dM_dq)``.
    """
    d2tau_dqdq: Any
    d2tau_dvdq: Any
    d2tau_dvdv: Any
    dM_dq: Any


class SecondOrderFD(NamedTuple):
    """Second-order forward-dynamics tensors, each shape ``(B, NV, NV, NV)``:
    slab order is ``(qq, vq, vv, uq)``, matching ``RBDReference.fdsva_so``.

    The mixed block indexes [output, velocity, configuration tangent].
    The last block indexes [output, generalized force, configuration tangent].
    """
    d2qdd_dqdq: Any
    d2qdd_dvdq: Any
    d2qdd_dvdv: Any
    d2qdd_dudq: Any


# Integrator-type name -> the int code the C ABI dispatches onto IntegratorType.
# Mirrors grid::IntegratorType (grid_codegen/algorithms/_integrator.py, 2026-09-26
# contract): full-state midpoint / Heun ("trapezoidal") / rk4, and the one-evaluation
# "constant_acceleration" formula. No aliases; "rk3" and "si_euler" are gone.
_INTEGRATOR_CODES = {
    "euler": 0,
    "semi_implicit_euler": 1,
    "midpoint": 2,
    "rk4": 3,
    "trapezoidal": 4,
    "constant_acceleration": 5,
}


def _integrator_code(integrator_type: str) -> int:
    try:
        return _INTEGRATOR_CODES[integrator_type.lower()]
    except (KeyError, AttributeError):
        raise ValueError(
            f"unknown integrator_type {integrator_type!r}; expected one of "
            f"{sorted(set(_INTEGRATOR_CODES))}"
        )


# Pinocchio reference-frame ordering (matches RBDReference / the CUDA enum):
# LOCAL=0, WORLD=1, LOCAL_WORLD_ALIGNED=2.
_REFERENCE_FRAME_CODES = {"local": 0, "world": 1, "local_world_aligned": 2}


_CLOSED_HANDLE = ("Cannot use a closed robot handle: close() was called on it, or its 'with' block ended. "
                  "Load the robot again for an open handle.")


class _ClosedRunner:
    """What a closed handle holds in place of its native runner: any use raises."""
    __slots__ = ()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise RuntimeError(_CLOSED_HANDLE)


_CLOSED_RUNNER = _ClosedRunner()


def _finalize_context(runner, cid):
    # Called at garbage collection of an owning handle (codex R3). Idempotent
    # against an explicit close (that detaches the finalizer first) and silent
    # at interpreter shutdown (a closed/tombstoned id raises; nothing to do).
    try:
        runner.ctx_close(cid)
    except Exception:
        pass


def _frame_args(target_jid, reference_frame, num_joints):
    """Check the frame_jacobian[_dot] runtime frame kwargs and normalize them to
    the C ABI's (int target_jid, int reference_frame), where -1 means "use the
    codegen leaf-EE / LWA default baked into the host wrapper" and is what
    ``None`` becomes. ``reference_frame`` may be an int (0/1/2) or one of
    LOCAL / WORLD / LOCAL_WORLD_ALIGNED.

    ``target_jid`` indexes per-joint tables in the kernel, and the JAX and
    PyTorch operators launch it without a check of their own: an id outside
    ``0 .. num_joints - 1`` raises ``ValueError`` here, before any launch. The
    native NumPy entries refuse the same ids (``grid::NUM_BODIES``)."""
    if target_jid is None:
        tj = -1
    else:
        tj = int(target_jid)
        if not 0 <= tj < num_joints:
            raise ValueError(
                f"target_jid must be a joint id from 0 to {num_joints - 1} (this robot has "
                f"{num_joints} joints), or None for the default end-effector joint; got {target_jid!r}")
    if reference_frame is None:
        rf = -1
    elif isinstance(reference_frame, str):
        key = reference_frame.lower()
        if key not in _REFERENCE_FRAME_CODES:
            raise ValueError(
                f"unknown reference_frame {reference_frame!r}; expected one of "
                "LOCAL / WORLD / LOCAL_WORLD_ALIGNED (or 0/1/2)"
            )
        rf = _REFERENCE_FRAME_CODES[key]
    else:
        rf = int(reference_frame)
        if rf not in (0, 1, 2):
            raise ValueError(
                "reference_frame must be LOCAL (0), WORLD (1) or LOCAL_WORLD_ALIGNED (2), or None "
                f"for LOCAL_WORLD_ALIGNED; got {reference_frame!r}")
    return tj, rf


def _check_params_shape(name, q_shape, params_shape, num_bodies):
    """``params`` of a ``*_wrt_params`` operator: ``10*num_bodies`` wide, with the
    leading axes of ``q``. The forward value does not read it, so nothing else
    would notice a wrong shape before a gradient is taken."""
    width = 10 * num_bodies
    want = (*q_shape[:-1], width)
    if tuple(params_shape) != want:
        raise ValueError(
            f"{name}: params must have shape {want}: the batch of q and 10*num_bodies = {width} "
            f"inertial parameters per sample; got {tuple(params_shape)}")


def _resolve_frame_args(meta, target_jid, reference_frame, num_joints):
    """Like :func:`_frame_args` but resolves the ``-1`` "use default" sentinels
    to concrete values for the jax/torch DIRECT-kernel FFI path.

    The numpy C-ABI goes through the ``grid::frame_jacobian`` host launcher,
    which resolves ``target_jid<0`` -> leaf-EE (codegen ``get_leaf_nodes()[0]``)
    and ``reference_frame<0`` -> ``LOCAL_WORLD_ALIGNED`` (2) before the launch.
    The FFI/torch handlers launch the kernel directly and do NOT resolve, so the
    Python wrapper must substitute the same defaults the launcher bakes in."""
    tj, rf = _frame_args(target_jid, reference_frame, num_joints)
    if tj < 0:
        leaf = meta.get("leaf_jids")
        if not leaf:
            raise RuntimeError(
                "This robot was compiled by an older grid_rbd that did not record its "
                "end-effector joints, so runtime end-effector targets are unavailable. "
                "Re-register it with register_robot(..., force_rebuild=True).")
        tj = int(leaf[0])  # mirrors codegen default_tjid = get_leaf_nodes()[0]
    if rf < 0:
        rf = 2  # LOCAL_WORLD_ALIGNED default
    return tj, rf


class _MujocoView(MujocoDerivativeViewMixin, MujocoViewBase):
    """MuJoCo-native view over a :class:`RobotHandle` (``handle.mujoco``).

    MuJoCo parameter names (``qpos``/``qvel``/``qacc``/``qfrc``) with the mjx
    output convention applied PER CALL — it forwards an explicit
    ``_convention="mujoco"`` rather than mutating the handle's shared
    ``output_convention``, so it is thread-safe alongside pinocchio-convention
    calls. Every configuration is in MuJoCo's order (``wxyz`` for the free root
    and for each ball joint). On either base, the default wrench is
    world-aligned and applied at the centre of mass.

    A4 roster unification (2026-09-09): the full shared surface — values,
    centroidal/energy (now on MujocoViewBase), and the derivative / kinematics
    / integrator / plant methods (MujocoDerivativeViewMixin) — matching the
    jax/torch views method-for-method. Derivative methods need a .so built
    with the mjx kernel twins on a floating base (clear error otherwise).
    ``fk_batched`` is on this view only, as it is on this handle only."""

    __slots__ = ()

    def fk_batched(self, qpos, *, use_warp: bool = False):
        """Batched end-effector pose ``[xyz, wxyz]`` from mjx-convention qpos."""
        return self._h.fk_batched(qpos, use_warp=use_warp, _convention="mujoco")



# Torch operator namespaces registered by artifacts loaded in this process:
# namespace -> real path of the artifact that registered it. An entry is never
# removed, because the image stays loaded through its registration after the
# last handle closes.
_TORCH_NAMESPACE_OWNERS: dict[bytes, str] = {}
# The key is "k" plus twelve hex characters of the content key, or "default".
_TORCH_NAMESPACE_RE = re.compile(rb"grid_rbd_torch_(?:k[0-9a-f]{12}|default)")


def _check_torch_namespace(so_path: str):
    """Refuse a second artifact that registers an operator namespace this
    process already holds from another file. Returns the claim to record.

    The namespace is named after the model key, so two builds of one model in
    two cache directories carry the same name. PyTorch aborts the process when
    the second one registers. Raise before the load instead. The same file may
    be loaded any number of times: that shares one image.
    """
    real = os.path.realpath(so_path)
    try:
        with open(real, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
            names = set(_TORCH_NAMESPACE_RE.findall(image))
    except (OSError, ValueError):
        return None   # the loader reports an unreadable or empty artifact
    for name in sorted(names):
        owner = _TORCH_NAMESPACE_OWNERS.get(name)
        if owner is not None and owner != real:
            raise RuntimeError(
                f"This process already loaded the same model from another cache:\n"
                f"  loaded:    {owner}\n  requested: {real}\n"
                f"Both register the PyTorch operator namespace {name.decode()!r}, and PyTorch "
                "aborts the process on a second registration. The first artifact stays loaded "
                "after its handles close. Use one cache directory per process for a given "
                "model, or load the second artifact in a new process.")
    return real, names


def _record_torch_namespace(claim) -> None:
    if claim is not None:
        real, names = claim
        for name in names:
            _TORCH_NAMESPACE_OWNERS[name] = real


# One load at a time in a process: the check, the native load and the record
# are one step, so two threads cannot both pass the check for one namespace.
_ARTIFACT_LOAD_LOCK = threading.Lock()


def _fresh_load_lock_in_child() -> None:
    # A lock held by another thread at fork would stay held in the child. The
    # owners stay as they are: the child inherits the loaded images.
    global _ARTIFACT_LOAD_LOCK
    _ARTIFACT_LOAD_LOCK = threading.Lock()


os.register_at_fork(after_in_child=_fresh_load_lock_in_child)


def _load_artifact(so_path: str, runner_type):
    """Construct the native runner for an artifact under the namespace check.

    The namespaces are claimed before the loader runs and given back only when
    the open itself failed. An interrupt, or a fork taken while the loader is
    running, therefore leaves a claim and never an unclaimed registration.
    """
    with _ARTIFACT_LOAD_LOCK:
        claim = _check_torch_namespace(so_path)
        fresh = () if claim is None else [n for n in claim[1] if n not in _TORCH_NAMESPACE_OWNERS]
        _record_torch_namespace(claim)
        try:
            return runner_type(so_path)
        except Exception as exc:
            # The loader opens the image before it looks up its symbols. Only
            # a failed open is known to leave nothing registered; after any
            # other failure the image and its registration remain. A claim
            # that an earlier load established is never given back.
            if str(exc).startswith("dlopen failed"):
                for name in fresh:
                    _TORCH_NAMESPACE_OWNERS.pop(name, None)
            raise


def _smaller_slab_slots(slots):
    """The workspace slot count to try after a framework refused a slab of ``slots``."""
    return max(1, slots // 2)


def _consistent_load(method):
    """Composed loads and force columns must all use one model version."""
    key = method.__name__
    always = key in ("f_ext_gradient", "xfrc_gradient", "link_wrench_to_xfrc")
    rows = key in ("tool_fext", "contact_fext")

    @functools.wraps(method)
    def checked(self, *args, **kwargs):
        if rows:
            if self._resolve_convention(kwargs.get("_convention")) != "mujoco":
                return method(self, *args, **kwargs)
        elif not always and (
            kwargs.get("f_ext") is None or self._resolve_wrench_convention(
                kwargs.get("wrench_convention"), kwargs.get("_convention")) != "mujoco_world_com"
        ):
            return method(self, *args, **kwargs)

        # Use the real id so a close and lazy recreation cannot reset the
        # version unnoticed. Never hold native admission across Python code.
        # A retained traceback must not keep the default model alive after close.
        runner = self._runner
        try:
            out = kwargs.get("out")
            if out is not None:
                q = args[0] if args else kwargs["q"]
                cols = 4 * self.nv ** 3 if key in ("idsva_so", "fdsva_so") else 2 * self.nv ** 2
                self._check_out(key, out, np.shape(q)[0], cols)
                kwargs["out"] = np.empty(out.shape, dtype=out.dtype)
            ctx = runner.ctx_id() or runner.ctx_default_id()
            before = runner.ctx_version(ctx)
            result = method(self, *args, **kwargs)
            if runner.ctx_version(ctx) != before:
                raise RuntimeError(f"{key}: model changed during a load calculation, retry after updates")
            if out is None:
                return result
            np.copyto(out, kwargs["out"])
            if key in ("idsva_so", "fdsva_so"):
                return type(result)(*self._shape_out(key, out))
            return self._grad_out(key, out, out)
        finally:
            del runner

    return checked


class RobotHandle(ConventionMixin):
    """Opaque handle to a compiled per-robot GRiD library.

    Created by `grid_rbd.register_robot(...)` and `grid_rbd.get_robot(...)`.
    Don't construct directly; the constructor wires up the pybind11 Runner
    plus the metadata loaded from the cache's meta.json.

    Precision: float32 by default — methods cast inputs to ``float32`` and
    compute in single precision. A **true fp64 tier** (Phase 8) is available by
    registering with ``dtype="float64"``: the handle then drives a double-
    precision .so (``_core.RunnerF64``), casts inputs to ``float64``, and returns
    ``float64`` arrays computed end-to-end in double precision (``handle.dtype ==
    "float64"``). The
    jax/torch handles follow the .so dtype too (``dtype="float64"`` builds carry
    fp64 jax/torch surfaces; jax additionally needs x64 mode).

    Method index (all take/return ``(B, …)`` arrays, batch axis first)::

        dynamics    inverse_dynamics (rnea) · forward_dynamics (fd) · aba ·
                    crba · minv · generalized_gravity · nonlinear_effects
        gradients   inverse_dynamics_gradient · forward_dynamics_gradient
        2nd-order   idsva_so → SecondOrderID · fdsva_so → SecondOrderFD
        kinematics  end_effector_pose[_gradient|_hessian] · fk_batched ·
                    frame_jacobian[_dot] · com · ccrba · osc_inertia ·
                    dccrba · cmm_time_variation
        energy      energy · coriolis_matrix ·
                    kinetic_energy_regressor · potential_energy_regressor
        integration integrator[_gradient]
        plant/cost  plant_step[_gradient|_hessian] · quadratic_state_cost ·
                    quadratic_input_cost · ee_pos_cost · com_cost ·
                    momentum_cost · joint_{position,velocity,torque}_barrier
        sysID/param inverse_dynamics_regressor · inertia_params ·
                    set_inertia_params (runtime-mutable inertia, no recompile)
        runtime-EE  end_effector_pose_runtime[_gradient] (arbitrary target joints)

    ``handle.mujoco`` is the MuJoCo-convention view of the differentiable methods
    (mjx free-joint frame, applied per-call; safe alongside pinocchio-convention calls).

    Short aliases: ``rnea`` → :py:meth:`inverse_dynamics`,
    ``fd`` → :py:meth:`forward_dynamics` (``aba`` / ``crba`` / ``minv`` already
    use their field-standard names).
    """

    _POINT_SCOPED = True

    def _direct_call(self, key, convention, *inputs, gravity=None, frame=None, shape_output=False):
        """Call a native state-input operator through its active convention."""
        from grid_codegen.abi_specs import ABI_SPECS, torch_tensor_args
        scalars = _frame_args(*frame, self.num_bodies) if frame is not None else ()
        arrays = [np.ascontiguousarray(value, dtype=self._dt) for value in inputs]
        mujoco = self._mjx_active(convention)
        if mujoco:
            self._require_mjx_twin(key)
        else:
            for name, array in zip(torch_tensor_args(ABI_SPECS[key])[1:], arrays[1:]):
                self._check_nv_width(array, name)
        if ABI_SPECS[key].takes_gravity:
            scalars += (float(gravity),)
        # A bound method in a saved traceback would keep the last runner alive.
        name = key + "_mujoco" if mujoco else key
        raw = getattr(self._runner, name)(*arrays, *scalars)
        return self._shape_out(key, raw) if shape_output else raw

    def __init__(self, name: str, so_path: str, meta: dict[str, Any]) -> None:
        from . import _core  # pybind11 extension; built at pip install time

        self._name = name
        self._meta = dict(meta)
        self._so_path = str(so_path)
        self._owns_context = False   # True for handles made by .context(): they close their context
        # fp64 (Phase 8): a .so built with dtype="float64" has a double-precision
        # C ABI; it must be driven through RunnerF64 (which declares its buffers
        # + fn-pointers as double) and fed/returned float64 numpy arrays. fp32
        # (default / pre-Phase-8 meta lacking a dtype field) uses Runner. _dt is
        # the host-side numpy element dtype every method casts inputs to.
        self._dtype = str(meta.get("dtype", "float32"))
        if self._dtype == "float64":
            self._dt = np.float64
            self._runner = _load_artifact(self._so_path, _core.RunnerF64)
        else:
            self._dt = np.float32
            self._runner = _load_artifact(self._so_path, _core.Runner)
        # Output convention: "pinocchio" (default, native) or "mujoco" (mjx parity).
        # A no-op (byte-identical) on a fixed base without ball joints.
        self._output_convention = "pinocchio"

        # Sanity-check that the .so's reported constants match meta.json.
        # A mismatch implies the cache is corrupted.
        for key, runner_val in [
            ("num_joints", self._runner.num_joints),
            ("num_vel", self._runner.num_vel),
            ("num_ees", self._runner.num_ees),
        ]:
            cached_val = meta.get(key)
            if cached_val is not None and cached_val != runner_val:
                raise RuntimeError(
                    f"The cached metadata for robot {name!r} does not match its "
                    f"compiled library ({key}: recorded {cached_val}, library reports "
                    f"{runner_val}). The cache entry is damaged; rebuild it with "
                    f"register_robot(name={name!r}, urdf_path=..., force_rebuild=True)."
                )

    # ─── metadata ────────────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return self._name

    @property
    def num_joints(self) -> int:
        return self._runner.num_joints

    @property
    def num_vel(self) -> int:
        return self._runner.num_vel

    @property
    def num_ees(self) -> int:
        return self._runner.num_ees

    # Unambiguous dimension names (audit W11, 2026-09-22). ``num_joints`` has
    # always meant the CONFIGURATION width nq (floating base: 7 + joints), not
    # a joint count; ``num_vel`` is the tangent width nv; ``num_bodies`` the
    # body count nb. The legacy names stay; these are read-only aliases.
    @property
    def nq(self) -> int:
        """Configuration width of ``q``. Count seven entries for a floating root and four per spherical joint."""
        return self._runner.num_joints

    @property
    def nv(self) -> int:
        """Tangent width of ``qd``, ``qdd`` and ``u``. Count six entries for a floating root and three per spherical joint."""
        return self._runner.num_vel

    @property
    def nb(self) -> int:
        """Body count (incl. the base for floating-base): ``f_ext`` is ``(B, 6*nb)``."""
        return self._runner.num_bodies

    @property
    def dtype(self) -> str:
        """Compute precision of this handle's .so: ``"float32"`` (default) or
        ``"float64"`` (true fp64 tier). Inputs are cast to / outputs are
        returned in this numpy dtype."""
        return self._dtype

    @property
    def floating_base(self) -> bool:
        return bool(self._meta.get("floating_base", False))

    @property
    def planar_base(self) -> bool:
        """True when the first three coordinates are the planar base block
        ``[px, py, theta]`` of a ``planar_base_joint`` at the root, whether it
        came from ``register_robot(planar_base=True)`` or from the URDF. Such
        a model is not a floating base."""
        return bool(self._meta.get("planar_base", False))

    @property
    def model_descriptor(self):
        """Nominal GRiD-native coordinates, irrespective of output_convention.

        Returns an independent copy. Runtime origin updates do not mutate this
        baked descriptor; runtime_transform marks those placements as nominal.
        """
        from copy import deepcopy
        from grid_codegen.model_descriptor import validate_descriptor
        descriptor = self._meta.get('model_descriptor')
        if descriptor is None:
            raise RuntimeError('cached robot predates the model descriptor; rebuild it')
        return deepcopy(validate_descriptor(descriptor))

    @property
    def configuration_layout(self):
        """Configuration layout: one coordinate block per independent joint,
        mapping public positions to tangent slots."""
        from ._configuration import configuration_layout_from_meta
        return configuration_layout_from_meta(self._meta, self.num_joints, self.num_vel)

    @property
    def output_convention(self) -> str:
        """Output/IO convention: ``"pinocchio"`` (default, GRiD-native — xyzw quat,
        spatial-local free-joint velocity) or ``"mujoco"`` (mjx parity — wxyz quat,
        global-linear free-joint velocity). Setting ``"mujoco"`` makes the value
        methods take and return MuJoCo-convention ``q``/``qd``/``qdd``/``M``/... for
        a FLOATING base. The quaternion of each ball joint is ``wxyz`` under
        ``"mujoco"`` as well, on fixed and floating bases, for every configuration
        a method takes or returns. Switching the order of a ball quaternion
        leaves its tangent coordinates unchanged. Even on a fixed base, this
        setting selects the default external wrench frame and application
        point. Changing it preserves the baked damping and friction. See
        ``external/RBDReference/equivalents/mujoco_convention.md`` for the exact transforms.
        Applies to the VALUE methods (inverse_dynamics, forward_dynamics, aba,
        crba, minv, ...) AND to the gradient / second-order / regressor surfaces
        (served by the mjx kernel twins when the .so is built with them)."""
        return self._output_convention

    @output_convention.setter
    def output_convention(self, value: str) -> None:
        if value not in ("pinocchio", "mujoco"):
            raise ValueError(
                f"output_convention must be 'pinocchio' or 'mujoco', got {value!r}")
        if (value == "mujoco" and self.floating_base
                and not getattr(self._runner, "has_inverse_dynamics_mujoco", False)):
            raise ValueError(
                "output_convention='mujoco' needs a floating-base .so built with "
                "the MuJoCo kernel twins. This one has none: either it was built with "
                "enable_mujoco_kernels=False (re-register with enable_mujoco_kernels=True), "
                "or the robot has a mimic joint, a skew joint axis or a ball joint, for "
                "which no twins are generated.")
        self._output_convention = value

    @property
    def mujoco(self) -> "_MujocoView":
        """MuJoCo-native view (``handle.mujoco.inverse_dynamics(qpos, qvel, qacc)``):
        the supported value methods with MuJoCo parameter names and the mjx output
        convention applied PER CALL — thread-safe and independent of the handle's
        ``output_convention`` default (it never mutates shared state). Cached."""
        view = getattr(self, "_mujoco_view", None)
        if view is None:
            view = _MujocoView(self)
            self._mujoco_view = view
        return view

    _MJX_TWINS_ADVICE = (
        "needs a floating-base robot built with the MuJoCo (mjx) kernel twins. "
        "This robot was built with enable_mujoco_kernels=False, or it has a "
        "mimic joint, a skew joint axis or a ball joint, and such a robot never "
        "gets the twins. Otherwise rebuild it with "
        "register_robot(..., enable_mujoco_kernels=True, force_rebuild=True).")

    def _shape_out(self, key: str, raw, *, mjx: bool = False):
        """Apply the spec's out_layout (A3 slice 4): the ONE shared transform
        implementation (bindings/grid_rbd/_out_transform.py) replacing the
        per-method hand reshape/transpose chains. ``raw`` may arrive in the
        _core allocation shape — it is flattened per batch item first."""
        from ._out_transform import shape_out_for
        raw = np.asarray(raw)
        return shape_out_for(key, raw.reshape(raw.shape[0], -1), nq=self.nq, nv=self.nv,
                             nee=self.num_ees, nb=int(getattr(self._runner, "num_bodies", 0) or 0),
                             mjx=mjx, make_eye=lambda: np.eye(self.nv, dtype=raw.dtype))

    def _grad_out(self, key: str, raw, out):
        """First-order gradient result. Default: the shared grad_concat chain (a fresh
        C-contiguous array). With a caller-owned ``out`` the C ABI has filled it in the
        raw layout — two column-major NV x NV halves per item, which IS one column-major
        NV x 2NV matrix — so the public (B, NV, 2NV) array is a transposed VIEW of it:
        no allocation, no host re-layout."""
        if out is None:
            return self._shape_out(key, raw)
        nv = self.num_vel
        return raw.reshape(raw.shape[0], 2 * nv, nv).transpose(0, 2, 1)

    def _check_out(self, key: str, out, batch: int, cols: int) -> None:
        """Validate a caller-owned ``out`` for a result composed on the host, by
        the rules the native runner applies to the buffers it fills itself
        (``grid_py_out`` in ``bindings/src/_core.cpp``): a numpy array in the
        compute dtype, shape ``(batch, cols)``, C-contiguous and writeable.
        Raises ``ValueError``, as the runner does, before anything is computed."""
        if out is None:
            return
        if not isinstance(out, np.ndarray):
            raise ValueError(f"{key}: out must be a numpy array")
        if out.dtype != np.dtype(self._dt):
            raise ValueError(f"{key}: out has the wrong dtype for this robot .so")
        if out.shape != (batch, cols):
            raise ValueError(f"{key}: out must have shape ({batch}, {cols})")
        if not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError(f"{key}: out must be C-contiguous and writeable")

    def _require_mjx_twin(self, key: str, method: str | None = None) -> None:
        """Raise the standard actionable error unless the mjx twin symbol for
        ``key`` is present in the dlopen'd .so (A4 probe dedup, 2026-09-09 —
        one message, one probe idiom, instead of 15 hand copies)."""
        if not getattr(self._runner, f"has_{key}_mujoco", False):
            raise NotImplementedError(
                f"{method or key}(output_convention='mujoco') "
                + self._MJX_TWINS_ADVICE)

    # ─── runtime-mutable inertia (D.4 / Phase 5) ─────────────────────────────

    @property
    def runtime_inertia(self) -> bool:
        """True if this robot was registered with ``runtime_inertia=True`` (the
        .so carries a mutable inertia table + :py:meth:`set_inertia_params`)."""
        return bool(self._meta.get("runtime_inertia", False))

    @property
    def meta(self):
        """A COPY of the .so's persisted metadata (``meta.json``): sizes, joint
        names/limits, build facts (``algorithm_list`` / ``generated_algorithms``
        / ``dtype`` / ``max_batch`` / ``cuda_arch`` / ``enable_mujoco_kernels``),
        and the launch-config robot key. Mutating the returned dict never
        affects the handle. Keys added over time; a .so cached by an older
        grid-rbd simply lacks the newer ones."""
        import copy
        return copy.deepcopy(self._meta)

    @property
    def joint_names(self):
        """Names indexed by effective joint ID, not by q/v coordinate slot.

        Mimic joints own no inputs; spherical/floating joints own multiple
        entries. Use model_descriptor/configuration_layout for coordinate
        ownership. ``None`` on an artifact predating persisted names.
        """
        names = self._meta.get("joint_names")
        return list(names) if names else None

    def capabilities(self):
        """What this .so can do, per python-surface method key:
        ``{key: {"built", "mjx", "out_shape", "tier", "threads", "max_threads"}}``.

        - ``built``: whether the generated header enables this wrapper body.
          A method can still have model or coordinate restrictions at call time.
          Older metadata without the gate record returns ``None``.
        - ``mjx``: the MuJoCo-convention twin symbol is REALLY present in the
          dlopen'd .so (ground truth), for methods that have a twin.
        - ``out_shape``: per-item buffer dimensions before the Python method
          reshapes or groups outputs. For example, ``world_wrench_jacobian``
          returns a matrix from a flat buffer of ``nv * 6 * nb`` elements.
        - ``tier``/``threads``: the build's tuned tier and requested width before
          kernel limits and runtime overrides. Both are ``None`` for unbuilt or
          untuned methods and for libraries without a recorded configuration.
        - ``max_threads``: the compiled kernel's real ``__launch_bounds__``
          ceiling via :py:meth:`kernel_max_threads` (``None`` where the probe
          does not apply).
        - ``batch_threshold``/``threads_small``: the ARMED E6 batch-switch state
          (see :py:meth:`apply_batch_overlay`) — calls with batch <=
          ``batch_threshold`` use ``threads_small`` unless an explicit global
          override takes priority. Both are ``None`` when the switch is
          unarmed or its compiled index is unknown.
        """
        from grid_codegen.abi_specs import ABI_SPECS, expand_py_out_dims
        built_surfaces = self._meta.get("built_surfaces", {})
        num_bodies = int(getattr(self._runner, "num_bodies", 0) or 0)
        baked = self._meta.get("baked_launch_config", {})

        def _shape(spec):
            return expand_py_out_dims(spec, self.num_joints, self.num_vel,
                                      self.num_ees, num_bodies)

        from grid_codegen.algo_registry import build_launch_config_algo_to_symbol
        short_keys = {sym: short for short, sym in build_launch_config_algo_to_symbol().items()}
        indexes = self._launch_indices()
        out = {}
        for key, spec in ABI_SPECS.items():
            if not spec.py_out_dims:
                continue
            try:
                mt = self.kernel_max_threads(short_keys.get(key, key))
                max_threads = mt if mt and mt > 0 else None
            except Exception:
                max_threads = None
            cfg = {} if built_surfaces.get(key) is False else (baked.get(key) or {})
            sw = None
            if key in indexes:
                threshold, width = self._runner.get_batch_switch(indexes[key])
                if threshold > 0 and width > 0:
                    sw = (threshold, width)
            out[key] = {
                "built": built_surfaces.get(key),
                # the has_*_mujoco bindings are pybind PROPERTIES, not methods
                "mjx": (bool(getattr(self._runner, f"has_{key}_mujoco", False))
                        if spec.has_mjx_twin else None),
                "out_shape": _shape(spec),
                "tier": cfg.get("tier"),
                "threads": cfg.get("threads"),
                "max_threads": max_threads,
                "batch_threshold": sw[0] if sw else None,
                "threads_small": sw[1] if sw else None,
            }
        return out

    @property
    def joint_pos_limits(self):
        """Per-joint position limits ``[lower, upper]`` (index == joint id), from
        the URDF ``<limit lower= upper=>``. ``None`` for a joint with no position
        limit (fixed / continuous / floating / unspecified); an unbounded side is
        ``None``. Metadata only — not enforced by any kernel. Returns ``None`` on
        a .so registered before limits were persisted (re-register to populate)."""
        return self._meta.get("joint_pos_limits")

    @property
    def joint_vel_limits(self):
        """Per-joint velocity limits (index == joint id) from the URDF
        ``<limit velocity=>``; ``None`` where unspecified. Metadata only."""
        return self._meta.get("joint_vel_limits")

    @property
    def joint_effort_limits(self):
        """Per-joint effort (torque) limits (index == joint id) from the URDF
        ``<limit effort=>``; ``None`` where unspecified. Metadata only."""
        return self._meta.get("joint_effort_limits")

    @property
    def inertia_params(self):
        """The BAKED 10-param-per-body inertia table, shape ``(num_bodies, 10)``.

        Each row is ``[m, hx, hy, hz, Ixx, Ixy, Ixz, Iyy, Iyz, Izz]`` (mass,
        first moment ``h = m*c``, then the 6 upper-triangle entries of the
        link's inertia about its frame origin) in the frozen GRiD/URDF regressor
        basis — body-indexed, bodies 1..N (the synthetic world-frame link is
        dropped, mirroring the device table layout). For a FIXED base
        ``num_bodies == num_joints``; for a FLOATING base the floating trunk is
        row 0 and ``num_bodies < num_joints (== num_pos)``. Fetch this, mutate
        it, and pass it to
        :py:meth:`set_inertia_params`. Only available on a ``runtime_inertia``
        build (raises otherwise; the values aren't persisted for a baked .so).
        """
        params = self._meta.get("inertia_params")
        if params is None:
            raise RuntimeError(
                "inertia_params is only available on a robot registered with "
                "runtime_inertia=True. Re-register with "
                "register_robot(..., runtime_inertia=True, force_rebuild=True).")
        return np.asarray(params, dtype=self._dt)

    def set_inertia_params(self, params) -> None:
        """Update the device-resident inertia table at runtime (no recompile).

        ``params`` is the 10-param-per-body table — either flat
        ``(10*num_bodies,)`` or ``(num_bodies, 10)`` — in the same layout /
        basis as :py:attr:`inertia_params` (bodies 1..N, each ``[m, h(3),
        I_O(6)]``). All subsequent algorithm calls (inverse_dynamics, crba, …)
        reconstruct the per-link spatial inertia from the updated table. The
        sysID / domain-randomization / payload entry point.

        The table is body-indexed by ``num_bodies`` (the inertia-body count, ==
        :py:attr:`inertia_params` rows), NOT ``num_joints``: for a FIXED base
        they coincide, but for a FLOATING base (or a mimic robot)
        ``num_joints == num_pos > num_bodies`` and the device table is
        ``10*num_bodies`` long.

        Only valid on a robot registered with ``runtime_inertia=True``; raises a
        clear error otherwise. Passing the baked :py:attr:`inertia_params` back
        reproduces the baked result.
        """
        if not self.runtime_inertia:
            raise RuntimeError(
                "set_inertia_params requires a robot registered with "
                "runtime_inertia=True. Re-register with "
                "register_robot(..., runtime_inertia=True, force_rebuild=True).")
        nb = self.num_bodies
        arr = np.ascontiguousarray(params, dtype=self._dt)
        if arr.shape == (nb, 10):
            arr = arr.reshape(-1)
        elif arr.shape != (10 * nb,):
            raise ValueError(
                f"params must be ({nb}, 10) or ({10 * nb},) = 10*num_bodies "
                f"(bodies 1..N, [m, h(3), I_O(6)] each); got shape {arr.shape}.")
        arr = np.ascontiguousarray(arr, dtype=self._dt)
        self._runner.set_inertia_params(arr)

    # ─── welded tool / payload (attach_tool) ─────────────────────────────────
    def attach_tool(self, joint, *, mass, com=(0.0, 0.0, 0.0), inertia=None,
                    tip_transform=None):
        """Weld a rigid tool/payload to the link moved by ``joint`` at runtime.

        This is the "the robot now has a tool" entry point, and it needs no
        recompile. It does two things:

        1. **Inertia** — composes the payload's spatial inertia (``mass`` [kg],
           ``com`` [m, in the link frame], ``inertia`` [3x3 or 6-vector about the
           payload CoM]) into that link's spatial inertia and pokes it via
           :py:meth:`set_inertia_params`. The whole dynamics stack (inverse/forward
           dynamics + gradients) then sees the composite rigid body.
        2. **Tip frame** — if ``tip_transform`` (a 4x4 SE(3) matrix in the joint
           frame) is given, stores it so subsequent :py:meth:`end_effector_pose_runtime`
           / :py:meth:`end_effector_pose_gradient_runtime` calls (with no explicit
           target) report the SE(3) tool-tip frame. Omit it for a pure payload.

        ``joint`` is a joint NAME; the tool welds to that joint's child link, and
        the tip frame hangs off that joint's frame — so a tool can be attached
        ANYWHERE in the chain, not just a leaf. Requires ``runtime_inertia=True``
        (use ``register_robot(..., enable_tool=True)``). One tool at a time;
        :py:meth:`detach_tool` restores the baked robot.
        """
        if not self.runtime_inertia:
            raise RuntimeError(
                "attach_tool requires a robot registered with enable_tool=True "
                "(or runtime_inertia=True). Re-register with "
                "register_robot(..., enable_tool=True, force_rebuild=True).")
        j2row = self._meta.get("inertia_row_by_joint_name") or {}
        if joint not in j2row:
            raise ValueError(
                f"attach joint '{joint}' has no movable child link. Known attach "
                f"joints: {sorted(j2row.keys())}")
        row = j2row[joint]
        from ._payload import compose_payload_inertia
        baked = np.asarray(self.inertia_params, dtype=self._dt)  # (num_bodies, 10) BAKED
        tbl = np.array(baked, dtype=self._dt, copy=True)
        tbl[row] = compose_payload_inertia(baked[row], mass, com, inertia)
        self.set_inertia_params(tbl)
        Xtool = None
        if tip_transform is not None:
            Xtool = np.asarray(tip_transform, dtype=np.float64)
            if Xtool.shape != (4, 4):
                raise ValueError("tip_transform must be a 4x4 SE(3) matrix.")
        self._tool = {"joint": joint, "row": int(row), "Xtool": Xtool}
        return self._tool

    def detach_tool(self):
        """Remove the attached tool: restore the baked inertia for its link and
        clear the stored tip frame. A no-op if nothing is attached."""
        if getattr(self, "_tool", None) is None:
            return
        # inertia_params is the immutable BAKED table, so re-poking it restores the
        # single-tool link exactly (composition was baked + payload).
        self.set_inertia_params(np.asarray(self.inertia_params, dtype=self._dt))
        self._tool = None

    @property
    def tool(self):
        """The currently attached tool dict ``{joint, row, Xtool}`` or ``None``."""
        return getattr(self, "_tool", None)

    @_consistent_load
    def tool_fext(self, q, wrench, *, joint=None, offset=None, _convention=None):
        """Map a world-aligned tool-tip wrench to ``f_ext`` rows in this handle's convention.

        ``wrench`` is ``(B, 6)`` = ``[n_w; f_w]`` (moment about the tool tip; world axes)
        per timestep. Returns ``(B, 6*num_bodies)`` rows, one 6-vector per body, that
        feed straight into :py:meth:`inverse_dynamics` / :py:meth:`forward_dynamics` /
        :py:meth:`aba` as ``f_ext=...`` — i.e. the effect of the tool pushing on the
        world (grinding, pushing, a second gripper finger).

        With a tool attached (via :py:meth:`attach_tool`) the contact body + tip offset
        default to that tool; otherwise pass ``joint`` (a joint name) and ``offset``
        (the 3-vector tip point in the joint frame). Needs an ``enable_tool`` .so.

        ``q`` follows the handle's convention, and so do the rows returned: they
        are in the layout this handle's ``f_ext=`` reads by default, so
        ``f_ext=handle.tool_fext(...)`` is right in both conventions with no other
        argument. In the standard convention they are link-frame wrenches
        (``[angular; linear]`` at each link origin). Under
        ``output_convention="mujoco"`` they are MuJoCo ``xfrc_applied`` rows
        (``[force; torque]``, world-aligned at each centre of mass) of the same
        load at ``q``, which needs ``inverse_dynamics`` in the build. They are already
        in the default layout: do not convert them again with
        :py:meth:`link_wrench_to_xfrc` and do not pass
        ``wrench_convention="grid_link_origin"``.

        The rows are for this ``q`` only. A gradient in ``q`` and a multi-stage
        integrator hold the rows they are given fixed: link-frame rows in the link,
        ``xfrc_applied`` rows in the world. The two conventions therefore agree on
        inverse and forward dynamics at ``q``, but their gradients in ``q`` can differ
        by as much as the load itself contributes, and neither contains the change of
        the rows with ``q``. Compute the rows again at every configuration."""
        if not getattr(self._runner, "has_tool_fext", False):
            raise NotImplementedError(
                "tool_fext needs an enable_tool .so (re-register with "
                "register_robot(..., enable_tool=True, force_rebuild=True)).")
        tool = getattr(self, "_tool", None)
        if joint is None:
            if tool is None:
                raise ValueError("tool_fext: no tool attached; pass joint= and offset=.")
            joint = tool["joint"]
            if offset is None:
                X = tool.get("Xtool")
                offset = (X[:3, 3] if X is not None else np.zeros(3))
        if offset is None:
            offset = np.zeros(3)
        jid = int(self._resolve_ee_jids(joint)[0])
        given = q
        if self._mjx_active(_convention):
            from . import _mujoco
            q = _mujoco.q_mjx_to_pin(np.asarray(q, dtype=np.float64), True)
        q = np.ascontiguousarray(q, dtype=self._dt)
        w = np.ascontiguousarray(wrench, dtype=self._dt)
        rc = np.ascontiguousarray(np.asarray(offset, dtype=self._dt).reshape(-1)[:3])
        raw = self._runner.tool_fext(q, w, jid, rc)     # (B, 6*num_bodies)
        return self._rows_for_convention(given, raw, _convention)

    def _rows_for_convention(self, q, rows, convention):
        """Link-frame rows ``(B, 6*num_bodies)`` in the layout ``f_ext=`` reads by
        default on this handle: unchanged in the standard convention, MuJoCo
        ``xfrc_applied`` rows of the same load at ``q`` under the MuJoCo one
        (:py:meth:`link_wrench_to_xfrc`, with ``q`` as the caller gave it)."""
        if self._resolve_convention(convention) != "mujoco":
            return rows
        xfrc = self.link_wrench_to_xfrc(q, rows, _convention=convention)
        return np.ascontiguousarray(xfrc.reshape(xfrc.shape[0], -1), dtype=self._dt)

    # ─── multi-contact f_ext (contact_frames) ────────────────────────────────

    @property
    def contact_frames(self):
        """The registered contact frames ``[{name, jid, offset}]`` (registration
        order == the ``contact_fext`` ``f_c`` column order) or ``None``."""
        return self._meta.get("contact_frames")

    @_consistent_load
    def contact_fext(self, q, f_c, *, _convention=None):
        """Map per-contact-frame world-aligned wrenches to ``f_ext`` rows in this handle's convention.

        ``f_c`` is ``(B, 6*num_contact_frames)``: per registered frame (in
        registration order) a 6-vector ``[n_w; f_w]`` — WORLD-ALIGNED axes,
        moment about the contact-frame origin (pinocchio LOCAL_WORLD_ALIGNED;
        the same wrench convention as :py:meth:`tool_fext`). Returns
        ``(B, 6*num_bodies)`` rows, one 6-vector per body, ready to pass as
        ``f_ext=`` to :py:meth:`inverse_dynamics` / :py:meth:`forward_dynamics` /
        :py:meth:`aba` and their gradients — e.g. stance-foot reaction forces
        on a quadruped/humanoid. Needs a ``contact_frames=[...]`` .so.

        ``q`` follows the handle's convention, and so do the rows returned: they
        are in the layout this handle's ``f_ext=`` reads by default, so
        ``f_ext=handle.contact_fext(...)`` is right in both conventions with no other
        argument. In the standard convention they are link-frame wrenches
        (``[angular; linear]`` at each link origin). Under
        ``output_convention="mujoco"`` they are MuJoCo ``xfrc_applied`` rows
        (``[force; torque]``, world-aligned at each centre of mass) of the same
        load at ``q``, which needs ``inverse_dynamics`` in the build. They are already
        in the default layout: do not convert them again with
        :py:meth:`link_wrench_to_xfrc` and do not pass
        ``wrench_convention="grid_link_origin"``.

        The rows are for this ``q`` only. A gradient in ``q`` and a multi-stage
        integrator hold the rows they are given fixed: link-frame rows in the link,
        ``xfrc_applied`` rows in the world. The two conventions therefore agree on
        inverse and forward dynamics at ``q``, but their gradients in ``q`` can differ
        by as much as the load itself contributes, and neither contains the change of
        the rows with ``q``. Compute the rows again at every configuration."""
        frames = self._meta.get("contact_frames")
        if not frames or not getattr(self._runner, "has_contact_fext", False):
            raise NotImplementedError(
                "contact_fext needs a contact_frames .so (re-register with "
                "register_robot(..., contact_frames=[...], force_rebuild=True)).")
        given = q
        if self._mjx_active(_convention):
            from . import _mujoco
            q = _mujoco.q_mjx_to_pin(np.asarray(q, dtype=np.float64), True)
        q = np.ascontiguousarray(q, dtype=self._dt)
        fc = np.ascontiguousarray(f_c, dtype=self._dt)
        raw = self._runner.contact_fext(q, fc)          # (B, 6*num_bodies)
        return self._rows_for_convention(given, raw, _convention)

    def _tool_tip_default(self, ee_joint_names, ee_offsets):
        """If a tool with a tip frame is attached and the caller gave no explicit
        target/offset, default the runtime EE query to the tool tip frame."""
        tool = getattr(self, "_tool", None)
        if (ee_joint_names is None and ee_offsets is None
                and tool is not None and tool.get("Xtool") is not None):
            return tool["joint"], [tool["Xtool"]]
        return ee_joint_names, ee_offsets

    # ─── runtime-mutable joint-frame transform (runtime_transform) ───────────

    @property
    def runtime_transform(self) -> bool:
        """True if this robot was registered with ``runtime_transform=True`` (the
        .so carries a mutable joint-origin table + :py:meth:`set_transform_params`)."""
        return bool(self._meta.get("runtime_transform", False))

    @property
    def transform_params(self):
        """The BAKED 6-param-per-joint origin table, shape ``(num_bodies, 6)``.

        Each row is ``[x, y, z, roll, pitch, yaw]`` — the raw URDF ``<origin>``
        translation + rpy of joint ``i`` (joint-indexed, ALL joints 0..NB-1).
        Fetch this, mutate it, and pass it to :py:meth:`set_transform_params`.
        Only available on a ``runtime_transform`` build (raises otherwise).
        """
        params = self._meta.get("transform_params")
        if params is None:
            raise RuntimeError(
                "transform_params is only available on a robot registered with "
                "runtime_transform=True. Re-register with "
                "register_robot(..., runtime_transform=True, force_rebuild=True).")
        return np.asarray(params, dtype=self._dt)

    def set_transform_params(self, params) -> None:
        """Update the device-resident joint-origin table at runtime (no recompile).

        ``params`` is the 6-param-per-joint table — either flat
        ``(6*num_bodies,)`` or ``(num_bodies, 6)`` — in the same layout / basis
        as :py:attr:`transform_params` (joints 0..NB-1, each
        ``[x, y, z, roll, pitch, yaw]``). All subsequent algorithm calls rebuild
        each joint's constant ``Xfixed`` from the updated table. The kinematic
        calibration / domain-randomization entry point for joint frames.

        Only valid on a robot registered with ``runtime_transform=True``; raises a
        clear error otherwise. Passing the baked :py:attr:`transform_params` back
        reproduces the baked result.

        v1 scope: this mutates the spatial X transforms used by the DYNAMICS
        (inverse_dynamics, crba, forward_dynamics, Minv, gradients, …). The
        END-EFFECTOR / homogeneous-transform kinematics (end_effector_pose and its
        gradient/hessian) still use the BAKED origin and are NOT affected — making
        them mutable is a planned v2 follow-up.
        """
        if not self.runtime_transform:
            raise RuntimeError(
                "set_transform_params requires a robot registered with "
                "runtime_transform=True. Re-register with "
                "register_robot(..., runtime_transform=True, force_rebuild=True).")
        # Each effective body has one origin, even when nq differs from nb.
        nj = self.nb
        arr = np.ascontiguousarray(params, dtype=self._dt)
        if arr.shape == (nj, 6):
            arr = arr.reshape(-1)
        elif arr.shape != (6 * nj,):
            raise ValueError(
                f"params must be ({nj}, 6) or ({6 * nj},) = 6*num_bodies "
                f"([x,y,z,roll,pitch,yaw] each); got shape {arr.shape}.")
        arr = np.ascontiguousarray(arr, dtype=self._dt)
        self._runner.set_transform_params(arr)

    @property
    def runtime_joint_dynamics(self) -> bool:
        """True if registered with runtime_joint_dynamics=True (the mutable
        damping/friction table backing :py:meth:`set_joint_dynamics`)."""
        return bool(self._meta.get("runtime_joint_dynamics", False))

    @property
    def assume_unit_quaternions(self) -> bool:
        """True if registered with assume_unit_quaternions=True: the generated code
        does not normalise the floating base quaternion and the caller must."""
        return bool(self._meta.get("assume_unit_quaternions", False))

    @property
    def runtime_armature(self) -> bool:
        """True if registered with runtime_armature=True (the mutable rotor-armature
        table backing :py:meth:`set_armature`)."""
        return bool(self._meta.get("runtime_armature", False))

    @property
    def armature(self):
        """Read current rotor armature in reduced velocity order.

        Returns a copy in reduced velocity order. This inspection operation may
        synchronize; aliases of a context observe the same native table.
        """
        if self._runner is None or self._runner is _CLOSED_RUNNER:
            raise RuntimeError("Cannot read armature from a closed robot handle.")
        if not self.runtime_armature:
            return self.initial_armature
        return self._runner.get_armature_params()

    @property
    def initial_armature(self):
        """Copy of the immutable artifact initializer, also used by new contexts."""
        return np.array(self._meta["initial_armature"], dtype=self._dt)

    @property
    def armature_slots(self):
        """Compact parameter columns, in increasing reduced velocity-slot order."""
        return tuple(self._meta["armature_slots"])

    @property
    def armature_units(self):
        """Units for each compact column: kg m^2 (angular) or kg (prismatic)."""
        return tuple(self._meta["armature_units"])

    @property
    def num_armature_params(self):
        """Number of independent scalar armature parameters."""
        return len(self.armature_slots)

    def set_armature(self, values) -> None:
        """Install a rotor armature at runtime (no recompile): ``values`` is length nv
        (v-slot indexed, reduced coordinates). It is added to the diagonal of the
        joint-space inertia the way Pinocchio's ``model.armature`` is: inverse
        dynamics gains ``a*qdd``, CRBA and Minv see ``M + diag(a)``, ABA solves with
        it, and forward dynamics, its derivatives and the second-order forward
        dynamics follow. All entries must be finite and nonnegative. Entries on
        the floating root's six slots or on a spherical
        block must be zero (the kernels never read them); a nonzero one raises. A
        zero vector leaves the effective inertia unchanged. Only on a
        runtime_armature build (raises otherwise)."""
        if self._runner is None or self._runner is _CLOSED_RUNNER:
            raise RuntimeError("Cannot set armature on a closed robot handle.")
        if not self.runtime_armature:
            raise RuntimeError(
                "set_armature requires a robot registered with runtime_armature=True. "
                "Re-register with register_robot(..., runtime_armature=True, force_rebuild=True).")
        if "armature_slots" not in self._meta:
            raise RuntimeError("Missing armature_slots metadata; rebuild this artifact.")
        a = validated_armature(values, self.num_vel, self._meta["armature_slots"], self._dt)
        self._runner.set_armature_params(a)

    @property
    def joint_damping(self):
        """Baked per-v-slot viscous damping (length nv, alpha-folded). Mutate a copy
        and pass to :py:meth:`set_joint_dynamics`. Only on a runtime_joint_dynamics
        build (raises otherwise)."""
        vals = self._meta.get("joint_damping")
        if vals is None:
            raise RuntimeError(
                "joint_damping is only available on a robot registered with "
                "runtime_joint_dynamics=True. Re-register with "
                "register_robot(..., runtime_joint_dynamics=True, force_rebuild=True).")
        return np.asarray(vals, dtype=self._dt)

    @property
    def joint_friction(self):
        """Baked per-v-slot Coulomb friction (length nv, alpha-folded). Only on a
        runtime_joint_dynamics build (raises otherwise)."""
        vals = self._meta.get("joint_friction")
        if vals is None:
            raise RuntimeError(
                "joint_friction is only available on a robot registered with "
                "runtime_joint_dynamics=True. Re-register with "
                "register_robot(..., runtime_joint_dynamics=True, force_rebuild=True).")
        return np.asarray(vals, dtype=self._dt)

    @property
    def friction_model(self) -> str:
        """The Coulomb friction shape of a ``use_joint_dynamics`` build: ``"sign"``
        (the default, derivatives zero almost everywhere) or ``"tanh"`` (the smooth
        ``friction*tanh(qd/w)`` with its derivatives in the gradient and second-order
        kernels). ``"sign"`` on a build without joint dynamics."""
        return str(self._meta.get("friction_model", "sign"))

    @property
    def joint_friction_width(self):
        """Baked per-v-slot tanh friction width w (length nv, rad/s). Only on a
        runtime_joint_dynamics build with ``friction_model="tanh"``."""
        vals = self._meta.get("joint_friction_width")
        if vals is None:
            raise RuntimeError(
                "joint_friction_width is only available on a robot registered with "
                "runtime_joint_dynamics=True, use_joint_dynamics=True and "
                "friction_model='tanh'.")
        return np.asarray(vals, dtype=self._dt)

    def set_joint_dynamics(self, damping=None, friction=None, friction_width=None) -> None:
        """Update the device-resident damping/friction table at runtime (no recompile).

        Pass any of the three as length-nv arrays (v-slot indexed, same basis as
        :py:attr:`joint_damping` / :py:attr:`joint_friction` /
        :py:attr:`joint_friction_width`). Each omitted argument resets to its
        build value. ``friction_width`` is accepted only on a ``friction_model="tanh"``
        build, where the table carries a third row. This is the sysID /
        domain-randomization entry point for joint dynamics; passing the baked values
        back reproduces the baked result bit-for-bit. Only on a
        runtime_joint_dynamics build (raises otherwise).
        """
        if not self.runtime_joint_dynamics:
            raise RuntimeError(
                "set_joint_dynamics requires a robot registered with "
                "runtime_joint_dynamics=True. Re-register with "
                "register_robot(..., runtime_joint_dynamics=True, force_rebuild=True).")
        nv = self.num_vel
        b = np.asarray(self.joint_damping  if damping  is None else damping,  dtype=self._dt)
        f = np.asarray(self.joint_friction if friction is None else friction, dtype=self._dt)
        if b.shape != (nv,) or f.shape != (nv,):
            raise ValueError(
                f"damping and friction must each be length nv={nv} (v-slot indexed); "
                f"got {b.shape} and {f.shape}.")
        rows = [b, f]
        if self._meta.get("joint_friction_width") is not None:
            w = np.asarray(self.joint_friction_width if friction_width is None else friction_width,
                           dtype=self._dt)
            if w.shape != (nv,):
                raise ValueError(f"friction_width must be length nv={nv} (v-slot indexed); got {w.shape}.")
            if not np.all(w > 0):
                raise ValueError("friction_width must be positive in every slot.")
            rows.append(w)
        elif friction_width is not None:
            raise RuntimeError(
                "friction_width is only accepted on a build registered with "
                "friction_model='tanh'.")
        # [damping(nv) || friction(nv) (|| friction_width(nv))], matching
        # grid_rbd_set_joint_dynamics_params / grid::JOINT_DYNAMICS_PARAMS_COUNT.
        arr = np.ascontiguousarray(np.concatenate(rows), dtype=self._dt)
        self._runner.set_joint_dynamics_params(arr)

    @property
    def max_batch(self) -> int:
        return self._runner.max_batch

    @property
    def max_perf_level_threads(self) -> int:
        """Codegen-time thread-count hint (DOF-aware, warp-rounded).

        The default block size for kernel launches. Since v2.0 it is a
        recommendation, not an enforced floor — callers can override
        via :py:meth:`set_threads_per_block`.
        """
        return self._runner.max_perf_level_threads

    @property
    def threads_per_block(self) -> int:
        """Active global threads-per-block override.

        Returns ``-1`` when no override is set, meaning each algorithm
        launches at its own autotuned ``launch_cfg<ALGO>::THREADS`` baked
        into ``grid.cuh`` (the per-algo default that fixes the FFI
        thread-default pathology). A value ``>= 1`` is a global override
        forced via :py:meth:`set_threads_per_block` that applies to every
        algorithm. Do not assume this is a positive block size.
        """
        return self._runner.threads_per_block

    def set_threads_per_block(self, n: int) -> None:
        """Force a single global per-block thread count for all subsequent
        kernel launches issued through this handle.

        The codegen does block-cooperative compute: each block handles one
        timestep with its threads cooperating via block-stride loops.
        Batching across timesteps is grid-stride at the block level. Any
        block size ``n >= 1`` (up to the per-block max, 1024 on current
        GPUs) is valid; smaller sizes are correct but slower.

        By default (no override) each algorithm uses its own autotuned
        per-algo thread count baked into ``grid.cuh``. Passing ``n >= 1``
        overrides that for every algorithm.
        """
        self._runner.set_threads_per_block(int(n))

    def kernel_max_threads(self, algo: str) -> int:
        """Real compiled ``__launch_bounds__`` ceiling of the baked kernel for the
        short autotune key (``id``, ``fd``, ``minv``, ``id_du``, ``ee_pose``,
        ``idsva_so``, …): ``cudaFuncGetAttributes().maxThreadsPerBlock`` for
        ``grid::<algo>_kernel`` instantiated at its baked ``launch_cfg<ALGO>::TIER``.

        This is the E1 tier-contract read: the FFI autotune uses it to record a
        self-consistent ``{tier, threads}`` instead of guessing a host tier and
        clamping to it. Returns ``-1`` when the key is unknown/not-built or the .so
        predates the introspection symbol (the autotune then infers the tier from
        the swept ceiling — it never crashes on a stale .so).
        """
        return self._runner.kernel_max_threads(str(algo))

    def apply_profile_overlay(self, profile: str) -> int:
        """Overlay this profile's per-algo threads (``torch_bases`` / ``pybind_bases``)
        onto the baked .so at runtime (E6). The torch/pybind surfaces share the baked
        ffi .so but want different per-algo block sizes; when a profile's tier matches
        the baked (ffi) tier the only difference is the block size, settable here with
        no rebuild.

        SKIPS any algo whose profile tier != the baked ffi tier (a tier mismatch needs
        a profile build, not a runtime overlay) so it never launches a kernel at a tier
        it wasn't compiled for. Returns the number of algos overlaid. No-op (returns 0)
        if the robot has no ``<profile>_bases``.
        """
        ctx = self._overlay_context()
        if ctx is None:
            return 0
        doc, base, algo_to_symbol, algo_index, baked, tier_symbol = ctx
        # PROFILE-ONLY block (NOT load_launch_config — that falls back to host bases;
        # an absent <profile>_bases must mean "no overlay", i.e. keep the baked ffi
        # default, not silently apply host threads). Keyed by the short json algo key.
        prof = (doc.get(str(profile) + "_bases") or {}).get(base) or {}
        if not prof:
            return 0
        n = 0
        for key, cfg in prof.items():
            sym = algo_to_symbol.get(key)
            idx = algo_index.get(sym)
            tier_sym = tier_symbol.get(str(cfg.get("tier", "")).lower())
            threads = cfg.get("threads")
            if idx is None or tier_sym is None or not isinstance(threads, int) or threads < 1:
                continue
            if tier_sym != (baked.get(sym) or {}).get("tier"):
                continue  # tier mismatch -> needs a profile build, not an overlay
            self._runner.set_threads_for(idx, int(threads))
            n += 1
        return n

    def _launch_indices(self):
        """Index runtime settings only when the compiled enum order is known."""
        from grid_codegen.algo_registry import launch_config_descriptors

        symbols = self._meta.get("launch_symbols")
        if not symbols or symbols != [d.key for d in launch_config_descriptors()]:
            return {}
        if not hasattr(self._runner, "algo_count") or self._runner.algo_count() != len(symbols):
            return {}
        return {symbol: i for i, symbol in enumerate(symbols)}

    def _overlay_context(self):
        """Read the requested overlay, checking it against the stored build."""
        import json
        from grid_codegen.algo_registry import build_launch_config_algo_to_symbol
        from grid_codegen.launch_config import LAUNCH_CONFIG_TIER_SYMBOL, _profile_path

        robot_key = self._meta.get("launch_config_robot")
        gpu = self._meta.get("launch_config_gpu")
        baked = self._meta.get("baked_launch_config")
        if not robot_key or not gpu or not baked:
            return None
        indexes = self._launch_indices()
        if not indexes:
            return None
        try:
            with open(_profile_path(robot_key, gpu)) as f:
                doc = json.load(f)
        except (OSError, ValueError):
            return None
        base = "floating" if self.floating_base else "fixed"
        return doc, base, build_launch_config_algo_to_symbol(), indexes, baked, LAUNCH_CONFIG_TIER_SYMBOL

    def install_device_pool(self, alloc_fn) -> int:
        """Framework-allocator integration (2026-09-09): carve GRiD's entire
        gridData device arena out of a slab the embedding framework allocates
        (jax: an XLA-pool ``jnp`` buffer; torch: a caching-allocator tensor)
        instead of raw ``cudaMalloc`` — so framework preallocation (XLA's 75%)
        and GRiD's allocations stop fighting (the h1_2 "launch failed" class).

        ``alloc_fn(nbytes) -> (buffer, device_ptr)`` allocates ``nbytes`` on
        the CUDA device via the framework and returns the keep-alive object
        plus its raw device address. Must run BEFORE the first kernel call
        (the arena init is lazy). Honors ``GRID_WORKSPACE_TIMESTEP_SLOTS``;
        when the framework cannot fit the full-slot slab the slot count is
        halved down to 1 (mirroring the auto-fit) before giving up. Returns
        the installed slab size in bytes, or 0 when the pool stays off (the
        ``cudaMalloc`` path with its own VRAM auto-fit remains the fallback).
        The slab is held by the shared native owner until its last Runner closes.
        A live arena is never reset to install a pool; late framework views keep
        using that arena without erasing model updates."""
        import os
        import warnings
        try:
            if self._runner.has_owned_device_pool() or int(self._runner.device_pool_used()) > 0:
                # a sibling surface (jax/torch handle on the SAME .so) already
                # installed a pool and the arena carved from it — nothing to do,
                # and closing a live arena here would drop tools/runtime tables.
                return 0
        except Exception:
            pass
        env = os.environ.get("GRID_WORKSPACE_TIMESTEP_SLOTS", "")
        slots = int(env) if env.strip().isdigit() and int(env) > 0 else 0
        full = slots if slots > 0 else int(self.max_batch)
        try_slots = full
        while True:
            n = int(self._runner.device_pool_bytes(try_slots))
            if n <= 0:
                return 0
            try:
                buf, ptr = alloc_fn(n)
            except Exception:
                if try_slots <= 1:
                    warnings.warn(
                        "install_device_pool: framework allocator could not fit "
                        "even a 1-slot slab — staying on the cudaMalloc path")
                    return 0
                try_slots = _smaller_slab_slots(try_slots)
                continue
            installed = self._runner.install_owned_device_pool(int(ptr), n, try_slots, buf)
            return n if installed else 0

    def apply_batch_overlay(self, profile: str = "ffi") -> int:
        """Arm the E6 batch-switch from this profile's ``<profile>_bases_by_n``
        block: for each algo with a small-batch winner recorded there, calls with
        batch <= the threshold launch at that winner's thread count instead of the
        large-batch default. The pick is a stateless per-call threshold compare in
        the .so (no hysteresis; CUDA-graph capture sees one stable pick since a
        graph freezes its batch).

        Bucket keys are the sweep batch sizes (today just ``"16"``); the threshold
        is ``<profile>_by_n_threshold`` when present, else the geometric midpoint
        of the smallest bucket and the bake batch (16/256 -> 64). Same safety
        rules as apply_profile_overlay: enum-index derivation from the descriptor
        table, algo_count drift refusal, and SKIP on any entry whose tier differs
        from the baked ffi tier. Returns the number of algos armed; 0 if no by-n
        block exists.
        """
        ctx = self._overlay_context()
        if ctx is None:
            return 0
        doc, base, algo_to_symbol, algo_index, baked, tier_symbol = ctx
        by_n = doc.get(str(profile) + "_bases_by_n") or {}
        buckets = sorted(int(k) for k in by_n.keys() if str(k).isdigit())
        if not buckets:
            return 0
        bucket = buckets[0]  # the small-batch regime (one bucket today)
        prof = (by_n.get(str(bucket)) or {}).get(base) or {}
        if not prof:
            return 0
        thr = doc.get(str(profile) + "_by_n_threshold")
        if not isinstance(thr, int) or thr < 1:
            bake_n = doc.get("autotune_N") if isinstance(doc.get("autotune_N"), int) else 256
            thr = max(bucket, int((bucket * bake_n) ** 0.5))  # 16/256 -> 64
        n = 0
        for key, cfg in prof.items():
            sym = algo_to_symbol.get(key)
            idx = algo_index.get(sym)
            tier_sym = tier_symbol.get(str(cfg.get("tier", "")).lower())
            threads = cfg.get("threads")
            if idx is None or tier_sym is None or not isinstance(threads, int) or threads < 1:
                continue
            if tier_sym != (baked.get(sym) or {}).get("tier"):
                continue  # tier mismatch -> needs a profile build, not an overlay
            self._runner.set_threads_for_n(idx, int(thr), int(threads))
            n += 1
        return n

    # ─── algorithms ──────────────────────────────────────────────────────────
    #
    # All methods take 2D arrays in the handle dtype: ``q`` is (B, nq) and the
    # velocity-like inputs qd/qdd/u are (B, nv) — the tangent width, as in
    # Pinocchio and MuJoCo (2026-09-26 width contract). VALUE vector outputs
    # (torque c, qdd) are (B, nv). MATRIX / Jacobian outputs are tangent-space
    # too: crba/minv -> (B, nv, nv); the dynamics gradients -> (B, nv, 2*nv).
    # On a scalar-joint FIXED base nq == nv; a quaternion joint adds one
    # configuration coordinate (floating base: nq = nv + 1). The kernels' padded
    # NUM_JOINTS-strided staging layout is internal to the compiled .so.

    @property
    def num_bodies(self) -> int:
        """Number of bodies/links (incl. the base for floating-base). The
        external-force array ``f_ext`` holds six scalars per body: ``(B, num_bodies, 6)``
        or ``(B, 6*num_bodies)``, or one load without the batch dimension."""
        return self._runner.num_bodies

    def _prep_f_ext(self, q, f_ext):
        """Validate + coerce the optional external-force argument.

        ``f_ext`` is ``(B, num_bodies, 6)`` or ``(B, 6*num_bodies)`` in the handle
        dtype, body-major, each per-body wrench ordered ``[angular(3); linear(3)]``
        in that link's local frame. One load, given without the batch dimension
        (``(num_bodies, 6)`` or ``(6*num_bodies,)``) or with a batch of one, is
        broadcast to every sample of the state batch. Any other width or batch
        shape raises ``ValueError``.
        This matches ``RBDReference.apply_external_forces`` (which subtracts the
        local wrench from the per-body force, ``f[:, i] -= f_ext[i]``) and the
        GATO/CUDA ``f -= f_ext`` convention. Returns None (no-op) if f_ext is
        None, keeping the no-f_ext path identical to before.
        """
        if f_ext is None:
            return None
        force = np.asarray(f_ext, dtype=self._dt)
        return np.ascontiguousarray(_external_force_rows(force, self.num_bodies, q.shape, np.broadcast_to))

    def _link_wrench(self, q_pin, f_ext, wrench_convention=None, convention=None):
        """The link-frame rows the kernels read, for a load given in either
        layout. ``q_pin`` is the pinocchio-convention configuration the load is
        applied at. A world-fixed load is converted on the GPU at ``q_pin``."""
        selected = self._resolve_wrench_convention(wrench_convention, convention)
        rows = self._prep_f_ext(q_pin, f_ext)
        if rows is None or selected == "grid_link_origin":
            return rows
        if not getattr(self._runner, "has_xfrc_to_link_wrench", False):
            raise NotImplementedError(
                "wrench_convention='mujoco_world_com' needs a robot built with 'inverse_dynamics' "
                "in its algorithm_list by this version of grid_rbd; rebuild it with "
                "register_robot(..., force_rebuild=True), or pass wrench_convention='grid_link_origin'.")
        return self._convert_rows(np.ascontiguousarray(q_pin, dtype=self._dt), rows)

    # ─── application point of a world-fixed load ──────────────────────────
    def _active_point(self, batch):
        """The caller's application points in force on this thread (``point=`` of the
        public method that is running), as ``(batch, 3*num_bodies)`` in the handle
        dtype, or None for the baked centres of mass."""
        from ._surface_common import _POINT
        entry = getattr(_POINT, "value", None)
        if entry is None or entry[0] is not self:
            return None
        table = entry[1]
        if table.shape[0] not in (1, batch):
            raise ValueError(f"point has {table.shape[0]} tables for a batch of {batch}")
        return np.ascontiguousarray(np.broadcast_to(table, (batch, table.shape[1])), dtype=self._dt)

    @property
    def xfrc_points(self):
        """The baked application point of a MuJoCo ``xfrc_applied`` row on each project
        body, ``(num_bodies, 3)`` in the link frame: the centre of mass of the body
        with every link joined to it by fixed joints, as generated. ``point=`` on the
        MuJoCo interfaces replaces it per call. Read back from the conversion kernel."""
        cached = getattr(self, "_xfrc_points_cache", None)
        if cached is None:
            if not getattr(self._runner, "has_xfrc_to_link_wrench", False):
                raise NotImplementedError(
                    "xfrc_points needs a robot built with 'inverse_dynamics' in its algorithm_list "
                    "by this version of grid_rbd; rebuild it with register_robot(..., force_rebuild=True).")
            nb = self.num_bodies
            q = np.zeros((1, self.num_joints), dtype=self._dt)
            for _kind, qi, _vi, nq, nv in self.configuration_layout:
                if nq != nv:
                    q[0, qi + nq - 1] = 1          # identity quaternion, xyzw
            # A unit force along world axis k converts to [c x r_k; r_k] with r_k = R^T e_k,
            # and sum_k r_k x (c x r_k) = 2 c for the orthonormal r_k.
            total = np.zeros((nb, 3))
            for k in range(3):
                rows = np.zeros((1, nb, 6), dtype=self._dt)
                rows[0, :, k] = 1
                link = np.asarray(self._runner.xfrc_to_link_wrench(q, rows.reshape(1, 6 * nb)),
                                  dtype=np.float64).reshape(nb, 6)
                total += np.cross(link[:, 3:], link[:, :3])
            cached = self._xfrc_points_cache = 0.5 * total
        return cached.copy()

    def _convert_rows(self, q_pin, rows):
        """World rows to link-frame wrenches at ``q_pin`` on the GPU, acting at the
        point in force. The kernel moves the torque from the baked centre of mass
        ``c`` to the link origin; another point ``p`` adds ``(p - c) x f`` in the link
        frame, exactly."""
        link = self._runner.xfrc_to_link_wrench(q_pin, rows)
        point = self._active_point(q_pin.shape[0])
        if point is None:
            return link
        nb = self.num_bodies
        wrench = np.array(link, dtype=np.float64).reshape(-1, nb, 6)
        arm = point.reshape(-1, nb, 3).astype(np.float64) - self.xfrc_points
        wrench[:, :, :3] += np.cross(arm, wrench[:, :, 3:])
        return np.ascontiguousarray(wrench.reshape(-1, 6 * nb), dtype=self._dt)

    def _world_wrench_step(self, key, q, qd, u, dt, it, gravity, xfrc):
        """One integrator step with ``xfrc`` held fixed in the world: the twin
        kernel converts the rows at each stage configuration."""
        if not getattr(self._runner, "has_integrator_world_wrench", False):
            raise NotImplementedError(
                f"{key} under wrench_convention='mujoco_world_com' needs a robot built with "
                "'integrator' and 'inverse_dynamics' in its algorithm_list by this version of "
                "grid_rbd; rebuild it with register_robot(..., force_rebuild=True), or pass "
                "wrench_convention='grid_link_origin'.")
        if self._active_point(q.shape[0]) is not None:
            return self._world_wrench_step_at_point(key, q, qd, u, float(dt), it, float(gravity), xfrc)
        return self._runner.integrator_world_wrench(q, qd, u, float(dt), it, float(gravity),
                                                    self._prep_f_ext(q, xfrc))

    def _world_wrench_step_at_point(self, key, q, qd, u, dt, it, gravity, xfrc):
        """The step under a world-fixed load acting at a caller's point. The stage-wise
        kernel converts at the baked centres of mass, so with a point the stages are
        taken here. A single-stage scheme evaluates the dynamics once, at ``q``:
        converting there is exact and the ordinary kernel takes the step. A multistage
        scheme repeats the kernel's stage recurrence with the load converted at every
        stage configuration, on scalar joints (a stage configuration is then ``q`` plus
        a multiple of a velocity)."""
        from grid_codegen.algorithms._integrator_gradient import _INTEGRATOR_BUTCHER
        name = {code: scheme for scheme, code in _INTEGRATOR_CODES.items()}[it]
        rows = self._prep_f_ext(q, xfrc)
        if name.upper() not in _INTEGRATOR_BUTCHER:
            return self._runner.integrator(q, qd, u, dt, it, gravity=gravity, f_ext=self._convert_rows(q, rows))
        if self.num_joints != self.num_vel:
            raise NotImplementedError(
                f"{key} with point= and integrator_type={name!r} is not implemented for a robot with "
                "spherical joints: the stage-wise kernel converts at the baked centres of mass. Use "
                "euler, semi_implicit_euler or constant_acceleration, or leave point unset.")
        _, c_list, b_list = _INTEGRATOR_BUTCHER[name.upper()]
        vel, acc = [], []
        for stage in range(len(b_list)):
            if stage == 0:
                q_s, v_s = q, qd
            else:
                c = c_list[stage - 1] * dt
                q_s = np.ascontiguousarray(q + c * vel[stage - 1], dtype=self._dt)
                v_s = np.ascontiguousarray(qd + c * acc[stage - 1], dtype=self._dt)
            vel.append(v_s)
            acc.append(np.asarray(self._runner.forward_dynamics(q_s, v_s, u, gravity, self._convert_rows(q_s, rows))))
        q_new = q + dt * sum(b * v for b, v in zip(b_list, vel))
        v_new = qd + dt * sum(b * a for b, a in zip(b_list, acc))
        return np.ascontiguousarray(np.concatenate((q_new, v_new), axis=1), dtype=self._dt)

    def world_wrench_jacobian(self, q, *, point=None, _convention=None):
        """The map from MuJoCo ``xfrc_applied`` rows to the generalized force they apply.

        Returns ``G`` of shape ``(B, NV, 6*num_bodies)`` with ``tau_ext = G xfrc`` and
        ``tau = ID - tau_ext``: column ``6*i + r`` is the generalized force of a unit
        row component ``r`` (``[force; torque]``, world-aligned) on body ``i``. The
        force columns are the world velocity of the application point per unit joint
        velocity and the torque columns the angular velocity, so ``G^T`` pulls a
        joint-space cotangent back onto the rows. ``-G`` is ``dtau_dxfrc`` and
        ``Minv G`` is ``dqdd_dxfrc`` of :py:meth:`xfrc_gradient`. ``point`` replaces
        the baked centres of mass (see :py:meth:`xfrc_to_link_wrench`). Computed on
        the GPU. Pinocchio coordinates; a floating base under the MuJoCo convention is
        not supported."""
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "world_wrench_jacobian is not available in MuJoCo coordinates on a floating base.")
        q = np.ascontiguousarray(q, dtype=self._dt)
        if not getattr(self._runner, "has_world_wrench_jacobian", False):
            raise NotImplementedError(
                "world_wrench_jacobian is not in this robot's library: it needs 'inverse_dynamics' in "
                "the algorithm_list, a build by this version of grid_rbd, and no polynomial joint "
                "coupling; rebuild it with register_robot(..., force_rebuild=True).")
        nv = self.num_vel
        raw = self._world_kernel("world_wrench_jacobian", q, self._active_point(q.shape[0]))
        return np.ascontiguousarray(raw.reshape(q.shape[0], 6 * self.num_bodies, nv).transpose(0, 2, 1))

    def _world_kernel(self, name, *args):
        """Launch one world-form kernel. The wrapper exports the entry point for
        every robot and compiles its body out when the generator emits no such
        kernel (a polynomial joint coupling), so the ``has_`` flags are true there
        and the launch reports a kernel that is not built. That report becomes the
        refusal the public methods document."""
        try:
            return getattr(self._runner, name)(*args)
        except RuntimeError as exc:
            if "not built into this robot .so" not in str(exc):
                raise
            raise NotImplementedError(
                f"{name} is not in this robot's library: the derivative of a world-fixed wrench "
                "(wrench_convention='mujoco_world_com') is not generated for a robot with a "
                "polynomial joint coupling, and needs 'inverse_dynamics' in the algorithm_list. "
                "Values under a world-fixed load (inverse_dynamics, forward_dynamics, the steps) are "
                "available; pass wrench_convention='grid_link_origin' for the link-constant "
                "derivatives.") from exc

    def _world_form(self, name, q, rows):
        """Launch the first- or second-order world-form kernel: the baked-point
        kernel, or its twin with the application points in force."""
        point = self._active_point(q.shape[0])
        if point is None:
            return self._world_kernel(name, q, rows)
        if not getattr(self._runner, "has_world_wrench_jacobian", False):
            raise NotImplementedError(
                f"{name} with point= needs a robot built by this version of grid_rbd; rebuild it "
                "with register_robot(..., force_rebuild=True).")
        return self._world_kernel(name + "_point", q, rows, point)

    def world_wrench_gradient(self, q, xfrc, *, point=None, _convention=None):
        """Configuration derivative of the generalized force of a world-fixed wrench.

        Returns ``C`` of shape ``(B, NV, NV)`` with ``C[b, k, m] = d tau_ext[k] / dq_m``
        in the configuration tangent, where ``tau = ID - tau_ext`` and ``xfrc`` holds
        MuJoCo ``xfrc_applied`` rows fixed in the world (layout as in
        :py:meth:`xfrc_to_link_wrench`). With ``dID/dq`` the unloaded inverse-dynamics
        gradient, ``dtau/dq = dID/dq - C`` and ``dqdd/dq = -Minv (dID/dq - C)`` at the
        loaded acceleration; the velocity blocks do not change. ``C`` is the whole
        configuration derivative of the applied force (the motion of the joint axes
        and of the application points under it), not only the turning of the force in
        the link frame. It is not symmetric when torques are present. ``point`` replaces
        the baked centres of mass. Computed on the GPU. Pinocchio coordinates; a
        floating base under the MuJoCo convention is not supported."""
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "world_wrench_gradient is not available in MuJoCo coordinates on a floating base.")
        q = np.ascontiguousarray(q, dtype=self._dt)
        rows = self._prep_f_ext(q, xfrc)
        if rows is None:
            raise ValueError("world_wrench_gradient needs an xfrc array")
        if not getattr(self._runner, "has_world_wrench_gradient", False):
            raise NotImplementedError(
                "a world-fixed wrench gradient (wrench_convention='mujoco_world_com') is not in this "
                "robot's library: it needs 'inverse_dynamics' in the algorithm_list, a build by this "
                "version of grid_rbd, and no polynomial joint coupling. Pass "
                "wrench_convention='grid_link_origin' for the link-constant gradient.")
        nv = self.num_vel
        raw = self._world_form("world_wrench_gradient", q, rows)
        return np.ascontiguousarray(raw.reshape(q.shape[0], nv, nv).transpose(0, 2, 1))

    def world_wrench_hessian(self, q, xfrc, *, point=None, _convention=None):
        """Second configuration derivative of the generalized force of a world-fixed wrench.

        Returns ``H`` of shape ``(B, NV, NV, NV)`` with
        ``H[b, k, m, l] = d/dq_l (d tau_ext[k] / dq_m)`` in the configuration tangent,
        the derivative of :py:meth:`world_wrench_gradient`. With ``tau = ID - tau_ext``,
        ``d2tau/dq2 = d2ID/dq2 - H`` where ``d2ID/dq2`` is the unloaded block; the
        velocity, mixed and ``dM/dq`` blocks of :py:meth:`idsva_so` do not depend on
        the load. ``H`` is not symmetric in its last two indices when the robot has a
        spherical or free joint. ``point`` replaces the baked centres of mass.
        Computed on the GPU. Pinocchio coordinates; a floating base under the MuJoCo
        convention is not supported."""
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "world_wrench_hessian is not available in MuJoCo coordinates on a floating base.")
        q = np.ascontiguousarray(q, dtype=self._dt)
        rows = self._prep_f_ext(q, xfrc)
        if rows is None:
            raise ValueError("world_wrench_hessian needs an xfrc array")
        if not getattr(self._runner, "has_world_wrench_hessian", False):
            raise NotImplementedError(
                "a world-fixed wrench Hessian (wrench_convention='mujoco_world_com') is not in this "
                "robot's library: it needs 'inverse_dynamics' in the algorithm_list, a build by this "
                "version of grid_rbd, and no polynomial joint coupling. Pass "
                "wrench_convention='grid_link_origin' for the link-constant second-order terms.")
        nv = self.num_vel
        raw = self._world_form("world_wrench_hessian", q, rows)
        # the kernel writes entry [k + NV*(m + NV*l)]
        return np.ascontiguousarray(raw.reshape(q.shape[0], nv, nv, nv).transpose(0, 3, 2, 1))

    def _world_wrench_turning(self, q, xfrc, link):
        """``P = C - C_link`` of shape ``(B, NV, NV)``: what holding the wrench fixed in
        the world adds to ``d tau_ext/dq`` beyond holding it fixed in the link.
        ``C_link`` is read off the inverse-dynamics gradient kernel as the difference
        of its unloaded and link-loaded configuration blocks (the load enters inverse
        dynamics affinely, so the difference does not depend on the motion). A
        first-order change of configuration then acts on the acceleration like the
        generalized force ``P dq``: ``dqdd/dq = (link-constant) + Minv P``."""
        nv = self.num_vel
        zero = np.zeros((q.shape[0], nv), dtype=self._dt)
        blocks = [self._shape_out("inverse_dynamics_gradient",
                                  self._runner.inverse_dynamics_gradient(q, zero, None, 0.0, f, None))[:, :, :nv]
                  for f in (None, link)]
        return self.world_wrench_gradient(q, xfrc, _convention="pinocchio") - (blocks[0] - blocks[1])

    def _world_wrench_step_gradient(self, key, q, qd, u, dt, integrator_type, gravity, xfrc):
        """``[A | B]`` of one integrator step with ``xfrc`` held fixed in the world
        (fixed base), shape ``(B, 2*NV, 3*NV)``.

        Single-stage schemes: the gradient kernel runs with the wrench converted at
        ``q``, which gives the link-constant result; the turning of the force then
        enters as the generalized force ``P dq`` and is carried by the kernel's own
        input block, ``d x_next/dq += (d x_next/du) P``. Multistage schemes evaluate
        the dynamics at several configurations, so the stage recurrence is composed
        here from the world-fixed forward-dynamics gradient at every stage."""
        from grid_codegen.algorithms._integrator_gradient import _INTEGRATOR_BUTCHER
        nv = self.num_vel
        name = str(integrator_type).lower()
        it = _integrator_code(name)
        dt = float(dt)
        self._check_nv_width(qd, "qd")
        self._check_nv_width(u, "u")
        if name.upper() not in _INTEGRATOR_BUTCHER:
            link = self._link_wrench(q, xfrc, "mujoco_world_com", "mujoco")
            raw = self._runner.integrator_gradient(q, qd, u, dt, it, gravity=float(gravity), f_ext=link)
            grad = np.ascontiguousarray(self._shape_out("integrator_gradient", raw))
            grad[:, :, :nv] += np.matmul(grad[:, :, 2 * nv:], self._world_wrench_turning(q, xfrc, link))
            return grad
        if self.num_joints != nv:
            raise NotImplementedError(
                f"{key} with integrator_type={name!r} is not implemented for a robot with spherical "
                "joints (multistage step gradients are generated for scalar joints only), with or "
                "without a load. Use euler, semi_implicit_euler or constant_acceleration.")
        # Why this recurrence is on the host. The single-stage identity above needs
        # one base point: the world-fixed step equals the link-constant step at the
        # input u + tau_d(q) only when every dynamics evaluation happens at q. A
        # multistage scheme evaluates at stage configurations q_s, where the link
        # wrench is converted again (integrator_world_wrench_kernel), so each stage
        # needs its own P(q_s) inside the chain rule. The generated gradient device
        # function (grid_codegen/algorithms/_integrator_gradient.py) has no slot for
        # that: it would need, per stage, the conversion at q_s, the world-form
        # prologue and C(q_s) of world_wrench_gradient_kernel (12 NB + 3 NB + 12 ncol
        # scalars of scratch beyond the integrator-gradient arena and its spill
        # tiers), the link-constant C_link(q_s), and Minv (C - C_link) added to the
        # stage dqdd/dq before the stage is folded. Until that twin is emitted, the
        # recurrence below repeats the emitter's (same Butcher table, same folding
        # order) from three GPU-backed calls per stage. Two tests tie it to the
        # generated kernel and to the loaded step: a zero world load must reproduce
        # the unloaded kernel, and the result must match a central difference of
        # the loaded world-fixed integrator.
        _, c_list, b_list = _INTEGRATOR_BUTCHER[name.upper()]
        batch = q.shape[0]
        eye = np.broadcast_to(np.eye(nv, dtype=self._dt), (batch, nv, nv))
        zero = np.zeros((batch, nv, nv), dtype=self._dt)
        Eq = np.concatenate((eye, zero, zero), axis=2)
        Ev = np.concatenate((zero, eye, zero), axis=2)
        load = dict(gravity=float(gravity), f_ext=xfrc, wrench_convention="mujoco_world_com", _convention="mujoco")
        vel, acc, Dv, Da = [], [], [], []
        for stage in range(len(b_list)):
            if stage == 0:
                q_s, v_s, Dq_s, Dv_s = q, qd, Eq, Ev
            else:
                c = c_list[stage - 1] * dt
                q_s = np.ascontiguousarray(q + c * vel[stage - 1], dtype=self._dt)
                v_s = np.ascontiguousarray(qd + c * acc[stage - 1], dtype=self._dt)
                Dq_s = Eq + c * Dv[stage - 1]
                Dv_s = Ev + c * Da[stage - 1]
            J = self.forward_dynamics_gradient(q_s, v_s, u, **load)
            Minv = self.minv(q_s, _convention="pinocchio")
            vel.append(v_s)
            acc.append(np.asarray(self.forward_dynamics(q_s, v_s, u, **load)))
            Dv.append(Dv_s)
            Da.append(np.matmul(J[:, :, :nv], Dq_s) + np.matmul(J[:, :, nv:], Dv_s)
                      + np.concatenate((zero, zero, Minv), axis=2))
        top = Eq + dt * sum(b * D for b, D in zip(b_list, Dv))
        bottom = Ev + dt * sum(b * D for b, D in zip(b_list, Da))
        return np.ascontiguousarray(np.concatenate((top, bottom), axis=1), dtype=self._dt)

    def _world_wrench_gradient_floating(self, key, qpos, qvel, qacc, qfrc, gravity, xfrc, out):
        """First-order inverse (``qacc`` given) or forward (``qfrc`` given) dynamics
        of a floating base in MuJoCo coordinates under a world-fixed wrench,
        shape ``(B, NV, 2*NV)``.

        The pin gradients are composed as on a fixed base (the unloaded
        inverse-dynamics gradient minus ``C``), then mapped to MuJoCo coordinates on
        the host by the transforms the kernel twins bake in: a MuJoCo derivative in
        ``qpos`` holds ``qvel``, ``qacc`` and the applied force fixed in MuJoCo
        coordinates, and the load fixed in the world."""
        from . import _mujoco
        nv = self.num_vel
        self._check_out(key, out, np.shape(qpos)[0], 2 * nv * nv)
        q_pin, qd_pin, qdd_pin, u_pin, R = self._mjx_inputs(qpos, qvel, qacc, qfrc)
        q = np.ascontiguousarray(q_pin, dtype=self._dt)
        qd = np.ascontiguousarray(qd_pin, dtype=self._dt)
        self._check_nv_width(qd, "qd")
        link = self._link_wrench(q, xfrc, "mujoco_world_com", "mujoco")
        C = self.world_wrench_gradient(q, xfrc, _convention="pinocchio")
        id_gradient = lambda acc: self._shape_out(
            "inverse_dynamics_gradient", self._runner.inverse_dynamics_gradient(q, qd, acc, gravity, None, None))
        if qfrc is None:
            qdd = np.ascontiguousarray(qdd_pin, dtype=self._dt)
            self._check_nv_width(qdd, "qdd")
            unloaded = id_gradient(qdd)
            tau = self._runner.inverse_dynamics(q, qd, qdd, gravity, link)
            dq, dqd = _mujoco.id_gradient_pin_to_mjx(
                unloaded[:, :, :nv] - C, unloaded[:, :, nv:], self.crba(q, _convention="pinocchio"),
                tau, qd_pin, qdd_pin, R)
        else:
            u = np.ascontiguousarray(u_pin, dtype=self._dt)
            self._check_nv_width(u, "u")
            qdd = np.ascontiguousarray(self._runner.forward_dynamics(q, qd, u, gravity, link), dtype=self._dt)
            Minv = self.minv(q, _convention="pinocchio")
            dq_pin = -np.matmul(Minv, id_gradient(qdd)[:, :, :nv] - C)
            dqd_pin = self._shape_out("forward_dynamics_gradient",
                                      self._runner.forward_dynamics_gradient(q, qd, u, gravity, link, None))[:, :, nv:]
            dq, dqd = _mujoco.fd_gradient_pin_to_mjx(dq_pin, dqd_pin, Minv, qdd, qd_pin, u_pin, R)
        grad = np.concatenate((dq, dqd), axis=2).astype(self._dt)
        if out is None:
            return grad
        # caller-owned buffer (validated on entry): two column-major NV x NV halves
        # per item, returned as a view
        view = out.reshape(grad.shape[0], 2 * nv, nv).transpose(0, 2, 1)
        view[...] = grad
        return view

    def _world_wrench_step_floating(self, key, qpos, qvel, qfrc, dt, integrator_type, gravity, xfrc):
        """One MuJoCo-convention step of a floating base under a world-fixed wrench.

        The MuJoCo free-joint step is defined for Euler and semi-implicit Euler,
        which evaluate the dynamics once, at the initial configuration: converting
        the wrench there is exact. The pin integrator kernel takes the step on the
        pin-converted state and the MuJoCo output map follows on the host, the same
        map the MuJoCo integrator kernel applies in its epilogue."""
        from . import _mujoco
        name = str(integrator_type).lower()
        it = _integrator_code(name)
        if name not in ("euler", "semi_implicit_euler"):
            raise NotImplementedError(
                f"{key} under the MuJoCo convention on a floating base supports integrator_type "
                f"'euler' and 'semi_implicit_euler' only; got {name!r}.")
        q_pin, qd_pin, _, u_pin, R = self._mjx_inputs(qpos, qvel, u=qfrc)
        q = np.ascontiguousarray(q_pin, dtype=self._dt)
        qd = np.ascontiguousarray(qd_pin, dtype=self._dt)
        u = np.ascontiguousarray(u_pin, dtype=self._dt)
        self._check_nv_width(qd, "qd")
        self._check_nv_width(u, "u")
        link = self._link_wrench(q, xfrc, "mujoco_world_com", "mujoco")
        x = self._runner.integrator(q, qd, u, float(dt), it, gravity=float(gravity), f_ext=link)
        out = _mujoco.integrator_step_pin_to_mjx(x, q_pin, qd_pin, R, float(dt),
                                                 name == "semi_implicit_euler", self.num_joints)
        return np.ascontiguousarray(out, dtype=self._dt)

    def _world_wrench_curvature(self, q, xfrc, link):
        """``Q = H - H_link`` of shape ``(B, NV, NV, NV)``, the configuration
        derivative of :py:meth:`_world_wrench_turning`: what holding the wrench fixed
        in the world adds to ``d2 tau_ext/dq2`` beyond holding it fixed in the link.
        ``H_link`` is read off the second-order inverse-dynamics kernel as the
        difference of its unloaded and link-loaded configuration blocks."""
        nv = self.num_vel
        zero = np.zeros((q.shape[0], nv), dtype=self._dt)
        blocks = [self._shape_out("idsva_so", self._runner.idsva_so(q, zero, zero, 4 * nv ** 3, 0.0, f, None))[0]
                  for f in (None, link)]
        return self.world_wrench_hessian(q, xfrc, _convention="pinocchio") - (blocks[0] - blocks[1])

    def _world_wrench_step_hessian(self, key, q, qd, u, dt, integrator_type, gravity, xfrc):
        """Step Hessian and step Jacobian of one Euler or semi-implicit Euler step
        with ``xfrc`` held fixed in the world, in pin coordinates:
        ``(B, 2*NV, 3*NV, 3*NV)`` and ``(B, 2*NV, 3*NV)``.

        With ``tau_d(q)`` the generalized force of the world-fixed load minus that of
        the same load frozen in the links at the base point, the world-fixed step is
        the link-constant step evaluated at the input ``u + tau_d(q)``, at every
        configuration. ``tau_d`` vanishes at the base point, its first derivative is
        ``P`` (:py:meth:`_world_wrench_turning`) and its second is ``Q``
        (:py:meth:`_world_wrench_curvature`). The chain rule through
        ``z -> (q, qd, u + tau_d(q))``, whose Jacobian is ``T = [[I,0,0],[0,I,0],[P,0,I]]``,
        gives the Jacobian ``G T`` and the Hessian
        ``H[o,a,b] = sum H_link[o,a',b'] T[a',a] T[b',b] + sum_m G[o,u_m] Q[m,b,a]``
        (the last term on the configuration block only), with ``G`` and ``H_link`` the
        kernels' link-constant results at the wrench converted at ``q``. The retract
        terms stay inside the kernels, so this holds for spherical and free joints."""
        nv = self.num_vel
        name = str(integrator_type).lower()
        it = _integrator_code(name)
        if name not in ("euler", "semi_implicit_euler"):
            raise NotImplementedError(
                f"{key} supports integrator_type 'euler' and 'semi_implicit_euler' only "
                f"(multistage step Hessians are not generated); got {name!r}.")
        dt = float(dt)
        self._check_nv_width(qd, "qd")
        self._check_nv_width(u, "u")
        link = self._link_wrench(q, xfrc, "mujoco_world_com", "mujoco")
        x = np.ascontiguousarray(np.concatenate((q, qd), axis=1), dtype=self._dt)
        hess = self._shape_out("plant_step_hessian",
                               self._runner.plant_step_hessian(x, u, dt, it, float(gravity), link))
        grad = self._shape_out("integrator_gradient",
                               self._runner.integrator_gradient(q, qd, u, dt, it, gravity=float(gravity), f_ext=link))
        batch = q.shape[0]
        T = np.broadcast_to(np.eye(3 * nv, dtype=self._dt), (batch, 3 * nv, 3 * nv)).copy()
        T[:, 2 * nv:, :nv] = self._world_wrench_turning(q, xfrc, link)
        world = np.einsum("boxy,bxa,byc->boac", hess, T, T)
        world[:, :, :nv, :nv] += np.einsum("bom,bmca->boac", grad[:, :, 2 * nv:],
                                           self._world_wrench_curvature(q, xfrc, link))
        return np.ascontiguousarray(world, dtype=self._dt), np.matmul(grad, T), link

    def _world_wrench_floating_step_inputs(self, key, qpos, qvel, qfrc, integrator_type):
        """Pin inputs of a MuJoCo-convention step of a floating base, which is
        defined for Euler and semi-implicit Euler only."""
        name = str(integrator_type).lower()
        _integrator_code(name)
        if name not in ("euler", "semi_implicit_euler"):
            raise NotImplementedError(
                f"{key} under the MuJoCo convention on a floating base supports integrator_type "
                f"'euler' and 'semi_implicit_euler' only; got {name!r}.")
        q_pin, qd_pin, _, u_pin, R = self._mjx_inputs(qpos, qvel, u=qfrc)
        q = np.ascontiguousarray(q_pin, dtype=self._dt)
        qd = np.ascontiguousarray(qd_pin, dtype=self._dt)
        u = np.ascontiguousarray(u_pin, dtype=self._dt)
        self._check_nv_width(qd, "qd")
        self._check_nv_width(u, "u")
        return name, q, qd, u, qd_pin, u_pin, R

    def _world_wrench_step_gradient_floating(self, key, qpos, qvel, qfrc, dt, integrator_type, gravity, xfrc):
        """``[A | B]`` of one MuJoCo-convention Euler or semi-implicit Euler step of a
        floating base under a world-fixed wrench, shape ``(B, 2*NV, 3*NV)``: the pin
        world-fixed step Jacobian (:py:meth:`_world_wrench_step_gradient`) mapped to
        MuJoCo coordinates on the host, the map the kernel twin applies in its epilogue."""
        from . import _mujoco
        name, q, qd, u, qd_pin, u_pin, R = self._world_wrench_floating_step_inputs(key, qpos, qvel, qfrc, integrator_type)
        grad = self._world_wrench_step_gradient(key, q, qd, u, dt, name, gravity, xfrc)
        link = self._link_wrench(q, xfrc, "mujoco_world_com", "mujoco")
        qdd = self._runner.forward_dynamics(q, qd, u, float(gravity), link)
        out = _mujoco.integrator_gradient_pin_to_mjx(grad, qdd, qd_pin, u_pin, R, float(dt),
                                                     name == "semi_implicit_euler")
        return np.ascontiguousarray(out, dtype=self._dt)

    def _world_wrench_step_hessian_floating(self, key, qpos, qvel, qfrc, dt, integrator_type, gravity, xfrc):
        """Step Hessian of one MuJoCo-convention Euler or semi-implicit Euler step of a
        floating base under a world-fixed wrench, shape ``(B, 2*NV, 3*NV, 3*NV)``: the
        pin world-fixed Hessian and Jacobian (:py:meth:`_world_wrench_step_hessian`)
        mapped to MuJoCo coordinates on the host."""
        from . import _mujoco
        name, q, qd, u, qd_pin, u_pin, R = self._world_wrench_floating_step_inputs(key, qpos, qvel, qfrc, integrator_type)
        hess, grad, link = self._world_wrench_step_hessian(key, q, qd, u, dt, name, gravity, xfrc)
        qdd = self._runner.forward_dynamics(q, qd, u, float(gravity), link)
        out = _mujoco.integrator_hessian_pin_to_mjx(hess, grad, qdd, qd_pin, u_pin, R, float(dt),
                                                    name == "semi_implicit_euler")
        return np.ascontiguousarray(out, dtype=self._dt)

    def _world_wrench_second_order_floating(self, key, qpos, qvel, qacc, qfrc, gravity, xfrc, out):
        """Second-order inverse (``qacc`` given) or forward (``qfrc`` given) dynamics
        of a floating base in MuJoCo coordinates under a world-fixed wrench: four
        ``(B, NV, NV, NV)`` tensors.

        The pin tensors are composed as on a fixed base (the unloaded inverse
        dynamics configuration block minus ``H``; forward dynamics through the
        implicit relation ``M qdd + bias = u``), then mapped to MuJoCo coordinates on
        the host together with the pin world-fixed first-order gradients, the map the
        kernel twins bake in. A caller-owned ``out`` is validated before anything is
        computed and the returned tensors are views of it."""
        from . import _mujoco
        nv = self.num_vel
        batch = np.shape(qpos)[0]
        self._check_out(key, out, batch, 4 * nv ** 3)
        gravity = float(gravity)
        q_pin, qd_pin, qdd_pin, u_pin, R = self._mjx_inputs(qpos, qvel, qacc, qfrc)
        q = np.ascontiguousarray(q_pin, dtype=self._dt)
        qd = np.ascontiguousarray(qd_pin, dtype=self._dt)
        self._check_nv_width(qd, "qd")
        link = self._link_wrench(q, xfrc, "mujoco_world_com", "mujoco")
        C = self.world_wrench_gradient(q, xfrc, _convention="pinocchio")
        H = self.world_wrench_hessian(q, xfrc, _convention="pinocchio")

        def inverse(acc):
            # world-fixed pin inverse dynamics at the acceleration acc: first-order
            # blocks and the four second-order tensors
            grad = self._shape_out("inverse_dynamics_gradient",
                                   self._runner.inverse_dynamics_gradient(q, qd, acc, gravity, None, None))
            raw = self._runner.idsva_so(q, qd, acc, 4 * nv ** 3, gravity, None, None)
            blocks = SecondOrderID(*(np.array(t, dtype=np.float64) for t in self._shape_out("idsva_so", raw)))
            blocks.d2tau_dqdq[...] -= H
            return grad[:, :, :nv] - C, grad[:, :, nv:], blocks

        if qfrc is None:
            qdd = np.ascontiguousarray(qdd_pin, dtype=self._dt)
            self._check_nv_width(qdd, "qdd")
            dq, dqd, blocks = inverse(qdd)
            tau = self._runner.inverse_dynamics(q, qd, qdd, gravity, link)
            result = _mujoco.second_order_id_pin_to_mjx(
                blocks, dq, dqd, self.crba(q, _convention="pinocchio"), tau, qd_pin, qdd_pin, R)
        else:
            u = np.ascontiguousarray(u_pin, dtype=self._dt)
            self._check_nv_width(u, "u")
            qdd = np.ascontiguousarray(self._runner.forward_dynamics(q, qd, u, gravity, link), dtype=self._dt)
            Minv = np.asarray(self.minv(q, _convention="pinocchio"), dtype=np.float64)
            id_dq, _, id_blocks = inverse(qdd)
            fd_dq = -np.matmul(Minv, id_dq)
            fd_dqd = self._shape_out("forward_dynamics_gradient",
                                     self._runner.forward_dynamics_gradient(q, qd, u, gravity, link, None))[:, :, nv:]
            # the velocity, mixed and input blocks do not depend on how the force is held
            raw = self._runner.fdsva_so(q, qd, u, 4 * nv ** 3, gravity, link, None)
            blocks = SecondOrderFD(*(np.array(t, dtype=np.float64) for t in self._shape_out("fdsva_so", raw)))
            blocks.d2qdd_dqdq[...] = _world_fd_qq(Minv, id_blocks.d2tau_dqdq, id_blocks.dM_dq, fd_dq)
            result = _mujoco.second_order_fd_pin_to_mjx(blocks, fd_dq, fd_dqd, Minv, qdd, qd_pin, u_pin, R)
        flat = np.stack(result, axis=1).reshape(batch, 4 * nv ** 3)
        if out is None:
            return np.ascontiguousarray(flat, dtype=self._dt)
        out[...] = flat
        return out

    def xfrc_to_link_wrench(self, q, xfrc, *, point=None, _convention=None):
        """Convert MuJoCo ``xfrc_applied`` rows to the standard link-frame wrenches at ``q``.

        ``xfrc`` is ``(B, num_bodies, 6)`` or ``(B, 6*num_bodies)``: per body
        ``[force; torque]``, world-aligned, acting at the centre of mass of the body
        (the point baked at generation; links joined by fixed joints are one body).
        Returns ``(B, num_bodies, 6)`` wrenches ``[angular; linear]`` in each link frame
        at the link origin, ready to pass as ``f_ext`` to a standard method. Computed
        on the GPU. The two layouts agree at this one configuration only: a force
        fixed in the world turns in the link frame as the robot moves, so a
        multi-stage integrator or a derivative in ``q`` must not reuse the result
        (the MuJoCo interfaces convert at every configuration they evaluate).

        ``q`` follows the handle's convention (MuJoCo quaternion order under
        ``output_convention="mujoco"`` or through ``handle.mujoco``). Rows are project
        bodies in joint order, not MuJoCo body ids (:py:meth:`xfrc_from_mujoco` maps a
        raw ``data.xfrc_applied`` by link name).

        ``point`` (keyword-only, as on the reference): one link-frame point per project
        body, ``(num_bodies, 3)``, or one table per sample, ``(B, num_bodies, 3)``,
        where the force acts instead of the baked centre of mass
        (:py:attr:`xfrc_points`). Use it for a MuJoCo model that keeps links joined by
        fixed joints as separate bodies (``model.body_ipos`` of the matching bodies)."""
        if self._mjx_active(_convention):
            from . import _mujoco
            q = _mujoco.q_mjx_to_pin(np.asarray(q, dtype=np.float64), True)
        q = np.ascontiguousarray(q, dtype=self._dt)
        rows = self._prep_f_ext(q, xfrc)
        if rows is None:
            raise ValueError("xfrc_to_link_wrench needs an xfrc array")
        if not getattr(self._runner, "has_xfrc_to_link_wrench", False):
            raise NotImplementedError(
                "xfrc_to_link_wrench needs a robot built with 'inverse_dynamics' in its "
                "algorithm_list by this version of grid_rbd; rebuild it with "
                "register_robot(..., force_rebuild=True).")
        return self._convert_rows(q, rows).reshape(q.shape[0], self.num_bodies, 6)

    @_consistent_load
    def link_wrench_to_xfrc(self, q, f_ext, *, point=None, _convention=None):
        """Inverse of :py:meth:`xfrc_to_link_wrench` at configuration ``q``: standard
        link-frame wrenches ``(B, num_bodies, 6)`` (``[angular; linear]`` at each link
        origin) to MuJoCo ``xfrc_applied`` rows ``(B, num_bodies, 6)`` (``[force;
        torque]``, world-aligned at each centre of mass, or at ``point``). The link
        rotations are read from the conversion kernel on the GPU."""
        if self._mjx_active(_convention):
            from . import _mujoco
            q = _mujoco.q_mjx_to_pin(np.asarray(q, dtype=np.float64), True)
        q = np.ascontiguousarray(q, dtype=self._dt)
        wrench = self._prep_f_ext(q, f_ext)
        if wrench is None:
            raise ValueError("link_wrench_to_xfrc needs an f_ext array")
        if not getattr(self._runner, "has_xfrc_to_link_wrench", False):
            raise NotImplementedError(
                "link_wrench_to_xfrc needs a robot built with 'inverse_dynamics' in its "
                "algorithm_list by this version of grid_rbd; rebuild it with "
                "register_robot(..., force_rebuild=True).")
        batch, nb = q.shape[0], self.num_bodies
        # column k of R^T (world to link) of every body is the converted unit force e_k
        world_to_link = np.empty((batch, nb, 3, 3))
        for k in range(3):
            unit = np.zeros((batch, nb, 6), dtype=self._dt)
            unit[:, :, k] = 1
            world_to_link[:, :, :, k] = np.asarray(
                self._runner.xfrc_to_link_wrench(q, unit.reshape(batch, 6 * nb)), dtype=np.float64
            ).reshape(batch, nb, 6)[:, :, 3:]
        wrench = np.asarray(wrench, dtype=np.float64).reshape(batch, nb, 6)
        point = self._active_point(batch)
        arm = self.xfrc_points if point is None else point.reshape(batch, nb, 3).astype(np.float64)
        force = wrench[:, :, 3:]
        torque = wrench[:, :, :3] - np.cross(np.broadcast_to(arm, force.shape), force)
        out = np.empty((batch, nb, 6))
        out[:, :, :3] = np.einsum("bnlw,bnl->bnw", world_to_link, force)
        out[:, :, 3:] = np.einsum("bnlw,bnl->bnw", world_to_link, torque)
        return np.ascontiguousarray(out, dtype=self._dt)

    # ─── rows of a raw MuJoCo array ───────────────────────────────────────
    def project_body_names(self):
        """Link name of each project body, in project body order: the child link of
        each joint in joint order (links joined by fixed joints are merged into it).
        These are the rows of every ``xfrc`` argument."""
        names = [body["name"] for body in self.model_descriptor["bodies"]]
        if len(names) != self.num_bodies:
            raise RuntimeError("the model descriptor does not list one body per project body")
        return names

    def xfrc_from_mujoco(self, mujoco_body_names, xfrc_applied):
        """Rows of a raw ``data.xfrc_applied`` reordered to project bodies.

        ``mujoco_body_names`` lists the model's body names in MuJoCo body order (row 0
        is the world). Bodies are matched by link name. A project body that MuJoCo does
        not have, or a nonzero wrench on a MuJoCo body the project does not have (the
        world, or a link MuJoCo kept that the project merged), cannot be represented
        and raises. Returns ``(num_bodies, 6)``, or ``(B, num_bodies, 6)`` for a
        leading batch axis."""
        names = list(mujoco_body_names)
        raw = np.asarray(xfrc_applied, dtype=np.float64)
        if raw.shape[-2:] != (len(names), 6) or raw.ndim not in (2, 3):
            raise ValueError(f"xfrc_applied must have shape ({len(names)}, 6), got {raw.shape}")
        mine = self.project_body_names()
        missing = [n for n in mine if n not in names]
        if missing:
            raise ValueError(f"MuJoCo model has no body for project link(s) {missing}")
        extra = [n for i, n in enumerate(names) if n not in mine and np.any(raw[..., i, :] != 0.0)]
        if extra:
            raise ValueError(f"nonzero xfrc_applied on bodies the project does not model: {extra}")
        return raw[..., [names.index(n) for n in mine], :].copy()

    def xfrc_to_mujoco(self, mujoco_body_names, xfrc):
        """Inverse of :py:meth:`xfrc_from_mujoco`: a full ``(nbody, 6)`` array with
        zeros on the rows the project does not model."""
        names = list(mujoco_body_names)
        mine = self.project_body_names()
        rows = np.asarray(xfrc, dtype=np.float64)
        if rows.shape[-1] == 6 * len(mine) and rows.shape[-2:] != (len(mine), 6):
            rows = rows.reshape(*rows.shape[:-1], len(mine), 6)
        if rows.shape[-2:] != (len(mine), 6) or rows.ndim not in (2, 3):
            raise ValueError(f"xfrc must have shape ({len(mine)}, 6) or ({6 * len(mine)},), got {np.shape(xfrc)}")
        missing = [n for n in mine if n not in names]
        if missing:
            raise ValueError(f"MuJoCo model has no body for project link(s) {missing}")
        raw = np.zeros((*rows.shape[:-2], len(names), 6))
        raw[..., [names.index(n) for n in mine], :] = rows
        return raw

    # ─── derivatives with respect to the load ─────────────────────────────
    def _unit_load_columns(self, q, call, *, points=None):
        """Stack one response per force column and sample, in sample-major order.

        Expand only the active chunk. Each input tied to a sample must follow
        the same row indices, even when a chunk crosses a sample boundary.
        """
        batch, width = q.shape[0], 6 * self.num_bodies
        if batch == 0:
            raise ValueError("load gradients require at least one state (empty batch)")
        step = max(1, int(self.max_batch))
        parts = []
        for start in range(0, batch * width, step):
            rows, cols = np.divmod(np.arange(start, min(start + step, batch * width)), width)
            unit = np.zeros((len(rows), width), dtype=self._dt)
            unit[np.arange(len(rows)), cols] = 1
            kwargs = {} if points is None else {"point": points[rows]}
            parts.append(np.asarray(call(q[rows], unit, **kwargs)))
        out = np.concatenate(parts, axis=0)
        return out.reshape(batch, width, *out.shape[1:])

    @_consistent_load
    def f_ext_gradient(self, q, *, _convention=None):
        """Derivatives of the dynamics with respect to the link-frame external force.

        ``f_ext`` enters the dynamics affinely, with coefficients that depend on ``q``
        only. Columns are the ``6*num_bodies`` components of the standard layout
        (body-major ``[angular; linear]`` in each link frame). Returns a dict with the
        reference's field names (``RBDReference.f_ext_gradient``), each with a leading
        batch axis:

        * ``dtau_dfext``, ``(B, NV, 6*NB)``: ``-J^T``;
        * ``dqdd_dfext``, ``(B, NV, 6*NB)``: ``Minv J^T``;
        * ``did_du_dfext_dq``, ``(B, NV, 6*NB, NV)``: ``-dJ^T/dq``;
        * ``did_du_dfext_dqd``, ``(B, NV, 6*NB, NV)``: zero;
        * ``dqdd_dfext_dq``, ``(B, NV, 6*NB, NV)``:
          ``Minv (dJ^T/dq - dM/dq Minv J^T)``, the mixed second derivative of forward
          dynamics in the force and the configuration.

        The last axis of the mixed blocks is the configuration tangent. The force-force
        blocks and the mixed blocks with ``qd`` and ``u`` are zero. This holds for one
        evaluation of the dynamics; a multistage integrator step is not affine in the
        force. Composed from the inverse and forward dynamics kernels and their
        gradient kernels at unit loads, zero velocity and zero gravity (the load enters
        affinely, so the unit responses are the columns). Standard coordinates; for a
        load in MuJoCo's layout use :py:meth:`xfrc_gradient`."""
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "f_ext_gradient has link-frame force columns, which the MuJoCo interfaces do not take "
                "on a floating base; use xfrc_gradient for columns in MuJoCo's layout.")
        q = np.ascontiguousarray(q, dtype=self._dt)
        nv = self.num_vel
        zero = lambda rows: np.zeros((rows.shape[0], nv), dtype=self._dt)
        tau = self._unit_load_columns(q, lambda qr, f: self._runner.inverse_dynamics(qr, zero(qr), None, 0.0, f))
        acc = self._unit_load_columns(q, lambda qr, f: self._runner.forward_dynamics(qr, zero(qr), zero(qr), 0.0, f))
        id_dq = self._unit_load_columns(q, lambda qr, f: self._shape_out(
            "inverse_dynamics_gradient", self._runner.inverse_dynamics_gradient(qr, zero(qr), None, 0.0, f, None))[:, :, :nv])
        fd_dq = self._unit_load_columns(q, lambda qr, f: self._shape_out(
            "forward_dynamics_gradient", self._runner.forward_dynamics_gradient(qr, zero(qr), zero(qr), 0.0, f, None))[:, :, :nv])
        mixed_id = np.ascontiguousarray(id_dq.transpose(0, 2, 1, 3))
        return {"dtau_dfext": np.ascontiguousarray(tau.transpose(0, 2, 1)),
                "dqdd_dfext": np.ascontiguousarray(acc.transpose(0, 2, 1)),
                "did_du_dfext_dq": mixed_id,
                "did_du_dfext_dqd": np.zeros_like(mixed_id),
                "dqdd_dfext_dq": np.ascontiguousarray(fd_dq.transpose(0, 2, 1, 3))}

    @_consistent_load
    def xfrc_gradient(self, q, *, point=None, _convention=None):
        """Derivatives of the dynamics with respect to a world-fixed MuJoCo wrench.

        Columns are the ``6*num_bodies`` components of ``xfrc`` (body-major ``[force;
        torque]``, world-aligned, acting at the centre of mass or at ``point``).
        Returns a dict with the reference's field names (``mujoco_wrench.xfrc_gradient``),
        each with a leading batch axis:

        * ``dtau_dxfrc``, ``(B, NV, 6*NB)``;
        * ``dqdd_dxfrc``, ``(B, NV, 6*NB)``;
        * ``dqdd_dxfrc_dq``, ``(B, NV, 6*NB, NV)``: the configuration derivative of
          ``dqdd_dxfrc`` with ``xfrc`` held fixed in the world.

        A MuJoCo interface method: ``q`` and the rows, columns and tangent of the
        results are in the coordinates of the call (MuJoCo's on a floating base under
        the MuJoCo convention). Composed from the world-fixed inverse dynamics, forward
        dynamics and forward dynamics gradient at unit rows, zero velocity and zero
        gravity. The link-layout columns are on :py:meth:`f_ext_gradient`."""
        convention = self._resolve_convention(_convention)
        if convention != "mujoco":
            raise ValueError(
                "xfrc_gradient belongs to the MuJoCo interfaces (handle.mujoco, or "
                "output_convention='mujoco'). The standard interface has link-frame columns: "
                "f_ext_gradient.")
        q = np.ascontiguousarray(q, dtype=self._dt)
        nv = self.num_vel
        zero = lambda rows: np.zeros((rows.shape[0], nv), dtype=self._dt)
        load = dict(gravity=0.0, wrench_convention="mujoco_world_com", _convention="mujoco")
        points = self._active_point(len(q))

        def columns(method, *, gradient=False):
            def response(qr, f, **point_kw):
                result = method(qr, zero(qr), zero(qr), f_ext=f, **point_kw, **load)
                return result[..., :nv] if gradient else result
            return self._unit_load_columns(q, response, points=points)

        tau = columns(self.inverse_dynamics)
        acc = columns(self.forward_dynamics)
        fd_dq = columns(self.forward_dynamics_gradient, gradient=True)
        return {"dtau_dxfrc": np.ascontiguousarray(tau.transpose(0, 2, 1)),
                "dqdd_dxfrc": np.ascontiguousarray(acc.transpose(0, 2, 1)),
                "dqdd_dxfrc_dq": np.ascontiguousarray(fd_dq.transpose(0, 2, 1, 3))}

    def _check_nv_width(self, arr, kind: str):
        """Velocity-like inputs (``qd``/``qdd``/``u``) are ``nv`` wide on every
        surface (2026-09-26 width contract: the tangent width, as in Pinocchio
        and MuJoCo). On a scalar-joint fixed base ``nq == nv`` and this is a
        no-op. On a floating or spherical model an ``nq``-wide array (the old
        padded layout) raises with the migration hint; any other width raises
        the plain shape error. Nothing is auto-padded or auto-sliced. ``arr``
        must already be a numpy array; ``kind`` names the argument."""
        nq = self.num_joints
        nv = self.num_vel
        last = arr.shape[-1] if arr.ndim else 0
        if last == nv:
            return
        if last == nq != nv:
            raise ValueError(
                f"{kind} last dim is {last} (= nq); GRiD takes velocity, acceleration "
                f"and force inputs at the tangent width nv={nv} (Pinocchio / MuJoCo "
                f"convention). Drop the trailing padding slot and pass an nv-wide "
                f"{kind}; dynamics vector outputs are nv-wide too.")
        raise ValueError(f"{kind} must be (batch, nv={nv}); got shape {arr.shape}")

    # ─── mjx (MuJoCo) output-convention transforms (floating base only) ──────
    #
    # When ``output_convention="mujoco"`` the value methods accept and return
    # MuJoCo-convention quantities. Inputs are converted mjx->pin before the
    # kernel, outputs pin->mjx after. The transforms touch only the free-flyer
    # block (quat reorder + the G=blockdiag(R,I) root basis change + the omega x v
    # acceleration term); internal joints are untouched. See `_mujoco.py` and
    # `external/RBDReference/equivalents/mujoco_convention.md`. Velocity-space inputs are
    # nv-wide with the base block leading, so the slice-based transforms apply
    # directly. Done in float64 then cast back to the handle dtype.

    def _mjx_zero_acceleration(self, qd, qdd, convention):
        """An omitted acceleration is zero in the caller's coordinates. Under the
        MuJoCo convention on a floating base that is an explicit zero ``qacc``:
        the pin acceleration it maps to has the base-linear part ``-omega x v``,
        which is not zero at a moving free joint. The pin kernels read ``None``
        as a zero pin acceleration, so the default is filled in here. The jax
        and torch handles already pass explicit zeros to the kernel twins."""
        if qdd is None and self._mjx_active(convention):
            return np.zeros(np.shape(qd), dtype=self._dt)
        return qdd

    def _mjx_inputs(self, q, qd=None, qdd=None, u=None):
        from . import _mujoco
        q_pin = _mujoco.q_mjx_to_pin(np.asarray(q, dtype=np.float64), True)
        R = _mujoco.base_rotation(q_pin)
        qd_pin = None if qd is None else _mujoco.v_mjx_to_pin(np.asarray(qd, np.float64), R, True)
        qdd_pin = None if qdd is None else _mujoco.accel_mjx_to_pin(np.asarray(qdd, np.float64), qd_pin, R, True)
        u_pin = None if u is None else _mujoco.force_mjx_to_pin(np.asarray(u, np.float64), R, True)
        return q_pin, qd_pin, qdd_pin, u_pin, R

    @_consistent_load
    def inverse_dynamics(self, q, qd, qdd=None, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None) -> np.ndarray:
        """Inverse dynamics (RNEA): τ = M(q)·qdd + h(q,qd) − g(q). ``q`` is ``(B, nq)``,
        ``qd`` and the optional ``qdd`` are ``(B, nv)``. Returns ``(B, nv)``.

        With ``qdd=None`` (default) this is the **bias** c = h(q,qd) − g(q)
        (= ``RBDReference.inverse_dynamics(q, qd, qdd=0)``). Pass a nonzero
        ``qdd`` to get the full RNEA torque including the inertial term M·qdd
        — the acceleration is now plumbed through (USE_QDD_FLAG=true).
        An omitted ``qdd`` is zero in the caller's coordinates: under the MuJoCo
        convention it equals passing a zero ``qacc``, which is MuJoCo's
        ``qfrc_bias`` (:py:meth:`nonlinear_effects`), with or without ``f_ext``.

        ``f_ext`` (optional): per-body external forces, shape
        ``(B, 6*num_bodies)``, body-major, each ``[angular; linear]`` in the
        body's local frame (subtracted from the per-body force, matching
        ``RBDReference.inverse_dynamics(..., f_ext=...)``). Default None ⇒ no external force.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``qdd`` are
        MuJoCo-convention and the returned ``τ`` is in the mjx frame.

        ``wrench_convention`` (keyword-only, MuJoCo interfaces: ``handle.mujoco`` or
        ``output_convention="mujoco"``, fixed and floating base) selects the layout of
        ``f_ext`` there. ``"mujoco_world_com"``, the default on those interfaces, is
        MuJoCo's ``xfrc_applied``: one row per body, ``[force; torque]``, world-aligned,
        acting at the centre of mass of the body and held fixed in the world. Links
        joined by fixed joints are one body, and the point is baked when the robot is
        generated (:py:attr:`xfrc_points`), so a later inertia edit does not move it.
        ``point`` (keyword-only) replaces it for the call: one link-frame point per
        body, ``(num_bodies, 3)``, or one table per sample; every method that takes a
        world-fixed load takes it, with the same meaning. ``"grid_link_origin"`` is
        the standard layout described above. Rows are project bodies in joint order,
        not MuJoCo body ids. The world rows are converted on the GPU at ``q``
        (:py:meth:`xfrc_to_link_wrench`). The standard interface accepts link-frame
        wrenches only.
        """
        # mjx (MuJoCo output convention): prefer the NATIVE mjx kernel when available.
        # It bakes the convention transform into the kernel (raw mjx inputs in, mjx
        # tau out) — no host-side input convert or tau rotation. Requires an explicit
        # qdd (the qdd=0 bias path is nonlinear_effects) and currently no f_ext (the
        # kernel input-convert doesn't reframe external wrenches yet); otherwise fall
        # back to the validated pin-kernel + _mujoco.py post-process path below.
        qdd = self._mjx_zero_acceleration(qd, qdd, _convention)
        if (self._mjx_active(_convention) and qdd is not None and f_ext is None
                and getattr(self._runner, "has_inverse_dynamics_mujoco", False)):
            q   = np.ascontiguousarray(q,   dtype=self._dt)
            qd  = np.ascontiguousarray(qd,  dtype=self._dt)
            qdd_arr = np.ascontiguousarray(qdd, dtype=self._dt)
            c = self._runner.inverse_dynamics_mujoco(q, qd, qdd_arr, gravity, None)
            return c

        R = None
        if self._mjx_active(_convention):
            q, qd, qdd, _, R = self._mjx_inputs(q, qd, qdd)
        q  = np.ascontiguousarray(q,  dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        self._check_nv_width(qd, "qd")
        qdd_arr = None
        if qdd is not None:
            qdd_arr = np.ascontiguousarray(qdd, dtype=self._dt)
            self._check_nv_width(qdd_arr, "qdd")
        c = self._runner.inverse_dynamics(q, qd, qdd_arr, gravity, self._link_wrench(q, f_ext, wrench_convention, _convention))
        if R is not None:
            from . import _mujoco
            c = _mujoco.id_tau_pin_to_mjx(np.asarray(c, np.float64), R, True).astype(self._dt)
        return c

    def minv(self, q, *, _convention=None) -> np.ndarray:
        """Direct mass-matrix inverse Minv(q). Returns shape (B, NV, NV).

        Minv is the tangent-space (pinocchio-convention) inverse mass matrix:
        ``NV x NV``. For a FIXED base ``NV == NJ`` (== num_pos) so the shape is
        unchanged; for a FLOATING base ``NV = 6 + n_joints < NJ = 7 + n_joints``
        (the +1 is the quaternion offset in q only). GRiD's `minv` kernel writes
        only the upper triangle (lower zero); we symmetrize on the host before
        returning so the matrix matches `RBDReference.minv(..., output_dense=True)`.
        The symmetrization is a single numpy op per call — negligible cost.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned ``Minv`` is the mjx-frame inverse mass matrix.
        """
        # mjx: native kernel only (raw mjx q in, full DENSE SYMMETRIC mjx Minv
        # out — the G^-T Minv G^-1 congruence is baked into the kernel; no host
        # symmetrize or post-process).
        if self._mjx_active(_convention):
            self._require_mjx_twin("minv", "minv")
            q = np.ascontiguousarray(q, dtype=self._dt)
            return self._runner.minv_mujoco(q)

        q = np.ascontiguousarray(q, dtype=self._dt)
        # A3 slice 4: the UPPER-triangle symmetrize (M + Mᵀ − diag) now lives in
        # the shared out-layout module.
        return self._shape_out("minv", self._runner.minv(q))

    @_consistent_load
    def forward_dynamics(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None) -> np.ndarray:
        """Forward dynamics qdd = M⁻¹·(τ − c). ``q`` is (B, nq), ``qd``/``u`` (B, nv). Returns (B, nv).

        ``f_ext`` (optional): per-body external forces ``(B, 6*num_bodies)``,
        body-major, ``[angular; linear]`` local-frame (see :py:meth:`inverse_dynamics`).
        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``u`` are
        MuJoCo-convention and the returned ``qdd`` is in the mjx frame.
        On the MuJoCo interfaces ``f_ext`` follows ``wrench_convention`` and defaults to
        MuJoCo's world-fixed ``xfrc_applied`` rows (see :py:meth:`inverse_dynamics`)."""
        # mjx: prefer the native kernel (raw mjx in, mjx qdd out — accel_out baked in);
        # fall back to the validated host path. f_ext isn't reframed by the kernel.
        if (self._mjx_active(_convention) and f_ext is None
                and getattr(self._runner, "has_forward_dynamics_mujoco", False)):
            q  = np.ascontiguousarray(q,  dtype=self._dt)
            qd = np.ascontiguousarray(qd, dtype=self._dt)
            u  = np.ascontiguousarray(u,  dtype=self._dt)
            return self._runner.forward_dynamics_mujoco(q, qd, u, gravity, None)

        R = None; qd_pin = None
        if self._mjx_active(_convention):
            q, qd_pin, _, u, R = self._mjx_inputs(q, qd, u=u); qd = qd_pin
        q  = np.ascontiguousarray(q,  dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        u  = np.ascontiguousarray(u,  dtype=self._dt)
        self._check_nv_width(qd, "qd")
        self._check_nv_width(u, "u")
        acc = self._runner.forward_dynamics(q, qd, u, gravity, self._link_wrench(q, f_ext, wrench_convention, _convention))
        if R is not None:
            from . import _mujoco
            acc = _mujoco.fd_qdd_pin_to_mjx(np.asarray(acc, np.float64), qd_pin, R, True).astype(self._dt)
        return acc

    def armature_regressor(self, qdd):
        """Return diag(qdd) S, shape (..., nv, num_armature_params).

        Columns follow armature_slots. This block has no q or qd dependence;
        its qdd derivative is the constant selection structure. It adds no
        columns to the ten-parameters-per-body inertial regressor.
        """
        qdd = np.asarray(qdd, dtype=self._dt)
        if qdd.ndim < 1 or qdd.shape[-1] != self.num_vel:
            raise ValueError("qdd must have final dimension num_vel")
        return qdd[..., :, None] * np.eye(self.num_vel, dtype=self._dt)[:, self.armature_slots]

    @_consistent_load
    def forward_dynamics_armature_gradient(self, q, qd, u, *, gravity=-9.81, f_ext=None, wrench_convention=None, point=None):
        """Explicit dqdd/dalpha at fixed q, qd, u; (B, nv, n_a).

        Pinocchio coordinates only. One native admission computes augmented
        Minv and actual acceleration, including known friction and loads.
        This is not an automatic derivative through a parameter setter.
        On a fixed base under ``output_convention="mujoco"`` ``f_ext`` follows
        ``wrench_convention`` (see :py:meth:`inverse_dynamics`); the load is
        converted at ``q``, which is exact for this derivative.
        """
        if self._mjx_active(None):
            raise NotImplementedError("armature sensitivity requires pinocchio convention")
        q, qd, u = [np.ascontiguousarray(x, dtype=self._dt) for x in (q, qd, u)]
        return self._runner.forward_dynamics_armature_gradient(
            q, qd, u, float(gravity), self._link_wrench(q, f_ext, wrench_convention))

    @_consistent_load
    def aba(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None) -> np.ndarray:
        """Recursive forward dynamics via Articulated Body Algorithm.
        Returns shape (B, nv). Alternative to forward_dynamics() with the
        same output but a different implementation.

        ``f_ext`` (optional): per-body external forces ``(B, 6*num_bodies)``,
        body-major, ``[angular; linear]`` local-frame (see :py:meth:`inverse_dynamics`).
        With ``output_convention="mujoco"`` (floating base) the IO is mjx-convention.
        On the MuJoCo interfaces ``f_ext`` follows ``wrench_convention`` and defaults to
        MuJoCo's world-fixed ``xfrc_applied`` rows (see :py:meth:`inverse_dynamics`)."""
        if (self._mjx_active(_convention) and f_ext is None
                and getattr(self._runner, "has_aba_mujoco", False)):
            q  = np.ascontiguousarray(q,  dtype=self._dt)
            qd = np.ascontiguousarray(qd, dtype=self._dt)
            u  = np.ascontiguousarray(u,  dtype=self._dt)
            return self._runner.aba_mujoco(q, qd, u, gravity, None)

        R = None; qd_pin = None
        if self._mjx_active(_convention):
            q, qd_pin, _, u, R = self._mjx_inputs(q, qd, u=u); qd = qd_pin
        q  = np.ascontiguousarray(q,  dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        u  = np.ascontiguousarray(u,  dtype=self._dt)
        self._check_nv_width(qd, "qd")
        self._check_nv_width(u, "u")
        acc = self._runner.aba(q, qd, u, gravity, self._link_wrench(q, f_ext, wrench_convention, _convention))
        if R is not None:
            from . import _mujoco
            acc = _mujoco.fd_qdd_pin_to_mjx(np.asarray(acc, np.float64), qd_pin, R, True).astype(self._dt)
        return acc

    def crba(self, q, *, _convention=None) -> np.ndarray:
        """Joint-space mass matrix M(q) via Composite Rigid Body Algorithm.
        Returns shape (B, NV, NV) — the tangent-space (pinocchio-convention)
        mass matrix. FIXED base: NV == NJ (unchanged); FLOATING base: NV < NJ
        (the kernel writes NUM_VEL x NUM_VEL).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned ``M`` is the mjx-frame mass matrix."""
        # mjx: native kernel only (raw mjx q in, mjx M out — the G M G^T
        # congruence is baked into the kernel).
        if self._mjx_active(_convention):
            self._require_mjx_twin("crba", "crba")
            q = np.ascontiguousarray(q, dtype=self._dt)
            return self._runner.crba_mujoco(q)

        q = np.ascontiguousarray(q, dtype=self._dt)
        return self._runner.crba(q)

    def end_effector_pose(self, q, *, _convention=None) -> np.ndarray:
        """End-effector pose [xyz, rpy] per EE. Returns shape (B, 6*NUM_EES).
        For multi-EE robots, reshape to (B, NUM_EES, 6) at the caller side.

        With ``output_convention="mujoco"`` (floating base) ``q`` is
        MuJoCo-convention; the pose itself is frame-INVARIANT, but the native
        kernel routes ``q`` through the mjx quaternion reorder (so the output
        equals feeding the pin kernel the pin-converted ``q``)."""
        if self._mjx_active(_convention):
            self._require_mjx_twin("end_effector_pose", "end_effector_pose")
            q = np.ascontiguousarray(q, dtype=self._dt)
            return self._runner.end_effector_pose_mujoco(q)
        q = np.ascontiguousarray(q, dtype=self._dt)
        return self._runner.end_effector_pose(q)

    def fk_batched(self, q, *, use_warp: bool = False, _convention=None) -> np.ndarray:
        """Large-batch forward kinematics, one block (thread variant) or warp
        (warp variant) per sample.

        Input  q:     (B, NUM_POS)  joint positions (batch-major).
        Output pose7: (B, 7) = [tx, ty, tz, qw, qx, qy, qz] for the leaf EE
        frame, where the last four are the unit quaternion (w, x, y, z).

        `use_warp=True` runs the warp-cooperative per-sample inner; both
        variants return identical poses. Fixed AND floating base supported;
        mimic joints fold inline. Raises only for spherical-joint or >32-joint
        robots (those route through end_effector_pose).

        ``q`` follows the handle's convention: on a floating base it is
        ``[x,y,z, qx,qy,qz,qw, joints]`` in the standard convention and
        ``[x,y,z, qw,qx,qy,qz, joints]`` with ``output_convention="mujoco"``.
        The pose returned is the same in both."""
        if self._mjx_active(_convention):
            from . import _mujoco
            q = _mujoco.q_mjx_to_pin(np.asarray(q, dtype=np.float64), True)
        q = np.ascontiguousarray(q, dtype=self._dt)
        return self._runner.fk_batched(q, use_warp)

    def end_effector_pose_gradient(self, q, *, _convention=None) -> np.ndarray:
        """End-effector pose Jacobian d/dv (TANGENT, pinocchio convention).

        Returns shape (B, 6*NUM_EES, NV). On a floating base the first six
        columns are the base velocity ``[v; omega]`` (linear 0:3, angular 3:6),
        the order of ``qd``, not derivatives in the quaternion components.
        Fixed-base shape unchanged (NV == NJ).

        GRiD's `h_end_effector_pose_gradient` is stored column-major as (6, NUM_EES*NV) per
        timestep; we re-orient to (6*NUM_EES, NV) per timestep.

        With ``output_convention="mujoco"`` (floating base) ``q`` is
        MuJoCo-convention and the returned Jacobian has its base-linear columns
        reframed into the mjx frame (computed natively in the kernel).
        """
        NEE = self.num_ees
        NV = self.num_vel
        if self._mjx_active(_convention):
            self._require_mjx_twin("end_effector_pose_gradient", "end_effector_pose_gradient")
            q = np.ascontiguousarray(q, dtype=self._dt)
            raw = self._runner.end_effector_pose_gradient_mujoco(q)
            return self._shape_out("end_effector_pose_gradient", raw)
        q = np.ascontiguousarray(q, dtype=self._dt)
        raw = self._runner.end_effector_pose_gradient(q)
        return self._shape_out("end_effector_pose_gradient", raw)

    @_consistent_load
    def inverse_dynamics_gradient(self, q, qd, qdd=None, *, gravity: float = -9.81, f_ext=None, out=None, wrench_convention=None, point=None, _convention=None) -> np.ndarray:
        """∂τ/∂(q, qd). Returns shape (B, NV, 2*NV) — concatenated
        [dc_dq | dc_dqd], tangent-space (pinocchio) convention. Slice with
        `[..., :NV]` / `[..., NV:]`. FIXED base: NV == NJ (unchanged); FLOATING
        base: NV < NJ (the kernel writes nv x 2nv).

        ``qdd`` (optional): joint acceleration. The gradient depends on it
        (through the M·qdd term); ``qdd=None`` (default) ⇒ the bias gradient at
        qdd=0. Now plumbed through (USE_QDD_FLAG=true) matching
        :py:meth:`inverse_dynamics`.

        ``f_ext`` (optional): per-body external forces ``(B, 6*num_bodies)``.
        f_ext enters RNEA affinely, so for a CONSTANT f_ext the Jacobian
        ∂c/∂(q,qd) is unchanged; the kwarg is for consistency with inverse_dynamics().

        ``out`` (optional): a caller-owned ``(B, 2*NV*NV)`` array in the compute
        dtype, C-contiguous and writeable — ideally from :meth:`pinned_empty` —
        that receives the result. The returned ``(B, NV, 2*NV)`` array is a
        column-major view per item. For a world-fixed load, GRiD first uses
        temporary storage and copies the result to ``out`` after checking
        the model version. Other calls write directly into ``out``.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``qdd`` are
        MuJoCo-convention and the returned gradient is in the mjx frame (the full
        convention transform — reframe + base-row rotate + ω×v couplings — is baked
        into the kernel). An omitted ``qdd`` is a zero ``qacc`` there, as in
        :py:meth:`inverse_dynamics`.

        On the MuJoCo interfaces ``f_ext`` follows ``wrench_convention`` (see
        :py:meth:`inverse_dynamics`). Under the default ``"mujoco_world_com"`` the
        force is held fixed in the world: ``dtau/dq = dID/dq - C`` with ``dID/dq`` the
        unloaded gradient and ``C = d tau_ext/dq`` from :py:meth:`world_wrench_gradient`
        (fixed base); the velocity block is the unloaded one. ``"grid_link_origin"``
        gives the link-constant gradient. On a floating base in MuJoCo coordinates the
        same pin composition is mapped to MuJoCo coordinates on the host (needs
        ``crba`` in the build); a link-frame load is not accepted there."""
        world = (f_ext is not None and
                 self._resolve_wrench_convention(wrench_convention, _convention) == "mujoco_world_com")
        NV = self.num_vel
        qdd = self._mjx_zero_acceleration(qd, qdd, _convention)
        if (self._mjx_active(_convention) and qdd is not None and f_ext is None
                and getattr(self._runner, "has_inverse_dynamics_gradient_mujoco", False)):
            q   = np.ascontiguousarray(q,   dtype=self._dt)
            qd  = np.ascontiguousarray(qd,  dtype=self._dt)
            qdd_arr = np.ascontiguousarray(qdd, dtype=self._dt)
            raw = self._runner.inverse_dynamics_gradient_mujoco(q, qd, qdd_arr, gravity, None, out)
            return self._grad_out("inverse_dynamics_gradient", raw, out)
        if world and self._mjx_active(_convention) and qdd is not None:
            return self._world_wrench_gradient_floating("inverse_dynamics_gradient", q, qd, qdd, None,
                                                        gravity, f_ext, out)
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "inverse_dynamics_gradient(output_convention='mujoco') needs "
                "no link-frame f_ext and a floating-base robot built with "
                + self._MJX_TWINS_ADVICE.split("built with ", 1)[-1])
        q  = np.ascontiguousarray(q,  dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        self._check_nv_width(qd, "qd")
        qdd_arr = None
        if qdd is not None:
            qdd_arr = np.ascontiguousarray(qdd, dtype=self._dt)
            self._check_nv_width(qdd_arr, "qdd")
        # A world-fixed load enters through C = d tau_ext / dq below, so the kernel runs unloaded.
        link = None if world else self._link_wrench(q, f_ext, wrench_convention, _convention)
        raw = self._runner.inverse_dynamics_gradient(q, qd, qdd_arr, gravity, link, out)
        # A3 slice 4: the two-col-major-halves -> (NV, 2NV) hstack chain lives
        # in the shared out-layout module ("grad_concat").
        grad = self._grad_out("inverse_dynamics_gradient", raw, out)
        if world:
            grad[:, :, :NV] -= self.world_wrench_gradient(q, f_ext)
        return grad

    @_consistent_load
    def forward_dynamics_gradient(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, out=None, wrench_convention=None, point=None, _convention=None) -> np.ndarray:
        """∂qdd/∂(q, qd). Returns shape (B, NV, 2*NV), tangent-space (pinocchio)
        convention. FIXED base: NV == NJ (unchanged); FLOATING base: NV < NJ.

        ``f_ext`` (optional): per-body external forces ``(B, 6*num_bodies)``;
        the coefficients multiplying the load depend on the configuration,
        so even a constant wrench can change this Jacobian.

        ``out`` (optional): caller-owned ``(B, 2*NV*NV)`` buffer, as in
        :meth:`inverse_dynamics_gradient` — the result is a view of it.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``u`` are
        MuJoCo-convention and the returned gradient is in the mjx frame (the full
        convention transform — reframe + base-row rotate + ω×v couplings — is baked
        into the kernel for unloaded calls).

        On the MuJoCo interfaces ``f_ext`` follows ``wrench_convention``. Under the
        default ``"mujoco_world_com"`` the force is held fixed in the world:
        ``dqdd/dq = -Minv (dID/dq - C)`` with ``dID/dq`` the unloaded inverse-dynamics
        gradient at the loaded acceleration and ``C`` from
        :py:meth:`world_wrench_gradient` (needs ``minv``, ``forward_dynamics``
        and ``inverse_dynamics_gradient`` in the build). On a floating base in MuJoCo
        coordinates the pin composition is mapped to MuJoCo coordinates on the host; a
        link-frame load is not accepted there.

        On lightly loaded floating robots, float32 rounding can exceed the gradient error bound.
        See the known limits on the CUDA support page.
        """
        world = (f_ext is not None and
                 self._resolve_wrench_convention(wrench_convention, _convention) == "mujoco_world_com")
        NV = self.num_vel
        if (self._mjx_active(_convention) and f_ext is None
                and getattr(self._runner, "has_forward_dynamics_gradient_mujoco", False)):
            q  = np.ascontiguousarray(q,  dtype=self._dt)
            qd = np.ascontiguousarray(qd, dtype=self._dt)
            u  = np.ascontiguousarray(u,  dtype=self._dt)
            raw = self._runner.forward_dynamics_gradient_mujoco(q, qd, u, gravity, None, out)
            return self._grad_out("forward_dynamics_gradient", raw, out)
        if world and self._mjx_active(_convention):
            return self._world_wrench_gradient_floating("forward_dynamics_gradient", q, qd, None, u,
                                                        gravity, f_ext, out)
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "forward_dynamics_gradient(output_convention='mujoco') needs no f_ext "
                "and a floating-base robot built with " + self._MJX_TWINS_ADVICE.split("built with ", 1)[-1])
        q  = np.ascontiguousarray(q,  dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        u  = np.ascontiguousarray(u,  dtype=self._dt)
        self._check_nv_width(qd, "qd")
        self._check_nv_width(u, "u")
        raw = self._runner.forward_dynamics_gradient(
            q, qd, u, gravity, self._link_wrench(q, f_ext, wrench_convention, _convention), out)
        # Same layout as dc_du ("grad_concat" in the shared out-layout module).
        grad = self._grad_out("forward_dynamics_gradient", raw, out)
        if world:
            # dqdd/dq = -Minv (dID/dq - C), with dID/dq the unloaded inverse-dynamics
            # gradient at the loaded acceleration. The velocity block stays the kernel's.
            link = self._link_wrench(q, f_ext, wrench_convention, _convention)
            qdd = np.ascontiguousarray(self._runner.forward_dynamics(q, qd, u, gravity, link), dtype=self._dt)
            unloaded = self._shape_out("inverse_dynamics_gradient",
                                       self._runner.inverse_dynamics_gradient(q, qd, qdd, gravity, None, None))
            grad[:, :, :NV] = -np.matmul(self.minv(q, _convention="pinocchio"),
                                         unloaded[:, :, :NV] - self.world_wrench_gradient(q, f_ext))
        return grad

    def end_effector_pose_hessian(self, q, *, _convention=None) -> np.ndarray:
        """End-effector pose Hessian ∂²(pose)/∂v² (tangent-space, pinocchio convention).
        Returns shape (B, 6*NUM_EES, NV, NV). For fixed-base NV == NJ; for
        floating-base the (NV, NV) block indexes spatial twist components.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned Hessian is the symmetric coordinate Hessian along the mjx
        retract (double column-reframe + symmetrized base-rotation frame term, baked
        in-kernel)."""
        if self._mjx_active(_convention) and getattr(self._runner, "has_end_effector_pose_hessian_mujoco", False):
            q = np.ascontiguousarray(q, dtype=self._dt)
            return self._runner.end_effector_pose_hessian_mujoco(q)
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "end_effector_pose_hessian(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        q = np.ascontiguousarray(q, dtype=self._dt)
        return self._runner.end_effector_pose_hessian(q)

    # ─── allocate-once host round trip (2026-10-01) ─────────────────────────
    def pinned_empty(self, shape, dtype=None) -> np.ndarray:
        """A page-locked (``cudaMallocHost``) numpy array of ``shape`` in this
        robot's compute dtype, to be reused as ``out=`` by the gradient methods, :meth:`idsva_so` /
        :meth:`fdsva_so`. Unloaded calls write directly into the array.
        World-fixed loads use a temporary buffer until the model version
        check succeeds. The array owns its memory and keeps the robot
        library loaded until it is collected. Page-locked memory is a limited
        resource: do not allocate per call."""
        if dtype is not None and np.dtype(dtype) != np.dtype(self._dt):
            raise ValueError(f"pinned_empty: this robot computes in {np.dtype(self._dt).name}; "
                             f"got dtype={np.dtype(dtype).name}")
        return self._runner.pinned_empty([int(s) for s in np.atleast_1d(shape)])

    def is_pinned(self, arr) -> bool:
        """True when ``arr``'s buffer is page-locked (as returned by :meth:`pinned_empty`)."""
        return bool(self._runner.is_pinned(np.asarray(arr)))

    @_consistent_load
    def idsva_so(self, q, qd, qdd=None, *, gravity: float = -9.81, f_ext=None, out=None, wrench_convention=None, point=None, _convention=None) -> SecondOrderID:
        """Second-order inverse dynamics. Returns a :class:`SecondOrderID`
        NamedTuple ``(d2tau_dqdq, d2tau_dvdq, d2tau_dvdv, dM_dq)``, each tensor
        shape ``(B, NV, NV, NV)``. (NamedTuple is a plain tuple — positional
        unpacking and indexing still work.)

        Uses the codegen-time dispatcher: body-frame for fixed-base,
        world-frame for floating-base.

        ``out`` (optional): a caller-owned ``(B, 4*NV**3)`` array in the compute
        dtype, C-contiguous and writeable — ideally from :meth:`pinned_empty` —
        that receives the result. For a world-fixed load, GRiD copies the
        result from temporary storage after checking the model version.
        The returned tensors are views of ``out``.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``qdd`` are
        MuJoCo-convention and all four 2nd-order tensors are returned in the mjx frame
        (the explicit-analytic SO transform + dM_dq closed form, baked in-kernel).

        On the MuJoCo interfaces ``f_ext`` follows ``wrench_convention`` (see
        :py:meth:`inverse_dynamics`). Under the default ``"mujoco_world_com"`` the
        force is held fixed in the world: ``d2tau_dqdq`` is the unloaded block minus
        ``H`` from :py:meth:`world_wrench_hessian`, and the other three blocks are the
        unloaded ones. On a floating base under the MuJoCo convention the pin tensors
        composed this way are mapped to MuJoCo coordinates on the host, where all four
        tensors depend on the load through the base-rotation directions (needs
        ``idsva_so``, ``inverse_dynamics``, ``inverse_dynamics_gradient`` and ``crba``
        in the build)."""
        world = (f_ext is not None and
                 self._resolve_wrench_convention(wrench_convention, _convention) == "mujoco_world_com")
        if world and self._mjx_active(_convention):
            qacc = np.zeros(np.shape(qd), dtype=self._dt) if qdd is None else qdd
            return SecondOrderID(*self._shape_out("idsva_so", self._world_wrench_second_order_floating(
                "idsva_so", q, qd, qacc, None, gravity, f_ext, out)))
        q  = np.ascontiguousarray(q,  dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        # qdd is packed into the device acceleration slot; pass explicit zeros for
        # the default (qdd=None ⇒ zero acceleration) so the result never depends on
        # a stale device buffer from a previous call.
        qdd_in = qdd if qdd is not None else np.zeros_like(qd)
        qdd_arr = np.ascontiguousarray(qdd_in, dtype=self._dt)
        NV = self.num_vel
        self._refuse_mjx_f_ext("idsva_so", f_ext, _convention)
        if self._mjx_active(_convention) and getattr(self._runner, "has_idsva_so_mujoco", False):
            flat = self._runner.idsva_so_mujoco(q, qd, qdd_arr, 4 * NV ** 3, gravity, self._prep_f_ext(q, f_ext), out)
        elif self._mjx_active(_convention):
            raise NotImplementedError(
                "idsva_so(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        else:
            self._check_nv_width(qd, "qd")
            self._check_nv_width(qdd_arr, "qdd")
            # A world-fixed load enters through H below, so the kernel runs unloaded.
            flat = self._runner.idsva_so(q, qd, qdd_arr, 4 * NV ** 3, gravity,
                                         None if world else self._prep_f_ext(q, f_ext), out)
        # 4 NV^3 slabs ("so_slabs" in the shared out-layout module).
        blocks = SecondOrderID(*self._shape_out("idsva_so", flat))
        if world:
            blocks.d2tau_dqdq[...] -= self.world_wrench_hessian(q, f_ext)
        return blocks

    def inverse_dynamics_regressor(self, q, qd, qdd=None, *, gravity: float = -9.81, _convention=None) -> np.ndarray:
        """Inverse-dynamics inertial-parameter regressor ``Y`` with
        ``tau = Y . pi`` (``pi`` = the stacked 10-param spatial inertia of each link).
        Returns ``(B, NV, 10*NUM_BODIES)``. Mirrors
        ``RBDReference.inverse_dynamics_regressor(q, qd, qdd)``.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``qdd`` are
        MuJoCo-convention and the base-linear ROWS (0:3) of ``Y`` are rotated by ``R``
        in-kernel (the rows transform like a generalized force, ``Y_mjx = G Y_pin``).
        """
        q  = np.ascontiguousarray(q,  dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        qdd_in = qdd if qdd is not None else np.zeros_like(qd)
        qdd_arr = np.ascontiguousarray(qdd_in, dtype=self._dt)
        NV = self.num_vel
        ncol = 10 * self.num_bodies
        if self._mjx_active(_convention) and getattr(self._runner, "has_inverse_dynamics_regressor_mujoco", False):
            flat = self._runner.inverse_dynamics_regressor_mujoco(q, qd, qdd_arr, gravity)
        elif self._mjx_active(_convention):
            raise NotImplementedError(
                "inverse_dynamics_regressor(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        else:
            self._check_nv_width(qd, "qd")
            self._check_nv_width(qdd_arr, "qdd")
            flat = self._runner.inverse_dynamics_regressor(q, qd, qdd_arr, gravity)
        B = flat.shape[0]
        return flat.reshape(B, NV, ncol)  # (B, NV, 10*NUM_BODIES)

    @_consistent_load
    def fdsva_so(self, q, qd, u, *, gravity: float = -9.81, f_ext=None, out=None, wrench_convention=None, point=None, _convention=None) -> SecondOrderFD:
        """Second-order forward dynamics. Returns a :class:`SecondOrderFD`
        NamedTuple of 4 tensors each shape ``(B, NV, NV, NV)`` (a plain tuple,
        so positional unpacking / indexing still work). ``out``: see
        :meth:`idsva_so` (a ``(B, 4*NV**3)`` caller-owned buffer, e.g. from
        :meth:`pinned_empty`).

        In float32, cancellation can reduce accuracy at low torque.
        See :ref:`known-limits` for measured errors on iiwa14 and G1.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``u`` are
        MuJoCo-convention and all four 2nd-order tensors are returned in the mjx frame
        (explicit-analytic SO transform, contravector output-map, baked in-kernel).

        On the MuJoCo interfaces ``f_ext`` follows ``wrench_convention``. Under the
        default ``"mujoco_world_com"`` the force is held fixed in the world. The
        kernel runs with the wrench converted at
        ``q``; its velocity, mixed and input blocks do not depend on how the force
        is held. The configuration block is composed from the implicit relation
        ``M qdd + bias = u``: ``-Minv (d2tau/dq2 + dM/dq dqdd/dq + its transpose in
        the two configuration indices)`` with the world-fixed :py:meth:`idsva_so`
        blocks at the loaded acceleration and the world-fixed
        :py:meth:`forward_dynamics_gradient` (needs ``idsva_so``, ``minv``,
        ``forward_dynamics`` and both first-order gradients in the build). On a
        floating base under the MuJoCo convention the same composition runs in pin
        coordinates and the four tensors are mapped to MuJoCo coordinates on the host."""
        world = (f_ext is not None and
                 self._resolve_wrench_convention(wrench_convention, _convention) == "mujoco_world_com")
        if world and self._mjx_active(_convention):
            return SecondOrderFD(*self._shape_out("fdsva_so", self._world_wrench_second_order_floating(
                "fdsva_so", q, qd, None, u, gravity, f_ext, out)))
        q  = np.ascontiguousarray(q,  dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        u  = np.ascontiguousarray(u,  dtype=self._dt)
        NV = self.num_vel
        self._refuse_mjx_f_ext("fdsva_so", f_ext, _convention)
        if self._mjx_active(_convention) and getattr(self._runner, "has_fdsva_so_mujoco", False):
            # The fdsva_so mjx epilogue recomputes Minv / qdd / dqdd_du FRESH into a
            # disjoint d_mjx_scratch band (mirrors idsva_so) so it never reads the
            # possibly-spilled in-flight buffers — the §1g/§1h liveness bug is fixed.
            flat = self._runner.fdsva_so_mujoco(q, qd, u, 4 * NV ** 3, gravity, self._prep_f_ext(q, f_ext), out)
        elif self._mjx_active(_convention):
            raise NotImplementedError(
                "fdsva_so(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        else:
            self._check_nv_width(qd, "qd")
            self._check_nv_width(u, "u")
            flat = self._runner.fdsva_so(q, qd, u, 4 * NV ** 3, gravity,
                                         self._link_wrench(q, f_ext, wrench_convention, _convention), out)
        blocks = SecondOrderFD(*self._shape_out("fdsva_so", flat))
        if world:
            load = dict(gravity=gravity, f_ext=f_ext, wrench_convention="mujoco_world_com", _convention="mujoco")
            qdd = self.forward_dynamics(q, qd, u, **load)
            inverse = self.idsva_so(q, qd, qdd, **load)
            fd_dq = self.forward_dynamics_gradient(q, qd, u, **load)[:, :, :NV]
            blocks.d2qdd_dqdq[...] = _world_fd_qq(
                self.minv(q, _convention="pinocchio"), inverse.d2tau_dqdq, inverse.dM_dq, fd_dq)
        return blocks

    @_consistent_load
    def integrator(self, q, qd, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """One integration step x_{k+1} = integrator(x_k, u, dt).

        Returns shape (B, NUM_POS + NUM_VEL) — concatenated [q_new, v_new].
        `dt` is the runtime timestep; gravity is the signed gravitational acceleration (default -9.81).
        `integrator_type` is one of euler / semi_implicit_euler / constant_acceleration /
        trapezoidal (Heun) / midpoint / rk4.

        With ``output_convention="mujoco"`` (floating base) the free-joint base
        position takes a GLOBAL additive step (the MuJoCo retract) rather than
        pinocchio's SE(3) update; ``q``/``qd`` are MuJoCo-convention and the returned
        ``q_new`` is in the mjx frame (quaternion wxyz). Baked into the kernel.

        ``f_ext`` on the MuJoCo interfaces follows ``wrench_convention`` (see
        :py:meth:`inverse_dynamics`) and defaults to MuJoCo's ``xfrc_applied`` rows
        held fixed in the world: the kernel converts them to link wrenches again at
        every stage configuration (midpoint, trapezoidal and RK4 evaluate the
        dynamics at intermediate poses), so the result is not that of converting
        once at ``q``. ``"grid_link_origin"`` holds the wrench fixed in the link.
        On a floating base under the MuJoCo convention the step is defined for Euler
        and semi-implicit Euler, which evaluate the dynamics once: the world rows are
        converted at the initial configuration, which is exact there, and the other
        schemes raise. A link-frame load (``"grid_link_origin"``) is not accepted on a
        floating base under the MuJoCo convention."""
        world = self._resolve_wrench_convention(wrench_convention, _convention) == "mujoco_world_com"
        if world and f_ext is not None and self._mjx_active(_convention):
            return self._world_wrench_step_floating("integrator", q, qd, u, dt, integrator_type, gravity, f_ext)
        self._refuse_mjx_f_ext("integrator", f_ext, _convention)
        q  = np.ascontiguousarray(q,  dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        u  = np.ascontiguousarray(u,  dtype=self._dt)
        it = _integrator_code(integrator_type)
        if self._mjx_active(_convention):
            self._require_mjx_twin("integrator", "integrator")
            return self._runner.integrator_mujoco(q, qd, u, float(dt), it, gravity=float(gravity), f_ext=self._prep_f_ext(q, f_ext))
        self._check_nv_width(qd, "qd")
        self._check_nv_width(u, "u")
        if world and f_ext is not None:
            return self._world_wrench_step("integrator", q, qd, u, dt, it, gravity, f_ext)
        return self._runner.integrator(q, qd, u, float(dt), it, gravity=float(gravity), f_ext=self._prep_f_ext(q, f_ext))

    @_consistent_load
    def integrator_gradient(self, q, qd, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Gradient of the integrator step. Returns shape (B, 2*NV, 3*NV) —
        column blocks [d/dq | d/dqd | d/du] in tangent space.

        `dt` is the runtime timestep; gravity is the signed gravitational acceleration (default -9.81).

        With ``output_convention="mujoco"`` (floating base, EULER/SI-EULER) ``q``/``qd``/``u``
        are MuJoCo-convention and the returned state-transition Jacobian is in the mjx
        tangent (global-add retract rows + G velocity reframe + input couplings, in-kernel).

        On the MuJoCo interfaces ``f_ext`` follows ``wrench_convention`` (see
        :py:meth:`integrator`). Under the default ``"mujoco_world_com"`` the force is
        held fixed in the world at every stage, the derivative of what
        :py:meth:`integrator` computes there (a multistage scheme on a robot with
        spherical joints raises). The stage recurrence of the multistage schemes is
        composed on the host from GPU results. On a floating base under the MuJoCo
        convention the step is defined for Euler and semi-implicit Euler: the pin
        world-fixed Jacobian is mapped to MuJoCo coordinates on the host, and the
        other schemes raise."""
        world = (f_ext is not None and
                 self._resolve_wrench_convention(wrench_convention, _convention) == "mujoco_world_com")
        if world and self._mjx_active(_convention):
            return self._world_wrench_step_gradient_floating(
                "integrator_gradient", q, qd, u, dt, integrator_type, gravity, f_ext)
        self._refuse_mjx_f_ext("integrator_gradient", f_ext, _convention)
        q  = np.ascontiguousarray(q,  dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        u  = np.ascontiguousarray(u,  dtype=self._dt)
        it = _integrator_code(integrator_type)
        if world:
            return self._world_wrench_step_gradient("integrator_gradient", q, qd, u, dt, integrator_type, gravity, f_ext)
        if self._mjx_active(_convention) and getattr(self._runner, "has_integrator_gradient_mujoco", False):
            raw = self._runner.integrator_gradient_mujoco(q, qd, u, float(dt), it, gravity=float(gravity), f_ext=self._prep_f_ext(q, f_ext))
        elif self._mjx_active(_convention):
            raise NotImplementedError(
                "integrator_gradient(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        else:
            self._check_nv_width(qd, "qd")
            self._check_nv_width(u, "u")
            raw = self._runner.integrator_gradient(q, qd, u, float(dt), it, gravity=float(gravity), f_ext=self._prep_f_ext(q, f_ext))
        # (2NV x 3NV) col-major dAB ("colmajor_whole" in the shared module).
        return self._shape_out("integrator_gradient", raw)

    # ─── grid_plant surface (cost / barrier / plant-step) ────────────────────
    #
    # Composed over the grid:: device surface (integrator + EE pose/Jacobian).
    # Validated against RBDReference._PlantMixin. All take/return 2D arrays with
    # axis 0 = batch. Cost methods return (value, grad, hess); barriers return
    # (value, grad, hess_diag). Conventions mirror RBDReference/_plant.py.

    def quadratic_state_cost(self, x, x_des, Q, *, _convention=None):
        """1/2 * sum_i Q_i (x_i - x_des_i)^2 over the full state x = [q; qd].

        x / x_des / Q are (B, NUM_POS + NUM_VEL). Returns:
          value (B,), grad (B, NX), hess = diag(Q) (B, NX, NX).

        With ``output_convention="mujoco"`` (floating base) ``x`` is MuJoCo-convention:
        the kernel input-converts the velocity base-linear block (global->local) before
        differencing against the mjx-frame ``x_des``/``Q``, so the VALUE is
        convention-DEPENDENT; the qd-block grad/hess are reframed in-kernel.
        """
        x = np.ascontiguousarray(x, dtype=self._dt)
        x_des = np.ascontiguousarray(x_des, dtype=self._dt)
        Q = np.ascontiguousarray(Q, dtype=self._dt)
        if self._mjx_active(_convention) and getattr(self._runner, "has_quadratic_state_cost_mujoco", False):
            return self._runner.quadratic_state_cost_mujoco(x, x_des, Q)
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "quadratic_state_cost(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        return self._runner.quadratic_state_cost(x, x_des, Q)

    def quadratic_input_cost(self, u, u_des, R):
        """1/2 * sum_i R_i (u_i - u_des_i)^2 over the input u (size NUM_VEL).

        u / u_des / R are (B, NUM_VEL). Returns:
          value (B,), grad (B, NV), hess = diag(R) (B, NV, NV).
        """
        u = np.ascontiguousarray(u, dtype=self._dt)
        u_des = np.ascontiguousarray(u_des, dtype=self._dt)
        R = np.ascontiguousarray(R, dtype=self._dt)
        return self._runner.quadratic_input_cost(u, u_des, R)

    def ee_pos_cost(self, q, p_des, W, *, _convention=None):
        """End-effector position cost over the 3 position axes (EE 0).

        q is (B, NUM_POS); p_des / W are (B, 3). Returns:
          value (B,), grad_x (B, 2*NV) = [J_p^T (W·r); 0], GN hess_x (B, 2*NV, 2*NV)
          with the top-left NV×NV q-block = J_p^T diag(W) J_p.

        The hessian is returned in the kernel's column-major layout; since the
        GN hessian J_p^T W J_p is symmetric the row/col-major distinction is
        immaterial.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        the EE position (and thus the value) is invariant, and the q-block grad/hess are
        reframed to the mjx tangent (covector / congruence) in-kernel."""
        q = np.ascontiguousarray(q, dtype=self._dt)
        p_des = np.ascontiguousarray(p_des, dtype=self._dt)
        W = np.ascontiguousarray(W, dtype=self._dt)
        if self._mjx_active(_convention) and getattr(self._runner, "has_ee_pos_cost_mujoco", False):
            return self._runner.ee_pos_cost_mujoco(q, p_des, W)
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "ee_pos_cost(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        return self._runner.ee_pos_cost(q, p_des, W)

    def joint_position_barrier(self, var, lower, upper, mu):
        """Log-barrier b = -mu·(log(x-lo)+log(hi-x)) over NUM_POS positions.

        var / lower / upper are (B, NUM_POS); an ±inf bound contributes zero.
        Returns (value (B,), grad (B, NUM_POS), hess_diag (B, NUM_POS)).
        """
        return self._barrier("joint_position_barrier", var, lower, upper, mu)

    def joint_velocity_barrier(self, var, lower, upper, mu):
        """Log-barrier over NUM_VEL velocities. See joint_position_barrier."""
        return self._barrier("joint_velocity_barrier", var, lower, upper, mu)

    def joint_torque_barrier(self, var, lower, upper, mu):
        """Log-barrier over NUM_VEL torques. See joint_position_barrier."""
        return self._barrier("joint_torque_barrier", var, lower, upper, mu)

    def _barrier(self, method, var, lower, upper, mu):
        var = np.ascontiguousarray(var, dtype=self._dt)
        lower = np.ascontiguousarray(lower, dtype=self._dt)
        upper = np.ascontiguousarray(upper, dtype=self._dt)
        return getattr(self._runner, method)(var, lower, upper, float(mu))

    @_consistent_load
    def plant_step(self, x, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """x_{k+1} = integrator(x_k, u_k, dt). Thin wrapper over grid::integrator.

        x is (B, NUM_POS + NUM_VEL); u is (B, NUM_VEL). Returns (B, NX).
        `integrator_type` is one of euler / semi_implicit_euler / constant_acceleration /
        trapezoidal (Heun) / midpoint / rk4 (same codes as :py:meth:`integrator`).

        With ``output_convention="mujoco"`` (floating base, EULER/SI-EULER) ``x``/``u``
        are MuJoCo-convention and the returned next state uses the mjx global-add
        retract (base position) + reordered quaternion.
        ``f_ext`` on the MuJoCo interfaces follows ``wrench_convention`` and defaults
        to world-fixed ``xfrc_applied`` rows converted at every stage, as in
        :py:meth:`integrator` (floating base: Euler and semi-implicit Euler)."""
        world = self._resolve_wrench_convention(wrench_convention, _convention) == "mujoco_world_com"
        if world and f_ext is not None and self._mjx_active(_convention):
            nq = self.num_joints
            x = np.asarray(x)
            if x.ndim != 2 or x.shape[1] != nq + self.num_vel:
                raise ValueError(f"x must be (batch, nq + nv = {nq + self.num_vel}); got shape {x.shape}")
            return self._world_wrench_step_floating("plant_step", x[:, :nq], x[:, nq:], u, dt,
                                                    integrator_type, gravity, f_ext)
        self._refuse_mjx_f_ext("plant_step", f_ext, _convention)
        x = np.ascontiguousarray(x, dtype=self._dt)
        u = np.ascontiguousarray(u, dtype=self._dt)
        it = _integrator_code(integrator_type)
        if world and f_ext is not None and not self._mjx_active(_convention):
            # A world-fixed load: the integrator's stage-wise conversion kernel.
            nq = self.num_joints
            if x.ndim != 2 or x.shape[1] != nq + self.num_vel:
                raise ValueError(f"x must be (batch, nq + nv = {nq + self.num_vel}); got shape {x.shape}")
            self._check_nv_width(u, "u")
            return self._world_wrench_step("plant_step", np.ascontiguousarray(x[:, :nq]),
                                           np.ascontiguousarray(x[:, nq:]), u, dt, it, gravity, f_ext)
        if self._mjx_active(_convention) and getattr(self._runner, "has_plant_step_mujoco", False):
            return self._runner.plant_step_mujoco(x, u, float(dt), it, float(gravity), self._prep_f_ext(x, f_ext))
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "plant_step(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        return self._runner.plant_step(x, u, float(dt), it, float(gravity), self._prep_f_ext(x, f_ext))

    @_consistent_load
    def plant_step_gradient(self, x, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """[A | B] = d x_{k+1}/d(x,u) = the integrator-gradient s_dAB surface.

        x is (B, NUM_POS + NUM_VEL); u is (B, NUM_VEL). Returns (B, 2*NV, 3*NV)
        with column blocks [d/dq | d/dqd | d/du] in tangent space. Pass-through
        to grid::integrator_gradient (the value is byte-identical to
        :py:meth:`integrator_gradient`). Matches ``RBDReference.plant_step_gradient``
        (= ``integrator_gradient``). ``integrator_type`` is one of euler /
        semi_implicit_euler / constant_acceleration / trapezoidal / midpoint / rk4.
        ``f_ext`` on the MuJoCo interfaces follows ``wrench_convention`` and defaults
        to world-fixed ``xfrc_applied`` rows, as in :py:meth:`integrator_gradient`.
        """
        world = (f_ext is not None and
                 self._resolve_wrench_convention(wrench_convention, _convention) == "mujoco_world_com")
        if world and self._mjx_active(_convention):
            nq = self.num_joints
            x = np.asarray(x)
            if x.ndim != 2 or x.shape[1] != nq + self.num_vel:
                raise ValueError(f"x must be (batch, nq + nv = {nq + self.num_vel}); got shape {x.shape}")
            return self._world_wrench_step_gradient_floating(
                "plant_step_gradient", x[:, :nq], x[:, nq:], u, dt, integrator_type, gravity, f_ext)
        self._refuse_mjx_f_ext("plant_step_gradient", f_ext, _convention)
        x = np.ascontiguousarray(x, dtype=self._dt)
        u = np.ascontiguousarray(u, dtype=self._dt)
        it = _integrator_code(integrator_type)
        if world:
            # A world-fixed load: the same composition as integrator_gradient.
            nq = self.num_joints
            if x.ndim != 2 or x.shape[1] != nq + self.num_vel:
                raise ValueError(f"x must be (batch, nq + nv = {nq + self.num_vel}); got shape {x.shape}")
            return self._world_wrench_step_gradient(
                "plant_step_gradient", np.ascontiguousarray(x[:, :nq]), np.ascontiguousarray(x[:, nq:]),
                u, dt, integrator_type, gravity, f_ext)
        if self._mjx_active(_convention) and getattr(self._runner, "has_plant_step_gradient_mujoco", False):
            raw = self._runner.plant_step_gradient_mujoco(x, u, float(dt), it, float(gravity), self._prep_f_ext(x, f_ext))
        elif self._mjx_active(_convention):
            raise NotImplementedError(
                "plant_step_gradient(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        else:
            raw = self._runner.plant_step_gradient(x, u, float(dt), it, float(gravity), self._prep_f_ext(x, f_ext))
        # (2*NV x 3*NV) column-major dAB → shared out-layout (colmajor_whole).
        return self._shape_out("plant_step_gradient", raw)

    @_consistent_load
    def plant_step_hessian(self, x, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Differentiate the step gradient for Euler or semi-implicit Euler.

        For ``x`` of shape ``(B, nq + nv)`` and ``u`` of shape ``(B, nv)``,
        return ``(B, 2*nv, 3*nv, 3*nv)``. In ``H[batch, o, a, c]``, vary
        direction ``a`` and differentiate entry ``[o, c]`` of the step gradient.
        Inputs follow ``[dq, dv, du]`` and outputs follow ``[dq_next, dv_next]``.

        On scalar coordinates this is the component Hessian. On floating
        bases and fixed bases with spherical joints, each gradient uses its
        own input tangent basis and predicted output anchor. The result may
        be asymmetric. Symmetrizing it cannot recover a fixed-chart Hessian
        or the curvature of a shooting defect.

        JAX and PyTorch delegate to this method on concrete arrays.
        Multi-stage integrators do not provide a step Hessian.
        The step uses second-order forward dynamics and can inherit its
        float32 rounding errors (see :ref:`known-limits`).

        On the MuJoCo interfaces ``f_ext`` follows ``wrench_convention`` (see
        :py:meth:`inverse_dynamics`). Under the default ``"mujoco_world_com"`` the
        force is held fixed in the world, the derivative of what
        :py:meth:`plant_step_gradient` returns there, on fixed and floating bases.
        The kernels run with the wrench converted at ``q``; the first and second
        configuration derivatives of the difference between the world-fixed and the
        link-fixed generalized force then enter through the chain rule on the host
        (needs ``fdsva_so`` and ``integrator``, which together emit the step Hessian,
        and ``integrator_gradient`` in the build).
        """
        world = (f_ext is not None and
                 self._resolve_wrench_convention(wrench_convention, _convention) == "mujoco_world_com")
        if world:
            nq = self.num_joints
            x = np.asarray(x)
            if x.ndim != 2 or x.shape[1] != nq + self.num_vel:
                raise ValueError(f"x must be (batch, nq + nv = {nq + self.num_vel}); got shape {x.shape}")
            if self._mjx_active(_convention):
                return self._world_wrench_step_hessian_floating(
                    "plant_step_hessian", x[:, :nq], x[:, nq:], u, dt, integrator_type, gravity, f_ext)
            return self._world_wrench_step_hessian(
                "plant_step_hessian", np.ascontiguousarray(x[:, :nq], dtype=self._dt), np.ascontiguousarray(x[:, nq:], dtype=self._dt),
                np.ascontiguousarray(u, dtype=self._dt), dt, integrator_type, gravity, f_ext)[0]
        self._refuse_mjx_f_ext("plant_step_hessian", f_ext, _convention)
        x = np.ascontiguousarray(x, dtype=self._dt)
        u = np.ascontiguousarray(u, dtype=self._dt)
        it = _integrator_code(integrator_type)
        if self._mjx_active(_convention) and getattr(self._runner, "has_plant_step_hessian_mujoco", False):
            raw = self._runner.plant_step_hessian_mujoco(x, u, float(dt), it, float(gravity), self._prep_f_ext(x, f_ext))
        elif self._mjx_active(_convention):
            raise NotImplementedError(
                "plant_step_hessian(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        else:
            raw = self._runner.plant_step_hessian(x, u, float(dt), it, float(gravity), self._prep_f_ext(x, f_ext))
        # row-major per timestep (C-order, no transpose) → shared out-layout
        # (reshape (2*NV, 3*NV, 3*NV)).
        return self._shape_out("plant_step_hessian", raw)

    def com_cost(self, q, p_des, W, *, _convention=None):
        """Center-of-mass tracking cost over the 3 CoM axes.

        q is (B, NUM_POS); p_des / W are (B, 3). Returns:
          value (B,), grad_x (B, 2*NV) = [J_com^T (W·r); 0], GN hess_x (B, 2*NV, 2*NV)
          with the top-left NV×NV q-block = J_com^T diag(W) J_com.

        Matches ``RBDReference.com_cost(q, p_des, W)``.

        With ``output_convention="mujoco"`` (floating base) the CoM position (and value)
        is invariant; the q-block grad/hess are reframed to the mjx tangent in-kernel."""
        q = np.ascontiguousarray(q, dtype=self._dt)
        p_des = np.ascontiguousarray(p_des, dtype=self._dt)
        W = np.ascontiguousarray(W, dtype=self._dt)
        if self._mjx_active(_convention) and getattr(self._runner, "has_com_cost_mujoco", False):
            return self._runner.com_cost_mujoco(q, p_des, W)
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "com_cost(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        return self._runner.com_cost(q, p_des, W)

    def momentum_cost(self, q, qd, h_des, W, *, _convention=None):
        """Centroidal-momentum tracking cost over the 6 momentum components.

        q is (B, NUM_POS); qd is (B, NUM_VEL); h_des / W are (B, 6). Returns:
          value (B,), grad (B, 2*NV) = Jᵀ (W·r), GN hess (B, 2*NV, 2*NV) = Jᵀ diag(W) J
          in tangent [dq | dv] order with J = [(∂A/∂q)·qd | A] — configuration and
          cross blocks included (the kernel evaluates dccrba once). An exact cost
          Hessian is not implied.

        Matches ``RBDReference.momentum_cost(q, qd, h_des, W)``.

        With ``output_convention="mujoco"`` (floating base) the centroidal momentum h
        (and value) is invariant; the derivatives are pulled back through the full
        input-state Jacobian in-kernel."""
        q = np.ascontiguousarray(q, dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        h_des = np.ascontiguousarray(h_des, dtype=self._dt)
        W = np.ascontiguousarray(W, dtype=self._dt)
        if self._mjx_active(_convention) and getattr(self._runner, "has_momentum_cost_mujoco", False):
            return self._runner.momentum_cost_mujoco(q, qd, h_des, W)
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "momentum_cost(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        return self._runner.momentum_cost(q, qd, h_des, W)

    # ─── centroidal / energy / general-frame kinematics (F2) ─────────────────
    #
    # Convenience compositions over the grid:: kinematics/dynamics surface,
    # validated against RBDReference's centroidal / energy / frame mixins. All
    # take 2D float32 (B, NUM_JOINTS) inputs. The frame_jacobian family takes the
    # target frame at RUNTIME: `target_jid` / `reference_frame` kwargs (defaults:
    # the leaf end-effector joint, LOCAL_WORLD_ALIGNED) are passed straight to
    # the GPU surface — no codegen-time baking.

    def com(self, q, *, _convention=None):
        """Center-of-mass world position p_com (3,) and CoM Jacobian J_com.

        Returns ``(p_com, J_com)`` where ``p_com`` is ``(B, 3)`` and ``J_com``
        is ``(B, 3, NV)`` = ``d(p_com)/dv``. Matches ``RBDReference.com(q)``
        (= ``p_com``) and ``RBDReference.jacobian_com(q)`` (= ``J_com``).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        ``p_com`` is invariant and the ``J_com`` columns are reframed (computed
        natively in the kernel)."""
        return self._direct_call(
            "com", _convention, q, shape_output=True)

    def ccrba(self, q, qd, *, _convention=None):
        """Centroidal momentum matrix A (6 x NV) and momentum h = A·qd (6,).

        Returns ``(A, h)`` where ``A`` is ``(B, 6, NV)`` and ``h`` is ``(B, 6)``,
        in the Pinocchio convention (``[linear; angular]`` at the CoM, world
        aligned). Matches ``RBDReference.ccrba(q, qd)``.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention; ``h`` is invariant and the ``A`` columns are reframed
        (computed natively in the kernel)."""
        return self._direct_call(
            "ccrba", _convention, q, qd, shape_output=True)

    def energy(self, q, qd, *, gravity: float = -9.81, _convention=None):
        """Kinetic / potential / mechanical energy. Returns ``(B, 3)`` =
        ``[KE, PE, KE+PE]``. Matches ``RBDReference.kinetic_energy`` /
        ``potential_energy`` / ``mechanical_energy`` (PE uses ``gravity``).

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention; the energies are frame-INVARIANT, so the native kernel
        only converts the inputs and the output equals the pin result."""
        return self._direct_call(
            "energy", _convention, q, qd, gravity=gravity)

    def generalized_gravity(self, q, *, gravity: float = -9.81, _convention=None):
        """Generalized gravity torque g(q) = RNEA(q, 0, 0). Returns ``(B, NV)``.
        Matches ``RBDReference.generalized_gravity(q, gravity=gravity)``.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned g is in the mjx frame (the base rows are rotated in-kernel).
        Output shape is invariant ``(B, NV)``."""
        if self._mjx_active(_convention) and getattr(self._runner, "has_generalized_gravity_mujoco", False):
            q = np.ascontiguousarray(q, dtype=self._dt)
            return self._runner.generalized_gravity_mujoco(q, float(gravity))
        if self._mjx_active(_convention):
            raise NotImplementedError(
                "generalized_gravity(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        q = np.ascontiguousarray(q, dtype=self._dt)
        return self._runner.generalized_gravity(q, float(gravity))

    @_consistent_load
    def nonlinear_effects(self, q, qd, *, gravity: float = -9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        """Bias torque from inverse dynamics at zero acceleration under the supplied link wrenches.
        Returns ``(B, NV)``. Matches ``RBDReference.nonlinear_effects(q, qd,
        gravity=gravity, f_ext=f_ext)``.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention and the returned bias matches MuJoCo's ``qfrc_bias`` (the
        floating-root accel-couple −ω×v is injected and the base rows rotated
        in-kernel): inverse dynamics at a zero ``qacc``, equal to
        :py:meth:`inverse_dynamics` with ``qdd`` omitted. Output shape is invariant ``(B, NV)``.
        On the MuJoCo interfaces ``f_ext`` follows ``wrench_convention`` and defaults to
        MuJoCo's world-fixed ``xfrc_applied`` rows (see :py:meth:`inverse_dynamics`)."""
        self._resolve_wrench_convention(wrench_convention, _convention)
        if self._mjx_active(_convention):
            if f_ext is None and getattr(self._runner, "has_nonlinear_effects_mujoco", False):
                q = np.ascontiguousarray(q, dtype=self._dt)
                qd = np.ascontiguousarray(qd, dtype=self._dt)
                return self._runner.nonlinear_effects_mujoco(q, qd, float(gravity), None)
            # The kernel twin takes no load, and a build may lack it: inverse dynamics
            # at a zero qacc is the same bias (pin kernel and host transforms).
            return self.inverse_dynamics(q, qd, None, gravity=gravity, f_ext=f_ext,
                                         wrench_convention=wrench_convention, _convention=_convention)
        q = np.ascontiguousarray(q, dtype=self._dt)
        qd = np.ascontiguousarray(qd, dtype=self._dt)
        self._check_nv_width(qd, "qd")
        return self._runner.nonlinear_effects(q, qd, float(gravity), self._link_wrench(q, f_ext, wrench_convention, _convention))

    def coriolis_matrix(self, q, qd, *, _convention=None):
        """Coriolis matrix C(q, qd), shape ``(B, NV, NV)``, row-major.

        In standard coordinates ``C·qd + g(q) = nonlinear_effects(q, qd)``.
        On a floating base the MuJoCo interface returns ``G C Gᵀ``, omitting
        the rate of the coordinate transform. When the base turns, call
        ``nonlinear_effects`` directly for the bias."""
        return self._direct_call(
            "coriolis_matrix", _convention, q, qd, shape_output=True)

    def kinetic_energy_regressor(self, q, qd, *, _convention=None):
        """Link-inertia kinetic-energy regressor y_KE, length ``10*num_bodies``.
        Total ``KE = y_KE · π + 0.5 * sum(armature * qd**2)`` (π = stacked
        per-link inertial parameters, body-major, 10 params/body). Armature does
        not add columns to this regressor. Returns ``(B, 10*num_bodies)``. Matches
        ``RBDReference.kinetic_energy_regressor(q, qd)`` (gravity unused).

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention; the regressor is frame-INVARIANT, so the native kernel
        only converts the inputs and the output equals the pin result."""
        return self._direct_call(
            "kinetic_energy_regressor", _convention, q, qd)

    def potential_energy_regressor(self, q, *, gravity: float = -9.81, _convention=None):
        """Potential-energy regressor y_PE, length ``10*num_bodies``, with
        ``PE = y_PE · π``. Returns ``(B, 10*num_bodies)``. Matches
        ``RBDReference.potential_energy_regressor(q, gravity=gravity)`` (PE uses
        ``gravity``; only the mass + first-moment columns are nonzero).

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        the regressor is frame-INVARIANT, so the native kernel only converts the
        input and the output equals the pin result."""
        return self._direct_call(
            "potential_energy_regressor", _convention, q, gravity=gravity)

    def dccrba(self, q, *, _convention=None):
        """dCCRBA tensor ∂A/∂q, shape ``(B, 6, NV, NV)`` indexed
        ``[:, :, k, i] = ∂A[:, k]/∂q_i`` (Pinocchio centroidal convention,
        ``[linear; angular]`` at the CoM, world-aligned). Matches
        ``RBDReference.dccrba(q)`` (which returns ``(6, NV, NV)`` per sample).

        Runs on all robots — including mimic and big floating-base (the
        centroidal sweep pool spills to global memory at the spilled tiers). A
        clear ``RuntimeError`` is raised only in the rare case where even the
        most-spilled tier's centroidal pool exceeds this GPU's shared-memory cap.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned tensor is the dA/dq of the mjx CMM (double G^{-1} reframe of
        the qd-column and q-tangent indices + base-rotation frame term, baked
        in-kernel). Same ``(B, 6, NV, NV)`` layout."""
        return self._direct_call(
            "dccrba", _convention, q, shape_output=True)

    def cmm_time_variation(self, q, qd, *, _convention=None):
        """Centroidal-momentum-matrix time variation Ȧ = dA(q(t))/dt, shape
        ``(B, 6, NV)`` (Pinocchio convention, ``[linear; angular]`` at the CoM,
        world-aligned) = ``Σ_i (∂A/∂q_i)·qd_i``. Matches
        ``RBDReference.cmm_time_variation(q, qd)``.

        Runs on all robots (mimic + big floating-base via centroidal-pool spill);
        raises a clear ``RuntimeError`` only on the rare oversized-pool case (see
        :py:meth:`dccrba`).

        On a floating base the MuJoCo interface returns ``Ȧ G⁻¹``, omitting
        the rate of the coordinate transform. For the full time derivative
        of ``ccrba``, contract the last axis of ``dccrba`` with ``qvel``."""
        return self._direct_call(
            "cmm_time_variation", _convention, q, qd, shape_output=True)

    def frame_jacobian(self, q, *, target_jid=None, reference_frame=None, _convention=None):
        """Geometric Jacobian (6 x NV, ``[linear; angular]``) of a frame.
        Returns ``(B, 6, NV)``. Matches ``RBDReference.frame_jacobian(q,
        frame_name, reference_frame)``.

        ``target_jid`` selects the frame's joint id (default: the leaf
        end-effector joint baked at codegen time). ``reference_frame`` is
        ``'LOCAL'`` (0), ``'WORLD'`` (1), or ``'LOCAL_WORLD_ALIGNED'`` (2, the
        default), or the equivalent int. Both are now RUNTIME parameters of the
        GPU surface.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        and the returned Jacobian is column-reframed ``J G⁻¹`` (mjx frame)."""
        return self._direct_call(
            "frame_jacobian", _convention, q, frame=(target_jid, reference_frame), shape_output=True)

    def frame_jacobian_dot(self, q, qd, *, target_jid=None, reference_frame=None, _convention=None):
        """Time derivative Jdot of :py:meth:`frame_jacobian` along v = qd
        (6 x NV, ``[linear; angular]``). Returns ``(B, 6, NV)``. Matches
        ``RBDReference.frame_jacobian_dot(q, qd, frame_name, reference_frame)``.

        ``target_jid`` / ``reference_frame`` are RUNTIME parameters (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``); see :py:meth:`frame_jacobian`.

        On a floating base the MuJoCo interface returns ``J̇ G⁻¹``, omitting
        the rate of the coordinate transform. When the base turns, use
        ``frame_acceleration`` directly for acceleration."""
        return self._direct_call(
            "frame_jacobian_dot", _convention, q, qd, frame=(target_jid, reference_frame), shape_output=True)

    def frame_velocity(self, q, qd, *, target_jid=None, reference_frame=None, _convention=None):
        """Frame twist ``v = J(q) qd`` (``[linear; angular]``) in the chosen
        reference frame. Returns ``(B, 6)``. Matches
        ``RBDReference.frame_velocity(q, qd, frame_name, reference_frame)`` and
        pinocchio's ``getFrameVelocity`` in LOCAL, WORLD and LOCAL_WORLD_ALIGNED.

        ``target_jid`` / ``reference_frame`` are RUNTIME parameters (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``); see :py:meth:`frame_jacobian`.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention inputs; the twist is a frame quantity, so it is not
        reframed."""
        return self._direct_call(
            "frame_velocity", _convention, q, qd, frame=(target_jid, reference_frame), shape_output=True)

    def frame_acceleration(self, q, qd, qdd, *, target_jid=None, reference_frame=None, _convention=None):
        """Frame acceleration ``a = J(q) qdd + Jdot(q, qd) qd`` (``[linear;
        angular]``), the time derivative of the twist measured in the chosen
        reference frame. Returns ``(B, 6)``. Matches
        ``RBDReference.frame_acceleration(q, qd, qdd, frame_name, reference_frame)``:
        pinocchio's ``getFrameAcceleration`` in LOCAL and WORLD and
        ``getFrameClassicalAcceleration`` in LOCAL_WORLD_ALIGNED.

        ``qdd`` is required (``(B, NV)``). ``target_jid`` / ``reference_frame``
        are RUNTIME parameters (default: leaf-EE joint / ``LOCAL_WORLD_ALIGNED``);
        see :py:meth:`frame_jacobian`.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd``/``qdd``
        are MuJoCo-convention inputs; the acceleration is a frame quantity, so
        it is not reframed."""
        if qdd is None:
            raise ValueError("frame_acceleration: qdd is required ((B, NV))")
        return self._direct_call(
            "frame_acceleration", _convention, q, qd, qdd, frame=(target_jid, reference_frame), shape_output=True)

    def frame_velocity_gradient(self, q, qd, *, target_jid=None, reference_frame=None, _convention=None):
        """Derivatives of :py:meth:`frame_velocity`: ``[dv/dq | dv/dqd]`` as one
        ``(B, 6, 2*NV)`` array (the second block is the frame Jacobian), in the
        local tangent chart (floating root, spherical joints). Matches
        ``RBDReference.frame_velocity_derivatives`` and pinocchio's
        ``getFrameVelocityDerivatives`` in LOCAL and WORLD; in LOCAL_WORLD_ALIGNED
        the q block also moves the frame origin (the derivative of the function).

        ``target_jid`` / ``reference_frame`` are RUNTIME parameters (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``); see :py:meth:`frame_jacobian`.

        With ``output_convention="mujoco"`` (floating base) ``q``/``qd`` are
        MuJoCo-convention inputs and the blocks are the derivatives in ``qpos``
        (holding ``qvel`` fixed) and ``qvel``."""
        return self._direct_call(
            "frame_velocity_gradient", _convention, q, qd, frame=(target_jid, reference_frame), shape_output=True)

    def frame_acceleration_gradient(self, q, qd, qdd, *, target_jid=None, reference_frame=None, _convention=None):
        """Derivatives of :py:meth:`frame_acceleration`: ``[da/dq | da/dqd | da/dqdd]``
        as one ``(B, 6, 3*NV)`` array (the last block is the frame Jacobian), in
        the local tangent chart. Matches ``RBDReference.frame_acceleration_derivatives``
        and pinocchio's ``getFrameAccelerationDerivatives`` in LOCAL and WORLD; in
        LOCAL_WORLD_ALIGNED it differentiates the classical acceleration with its
        moving origin. ``qdd`` is required.

        ``target_jid`` / ``reference_frame`` are RUNTIME parameters (default:
        leaf-EE joint / ``LOCAL_WORLD_ALIGNED``); see :py:meth:`frame_jacobian`.

        With ``output_convention="mujoco"`` (floating base) the inputs are
        MuJoCo-convention and the blocks are the derivatives in ``qpos``, ``qvel``
        and ``qacc``, each holding the other two fixed."""
        if qdd is None:
            raise ValueError("frame_acceleration_gradient: qdd is required ((B, NV))")
        return self._direct_call(
            "frame_acceleration_gradient", _convention, q, qd, qdd, frame=(target_jid, reference_frame), shape_output=True)

    def osc_inertia(self, q, *, _convention=None):
        """Operational-space (task) inertia Lambda = (J·M⁻¹·Jᵀ)⁻¹ (6 x 6) for
        the leaf-EE frame (LWA). Returns ``(B, 6, 6)``. Matches
        ``RBDReference.osc_inertia(q)``.

        Near a singular pose the inverse can be inaccurate in float32.
        See :ref:`known-limits` before using it in a controller.

        Lambda is frame-INVARIANT, but with ``output_convention="mujoco"`` the
        MuJoCo ``q`` (wxyz quaternion) must be reordered before the kinematics
        build — the mjx kernel does that, so mjx ``q`` routes through it."""
        return self._direct_call(
            "osc_inertia", _convention, q, shape_output=True)

    # ─── runtime arbitrary multi-EE pose / pose-gradient (target + offset) ─────

    def _resolve_ee_jids(self, ee_joint_names):
        """Resolve ee_joint_names -> joint ids, mirroring
        RBDReference.select_end_effector_joints: ``None`` => all leaf joints; a
        str / list of names => their joint ids (from the cached joint_names map)."""
        names = self._meta.get("joint_names")
        if ee_joint_names is None:
            jids = self._meta.get("leaf_jids")
            if jids is None:
                raise RuntimeError(
                    "This robot was compiled by an older grid_rbd that did not record its "
                    "end-effector joints, so runtime end-effector targets are unavailable. "
                    "Re-register it with register_robot(..., force_rebuild=True).")
            return list(jids)
        if names is None:
            raise RuntimeError(
                "This robot was compiled by an older grid_rbd that did not record its "
                "joint names, so joints cannot be selected by name. "
                "Re-register it with register_robot(..., force_rebuild=True).")
        if isinstance(ee_joint_names, str):
            ee_joint_names = [ee_joint_names]
        jids = []
        for name in ee_joint_names:
            try:
                jids.append(names.index(name))
            except ValueError:
                raise ValueError(
                    f"No joint named {name!r} in the compiled joint list. "
                    "For a fixed frame, pass its parent moving joint and ee_offsets. "
                    f"Known joint names: {[n for n in names if n]}")
        return jids

    def _normalize_ee_offsets(self, ee_offsets, num_ees):
        """Normalize ee_offsets to a list of 16-float COLUMN-MAJOR 4x4 SE(3) tool
        transforms (one per EE), matching the device ``s_Xtool`` layout.

        ``None`` => identity (frame origin). Each entry may be a point (``[x,y,z]``
        or homogeneous ``[x,y,z,1]`` -> pure translation, ``R_tool = I``) or a full
        4x4 SE(3) transform (rotation + translation of the tool/tip frame in the
        target joint frame). A single offset is broadcast to all EEs."""
        def _to_xtool(o):
            A = np.asarray(o, dtype=self._dt)
            if A.shape == (4, 4):
                X = A
            elif A.size in (3, 4):
                X = np.eye(4, dtype=self._dt)
                X[:3, 3] = A.reshape(-1)[:3]
            else:
                raise ValueError(
                    "ee offset must be [x,y,z], [x,y,z,1], or a 4x4 SE(3) transform")
            return np.ascontiguousarray(X.reshape(-1, order="F"), dtype=self._dt)
        identity = np.ascontiguousarray(np.eye(4, dtype=self._dt).reshape(-1, order="F"))
        if ee_offsets is None:
            return [identity] * num_ees
        # a bare 4x4 is a SINGLE offset, not an iterable of rows.
        if isinstance(ee_offsets, np.ndarray) and ee_offsets.shape == (4, 4):
            ee_offsets = [ee_offsets]
        offs = [_to_xtool(o) for o in ee_offsets]
        if len(offs) == 1:
            offs = offs * num_ees
        if len(offs) != num_ees:
            raise ValueError(
                f"ee_offsets length {len(offs)} != number of EEs {num_ees}")
        return offs

    def end_effector_pose_runtime(self, q, ee_joint_names=None, ee_offsets=None, *, _convention=None):
        """Runtime-target end-effector pose ``[xyz; rpy]`` at an offset point.

        Mirrors ``RBDReference.end_effector_pose(q, ee_joint_names, ee_offsets)``:
        ``ee_joint_names`` (None => all leaf joints, or a str / list of joint
        names) selects the EE frames, ``ee_offsets`` (None => frame origin, or one
        ``[x,y,z]`` / ``[x,y,z,1]`` per EE) shifts the measurement point. The
        single-target GPU kernel is looped over the resolved jid list and the
        results stacked.

        Returns ``(B, NUM_EE, 6)`` where each row is ``[x, y, z, roll, pitch, yaw]``.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention
        (quat reordered in-kernel); the pose VALUE is frame-invariant.
        """
        ee_joint_names, ee_offsets = self._tool_tip_default(ee_joint_names, ee_offsets)
        q = np.ascontiguousarray(q, dtype=self._dt)
        jids = self._resolve_ee_jids(ee_joint_names)
        offsets = self._normalize_ee_offsets(ee_offsets, len(jids))
        mjx = self._mjx_active(_convention)
        if mjx:
            self._require_mjx_twin("end_effector_pose_runtime")
        per_ee = []
        for jid, off in zip(jids, offsets):
            off_arr = np.ascontiguousarray(off, dtype=self._dt)
            if mjx:
                raw = self._runner.end_effector_pose_runtime_mujoco(q, int(jid), off_arr)  # (B, 6)
            else:
                raw = self._runner.end_effector_pose_runtime(q, int(jid), off_arr)  # (B, 6)
            per_ee.append(raw)
        return np.stack(per_ee, axis=1)  # (B, NUM_EE, 6)

    def end_effector_pose_gradient_runtime(self, q, ee_joint_names=None, ee_offsets=None, *, _convention=None):
        """Runtime-target end-effector pose gradient ``d[xyz; rpy]/dv`` (6 x NV)
        at an offset point. Same ``ee_joint_names`` / ``ee_offsets`` semantics as
        :py:meth:`end_effector_pose_runtime`; mirrors
        ``RBDReference.end_effector_pose_gradient(q, ee_joint_names, ee_offsets)``.

        Returns ``(B, NUM_EE, 6, NV)``.

        With ``output_convention="mujoco"`` (floating base) ``q`` is MuJoCo-convention;
        the base-linear columns are reframed by R^T in-kernel (column-reframe class).
        """
        ee_joint_names, ee_offsets = self._tool_tip_default(ee_joint_names, ee_offsets)
        q = np.ascontiguousarray(q, dtype=self._dt)
        NV = self.num_vel
        jids = self._resolve_ee_jids(ee_joint_names)
        offsets = self._normalize_ee_offsets(ee_offsets, len(jids))
        mjx = self._mjx_active(_convention)
        if mjx and not getattr(self._runner, "has_end_effector_pose_gradient_runtime_mujoco", False):
            raise NotImplementedError(
                "end_effector_pose_gradient_runtime(output_convention='mujoco') " + self._MJX_TWINS_ADVICE)
        per_ee = []
        for jid, off in zip(jids, offsets):
            off_arr = np.ascontiguousarray(off, dtype=self._dt)
            if mjx:
                raw = self._runner.end_effector_pose_gradient_runtime_mujoco(q, int(jid), off_arr)  # (B, 6*NV) col-major
            else:
                raw = self._runner.end_effector_pose_gradient_runtime(q, int(jid), off_arr)  # (B, 6*NV) col-major
            per_ee.append(self._shape_out("end_effector_pose_gradient_runtime", raw))  # (B, 6, NV)
        return np.stack(per_ee, axis=1)  # (B, NUM_EE, 6, NV)

    # ─── field-standard short aliases ────────────────────────────────────────
    # `rnea`/`fd` are the names roboticists (pinocchio / frax / bard) reach for;
    # bind them to the long-named methods (aba / crba / minv already match).
    rnea = inverse_dynamics
    fd = forward_dynamics

    # ─── lifecycle ───────────────────────────────────────────────────────────

    def close(self) -> None:
        """Release the underlying .so handle (and, for a handle made by
        :py:meth:`context`, close its runtime context first: no new admissions,
        drain, free). After close(), method calls will fail. Idempotent."""
        runner = self._runner
        if runner is not None and runner is not _CLOSED_RUNNER:
            # The native context is removed before teardown can report an error.
            try:
                self._runner = _CLOSED_RUNNER
                if self._owns_context:
                    self._owns_context = False
                    fin = getattr(self, "_ctx_finalizer", None)
                    if fin is not None and fin.detach() is not None:
                        runner.ctx_close(runner.ctx_id())
            finally:
                del runner

    # ─── runtime contexts (W04-B B1) ──────────────────────────────────────
    @property
    def ctx_id(self) -> int:
        """The runtime-context id this handle dispatches to. 0 = the artifact's
        DEFAULT context (created lazily on the first call, shared by every
        handle over this .so that did not ask for its own); a handle made by
        :py:meth:`context` carries its own salted id."""
        return int(self._runner.ctx_id())

    def _dispatch_id(self) -> int:
        """Bind framework calls to this context, never the reusable zero alias."""
        runner = self._runner  # keep the image alive across both native queries
        try:
            return runner.ctx_id() or runner.ctx_default_id()
        finally:
            del runner

    def context(self, *, workspace_slots: int = 0) -> "RobotHandle":
        """A NEW runtime context on the same compiled artifact: its own arena
        (allocator pool, streams, robot tables, plant staging, launch
        overrides), independent of the default context and of every other
        context. Returns a handle bound to it; closing that handle closes the
        context. ``workspace_slots`` caps the per-block workspace slot count
        (0 = the auto-fit). Contexts are the unit of isolation for concurrent
        pipelines on the single GPU; they are NOT a multi-GPU mechanism."""
        import weakref
        if self._runner is _CLOSED_RUNNER or self._runner is None:
            raise RuntimeError(_CLOSED_HANDLE)
        new = RobotHandle(self._name, self._so_path, self._meta)
        cid = new._runner.ctx_create(0, 0, int(workspace_slots))
        # codex R3 (2026-09-24): the handle is the ONE owner of its context. A
        # dropped handle (no close(), no `with`) is finalized at garbage collection
        # — the finalizer holds the runner (keeps the .so mapped) and the id, never
        # the handle; close() detaches it first so the context is closed exactly
        # once. Borrowed views (jax/torch) reference the handle, not the context.
        new._ctx_finalizer = weakref.finalize(new, _finalize_context, new._runner, cid)
        new._runner.bind_context(cid)
        new._owns_context = True
        new.output_convention = self._output_convention
        return new

    @property
    def model_version(self) -> int:
        """This handle's context model epoch, allocated from its artifact's
        monotonically increasing counter. Runtime-parameter mutations advance it:
        :py:meth:`set_inertia_params`, :py:meth:`set_transform_params`,
        :py:meth:`set_joint_dynamics`, :py:meth:`set_armature`, hence
        :py:meth:`attach_tool` / :py:meth:`detach_tool`. Launch overrides
        (:py:meth:`set_threads_per_block` & co.) do not bump it. A mutation is
        ordered after every admitted call and before every later one (exclusive
        admission). The torch / JAX autograd forwards stamp the version on device at
        execution time and their backwards refuse to run against a different
        version ("model mutated between forward and backward") — recompute the
        forward after mutating. Invalid armature input is rejected before its
        epoch changes. An attempted CUDA write conservatively invalidates prior
        state even if the device operation subsequently fails."""
        return int(self._runner.ctx_version(self._runner.ctx_id()))

    @property
    def device_profile(self) -> dict:
        """The device-profile record captured when this handle's context was
        created: device and artifact compute capability, total/free device
        memory at init, the arena bytes and workspace slot count that were
        fitted, max_batch, the opt-in shared-memory cap, and whether the arena
        was carved from a caller-owned slab. Creates the default context if
        this handle uses it and it does not exist yet."""
        return dict(self._runner.ctx_profile(self._runner.ctx_id()))

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"RobotHandle(name={self._name!r}, num_joints={self.num_joints}, "
            f"num_vel={self.num_vel}, num_ees={self.num_ees}, "
            f"floating_base={self.floating_base})"
        )


# Friction 6: accept a single unbatched (nq,) sample on the core numpy value /
# kinematic methods (jax/torch already accept 1-D via vmap). Wrapped post-class so
# the method bodies stay batch-only and the single-sample plumbing lives in ONE
# visible place. The cost/integrator methods (quadratic_state_cost, integrator,
# …) are intentionally excluded — their dt / Q / x_des args need separate care.
for _m in ("inverse_dynamics", "forward_dynamics", "aba", "crba", "minv",
           "end_effector_pose", "end_effector_pose_gradient", "end_effector_pose_hessian",
           "fk_batched", "inverse_dynamics_gradient", "forward_dynamics_gradient",
           "idsva_so", "fdsva_so", "inverse_dynamics_regressor"):
    setattr(RobotHandle, _m, _accept_1d(getattr(RobotHandle, _m)))
del _m
# Re-bind the short aliases to the now-wrapped methods (the class-body
# `rnea = inverse_dynamics` captured the un-wrapped functions).
RobotHandle.rnea = RobotHandle.inverse_dynamics
RobotHandle.fd = RobotHandle.forward_dynamics
