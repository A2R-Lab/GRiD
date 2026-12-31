"""Shared machinery for the numpy/jax/torch robot-handle surfaces (C3 fold).

Four mixins, shared by the surfaces:

- :class:`MujocoViewBase` — the ``handle.mujoco`` view's shared core: MuJoCo
  parameter names, the mjx output convention applied PER CALL (an explicit
  ``_convention="mujoco"`` forwarded to the owning handle, never mutating its
  shared ``output_convention``), thread-safe next to pinocchio-convention calls.
  The five value/dynamics methods every surface exposes live here.
- :class:`MujocoDerivativeViewMixin` — the derivative / kinematics / integrator
  / plant-cost view methods (all THREE views compose it since the A4 roster
  unification, 2026-09-09 — the numpy view used to expose only values).
- :class:`MujocoParameterViewMixin` — the inertial-parameter operators of the
  jax and torch views (the numpy handle has none).
- :class:`BaseDelegateMixin` — jax/torch handle methods that pure-delegate to
  the underlying numpy :class:`~grid_rbd._handle.RobotHandle` (``self._base``):
  tool welding, runtime parameter tables, thread-count control, metadata.

Every method body is the exact code that lived in the per-surface copies; only
surface-specific docstring wording was neutralized.
"""


import functools
import inspect
import threading
from pathlib import Path


def _external_force_rows(force, bodies, state_shape, broadcast_to):
    """Flatten link-origin wrenches and broadcast shared loads to the state batch."""
    width = 6 * bodies
    if force.ndim >= 2 and tuple(force.shape[-2:]) == (bodies, 6):
        force = force.reshape((*force.shape[:-2], width))
    if force.ndim < 1 or force.shape[-1] != width:
        raise ValueError(f"f_ext last dim must be {width} or end in ({bodies}, 6); got {force.shape}")
    shape = tuple(state_shape[:-1]) + (width,)
    if tuple(force.shape) == shape:
        return force
    try:
        return broadcast_to(force, shape)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"f_ext leading dims {force.shape[:-1]} cannot broadcast to state batch {shape[:-1]}") from exc


# External-force layouts of the MuJoCo interfaces (``handle.mujoco`` and
# ``output_convention="mujoco"``). The selector also decides what is held
# constant when the configuration changes inside an integrator or a derivative.
WRENCH_CONVENTIONS = ("mujoco_world_com", "grid_link_origin")


def _registered_artifact(base) -> tuple[str, str]:
    """Use the exact store/<key>/robot.so opened by the base handle.

    The manifest name can already refer to a later registration.
    """
    path = base._so_path
    return Path(path).parent.name, path


class MujocoViewBase:
    """Shared core of the MuJoCo-native ``handle.mujoco`` view: MuJoCo parameter
    names (``qpos``/``qvel``/``qacc``/``qfrc``), mjx output convention applied per
    call via ``_convention="mujoco"`` (thread-safe; never mutates the handle's
    shared default). Every configuration is in MuJoCo's order: ``wxyz`` for the
    free root and for each ball joint, on inputs and on returned states. On a
    fixed base without ball joints the convention changes nothing."""

    __slots__ = ("_h",)

    def __init__(self, handle) -> None:
        self._h = handle

    # ── value / dynamics ──────────────────────────────────────────────────
    def inverse_dynamics(self, qpos, qvel, qacc=None, *, gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """RNEA in MuJoCo convention: τ = id(qpos, qvel, qacc). Returns mjx-frame τ."""
        return self._h.inverse_dynamics(qpos, qvel, qacc, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    def forward_dynamics(self, qpos, qvel, qfrc, *, gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """Forward dynamics in MuJoCo convention: qacc = fd(qpos, qvel, qfrc)."""
        return self._h.forward_dynamics(qpos, qvel, qfrc, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    def aba(self, qpos, qvel, qfrc, *, gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """Articulated-body forward dynamics in MuJoCo convention."""
        return self._h.aba(qpos, qvel, qfrc, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    def crba(self, qpos):
        """Mass matrix M(qpos) in the mjx frame (G M G^T)."""
        return self._h.crba(qpos, _convention="mujoco")

    def minv(self, qpos):
        """Inverse mass matrix Minv(qpos) in the mjx frame (G^-T Minv G^-1)."""
        return self._h.minv(qpos, _convention="mujoco")

    def __repr__(self) -> str:
        return f"<mujoco view of {self._h!r}>"


    # ── centroidal / energy (A4 roster unification, 2026-09-09: previously
    # numpy-view-only; all three handles carry these with _convention=) ──
    def com(self, qpos):
        """CoM position (invariant) + CoM Jacobian (reframed) in the mjx frame."""
        return self._h.com(qpos, _convention="mujoco")

    def ccrba(self, qpos, qvel):
        """Centroidal momentum matrix (reframed) + momentum h (invariant), mjx frame."""
        return self._h.ccrba(qpos, qvel, _convention="mujoco")

    def energy(self, qpos, qvel, *, gravity: float = -9.81):
        """Kinetic / potential / mechanical energy (frame-invariant) from mjx inputs."""
        return self._h.energy(qpos, qvel, gravity=gravity, _convention="mujoco")

    def kinetic_energy_regressor(self, qpos, qvel):
        """Kinetic-energy regressor (frame-invariant) from mjx inputs."""
        return self._h.kinetic_energy_regressor(qpos, qvel, _convention="mujoco")

    def potential_energy_regressor(self, qpos, *, gravity: float = -9.81):
        """Potential-energy regressor (frame-invariant) from mjx inputs."""
        return self._h.potential_energy_regressor(qpos, gravity=gravity, _convention="mujoco")


class MujocoDerivativeViewMixin:
    """The jax/torch-shared derivative / kinematics / integrator / plant-cost
    methods of the ``handle.mujoco`` view (compose with :class:`MujocoViewBase`)."""

    __slots__ = ()

    # ── kinematics / regressor ────────────────────────────────────────────
    def end_effector_pose(self, qpos):
        """End-effector pose from mjx-convention qpos."""
        return self._h.end_effector_pose(qpos, _convention="mujoco")

    def end_effector_pose_gradient(self, qpos):
        """EE pose Jacobian reframed to the mjx free-joint tangent (J·G^-1)."""
        return self._h.end_effector_pose_gradient(qpos, _convention="mujoco")

    def end_effector_pose_hessian(self, qpos):
        """EE pose Hessian in the mjx convention."""
        return self._h.end_effector_pose_hessian(qpos, _convention="mujoco")

    def inverse_dynamics_regressor(self, qpos, qvel, qacc=None, *, gravity: float = -9.81):
        """Joint-torque regressor with base-linear rows in the mjx frame."""
        return self._h.inverse_dynamics_regressor(qpos, qvel, qacc, gravity=gravity, _convention="mujoco")

    # ── first / second-order derivatives ──────────────────────────────────
    def inverse_dynamics_gradient(self, qpos, qvel, qacc=None, *, gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """∂τ/∂(q,qd) in the mjx convention."""
        return self._h.inverse_dynamics_gradient(qpos, qvel, qacc, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    def forward_dynamics_gradient(self, qpos, qvel, qfrc, *, gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """∂qacc/∂(q,qd) in the mjx convention.

        On lightly loaded floating robots, float32 rounding can exceed
        the gradient error bound. See the CUDA support page's known limits.
        """
        return self._h.forward_dynamics_gradient(qpos, qvel, qfrc, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    def idsva_so(self, qpos, qvel, qacc=None, *, gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """Second-order inverse dynamics (4 tensors) in the mjx convention."""
        return self._h.idsva_so(qpos, qvel, qacc, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    def fdsva_so(self, qpos, qvel, qfrc, *, gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """Second-order forward dynamics (4 tensors) in the mjx convention.

        In float32, accumulated rounding can exceed the second derivative error bound.
        See the known limits on the CUDA support page.
        """
        return self._h.fdsva_so(qpos, qvel, qfrc, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    # ── integrator / plant ────────────────────────────────────────────────
    def integrator(self, qpos, qvel, qfrc, dt, *, integrator_type: str = "euler", gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """One integration step in the mjx convention (global-additive retract)."""
        return self._h.integrator(qpos, qvel, qfrc, dt, integrator_type=integrator_type, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    def integrator_gradient(self, qpos, qvel, qfrc, dt, *, integrator_type: str = "euler", gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """Integrator state-transition Jacobian in the mjx convention."""
        return self._h.integrator_gradient(qpos, qvel, qfrc, dt, integrator_type=integrator_type, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    def plant_step(self, x, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """Plant step x_{k+1} in the mjx convention."""
        return self._h.plant_step(x, u, dt, integrator_type=integrator_type, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    def plant_step_gradient(self, x, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """Plant-step state-transition Jacobian in the mjx convention."""
        return self._h.plant_step_gradient(x, u, dt, integrator_type=integrator_type, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    def plant_step_hessian(self, x, u, dt, *, integrator_type: str = "euler", gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """Plant-step second-order sensitivity in the mjx convention.

        In float32, accumulated rounding can exceed the second derivative error bound.
        See the known limits on the CUDA support page.
        """
        return self._h.plant_step_hessian(x, u, dt, integrator_type=integrator_type, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    def nonlinear_effects(self, qpos, qvel, *, gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com", point=None):
        """Bias force ``qfrc_bias`` in the mjx convention (inverse dynamics at zero ``qacc``)."""
        return self._h.nonlinear_effects(qpos, qvel, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, point=point, _convention="mujoco")

    # ── MuJoCo ``xfrc_applied`` adapters and derivatives in the load ───────
    def xfrc_to_link_wrench(self, qpos, xfrc, *, point=None):
        """``xfrc_applied`` rows to standard link-frame wrenches at ``qpos``."""
        return self._h.xfrc_to_link_wrench(qpos, xfrc, point=point, _convention="mujoco")

    def link_wrench_to_xfrc(self, qpos, f_ext, *, point=None):
        """Standard link-frame wrenches to ``xfrc_applied`` rows at ``qpos``."""
        return self._h.link_wrench_to_xfrc(qpos, f_ext, point=point, _convention="mujoco")

    def xfrc_gradient(self, qpos, *, point=None):
        """Derivatives of the dynamics with respect to ``xfrc_applied`` rows held fixed in the world."""
        return self._h.xfrc_gradient(qpos, point=point, _convention="mujoco")

    # ── loads of a tool and of the registered contacts ────────────────────
    def tool_fext(self, qpos, wrench, *, joint=None, offset=None):
        """World-aligned tool-tip wrench to ``xfrc_applied`` rows, ready to pass as ``f_ext=``
        to this view. For this ``qpos`` only: a gradient in ``qpos`` holds the rows fixed in the world."""
        return self._h.tool_fext(qpos, wrench, joint=joint, offset=offset, _convention="mujoco")

    def contact_fext(self, qpos, f_c):
        """World-aligned contact wrenches to ``xfrc_applied`` rows, ready to pass as ``f_ext=``
        to this view. For this ``qpos`` only: a gradient in ``qpos`` holds the rows fixed in the world."""
        return self._h.contact_fext(qpos, f_c, _convention="mujoco")

    def quadratic_state_cost(self, x, x_des, Q):
        """Quadratic state cost (value/grad/GN-hess) in the mjx convention."""
        return self._h.quadratic_state_cost(x, x_des, Q, _convention="mujoco")

    def ee_pos_cost(self, qpos, p_des, W):
        """End-effector position tracking cost in the mjx convention."""
        return self._h.ee_pos_cost(qpos, p_des, W, _convention="mujoco")

    def com_cost(self, qpos, p_des, W):
        """Center-of-mass tracking cost in the mjx convention."""
        return self._h.com_cost(qpos, p_des, W, _convention="mujoco")

    def momentum_cost(self, qpos, qvel, h_des, W):
        """Centroidal-momentum tracking cost in the mjx convention."""
        return self._h.momentum_cost(qpos, qvel, h_des, W, _convention="mujoco")


class MujocoParameterViewMixin:
    """The inertial-parameter operators of the jax and torch ``handle.mujoco``
    views. The numpy handle does not have them, so its view does not either."""

    __slots__ = ()

    def forward_dynamics_parameter_gradient(self, qpos, qvel, qfrc, *, gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com"):
        """∂qacc/∂π in the mjx convention. A load is not accepted on a floating base."""
        return self._h.forward_dynamics_parameter_gradient(qpos, qvel, qfrc, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, _convention="mujoco")

    def inverse_dynamics_wrt_params(self, qpos, qvel, params, *, gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com"):
        """Bias at zero ``qacc``, differentiable in ``params``, ``qpos`` and ``qvel``. A load is not accepted on a floating base."""
        return self._h.inverse_dynamics_wrt_params(qpos, qvel, params, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, _convention="mujoco")

    def forward_dynamics_wrt_params(self, qpos, qvel, qfrc, params, *, gravity: float = -9.81, f_ext=None, wrench_convention: str = "mujoco_world_com"):
        """qacc, differentiable in ``params``, ``qpos``, ``qvel`` and ``qfrc``. A load is not accepted on a floating base."""
        return self._h.forward_dynamics_wrt_params(qpos, qvel, qfrc, params, gravity=gravity, f_ext=f_ext, wrench_convention=wrench_convention, _convention="mujoco")


# Methods of the MuJoCo interfaces that return a state ``[q; qd]``. Every other
# output is a value or a derivative in tangent coordinates, where a spherical
# joint reads the same in both libraries (the body-frame angular velocity).
_STATE_OUTPUTS = frozenset({"integrator", "plant_step"})
# Acts on each coordinate of ``x`` separately and returns its derivatives in the
# coordinates of ``x``: it commutes with a reordering, so nothing is converted.
_COORDINATEWISE = frozenset({"quadratic_state_cost"})
# Set while a public method runs under the MuJoCo convention on this thread.
# The methods it calls on the same robot then see GRiD's order.
_BOUNDARY = threading.local()


def _reorder(value, order):
    """``value[..., order]`` for a numpy, jax or torch array, or an array-like."""
    if not hasattr(value, "shape"):
        import numpy as np
        value = np.asarray(value)
    if value.shape[-1] != len(order):
        return value          # the method reports the width error
    return value[..., order]


def _mujoco_boundary(name, fn):
    """Wrap one public method so that, under the MuJoCo convention, the
    quaternion of every spherical joint crosses the boundary in MuJoCo's order.

    The method's first argument is the configuration ``q`` or the state ``x``.
    The wrapper reorders it on entry and reorders a returned state on exit.
    A model without spherical joints takes the unwrapped path unchanged.
    """
    parameters = list(inspect.signature(fn).parameters)
    first = parameters[1]
    state = first == "x"
    returns_state = name in _STATE_OUTPUTS

    @functools.wraps(fn)
    def method(self, *args, **kwargs):
        if getattr(_BOUNDARY, "active", False):
            return fn(self, *args, **kwargs)
        if self._resolve_convention(kwargs.get("_convention")) != "mujoco":
            return fn(self, *args, **kwargs)
        orders = self._mujoco_ball_orders()
        if orders is None:
            return fn(self, *args, **kwargs)
        to_grid = orders[2 if state else 0]
        if args:
            args = (_reorder(args[0], to_grid),) + args[1:]
        elif first in kwargs:
            kwargs[first] = _reorder(kwargs[first], to_grid)
        _BOUNDARY.active = True
        try:
            result = fn(self, *args, **kwargs)
        finally:
            _BOUNDARY.active = False
        return _reorder(result, orders[3]) if returns_state else result

    method._mujoco_boundary = "x" if state else "q"
    return method


# The application point of a world-fixed load (``point=``) that is in force on
# this thread: ``(handle, table)``. A public method of the numpy handle that is
# given a point sets it for the duration of the call, so every conversion and
# every world-form kernel the method composes reads the same point, at every
# stage and in every derivative, without each helper carrying the argument.
_POINT = threading.local()


def _point_scope(name, fn):
    """Wrap one public method of the numpy handle that takes ``point``."""
    takes_selector = "wrench_convention" in inspect.signature(fn).parameters

    @functools.wraps(fn)
    def method(self, *args, **kwargs):
        point = kwargs.get("point")
        if point is None:
            return fn(self, *args, **kwargs)      # a point already in force stays in force
        if takes_selector and self._resolve_wrench_convention(
                kwargs.get("wrench_convention"), kwargs.get("_convention")) != "mujoco_world_com":
            raise ValueError(
                f"{name}: point= is the application point of a world-fixed load "
                "(wrench_convention='mujoco_world_com'); a link-frame wrench acts at the link origin.")
        previous = getattr(_POINT, "value", None)
        _POINT.value = (self, self._point_table(point))
        try:
            return fn(self, *args, **kwargs)
        finally:
            _POINT.value = previous

    return method


class ConventionMixin:
    # True on the numpy handle: its public methods scope ``point=`` (see _POINT).
    _POINT_SCOPED = False

    def __init_subclass__(cls, **kwargs):
        """Give every convention-aware public method of a handle the MuJoCo
        configuration boundary. A method qualifies when its first argument is
        ``q`` or ``x`` and it takes ``_convention`` or ``wrench_convention``:
        the same rule on the numpy, jax and torch handles."""
        super().__init_subclass__(**kwargs)
        for name, fn in list(vars(cls).items()):
            if name.startswith("_") or name in _COORDINATEWISE or not inspect.isfunction(fn):
                continue
            parameters = list(inspect.signature(fn).parameters)
            if (len(parameters) > 1 and parameters[1] in ("q", "x")
                    and ("_convention" in parameters or "wrench_convention" in parameters)):
                fn = _mujoco_boundary(name, fn)
                setattr(cls, name, fn)
            if cls._POINT_SCOPED and "point" in parameters:
                setattr(cls, name, _point_scope(name, fn))

    def _point_table(self, point):
        """A caller's application points as a ``(1 or B, 3*num_bodies)`` float64
        array: one link-frame point per project body, shared by the batch
        (``(num_bodies, 3)``, the reference's layout) or one table per sample
        (``(B, num_bodies, 3)``)."""
        import numpy as np
        nb = int(self.num_bodies)
        if hasattr(point, "detach"):
            # A PyTorch tensor: the methods composed on the host hand it over as
            # given, and a CUDA tensor refuses np.asarray with a bare TypeError.
            point = point.detach().cpu().numpy()
        table = np.asarray(point, dtype=np.float64)
        if table.shape == (nb, 3) or table.shape == (3 * nb,):
            return table.reshape(1, 3 * nb)
        if table.ndim == 3 and table.shape[1:] == (nb, 3):
            return table.reshape(table.shape[0], 3 * nb)
        if table.ndim == 2 and table.shape[1] == 3 * nb:
            return table
        raise ValueError(f"point must have shape ({nb}, 3) or (B, {nb}, 3), got {table.shape}")

    def _mujoco_ball_orders(self):
        """Index arrays that move each spherical quaternion between MuJoCo's
        ``wxyz`` and GRiD's ``xyzw``: ``(q to GRiD, q to MuJoCo, x to GRiD,
        x to MuJoCo)``, or None for a model without spherical joints. The free
        root is not included: the kernels and the host transforms of a
        floating base convert it. Read once from the model descriptor."""
        cached = getattr(self, "_mujoco_ball_cache", False)
        if cached is not False:
            return cached
        orders = None
        # Each spherical joint has one more position than velocity coordinates,
        # and so does the free root. A model with no other surplus has no ball.
        if self.num_joints - self.num_vel != int(bool(self.floating_base)):
            import numpy as np
            from .conventions import _mujoco_configuration_order
            descriptor = self.model_descriptor
            tail = descriptor["nq"] + np.arange(descriptor["nv"])
            q = [_mujoco_configuration_order(descriptor, to_mujoco=flag, base=False) for flag in (False, True)]
            orders = (q[0], q[1], np.concatenate((q[0], tail)), np.concatenate((q[1], tail)))
        self._mujoco_ball_cache = orders
        return orders

    def _resolve_convention(self, convention=None) -> str:
        """Per-call output convention: an explicit ``convention`` override (used by
        the thread-safe :py:attr:`mujoco` view) wins over the handle's mutable
        ``output_convention`` default. Validated."""
        conv = self._output_convention if convention is None else convention
        if conv not in ("pinocchio", "mujoco"):
            raise ValueError(f"convention must be 'pinocchio' or 'mujoco', got {conv!r}")
        return conv

    def _mjx_active(self, convention=None) -> bool:
        """True when the free-root transforms should run (mujoco AND a floating
        base). ``convention`` is an optional per-call override (thread-safe; the
        :py:attr:`mujoco` view passes it instead of mutating shared state).
        The quaternion order of ball joints does not depend on this flag: the
        public boundary converts it on fixed and floating bases alike
        (``_surface_common._mujoco_boundary``)."""
        return self._resolve_convention(convention) == "mujoco" and self.floating_base

    def _resolve_wrench_convention(self, wrench_convention=None, convention=None) -> str:
        """The external-force layout of this call. The MuJoCo interfaces default
        to MuJoCo's own ``xfrc_applied`` (``"mujoco_world_com"``); the standard
        interface takes link-frame wrenches only. Validated."""
        mujoco = self._resolve_convention(convention) == "mujoco"
        if wrench_convention is None:
            return "mujoco_world_com" if mujoco else "grid_link_origin"
        if wrench_convention not in WRENCH_CONVENTIONS:
            raise ValueError(
                f"wrench_convention must be one of {WRENCH_CONVENTIONS}, got {wrench_convention!r}")
        if wrench_convention == "mujoco_world_com" and not mujoco:
            raise ValueError(
                "wrench_convention='mujoco_world_com' belongs to the MuJoCo interfaces "
                "(handle.mujoco, or output_convention='mujoco'). The standard interface takes "
                "link-frame wrenches: convert once with xfrc_to_link_wrench(q, xfrc), or call "
                "the MuJoCo interface so the force stays fixed in the world.")
        return wrench_convention

    def _refuse_world_wrench(self, key: str, f_ext, wrench_convention=None, convention=None) -> None:
        """Refuse a world-fixed wrench on a method that has no world-fixed
        implementation, instead of applying it as a link-frame wrench."""
        if self._resolve_wrench_convention(wrench_convention, convention) != "mujoco_world_com":
            return
        if f_ext is None:
            return
        raise NotImplementedError(
            f"{key} does not implement wrench_convention='mujoco_world_com' (a force held fixed "
            "in the world) yet. Pass wrench_convention='grid_link_origin' to apply f_ext as a "
            "link-frame wrench held fixed in the link, which is what this method computed before "
            "the selector existed.")

    def _refuse_mjx_f_ext(self, key: str, f_ext, convention=None) -> None:
        """Refuse a caller ``f_ext`` under the ACTIVE mjx convention for every
        method whose spec row carries ``mjx_rejects_f_ext`` (the mjx kernel
        twins do not reframe external wrenches — dispatching them with f_ext
        returns silently wrong torques/Jacobians; 2026-09-09 layout audit).
        One table-driven implementation of the six-plus hand refusals."""
        if f_ext is None or not self._mjx_active(convention):
            return
        from grid_codegen.abi_specs import ABI_SPECS, MJX_F_EXT_REFUSAL
        if ABI_SPECS[key].mjx_rejects_f_ext:
            raise NotImplementedError(MJX_F_EXT_REFUSAL.format(name=key))

class BaseDelegateMixin(ConventionMixin):
    """jax/torch handle surface that pure-delegates to the underlying numpy
    ``RobotHandle`` (``self._base``): tool welding, runtime parameter tables,
    thread-count control, metadata, and the shared output-convention contract."""

    def _shape_out(self, key, raw, *, mjx: bool = False):
        """Resolve ABI widths once. Allocate a backend identity only for minv."""
        from ._out_transform import shape_out_for
        return shape_out_for(key, raw, nq=self.nq, nv=self.nv, nee=self.num_ees, nb=int(self.nb),
                             mjx=mjx, make_eye=lambda: self._inertia_eye(raw))

    # ─── metadata (delegated) ────────────────────────────────────────────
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
    def name(self) -> str:        return self._base.name
    @property
    def num_joints(self) -> int:  return self._base.num_joints
    @property
    def num_vel(self) -> int:     return self._base.num_vel
    @property
    def num_ees(self) -> int:     return self._base.num_ees
    @property
    def num_bodies(self) -> int:  return self._base.num_bodies
    @property
    def nq(self) -> int:          return self._base.num_joints
    @property
    def nv(self) -> int:          return self._base.num_vel
    @property
    def nb(self) -> int:          return self._base.num_bodies
    @property
    def floating_base(self) -> bool: return self._base.floating_base
    @property
    def planar_base(self) -> bool: return self._base.planar_base
    @property
    def max_batch(self) -> int:   return self._base.max_batch

    @property
    def model_descriptor(self):
        """Baked GRiD-native coordinate/frame metadata, independent of IO adapter."""
        return self._base.model_descriptor

    @property
    def output_convention(self) -> str:
        """Default IO convention for this handle: ``"pinocchio"`` or ``"mujoco"``.
        Settable. Under ``"mujoco"`` every configuration is in MuJoCo's order,
        ``wxyz`` for the free root and for each ball joint, as on the numpy
        handle. On a fixed base without ball joints the two conventions coincide;
        on a FLOATING base ``"mujoco"`` needs a .so built with the mjx
        kernel twins. Per-call overrides use the thread-safe ``.mujoco`` view."""
        return self._output_convention

    @output_convention.setter
    def output_convention(self, value: str) -> None:
        if value not in ("pinocchio", "mujoco"):
            raise ValueError(
                f"output_convention must be 'pinocchio' or 'mujoco'; got {value!r}")
        if (value == "mujoco" and self.floating_base
                and not getattr(self._base._runner, "has_inverse_dynamics_mujoco", False)):
            raise ValueError(
                "output_convention='mujoco' needs a floating-base .so built with "
                "the MuJoCo kernel twins. This one has none: either it was built with "
                "enable_mujoco_kernels=False (re-register with enable_mujoco_kernels=True), "
                "or the robot has a mimic joint, a skew joint axis or a ball joint, for "
                "which no twins are generated.")
        self._output_convention = value

    # ─── world-fixed MuJoCo load on the framework surfaces ────────────────
    #
    # A world-fixed load enters the dynamics through its generalized force
    # ``tau_ext(q) = G(q) xfrc`` alone: ``tau = ID - tau_ext``,
    # ``qdd = FD(q, qd, u + tau_ext)``, and a step that evaluates the dynamics
    # once is the unloaded step at the input ``u + tau_ext``. ``tau_ext`` is one
    # differentiable operator per surface (``_world_force_pin``): its value is
    # the world-form kernel ``G`` contracted with the rows on the device, its
    # cotangent in ``q`` is ``C^T ct`` (the world-form kernel ``C``, the whole
    # configuration derivative of the applied force) and its cotangent in the
    # rows is ``G^T ct``. Every value method below is that operator composed with
    # the surface's own unloaded operator, so autodiff and tracing see ordinary
    # operators and first derivatives in ``q``, ``qd``, ``u`` and the load follow.

    def _world_load(self, key: str, f_ext, wrench_convention=None, convention=None, point=None) -> bool:
        """True when the call applies a world-fixed load. Validates the selector
        and that ``point`` is given only with that layout."""
        world = self._resolve_wrench_convention(wrench_convention, convention) == "mujoco_world_com"
        if point is not None and not world:
            raise ValueError(
                f"{key}: point= is the application point of a world-fixed load "
                "(wrench_convention='mujoco_world_com'); a link-frame wrench acts at the link origin.")
        return world and f_ext is not None

    def _world_force(self, q, xfrc, point, convention):
        """``tau_ext`` of world rows in the coordinates of the call, ``(..., nv)``."""
        from ._out_transform import _concat_last
        if self._mjx_active(convention) and not getattr(self._base._runner, "has_inverse_dynamics_mujoco", False):
            raise NotImplementedError(
                "a world-fixed wrench on a floating base under the MuJoCo convention composes this "
                "surface's MuJoCo operators, which need a robot built with the MuJoCo kernel twins: "
                "re-register with enable_mujoco_kernels=True (a robot with a mimic joint, a skew "
                "joint axis or a ball joint never gets them). The numpy handle composes on the host "
                "without them.")
        rows = self._world_rows(q, xfrc)
        points = self._world_points(q, point)
        if not self._mjx_active(convention):
            return self._world_force_pin(q, rows, points)
        # Floating base in MuJoCo coordinates: the free root is [position; wxyz]
        # and a generalized force has its base-linear part in the world frame.
        # Both maps are written here in the surface's own arithmetic, so the
        # configuration cotangent of the pin operator is carried to qpos by autodiff.
        q_pin = _concat_last([q[..., :3], q[..., 4:7], q[..., 3:4], q[..., 7:]])
        tau = self._world_force_pin(q_pin, rows, points)
        quat = q_pin[..., 3:7]
        unit = quat / (quat * quat).sum(-1, keepdims=True) ** 0.5
        x, y, z, w = (unit[..., i:i + 1] for i in range(4))
        t0, t1, t2 = (tau[..., i:i + 1] for i in range(3))
        linear = _concat_last([
            (1 - 2 * (y*y + z*z))*t0 + 2*(x*y - z*w)*t1 + 2*(x*z + y*w)*t2,
            2*(x*y + z*w)*t0 + (1 - 2 * (x*x + z*z))*t1 + 2*(y*z - x*w)*t2,
            2*(x*z - y*w)*t0 + 2*(y*z + x*w)*t1 + (1 - 2 * (x*x + y*y))*t2,
        ])
        return _concat_last([linear, tau[..., 3:]])

    def _world_control(self, key, q, u):
        # Adding the generalized load would silently broadcast a single row or joint.
        u = self._surface_array(u, q)
        expected = (*q.shape[:-1], self.num_vel)
        if u.shape != expected:
            raise ValueError(f"{key}: u must have shape {expected}, got {tuple(u.shape)}")
        return u

    def _world_value(self, key, args, gravity, xfrc, point, convention):
        """A value method under a world-fixed load: the unloaded operator of this
        surface and ``tau_ext``. Inverse dynamics and the bias subtract it; forward
        dynamics take it as a joint force."""
        convention = self._resolve_convention(convention)
        q = self._world_q(args[0])
        method = getattr(self, key)
        if key in ("inverse_dynamics", "nonlinear_effects"):
            force = self._world_force(q, xfrc, point, convention)
            return method(*args, gravity=gravity, _convention=convention) - force
        u = self._world_control(key, q, args[2])
        force = self._world_force(q, xfrc, point, convention)
        return method(args[0], args[1], u + force, gravity=gravity, _convention=convention)

    def _world_step(self, key, q, qd, u, dt, integrator_type, gravity, xfrc, point, convention):
        """One step under a world-fixed load. A scheme that evaluates the dynamics
        once is the unloaded step at ``u + tau_ext(q)``; a multistage scheme converts
        the load at every stage (the stage-wise kernel, or the stage recurrence
        composed from this surface's operators)."""
        from grid_codegen.algorithms._integrator_gradient import _INTEGRATOR_BUTCHER
        from ._handle import _integrator_code
        convention = self._resolve_convention(convention)
        name = str(integrator_type).lower()
        _integrator_code(name)
        if self._mjx_active(convention) and name not in ("euler", "semi_implicit_euler"):
            raise NotImplementedError(
                f"{key} under the MuJoCo convention on a floating base supports integrator_type "
                f"'euler' and 'semi_implicit_euler' only; got {name!r}.")
        q = self._world_q(q)
        qd, u = self._surface_array(qd, q), self._world_control(key, q, u)
        if name.upper() not in _INTEGRATOR_BUTCHER:
            force = self._world_force(q, xfrc, point, convention)
            return self.integrator(q, qd, u + force, dt, integrator_type=name, gravity=gravity, _convention=convention)
        return self._world_step_multistage(key, q, qd, u, dt, name, gravity, self._world_rows(q, xfrc),
                                           self._world_points(q, point))

    def _world_step_composed(self, key, q, qd, u, dt, name, gravity, rows, points, *, force=None):
        """The stage recurrence of a multistage scheme on scalar joints, with the
        load converted at every stage configuration: the generated kernel's Butcher
        table applied to this surface's forward dynamics and ``tau_ext``. Ordinary
        operators throughout, so it is traceable and differentiable. ``force``
        replaces the applied-force operator ``(q, rows, points) -> tau_ext``
        (the backward of a stamped step passes one whose kernels check its stamp)."""
        from grid_codegen.algorithms._integrator_gradient import _INTEGRATOR_BUTCHER
        from ._out_transform import _concat_last
        if self.num_joints != self.num_vel:
            raise NotImplementedError(
                f"{key} with integrator_type={name!r} under a world-fixed load is not differentiable "
                "and takes no point= on a robot with spherical joints (multistage step derivatives are "
                "generated for scalar joints only, as on the numpy handle). Use euler, "
                "semi_implicit_euler or constant_acceleration.")
        _, c_list, b_list = _INTEGRATOR_BUTCHER[name.upper()]
        force = force or self._world_force_pin
        dt = float(dt)
        vel, acc = [], []
        for stage in range(len(b_list)):
            q_s, v_s = q, qd
            if stage:
                c = c_list[stage - 1] * dt
                q_s, v_s = q + c * vel[stage - 1], qd + c * acc[stage - 1]
            vel.append(v_s)
            acc.append(self.forward_dynamics(q_s, v_s, u + force(q_s, rows, points),
                                             gravity=gravity, _convention="pinocchio"))
        q_new, v_new = q, qd
        for b, v_s, a_s in zip(b_list, vel, acc):
            if b:
                q_new, v_new = q_new + (dt * b) * v_s, v_new + (dt * b) * a_s
        return _concat_last([q_new, v_new])

    def _link_force_jacobian(self, key, q, integrator_code=None, *, stamp=None):
        """``J(q)^T`` as ``(..., nv, 6*num_bodies)``: column ``6*i + r`` is the
        generalized force of a unit link-frame load on component ``r`` of body
        ``i`` (``[angular; linear]`` in the link frame, at the link origin). A
        cotangent contracted with it is the link-frame spatial velocity of every
        body, which is the load cotangent of every operator the load enters
        through its generalized force (``_vjp_common.vjp_backward``, role
        ``"load"``). Composed on the device from the world-form kernels: ``G`` at
        the link origins pairs with the world velocity of each origin and the world
        angular velocity, and three conversions of unit world forces give every
        body rotation (the force part of a converted row is ``R^T`` times the
        row's force part). ``stamp`` is the model-version stamp of the forward
        whose backward asks for this: every kernel launched here checks it and
        refuses a model that changed since."""
        import numpy as np
        from ._out_transform import _concat_last
        if integrator_code is not None and integrator_code not in (0, 1, 5):
            raise NotImplementedError(
                f"{key}: a multistage integrator_type is not differentiated with respect to a link-frame "
                "f_ext, because the load acts again at every stage configuration. Use euler, "
                "semi_implicit_euler or constant_acceleration, or pass the load as world-fixed rows on "
                "the MuJoCo interface (wrench_convention='mujoco_world_com'), whose multistage step is "
                "differentiable on scalar joints.")
        nb = int(self.num_bodies)
        try:
            # (..., nv, 6*nb): per body [force at the link origin; torque], world-aligned
            world = self._world_form("world_wrench_jacobian", q, None, self._world_points(q, np.zeros((nb, 3))),
                                     stamp=stamp)
            # column k of R_i^T for every body i, as (..., 3*nb)
            axes = [self._world_convert(q, self._world_rows(q, np.tile(np.eye(6)[k], nb)), stamp=stamp)
                    [..., np.arange(6 * nb).reshape(nb, 6)[:, 3:].ravel()] for k in range(3)]
        except NotImplementedError as exc:
            raise NotImplementedError(
                f"{key}: the cotangent of a link-frame f_ext is built from the world-form kernels "
                "(world_wrench_jacobian, xfrc_to_link_wrench), which are not in this robot's library. "
                "They are generated with 'inverse_dynamics' for a robot without polynomial joint "
                "coupling: add 'inverse_dynamics' to algorithm_list in register_robot() and rebuild "
                "with force_rebuild=True.") from exc
        columns = []
        for body in range(nb):
            force = world[..., 6 * body:6 * body + 3]          # (..., nv, 3), world components
            torque = world[..., 6 * body + 3:6 * body + 6]
            for part in (torque, force):                       # link layout: [angular; linear]
                for r in range(3):
                    # component r in the link frame: sum_k R^T[r, k] part_k
                    columns.append(sum(axes[k][..., None, 3 * body + r:3 * body + r + 1] * part[..., k:k + 1]
                                       for k in range(3)))
        return _concat_last(columns)

    def _world_delegate(self, key, arrays, f_ext, call, *, point=None):
        """A derivative method under a world-fixed load. The numpy handle composes
        these on the host from several kernels, and this surface runs that same
        composition on concrete arrays: ``_concrete`` raises, naming the method, for
        a traced or gradient-carrying input instead of returning a constant."""
        concrete = self._concrete(key, *arrays, f_ext, point=point)
        result = call(*concrete[:-1], concrete[-1])
        like = arrays[0]
        if isinstance(result, dict):
            return {name: self._host_result(value, like) for name, value in result.items()}
        if isinstance(result, tuple):
            return type(result)(*(self._host_result(value, like) for value in result))
        return self._host_result(result, like)

    def _parameter_gradient_mujoco(self, q, qd, u, gravity, convention):
        """``d qacc / d pi`` in MuJoCo coordinates on a floating base:
        ``-Minv Y(qpos, qvel, qacc)``, with ``qacc`` the forward dynamics of the
        call. The parameter gradient has no MuJoCo kernel of its own; the three
        factors are this surface's operators that already work in MuJoCo
        coordinates, so no second conversion is written here. Multiply and sum,
        not a matrix product (see ``_vjp_common._contract``)."""
        qacc = self.forward_dynamics(q, qd, u, gravity=gravity, _convention=convention)
        regressor = self.inverse_dynamics_regressor(q, qd, qacc, gravity=gravity, _convention=convention)
        minv = self.minv(q, _convention=convention)
        return -(minv[..., :, :, None] * regressor[..., None, :, :]).sum(-2)

    def _host_rows(self, key, q):
        """``q`` of a method composed on the host, as rows for the numpy handle: one
        batch ``(B, nq)``, or one sample ``(nq,)``. Any further leading axis would
        be folded into the batch and come back in a result of another shape."""
        nq = self.num_joints
        if q.ndim not in (1, 2) or q.shape[-1] != nq:
            raise ValueError(f"{key}: q must have shape (B, {nq}) or ({nq},), got {q.shape}")
        return q[None, :] if q.ndim == 1 else q

    def _point_arm(self, points):
        """``point - baked point`` per body, for the conversion's exact correction."""
        return points - self._surface_array(self._base.xfrc_points.reshape(-1), points)

    def xfrc_to_link_wrench(self, q, xfrc, *, point=None, _convention=None):
        """MuJoCo ``xfrc_applied`` rows to standard link-frame wrenches at ``q``,
        ``(B, num_bodies, 6)``, on the device (usable under tracing; the result is
        not differentiated). ``q`` follows this handle's convention and ``point``
        replaces the baked centres of mass, as on the numpy handle.
        See :py:meth:`grid_rbd.RobotHandle.xfrc_to_link_wrench`."""
        from ._out_transform import _concat_last
        q = self._world_q(q)
        if self._mjx_active(_convention):
            q = _concat_last([q[..., :3], q[..., 4:7], q[..., 3:4], q[..., 7:]])
        link = self._world_convert(q, self._world_rows(q, xfrc))
        points = self._world_points(q, point)
        nb = self.num_bodies
        link = link.reshape(*link.shape[:-1], nb, 6)
        if points is None:
            return link
        arm = self._point_arm(points).reshape(*link.shape[:-2], nb, 3)
        a0, a1, a2 = (arm[..., i:i + 1] for i in range(3))
        f0, f1, f2 = (link[..., i:i + 1] for i in range(3, 6))
        moved = _concat_last([a1*f2 - a2*f1, a2*f0 - a0*f2, a0*f1 - a1*f0])
        return _concat_last([link[..., :3] + moved, link[..., 3:]])

    def _world_map(self, name, q, xfrc, point, convention):
        if self._mjx_active(convention):
            raise NotImplementedError(f"{name} is not available in MuJoCo coordinates on a floating base.")
        q = self._world_q(q)
        rows = None if xfrc is None else self._world_rows(q, xfrc)
        return self._world_form(name, q, rows, self._world_points(q, point))

    def world_wrench_jacobian(self, q, *, point=None, _convention=None):
        """``G`` with ``tau_ext = G xfrc``, ``(B, NV, 6*num_bodies)``, on the device.
        See :py:meth:`grid_rbd.RobotHandle.world_wrench_jacobian`."""
        return self._world_map("world_wrench_jacobian", q, None, point, _convention)

    def world_wrench_gradient(self, q, xfrc, *, point=None, _convention=None):
        """``C = d tau_ext / dq`` of world-fixed rows, ``(B, NV, NV)``, on the device.
        See :py:meth:`grid_rbd.RobotHandle.world_wrench_gradient`."""
        return self._world_map("world_wrench_gradient", q, xfrc, point, _convention)

    def world_wrench_hessian(self, q, xfrc, *, point=None, _convention=None):
        """``H = d C / dq`` of world-fixed rows, ``(B, NV, NV, NV)``, on the device.
        See :py:meth:`grid_rbd.RobotHandle.world_wrench_hessian`."""
        return self._world_map("world_wrench_hessian", q, xfrc, point, _convention)

    def link_wrench_to_xfrc(self, q, f_ext, *, point=None, _convention=None):
        """Inverse of :py:meth:`xfrc_to_link_wrench` at ``q``. Runs on the host through
        the numpy handle, on concrete arrays.
        See :py:meth:`grid_rbd.RobotHandle.link_wrench_to_xfrc`."""
        convention = self._resolve_convention(_convention)
        return self._world_delegate("link_wrench_to_xfrc", (q,), f_ext, lambda q_, f_: self._base.link_wrench_to_xfrc(
            self._host_rows("link_wrench_to_xfrc", q_), f_, point=point, _convention=convention), point=point)

    def f_ext_gradient(self, q, *, _convention=None):
        """Derivatives of the dynamics with respect to the link-frame external force,
        including the mixed block ``dqdd_dfext_dq``. Runs on the host through the numpy
        handle, on concrete arrays. See :py:meth:`grid_rbd.RobotHandle.f_ext_gradient`."""
        convention = self._resolve_convention(_convention)
        return self._world_delegate("f_ext_gradient", (q,), None, lambda q_, _f: self._base.f_ext_gradient(
            self._host_rows("f_ext_gradient", q_), _convention=convention))

    def xfrc_gradient(self, q, *, point=None, _convention=None):
        """Derivatives of the dynamics with respect to a world-fixed MuJoCo wrench,
        including the mixed block ``dqdd_dxfrc_dq``. Runs on the host through the numpy
        handle, on concrete arrays. See :py:meth:`grid_rbd.RobotHandle.xfrc_gradient`."""
        convention = self._resolve_convention(_convention)
        return self._world_delegate("xfrc_gradient", (q,), None, lambda q_, _f: self._base.xfrc_gradient(
            self._host_rows("xfrc_gradient", q_), point=point, _convention=convention), point=point)

    def _plant_step_hessian(self, x, u, dt, integrator_type, gravity, f_ext, wrench_convention, point, _convention):
        """``plant_step_hessian`` of the jax and torch handles: the numpy handle's
        result on concrete arrays, with or without a load."""
        self._world_load("plant_step_hessian", f_ext, wrench_convention, _convention, point)
        convention = self._resolve_convention(_convention)
        return self._world_delegate("plant_step_hessian", (x, u), f_ext, lambda x_, u_, f_: self._base.plant_step_hessian(
            x_, u_, dt, integrator_type=integrator_type, gravity=gravity, f_ext=f_,
            wrench_convention=wrench_convention, point=point, _convention=convention))

    @property
    def xfrc_points(self):
        """Baked application point of an ``xfrc`` row on each project body (numpy,
        ``(num_bodies, 3)``). See :py:attr:`grid_rbd.RobotHandle.xfrc_points`."""
        return self._base.xfrc_points

    def project_body_names(self):
        """Link name of each project body. See :py:meth:`grid_rbd.RobotHandle.project_body_names`."""
        return self._base.project_body_names()

    def xfrc_from_mujoco(self, mujoco_body_names, xfrc_applied):
        """Rows of a raw ``data.xfrc_applied`` reordered to project bodies (numpy).
        See :py:meth:`grid_rbd.RobotHandle.xfrc_from_mujoco`."""
        return self._base.xfrc_from_mujoco(mujoco_body_names, xfrc_applied)

    def xfrc_to_mujoco(self, mujoco_body_names, xfrc):
        """Inverse of :py:meth:`xfrc_from_mujoco` (numpy).
        See :py:meth:`grid_rbd.RobotHandle.xfrc_to_mujoco`."""
        return self._base.xfrc_to_mujoco(mujoco_body_names, xfrc)

    def attach_tool(self, joint, *, mass, com=(0.0, 0.0, 0.0), inertia=None,
                    tip_transform=None):
        """Weld a rigid tool/payload at runtime (no recompile). Delegates to the base
        handle: composes the payload inertia into ``joint``'s child link and stores an
        optional SE(3) ``tip_transform``. See :py:meth:`grid_rbd.RobotHandle.attach_tool`.
        The inertia change is seen by every surface (numpy/jax/torch share the .so); for
        the tool-tip frame, pass ``ee_offsets=[tip_transform]`` to
        :py:meth:`end_effector_pose_runtime` (or use the numpy handle's stateful default)."""
        return self._base.attach_tool(joint, mass=mass, com=com, inertia=inertia,
                                      tip_transform=tip_transform)

    def detach_tool(self):
        """Remove the attached tool (restore baked inertia). See
        :py:meth:`grid_rbd.RobotHandle.detach_tool`."""
        self._base.detach_tool()

    @property
    def tool(self):
        """The currently attached tool dict or ``None``."""
        return self._base.tool

    def tool_fext(self, q, wrench, *, joint=None, offset=None, _convention=None):
        """World-aligned tool-tip wrench -> ``f_ext`` rows ``(B, 6*num_bodies)``,
        ready to pass as ``f_ext=`` to the dynamics of this handle in its
        convention: link-frame wrenches in the standard one, MuJoCo
        ``xfrc_applied`` rows under ``output_convention="mujoco"``. ``q`` follows
        this handle's convention. The rows are for this ``q`` only: a gradient in
        ``q`` holds them fixed, in the link in the standard convention and in the
        world in the MuJoCo one, so the two conventions agree on values and not on
        gradients in ``q``. Delegates to the base handle (returns a numpy array).
        See :py:meth:`grid_rbd.RobotHandle.tool_fext`."""
        return self._base.tool_fext(q, wrench, joint=joint, offset=offset,
                                    _convention=self._resolve_convention(_convention))

    @property
    def contact_frames(self):
        """The registered contact frames ``[{name, jid, offset}]`` or ``None``."""
        return self._base.contact_frames

    def contact_fext(self, q, f_c, *, _convention=None):
        """Per-registered-contact-frame world-aligned wrenches -> ``f_ext`` rows
        ``(B, 6*num_bodies)``, ready to pass as ``f_ext=`` to the dynamics of this
        handle in its convention: link-frame wrenches in the standard one, MuJoCo
        ``xfrc_applied`` rows under ``output_convention="mujoco"``. ``q`` follows
        this handle's convention. The rows are for this ``q`` only: a gradient in
        ``q`` holds them fixed, in the link in the standard convention and in the
        world in the MuJoCo one, so the two conventions agree on values and not on
        gradients in ``q``. Delegates to the base handle (returns a numpy array).
        See :py:meth:`grid_rbd.RobotHandle.contact_fext`."""
        return self._base.contact_fext(q, f_c, _convention=self._resolve_convention(_convention))

    def close(self) -> None:
        """Release the underlying .so handle (delegates to the base RobotHandle).
        Idempotent. Process-global backend registrations (JAX FFI targets / the
        torch op library) are unaffected."""
        self._base.close()

    @property
    def dtype(self) -> str:
        """Compute precision of the underlying .so (``"float32"`` / ``"float64"``).
        Arrays/tensors passed to the methods follow this dtype (jax fp64 needs
        x64 mode; the torch ops check it)."""
        return self._base.dtype

    def kernel_max_threads(self, algo: str) -> int:
        """Real compiled ``__launch_bounds__`` ceiling of the baked kernel for the
        short autotune key (``id``, ``fd``, ``minv``, ``id_du``, ``ee_pose``, …) —
        ``cudaFuncGetAttributes().maxThreadsPerBlock`` at the kernel's baked
        ``launch_cfg<ALGO>::TIER``. Returns ``-1`` when the key is unknown/not-built
        (the FFI autotune then infers the tier from the swept ceiling)."""
        return self._base.kernel_max_threads(algo)

    @property
    def inertia_params(self):
        """The BAKED 10-param-per-body inertia table, shape ``(num_bodies, 10)``
        (``[m, h(3), I_O(6)]`` per body). Fetch, mutate, and pass to
        :py:meth:`set_inertia_params`. Only on a ``runtime_inertia`` build."""
        return self._base.inertia_params

    @property
    def joint_damping(self):
        """Baked per-v-slot viscous damping (length nv). Only on a
        ``runtime_joint_dynamics`` build."""
        return self._base.joint_damping

    @property
    def armature(self):
        """Read a copy of this context's current armature (length nv,
        reduced coordinates). Runtime-table inspection may synchronize."""
        return self._base.armature

    @property
    def initial_armature(self):
        return self._base.initial_armature

    @property
    def armature_slots(self):
        return self._base.armature_slots

    @property
    def armature_units(self):
        return self._base.armature_units

    @property
    def num_armature_params(self):
        return self._base.num_armature_params

    @property
    def assume_unit_quaternions(self) -> bool:
        """True if registered with ``assume_unit_quaternions=True``."""
        return self._base.assume_unit_quaternions

    @property
    def runtime_armature(self) -> bool:
        """True if registered with ``runtime_armature=True`` (mutable rotor-armature
        table + :py:meth:`set_armature`). The backend kernels read the same
        device-resident table, so a poke through any surface is seen here."""
        return self._base.runtime_armature

    def set_armature(self, values) -> None:
        """Install a rotor armature at runtime (no recompile): finite, nonnegative,
        length nv, reduced coordinates, zero on floating-root and spherical slots. Only on a
        ``runtime_armature`` build."""
        self._base.set_armature(values)

    @property
    def joint_friction(self):
        """Baked per-v-slot Coulomb friction (length nv). Only on a
        ``runtime_joint_dynamics`` build."""
        return self._base.joint_friction

    @property
    def friction_model(self) -> str:
        """``"sign"`` or ``"tanh"``: the Coulomb friction shape of a
        ``use_joint_dynamics`` build."""
        return self._base.friction_model

    @property
    def joint_friction_width(self):
        """Baked per-v-slot tanh friction width (length nv). Only on a
        ``runtime_joint_dynamics`` build with ``friction_model="tanh"``."""
        return self._base.joint_friction_width

    @property
    def max_perf_level_threads(self) -> int:
        """Codegen-time thread-count hint (DOF-aware, warp-rounded); the default
        per-block thread count for kernel launches."""
        return self._base.max_perf_level_threads

    @property
    def runtime_inertia(self) -> bool:
        """True if this robot was registered with ``runtime_inertia=True`` (the
        .so carries a mutable inertia table + :py:meth:`set_inertia_params`)."""
        return self._base.runtime_inertia

    @property
    def runtime_joint_dynamics(self) -> bool:
        """True if registered with ``runtime_joint_dynamics=True`` (mutable
        damping/friction table + :py:meth:`set_joint_dynamics`). The backend kernels read
        the same device-resident table, so a poke through any surface is seen here."""
        return self._base.runtime_joint_dynamics

    @property
    def runtime_transform(self) -> bool:
        """True if registered with ``runtime_transform=True`` (mutable joint-origin
        table + :py:meth:`set_transform_params`). The backend kernels read the same
        device-resident table, so a poke through any surface is seen here."""
        return self._base.runtime_transform

    def set_inertia_params(self, params) -> None:
        """Update the device-resident inertia table at runtime (no recompile).
        ``params`` is the ``(num_bodies, 10)`` (or flat ``10*num_bodies``) table in
        the same basis as :py:attr:`inertia_params`. Only valid on a robot
        registered with ``runtime_inertia=True``."""
        self._base.set_inertia_params(params)

    def set_joint_dynamics(self, damping=None, friction=None, friction_width=None) -> None:
        """Update the device-resident damping/friction table at runtime (no
        recompile). ``damping``/``friction``/``friction_width`` are length-nv
        (v-slot indexed). Each omitted argument resets to its build value.
        Requires ``runtime_joint_dynamics``. Only ``friction_model="tanh"``
        accepts ``friction_width``."""
        self._base.set_joint_dynamics(damping=damping, friction=friction,
                                      friction_width=friction_width)

    def set_threads_per_block(self, n: int) -> None:
        """Force a single global per-block thread count for all subsequent kernel
        launches issued through the underlying .so. By default each algorithm uses
        its own autotuned per-algo thread count; ``n >= 1`` overrides that."""
        self._base.set_threads_per_block(n)

    def set_transform_params(self, params) -> None:
        """Update the device-resident joint-origin table at runtime (no recompile).
        ``params`` is the ``(num_joints, 6)`` (or flat ``6*num_joints``) table in the
        same basis as :py:attr:`transform_params`. Only valid on a robot registered
        with ``runtime_transform=True``."""
        self._base.set_transform_params(params)

    @property
    def threads_per_block(self) -> int:
        """Active global threads-per-block override (``-1`` = per-algo autotuned
        default baked into ``grid.cuh``; ``>= 1`` = a forced global override)."""
        return self._base.threads_per_block

    @property
    def transform_params(self):
        """The BAKED per-joint origin table, shape ``(num_joints, 6)``
        (``[x, y, z, r, p, y]`` per joint). Fetch, mutate, and pass to
        :py:meth:`set_transform_params`. Only on a ``runtime_transform`` build."""
        return self._base.transform_params

    # ── parity trio (N2.6, 2026-09-08): URDF-limit metadata + launch-config
    # overlays, forwarded so jax/torch handles match the numpy surface. ──

    @property
    def joint_pos_limits(self):
        """Per-joint position limits ``[lower, upper]`` (index == joint id) from
        the URDF; ``None`` where unspecified. Metadata only."""
        return self._base.joint_pos_limits

    @property
    def joint_vel_limits(self):
        """Per-joint velocity limits (index == joint id) from the URDF;
        ``None`` where unspecified. Metadata only."""
        return self._base.joint_vel_limits

    @property
    def joint_effort_limits(self):
        """Per-joint effort (torque) limits (index == joint id) from the URDF;
        ``None`` where unspecified. Metadata only."""
        return self._base.joint_effort_limits

    def apply_profile_overlay(self, profile: str) -> int:
        """Apply the tuned per-algo threads/tier overlay block ``profile`` from
        ``grid_assets/launch_configs/<robot>/<gpu>.json`` to the shared underlying
        ``.so`` (all surfaces over it see the change). Returns the number of
        algos overlaid (0 = no config for this robot/GPU/profile)."""
        return self._base.apply_profile_overlay(profile)

    def apply_batch_overlay(self, profile: str = "ffi") -> int:
        """Apply the tuned small-batch switch table (threshold → n_small
        threads per algo) for ``profile`` to the shared underlying ``.so``.
        Returns the number of algos configured."""
        return self._base.apply_batch_overlay(profile)


# ── Deliberate backend asymmetries (documented, not bugs — N2.6) ─────────────
# The jax/torch surfaces deliberately DO NOT mirror these numpy-handle members:
#
#   member                  where       why it stays single-surface
#   ----------------------  ----------  ------------------------------------------
#   fk_batched              numpy only  G2 batched FK helper for host-side IK
#                                       seeding; rc=3 on floating/mimic. Framework
#                                       users differentiate ee_pose instead.
#   plant_step_hessian      numpy       computed by the numpy handle; jax/torch run
#                           (delegated) it there on concrete arrays (no vjp story).
#   *_wrt_params            jax+torch   regressor-basis parameter gradients exist
#                                       to be DIFFERENTIATED (custom_vjp/autograd
#                                       sysID ops); numpy exposes the regressor
#                                       itself (inverse_dynamics_regressor).
#   capture()               torch only  CUDA-graph capture is a torch-runtime
#                                       feature (stream capture of the op chain).
#   vjp/autograd wiring     jax/torch   custom_vjp / autograd.Function only mean
#                                       something on a framework surface.
