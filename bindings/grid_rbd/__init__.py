"""grid-rbd — GPU-accelerated rigid body dynamics with a register-then-run UX.

Two-tier user model:

  # One-time per (robot, options, GRiD version, CUDA arch):
  handle = grid_rbd.register_robot(name="iiwa14", urdf_path="iiwa.urdf")

  # Many times after, fast:
  qdd = handle.forward_dynamics(q, qd, u)   # (B, NJ) → (B, NJ)

Registration parses the URDF, generates a per-robot grid.cuh via GRiDCodeGenerator,
compiles a small .so wrapping the generated kernels, and caches the .so under
~/.cache/grid-rbd/. Subsequent registrations of the same robot reuse the cache.

The handle is what you call algorithm methods on. All methods take and return
2D arrays where axis 0 is the batch dimension; batch=1 is fine for single-call
use.
"""
from __future__ import annotations

from ._cache_events import record_cache_event

import hashlib
import logging
import os
import time
import uuid
import warnings
from pathlib import Path
from typing import Any, Iterable

from . import _cache
from ._cache import (
    has_quaternion_coordinates,
    build_identity,
    compute_cache_key,
    compute_content_key,
    overlap_content_key,
    default_cache_dir,
    detect_cuda_arch,
    _untracked_compiler_environment,
    keymap_lookup,
    keymap_record,
    load_incompat_reasons,
    list_registered as _list_registered,
    manifest_lookup,
    manifest_register,
    _sweep_dead_staging_dirs,
    read_build_inputs,
    stale_hit_reasons,
    store_dir,
    write_build_inputs,
)
from ._compile import compile_sources, generate_sources
from ._store import entry_metadata, publish_entry, staging_dir
from ._handle import RobotHandle, SecondOrderID, SecondOrderFD
from ._model import describe_model

_log = logging.getLogger("grid_rbd")


# Single-source the version from the installed distribution metadata so it can
# never drift from pyproject. Falls back to "unknown" when running from an
# uninstalled tree (e.g. a bare source checkout with no editable install).
try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("grid-rbd")
    del _pkg_version
except Exception:  # pragma: no cover - only hit when not installed
    __version__ = "unknown"


class StaleRobotError(RuntimeError):
    """Raised by get_robot() when the manifest names a build this grid_rbd
    cannot soundly load (built from another wrapper / framework ABI / GPU
    arch, or before the build-identity record existed). The fix is a
    rebuild through register_robot / precompile — byte-identical sources
    re-hit the content store without nvcc."""

    def __init__(self, name: str, reasons: list[str]):
        self.reasons = list(reasons)
        super().__init__(
            f"The cached build of robot {name!r} was made by a different grid_rbd "
            f"setup and cannot be loaded here: {'; '.join(reasons)}. Rebuild it with "
            f"grid_rbd.register_robot(name={name!r}, urdf_path=...) or "
            f"grid_rbd.precompile(...); unchanged sources reuse the cached objects, "
            f"so the rebuild is usually quick."
        )


class RobotNotRegisteredError(KeyError):
    """Raised by get_robot() when no robot under that name has been registered."""

    def __init__(self, name: str):
        super().__init__(
            f"No robot registered under name {name!r}. Call "
            f"grid_rbd.register_robot(name={name!r}, urdf_path=...) first, or "
            f"grid_rbd.get_robot({name!r}, urdf_path=...) to compile it on this miss, or "
            f"grid_rbd.load_robot(urdf_path) for a no-name, compile-on-first-use handle."
        )
        self.name = name


# Robots we've already warned about lacking an FFI-autotune entry — keyed on
# (launch_config_robot, floating_base) so the no-autotune warning fires at most
# once per robot/base per process, not once per register_robot/load_robot call.
_FFI_AUTOTUNE_WARNED: set[tuple[str, bool]] = set()

# The fp64 tier (dtype="float64") is an alpha feature (user decision 2026-10-15):
# kept in full, computed in double end to end, but outside the signed receipt
# and not guaranteed to build or fit on every robot. register_robot / precompile
# warn once per process when it is selected.
_FP64_ALPHA_WARNED = False


def _warn_fp64_alpha() -> None:
    """Emit the fp64 alpha-tier warning once per process (register_robot or
    precompile called with dtype="float64"). See the precision paragraph of
    :py:func:`register_robot`."""
    global _FP64_ALPHA_WARNED
    if _FP64_ALPHA_WARNED:
        return
    _FP64_ALPHA_WARNED = True
    warnings.warn(
        "grid_rbd: dtype='float64' selects the fp64 tier, an alpha feature. It is "
        "computed in double end to end but is not validated by the signed receipt "
        "and is not guaranteed to build or fit on every robot; run `make test-fp64` "
        "for its test lane. The validated path is fp32 (dtype='float32', the default).",
        UserWarning,
        stacklevel=3,
    )


def _warn_if_no_ffi_autotune(robot_ident: str, floating_base: bool) -> None:
    """Emit a one-time-per-(robot,base) warning when a robot resolves to NO
    FFI-autotuned launch_config and will fall back to a conservative bake.

    The jax/torch FFI launch path is acutely sensitive to the per-block thread
    count: without a baked per-algo ``ffi_bases`` entry the robot lands on the
    conservative (TIER_SHARED, MAX_PERF_LEVEL_THREADS) default, which can be
    100-150x off the fast regime ([[project_grid_jax_ffi_thread_pathology]]).
    Mirrors the resolve in :py:func:`register_robot` (``profile="ffi"``); a no-op
    (no warning) whenever an entry exists or the config can't be resolved at all
    (no codegen package → nothing to warn about). Best-effort: never raises."""
    key = (str(robot_ident), bool(floating_base))
    if key in _FFI_AUTOTUNE_WARNED:
        return
    try:
        from grid_codegen.GRiDCodeGenerator import load_launch_config
    except Exception:
        return  # no codegen package (sdist install) → can't assess; stay silent
    try:
        lc = load_launch_config(robot_ident, bool(floating_base), profile="ffi")
    except Exception:
        return
    if lc:
        return  # has an FFI-autotuned config → fast regime, nothing to warn about
    _FFI_AUTOTUNE_WARNED.add(key)
    warnings.warn(
        f"grid_rbd: no FFI-autotuned thread config for {robot_ident!r} "
        f"(floating_base={bool(floating_base)}); using a conservative thread "
        f"bake. The jax/torch FFI launch path may run far below peak throughput. "
        f"Run `python test/benchmarks/autotune_ffi.py --robot {robot_ident} "
        f"--base {'floating' if floating_base else 'fixed'}` to tune it, or set "
        f"handle.set_threads_per_block(n) explicitly.",
        stacklevel=3,
    )


# ─── public API ──────────────────────────────────────────────────────────────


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
    backend: str = "numpy",
    dtype: str = "float32",
    runtime_inertia: bool = False,
    runtime_transform: bool = False,
    runtime_joint_dynamics: bool = False,
    runtime_armature: bool = False,
    use_joint_dynamics: bool = False,
    armature=None,
    friction_model: str = "sign",
    friction_width=None,
    enable_tool: bool = False,
    contact_frames: list[str] | tuple[str, ...] | None = None,
    cost_frames: list[str] | tuple[str, ...] | None = None,
    output_convention: str = "pinocchio",
    collision: bool = False,
    collision_res: float = 0.05,
    exclude_always_overlapping: bool = False,
    overlap_named_poses=None, overlap_margin_m: float | None = None,
    algorithm_list: list[str] | tuple[str, ...] | str | None = None,
    enable_mujoco_kernels: bool = True,
    assume_unit_quaternions: bool = False,
    _profile_overlay: str | None = "pybind",
) -> RobotHandle:
    """Register a robot for fast subsequent calls.

    Generates grid.cuh from the URDF, compiles a per-robot .so, and caches
    it under cache_dir (default ~/.cache/grid-rbd/). Idempotent: if a cache
    entry matching (urdf, options, grid_rbd version, cuda_arch) already
    exists, the existing .so is reused — no recompile.

    ``collision=True`` bakes the URDF's collision spheres at ``collision_res`` metres.
    ``exclude_always_overlapping=True`` also enables that cover and removes fine
    pairs that overlap in every generation sample. The sampled poses and the
    excluded pairs are recorded in the entry metadata.

    Precision. The validated path is fp32: the ``.so`` computes in float on
    the GPU, wrapper inputs of any float dtype are cast to float32 and outputs
    are float32. ``dtype="float64"`` selects
    the fp64 tier, an alpha feature: it builds a separate ``.so``
    (``-DGRID_WRAPPER_T_DOUBLE`` plus the codegen knob that re-derives the
    shared-memory spill tiers for 8-byte values) whose handle takes and returns
    float64 arrays computed end to end in double on the numpy, jax and torch
    backends (framework arrays must then be float64). The fp64 tier is not
    validated by the signed receipt (its tests run in a separate lane,
    ``make test-fp64``) and is not guaranteed to build or fit on every robot:
    double arenas halve the headroom under the per-block shared-memory cap, so
    big-robot kernels that already max-spill at fp32 may be left unregistered
    and raise a clear runtime error when called. Selecting it emits one
    ``UserWarning`` per process. Full fp64 support is on the roadmap. The fp32
    and fp64 ``.so`` coexist in the cache (dtype is in the cache key).

    **Parameter groups — and what each costs.** A knob that participates in
    the ``.so`` cache key triggers a full codegen + nvcc rebuild the FIRST time
    a new value is used (minutes on an arm, tens of minutes on a humanoid);
    after that the cached ``.so`` is reused. The others are free.

    - *Model* (re-keys the cache): ``urdf_path`` / ``urdf_string``,
      ``floating_base``, ``ee_joint_names``.
    - *Build contents & size* (re-keys the cache): ``max_batch_size``,
      ``dtype``, ``algorithm_list``, ``enable_mujoco_kernels`` (only when
      ``False``), ``assume_unit_quaternions`` (only when ``True`` on a model with a
      floating base or a spherical joint), ``use_joint_dynamics``, ``friction_model`` and
      ``friction_width`` (only when non-default), ``enable_tool``.
    - *Runtime-mutable tables* (re-keys the cache): ``runtime_inertia``,
      ``runtime_transform``, ``runtime_joint_dynamics``.
    - *Cache & toolchain* (no codegen effect): ``cache_dir``,
      ``force_rebuild``, ``cuda_arch``, ``backend``.
    - *Runtime-only* (never rebuilds; not in the cache key):
      ``output_convention``, ``_profile_overlay``.

    Parameters
    ----------
    name : str
        Human-friendly handle name. Re-registering under the same name with
        a different URDF overwrites the binding (the old .so lingers in the
        cache for manual GC).
    urdf_path : str | None
        Path to the robot's URDF file. Mutually exclusive with urdf_string.
    urdf_string : str | None, optional
        Inline URDF text (no file on disk). Mutually exclusive with urdf_path.
        The cache key hashes the URDF bytes, so an inline string and the
        equivalent file dedupe to the same compiled .so. The string is
        persisted as entry_dir/robot.urdf for re-runs / debugging.
    backend : str, optional
        "numpy" (default) → a numpy RobotHandle; "jax" → a JaxRobotHandle
        (grid_rbd.jax); "torch" → a TorchRobotHandle (grid_rbd.torch). The
        jax/torch backends forward to their submodule's register_robot.
    floating_base : bool, optional
        Treat the robot as floating-base. Default False (fixed-base).
    planar_base : bool, optional
        Attach the URDF root to the world through a planar joint named
        ``planar_base_joint`` (plane normal +Z), as if the URDF declared it.
        The first three coordinates are then ``[px, py, theta]`` with the
        linear velocity in the world frame, all three unbounded. This is not
        a floating base: ``handle.floating_base`` stays False and there is no
        quaternion. Mutually exclusive with ``floating_base``. Default False.
    ee_joint_names : list[str] | None, optional
        Names of fixed joints to treat as end-effector targets. Default
        None ⇒ codegen uses all leaf nodes. Currently only the first
        name is honored (single-target codegen); multi-target support is
        a v2 concern. Passing a different list changes the cache key,
        so different target choices land in separate cache entries.
    max_batch_size : int, optional
        Compile-time max batch size. Calls with batch <= this run on a
        single launch; larger batches must be chunked by the caller (a
        helper will be added in v2).
    cache_dir : str | Path | None, optional
        Override the cache root. Default uses platformdirs / $GRID_RBD_CACHE_DIR.
    force_rebuild : bool, optional
        Skip the cache hit check and regenerate + recompile.
    cuda_arch : int | None, optional
        Compute capability as int (e.g. 120 for sm_120). Default detects
        via nvidia-smi.
    dtype : str, optional
        Compute precision of the ``.so``: ``"float32"`` (default, the validated
        path) or ``"float64"`` (the alpha fp64 tier; see the precision
        paragraph above). Re-keys the cache; the fp32 and fp64 ``.so`` coexist.
    enable_tool : bool, optional
        Default ``False``. Build the runtime tool/payload surface
        (:py:meth:`RobotHandle.tool_fext`, ``attach_tool``/``detach_tool``):
        a kernel mapping a world-aligned tool-tip wrench at a runtime body to
        joint-local ``f_ext`` rows. Re-keys the cache.
    contact_frames : list[str], optional
        Default ``None``. Names of URDF FIXED joints to bake as contact frames
        (e.g. a quadruped's foot joints). Builds the multi-contact surface
        (:py:meth:`RobotHandle.contact_fext`): per-frame world-aligned
        ``[n_w; f_w]`` wrenches (moment about the frame origin,
        LOCAL_WORLD_ALIGNED) -> joint-local ``f_ext`` in one kernel, ready to
        pass as ``f_ext=`` to the dynamics ops. Registration order fixes the
        ``f_c`` column order. Re-keys the cache.
    runtime_transform : bool, optional
        Like ``runtime_inertia`` but for the joint-frame transforms: emits a
        mutable ``d_transform_params`` table ([x,y,z,r,p,y] per joint) + host
        mutator, and the handle gains ``set_transform_params`` /
        ``transform_params``. Calibration / kinematic-error injection without a
        recompile. Re-keys the cache.
    runtime_joint_dynamics : bool, optional
        Like ``runtime_inertia`` but for per-joint damping/friction: emits a
        mutable ``[damping(nv) || friction(nv)]`` table + host mutator and the
        handle gains ``set_joint_dynamics_params``. Composes with
        ``use_joint_dynamics`` (which bakes the URDF values as the initial
        table). Re-keys the cache.
    runtime_armature : bool, optional
        Opt into a context-owned table initialized from ``armature``. Explicit
        ``set_armature`` updates do not compile; new contexts use the artifact's
        initializer, not another context's mutations. The flag re-keys the cache.
    armature : array-like, optional
        Finite nonnegative ``(nv,)`` reduced-coordinate rotor inertia, zero by
        default. Floating-root and spherical slots must be zero. Baked by default;
        construction values enter artifact identity in either storage mode.
        ``armature_slots`` and ``armature_units`` describe the scalar parameters.
    _profile_overlay : str | None, optional
        INTERNAL (underscore = not part of the public API; may change without
        notice). Which launch-config profile block of
        ``grid_assets/launch_configs/<robot>/<gpu>.json`` seeds per-algo
        threads/tier overlays on this handle: ``"pybind"`` (default),
        ``"torch"``/``None`` (what the torch/jax registrars pass — jax's baked
        defaults already ARE its tuned config). Runtime-only.
    runtime_inertia : bool, optional
        Build the robot with a runtime-mutable inertia table shared by the
        NumPy, JAX and PyTorch surfaces of the loaded module. Default False ⇒ the per-link spatial inertia is
        baked into the .so (byte-identical to a plain build, same cache key).
        When True, the codegen emits a ``d_inertia_params`` table + on-device
        6x6 rebuild + a host mutator, and the handle gains
        :py:meth:`RobotHandle.set_inertia_params` (mutate inertia at runtime, no
        recompile) and :py:attr:`RobotHandle.inertia_params` (the baked values to
        fetch-then-mutate). Re-keys the cache (the runtime-inertia .so coexists
        with the baked one). With the baked values it reproduces the baked
        result; mutate to do sysID / domain randomization / payload changes.
    use_joint_dynamics : bool, optional
        Model joint-local viscous damping + Coulomb friction in the value paths
        (inverse_dynamics / forward_dynamics / aba): ``tau -= damping*qd +
        friction*sign(qd)``, per joint, using the damping/friction declared in the
        URDF. Default False ⇒ the historical no-op build (byte-identical header, same
        cache key, and consistent with the bare-Pinocchio oracle which ignores
        damping/friction). When True the bias is emitted ONLY for robots that declare
        nonzero damping/friction; it re-keys the cache (the damped .so coexists with
        the baked no-op one). Match against ``RBDReference(..., use_joint_dynamics=True)``.
    friction_model : str, optional
        The velocity shape of the Coulomb term under ``use_joint_dynamics``.
        ``"sign"`` (default) applies ``friction*sign(qd)``, whose derivatives are
        zero almost everywhere. ``"tanh"`` applies the smooth
        ``friction*tanh(qd/w)``: the inverse-dynamics gradient gains
        ``(friction/w)*sech^2(qd/w)`` on the velocity diagonal, the second-order
        kernels gain ``-(2*friction/w^2)*tanh(qd/w)*sech^2(qd/w)`` on the qd-qd
        triple diagonal, and the forward-dynamics derivatives follow by
        composition. Re-keys the cache only when ``"tanh"``. Match against
        ``RBDReference(..., use_joint_dynamics=True, friction_model="tanh",
        friction_width=w)``.
    cost_frames : list[str], optional
        Named joints or fixed joints baked as cost frames for the plant menu's
        frame position, orientation and twist terms (``grid_plant::frame_eval``
        and ``tracking_cost_menu``); the end-effector target is always frame 0.
        Pulls the frame Jacobian family into the build and re-keys the cache.
    friction_width : float | sequence of float | None, optional
        The tanh width ``w`` in rad/s (m/s for prismatic joints): one scalar for
        every velocity slot or one value per velocity slot (length nv). ``None``
        (default) is 0.03. Baked as a literal; on a ``runtime_joint_dynamics``
        build it is the third row of the mutable table and
        :py:meth:`RobotHandle.set_joint_dynamics` can change it. Requires
        ``friction_model="tanh"``.
    algorithm_list : list[str] | str | None, optional
        Build only a SUBSET of algorithms into the per-robot ``.so`` instead of the
        full default profile. Default ``None`` ⇒ the historical full build (every
        method available; byte-identical header, same cache key, reuses the existing
        ``.so``). When set (e.g. ``["inverse_dynamics", "forward_dynamics"]``), only
        the named algorithms — plus their transitive dependencies, which
        GRiDCodeGenerator expands automatically (e.g. ``forward_dynamics_gradient``
        pulls in ``minv`` / ``inverse_dynamics`` / ``inverse_dynamics_gradient``) —
        are codegen'd and compiled. This cuts nvcc wall
        time, peak RAM, and ``.so`` size dramatically for big robots with heavy
        second-order kernels (e.g. ``fdsva_so`` on a mid-chain spherical robot is
        20+ min / 7 GB). Methods that were NOT built raise a clear runtime error
        naming the algorithm to add and rebuild — not a segfault. Re-keys the cache
        (a subset ``.so`` coexists with the full build). Recognized names mirror the
        codegen keys: ``inverse_dynamics``, ``minv``, ``forward_dynamics``, ``aba``,
        ``crba``, ``inverse_dynamics_gradient``, ``forward_dynamics_gradient``,
        ``idsva_so_body_frame``, ``fdsva_so``, ``end_effector_pose``[``_gradient``/
        ``_hessian``], ``integrator``, ``integrator_gradient``, plus curated profile
        sets like ``"dynamics-core"``. Supported on ALL backends (numpy / jax /
        torch): the JAX/torch FFI handlers are per-CORE-algo gated, so a subset
        ``.so`` builds only the requested cores on those surfaces too. A method that
        was NOT built raises the same clean "not built into this robot .so — add to
        algorithm_list and rebuild" error on jax/torch as it does on numpy.
    output_convention : str, optional
        Default IO convention for the returned handle: ``"pinocchio"`` (default,
        GRiD-native) or ``"mujoco"`` (mjx parity — wxyz quat, global-linear free-joint
        velocity). A runtime setting (NOT in the cache key — the .so is identical); it
        is a byte-identical no-op on a fixed base (mjx≡pinocchio with no free-flyer), so
        it is accepted on fixed AND floating robots alike for a uniform interface. The
        value methods (id/fd/aba/crba/minv) and the native-mjx derivative/second-order
        surfaces (id_gradient / fd_gradient / idsva_so / fdsva_so, floating base) honor
        it. Equivalent to setting ``handle.output_convention`` after registration, or
        using the per-call thread-safe ``handle.mujoco`` view.
    assume_unit_quaternions : bool, optional
        Default ``False``: the generated code normalises the quaternion of the floating
        base and of every spherical joint wherever it is read, so a quaternion that has
        drifted from unit norm gives the same result as its normalised value. Set ``True``
        when every input quaternion is already unit, and the normalisation is compiled
        out. This is a code generation option and selects a separate cached build. It
        has no effect on a model without quaternions.
    enable_mujoco_kernels : bool, optional
        Default ``True``. Set ``False`` to build a PIN-ONLY ``.so``: the mjx
        (MuJoCo-convention) kernel twins are not instantiated and their C-ABI entry
        points return rc=3 ("not built into this .so"). On a large floating-base
        non-mimic robot this is the difference between building and running out of
        memory — the second-order mjx twins are the largest kernels (``idsva_so_world_frame``
        was 28x its pin kernel raw; block-parallelizing the epilogue cut it to 2.42x pin on
        go2-floating), so pin-only builds g1 in ~33 min at ~11 GB peak. Use it if you
        do not need the MuJoCo output convention (GATO / PDDP second-order DDP, or
        anything reading Pinocchio-convention derivatives). No-op on fixed-base and
        mimic robots, which never get mjx twins. On a FLOATING base it is mutually
        exclusive with ``output_convention="mujoco"`` (that needs the twins); on a fixed
        base ``output_convention="mujoco"`` is itself a no-op, so the two compose freely.
        Codegen-affecting: it participates in the ``.so`` cache key only when ``False``,
        so existing caches stay valid.

    Returns
    -------
    RobotHandle
        Ready for forward_dynamics / inverse_dynamics / minv / etc.
    """
    if backend not in ("numpy", "jax", "torch"):
        raise ValueError(f"backend must be 'numpy', 'jax', or 'torch'; got {backend!r}")
    if output_convention not in ("pinocchio", "mujoco"):
        raise ValueError(
            f"output_convention must be 'pinocchio' or 'mujoco'; got {output_convention!r}")
    # mjx and pinocchio COINCIDE on a fixed base (no free-flyer): output_convention="mujoco"
    # is a provable byte-identical no-op there (handle._mjx_active gates on floating_base), so
    # accept it silently -- generic code that registers every robot with
    # output_convention="mujoco" then works on fixed AND floating robots alike (same interface).
    # The mjx kernels/symbols are only needed (and only emitted) on a FLOATING base, so the
    # enable_mujoco_kernels compatibility guard below applies only there.
    if floating_base and planar_base:
        raise ValueError("floating_base and planar_base are mutually exclusive")
    if output_convention == "mujoco" and floating_base and not enable_mujoco_kernels:
        # Caught here rather than at call time: on a floating base enable_mujoco_kernels=False
        # drops the mjx kernels from the .so entirely, so a 'mujoco' handle over that .so would
        # build fine and then fail on every derivative call with a bare rc=3.
        raise ValueError(
            "output_convention='mujoco' is incompatible with "
            "enable_mujoco_kernels=False (the mjx kernels are not built into the .so). "
            "Pass enable_mujoco_kernels=True, or use output_convention='pinocchio'.")
    if dtype not in ("float32", "float64"):
        raise ValueError(f"dtype must be 'float32' or 'float64'; got {dtype!r}")
    if dtype == "float64":
        _warn_fp64_alpha()   # alpha tier: one UserWarning per process
    # Wave 2a: dtype="float64" is supported on ALL backends — the fp64 .so now
    # carries fp64 jax (GRID_FFI_T) and torch (GRID_TORCH_DTYPE) surfaces.
    # runtime_inertia / runtime_transform are supported on ALL backends: the jax
    # FFI + torch custom-op kernels read the SAME device-resident mutable table the
    # numpy runner pokes (a single dlopen'd .so → one d_inertia_params /
    # d_transform_params __device__ global), exactly like runtime_joint_dynamics
    # (test_runtime_joint_dynamics::test_poke_seen_across_surfaces). A poke through
    # any surface is seen by all three.
    # use_joint_dynamics is a BUILD-TIME codegen flag baked into the id/fd/aba/*_gradient
    # kernels (not a per-algo GRID_HAS_* gate); the jax/torch FFI handlers call those same
    # baked symbols. So all three backends support it — it just re-keys the cache. (C5.)
    # FFI-autotune coverage warning (Friction 9). All three backends launch their
    # fast (jax/torch) path through the FFI thread-config; a robot with no baked
    # ffi_bases entry falls back to a conservative thread count that can be far off
    # the fast regime. Warn once per (robot, base) BEFORE dispatch so it covers
    # numpy / jax / torch uniformly. Best-effort + one-shot (never raises).
    try:
        from grid_rbd._compile import _resolve_launch_config_robot
        _ident = _resolve_launch_config_robot(
            urdf_path if urdf_path is not None else name)
        _warn_if_no_ffi_autotune(_ident, floating_base)
    except Exception:
        pass

    # Subset build (algorithm_list) is now supported on ALL backends: the jax/torch
    # FFI handlers are per-CORE-algo gated (#if GRID_HAS_<ALGO>), so a reduced profile
    # builds only the requested cores on those surfaces too, and the backend wrappers
    # map a missing-symbol AttributeError to the same clean subset error numpy raises.
    if backend == "jax":
        from . import jax as _jax_backend
        return _jax_backend.register_robot(
            name, urdf_path, urdf_string=urdf_string, floating_base=floating_base,
            planar_base=planar_base,
            ee_joint_names=ee_joint_names, max_batch_size=max_batch_size,
            cache_dir=cache_dir, force_rebuild=force_rebuild, cuda_arch=cuda_arch,
            output_convention=output_convention, algorithm_list=algorithm_list,
            collision=collision, collision_res=collision_res, exclude_always_overlapping=exclude_always_overlapping,
            overlap_named_poses=overlap_named_poses, overlap_margin_m=overlap_margin_m,
            use_joint_dynamics=use_joint_dynamics,
            friction_model=friction_model, friction_width=friction_width,
            cost_frames=cost_frames,
            runtime_joint_dynamics=runtime_joint_dynamics,
            runtime_armature=runtime_armature, armature=armature,
            runtime_inertia=runtime_inertia,
            runtime_transform=runtime_transform, enable_tool=enable_tool,
            contact_frames=contact_frames,
            enable_mujoco_kernels=enable_mujoco_kernels,
            assume_unit_quaternions=assume_unit_quaternions, dtype=dtype)
    if backend == "torch":
        from . import torch as _torch_backend
        return _torch_backend.register_robot(
            name, urdf_path, urdf_string=urdf_string, floating_base=floating_base,
            planar_base=planar_base,
            ee_joint_names=ee_joint_names, max_batch_size=max_batch_size,
            cache_dir=cache_dir, force_rebuild=force_rebuild, cuda_arch=cuda_arch,
            output_convention=output_convention, algorithm_list=algorithm_list,
            collision=collision, collision_res=collision_res, exclude_always_overlapping=exclude_always_overlapping,
            overlap_named_poses=overlap_named_poses, overlap_margin_m=overlap_margin_m,
            use_joint_dynamics=use_joint_dynamics,
            friction_model=friction_model, friction_width=friction_width,
            cost_frames=cost_frames,
            runtime_joint_dynamics=runtime_joint_dynamics,
            runtime_armature=runtime_armature, armature=armature,
            runtime_inertia=runtime_inertia,
            runtime_transform=runtime_transform, enable_tool=enable_tool,
            contact_frames=contact_frames,
            enable_mujoco_kernels=enable_mujoco_kernels,
            assume_unit_quaternions=assume_unit_quaternions, dtype=dtype)

    cache_key, so_path, meta = warm_robot(
        name, urdf_path, urdf_string=urdf_string, floating_base=floating_base,
        planar_base=planar_base,
        ee_joint_names=ee_joint_names, max_batch_size=max_batch_size,
        cache_dir=cache_dir, force_rebuild=force_rebuild, cuda_arch=cuda_arch,
        dtype=dtype, runtime_inertia=runtime_inertia,
        runtime_transform=runtime_transform,
        runtime_joint_dynamics=runtime_joint_dynamics,
        runtime_armature=runtime_armature, armature=armature,
        use_joint_dynamics=use_joint_dynamics, enable_tool=enable_tool,
        friction_model=friction_model, friction_width=friction_width,
        contact_frames=contact_frames, cost_frames=cost_frames,
        algorithm_list=algorithm_list, enable_mujoco_kernels=enable_mujoco_kernels,
        collision=collision, collision_res=collision_res, exclude_always_overlapping=exclude_always_overlapping,
        overlap_named_poses=overlap_named_poses, overlap_margin_m=overlap_margin_m,
        assume_unit_quaternions=assume_unit_quaternions,
    )
    handle = RobotHandle(name, str(so_path), meta)
    # output_convention is a runtime IO setting (no effect on the cached .so), so it
    # is applied to the handle rather than the cache key. mjx is a no-op on fixed base.
    handle.output_convention = output_convention
    # E6 per-algo threads overlay: the numpy/pybind surface defaults to "pybind"; the
    # jax/torch surfaces pass _profile_overlay=None/"torch" (jax's baked default IS
    # ffi). No-op until the robot JSON carries a <profile>_bases block.
    if _profile_overlay:
        handle.apply_profile_overlay(_profile_overlay)
    return handle


def _notice(msg: str) -> None:
    """The one-time-build notice. WARNING so Python's last-resort handler prints
    it to stderr when the host app configured no logging — first-run latency
    must never look like a hang. GRID_RBD_QUIET=1 (or a handler on the
    'grid_rbd' logger that filters WARNING) silences it."""
    if os.environ.get("GRID_RBD_QUIET", "") not in ("", "0"):
        return
    _log.warning(msg)


def _build_notice_start(name: str, meta: dict, gen_dir: Path, cache_dir: Path,
                        untracked_inputs: tuple[str, ...]) -> None:
    from ._compile import _build_jobs
    nv = int(meta.get("num_vel", meta.get("NUM_VEL", 0)) or 0)
    units = len(list(gen_dir.glob("wrapper_*.cu")))
    size = "6 to 10 min for a humanoid" if nv >= 20 else "typically 1–3 min for an arm or quadruped"
    if untracked_inputs:
        build = "a fresh nvcc build"
        reuse = f"Registration rebuilds because of untracked compiler inputs ({', '.join(untracked_inputs)})"
    else:
        build = "a one-time nvcc build"
        reuse = f"The result is cached under {cache_dir} for every later run"
    _notice(f"grid_rbd: compiling the dynamics of {name!r} ({nv} velocity DOF) — {build} "
            f"of {units} units on up to {_build_jobs()} cores, {size}. "
            f"{reuse}. See robot.build.log in the cache entry for progress.")


def _build_notice_end(name: str, secs: float, cache_dir: Path, untracked_inputs: tuple[str, ...]) -> None:
    if untracked_inputs:
        result = f"stored under {cache_dir}. Reuse this build with get_robot({name!r}, cache_dir={str(cache_dir)!r})"
    else:
        result = f"cached under {cache_dir}; later loads take about a second"
    _notice(f"grid_rbd: built {name!r} in {secs:.0f} s — {result}.")


# _sweep_dead_staging_dirs lives in _cache (shared with the consumer artifact store).


def warm_robot(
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
    dtype: str = "float32",
    runtime_inertia: bool = False,
    runtime_transform: bool = False,
    runtime_joint_dynamics: bool = False,
    runtime_armature: bool = False,
    use_joint_dynamics: bool = False,
    enable_tool: bool = False,
    armature=None,
    contact_frames: list[str] | tuple[str, ...] | None = None,
    collision: bool = False,
    collision_res: float = 0.05,
    exclude_always_overlapping: bool = False,
    overlap_named_poses=None, overlap_margin_m: float | None = None,
    algorithm_list: list[str] | tuple[str, ...] | str | None = None,
    enable_mujoco_kernels: bool = True,
    assume_unit_quaternions: bool = False,
    plan_only: bool = False,
    friction_model: str = "sign",
    friction_width=None,
    cost_frames: list[str] | tuple[str, ...] | None = None,
) -> tuple[str, Path, dict]:
    """Generate + compile (or cache-hit) a robot's ``.so`` WITHOUT constructing
    a handle — no dlopen, no eager ``grid_rbd_init``, no device allocations.

    ``plan_only=True`` (audit W10, see :py:func:`build_plan`) stops after the
    build is fully resolved — options, build identity, keys, cache status —
    and returns that plan as a dict instead of building anything.

    This is exactly :py:func:`register_robot`'s codegen/cache half (same cache
    key, same manifest entry); register_robot delegates here and then builds the
    handle. Returns ``(cache_key, so_path, meta)``. Used by the split-suite
    driver's compile-warm phase; needs only nvcc (pass ``cuda_arch=`` explicitly
    to skip the nvidia-smi arch probe).
    """
    cache_dir = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    if not plan_only:
        # Review R3 (2026-09-23): a plan is read-only — an absent cache root
        # stays absent; only a build creates it.
        cache_dir.mkdir(parents=True, exist_ok=True)

    # Source the URDF bytes from either an inline string or a file. The cache
    # key hashes these bytes (compute_cache_key), so an inline string and the
    # equivalent file dedupe to the same .so automatically.
    if (urdf_path is None) == (urdf_string is None):
        raise ValueError(
            "Pass exactly one of urdf_path= (a URDF file) or urdf_string= (inline URDF text).")
    urdf_p: Path | None = None
    if urdf_string is not None:
        urdf_bytes = urdf_string.encode("utf-8")
    else:
        urdf_p = Path(urdf_path).expanduser().resolve()
        if not urdf_p.exists():
            raise FileNotFoundError(
                f"URDF file not found: {urdf_p}. Check the urdf_path= argument "
                f"(a relative path is resolved against the current directory), "
                f"or pass the model text as urdf_string=.")
        urdf_bytes = urdf_p.read_bytes()

    if cuda_arch is None:
        cuda_arch = detect_cuda_arch()
    if cuda_arch == 0:
        raise RuntimeError(
            "Could not detect the GPU compute capability: nvidia-smi is not on PATH "
            "or reports no GPU. Pass cuda_arch= explicitly (for example cuda_arch=120 "
            "for an sm_120 card) to build without a visible GPU, or install the NVIDIA "
            "driver so that nvidia-smi works."
        )

    # Only options that affect generated code go into the cache key.
    code_options = {
        "floating_base": bool(floating_base),
        "max_batch": int(max_batch_size),
        "ee_joint_names": list(ee_joint_names) if ee_joint_names else [],
    }
    from grid_codegen.sphere_overlap_policy import overlap_input_identity, overlap_options
    sampling = overlap_options(exclude_always_overlapping, overlap_named_poses, overlap_margin_m)
    if collision or sampling:
        from ._artifacts import _collision_mesh_identity
        import xml.etree.ElementTree as ET
        if urdf_p is None and ET.fromstring(urdf_bytes).find(".//collision/geometry/mesh") is not None:
            raise ValueError("pass urdf_path to resolve and hash collision mesh inputs")
        code_options["collision"] = True
        code_options["collision_res"] = float(collision_res)
        code_options["collision_meshes"] = _collision_mesh_identity(urdf_p) if urdf_p else []
        code_options["sphere_overlap_inputs"] = overlap_input_identity()
        code_options.update(sampling)
    # Planar base: the parser adds the planar_base_joint chain at the root, so
    # the generated code differs from the fixed-base build of the same URDF.
    # In the cache key only when True, so every existing entry keeps its key.
    if type(planar_base) is not bool:
        raise TypeError("planar_base must be bool")
    if planar_base:
        if floating_base:
            raise ValueError("floating_base and planar_base are mutually exclusive")
        code_options["planar_base"] = True
    # fp64 (Phase 8): only inject dtype into the cache key for the fp64 build so
    # existing fp32 cache entries (keyed without a dtype field) stay valid — an
    # fp32 register_robot is byte-identical to pre-Phase-8 and reuses its .so.
    if dtype == "float64":
        code_options["dtype"] = "float64"
    # D.4 / Phase 5: runtime-mutable inertia. Only inject the flag (and thus re-key
    # the cache) when True, so a default register_robot is byte-identical to before
    # and reuses its existing fp32 .so. A runtime_inertia .so lands in its own entry.
    # enable_tool (welded tool / payload): a convenience that turns on the pieces
    # attach_tool needs in one flag — the runtime-mutable inertia table (to compose
    # the payload) AND the runtime single-contact f_ext surface (tip forces). The
    # runtime EE pose/gradient surfaces are already in the default build. Only inject
    # the extra flag (re-keying the cache) when set, so a default build is unchanged.
    if enable_tool:
        runtime_inertia = True
        code_options["enable_contact_runtime"] = True
    # Multi-contact f_ext (wrapper window 2): contact_frames names URDF FIXED
    # joints to bake as contact frames (registration order == the contact_fext
    # f_c column order). Injected only when set, so a default build stays
    # byte-identical and reuses its .so; a contact_frames .so gets its own
    # cache entry (the baked family + GRID_HAS_CONTACT_FRAMES change the header).
    if contact_frames:
        code_options["contact_frames"] = list(contact_frames)
    # Cost frames (plant menu): named frames baked for the frame residuals; inject only
    # when given so a default build keeps its cache entry.
    if cost_frames:
        code_options["cost_frames"] = [str(n) for n in cost_frames]
    if runtime_inertia:
        code_options["runtime_inertia"] = True
    # runtime_transform (mirror of runtime_inertia): runtime-mutable joint-frame
    # <origin>. Only inject the flag (re-keying the cache) when True so a default
    # register_robot is byte-identical and reuses its existing .so; a
    # runtime_transform .so lands in its own cache entry.
    if runtime_transform:
        code_options["runtime_transform"] = True
    # Joint dynamics (viscous damping + Coulomb friction). Only inject the flag (and
    # thus re-key the cache) when True, so a default register_robot is byte-identical
    # to before and reuses its existing .so. A use_joint_dynamics .so lands in its own
    # entry — a damped build never collides with the historical no-op build.
    if use_joint_dynamics:
        code_options["use_joint_dynamics"] = True
    # Smooth friction: friction_model="tanh" (and its width) re-key the cache only
    # when requested, so the default sign-model build reuses its existing .so.
    if friction_model not in ("sign", "tanh"):
        raise ValueError(f"friction_model must be 'sign' or 'tanh', got {friction_model!r}")
    if friction_model == "tanh" or friction_width is not None:
        if not use_joint_dynamics:
            raise ValueError("friction_model='tanh' / friction_width require use_joint_dynamics=True")
        if friction_model != "tanh":
            raise ValueError("friction_width applies to friction_model='tanh' only")
        code_options["friction_model"] = "tanh"
        if friction_width is not None:
            try:
                code_options["friction_width"] = [float(w) for w in friction_width]
            except TypeError:
                code_options["friction_width"] = float(friction_width)
    # runtime_joint_dynamics (C5, mirror of runtime_inertia): runtime-mutable
    # damping/friction table (set_joint_dynamics). Inject the flag (re-keying the
    # cache) only when True, so a default register_robot is byte-identical and reuses
    # its existing .so; a runtime_joint_dynamics .so lands in its own cache entry.
    if runtime_joint_dynamics:
        code_options["runtime_joint_dynamics"] = True
    # runtime_armature: the mutable per-v-slot armature table (set_armature);
    # in the cache key only when True, so a default build reuses its .so.
    if runtime_armature:
        code_options["runtime_armature"] = True
    if armature is not None:
        from grid_codegen.armature import option_vector
        code_options["armature"] = option_vector(armature)
    # Subset-build: only inject the algorithm_list into the cache key (and thus
    # re-key the cache) when the caller requests a non-default subset, so a default
    # register_robot is byte-identical to before and reuses its existing full .so.
    # A subset .so lands in its own entry, keyed by the (normalized) requested set.
    # Normalize to a canonical list-of-strings so equivalent spellings (comma string
    # vs list, ordering) dedupe to the same cache entry.
    if algorithm_list is not None:
        if isinstance(algorithm_list, str):
            algos = [a.strip() for a in algorithm_list.replace(";", ",").split(",") if a.strip()]
        else:
            algos = [str(a).strip() for a in algorithm_list if str(a).strip()]
        if not algos:
            raise ValueError("algorithm_list must name at least one algorithm or profile")
        code_options["algorithm_list"] = sorted(set(algos))
    # Pin-only build: drop the mjx (MuJoCo output-convention) kernel twins. On a big
    # floating-base non-mimic robot the second-order mjx twins are the largest kernels
    # (idsva_so_world_frame's twin was 28x its pin kernel raw, cut to 2.42x by block-
    # parallelizing the epilogue), still the bulk of a humanoid build. Inject-only-when-False so
    # every existing cache entry (keyed without this field) stays valid and a default
    # register_robot still reuses its .so. No-op on fixed-base and mimic robots, which
    # never get mjx twins -- but still re-keys, so it is only injected when asked for.
    if not enable_mujoco_kernels:
        code_options["enable_mujoco_kernels"] = False
    # Quaternions (the floating base, spherical joints) are normalised inside the generated
    # code unless the caller states that every input is already unit. In the cache key only
    # when True, and only for a model that carries a quaternion, where it changes the header.
    if assume_unit_quaternions and has_quaternion_coordinates(urdf_bytes, floating_base):
        code_options["assume_unit_quaternions"] = True
    # Launch-config bake (A1b + FFI autotune): the binding launches via the jax/torch
    # FFI path, so it bakes the "ffi" profile (ffi_bases) by default — see
    # _compile.generate_grid_cuh + GRiDCodeGenerator.load_launch_config. The per-algo
    # {tier,threads} that get baked are NOT derivable from urdf_bytes, so without these
    # the cache would NOT invalidate when grid_assets/launch_configs/ changes (e.g. after re-running
    # autotune_ffi.py) or when the profile differs. Fold BOTH the profile and the
    # RESOLVED config values into the cache key so a re-autotune rebuilds the .so.
    code_options["launch_config_profile"] = "ffi"
    try:
        from grid_codegen.GRiDCodeGenerator import load_launch_config
        from grid_codegen.launch_config import select_launch_config_gpu
        from grid_rbd._compile import _resolve_launch_config_robot
        _lc_robot = _resolve_launch_config_robot(str(urdf_p) if urdf_path is not None else name)
        # W15: the profile is keyed on the DEVICE this build targets (falls back
        # to the default profile with a one-time warning); it rides the cache key
        # so two GPUs on one cache dir never share a mis-tuned .so.
        _lc_gpu = select_launch_config_gpu(_lc_robot, cuda_arch)
        code_options["launch_config_gpu"] = _lc_gpu
        _lc = load_launch_config(_lc_robot, bool(floating_base), gpu=_lc_gpu, profile="ffi")
        if _lc:
            # canonical, json-safe fingerprint of the baked per-algo {tier,threads}
            code_options["launch_config"] = {k: dict(v) for k, v in sorted(_lc.items())}
    except Exception:
        pass  # un-resolvable config -> conservative fallback bakes; key stays urdf-derived
    import shutil as _shutil

    # Two-stage content-addressed store (2026-08-19, see _cache.py): the input
    # key folds the codegen TREE hash, so it misses on every codegen edit; the
    # .so lives under a CONTENT key (hash of the generated sources + compile
    # inputs) and bykey/<input_key> points at it. Fast path: pointer + entry
    # present → no generation, no nvcc. Codegen edit: regenerate (cheap CPU),
    # then nvcc only if the generated bytes actually changed.
    identity = build_identity(cuda_arch)
    input_key = compute_cache_key(urdf_bytes, code_options, cuda_arch)
    untracked_inputs = _untracked_compiler_environment()
    if plan_only:
        # W10: everything a build would use, and whether it is already there —
        # without generating, compiling, dlopen-ing or touching the device.
        mapped = None if untracked_inputs else keymap_lookup(cache_dir, input_key)
        entry_dir = store_dir(cache_dir, mapped) if mapped else None
        stale = ([f"untracked compiler environment: {', '.join(untracked_inputs)}"]
                 if untracked_inputs else None)
        if entry_dir is not None:
            stale = ([] if entry_metadata(entry_dir, "robot.so") is not None
                     else ["entry incomplete (robot.so or meta.json missing)"])
            stale = stale or stale_hit_reasons(entry_dir, identity)
        cached = bool(mapped) and stale == []
        would = "load" if cached else "generate+compile (content key decides whether nvcc runs)"
        if untracked_inputs:
            would = "generate+compile (untracked compiler environment)"
        return {
            "name": name,
            "cache_dir": str(cache_dir),
            "cuda_arch": cuda_arch,
            "code_options": code_options,
            "build_identity": identity,
            "input_key": input_key,
            "content_key": mapped if cached else None,
            "cached": cached,
            "stale_reasons": stale,
            "store_dir": str(entry_dir) if cached else None,
            "would": would,
        }
    if not (force_rebuild or untracked_inputs):
        mapped = keymap_lookup(cache_dir, input_key)
        if mapped:
            entry_dir = store_dir(cache_dir, mapped)
            so_path = entry_dir / "robot.so"
            # Audit W05: a pointer is honoured only when the entry is whole AND
            # its recorded build identity equals ours — never hand back a .so
            # built by another toolchain / GLASS content / key schema.
            meta = entry_metadata(entry_dir, "robot.so")
            stale = ([] if meta is not None
                     else ["entry incomplete (robot.so or meta.json missing)"])
            stale = stale or stale_hit_reasons(entry_dir, identity)
            if not stale:
                record_cache_event("wrapper", "hit")
                manifest_register(cache_dir, name, mapped, meta)
                return mapped, so_path, meta
            _log.info("grid_rbd: cache pointer for %s rejected (%s); regenerating",
                      name, "; ".join(stale))

    # Generate sources into a private staging dir, then content-address them.
    _sweep_dead_staging_dirs(cache_dir / "store")
    gen_dir = staging_dir(cache_dir / "store", input_key)
    try:
        # generate_sources takes a Path. For an inline URDF, persist the string
        # in the staging dir (published with the entry for re-runs/debugging).
        # The keys hash the string bytes, so the path doesn't leak into them.
        gen_urdf_path = urdf_p
        if urdf_string is not None:
            gen_urdf_path = gen_dir / "robot.urdf"
            gen_urdf_path.write_text(urdf_string)
        meta = generate_sources(gen_urdf_path, code_options, gen_dir)
        if gen_urdf_path.read_bytes() != urdf_bytes:
            raise RuntimeError("URDF changed during generation; retry with immutable inputs")
        def check_build_inputs():
            if _cache._wrapper_host_tag() != identity["host_cxx"]:
                raise RuntimeError("nvcc host compiler changed during the build; retry with a stable compiler")

            if "sphere_overlap_inputs" in code_options and overlap_input_identity() != code_options["sphere_overlap_inputs"]:
                raise RuntimeError("sphere-overlap inputs changed during the build; retry with immutable inputs")
            if code_options.get("collision_meshes") and _collision_mesh_identity(urdf_p) != code_options["collision_meshes"]:
                raise RuntimeError("collision meshes changed during the build; retry with immutable inputs")

        check_build_inputs()
        content_key = compute_content_key(
            gen_dir, code_options, cuda_arch, max_batch_size)
        if sampling:
            content_key = overlap_content_key(content_key, meta["sphere_overlap"], exclude_always_overlapping)
        if untracked_inputs:
            # The binary and its torch namespace must remain immutable for
            # handles already loaded in this or another process. Give this
            # untracked build its own store entry; get_robot(name) can load it.
            content_key = hashlib.sha256((content_key + uuid.uuid4().hex).encode()).hexdigest()
        entry_dir = store_dir(cache_dir, content_key)
        so_path = entry_dir / "robot.so"
        cached_meta = entry_metadata(entry_dir, "robot.so")
        if cached_meta is not None and not (force_rebuild or untracked_inputs):
            # Identical build already in the store (e.g. a codegen edit whose
            # emitted bytes are unchanged) — generation-only reuse, no nvcc.
            record_cache_event("wrapper", "hit")
            meta = cached_meta
            if read_build_inputs(entry_dir) is None:
                write_build_inputs(entry_dir, identity)  # entry predates W05
        else:
            # The op namespace must match the PUBLISHED dir name, not the
            # staging dir's — pass it explicitly.
            # Per-unit object cache beside the store: units whose compile inputs
            # are unchanged link from cached objects; force_rebuild recompiles
            # every unit (and refreshes the cache).
            record_cache_event("wrapper", "bypass" if force_rebuild or untracked_inputs else "miss")
            _build_notice_start(name, meta, gen_dir, cache_dir, untracked_inputs)
            t_build = time.monotonic()
            meta = compile_sources(
                gen_dir, meta, code_options,
                cuda_arch=cuda_arch, max_batch=max_batch_size,
                torch_op_key="k" + content_key[:12],
                object_cache_dir=None if untracked_inputs else cache_dir / "objects",
                reuse_objects=not (force_rebuild or untracked_inputs))
            if gen_urdf_path.read_bytes() != urdf_bytes:
                raise RuntimeError("URDF changed during compilation; no artifact published")
            _build_notice_end(name, time.monotonic() - t_build, cache_dir, untracked_inputs)
            check_build_inputs()
            write_build_inputs(gen_dir, identity)  # published with the entry
            meta = publish_entry(gen_dir, entry_dir, "robot.so", force=force_rebuild)
    finally:
        _shutil.rmtree(gen_dir, ignore_errors=True)  # no-op when published

    if not untracked_inputs:
        keymap_record(cache_dir, input_key, content_key)
    manifest_register(cache_dir, name, content_key, meta)
    return content_key, so_path, meta


def _register_on_miss(name: str, cache_dir, urdf_path: str | None, register_opts: dict) -> None:
    """get_robot's just-in-time path: a miss with a URDF registers it (the
    build notice tells the user what is happening); a hit is untouched."""
    if urdf_path is None:
        return
    cd = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    if manifest_lookup(cd, name) is None:
        register_robot(name, urdf_path, cache_dir=cache_dir, **register_opts)


def get_robot(name: str, cache_dir: str | Path | None = None, *,
              backend: str = "numpy",
              output_convention: str = "pinocchio",
              urdf_path: str | None = None,
              _profile_overlay: str | None = "pybind",
              **register_opts: Any) -> RobotHandle:
    """Look up a previously-registered robot by name.

    Raises RobotNotRegisteredError if `name` isn't in the manifest — unless
    ``urdf_path`` is given: then a miss compiles and registers that URDF under
    ``name`` (just-in-time; ``**register_opts`` such as ``floating_base=True``
    are forwarded to :py:func:`register_robot`) and a hit ignores it. A name
    alone is never enough to build from: the URDF bytes are the identity.
    ``backend`` ('numpy' / 'jax' / 'torch') mirrors :py:func:`register_robot`:
    it returns the matching backend handle for the same cached ``.so`` (the
    cache is shared across backends). Default 'numpy' keeps the historical
    return type.
    ``output_convention`` ('pinocchio' or 'mujoco') is a runtime IO setting
    mirroring :py:func:`register_robot`; it can also be set later via
    ``handle.output_convention``.
    """
    if backend not in ("numpy", "jax", "torch"):
        raise ValueError(f"backend must be 'numpy', 'jax', or 'torch'; got {backend!r}")
    if backend == "jax":
        from . import jax as _jax_backend
        return _jax_backend.get_robot(name, cache_dir, output_convention=output_convention,
                                      urdf_path=urdf_path, **register_opts)
    if backend == "torch":
        from . import torch as _torch_backend
        return _torch_backend.get_robot(name, cache_dir, output_convention=output_convention,
                                        urdf_path=urdf_path, **register_opts)
    if register_opts and urdf_path is None:
        raise TypeError(
            f"get_robot() received build options {sorted(register_opts)} but no urdf_path=. "
            f"A registered robot is looked up by name only; pass urdf_path= to build it "
            f"on a miss, or drop the build options.")
    _register_on_miss(name, cache_dir, urdf_path, register_opts)
    cache_dir = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    entry = manifest_lookup(cache_dir, name)
    if entry is None:
        raise RobotNotRegisteredError(name)
    cache_key = entry["cache_key"]
    so_path = store_dir(cache_dir, cache_key) / "robot.so"
    if not so_path.exists():
        raise RuntimeError(
            f"Robot {name!r} is registered but its compiled library is missing from "
            f"the cache ({so_path}). Rebuild it with grid_rbd.register_robot("
            f"name={name!r}, urdf_path=..., force_rebuild=True); grid_rbd.gc_cache() "
            f"lists and removes other dangling cache entries."
        )
    # Load-compatibility (2026-09-24): the manifest is a name -> content-key
    # binding with no validation of its own; before this check a pre-identity
    # entry loaded and died on an undefined symbol. No GPU detectable -> the
    # arch is taken from the entry (the runtime fails on its own terms then).
    identity = build_identity(detect_cuda_arch() or int(entry.get("cuda_arch", 0)))
    reasons = load_incompat_reasons(so_path.parent, identity)
    if reasons:
        raise StaleRobotError(name, reasons)
    handle = RobotHandle(name, str(so_path), entry)
    handle.output_convention = output_convention
    if _profile_overlay:
        handle.apply_profile_overlay(_profile_overlay)  # E6 (no-op until tuned); jax/torch override
    return handle


def list_registered(cache_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Return manifest entries for all registered robots."""
    cache_dir = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    return _list_registered(cache_dir)


def build_plan(name: str, urdf_path: str | None = None, **opts: Any) -> dict[str, Any]:
    """Resolve a registration WITHOUT building it: the effective
    codegen options, the build identity (toolchain / GLASS content / env
    knobs), the stage-1 input key, and whether the cache already holds a
    sound artifact for it (``cached`` / ``content_key`` / ``stale_reasons``).

    No generation, no nvcc, no dlopen, no CUDA context: it needs only the
    URDF and a ``cuda_arch=`` (or ``nvidia-smi`` on PATH to detect one). Takes
    the same keyword arguments as :py:func:`warm_robot` / :py:func:`register_robot`
    (build-affecting ones only). Use it to explain a rebuild, to pre-check a
    deployment's cache, or to see what a build box needs before it builds."""
    return warm_robot(name, urdf_path, plan_only=True, **opts)


def precompile(
    name: str,
    urdf_path: str | None = None,
    *,
    urdf_string: str | None = None,
    tiers: Iterable[dict[str, Any]] | None = None,
    floating_base: bool = False,
    planar_base: bool = False,
    ee_joint_names: list[str] | tuple[str, ...] | None = None,
    max_batch_size: int = 256,
    backends: Iterable[str] = ("numpy",),
    cache_dir: str | Path | None = None,
    cuda_arch: int | None = None,
) -> list[dict[str, Any]]:
    """Ahead-of-time: build + populate the persistent cache for a robot so every
    later ``register_robot`` / ``get_robot`` / ``jax.jit`` is an instant cache hit.

    Each entry in ``tiers`` is a dict of codegen-affecting overrides applied on
    top of the defaults (``floating_base`` / ``ee_joint_names`` /
    ``max_batch_size``) — e.g. ``tiers=[{}, {"floating_base": True}]`` prebuilds
    both the fixed- and floating-base ``.so``. ``tiers=None`` builds the single
    default tier. Each requested ``backend`` ("numpy"/"jax"/"torch") warms that
    surface's artifacts on the same cached ``.so``.

    This is a thin, idempotent driver over :py:func:`register_robot`: a tier
    already in the cache is a no-op (no nvcc); a missing tier compiles once and
    populates the cache. Returns the manifest entry for each (tier, backend)
    built, in order. Build offline once, ship/keep the cache dir, and every
    later run starts in well under a second.
    """
    if tiers is None:
        tiers = [{}]
    else:
        tiers = list(tiers)
    backends = list(backends)
    if not backends:
        raise ValueError("backends must name at least one of 'numpy'/'jax'/'torch'")

    results: list[dict[str, Any]] = []
    cd = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    for i, tier in enumerate(tiers):
        opts = {
            "floating_base": floating_base,
            "planar_base": planar_base,
            "ee_joint_names": ee_joint_names,
            "max_batch_size": max_batch_size,
            **dict(tier),
        }
        if opts.get("dtype") == "float64":
            _warn_fp64_alpha()   # alpha tier: one UserWarning per process
        # Distinct manifest name per tier so multiple tiers under one logical
        # robot don't clobber each other's name binding. Single-tier keeps the
        # plain name so a follow-up get_robot(name) just works.
        tier_name = name if len(tiers) == 1 else f"{name}__tier{i}"
        for backend in backends:
            if backend == "numpy":
                # W10: the numpy surface has nothing to warm beyond the .so —
                # build/cache-hit it WITHOUT constructing a handle (no dlopen,
                # no CUDA context), so a build box with nvcc but no usable GPU
                # (pass cuda_arch=) can populate the cache.
                warm_robot(tier_name, urdf_path, urdf_string=urdf_string, cache_dir=cache_dir,
                           force_rebuild=False, cuda_arch=cuda_arch, **opts)
            else:
                register_robot(
                    name=tier_name,
                    urdf_path=urdf_path,
                    urdf_string=urdf_string,
                    backend=backend,
                    cache_dir=cache_dir,
                    force_rebuild=False,
                    cuda_arch=cuda_arch,
                    **opts,
                )
            entry = manifest_lookup(cd, tier_name)
            results.append({"name": tier_name, "backend": backend, **(entry or {})})
    return results


def load_robot(
    urdf_path: str | None = None,
    *,
    backend: str = "numpy",
    floating_base: bool = False,
    urdf_string: str | None = None,
    name: str | None = None,
    cache_dir: str | Path | None = None,
    **opts: Any,
):
    """One-call convenience: load a URDF and return a ready-to-use handle.

    This is the frictionless entry point — no name ceremony, no two-call
    precompile→get_robot dance. It is a THIN wrapper over
    :py:func:`register_robot`:

      1. Derives a stable, content-addressed ``name`` from the URDF bytes (so
         the caller never types a name, and re-loading the SAME urdf returns the
         SAME cached robot — no recompile). Override with ``name=`` if you want a
         human-friendly handle.
      2. Calls ``register_robot`` (which is itself idempotent on the cache key —
         a matching ``.so`` is reused, no nvcc).
      3. Returns a handle on the requested ``backend``: ``"numpy"`` → the pybind
         :class:`RobotHandle`, ``"jax"`` → a ``grid_rbd.jax`` handle, ``"torch"``
         → a ``grid_rbd.torch`` handle.

    Parameters
    ----------
    urdf_path : str | None
        Path to the robot URDF. Mutually exclusive with ``urdf_string``.
    backend : str
        ``"numpy"`` (default) / ``"jax"`` / ``"torch"``.
    floating_base : bool
        Treat the robot as floating-base (default fixed). Folded into the
        derived name, so the fixed and floating loads of one URDF get distinct,
        stable handles (they already compile to distinct cache entries).
    urdf_string : str | None
        Inline URDF text instead of a file. Mutually exclusive with ``urdf_path``.
    name : str | None
        Override the auto-derived handle name. Default ``None`` ⇒
        ``f"{stem}_{floating|planar|fixed}_{sha256(urdf)[:12]}"`` (collision-resistant:
        a 48-bit content hash + the base flag).
    cache_dir : str | Path | None
        Cache root override (see :py:func:`register_robot`).
    **opts
        Any other :py:func:`register_robot` keyword (``ee_joint_names``,
        ``max_batch_size``, ``runtime_inertia``, ``runtime_transform``,
        ``output_convention``, ``algorithm_list``, ``dtype``, ``force_rebuild``,
        ``cuda_arch``, …) — passed straight through. ``backend``-incompatible
        options raise the same clear error ``register_robot`` already gives.

    Returns
    -------
    RobotHandle | JaxRobotHandle | TorchRobotHandle
        Ready for forward_dynamics / inverse_dynamics / minv / etc.
    """
    if backend not in ("numpy", "jax", "torch"):
        raise ValueError(f"backend must be 'numpy', 'jax', or 'torch'; got {backend!r}")
    if (urdf_path is None) == (urdf_string is None):
        raise ValueError(
            "Pass exactly one of urdf_path= (a URDF file) or urdf_string= (inline URDF text).")

    # Stable, content-addressed default name: hash the URDF bytes so reusing the
    # SAME urdf reuses the cache + manifest binding, and two DIFFERENT urdfs map
    # to different names. sha256[:12] = 48 bits, collision-resistant for a robot
    # library. Fold the base (fixed, floating, planar) into the name so the loads
    # of one urdf don't rebind each other's manifest entry (their cache keys
    # already differ). NOTE: the auto-name is for cache reuse only; the .so cache
    # key hashes the FULL urdf bytes + options, so a hash here never causes a
    # wrong-robot reuse.
    if name is None:
        if urdf_string is not None:
            urdf_bytes = urdf_string.encode("utf-8")
            stem = "inline"
        else:
            up = Path(urdf_path).expanduser()
            urdf_bytes = up.read_bytes()
            stem = up.stem or "robot"
        digest = hashlib.sha256(urdf_bytes).hexdigest()[:12]
        base_tag = ("floating" if floating_base
                    else "planar" if opts.get("planar_base") else "fixed")
        name = f"{stem}_{base_tag}_{digest}"

    # register_robot is idempotent on the cache; for the fast backends it both
    # builds-or-reuses and returns the backend handle directly, so a single call
    # is all we need (no separate get_robot).
    return register_robot(
        name,
        urdf_path,
        urdf_string=urdf_string,
        backend=backend,
        floating_base=floating_base,
        cache_dir=cache_dir,
        **opts,
    )


from .gc_cache import gc_cache  # noqa: E402  (store GC; python -m grid_rbd.gc_cache)

from ._artifacts import (ArtifactIncompatibleError, ArtifactNotFoundError, ConsumerArtifact,  # noqa: E402
                         ConsumerArtifactError, build_artifact, list_artifacts, load_artifact)

__all__ = [
    "describe_model",
    "gc_cache",
    "build_artifact",
    "load_artifact",
    "list_artifacts",
    "ConsumerArtifact",
    "ConsumerArtifactError",
    "ArtifactNotFoundError",
    "ArtifactIncompatibleError",
    "RobotHandle",
    "SecondOrderID",
    "SecondOrderFD",
    "RobotNotRegisteredError",
    "StaleRobotError",
    "register_robot",
    "load_robot",
    "get_robot",
    "list_registered",
    "precompile",
    "build_plan",
    "default_cache_dir",
    "__version__",
]
