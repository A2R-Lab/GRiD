"""grid-rbd — GPU-accelerated rigid body dynamics with a register-then-run UX.

Two-tier user model:

  # One-time per (robot, options, GRiD version, CUDA arch):
  handle = grid_rbd.register_robot(name="iiwa14", urdf_path="iiwa.urdf")

  # Many times after, fast:
  qdd = handle.forward_dynamics(q, qd, u)   # q has width nq; qd, u and qdd have width nv

Registration parses the URDF, generates a per-robot grid.cuh via GRiDCodeGenerator,
compiles a small .so wrapping the generated kernels, and caches the .so under
~/.cache/grid-rbd/. Subsequent registrations of the same robot reuse the cache.

Use axis 0 for the batch, including a batch of one. Result dimensions
depend on the operation.
"""
from __future__ import annotations

from ._cache_events import record_cache_event

import hashlib
import inspect
import json
import logging
import os
import time
import uuid
import warnings
from pathlib import Path
from typing import Any, Iterable

from . import _cache
from ._cache import (
    build_identity,
    compute_cache_key,
    compute_content_key,
    overlap_content_key,
    default_cache_dir,
    detect_cuda_arch,
    has_quaternion_coordinates,  # retained import for existing callers
    _untracked_compiler_environment,
    keymap_lookup,
    keymap_record,
    library_reasons,
    library_sha256,
    load_incompat_reasons,
    list_registered as _list_registered,
    manifest_lookup,
    manifest_register,
    _sweep_dead_staging_dirs,
    stale_hit_reasons,
    store_dir,
    write_build_inputs,
)
from ._compile import _model_code_options, _model_inputs, compile_sources, generate_sources
from ._store import REBUILD_HELP, atomic_write_text, staging_dir
# The readers that take a damaged record, or something else in an entry's place, for a miss
# (they wrap _store's; _store.py itself is part of every robot's key and stays as it is).
from ._cache import entry_metadata, publish_entry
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
    cannot soundly load (built with incompatible numerics / wrapper / framework ABI / GPU
    arch, or before the build-identity record existed), a library that does
    not match its recorded digest, or a library and record that were built for
    another store entry or are not the build registered under the name. The fix
    is a rebuild from the authoritative URDF in a fresh store. A numerical correction
    invalidates the compiled objects as well as the linked library."""

    def __init__(self, name: str, reasons: list[str]):
        self.reasons = list(reasons)
        details = [
            "numerics: this library predates a numerical correction and needs a full rebuild"
            if reason.startswith("numerics: recorded None ") else
            "numerics: incompatible numerical version, full rebuild required"
            if reason.startswith("numerics:") else reason
            for reason in reasons
        ]
        super().__init__(
            f"The cached build of robot {name!r} was made by a different grid_rbd setup "
            f"or is damaged, and cannot be loaded here: "
            f"{'; '.join(details)}. Rebuild it with "
            f"grid_rbd.register_robot(name={name!r}, urdf_path=...) or "
            f"grid_rbd.precompile(...) in a fresh store. For a damaged or mismatched "
            f"entry, use the original URDF and build options with force_rebuild=True "
            f"when registering again. {REBUILD_HELP}"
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
    """Warn for a resolved fallback without doing a second profile lookup."""
    key = (str(robot_ident), bool(floating_base))
    if key in _FFI_AUTOTUNE_WARNED:
        return
    _FFI_AUTOTUNE_WARNED.add(key)
    warnings.warn(
        f"grid_rbd: no FFI-autotuned thread config for {robot_ident!r} "
        f"(floating_base={bool(floating_base)}); using a conservative thread "
        f"bake. The jax/torch FFI launch path may run far below peak throughput. "
        f"Set launch_config_robot= to an exact table ID or use "
        f"handle.set_threads_per_block(n) explicitly.",
        stacklevel=3,
    )


# ─── public API ──────────────────────────────────────────────────────────────


def _validate_build_options(output_convention, floating_base, planar_base, enable_mujoco_kernels, dtype):
    """Apply the same preflight before planning, warming or creating a handle."""
    if output_convention not in ("pinocchio", "mujoco"):
        raise ValueError(
            f"output_convention must be 'pinocchio' or 'mujoco'; got {output_convention!r}")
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
    use_joint_dynamics: bool | None = None,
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
    launch_config_robot: str | None = None,
    enable_mujoco_kernels: bool = True,
    assume_unit_quaternions: bool = False,
    _profile_overlay: str | None = "pybind",
) -> RobotHandle:
    """Register a robot for fast subsequent calls.

    Generates grid.cuh from the URDF, compiles a per-robot .so, and caches
    it under cache_dir (default ~/.cache/grid-rbd/). Idempotent: if a cache
    entry matching (urdf, options, grid_rbd version, cuda_arch) already
    exists, the existing .so is reused — no recompile.

    ``launch_config_robot`` selects an exact tuning table ID. If omitted, only
    exact matches to known URDF bytes select a table automatically.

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
        Enable ``set_joint_dynamics`` for every velocity slot. Damping and
        friction start at their URDF values if ``use_joint_dynamics`` is
        enabled, otherwise at zero. Re-keys the cache.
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
        URDF. With the default None, MuJoCo registration enables joint dynamics
        and Pinocchio registration disables them. A later convention switch only
        changes coordinates. Explicit True or False overrides the build default.
        With ``runtime_joint_dynamics=True`` you can set damping and friction
        even when the URDF omits them. Match the URDF values against
        ``RBDReference(..., use_joint_dynamics=True)``.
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
        velocity). At registration, the convention also chooses the default for
        the baked damping and friction option. An explicit ``use_joint_dynamics``
        overrides that choice. Later changes to the handle's IO convention
        or use of its per-call ``mujoco`` view preserve the baked physics.
        On a fixed base without ball joints the two conventions share the same
        coordinates, and ``"mujoco"`` still changes three things: an ``f_ext`` is
        read as MuJoCo ``xfrc_applied`` rows, fixed in the world at each body
        centre of mass, unless the call passes
        ``wrench_convention="grid_link_origin"``; the quaternion of every ball
        joint is ``wxyz``; and ``use_joint_dynamics`` defaults to ``True``.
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
        anything reading Pinocchio-convention derivatives). No-op on a fixed base and
        on a robot with a mimic joint, a skew joint axis or a ball joint, which never
        get mjx twins. On a FLOATING base it is mutually exclusive with
        ``output_convention="mujoco"`` (that needs the twins). A fixed base needs no
        twins under ``output_convention="mujoco"``, so the two compose freely there.
        Codegen-affecting: it participates in the ``.so`` cache key only when ``False``,
        so existing caches stay valid.

    Returns
    -------
    RobotHandle
        Ready for forward_dynamics / inverse_dynamics / minv / etc.
    """
    if backend not in ("numpy", "jax", "torch"):
        raise ValueError(f"backend must be 'numpy', 'jax', or 'torch'; got {backend!r}")
    _validate_build_options(output_convention, floating_base, planar_base, enable_mujoco_kernels, dtype)
    if dtype == "float64":
        _warn_fp64_alpha()   # alpha tier: one UserWarning per process
    options = _registration_options(locals())
    if backend in ("jax", "torch"):
        if backend == "jax":
            from . import jax as framework
        else:
            from . import torch as framework
        return framework.register_robot(name, urdf_path, **options)

    cache_key, so_path, meta = warm_robot(name, urdf_path, **options)
    handle = RobotHandle(name, str(so_path), meta)
    # The convention has already selected the joint-dynamics build default. It
    # also selects the handle’s coordinate and wrench conventions at runtime.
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
    if nv >= 20:
        size = "6 to 10 min for a humanoid"
    elif meta.get("floating_base"):
        # A floating base also builds the MuJoCo-convention kernels.
        size = "typically 3 to 12 min for a floating-base robot, longer on few cores"
    else:
        size = "typically 1 to 3 min for a fixed-base arm"
    if untracked_inputs:
        build = "a fresh nvcc build"
        reuse = f"Registration rebuilds because of untracked compiler inputs ({', '.join(untracked_inputs)})"
    else:
        build = "a one-time nvcc build"
        reuse = f"The result is cached under {cache_dir} for every later run"
    _notice(f"grid_rbd: compiling the dynamics of {name!r} ({nv} velocity DOF) — {build} "
            f"of {units} units on up to {_build_jobs()} cores, {size}. "
            f"{reuse}. Each finished unit adds a line to {gen_dir / 'robot.build.log'}; that file moves "
            f"into the cache entry when the build succeeds and is removed if it fails.")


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
    output_convention: str = "pinocchio",
    use_joint_dynamics: bool | None = None,
    enable_tool: bool = False,
    armature=None,
    contact_frames: list[str] | tuple[str, ...] | None = None,
    collision: bool = False,
    collision_res: float = 0.05,
    exclude_always_overlapping: bool = False,
    overlap_named_poses=None, overlap_margin_m: float | None = None,
    algorithm_list: list[str] | tuple[str, ...] | str | None = None,
    launch_config_robot: str | None = None,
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
    _validate_build_options(output_convention, floating_base, planar_base, enable_mujoco_kernels, dtype)
    if use_joint_dynamics is None:
        use_joint_dynamics = output_convention == "mujoco"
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
    if enable_tool:
        runtime_inertia = True
    code_options = _model_code_options(urdf_bytes, launch_profile="ffi", **_model_inputs(locals()))
    code_options["max_batch"] = int(max_batch_size)
    if enable_tool:
        code_options["enable_contact_runtime"] = True
    if contact_frames:
        code_options["contact_frames"] = list(contact_frames)
    from grid_codegen.sphere_overlap_policy import overlap_input_identity, overlap_options
    sampling = overlap_options(exclude_always_overlapping, overlap_named_poses, overlap_margin_m)
    if collision or sampling:
        from ._artifacts import _collision_mesh_identity, _collision_xml
        if urdf_p is None and _collision_xml(urdf_string, "urdf_string").find(".//collision/geometry/mesh") is not None:
            raise ValueError("pass urdf_path to resolve and hash collision mesh inputs")
        code_options["collision"] = True
        code_options["collision_res"] = float(collision_res)
        code_options["collision_meshes"] = _collision_mesh_identity(urdf_p) if urdf_p else []
        code_options["sphere_overlap_inputs"] = overlap_input_identity()
        code_options.update(sampling)
    if plan_only == "options":
        # Internal (_memory): the build identity below imports the frameworks and runs nvcc.
        return {"cuda_arch": cuda_arch, "code_options": code_options}
    if not plan_only and not code_options.get("launch_config"):
        _warn_if_no_ffi_autotune(name, floating_base)
    import shutil as _shutil

    # Two-stage content-addressed store (2026-08-19, see _cache.py): the input
    # key folds the codegen TREE hash, so it misses on every codegen edit; the
    # .so lives under a CONTENT key (hash of the generated sources + compile
    # inputs) and bykey/<input_key> points at it. Fast path: pointer + entry
    # present → no generation, no nvcc. Codegen edit: regenerate (cheap CPU),
    # then nvcc only if the generated bytes actually changed.
    identity = build_identity(cuda_arch)
    input_key = compute_cache_key(urdf_bytes, code_options, cuda_arch, identity=identity)
    untracked_inputs = _untracked_compiler_environment()
    # Plans and registration must reach the same decision on an incomplete
    # entry or a toolchain change. Neither path can trust the pointer alone.
    mapped = entry_dir = mapped_meta = stale = None

    def source_reasons(entry):
        # Why the entry is not this request's: its stored sources must hash to its key and its
        # record must describe them. A copied entry whose record was edited passes library_reasons.
        return _cache.source_reasons(entry, code_options, cuda_arch, max_batch_size, identity=identity,
                                     overlap_exclude=exclude_always_overlapping if sampling else None)

    if untracked_inputs:
        stale = [f"untracked compiler environment: {', '.join(untracked_inputs)}"]
    elif not force_rebuild or plan_only:
        mapped = keymap_lookup(cache_dir, input_key)
        if mapped:
            entry_dir = store_dir(cache_dir, mapped)
            # Publication moves the previous entry aside before installing
            # its replacement. Inspect one generation throughout this lookup.
            with _cache.entry_lock(entry_dir, read_only=bool(plan_only)):
                mapped_meta = entry_metadata(entry_dir, "robot.so")
                # A pointer file is a hint. The entry it leads to must hold the proof that this
                # request was generated and led there, or the sources are generated again.
                stale = (stale_hit_reasons(entry_dir, identity) or library_reasons(entry_dir) or source_reasons(entry_dir)
                         or _cache.request_reasons(entry_dir, input_key)
                         if mapped_meta is not None
                         else ["entry incomplete (robot.so or meta.json missing)"])
    cached = mapped_meta is not None and not stale
    if plan_only:
        would = "load" if cached else "generate+compile (content key decides whether nvcc runs)"
        if untracked_inputs:
            would = "generate+compile (untracked compiler environment)"
        elif force_rebuild:
            would = "generate+compile (force_rebuild=True)"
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
    def bind_registration(key, so_path, meta):
        # Two URDF revisions can emit identical code. Keep the compile record
        # immutable, but attribute the named report to this registration.
        if "sphere_overlap" in meta:
            report = meta["sphere_overlap"]
            identity = dict(report["artifact_identity"], urdf_sha256=hashlib.sha256(urdf_bytes).hexdigest())
            meta = dict(meta, sphere_overlap=dict(report, artifact_identity=identity))
        manifest_register(cache_dir, name, key, meta)
        return key, so_path, meta

    if cached:
        record_cache_event("wrapper", "hit")
        return bind_registration(mapped, entry_dir / "robot.so", mapped_meta)
    if mapped:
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
            gen_dir, code_options, cuda_arch, max_batch_size, identity=identity)
        if sampling:
            content_key = overlap_content_key(content_key, meta["sphere_overlap"], exclude_always_overlapping)
        if untracked_inputs:
            # The binary and its torch namespace must remain immutable for
            # handles already loaded in this or another process. Give this
            # untracked build its own store entry; get_robot(name) can load it.
            content_key = hashlib.sha256((content_key + uuid.uuid4().hex).encode()).hexdigest()
        entry_dir = store_dir(cache_dir, content_key)
        so_path = entry_dir / "robot.so"

        def unusable():
            return bool(load_incompat_reasons(entry_dir, identity) or library_reasons(entry_dir)
                        or source_reasons(entry_dir))

        # A damaged library, a damaged or legacy record, or another robot's entry must never be relabelled as current.
        replace = force_rebuild or bool(untracked_inputs)
        with _cache.entry_lock(entry_dir):
            cached_meta = entry_metadata(entry_dir, "robot.so")
            if cached_meta is not None and unusable():
                replace = True
        if cached_meta is not None and not replace:
            # Identical build already in the store (e.g. a codegen edit whose
            # emitted bytes are unchanged) — generation-only reuse, no nvcc.
            record_cache_event("wrapper", "hit")
            meta = cached_meta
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
                build_inputs=identity, torch_op_key="k" + content_key[:12],
                object_cache_dir=None if untracked_inputs else cache_dir / "objects",
                reuse_objects=not (force_rebuild or untracked_inputs))
            if gen_urdf_path.read_bytes() != urdf_bytes:
                raise RuntimeError("URDF changed during compilation; no artifact published")
            _build_notice_end(name, time.monotonic() - t_build, cache_dir, untracked_inputs)
            check_build_inputs()
            write_build_inputs(gen_dir, identity)  # published with the entry
            meta = dict(meta, numerics=identity["numerics"], content_key=content_key,
                        library_sha256=library_sha256(gen_dir / "robot.so"))
            atomic_write_text(gen_dir / "meta.json", json.dumps(meta, indent=2))
            if replace and not (force_rebuild or untracked_inputs):
                # Another process may have repaired the entry during this compile. Keep its library.
                replace = entry_metadata(entry_dir, "robot.so") is None or unusable()
            meta = publish_entry(gen_dir, entry_dir, "robot.so", force=replace)
            if (gen_dir / "meta.json").exists() and unusable():
                # The entry adopted appeared after that look and is not this build.
                meta = publish_entry(gen_dir, entry_dir, "robot.so", force=True)
    finally:
        _shutil.rmtree(gen_dir, ignore_errors=True)  # no-op when published

    if not untracked_inputs:
        # The sources this request generates hashed to this entry: say so in the entry, then point at it.
        _cache.record_request(entry_dir, input_key)
        keymap_record(cache_dir, input_key, content_key)
    return bind_registration(content_key, so_path, meta)


# Keep explicit public signatures for help() and type checkers. Forward
# only the build keywords, never backend controls or temporary locals.
_BUILD_KEYWORDS = tuple(
    p.name for p in inspect.signature(warm_robot).parameters.values()
    if p.kind == inspect.Parameter.KEYWORD_ONLY and p.name != "plan_only"
)


def _registration_options(arguments):
    """Leave omitted overrides as None until warm_robot resolves baked physics."""
    return {name: arguments[name] for name in _BUILD_KEYWORDS}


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
    ``output_convention`` ('pinocchio' or 'mujoco') sets the default for joint
    dynamics on a new build, as in :py:func:`register_robot`. On a hit it
    changes only the handle's IO convention, preserving the registered physics.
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
    if urdf_path is None and register_opts:
        raise TypeError(
            f"get_robot() received build options {sorted(register_opts)} but no urdf_path=. "
            "A registered robot is looked up by name only; pass urdf_path= to build it "
            "on a miss, or drop the build options.")
    root = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    entry = manifest_lookup(root, name)
    if entry is None:
        if urdf_path is None:
            raise RobotNotRegisteredError(name)
        # A second lookup could return a different registration of this name.
        # Keep the exact handle we just built, including its backend overlay.
        return register_robot(name, urdf_path, cache_dir=cache_dir,
                              output_convention=output_convention,
                              _profile_overlay=_profile_overlay, **register_opts)
    cache_key = entry["cache_key"]
    so_path = store_dir(root, cache_key) / "robot.so"
    # Keep the checked library in place through the load, even during a
    # force rebuild. A compiler-free deployment may have a read-only store.
    with _cache.entry_lock(so_path.parent, read_only=True):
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
        identity = _cache.load_identity(detect_cuda_arch() or int(entry.get("cuda_arch", 0)))
        reasons = (load_incompat_reasons(so_path.parent, identity) or library_reasons(so_path.parent)
                   or _cache.registration_reasons(entry, so_path.parent))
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


_EXAMPLE_MODELS = ("iiwa14", "go2")


def example_urdf(name: str) -> str:
    """Return the path of an example robot model shipped with the package.

    Two models are included so that a first run needs no checkout and no
    download: ``"iiwa14"``, a seven-joint arm for a fixed base, and ``"go2"``,
    a twelve-joint quadruped for ``floating_base=True``. The result is the
    path of a URDF file inside the installed package, ready for
    :py:func:`load_robot`::

        robot = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"))

    The files are unchanged copies of their upstream models, without meshes;
    dynamics and kinematics do not read meshes. Their licenses are in
    ``THIRD_PARTY_LICENSES`` in the same directory.

    Parameters
    ----------
    name : str
        ``"iiwa14"`` or ``"go2"``.

    Returns
    -------
    str
        Filesystem path of the URDF.

    Raises
    ------
    ValueError
        If ``name`` is not one of the shipped models.
    """
    if name not in _EXAMPLE_MODELS:
        raise ValueError(
            f"unknown example model {name!r}; the models shipped with grid_rbd are "
            + ", ".join(repr(model) for model in _EXAMPLE_MODELS))
    from importlib import resources
    path = resources.files(__name__) / "example_models" / f"{name}.urdf"
    if not path.is_file():
        raise FileNotFoundError(
            f"the example model {name!r} is missing from this installation of grid_rbd ({path}); "
            "reinstall the package")
    return str(path)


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
    """Load a URDF and return a handle that is ready to use.

    The shortest way in: one call, with no name to choose and no separate
    precompile and ``get_robot`` steps. It is a thin wrapper over
    :py:func:`register_robot`:

      1. It derives a stable ``name`` from the URDF bytes, so the caller never
         types one and loading the same URDF again returns the same cached
         robot without recompiling. Pass ``name=`` for a readable one.
      2. It calls ``register_robot``, which reuses a compiled ``.so`` whose
         cache key matches and does not run ``nvcc`` again.
      3. It returns a handle on the requested ``backend``: the pybind
         :class:`RobotHandle` for ``"numpy"``, a ``grid_rbd.jax`` handle for
         ``"jax"``, a ``grid_rbd.torch`` handle for ``"torch"``.

    Parameters
    ----------
    urdf_path : str | None
        Path to the robot URDF. Mutually exclusive with ``urdf_string``.
    backend : str
        ``"numpy"`` (default), ``"jax"`` or ``"torch"``.
    floating_base : bool
        Treat the robot as floating-base (default fixed). The choice is part
        of the derived name, so the fixed and floating loads of one URDF get
        distinct, stable handles (they already compile to distinct cache entries).
    urdf_string : str | None
        Inline URDF text instead of a file. Mutually exclusive with ``urdf_path``.
    name : str | None
        Override the derived handle name. The default, ``None``, gives
        ``f"{stem}_{floating|planar|fixed}_{sha256(urdf)[:12]}"``: the base
        flag and a 48-bit hash of the URDF contents. If you look up builds by
        name later, give variants such as contact-enabled builds distinct names.
        Registering a variant with the same name updates that name's entry.
    cache_dir : str | Path | None
        Cache root override (see :py:func:`register_robot`).
    **opts
        Any other :py:func:`register_robot` keyword (``ee_joint_names``,
        ``max_batch_size``, ``runtime_inertia``, ``runtime_transform``,
        ``output_convention``, ``algorithm_list``, ``dtype``, ``force_rebuild``,
        ``cuda_arch`` and the rest), passed through unchanged. An option the
        chosen ``backend`` does not support raises the error ``register_robot``
        gives for it.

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
            if not up.exists():   # the explanation register_robot gives, before the read below fails bare
                raise FileNotFoundError(
                    f"URDF file not found: {up.resolve()}. Check the urdf_path= argument "
                    f"(a relative path is resolved against the current directory), "
                    f"or pass the model text as urdf_string=.")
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
    "example_urdf",
    "get_robot",
    "list_registered",
    "precompile",
    "build_plan",
    "default_cache_dir",
    "__version__",
]
