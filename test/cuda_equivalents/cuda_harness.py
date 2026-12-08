import contextlib
import fcntl
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

from test.receipt_cache_counts import record_cache_event
from grid_codegen import GRiDCodeGenerator
from grid_codegen.env_knobs import generation_env
from grid_codegen.nvcc_flags import CXX_STANDARD_FLAG, kernel_flags
from RBDReference.tests import MANIFEST_PATH
from RBDReference.tests.model_sources import (
    iter_robot_cases,
    resolve_robot_spec,
)
from RBDReference.equivalents.reference_backend import build_project_adapter
from RBDReference.equivalents import build_adapter, resolve_backend
from RBDReference.tests.state_sampling import (
    DynamicsSample,
    _joint_ranges,
    build_dynamics_samples,
)


RUNNER_SOURCE = Path(__file__).with_name("cuda_equivalence_runner.cu")
# Per-algorithm compile-selection header the runner #includes; must be copied
# alongside the runner into the (isolated) compile dir and hashed into the cache key.
SELECT_HEADER = Path(__file__).with_name("grid_runner_select.cuh")
REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_SCHEMA_VERSION = 1
DEFAULT_RANDOM_SAMPLE_COUNT = 3
CUDA_CORNER_SAMPLE_NAMES = (
    "positive",
    "negative",
    "mixed_sign",
    "tiny",
    "velocity_only",
    "accel_or_torque_only",
    "near_limit",
    "floating_quat_identity",
    "floating_quat_positive",
    "floating_quat_mixed",
)
FIXED_CUDA_ALGORITHMS = (
    "inverse_dynamics",
    "minv",
    "forward_dynamics",
    "inverse_dynamics_gradient_q",
    "inverse_dynamics_gradient_qd",
    "forward_dynamics_gradient_q",
    "forward_dynamics_gradient_qd",
    "aba",
    "crba",
    "end_effector_pose",
    "end_effector_pose_gradient",
    "end_effector_pose_hessian",
)
# The floating flagship validates the same algorithms as the fixed flagship. The
# end-effector pose gradient and hessian joined the default floating selection on
# 2026-10-15: the generator emits both kernels on a floating base for every manifest
# robot (audited on all nine, the mimic robots fr3 and h1_2 included), so holding
# them back was a matrix decision that surfaced as 72 expected skips per receipt.
# GRID_CUDA_FLOATING_ALGORITHMS narrows this list (a comma list of names, or "all").
FLOATING_CUDA_ALGORITHMS = (
    "inverse_dynamics",
    "minv",
    "forward_dynamics",
    "inverse_dynamics_gradient_q",
    "inverse_dynamics_gradient_qd",
    "forward_dynamics_gradient_q",
    "forward_dynamics_gradient_qd",
    "aba",
    "crba",
    "end_effector_pose",
    "end_effector_pose_gradient",
    "end_effector_pose_hessian",
)
# Every name GRID_CUDA_FLOATING_ALGORITHMS may request. Nothing is held back by
# default any more, so the candidate list is the default list.
FLOATING_CUDA_CANDIDATE_ALGORITHMS = FLOATING_CUDA_ALGORITHMS


class SplitCell(NamedTuple):
    """One per-algorithm SPLIT cell for the flagship equivalence runner.

    Each cell (a) codegens a SUBSET header (`codegen_algorithm_list` — the algo plus
    the inner deps its kernel calls, so the header is small: ~0.6-1.1 MB vs the 2.4 MB
    all-algo header) and (b) compiles the runner gated to only `run_tokens`
    (`-DGRID_RUN_SPLIT -D<token>=1`). The result is a ~2-50 s TU that references ONLY
    this algo, so a build break in ANY other algorithm can never void this cell's
    validation (the Bug-A coverage void). `compare_algorithms` is what the harness
    validates vs the oracle for the cell — the q/qd gradient halves share one codegen
    group + RUN token but compare as two named outputs.

    NON-mimic robots use `codegen_algorithm_list` verbatim. Mimic robots (fr3/h1_2)
    IGNORE it and codegen their forced mimic list (one shared header across cells);
    the RUN token still isolates each compile. Dependency GROUPS (confirmed by the
    2026-07-28 cell probe, recorded in the SSOT): forward_dynamics needs
    minv+inverse_dynamics inners; the dynamics gradients need crba (+id) inners on the
    floating path even though the fixed path links standalone."""

    cell_id: str
    codegen_algorithm_list: tuple[str, ...]
    run_tokens: frozenset
    compare_algorithms: tuple[str, ...]


# The flagship runner's algorithms, one SPLIT cell each. Both bases validate every
# cell by default; GRID_CUDA_FLOATING_ALGORITHMS can narrow the floating selection
# (_floating_algorithm_selection()). See SplitCell for the codegen-group rationale.
FLAGSHIP_SPLIT_CELLS = (
    SplitCell("inverse_dynamics", ("inverse_dynamics",),
              frozenset({"RUN_INVERSE_DYNAMICS"}), ("inverse_dynamics",)),
    SplitCell("minv", ("minv",),
              frozenset({"RUN_MINV"}), ("minv",)),
    SplitCell("forward_dynamics", ("forward_dynamics", "minv", "inverse_dynamics"),
              frozenset({"RUN_FORWARD_DYNAMICS"}), ("forward_dynamics",)),
    SplitCell("aba", ("aba",),
              frozenset({"RUN_ABA"}), ("aba",)),
    SplitCell("crba", ("crba",),
              frozenset({"RUN_CRBA"}), ("crba",)),
    SplitCell("inverse_dynamics_gradient",
              ("inverse_dynamics_gradient", "inverse_dynamics", "crba"),
              frozenset({"RUN_INVERSE_DYNAMICS_GRADIENT"}),
              ("inverse_dynamics_gradient_q", "inverse_dynamics_gradient_qd")),
    SplitCell("forward_dynamics_gradient",
              ("forward_dynamics_gradient", "forward_dynamics", "minv", "inverse_dynamics", "crba"),
              frozenset({"RUN_FORWARD_DYNAMICS_GRADIENT"}),
              ("forward_dynamics_gradient_q", "forward_dynamics_gradient_qd")),
    SplitCell("end_effector_pose", ("end_effector_pose",),
              frozenset({"RUN_END_EFFECTOR_POSE"}), ("end_effector_pose",)),
    SplitCell("end_effector_pose_gradient", ("end_effector_pose_gradient",),
              frozenset({"RUN_END_EFFECTOR_POSE_GRADIENT"}), ("end_effector_pose_gradient",)),
    SplitCell("end_effector_pose_hessian", ("end_effector_pose_hessian",),
              frozenset({"RUN_END_EFFECTOR_POSE_HESSIAN"}), ("end_effector_pose_hessian",)),
)
# Flagship cells removed from the collection, as (robot, base, cell, thread count)
# with 0 standing for the "suggested" sweep point. A cell goes here only when it
# cannot run on this hardware (a launch limit measured and recorded with the
# entry), so the receipt baseline carries no expected skips; a numerical failure
# is a bug and is never listed. Empty since 2026-10-15 (evening): the two entries
# it held, fr3-floating and h1_2-floating forward_dynamics at the suggested point,
# were the runner launching the -O0 inline forward_dynamics kernel at the robot's
# MAX_PERF_LEVEL_THREADS, above the 64K-register block budget ("too many resources
# requested for launch", refresh 2026-10-12). Production never launches that way:
# the host wrappers and the bindings clamp to the kernel's real maxThreadsPerBlock
# (grid_host_clamp_threads / grid_clamp_threads_for), and since 2026-10-15 the
# runner's suggested point does the same per kernel (grid_runner_launch_threads in
# cuda_equivalence_runner.cu, logged as `[launch]` lines), so both cells run and
# pass. The explicit points (32 / 96 / 100) stay unclamped and still probe the cap.
FLAGSHIP_DECOLLECTED_CELLS = frozenset()
GPU_UNAVAILABLE_PATTERNS = (
    "no cuda-capable device",
    "cuda driver version is insufficient",
    "cuda driver version is insufficient for cuda runtime version",
    "cudaerrorinsufficientdriver",
    "cudaerrornodevice",
    "failed to initialize nvml",
    "gpu access blocked",
    "operation not permitted",
    "all cuda-capable devices are busy or unavailable",
)
SINGULAR_DEPENDENT_ALGORITHMS = {
    "minv",
    "forward_dynamics",
    "forward_dynamics_gradient_q",
    "forward_dynamics_gradient_qd",
    "aba",
}
# Mimic-joint CUDA codegen lands in phases (task T3). For robots WITH mimic
# joints (fr3, h1_2) only the algorithms whose mimic path has landed are
# compared; the rest are skipped (logged, not failed) until their phase lands.
# This set GROWS per phase and reaches full coverage at P4. Non-mimic robots
# are unaffected (they always compare every algorithm).
#   P1: inverse_dynamics, crba
#   P2: + minv, forward_dynamics, aba
#   P3: + inverse_dynamics_gradient_q/qd, forward_dynamics_gradient_q/qd
#   P4: + end_effector_pose_gradient, end_effector_pose_hessian
#       (end_effector_pose value is mimic-unaffected and always compared)
MIMIC_SUPPORTED_ALGORITHMS = {
    # P1 (landed): ID + CRBA. end_effector_pose value is mimic-unaffected.
    "inverse_dynamics",
    "crba",
    "end_effector_pose",
    # P2 (landed): minv via inv(CRBA); forward_dynamics + aba via decomp.
    "minv",
    "forward_dynamics",
    "aba",
    # P3 (landed): ID/FD gradients via the dense serial reduced-space
    # fold (id_du) + the -Minv*dc_du compose (fd_du). Floating-base mimic
    # gradients are SUPPORTED too (B1) and compared for both bases.
    "inverse_dynamics_gradient_q",
    "inverse_dynamics_gradient_qd",
    "forward_dynamics_gradient_q",
    "forward_dynamics_gradient_qd",
    # P4 (landed): kinematic gradient/hessian via the alpha-weighted geometric-Jacobian
    # column fold (ee_pose_gradient) + world-frame generator fold (ee_pose_hessian).
    # Floating-base mimic ee gradients are SUPPORTED too (B2-ee: the floating root's 6
    # velocity slots are singleton column fills, orthogonal to the 1-DoF alpha fold).
    "end_effector_pose_gradient",
    "end_effector_pose_hessian",
    # B2-SO (landed): second-order idsva_so/fdsva_so via the per-body
    # INTERNAL NUM_BODIES-coordinate sweep into a 4*NB^3 slab + alpha-R fold to the
    # reduced 4*NV^3 public output. Floating-base mimic SO is SUPPORTED too (B2/B4)
    # but is exercised by dedicated oracle tests, not compared in this suite (see
    # the note above MIMIC_CODEGEN_ALGORITHM_LIST_FLOATING).
    "idsva_so_body_frame",
    "fdsva_so",
}


# All gradients once refused for floating-base mimic are now SUPPORTED + compared above:
# id_du/fd_du (B1), ee pose grad/hessian (B2-ee), and second-order idsva_so (world-frame)
# + fdsva_so (B2 jk-transpose fix / B4 idsva body-frame fix; correctness exercised by
# test_cuda_idsva_so_world_frame.py + test_floating_second_order_diagnostic). Floating-base
# mimic INTEGRATOR gradients (B3) are supported too (validated in
# test_cuda_integrator_equivalence.py); they aren't in FLOATING_CUDA_ALGORITHMS, so this
# suite never requests them; no skip-set needed here.


def _robot_has_mimic_joints(project_model) -> bool:
    return any(
        getattr(j, "is_mimic", False) for j in project_model.robot.joints
    )

# Codegen algorithm selection for MIMIC robots (fr3, h1_2). Mimic gradients are
# now FULLY SUPPORTED at codegen (the old G0 footgun guard / NotImplementedError
# refusals are gone), so this reduced base list is a historical scoping choice,
# not a support limit: it names the non-gradient surface this suite compares for
# mimic robots (MIMIC_SUPPORTED_ALGORITHMS core): inverse_dynamics / crba /
# end_effector_pose / minv / forward_dynamics / aba. The fixed/floating variants
# below extend it with the gradient/SO surfaces actually compared.
MIMIC_CODEGEN_ALGORITHM_LIST = ["inverse_dynamics", "crba", "end_effector_pose", "minv", "forward_dynamics", "aba"]
# Fixed-base mimic additionally codegens the ID/FD gradients (T3-finisher P3),
# the ee pose gradient/hessian (B2-ee P4), and second-order (B2-SO). Floating-base
# mimic gradients are supported too — see MIMIC_CODEGEN_ALGORITHM_LIST_FLOATING.
MIMIC_CODEGEN_ALGORITHM_LIST_FIXED = MIMIC_CODEGEN_ALGORITHM_LIST + [
    "inverse_dynamics_gradient", "forward_dynamics_gradient", "end_effector_pose_gradient", "end_effector_pose_hessian",
    # B2-SO: fixed-base mimic second-order (idsva_so body frame + fdsva_so).
    "idsva_so_body_frame", "fdsva_so",
]
# Floating-base mimic supports the ID/FD gradients (B1) AND the ee pose
# grad/hessian (B2-ee FLOATING, 2026-05-31: the floating root decomposes into 6
# singleton velocity-slot fills, orthogonal to the 1-DoF mimic alpha fold).
#
# SECOND ORDER: floating-base mimic idsva_so (world-frame) is ALSO emitted and
# correct (C6 desync resolved 2026-06-01, verified vs pin_so_ext on fr3-floating),
# but it is intentionally NOT added to this list. The executable-equivalence suite's
# _expected_output does not compare second-order tensors and FLOATING_CUDA_ALGORITHMS
# does not request them, so emitting SO here would only add nvcc compile time with no
# comparison. Floating-mimic SO correctness is exercised by the DEDICATED oracle test
# test_cuda_idsva_so_world_frame.py (fr3 is its floating-mimic sentinel robot).
MIMIC_CODEGEN_ALGORITHM_LIST_FLOATING = MIMIC_CODEGEN_ALGORITHM_LIST + [
    "inverse_dynamics_gradient", "forward_dynamics_gradient", "end_effector_pose_gradient", "end_effector_pose_hessian",
]
# Algorithms with a KNOWN, TRACKED correctness bug: their mismatches vs the
# independent oracle are reported as expected/known failures (not silent masks,
# not hard suite failures) pending a fix. The oracle stays correct so the bug is
# never hidden by comparing buggy-vs-buggy.
KNOWN_FAILING_ALGORITHMS = {}
# Per-(robot, algorithm) known bugs — same semantics as KNOWN_FAILING_ALGORITHMS
# but scoped to a specific robot so other robots' identical algorithm still fails
# hard if it regresses. The oracle stays correct (reported, never masked).
# A1 VALUE-PATH FIXED (2026-05-31): the h1_2 branched-multi-root inverse_dynamics
# VALUE bug was a shared-arena s_vaf/s_temp UNDER-SIZING for mimic robots. The ID
# inner indexes s_vaf and the I*v scratch by RAW body id (get_num_joints() bodies),
# but the device/kernel wrappers and the inner temp size reserved only
# get_num_pos()-many bodies. For mimic robots get_num_joints() > get_num_pos()
# (mimic joints carry 0 DoF), so the high-body force writes overflowed s_vaf into
# the adjacent s_XImats region, silently corrupting the LOW-jid X matrices (here
# the left leg, root 0). Fixed by sizing s_vaf/s_temp/XImats-scratch by
# get_num_joints() when robot_has_mimic_joints() (byte-identical for non-mimic).
# h1_2 inverse_dynamics / forward_dynamics / aba (and crba/minv/ee_pose)
# now MATCH pinocchio and are UN-GATED.
#
# A second, related mimic bug was found+fixed in the same pass (2026-05-31): the
# DENSE mimic id_du/fd_du gradient fold called mx<s_ind>_peq_scaled with only the
# mimic multiplier alpha as the scale, DROPPING the joint motion-subspace sign
# s_sign (the helper applies the UNIT axis column, so S = s_sign*e_{s_ind} needs
# alpha*s_sign). Bodies with s_sign=-1 (h1_2's whole LEFT hand: index/middle/
# pinky/ring/thumb mimics + their proximals) got sign-flipped dv/da gradient
# contributions, so id_du/fd_du diverged at those v-slots. fr3's single mimic has
# s_sign=+1 so it was unaffected (alpha*1 == alpha, byte-identical). Fixed the
# four forward mx<s_ind>_peq_scaled calls to scale by alpha*s_sign; the backward
# fxS already carried the sign. h1_2 id_du/fd_du now match pinocchio and are
# UN-GATED. (Non-mimic robots never hit the dense inner -> Gate A unaffected.)
KNOWN_FAILING_ROBOT_ALGORITHMS = {
}
CUDA_DEFAULT_TOLERANCE = {
    "rtol": 2e-4,
    "atol": 2e-4,
}
# The fp64 (double) tolerance class of the fp64_alpha lane (2026-10-15): a header
# generated with the codegen dtype="double" knob, run through GRID_EQUIV_T=double
# against the same float64 oracle, with the samples written to stdin at full
# double precision. Basis: an fp64 build of the floating forward_dynamics_gradient
# cell, the worst float32 case (the norm guards below), reached norm_rel <= 8e-8
# (docs/agent_debugging_guide.md 7.z34), so 1e-7 relative with the same
# scale-relative atol floor (atol_eff = max(atol, rtol * max|expected|)) bounds
# every cell. The per-robot float overrides never apply in double.
CUDA_FP64_TOLERANCE = {
    "rtol": 1e-7,
    "atol": 1e-7,
}
CUDA_ROBOT_ALGORITHM_TOLERANCES = {
    # Every override was re-measured on 2026-09-30 (docs/agent_debugging_guide.md 7.z34):
    # both bases, every robot, all samples + random, logging each comparison's error
    # against the strict default. Overrides the default already met with >= 2x margin
    # were deleted -- including every h1_2 guard and the go2/g1/fr3 ABA ones, which
    # had blamed "ill-conditioning" for what were the floating-mimic generator bugs
    # (7.z32) and the unpivoted X0 inversion (7.z33). What remains is the floating-base
    # FD-gradient class: float32 rounding through the floating Minv. Each guard is a
    # full-matrix norm bound at <= ~3x the measured worst (never loosened); the
    # entrywise check still runs first. fetch keeps its structural-zero atol.
    ("g1", "forward_dynamics_gradient_q"): {
        "rtol": 2e-4, "atol": 2e-4, "norm_rtol": 5e-4,
        "note": "g1 floating forward_dynamics_gradient_q: float32 rounding through the floating-base Minv (cond(M) ~3e4-6e4 floating vs ~5e3 fixed) misses the entrywise check on some samples; the kernel is exact in fp64 (rizon4 fp64 build: norm_rel <= 8e-8, the float32 stdin floor). Audit 2026-09-30 worst norm_rel 4.5e-4.",
    },
    ("iiwa14", "forward_dynamics_gradient_q"): {
        "rtol": 2e-4, "atol": 2e-4, "norm_rtol": 5e-4,
        "note": "iiwa14 floating forward_dynamics_gradient_q: float32 rounding through the floating-base Minv (cond(M) ~3e4-6e4 floating vs ~5e3 fixed) misses the entrywise check on some samples; the kernel is exact in fp64 (rizon4 fp64 build: norm_rel <= 8e-8, the float32 stdin floor). Audit 2026-09-30 worst norm_rel 2.4e-4.",
    },
    ("fr3", "forward_dynamics_gradient_q"): {
        "rtol": 2e-4, "atol": 2e-4, "norm_rtol": 2e-3,
        "note": "fr3 floating forward_dynamics_gradient_q: float32 rounding through the floating-base Minv (cond(M) ~3e4-6e4 floating vs ~5e3 fixed) misses the entrywise check on some samples; the kernel is exact in fp64 (rizon4 fp64 build: norm_rel <= 8e-8, the float32 stdin floor). Audit 2026-09-30 worst norm_rel 4.5e-4.",
    },
    ("fr3", "forward_dynamics_gradient_qd"): {
        "rtol": 2e-4, "atol": 2e-4, "norm_rtol": 7e-4,
        "note": "fr3 floating forward_dynamics_gradient_qd: float32 rounding through the floating-base Minv (cond(M) ~3e4-6e4 floating vs ~5e3 fixed) misses the entrywise check on some samples; the kernel is exact in fp64 (rizon4 fp64 build: norm_rel <= 8e-8, the float32 stdin floor). Audit 2026-09-30 worst norm_rel 1.8e-4.",
    },
    ("gen3", "forward_dynamics_gradient_q"): {
        "rtol": 2e-4, "atol": 2e-4, "norm_rtol": 5e-3,
        "note": "gen3 floating forward_dynamics_gradient_q: float32 rounding through the floating-base Minv (cond(M) ~3e4-6e4 floating vs ~5e3 fixed) misses the entrywise check on some samples; the kernel is exact in fp64 (rizon4 fp64 build: norm_rel <= 8e-8, the float32 stdin floor). Audit 2026-09-30 worst norm_rel 1.3e-3.",
    },
    ("gen3", "forward_dynamics_gradient_qd"): {
        "rtol": 2e-4, "atol": 2e-4, "norm_rtol": 5e-4,
        "note": "gen3 floating forward_dynamics_gradient_qd: float32 rounding through the floating-base Minv (cond(M) ~3e4-6e4 floating vs ~5e3 fixed) misses the entrywise check on some samples; the kernel is exact in fp64 (rizon4 fp64 build: norm_rel <= 8e-8, the float32 stdin floor). Audit 2026-09-30 worst norm_rel 2.9e-4.",
    },
    ("rizon4", "forward_dynamics_gradient_q"): {
        "rtol": 2e-4, "atol": 2e-4, "norm_rtol": 2e-3,
        "note": "rizon4 floating forward_dynamics_gradient_q: float32 rounding through the floating-base Minv (cond(M) ~3e4-6e4 floating vs ~5e3 fixed) misses the entrywise check on some samples; the kernel is exact in fp64 (rizon4 fp64 build: norm_rel <= 8e-8, the float32 stdin floor). Audit 2026-09-30 worst norm_rel 1.6e-3.",
    },
    ("fetch", "forward_dynamics_gradient_q"): {
        "rtol": 2e-4,
        "atol": 2e-3,
        "norm_rtol": 1e-4,
        "note": "Fetch's fixed-base model carries a translational base DOF, so on the "
                "ZERO-TORQUE samples the whole robot free-falls: qdd = (0,0,-9.81,0...) "
                "with no internal relative acceleration, and that is CONFIGURATION-"
                "INDEPENDENT, making dqdd/dq structurally zero (reference max|entry| ~1e-12, "
                "confirmed against the oracle's own finite difference). Two consequences: "
                "norm_rtol cannot bind (norm_rel divides by a ~1e-13 reference norm), and "
                "the only meaningful criterion is absolute. The float32 cancellation floor "
                "here is ||Minv||_inf * eps32 * max|dID/dq| ~ 1.6e-3 (fetch cond(M) ~2e4, "
                "||Minv||_inf ~9e2, mass spread 28.99 vs 1.6e-3 on diag(M)), so atol is set "
                "just above that bound. This does NOT loosen the informative samples: "
                "atol_eff = max(atol, rtol*scale), and any sample with a non-degenerate "
                "reference (scale >= 10) is still governed by rtol.",
    },
}


FLOATING_DEFAULT_SAMPLE_NAMES = (
    "zero",
    "velocity_only",
    "mixed_sign",
    "floating_quat_mixed",
    "floating_quat_positive",
)


class SampleSelection(NamedTuple):
    names: set[str] | None
    include_corner_samples: bool
    explicit: bool


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _progress(config, message: str, *, verbose: bool = False) -> None:
    if not _env_enabled("GRID_CUDA_PROGRESS", default=True):
        return
    if verbose and not _env_enabled("GRID_CUDA_VERBOSE_PROGRESS", default=False):
        return
    prefix = "[cuda-equivalence] "
    reporter = None
    if config is not None:
        reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(prefix + message)
        terminal_writer = getattr(reporter, "_tw", None)
        if terminal_writer is not None and hasattr(terminal_writer, "flush"):
            terminal_writer.flush()
    else:
        print(prefix + message, flush=True)


def _cache_verbose(config, message: str) -> None:
    if _env_enabled("GRID_CUDA_VERBOSE_CACHE", default=False):
        _progress(config, message)


def _cache_enabled() -> bool:
    return not _env_enabled("GRID_CUDA_DISABLE_CACHE", default=False)


def _cache_root() -> Path:
    return Path(os.environ.get("GRID_CUDA_CACHE_DIR", ".grid_build_cache/cuda")).resolve()


@contextlib.contextmanager
def _cache_key_lock(kind: str, key: str):
    """Per-key EXCLUSIVE flock on <cache_root>/<kind>/<key>.lock (2026-10-01).

    The header and runner caches used to have NO writer locking, which is why the
    split driver ran GPU shards strictly one at a time (`run_split_suite.phase_run`).
    Holding this lock around the check-then-build of one key lets two shards (or a
    shard and the prewarm pool) share the cache dir: the second arrival blocks until
    the first has published, then takes the hit. Same idiom as
    executable_cache.cached_nvcc_executable. flock is per open file description,
    so it serializes threads of one process as well as separate processes."""
    root = _cache_root() / kind
    root.mkdir(parents=True, exist_ok=True)
    with open(root / f"{key}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# Scan the spelling before interpreting the operand. A computed include can
# depend on command-line macros and the order of -I roots. In that case the
# native test caches must leave dependency selection to the compiler.
# At the start of a logical line a preceding block comment also counts as
# whitespace. An ordinary mention of "#include" in prose has no effect.
_INCLUDE_DIRECTIVE = re.compile(
    rb"(?:^|\*/)[ \t\v\f]*(?:#|%:)[ \t\v\f]*(include_next\b|include\b|/\*)",
    re.MULTILINE,
)
_LITERAL_OPERAND = re.compile(rb'[ \t\v\f]*(?:"([^"\r\n]+)"|<([^>\r\n]+)>)')


def _cacheable_compile_flags(flags):
    """Permit options whose effects the native test cache keys can represent.

    An unknown option may name a file, select another compiler or change the
    include search order. Leave those invocations to the compiler directly.
    Explicit -I roots are handled by the callers before this check.
    """
    if any(os.environ.get(name) for name in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH",
                                             "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")):
        return False
    options = iter(flags)
    for option in options:
        if option in ("-gencode", "--generate-code"):
            if not re.fullmatch(r"arch=compute_[0-9]+[af]?,code=(?:sm|compute)_[0-9]+[af]?", next(options, "")):
                return False
        elif option == "-arch":
            if not re.fullmatch(r"(?:sm|compute)_[0-9]+[af]?", next(options, "")):
                return False
        elif option == "-diag-suppress":
            if not re.fullmatch(r"[0-9]+", next(options, "")):
                return False
        elif (option not in {"-c", "-shared", "-lineinfo", "-Xptxas=-v", "--use_fast_math"}
              and not re.fullmatch(r"-O[0-3]|-std=c\+\+[0-9]+|-arch=(?:sm|compute)_[0-9]+[af]?|"
                                   r"-(?:ftz|prec-div|prec-sqrt|fmad)=(?:true|false)|"
                                   r"-D[A-Za-z_]\w*(?:=[A-Za-z_0-9.+-]+(?:::[A-Za-z_]\w*)*)?|-U[A-Za-z_]\w*", option)):
            return False
    return True


def _literal_includes(data: bytes) -> list[tuple[bool, str]] | None:
    """Quoted/angle operands, or None if static include walking is unsafe.

    Splice continued lines before matching, as the preprocessor does. Scan
    conservatively even in inactive branches. Comments between directive
    tokens or an include_next directive also require the native compiler.
    """
    logical = data.replace(b"\\\r\n", b"").replace(b"\\\n", b"")
    result = []
    for directive in _INCLUDE_DIRECTIVE.finditer(logical):
        operand = _LITERAL_OPERAND.match(logical, directive.end())
        if directive[1] != b"include" or operand is None:
            return None
        quoted, angled = operand.groups()
        result.append((quoted is not None, os.fsdecode(quoted or angled)))
    return result


def _hash_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _hash_tree(root: Path, suffixes: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in suffixes:
            continue
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _stable_json_hash(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(encoded)


def _glass_commit() -> str:
    """HEAD commit of the vendored GLASS submodule.

    GLASS is vendored into every generated grid.cuh at codegen time
    (``grid_codegen/helpers/_lin_alg_helpers.py``), so its content is a
    codegen INPUT every bit as much as the GRiDCodeGenerator .py tree. The
    header cache key must fold it in, otherwise a GLASS bump leaves the cache
    falsely hitting headers vendored from the OLD GLASS. Fall back to a hash of
    the vendored base sources if git is unavailable (e.g. an exported tree)."""
    glass_root = REPO_ROOT / "external" / "GLASS"
    try:
        return subprocess.check_output(
            ["git", "-C", str(glass_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        base = glass_root / "src" / "base"
        return _hash_tree(base, (".cuh",)) if base.exists() else "unknown"


from grid_codegen.cuda_env import detect_cuda_arch as _probe_cuda_arch  # noqa: E402
from grid_codegen.cuda_env import nvcc_version_text as _nvcc_version_text  # noqa: E402


def _detect_cuda_arch() -> str:
    return _probe_cuda_arch(os.environ.get("GRID_CUDA_ARCH"))


def _linalg_backend_compile_flags(arch: str) -> tuple[str, list[str], str]:
    """Linalg backend is SIMT-only after the cuBLASDx removal (v2.0). The
    function keeps the (cxx_standard, flags, note) tuple shape so callers
    don't need updating."""
    del arch  # unused; sm/arch is handled by the outer compile harness
    return CXX_STANDARD_FLAG, ["-DGRID_CUDA_LINALG_BACKEND=GRID_LINALG_GLASS"], "glass"


def _parse_const_ints(header_path: Path) -> dict[str, int]:
    constants = {}
    const_re = re.compile(r"const int (?P<name>[A-Z0-9_]+) = (?P<value>-?[0-9]+);")
    for match in const_re.finditer(header_path.read_text()):
        constants[match.group("name")] = int(match.group("value"))
    return constants


def _fallback_summary(header_path: Path) -> str:
    constants = _parse_const_ints(header_path)
    interesting = [
        "GRID_INVERSE_DYNAMICS_GRADIENT_SHARED_TIER_VALUE",
        "GRID_FORWARD_DYNAMICS_GRADIENT_SHARED_TIER_VALUE",
        "GRID_INVERSE_DYNAMICS_GRADIENT_USES_GLOBAL_TEMP",
        "GRID_FORWARD_DYNAMICS_GRADIENT_USES_GLOBAL_TEMP",
        "GRID_INVERSE_DYNAMICS_GRADIENT_USES_DA_DF_SPILL",
        "GRID_FORWARD_DYNAMICS_GRADIENT_USES_DA_DF_SPILL",
        "GRID_GENERATES_D2EE",
        "GRID_END_EFFECTOR_POSE_HESSIAN_USES_WORKSPACE_TEMP",
        "GRID_END_EFFECTOR_POSE_HESSIAN_USES_WORKSPACE_D2XHOM",
        "GRID_END_EFFECTOR_POSE_HESSIAN_SHARED_TIER_VALUE",
    ]
    parts = [
        f"{name}={constants[name]}"
        for name in interesting
        if name in constants
    ]
    return ", ".join(parts) if parts else "fallback constants unavailable"


def build_cuda_case_params(base_mode: str):
    params = []
    for case in iter_robot_cases(MANIFEST_PATH, base_mode=base_mode):
        spec = case["spec"]
        marks = [
            pytest.mark.cuda_equivalence,
            pytest.mark.developer_only,
            pytest.mark.robot_smoke,
        ]
        if base_mode == "floating":
            marks.append(pytest.mark.floating_base)
        params.append(
            pytest.param(
                spec,
                base_mode,
                id=f"{spec.robot_id}-{base_mode}",
                marks=marks,
            )
        )
    return params


def build_fixed_cuda_case_params():
    return build_cuda_case_params("fixed")


def build_floating_cuda_case_params():
    return build_cuda_case_params("floating")


def build_flagship_cell_params(base_mode: str):
    """One pytest.param per flagship cell: (spec, base_mode, cell, num_threads).

    The id is ``<robot>-<base>-<cell_id>-threads<N|suggested>``, the same id the
    stacked parametrize decorators produced before 2026-10-15, so the receipts,
    the manifest and the durations ledger carry over. Building the product here
    lets FLAGSHIP_DECOLLECTED_CELLS remove a single (robot, base, cell, threads)
    point instead of skipping it at run time."""
    params = []
    for case in build_cuda_case_params(base_mode):
        spec = case.values[0]
        for cell in FLAGSHIP_SPLIT_CELLS:
            for num_threads in _thread_counts():
                if (spec.robot_id, base_mode, cell.cell_id, num_threads) in FLAGSHIP_DECOLLECTED_CELLS:
                    continue
                thread_id = "suggested" if num_threads == 0 else str(num_threads)
                params.append(
                    pytest.param(
                        spec, base_mode, cell, num_threads,
                        id=f"{spec.robot_id}-{base_mode}-{cell.cell_id}-threads{thread_id}",
                        marks=case.marks,
                    )
                )
    return params


def _header_cache_key(
    project_model,
    resolved_model,
    include_homogenous_transforms: bool,
    codegen_algorithm_list=None,
    dtype: str = "float",
) -> str:
    urdf_path = Path(resolved_model.urdf_path)
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "kind": "grid_header",
        "robot_id": project_model.spec.robot_id,
        "base_mode": project_model.base_mode,
        "nq": project_model.nq,
        "nv": project_model.nv,
        "urdf_path": str(urdf_path),
        "urdf_hash": _hash_file(urdf_path) if urdf_path.exists() else "missing",
        "robot_description_revision": resolved_model.revision,
        "codegen_hash": _hash_tree(REPO_ROOT / "grid_codegen", (".py",)),
        # GLASS is vendored into the header at codegen time, so its commit is a
        # codegen input — fold it in so a GLASS bump invalidates stale headers.
        "glass_commit": _glass_commit(),
        "target_shared_mem_bytes": os.environ.get("GRID_CUDA_TARGET_SHARED_MEM_BYTES", "default"),
        "shared_mem_type_size_bytes": os.environ.get("GRID_CUDA_SHARED_MEM_TYPE_SIZE_BYTES", "default"),
        "codegen_profile": os.environ.get("GRID_CODEGEN_PROFILE", "all"),
        # 2026-09-16: the mjx toggle changes a floating non-mimic robot's
        # emission wholesale, but was MISSING from this key — the pin-only and
        # with-mjx flavors collided under one cache entry (whichever context
        # populated first poisoned the other; exposed when header-key replay
        # records failed to round-trip on an unchanged tree, guide §7.z14).
        "enable_mujoco_kernels": os.environ.get("GRID_ENABLE_MUJOCO_KERNELS", "default"),
        # every generation-time env knob (grid_codegen/env_knobs.py), 2026-09-24
        "generation_env": generation_env(),
        # Mimic robots codegen a reduced algorithm list (fixed vs floating differ
        # in which gradients are emitted); fold the ACTUAL list into the key so
        # their headers never collide with a full-"all" header or each other.
        "mimic_algorithm_list": (
            (
                MIMIC_CODEGEN_ALGORITHM_LIST_FLOATING
                if project_model.base_mode == "floating"
                else MIMIC_CODEGEN_ALGORITHM_LIST_FIXED
            )
            if _robot_has_mimic_joints(project_model) else None
        ),
        "include_homogenous_transforms": include_homogenous_transforms,
        "debug_mode": False,
        "need_print_mat": True,
        "file_namespace": "grid",
    }
    # Value-only / subset headers (e.g. test_cuda_floating_values_equivalence builds a
    # gradient-free header so a gradient build break can't mask value bugs) get a DISTINCT
    # key so they never collide with the full-"all" header. Added ONLY when set, so the
    # default (None) key is byte-identical to the historical full-header key.
    if codegen_algorithm_list is not None:
        payload["codegen_algorithm_list"] = sorted(codegen_algorithm_list)
    # fp64 (2026-10-15): the codegen dtype="double" knob re-derives every spill
    # tier at sizeof(double), so a double header must never alias the float one.
    # Added ONLY for double, so the float key stays byte-identical.
    if dtype != "float":
        payload["dtype"] = dtype
    return _stable_json_hash(payload)


def _run_gen_all_code(
    codegen,
    project_model,
    output_path,
    include_homogenous_transforms,
    codegen_algorithm_list=None,
):
    """Codegen the header, selecting the mimic-safe (non-gradient) algorithm
    list for mimic robots so the G0 gradient-refusal guard isn't tripped.

    ``codegen_algorithm_list`` (non-mimic only) emits a SUBSET header — used by the
    value-only floating test to build a gradient-free header so a gradient codegen
    break (e.g. unresolved crba_inner) can never again mask a value bug. Mimic robots
    keep their own reduced list (the mimic guard takes precedence)."""
    kwargs = dict(
        include_homogenous_transforms=include_homogenous_transforms,
        output_path=str(output_path),
    )
    if _robot_has_mimic_joints(project_model):
        # Fixed-base mimic includes ID/FD gradients (P3) + ee pose grad/hessian
        # (B2-ee). Floating-base mimic includes ID/FD gradients (B1) + ee pose
        # grad/hessian (B2-ee FLOATING, 2026-05-31; floating root = 6 singleton
        # velocity-slot fills, orthogonal to the 1-DoF mimic alpha fold).
        if project_model.base_mode == "floating":
            kwargs["algorithm_list"] = MIMIC_CODEGEN_ALGORITHM_LIST_FLOATING
        else:
            kwargs["algorithm_list"] = MIMIC_CODEGEN_ALGORITHM_LIST_FIXED
    elif codegen_algorithm_list is not None:
        kwargs["algorithm_list"] = list(codegen_algorithm_list)
    codegen.gen_all_code(**kwargs)


def _generate_grid_header(
    project_model, resolved_model, build_dir: Path, config, codegen_algorithm_list=None,
    dtype: str = "float",
) -> tuple[Path, str]:
    """``dtype`` ("float" | "double") is the codegen scalar: "double" generates the
    fp64_alpha lane's header (GRiDCodeGenerator(dtype="double"), the knob
    bindings/grid_rbd/_compile.py uses for dtype="float64" builds) under its own
    cache key. The default "float" is the receipt's path, byte-identical to before."""
    header_path = build_dir / "grid.cuh"
    include_homogenous_transforms = True
    header_key = _header_cache_key(
        project_model,
        resolved_model,
        include_homogenous_transforms=include_homogenous_transforms,
        codegen_algorithm_list=codegen_algorithm_list,
        dtype=dtype,
    )
    codegen_kwargs = {} if dtype == "float" else {"dtype": dtype}
    if not _cache_enabled():
        record_cache_event("header", "bypass")
        _progress(config, f"generating header for {project_model.spec.robot_id}-{project_model.base_mode}")
        codegen = GRiDCodeGenerator(
            project_model.robot,
            DEBUG_MODE=False,
            NEED_PRINT_MAT=True,
            FILE_NAMESPACE="grid",
            **codegen_kwargs,
        )
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            _run_gen_all_code(
                codegen, project_model, header_path, include_homogenous_transforms,
                codegen_algorithm_list=codegen_algorithm_list,
            )
        return header_path, header_key

    cached_dir = _cache_root() / "headers" / header_key
    cached_header = cached_dir / "grid.cuh"
    with _cache_key_lock("headers", header_key):
        if cached_header.exists():
            record_cache_event("header", "hit")
            shutil.copyfile(cached_header, header_path)
            _progress(config, f"header cache hit: {project_model.spec.robot_id}-{project_model.base_mode} key={header_key[:12]}")
            return header_path, header_key

        record_cache_event("header", "miss")
        _progress(config, f"generating header for {project_model.spec.robot_id}-{project_model.base_mode} cache miss key={header_key[:12]}")
        cached_dir.mkdir(parents=True, exist_ok=True)
        codegen = GRiDCodeGenerator(
            project_model.robot,
            DEBUG_MODE=False,
            NEED_PRINT_MAT=True,
            FILE_NAMESPACE="grid",
            **codegen_kwargs,
        )
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            _run_gen_all_code(
                codegen, project_model, cached_header, include_homogenous_transforms,
                codegen_algorithm_list=codegen_algorithm_list,
            )
        (cached_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema": CACHE_SCHEMA_VERSION,
                    "robot_id": project_model.spec.robot_id,
                    "base_mode": project_model.base_mode,
                    "target_shared_mem_bytes": os.environ.get("GRID_CUDA_TARGET_SHARED_MEM_BYTES", "default"),
                    "shared_mem_type_size_bytes": os.environ.get("GRID_CUDA_SHARED_MEM_TYPE_SIZE_BYTES", "default"),
                    "dtype": dtype,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        shutil.copyfile(cached_header, header_path)
        return header_path, header_key


def _compile_runner(
    build_dir: Path,
    *,
    floating_base: bool = False,
    skip_gradients: bool = False,
    skip_eepose_gradients: bool = False,
    run_tokens=None,
    config=None,
    dtype: str = "float",
) -> tuple[Path, list[str]]:
    """``dtype`` ("float" | "double") names the scalar the header in ``build_dir``
    was generated for. The runner source instantiates both ``run<float>`` and
    ``run<double>`` and picks one at run time (GRID_EQUIV_T), so the compile
    command is the same; the executable key folds the dtype so a double runner
    never aliases a float one even when their header bytes agree."""
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc was not found; install CUDA Toolkit to run CUDA equivalence tests.")

    arch = _detect_cuda_arch()
    nvcc_version = _nvcc_version_text()
    _cache_verbose(config, "nvcc version: " + nvcc_version.splitlines()[-1])
    cxx_standard, linalg_flags, linalg_backend_note = _linalg_backend_compile_flags(arch)
    # The shared list (grid_codegen/nvcc_flags.py): the runner is compiled the way
    # the Python wrapper compiles a robot library. It is part of the runner key
    # below, so a GRID_NVCC_FP_FLAGS override builds its own executable.
    shared_flags = kernel_flags()
    assert shared_flags[0] == cxx_standard
    compile_flags = [*shared_flags, *linalg_flags]
    l2_persisting = os.environ.get("GRID_CUDA_ENABLE_L2_PERSISTING")
    l2_define = int(l2_persisting) if l2_persisting is not None else 0
    enable_floating_eepose_hessian = int(
        floating_base and "end_effector_pose_hessian" in _floating_algorithm_selection()
    )
    runner_key = _stable_json_hash(
        {
            "schema": CACHE_SCHEMA_VERSION,
            "kind": "cuda_equivalence_runner",
            # CONTENT-keyed on the exact header bytes the exe embeds (2026-08-19,
            # user-ratified): the input-side header cache key folds the whole
            # grid_codegen tree hash, so keying the exe on it forced a full exe
            # recompile for EVERY codegen edit — even byte-identical-output ones
            # (a comment fix cost a ~15h cold pass). The header cache stays
            # input-keyed (regeneration is the cheap CPU half); the exe — the
            # expensive nvcc half — re-keys only when its actual input bytes do.
            "header_content_hash": _hash_file(build_dir / "grid.cuh"),
            "runner_source_hash": _hash_file(RUNNER_SOURCE),
            "select_header_hash": _hash_file(SELECT_HEADER),
            "cuda_arch": arch,
            "nvcc_version": nvcc_version,
            "floating_base": bool(floating_base),
            "l2_persisting": l2_define,
            "floating_eepose_hessian": enable_floating_eepose_hessian,
            "skip_gradients": bool(skip_gradients),
            "skip_eepose_gradients": bool(skip_eepose_gradients),
            # Split mode: the RUN_<X> token set gates the runner to a single algo (or
            # tight group). Fold it into the key so each cell's executable is distinct.
            "run_tokens": sorted(run_tokens) if run_tokens else None,
            "compile_flags": compile_flags,
            # fp64 (2026-10-15): added ONLY for double, so the float key is byte-identical.
            **({} if dtype == "float" else {"dtype": dtype}),
        }
    )

    # One writer per key (see _cache_key_lock); readers wait for an in-flight build
    # instead of racing it or seeing a half-written executable.
    lock = _cache_key_lock("runners", runner_key) if _cache_enabled() else contextlib.nullcontext()
    with lock:
        if _cache_enabled():
            compile_dir = _cache_root() / "runners" / runner_key
            executable = compile_dir / "cuda_equivalence_runner.exe"
            if executable.exists():
                record_cache_event("runner", "hit")
                _progress(config, f"runner cache hit: arch=sm_{arch} floating={int(floating_base)} l2={l2_define} linalg={linalg_backend_note} eepose_hessian={enable_floating_eepose_hessian} key={runner_key[:12]}")
                cmd = [str(executable)]
                return executable, cmd
            record_cache_event("runner", "miss")
            compile_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(build_dir / "grid.cuh", compile_dir / "grid.cuh")
        else:
            record_cache_event("runner", "bypass")
            compile_dir = build_dir
            executable = compile_dir / "cuda_equivalence_runner.exe"

        runner_copy = compile_dir / RUNNER_SOURCE.name
        shutil.copyfile(RUNNER_SOURCE, runner_copy)
        # The runner #includes "grid_runner_select.cuh"; copy it next to the runner so
        # the isolated-dir compile (cwd=compile_dir) resolves it.
        shutil.copyfile(SELECT_HEADER, compile_dir / SELECT_HEADER.name)

        defines = [f"-DGRID_CUDA_FLOATING_BASE={1 if floating_base else 0}"]
        if l2_persisting is not None:
            defines.append(f"-DGRID_CUDA_ENABLE_L2_PERSISTING={l2_define}")
        # Mimic robots emit no gradient algorithms (G0 guard); compile the runner
        # without its gradient calls so it links against the gradient-free header.
        if skip_gradients:
            defines.append("-DGRID_RUNNER_SKIP_GRADIENTS=1")
        # ee_pose gradient/hessian (kinematic) land in a later mimic phase (P4) than
        # the dynamics gradients id_du/fd_du (P3). Fixed-base mimic skips ONLY the
        # ee_pose gradients (keeps id_du/fd_du); floating mimic skips all gradients.
        if skip_eepose_gradients and not skip_gradients:
            defines.append("-DGRID_RUNNER_SKIP_EEPOSE_GRADIENTS=1")
        # Split mode: gate the runner to a single algorithm (or tight group). The RUN
        # tokens fully control which per-algo blocks compile (every unlisted RUN_<X>
        # defaults to 0 under GRID_RUN_SPLIT), so a broken/absent kernel in another algo
        # can't void this cell (Bug-A isolation). Pairs with a subset header
        # (codegen_algorithm_list) so the TU is tiny + fast (~2s vs >6m for the full
        # header). Split gating supersedes the coarse SKIP_GRADIENTS flags, so those stay
        # off (False) whenever run_tokens is set.
        if run_tokens:
            defines.append("-DGRID_RUN_SPLIT")
            for token in sorted(run_tokens):
                defines.append(f"-D{token}=1")

        cmd = [
            nvcc,
            *shared_flags,
            *defines,
            *linalg_flags,
            "-gencode",
            f"arch=compute_{arch},code=sm_{arch}",
            "-gencode",
            f"arch=compute_{arch},code=compute_{arch}",
            "-o",
            str(executable) + ".partial",
            str(runner_copy),
        ]
        _progress(config, f"compiling runner arch=sm_{arch} floating={int(floating_base)} l2={l2_define} linalg={linalg_backend_note} eepose_hessian={enable_floating_eepose_hessian} cache_key={runner_key[:12]}")
        result = subprocess.run(cmd, cwd=compile_dir, capture_output=True, text=True)
        if result.returncode == 0:
            os.replace(str(executable) + ".partial", executable)
        if result.returncode != 0:
            pytest.fail(
                "CUDA equivalence runner compilation failed.\n"
                "⚠ COVERAGE VOID: this runner compiles ALL of its algorithms into one executable, so this\n"
                "  build failure means NONE of them were validated for this robot/base. Fixing the compile\n"
                "  is NECESSARY BUT NOT SUFFICIENT — the value/correctness of EVERY algorithm in this runner\n"
                "  is UNVERIFIED until it builds and the comparison runs. (This is exactly how Bug A hid: a\n"
                "  `crba_inner` build break masked a latent forward_dynamics VALUE bug. After fixing a build\n"
                "  error here, RE-RUN and treat any newly-reachable mismatch as a real, previously-masked bug.\n"
                "  The VALUE algos also have an isolated home in test_cuda_floating_values_equivalence.py.)\n"
                f"Command: {' '.join(cmd)}\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )
        if _cache_enabled():
            (compile_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema": CACHE_SCHEMA_VERSION,
                        "header_content_hash": _hash_file(compile_dir / "grid.cuh"),
                        "arch": arch,
                        "floating_base": bool(floating_base),
                        "l2_persisting": l2_define,
                        "floating_eepose_hessian": enable_floating_eepose_hessian,
                        "linalg_backend": linalg_backend_note,
                        "compile_flags": compile_flags,
                        "cmd": cmd,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
        return executable, cmd


def _runner_env(dtype: str = "float") -> dict | None:
    """The runner's environment for ``dtype``: None (inherit) for float, the
    inherited environment plus GRID_EQUIV_T=double for the fp64_alpha lane."""
    if dtype == "float":
        return None
    env = dict(os.environ)
    env["GRID_EQUIV_T"] = dtype
    return env


def _run_runner(executable: Path, sample_input: str, compile_cmd: list[str], num_threads: int | None = None,
                env: dict | None = None, config=None) -> str:
    """Run one compiled runner on ``sample_input`` and return its stdout.

    ``config`` (the pytest config, optional) routes the runner's ``[launch]`` stderr
    lines to the progress log: cuda_equivalence_runner.cu prints one per kernel
    launch with the effective block width, the requested width and the kernel's
    cudaFuncAttributes cap, so a receipt records the width each cell really ran at
    (at the suggested point that is the production clamp, see
    grid_runner_launch_threads)."""
    argv = [str(executable)]
    if num_threads is not None:
        argv.append(str(num_threads))
    result = subprocess.run(
        argv,
        input=sample_input,
        cwd=executable.parent,
        capture_output=True,
        text=True,
        env=env,
    )
    for line in result.stderr.splitlines():
        if line.startswith("[launch] "):
            _progress(config, f"{executable.name}: {line}")
    combined_output = f"{result.stdout}\n{result.stderr}".lower()
    if result.returncode != 0:
        if any(pattern in combined_output for pattern in GPU_UNAVAILABLE_PATTERNS):
            pytest.skip(
                "CUDA runtime is unavailable in this environment. "
                "Run on a GPU-enabled machine with:\n"
                "  nvcc --version\n"
                "  nvidia-smi\n"
                "  .venv/bin/python -m pytest test/cuda_equivalents "
                "-m cuda_equivalence -vv\n"
                "If it still fails, report the pytest output plus this compile command:\n"
                f"  {' '.join(compile_cmd)}"
            )
        # A kernel whose most-spilled smem request still exceeds this GPU's
        # per-block cap physically cannot launch here — a hardware limit, not a
        # correctness bug. Skip honestly (self-heals if a future spill makes it
        # fit). Known case: the h1_2 body-frame IDSVA-SO inner is aliased so its
        # ancestor-pair scratch can't be independently spilled (168784 B > the
        # ~101 KB cap); h1_2's PRODUCTION SO path is world-frame, which fits and
        # passes. Closing the body-frame gap = the deferred de-alias refactor in
        # docs/design_history/idsva_so_inner_refactor_notes.md (gated on the perf sweep).
        if "shared-memory request" in combined_output and "this device supports" in combined_output:
            pytest.skip(
                "Kernel shared-memory request exceeds this GPU's per-block cap even "
                "at the most-spilled tier (hardware limit, not a bug). See:\n"
                f"  stderr: {result.stderr.strip()}\n"
                "For the body-frame IDSVA-SO case this is the deferred ancestor-scratch "
                "de-alias (docs/design_history/idsva_so_inner_refactor_notes.md); world-frame is the "
                "production path and fits."
            )
        # Register-pressure launch limit at an EXPLICIT thread count: a kernel
        # whose regs/thread * threads exceeds the 64K-register block budget cannot
        # launch at that width. Since 2026-10-15 the "suggested" point (num_threads
        # 0) clamps every launch to the kernel's real maxThreadsPerBlock, exactly as
        # the production host wrappers and bindings do, so this can no longer fire
        # there; only the unclamped explicit points (32 / 96 / 100, which probe the
        # cap on purpose) can reach it. It is a hardware launch limit, not a
        # correctness bug: skip honestly, and de-collect the point with the measured
        # cap (the runner's `[launch]` line prints kernel_cap) if it recurs, so the
        # receipt baseline stays free of expected skips.
        if "too many resources requested for launch" in combined_output:
            pytest.skip(
                "Kernel exceeds this GPU's per-block register budget at this explicit "
                "thread count (hardware launch limit, not a bug; the suggested point "
                "clamps to the kernel cap like production). De-collect the point with "
                "the measured kernel_cap if this recurs.\n"
                f"  stderr: {result.stderr.strip()}"
            )
        pytest.fail(
            "CUDA equivalence runner failed at runtime.\n"
            f"Command: {executable}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result.stdout


def _run_samples(executable: Path, compile_cmd: list[str], stdins: list[str], num_threads: int | None = None,
                 env: dict | None = None, config=None) -> list[dict]:
    """The parsed runner output of each input, from one process.

    The runner reads samples until its input ends and prints NEXT_SAMPLE between
    them, so a case creates one CUDA context per thread count, not one per sample."""
    stdout = _run_runner(executable, "".join(stdins), compile_cmd, num_threads=num_threads,
                         env=env, config=config)
    blocks = stdout.split("NEXT_SAMPLE\n")
    assert len(blocks) == len(stdins), (
        f"the runner answered {len(blocks)} of {len(stdins)} samples")
    return [_parse_runner_output(block) for block in blocks]


def _assert_order_independent(executable: Path, compile_cmd: list[str], stdins: list[str], outputs: list[dict],
                              num_threads: int | None = None, env: dict | None = None, config=None) -> None:
    """A sample's reply must not depend on the samples the process ran before it.

    A batched launch keeps one process, one CUDA context and the runner's
    buffers for all samples. This reruns the first and the last sample as
    last, first, last. Every named block must have the same parsed numeric
    values as the original reply. Matching NaNs and signed zeros compare equal."""
    if len(stdins) < 2:
        return
    order = (len(stdins) - 1, 0, len(stdins) - 1)
    replies = _run_samples(executable, compile_cmd, [stdins[i] for i in order],
                           num_threads=num_threads, env=env, config=config)
    for position, (index, reply) in enumerate(zip(order, replies)):
        assert reply.keys() == outputs[index].keys(), (
            f"sample {index} at position {position}: blocks differ from its batched reply")
        for name, block in reply.items():
            assert np.array_equal(block, outputs[index][name], equal_nan=True), (
                f"sample {index} at position {position} of the reordered launch: {name} differs "
                f"from the batched launch")


def _thread_counts() -> tuple[int, ...]:
    """Block thread counts to sweep each CUDA equivalence case over.

    Defaults to a single warp (32), a non-multiple of 32 (96) to exercise partial
    trailing warps, the sentinel 0 = the robot's MAX_PERF_LEVEL_THREADS (the count real
    GRiD usage launches at, resolved DYNAMICALLY in the runner from the generated
    header — never hardcoded, since it varies per robot: iiwa14=352, go2=288,
    g1/h1_2=512), and one session-random multi-warp count. The runner clamps every
    requested count to MAX_PERF_LEVEL_THREADS (the kernels' __launch_bounds__ cap);
    at the sentinel it further clamps each launch to that kernel's real
    maxThreadsPerBlock (cudaFuncGetAttributes), which is the production launch
    (the host wrappers and bindings clamp the same way). Explicit counts are
    launched as requested.
    Sweeping thread counts catches thread-count-dependent races (missing
    __syncthreads between a write phase and a read/accumulate phase that happens
    to be correct only within a single warp) that a fixed 32-thread launch hides.
    Override via GRID_CUDA_THREAD_COUNTS (comma-separated ints, "suggested" for the
    MAX_PERF_LEVEL_THREADS sentinel, or "random" for a fresh multi-warp value)."""
    raw = os.environ.get("GRID_CUDA_THREAD_COUNTS")
    if raw:
        counts = []
        for part in raw.split(","):
            part = part.strip().lower()
            if not part:
                continue
            if part == "random":
                counts.append(_random_thread_count())
            elif part == "suggested":
                counts.append(0)
            else:
                counts.append(int(part))
        return tuple(dict.fromkeys(counts)) or (32,)
    # DETERMINISTIC default (xdist-safe): a single warp (32), a multi-warp count
    # (96), a fixed NON-multiple-of-32 (100 = 3 warps + 4) to exercise a partial
    # trailing warp, and the sentinel 0 = MAX_PERF_LEVEL_THREADS. The default MUST
    # be deterministic across processes — pytest-xdist workers each call this and
    # any per-process randomness makes them collect different test ids ("Different
    # tests were collected between gw0 and gwN"). Time-varying partial-warp fuzzing
    # stays available as the explicit opt-in GRID_CUDA_THREAD_COUNTS=...,random.
    return (32, 96, 100, 0)


def _random_thread_count() -> int:
    # A session-fresh multi-warp count that is not a multiple of 32, so a
    # trailing partial warp is always present. Seeded from os.urandom so each
    # run probes a different count over time; callers print the chosen value
    # (reproduce via their env override). Pass it to the runner at RUNTIME, never
    # as a -D flag: that re-keys the content-keyed executable cache every session.
    rng = random.Random()
    return rng.choice([n for n in range(33, 480) if n % 32 != 0])


def _random_sample_count() -> int:
    raw_count = os.environ.get("GRID_CUDA_RANDOM_SAMPLES")
    if raw_count is None:
        return DEFAULT_RANDOM_SAMPLE_COUNT
    try:
        return max(0, int(raw_count))
    except ValueError as exc:
        raise ValueError("GRID_CUDA_RANDOM_SAMPLES must be an integer.") from exc


def _floating_algorithm_selection() -> tuple[str, ...]:
    """The floating flagship's algorithm selection: every FLOATING_CUDA_ALGORITHMS
    entry by default. GRID_CUDA_FLOATING_ALGORITHMS is a narrowing override (a
    comma list drawn from FLOATING_CUDA_CANDIDATE_ALGORITHMS, or "all")."""
    raw = os.environ.get("GRID_CUDA_FLOATING_ALGORITHMS")
    if not raw:
        return FLOATING_CUDA_ALGORITHMS
    if raw.strip().lower() == "all":
        return FLOATING_CUDA_CANDIDATE_ALGORITHMS
    requested = tuple(part.strip() for part in raw.split(",") if part.strip())
    unknown = sorted(set(requested) - set(FLOATING_CUDA_CANDIDATE_ALGORITHMS))
    if unknown:
        raise ValueError(
            "GRID_CUDA_FLOATING_ALGORITHMS contained unsupported names: "
            + ", ".join(unknown)
        )
    return requested


# Value-only subset (no gradients, no second-order kernels). Used to NUMERICALLY
# validate a spilled VALUE-algo rung (e.g. crba's s_M output-spill) under a forced
# low GRID_CUDA_TARGET_SHARED_MEM_BYTES WITHOUT also deep-spilling idsva_so/fdsva_so
# — a low global target makes the SO kernels' 4*NV^3 contract spill pathologically
# (nvcc cicc stalls for >1h). Emitting only the value block keeps the SO kernels out
# of the header entirely, so the forced-spill rung of crba/minv/fd/aba/ee_pose can be
# exercised cheaply. Opt in via GRID_CUDA_CODEGEN_SUBSET=value (or a comma list of
# codegen algorithm keys). These are exactly the kernels cuda_equivalence_runner.cu
# launches unconditionally with GRID_RUNNER_SKIP_GRADIENTS=1.
_VALUE_ONLY_CODEGEN = [
    "inverse_dynamics", "minv", "forward_dynamics", "aba", "crba", "end_effector_pose",
]
_VALUE_ONLY_COMPARE = (
    "inverse_dynamics", "minv", "forward_dynamics", "aba", "crba", "end_effector_pose",
)


def _codegen_subset_from_env():
    """Optional value-only SUBSET header request (GRID_CUDA_CODEGEN_SUBSET).

    Returns (codegen_algorithm_list, compare_algorithms) or (None, None) when unset.
    `value`/`value-only` -> the gradient-free value block; otherwise a comma list of
    codegen keys (the compare set is then the intersection with the value block, since
    the runner only emits the value kernels under the derived SKIP_GRADIENTS)."""
    raw = os.environ.get("GRID_CUDA_CODEGEN_SUBSET")
    if not raw:
        return None, None
    if raw.strip().lower() in ("value", "value-only", "value_only"):
        return list(_VALUE_ONLY_CODEGEN), _VALUE_ONLY_COMPARE
    requested = [part.strip() for part in raw.split(",") if part.strip()]
    compare = tuple(a for a in _VALUE_ONLY_COMPARE if a in set(requested))
    return requested, compare


def _parse_sample_names(raw: str) -> set[str] | None:
    if raw.strip().lower() == "all":
        return None
    return {part.strip() for part in raw.split(",") if part.strip()}


def _sample_name_selection(base_mode: str) -> SampleSelection:
    raw = os.environ.get("GRID_CUDA_SAMPLE_NAMES")
    if raw:
        return SampleSelection(_parse_sample_names(raw), True, True)
    if base_mode == "floating":
        raw = os.environ.get("GRID_CUDA_FLOATING_SAMPLE_NAMES")
        if not raw:
            # zero-ONLY coverage hid a real runner bug for weeks (the floating
            # q_qd_u pack sheared qd/u by one slot — invisible at the zero
            # state, ~100% wrong on any energetic one; caught + fixed
            # 2026-07-30). Keep a deterministic non-zero set in the default so
            # a tau/qd-dependent break can never hide behind the zero state
            # again: velocity_only (qd path), mixed_sign (tau path),
            # floating_quat_mixed (non-identity base quaternion),
            # floating_quat_positive (axis-permutation base rotation: exact-zero
            # X0 diagonal, 7.z33). These are CORNER samples, so the selection
            # must build them: with include_corner_samples=False every name but
            # "zero" silently matched nothing (2026-09-30; 7.z32 hid behind it).
            return SampleSelection(
                set(FLOATING_DEFAULT_SAMPLE_NAMES), True, False,
            )
        return SampleSelection(_parse_sample_names(raw), True, True)
    return SampleSelection(None, False, False)


def _stable_robot_seed(robot_id: str) -> int:
    return 1000 + sum((index + 1) * ord(char) for index, char in enumerate(robot_id))


def _joint_position_bounds(project_model, low: float, high: float):
    if not project_model.nq:
        return 0, np.zeros((0, 2), dtype=np.float64), 0
    joint_offset = 7 if project_model.base_mode == "floating" else 0
    joint_count = project_model.nq - joint_offset
    skip_joint_ids = 1 if project_model.base_mode == "floating" else 0
    bounds = _joint_ranges(
        project_model.robot,
        joint_count,
        low,
        high,
        skip_joint_ids=skip_joint_ids,
    )
    return joint_offset, bounds, joint_count


def _bounded_joint_values(bounds: np.ndarray, preferred: np.ndarray) -> np.ndarray:
    if bounds.size == 0:
        return np.zeros(0, dtype=np.float64)
    return np.clip(preferred.astype(np.float64), bounds[:, 0], bounds[:, 1])


def _alternating_values(count: int, magnitude: float) -> np.ndarray:
    signs = np.where(np.arange(count) % 2 == 0, 1.0, -1.0)
    return signs.astype(np.float64) * magnitude


def _set_floating_base(q: np.ndarray, quat_xyzw: np.ndarray, translation=None) -> None:
    if translation is None:
        translation = np.zeros(3, dtype=np.float64)
    quat_xyzw = np.asarray(quat_xyzw, dtype=np.float64)
    quat_xyzw = quat_xyzw / np.linalg.norm(quat_xyzw)
    q[0:3] = np.asarray(translation, dtype=np.float64)
    q[3:7] = quat_xyzw


def _make_cuda_corner_samples(project_model) -> list[DynamicsSample]:
    samples: list[DynamicsSample] = []
    joint_offset, bounds, joint_count = _joint_position_bounds(project_model, -0.6, 0.6)

    def make_sample(name: str, joint_values, qd_values, qdd_values, quat=None, translation=None):
        q = np.zeros(project_model.nq, dtype=np.float64)
        if project_model.base_mode == "floating":
            _set_floating_base(
                q,
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64) if quat is None else quat,
                translation=translation,
            )
        if joint_count:
            q[joint_offset:] = _bounded_joint_values(bounds, np.asarray(joint_values, dtype=np.float64))
        qd = np.asarray(qd_values, dtype=np.float64)
        qdd = np.asarray(qdd_values, dtype=np.float64)
        samples.append(DynamicsSample(name=name, q=q, qd=qd, qdd=qdd))

    positive_joints = np.full(joint_count, 0.2, dtype=np.float64)
    negative_joints = np.full(joint_count, -0.2, dtype=np.float64)
    mixed_joints = _alternating_values(joint_count, 0.25)
    tiny_joints = _alternating_values(joint_count, 1e-7)
    nominal_joints = _alternating_values(joint_count, 0.15)
    if joint_count:
        spans = bounds[:, 1] - bounds[:, 0]
        near_low = bounds[:, 0] + 0.1 * spans
        near_high = bounds[:, 1] - 0.1 * spans
        near_limit_joints = np.where(np.arange(joint_count) % 2 == 0, near_high, near_low)
    else:
        near_limit_joints = np.zeros(0, dtype=np.float64)

    make_sample(
        "positive",
        positive_joints,
        np.full(project_model.nv, 0.35, dtype=np.float64),
        np.full(project_model.nv, 0.75, dtype=np.float64),
        translation=np.array([0.05, 0.04, 0.03], dtype=np.float64),
    )
    make_sample(
        "negative",
        negative_joints,
        np.full(project_model.nv, -0.35, dtype=np.float64),
        np.full(project_model.nv, -0.75, dtype=np.float64),
        translation=np.array([-0.05, -0.04, -0.03], dtype=np.float64),
    )
    make_sample(
        "mixed_sign",
        mixed_joints,
        _alternating_values(project_model.nv, 0.45),
        -_alternating_values(project_model.nv, 0.9),
        translation=np.array([0.04, -0.03, 0.02], dtype=np.float64),
    )
    make_sample(
        "tiny",
        tiny_joints,
        _alternating_values(project_model.nv, 1e-7),
        -_alternating_values(project_model.nv, 1e-7),
    )
    make_sample(
        "velocity_only",
        nominal_joints,
        _alternating_values(project_model.nv, 0.55),
        np.zeros(project_model.nv, dtype=np.float64),
    )
    make_sample(
        "accel_or_torque_only",
        nominal_joints,
        np.zeros(project_model.nv, dtype=np.float64),
        _alternating_values(project_model.nv, 1.1),
    )
    make_sample(
        "near_limit",
        near_limit_joints,
        _alternating_values(project_model.nv, 0.25),
        _alternating_values(project_model.nv, 0.5),
    )
    if project_model.base_mode == "floating":
        make_sample(
            "floating_quat_identity",
            nominal_joints,
            _alternating_values(project_model.nv, 0.25),
            _alternating_values(project_model.nv, 0.5),
            quat=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            translation=np.array([0.02, -0.01, 0.03], dtype=np.float64),
        )
        make_sample(
            "floating_quat_positive",
            positive_joints,
            np.full(project_model.nv, 0.2, dtype=np.float64),
            np.full(project_model.nv, 0.4, dtype=np.float64),
            quat=np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64),
            translation=np.array([0.06, 0.02, 0.04], dtype=np.float64),
        )
        make_sample(
            "floating_quat_mixed",
            mixed_joints,
            _alternating_values(project_model.nv, 0.3),
            -_alternating_values(project_model.nv, 0.6),
            quat=np.array([-0.35, 0.2, -0.5, 0.75], dtype=np.float64),
            translation=np.array([-0.03, 0.05, -0.02], dtype=np.float64),
        )
    return samples


def _build_cuda_samples(
    project_model,
    random_count: int | None = None,
    *,
    include_corner_samples: bool = False,
):
    samples = list(build_dynamics_samples(project_model))
    if include_corner_samples:
        samples.extend(_make_cuda_corner_samples(project_model))
    if random_count is None:
        random_count = _random_sample_count()

    rng = np.random.default_rng(_stable_robot_seed(project_model.spec.robot_id))
    if project_model.nq:
        joint_offset = 7 if project_model.base_mode == "floating" else 0
        joint_count = project_model.nq - joint_offset
        skip_joint_ids = 1 if project_model.base_mode == "floating" else 0
        bounds = _joint_ranges(
            project_model.robot,
            joint_count,
            -0.75,
            0.75,
            skip_joint_ids=skip_joint_ids,
        )
    else:
        bounds = np.zeros((0, 2), dtype=np.float64)

    for sample_index in range(random_count):
        q = np.zeros(project_model.nq, dtype=np.float64)
        if project_model.base_mode == "floating":
            q[0:3] = rng.uniform(-0.35, 0.35, size=3)
            quat_xyzw = rng.uniform(-1.0, 1.0, size=4)
            quat_xyzw /= np.linalg.norm(quat_xyzw)
            q[3:7] = quat_xyzw.astype(np.float64)
            if bounds.size:
                q[7:] = rng.uniform(bounds[:, 0], bounds[:, 1]).astype(np.float64)
        elif project_model.nq:
            q = rng.uniform(bounds[:, 0], bounds[:, 1]).astype(np.float64)
        qd = rng.uniform(-1.5, 1.5, size=project_model.nv).astype(np.float64)
        qdd = rng.uniform(-2.5, 2.5, size=project_model.nv).astype(np.float64)
        samples.append(
            DynamicsSample(
                name=f"cuda_random_{sample_index}",
                q=q,
                qd=qd,
                qdd=qdd,
            )
        )
    return samples


def _sample_to_stdin(sample, dtype: str = "float") -> str:
    """Serialize a sample for the runner's stdin at the runner's precision.

    The runner parses every value as a double and casts it to T, so the floor is
    set here: float writes float32-rounded values at 9 significant digits (the
    receipt's path, unchanged), double writes the float64 values at 17 digits so
    the fp64_alpha lane's inputs carry full double precision."""
    if dtype == "double":
        np_dtype, fmt = np.float64, "{value:.17g}"
    else:
        np_dtype, fmt = np.float32, "{value:.9g}"
    values = [
        np.asarray(sample.q, dtype=np_dtype),
        np.asarray(sample.qd, dtype=np_dtype),
        np.asarray(sample.qdd, dtype=np_dtype),
    ]
    serialized_rows = (" ".join(fmt.format(value=value) for value in vec) for vec in values)
    return "\n".join(serialized_rows) + "\n"


def _parse_runner_output(stdout: str) -> dict[str, np.ndarray]:
    outputs = {}
    lines = iter(stdout.splitlines())
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("BEGIN "):
            raise AssertionError(f"Unexpected CUDA runner output line: {stripped}")
        _begin, name, rows, cols = stripped.split()
        rows = int(rows)
        cols = int(cols)
        matrix_rows = []
        for _ in range(rows):
            matrix_rows.append([float(value) for value in next(lines).split()])
        end = next(lines).strip()
        if end != f"END {name}":
            raise AssertionError(f"Expected END {name}, got: {end}")
        outputs[name] = np.asarray(matrix_rows, dtype=np.float64).reshape(rows, cols)
    return outputs


def _first_differing_block(a: str, b: str) -> str:
    """Name the first BEGIN/END block whose raw text differs between two runner
    outputs (used by the Inc6 run-to-run determinism gate to point at the culprit
    kernel). Falls back to a raw line index when block structure can't be paired."""
    def blocks(text):
        out = []
        lines = iter(text.splitlines())
        for line in lines:
            stripped = line.strip()
            if not stripped.startswith("BEGIN "):
                continue
            name = stripped.split()[1]
            rows = int(stripped.split()[2])
            body = [next(lines) for _ in range(rows)]
            next(lines)  # END
            out.append((name, "\n".join(body)))
        return out
    try:
        ba, bb = blocks(a), blocks(b)
        for (na, va), (nb, vb) in zip(ba, bb):
            if na != nb or va != vb:
                return na
        if len(ba) != len(bb):
            return "<block count differs>"
    except (StopIteration, ValueError):
        pass
    a_lines, b_lines = a.splitlines(), b.splitlines()
    for i, (la, lb) in enumerate(zip(a_lines, b_lines)):
        if la != lb:
            return f"<raw line {i}: {la!r} != {lb!r}>"
    return "<unknown>"


def _normalize_cuda_minv(matrix: np.ndarray) -> np.ndarray:
    normalized = matrix.copy()
    lower = np.tril(normalized, k=-1)
    upper = np.triu(normalized, k=1)
    if np.count_nonzero(np.abs(lower) > 1e-7) == 0:
        normalized = normalized + upper.T
    return normalized


def _model_inertia_is_degenerate(reference_model, nv):
    """True if the resolved model has effectively zero inertia (all-zero mass
    matrix). Indicates a broken URDF asset (e.g. rizon4's upstream flexiv xacro
    emits bare mass/inertia tags NOT wrapped in <inertial>, so every link parses
    massless) — the dynamics are physically undefined and the float32 CUDA path
    divides by the zero-mass structure (-> NaN). Not a GRiD bug; skip honestly.
    Self-heals if a corrected asset later resolves with real inertias."""
    try:
        mass = np.asarray(reference_model.crba(np.zeros(nv)), dtype=np.float64)
    except Exception:
        return False
    return bool(mass.size and np.max(np.abs(mass)) < 1e-12)


def _has_invertible_project_mass_matrix(reference_model, q, min_singular_value=1e-12):
    try:
        mass = np.asarray(reference_model.crba(q), dtype=np.float64)
        singular_values = np.linalg.svd(mass, compute_uv=False)
    except np.linalg.LinAlgError:
        return False
    if singular_values.size == 0:
        return False
    return bool(
        np.isfinite(singular_values).all()
        and singular_values[-1] > min_singular_value
    )


def _parser_joint_origin_model(resolved, build_dir):
    """The resolved model with each joint origin's rpy as URDFParser builds it.

    The parser sets a joint-origin angle within 1e-5 of a quarter turn to the
    exact quarter turn (``Joint._snap_to_pi_grid``); Pinocchio reads the URDF
    literally, so "1.5708" gives it a robot 3.7e-6 rad away from the generated
    one. Returns ``resolved`` unchanged when no joint origin moves."""
    from bs4 import BeautifulSoup
    from URDFParser.Joint import _snap_to_pi_grid

    soup = BeautifulSoup(Path(resolved.urdf_path).read_bytes(), "xml")
    changed = False
    for joint in soup.find_all("joint"):
        origin = joint.find("origin", recursive=False)
        if origin is None or not origin.has_attr("rpy") or len(origin["rpy"].split()) != 3:
            continue
        literal = [float(value) for value in origin["rpy"].split()]
        built = [float(_snap_to_pi_grid(value)) for value in literal]
        if built != literal:
            origin["rpy"] = " ".join(repr(value) for value in built)
            changed = True
    if not changed:
        return resolved
    path = build_dir / "oracle-parser-joint-origins.urdf"
    path.write_text(str(soup))
    return replace(resolved, urdf_path=str(path))


def _built_ee_hessian_oracle(spec, resolved, base_mode, build_dir):
    """Differentiate the geometry GRiD exports using independent Pinocchio FK."""
    from bs4 import BeautifulSoup
    from grid_rbd.conventions import built_geometry, kinematic_urdf

    # Read the same XML tree as URDFParser. Some simulator extensions (e.g.
    # Fetch's sensor:camera) have undeclared prefixes in the source asset.
    source = build_dir / "oracle-source.urdf"
    source.write_text(str(BeautifulSoup(Path(resolved.urdf_path).read_bytes(), "xml")))
    built = build_dir / "oracle-kinematics.urdf"
    built.write_text(kinematic_urdf(built_geometry(source)))
    # The export is the tree below the root. The adapter adds the free flyer
    # for floating cases; the caller keeps its inertial model for dynamics.
    return build_adapter(spec, replace(resolved, urdf_path=str(built)),
                         base_mode=base_mode, backend="pinocchio")


def _expected_output(reference_model, project_model, sample, name: str):
    # reference_model is the oracle (default pinocchio) for every algorithm, d2ee
    # included. EE targets are enumerated from the model-under-test `robot` so the
    # compared set matches what CUDA emits (the same names resolve in both backends).
    robot = project_model.robot
    zeros = np.zeros(reference_model.nv, dtype=np.float64)
    if name == "inverse_dynamics":
        return reference_model.inverse_dynamics(sample.q, sample.qd, zeros).reshape(1, -1)
    if name == "minv":
        return reference_model.minv(sample.q)
    if name == "forward_dynamics":
        return reference_model.forward_dynamics(sample.q, sample.qd, sample.qdd).reshape(
            1, -1
        )
    if name == "inverse_dynamics_gradient_q":
        return reference_model.inverse_dynamics_gradient(sample.q, sample.qd, zeros)[0]
    if name == "inverse_dynamics_gradient_qd":
        return reference_model.inverse_dynamics_gradient(sample.q, sample.qd, zeros)[1]
    if name == "forward_dynamics_gradient_q":
        return reference_model.forward_dynamics_gradient(sample.q, sample.qd, sample.qdd)[0]
    if name == "forward_dynamics_gradient_qd":
        return reference_model.forward_dynamics_gradient(sample.q, sample.qd, sample.qdd)[1]
    if name == "aba":
        return reference_model.aba(sample.q, sample.qd, sample.qdd).reshape(1, -1)
    if name == "crba":
        return reference_model.crba(sample.q)
    if name == "end_effector_pose":
        poses = []
        for jid in robot.get_leaf_nodes():
            target = robot.get_joint_by_id(jid).get_name()
            poses.append(reference_model.end_effector_pose(sample.q, target))
        return np.concatenate(poses, axis=0).reshape(1, -1)
    if name == "end_effector_pose_gradient":
        gradients = []
        for jid in robot.get_leaf_nodes():
            target = robot.get_joint_by_id(jid).get_name()
            gradient = reference_model.end_effector_pose_gradient(sample.q, target)
            gradients.append(np.asarray(gradient, dtype=np.float64).reshape(-1, order="F"))
        return np.concatenate(gradients, axis=0).reshape(1, -1)
    if name == "end_effector_pose_hessian":
        # d2ee uses the independent pinocchio oracle (default backend): one central
        # difference of pinocchio's analytic d/dv pose gradient (frame Jacobian plus
        # the rpy rate map), which agrees with the project's closed-form d2(pose)/dv2
        # to about 1e-10 on every manifest robot. The CUDA codegen mirrors the project's
        # closed form, so this comparison is an independent oracle, not buggy-vs-buggy.
        hessians = []
        for jid in robot.get_leaf_nodes():
            target = robot.get_joint_by_id(jid).get_name()
            hessian = reference_model.end_effector_pose_hessian(sample.q, target)
            hessians.append(np.asarray(hessian, dtype=np.float64).reshape(-1))
        return np.concatenate(hessians, axis=0).reshape(1, -1)
    raise ValueError(f"Unexpected CUDA output name: {name}")


def _cuda_tolerance(robot_id: str, algorithm: str, dtype: str = "float"):
    if dtype == "double":
        return CUDA_FP64_TOLERANCE
    return CUDA_ROBOT_ALGORITHM_TOLERANCES.get(
        (robot_id, algorithm), CUDA_DEFAULT_TOLERANCE
    )


# end_effector_pose is a per-leaf 6-vector [x, y, z, roll, pitch, yaw]: rows 0-2
# are position, rows 3-5 are the rpy orientation (angles). _expected_output
# flattens each algorithm differently, so the flat index -> "is orientation row"
# map differs per algorithm (see _expected_output for the exact reshapes):
#   end_effector_pose          : per leaf 6-vector, contiguous  -> block size 6,
#                                orientation = (idx % 6) in {3,4,5}
#   end_effector_pose_gradient : per leaf (6, nq) reshaped order="F" (column-
#                                major) -> within each 6*nq leaf block the pose
#                                component varies fastest -> (idx % 6) in {3,4,5}
#   end_effector_pose_hessian  : per leaf (6, nq, nq) reshaped C-order -> pose
#                                component is the SLOWEST axis -> within each
#                                6*nq*nq leaf block, component = idx // (nq*nq),
#                                orientation = component in {3,4,5}
_EE_POSE_ALGORITHMS = {
    "end_effector_pose",
    "end_effector_pose_gradient",
    "end_effector_pose_hessian",
}


def _ee_row_info(algorithm: str, expected_flat: np.ndarray, n_leaves: int):
    """Per-flat-entry decode of an end_effector_pose* output into
    (leaf_index, pose_component): pose_component 0/1/2 = x/y/z (position),
    3/4/5 = roll/pitch/yaw (orientation). Returns (leaf_idx, component) int
    arrays the same length as the flattened array, or (None, None) if the
    algorithm isn't an EE-pose family or the size doesn't factor cleanly."""
    if algorithm not in _EE_POSE_ALGORITHMS or n_leaves <= 0:
        return None, None
    total = expected_flat.size
    if total % n_leaves != 0:
        return None, None
    per_leaf = total // n_leaves
    if per_leaf % 6 != 0:
        return None, None
    idx = np.arange(total)
    leaf_idx = idx // per_leaf
    leaf_local = idx % per_leaf
    if algorithm in ("end_effector_pose", "end_effector_pose_gradient"):
        # ee_pose: contiguous 6-vector per leaf. gradient: per leaf (6, nq)
        # reshaped order="F" -> pose component varies fastest. Both -> local % 6.
        component = leaf_local % 6
    else:
        # end_effector_pose_hessian: per leaf (6, nq, nq) C-order -> the pose
        # component is the SLOWEST axis (block of nq*nq per component).
        component = leaf_local // (per_leaf // 6)
    return leaf_idx, component


def _wrap_to_pi(values):
    """Fold angle differences into (-pi, pi]. Used so that an rpy orientation
    differing by exactly 2*pi (e.g. yaw=+pi vs -pi, the atan2 branch ambiguity)
    is treated as EXACT agreement, not a 2*pi error. Position rows are NOT
    angles and must never be wrapped."""
    return (np.asarray(values) + np.pi) % (2.0 * np.pi) - np.pi


# An rpy parameterization hits gimbal lock when pitch -> +/-pi/2: pitch_sqrt_term
# (= sqrt(rot[2,2]^2 + rot[2,1]^2)) -> 0, so roll and yaw stop being separable.
# At gimbal lock:
#  - end_effector_pose: roll and yaw are NOT uniquely defined (only roll-/+yaw is),
#    so CUDA and pinocchio can pick different-but-equivalent (roll, yaw) splits of
#    the same rotation (e.g. baxter zero: yaw 0.0 vs 2.034). PITCH itself is well
#    defined (= +/-pi/2) and stays asserted.
#  - gradient / hessian: the analytic d(rpy)/dq and d2(rpy)/dq2 blow up
#    (1/pitch_sqrt_term, 1/pitch_sqrt_term^2); the finite-diff reference returns
#    finite-but-enormous, numerically meaningless values and the float32 CUDA path
#    can go non-finite.
# Separately, even AWAY from gimbal lock the finite-diff reference for the rpy
# DERIVATIVES spikes to ~pi/step when the angle wraps across +/-pi between the
# +/-step samples (e.g. fr3 zero, yaw ~ +/-pi, pitch 0): a spurious O(1/step) value
# vs the correct analytic O(1) CUDA value. That config-independent wrap spike is
# caught by the magnitude threshold below.
# All of this is SCOPED to the rpy rows of ee_pose / its derivatives; position rows
# and every non-singular config stay strictly asserted, so real bugs are not masked.
EE_ORIENTATION_DERIV_BLOWUP_THRESHOLD = 1e4
EE_GIMBAL_PITCH_EPS = 1e-3


def _ee_gimbal_lock_leaves(reference_model, project_model, sample, eps=EE_GIMBAL_PITCH_EPS):
    """Indices (in get_leaf_nodes() order) of EE leaves whose reference pose pitch
    is within `eps` of +/-pi/2, i.e. at rpy gimbal lock for this config."""
    robot = project_model.robot
    locked = set()
    for li, jid in enumerate(robot.get_leaf_nodes()):
        target = robot.get_joint_by_id(jid).get_name()
        try:
            pose = np.asarray(
                reference_model.end_effector_pose(sample.q, target), dtype=np.float64
            ).reshape(-1)
        except Exception:
            continue
        pitch = float(pose[4])  # pose = [x, y, z, roll, pitch, yaw]
        if np.isfinite(pitch) and abs(abs(pitch) - np.pi / 2.0) <= eps:
            locked.add(li)
    return locked


def _finite_comparison_arrays(actual, expected, label):
    """Validate the operands before applying an entrywise or tensor norm tolerance."""
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape, f"{label}: shapes {actual.shape} and {expected.shape} differ"
    assert np.isfinite(actual).all(), f"{label}: nonfinite CUDA result"
    assert np.isfinite(expected).all(), f"{label}: nonfinite reference"
    return actual, expected


def _assert_close(
    label: str,
    actual: np.ndarray,
    expected: np.ndarray,
    robot_id: str,
    algorithm: str,
    n_leaves: int = 0,
    gimbal_lock_leaves=frozenset(),
    dtype: str = "float",
) -> int:
    """Assert CUDA `actual` matches oracle `expected`; RAISE on mismatch.

    Returns the NUMBER OF ELEMENTS actually compared. This is load-bearing: a return of 0 means every
    row was filtered as a legitimate singularity (gimbal lock / reference blow-up), so the caller must
    NOT count this as a validated comparison. Before this returned None, a vacuous filter looked
    identical to a real pass and inflated the caller's `compared` counter -- letting a test certify
    `compared > 0` while validating nothing (2026-07-14 audit).
    """
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    tol = _cuda_tolerance(robot_id, algorithm, dtype)

    if algorithm in _EE_POSE_ALGORITHMS:
        leaf_idx, component = _ee_row_info(algorithm, expected.reshape(-1), n_leaves)
        if leaf_idx is not None:
            orient = (component >= 3) & (component <= 5)
            shp = expected.shape
            orient_m = orient.reshape(shp)
            if algorithm == "end_effector_pose_hessian":
                # Position rows stay regular at Euler-angle gimbal lock. Compare each
                # coefficient before any large orientation entry can scale its budget.
                np.testing.assert_allclose(actual[~orient_m], expected[~orient_m],
                                           rtol=tol["rtol"], atol=tol["atol"],
                                           err_msg=f"{label} position Hessian")
            in_gimbal_leaf = np.isin(leaf_idx, list(gimbal_lock_leaves)).reshape(shp)
            if algorithm == "end_effector_pose":
                # (b1) rpy orientation rows are angles: a difference of 2*pi (or
                # +pi vs -pi from the atan2 branch) is EXACT agreement. Fold the
                # orientation-row residual into (-pi, pi] before comparing.
                # Position rows are left untouched. We adjust `actual` toward
                # `expected` by whole 2*pi turns so assert_allclose sees the true
                # (wrapped) error; the *derivatives* (gradient/hessian) are NOT
                # mod-2pi and are handled by the b2 gimbal-lock guard instead.
                wrapped_diff = _wrap_to_pi(actual - expected)
                actual = np.where(orient_m, expected + wrapped_diff, actual)
                # (b2 / ee_pose) At gimbal lock roll & yaw are not separable: CUDA
                # and pinocchio may split the same rotation into different
                # (roll, yaw) pairs. Skip the ROLL (3) and YAW (5) rows of
                # gimbal-locked leaves; pitch (4, = +/-pi/2) stays asserted.
                roll_or_yaw = (component == 3) | (component == 5)
                skip = (in_gimbal_leaf & roll_or_yaw.reshape(shp))
            else:
                # (b2) ee_pose_gradient / ee_pose_hessian orientation rows: the
                # rpy derivative is genuinely singular and unvalidatable when
                # EITHER (i) this leaf is at gimbal lock (analytic d(rpy)/dq blows
                # up as pitch_sqrt_term -> 0), OR (ii) the finite-diff reference
                # spiked to ~pi/step from an angle wrapping across +/-pi between
                # the +/-step samples (|expected| explodes) even away from gimbal
                # lock. These are the SINGULARITY conditions, defined by the
                # REFERENCE/config -- NOT by the CUDA output.
                #
                # ⚠ We deliberately DO NOT mask `~np.isfinite(actual)` here. That
                # excused a CUDA NaN even on a NON-singular row with a finite,
                # small reference -- i.e. it masked the kernel's own bug on exactly
                # the rows most likely to produce one, and let a NaN-emitting kernel
                # pass the main equivalence gate (2026-07-14 audit). A CUDA NaN at a
                # gimbal/blowup row is already covered by (i)/(ii); a CUDA NaN
                # anywhere else is a REAL defect and MUST fail assert_allclose below.
                skip = orient_m & (
                    in_gimbal_leaf
                    | (np.abs(expected) > EE_ORIENTATION_DERIV_BLOWUP_THRESHOLD)
                )
            keep = ~skip
            if not np.all(keep):
                actual = actual[keep]
                expected = expected[keep]
                if expected.size == 0:
                    return 0   # every row was a legitimate singularity: nothing compared
    # Magnitude-scaled absolute floor (mirrors RBDReference/tests/comparators.py).
    # np.testing.assert_allclose checks |actual-expected| <= atol + rtol*|expected|
    # per element. For an array whose overall scale is huge (e.g. h1_2 has a
    # near-singular mass matrix => Minv entries ~1e6-1e8, and the FD gradients
    # inherit that scale), a fixed atol=2e-4 is meaningless: a float32-perfect
    # result (relative error ~1e-7) still trips the check on entries that are
    # individually small *relative to the array's overall scale*. Floor atol at
    # rtol*max|expected| so "small relative to the array scale" counts as close.
    # A genuine error is O(scale) (or O(0.1*scale)) and still exceeds this floor,
    # so real bugs are NOT masked -- this only excuses entries whose error is
    # within rtol of the array's dominant magnitude.
    scale = float(np.max(np.abs(expected))) if expected.size else 0.0
    atol_eff = max(tol["atol"], tol["rtol"] * scale)
    try:
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=tol["rtol"],
            atol=atol_eff,
        )
        return int(expected.size)   # number of elements actually compared (0 = vacuous, see callers)
    except AssertionError as exc:
        diff = np.abs(actual - expected)
        rel = diff / np.maximum(np.abs(expected), 1e-12)
        flat_index = int(np.argmax(diff))
        index = np.unravel_index(flat_index, diff.shape)
        norm_rel = np.linalg.norm(diff) / max(np.linalg.norm(expected), 1e-12)
        norm_rtol = tol.get("norm_rtol")
        if norm_rtol is not None and norm_rel <= norm_rtol:
            return int(expected.size)   # passed on the norm tolerance -- did compare
        actual_at_index = actual[index]
        expected_at_index = expected[index]
        raise AssertionError(
            f"{label} CUDA mismatch: max_abs={diff[index]}, "
            f"max_rel={rel[index]}, first_worst_index={index}, "
            f"norm_rel={norm_rel}, actual={actual_at_index}, "
            f"expected={expected_at_index}, rtol={tol['rtol']}, "
            f"atol={atol_eff:.3e} (scale={scale:.3e})"
        ) from exc


def _flagship_selected_algorithms(base_mode) -> set:
    """The algorithm set the flagship validates for this base (monolith parity):
    fixed = FIXED_CUDA_ALGORITHMS; floating = _floating_algorithm_selection().
    GRID_CUDA_CODEGEN_SUBSET (spill-debug opt-in) narrows it to the requested algos."""
    _, compare_subset = _codegen_subset_from_env()
    if compare_subset is not None:
        return set(compare_subset)
    if base_mode == "floating":
        return set(_floating_algorithm_selection())
    return set(FIXED_CUDA_ALGORITHMS)


def _run_flagship_split_cell(spec, base_mode, cell, num_threads, tmp_path, request, dtype="float"):
    """Validate ONE flagship split cell: codegen its subset header + compile the runner
    gated to its RUN token(s), then compare only this cell's algorithm(s) vs the oracle.
    ``dtype`` "double" is the fp64_alpha lane (test_cuda_executable_equivalence_fp64):
    the same cell with a double header, GRID_EQUIV_T=double and the fp64 tolerance class.
    The default selection collects every cell; only the narrowing overrides
    (GRID_CUDA_FLOATING_ALGORITHMS, GRID_CUDA_CODEGEN_SUBSET) can leave a collected
    cell outside the selection, and that cell is skipped. This REPLACES the monolithic
    all-algorithm runner: a build break in any other algorithm can no longer void this
    cell (the Bug-A coverage void), and each cell is a tiny, fast, independently-reported TU."""
    selected = _flagship_selected_algorithms(base_mode)
    effective_compare = tuple(a for a in cell.compare_algorithms if a in selected)
    if not effective_compare:
        pytest.skip(f"{cell.cell_id}: not in the {base_mode} flagship algorithm selection")

    selection = _sample_name_selection(base_mode)
    if base_mode == "floating":
        random_count = None
        if os.environ.get("GRID_CUDA_RANDOM_SAMPLES") is None and (
            selection.explicit or selection.names == {"zero"}
        ):
            random_count = 0
    else:
        random_count = 0 if selection.explicit and os.environ.get("GRID_CUDA_RANDOM_SAMPLES") is None else None

    # Non-mimic robots codegen this cell's tight dependency group (small, fast header).
    # GRID_CUDA_CODEGEN_SUBSET (spill-debug) unions its requested algos in so all cells
    # share one multi-algo header (forced-low smem spills the value rung together) while
    # the RUN token still isolates each compile. Mimic robots ignore the list entirely
    # (nulled inside _run_cuda_equivalence_case → one shared forced-mimic header).
    codegen_subset, _ = _codegen_subset_from_env()
    if codegen_subset is not None:
        codegen_list = sorted(set(codegen_subset) | set(cell.codegen_algorithm_list))
    else:
        codegen_list = list(cell.codegen_algorithm_list)

    _run_cuda_equivalence_case(
        spec,
        base_mode,
        tmp_path,
        effective_compare,
        sample_selection=selection,
        random_count=random_count,
        config=request.config,
        num_threads=num_threads,
        codegen_algorithm_list=codegen_list,
        run_tokens=cell.run_tokens,
        dtype=dtype,
    )


def _assert_poison_launches(cuda, run_tokens):
    # A dynamics gradient emits both q and qd from one algorithm launch.
    expected = len(run_tokens) if run_tokens else sum(
        any(name in cuda for name in cell.compare_algorithms) for cell in FLAGSHIP_SPLIT_CELLS
    )
    assert expected > 0, "no algorithm launch to check under GRID_POISON_SMEM"
    np.testing.assert_array_equal(cuda["poison_launches"], [[expected]],
                                  err_msg="unexpected number of shared-memory poison launches")


def _run_cuda_equivalence_case(
    spec,
    base_mode,
    tmp_path,
    algorithms,
    sample_selection=None,
    random_count=None,
    config=None,
    num_threads=None,
    codegen_algorithm_list=None,
    run_tokens=None,
    dtype="float",
):
    """``dtype`` ("float" | "double") selects the scalar of the whole chain: the
    header's codegen dtype and cache key, the runner's cache key and GRID_EQUIV_T,
    the stdin precision, the input echo check and the tolerance class. "float" is
    the receipt's path and leaves every call below exactly as it was."""
    if dtype not in ("float", "double"):
        raise ValueError(f"dtype must be 'float' or 'double', got {dtype!r}")
    if sample_selection is None:
        sample_selection = SampleSelection(None, False, False)
    sample_names = sample_selection.names
    target_shared = os.environ.get("GRID_CUDA_TARGET_SHARED_MEM_BYTES", "default")
    l2_mode = os.environ.get("GRID_CUDA_ENABLE_L2_PERSISTING", "0")
    _progress(
        config,
        (
            f"start {spec.robot_id}-{base_mode}: target_shared={target_shared}, "
            f"l2={l2_mode}, samples={sorted(sample_names) if sample_names is not None else 'default/all'}, "
            f"random={_random_sample_count() if random_count is None else random_count}"
        ),
    )
    try:
        _progress(config, f"resolving robot model for {spec.robot_id}")
        resolved = resolve_robot_spec(spec)
    except RuntimeError as exc:
        pytest.skip(
            f"Could not resolve manifest {spec.robot_id}. Run ./install/developer_install.sh before "
            f"executing CUDA equivalence tests. Resolution error: {exc}"
        )
    # Two roles:
    #  - project_model (always the pure-Python URDFParser adapter) is the
    #    MODEL-UNDER-TEST input: it owns the codegen `robot` + EE-target/joint-bound
    #    enumeration. It is NOT used as a value oracle (using our own reference as the
    #    oracle would mask bugs shared between CUDA and the reference — exactly what
    #    happened with d2ee).
    #  - reference_model is the independent ORACLE for EVERY algorithm (incl. d2ee).
    #    It defaults to the EXACT pinocchio backend (the C++ authority) and can be
    #    forced to the pure-Python reference via GRID_REFERENCE_BACKEND=reference (a
    #    debug fallback that re-enables buggy-vs-buggy masking, so avoid it for CI).
    #    d2ee is a HARD requirement: the pinocchio backend differences its analytic
    #    d/dv pose gradient once, which agrees with the project's closed-form
    #    d2(pose)/dv2 to about 1e-10 fleet-wide.
    project_model = build_project_adapter(spec, resolved, base_mode=base_mode)
    oracle_backend = resolve_backend(os.environ.get("GRID_REFERENCE_BACKEND", "pinocchio"))
    build_dir = tmp_path / f"cuda_{spec.robot_id}_{base_mode}"
    build_dir.mkdir()
    # The double lane compares at 1e-7, below the 7e-6 rad by which a truncated
    # quarter turn in the URDF differs from the angle the parser builds, so its
    # oracle is built on the parser's joint origins. The float lane keeps the
    # literal URDF: its tolerances cover that difference.
    oracle_resolved = _parser_joint_origin_model(resolved, build_dir) if dtype == "double" else resolved
    reference_model = (
        project_model
        if oracle_backend == "reference"
        else build_adapter(spec, oracle_resolved, base_mode=base_mode, backend=oracle_backend)
    )
    _progress(config, f"oracle backend={oracle_backend} for {spec.robot_id}-{base_mode}")

    if _model_inertia_is_degenerate(reference_model, project_model.nv):
        pytest.skip(
            f"{spec.robot_id}-{base_mode} resolves to a zero-inertia model (all-zero mass "
            "matrix) — a broken upstream URDF asset, not a GRiD defect. Dynamics are "
            "physically undefined; skip until a corrected asset resolves. "
            "(rizon4: flexiv xacro emits bare mass/inertia tags not wrapped in <inertial>.)"
        )

    # Split mode + mimic robot: mimic robots codegen their own forced algorithm list
    # (the mimic guard in _run_gen_all_code overrides codegen_algorithm_list), so a
    # per-cell subset list would only fragment the header cache into byte-identical
    # copies. Null it so all of a mimic robot's split cells share ONE mimic header;
    # the RUN token still isolates each compile.
    if run_tokens and codegen_algorithm_list is not None and _robot_has_mimic_joints(project_model):
        codegen_algorithm_list = None

    hessian_reference = reference_model
    if "end_effector_pose_hessian" in algorithms and oracle_backend == "pinocchio":
        hessian_reference = _built_ee_hessian_oracle(spec, resolved, base_mode, build_dir)
    # The dtype kwarg is passed only for double: the float call keeps its exact
    # historical shape (test/cuda_equivalents/conftest.py wraps this function
    # for the receipt's header-key records with that signature).
    header_path, header_key = _generate_grid_header(
        project_model, resolved, build_dir, config,
        codegen_algorithm_list=codegen_algorithm_list,
        **({} if dtype == "float" else {"dtype": dtype}),
    )
    _progress(config, f"fallback summary for {spec.robot_id}-{base_mode}: {_fallback_summary(header_path)}")
    # When a SUBSET header is requested (codegen_algorithm_list), the runner must skip
    # launching any kernel the header doesn't emit, else it references a missing symbol
    # (e.g. forward_dynamics_gradient_kernel). Derive the runner skips from the SAME list
    # that drove the header so they stay consistent. Default (full header) keeps both
    # False — the historical behavior (non-mimic robots always compile every block).
    _grad_tokens = ("inverse_dynamics_gradient", "forward_dynamics_gradient", "id_du", "fd_du")
    _ee_grad_tokens = ("end_effector_pose_gradient", "end_effector_pose_hessian")
    if run_tokens:
        # Split mode: the RUN_<X> gating alone decides which algo blocks compile, so
        # the coarse SKIP_GRADIENTS flags must stay OFF — otherwise they'd also
        # suppress a selected gradient cell's block.
        _runner_skip_gradients = False
        _runner_skip_eepose_gradients = False
    elif codegen_algorithm_list is not None:
        _runner_skip_gradients = not any(
            any(tok in algo for tok in _grad_tokens) for algo in codegen_algorithm_list
        )
        _runner_skip_eepose_gradients = not any(
            any(tok in algo for tok in _ee_grad_tokens) for algo in codegen_algorithm_list
        )
    else:
        _runner_skip_gradients = False
        _runner_skip_eepose_gradients = False
    executable, compile_cmd = _compile_runner(
        build_dir,
        floating_base=base_mode == "floating",
        run_tokens=run_tokens,
        # Mimic gradients: both fixed-base (P3) and floating-base (B1) mimic now
        # emit id_du/fd_du, so the runner always compiles its dynamics-gradient
        # block (skip stays False unless a subset header explicitly drops them).
        skip_gradients=_runner_skip_gradients,
        # ee_pose gradients/hessian: both fixed-base mimic (B2-ee) and floating-base
        # mimic (B2-ee FLOATING, 2026-05-31) emit the alpha-weighted geometric-
        # Jacobian / world-frame-generator fold, so the runner always compiles the
        # ee-pose gradient block (skip stays False unless a subset header drops them).
        skip_eepose_gradients=_runner_skip_eepose_gradients,
        config=config,
        dtype=dtype,
    )
    runner_env = _runner_env(dtype)
    # the precision the runner echoes its inputs at (float32 for the receipt's
    # float path, the full double for the fp64_alpha lane)
    input_dtype = np.float64 if dtype == "double" else np.float32

    failures = []
    known_bug_failures = []
    skipped = []
    compared = 0
    matched_samples = 0
    for sample in _build_cuda_samples(
        project_model,
        random_count=random_count,
        include_corner_samples=sample_selection.include_corner_samples,
    ):
        if sample_names is not None and sample.name not in sample_names:
            continue
        matched_samples += 1
        _progress(config, f"{spec.robot_id}-{base_mode}/{sample.name}: running CUDA runner "
                          f"(threads={'suggested, clamped per kernel' if num_threads == 0 else (num_threads or 32)})")
        stdout = _run_runner(executable, _sample_to_stdin(sample, dtype), compile_cmd,
                             num_threads=num_threads, env=runner_env, config=config)
        # Run-to-run determinism gate (Inc6). Single-block GRiD kernels must be
        # bit-deterministic run-to-run, not merely oracle-close: a warp-scheduling-
        # dependent shared-memory reduction (e.g. the floating-base shared-parent
        # atomicAdd folds fixed in GCG bc6c75a) drifts by 1-2 ULP between launches
        # even at identical input+thread-count. The runner prints float32 at
        # setprecision(10) (2-3 digits beyond float precision), so a byte-identical
        # stdout is a genuine ULP-level check. Gate at the MAX_PERF sentinel
        # (num_threads == 0 -> the robot's launch-bounds cap, the highest-contention
        # point where the drift surfaced at 288/352 threads). Runs for BOTH base
        # modes since 2026-07-31: fixed-base BRANCHED robots (baxter/g1/h1_2) have
        # shared-parent folds too (aba IA fold, id_grad sparsity fold) — converted
        # to deterministic cell-major sums the same day; this gate keeps them honest.
        if num_threads == 0:
            stdout_repeat = _run_runner(
                executable, _sample_to_stdin(sample, dtype), compile_cmd, num_threads=num_threads,
                env=runner_env, config=config,
            )
            if stdout_repeat != stdout:
                first_diff = _first_differing_block(stdout, stdout_repeat)
                pytest.fail(
                    f"{spec.robot_id}-{base_mode}/{sample.name}: CUDA runner is NON-DETERMINISTIC "
                    f"run-to-run at MAX_PERF_LEVEL_THREADS (identical input + thread count, two "
                    f"launches differ). This is a warp-order-dependent in-block reduction (the "
                    f"Inc6 shared-parent class). First differing block: {first_diff}"
                )
        cuda = _parse_runner_output(stdout)

        np.testing.assert_allclose(
            cuda["input_q"],
            np.asarray(sample.q, dtype=input_dtype).reshape(1, -1),
            rtol=0.0,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            cuda["input_qd"],
            np.asarray(sample.qd, dtype=input_dtype).reshape(1, -1),
            rtol=0.0,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            cuda["input_u"],
            np.asarray(sample.qdd, dtype=input_dtype).reshape(1, -1),
            rtol=0.0,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            cuda["runtime_probe"],
            np.arange(10, 10 + project_model.nv, dtype=input_dtype).reshape(1, -1),
            rtol=0.0,
            atol=1e-7,
        )

        if os.environ.get("GRID_POISON_SMEM") is not None:
            _assert_poison_launches(cuda, run_tokens)

        if "minv" in cuda:
            cuda["minv"] = _normalize_cuda_minv(cuda["minv"])
        invertible_mass_matrix = _has_invertible_project_mass_matrix(
            reference_model, sample.q
        )
        robot_is_mimic = _robot_has_mimic_joints(project_model)
        for name in algorithms:
            if robot_is_mimic and name not in MIMIC_SUPPORTED_ALGORITHMS:
                # Mimic CUDA codegen for this algorithm has not landed yet
                # (task T3 phased rollout); skip (logged, not failed).
                skipped.append(
                    f"{spec.robot_id}/{sample.name}/{name} (mimic codegen pending phase)"
                )
                continue
            if name in SINGULAR_DEPENDENT_ALGORITHMS and not invertible_mass_matrix:
                skipped.append(f"{spec.robot_id}/{sample.name}/{name}")
                continue
            try:
                _progress(
                    config,
                    f"{spec.robot_id}-{base_mode}/{sample.name}/{name}: comparing",
                    verbose=True,
                )
                oracle = hessian_reference if name == "end_effector_pose_hessian" else reference_model
                expected_value = _expected_output(oracle, project_model, sample, name)
                # The reference quantity can be genuinely UNDEFINED at degenerate
                # configs — e.g. baxter's q=0 puts the EE frame at an rpy/atan2
                # gimbal-lock singularity (pitch_sqrt_term -> 0), so the
                # roll/pitch/yaw pose Jacobian / Hessian is non-finite in the
                # reference AND in CUDA. We cannot validate CUDA against an
                # undefined value, so skip when the REFERENCE itself is non-finite.
                # This only fires where the math has no answer; a finite reference
                # is always asserted, so a real CUDA NaN/bug is never masked.
                if not np.all(np.isfinite(np.asarray(expected_value, dtype=np.float64))):
                    skipped.append(
                        f"{spec.robot_id}/{sample.name}/{name} "
                        "(reference undefined at this config: non-finite, e.g. rpy gimbal lock)"
                    )
                    continue
                gimbal_lock_leaves = (
                    _ee_gimbal_lock_leaves(oracle, project_model, sample)
                    if name in _EE_POSE_ALGORITHMS
                    else frozenset()
                )
                n_cmp = _assert_close(
                    f"{spec.robot_id}/{sample.name}/{name}/threads={num_threads or 32}",
                    cuda[name],
                    expected_value,
                    robot_id=spec.robot_id,
                    algorithm=name,
                    n_leaves=len(project_model.robot.get_leaf_nodes()),
                    gimbal_lock_leaves=gimbal_lock_leaves,
                    dtype=dtype,
                )
                # Count ONLY comparisons that actually compared elements. A vacuous return (every row
                # filtered as a legitimate singularity) reports 0 and must NOT inflate `compared` — else
                # `compared > 0` would falsely certify that something was validated.
                if n_cmp > 0:
                    compared += 1
                else:
                    skipped.append(f"{sample.name}/{name} (all rows singular)")
            except AssertionError as exc:
                if (name in KNOWN_FAILING_ALGORITHMS
                        or (spec.robot_id, name) in KNOWN_FAILING_ROBOT_ALGORITHMS):
                    known_bug_failures.append(str(exc))
                else:
                    failures.append(str(exc))
        _progress(config, f"{spec.robot_id}-{base_mode}/{sample.name}: complete", verbose=True)

    if matched_samples == 0:
        known = ["zero", "conservative", *CUDA_CORNER_SAMPLE_NAMES, "cuda_random_N"]
        pytest.fail(
            f"No CUDA samples matched selection {sorted(sample_names) if sample_names else sample_names}. "
            f"Known deterministic samples: {', '.join(known)}"
        )

    if known_bug_failures:
        reasons = "; ".join(sorted(
            set(KNOWN_FAILING_ALGORITHMS.values())
            | set(KNOWN_FAILING_ROBOT_ALGORITHMS.values())
        )) or "tracked known bug"
        _progress(
            config,
            f"KNOWN-BUG (tracked, NOT masked) {len(known_bug_failures)} mismatch(es) vs the "
            f"independent oracle [{reasons}]:\n" + "\n".join(known_bug_failures),
        )
    if failures:
        pytest.fail("\n".join(failures))
    if skipped:
        _progress(config, "Skipped CUDA comparisons (singular / float32-ABA): " + ", ".join(skipped))
    # Only skip the whole case when NOTHING was actually compared (e.g. a fully
    # singular robot). If any comparison passed, the case passes — individually
    # skipped comparisons (singular-dependent algos, float32-ABA non-finite) are
    # logged above, not promoted to a whole-test skip that would hide the passes.
    if compared == 0 and skipped:
        pytest.skip(
            "Skipped CUDA comparisons (singular / float32-ABA); none comparable: "
            + ", ".join(skipped)
        )
    # THE VACUOUS-PASS FLOOR (2026-07-14). We matched samples (asserted above) but compared ZERO
    # elements and recorded NO skip -- so every comparison silently returned nothing and this test would
    # pass green having validated NOTHING. That is a bug in the harness or the codegen, not a pass.
    if compared == 0:
        pytest.fail(
            f"{spec.robot_id}-{base_mode}: matched {matched_samples} sample(s) but compared 0 elements "
            f"and skipped nothing -- the test would pass without validating anything. This means every "
            f"algorithm's output was empty/filtered without being recorded as a skip; investigate the "
            f"codegen output and the sample selection, do not paper over it."
        )
    _progress(config, f"complete {spec.robot_id}-{base_mode}: {matched_samples} sample(s)")
