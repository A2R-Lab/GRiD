#!/usr/bin/env python3
"""Split-compile / split-run driver for the python_wrappers + cuda_equivalents suites.

Why this exists: the monolithic ``pytest -m python_wrappers`` run dlopens every
robot ``.so`` (plus torch AND jax) into one interpreter, and the generated host
wrappers ``exit(1)``/abort on GPU errors — one C++ death loses the names of
every failure after it (three times in the week of 2026-08-03). This driver:

  Phase A (warm): compiles every cache-missing robot ``.so`` via
      ``grid_rbd.warm_robot`` — codegen + nvcc only, NO handle, NO CUDA context,
      so a compile failure is its own named row, never a mid-suite surprise.
      Warms run through a RAM-aware parallel pool (``test/compile_sched.py``;
      ``GRID_SPLIT_COMPILE_JOBS``, default 5, 0 = legacy serial) that also
      admits the cuda flagship header/exe pre-warms. The default overlap
      profile waits only for each shard's own compiles. The tracked receipt
      selects the serial resource profile: finish Phase A before Phase B.
  Phase B (run):  runs each test module in its OWN pytest subprocess
      (``GRID_SPLIT_SHARD_JOBS`` at a time on the GPU, default 1 = serial) with
      ``--junitxml`` and an explicitly captured exit code. A module
      that dies (SIGABRT etc.) is a named CASUALTY row; the driver continues.
  Aggregate:      merges the per-module JUnit XMLs + rcs into one table and one
      overall exit code (nonzero iff any failure/casualty).

Usage (from the repo root):
  .venv/bin/python test/run_split_suite.py                 # full wrappers split suite
  .venv/bin/python test/run_split_suite.py --modules test_tool test_iiwa14_smoke
  .venv/bin/python test/run_split_suite.py --skip-warm     # straight to Phase B
  .venv/bin/python test/run_split_suite.py --receipts      # + per-shard gpu-proof
                                                           #   receipts
  .venv/bin/python test/run_split_suite.py --domains wrappers,cuda --receipts
                                                           # + granular cuda shards
  .venv/bin/python test/run_split_suite.py --resume test/.split_suite/<dir>
                                                           # continue an interrupted run
  .venv/bin/python test/run_split_suite.py --receipts --refresh-from gpu-proof.json
                                                           # the SPLIT_REFRESH path: re-run only
                                                           #   fingerprint-stale shards, carry the rest
  .venv/bin/python test/run_split_suite.py --receipts-carry-from old.json
                                                           # carry unchanged modules from an old receipt
  .venv/bin/python test/run_split_suite.py --print-receipt-target
                                                           # which receipt this GPU records (table row)

Receipts by architecture: test/gpu-proof-receipts.yaml maps the detected
compute capability to a receipt path. The primary row (sm_120, gpu-proof.json)
is what CI verifies and what run_gpu_proof.sh copies the merged receipt to; a
secondary row (a Jetson, receipts/gpu-proof-sm87.json) gets its own receipt,
its own header-key ledger and, when the table says so, its own expected-skips
baseline, and never touches gpu-proof.json. The driver refuses a GPU without a
row before any work, and refuses to carry or refresh from a receipt recorded
on another architecture.

Refresh-carry soundness (the subtlest contract here, see plan_refresh): a
carried cuda shard is trusted only after (1) the robot-ASSET gate — oracle-side
URDF changes (grid_assets/robots + the RBDReference submodule copy) demote
covering shards BEFORE anything else, because emitted headers never rotate for
an oracle change; (2) per-shard HEADER-KEY REPLAY — byte-precise regeneration
of each recorded flagship header under the current tree (records in
test/gpu-proof-header-keys.json; every emission-shaping ctor/env input must be
in the record — the GRID_ENABLE_MUJOCO_KERNELS and dtype lessons); (3) the
codegen_neutrality covering-matrix prover for logic-level changes.

Granular cuda shards (--domains ...,cuda): test/cuda_equivalents used to run as
ONE monolithic pytest (~15h cold, 2026-08-16). The driver now partitions its
gpu_proof tests into shards bounded by --shard-budget-mins (default 30) using
EXPLICIT node-id lists (never -k), runs each as its own crash-isolated pytest,
and bounds pause latency to one shard: touch <out>/PAUSE to stop cleanly
between shards, Ctrl-C/SIGTERM to stop within one, then --resume to continue —
completed shards are never re-run (ledger: <out>/results.json) and their shard
receipts merge together at the end.

Notes:
- Modules are DISCOVERED by glob (``test/python_wrappers/test_*.py``); the warm
  manifest below is only an optimization + drift-guard, so a brand-new module is
  never silently skipped — it just isn't pre-warmed.
- The conftest SUITE FLOOR turns env-guard skips into rc=1 per invocation; the
  aggregator reconciles "rc!=0 but zero XML failures" as FLOOR rows rather than
  casualties.
- No wrapper module passes ``force_rebuild=True`` to avoid a stale build: the
  wrapper cache is content-keyed, so a module that is not pre-warmed builds in
  Phase B only what the cache lacks. A module whose tests exercise the forced
  rebuild path itself would recompile in Phase B by design; the drift guard
  keeps exempting such a module.
"""
from __future__ import annotations

import argparse
import ast
import glob
from importlib.util import resolve_name
import json
import math
import re
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# `test.receipt_integrity` etc. are imported as the REPO package `test`; without
# the repo root ahead of the stdlib's own `test` package, a code path that never
# ran module_fingerprint()/_warm_one_entry() first (the no-op --resume, 2026-10-10)
# dies with ModuleNotFoundError at the very end. Insert once, here.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
WRAPPERS_DIR = REPO_ROOT / "test" / "python_wrappers"
CUDA_DIR = REPO_ROOT / "test" / "cuda_equivalents"
# The project venv when present (local convention: always .venv/bin/python);
# otherwise the interpreter running this driver (CI installs into the runner's
# python — the venv path does not exist there, and the cpu lane's live
# collection test spawned a missing binary, 2026-09-22).
_VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
PYTHON = str(_VENV_PY) if _VENV_PY.exists() else sys.executable
_VENV_GPU_PROOF = REPO_ROOT / ".venv" / "bin" / "gpu-proof"
GPU_PROOF = (str(_VENV_GPU_PROOF) if _VENV_GPU_PROOF.exists()
             else (shutil.which("gpu-proof") or "gpu-proof"))
DURATIONS_PATH = REPO_ROOT / "test" / ".split_suite" / "durations.json"
# Result kinds the summary treats as clean (and --resume will not re-run).
CLEAN_KINDS = ("OK", "FLOOR-SKIP", "DESELECTED")


@dataclass
class ShardSpec:
    """One crash-isolated pytest invocation.

    wrappers domain: one module file per shard (name = module stem — keeps
    shard names, receipts, and the --changed-only state file byte-compatible
    with the module-based driver).
    cuda domain: an explicit node-id list (targets), bounded by the shard
    budget. Targets are passed as argv elements, NEVER through a shell string
    — two codegen_layout node ids embed raw CUDA source (spaces/quotes/escapes).
    """
    name: str
    domain: str                 # "wrappers" | "cuda"
    targets: list               # pytest targets: [module path] or [node ids...]
    fingerprint_paths: list     # narrow receipt fingerprint paths (comma-free)
    est_secs: float = 0.0
    apply_marker: bool = False  # add -m gpu_proof (cuda shards)
    display_label: str = ''     # scope label, independent of receipt merge name
    predecessors: tuple = ()   # prior identities and their exact node sets

# ─── warm manifest ───────────────────────────────────────────────────────────
# module -> list of warm_robot kwarg dicts (cache-key-relevant kwargs only).
# URDFs resolve through grid_assets.robot_urdf at runtime. A module not listed
# here is warmed from the build requests recorded on its last clean run
# (test/build_ledger.py, see module_warm), so this table only matters for a
# module's first run on a machine. Modules with neither still run in Phase B,
# they are just not pre-warmed:
#   * a module that tests the forced rebuild path (force_rebuild=True)
#     rebuilds in-test regardless (none does today);
#   * test_subset_build* use isolated tmp cache_dirs;
#   * test_any_thread_count / test_ee_named_target_* use robot_descriptions /
#     per-test inline registrations.
def _r(robot, **kw):
    return {"robot": robot, **kw}

WARM_MANIFEST: dict[str, list[dict]] = {
    "test_mjx_fdsva_so_oracle": [_r("go2", floating_base=True)],
    "test_armature_default_registration": [
        _r("go2", floating_base=True, armature=[0.] * 6 + [.25] * 12,
           runtime_armature=runtime, use_joint_dynamics=True,
           runtime_joint_dynamics=True, max_batch_size=1)
        for runtime in (False, True)
    ],
    "test_release_numerics": [
        _r(robot, max_batch_size=32, floating_base=floating,
           enable_mujoco_kernels=False,
           algorithm_list=["inverse_dynamics", "forward_dynamics", "aba", "crba", "minv",
                           "inverse_dynamics_gradient", "forward_dynamics_gradient", "end_effector_pose"]
                          + ([] if floating else ["idsva_so_body_frame", "fdsva_so", "integrator",
                                                  "end_effector_pose_gradient", "end_effector_pose_hessian"]))
        for robot, floating in (("iiwa14", False), ("go2", True))
    ],
    "test_centroidal_energy_frame": [_r("iiwa14", max_batch_size=8),
                                     _r("go2", max_batch_size=8)],
    # 08-13: was warm-exempt ("inline registrations") — the 08-12 night pass cold-
    # built all 5 robots IN-MODULE and blew the 7200s cap mid-test-11 (10/12
    # already passed; solo rerun green). The registrations resolve through the
    # same config URDFs, so they ARE warmable; mb values are the module's exact
    # len(samples) (floating=21, fixed=18) — cache-key material, keep in sync.
    "test_ee_named_target_floating_multileaf": [
        _r("iiwa14", max_batch_size=21, floating_base=True,
           ee_joint_names=["iiwa_joint_ee"], enable_mujoco_kernels=False),
        _r("go2", max_batch_size=21, floating_base=True,
           ee_joint_names=["imu_joint"], enable_mujoco_kernels=False),
        _r("baxter", max_batch_size=21, floating_base=True,
           ee_joint_names=["right_hand_camera_axis"], enable_mujoco_kernels=False),
        _r("go2", max_batch_size=21, floating_base=True,
           enable_mujoco_kernels=False),
        _r("baxter", max_batch_size=21, floating_base=True,
           enable_mujoco_kernels=False),
        _r("iiwa14", max_batch_size=18,
           ee_joint_names=["iiwa_joint_ee"], enable_mujoco_kernels=False),
    ],
    "test_fk_batched": [_r("iiwa14", max_batch_size=64),
                        _r("gen3", max_batch_size=64),
                        _r("go2", max_batch_size=64),
                        _r("fr3", max_batch_size=64),
                        _r("iiwa14", max_batch_size=64, floating_base=True,
                           enable_mujoco_kernels=False)],
    # The wrapper prewarm's one fp64 build: the numpy iiwa14 canary.
    # Existing native momentum/branching-workspace double cells are also in
    # the primary receipt. fp64_alpha-marked cells remain outside it.
    "test_fp64_parity": [_r("iiwa14", max_batch_size=8, dtype="float64"),
                         _r("iiwa14", max_batch_size=8)],
    "test_g1_plant_hessian_smoke": [_r("g1", max_batch_size=8,
                                       algorithm_list=["integrator_hessian"])],
    "test_iiwa14_f_ext": [_r("iiwa14", max_batch_size=8)],
    "test_iiwa14_jax_smoke": [_r("iiwa14", max_batch_size=8)],
    "test_iiwa14_plant_smoke": [_r("iiwa14", max_batch_size=8)],
    "test_iiwa14_smoke": [_r("iiwa14", max_batch_size=8)],
    "test_iiwa14_torch_smoke": [_r("iiwa14", max_batch_size=64)],
    "test_kinematics_thread_batch_matrix": [
        _r("iiwa14", max_batch_size=256, enable_mujoco_kernels=False),
        _r("go2", max_batch_size=256, floating_base=True,
           enable_mujoco_kernels=False)],
    "test_runtime_inertia": [_r("iiwa14", runtime_inertia=True),
                             _r("iiwa14"),
                             _r("go2", floating_base=True, runtime_inertia=True,
                                enable_mujoco_kernels=False)],
    "test_runtime_transform": [_r("iiwa14", max_batch_size=8,
                                  runtime_transform=True)],
    "test_tool": [_r("iiwa14", max_batch_size=8, enable_tool=True)],
}

# 08-13: wall-clock caps RETIRED (they killed a healthy cold-building module on
# the 08-12 night pass). Phase B now uses PROGRESS-AWARE hang detection — see
# _ShardRun.poll: kill only after GRID_SPLIT_STALL_SECS (default 900) with
# neither log growth nor a live compiler child; an absolute cap is opt-in via
# GRID_SPLIT_HARD_TIMEOUT. Historical expected COLD durations, for triage only:
# g1_plant_hessian / joint_dynamics / runtime_joint_dynamics ~1-2h (multi-build,
# incl. float64); ee_named_target_floating_multileaf ~2h (5 in-module builds).
# Since 2026-10-15 the broad fp64 tier is alpha: test_fp64_parity is the wrapper
# canary; existing native double contract cells retain their primary coverage.
# fp64_alpha-marked tests are not part of these shards.


def discover_modules() -> list[str]:
    mods = sorted(Path(p).stem for p in glob.glob(str(WRAPPERS_DIR / "test_*.py")))
    return mods


def wrapper_specs(modules):
    return [ShardSpec(name=mod, domain="wrappers",
                      targets=[f"test/python_wrappers/{mod}.py"],
                      fingerprint_paths=wrapper_fingerprint_paths(mod),
                      apply_marker=True) for mod in modules]


def collect_wrapper_node_ids(specs):
    """Collect the same marked scope that wrapper receipt shards execute."""
    targets = [target for spec in specs for target in spec.targets]
    if not targets or len(targets) != len(set(targets)):
        raise ValueError("Wrapper collection requires unique, nonempty targets")
    result = subprocess.run(
        [PYTHON, "-m", "pytest", *targets, "-m", "gpu_proof",
         "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=900)
    ids = [line for line in result.stdout.splitlines()
           if line.startswith("test/python_wrappers/") and "::" in line]
    if result.returncode != 0 or not ids:
        raise RuntimeError(f"wrapper collection failed ({result.returncode}):\n"
                           f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}")
    if any(node.split("::", 1)[0] not in targets for node in ids):
        raise ValueError("Wrapper collection contains an unscheduled test")
    return ids


def plan_wrapper_scope(modules):
    """Return modules with signed cases, in scheduling order, and their exact IDs."""
    ids = collect_wrapper_node_ids(wrapper_specs(modules))
    selected = {Path(node.split("::", 1)[0]).stem for node in ids}
    return [mod for mod in modules if mod in selected], ids


def plan_release_scope(budget_secs):
    """No compilation or recording: exact IDs from the driver's shard plan."""
    _, wrapper_ids = plan_wrapper_scope(discover_modules())
    cuda_shards, cuda_ids = build_cuda_shards(None, budget_secs)
    scheduled_cuda = [node for spec in cuda_shards for node in spec.targets]
    if (any(not spec.targets for spec in cuda_shards) or not cuda_ids or
            len(cuda_ids) != len(set(cuda_ids)) or
            len(scheduled_cuda) != len(set(scheduled_cuda)) or
            set(scheduled_cuda) != set(cuda_ids)):
        raise ValueError("CUDA partition is not an exact, unique collection")
    ids = wrapper_ids + scheduled_cuda
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate scheduled test IDs")
    return sorted(ids)


# ─── cuda_equivalents granular partition ─────────────────────────────────────
# Atom = the smallest node-id group never split across shards:
#   * test_cuda_executable_equivalence (720 tests = 72% of the suite):
#     (robot, base, cell) — its 4 thread-count variants share exactly ONE
#     header+exe compile (neither cache key folds num_threads), so splitting
#     them would pay the compile twice;
#   * test_cuda_second_order_fallback: (robot, base) — SO codegen dominates
#     (g1/h1_2 are hours cold);
#   * integrator / kinematics_thread_invariance: (robot);
#   * every other module: whole-module. That automatically keeps the tree's
#     only module-scoped compile fixture (spherical_integrator_gradient) whole,
#     and never param-parses the two codegen_layout ids that embed raw CUDA
#     source (their module isn't in ATOM_PARAM_TOKENS).
# Robot is always the first '-'-token inside [...] (no robot id contains '-').
_FLAGSHIP = "test_cuda_executable_equivalence"
ATOM_PARAM_TOKENS = {
    _FLAGSHIP: 3,
    "test_cuda_second_order_fallback": 2,
    # Integrator ids are robot-integrator-base-tier. Keep both tiers together
    # but never combine robots/bases into an hour-long validation unit.
    "test_cuda_integrator_equivalence": 3,
    "test_cuda_kinematics_thread_invariance": 2,
    "test_cuda_fd_du_output_spill": 2,
}

ISOLATED_ATOM_MODULES = frozenset({
    "test_cuda_integrator_equivalence", "test_cuda_kinematics_thread_invariance",
    "test_cuda_fd_du_output_spill",
})

# Conservative COLD estimates (seconds) — only used for node ids that have no
# measured entry in test/.split_suite/durations.json (rolling, written after
# every green --receipts run). Over-estimating just splits shards finer; an
# atom estimated over budget gets its OWN shard and is logged — never split
# (would duplicate its compile), never silently capped.
DEFAULT_MODULE_EST_SECS = {
    "test_cuda_codegen_layout": 5400.0,
    "test_cuda_plant_equivalence": 3600.0,
    "test_cuda_spherical_fdsva_so_equivalence": 2700.0,
    "test_cuda_spherical_equivalence": 2400.0,
    "test_cuda_spherical_so_equivalence": 1800.0,
    "test_cuda_idsva_so_world_frame": 1800.0,
    "test_smem_poison": 1800.0,  # nested pytest over ~20 flagship iiwa14 cells
}


def _default_atom_est(key: tuple, n_ids: int) -> float:
    mod = key[0]
    if mod == _FLAGSHIP:
        robot = key[1] if len(key) > 1 else ""
        base = 480.0
        if robot in ("g1", "h1_2"):
            base *= 2.5
        elif robot in ("baxter", "fetch"):
            base *= 1.5
        return base
    if mod == "test_cuda_second_order_fallback":
        robot = key[1] if len(key) > 1 else ""
        return 5400.0 if robot in ("g1", "h1_2") else 1800.0
    if mod in ATOM_PARAM_TOKENS:
        return 150.0 * n_ids
    return DEFAULT_MODULE_EST_SECS.get(mod, 240.0 + 90.0 * n_ids)


def load_durations() -> dict:
    # Scheduling hints only, never permission to carry evidence. A fresh clone
    # has no ignored rolling ledger, but does have the last committed receipt.
    measured = {}
    try:
        receipt = json.loads((REPO_ROOT / 'gpu-proof.json').read_text())
        measured.update({t['node_id']: t['duration_s'] for t in receipt['tests']
                         if isinstance(t.get('duration_s'), (int, float))
                         and math.isfinite(t['duration_s']) and t['duration_s'] >= 0})
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if DURATIONS_PATH.exists():
        try:
            rolling = json.loads(DURATIONS_PATH.read_text())
            measured.update({n: v for n, v in rolling.items()
                             if isinstance(v, (int, float)) and math.isfinite(v) and v >= 0})
        except (OSError, ValueError, AttributeError):
            pass
    return measured


def _atom_est(members: list[str], durations: dict, key: tuple) -> float:
    known = [durations.get(i) for i in members]
    if known and all(isinstance(v, (int, float)) for v in known):
        # Measured (warm-run) durations + headroom; +10s covers per-test
        # cache-stat / process overhead the receipt's duration_s misses.
        return sum(known) * 1.15 + 10.0
    return _default_atom_est(key, len(members))


def _atom_key(nid: str) -> tuple:
    mod = Path(nid.split("::", 1)[0]).stem
    ntok = ATOM_PARAM_TOKENS.get(mod, 0)
    if not ntok or "[" not in nid:
        return (mod,)
    params = nid.split("[", 1)[1].rstrip("]")
    return (mod, *params.split("-")[:ntok])


def collect_cuda_node_ids(cuda_k: str | None) -> list[str]:
    """Full gpu_proof collection (optionally SCOPE-narrowed at COLLECTION time,
    so shard receipts attest exactly the narrowed scope — a valid narrower
    receipt, with no per-shard -k deselection noise at run time)."""
    cmd = [PYTHON, "-m", "pytest", "test/cuda_equivalents", "-m", "gpu_proof",
           "--collect-only", "-q", "-p", "no:cacheprovider"]
    if cuda_k:
        cmd += ["-k", cuda_k]
    r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True,
                       timeout=900)
    ids = [ln for ln in r.stdout.splitlines()
           if ln.startswith("test/cuda_equivalents/") and "::" in ln]
    if r.returncode not in (0, 5) or (r.returncode == 0 and not ids):
        raise RuntimeError(
            f"cuda collect-only failed (rc={r.returncode}):\n"
            f"{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return ids


_LOCAL_CUDA_SOURCE = re.compile(r"""["']([A-Za-z0-9_]+\.(?:cu|cuh))["']""")
# Both spellings a module uses for a sibling helper: `from test.cuda_equivalents.x
# import f` and `from test.cuda_equivalents import x [as y]` (2026-11-03: the
# second form carried revolute_mimic_mechanics.py and test_cuda_frame_jacobian.py
# outside their importers' fingerprints).
_LOCAL_HELPER_IMPORT = re.compile(
    r"^from test\.cuda_equivalents(?:\.([A-Za-z0-9_]+) import|"
    r" import ([A-Za-z0-9_]+)(?:\s+as\s+[A-Za-z0-9_]+)?\s*$)", re.MULTILINE)


def _module_local_dependencies(mod: str, exclude: set[str]) -> list[str]:
    """Runner sources a module names outside the same-stem convention (e.g.
    cuda_integrator_smoke_runner.cu) and the local helper modules it imports
    (e.g. executable_cache.py). cuda_harness is fingerprinted for every shard
    below; everything else must follow its importers, or an edit to it would
    leave their receipts carried against stale bytes."""
    source_path = CUDA_DIR / f"{mod}.py"
    if not source_path.exists():
        return []
    source = source_path.read_text(encoding="utf-8")
    # This oracle constructs its fixture path with with_suffix(), not a literal
    # runner path in the test. Include its data dependency explicitly.
    found = (["test/cuda_equivalents/free_body_contract.urdf"]
             if mod == "test_cuda_base_force" else [])
    for name in _LOCAL_CUDA_SOURCE.findall(source):
        if (CUDA_DIR / name).is_file():
            found.append(f"test/cuda_equivalents/{name}")
    for dotted, bare in _LOCAL_HELPER_IMPORT.findall(source):
        helper = dotted or bare
        if helper != "cuda_harness" and (CUDA_DIR / f"{helper}.py").is_file():
            found.append(f"test/cuda_equivalents/{helper}.py")
    return [path for path in dict.fromkeys(found) if path not in exclude]


def _shard_fingerprint_paths(member_mods: set[str]) -> list[str]:
    """Member module files + their same-stem runner .cu (test_cuda_X.py ↔
    cuda_X_runner.cu convention) — finer than the whole-directory fingerprint
    the monolithic shard used. Paths must stay comma-free (plugin flag is
    comma-joined)."""
    paths = ["external/RBDReference"]
    for mod in sorted(member_mods):
        paths.append(f"test/cuda_equivalents/{mod}.py")
        runner = mod.removeprefix("test_") + "_runner.cu"
        if (CUDA_DIR / runner).exists():
            paths.append(f"test/cuda_equivalents/{runner}")
        paths.extend(_module_local_dependencies(mod, exclude=set(paths)))
    # Wave D harness split (2026-09-09): every cuda module imports the shared
    # harness, so EVERY cuda shard fingerprints it — a harness edit stales the
    # whole domain honestly, while a flagship-TEST edit stales only the
    # flagship shards (pre-split, the fingerprint could not tell those apart).
    if (CUDA_DIR / "cuda_harness.py").exists():
        paths.append("test/cuda_equivalents/cuda_harness.py")
    if member_mods & {_FLAGSHIP, _FLAGSHIP + "_fp64"}:
        # The EE Hessian oracle differentiates exported kinematics. These
        # inputs can change the reference even when generated CUDA is identical.
        paths.extend(("bindings/grid_rbd", "grid_codegen/model_descriptor.py",
                      "grid_codegen/model_origins.py", "grid_codegen/algorithms/_spherize.py",
                      "external/URDFParser"))
        for extra in ("cuda_equivalence_runner.cu", "grid_runner_select.cuh"):
            if (CUDA_DIR / extra).exists():
                paths.append(f"test/cuda_equivalents/{extra}")
    return paths


def pack_cuda_shards(ids: list[str], durations: dict,
                     budget_secs: float) -> list[ShardSpec]:
    atoms: dict[tuple, list[str]] = {}
    for nid in ids:  # collection order → same-module atoms stay adjacent
        atoms.setdefault(_atom_key(nid), []).append(nid)

    shards: list[ShardSpec] = []
    cur_ids: list[str] = []
    cur_mods: set[str] = set()
    cur_tags: list[str] = []
    cur_est = 0.0

    def _close() -> None:
        nonlocal cur_ids, cur_mods, cur_tags, cur_est
        if not cur_ids:
            return
        hint = "_".join(dict.fromkeys(cur_tags))[:32] or "misc"
        shards.append(ShardSpec(
            name=f"cuda_{len(shards):02d}_{hint}", domain="cuda",
            targets=list(cur_ids),
            fingerprint_paths=_shard_fingerprint_paths(cur_mods),
            est_secs=cur_est, apply_marker=True))
        cur_ids, cur_mods, cur_tags, cur_est = [], set(), [], 0.0

    for key, members in atoms.items():
        est = _atom_est(members, durations, key)
        if cur_ids and (key[0] not in cur_mods or cur_est + est > budget_secs or
                        key[0] in ISOLATED_ATOM_MODULES or
                        cur_mods & ISOLATED_ATOM_MODULES):
            _close()
        cur_ids += members
        cur_mods.add(key[0])
        cur_tags.append(key[1] if key[0] == _FLAGSHIP and len(key) > 1
                        else key[0].removeprefix("test_cuda_")
                        .removeprefix("test_")[:18])
        cur_est += est
        if cur_est > budget_secs:  # single over-budget atom → own shard
            _close()
    _close()

    # COMPLETENESS GATE: the packed union must be set-equal to collection.
    # (pytest-gpu-proof's verifier re-checks exact partition downstream, but
    # failing here beats failing after hours of GPU time.)
    packed = sorted(i for s in shards for i in s.targets)
    if packed != sorted(ids):
        raise RuntimeError(
            f"cuda partition not set-equal to collection "
            f"({len(packed)} packed vs {len(ids)} collected)")
    return shards


def build_cuda_shards(cuda_k: str | None,
                      budget_secs: float) -> tuple[list[ShardSpec], list[str]]:
    ids = collect_cuda_node_ids(cuda_k)
    if not ids:
        return [], []
    return pack_cuda_shards(ids, load_durations(), budget_secs), ids


def plan_refresh(old_receipt: dict, cuda_ids_now: list[str],
                 wrapper_mods_now: list[str], durations: dict,
                 budget_secs: float, carry_plan: dict):
    """Shard-level receipt refresh (user decision 2026-08-20): re-run ONLY the
    shards whose narrow fingerprints changed vs `old_receipt`; the rest are
    carried by `gpu-proof merge --carry-from` (policy allow_carried gates
    acceptance — the everyday policy allows it, the release policy refuses it).

    Returns (stale_names, carried_names, wrapper_mods_to_run, cuda_fresh_shards).
    `carry_plan` is pytest-gpu-proof's OWN `plan_carry(old_receipt)` report
    (pytest-gpu-proof >= 0.4.1): per-shard carryable/stale verdicts from the
    same ancestry, dirty-tree and narrow-fingerprint checks `merge --carry-from`
    enforces, so the base staleness decision can never drift from what the
    merge and the verifier recompute downstream. GRiD layers its own stricter
    rules on top (oracle pin, recorded failures, wrapper fingerprint schema,
    cuda byte-neutrality) — those can only demote a carryable shard to stale.

    Safety shape: fresh cuda shards are packed from {current collection} minus
    {carryable shards' node ids}; a carryable shard whose ids vanished from the
    collection is impossible via file edits (removing a test edits its module,
    which is in the fingerprint) — if it happens anyway (env drift), we refuse
    loudly rather than emit an incomplete receipt.

    NAME RECYCLING (the 2026-08-21 first-run lesson): carry_forward walks EVERY
    old shard — an old shard is either freshly re-run (same name; fresh wins)
    or it must fingerprint-match to carry. There is no "superseded" state, so a
    stale shard's name MUST reappear among the fresh shards or the merge
    refuses. Fresh cuda coverage is therefore partitioned into EXACTLY the
    stale cuda shards' names, with extra fresh names allowed when splitting;
    wholly-new tests (no stale name to recycle) get
    new names, de-conflicted from carried names (a same-named fresh shard would
    silently shadow a carried one, orphaning its node ids). A stale WRAPPER
    shard whose module was deleted has no fresh run to shadow it → refuse
    (full pass; deleting a test module is release-grade anyway)."""
    from dataclasses import replace as _dc_replace  # noqa: PLC0415

    shards = old_receipt.get("shards") or []
    if not shards:
        raise RuntimeError(
            "--refresh-from: receipt has no schema-2 shards[] — cannot "
            "shard-refresh a monolithic receipt; run a full SPLIT=1 pass")

    def _is_wrapper(s: dict) -> bool:
        ids = s.get("node_ids") or []
        return bool(ids) and str(ids[0]).startswith("test/python_wrappers/")

    # 2026-09-11: a shard whose RECORDED results contain non-passing tests is
    # stale regardless of fingerprint — carrying it would ride known-red
    # results into every future receipt (hit live: cuda_04's MT failures were
    # fixed in CODEGEN, so its test-side fingerprint never changed and the
    # carried row kept attesting the old failures).
    _bad_ids = {t.get("node_id") for t in (old_receipt.get("tests") or [])
                if t.get("outcome") not in ("passed", "skipped")}

    # The oracle can change expected values with byte-identical CUDA headers.
    # Legacy shards omitted its gitlink: compare the old receipt's pin before
    # consulting any codegen proof. Never bypass this with assume-neutral.
    import codegen_neutrality
    old_sha = (old_receipt.get("repo") or {}).get("commit_sha")
    oracle_changed = bool(old_sha and codegen_neutrality.reference_inputs_changed(old_sha))
    if oracle_changed:
        print("  carry soundness: RBDReference changed; all oracle-dependent shards stale")
    # The tool's verdicts (pytest-gpu-proof 0.4.1 `plan_carry`): ancestry,
    # a dirty recording tree (receipt-level AND per-shard — a dirty shard can
    # never be laundered by carrying it next to clean ones) and the narrow
    # fingerprint recomputed at the current tree. Everything below only
    # demotes a tool-carryable shard; it never promotes a tool-stale one.
    plan_receipt = carry_plan.get("receipt") or {}
    if not plan_receipt.get("carryable", False):
        print(f"  carry soundness: {plan_receipt.get('reason', 'receipt not carryable')}; "
              "nothing is carried (all shards stale)")
    tool_verdict = {sh.get("name"): sh for sh in carry_plan.get("shards") or []}
    carried, stale = [], []
    for s in shards:
        if oracle_changed:
            stale.append(s)
            continue
        tv = tool_verdict.get(s.get("name"))
        if tv is None or tv.get("verdict") != "carryable":
            if tv is not None and plan_receipt.get("carryable", False) \
                    and tv.get("reason") != "fingerprint changed":
                print(f"  carry soundness: {s.get('name')} stale — {tv.get('reason')}")
            stale.append(s)
            continue
        if _bad_ids.intersection(s.get("node_ids") or []):
            stale.append(s)
            continue
        paths = (s.get("fingerprint") or {}).get("included_paths") or []
        # The tool verified the paths recorded in the OLD receipt. A wrapper
        # must run once whenever its current inputs grow, even if the old
        # digest still matches. A recorded superset is safe to carry.
        if _is_wrapper(s) and not set(wrapper_fingerprint_paths(s["name"])).issubset(paths):
            stale.append(s)
            continue
        carried.append(s)

    # 2026-09-11 byte-neutrality gate (user decision, option 2): cuda narrow
    # fingerprints are test-side only — the GENERATOR inputs (grid_codegen,
    # URDF assets, URDFParser pin) are pinned at receipt level. Carrying a
    # fingerprint-clean cuda shard is therefore sound only when those inputs
    # are unchanged vs the old receipt's commit OR the change is PROVEN to
    # emit byte-identical headers over the covering matrix
    # (test/codegen_neutrality.py). Otherwise the whole cuda domain is stale.
    if any(not _is_wrapper(s) for s in carried):
        import codegen_neutrality  # noqa: PLC0415
        import header_key_replay  # noqa: PLC0415
        repo = old_receipt.get("repo") or {}
        old_sha = repo.get("commit_sha")
        assume = os.environ.get("GRID_REFRESH_ASSUME_NEUTRAL") == "1"
        # Robot ASSET changes (either copy: config/ codegen input, or the
        # RBDReference submodule the ORACLE loads) open the soundness block
        # on their own — an oracle-side change alters test outcomes with
        # zero codegen diff (2026-09-15 rizon4 lesson, leg 2).
        changed_assets: set = set()
        if old_sha and not assume:
            changed_assets = codegen_neutrality.changed_robot_assets(old_sha)
        if old_sha and not assume and not changed_assets \
                and not codegen_neutrality.codegen_inputs_changed(old_sha):
            print("  cuda-carry soundness: generator inputs unchanged vs old receipt")
        else:
            # Wave A' P2 (2026-09-11): generator inputs changed — decide
            # PER SHARD from the recorded header content keys: a shard whose
            # every recorded header still reproduces byte-identically from
            # the CURRENT tree keeps its carry (the nvcc content keys would
            # not even rotate); one whose bytes rotate is honestly stale.
            # Shards with no / unreplayable records fall back to the ONE
            # domain-level verdict (env override or the 6-row covering-matrix
            # prover in codegen_neutrality) — computed lazily, at most once.
            try:
                hk = json.loads(HEADER_KEYS_PATH.read_text()).get("shards", {})
            except (OSError, json.JSONDecodeError):
                hk = {}
            replay_cache: dict = {}
            domain_verdict: tuple | None = None
            kept_replay = kept_fallback = 0
            demoted, kept = [], []
            for s in carried:
                if _is_wrapper(s):
                    kept.append(s)
                    continue
                # Per-robot ASSET changes demote FIRST — before replay: the
                # covering-matrix fallback's rows are fixed robots (a URDF
                # edit for any other robot leaves all rows byte-identical),
                # and an ORACLE-side asset change (RBDReference submodule
                # copy — what the fleet's resolver loads) never rotates the
                # emitted headers, so even byte-precise replay would wrongly
                # keep the shard while its outcomes change (2026-09-15
                # rizon4: healed URDF flips skips to executions).
                hit = sorted(
                    r for r in changed_assets
                    if any(f"[{r}-" in i or f"[{r}]" in i or f"-{r}-" in i
                           or i.endswith(f"-{r}]")
                           for i in (s.get("node_ids") or [])))
                if hit:
                    print(f"  cuda-carry: {s['name']} stale — robot "
                          f"asset(s) {hit} changed (per-robot data is "
                          f"outside the covering-matrix proof AND header "
                          f"replay)")
                    demoted.append(s)
                    continue
                verdict, why = (None, "assume-neutral override") if assume else \
                    header_key_replay.shard_replay_verdict(
                        hk.get(s["name"]) or [], replay_cache)
                if verdict is True:
                    kept.append(s)
                    kept_replay += 1
                    continue
                if verdict is False:
                    print(f"  cuda-carry: {s['name']} stale by header-key "
                          f"replay ({why})")
                    demoted.append(s)
                    continue
                if domain_verdict is None:
                    domain_verdict = codegen_neutrality.cuda_carry_soundness(
                        old_receipt)
                    print(f"  cuda-carry fallback verdict: {domain_verdict[1]}")
                if domain_verdict[0]:
                    kept.append(s)
                    kept_fallback += 1
                else:
                    demoted.append(s)
            carried = kept
            stale += demoted
            print(f"  cuda-carry: {kept_replay} shard(s) kept by header-key "
                  f"replay, {kept_fallback} by fallback verdict, "
                  f"{len(demoted)} demoted to stale")

    old_wrapper_names = {s["name"] for s in shards if _is_wrapper(s)}
    stale_wrapper_names = {s["name"] for s in stale if _is_wrapper(s)}
    # Stale wrapper shard whose module still exists → re-run it; a module NEW
    # since the old receipt runs too. A stale wrapper shard with NO current
    # module has no fresh namesake to shadow it in carry_forward → refuse.
    deleted = stale_wrapper_names - set(wrapper_mods_now)
    if deleted:
        raise RuntimeError(
            f"--refresh-from: stale wrapper shard(s) {sorted(deleted)} have no "
            f"current module — carry_forward has no 'superseded' state, so a "
            f"deleted module needs a full SPLIT=1 pass.")
    wrapper_to_run = [m for m in wrapper_mods_now
                      if m in stale_wrapper_names or m not in old_wrapper_names]

    carried_cuda_ids = {i for s in carried if not _is_wrapper(s)
                        for i in (s.get("node_ids") or [])}
    missing = carried_cuda_ids - set(cuda_ids_now)
    if missing:
        raise RuntimeError(
            f"--refresh-from: {len(missing)} node id(s) in fingerprint-clean "
            f"shards are no longer collectable (e.g. {sorted(missing)[0]!r}) — "
            f"collection changed without a fingerprint change; a refresh "
            f"cannot preserve completeness. Run a full SPLIT=1 pass.")
    fresh_ids = [i for i in cuda_ids_now if i not in carried_cuda_ids]
    stale_cuda_names = [s["name"] for s in stale if not _is_wrapper(s)]

    cuda_fresh: list[ShardSpec] = []
    if stale_cuda_names:
        # Every stale cuda name must be shadowed by a fresh shard: partition
        # the fresh ids into EXACTLY those names (contiguous atom groups,
        # est-balanced — same-module atoms stay adjacent like pack_cuda_shards).
        atoms: dict[tuple, list[str]] = {}
        for nid in fresh_ids:
            atoms.setdefault(_atom_key(nid), []).append(nid)
        atom_rows = [(k, m, _atom_est(m, durations, k)) for k, m in atoms.items()]
        n_groups = len(stale_cuda_names)
        if len(atom_rows) < n_groups:
            raise RuntimeError(
                f"--refresh-from: only {len(atom_rows)} fresh atom(s) for "
                f"{n_groups} stale shard name(s) — cannot shadow every stale "
                f"shard. Run a full SPLIT=1 pass.")
        total_est = sum(e for _, _, e in atom_rows) or 1.0
        gi, cur_ids, cur_mods, cur_est = 0, [], set(), 0.0
        for idx, (key, members, est) in enumerate(atom_rows):
            cur_ids += members
            cur_mods.add(key[0])
            cur_est += est
            atoms_left = len(atom_rows) - idx - 1
            groups_left = n_groups - gi - 1
            if groups_left > 0 and (
                    cur_est >= total_est / n_groups
                    or atoms_left == groups_left):
                cuda_fresh.append(ShardSpec(
                    name=stale_cuda_names[gi], domain="cuda",
                    targets=list(cur_ids),
                    fingerprint_paths=_shard_fingerprint_paths(cur_mods),
                    est_secs=cur_est, apply_marker=True))
                gi, cur_ids, cur_mods, cur_est = gi + 1, [], set(), 0.0
        cuda_fresh.append(ShardSpec(
            name=stale_cuda_names[gi], domain="cuda", targets=list(cur_ids),
            fingerprint_paths=_shard_fingerprint_paths(cur_mods),
            est_secs=cur_est, apply_marker=True))
        packed = sorted(i for s in cuda_fresh for i in s.targets)
        if packed != sorted(fresh_ids) or len(cuda_fresh) != n_groups:
            raise RuntimeError("refresh partition failed its completeness gate")
        # The merge requires every stale name to be shadowed, not the number
        # of fresh shards to stay fixed. Preserve those names and allocate
        # collision-free extra names when the smaller-unit plan needs them.
        smaller = pack_cuda_shards(fresh_ids, durations, budget_secs)
        if len(smaller) >= n_groups:
            taken = {s['name'] for s in carried} | set(stale_cuda_names) | set(wrapper_mods_now)
            renamed = []
            for index, spec in enumerate(smaller):
                if index < n_groups:
                    name = stale_cuda_names[index]
                else:
                    name = spec.name + '_split'
                    while name in taken:
                        name += '_r'
                    taken.add(name)
                predecessors = tuple(
                    {'merge_identity': old['name'], 'node_ids': sorted(old.get('node_ids') or [])}
                    for old in stale if not _is_wrapper(old)
                    and (old['name'] == name or set(old.get('node_ids') or []) & set(spec.targets)))
                renamed.append(_dc_replace(spec, name=name, display_label=spec.name,
                                           predecessors=predecessors))
                print(f"  refresh shard identity: {name} replaces planned "
                      f"{spec.name}; {len(spec.targets)} tests; "
                      f"{spec.est_secs / 60:.1f} estimated minutes. "
                      "The recycled name is a merge identity, not a scope label.")
            cuda_fresh = renamed
        else:
            print(f"  refresh partition fallback: proposed {len(smaller)} shards "
                  f"but must shadow {n_groups} stale names; retaining the "
                  "complete name-count-constrained partition. Mapping records "
                  "the fallback; a fresh full run can adopt fewer identities.")
            cuda_fresh = [_dc_replace(
                spec, display_label=f"refresh_fallback_{index:02d}_" +
                    '_'.join(dict.fromkeys(_atom_key(n)[0] for n in spec.targets)),
                predecessors=tuple(
                    {'merge_identity': old['name'], 'node_ids': sorted(old.get('node_ids') or [])}
                    for old in stale if not _is_wrapper(old)
                    and (old['name'] == spec.name or set(old.get('node_ids') or []) & set(spec.targets))))
                for index, spec in enumerate(cuda_fresh)]
    elif fresh_ids:
        # Wholly-new tests with no stale name to recycle: new shards, names
        # de-conflicted from carried names (a same-named fresh shard would
        # shadow a carried one and orphan its node ids).
        cuda_fresh = pack_cuda_shards(fresh_ids, durations, budget_secs)
        taken = {s["name"] for s in carried} | set(wrapper_mods_now)
        deconflicted = []
        for sp in cuda_fresh:
            nm = sp.name
            while nm in taken:
                nm += "_r"
            taken.add(nm)
            deconflicted.append(sp if nm == sp.name else
                                _dc_replace(sp, name=nm, display_label=sp.name))
        cuda_fresh = deconflicted
    return ([s["name"] for s in stale],
            [s["name"] for s in carried],
            wrapper_to_run, cuda_fresh)


def resign_module_if_fingerprint_moved(old_receipt: dict, carried_names: list[str],
                                       durations: dict, digest_now: str | None) -> str | None:
    """A refresh with NO stale shard but a moved RECEIPT-LEVEL fingerprint
    (an edit to a fingerprint path outside every shard's narrow paths — the
    driver itself, pyproject.toml, the test manifest) cannot be a no-op: the
    committed receipt no longer verifies against this tree, and `gpu-proof
    merge` needs at least one fresh shard to re-sign at HEAD. Returns the
    cheapest carried wrapper module to re-run for that (its carry is sound;
    a fresh run simply replaces it), or None when the fingerprint is unmoved
    or nothing carried is a wrapper shard."""
    old_digest = (old_receipt.get("fingerprint") or {}).get("digest")
    if digest_now is None or digest_now == old_digest:
        return None
    by_mod: dict[str, float] = {}
    for sh in old_receipt.get("shards") or []:
        ids = sh.get("node_ids") or []
        if sh.get("name") in carried_names and ids \
                and str(ids[0]).startswith("test/python_wrappers/"):
            by_mod[sh["name"]] = sum(float(durations.get(i, 0.0)) for i in ids)
    return min(by_mod, key=by_mod.get) if by_mod else None


def _shard_receipt_repo(out_dir: Path, shard: str) -> dict | None:
    """The `repo` block recorded by a shard's own receipt (None when absent
    or unreadable — non-receipts runs have no per-shard receipt)."""
    path = out_dir / "receipts" / f"{shard}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        repo = data.get("repo") if isinstance(data, dict) else None
        return repo if isinstance(repo, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def load_prior_results(out_dir: Path, spec_names: set[str], *, require_receipts: bool = False) -> list[dict]:
    """--resume: keep only CLEAN rows for shards that still exist; everything
    else (failures, casualties, vanished shards) re-runs.

    2026-09-11 sha-divergence prune: a clean row whose per-shard RECEIPT was
    recorded at a different commit than the current HEAD cannot merge with
    fresh work (gpu-proof merge refuses mixed repo.commit_sha — the ONE-
    commit receipt invariant; a mid-run commit is how this state arises).
    Such rows re-run instead of poisoning the merge at the very end.

    2026-10-10 dirty prune: a clean row whose per-shard receipt recorded
    `repo.dirty` (an uncommitted edit to a tracked file was in the tree while
    the shard ran) is NOT clean evidence — the merge folds it into the merged
    receipt's /repo/dirty and the release verify refuses it; a resume that
    kept it could never finalize (lost an overnight 42/42 run). Re-run it.

    Receipt runs additionally require an OK/rc=0 result and an explicit clean,
    same-HEAD receipt. A missing-tool FLOOR-SKIP is not resumable proof, even
    though non-receipt diagnostic runs may retain that outcome. Authenticity
    and complete scope remain checked by the merge/final verification gates."""
    path = out_dir / "results.json"
    if not path.exists():
        return []
    try:
        prior = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                              check=True, capture_output=True,
                              text=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        head = None
    kept, divergent, dirty, unproven = [], [], [], []
    for r in prior:
        if r.get("kind") not in CLEAN_KINDS or r.get("shard") not in spec_names:
            continue
        repo = _shard_receipt_repo(out_dir, r.get("shard", ""))
        sha = None if repo is None else repo.get("commit_sha")
        if require_receipts and (r.get("kind") != "OK" or r.get("rc") != 0
                                 or not head or not sha or repo.get("dirty") is not False):
            unproven.append(r.get("shard"))
            continue
        if head and sha and sha != head:
            divergent.append(r.get("shard"))
            continue
        if repo and repo.get("dirty"):
            dirty.append(r.get("shard"))
            continue
        kept.append(dict(r, fresh=False))
    if unproven:
        print(f"  resume: {len(unproven)} shard(s) lack a successful result and "
              f"explicit clean receipt — re-running: {', '.join(sorted(unproven)[:6])}"
              + (" …" if len(unproven) > 6 else ""))
    if divergent:
        print(f"  resume: {len(divergent)} clean shard(s) recorded at a "
              f"DIFFERENT commit than HEAD — re-running them so the merged "
              f"receipt stays single-commit: {', '.join(sorted(divergent)[:6])}"
              + (" …" if len(divergent) > 6 else ""))
    if dirty:
        print(f"  resume: {len(dirty)} clean shard(s) recorded with a DIRTY "
              f"tree — re-running them so the merged receipt can verify: "
              f"{', '.join(sorted(dirty)[:6])}" + (" …" if len(dirty) > 6 else ""))
    return kept


def save_partition(out_dir: Path, shards: list[ShardSpec]) -> None:
    """Persist the cuda partition so --resume re-runs the SAME shards even if
    durations/estimates have changed since the run started."""
    data = [dict(name=s.name, domain=s.domain, targets=s.targets,
                 fingerprint_paths=s.fingerprint_paths, est_secs=s.est_secs,
                 apply_marker=s.apply_marker, display_label=s.display_label,
                 predecessors=s.predecessors) for s in shards]
    mapping = partition_mapping(shards)
    (out_dir / "partition.json").write_text(json.dumps(data, indent=2) + "\n")
    (out_dir / "partition-map.json").write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n")


def partition_mapping(shards):
    """Versioned audit artifact; never authorizes carry across receipts."""
    nodes, names, atoms = set(), set(), set()
    rows = []
    for spec in shards:
        ids = sorted(spec.targets)
        keys = sorted({_atom_key(node) for node in ids})
        if (spec.domain != 'cuda' or not ids or len(ids) != len(set(ids))
                or nodes.intersection(ids) or spec.name in names or atoms.intersection(keys)):
            raise ValueError('partition must have disjoint complete node sets and compile atoms')
        nodes.update(ids); names.add(spec.name); atoms.update(keys)
        predecessors = sorted(spec.predecessors, key=lambda row: row['merge_identity'])
        if len({p['merge_identity'] for p in predecessors}) != len(predecessors):
            raise ValueError('duplicate predecessor identity')
        rows.append(dict(merge_identity=spec.name, display_label=spec.display_label or spec.name,
                         node_ids=ids, compile_atoms=[list(key) for key in keys],
                         predecessors=predecessors))
    return dict(schema=1, scope='cuda', node_ids=sorted(nodes), shards=rows)


def load_partition(out_dir: Path) -> list[ShardSpec] | None:
    p = out_dir / "partition.json"
    if not p.exists():
        return None
    shards = [ShardSpec(**dict(d, predecessors=tuple(d.get('predecessors', ()))))
              for d in json.loads(p.read_text())]
    mapping_path = out_dir / 'partition-map.json'
    if not mapping_path.exists():
        raise ValueError('partition mapping missing; start a fresh full run')
    if json.loads(mapping_path.read_text()) != partition_mapping(shards):
        raise ValueError('partition mapping differs from replay scope or identity')
    return shards


def update_durations(merged_receipt: Path) -> None:
    """Roll per-node duration_s from a successfully merged receipt into the
    durations map — the bin-packer's calibration data for the NEXT run."""
    try:
        data = json.loads(merged_receipt.read_text())
    except (OSError, json.JSONDecodeError):
        return
    from pytest_gpu_proof.merge import collect_durations  # noqa: PLC0415
    durations = collect_durations([data], load_durations())
    n = sum(1 for t in data.get("tests", [])
            if isinstance(t.get("node_id"), str)
            and isinstance(t.get("duration_s"), (int, float)))
    if n:
        DURATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        DURATIONS_PATH.write_text(
            json.dumps(durations, indent=2, sort_keys=True) + "\n")
        print(f"  durations: recorded {n} node duration(s) -> "
              f"{DURATIONS_PATH.relative_to(REPO_ROOT)}")


HEADER_KEYS_PATH = REPO_ROOT / "test" / "gpu-proof-header-keys.json"


def detect_cuda_arch() -> int:
    """Compute capability of the first GPU as an integer (120 for sm_120);
    0 when no GPU is detectable. Thin seam over grid_rbd._cache so the
    receipt-row selection below can be exercised without a GPU."""
    from grid_rbd._cache import detect_cuda_arch as _detect  # noqa: PLC0415
    return _detect()


def receipt_row_for_this_gpu():
    """The test/gpu-proof-receipts.yaml row this box records to (raises
    ValueError for a GPU without a row, or when no GPU is detected)."""
    from test.receipt_integrity import receipt_row_for_arch  # noqa: PLC0415
    return receipt_row_for_arch(detect_cuda_arch())


def refuse_cross_arch_carry(source: str, row) -> str | None:
    """A carry/refresh source recorded on another architecture is unsound
    (its shards attest another GPU); return the refusal, or None."""
    from test.receipt_integrity import receipt_arch  # noqa: PLC0415
    try:
        old_arch = receipt_arch(json.loads(Path(source).read_text()))
    except (OSError, ValueError):
        return None  # unreadable receipts fail later, in merge/verify
    if old_arch is None or old_arch == row.arch:
        return None
    return (f"{source} was recorded on sm_{old_arch}; this GPU is {row.sm} "
            f"({row.label}) and records {row.receipt}. Shards cannot carry "
            f"across architectures; record a fresh full pass on this GPU.")


def shard_receipts_unsigned(paths: list[str]) -> bool | None:
    """True when every shard receipt carries ``signature: null`` (recorded
    with ``--gpu-proof-signing-backend none``, the Jetson route: the signing
    key stays on the desktop), False when every shard is signed, None when
    the shards disagree (a mixed set is refused before the merge)."""
    flags: set[bool] = set()
    for path in paths:
        try:
            flags.add(json.loads(Path(path).read_text()).get("signature") is None)
        except (OSError, json.JSONDecodeError):
            flags.add(False)
    return flags.pop() if len(flags) == 1 else None


def merge_command(shards: list[str], carry_from: str | None, unsigned: bool,
                  out: Path, repo: Path = REPO_ROOT) -> list[str]:
    """The ``gpu-proof merge`` invocation. Signed shards are authenticated
    against the signer's GitHub keys (``--verify-inputs``); unsigned shards
    merge into an unsigned receipt (``--unsigned``) that the desktop re-signs
    from the same shards (guide 7.z83), so the scope gate, the durations and
    the header-key ledger still run on the recording machine."""
    cmd = [GPU_PROOF, "merge", "--unsigned" if unsigned else "--verify-inputs",
           "--out", str(out), "--repo", str(repo)]
    if carry_from:
        cmd += ["--carry-from", carry_from]
    return cmd + list(shards)


def aggregate_header_keys(rdir: Path, results: list[dict],
                          merged_receipt: Path | None = None) -> None:
    """A4 (2026-09-11): fold the per-shard header content-key sidecars
    (receipts/<shard>.header_keys.jsonl, recorded by the cuda conftest) into
    the COMMITTED aggregate test/gpu-proof-header-keys.json, carrying forward
    the old aggregate's rows only for CARRIED shards in the merged receipt.
    Fresh shards must retain their actual sidecars; changed row counts are
    permitted but a missing recording cannot reuse old rows. Refresh planning reads the aggregate:
    a cell whose header CONTENT hash still reproduces CPU-side need not
    re-run; a shard with no rows stays conservatively fingerprint-ruled.

    The kept set is the merged receipt's shard names when it is given, else
    the executed ledger. Shards carried by `gpu-proof merge --carry-from`
    never appear in the ledger (guide §7.z38: a wrapper-only refresh emptied
    every carried cuda shard's rows, and the next refresh lost header-key
    replay for all of them), so the receipt is the authority on what is
    still attested."""
    new: dict[str, list] = {}
    for p in sorted(rdir.glob("*.header_keys.jsonl")):
        shard = p.name[: -len(".header_keys.jsonl")]
        seen: set[str] = set()
        rows = []
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line in seen:
                continue
            seen.add(line)
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        new[shard] = rows
    old: dict[str, list] = {}
    if HEADER_KEYS_PATH.exists():
        try:
            old = json.loads(HEADER_KEYS_PATH.read_text()).get("shards", {})
        except (OSError, json.JSONDecodeError):
            pass
    attested = {r.get("shard") for r in results}
    if merged_receipt is not None:
        attested = {s["name"] for s in
                    json.loads(merged_receipt.read_text()).get("shards", [])}
    carried = attested
    if merged_receipt is not None:
        carried = {s['name'] for s in json.loads(merged_receipt.read_text())['shards']
                   if s.get('carried')}
    for shard, rows in old.items():
        if shard not in new and shard in carried:
            new[shard] = rows
    new = {k: v for k, v in new.items() if k in attested}
    if merged_receipt is not None:
        from test.receipt_integrity import verify_header_keys
        verify_header_keys({'shards': old}, {'shards': new},
                           json.loads(merged_receipt.read_text()), rdir)
    HEADER_KEYS_PATH.write_text(json.dumps(
        {"schema": 1, "shards": {k: new[k] for k in sorted(new)}},
        indent=1, sort_keys=True) + "\n")
    total = sum(len(v) for v in new.values())
    where = (HEADER_KEYS_PATH.relative_to(REPO_ROOT)
             if HEADER_KEYS_PATH.is_relative_to(REPO_ROOT) else HEADER_KEYS_PATH)
    print(f"  header-keys: {len(new)} shard(s), {total} record(s) -> {where}")


# ─── change-aware selection ──────────────────────────────────────────────────
# A module's input fingerprint covers everything that can change its outcome:
# the module file itself (registration kwargs live in it), the shared conftest,
# the manifest robots' URDF bytes, the codegen-source + wrapper-template hashes
# the bindings cache key uses, the grid_rbd version, the CUDA arch, and the
# nvcc version (the one input the bindings cache key does NOT fold). Skip
# decisions come from THIS fingerprint (strictly stronger than the receipt's
# narrow shard fingerprint, which only covers git-tracked test files — GRiD
# pins codegen/submodules by commit SHA at the receipt level instead).
STATE_PATH = REPO_ROOT / "test" / ".split-suite-state.json"
_HESSIAN_CHECKS = "test/cuda_equivalents/hessian_checks.py"
WRAPPER_HELPER_PATHS = {
    "test_runtime_armature": [_HESSIAN_CHECKS],
    "test_joint_dynamics_ffi": [_HESSIAN_CHECKS],
    "test_iiwa14_smoke": [_HESSIAN_CHECKS],
    "test_iiwa14_plant_smoke": [_HESSIAN_CHECKS],
    "test_g1_plant_hessian_smoke": [_HESSIAN_CHECKS],
    "test_floating_scalar_step_hessian": [_HESSIAN_CHECKS],
    "test_branched_clearance": ["test/diagnostics/branched_clearance.py", "test/diagnostics/branched_clearance.cu",
                                "test/diagnostics/excluded_clearance.py", "test/fixtures/gen3_overlap_015.json", "test/_sphere_cover_fixture.py"],
    "test_mjx_fdsva_so_oracle": ["bindings/tests/test_mujoco_kernel.py", "test/python_wrappers/moving_hessian_oracle.py", "grid_assets/robots/go2.urdf"],
    "test_base_force_contract": ["test/cuda_equivalents/free_body_contract.py",
                                 "test/cuda_equivalents/free_body_contract.urdf"],
    "test_release_numerics": ["tools/check_installed_numerics.py"],
    "test_consumer_artifact": ["test/python_wrappers/consumer_artifact_migration.py"],
    "test_first_result_examples": ["examples/first_result_iiwa14.py", "examples/first_result_go2.py"],
    "test_examples_gallery": [
        "examples/cuda/build_and_validate.sh",
        "examples/cuda/fused_control_step/build_and_time.sh",
        "examples/cuda/fused_control_step/fused_control_step.cu",
        "examples/cuda/idsva_so_host_example.cu",
        "examples/cuda/inverse_dynamics_kernel_example.cu",
        "examples/cuda/validate.py",
        "examples/cuda/validate_so.py",
        "examples/python/armature_identification.py",
        "examples/python/go2_self_clearance.cu",
        "examples/python/go2_self_clearance.py",
        "examples/python/ik_gradient_descent.py",
        "examples/python/named_ee_targets.py",
        "examples/python/runtime_params.py",
        "examples/python/system_identification.py",
        "examples/python/tool_payload.py",
        "examples/python/torch_cuda_graphs.py",
    ],
    "test_examples_gallery_new": [
        "examples/notebooks/06_floating_base_contacts.ipynb",
        "examples/notebooks/conftest.py",
        "examples/python/joint_dynamics_and_armature.py",
        "examples/python/mimic_and_ball_joints.py",
        "examples/python/mujoco_convention.py",
        "examples/python/performance_knobs.py",
    ],
    "test_armature_identification": ["test/cuda_equivalents/cuda_armature_identification_runner.cu",
                                     "test/cuda_equivalents/command_cache.py",
                                     "test/cuda_equivalents/cuda_harness.py"],
    "test_armature_composition": [_HESSIAN_CHECKS, "test/cuda_equivalents/cuda_runtime_energy_runner.cu",
                                  "test/cuda_equivalents/command_cache.py",
                                  "test/cuda_equivalents/cuda_harness.py"],
    "test_planar_root_families": ["test/python_wrappers/planar_root_model.py",
                                  "test/cuda_equivalents/cuda_collision_complete_runner.cu",
                                  "test/cuda_equivalents/executable_cache.py",
                                  "test/cuda_equivalents/cuda_harness.py"],
}


def _wrapper_local_imports(mod: str) -> list[str]:
    """Direct test/tool imports. WRAPPER_HELPER_PATHS adds data and indirect inputs."""
    source = WRAPPERS_DIR / f"{mod}.py"
    if not source.is_file():
        return []
    modules = set()
    for node in ast.walk(ast.parse(source.read_bytes(), filename=str(source))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), "test.python_wrappers")
            modules.add(base)
            modules.update(f"{base}.{alias.name}" for alias in node.names)
    paths = []
    for module in sorted(modules):
        if module.split(".", 1)[0] in {"test", "tools", "bindings"}:
            path = module.replace(".", "/") + ".py"
            if (REPO_ROOT / path).is_file():
                paths.append(path)
    return paths


def wrapper_helper_paths(mod: str) -> list[str]:
    own = f"test/python_wrappers/{mod}.py"
    paths = [*WRAPPER_HELPER_PATHS.get(mod, []), *_wrapper_local_imports(mod)]
    return [path for path in dict.fromkeys(paths) if path != own]


def wrapper_fingerprint_paths(mod: str) -> list[str]:
    return [f"test/python_wrappers/{mod}.py", "bindings/grid_rbd", "bindings/src",
            "external/RBDReference", *wrapper_helper_paths(mod)]


def _nvcc_version() -> str:
    from grid_codegen.cuda_env import nvcc_version_text  # noqa: PLC0415
    text = nvcc_version_text()
    return text.splitlines()[-1] if text and not text.startswith(("missing", "error")) else "unknown"


def module_fingerprint(mod: str) -> str:
    import hashlib
    sys.path.insert(0, str(REPO_ROOT))
    from grid_assets import robot_urdf  # noqa: PLC0415
    from grid_rbd._cache import (  # noqa: PLC0415
        _codegen_source_hash, _wrapper_template_hash, detect_cuda_arch,
        package_version)

    h = hashlib.sha256()
    h.update((WRAPPERS_DIR / f"{mod}.py").read_bytes())
    h.update((REPO_ROOT / "test" / "conftest.py").read_bytes())
    for helper in wrapper_helper_paths(mod):
        h.update((REPO_ROOT / helper).read_bytes())
    for e in WARM_MANIFEST.get(mod, []):
        try:
            urdf = robot_urdf(e["robot"])
            if urdf.exists():
                h.update(urdf.read_bytes())
        except Exception:
            h.update(f"unresolved:{e['robot']}".encode())
    h.update(_codegen_source_hash().encode())
    h.update(_wrapper_template_hash().encode())
    h.update(package_version().encode())
    h.update(str(detect_cuda_arch()).encode())
    h.update(_nvcc_version().encode())
    return h.hexdigest()


def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text())
        except json.JSONDecodeError:
            pass
    return {}


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def drift_guard(modules: list[str]) -> list[str]:
    """Soft check: modules whose register_robot call-site count is not covered by
    the warm manifest get a warning row (never an error — Phase B still runs
    them; this only flags that the WARM table has drifted from the code)."""
    warnings = []
    for mod in modules:
        src = (WRAPPERS_DIR / f"{mod}.py").read_text()
        try:
            tree = ast.parse(src)
        except SyntaxError as e:  # a broken module is Phase B's problem to report
            warnings.append(f"{mod}: unparseable ({e})")
            continue
        calls = sum(
            isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Attribute) and n.func.attr == "register_robot")
                or (isinstance(n.func, ast.Name) and n.func.id == "register_robot")
            )
            for n in ast.walk(tree)
        )
        warmed = len(module_warm(mod))
        force_rebuild = "force_rebuild=True" in src
        if warmed == 0 and calls > 0 and not force_rebuild and mod not in (
                "test_any_thread_count",
                "test_subset_build", "test_subset_build_jax", "test_subset_build_torch"):
            warnings.append(
                f"{mod}: {calls} register_robot site(s), none listed or recorded yet; "
                f"its robots build in the shard this run and in the pool on the next")
    return warnings


def _warm_desc(entry: dict) -> str:
    kw = dict(entry)
    robot = kw.pop("robot")
    kw.pop("urdf_string", None)  # a recorded model: its hash is in the robot label
    return robot + "".join(
        f",{k}={v}" for k, v in sorted(kw.items()) if k != "max_batch_size"
    ) + f",mb={kw.get('max_batch_size', 256)}"


def module_warm(mod: str) -> list[dict]:
    """A module's warm entries: those listed in WARM_MANIFEST, then the build
    requests recorded on its last clean run (test/build_ledger.py). The record
    is what keeps a module with computed options out of its own shard's compile
    time without a hand-kept list."""
    import build_ledger  # noqa: PLC0415
    entries = list(WARM_MANIFEST.get(mod, []))
    seen = {_warm_desc(e) for e in entries}
    for entry in build_ledger.entries(mod, WRAPPERS_DIR / f"{mod}.py"):
        if _warm_desc(entry) not in seen:
            seen.add(_warm_desc(entry))
            entries.append(entry)
    return entries


def warm_entries(modules: list[str] | None = None) -> list[tuple[str, dict]]:
    """Deduped Phase A warm targets as (desc, warm_robot-kwargs). With
    `modules`, only the targets those modules need (2026-10-13: a refresh that
    re-runs one module used to queue every manifest warm, then drain-kill the
    rest and report them as POOL-FAIL)."""
    seen: set[str] = set()
    out: list[tuple[str, dict]] = []
    names = set(WARM_MANIFEST) | set(discover_modules()) if modules is None else set(modules)
    for mod in sorted(names):
        for e in module_warm(mod):
            desc = _warm_desc(e)
            if desc in seen:
                continue
            seen.add(desc)
            out.append((desc, dict(e)))
    return out


def _warm_one_entry(desc: str, entry: dict) -> tuple[str, float, str]:
    """One warm_robot call. Returns (status, secs, detail)."""
    sys.path.insert(0, str(REPO_ROOT))
    from grid_assets import robot_urdf  # noqa: PLC0415
    import grid_rbd  # noqa: PLC0415

    kw = dict(entry)
    robot = kw.pop("robot")
    t0 = time.monotonic()
    try:
        if "urdf_string" in kw:  # a recorded request for a model the test wrote itself
            key, _so_path, _meta = grid_rbd.warm_robot(name=f"__split_warm_{robot}", **kw)
            dt = time.monotonic() - t0
            return ("HIT" if dt < 5.0 else "BUILT"), dt, key[:12]
        urdf = robot_urdf(robot)
        if not urdf.exists():
            return "SKIP", 0.0, f"no urdf: {urdf}"
        key, _so_path, _meta = grid_rbd.warm_robot(
            name=f"__split_warm_{robot}", urdf_path=str(urdf), **kw)
        dt = time.monotonic() - t0
        return ("HIT" if dt < 5.0 else "BUILT"), dt, key[:12]
    except Exception as exc:  # a warm failure must never stop Phase B
        return "COMPILE-FAIL", time.monotonic() - t0, repr(exc)[:200]


def warm_one_worker(spec_path: str) -> int:
    """``--warm-one`` subprocess mode: run ONE warm entry under the RAM-aware
    pool (test/compile_sched.py wraps this process with /usr/bin/time -v) and
    write its outcome JSON where the parent expects it."""
    spec = json.loads(Path(spec_path).read_text())
    status, secs, detail = _warm_one_entry(spec["desc"], spec["entry"])
    Path(spec["result_path"]).write_text(json.dumps(
        {"desc": spec["desc"], "status": status, "secs": secs, "detail": detail}))
    print(f"{status} {spec['desc']} {detail}", flush=True)
    return 0 if status in ("HIT", "BUILT", "SKIP") else 1


def phase_warm(out_dir: Path) -> list[tuple[str, str, float, str]]:
    """Serial fallback (GRID_SPLIT_COMPILE_JOBS=0). Returns
    (robot-desc, status, seconds, detail) rows."""
    rows = []
    for desc, entry in warm_entries():
        status, secs, detail = _warm_one_entry(desc, entry)
        rows.append((desc, status, secs, detail))
    return rows


def parse_junit(xml_path: Path):
    """Returns (tests, failures, errors, skipped, failed_names) or None."""
    if not xml_path.exists():
        return None
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return None
    suites = root.iter("testsuite")
    t = f = e = s = 0
    failed = []
    for su in suites:
        t += int(su.get("tests", 0))
        f += int(su.get("failures", 0))
        e += int(su.get("errors", 0))
        s += int(su.get("skipped", 0))
        for case in su.iter("testcase"):
            if case.find("failure") is not None or case.find("error") is not None:
                failed.append(f"{case.get('classname')}::{case.get('name')}")
    return t, f, e, s, failed


def _compiler_child_alive(pgid: int) -> bool:
    """True if the module's process group has a live compiler child. Cold .so
    builds are stdout-silent for 30-60+ min while nvcc/cicc/ptxas grind — that
    IS progress; a GPU-hung test has neither output growth nor compiler kids."""
    try:
        out = subprocess.run(["ps", "-eo", "pgid=,comm="], capture_output=True,
                             text=True, timeout=10).stdout
    except Exception:
        return False
    tgt = str(pgid)
    names = ("nvcc", "cicc", "ptxas", "fatbinary", "cudafe", "nvlink")
    for line in out.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].strip() == tgt and any(n in parts[1] for n in names):
            return True
    return False


def _kill_group(proc: subprocess.Popen) -> None:
    import signal as _signal
    try:
        os.killpg(proc.pid, _signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _locked_compile_dependency(pgid: int, owner_groups: list[int],
                               processes: str, locks: str) -> bool:
    """A blocked flock belongs to this shard AND its owner is compiling.

    /proc/locks identifies the exact blocking lock, including dependencies not
    discovered by the prewarm planner. Unrelated pool activity cannot mask a
    hung shard. Process rows are `pid pgid comm` from ps, without arguments.
    """
    groups, compilers = {}, set()
    for line in processes.splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        pid, group = map(int, fields[:2])
        groups[pid] = group
        if fields[2] in ('nvcc', 'cicc', 'ptxas', 'fatbinary', 'cudafe++', 'nvlink'):
            compilers.add(group)
    owners = {}
    waits = []
    for line in locks.splitlines():
        fields = line.split()
        blocked = len(fields) > 1 and fields[1] == '->'
        if blocked:
            fields.pop(1)
        if len(fields) < 6 or fields[1] != 'FLOCK':
            continue
        lock_id, pid = fields[0], int(fields[4])
        if blocked:
            waits.append((lock_id, pid))
        else:
            owners[lock_id] = pid
    return any(groups.get(waiter) == pgid and
               groups.get(owners.get(key)) in set(owner_groups) & compilers
               for key, waiter in waits)


def _waiting_for_compile(pgid: int, owner_groups: list[int]) -> bool:
    if not owner_groups:
        return False
    try:
        processes = subprocess.check_output(
            ['ps', '-eo', 'pid=,pgid=,comm='], text=True, timeout=5)
        return _locked_compile_dependency(pgid, owner_groups, processes,
                                          Path('/proc/locks').read_text())
    except (OSError, ValueError, subprocess.SubprocessError):
        return False  # no evidence of progress: retain normal stall detection


class _ShardRun:
    """One in-flight shard: its pytest process + progress-aware stall detection
    (the no-leg-timeouts rule — the 08-12 night pass killed a healthy module
    mid-test at a 7200s cap while it was legitimately cold-building 5 robots).

    Progress = the shard's log grew, its process group has a live compiler,
    or its blocked cache lock is owned by a compiling pool/sibling group.
    Unrelated compiler activity is not progress. ``poll()`` returns None while healthy, the rc once it exited,
    "STALL" after GRID_SPLIT_STALL_SECS (default 900) with NEITHER, or
    "TIMEOUT" past the OPT-IN GRID_SPLIT_HARD_TIMEOUT wall-clock cap (unset/0 =
    none). Several of these are polled side by side when GRID_SPLIT_SHARD_JOBS>1.
    (Tests stub ``poll`` to finish a shard synthetically.)"""

    def __init__(self, spec: ShardSpec, proc: subprocess.Popen, log, log_path: Path,
                 xml_path: Path):
        self.spec, self.proc, self.log = spec, proc, log
        self.log_path, self.xml_path = log_path, xml_path
        self.t0 = time.monotonic()
        self._stall_limit = int(os.environ.get("GRID_SPLIT_STALL_SECS", "900"))
        self._hard = int(os.environ.get("GRID_SPLIT_HARD_TIMEOUT", "0"))
        self._last_progress = self.t0
        self._last_size = -1
        self.compile_owners = lambda: []
        self.saw_compiler = False

    def poll(self):
        rc = self.proc.poll()
        if rc is not None:
            return rc
        now = time.monotonic()
        if adaptive_profile() and not self.saw_compiler:
            self.saw_compiler = _compiler_child_alive(self.proc.pid)
        try:
            size = self.log_path.stat().st_size
        except OSError:
            size = -1
        if size != self._last_size:
            self._last_size = size
            self._last_progress = now
        elif _compiler_child_alive(self.proc.pid):
            self._last_progress = now
        elif _waiting_for_compile(self.proc.pid, self.compile_owners()):
            self._last_progress = now
        if (now - self._last_progress) > self._stall_limit:
            _kill_group(self.proc)
            return "STALL"
        if self._hard and (now - self.t0) > self._hard:
            _kill_group(self.proc)
            return "TIMEOUT"
        return None

    def close(self) -> None:
        self.log.close()


def shard_jobs() -> int:
    """GRID_SPLIT_SHARD_JOBS: GPU shards run at once (default 1 = the historical
    strictly-serial order). >1 became safe on 2026-10-01 when every cuda cache
    writer gained a per-key flock (cuda_harness._cache_key_lock; executable_cache
    already had one) — two shards sharing one cache dir wait for each other's
    build of a key instead of racing it. Host RAM is the practical bound: a
    shard's INLINE nvcc builds are NOT pool-admitted. The primary receipt
    therefore selects the serial resource profile: one shard, no overlap with
    prewarming, and a separate memory admission before each shard. Adaptive
    may run several: each shard, inline compilers included, holds a measured
    allowance from the same budget as the compile pool."""
    if admitted_profile() and not adaptive_profile():
        return 1
    raw = os.environ.get("GRID_SPLIT_SHARD_JOBS", "1")
    try:
        return max(1, int(raw))
    except ValueError:
        raise SystemExit(f"GRID_SPLIT_SHARD_JOBS must be an integer, got {raw!r}")


def _write_ledger(out_dir: Path, results: list[dict]) -> None:
    """Incremental per-shard ledger — the --resume source of truth. Rewritten
    (atomic replace) after EVERY shard so an interrupt/pause never loses
    completed work; an in-flight shard is simply absent (= re-runs)."""
    tmp = out_dir / "results.json.tmp"
    tmp.write_text(json.dumps(results, indent=2) + "\n")
    os.replace(tmp, out_dir / "results.json")


CUDA_CACHE_DIR_DEFAULT = str(REPO_ROOT / ".grid_build_cache" / "cuda")
# Host-RAM floor once GPU shards are running (jax/torch shards need real RAM
# on top of the compile pool's own floor).
GPU_PHASE_FLOOR_KB = 14 * 1024 * 1024

# Whole-process-tree planning allowance, including inline shard compilation.
# This is admission headroom, NOT a bound on arbitrary tests or external users.
SERIAL_PEAK_KB = 16 * 1024 * 1024
SERIAL_MARGIN = 1.3


def serial_resource_profile() -> bool:
    profile = os.environ.get("GRID_SPLIT_RESOURCE_PROFILE", "overlap")
    if profile not in ("serial", "overlap", "bounded-overlap", "adaptive"):
        raise SystemExit(f"Unknown GRID_SPLIT_RESOURCE_PROFILE: {profile!r}")
    return profile == "serial"


def bounded_overlap_profile() -> bool:
    return os.environ.get("GRID_SPLIT_RESOURCE_PROFILE") == "bounded-overlap"


def adaptive_profile() -> bool:
    """Measured charges, a reserve that scales with the machine, width chosen
    from the budget, and waiting instead of stopping under pressure."""
    return os.environ.get("GRID_SPLIT_RESOURCE_PROFILE") == "adaptive"


def admitted_profile() -> bool:
    return serial_resource_profile() or bounded_overlap_profile() or adaptive_profile()


MEMORY_RESERVE_ENV = "GRID_SPLIT_MEMORY_RESERVE_GIB"
PRESSURE_WAIT_ENV = "GRID_SPLIT_PRESSURE_WAIT_MIN"


def _positive_gib_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        gib = float(raw)
    except ValueError:
        gib = 0.0
    if not 0 < gib < math.inf:
        raise SystemExit(f"{name} must be a positive number of GiB, got {raw!r}")
    return int(gib * 1024 * 1024)


def host_reserve_kb() -> int:
    """Memory admission leaves to the rest of the machine. Fixed for the
    tracked profiles; scaled to the machine (or stated) under adaptive."""
    if not adaptive_profile():
        return GPU_PHASE_FLOOR_KB
    import compile_sched
    import resource_history
    return (_positive_gib_env(MEMORY_RESERVE_ENV)
            or resource_history.adaptive_reserve_kb(compile_sched.meminfo_kb("MemTotal")))


def class_history():
    import resource_history
    path = REPO_ROOT / "test" / ".split_suite" / "compile_class.json"
    if getattr(class_history, "_path", None) != path:
        class_history._path, class_history._history = path, resource_history.ClassHistory(path)
    return class_history._history


def plan_adaptive() -> tuple[int, int, int, int]:
    """(slots, units, largest allowance, budget) for this machine. A stated
    slot or unit count is an upper bound; units still halve to fit."""
    import compile_sched
    import resource_history
    budget = compile_sched.meminfo_kb("MemTotal") - host_reserve_kb()
    cap = memory_cap_kb()
    if cap is not None:
        budget = min(budget, cap)
    stated = {key: positive_int_env(key, 1) if os.environ.get(key) else None
              for key in ("GRID_SPLIT_COMPILE_JOBS", "GRID_RBD_BUILD_JOBS")}
    slots, units, largest = resource_history.plan_width(
        budget_kb=budget, cores=os.cpu_count() or 1, history=class_history(),
        margin=SERIAL_MARGIN, units=stated["GRID_RBD_BUILD_JOBS"],
        slots=stated["GRID_SPLIT_COMPILE_JOBS"])
    return slots, units, largest, budget


MEMORY_CAP_ENV = "GRID_SPLIT_MEMORY_CAP_GIB"
# Largest single allowance either tracked profile can request (an unpiloted
# class before history exists). A cap below it could never admit that job.
LARGEST_ALLOWANCE_KB = int(SERIAL_PEAK_KB * SERIAL_MARGIN)


def positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name) or str(default)
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise SystemExit(f"{name} must be a positive integer, got {raw!r}")
    return value


def memory_cap_kb() -> int | None:
    """Operator ceiling on allowances held at once, or None. It only lowers the
    pool budget and adds an admission refusal; the reserve is unchanged."""
    return _positive_gib_env(MEMORY_CAP_ENV)


def resource_report(cap_kb: int | None = None, reserve_kb: int | None = None) -> str:
    """What this host offers the receipt profiles now. Reads /proc and the
    compile history ledger only: no GPU, no compiler, no lock."""
    import compile_sched
    gib = 1024 * 1024
    available = compile_sched.mem_available_kb()
    budget = compile_sched.pool_budget_kb(available, GPU_PHASE_FLOOR_KB, SERIAL_PEAK_KB)
    lines = [f"cores: {os.cpu_count()}",
             f"MemTotal: {compile_sched.meminfo_kb('MemTotal') / gib:.1f} GiB",
             f"MemAvailable: {available / gib:.1f} GiB",
             f"host reserve (floor): {GPU_PHASE_FLOOR_KB / gib:.1f} GiB",
             f"pool budget: {budget / gib:.1f} GiB"]
    if available - GPU_PHASE_FLOOR_KB < LARGEST_ALLOWANCE_KB:
        lines.append("  MemAvailable minus the reserve is below the largest allowance: "
                     "that job would be refused now")
    if cap_kb is not None:
        capped = compile_sched.pool_budget_kb(available, GPU_PHASE_FLOOR_KB, SERIAL_PEAK_KB, cap_kb)
        lines.append(f"pool budget with --memory-cap {cap_kb / gib:g}: {capped / gib:.1f} GiB")
        budget = capped
    lines.append(f"largest single allowance: {LARGEST_ALLOWANCE_KB / gib:.1f} GiB "
                 f"({SERIAL_PEAK_KB // gib} GiB class floor x {SERIAL_MARGIN}); "
                 f"{max(0, min(budget, available - GPU_PHASE_FLOOR_KB)) // LARGEST_ALLOWANCE_KB} "
                 "fit at once now")
    ledger_path = REPO_ROOT / "test" / ".split_suite" / "compile_rss.json"
    peaks = [row["peak_kb"] for row in compile_sched.Ledger(ledger_path).data.values()]
    lines.append(f"largest recorded compile peak: {max(peaks) / gib:.2f} GiB "
                 f"({len(peaks)} ledger entries)" if peaks
                 else f"largest recorded compile peak: none recorded ({ledger_path})")
    lines += ["serial: 1 compile slot, 2 units per build, 1 GPU shard",
              "bounded-overlap: 2 compile slots, 2 units per build, 1 GPU shard "
              "(--compile-slots, --build-jobs and --memory-cap change these)"]
    import resource_history
    history, cores = class_history(), os.cpu_count() or 1
    total = compile_sched.meminfo_kb("MemTotal")
    reserve = reserve_kb or resource_history.adaptive_reserve_kb(total)
    plan_budget = min(total - reserve, cap_kb or total)
    slots, units, largest = resource_history.plan_width(
        budget_kb=plan_budget, cores=cores, history=history, margin=SERIAL_MARGIN)
    live = max(0, min(plan_budget, available - reserve))
    lines.append(f"adaptive: reserve {reserve / gib:.1f} GiB, budget {plan_budget / gib:.1f} GiB "
                 f"({live / gib:.1f} GiB free of it now), {units} units per build, up to {slots} "
                 f"pool jobs, largest single charge {largest / gib:.1f} GiB "
                 f"({len(history.rows)} measured classes)")
    return "\n".join(lines)


def resource_environment() -> dict:
    """Snapshot once per driver, including actual generator and toolchain identity."""
    import resource_history
    from grid_rbd._cache import (_codegen_source_hash, build_identity,
                                 detect_cuda_arch, package_version)
    if not hasattr(resource_environment, '_snapshot'):
        arch = detect_cuda_arch()
        env = resource_history.build_environment(_nvcc_version(), str(arch))
        # Reuse the artifact contract: generation knobs, split compile, ABI,
        # multi-architecture and dependency bytes must also re-key memory history.
        env.update(codegen=_codegen_source_hash(), build_identity=build_identity(arch),
                   package=package_version())
        import importlib.metadata
        env['python'] = sys.version
        env['host_compiler'] = subprocess.check_output(
            [os.environ.get('CXX', 'c++'), '--version'], text=True)
        for package in ('numpy', 'torch', 'jax', 'jaxlib', 'pybind11'):
            try:
                env[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                env[package] = '<absent>'
        for module in ('RBDReference', 'URDFParser', 'GLASS'):
            path = REPO_ROOT / 'external' / module
            env[module] = subprocess.check_output(
                ['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
            env[module + '_diff'] = subprocess.check_output(
                ['git', '-C', str(path), 'diff', 'HEAD'], text=True)
        resource_environment._snapshot = env
    return resource_environment._snapshot


def shard_resource_key(spec, extra_args):
    import resource_history
    return resource_history.identity(REPO_ROOT,
        [*spec.fingerprint_paths, 'test/conftest.py'],
        dict(targets=spec.targets, marker=spec.apply_marker, args=extra_args),
        resource_environment())


def shard_class(spec) -> tuple[str, str, str, int]:
    """Measured class of a whole shard: its test files and the build width,
    not its bytes or its position in the partition."""
    import resource_history
    files = sorted({target.split('::', 1)[0] for target in spec.targets})
    return ('shard', '', resource_history.recipe_name(files),
            positive_int_env('GRID_RBD_BUILD_JOBS', 2))


def pause_for_resources(out_dir: Path, reason: str) -> None:
    """Persist a non-successful, resumable stop; never manufacture test rows."""
    (out_dir / "resource-blocked.json").write_text(json.dumps({"reason": reason}, indent=2) + "\n")
    (out_dir / "PAUSE").touch()
    print(f"RESOURCE BLOCKED: {reason}; inspect memory, remove {out_dir / 'PAUSE'} "
          "and resume (no scope change)", flush=True)


def finish_compile_phase(pool, thread, out_dir: Path) -> bool:
    """Serial profile: drain prewarm before any shard can compile inline.

    PAUSE stops queued work and lets the current compile finish. Resume builds
    missing entries again through the content cache; no test is marked passed.
    """
    paused = False
    while thread.is_alive():
        if (out_dir / "PAUSE").exists():
            paused = True
            pool.stop()
        thread.join(timeout=.25)
    if pool.resource_blocked:
        pause_for_resources(out_dir, pool.resource_blocked)
        paused = True
    return paused or (out_dir / "PAUSE").exists()


def run_phases(shards, out_dir, receipts, extra_args, prior, pool, pool_jobs, prereqs):
    """One dispatch point for overlapped and serial profiles, including resume."""
    # A wrappers-only prewarm can pause before its first shard. Persist even
    # the empty ledger so this valid run has a resume anchor without CUDA's
    # partition.json; do not manufacture any successful test rows.
    _write_ledger(out_dir, list(prior))
    if (out_dir / "PAUSE").exists():
        return list(prior), True
    if serial_resource_profile():
        print("Resource profile: serial prewarm then serial shards; two wrapper compiler units; "
              "strict memory admission (no first-job bypass)", flush=True)
    admission = None
    if admitted_profile():
        import compile_sched
        from resource_admission import MemoryAdmission
        # The cap applies to bounded overlap and adaptive; serial ignores the variable.
        cap_kb = None if serial_resource_profile() else memory_cap_kb()
        admission = MemoryAdmission(floor_kb=host_reserve_kb(),
            available=compile_sched.mem_available_kb, rss=compile_sched.session_tree_rss_kb,
            log_path=out_dir / "memory-admission.jsonl", cap_kb=cap_kb,
            latch=not adaptive_profile(),
            patience_s=60.0 * positive_int_env(PRESSURE_WAIT_ENV, 30))
        if adaptive_profile():
            print(f"Resource profile: adaptive; reserve {host_reserve_kb() / (1024 * 1024):.1f} GiB"
                  + ("" if cap_kb is None else f"; memory cap {cap_kb / (1024 * 1024):g} GiB")
                  + f"; measured charges; under pressure admissions wait up to "
                  f"{admission.patience_s / 60:g} min before a resumable pause", flush=True)
        if pool is not None:
            pool.admission = admission
        if bounded_overlap_profile():
            slots = positive_int_env("GRID_SPLIT_COMPILE_JOBS", 2)
            units = positive_int_env("GRID_RBD_BUILD_JOBS", 2)
            cap = "" if cap_kb is None else f"; memory cap {cap_kb / (1024 * 1024):g} GiB"
            print(f"Resource profile: bounded-overlap; at most {slots} pool jobs / 1 shard / "
                  f"{units} units{cap}; one reservation authority includes inline builds", flush=True)
    if pool is not None:
        thread = pool.run_async(pool_jobs)
        if serial_resource_profile() and finish_compile_phase(pool, thread, out_dir):
            return list(prior), True
    kwargs = dict(pool=pool, prereqs=prereqs)
    if admission is not None:
        kwargs['admission'] = admission
    result = phase_run(shards, out_dir, receipts, extra_args, prior, **kwargs)
    if (bounded_overlap_profile() or adaptive_profile()) and pool is not None:
        # Pressure is drain-only. Do not let main's emergency cleanup kill a
        # healthy owned compiler merely because no further shard can start.
        pool.stop()
        thread.join()
    return result


def cuda_worker_env() -> dict[str, str]:
    """Match the CUDA suite's pin-only default outside pytest as well.

    Prewarm workers do not execute the conftest fixture. Without this explicit
    default they build different floating headers, which the tests cannot reuse.
    Honor an explicitly requested MuJoCo-enabled sweep on both paths.
    """
    return {
        "GRID_CUDA_CACHE_DIR": os.environ.get("GRID_CUDA_CACHE_DIR", CUDA_CACHE_DIR_DEFAULT),
        "GRID_ENABLE_MUJOCO_KERNELS": os.environ.get("GRID_ENABLE_MUJOCO_KERNELS", "0"),
    }


def build_compile_pool(out_dir: Path, *, warm: bool, cuda_shards: list,
                       modules: list[str], max_jobs: int):
    """Build the RAM-aware compile pool covering BOTH compile populations
    (Phase A wrapper .so warm + cuda flagship header/exe pre-warm) and the
    shard-name -> prerequisite-job-names map that lets GPU shard execution
    OVERLAP the remaining compiles: a shard only waits for ITS OWN compile
    jobs, and the pool is the ONLY writer of a cache key until that wait
    completes (the unlocked cache writers are never raced).

    Returns (pool, jobs, prereqs) — pool/jobs empty-safe (None, [], {}).
    """
    import compile_sched  # noqa: PLC0415  (test/ is on sys.path for scripts)

    cdir = out_dir / "compile"
    cdir.mkdir(exist_ok=True)
    jobs: list = []
    prereqs: dict[str, list[str]] = {}

    desc_to_job: dict[str, str] = {}
    if warm:
        for i, (desc, entry) in enumerate(warm_entries(modules)):
            name = f"warm{i:02d}_{entry['robot']}"
            spec_path = cdir / f"{name}.spec.json"
            spec_path.write_text(json.dumps({
                "desc": desc, "entry": entry,
                "result_path": str(cdir / f"{name}.result.json")}))
            jobs.append(compile_sched.Job(
                name=name,
                argv=[PYTHON, str(REPO_ROOT / "test" / "run_split_suite.py"),
                      "--warm-one", str(spec_path)],
                ledger_key=f"warm:{desc}",
                log_path=str(cdir / f"{name}.log")))
            desc_to_job[desc] = name
        for mod in modules:
            names = []
            for e in module_warm(mod):
                jn = desc_to_job.get(_warm_desc(e))
                if jn:
                    names.append(jn)
            if names:
                prereqs[mod] = sorted(set(names))

    if cuda_shards and os.environ.get("GRID_SPLIT_PREWARM", "1") != "0":
        import prewarm_cuda_flagship as pw  # noqa: PLC0415
        prewarm_ids = [t for s in cuda_shards for t in s.targets
                       if 'test_cuda_executable_equivalence' in t or pw.smoke_jobs([t])[0]]
        if prewarm_ids:
            cache_env = cuda_worker_env()
            ids_file = cdir / "prewarm_ids.txt"
            ids_file.write_text("\n".join(prewarm_ids))
            plan_path = cdir / "prewarm_plan.json"
            env = os.environ.copy()
            env.update(cache_env)
            prc = subprocess.run(
                [PYTHON, str(REPO_ROOT / "test" / "prewarm_cuda_flagship.py"),
                 "--plan", "--node-ids", str(ids_file), "--out", str(plan_path)],
                cwd=REPO_ROOT, env=env).returncode
            if prc != 0:
                print(f"  prewarm: --plan failed rc={prc}; cuda shards will "
                      f"compile inline (slower, still correct)", flush=True)
            else:
                plan = json.loads(plan_path.read_text())
                for jname in sorted(plan["jobs"]):
                    jobs.append(compile_sched.Job(
                        name=jname,
                        argv=[PYTHON,
                              str(REPO_ROOT / "test" / "prewarm_cuda_flagship.py"),
                              "--worker", str(plan_path), "--job", jname],
                        ledger_key=jname,
                        env=cache_env,
                        log_path=str(cdir / f"{jname}.log")))
                atom_to_job = plan.get("atom_to_job", {})
                for s in cuda_shards:
                    names = {plan['node_to_job'][t] for t in s.targets
                             if t in plan.get('node_to_job', {})}
                    for robot, base, cell in pw._parse_atoms(list(s.targets)):
                        jn = atom_to_job.get(f"{robot}|{base}|{cell}")
                        if jn:
                            names.add(jn)
                    if names:
                        prereqs[s.name] = sorted(
                            set(prereqs.get(s.name, [])) | names)

    if not jobs:
        return None, [], {}
    if admitted_profile():
        import resource_history
        env = resource_environment()
        units = int(env['GRID_RBD_BUILD_JOBS'])
        identities = {}
        for job in jobs:
            spec_path = cdir / f'{job.name}.spec.json'
            if spec_path.exists():
                recipe = json.loads(spec_path.read_text())['entry']
                kind, robot = 'wrapper', recipe['robot']
                paths = ['grid_assets', 'test/conftest.py', 'bindings/grid_rbd', 'bindings/src']
                job_env = {k: v for k, v in env.items()
                           if k != 'GRID_CUDA_FLOATING_SECOND_ORDER_ENABLE_FDSVA'}
            else:
                recipe = plan['jobs'][job.name]
                kind, robot = 'native', recipe.get('robot', '')
                paths = ['grid_assets', 'test/conftest.py', 'test/cuda_equivalents',
                         'test/prewarm_cuda_flagship.py']
                job_env = env
            job.ledger_key = resource_history.identity(REPO_ROOT, paths, recipe, job_env)
            job.peak_floor_kb = resource_history.compile_floor_kb(kind, robot, units, recipe)
            job.record_history = True
            if adaptive_profile():
                # A native job runs one compiler at a time at any width.
                width = units if kind == 'wrapper' else 1
                job.klass = (kind, robot, resource_history.recipe_name(recipe), width)
                job.cpus = width
                job.peak_floor_kb = resource_history.compile_floor_kb(kind, robot, width, recipe)
            identities[job.name] = dict(key=job.ledger_key, floor_kb=job.peak_floor_kb,
                                        kind=kind, recipe=recipe, environment=job_env, paths=paths)
        (cdir / 'resource-identities.json').write_text(json.dumps(identities, indent=2))
    ledger = compile_sched.Ledger(
        REPO_ROOT / "test" / ".split_suite" / "compile_rss.json")
    if ledger.dropped_legacy:
        print(f"  compile ledger: schema {compile_sched.LEDGER_SCHEMA} (process-tree "
              f"peaks); {ledger.dropped_legacy} legacy ru_maxrss entries dropped — "
              f"unmeasured jobs predict {compile_sched.DEFAULT_PEAK_KB >> 20} GB until re-measured")
    if serial_resource_profile():
        options = dict(max_jobs=1)
    elif bounded_overlap_profile():
        options = dict(max_jobs=positive_int_env("GRID_SPLIT_COMPILE_JOBS", 2),
                       cap_kb=memory_cap_kb())
    elif adaptive_profile():
        options = dict(max_jobs=positive_int_env("GRID_SPLIT_COMPILE_JOBS", os.cpu_count() or 1),
                       cap_kb=memory_cap_kb(), class_history=class_history(),
                       cpu_budget=os.cpu_count() or 1)
    else:
        options = dict(max_jobs=max_jobs, cap_kb=memory_cap_kb())
    if admitted_profile():
        options.update(floor_kb=host_reserve_kb(), default_peak_kb=SERIAL_PEAK_KB,
                       margin=SERIAL_MARGIN, strict_memory=True)
    pool = compile_sched.RamScheduler(ledger, label="pool", **options)
    # Unblock earlier shards before warming unrelated robots alphabetically;
    # within a consumer, heaviest (ledger wall time) first.
    ordered_names = list(modules) + [s.name for s in cuda_shards]
    jobs = prioritize_compile_jobs(jobs, ordered_names, prereqs, ledger)
    return pool, jobs, prereqs


def prioritize_compile_jobs(jobs, shard_names: list[str], prereqs: dict, ledger=None):
    """Stable order by each job's earliest consumer; never split cache groups.

    R3 (2026-10-10): within one consumer rank the pool launches the job with
    the longest recorded wall time FIRST — the pool's makespan is its
    last-started straggler (the overnight tail: the h1_2 flagship job, 4.5 h,
    started late and ran alone for the final hour). Unrecorded jobs rank at
    DEFAULT_SECS, so a known-heavy job still goes ahead of them."""
    rank = {}
    for index, name in enumerate(shard_names):
        for job in prereqs.get(name, []):
            rank.setdefault(job, index)

    def secs(job) -> float:
        if ledger is None:
            return 0.0
        return ledger.predict_secs(getattr(job, "ledger_key", job.name))
    return sorted(jobs, key=lambda job: (rank.get(job.name, len(shard_names)), -secs(job)))


def pending_compile_jobs(spec: ShardSpec, pool, prereqs: dict) -> list[str]:
    """Only the compile pool owns these keys until its completion events fire."""
    if pool is None:
        return []
    return [name for name in prereqs.get(spec.name, [])
            if name in pool.done_events and not pool.done_events[name].is_set()]


def next_ready_shard(shards: list[ShardSpec], pool, prereqs: dict):
    """Choose the earliest ready shard without changing membership or names.

    Failed prewarms also signal completion: their tests retry compilation inline
    and report the actual outcome. They are never silently omitted.
    """
    return next((s for s in shards if not pending_compile_jobs(s, pool, prereqs)), None)


def report_pool(pool, out_dir: Path) -> int:
    """Print pool outcomes; feed the peak-RSS ledger from REAL builds only
    (cache-HIT invocations must not shrink future predictions). Returns the
    count of failed compile jobs (informational — a failed pre-warm's shard
    still runs and reports properly via pytest)."""
    if pool is None:
        return 0
    cdir = out_dir / "compile"
    failed = 0
    for name, res in sorted(pool.results.items()):
        detail = ""
        rp = cdir / f"{name}.result.json"
        if rp.exists():  # wrapper warm job: result JSON carries HIT/BUILT
            try:
                r = json.loads(rp.read_text())
                detail = f"{r['status']} {r['detail']}"
                real_build = r["status"] == "BUILT"
            except (ValueError, KeyError):
                real_build = False
        else:  # prewarm job: a real build leaves the module's compile line in the log
            try:
                log_text = (cdir / f"{name}.log").read_text(errors="replace")
            except OSError:
                log_text = res.stdout_tail
            real_build = ("compiling runner" in log_text or "cache miss" in log_text
                          or "executable miss" in log_text)
        drained = getattr(pool, "stopped", False) and (
            res.rc == -1 or (res.rc < 0 and "not attempted" in res.stdout_tail)
            or res.rc == -15)
        if res.rc not in (0,) and drained:
            # The pool was stopped after the shards finished: killed in flight
            # (SIGTERM, rc=-15) or never attempted (rc=-1). Nothing depended
            # on these any more — not a failure.
            print(f"  POOL-CANCELLED {name}: rc={res.rc} (pool drained)")
        elif res.rc not in (0,):
            failed += 1
            print(f"  POOL-FAIL {name}: rc={res.rc} {detail} "
                  f"(log: {cdir / (name + '.log')})")
        if real_build and res.peak_kb > 0 and not (cdir / 'resource-identities.json').exists():
            job_key = (f"warm:{json.loads((cdir / f'{name}.spec.json').read_text())['desc']}"
                       if (cdir / f"{name}.spec.json").exists() else name)
            pool.ledger.record(job_key, res.peak_kb, res.secs)
    return failed


def _launch_shard(spec: ShardSpec, out_dir: Path, receipts: bool,
                  extra_args: list[str]) -> _ShardRun:
    """Start one shard's pytest in its own session (so a kill takes the WHOLE
    process group — otherwise pytest dies but its nvcc/cicc grandchildren
    survive as orphans and poison the next shard's run: bench-orchestration
    trap, "pkill orphans, GPU/CPU EMPTY before the next leg")."""
    xml_path = out_dir / f"{spec.name}.xml"
    log_path = out_dir / f"{spec.name}.log"
    cmd = [PYTHON, "-m", "pytest", *spec.targets,
           "-q", "-rf", f"--junitxml={xml_path}"]
    if spec.apply_marker:
        cmd += ["-m", "gpu_proof"]
    cmd += extra_args
    if receipts:
        rdir = out_dir / "receipts"
        rdir.mkdir(exist_ok=True)
        cmd += ["--gpu-proof-enable",
                f"--gpu-proof-out={rdir / (spec.name + '.json')}",
                f"--gpu-proof-shard={spec.name}",
                "--gpu-proof-shard-fingerprint-paths="
                + ",".join(spec.fingerprint_paths)]
    env = os.environ.copy()
    if receipts:
        env["GRID_RECEIPT_CACHE_PHASE"] = "inline"
    if spec.domain == "cuda":
        # The cuda suite's artifact-cache default is CWD-relative — pin it
        # absolute so every shard (incl. nested pytest processes) shares
        # ONE warm cache. Its writers are per-key flock'd (2026-10-01), so
        # GRID_SPLIT_SHARD_JOBS>1 shards may share it.
        env.update(cuda_worker_env())
        if receipts:
            # A4: per-shard header content-key sidecar (recorded by the
            # cuda conftest; consumed by Wave A' refresh planning). Fresh
            # file per attempt so a re-run can't append onto stale rows.
            keys_path = out_dir / "receipts" / f"{spec.name}.header_keys.jsonl"
            keys_path.unlink(missing_ok=True)
            env["GRID_HEADER_KEYS_OUT"] = str(keys_path)
    else:
        # The module's build requests, for the pool on the next run. Fresh file
        # per attempt, like the header keys above.
        record_path = _build_record_path(out_dir, spec)
        record_path.unlink(missing_ok=True)
        env[_build_record_env()] = str(record_path)
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True, env=env)
    return _ShardRun(spec, proc, log, log_path, xml_path)


def _build_record_env() -> str:
    import build_ledger  # noqa: PLC0415
    return build_ledger.RECORD_ENV


def _build_record_path(out_dir: Path, spec: ShardSpec) -> Path:
    return out_dir / "builds" / f"{spec.name}.jsonl"


def _store_build_requests(spec: ShardSpec, out_dir: Path) -> None:
    """After a clean wrapper shard: keep what it asked the shared cache to build."""
    import build_ledger  # noqa: PLC0415
    if spec.domain != "wrappers" or len(spec.targets) != 1:
        return
    module_path = REPO_ROOT / spec.targets[0]  # the shard's name may be a recycled one
    if not module_path.is_file():
        return
    try:
        build_ledger.store(module_path.stem, module_path,
                           build_ledger.read_records(_build_record_path(out_dir, spec)))
    except OSError as exc:  # the record is a hint: never fail a green shard over it
        print(f"  build record for {spec.name} not stored: {exc}", flush=True)


def _finish_shard(run: _ShardRun, rc, results: list[dict], out_dir: Path) -> None:
    spec, xml_path = run.spec, run.xml_path
    dt = time.monotonic() - run.t0
    # VRAM watermark AFTER the shard's process exits: per-shard isolation
    # means memory.used should return to the desktop baseline every time.
    # A rising floor here = leaked device allocations surviving process
    # exit (the driver-wedge signature) — the accumulation-probe dataset.
    try:
        vram = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout.strip().split("\n")[0]
    except Exception:
        vram = "?"
    junit = parse_junit(xml_path)
    if junit is None:
        kind = "CASUALTY" if rc != 0 else "NO-XML"
        row = dict(shard=spec.name, domain=spec.domain, rc=rc, secs=dt,
                   kind=kind, vram=vram, tests=0, failures=0, errors=0,
                   skipped=0, failed=[], fresh=True)
    else:
        t, f, e, s, failed = junit
        if rc == 0:
            kind = "OK"
        elif rc == 5 and t == 0 and f + e == 0:
            # pytest exit 5 = "no tests collected". For a wrappers module
            # that is a benign -k deselection (SCOPE narrowing). For a
            # cuda shard the targets are EXPLICIT node ids — all of them
            # vanishing means the partition is stale vs the tree (e.g. a
            # --resume across test edits): loud, never clean...unless the
            # caller really did pass a -k through the pytest passthrough.
            benign = spec.domain == "wrappers" or "-k" in extra_args
            kind = "DESELECTED" if benign else "STALE-IDS"
        elif f + e > 0:
            kind = "FAILURES"
        elif s > 0:
            # SUITE FLOOR: conftest forces rc=1 on env-guard skips on a
            # capable box; the XML itself is clean.
            kind = "FLOOR-SKIP"
        else:
            kind = "RC!=0"
        row = dict(shard=spec.name, domain=spec.domain, rc=rc, secs=dt,
                   kind=kind, vram=vram, tests=t, failures=f, errors=e,
                   skipped=s, failed=failed, fresh=True)
    results.append(row)
    _write_ledger(out_dir, results)
    if row["kind"] == "OK":
        _store_build_requests(spec, out_dir)
    est = (f", est {spec.est_secs / 60:.0f}min vs {dt / 60:.0f}min"
           if spec.domain == "cuda" and spec.est_secs else "")
    print(f"[{datetime.now():%H:%M:%S}] {spec.name}: {row['kind']} "
          f"({row['tests']} tests, {row['failures']}F/{row['errors']}E/"
          f"{row['skipped']}S, rc={rc}, {dt:.0f}s{est}, "
          f"vram={row['vram']}MiB)", flush=True)


def phase_run(shards: list[ShardSpec], out_dir: Path, receipts: bool,
              extra_args: list[str],
              prior_results: list[dict],
              pool=None, prereqs: dict | None = None, admission=None) -> tuple[list[dict], bool]:
    """Returns (results incl. prior clean rows, paused).

    Runs ``shard_jobs()`` shards at a time (see that docstring for why >1 is
    safe and what bounds it). PAUSE stops NEW launches and returns once the
    in-flight shards have finished; Ctrl-C/SIGTERM kills the in-flight groups
    and leaves them out of the ledger so --resume re-runs them from scratch."""
    results = list(prior_results)
    if pool is not None:
        # GPU shards need host RAM too — tighten the pool's live floor for the
        # rest of the run (admissions only; running compiles finish).
        pool.raise_floor(host_reserve_kb())
    pending = list(shards)
    prereqs = prereqs or {}
    jobs = shard_jobs()
    print(f"  shard jobs: {jobs} (GRID_SPLIT_SHARD_JOBS)", flush=True)
    running: list[_ShardRun] = []
    waiting = False
    paused = False
    resource_ledger = None
    if admitted_profile():
        import compile_sched
        import resource_history
        resource_ledger = compile_sched.Ledger(REPO_ROOT / 'test/.split_suite/shard_rss.json')
        resource_keys = {s.name: shard_resource_key(s, extra_args) for s in shards}
        (out_dir / 'shard-resource-identities.json').write_text(json.dumps(resource_keys, indent=2))
    try:
        while pending or running:
            if admission is not None and not paused:
                if admission.pressure() or (pool is not None and pool.resource_blocked):
                    reason = admission.blocked or pool.resource_blocked
                    pause_for_resources(out_dir, reason)
                    if pool is not None:
                        pool.stop()
                    paused = True
            if not paused and (out_dir / "PAUSE").exists():
                paused = True
                print(f"[{datetime.now():%H:%M:%S}] PAUSE file present — no new "
                      f"launches; {len(running)} in flight, {len(pending)} pending "
                      f"(rm it, then --resume {out_dir})", flush=True)
            while not paused and pending and len(running) < jobs:
                spec = next_ready_shard(pending, pool, prereqs)
                if spec is None:
                    break
                predicted = int(SERIAL_PEAK_KB * SERIAL_MARGIN)
                if resource_ledger is not None:
                    floor = resource_history.shard_floor_kb(spec.targets)
                    predicted = max(int(floor * SERIAL_MARGIN), resource_ledger.predict_kb(
                        resource_keys[spec.name], floor, SERIAL_MARGIN))
                    if adaptive_profile():
                        predicted = int(class_history().predict_kb(
                            *shard_class(spec), floor) * SERIAL_MARGIN)
                if serial_resource_profile():
                    import compile_sched
                    available = compile_sched.mem_available_kb()
                    required = predicted + GPU_PHASE_FLOOR_KB
                    if available < required:
                        pause_for_resources(out_dir, f"shard admission: available {available} KiB "
                                            f"< required {required} KiB (compile allowance + reserve)")
                        paused = True
                        break
                token = "shard:" + spec.name
                if admission is not None:
                    if not admission.reserve(token, predicted):
                        if not admission.active and admission.give_up():
                            pause_for_resources(out_dir, admission.refusal)
                            paused = True
                            if pool is not None:
                                pool.stop()
                        break
                if serial_resource_profile():
                    print(f"[resource] admit shard {spec.name}: available {available} KiB, "
                          f"required {required} KiB", flush=True)
                waiting = False
                pending.remove(spec)
                try:
                    run = _launch_shard(spec, out_dir, receipts, extra_args)
                except BaseException:
                    if admission is not None:
                        admission.release(token)
                    raise
                if admission is not None:
                    admission.attach(token, run.proc.pid)
                # Resolve the owner on each poll: workers can finish or start
                # while this shard waits for their content-key lock.
                run.compile_owners = lambda: (
                    (pool.running_pids() if pool is not None and hasattr(pool, 'running_pids') else [])
                    + [r.proc.pid for r in running if hasattr(r.proc, 'pid')])
                running.append(run)
            if not running:
                if paused or not pending:
                    break
                if not waiting:
                    print(f"[{datetime.now():%H:%M:%S}] all {len(pending)} pending "
                          "shards are waiting on compile jobs …", flush=True)
                    waiting = True
                # A bounded wait lets a later shard become runnable first and
                # keeps PAUSE responsive.
                need = pending_compile_jobs(pending[0], pool, prereqs)
                if need:
                    pool.done_events[need[0]].wait(timeout=0.25)
                else:
                    # Ready shard waiting for a pool reservation to drain.
                    time.sleep(.25)
                continue
            finished = [(run, rc) for run in running for rc in (run.poll(),) if rc is not None]
            for run, rc in finished:
                running.remove(run)
                run.close()
                if admission is not None:
                    peak = admission.release("shard:" + run.spec.name)
                    if resource_ledger is not None:
                        resource_ledger.record(resource_keys[run.spec.name], peak,
                                               time.monotonic() - run.t0)
                    if adaptive_profile() and rc == 0 and getattr(run, 'saw_compiler', False):
                        # Only a shard that compiled inline measures a cold shard.
                        kind, robot, name, units = shard_class(run.spec)
                        class_history().record(kind, robot, name, units, peak,
                                               secs=time.monotonic() - run.t0)
                _finish_shard(run, rc, results, out_dir)
            if not finished:
                time.sleep(5)
    except (KeyboardInterrupt, SystemExit):
        for run in running:
            _kill_group(run.proc)
            run.close()
            if admission is not None:
                admission.release("shard:" + run.spec.name)
        raise
    return results, paused


def main() -> int:
    with ExitStack() as cleanup:
        return _main(cleanup)


def _main(cleanup: ExitStack) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modules", nargs="*", help="subset of wrapper module stems to run")
    ap.add_argument("--skip-warm", action="store_true")
    ap.add_argument("--receipts", action="store_true",
                    help="write per-shard schema-2 receipts and merge them "
                         "into <out>/gpu-proof.json at the end")
    ap.add_argument("--receipts-carry-from", default=None, metavar="RECEIPT",
                    help="with --receipts: carry still-valid shards from this "
                         "older merged receipt (gpu-proof merge --carry-from)")
    ap.add_argument("--changed-only", action="store_true",
                    help="skip WRAPPER modules whose input fingerprint (module "
                         "file + conftest + URDFs + codegen/template hashes + "
                         "toolchain) matches the last GREEN run in "
                         "test/.split-suite-state.json (cuda shards always run "
                         "— their composition is duration-dependent)")
    ap.add_argument("--all", action="store_true",
                    help="force a full run (explicitly overrides --changed-only)")
    ap.add_argument("--domains", default="wrappers",
                    help="comma list of test domains to run: wrappers,cuda "
                         "(default wrappers — byte-compatible with the "
                         "module-based driver)")
    ap.add_argument("--cuda-k", default=None, metavar="EXPR",
                    help="-k narrowing applied to the cuda COLLECTION (shards "
                         "then attest exactly the narrowed scope; wrapper "
                         "shards never take -k — see run_gpu_proof.sh)")
    ap.add_argument("--shard-budget-mins", type=float,
                    default=float(os.environ.get(
                        "GRID_SPLIT_SHARD_BUDGET_MINS", "30")),
                    help="target max ESTIMATED minutes per cuda shard "
                         "(default 30; a single atom over budget gets its "
                         "own shard)")
    ap.add_argument("--resume", default=None, metavar="OUTDIR",
                    help="resume an interrupted/paused run: reuse OUTDIR's "
                         "partition.json, skip shards its results.json records "
                         "as clean, re-run the rest, merge everything")
    ap.add_argument("--refresh-from", default=None, metavar="RECEIPT",
                    help="shard-level receipt refresh: re-run ONLY the shards "
                         "whose narrow fingerprints changed vs RECEIPT and "
                         "carry the rest (gpu-proof merge --carry-from; the "
                         "everyday policy allows carried shards, the release "
                         "policy refuses them). Implies --receipts, both "
                         "domains, full scope.")
    ap.add_argument("--out", default=None, help="output dir (default test/.split_suite/<stamp>)")
    scope = ap.add_mutually_exclusive_group()
    scope.add_argument("--plan-manifest", type=Path,
                       help="write the full release manifest from collection only")
    scope.add_argument("--check-manifest", type=Path,
                       help="check full collection against a frozen manifest, without builds")
    ap.add_argument("--prune-receipts", type=int, default=None, metavar="N",
                    help="delete all but the newest N timestamped run dirs under "
                         "test/.split_suite/ (receipt_* and bare <stamp> dirs; the "
                         "rolling durations/RSS ledgers are never touched), then exit")
    ap.add_argument("--print-receipt-target", action="store_true",
                    help="print the test/gpu-proof-receipts.yaml row for the "
                         "GPU in this box (role, arch, receipt path, label; "
                         "tab-separated) and exit; rc 2 when the architecture "
                         "has no row. run_gpu_proof.sh reads this.")
    ap.add_argument("--warm-one", default=None, metavar="SPEC_JSON",
                    help=argparse.SUPPRESS)  # internal pool-worker mode
    ap.add_argument("pytest_args", nargs="*", default=[],
                    help="extra args passed to every pytest invocation (after --)")
    args = ap.parse_args()

    if args.plan_manifest or args.check_manifest:
        if (args.resume or args.refresh_from or args.modules is not None or
                args.cuda_k or args.changed_only or args.receipts or
                args.receipts_carry_from or args.pytest_args or args.skip_warm or
                args.warm_one or args.prune_receipts is not None):
            ap.error("manifest planning requires the unnarrowed, non-recording scope")
        from test.receipt_integrity import write_manifest_ids
        if not receipt_row_for_this_gpu().primary:
            raise ValueError("The release manifest must be planned on the primary receipt GPU")
        ids = plan_release_scope(args.shard_budget_mins * 60)
        if args.plan_manifest:
            write_manifest_ids(ids, args.plan_manifest)
            print(f"Planned {len(ids)} IDs -> {args.plan_manifest}")
        else:
            expected = [line for line in args.check_manifest.read_text().splitlines()
                        if line and not line.startswith('#')]
            if expected != ids:
                raise ValueError("Full collection differs from the canonical frozen manifest")
            print(f"Manifest matches all {len(ids)} scheduled IDs")
        return 0

    if serial_resource_profile():
        # The profile is authoritative even for direct driver invocations.
        os.environ['GRID_RBD_BUILD_JOBS'] = '2'
        os.environ['GRID_SPLIT_COMPILE_JOBS'] = '1'
        os.environ['GRID_SPLIT_SHARD_JOBS'] = '1'
        os.environ.pop(MEMORY_CAP_ENV, None)
    elif bounded_overlap_profile():
        # Two slots and two units unless the launcher (or a direct caller)
        # states otherwise; one shard always. Pool workers inherit these.
        for key in ('GRID_SPLIT_COMPILE_JOBS', 'GRID_RBD_BUILD_JOBS'):
            os.environ[key] = str(positive_int_env(key, 2))
        os.environ['GRID_SPLIT_SHARD_JOBS'] = '1'
        memory_cap_kb()  # reject a malformed cap before any work
    elif adaptive_profile():
        slots, units, largest, budget = plan_adaptive()
        os.environ['GRID_SPLIT_COMPILE_JOBS'] = str(slots)
        os.environ['GRID_RBD_BUILD_JOBS'] = str(units)
        os.environ['GRID_SPLIT_SHARD_JOBS'] = str(positive_int_env('GRID_SPLIT_SHARD_JOBS', 1))
        gib = 1024 * 1024
        print(f"Adaptive plan: budget {budget / gib:.1f} GiB, {units} units per build, "
              f"up to {slots} pool jobs, largest single charge {largest / gib:.1f} GiB", flush=True)
        if largest > budget:
            print("  the largest recorded build does not fit this budget at one unit; "
                  "it will wait and then pause", flush=True)

    if args.warm_one:
        return warm_one_worker(args.warm_one)

    if args.print_receipt_target:
        try:
            row = receipt_row_for_this_gpu()
        except ValueError as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 2
        print("\t".join(["primary" if row.primary else "secondary",
                         str(row.arch), row.receipt, row.label]))
        return 0

    if args.prune_receipts is not None:
        # Retention housekeeping (N3, 2026-09-09): run dirs are append-only
        # otherwise and quietly accumulate. Keep the newest N; a dir named
        # in a live SPLIT_RESUME should simply not be pruned mid-run — this
        # is an explicit, standalone invocation, not part of a pass.
        import shutil as _shutil
        root = Path(__file__).resolve().parent / ".split_suite"
        runs = sorted(p for p in root.iterdir()
                      if p.is_dir() and (p.name.startswith("receipt_")
                                         or p.name[:8].isdigit()))
        doomed = runs[:-args.prune_receipts] if args.prune_receipts > 0 else runs
        for p in doomed:
            print(f"prune: {p}")
            _shutil.rmtree(p)
        print(f"kept {len(runs) - len(doomed)} run dir(s), pruned {len(doomed)}")
        return 0

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    bad_domains = [d for d in domains if d not in ("wrappers", "cuda")]
    if bad_domains:
        print(f"FATAL: unknown domain(s): {bad_domains}", file=sys.stderr)
        return 2
    run_wrappers = "wrappers" in domains
    run_cuda = "cuda" in domains

    if args.refresh_from:
        # Refresh is a FULL-receipt operation: any narrowing would make the
        # fresh side attest less than the shards it replaces.
        if args.cuda_k or args.modules or args.changed_only or \
                args.receipts_carry_from:
            print("FATAL: --refresh-from is incompatible with --cuda-k / "
                  "--modules / --changed-only / --receipts-carry-from",
                  file=sys.stderr)
            return 2
        if not Path(args.refresh_from).exists():
            print(f"FATAL: --refresh-from {args.refresh_from}: no such receipt",
                  file=sys.stderr)
            return 2
        args.receipts = True
        args.receipts_carry_from = args.refresh_from
        run_wrappers = run_cuda = True

    if run_cuda and "random" in os.environ.get("GRID_CUDA_THREAD_COUNTS", ""):
        print("FATAL: GRID_CUDA_THREAD_COUNTS contains 'random' — node ids "
              "would be nondeterministic and the cuda partition unsound",
              file=sys.stderr)
        return 2

    if args.resume:
        out_dir = Path(args.resume)
        if not (out_dir / "results.json").exists() and \
                not (out_dir / "partition.json").exists():
            print(f"FATAL: --resume {out_dir}: no results.json/partition.json "
                  f"to resume from", file=sys.stderr)
            return 2
    else:
        out_dir = Path(args.out) if args.out else (
            REPO_ROOT / "test" / ".split_suite"
            / datetime.now().strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    # A stale PAUSE sentinel must not instantly stop the (re)start.
    (out_dir / "PAUSE").unlink(missing_ok=True)

    # Resuming a refresh run: reuse the SAVED plan verbatim (re-planning could
    # disagree with the persisted partition if the tree moved; receipts refuse
    # cross-commit merges anyway, so the saved plan is the only sound one).
    refresh_plan_path = out_dir / "refresh_plan.json"
    refresh_resume_mods: list[str] | None = None
    if args.resume and refresh_plan_path.exists() and not args.refresh_from:
        _rp = json.loads(refresh_plan_path.read_text())
        args.refresh_from = _rp["refresh_from"]
        args.receipts = True
        args.receipts_carry_from = _rp["refresh_from"]
        refresh_resume_mods = list(_rp["wrapper_mods"])
        run_wrappers = run_cuda = True

    # Receipts by architecture (test/gpu-proof-receipts.yaml): resolve the
    # row for this GPU before any GPU work. A secondary row (a Jetson) gets
    # its own header-key ledger and expected-skips baseline; the primary row
    # keeps the paths above untouched. A carry/refresh source from another
    # architecture is refused here, before planning.
    global HEADER_KEYS_PATH
    receipt_row = None
    if args.receipts:
        try:
            receipt_row = receipt_row_for_this_gpu()
        except ValueError as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 2
        if args.receipts_carry_from:
            refusal = refuse_cross_arch_carry(args.receipts_carry_from, receipt_row)
            if refusal:
                print(f"FATAL: {refusal}", file=sys.stderr)
                return 2
        HEADER_KEYS_PATH = REPO_ROOT / receipt_row.header_keys
        if not receipt_row.primary:
            print(f"=== receipt target: {receipt_row.receipt} ({receipt_row.sm}, "
                  f"{receipt_row.label}; secondary, gpu-proof.json is not "
                  f"written; header keys in {receipt_row.header_keys}) ===")

    unknown = [m for m in (args.modules or []) if not (WRAPPERS_DIR / f"{m}.py").exists()]
    if unknown:
        print(f"FATAL: unknown module(s): {unknown}", file=sys.stderr)
        return 2

    if refresh_resume_mods is not None:
        modules = refresh_resume_mods
    else:
        modules = (args.modules or discover_modules()) if run_wrappers else []
        if run_wrappers and args.receipts:
            modules, _ = plan_wrapper_scope(modules)

    refresh_cuda_shards: list[ShardSpec] | None = None
    if args.refresh_from:
        if refresh_resume_mods is not None:
            refresh_cuda_shards = load_partition(out_dir) or []
            print(f"=== refresh resume: {len(modules)} wrapper module(s) + "
                  f"{len(refresh_cuda_shards)} cuda shard(s) from the saved plan ===")
        else:
            from pytest_gpu_proof.merge import plan_carry  # noqa: PLC0415
            old = json.loads(Path(args.refresh_from).read_text())
            stale_names, carried_names, modules, refresh_cuda_shards = \
                plan_refresh(
                    old, collect_cuda_node_ids(None), modules,
                    load_durations(), args.shard_budget_mins * 60.0,
                    plan_carry(old, repo_root=str(REPO_ROOT)))
            print(f"=== refresh vs {args.refresh_from}: {len(stale_names)} "
                  f"stale / {len(carried_names)} carried shard(s); re-running "
                  f"{len(modules)} wrapper module(s) + "
                  f"{len(refresh_cuda_shards)} fresh cuda shard(s) ===")
            for n in stale_names:
                print(f"  STALE {n}")
            if not modules and not refresh_cuda_shards:
                from pytest_gpu_proof.fingerprint import recompute_fingerprint  # noqa: PLC0415
                try:
                    digest_now = recompute_fingerprint(
                        old.get("fingerprint") or {}, root=str(REPO_ROOT))["digest"]
                except Exception as exc:  # unreadable scope → let verify decide
                    print(f"  receipt-level fingerprint not recomputable ({exc})")
                    digest_now = None
                resign = resign_module_if_fingerprint_moved(
                    old, carried_names, load_durations(), digest_now)
                if resign is None:
                    print("nothing stale — the receipt already covers this tree")
                    return 0
                print(f"  receipt-level fingerprint moved (a fingerprint path outside "
                      f"every shard's narrow paths changed); re-running wrapper "
                      f"module {resign} so the merged receipt is re-signed at HEAD")
                modules = [resign]
                stale_names.append(resign)
                carried_names.remove(resign)
            if os.environ.get("GRID_SPLIT_REFRESH_DRY") == "1":
                print("GRID_SPLIT_REFRESH_DRY=1 — plan printed, not running")
                return 0
            refresh_plan_path.write_text(json.dumps(
                {"refresh_from": args.refresh_from, "wrapper_mods": modules,
                 "carried": carried_names, "stale": stale_names}, indent=1))

    fingerprints = {}
    skipped_unchanged: list[str] = []
    if run_wrappers and args.changed_only and not args.all:
        state = load_state()
        for mod in modules:
            fingerprints[mod] = module_fingerprint(mod)
        skipped_unchanged = [m for m in modules
                             if state.get(m) == fingerprints[m]]
        modules = [m for m in modules if m not in skipped_unchanged]
        print(f"=== --changed-only: {len(skipped_unchanged)} unchanged module(s) "
              f"skipped, {len(modules)} to run ===")
        for m in skipped_unchanged:
            print(f"  UNCHANGED {m}")
        if not modules and not run_cuda and \
                not (args.receipts and args.receipts_carry_from):
            print("nothing to run — all module fingerprints match the last green run")
            return 0

    if args.receipts:
        from test.receipt_cache_counts import capture_cache_counts
        cleanup.enter_context(capture_cache_counts(out_dir))

    # RAM-aware parallel compile pool (2026-08-18): Phase A wrapper warm +
    # cuda flagship pre-warm run as admission-controlled parallel workers that
    # OVERLAP GPU shard execution — a shard waits only for its own compile
    # jobs. GRID_SPLIT_COMPILE_JOBS=0 restores the serial inline path.
    pool_jobs_n = int(os.environ.get("GRID_SPLIT_COMPILE_JOBS", "5") or "0")

    specs: list[ShardSpec] = []
    if run_wrappers:
        for w in drift_guard(modules):
            print(f"WARM-MANIFEST DRIFT: {w}")
        if not args.skip_warm and pool_jobs_n == 0:
            print(f"=== Phase A: compile-warm ({len(WARM_MANIFEST)} modules' robots, serial) ===")
            for desc, status, secs, detail in phase_warm(out_dir):
                print(f"  {status:12s} {secs:7.1f}s  {desc}  {detail}")
        # Wrapper shards fingerprint the BINDINGS SOURCE alongside their test
        # module (user decision 2026-09-09): the wrapper tests import
        # bindings/grid_rbd, so a bindings-only change must stale them — before
        # this, an entire bindings refactor shipped under carry because only
        # test-file edits were fingerprinted. Deliberately NOT extended to the
        # cuda domain (grid_codegen inputs there would turn every codegen edit
        # into a multi-day full-domain refresh; that class stays covered by the
        # byte-gates + equivalence smokes + release-policy full passes).
        specs += wrapper_specs(modules)

    if run_cuda:
        if refresh_cuda_shards is not None:
            cuda_shards = refresh_cuda_shards
            save_partition(out_dir, cuda_shards)
            for s in cuda_shards:
                print(f"  {s.name:42s} {len(s.targets):4d} ids  "
                      f"est {s.est_secs / 60:6.1f} min")
            specs += cuda_shards
        else:
            cuda_shards = load_partition(out_dir) if args.resume else None
            if cuda_shards is None:
                budget = args.shard_budget_mins * 60.0
                cuda_shards, cuda_ids = build_cuda_shards(args.cuda_k, budget)
                save_partition(out_dir, cuda_shards)
                print(f"=== cuda partition: {len(cuda_ids)} node ids -> "
                      f"{len(cuda_shards)} shard(s) "
                      f"(budget {args.shard_budget_mins:.0f} min) ===")
                for s in cuda_shards:
                    over = ("  <-- over budget (single unsplittable atom)"
                            if s.est_secs > budget else "")
                    print(f"  {s.name:42s} {len(s.targets):4d} ids  "
                          f"est {s.est_secs / 60:6.1f} min{over}")
            else:
                print(f"=== cuda partition: reusing {len(cuda_shards)} shard(s) "
                      f"from {out_dir / 'partition.json'} ===")
            specs += cuda_shards

    prior: list[dict] = []
    if args.resume:
        prior = load_prior_results(out_dir, {s.name for s in specs}, require_receipts=args.receipts)
        if prior:
            print(f"=== --resume: {len(prior)} clean shard(s) kept, "
                  f"{len(specs) - len(prior)} to run ===")
    prior_clean = {r["shard"] for r in prior}
    to_run = [s for s in specs if s.name not in prior_clean]

    pool = None
    prereqs: dict[str, list[str]] = {}
    if pool_jobs_n > 0:
        cuda_specs = [s for s in to_run if s.domain == "cuda"]
        pool, pool_jobs, prereqs = build_compile_pool(
            out_dir,
            warm=run_wrappers and not args.skip_warm,
            cuda_shards=cuda_specs,
            modules=[s.name for s in to_run if s.domain == "wrappers"],
            max_jobs=pool_jobs_n)
        if pool is not None:
            schedule = ("finishes before GPU shards" if serial_resource_profile()
                        else "overlaps GPU shard execution")
            print(f"=== compile pool: {len(pool_jobs)} job(s), "
                  f"{pool.max_jobs} slots, budget "
                  f"{pool.budget_kb // (1024 * 1024)} GiB"
                  + (f", memory cap {pool.cap_kb / (1024 * 1024):g} GiB"
                     if pool.cap_kb is not None else "")
                  + f" ({schedule}) ===")

    import signal

    def _sigterm(_sig, _frm):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _sigterm)

    print(f"=== Phase B: per-shard runs -> {out_dir} ===")
    try:
        # Start workers only after cancellation handling and cleanup are active.
        results, paused = run_phases(to_run, out_dir, args.receipts, args.pytest_args,
                                    prior, pool, pool_jobs, prereqs)
    except KeyboardInterrupt:
        if pool is not None:
            pool.kill_all()
        print(f"\nINTERRUPTED — completed shards are in {out_dir}/results.json; "
              f"continue with --resume {out_dir}", flush=True)
        return 130
    finally:
        # Normal completion: every job was some shard's prereq, so the pool is
        # drained. PAUSE / resume-with-clean-shards can leave queued or running
        # workers — kill them (their caches re-warm on the next run; PAUSE must
        # actually free the box, and orphaned compilers must never outlive us).
        if pool is not None:
            pool.kill_all()

    if pool is not None:
        pool_failed = report_pool(pool, out_dir)
        if pool_failed:
            print(f"  compile pool: {pool_failed} job(s) failed — affected "
                  f"shards compiled inline or reported the failure themselves")

    print("\n=== SPLIT SUITE SUMMARY ===")
    tot = dict(tests=0, failures=0, errors=0, skipped=0)
    bad = 0
    for r in results:
        for k in tot:
            tot[k] += r[k]
        clean = r["kind"] in CLEAN_KINDS
        flag = "" if clean else "  <-- "
        if not clean:
            bad += 1
        carried = "" if r.get("fresh", True) else " (prior run)"
        print(f"  {r['shard']:42s} {r['kind']:10s} rc={r['rc']!s:>7} "
              f"{r['tests']:4d}T {r['failures']}F {r['errors']}E "
              f"{r['skipped']}S{flag}{carried}")
        for name in r["failed"]:
            print(f"      FAILED {name}")
    print(f"\n  TOTAL: {tot['tests']} tests, {tot['failures']}F "
          f"{tot['errors']}E {tot['skipped']}S across {len(results)} shards"
          + (f" (+{len(skipped_unchanged)} unchanged-skipped)" if skipped_unchanged else "")
          + f"; {bad} shard(s) not clean")

    # Update the green-state fingerprints for WRAPPER modules that ended clean
    # THIS run (--changed-only skip data; never for failures, never for prior
    # rows — their fingerprints belong to the run that produced them).
    state = load_state()
    for r in results:
        if r["kind"] == "OK" and r.get("domain") == "wrappers" \
                and r.get("fresh", True):
            mod = r["shard"]
            state[mod] = fingerprints.get(mod) or module_fingerprint(mod)
    save_state(state)

    if paused:
        print(f"PAUSED — continue with --resume {out_dir} "
              f"(receipts merge deferred to the completing run)")
        return 3

    # Merge shard receipts into one verifiable artifact. On --resume this
    # re-globs receipts/, folding prior clean shards' receipts back in;
    # cross-commit staleness is machine-guarded (shards disagreeing on the
    # commit SHA refuse to merge).
    if args.receipts:
        rdir = out_dir / "receipts"
        shards = sorted(str(p) for p in rdir.glob("*.json")) if rdir.exists() else []
        if shards:
            merged = out_dir / "gpu-proof.json"
            unsigned = shard_receipts_unsigned(shards)
            if unsigned is None:
                print("  receipts: shard receipts disagree on signing (some "
                      "signed, some unsigned); refusing to merge")
                mrc = 1
            else:
                cmd = merge_command(shards, args.receipts_carry_from, unsigned,
                                    merged)
                mrc = subprocess.run(cmd, cwd=REPO_ROOT).returncode
                print(f"  receipts: merged {len(shards)} shard(s) -> {merged} "
                      f"(rc={mrc}{', unsigned' if unsigned else ''})"
                      + (f" carrying from {args.receipts_carry_from}"
                         if args.receipts_carry_from else ""))
            if mrc == 0:
                # The ONE scope/policy gate, fired here while the tree is
                # still byte-clean (header keys are written below): the
                # everyday policy's required_test_manifest (exact collection),
                # expected-skips baseline, fingerprint, ancestry, signature
                # (an unsigned merge is accepted loudly and re-signed on the
                # desktop; the launcher never publishes it).
                vcmd = [GPU_PROOF, "verify", "--receipt", str(merged),
                        "--repo", str(REPO_ROOT),
                        "--policy", str(REPO_ROOT / "test/gpu-proof-policy.yaml"),
                        "--expected-skips",
                        str(REPO_ROOT / receipt_row.expected_skips)]
                if unsigned:
                    vcmd.append("--allow-unsigned")
                vrc = subprocess.run(vcmd, cwd=REPO_ROOT).returncode
                print(f"  receipts: everyday-policy verify of {merged} (rc={vrc})")
                if unsigned and vrc == 0:
                    print(f"  receipts: UNSIGNED merge verified; re-sign on the "
                          f"desktop from the same shards: gpu-proof merge --out "
                          f"{receipt_row.receipt} --repo . {rdir}/*.json and "
                          f"commit it with {receipt_row.header_keys}")
                mrc = vrc
            if mrc != 0:
                bad += 1
            elif bad == 0:
                update_durations(merged)
                aggregate_header_keys(rdir, results, merged)
        else:
            print("  receipts: no shard receipts were produced")

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
