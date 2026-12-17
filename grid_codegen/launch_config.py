"""Launch-config bake: grid_assets/launch_configs JSON loading + the generated
launch_cfg<ALGO> emission. H4 move from GRiDCodeGenerator.py (2026-08-27,
verbatim). Module-level names are re-exported from GRiDCodeGenerator for
the external importers (bindings, autotune_ffi, parity goldens)."""
import hashlib
import json
import os
import re

from .algo_registry import build_launch_config_algo_to_symbol, launch_config_descriptors

# ─── A1b launch-config bake (single source of truth) ─────────────────────────
# The autotuned per-(robot,base,algo) {tier,threads} live in
# grid_assets/launch_configs/<robot>/<DEFAULT_GPU>.json. At codegen time we read the
# matching entry and bake it into the generated header as host-side constants
# (grid::launch_cfg<ALGO_*>). This is purely ADDITIVE host content — kernel
# bodies are untouched (Gate-A). A missing robot / GPU / algo falls back to the
# conservative MAX_PERF_LEVEL_THREADS default so un-tuned robots are unaffected.

# DEFAULT GPU whose autotuned config ships baked-in.
LAUNCH_CONFIG_DEFAULT_GPU = "rtx5090_sm120"

# JSON tier name -> emitted TIER_* enum symbol. Global (not per-algo), kept inline.
LAUNCH_CONFIG_TIER_SYMBOL = {
    "shared":  "TIER_SHARED",
    "lite":    "TIER_LITE",
    "minimal": "TIER_MINIMAL",
}

# JSON (bench-abbreviated) algo key -> canonical grid:: host-launcher symbol.
# DERIVED from the per-algo descriptor table (algo_registry.ALGO_DESCRIPTORS):
# {autotune_key: descriptor.key} for every descriptor carrying a launch_cfg. The
# launch_configs JSON inherits the autotune-sweep's short keys; this maps them to
# the host-launcher / kernel base names so the baked enum is unambiguous. Algos
# present in the registry but absent from the autotune sweep simply get no baked
# override (they fall back to the conservative default). Built once at import.
_ALGO_TO_SYMBOL = build_launch_config_algo_to_symbol()


def _launch_configs_dir():
    """Absolute path to the checkout or wheel's bundled launch profiles."""
    from .resources import resource_path
    return str(resource_path('launch_configs'))


# Reviewed source snapshots, independent of the filenames in a checkout.
# Do not regenerate on import: an edited asset must lose its automatic match.
# The original tuning records do not attest to the bytes used for the sweep.
_MODEL_PROFILES = {
    "ab936bfb412f9d94e54563107078d6862349975ee8235e5590f235b3664e6d51": "baxter",
    "e1dc89366bf96aa33ba4ef211884f6d81320ddd2ac6f8b1ad82986e64008be31": "g1",
    "7d19fe48e2e689ee1a032ab99f2a4a8b671d87e73de48d3e65811682a5b48b9e": "go2",
    "dcf7f22984a77adddb58a9f6a3baa2692c665c3700431f7bd96c6b887f9b164e": "h1_2",
    "212533d728ca52c948df44d30393291137b69f4371cdb3a2bce703f3c4ad042a": "h2_plus",
    "94a986da7077a211ea9a869cf25a61ed414b975ec59f564359f12b09e016ba34": "iiwa14",
}


def _profile_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value):
        raise ValueError(f"expected a launch profile ID, got {value!r}")
    return value


def resolve_launch_robot(urdf_bytes, override=None, *, planar_base=False):
    """Choose by exact source bytes or an explicit table ID. No planar tables ship."""
    if override is not None:
        return _profile_id(override)
    if planar_base:
        return None
    return _MODEL_PROFILES.get(hashlib.sha256(urdf_bytes).hexdigest())


def _profile_path(robot_id, gpu):
    return os.path.join(_launch_configs_dir(), _profile_id(robot_id), _profile_id(gpu) + ".json")


_GPU_SELECT_WARNED = set()


def select_launch_config_gpu(robot_id, cuda_arch = None):
    """Pick the grid_assets/launch_configs/<robot_id>/<gpu>.json profile for the
    DEVICE this build targets (audit W15, 2026-09-22). Profiles are named
    ``<gpu>_sm<arch>``; the one whose suffix matches ``cuda_arch`` wins. With
    no match (or no arch) the default profile (``LAUNCH_CONFIG_DEFAULT_GPU``)
    is used and a one-time warning names the mismatch — a config tuned on one
    arch still compiles and runs on another, just not at its measured optimum.
    Returns the profile name (file stem) to hand to load_launch_config."""
    from pathlib import Path
    import warnings as _warnings
    if robot_id is None:
        return LAUNCH_CONFIG_DEFAULT_GPU
    folder = Path(_launch_configs_dir()) / _profile_id(robot_id)
    stems = sorted(f.stem for f in folder.glob("*.json"))
    if cuda_arch:
        suffix = "_sm" + str(int(cuda_arch))
        exact = [st for st in stems if st.endswith(suffix)]
        if exact:
            return LAUNCH_CONFIG_DEFAULT_GPU if LAUNCH_CONFIG_DEFAULT_GPU in exact else exact[0]
        key = (str(robot_id), int(cuda_arch))
        if stems and key not in _GPU_SELECT_WARNED:
            _GPU_SELECT_WARNED.add(key)
            _warnings.warn(
                f"launch config for robot {robot_id!r}: no profile tuned for sm_{int(cuda_arch)} "
                f"(have {stems}); baking {LAUNCH_CONFIG_DEFAULT_GPU!r}. Kernels run correctly but "
                f"not at this GPU's measured thread/tier optimum — run config/autotune_robot.sh "
                f"on this device to add a profile.", UserWarning, stacklevel=2)
    return LAUNCH_CONFIG_DEFAULT_GPU


def load_launch_config(robot_id, floating_base, gpu = LAUNCH_CONFIG_DEFAULT_GPU, profile = "host"):
    """Return {grid_symbol: {"tier": TIER_*, "threads": int}} for (robot_id, base).

    Reads grid_assets/launch_configs/<robot_id>/<gpu>.json and picks the matching base
    ("floating" or "fixed"). Returns {} (-> full fallback) when the file is
    absent / unreadable / lacks the base. Unknown algo keys / tiers are skipped
    individually (so a partially-populated config still bakes what it can).

    `profile` selects WHICH autotune the binding/build wants — the optimal
    thread count is launch-path AND use-case dependent (see autotune_ffi.py):
      * "host" (default): the C++/host launch path, throughput-optimal — the
        `bases` block, baked by the C++ run.py autotune.
      * "ffi":  the jax/torch FFI launch path, batch-to-land (single batched
        launch, wait for all N to land) — the `ffi_bases` block, baked by
        autotune_ffi.py. The SAME kernel has a DIFFERENT thread optimum under
        the FFI launch path (e.g. iiwa14 fd: host best=128, FFI best=768), so a
        binding that inherits the host pick runs ~1.6x slow. Per-algo fallback
        to `bases` when an algo has no FFI entry (partial FFI tuning is fine)."""
    if not robot_id:
        return {}
    path = _profile_path(robot_id, gpu)
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return {}
    base = "floating" if floating_base else "fixed"
    host_block = (doc.get("bases") or {}).get(base) or {}
    # Any non-host profile overlays its <profile>_bases on top of the host bases
    # (per-algo fallback): "ffi" -> ffi_bases (jax), "torch" -> torch_bases,
    # "pybind" -> pybind_bases. An unknown profile or a missing block leaves the
    # host bases untouched -> byte-identical to an un-tuned robot. (ffi behavior is
    # unchanged since "ffi" -> "ffi_bases".)
    if profile != "host":
        overlay = (doc.get(str(profile) + "_bases") or {}).get(base) or {}
        base_block = dict(host_block)
        base_block.update(overlay)
    else:
        base_block = host_block
    out = {}
    for algo_key, cfg in base_block.items():
        symbol = _ALGO_TO_SYMBOL.get(algo_key)
        if symbol is None:
            continue
        tier_sym = LAUNCH_CONFIG_TIER_SYMBOL.get(str(cfg.get("tier", "")).lower())
        threads = cfg.get("threads")
        if tier_sym is None or not isinstance(threads, int) or threads < 1:
            continue
        out[symbol] = {"tier": tier_sym, "threads": int(threads)}
    return out


def baked_launch_cfg(codegen):
    """The launch-config table THIS codegen run bakes, with the same robot/
    profile resolution gen_add_launch_config_helpers uses — the single load
    path, so the launch_cfg<> specializations and the kernel-attribute
    registrations (B2: divergent-tier opt-ins) can never disagree.
    Returns {symbol: {"tier": "TIER_*", "threads": n}}."""
    if hasattr(codegen, "_planned_launch_config"):
        return codegen._planned_launch_config
    robot_id = codegen.launch_config_robot
    profile = getattr(codegen, "launch_config_profile", "host")
    gpu = getattr(codegen, "launch_config_gpu", None) or LAUNCH_CONFIG_DEFAULT_GPU
    return load_launch_config(robot_id, codegen.robot.floating_base, gpu=gpu, profile=profile)


def gen_add_launch_config_helpers(self):
    """Emit the A1b baked launch-config table (single source of truth).

    Reads grid_assets/launch_configs/<robot>/<DEFAULT_GPU>.json for this robot+base and
    emits per-algo `grid::launch_cfg<GRID_ALGO_*>` specializations carrying
    the autotuned {TIER, THREADS}. The primary template falls back to the
    conservative (GRID_DEFAULT_RESOURCE_TIER, MAX_PERF_LEVEL_THREADS) default,
    so any algo without a baked entry — and any robot/GPU without a config —
    compiles exactly as before. Purely additive host-side content: no kernel
    body is emitted here (Gate-A: kernel `__global__` bodies byte-identical).

    HOST launchers / bindings read grid::launch_cfg<ALGO>::{TIER,THREADS} to
    default their launch config, fixing the FFI thread-default pathology at
    the C++ root. Explicit caller-supplied threads still override."""
    cfg = baked_launch_cfg(self)
    robot_id = self.launch_config_robot
    profile = getattr(self, "launch_config_profile", "host")
    # Stable, declaration-ordered list of every algo that COULD carry a config
    # (the canonical grid:: symbols). Emit one enumerator per algo so the
    # table is complete regardless of which algos this robot tuned.
    # Driven from the descriptor table: every algo carrying a baked launch_cfg,
    # in launch_config_descriptors() order (batch 1 = the original 17 as a
    # stable ABI prefix, batch 2+ appended — see algo_registry.py).
    launch_descriptors = launch_config_descriptors()
    algo_symbols = [d.key for d in launch_descriptors]
    enum_names = {d.key: d.enum_name for d in launch_descriptors}
    base_name = "floating" if self.robot.floating_base else "fixed"
    gpu_name = getattr(self, "launch_config_gpu", None) or LAUNCH_CONFIG_DEFAULT_GPU
    if cfg:
        src = "grid_assets/launch_configs/" + str(robot_id) + "/" + gpu_name + ".json (" + base_name + ", profile=" + profile + ")"
    else:
        src = "NONE found for robot=" + str(robot_id) + " base=" + base_name + " gpu=" + gpu_name + " profile=" + profile + " -> conservative fallback"
    self.gen_add_code_lines([
        "",
        "// ─── A1b baked launch config (single source of truth) ───────────────",
        "// Autotuned per-algo {resource tier, threads-per-block} for THIS robot",
        "// + base, baked from " + src + ".",
        "// GRiD kernels are single-block + thread-count-invariant, so (tier,threads)",
        "// is a pure PERFORMANCE choice; HOST launchers / python-jax-torch bindings",
        "// default their launch config from grid::launch_cfg<GRID_ALGO_*>. An algo",
        "// with no autotuned entry (or a robot/GPU with no launch_configs file)",
        "// falls back to the conservative (GRID_DEFAULT_RESOURCE_TIER,",
        "// MAX_PERF_LEVEL_THREADS) default -> un-tuned robots are unaffected.",
        "enum GridAlgo {",
    ])
    for sym in algo_symbols:
        self.gen_add_code_line("    " + enum_names[sym] + ",", )
    self.gen_add_code_lines([
        "    GRID_ALGO_COUNT",
        "};",
        "// Primary template = conservative fallback (matches the historical default).",
        "template <int ALGO> struct launch_cfg {",
        "    static constexpr int TIER    = GRID_DEFAULT_RESOURCE_TIER;",
        "    static constexpr int THREADS = MAX_PERF_LEVEL_THREADS;",
        "};",
    ])
    # Per-algo specializations (only for algos with a baked entry).
    # THREADS is CLAMPED to the tier's __launch_bounds__ (tier_max_threads<TIER>):
    # an autotune may report a count above the tier's launch_bounds because the
    # jax/torch FFI path clamps at launch (grid_clamp_threads_for), but the
    # numpy/pybind host-wrapper path passes the count RAW — an unclamped value >
    # launch_bounds is cudaErrorInvalidValue ("invalid argument"). launch_bounds
    # guarantees tier_max_threads threads are always launchable, so the clamp is
    # exact for the FFI path (a no-op there) and correct for the host path.
    for sym in algo_symbols:
        entry = cfg.get(sym)
        if entry is None:
            continue
        n = str(entry["threads"])
        tmax = "tier_max_threads<" + entry["tier"] + ">()"
        self.gen_add_code_line(
            "template <> struct launch_cfg<" + enum_names[sym] + "> { "
            "static constexpr int TIER = " + entry["tier"] + "; "
            "static constexpr int THREADS = ((" + n + ") < " + tmax + ") ? (" + n + ") : " + tmax + "; };"
        )
    self.gen_add_code_line("")
