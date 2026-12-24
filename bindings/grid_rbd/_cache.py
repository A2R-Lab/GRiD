"""Per-host cache for compiled per-robot .so files (two-stage, content-keyed;
2026-08-19).

Layout:
    ~/.cache/grid-rbd/
    ├── manifest.json              # name -> content-key registry
    ├── bykey/                     # keymap: stage-1 input-key -> stage-2 content-key
    ├── objects/                   # per-unit object cache: <unit>-<content key of that
    │                              #   unit's compile inputs>.o (multi-TU build, 2026-10-09;
    │                              #   _compile._unit_object_key); an unchanged unit links
    │                              #   from here with no nvcc; kept forever (age prune is opt-in).
    └── store/
        ├── <content_key>/
        │   ├── grid.cuh           # generated header
        │   ├── wrapper.cu         # boilerplate that exposes C ABI
        │   ├── robot.so           # compiled per-robot library
        │   ├── meta.json          # NUM_JOINTS / NUM_VEL / NUM_EES / options
        │   ├── build_inputs.json  # the build identity this entry was built under
        │   └── build.log
        └── ...

Two keys (see the "two-stage content-addressed store" section below):
  - STAGE-1 input key = sha256(urdf_bytes + canonical_json(options) +
    codegen-source-tree hash + grid_rbd_version + the BUILD IDENTITY below).
    The keymap maps it to a content key so the warm path (unchanged inputs)
    never regenerates.
  - STAGE-2 content key = sha256 of exactly what nvcc sees (generated
    grid.cuh + wrapper.cu bytes + compile-flag drivers + the toolchain part of
    the build identity); store/ dirs live under it. A codegen edit whose
    emitted bytes are identical re-runs only the cheap CPU generation half —
    never an nvcc rebuild.
  - BUILD IDENTITY (2026-09-22, audit W05) = every input that shapes the
    artifact but is not a caller option: cuda_arch, nvcc path+version, host
    C++ compiler, the CONTENT of the GLASS headers the generator vendors (not
    the submodule commit — a dirty checkout must re-key), the compile-flag
    module (_compile.py), the resolved shared nvcc flag list
    (grid_codegen/nvcc_flags.py, with its GRID_NVCC_FP_FLAGS override),
    wrapper_template.cu, torch/jax ABI tags, the
    generation-time env knobs (GRID_CUDA_TARGET_SHARED_MEM_BYTES,
    GRID_CUDA_TARGET_LITE_SHARED_MEM_BYTES, GRID_CUDA_SHARED_MEM_TYPE_SIZE_BYTES,
    GRID_NO_LICM_BARRIER, GRID_FDSVA_SO_MINV_TILE) and a key-schema number. `build_identity()` returns
    it as a readable dict; each store entry keeps a copy in build_inputs.json
    and a stage-1 hit is honoured ONLY if that record equals the current
    identity (a pointer recorded before the identity existed, or by a
    different toolchain, is a miss — never a silent stale .so).
CUDA arch is part of both keys so a multi-GPU user keeps separate .so files.
GRID_RBD_CUDA_ARCHS (opt-in, 2026-10-15) builds one fat .so for a comma list of
compute capabilities; the sorted list (always including the build's cuda_arch,
whose launch configs the binary carries) is folded into both keys and into the
identity as `cuda_archs`, so a fat build never collides with a single-arch one,
and a load accepts an entry whose `cuda_archs` contains the detected arch.

The manifest binds a human-friendly `name` to a content key. Re-registering the
same name with a different URDF or options overwrites the binding (the old
.so file lingers in store/ for manual GC; future v2 will add `grid-rbd gc`).
"""
from __future__ import annotations

from grid_codegen.env_knobs import GENERATION_ENV_KNOBS as _ALL_GENERATION_ENV_KNOBS, BINDINGS_ENV_KNOBS

from functools import lru_cache
import errno
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ._consumer_toolchain import _host_selection
from . import _store
from ._store import atomic_write_text, entry_lock

try:
    import platformdirs
    _DEFAULT_DIR = Path(platformdirs.user_cache_dir("grid-rbd"))
except ImportError:
    _DEFAULT_DIR = Path.home() / ".cache" / "grid-rbd"


_log = logging.getLogger("grid_rbd")


# ─── records that are not records ────────────────────────────────────────────
# These wrap the readers and the publication of _store.py and live here, not there, for one
# reason: _store.py is hashed into the robot build identity (_compile_source_hash below), and
# that identity is part of every robot's content key. An edit of _store.py gives every robot
# another key and compiles it again. Nothing here changes what is compiled.

# What reading a record can raise: see `is_damage` for which of these mean "no record".
UNREADABLE = (OSError, ValueError, RecursionError)


def is_damage(exc: BaseException) -> bool:
    """Whether a failure to read a record means the record is missing or damaged: not there,
    a directory or a link to itself in its place, a name no file can have, not text, not JSON,
    a number or a nesting no parser takes. A damaged record is a miss, and a build replaces
    it. A permission or other I/O failure is not: the record may be sound, and the caller
    must be told that the store cannot be read."""
    if isinstance(exc, (ValueError, RecursionError, FileNotFoundError, NotADirectoryError, IsADirectoryError)):
        return True
    return isinstance(exc, OSError) and exc.errno in (errno.ELOOP, errno.ENAMETOOLONG)


def read_record(path: Path):
    """The JSON document in `path`, or None when it is missing or damaged (`is_damage`)."""
    try:
        return json.loads(path.read_text())
    except UNREADABLE as exc:
        if not is_damage(exc):
            raise
        return None


def entry_metadata(entry: Path, artifact: str) -> dict | None:
    """As `_store.entry_metadata`: a readable record and all runtime files are required for
    reuse, and permission and other I/O errors are not misses. Here a record or file of ANY
    damaged shape is a miss, not only a missing file or text that is not JSON."""
    try:
        for name in (artifact, "grid.cuh"):
            if not (entry / name).is_file() or (entry / name).stat().st_size == 0:
                return None
    except OSError as exc:
        if not is_damage(exc):
            raise
        return None
    meta = read_record(entry / "meta.json")
    return meta if isinstance(meta, dict) else None


def entry_fault(entry: Path, artifact: str) -> str:
    """Why `entry_metadata` found no whole entry, in words for a message."""
    for name in (artifact, "grid.cuh", "meta.json"):
        path = entry / name
        try:
            if not path.is_file():
                return f"{name} is missing" if not os.path.lexists(path) else f"{name} is not a file"
            if path.stat().st_size == 0:
                return f"{name} is empty"
            if name == "meta.json" and not isinstance(json.loads(path.read_text()), dict):
                return "meta.json is not a record"
        except UNREADABLE as exc:
            return f"{name} cannot be read as a record ({type(exc).__name__})"
    return "it changed while it was read"


def publish_entry(staged: Path, entry: Path, artifact: str, *, force: bool = False) -> dict:
    """`_store.publish_entry`, also where something that is not an entry stands in the entry's
    place: a record no parser takes, a file, a link to itself. That is moved out of the way
    and the staged build published; a complete entry is adopted or replaced as there."""
    try:
        return _store.publish_entry(staged, entry, artifact, force=force)
    except UNREADABLE as exc:
        # What was displaced and is no tree: a file, or a link (to itself, to nowhere, or to
        # another entry, which stays as it is: only the link is removed).
        left = [p for p in entry.parent.glob(f".replaced_{entry.name}_*") if p.is_symlink() or not p.is_dir()]
        if not os.path.lexists(staged) and left:
            # Published. The failure was in clearing what was displaced, where a tree was expected.
            for path in left:
                path.unlink(missing_ok=True)
            return entry_metadata(entry, artifact)
        if not is_damage(exc):
            raise
    if not os.path.lexists(staged):
        return entry_metadata(entry, artifact)
    if os.path.lexists(entry):
        aside = entry.with_name(f".damaged_{entry.name}_{os.getpid()}_{os.urandom(4).hex()}")
        os.replace(entry, aside)
        shutil.rmtree(aside) if aside.is_dir() and not aside.is_symlink() else aside.unlink()
    return _store.publish_entry(staged, entry, artifact, force=True)


_SCHEMA_VERSION = 1
# Bumped whenever the set of inputs folded into the keys changes: every bykey
# pointer recorded under an older schema becomes unreachable (a miss), the
# content-keyed store is untouched, and identical builds are still reused
# through the content key. Migration = selective rebuild, never a global wipe.
_KEY_SCHEMA = 2
# Bump only when existing binaries would retain a numerical defect. Shared
# across wrappers and consumers, including prepared loads without a compiler.
# workspace-slots-1 (0.7.8): integrator gradients and force maps from 0.7.7 and
# earlier ("lie-series-1", or no marker) can write past the workspace or leave stale
# states when it has fewer slots than the batch.
# workspace-slots-2 (0.7.8): unreleased 0.7.8 builds already wrote -1 before the
# later fixes, so it does not tell a corrected binary from an earlier one.
# workspace-slots-3 (0.7.8): unreleased 0.7.8 builds already wrote -2 before the
# MuJoCo gradient fixes.
_NUMERICS = "workspace-slots-3"
# Build-key epoch only. Registered libraries retain their load ABI. Earlier
# object and build keys could be populated while implicit includes were active.
_WRAPPER_BUILD_KEY_EPOCH = b"wrapper-implicit-includes-v1"
_IMPLICIT_INCLUDE_ENV = ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH")
_NVCC_FLAG_ENV = ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")
# Only accept spellings whose operands cannot select additional files/tools.
# Keep the raw strings in every key. nvcc's quoting rules need not match shlex.
_NVCC_SCALAR_OPTION = re.compile(
    r"-O[0-3]|-std=c\+\+\d+|--?use_fast_math|-lineinfo|-g|-G|"
    r"-arch=(?:sm|compute)_\d+[af]?|-(?:ftz|prec-div|prec-sqrt|fmad)=(?:true|false)|"
    r"(?:-D|--define-macro=)[A-Za-z_]\w*"
    r"(?:=(?:true|false|[+-]?(?:0[xX][0-9a-fA-F]+|[0-9]+(?:\.[0-9]+)?)(?:[uUlLfF]+)?))?|"
    r"(?:-U|--undefine-macro=)[A-Za-z_]\w*",
    re.ASCII,
)


def _nvcc_flag_environment() -> dict[str, str]:
    return {name: os.environ.get(name, "") for name in _NVCC_FLAG_ENV}


def _scalar_nvcc_flags(value: str) -> bool:
    tokens = iter(value.split())
    for token in tokens:
        if token in ("-ccbin", "--compiler-bindir"):
            token += "=" + next(tokens, "")
        if re.fullmatch(r"(?:-ccbin|--compiler-bindir)=[a-zA-Z0-9_./+][a-zA-Z0-9_./+-]*", token):
            continue
        if token in ("-D", "-U", "--define-macro", "--undefine-macro"):
            separator = "=" if token.startswith("--") else ""
            token += separator + next(tokens, "")
        if not _NVCC_SCALAR_OPTION.fullmatch(token):
            return False
    return True


def _untracked_compiler_environment() -> tuple[str, ...]:
    """Paths, injected includes, and forwarded compiler options can select unkeyed files."""
    includes = [name for name in _IMPLICIT_INCLUDE_ENV if name in os.environ]
    flags = [name for name, value in _nvcc_flag_environment().items() if not _scalar_nvcc_flags(value)]
    if _wrapper_host_tag().startswith("unreadable:"):
        flags.append("unreadable nvcc host compiler")
    return tuple(includes + flags)


def default_cache_dir() -> Path:
    """Return the default cache directory; honors $GRID_RBD_CACHE_DIR."""
    override = os.environ.get("GRID_RBD_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return _DEFAULT_DIR


def detect_cuda_arch() -> int:
    """Detect the compute capability of the first installed GPU (as int, e.g. 120 for sm_120).

    Returns 0 if no GPU is detectable; callers should error out then.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip().split("\n")[0].strip()
        major, minor = out.split(".")
        return int(major) * 10 + int(minor)
    except Exception:
        return 0


CUDA_ARCHS_ENV = "GRID_RBD_CUDA_ARCHS"


def cuda_archs_from_env() -> list[int] | None:
    """The opt-in multi-architecture list: ``GRID_RBD_CUDA_ARCHS`` as a sorted,
    deduplicated list of compute capabilities (``"86,89,90,120"`` -> ``[86, 89,
    90, 120]``), or None when the variable is unset (the single-arch build).
    A set but malformed value (empty, ``sm_120``, ``8.6``) is an error, never a
    silent fallback to single-arch."""
    raw = os.environ.get(CUDA_ARCHS_ENV)
    if raw is None:
        return None
    archs: set[int] = set()
    for item in raw.split(","):
        item = item.strip()
        if not item.isdigit():
            raise ValueError(
                f"{CUDA_ARCHS_ENV}={raw!r}: expected a comma list of compute capabilities "
                f"as integers, e.g. \"86,89,90,120\" (got {item!r})")
        archs.add(int(item))
    if not archs:
        raise ValueError(
            f"{CUDA_ARCHS_ENV}={raw!r}: expected a comma list of compute capabilities "
            f"as integers, e.g. \"86,89,90,120\"; unset it for a single-arch build")
    return sorted(archs)


def effective_cuda_archs(cuda_arch: int, archs: list[int] | None = None) -> list[int] | None:
    """The arch list a build embeds: ``archs`` (default: the env list) plus
    ``cuda_arch`` itself, sorted and deduplicated, so the arch whose launch
    configs the binary carries is always one it runs on. None = single-arch."""
    if archs is None:
        archs = cuda_archs_from_env()
    if archs is None:
        return None
    return sorted(set(archs) | {int(cuda_arch)})


def package_version() -> str:
    """Version of the grid-rbd package; used as a cache-key input so generated
    code from older versions doesn't get reused after upgrade.

    Reads the package's own ``__version__`` (deterministic) rather than
    ``importlib.metadata.version("grid-rbd")``, which is ambiguous when a stale
    root ``GRiD-RBD`` dist also normalizes to ``grid-rbd`` (it would
    nondeterministically return 1.0.0 vs 0.1.0 by sys.path order, silently
    re-keying the compile cache and causing spurious recompiles)."""
    try:
        from . import __version__
        return __version__
    except Exception:
        return "0.0.0-dev"


def _wrapper_template_hash() -> str:
    """sha256 of the bundled wrapper_template.cu so editing the wrapper
    invalidates the cache. The package version alone isn't enough for editable
    dev installs where the version doesn't bump on every edit."""
    here = Path(__file__).parent
    try:
        h = hashlib.sha256(( here / "wrapper_template.cu").read_bytes())
        h.update((here / "wrapper_common.cuh").read_bytes())   # shared unit header (multi-TU build)
        return h.hexdigest()
    except FileNotFoundError:
        return ""


def _codegen_source_hash() -> str:
    """sha256 of the codegen source (grid_codegen/ + URDFParser/ *.py) so that
    EDITING THE CODEGEN invalidates the binding cache. The generated grid.cuh is NOT
    in the cache key — only urdf_bytes + options + the resolved launch_config are — so
    without this, changing how GRiDCodeGenerator emits code (tier macros, host wrappers,
    launch_cfg, spill logic, …) would silently reuse a stale .so. Mirrors
    _wrapper_template_hash for the same reason (editable dev installs don't bump the
    package version per edit). Installed packages hash their bundled sources too;
    robot-specific shared libraries are always compiled at registration time."""
    from grid_codegen.resources import package_dir
    pkgs = [package_dir('grid_codegen'), package_dir('URDFParser')]
    h = hashlib.sha256()
    found = False
    for pkg in pkgs:
        if not pkg.is_dir():
            continue
        for py in sorted(pkg.rglob("*.py")):
            try:
                h.update((pkg.name + '/' + py.relative_to(pkg).as_posix()).encode())
                h.update(py.read_bytes())
                found = True
            except OSError:
                continue
    # _compile.py drives the codegen INVOCATION (algorithm_list + the enable_*
    # flags passed to gen_all_code), which materially shapes the generated header
    # even though it lives outside the codegen packages. Without it, editing those
    # flags here silently reuses a stale .so (this is how an enable_idsva_so_world_frame
    # default change went unbuilt). Hash it explicitly; keep the rest of the binding
    # package out so runtime-only file churn doesn't force needless rebuilds.
    # The splitter also generates compile inputs. Editing its implementation
    # requires regeneration, but identical output can reuse the existing binary.
    for name in ("_compile.py", "_model.py", "_units.py"):
        compile_py = Path(__file__).resolve().parent / name
        try:
            h.update(("bindings/grid_rbd/" + name).encode())
            h.update(compile_py.read_bytes())
            found = True
        except OSError:
            pass
    return h.hexdigest() if found else ""


def _torch_abi_tag() -> str:
    """Torch version + CXX11-ABI tag, mixed into the cache key so a torch-aware
    .so isn't reused across incompatible torch ABIs. Empty when torch is absent
    (a no-torch build is valid and shouldn't carry a torch tag)."""
    try:
        import torch
        return f"torch={torch.__version__},cxxabi={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"
    except Exception:
        return ""


def _jax_ffi_tag() -> str:
    """JAX-FFI availability + version tag, mixed into the cache key.

    `compile_so` emits the JAX FFI handler block (and links jax's FFI headers)
    only when jax is importable at compile time. Whether those `grid_rbd_jax_*`
    symbols exist therefore changes with jax's presence/version, so it must be
    part of the key: a .so built with NO jax installed lacks the FFI symbols,
    and a later jax-enabled session must NOT reuse it (the FFI dlsym would fail
    with a confusing 'symbol missing' error). Empty when jax is absent so a
    no-jax build doesn't carry a jax tag (mirrors `_torch_abi_tag`)."""
    try:
        import jax
        from jax import ffi as _jax_ffi  # noqa: F401  (probe FFI availability)
        return f"jaxffi={jax.__version__}"
    except Exception:
        return ""


def has_quaternion_coordinates(urdf_bytes: bytes, floating_base: bool) -> bool:
    """True when the model carries a quaternion: a floating base or a spherical joint.
    ``assume_unit_quaternions`` changes the generated header only for such a model, so it
    enters the cache key only then.

    The joints are read as URDFParser reads them (the same XML parser, the direct `joint`
    children of `robot`), so an encoded attribute counts and a commented-out joint does
    not. A document this cannot read counts as carrying a quaternion: an unneeded cache
    entry costs a build, a dropped option changes the generated code."""
    if floating_base:
        return True
    from bs4 import BeautifulSoup
    try:
        robot = BeautifulSoup(urdf_bytes, "xml").find("robot")
        return robot is None or any(
            joint.get("type") == "spherical" for joint in robot.find_all("joint", recursive=False))
    except Exception:
        return True


def canonical_options(options: dict[str, Any]) -> str:
    """Canonical JSON serialization of compile options for hashing.

    Only options that affect generated code are included; cosmetic stuff
    (cache_dir, force_rebuild, etc.) is filtered by the caller.
    """
    return json.dumps(options, sort_keys=True, separators=(",", ":"))


def compute_cache_key(urdf_bytes: bytes, options: dict[str, Any], cuda_arch: int,
                      *, identity: dict[str, Any] | None = None) -> str:
    """Stage 1 also invalidates on generator changes, before emitting sources."""
    if identity is None:
        identity = build_identity(cuda_arch)
    h = hashlib.sha256()
    h.update(urdf_bytes)
    h.update(canonical_options(options).encode())
    h.update(f"grid_rbd={package_version()}".encode())
    h.update(f"codegen={_codegen_source_hash()}".encode())
    h.update(canonical_options(identity).encode())
    return h.hexdigest()


def manifest_path(cache_dir: Path) -> Path:
    return cache_dir / "manifest.json"


def store_dir(cache_dir: Path, cache_key: str) -> Path:
    return cache_dir / "store" / cache_key


# ─── two-stage content-addressed store (2026-08-19, user-ratified) ───────────
# compute_cache_key (above) is the STAGE-1 input key: it folds the whole
# grid_codegen/URDFParser source-tree hash, so ANY codegen edit misses — even
# one whose emitted sources are byte-identical. That made every codegen edit
# cost a full nvcc rebuild of every robot (a comment fix = hours of Phase A).
# The store is therefore CONTENT-keyed: the .so lives under a key hashed from
# the exact compile inputs (generated grid.cuh + wrapper.cu bytes + the
# compile-flag drivers), and a keymap file records input-key -> content-key so
# the warm fast path (unchanged inputs) never regenerates. A codegen edit only
# re-runs the cheap CPU generation half; nvcc re-runs only when the generated
# bytes actually change. The torch/jax op namespaces derive from cache_key[:12]
# on BOTH the compile and load sides, so the manifest records the CONTENT key
# and the .so is compiled with that namespace baked in.

_NVCC_VERSION_TAG: str | None = None


def _compile_source_hash() -> str:
    """Compile and publication helpers participate in the fast-path identity."""
    try:
        h = hashlib.sha256()
        for name in ("_compile.py", "_store.py", "_model.py"):
            h.update(name.encode() + b"\0")
            h.update((Path(__file__).parent / name).read_bytes())
        return h.hexdigest()
    except FileNotFoundError:
        return ""


def _nvcc_version_tag() -> str:
    """nvcc --version text (cached per process). Closes the long-noted gap:
    the input key never folded the toolchain, so a CUDA upgrade could reuse a
    stale .so; the content key does fold it."""
    global _NVCC_VERSION_TAG
    _toolchain_memo_valid()
    if _NVCC_VERSION_TAG is None:
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            _NVCC_VERSION_TAG = "missing"
        else:
            try:
                out = subprocess.run([nvcc, "--version"], capture_output=True,
                                     text=True, timeout=30)
                _NVCC_VERSION_TAG = out.stdout.strip() or f"rc={out.returncode}"
            except Exception:
                _NVCC_VERSION_TAG = "error"
    return _NVCC_VERSION_TAG


def _glass_tag() -> str:
    """GLASS submodule HEAD (editable installs): its headers are -I compile
    inputs of wrapper.cu beyond what grid.cuh vendors."""
    from grid_codegen.helpers._lin_alg_helpers import _glass_commit
    return _glass_commit()


_HOST_CXX_TAG: str | None = None
_GLASS_CONTENT_HASH: str | None = None
# Env knobs GRiDCodeGenerator / the emission helpers read at GENERATION time: the
# ONE list in grid_codegen/env_knobs.py (2026-09-24; test_generation_env_knobs.py
# keeps it equal to the reads in the tree). GRID_ENABLE_MUJOCO_KERNELS is deliberately
# dropped here: _compile.generate_sources resolves it to an explicit option (see the
# comment there), which is already a keyed code option. GRID_WORKSPACE_* are read by
# the EMITTED code at runtime.
GENERATION_ENV_KNOBS = tuple(k for k in _ALL_GENERATION_ENV_KNOBS if k != "GRID_ENABLE_MUJOCO_KERNELS")
BUILD_INPUTS_FILE = "build_inputs.json"


def _host_cxx_tag() -> str:
    """Legacy PATH tag retained in consumer cache keys alongside the pinned
    consumer toolchain. Wrapper registrations use _wrapper_host_tag."""
    global _HOST_CXX_TAG
    _toolchain_memo_valid()
    if _HOST_CXX_TAG is None:
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            _HOST_CXX_TAG = "missing"
        else:
            try:
                out = subprocess.run([cxx, "--version"], capture_output=True,
                                     text=True, timeout=30)
                first = (out.stdout.strip().splitlines() or [f"rc={out.returncode}"])[0]
                _HOST_CXX_TAG = f"{cxx}:{first}"
            except Exception:
                _HOST_CXX_TAG = f"{cxx}:error"
    return _HOST_CXX_TAG


@lru_cache(maxsize=32)
def _host_binary_digest(path: str, stamp: tuple) -> str | None:
    # The ctime/inode also change on an atomic replacement or a same-size edit
    # with a restored mtime. A new process always measures the bytes afresh.
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except PermissionError:
        return None


def _host_driver_version(exe: str) -> str | None:
    # A compiler launcher can switch its backend without changing its own file.
    # Invoke it by the selected spelling (e.g. gcc -> ccache) on every check.
    try:
        result = subprocess.run([exe, "--version"], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = result.stdout.strip().splitlines()
    return lines[0].decode(errors="backslashreplace") if lines else None


def _wrapper_host_tag(command_flags=()) -> str:
    """Identify the host drivers nvcc uses to compile and link Linux wrappers."""
    env = _nvcc_flag_environment()
    flags = [*env["NVCC_PREPEND_FLAGS"].split(), *command_flags, *env["NVCC_APPEND_FLAGS"].split()]
    try:
        _, explicit = _host_selection(flags)
    except ValueError:
        # Source registration bypasses reuse for unmodeled nvcc options; let
        # nvcc itself diagnose invalid invocations on the direct path.
        explicit = None
    selected = explicit or os.environ.get("NVCC_CCBIN") or "gcc"
    driver = os.path.join(selected, "gcc") if os.path.isdir(selected) else selected
    # On Linux nvcc uses gcc for preprocessing/compilation, then g++ to link.
    # A C driver named explicitly can select its C++ companion at link as well.
    companion = {"gcc": "g++", "clang": "clang++"}.get(os.path.basename(driver))
    commands = [driver]
    if companion:
        commands.append(os.path.join(os.path.dirname(driver), companion))
    tags = []
    for command in commands:
        exe = shutil.which(command)
        if exe is None:
            tags.append([command, "missing"])
            continue
        real = os.path.realpath(exe)
        st = os.stat(real)
        stamp = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        digest = _host_binary_digest(real, stamp)
        version = _host_driver_version(exe)
        if digest is None or version is None:
            return "unreadable:" + real
        tags.append([os.path.abspath(exe), real, digest, version])
    return json.dumps(tags, separators=(",", ":"))


def _nvcc_identity() -> str:
    """Resolved nvcc path + its --version text: two toolkits on one box (or a
    PATH change) must not share artifacts."""
    return f"{shutil.which('nvcc') or 'missing'}:{_nvcc_version_tag()}"


def _glass_root() -> Path | None:
    from grid_codegen.resources import resource_path
    return resource_path('GLASS')


_GLASS_SNAPSHOT: tuple | None = None
_TOOLCHAIN_SNAPSHOT: tuple | None = None


def _glass_files():
    root = _glass_root()
    if root is None:
        return None, []
    files = sorted(root.glob("*.cuh")) + sorted(
        p for p in (root / "src").rglob("*")
        if p.is_file() and p.suffix in (".cuh", ".h", ".hpp", ".cu", ".inl"))
    return root, files


def _glass_snapshot(files):
    """(path, mtime_ns, size) per header: the cheap change detector."""
    out = []
    for f in files:
        try:
            st = f.stat()
            out.append((f.as_posix(), st.st_mtime_ns, st.st_size))
        except OSError:
            out.append((f.as_posix(), -1, -1))
    return tuple(out)


def refresh_build_identity() -> None:
    """Drop every memoized identity input so the next key/identity query
    re-measures GLASS content and the toolchain. The memos refresh
    automatically when a header's (mtime_ns, size) or the resolved compiler
    path/binary changes (review R2, 2026-09-23); this is the explicit escape
    hatch for the cases metadata cannot see — a same-size edit with a preserved
    timestamp, or a toolchain swapped behind an unchanged path/stat."""
    global _GLASS_CONTENT_HASH, _GLASS_SNAPSHOT, _NVCC_VERSION_TAG, _HOST_CXX_TAG, _TOOLCHAIN_SNAPSHOT
    _GLASS_CONTENT_HASH = None; _GLASS_SNAPSHOT = None
    _NVCC_VERSION_TAG = None; _HOST_CXX_TAG = None; _TOOLCHAIN_SNAPSHOT = None
    _host_binary_digest.cache_clear()


def _glass_content_hash() -> str:
    """sha256 over the CONTENT of every GLASS header the generator can vendor
    (relative path + bytes; the top-level *.cuh and src/**; bench/docs/examples
    excluded). A dirty submodule checkout at the same commit re-keys — the
    commit label alone (see _glass_tag) cannot see that. Memoized per process
    behind a (path, mtime_ns, size) snapshot of the same files, so an edit
    AFTER an earlier registration in the same process is noticed on the next
    query (review R2); the snapshot is metadata, so a same-size edit with a
    preserved timestamp needs `refresh_build_identity()`. Wheels hash the same
    bundled GLASS headers without requiring a submodule or Git."""
    global _GLASS_CONTENT_HASH, _GLASS_SNAPSHOT
    root, files = _glass_files()
    if root is None:
        return ""
    snap = _glass_snapshot(files)
    if _GLASS_CONTENT_HASH is None or snap != _GLASS_SNAPSHOT:
        h = hashlib.sha256()
        for f in files:
            try:
                h.update(f.relative_to(root).as_posix().encode())
                h.update(f.read_bytes())
            except OSError:
                continue
        _GLASS_CONTENT_HASH = h.hexdigest()
        _GLASS_SNAPSHOT = snap
    return _GLASS_CONTENT_HASH


def _toolchain_snapshot():
    """Resolved compiler paths + their (mtime_ns, size): a PATH change or a
    replaced binary behind the same path re-measures nvcc/host-cxx versions."""
    out = []
    for name in ("nvcc", "c++", "g++", "clang++"):
        exe = shutil.which(name)
        try:
            st = os.stat(exe) if exe else None
            out.append((name, exe, st.st_mtime_ns if st else -1, st.st_size if st else -1))
        except OSError:
            out.append((name, exe, -1, -1))
    return tuple(out)


def _toolchain_memo_valid() -> bool:
    global _TOOLCHAIN_SNAPSHOT, _NVCC_VERSION_TAG, _HOST_CXX_TAG
    snap = _toolchain_snapshot()
    if snap != _TOOLCHAIN_SNAPSHOT:
        _TOOLCHAIN_SNAPSHOT = snap
        _NVCC_VERSION_TAG = None
        _HOST_CXX_TAG = None
        return False
    return True


def _generation_env() -> dict[str, str | None]:
    return {k: os.environ.get(k) for k in GENERATION_ENV_KNOBS}


def _bindings_env() -> dict[str, str | None]:
    # Both key stages must distinguish compilation options even when the
    # generator emits identical bytes. Separating this field also invalidates
    # old bykey pointers without changing the ABI of registered libraries.
    return {k: os.environ.get(k) for k in BINDINGS_ENV_KNOBS}


def _nvcc_kernel_flags() -> list[str]:
    from grid_codegen.nvcc_flags import kernel_flags
    return kernel_flags()


def load_identity(cuda_arch: int) -> dict[str, Any]:
    """Loading an existing artifact requires compatible numerics and ABIs, without build tools."""
    return {
        "key_schema": _KEY_SCHEMA,
        "numerics": _NUMERICS,
        "cuda_arch": int(cuda_arch),
        "wrapper_template": _wrapper_template_hash(),
        "torch_abi": _torch_abi_tag(),
        "jax_ffi": _jax_ffi_tag(),
    }


def build_identity(cuda_arch: int) -> dict[str, Any]:
    """Snapshot the inputs used for lookup, compilation and build_inputs.json."""
    from ._compile import _wrapper_flags
    kernel = _nvcc_kernel_flags()
    identity = {
        **load_identity(cuda_arch),
        "wrapper_build_key_epoch": _WRAPPER_BUILD_KEY_EPOCH.decode("ascii"),
        "nvcc": _nvcc_identity(),
        "host_cxx": _wrapper_host_tag(),
        "glass_content": _glass_content_hash(),
        "glass_commit": _glass_tag(),  # label only; content decides
        "compile_py": _compile_source_hash(),
        "generation_env": _generation_env(),
        "bindings_env": _bindings_env(),
        "nvcc_kernel_flags": kernel,
        "wrapper_flags": _wrapper_flags(kernel),
        "nvcc_flag_environment": _nvcc_flag_environment(),
    }
    # Multi-arch (opt-in): recorded only when set so the single-arch identity
    # (and every key derived from it) is unchanged. `cuda_arch` stays the arch
    # the launch configs were selected for; `cuda_archs` is every arch embedded.
    archs = effective_cuda_archs(cuda_arch)
    if archs is not None:
        identity["cuda_archs"] = archs
    return identity


# Identity fields that matter for a stage-1 hit. `glass_commit` is a label
# (content decides) and generation_env is already reflected in the emitted
# bytes of the pointed-to entry — but both live inside the stage-1 KEY, so an
# honoured pointer implies they matched when it was recorded. The sidecar
# check is the belt to that suspender: it catches pointers recorded before
# the identity existed (no sidecar) or by a process whose identity did not
# include everything (older key schema).
def write_build_inputs(entry_dir: Path, identity: dict[str, Any]) -> None:
    atomic_write_text(entry_dir / BUILD_INPUTS_FILE, json.dumps(identity, indent=2, sort_keys=True))


def read_build_inputs(entry_dir: Path) -> dict[str, Any] | None:
    recorded = read_record(entry_dir / BUILD_INPUTS_FILE)   # missing or damaged in any shape: no identity record
    return recorded if isinstance(recorded, dict) else None


def stale_hit_reasons(entry_dir: Path, identity: dict[str, Any]) -> list[str]:
    """Why a stage-1 pointer to `entry_dir` must NOT be honoured: [] = sound.
    Missing sidecar = the entry predates the identity record (treated as a
    miss; the content key re-hits the same .so if it truly is identical)."""
    recorded = read_build_inputs(entry_dir)
    if recorded is None:
        return ["the entry predates the build-identity record (no build_inputs.json beside it)"]
    reasons = []
    for k in sorted(set(identity) | set(recorded)):
        if k == "glass_commit":
            continue
        if recorded.get(k) != identity.get(k):
            reasons.append(f"{k}: recorded {recorded.get(k)!r} != current {identity.get(k)!r}")
    return reasons


# The subset of the identity a LOAD must match (2026-09-24). A stage-1 HIT must
# match the whole record (register_robot rebuilds otherwise); get_robot only
# loads what the manifest names, and a registered artifact loads soundly on a
# box that never had the toolchain that built it (a shipped cache) — nvcc,
# host_cxx, GLASS content, compile flags and generation env are provenance.
# What decides whether dlopen + the C ABI + the framework op tables are sound:
# the wrapper the .so was generated from, the torch/jax ABIs its tables were
# compiled against, the GPU it was compiled for, and the key and numerical versions.
LOAD_IDENTITY_KEYS = ("key_schema", "numerics", "cuda_arch", "wrapper_template", "torch_abi", "jax_ffi")


def load_incompat_reasons(entry_dir: Path, identity: dict[str, Any]) -> list[str]:
    """Why the .so under `entry_dir` must NOT be loaded by this grid_rbd:
    [] = sound. A missing sidecar is refused too: an entry that predates the
    identity record may have been built against an older wrapper, and the
    failure that shows is an undefined symbol at dlopen (seen 2026-09-24:
    `grid_rbd_device_pool_bytes` missing from an August .so)."""
    recorded = read_build_inputs(entry_dir)
    if recorded is None:
        return ["the entry predates the build-identity record (no build_inputs.json beside it)"]
    reasons = []
    for k in LOAD_IDENTITY_KEYS:
        if k == "cuda_arch" and _arch_loadable(recorded, identity.get(k)):
            continue
        if recorded.get(k) != identity.get(k):
            reasons.append(f"{k}: recorded {recorded.get(k)!r} != current {identity.get(k)!r}")
    return reasons


def library_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def library_reasons(entry_dir: Path) -> list[str]:
    """Why the robot.so under `entry_dir` is not the one its meta.json was published with, or the
    two were not published in this entry: [] = same bytes, numerical version and entry. A partial
    copy or another entry's library loads as valid ELF and can return wrong numbers or stop the
    process, so every lookup reads the file once. The version is here too: an older library and
    meta.json copied in together agree. So do the library and meta.json of another robot, which is
    why the record names its entry. It names the content key, never a path: a store that is moved
    or copied whole still agrees, and so do two robot names registered for the same content."""
    meta = read_record(entry_dir / "meta.json")
    if not isinstance(meta, dict):
        return ["robot.so: its record (meta.json) is missing or damaged"]
    recorded = meta.get("library_sha256")
    if not isinstance(recorded, str):
        return ["robot.so: no digest was recorded for it"]
    try:
        actual = library_sha256(entry_dir / "robot.so")
    except OSError as exc:
        if not is_damage(exc):
            raise
        return ["robot.so: the file is missing or is not a file"]
    if actual != recorded:
        return ["robot.so: the file does not match its recorded digest (damaged, or copied from another build)"]
    if meta.get("numerics") != _NUMERICS:
        return ["robot.so: its record (meta.json) is from a build with a different numerical version"]
    bound = meta.get("content_key")
    if not isinstance(bound, str):
        # Without the name, an entry from before it was recorded cannot be told from a copied pair.
        return ["robot.so: its record (meta.json) does not say which store entry it was built for "
                "(written by an earlier grid_rbd)"]
    if bound != entry_dir.name:
        return ["robot.so: it and its record (meta.json) were built for another store entry "
                "(copied from a different robot or build)"]
    return _proof_reasons(entry_dir, recorded)


# ─── which requests an entry was proved for ───────────────────────────────────
# A pointer file says "this request leads to that entry". It is written after the request's
# sources were generated and hashed to the entry's key, but it is a file outside the entry:
# copied to another request's name it leads that request to this robot, and nothing in the
# entry contradicts it (the sources there do hash to their key). So the entry itself keeps,
# for each request proved to lead to it, a small file named by the request's input key that
# states that input key, the entry's key and the digest of the library it held then:
#
#     store/<content_key>/requests/<input_key>
#         {"content_key": ..., "input_key": ..., "library_sha256": ...}
#
# A pointer is followed only into an entry that holds the request's proof: a file that states
# this request, not only one named after it, or a pointer and a proof copied together to the
# name of another request would lead that request to this robot. And every proof in
# an entry must name that entry and the library its record names: a library and record put
# there afterwards from another build, with the record relabelled, contradict the proofs
# that were written for what stood there before. A rebuild publishes a new directory,
# which holds none of the old proofs; the request that rebuilt it is proved for it then.
# An entry written before proofs existed has none: its first registration generates the
# sources once to prove the request, compiles nothing, and writes the proof.
REQUESTS_DIR = "requests"
_INPUT_KEY = re.compile(r"[0-9a-f]{64}")


def record_request(entry_dir: Path, input_key: str) -> None:
    """Write the proof that the request with `input_key` leads to the entry in `entry_dir`.
    Call it when that was established by generation: for the entry a build published,
    found by its content key or adopted. It states what the record names, so a record that
    is not whole proves nothing."""
    with entry_lock(entry_dir):     # a rebuild replaces the entry under this lock: the proof is of what is there
        meta = read_record(entry_dir / "meta.json")
        if not isinstance(meta, dict) or not all(isinstance(meta.get(k), str) for k in ("content_key", "library_sha256")):
            return
        proof = {"input_key": input_key, "content_key": meta["content_key"], "library_sha256": meta["library_sha256"]}
        path = entry_dir / REQUESTS_DIR / input_key
        if read_record(path) != proof:
            path.parent.mkdir(exist_ok=True)
            atomic_write_text(path, json.dumps(proof, sort_keys=True) + "\n")


def request_reasons(entry_dir: Path, input_key: str) -> list[str]:
    """Why the pointer of the request with `input_key` must not be followed into this entry:
    [] = the entry holds the proof that the request leads to it, and it states this request.
    For the pointer lookup of a build and of a plan. (What the proofs must say of the entry
    and its library is checked by `library_reasons`.)"""
    proof = read_record(entry_dir / REQUESTS_DIR / input_key)
    if isinstance(proof, dict) and proof.get("input_key") == input_key:
        return []
    return ["request: the entry holds no proof that this request leads to it (a pointer file alone does not "
            "prove it, and an entry written by an earlier grid_rbd holds none); generating the sources again decides"]


def _proof_reasons(entry_dir: Path, library_digest: str) -> list[str]:
    """Why the proofs in an entry do not belong to what it holds now: [] = each names this
    entry and this library, or there is none. (Which request a proof states is
    `request_reasons`' question: a copy under another name proves nothing for that name and
    says nothing against the library.)

    Only files named by an input key are proofs. A writer makes its temporary file in the same
    directory and renames it: until then, or for ever when the writer was killed, the
    directory holds an empty or half-written file that nobody published as a proof."""
    try:
        proofs = sorted(p for p in (entry_dir / REQUESTS_DIR).iterdir() if _INPUT_KEY.fullmatch(p.name))
    except OSError as exc:
        if not is_damage(exc):
            raise
        proofs = []         # none: an entry from before proofs, or a directory that is not one
        if os.path.lexists(entry_dir / REQUESTS_DIR):
            return ["robot.so: the entry's record of the requests it was proved for is damaged"]
    for path in proofs:
        proof = read_record(path)
        if (not isinstance(proof, dict) or proof.get("content_key") != entry_dir.name
                or proof.get("library_sha256") != library_digest):
            return ["robot.so: it is not the library this entry was proved with for a request (the library and "
                    "its record were replaced afterwards, or copied in from another build)"]
    return []


def _recorded_digest(entry_dir: Path) -> str | None:
    meta = read_record(entry_dir / "meta.json")
    recorded = meta.get("library_sha256") if isinstance(meta, dict) else None
    return recorded if isinstance(recorded, str) else None


def registration_reasons(registered: dict[str, Any], entry_dir: Path) -> list[str]:
    """Why the build in `entry_dir` is not the one the manifest registered under a name: [] = the
    same library. Check `library_reasons` first, which reads the file. The manifest sits outside
    the entry, so this also refuses a copied pair whose record was edited to name the entry."""
    if registered.get("library_sha256") != _recorded_digest(entry_dir):
        return ["robot.so: it is not the build that was registered under this name (the store entry was "
                "replaced or copied in afterwards; registering the name again binds it to the entry)"]
    # A registration is the entry's record under the entry's key, and the handle is given the
    # registration. Whatever the record states, the registration states the same, or one of
    # the two was edited. (One field differs by design: the URDF that a sampled overlap report
    # is attributed to is the registration's own.)
    meta = read_record(entry_dir / "meta.json")
    if not isinstance(meta, dict):
        return ["robot.so: its record (meta.json) is missing or damaged"]

    def stated(record: dict[str, Any], field: str) -> str:
        value = record.get(field)
        if field == "sphere_overlap" and isinstance(value, dict) and isinstance(value.get("artifact_identity"), dict):
            attributed = {k: v for k, v in value["artifact_identity"].items() if k != "urdf_sha256"}
            value = dict(value, artifact_identity=attributed)
        return json.dumps(value, sort_keys=True)

    other = sorted(k for k in meta if k not in registered or stated(registered, k) != stated(meta, k))
    if other:
        return [f"registration: the list states another {', '.join(other[:6])} than the entry's record (meta.json) "
                "does (one of the two was edited; registering the name again binds it to the entry)"]
    return []


def _arch_loadable(recorded: dict[str, Any], current_arch: Any) -> bool:
    """A stored build runs on the current device when it was compiled for that
    arch, or (multi-arch build) when the arch is one of the embedded
    `cuda_archs`. The single-arch record has no `cuda_archs` key."""
    if recorded.get("cuda_arch") == current_arch:
        return True
    archs = recorded.get("cuda_archs")
    return isinstance(archs, list) and current_arch in archs


def overlap_content_key(content_key: str, report: dict, exclude: bool) -> str:
    """Opt-in policy and sampled evidence distinguish even identical effective pair tables."""
    return hashlib.sha256((content_key + f":exclude_always_overlapping={exclude}:" +
                           canonical_options(report)).encode()).hexdigest()


def compute_content_key(source_dir: Path, options: dict[str, Any],
                        cuda_arch: int, max_batch: int, *,
                        identity: dict[str, Any] | None = None) -> str:
    """Content-addressed key for a generated-source dir: exactly the inputs
    nvcc sees (source bytes + flag drivers + toolchain + ABI tags)."""
    h = hashlib.sha256()
    if identity is None:
        identity = build_identity(cuda_arch)
    # Generated bytes below already reflect the template and generation knobs.
    # Track GLASS by content. New compiler inputs automatically affect both keys.
    generation_only = {"generation_env", "wrapper_template", "glass_commit"}
    h.update(canonical_options({k: v for k, v in identity.items() if k not in generation_only}).encode())
    h.update((source_dir / "grid.cuh").read_bytes())
    h.update((source_dir / "wrapper.cu").read_bytes())
    h.update((source_dir / "wrapper_common.cuh").read_bytes())   # shared unit header (multi-TU build)
    # A splitter change can alter what nvcc sees without changing the template.
    # Follow the linker order, before deriving the torch namespace from this key.
    from ._compile import _unit_order
    for unit in _unit_order(sorted(source_dir.glob("wrapper_*.cu"))):
        h.update(unit.name.encode() + b"\0")
        h.update(hashlib.sha256(unit.read_bytes()).digest())
    h.update(f"max_batch={max_batch}".encode())
    # Options that drive -D flags / template selection in compile_so (the rest
    # of `options` only shapes the generated bytes, already hashed above).
    for k in ("dtype", "runtime_inertia", "runtime_transform",
              "runtime_joint_dynamics", "runtime_armature"):
        h.update(f"{k}={options.get(k)!r};".encode())
    return h.hexdigest()


def source_reasons(entry_dir: Path, options: dict[str, Any], cuda_arch: int, max_batch: int, *,
                   identity: dict[str, Any], overlap_exclude: bool | None = None) -> list[str]:
    """Why a build must not reuse the entry in `entry_dir` for this request: [] = the generated
    sources stored there are the ones its key was computed from, and its record describes them.

    `library_reasons` binds the library to its record and the record to the entry's name. A
    complete entry of another robot, copied here with its record edited to name its new place,
    passes that. So the content key is computed again, from the stored sources and the request's
    compile inputs, and must be the entry's name. The record's model must then be the one the
    stored header carries: a library and record copied in beside the right sources are
    another robot's too. `overlap_exclude` is `exclude_always_overlapping` for a build with
    sphere-overlap sampling, whose key also covers the sampled report, and None otherwise.

    For the two lookups of a build and its last look before publication. A named lookup has no
    request to compute from: it compares the entry with the manifest (`registration_reasons`).
    Nothing here can tell that the library was compiled from these sources."""
    from grid_codegen.model_descriptor import canonical_bytes, validate_descriptor
    from ._model_artifact import _header_string
    try:
        meta = json.loads((entry_dir / "meta.json").read_text())
        if not isinstance(meta, dict):
            raise ValueError("not an object")
        key = compute_content_key(entry_dir, options, cuda_arch, max_batch, identity=identity)
        if overlap_exclude is not None:
            key = overlap_content_key(key, meta.get("sphere_overlap"), overlap_exclude)
        header = (entry_dir / "grid.cuh").read_text()
    except UNREADABLE as exc:
        if not is_damage(exc):
            raise
        return [f"generated sources: the entry's sources or record are missing or damaged ({type(exc).__name__})"]
    if key != entry_dir.name:
        return ["generated sources: the sources stored in the entry are not the ones its key was computed from "
                "for this request (the entry was copied from another robot or build, or a source was replaced)"]
    # The key also covers what the library is compiled with beside the sources. The record
    # states it, and the handle believes the record: a record of a build with another batch
    # size, precision, device or runtime table is not this library's.
    stated = {"max_batch": int(max_batch), "cuda_arch": int(cuda_arch),
              "dtype": "float64" if options.get("dtype") == "float64" else "float32"}
    # (A record that states no precision is a float32 build: that is how the handle reads it.)
    recorded = {"dtype": "float32", **meta}
    other = sorted(k for k, v in stated.items() if type(recorded.get(k)) is not type(v) or recorded[k] != v)
    other += sorted(k for k in ("runtime_inertia", "runtime_transform", "runtime_joint_dynamics", "runtime_armature")
                    if bool(meta.get(k)) != bool(options.get(k)))
    if other:
        return [f"compile options: the record (meta.json) is of a build with another {', '.join(other)} "
                "(copied from another build)"]
    if "inline constexpr char descriptor_json[]" not in header:
        return []       # a header without model metadata states nothing the record could contradict
    try:
        embedded = validate_descriptor(json.loads(_header_string(header, "descriptor_json")))
        recorded = validate_descriptor(meta.get("model_descriptor"))
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        return [f"model descriptor: the header or the record (meta.json) does not carry a valid one ({exc})"]
    if canonical_bytes(embedded) != canonical_bytes(recorded):
        return ["model descriptor: the record (meta.json) describes another model than the stored header "
                "(the library and its record were copied from another robot)"]
    return []


# A content key as a pointer file or a list may hold it: it becomes a directory name, so it
# is one name and nothing that leads elsewhere. (The keys written are 64 hex digits.)
_CONTENT_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def keymap_lookup(cache_dir: Path, input_key: str) -> str | None:
    """input-key -> content-key pointer, or None if unrecorded. A pointer file is a hint:
    one that is damaged, or holds anything but a content key, is no pointer. Its content
    becomes a directory name, so nothing else is let through."""
    path = cache_dir / "bykey" / input_key
    try:
        mapped = path.read_text().strip()
    except UNREADABLE as exc:
        if not is_damage(exc):
            raise       # a permission failure is not a missing pointer
        return None
    return mapped if _CONTENT_KEY.fullmatch(mapped) else None


def write_pointer(cache_dir: Path, input_key: str, content_key: str) -> None:
    """Write the pointer file. A failure is the OSError as it is: the consumer store, which
    has pointers of its own, names it as an artifact error."""
    bykey = cache_dir / "bykey"
    bykey.mkdir(parents=True, exist_ok=True)
    pointer = bykey / input_key
    if pointer.is_dir() and not pointer.is_symlink():
        shutil.rmtree(pointer)      # a directory where the pointer file belongs: no rename replaces it
    atomic_write_text(pointer, content_key + "\n")


def keymap_record(cache_dir: Path, input_key: str, content_key: str) -> None:
    """Write a robot's pointer. Something else where the directory of the pointers belongs is
    an error of the cache that names it."""
    try:
        write_pointer(cache_dir, input_key, content_key)
    except OSError as exc:
        bykey = cache_dir / "bykey"
        if isinstance(exc, PermissionError) or bykey.is_dir() or not os.path.lexists(bykey):
            raise
        raise RuntimeError(
            f"{bykey} of the robot cache is not a directory, and no registration can be recorded there "
            f"({type(exc).__name__}: {exc.strerror or exc}). Remove what stands in its place, or point "
            "cache_dir= / GRID_RBD_CACHE_DIR at another directory. The compiled robots are kept: "
            "registering them again afterwards reuses them.") from exc


def load_manifest(cache_dir: Path) -> dict[str, Any]:
    """Load the manifest JSON, returning an empty schema-conformant dict if
    none exists yet. Caller does not need to handle FileNotFoundError."""
    path = manifest_path(cache_dir)
    if not os.path.lexists(path):
        return {"schema_version": _SCHEMA_VERSION, "robots": {}}
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or not isinstance(data.get("robots", {}), dict):
            raise ValueError("it does not hold a list of robots")
    except UNREADABLE as exc:
        if isinstance(exc, PermissionError):
            raise
        # A list of any shape nothing can read. Nothing is changed: the compiled entries stay,
        # and registering a robot again after the file is removed reuses them.
        raise RuntimeError(
            f"The robot cache list {path} is damaged and cannot be read ({type(exc).__name__}: {str(exc)[:200]}). "
            "Restore that file or remove it, or point cache_dir= / GRID_RBD_CACHE_DIR at another directory. "
            "After removing it, register_robot lists each robot again and reuses its compiled entry.") from exc
    data.setdefault("robots", {})
    if data.get("schema_version") != _SCHEMA_VERSION:
        # Future: handle migrations. For now, refuse to use older manifests.
        raise RuntimeError(
            f"The robot cache at {path} was written by an incompatible grid_rbd (manifest schema_version "
            f"{data.get('schema_version')!r}; this version expects {_SCHEMA_VERSION}). Delete that cache directory, "
            "or point cache_dir= / GRID_RBD_CACHE_DIR at a fresh one, and register the robots again."
        )
    return data


def save_manifest(cache_dir: Path, manifest: dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_path(cache_dir)
    # pid-unique tmp: parallel writers (the split driver's RAM-aware compile
    # pool warms robots concurrently) must never interleave in one tmp file —
    # each rename then publishes a complete manifest (last-writer-wins).
    tmp = path.with_suffix(f".json.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(manifest, f, indent=2)
    tmp.replace(path)  # atomic on POSIX


def open_manifest_lock(cache_dir: Path):
    """The file a writer of the list locks, opened. The caller takes the lock and closes it."""
    try:
        return (cache_dir / "manifest.lock").open("a+")
    except OSError as exc:
        if isinstance(exc, PermissionError):
            raise
        raise RuntimeError(
            f"The lock file {cache_dir / 'manifest.lock'} of the robot cache cannot be opened "
            f"({type(exc).__name__}: {exc.strerror or exc}). Remove what stands in its place, or point "
            "cache_dir= / GRID_RBD_CACHE_DIR at another directory.") from exc


def manifest_register(
    cache_dir: Path,
    name: str,
    cache_key: str,
    meta: dict[str, Any],
) -> None:
    """Bind `name` to `cache_key` in the manifest, overwriting any prior
    binding under the same name.

    Audit W06 (2026-09-22): the read-modify-write is serialized by an
    advisory lock (manifest.lock beside the file) so concurrent registrations
    (the split driver's compile pool warms robots in parallel) cannot lose
    each other's bindings — before, two writers loaded the same snapshot and
    the second rename dropped the first's robot. save_manifest's tmp+rename
    still makes each publish atomic for readers, which take no lock."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open_manifest_lock(cache_dir) as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            manifest = load_manifest(cache_dir)
            manifest["robots"][name] = {
                "cache_key": cache_key,
                **meta,
            }
            # One content key holds one library, and two compiles of it differ in bytes. After a
            # rebuild in place, every name bound to the key must record the library that is there:
            # the other names, and this one when another process published after this build.
            # The same holds for the rest of the record: a registration states what the entry's
            # record states (`registration_reasons`), except the URDF its own sampled overlap
            # report is attributed to.
            current = read_record(store_dir(cache_dir, cache_key) / "meta.json")
            if isinstance(current, dict) and isinstance(current.get("library_sha256"), str):
                for registered in manifest["robots"].values():
                    # An entry of the list that is not a record is no registration: left as it is.
                    if isinstance(registered, dict) and registered.get("cache_key") == cache_key:
                        registered.update({k: v for k, v in current.items() if k != "sphere_overlap"})
            save_manifest(cache_dir, manifest)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _is_registration(entry: Any) -> bool:
    """Whether an entry of the list is a registration: a record that names a store entry by its
    content key (it becomes a directory name) and, if it names a device, names it by number."""
    return (isinstance(entry, dict) and isinstance(entry.get("cache_key"), str)
            and _CONTENT_KEY.fullmatch(entry["cache_key"]) is not None
            and type(entry.get("cuda_arch", 0)) is int)


def manifest_lookup(cache_dir: Path, name: str) -> dict[str, Any] | None:
    """Return manifest entry for `name`, or None if not registered. An entry of any other
    shape than a registration is none: the caller is told the robot is not registered and
    how to register it, which also replaces the entry."""
    manifest = load_manifest(cache_dir)
    entry = manifest.get("robots", {}).get(name)
    if entry is not None and not _is_registration(entry):
        _log.warning("grid_rbd: the entry for robot %r in %s is malformed and is ignored; "
                     "register the robot again to replace it", name, manifest_path(cache_dir))
        return None
    return entry


def list_registered(cache_dir: Path) -> list[dict[str, Any]]:
    """List all registered robots with their metadata. Entries of the list that are not
    registrations are an error that names them."""
    robots = registrations(cache_dir)
    return [
        {"name": name, **entry}
        for name, entry in robots.items()
    ]


def registrations(cache_dir: Path) -> dict[str, dict[str, Any]]:
    """Every registration of the list by name, or an error that names the malformed ones."""
    robots = load_manifest(cache_dir).get("robots", {})
    malformed = [name for name, entry in robots.items() if not _is_registration(entry)]
    if malformed:
        raise RuntimeError(
            f"The robot cache list {manifest_path(cache_dir)} holds no registration for "
            f"{', '.join(map(repr, malformed))}: the entries are malformed. Register those robots again with "
            "register_robot (a compiled entry that is still sound is reused), or remove them from that file.")
    return robots


def _sweep_dead_staging_dirs(store: Path) -> int:
    """Remove `.gen_<pid>_<key>` staging dirs whose owning process is gone.
    The builder deletes its own staging dir in a `finally`, but a killed
    build (SIGKILL/SIGTERM mid-nvcc, a crashed interpreter) leaves the dir —
    38 of them had accumulated by 2026-09-22 (audit W16 hygiene). A live pid
    (another builder mid-compile) is left alone. Returns the count removed."""
    import shutil as _shutil
    removed = 0
    try:
        candidates = list(store.glob(".gen_*_*"))
    except OSError:
        return 0
    for d in candidates:
        try:
            pid = int(d.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, 0)
            continue  # alive: a concurrent builder owns it
        except ProcessLookupError:
            pass
        except PermissionError:
            continue  # alive, other user
        _shutil.rmtree(d, ignore_errors=True)
        removed += 1
    return removed
