"""Consumer artifacts: a caller's CUDA sources compiled against a generated `grid.cuh` under
the store's rules (HJCD-IK ask G9, 2026-10-23).

A consumer such as an IK or trajectory-optimization solver builds one kernel translation unit
per robot against the header GRiD generates for that robot. `build_artifact` runs that build
the way `register_robot` builds its own wrapper: the sources are generated into a staging
directory, hashed with every compile input into a content key, compiled only if that key has
no artifact yet (each unit from the object cache when its exact inputs were compiled before),
and published atomically under a namespace of the cache directory that belongs to the
consumer:

    <cache_dir>/consumers/<consumer>/store/<content_key>/   grid.cuh, <artifact_name>, meta.json,
                                                            build_inputs.json, build.log
    <cache_dir>/consumers/<consumer>/bykey/<input_key>      pointer from the request to the content
    <cache_dir>/consumers/<consumer>/objects/               per-unit objects, keyed by their inputs
    <cache_dir>/consumers/<consumer>/manifest.json          name -> content key, under a lock
                              .../manifest.schema-<n>.json  an older GRiD's list, kept by the first build

The identity covers the URDF bytes, the codegen options, the codegen tree, the consumer's
sources and headers by content, the defines and flags, the toolchain, the CUDA architecture
and the package version; a pointer is honoured only when the identity recorded beside the
artifact equals the current one. An entry's meta.json names the content key it was published
under, and every lookup compares it with the key that led there: a complete entry copied
from another robot or build agrees with itself, not with its address. The key is never a
path or a name, so a store moved or copied whole stays valid, and so do two names for one
entry. A build has the request as well, and reuses an entry only when the request leads to
it again: the key computed from the stored header and the request's compile inputs is the
entry's, the record states those inputs, and after generation the header generated is the
one stored. The artifact itself is known by the digest in its record; nothing tells that it
was compiled from that header. `load_artifact` returns a prepared artifact without a
toolchain, refusing one recorded for incompatible numerics, architecture or key schema. The caller loads the
artifact itself (dlopen, ctypes, its own binding); GRiD never binds the consumer's symbols.
"""
from __future__ import annotations

from ._cache_events import record_cache_event

import concurrent.futures
import contextlib
import fcntl
import functools
import hashlib
import inspect
import itertools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from . import _cache
from ._cache import (_KEY_SCHEMA, UNREADABLE, _arch_loadable, _sweep_dead_staging_dirs, canonical_options,
                     default_cache_dir, detect_cuda_arch, effective_cuda_archs, entry_fault, entry_metadata,
                     keymap_lookup, write_pointer as keymap_record, package_version, publish_entry, read_build_inputs,
                     stale_hit_reasons, write_build_inputs)
from ._compile import _model_code_options, _model_inputs, _nvcc_default_flags, _build_jobs, find_nvcc, generate_grid_cuh
from ._store import REBUILD_HELP, atomic_write_text, publish_object, staging_dir
from ._consumer_toolchain import resolve_consumer_toolchain
from ._consumer_dependencies import discover_dependencies
from ._model_artifact import (check_expected_id, file_digest, record_model_association,
                              validate_model_association, validate_recorded_descriptor)

_log = logging.getLogger("grid_rbd")

ARTIFACT_SCHEMA = 2
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
# What a load must match: key schema, numerical version, device, and the ABI for Python extensions. The
# toolchain, GLASS content and the codegen tree are provenance, recorded but not required to
# load a prepared artifact on a box that never had them.
LOAD_IDENTITY_KEYS = ("key_schema", "numerics", "artifact_schema", "cuda_arch", "python_abi")
_SOURCE_SUFFIXES = (".cu", ".cpp", ".cc", ".cxx")


class ConsumerArtifactError(RuntimeError):
    """Base of the artifact errors."""


class ArtifactNotFoundError(ConsumerArtifactError, KeyError):
    """No artifact of that name in the consumer's manifest."""


class ArtifactIncompatibleError(ConsumerArtifactError):
    """The recorded artifact cannot be loaded here (another device or key schema). `reasons`
    holds why, one sentence each, as `list_artifacts(compatibility=True)` reports them."""
    reasons: tuple[str, ...] = ()
    _unreadable = False     # the entry's files could not be read at all: nothing is known about it


def _refusal(reason: str, reasons: Sequence[str] | None = None) -> ArtifactIncompatibleError:
    error = ArtifactIncompatibleError(f"{reason}. Rebuild it with build_artifact. {REBUILD_HELP}")
    error.reasons = (reason,) if reasons is None else tuple(reasons)
    return error


def _store_faults(operation):
    """A failure of the cache directory itself is an artifact error that names the artifact,
    the path and what to do: something else stands where the store, its lock, its list or
    an entry belongs, or the directory cannot be read or written. A consumer that catches
    `ConsumerArtifactError` must not be passed a bare OSError for it. Failures to read the
    caller's own files (the URDF, the sources) are the caller's and stay as they are."""
    @functools.wraps(operation)
    def call(*args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except ConsumerArtifactError as exc:
            # An error about the consumer's list as a whole also says which artifact it was met for.
            given = inspect.signature(operation).bind_partial(*args, **kwargs).arguments
            if isinstance(given.get("name"), str) and repr(given["name"]) not in str(exc) and exc.args:
                exc.args = (f"{exc.args[0]} (Met for artifact {given['name']!r} of {given.get('consumer')!r}.)", *exc.args[1:])
            raise
        except OSError as exc:
            given = inspect.signature(operation).bind_partial(*args, **kwargs).arguments
            consumer, name, cache_dir = given.get("consumer"), given.get("name"), given.get("cache_dir")
            cache_root = str(Path(cache_dir).expanduser() if cache_dir else default_cache_dir())
            inside = [f for f in (exc.filename, exc.filename2) if isinstance(f, (str, os.PathLike))
                      and os.path.abspath(os.fspath(f)).startswith(os.path.abspath(cache_root))]
            if isinstance(exc, ConsumerArtifactError) or not inside:
                raise
            what = f"artifact {name!r} of {consumer!r}" if isinstance(name, str) else f"the artifacts of {consumer!r}"
            raise ConsumerArtifactError(
                f"the cache directory {cache_root} cannot be used for {what}: {type(exc).__name__}: "
                f"{exc.strerror or exc} at {inside[0]}. It must be a directory this user can read and, to build, "
                "write, with nothing else in the place of the store, its list and its lock. Remove what is in the "
                "way or use another cache_dir=; build_artifact(force_rebuild=True) replaces a damaged entry.") from exc
    return call


def _unloadable(consumer: str, name: str, reasons: Sequence[str]) -> ArtifactIncompatibleError:
    """The refusal of one artifact for these reasons. Every refusal names the artifact and its
    consumer: a caller that loads several must be able to tell which to build again."""
    return _refusal(f"artifact {name!r} of {consumer!r} cannot be loaded here: " + "; ".join(reasons), reasons)


@dataclass(frozen=True)
class ConsumerArtifact:
    consumer: str
    name: str
    path: Path            # the shared object
    header: Path          # the generated grid.cuh it was compiled against
    store_dir: Path
    content_key: str
    input_key: str | None
    cuda_arch: int
    meta: dict[str, Any]
    compiled: bool        # nvcc compiled or linked in this call (False: reused or loaded)

    @property
    def model_descriptor(self):
        """Validated coordinate metadata, not complete dynamics/artifact identity."""
        try:
            return validate_model_association(self.store_dir, self.meta, self.path.name)
        except ValueError as exc:
            raise _unloadable(self.consumer, self.name, [str(exc)]) from exc


# ─── paths ──────────────────────────────────────────────────────────────────
def consumer_root(cache_dir: Path, consumer: str) -> Path:
    return cache_dir / "consumers" / consumer


def _check_name(value: str, what: str) -> str:
    if not isinstance(value, str) or not _NAME_RE.match(value):
        raise ValueError(f"{what} must be a short identifier (letters, digits, '_', '.', '-'), got {value!r}")
    return value


def _artifact_module_hash() -> str:
    try:
        h = hashlib.sha256(Path(__file__).read_bytes())
        h.update(Path(__file__).with_name("_consumer_toolchain.py").read_bytes())
        h.update(Path(__file__).with_name("_consumer_dependencies.py").read_bytes())
        h.update(Path(__file__).with_name("_model_artifact.py").read_bytes())
        return h.hexdigest()
    except OSError:
        return ""


def _collision_include_dir() -> Path:
    import grid_codegen
    return Path(grid_codegen.__file__).resolve().parent / "collision"


def _glass_include_dirs() -> list[Path]:
    from grid_codegen.resources import resource_path
    root = Path(resource_path("GLASS"))
    return [root, root / "src"]


def _package_include_dirs() -> list[tuple[str, Path]]:
    """The include directories GRiD itself puts on every consumer compile, each with the name
    the keys and the dependency record know it by. Where they are is where this grid_rbd is
    installed, which says nothing about what is compiled: the same wheel in another
    environment ships the same bytes. What a unit includes from them is in its dependency
    record digest by digest, so the keys follow the content and not the installation."""
    glass, glass_src = _glass_include_dirs()
    return [("@grid_codegen/collision", _collision_include_dir()), ("@GLASS/src", glass_src), ("@GLASS", glass)]


def _installation_neutral(dependencies: dict[str, Any]) -> dict[str, Any]:
    """The dependency capture with every header GRiD ships named by `_package_include_dirs`
    instead of by its path here, as the generated header already is. The digests are
    untouched. A header of the consumer, or one found in another directory under the name of
    a shipped one, keeps its path."""
    roots = [(name, root) for name, path in _package_include_dirs() for root in {str(path), str(Path(path).resolve())}]

    def neutral(path: Any) -> Any:
        for name, root in roots:
            if isinstance(path, str) and (path == root or path.startswith(root + "/")):
                return name + path[len(root):]
        return path

    units = {unit: sorted(({**row, "path": neutral(row.get("path")), "resolved_path": neutral(row.get("resolved_path"))}
                           for row in rows), key=lambda row: str(row["path"]))
             for unit, rows in dependencies["units"].items()}
    return {**dependencies, "units": units}


def artifact_identity(cuda_arch: int) -> dict[str, Any]:
    """Every artifact-shaping input that is not a caller argument, recorded beside each entry."""
    identity: dict[str, Any] = {
        "key_schema": _KEY_SCHEMA,
        "numerics": _cache._NUMERICS,
        "artifact_schema": ARTIFACT_SCHEMA,
        "cuda_arch": int(cuda_arch),
        "nvcc": _cache._nvcc_identity(),
        "host_cxx": _cache._host_cxx_tag(),
        "glass_content": _cache._glass_content_hash(),
        "glass_commit": _cache._glass_tag(),
        "codegen_tree": _cache._codegen_source_hash(),
        "compile_py": _cache._compile_source_hash(),
        "artifacts_py": _artifact_module_hash(),
        "grid_rbd": package_version(),
        "generation_env": {**_cache._generation_env(), **_cache._bindings_env()},
        # The resolved shared nvcc list, so a GRID_NVCC_FP_FLAGS override re-keys the request.
        "nvcc_kernel_flags": _cache._nvcc_kernel_flags(),
    }
    archs = effective_cuda_archs(cuda_arch)
    if archs is not None:
        identity["cuda_archs"] = archs
    return identity


def _python_abi_identity() -> dict[str, Any]:
    """Interpreter ABI for declared extensions, without querying a compiler."""
    return {
        "implementation": sys.implementation.name,
        "version": list(sys.version_info[:2]),
        "cache_tag": sys.implementation.cache_tag,
        "soabi": sysconfig.get_config_var("SOABI"),
        "ext_suffix": sysconfig.get_config_var("EXT_SUFFIX"),
        "debug": bool(sysconfig.get_config_var("Py_DEBUG")),
        "free_threaded": bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
    }


def _validate_python_exports(path: Path, python_extension: bool) -> None:
    """Validate the pre-lookup declaration; inspecting a binary alone is too late
    to protect reuse. Consumer builds require nm, prepared loads do not."""
    result = subprocess.run(["nm", "-D", "--defined-only", str(path)],
                            capture_output=True, text=True, check=True)
    has_pyinit = any(line.split() and line.split()[-1].startswith("PyInit_")
                     for line in result.stdout.splitlines())
    if has_pyinit != python_extension:
        raise ValueError("python_extension declaration disagrees with exported PyInit_* symbols; "
                         "pass python_extension=True for a Python extension and False for a native library")


def _collision_xml(text: str, name) -> ET.Element:
    """The model for the collision readers, which need every namespace prefix declared."""
    from URDFParser import URDFParseError
    from URDFParser.wellformed import check_well_formed
    check_well_formed(text, name)
    try:
        return ET.fromstring(text)
    except ET.ParseError as exc:
        raise URDFParseError(f"URDF '{name}' cannot be used with collision geometry: {exc}. The "
                             "collision readers accept no undeclared prefix, no blank before "
                             "<?xml and no '--' in a comment.") from exc


def _collision_mesh_identity(urdf_path: Path) -> list[dict[str, str]]:
    """Resolve with the spherizer's rules before considering a fast cache hit."""
    from grid_codegen.algorithms._spherize import _resolve_mesh_path
    dependencies = []
    for link in _collision_xml(Path(urdf_path).read_text(), urdf_path).findall("link"):
        for mesh in link.findall("collision/geometry/mesh"):
            filename = mesh.get("filename", "")
            resolved = _resolve_mesh_path(filename, str(urdf_path.parent))
            if resolved is None:
                raise ValueError(f"collision mesh {filename!r} for link {link.get('name')!r} "
                                 "could not be resolved; provide the asset locally")
            path = Path(resolved).resolve()
            dependencies.append({"uri": filename, "path": str(path), "sha256": file_digest(path)})
    return dependencies


def _resolve_files(values: Sequence[str | Path], what: str, suffixes: tuple[str, ...] | None) -> list[Path]:
    out: list[Path] = []
    for v in values:
        p = Path(v).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"{what} not found: {p}")
        if suffixes is not None and p.suffix not in suffixes:
            raise ValueError(f"{what} {p.name}: expected one of {suffixes}")
        out.append(p)
    if len({p.name for p in out}) != len(out):
        raise ValueError(f"{what} must have distinct file names (each becomes one object): {[p.name for p in out]}")
    return out


def _normalize_defines(defines: Sequence[str] | dict[str, Any] | None) -> list[str]:
    if not defines:
        return []
    if isinstance(defines, dict):
        items = [k if v is None else f"{k}={v}" for k, v in defines.items()]
    else:
        items = [str(d) for d in defines]
    for d in items:
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*(=.*)?$", d):
            raise ValueError(f"define {d!r} is not NAME or NAME=VALUE")
    return sorted(items)


# ─── code options (the subset of register_robot's that shape grid.cuh) ────────
def _code_options(urdf_path: Path, cuda_arch: int, *, floating_base, ee_joint_names, dtype, algorithm_list,
                  enable_mujoco_kernels, cost_frames, contact_frames, use_joint_dynamics, friction_model,
                  friction_width, runtime_inertia, runtime_transform, runtime_joint_dynamics, emit_plant,
                  collision, collision_res, collision_native, spherized_urdf, strict_collision,
                  launch_config_profile, launch_config_robot=None, runtime_armature: bool = False, armature=None,
                  exclude_always_overlapping: bool = False,
                  overlap_named_poses=None, overlap_margin_m: float | None = None,
                  assume_unit_quaternions: bool = False, planar_base: bool = False) -> dict[str, Any]:
    if dtype not in ("float32", "float64"):
        raise ValueError(f"dtype must be 'float32' or 'float64', got {dtype!r}")
    opts = _model_code_options(Path(urdf_path).read_bytes(), launch_profile=launch_config_profile,
                               **_model_inputs(locals()))
    opts["cuda_arch"] = int(cuda_arch)
    if contact_frames:
        opts["contact_frames"] = [str(n) for n in contact_frames]
    if emit_plant is not None:
        opts["emit_plant"] = bool(emit_plant)
    else:
        opts["emit_plant"] = None     # the generator's rule (E1) decides; recorded so it is keyed
    from grid_codegen.sphere_overlap_policy import overlap_input_identity, overlap_options
    sampling = overlap_options(exclude_always_overlapping, overlap_named_poses, overlap_margin_m)
    if sampling:
        if collision_native:
            raise ValueError("exclude_always_overlapping requires a sphere cover")
        opts.update(sampling)
        collision = collision or not spherized_urdf
    if sum(bool(x) for x in (collision, collision_native, spherized_urdf)) > 1:
        raise ValueError("pass one of collision=True, collision_native=True or spherized_urdf=")
    if spherized_urdf:
        sp = Path(spherized_urdf).expanduser().resolve()
        if not sp.is_file():
            raise FileNotFoundError(f"spherized_urdf not found: {sp}")
        opts["spherized_urdf"] = str(sp)
        opts["spherized_urdf_sha256"] = file_digest(sp)   # the key follows the model's content
    elif collision_native:
        opts["collision_native"] = True
        opts["collision_res"] = float(collision_res) if not isinstance(collision_res, (list, tuple)) \
            else [float(r) for r in collision_res]
    elif collision:
        opts["collision"] = True
        opts["collision_res"] = float(collision_res) if not isinstance(collision_res, (list, tuple)) \
            else [float(r) for r in collision_res]
    if collision or spherized_urdf:
        opts["sphere_overlap_inputs"] = overlap_input_identity()
    if collision or collision_native:
        opts["collision_meshes"] = _collision_mesh_identity(urdf_path)
        if not strict_collision:
            opts["strict_collision"] = False
    elif not strict_collision:
        raise ValueError("strict_collision=False applies to the spherizer (collision=True or "
                         "collision_native=True); a supplied spherized_urdf is validated, not spherized")
    return opts


# ─── keys ───────────────────────────────────────────────────────────────────
def _input_key(urdf_bytes: bytes, code_options: dict[str, Any], sources: list[Path], headers: list[Path],
               include_dirs: list[Path], defines: list[str], extra_flags: list[str], link_flags: list[str],
               artifact_name: str, identity: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(urdf_bytes)
    h.update(canonical_options(code_options).encode())
    for p in sources:
        h.update(b"source:" + str(p).encode() + b"\0" + p.read_bytes() + b"\0")
    for p in headers:
        h.update(b"header:" + p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    h.update(("include_dirs=" + ";".join(str(d) for d in include_dirs)).encode())
    h.update(("defines=" + ";".join(defines)).encode())
    h.update(("extra_flags=" + ";".join(extra_flags)).encode())
    h.update(("link_flags=" + ";".join(link_flags)).encode())
    h.update(("artifact_name=" + artifact_name).encode())
    h.update(("identity=" + canonical_options(identity)).encode())
    return h.hexdigest()


def _toolchain_tag() -> str:
    return (f"nvcc={_cache._nvcc_identity()};host_cxx={_cache._host_cxx_tag()};"
            f"glass={_cache._glass_content_hash()};key_schema={_KEY_SCHEMA};artifact_schema={ARTIFACT_SCHEMA}")


def _hash_build_context(h, python_abi, toolchain, dependencies) -> None:
    """The declarations both build keys open with: the Python ABI, the consumer toolchain
    identity and the dependency capture, each canonically serialized."""
    h.update(("numerics=" + _cache._NUMERICS).encode())
    h.update(("python_abi=" + canonical_options(python_abi)).encode())
    h.update(("consumer_toolchain=" + canonical_options(toolchain)).encode())
    h.update(("dependencies=" + canonical_options(dependencies)).encode())


def _hash_compile_flags(h, compile_cmd: list[str], gen_dir: Path) -> None:
    """Every nvcc argument except the staging directory's own paths, whose content is hashed.
    GRiD's own include directories enter by name, in their place in the order."""
    src = str(gen_dir)
    shipped = {f"-I{path}": f"-I{name}" for name, path in _package_include_dirs()}
    for a in compile_cmd[1:]:
        if a == f"-I{src}" or a.startswith(src + "/"):
            continue
        h.update(shipped.get(a, a).encode() + b"\0")


def _content_key(gen_dir: Path, sources: list[Path], headers: list[Path], compile_cmd: list[str],
                 link_flags: list[str], artifact_name: str, *, python_abi, toolchain,
                 dependencies) -> str:
    """Exactly what nvcc sees: the generated header, the static collision header, the
    consumer's sources and headers, the flag list (the staging dir's own -I removed; its
    content is hashed), the link flags and the toolchain."""
    h = hashlib.sha256()
    _hash_build_context(h, python_abi, toolchain, dependencies)
    h.update((gen_dir / "grid.cuh").read_bytes())
    h.update(_collision_include_dir().joinpath("grid_collision_geometry.cuh").read_bytes())
    for p in sources:
        h.update(b"source:" + str(p).encode() + b"\0" + p.read_bytes() + b"\0")
    for p in headers:
        h.update(b"header:" + p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    _hash_compile_flags(h, compile_cmd, gen_dir)
    h.update(("link_flags=" + ";".join(link_flags) + ";artifact_name=" + artifact_name).encode())
    h.update(_toolchain_tag().encode())
    return h.hexdigest()


def _unit_object_key(unit: Path, gen_dir: Path, headers: list[Path], compile_cmd: list[str], *,
                     python_abi, toolchain, dependencies) -> str:
    h = hashlib.sha256()
    _hash_build_context(h, python_abi, toolchain, dependencies)
    # nvcc receives this exact resolved path: suffix selects the language and
    # __FILE__ exposes the whole path, not merely its basename.
    h.update(str(unit).encode() + b"\0")
    _hash_compile_flags(h, compile_cmd, gen_dir)
    h.update((gen_dir / "grid.cuh").read_bytes()); h.update(b"\0")
    h.update(_collision_include_dir().joinpath("grid_collision_geometry.cuh").read_bytes()); h.update(b"\0")
    for p in headers:
        h.update(p.read_bytes()); h.update(b"\0")
    h.update(unit.read_bytes())
    h.update(_toolchain_tag().encode())
    return h.hexdigest()


# ─── the compile half ─────────────────────────────────────────────────────────
def _device_flags(cuda_arch: int) -> list[str]:
    """The devices a unit is compiled for: the request's, and those of GRID_RBD_CUDA_ARCHS."""
    archs = effective_cuda_archs(cuda_arch)
    return [f"-gencode=arch=compute_{a},code=sm_{a}" for a in (archs if archs is not None else [cuda_arch])]


def _compile_command(gen_dir: Path, cuda_arch: int, include_dirs: list[Path], defines: list[str],
                     toolchain) -> list[str]:
    """The nvcc command of every consumer unit; the toolchain carries the consumer's extra
    flags, the host compiler selection and the symbol isolation flags."""
    nvcc = find_nvcc()
    cmd = [nvcc] + toolchain.prepend + _nvcc_default_flags()
    cmd += _device_flags(cuda_arch)
    cmd.append(f"-I{gen_dir}")
    cmd.append(f"-I{_collision_include_dir()}")
    for d in _glass_include_dirs():
        cmd.append(f"-I{d}")
    for d in include_dirs:
        cmd.append(f"-I{d}")
    for d in defines:
        cmd.append(f"-D{d}")
    cmd.extend(toolchain.compile_flags())
    return cmd


def _build(gen_dir: Path, sources: list[Path], headers: list[Path], compile_cmd: list[str], link_flags: list[str],
           out_so: Path, object_cache_dir: Path, reuse_objects: bool, *, validate_unit,
           python_abi, toolchain, dependencies) -> dict[str, Any]:
    """Compile each consumer source with -c (from the object cache when its key exists), then
    host-link the objects into `out_so`. Returns a record of what ran. `validate_unit(unit)`
    runs before a unit is compiled and before its object is published; it raises when the
    build inputs or that unit's dependencies changed."""
    nvcc = compile_cmd[0]
    jobs = _build_jobs()
    build_dir = gen_dir / "build"
    build_dir.mkdir(exist_ok=True)
    object_cache_dir.mkdir(parents=True, exist_ok=True)
    log_path = gen_dir / "build.log"
    lock = threading.Lock()
    with log_path.open("w") as log:
        log.write("$ " + " ".join(compile_cmd) + " -c <unit> -o <unit>.o   # x" + str(len(sources)) + "\n")
        log.write("$ " + " ".join([nvcc, "--shared", "-o", str(out_so), "<units>.o"] + link_flags) + "\n\n")
    record: dict[str, Any] = {"units": {}}

    def one(unit: Path) -> tuple[Path, int, float, str]:
        validate_unit(unit)
        key = _unit_object_key(unit, gen_dir, headers, compile_cmd, python_abi=python_abi,
                               toolchain=toolchain.identity, dependencies=dependencies["units"][str(unit)])
        cached = object_cache_dir / f"{unit.name}-{key}.o"
        if reuse_objects and cached.is_file():
            record_cache_event("consumer-object", "hit")
            os.utime(cached)
            with lock, log_path.open("a") as log:
                log.write(f"[{unit.stem}] cached {cached.name}\n")
            record["units"][unit.name] = {"object": cached.name, "compiled": False}
            return cached, 0, 0.0, ""
        record_cache_event("consumer-object", "miss" if reuse_objects else "bypass")
        obj = build_dir / (unit.name + ".o")
        ulog = build_dir / (unit.name + ".log")
        t0 = time.monotonic()
        with ulog.open("w") as f:
            r = subprocess.run(compile_cmd + ["-c", str(unit), "-o", str(obj)], stdout=f,
                               stderr=subprocess.STDOUT, env=toolchain.environment())
        secs = time.monotonic() - t0
        with lock, log_path.open("a") as log:
            log.write(f"[{unit.stem}] rc={r.returncode} {secs:.1f}s\n")
        if r.returncode == 0:
            # Reject changed inputs before exposing an object under its old key,
            # not merely before publishing the final linked artifact.
            validate_unit(unit)
            publish_object(obj, cached)
            obj = cached
            record["units"][unit.name] = {"object": cached.name, "compiled": True, "seconds": round(secs, 1)}
        return obj, r.returncode, secs, ulog.read_text()

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        results = list(ex.map(one, sources))
    failed = [(obj, rc, out) for obj, rc, _, out in results if rc != 0]
    if failed:
        obj, rc, out = failed[0]
        raise RuntimeError(f"nvcc exit {rc} compiling the consumer unit {obj.stem}:\n{out}")
    objs = [str(obj) for obj, _, _, _ in results]
    link = toolchain.link_command(nvcc, out_so, objs)
    t0 = time.monotonic()
    with log_path.open("a") as log:
        log.write("\n$ " + " ".join(link) + "\n")
        log.flush()
        r = subprocess.run(link, stdout=log, stderr=subprocess.STDOUT, env=toolchain.environment())
        log.write(f"[link] rc={r.returncode} {time.monotonic() - t0:.1f}s\n")
    if r.returncode != 0:
        raise RuntimeError(f"nvcc exit {r.returncode} linking the consumer artifact; build log:\n" + log_path.read_text())
    shutil.rmtree(build_dir, ignore_errors=True)
    record["compiled_units"] = sum(1 for _, _, secs, _ in results if secs > 0)
    return record


# ─── manifest (one per consumer, under a lock) ───────────────────────────────
def _schema_ok(record: dict[str, Any]) -> bool:
    """The record declares this artifact schema as an int (not a bool or a string)."""
    return type(record.get('artifact_schema')) is int and record['artifact_schema'] == ARTIFACT_SCHEMA


def _abi_disagreement(meta: dict[str, Any], recorded: dict[str, Any] | None,
                      python_extension: bool, python_abi) -> str | None:
    """Why the metadata or the identity record does not declare the requested extension
    ABI, or None when both agree with it."""
    if (meta.get("python_extension") is not python_extension or
            "python_abi" not in meta or meta["python_abi"] != python_abi):
        return "python_abi: metadata declaration disagrees with requested artifact"
    if recorded is not None and "python_abi" not in recorded:
        return "python_abi: no extension declaration recorded"
    if recorded is not None and recorded["python_abi"] != python_abi:
        return "python_abi: identity record disagrees with requested artifact"
    return None


def _binding_reasons(content_key: str, meta: dict[str, Any]) -> list[str]:
    """Why the record of an entry is not the one published under `content_key`: [] = it is.
    The descriptor, header and artifact of another robot's entry agree with each other, so
    the record names the key of its entry. A key, not a path or an artifact name: a store
    moved or copied whole still agrees, and so do two names registered for one entry."""
    bound = meta.get("content_key")
    if not isinstance(bound, str):
        # Without the key, an entry from before it was recorded cannot be told from a copy.
        return ["content_key: the record (meta.json) does not say which store entry the artifact was "
                "built for (written by an earlier grid_rbd)"]
    if bound != content_key:
        return ["content_key: the artifact and its record (meta.json) were built for another store entry "
                "(copied from a different robot or build)"]
    return []


def _stated_reasons(meta: dict[str, Any], stated: dict[str, Any], reason: str) -> list[str]:
    """Why the record of an entry does not state these inputs: [] = it states every one. The
    comparison is of canonical JSON, which is how the record holds them."""
    differing = sorted(k for k, v in stated.items()
                       if k not in meta or canonical_options(meta[k]) != canonical_options(v))
    return [reason.format(", ".join(differing))] if differing else []


def _registration_reasons(registered: dict[str, Any], meta: dict[str, Any]) -> list[str]:
    """Why the entry is not the build the manifest registered under a name: [] = the same
    descriptor, header and artifact. The manifest sits outside the entry, so this also
    refuses a copied entry whose record was edited to name its new place."""
    if canonical_options(registered.get("model_association")) != canonical_options(meta.get("model_association")):
        return ["model_association: the entry is not the build that was registered under this name (it was "
                "replaced or copied in afterwards; building the name again binds it to the entry)"]
    return []


def _manifest_path(root: Path) -> Path:
    return root / "manifest.json"


def _json_kind(value: Any) -> str:
    """What a JSON document holds there, in words for a message."""
    if isinstance(value, bool):
        return str(value).lower()
    return {type(None): "null", list: "a list", str: "a string", dict: "a record"}.get(type(value), "a number")


def _listed_entry(root: Path, consumer: str, name: str, entry: Any) -> tuple[Path, str]:
    """The store entry and the artifact file a list entry names. A list is written by
    `build_artifact` only, but it is a file: an entry of any other shape is refused by name,
    with the way to replace it, before a field of it becomes a path."""
    where = f"the list entry for artifact {name!r} of {consumer!r}"
    if not isinstance(entry, dict):
        raise _refusal(f"{where} is malformed: {_manifest_path(root)} holds {_json_kind(entry)} there, not a record")
    key = entry.get("content_key")
    if not isinstance(key, str) or not _NAME_RE.fullmatch(key) or len(key) > 128:
        raise _refusal(f"{where} names no content key")
    artifact_name = entry.get("artifact", "artifact.so")
    if not isinstance(artifact_name, str) or not _NAME_RE.fullmatch(artifact_name) or len(artifact_name) > 255:
        raise _refusal(f"{where} names no artifact file (it holds {str(artifact_name)[:80]!r} in {_manifest_path(root)})")
    return root / "store" / key, artifact_name


@contextlib.contextmanager
def _manifest_lock(root: Path, *, shared: bool = False):
    """The consumer's lock: around every change of the list, and from the publication of an
    entry to its registration. A reader takes it shared, and only to look a second time."""
    if shared:
        stream = (root / "manifest.lock").open("r")    # a prepared store may be read-only
    else:
        root.mkdir(parents=True, exist_ok=True)
        stream = (root / "manifest.lock").open("a+")
    with stream as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        except OSError as exc:
            if shared:
                raise       # the reader goes on without the second look
            raise ConsumerArtifactError(
                f"the lock {root / 'manifest.lock'} of the consumer's store cannot be taken ({exc}). Building "
                "needs a cache directory on a filesystem with file locks; use another cache_dir=.") from exc
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _load_manifest(root: Path, *, for_build: bool = False) -> dict[str, Any]:
    """The consumer's list. A build may start a current one in place of an older schema's
    (_manifest_register keeps that file). Everything else refuses it."""
    path = _manifest_path(root)
    if not os.path.lexists(path):
        return {"artifact_schema": ARTIFACT_SCHEMA, "artifacts": {}}
    try:
        data = json.loads(path.read_text())
    except UNREADABLE as exc:
        raise ConsumerArtifactError(
            f"{path} is damaged and cannot be read ({type(exc).__name__}: {str(exc)[:200]}). Nothing was "
            "changed; restore that file or remove it, or use a separate cache_dir=. After removing it, "
            "build_artifact lists each artifact again without compiling.") from exc
    schema = data.get("artifact_schema") if isinstance(data, dict) else None
    if type(schema) is int and 1 <= schema < ARTIFACT_SCHEMA:
        if for_build:
            return {"artifact_schema": ARTIFACT_SCHEMA, "artifacts": {}}
        raise ConsumerArtifactError(
            f"{path} was written with artifact schema {schema} by an older grid_rbd; this one expects "
            f"{ARTIFACT_SCHEMA}. Build the artifacts again; the old list and entries are kept. {REBUILD_HELP}")
    if schema is None or not _schema_ok(data) or not isinstance(data.get("artifacts"), dict):
        raise ConsumerArtifactError(
            f"{path} is damaged or from a newer grid_rbd (artifact schema {schema!r}, expected {ARTIFACT_SCHEMA}). "
            "Nothing was changed; use a separate cache_dir= or restore that file.")
    return data


def _keep_older_manifest(path: Path) -> None:
    """Copy an older schema's list to manifest.schema-<n>.json. The caller holds the lock and
    replaces `path` afterwards, so an interruption leaves the old list in force. A kept file
    is never overwritten: a different list takes the next free number."""
    data = path.read_bytes()
    stem = f"manifest.schema-{json.loads(data)['artifact_schema']}"
    for n in itertools.count(1):
        kept = path.with_name(f"{stem}.json" if n == 1 else f"{stem}.{n}.json")
        if not kept.exists():
            atomic_write_text(kept, data.decode())
            _log.info("grid_rbd: kept the older artifact list as %s", kept)
            return
        if kept.read_bytes() == data:
            return


def _manifest_register(root: Path, name: str, content_key: str, meta: dict[str, Any], *,
                       locked: bool = False) -> None:
    """Bind `name` to the entry. `locked`: the caller holds `_manifest_lock(root)`."""
    path = _manifest_path(root)
    with contextlib.nullcontext() if locked else _manifest_lock(root):
        manifest = _load_manifest(root, for_build=True)
        if path.exists() and not _schema_ok(json.loads(path.read_text())):
            _keep_older_manifest(path)
        manifest["artifacts"][name] = {**meta, "content_key": content_key}
        # One content key holds one artifact, and two links of it can differ in bytes. After a
        # rebuild in place every name bound to the key must record the build that is there:
        # the other names, and this one when another builder published after this build.
        try:
            current = json.loads((root / "store" / content_key / "meta.json").read_text()).get("model_association")
        except (OSError, ValueError, AttributeError):
            current = None
        if current is not None:
            for registered in manifest["artifacts"].values():
                if isinstance(registered, dict) and registered.get("content_key") == content_key:
                    registered["model_association"] = current
        tmp = path.with_suffix(f".json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        tmp.replace(path)


# ─── public operations ───────────────────────────────────────────────────────
@_store_faults
def build_artifact(consumer: str, name: str, urdf_path: str | Path, *,
                   sources: Sequence[str | Path],
                   headers: Sequence[str | Path] = (),
                   include_dirs: Sequence[str | Path] = (),
                   defines: Sequence[str] | dict[str, Any] | None = None,
                   extra_flags: Sequence[str] = (),
                   link_flags: Sequence[str] = (),
                   artifact_name: str = "artifact.so",
                   python_extension: bool = False,
                   expected_descriptor_id: str | None = None,
                   cache_dir: str | Path | None = None,
                   cuda_arch: int | None = None,
                   force_rebuild: bool = False,
                   plan_only: bool = False,
                   floating_base: bool = False,
                   planar_base: bool = False,
                   ee_joint_names: Sequence[str] | None = None,
                   dtype: str = "float32",
                   algorithm_list: Sequence[str] | str | None = None,
                   enable_mujoco_kernels: bool = True,
                   assume_unit_quaternions: bool = False,
                   cost_frames: Sequence[str] | None = None,
                   contact_frames: Sequence[str] | None = None,
                   use_joint_dynamics: bool = False,
                   friction_model: str = "sign",
                   friction_width=None,
                   runtime_inertia: bool = False,
                   runtime_transform: bool = False,
                   runtime_joint_dynamics: bool = False,
                   runtime_armature: bool = False,
                   armature=None,
                   emit_plant: bool | None = None,
                   collision: bool = False,
                   collision_res: float | Sequence[float] = 0.05,
                   collision_native: bool = False,
                   spherized_urdf: str | Path | None = None,
                   strict_collision: bool = True,
                   exclude_always_overlapping: bool = False,
                   overlap_named_poses=None, overlap_margin_m: float | None = None,
                   launch_config_profile: str | None = None,
                   launch_config_robot: str | None = None) -> ConsumerArtifact | dict[str, Any]:
    """Build (or reuse) the consumer's artifact for one robot and return where it is.

    `consumer` names the namespace in the cache directory (one per consuming project);
    `name` the artifact within it (one per robot and configuration). `sources` are the
    consumer's translation units, each compiled with `-c` against the generated `grid.cuh`
    (plus the static collision header and the GLASS include directories) and linked with
    `--shared` into `artifact_name`. Non-system dependencies are discovered with nvcc
    before reuse/build and hashed by path and contents; `headers` supplements that
    discovery with explicitly declared dependencies. System headers excluded by -MM
    are an environment assumption, not covered by compiler identity alone.
    `defines` are `NAME` or `NAME=VALUE`;
    `extra_flags` go to every unit compile, `link_flags` to the link.
    Declare `python_extension=True` for Python/pybind extensions before cache lookup.
    Their interpreter ABI participates in pointer, content and object identity and is
    checked on prepared loads. Native C libraries (the default) are Python-independent.
    Builds check the declaration against exported PyInit_* symbols using `nm`.
    `expected_descriptor_id` optionally checks prior CPU model inspection on
    cold and reused builds. Schema-2 artifacts bind validated coordinate
    metadata to the generated header and binary; older artifacts need rebuilding.

    The codegen keywords (`floating_base`, `planar_base`, `ee_joint_names`, `dtype`, `algorithm_list`,
    `enable_mujoco_kernels`, `assume_unit_quaternions`, `cost_frames`, `contact_frames`, the joint-dynamics and runtime
    knobs) mean what they mean on `register_robot`; `emit_plant` is the generator's plant-block
    switch (None: the generator's rule), and `collision`, `collision_res`, `collision_native`
    and `spherized_urdf` select the generated `grid_collision` namespace (a sphere model is
    validated against the URDF). `exclude_always_overlapping=True` drops fine pairs
    overlapping in every sampled pose and records the sampled poses and exclusions
    in `artifact.meta["sphere_overlap"]`. The default retains all eligible pairs.
    `strict_collision` (default True) makes the spherizer's
    warnings errors on the `collision` and `collision_native` routes: a mesh whose voxel
    fill failed and would be replaced by a bounding-box cover, or a model with no spheres,
    stops the build instead of silently changing the clearance rows; False accepts them
    with the warning. `launch_config_profile` (default: the bindings' "ffi" profile) names
    the baked launch-configuration profile. `launch_config_robot` overrides
    automatic URDF matching with an exact table ID.

    `plan_only=True` reports what a build would use without generating or compiling;
    validating an existing entry still invokes dependency preprocessing. Cold plans
    cannot know dependencies until a generated header exists. `force_rebuild=True`
    recompiles every unit. Prepared `load_artifact` requires neither source nor compiler."""
    _check_name(consumer, "consumer")
    _check_name(name, "name")
    _check_name(artifact_name, "artifact_name")
    if not isinstance(python_extension, bool):
        raise TypeError("python_extension must be a bool")
    check_expected_id(expected_descriptor_id)
    urdf_p = Path(urdf_path).expanduser().resolve()
    if not urdf_p.is_file():
        raise FileNotFoundError(f"URDF file not found: {urdf_p}")
    urdf_bytes = urdf_p.read_bytes()
    if expected_descriptor_id is not None:
        from ._model import describe_model
        actual = describe_model(urdf_p, floating_base=floating_base, planar_base=planar_base,
                                runtime_transform=runtime_transform)['descriptor_id']
        if actual != expected_descriptor_id:
            raise ValueError('expected_descriptor_id does not match requested model')
    srcs = _resolve_files(list(sources), "source", _SOURCE_SUFFIXES)
    if not srcs:
        raise ValueError("sources must name at least one translation unit")
    hdrs = _resolve_files(list(headers), "header", None)
    incs = [Path(d).expanduser().resolve() for d in include_dirs]
    for d in incs:
        if not d.is_dir():
            raise FileNotFoundError(f"include_dirs entry is not a directory: {d}")
    defs = _normalize_defines(defines)
    xflags = [str(f) for f in extra_flags]
    lflags = [str(f) for f in link_flags]
    cache_root = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    root = consumer_root(cache_root, consumer)
    if cuda_arch is None:
        cuda_arch = detect_cuda_arch()
    if cuda_arch == 0:
        raise RuntimeError("Could not detect the GPU compute capability; pass cuda_arch= explicitly "
                           "(for example cuda_arch=120 for an sm_120 card).")
    code_options = _code_options(
        urdf_p, cuda_arch, floating_base=floating_base, ee_joint_names=ee_joint_names, dtype=dtype,
        algorithm_list=algorithm_list, enable_mujoco_kernels=enable_mujoco_kernels,
        assume_unit_quaternions=assume_unit_quaternions, cost_frames=cost_frames,
        contact_frames=contact_frames, use_joint_dynamics=use_joint_dynamics, friction_model=friction_model,
        friction_width=friction_width, runtime_inertia=runtime_inertia, runtime_transform=runtime_transform,
        runtime_joint_dynamics=runtime_joint_dynamics, runtime_armature=runtime_armature, armature=armature,
        emit_plant=emit_plant, collision=collision,
        collision_res=collision_res, collision_native=collision_native, spherized_urdf=spherized_urdf,
        strict_collision=strict_collision, exclude_always_overlapping=exclude_always_overlapping,
        overlap_named_poses=overlap_named_poses, overlap_margin_m=overlap_margin_m,
        launch_config_profile=launch_config_profile, launch_config_robot=launch_config_robot,
        planar_base=planar_base)
    identity = artifact_identity(cuda_arch)
    toolchain = resolve_consumer_toolchain(xflags, lflags)
    identity["host_cxx"] = toolchain.identity
    python_abi = _python_abi_identity() if python_extension else None
    identity["python_abi"] = python_abi
    input_key = _input_key(urdf_bytes, code_options, srcs, hdrs, incs, defs, xflags, lflags, artifact_name, identity)
    store = root / "store"
    # What the record of an entry states about its request. The content key hashes every
    # input in `built_from`, so each request that reaches an entry states the same ones and
    # a record that states others is another build's: the consumer's files, defines and link
    # flags, the flags every unit is compiled with as the toolchain resolved them (the
    # caller's extra flags among them), the kernel flags all GRiD builds share and the devices
    # (GRID_NVCC_FP_FLAGS and GRID_RBD_CUDA_ARCHS change these two), the host compiler, and
    # nvcc and GLASS by the tag the key carries. `requested` reaches the key only through the
    # generated header: two requests can differ there and share an entry.
    built_from = {"artifact": artifact_name, "sources": {p.name: file_digest(p) for p in srcs},
                  "source_paths": [str(p) for p in srcs], "headers": {p.name: file_digest(p) for p in hdrs},
                  "include_dirs": [str(d) for d in incs], "defines": defs, "link_flags": lflags,
                  "compile_flags": toolchain.compile_flags(), "consumer_toolchain": toolchain.identity,
                  "toolchain_tag": _toolchain_tag(),
                  "kernel_flags": _nvcc_default_flags(), "device_flags": _device_flags(cuda_arch)}
    requested = {"urdf_sha256": hashlib.sha256(urdf_bytes).hexdigest(), "code_options": code_options}
    sampled = exclude_always_overlapping or overlap_named_poses is not None or overlap_margin_m is not None

    def key_of(header_dir: Path, compile_cmd: list[str], dependencies, sphere_overlap) -> str:
        """The content key of this request compiled against the header in `header_dir`."""
        key = _content_key(header_dir, srcs, hdrs, compile_cmd, lflags, artifact_name, python_abi=python_abi,
                           toolchain=toolchain.identity, dependencies=dependencies)
        return _cache.overlap_content_key(key, sphere_overlap, exclude_always_overlapping) if sampled else key

    def dependencies_of(header_dir: Path, units: list[Path], compile_cmd: list[str]):
        return _installation_neutral(discover_dependencies(header_dir, units, compile_cmd, toolchain))

    def check_inputs_unchanged():
        toolchain.environment()
        current_options = dict(code_options)
        if "sphere_overlap_inputs" in current_options:
            from grid_codegen.sphere_overlap_policy import overlap_input_identity
            current_options["sphere_overlap_inputs"] = overlap_input_identity()
        if code_options.get("collision") or collision_native:
            current_options["collision_meshes"] = _collision_mesh_identity(urdf_p)
        if spherized_urdf:
            current_options["spherized_urdf_sha256"] = file_digest(Path(code_options["spherized_urdf"]))
        current_key = _input_key(urdf_p.read_bytes(), current_options, srcs, hdrs, incs,
                                 defs, xflags, lflags, artifact_name, identity)
        if current_key != input_key:
            raise RuntimeError("consumer build inputs changed during generation or compilation; "
                               "no artifact published; retry with immutable inputs")

    checked: dict[str, Any] = {}     # the record `_entry_state` last found nothing against

    def _entry_state(entry_dir: Path) -> list[str]:
        checked.pop("meta", None)
        meta = entry_metadata(entry_dir, artifact_name)
        if meta is None:
            return ["entry incomplete (artifact or meta.json missing)"]
        if not _schema_ok(meta):
            return ['artifact_schema: incompatible metadata; rebuild artifact']
        if meta.get("numerics") != _cache._NUMERICS:
            return ["numerics: metadata is from an incompatible numerical version; rebuild artifact"]
        bound = _binding_reasons(entry_dir.name, meta)
        if bound:
            return bound
        try:
            validate_model_association(entry_dir, meta, artifact_name, expected_descriptor_id)
        except ValueError as exc:
            return [str(exc)]
        recorded = read_build_inputs(entry_dir)
        if recorded is not None and not _schema_ok(recorded):
            return ['artifact_schema: incompatible identity record; rebuild artifact']
        disagreement = _abi_disagreement(meta, recorded, python_extension, python_abi)
        if disagreement:
            return [disagreement]
        stale = stale_hit_reasons(entry_dir, identity)
        if stale:
            return stale
        command = _compile_command(entry_dir, cuda_arch, incs, defs, toolchain)
        current = dependencies_of(entry_dir, srcs, command)
        check_inputs_unchanged()
        if meta.get("dependencies") != current:
            return ["dependencies: selected files or contents changed (or no capture recorded)"]
        # The record agrees with the files beside it and names this entry. That is also true of
        # another entry copied here whose record was edited to name its new place. So the
        # record must state this request's build inputs, and the key is computed again from
        # the header that is stored: with those inputs it must be this entry's.
        other_build = _stated_reasons(meta, built_from, "build inputs: the record (meta.json) is of a build with "
                                                        "other {} (copied from another build)")
        if other_build:
            return other_build
        try:
            stored = key_of(entry_dir, command, current, meta.get("sphere_overlap"))
        except OSError as exc:
            return [f"grid.cuh: the entry changed while it was checked ({exc})"]
        if stored != entry_dir.name:
            return ["grid.cuh: the stored header is not the one this entry's key was computed from for this "
                    "request (the entry was copied from another robot or build, or its header was replaced)"]
        reasons = _stated_reasons(meta, requested, "request: the entry was built for another {}; generating the "
                                                   "header again decides whether it is the same code")
        if not reasons:
            checked["meta"] = meta
        return reasons

    if plan_only:
        mapped = keymap_lookup(root, input_key)
        entry_dir = store / mapped if mapped else None
        stale = _entry_state(entry_dir) if entry_dir is not None else None
        return {
            "consumer": consumer, "name": name, "cache_dir": str(cache_root), "cuda_arch": cuda_arch,
            "code_options": code_options, "identity": identity, "input_key": input_key,
            "sources": [str(p) for p in srcs], "headers": [str(p) for p in hdrs], "defines": defs,
            "content_key": mapped if (mapped and stale == []) else None,
            "cached": bool(mapped) and stale == [], "stale_reasons": stale,
            "store_dir": str(entry_dir) if (mapped and stale == []) else None,
            "would": "load" if (mapped and stale == []) else "generate+compile (the content key decides whether compilation is needed)",
        }

    # The result must be registrable: find out before compiling, not after.
    _load_manifest(root, for_build=True)
    if not force_rebuild:
        mapped = keymap_lookup(root, input_key)
        if mapped:
            entry_dir = store / mapped
            stale = _entry_state(entry_dir)
            if not stale:
                # Another process may rebuild this entry in place at any moment. It does so
                # under the consumer's lock and holds it until the list names its build, so
                # behind that lock the entry stands still: what is returned and registered is
                # the record that was checked, with the files it describes.
                with _manifest_lock(root):
                    meta = entry_metadata(entry_dir, artifact_name)
                    if meta != checked["meta"]:
                        stale = ["the entry was replaced by another build while it was checked"]
                    else:
                        try:
                            validate_model_association(entry_dir, meta, artifact_name, expected_descriptor_id)
                        except ValueError as exc:
                            stale = [str(exc)]
                    if not stale:
                        _manifest_register(root, name, mapped, meta, locked=True)
                        record_cache_event("consumer", "hit")
                        return ConsumerArtifact(consumer, name, entry_dir / artifact_name, entry_dir / "grid.cuh",
                                                entry_dir, mapped, input_key, cuda_arch, meta, False)
            _log.info("grid_rbd: artifact pointer for %s/%s rejected (%s); regenerating", consumer, name, "; ".join(stale))

    store.mkdir(parents=True, exist_ok=True)
    _sweep_dead_staging_dirs(store)
    gen_dir = staging_dir(store, input_key)
    compiled = published = False
    publication = contextlib.ExitStack()
    try:
        generated = generate_grid_cuh(urdf_p, code_options, gen_dir / "grid.cuh") or {}
        check_inputs_unchanged()
        compile_cmd = _compile_command(gen_dir, cuda_arch, incs, defs, toolchain)
        dependencies = dependencies_of(gen_dir, srcs, compile_cmd)

        def check_build_inputs():
            check_inputs_unchanged()
            if dependencies_of(gen_dir, srcs, compile_cmd) != dependencies:
                raise RuntimeError("consumer dependencies changed during build; no artifact published; "
                                   "retry with immutable inputs")

        def check_unit_inputs(unit):
            # Check the unit being exposed, not every unrelated unit around each
            # compile. Whole-build checks still bracket final publication.
            check_inputs_unchanged()
            current = dependencies_of(gen_dir, [unit], compile_cmd)
            if current["units"][str(unit)] != dependencies["units"][str(unit)]:
                raise RuntimeError("consumer dependencies changed during unit compilation; "
                                   "retry with immutable inputs")

        check_build_inputs()
        content_key = key_of(gen_dir, compile_cmd, dependencies, generated["sphere_overlap"] if sampled else None)
        generated_header = file_digest(gen_dir / "grid.cuh")
        entry_dir = store / content_key

        def unusable(found: dict[str, Any]) -> bool:
            """Whether the complete entry found under the content key must be replaced.
            A sidecar can be damaged independently of the content-addressed binary, and a
            whole entry can be another build's. Do not return a hit that load_artifact
            would reject, or relabel an incompatible declaration or another robot."""
            recorded = read_build_inputs(entry_dir)
            if (_abi_disagreement(found, recorded, python_extension, python_abi) is not None
                    or found.get("dependencies") != dependencies
                    or found.get("sphere_overlap") != generated.get("sphere_overlap")
                    or not _schema_ok(found) or recorded is None or not _schema_ok(recorded)
                    or recorded.get("key_schema") != _KEY_SCHEMA
                    or recorded.get("numerics") != _cache._NUMERICS
                    or found.get("numerics") != _cache._NUMERICS
                    or type(recorded.get("cuda_arch")) is not int or not _arch_loadable(recorded, int(cuda_arch))
                    or _binding_reasons(content_key, found)
                    or _stated_reasons(found, built_from, "{}")):
                return True
            # The header this request generates is the one the key was computed from. The
            # record must name it; the association check below reads the stored header.
            association = found.get("model_association")
            if not isinstance(association, dict) or association.get("header_sha256") != generated_header:
                return True
            try:
                validate_model_association(entry_dir, found, artifact_name, expected_descriptor_id)
            except ValueError:
                return True
            return False

        cached_meta = entry_metadata(entry_dir, artifact_name)
        # Rebuild and replace an unusable entry under the publication lock.
        replace = force_rebuild or (cached_meta is not None and unusable(cached_meta))
        meta = None
        if cached_meta is not None and not replace:
            check_build_inputs()
            # As on the pointer: the record that is returned is read behind the lock under
            # which a rebuild in place replaces an entry, where it stands still.
            publication.enter_context(_manifest_lock(root))
            found = entry_metadata(entry_dir, artifact_name)
            if found is not None and not unusable(found):
                meta, published = found, True
                record_cache_event("consumer", "hit")
            else:
                publication.close()     # replaced meanwhile by something this request cannot use: build
        if meta is None:
            record_cache_event("consumer", "bypass" if force_rebuild else "miss")
            _log.info("grid_rbd: building consumer artifact %s/%s (%d unit(s))", consumer, name, len(srcs))
            t0 = time.monotonic()
            record = _build(gen_dir, srcs, hdrs, compile_cmd, lflags, gen_dir / artifact_name,
                            root / "objects", reuse_objects=not force_rebuild, validate_unit=check_unit_inputs,
                            python_abi=python_abi, toolchain=toolchain, dependencies=dependencies)
            _validate_python_exports(gen_dir / artifact_name, python_extension)
            check_build_inputs()
            compiled = True   # nvcc linked, even when every unit came from the object cache
            meta = {
                **built_from, **requested,
                "consumer": consumer, "name": name, "urdf": str(urdf_p), "extra_flags": xflags,
                "python_extension": python_extension, "python_abi": python_abi,
                "dependencies": dependencies, "cuda_arch": int(cuda_arch),
                "grid_rbd": package_version(), "artifact_schema": ARTIFACT_SCHEMA,
                "numerics": _cache._NUMERICS, "content_key": content_key,
                "build_seconds": round(time.monotonic() - t0, 1), "build": record,
                "model_association": record_model_association(gen_dir, artifact_name),
            }
            if "sphere_overlap" in generated:
                meta["sphere_overlap"] = generated["sphere_overlap"]
            archs = effective_cuda_archs(cuda_arch)
            if archs is not None:
                meta["cuda_archs"] = archs
            (gen_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
            write_build_inputs(gen_dir, identity)
            check_build_inputs()
            # From here to the registration the list is locked: a named load that meets the
            # replaced entry before the list names it waits there instead of refusing it.
            publication.enter_context(_manifest_lock(root))
            published = True
            if not force_rebuild:
                # What is in the entry now decides, not what was there before the compile:
                # keep a repair another builder published meanwhile, displace a copy.
                found = entry_metadata(entry_dir, artifact_name)
                replace = found is not None and unusable(found)
            meta = publish_entry(gen_dir, entry_dir, artifact_name, force=replace)
            if (gen_dir / "meta.json").exists() and unusable(meta):
                # The entry adopted appeared after that look and is not this build.
                meta = publish_entry(gen_dir, entry_dir, artifact_name, force=True)
        check_inputs_unchanged()
        try:
            validate_model_association(entry_dir, meta, artifact_name, expected_descriptor_id)
            replaced = _binding_reasons(content_key, meta)
        except ValueError as exc:
            replaced = [str(exc)]
        if replaced:
            # Not reachable while every writer takes the consumer's lock; an older grid_rbd does not.
            raise ConsumerArtifactError(f"the store entry {entry_dir} for artifact {name!r} of {consumer!r} was "
                                        f"replaced while it was built ({'; '.join(replaced)}). Build it again with "
                                        f"build_artifact. {REBUILD_HELP}")
        keymap_record(root, input_key, content_key)
        _manifest_register(root, name, content_key, meta, locked=published)
    finally:
        publication.close()
        shutil.rmtree(gen_dir, ignore_errors=True)
    return ConsumerArtifact(consumer, name, entry_dir / artifact_name, entry_dir / "grid.cuh",
                            entry_dir, content_key, input_key, cuda_arch, meta, compiled)


@_store_faults
def load_artifact(consumer: str, name: str, cache_dir: str | Path | None = None,
                  cuda_arch: int | None = None, *, expected_descriptor_id: str | None = None) -> ConsumerArtifact:
    """The prepared artifact `name` of `consumer`, without a toolchain: the manifest names it,
    the entry must be whole and recorded for this device (or one of a fat build's devices) and
    key schema, with compatible numerics. Declared Python extensions must match this interpreter's ABI.
    With no detectable GPU and no `cuda_arch`, the recorded device is trusted."""
    _check_name(consumer, "consumer")
    _check_name(name, "name")
    check_expected_id(expected_descriptor_id)
    cache_root = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    root = consumer_root(cache_root, consumer)
    probed: list[int] = []

    def device() -> int:
        # Asked once for both looks, and only when there are records to compare it with:
        # detecting the device starts nvidia-smi.
        if not probed:
            probed.append(detect_cuda_arch() if cuda_arch is None else cuda_arch)
        return probed[0]

    try:
        return _load_registered(root, cache_root, consumer, name, device, expected_descriptor_id)
    except ArtifactIncompatibleError as refusal:
        refused = refusal
    # A build that replaces an entry holds the consumer's lock until the list names the new
    # one. Look once more behind it: what is refused then is the store, not a rebuild in flight.
    behind = contextlib.ExitStack()
    try:
        behind.enter_context(_manifest_lock(root, shared=True))
    except OSError:
        # Nothing to wait behind: no build has locked this store (a prepared copy without the
        # file), or it cannot be locked here. The refusal stands.
        raise refused from None
    with behind:
        return _load_registered(root, cache_root, consumer, name, device, expected_descriptor_id)


def _load_registered(root: Path, cache_root: Path, consumer: str, name: str, device,
                     expected_descriptor_id: str | None) -> ConsumerArtifact:
    listed = _load_manifest(root)["artifacts"] if _manifest_path(root).exists() else {}
    if name not in listed:
        older = "".join(f"; {p.name} there is an older grid_rbd's list, whose artifacts need a rebuild"
                        for p in sorted(root.glob("manifest.schema-*.json"))[:1])
        raise ArtifactNotFoundError(f"no artifact {name!r} for consumer {consumer!r} under {cache_root}{older}. "
                                    "Build it with build_artifact.")
    entry = listed[name]
    entry_dir, artifact_name, meta, recorded = _checked_records(root, consumer, name, entry, device)
    try:
        validate_model_association(entry_dir, meta, artifact_name, expected_descriptor_id)
    except ValueError as exc:
        raise _unloadable(consumer, name, [str(exc)]) from exc
    # The files agree with the record. The record must be the one registered under the name.
    _check_registration(consumer, name, entry, meta)
    return ConsumerArtifact(consumer, name, entry_dir / artifact_name, entry_dir / "grid.cuh", entry_dir,
                            entry["content_key"], None, recorded["cuda_arch"], meta, False)


def _check_registration(consumer: str, name: str, entry: dict[str, Any], meta: dict[str, Any]) -> None:
    reasons = _registration_reasons(entry, meta)
    if reasons:
        raise _unloadable(consumer, name, reasons)


def _checked_records(root: Path, consumer: str, name: str, entry: Any, device) -> tuple[Path, str, dict, dict]:
    """What a named load checks before it reads the header and the artifact: the list entry,
    that the entry's files are there, and what its two records say about the Python ABI, the
    numerical version, the schemas, the device and the key the record was published under.
    `device()` gives the compute capability to compare with (0 or None: the recorded one is
    trusted); it is called only when there are records to compare it with. Returns the entry,
    its artifact file name and both records, or raises the refusal. The load and
    `list_artifacts(compatibility=True)` share it, so they cannot disagree on these."""
    entry_dir, artifact_name = _listed_entry(root, consumer, name, entry)
    try:
        meta = entry_metadata(entry_dir, artifact_name)
        recorded = None if meta is None else read_build_inputs(entry_dir)
    except OSError as exc:
        # Not a statement about the entry: its files cannot be read here at all.
        refusal = ArtifactIncompatibleError(
            f"artifact {name!r} of {consumer!r} cannot be read at {entry_dir} ({type(exc).__name__}: {exc}). Make "
            "the store readable for this user, or replace the entry with build_artifact(force_rebuild=True). "
            + REBUILD_HELP)
        refusal.reasons, refusal._unreadable = (f"the entry's records cannot be read ({type(exc).__name__}: {exc})",), True
        raise refusal from exc
    if meta is None:
        raise _refusal(f"artifact {name!r} of {consumer!r} is incomplete at {entry_dir}: "
                       + entry_fault(entry_dir, artifact_name))
    if recorded is None:
        raise _refusal(f"artifact {name!r} of {consumer!r} predates the identity record "
                       f"(no readable {_cache.BUILD_INPUTS_FILE} at {entry_dir})")
    cuda_arch = device()
    reasons = []
    if "python_abi" not in recorded:
        reasons.append("python_abi: no extension declaration recorded")
    else:
        abi = recorded["python_abi"]
        if (abi is not None and not isinstance(abi, dict)) or (
                meta.get("python_extension") is not (abi is not None)) or (
                "python_abi" not in meta or meta["python_abi"] != abi):
            reasons.append("python_abi: metadata and identity declarations disagree")
        elif abi is not None and abi != _python_abi_identity():
            reasons.append(f"python_abi: recorded {abi!r} != current {_python_abi_identity()!r}")
    if recorded.get("numerics") != _cache._NUMERICS or meta.get("numerics") != _cache._NUMERICS:
        reasons.append("numerics: incompatible or missing version")
    if recorded.get("key_schema") != _KEY_SCHEMA:
        reasons.append(f"key_schema: recorded {recorded.get('key_schema')!r} != current {_KEY_SCHEMA!r}")
    if not _schema_ok(recorded):
        reasons.append(f"artifact_schema: recorded {recorded.get('artifact_schema')!r} != current {ARTIFACT_SCHEMA!r}")
    if not _schema_ok(meta):
        reasons.append('artifact_schema: metadata is incompatible')
    if type(recorded.get("cuda_arch")) is not int:
        reasons.append(f"cuda_arch: the identity record names no device (it holds {recorded.get('cuda_arch')!r})")
    elif cuda_arch and not _arch_loadable(recorded, int(cuda_arch)):
        reasons.append(f"cuda_arch: recorded {recorded.get('cuda_arch')!r} (archs {recorded.get('cuda_archs')!r}) != current {cuda_arch!r}")
    # Older versions first, so their refusal names the version. Then the record against the
    # entry's address, before the artifact itself is read.
    reasons = reasons or _binding_reasons(entry["content_key"], meta)
    if reasons:
        raise _unloadable(consumer, name, reasons)
    return entry_dir, artifact_name, meta, recorded


# The checks of a named load that read records only, in the load's order. `cuda_arch` joins them
# when a device is given. The load also reads the header and the artifact; a listing never does.
RECORD_CHECKS = ("list_entry", "entry_files", "identity_record", "python_abi", "numerics", "key_schema",
                 "artifact_schema", "content_key", "model_descriptor", "registration")


def _compatibility(root: Path, consumer: str, name: str, entry: Any, cuda_arch: int | None) -> dict[str, Any]:
    """One list entry's verdict from the records alone: the checks of a named load, in its
    order, without the ones that read the header and the artifact."""
    try:
        entry_dir, _, meta, _ = _checked_records(root, consumer, name, entry, lambda: cuda_arch)
        try:
            validate_recorded_descriptor(entry_dir, meta)
        except ValueError as exc:
            raise _unloadable(consumer, name, [str(exc)]) from exc
        _check_registration(consumer, name, entry, meta)
    except ArtifactIncompatibleError as refusal:
        return {"verdict": "unchecked" if refusal._unreadable else "incompatible", "reasons": list(refusal.reasons)}
    except UNREADABLE as exc:      # nothing a record can hold may take the other entries' verdicts with it
        return {"verdict": "unchecked", "reasons": [f"the entry's records cannot be read ({type(exc).__name__}: {str(exc)[:200]})"]}
    return {"verdict": "compatible", "reasons": [],
            "checked": [*RECORD_CHECKS, *(["cuda_arch"] if cuda_arch else [])],
            "not_checked": [*([] if cuda_arch else ["cuda_arch"]), "file_contents"]}


@_store_faults
def list_artifacts(consumer: str, cache_dir: str | Path | None = None, *, compatibility: bool = False,
                   cuda_arch: int | None = None) -> list[dict[str, Any]]:
    """Every artifact the consumer's manifest names, with its metadata. Entries that are not
    records are an `ArtifactIncompatibleError` naming them; `build_artifact` under such a name
    replaces its entry.

    `compatibility=True` adds a `"compatibility"` record to each entry, from the records in the
    store alone (the list, `meta.json`, `build_inputs.json`, `model_descriptor.json`). Nothing is
    loaded, no file's contents are hashed and no device is probed. Its `"verdict"` is one of

    - `"incompatible"`: `load_artifact` would refuse the entry; `"reasons"` holds the refusal's
      reasons. A malformed list entry is reported this way instead of raising.
    - `"compatible"`: every check performed passed. `"checked"` names them (`RECORD_CHECKS`,
      and `"cuda_arch"` when one is given) and `"not_checked"` names what a load checks
      besides: `"cuda_arch"` unless given, and always `"file_contents"`, the digests of the
      header and the artifact. It is not a promise that `load_artifact` succeeds or that the
      artifact runs on the device.
    - `"unchecked"`: the entry's records could not be read (`"reasons"` says why), so nothing
      is known about it.

    The checks are the ones `load_artifact` makes, in its order. `cuda_arch` (for example 120)
    is compared with the recorded device only when given, and is accepted only together with
    `compatibility=True`. As a named load does, a listing that finds an incompatible entry looks
    once more behind the lock a build holds while it replaces an entry."""
    _check_name(consumer, "consumer")
    if type(compatibility) is not bool:
        raise TypeError("compatibility must be a bool")
    if cuda_arch is not None and (type(cuda_arch) is not int or cuda_arch <= 0 or not compatibility):
        raise ValueError("cuda_arch must be a compute capability such as 120, given with compatibility=True")
    cache_root = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    root = consumer_root(cache_root, consumer)
    if not _manifest_path(root).exists():
        return []
    if compatibility:
        def judged():
            return [{"name": n, **({k: v for k, v in e.items() if k != "name"} if isinstance(e, dict) else {}),
                     "compatibility": _compatibility(root, consumer, n, e, cuda_arch)}
                    for n, e in _load_manifest(root)["artifacts"].items()]

        found = judged()
        if all(a["compatibility"]["verdict"] != "incompatible" for a in found):
            return found
        behind = contextlib.ExitStack()
        try:
            behind.enter_context(_manifest_lock(root, shared=True))
        except OSError:
            return found        # no lock to wait behind (see load_artifact): the verdicts stand
        with behind:
            return judged()
    listed = _load_manifest(root)["artifacts"]
    malformed = [n for n, e in listed.items() if not isinstance(e, dict)]
    if len(malformed) == 1:
        _listed_entry(root, consumer, malformed[0], listed[malformed[0]])
    if malformed:
        raise ArtifactIncompatibleError(
            f"the list entries for artifacts {', '.join(map(repr, malformed))} of {consumer!r} are malformed: "
            f"{_manifest_path(root)} holds no record for them. Rebuild them with build_artifact. {REBUILD_HELP}")
    # The name is the one the list registers the entry under. An entry's record keeps the name
    # of the build that wrote it, which is another one for a second name bound to the entry.
    return [{"name": n, **{k: v for k, v in e.items() if k != "name"}} for n, e in listed.items()]
