"""Content-keyed cache for the CUDA test executables that tests compile themselves.

The flagship runner has its own cache in cuda_harness. The integrator, plant and
second-order runners compile one large generated header each (up to hours for
the humanoids), so they share this one: a per-key lock, a private staging build,
one atomic publication with a manifest, and never a cached failure. Kept out of
cuda_harness so that editing the cache stales only the shards whose modules
import it (see run_split_suite._shard_fingerprint_paths).
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from test.receipt_cache_counts import record_cache_event
from test.cuda_equivalents.cuda_harness import (
    _cache_enabled,
    _cacheable_compile_flags,
    _cache_root,
    _hash_file,
    _literal_includes,
    _nvcc_version_text,
    _sha256_bytes,
    _stable_json_hash,
)

EXECUTABLE_CACHE_SCHEMA = 5


def _source_closure(sources, include_dirs) -> list[tuple[str, str]] | None:
    """Hash staged sources and literal includes selected from explicit search roots."""
    staged = {Path(source).name: Path(source) for source in sources}
    # root=None is the virtual staging directory. Other roots are positions on
    # the -I search path, so equivalent checkouts need no absolute path in the key.
    stack = [(None, name, path) for name, path in staged.items()]
    entries = {}
    seen_files = set()
    while stack:
        root, name, path = stack.pop()
        label = name if root is None else f"-I{root}/{name}"
        if label in entries:
            continue
        # A symlink can re-enter a guarded header under arbitrarily many
        # logical names. Let nvcc handle ambiguous aliases without reuse.
        resolved = path.resolve()
        if resolved in seen_files:
            return None
        seen_files.add(resolved)
        data = path.read_bytes()
        entries[label] = _sha256_bytes(data)
        includes = _literal_includes(data)
        if includes is None:
            return None
        for quoted, include in includes:
            peer = str(Path(include))
            if Path(include).is_absolute():
                # The staging directory cannot model absolute include trees
                # portably. The native build still honors the literal path.
                return None
            if quoted and root is None and peer in staged:
                stack.append((None, peer, staged[peer]))
                continue
            if quoted and root is not None:
                sibling = path.parent / include
                if sibling.is_file():
                    relative = os.path.normpath(Path(name).parent / include)
                    stack.append((root, relative, sibling))
                    continue
            for index, directory in enumerate(include_dirs):
                candidate = Path(directory) / include
                if candidate.is_file():
                    stack.append((index, os.path.normpath(include), candidate))
                    break
    return sorted(entries.items())


def _toolkit_identity(nvcc: str) -> dict:
    return {"nvcc": os.path.realpath(nvcc), "version": _nvcc_version_text()}


def executable_cache_key(sources, flags, include_dirs=(), *, nvcc: str, exe_name: str, variant=None) -> tuple[str, dict] | None:
    """Return the input key and payload, or None when include lookup is ambiguous."""
    if (not sources or not _cacheable_compile_flags(flags) or any("," in str(d) for d in include_dirs)
            or len({Path(src).name for src in sources}) != len(sources)):
        return None
    closure = _source_closure(sources, include_dirs)
    if closure is None:
        return None
    payload = {
        "schema": EXECUTABLE_CACHE_SCHEMA,
        "kind": "cuda_test_executable",
        "sources": closure,
        "translation_unit": Path(sources[0]).name,
        "executable": exe_name,
        "toolkit": _toolkit_identity(nvcc),
        "flags": list(flags),
        "variant": variant or {},
    }
    return _stable_json_hash(payload), payload


def _valid_entry(final_dir, key, exe_name):
    try:
        manifest = json.loads((final_dir / 'manifest.json').read_text())
        exe = final_dir / exe_name
        return (manifest.get('key') == key and exe.is_file()
                and _hash_file(exe) == manifest.get('executable_sha256'))
    except (OSError, ValueError):
        return False


def cached_nvcc_executable(sources, flags, *, exe_name: str, fallback_dir: Path,
                           include_dirs=(), variant=None, what: str = "CUDA runner",
                           inspect_only: bool = False):
    """Build ``sources[0]`` with nvcc once per content key and return (exe, cmd).

    ``sources`` are copied side by side into a private build directory (so quoted
    includes such as grid.cuh resolve locally); ``flags`` are every nvcc flag except
    -I, -o and the source path. The key covers all source bytes plus the quoted
    and angle includes in explicit roots, the toolkit, flags and ``variant``.
    Computed includes, absolute paths and ambiguous aliases use the fallback build.

    Concurrency and failure: a per-key flock serializes builders, a build happens
    in a temporary directory and is published by one atomic rename together with
    its manifest, and a failed build is deleted, never cached. A hit re-checks the
    executable's sha256 against the manifest. GRID_CUDA_DISABLE_CACHE=1 builds in
    ``fallback_dir`` instead.

    ``inspect_only`` returns a read-only key/hit inventory instead of compiling
    or creating directories/locks. It uses the same identity and integrity check
    as the build path. A hit is a snapshot, not a reservation of the cache entry.
    """
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc was not found; install CUDA Toolkit to run CUDA tests.")
    sources = [Path(src) for src in sources]
    include_dirs = [Path(d) for d in include_dirs]
    enabled = _cache_enabled()
    keyed = None
    if enabled or inspect_only:
        keyed = executable_cache_key(sources, flags, include_dirs, nvcc=nvcc, exe_name=exe_name, variant=variant)
    if inspect_only:
        if keyed is None:
            return {"key": None, "path": str(fallback_dir / exe_name), "status": "disabled"}
        key, _ = keyed
        final_dir = _cache_root() / 'executables' / key
        return {'key': key, 'path': str(final_dir / exe_name),
                'status': ('disabled' if not enabled else
                           'hit' if _valid_entry(final_dir, key, exe_name) else 'miss')}

    def _command(build_dir: Path) -> list[str]:
        return [nvcc, *flags, *(f"-I{d}" for d in include_dirs),
                "-o", str(build_dir / exe_name), str(build_dir / sources[0].name)]

    def _build(build_dir: Path) -> list[str]:
        for src in sources:
            if src.resolve() != (build_dir / src.name).resolve():
                shutil.copyfile(src, build_dir / src.name)
        cmd = _command(build_dir)
        result = subprocess.run(cmd, cwd=build_dir, capture_output=True, text=True)
        if result.returncode != 0:
            pytest.fail(f"{what} compilation failed.\nCommand: {' '.join(cmd)}\n"
                        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
        return cmd

    if keyed is None:
        record_cache_event("executable", "bypass")
        fallback_dir.mkdir(parents=True, exist_ok=True)
        cmd = _build(fallback_dir)
        return fallback_dir / exe_name, cmd

    key, payload = keyed
    root = _cache_root() / "executables"
    root.mkdir(parents=True, exist_ok=True)
    final_dir = root / key
    with open(root / f"{key}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _valid_entry(final_dir, key, exe_name):
            record_cache_event("executable", "hit")
            print(f"[cuda-cache] executable hit {what} key={key[:12]}", flush=True)
            return final_dir / exe_name, _command(final_dir)
        record_cache_event("executable", "miss")
        if final_dir.exists():  # incomplete or corrupt entry: rebuild it
            shutil.rmtree(final_dir)
        staging = Path(tempfile.mkdtemp(prefix=f".build-{key[:12]}-", dir=root))
        try:
            print(f"[cuda-cache] executable miss {what} key={key[:12]}", flush=True)
            started = time.time()
            cmd = _build(staging)
            (staging / "manifest.json").write_text(json.dumps({
                "key": key,
                "key_payload": payload,
                "command": cmd,
                "executable": exe_name,
                "executable_sha256": _hash_file(staging / exe_name),
                "build_seconds": round(time.time() - started, 1),
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }, indent=2, sort_keys=True) + "\n")
            os.rename(staging, final_dir)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return final_dir / exe_name, _command(final_dir)
