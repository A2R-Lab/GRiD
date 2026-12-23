"""Shared publication rules for wrapper and consumer content-addressed entries."""
from contextlib import contextmanager
import errno
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

# Ends every refusal to load a stored build, for a robot or a consumer artifact.
REBUILD_HELP = ("Rebuilding needs nvcc. The store can also be built on another machine for this GPU "
                "and copied here. Restart running processes afterwards.")


def staging_dir(store: Path, input_key: str) -> Path:
    store.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".gen_{os.getpid()}_{input_key[:8]}_", dir=store))


def atomic_write_text(path: Path, text: str) -> None:
    """Publish a small sidecar with a private temporary, including across threads."""
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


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
    """A readable manifest and all runtime files are required for reuse.

    Missing or damaged entries, in any shape, are cache misses. Permission and other I/O
    errors are not misses and must reach the caller.
    """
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


@contextmanager
def entry_lock(entry: Path):
    # Lock inode lives outside the replaceable entry and is never unlinked.
    locks = entry.parent / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / (entry.name + ".lock")).open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def publish_entry(staged: Path, entry: Path, artifact: str, *, force: bool = False) -> dict:
    """Adopt a complete concurrent winner, or replace an incomplete entry.

    Only the owner of the per-content lock may displace an entry. Keep the
    previous directory until publication succeeds, restoring it on failure.
    Do not interpret arbitrary rename errors as a successful concurrent build.
    """
    meta = entry_metadata(staged, artifact)
    if meta is None:
        raise RuntimeError(f"cannot publish incomplete artifact: {staged}")
    with entry_lock(entry):
        winner = entry_metadata(entry, artifact)
        if winner is not None and not force:
            return winner
        backup = entry.with_name(f".replaced_{entry.name}_{uuid.uuid4().hex}")
        displaced = False
        try:
            if os.path.lexists(entry):      # also a file or a dangling link where the entry belongs
                os.replace(entry, backup)
                displaced = True
            os.replace(staged, entry)
        except OSError:
            if displaced:
                os.replace(backup, entry)
            raise
        if displaced:
            if backup.is_dir() and not backup.is_symlink():
                shutil.rmtree(backup)
            else:
                backup.unlink()
    return meta


def publish_object(obj: Path, cached: Path) -> None:
    """Unique temporary even for threads in the same process and object key."""
    fd, name = tempfile.mkstemp(prefix=cached.name + ".", suffix=".tmp", dir=cached.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        shutil.move(str(obj), str(tmp))
        os.replace(tmp, cached)
    finally:
        tmp.unlink(missing_ok=True)
