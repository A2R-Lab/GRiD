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
    """Require readable metadata and runtime files. Only damage is a miss."""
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


@contextmanager
def entry_lock(entry: Path, *, read_only=False, shared=False):
    # Lock inode lives outside the replaceable entry and is never unlinked.
    locks = entry.parent / ".locks"
    path = locks / (entry.name + ".lock")
    # Deployed snapshots can omit lock files or live on a filesystem without
    # flock. Never fall back for writers, contention, or errors in the body.
    unsupported = (errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP)
    if not read_only:
        locks.mkdir(parents=True, exist_ok=True)
    try:
        handle = path.open("r" if read_only else "a+")
    except OSError as exc:
        if not read_only or exc.errno not in (errno.ENOENT, *unsupported):
            raise
        yield
        return
    with handle as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH if read_only or shared else fcntl.LOCK_EX)
        except OSError as exc:
            if not read_only or exc.errno not in unsupported:
                raise
            yield
            return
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
            if os.path.lexists(entry):
                os.replace(entry, backup)
                displaced = True
            os.replace(staged, entry)
        except OSError:
            if displaced:
                os.replace(backup, entry)
            raise
        if displaced:
            if backup.is_symlink() or not backup.is_dir():
                backup.unlink()
            else:
                shutil.rmtree(backup)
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
