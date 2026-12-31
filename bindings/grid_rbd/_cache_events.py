"""Optional per-lookup diagnostics for a split validation run."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
import logging

EVENT_FILE = "GRID_RECEIPT_CACHE_EVENTS"


# One observation per warm call, local to its caller. Worker threads report
# their aggregate only after the link succeeds. Never store this on a robot.
_wrapper_observer = ContextVar("wrapper_observer", default=None)


@contextmanager
def observe_wrapper():
    observations = []
    token = _wrapper_observer.set(observations)
    try:
        yield observations
    finally:
        _wrapper_observer.reset(token)


def record_wrapper_units(compiled: int, reused: int) -> None:
    observer = _wrapper_observer.get()
    if observer is not None:
        observer.append((compiled, reused))


def record_cache_event(family: str, outcome: str) -> None:
    if family == "wrapper" and outcome == "hit":
        record_wrapper_units(0, 0)
    path = os.environ.get(EVENT_FILE)
    if not path:
        return
    phase = os.environ.get("GRID_RECEIPT_CACHE_PHASE", "prewarm")
    # One short append per lookup, shared by workers, their threads and nested
    # pytest runs on the local filesystem. Successful pytest capture is irrelevant.
    try:
        with open(path, "ab", buffering=0) as stream:
            stream.write(f"{phase} {family} {outcome}\n".encode("ascii"))
    except OSError as exc:
        logging.getLogger(__name__).warning("Receipt cache counts may be incomplete: %s", exc)
