"""Optional per-lookup diagnostics for a split validation run."""
import os
import logging

EVENT_FILE = "GRID_RECEIPT_CACHE_EVENTS"


def record_cache_event(family: str, outcome: str) -> None:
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
