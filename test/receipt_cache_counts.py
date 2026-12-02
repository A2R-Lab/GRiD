"""Per-invocation cache counts from prewarm workers and inline test shards."""
from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile

FAMILIES = ("header", "runner", "executable", "command", "wrapper", "wrapper-object",
            "consumer", "consumer-object")


def record_cache_event(family: str, outcome: str) -> None:
    # Standalone CUDA harness users need the Python binding only for receipt diagnostics.
    if os.environ.get("GRID_RECEIPT_CACHE_EVENTS"):
        from grid_rbd._cache_events import record_cache_event as append_event
        append_event(family, outcome)


@contextmanager
def capture_cache_counts(out_dir: Path):
    # A resumed or retried run has its own raw observations. Do not attribute
    # old cache activity to the present invocation or to carried tests.
    with tempfile.NamedTemporaryFile(dir=out_dir, prefix="cache-events-", suffix=".log",
                                     delete=False) as trace:
        path = Path(trace.name).resolve()
    key = "GRID_RECEIPT_CACHE_EVENTS"
    previous = os.environ.get(key)
    os.environ[key] = str(path)
    try:
        yield path
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
        counts = Counter()
        try:
            with path.open() as events:
                for line in events:
                    phase, family, outcome = line.split()
                    counts[phase, family, outcome] += 1
        except (OSError, ValueError) as exc:
            print(f"Receipt cache counts incomplete ({path}): {exc}", flush=True)
        print(f"Cache lookups this invocation (prewarm and inline): {path}", flush=True)
        for family in FAMILIES:
            parts = []
            for phase in ("prewarm", "inline"):
                parts.append(phase + " " + " ".join(
                    f"{outcome}={counts[phase, family, outcome]}"
                    for outcome in ("hit", "miss", "bypass")))
            print(f"  {family}: " + " | ".join(parts), flush=True)
