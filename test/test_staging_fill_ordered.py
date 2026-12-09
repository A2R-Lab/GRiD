"""A device fill at context creation is complete before the context is handed out.

``cudaMemset`` on device memory returns before the fill is done; it is queued on
the default stream. A caller that then copies inputs on a non-blocking stream
(XLA's, for the JAX handle) is not ordered after it, and the fill could land on
top of the first call's inputs. Every such fill is therefore followed by a wait
on the default stream. Fills inside a call use ``cudaMemsetAsync`` on the call's
own stream and need no wait.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["bindings/grid_rbd/wrapper_template.cu", "bindings/src/_core.cpp",
           *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "grid_codegen").rglob("*.py"))]
WINDOW = 8  # lines: the fills of one block, their comments, then the wait


def _unordered_fills(text: str) -> list[int]:
    lines = text.splitlines()
    return [number + 1 for number, line in enumerate(lines)
            if re.search(r"\bcudaMemset\(", line)
            and not any("cudaStreamSynchronize(0)" in later for later in lines[number + 1:number + 1 + WINDOW])]


def test_every_blocking_device_fill_is_followed_by_a_default_stream_wait():
    found = {source: _unordered_fills((ROOT / source).read_text()) for source in SOURCES}
    assert {source: lines for source, lines in found.items() if lines} == {}


def test_the_check_sees_a_fill_without_a_wait():
    assert _unordered_fills("cudaMemset(p, 0, n);\nlaunch();\n") == [1]
    assert _unordered_fills("cudaMemset(p, 0, n);\ncudaStreamSynchronize(0);\n") == []
    assert _unordered_fills("cudaMemsetAsync(p, 0, n, stream);\n") == []
