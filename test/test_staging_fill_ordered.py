"""Default-stream initialization must finish before another stream can use the result."""
import re
from pathlib import Path

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from URDFParser import URDFParser


def _assert_order(code, start, write, publish):
    body = code.split(start, 1)[1].split(publish, 1)
    assert len(body) == 2, publish
    before, _ = body
    last_write = max(before.rfind("cudaMemcpy("), before.rfind("cudaMemset("))
    assert 0 <= before.index(write) <= last_write < before.rindex("cudaStreamSynchronize(0)")


def test_wrapper_context_waits_before_registration():
    wrapper = (Path(__file__).resolve().parents[1] / "bindings/grid_rbd/wrapper_template.cu").read_text()
    _assert_order(wrapper, "GridCtx *c = new GridCtx()", "cudaMemset(c->data->d_qdd",
                  "grid_ctx_registry()[c->id] = c")


def test_native_constructors_wait_before_publication(tmp_path):
    header = tmp_path / "grid.cuh"
    robot = URDFParser().parse(str(robot_urdf("iiwa14")))
    GRiDCodeGenerator(robot).gen_all_code(algorithm_list=["inverse_dynamics"], output_path=str(header))
    code = header.read_text()
    _assert_order(code, "cudaError_t init_robotModel_checked(", "cudaMemcpy(d_robotModel,",
                  "*out = d_robotModel;")
    _assert_order(code, "cudaError_t init_gridData_checked(", "cudaMemcpy(hd_data->d_eepose_runtime_offset",
                  "*out = hd_data;")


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
    found = {}
    for source in SOURCES:
        text = (ROOT / source).read_text()
        if source == "grid_codegen/_constants_arena.py":
            # Covered at the end of the emitted constructor by the publication check above.
            text = text.replace("cudaMemset(hd_data->d_f_ext, 0,", "deferred_fill(hd_data->d_f_ext, 0,")
        found[source] = _unordered_fills(text)
    assert {source: lines for source, lines in found.items() if lines} == {}


def test_the_check_sees_a_fill_without_a_wait():
    assert _unordered_fills("cudaMemset(p, 0, n);\nlaunch();\n") == [1]
    assert _unordered_fills("cudaMemset(p, 0, n);\ncudaStreamSynchronize(0);\n") == []
    assert _unordered_fills("cudaMemsetAsync(p, 0, n, stream);\n") == []
