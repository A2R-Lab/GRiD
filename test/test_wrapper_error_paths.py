"""Every wrapper surface reports a failure on the call that failed (source checks, no GPU).

The FFI and Torch handlers enqueue their output copy after the launch check, so each
registered handler goes through an adapter that reads the runtime's last error on the
way out. The C ABI does the same through grid_rbd_copy_consume, and every failing exit
goes through grid_rbd_fail / grid_rbd_rc, which clear every error record.
test/cuda_equivalents/test_cuda_launch_errors.py runs the generated header's half.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = (ROOT / "bindings/grid_rbd/wrapper_template.cu").read_text()
COMMON = (ROOT / "bindings/grid_rbd/wrapper_common.cuh").read_text()


def test_every_jax_handler_is_registered_through_the_adapter():
    handlers = re.findall(r"^\s*XLA_FFI_DEFINE_HANDLER_SYMBOL\(\s*[\w]+,\s*([^\n]+?),", WRAPPER, re.M)
    assert len(handlers) > 50
    assert [h for h in handlers if not h.startswith("GRID_RBD_FFI_HANDLER(")] == []


def test_every_torch_op_is_registered_through_the_adapter():
    ops = re.findall(r"m\.impl\([^,\n]+, ([^\n]+)\);", WRAPPER)
    assert len(ops) > 30
    assert [o for o in ops if not o.startswith("GRID_TORCH_OP(")] == []


def test_c_abi_bodies_do_not_return_success_after_an_unread_copy():
    unread = re.findall(r"cudaMemcpyDeviceToHost\)+;\n\s*return 0;", WRAPPER)
    assert unread == []


def test_failing_exits_clear_the_error_records():
    assert re.findall(r"!= cudaSuccess\)[^\n]*return [1-9]\d*;", WRAPPER) == []
    assert re.findall(r"return [12]00 \+ [^\n]*", WRAPPER + COMMON) == []
    # across lines and ternaries too, and in the shared helpers
    code = re.sub(r"//[^\n]*", "", WRAPPER + COMMON)
    assert re.findall(r"cudaSuccess\)*\s*(?:return|\?\s*0\s*:)\s*[1-9]\d*;", code) == []


def test_a_failed_force_reset_fails_its_own_call():
    """The runtime keeps a failed cudaMemset; unread, the next healthy call raised it."""
    calls = re.findall(r"^ +reset_f_ext\(([^;]*)\);\n(?: *cudaFree[^\n]*\n)? *([^\n]*)", WRAPPER, re.M)
    assert len(calls) > 15
    assert [c for c in calls if not c[0].endswith(", batch, e")] == []
    assert {c[1] for c in calls} == {"return grid_rbd_rc(e);", "if (e != cudaSuccess) return grid_rbd_rc(e);"}
    code = re.sub(r"//[^\n]*", "", WRAPPER + COMMON)
    assert re.findall(r"[;{)] *cudaMemset\([^;]*;", code) == [], "a synchronous reset whose result nobody reads"


def test_sync_and_launch_codes_do_not_overlap():
    """100+e read back as launch error e-100 for every CUDA error above 99."""
    core = (ROOT / "bindings/src/_core.cpp").read_text()
    assert re.search(r"\(int\)e < 100 \? 100 : 2000\) \+ \(int\)e", COMMON)
    assert core.index("rc >= 2000") < core.index("rc >= 200)")
    sync = {e: (100 if e < 100 else 2000) + e for e in range(1, 1000)}
    launch = {200 + e for e in range(1, 1000)}
    assert not set(sync.values()) & launch


def test_shared_memory_opt_ins_keep_a_pending_error():
    """A successful cudaFuncSetAttribute clears the runtime's last error, so a failed input
    copy before it reached neither the launch check nor the next call."""
    assert "cudaFuncSetAttribute(" not in re.sub(r"//[^\n]*", "", WRAPPER)
    assert re.sub(r"//[^\n]*", "", COMMON).count("cudaFuncSetAttribute(") == 1
    for adapter in ("GridFfiChecked", "GridTorchChecked"):
        body = WRAPPER[WRAPPER.index("struct " + adapter + "<Impl>"):][:600]
        assert "late = grid_rbd_thread_error()" in body
