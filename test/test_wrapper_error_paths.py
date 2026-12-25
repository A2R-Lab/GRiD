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


def test_binding_preflight_precedes_work_and_opt_in_failures_stop_dispatch():
    """An attribute opt-in alone isn't a capacity check for the plant or core paths."""
    from test.test_launch_sites import functions

    source = WRAPPER.replace(chr(92) + "\n", " ")
    bodies = list(functions(re.sub(r"^#define .*", "", source, flags=re.M)))
    launched = 0
    for name, body in bodies:
        for cfg in re.finditer(r"<<<(.*?)>>>", body, re.S):
            launched += 1
            before = body[:cfg.start()]
            if re.search(r",\s*0\s*(?:,\s*(?:stream|g_streams\[0\]))?\s*$", cfg[1]):
                continue
            if "grid_rbd_allow_smem(" in before:
                assert not re.search(r"^\s*grid_rbd_allow_smem\(", before, re.M), name
                if "grid_plant::" not in before:
                    continue  # force maps explicitly test the attribute result
            callers = [(n, b) for n, b in bodies if n != name and re.search(rf"\b{name}\b", b)]
            checked = callers if name.startswith(("launch_", "torch_launch_")) else [(name, body)]
            assert checked, name
            for caller, code in checked:
                early = re.split(r"cudaMemcpy|cudaMalloc|plant_alloc\(|grid_torch_plant_init\(|"
                                 r"grid_torch_empty\(|grid_torch_pack\(|grid_rbd_jax_pack_qqdu\(|<<<", code)[0]
                assert re.search(r"CHECK_SMEM\(|grid_torch_check_smem\(|_check_shared_memory<T>\(\)|"
                                 r"grid_check_dynamic_shared_memory_bytes\(", early), (name, caller)
                for expr in re.findall(r"grid::\w+_DYNAMIC_SHARED_MEM_BYTES<.*?>\(\)", cfg[1]):
                    assert expr in early, (name, caller, expr)
    assert launched == WRAPPER.count("<<<") == 135


def test_plant_opt_in_errors_survive_dispatch(tmp_path):
    """Exercise the same helper called by the IT dispatchers, without a driver."""
    import subprocess

    helpers = COMMON[COMMON.index("inline thread_local cudaError_t grid_rbd_held_error"):
                     COMMON.index("// The return code of a failed C-ABI call.")]
    source = tmp_path / "dispatch.cpp"
    source.write_text("""
#include <cassert>
#include <cstddef>
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaFuncAttributeMaxDynamicSharedMemorySize = 8;
int pending, attribute;
int cudaPeekAtLastError() { return pending; }
int cudaGetLastError() { int e = pending; pending = 0; return e; }
int grid_consume_last_error() { return 0; }
int cudaFuncSetAttribute(int kernel, int attr, int bytes) {
    assert(kernel == 4 && attr == 8 && bytes == 65000);
    pending = 0;
    return attribute;
}
""" + helpers + """
int main() {
    for (int copy = 0; copy < 2; ++copy) {
        for (int failed = 0; failed < 2; ++failed) {
            pending = copy;
            attribute = failed * 9;
            const bool submitted = grid_rbd_prepare_plant(4, 65000);
            assert(submitted == (!copy && !failed));
            assert(grid_rbd_thread_error() == (copy ? copy : attribute));
            assert(grid_rbd_thread_error() == cudaSuccess);
        }
    }
}
""")
    exe = tmp_path / "dispatch"
    subprocess.run(["g++", "-std=c++17", source, "-o", exe], check=True)
    subprocess.run([exe], check=True)
