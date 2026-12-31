"""Every wrapper surface reports a failure on the call that failed (CPU only).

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
    assert re.search(r"#define GRID_RBD_CTX_OR_RETURN\(id\)\s+grid::grid_last_smem_refusal\(\) = \{\};", COMMON)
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


def _checked_bytes(code):
    # Normalize the four generated plant helpers and resolve the local smem
    # variable on either side. Comparing the variable names alone is vacuous.
    for name in re.findall(r"grid_plant::(\w+)_check_shared_memory<T>\(\)", code):
        yield f"grid_plant::{name.upper()}_DYNAMIC_SHARED_MEM_BYTES<T>()"
    for call in re.finditer(r'(?:CHECK_SMEM|grid_torch_check_smem|grid_check_dynamic_shared_memory_bytes)'
                            r'\("[^"]+",\s*([^;]+?)\);', code):
        yield _resolve_bytes(call[1], code[:call.start()])


def _resolve_bytes(expr, before):
    if expr == "smem":
        expr, = re.findall(r"const size_t smem = ([^;]+);", before)
    return re.sub(r"\s+", "", expr)


def test_binding_preflight_precedes_work_and_opt_in_failures_stop_dispatch():
    """An attribute opt-in alone isn't a capacity check for the plant or core paths."""
    from test.test_launch_sites import functions

    source = WRAPPER.replace(chr(92) + "\n", " ")
    bodies = list(functions(re.sub(r"^#define .*", "", source, flags=re.M)))
    launched = dynamic = 0
    for name, body in bodies:
        for cfg in re.finditer(r"<<<(.*?)>>>", body, re.S):
            launched += 1
            before = body[:cfg.start()]
            if re.search(r",\s*0\s*(?:,\s*(?:stream|g_streams\[0\]))?\s*$", cfg[1]):
                continue
            dynamic += 1
            size = re.search(r",\s*(smem|grid(?:_plant)?::\w+_DYNAMIC_SHARED_MEM_BYTES<.*?>\(\))"
                             r"\s*(?:,\s*(?:stream|g_streams\[0\]))?\s*$", cfg[1], re.S)
            assert size, (name, cfg[1])
            requested = _resolve_bytes(size[1], before)
            if "grid_rbd_allow_smem(" in before:
                assert not re.search(r"(?:^|\))\s*grid_rbd_allow_smem\(", before, re.M), name
            callers = [(n, b) for n, b in bodies if n != name and re.search(rf"\b{name}\b", b)]
            checked = callers if name.startswith(("launch_", "torch_launch_")) else [(name, body)]
            assert checked, name
            for caller, code in checked:
                early = re.split(r"cudaMemcpy|cudaMalloc|plant_alloc\(|grid_torch_plant_init\(|"
                                 r"grid_torch_empty\(|grid_torch_pack\(|grid_rbd_jax_pack_qqdu\(|<<<", code)[0]
                assert requested in set(_checked_bytes(early)), (name, caller, requested)
    assert dynamic == 119
    assert launched == WRAPPER.count("<<<") == 135


def test_plant_opt_in_errors_survive_dispatch(tmp_path):
    """Run the C, JAX and Torch refusal paths with a 4 KiB stand-in device."""
    import subprocess

    helpers = COMMON[COMMON.index("inline thread_local cudaError_t grid_rbd_held_error"):
                     COMMON.index("// ─── runtime contexts")]
    ffi = WRAPPER[WRAPPER.index("#define GRID_RBD_FFI_CHECK_SMEM"):].split("} while (0)", 1)[0] + "} while (0)"
    torch = WRAPPER[WRAPPER.index("static inline void grid_torch_check_smem"):
                    WRAPPER.index("static inline void grid_torch_check_launch")]
    source = tmp_path / "dispatch.cpp"
    source.write_text("""
#include <cassert>
#include <cstddef>
#include <string>
#include <stdexcept>
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaFuncAttributeMaxDynamicSharedMemorySize = 8;
int pending, attribute;
int cudaPeekAtLastError() { return pending; }
int cudaGetLastError() { int e = pending; pending = 0; return e; }
int sticky;
int grid_consume_last_error() { int e = sticky; sticky = 0; return e; }
int cudaDeviceSynchronize() { return 0; }
const char *cudaGetErrorName(int) { return "emulated"; }
constexpr int cudaErrorInvalidConfiguration = 9, cudaErrorMemoryAllocation = 2;
namespace grid {
int grid_get_max_dynamic_shared_memory_bytes(size_t *limit) { *limit = 4096; return 0; }
int grid_check_dynamic_shared_memory_bytes(const char *, size_t bytes) {
    return bytes > 4096 ? cudaErrorInvalidConfiguration : cudaSuccess;
}
}
namespace ffi { struct Error { static std::string Internal(std::string s) { return s; } }; }
#define TORCH_CHECK(ok, msg) do { if (!(ok)) throw std::runtime_error(msg); } while (0)
int cudaFuncSetAttribute(int kernel, int attr, int bytes) {
    assert(kernel == 4 && attr == 8 && bytes == 65000);
    pending = 0;
    return attribute;
}
""" + helpers + ffi + "\n" + torch + """
std::string check_ffi(size_t request) {
    GRID_RBD_FFI_CHECK_SMEM("plant_step_gradient", request);
    return {};
}
int main() {
    sticky = cudaErrorInvalidConfiguration;
    assert(grid_rbd_sync_consume() == 109);
    assert(grid_rbd_sync_consume() == 0);
    for (size_t n : {4096, 4097, 4095}) {
        auto message = check_ffi(n);
        std::string other;
        try { grid_torch_check_smem("plant_step_gradient", n); }
        catch (const std::runtime_error &ex) { other = ex.what(); }
        assert(message == other);
        if (n <= 4096) assert(message.empty());
        else {
            assert(message.find("needs 4097 bytes") != std::string::npos);
            assert(message.find("allows 4096") != std::string::npos);
            assert(message.find("integrator_gradient") != std::string::npos);
        }
    }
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


def test_context_init_resets_diagnostics_and_preserves_unread_error(tmp_path):
    """Compile the actual initialization prefix with distinct pending errors."""
    import subprocess

    start = WRAPPER.index("bool make_default) {") + len("bool make_default) {")
    prefix = WRAPPER[start:WRAPPER.index("    int dev = 0;", start)]
    helpers = COMMON[COMMON.index("inline thread_local cudaError_t grid_rbd_held_error"):
                     COMMON.index("// Opt a kernel in")]
    source = """
using cudaError_t = int;
constexpr int cudaSuccess = 0;
int pending = 5, unread = 7;
int cudaGetLastError() { int e = pending; pending = 0; return e; }
int grid_consume_last_error() { int e = unread; unread = 0; return e; }
namespace grid {
struct Failure { int need, limit; };
Failure &grid_last_smem_refusal() { static Failure n{90210,49152}; return n; }
}
""" + helpers + """
int main() {
    void *c = nullptr;
    auto out = &c;
    grid_rbd_held_error = 3;
""" + prefix + """
    auto failure = grid::grid_last_smem_refusal();
    return failure.need || failure.limit || pending || grid_rbd_held_error || unread != 7;
}
"""
    exe = tmp_path / "probe"
    subprocess.run(["g++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                   input=source, text=True, check=True)
    subprocess.run([exe], check=True)
