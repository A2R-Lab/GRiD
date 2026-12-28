"""Drift gate for the generated pybind-method region of bindings/src/_core.cpp.

The region between the BEGIN/END markers is emitted by
grid_codegen/core_body_gen.py from ABI_SPECS (C4 arc). This asserts the
checked-in text matches a fresh regeneration, so an abi_specs/core_body_gen
edit that forgets to regenerate (or a hand-edit inside the markers) fails CI.
"""
import sys
from pathlib import Path


def test_host_calls_capture_buffers_before_releasing_gil():
    import re
    from grid_codegen.core_body_gen import CORE_PATH, gen_region

    text = CORE_PATH.read_text()
    generated = gen_region()
    assert "grid_staged_call(fn_fd_armature_, ctx_id_, q.data()" in generated
    assert generated.count("grid_staged_call(") == generated.count("int rc =") > 60
    # Cover the handwritten plant and wrench dispatchers too, including fn().
    assert not re.search(r"\bfn\w*\s*\(\s*ctx_id_\s*,[^;]*\.data\(", text)
    assert not re.search(r"\bfn\s*\(\s*ctx_id_", text)
    helper = text.split("static int grid_staged_call(", 1)[1].split("\n}", 1)[0]
    assert helper.index("GridNoGil nogil") < helper.index("lock(grid_staging_mutex)") < helper.index("fn(args...)")
    assert ".data()" not in helper and "mutable_data()" not in helper


_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))


def test_core_generated_region_matches_table():
    from grid_codegen.core_body_gen import BEGIN, END, CORE_PATH, gen_region

    text = CORE_PATH.read_text()
    assert BEGIN in text and END in text, "generated-region markers missing from _core.cpp"
    start = text.index(BEGIN)
    end = text.index(END) + len(END)
    checked_in = text[start:end]
    assert checked_in == gen_region(), (
        "generated pybind region drifted — regenerate with "
        ".venv/bin/python -m grid_codegen.core_body_gen"
    )


def test_generated_methods_cover_all_specced_rows():
    from grid_codegen.abi_specs import ABI_SPECS
    from grid_codegen.core_body_gen import EXCLUDE, generated_keys

    keys = set(generated_keys())
    # Only "cabi" rows get generated pybind method bodies (638f87e); the other
    # py_out_dims-carrying rows are the hand-written plant trio + the FFI-only
    # fdpg — pinned here so a NEW non-cabi surface class can't silently skip
    # pybind emission without showing up in this referee.
    expected = {k for k, s in ABI_SPECS.items()
                if s.py_out_dims and k not in EXCLUDE and s.surface_class == "cabi"}
    assert keys == expected
    hand_written = {k for k, s in ABI_SPECS.items()
                    if s.py_out_dims and k not in EXCLUDE and s.surface_class != "cabi"}
    assert hand_written == {"plant_step", "plant_step_gradient",
                            "plant_step_hessian",
                            "forward_dynamics_parameter_gradient",
                            # world-fixed MuJoCo wrench family (surface_class "world_wrench")
                            "xfrc_to_link_wrench", "world_wrench_gradient",
                            "world_wrench_hessian",
                            "integrator_world_wrench",
                            "world_wrench_jacobian", "world_wrench_gradient_point",
                            "world_wrench_hessian_point"}
