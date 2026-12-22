"""The generator refuses a kernel that reaches the workspace arena without its block's slice."""
import contextlib
import io
import re
from pathlib import Path

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from grid_codegen.build_options import DEFAULT_ALGORITHMS
from grid_codegen.workspace_rules import _close, check_workspace_addressing, workspace_problems
from test.slot_sweep import mutations

SLOT = "grid_workspace_slot()*GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()"
LOOP = "for(int k = blockIdx.x + blockIdx.y*gridDim.x; k < N; k += gridDim.x*gridDim.y){ %s }"


def kernel(body, name="some_kernel", loop=True, attributes="__launch_bounds__(tier_max_threads<TIER>())"):
    return (f"template <typename T, int TIER>\n__global__\n{attributes}\n"
            f"void {name}(T *d_out, unsigned char *d_workspace, const int N) {{\n"
            f"{LOOP % body if loop else body}\n}}\n")


@pytest.mark.parametrize("body", [
    f"T *s_temp = reinterpret_cast<T *>(&d_workspace[{SLOT} + SOME_OFFSET_BYTES<T>()]); inner<T>(s_temp);",
    f"s_temp = reinterpret_cast<T *>(&d_workspace[{SLOT}]);",
    f"inner<T, false>(s_q, reinterpret_cast<T *>(&d_workspace[{SLOT}]));",
    f"unsigned char *mine = d_workspace + {SLOT}; inner<T>(&mine[OFFSET<T>()]);",
    f"unsigned char *mine = d_workspace ? d_workspace + {SLOT} : nullptr; inner<T>(mine);",
    "(void)d_workspace;",
    "// d_workspace[k * GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()] in a comment\n",
])
def test_slices_by_block_are_accepted(body):
    check_workspace_addressing(kernel(body))


@pytest.mark.parametrize("body", [
    "T *s_temp = reinterpret_cast<T *>(&d_workspace[k * GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()]);",
    "inner<T, false>(s_q, reinterpret_cast<T *>(&d_workspace[k * GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()]));",
    "T *s_temp = reinterpret_cast<T *>(&d_workspace[SOME_OFFSET_BYTES<T>()]);",
    "inner<T, false>(s_q, d_workspace);",
    # through a local copy of the base
    "unsigned char *base = d_workspace; T *s = reinterpret_cast<T *>(&base[k * STRIDE<T>()]);",
    "T *base = reinterpret_cast<T *>(d_workspace); inner<T, false>(s_q, base);",
    "unsigned char *a = d_workspace; unsigned char *b = a; inner<T, false>(s_q, b);",
    # on one branch only
    f"unsigned char *s = d_workspace; if (SPILL) {{ s = d_workspace + {SLOT}; }} inner<T>(s);",
    # beside a correct slice, or added to one
    f"inner<T>(&d_workspace[{SLOT}], &d_workspace[k * STRIDE<T>()]);",
    f"inner<T>(&d_workspace[{SLOT} + k * STRIDE<T>()]);",
    # a slot with another stride, or none
    "inner<T>(&d_workspace[grid_workspace_slot()*OTHER_BYTES<T>()]);",
    "inner<T>(&d_workspace[grid_workspace_slot()]);",
    # the per-state buffer of one plant kernel
    "T *d_ws = reinterpret_cast<T *>(&d_workspace[k*PLANT_HESSIAN_WORKSPACE_BYTES_PER_TIMESTEP<T>()]);",
])
def test_other_addressing_in_a_state_loop_is_refused(body):
    assert workspace_problems(kernel(body))
    with pytest.raises(RuntimeError, match="some_kernel"):
        check_workspace_addressing(kernel(body))


def test_a_fixed_offset_needs_a_single_state_kernel():
    body = "T *s_temp = reinterpret_cast<T *>(&d_workspace[SOME_OFFSET_BYTES<T>()]);"
    check_workspace_addressing(kernel(body, name="some_kernel_single_timing", loop=False))
    assert workspace_problems(kernel(body, loop=False))
    assert workspace_problems(kernel(body, name="some_kernel_single_timing"))


def test_an_unreadable_kernel_is_not_passed_over():
    assert workspace_problems(kernel("(void)d_workspace;", attributes="SOME_MACRO"))
    check_workspace_addressing(kernel("(void)d_workspace;", attributes="__maxnreg__(64)"))


def test_the_plant_hessian_buffer_is_per_state():
    body = "T *d_ws = reinterpret_cast<T *>(&d_workspace[k*PLANT_HESSIAN_WORKSPACE_BYTES_PER_TIMESTEP<T>()]);"
    check_workspace_addressing(kernel(body, name="plant_step_hessian_kernel"))


@pytest.mark.parametrize("parameter", ["unsigned char *scratch", "T *d_workspace", "T* d_workspace"])
def test_the_arena_is_found_under_another_name_or_type(parameter):
    name = parameter.split("*")[1].strip()
    code = kernel(f"inner<T>(s_q, {name});").replace("unsigned char *d_workspace", parameter)
    assert workspace_problems(code)


def test_the_bindings_kernels_follow_the_rule():
    """The template holds kernels of its own, next to the generated header's."""
    folder = Path(__file__).resolve().parents[1] / "bindings" / "grid_rbd"
    code = (folder / "wrapper_template.cu").read_text()
    assert len(re.findall(r"^__global__ ", code, re.M)) >= 2
    assert workspace_problems(code, complete=False) == []
    # One block may be given several states: the grid is capped at the workspace slots.
    for name in ("grid_rbd_tool_fext_kernel", "grid_rbd_contact_fext_kernel"):
        body = code.split("__global__ void " + name, 1)[1].split('extern "C"', 1)[0]
        assert "for (int k = blockIdx.x; k < batch; k += gridDim.x)" in body


# ── the rule on real headers, with one line changed ──────────────────────────

SPILL = f"d_temp_spill = reinterpret_cast<T *>(&d_workspace[{SLOT} + GRID_INTEGRATOR_GRADIENT_INNER_OFFSET_BYTES<T>()]);"
STRIDE = "GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()"
INNER = "GRID_INTEGRATOR_GRADIENT_INNER_OFFSET_BYTES<T>()"
STAGE = f"T *s_dAB = reinterpret_cast<T *>(&d_workspace[{SLOT} + GRID_INTEGRATOR_GRADIENT_DAB_OFFSET_BYTES<T>()]);"
SINGLE = f"d_temp_spill = reinterpret_cast<T *>(&d_workspace[0 + {INNER}]);"


@pytest.fixture(scope="module")
def header(tmp_path_factory):
    """Go2 with every default operation: both conventions, all tiers and the plant block."""
    path = tmp_path_factory.mktemp("go2") / "grid.cuh"
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(str(robot_urdf("go2")), floating_base=True)
        GRiDCodeGenerator(robot).gen_all_code(algorithm_list=list(DEFAULT_ALGORITHMS), output_path=str(path))
    return path.read_text()


def problems_after(header, old, new):
    assert old in header, old
    return workspace_problems(header.replace(old, new, 1))


def test_a_real_header_and_its_special_cases_are_accepted(header):
    assert workspace_problems(header) == []
    # one buffer per state, a helper on an already shifted base, and single-state kernels
    assert "d_workspace[k*PLANT_HESSIAN_WORKSPACE_BYTES_PER_TIMESTEP<T>()]" in header
    assert "&d_workspace[GRID_MINV_F_WORKSPACE_OFFSET_BYTES<T>()]); } else { (void)d_workspace; }" in header
    assert f"d_robotModel, &d_workspace[{SLOT}]);" in header
    assert "s_q, d_robotModel, d_workspace);" in header
    assert SINGLE in header


CHANGES = {
    "state stride": (SPILL, SPILL.replace("grid_workspace_slot()", "k")),
    "aliased state stride": (SPILL, "const int state = k; " + SPILL.replace(SLOT, f"state*{STRIDE}")),
    "slice plus state stride": (SPILL, SPILL.replace(SLOT, f"{SLOT} + k*{STRIDE}")),
    "slice plus aliased state stride": (SPILL, "const int state = k; " + SPILL.replace(SLOT, f"{SLOT} + state*{STRIDE}")),
    "shifted base plus state stride": (SPILL, f"unsigned char *mine = d_workspace + {SLOT}; "
                                       f"d_temp_spill = reinterpret_cast<T *>(&mine[k*{STRIDE} + {INNER}]);"),
    "fixed offset in a state loop": (SPILL, SPILL.replace(f"{SLOT} + ", "")),
    "single state, a whole stride away": (SINGLE, SINGLE.replace("0 +", f"{STRIDE} +")),
    "single state, moved by the repeat count": (SINGLE, SINGLE.replace("0 +", "rep*8 +")),
    # the ones a check of the stride alone lets through
    "slot applied twice": (SPILL, SPILL.replace(SLOT, f"{SLOT} + {SLOT}")),
    "slot applied twice, by hand": (SPILL, SPILL.replace(SLOT, f"{SLOT} + (blockIdx.x + blockIdx.y*gridDim.x)*4096")),
    "slot applied twice, through the base": (SPILL, f"unsigned char *mine = d_workspace + {SLOT}; "
                                             + SPILL.replace("d_workspace[", "mine[")),
    "aliased state on an inner offset": (SPILL, "const int state = k; " + SPILL.replace(INNER, f"state*{INNER}")),
    "aliased state in a named offset": (SPILL, f"const size_t inner = k*{INNER}; " + SPILL.replace(INNER, "inner")),
    "typed pointer advanced by state": (STAGE, STAGE + " s_dAB += k*1944;"),
    "typed pointer advanced by aliased state": (STAGE, "const int state = k; " + STAGE + " s_dAB = s_dAB + state*1944;"),
    "typed pointer advanced where it is taken": (STAGE, STAGE.replace(");", ") + k*1944;")),
    "typed pointer indexed by state": (STAGE, STAGE + " d_temp_spill = &s_dAB[k*1944];"),
}


@pytest.mark.parametrize("change", CHANGES)
def test_a_changed_real_header_is_refused(header, change):
    found = problems_after(header, *CHANGES[change])
    assert found and all("integrator" in problem for problem in found)


@pytest.mark.parametrize("name", [*mutations.REFUSED, *mutations.HIDDEN])
def test_what_is_refused_here_and_what_is_left_to_the_device(header, name):
    """An offset that another function applies is not seen; ``python -m
    test.slot_sweep.mutations`` compiles the same kernels and finds each one."""
    changed = mutations.mutate(header, name)
    assert changed != header
    assert bool(workspace_problems(changed)) == (name in mutations.REFUSED)


def test_a_helper_may_not_shift_its_slice_again(header):
    # the shifted operational-space helper, given the slot a second time
    old = "s_F = reinterpret_cast<T *>(&d_workspace[GRID_MINV_F_WORKSPACE_OFFSET_BYTES<T>()]); } else { (void)d_workspace; }"
    for shift in (SLOT, "(blockIdx.x + blockIdx.y*gridDim.x)*4096"):
        found = problems_after(header, old, old.replace("[GRID_MINV", f"[{shift} + GRID_MINV"))
        assert any("osc_inertia_device" in p for p in found)


def test_a_reader_the_rule_does_not_know_is_refused(header):
    start = header.index("void integrator_gradient_kernel(")
    end = start + _close(header[start:], header[start:].index("{"))
    kernel_text = header[start:end]
    # the arena under a type and a name of its own, addressed by state
    hidden = kernel_text.replace("unsigned char *d_workspace", "char *d_bytes").replace("d_workspace", "d_bytes")
    found = problems_after(header, kernel_text, hidden)
    assert any("as a parameter the rule does not know" in p for p in found)
    # launched, but not to be found
    found = problems_after(header, kernel_text, kernel_text.replace("integrator_gradient_kernel(", "other_kernel("))
    assert any("definition was not found" in p for p in found)
    # a kernel that neither loops over states nor runs as one block
    found = problems_after(header, "void osc_inertia_kernel_single_timing(", "void osc_inertia_kernel_probe(")
    assert any("osc_inertia_kernel_probe" in p for p in found)


def test_fixed_offsets_need_a_wrapper_that_refuses_several_blocks(header):
    old = 'grid_check_single_block("osc_inertia_single_timing", block_dimms)'
    found = problems_after(header, old, old.replace("grid_check_single_block", "grid_check_launch_shape"))
    assert any("osc_inertia_kernel_single_timing" in p and "several blocks" in p for p in found)


def test_the_bindings_launch_kernels_that_take_the_arena(header):
    """The template launches kernels of the header; the arena must reach the same parameter."""
    template = (Path(__file__).resolve().parents[1] / "bindings" / "grid_rbd" / "wrapper_template.cu").read_text()
    assert workspace_problems(header + template, complete=False) == []


def test_a_loop_counter_may_reuse_the_name_of_the_state():
    body = f"T *s = reinterpret_cast<T *>(&d_workspace[{SLOT}]); "
    check_workspace_addressing(kernel(body + "for (int k = 0; k < 7; ++k) { s[k] = s_q[k]; } s_q[0] = s[3];"))
    assert workspace_problems(kernel(body + "for (int k = 0; k < 7; ++k) { s_q[k] = 0; } s[k] = s_q[0];"))
