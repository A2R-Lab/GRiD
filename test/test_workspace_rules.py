"""The generator refuses a kernel that reaches the workspace arena without its block's slice."""
import re
from pathlib import Path

import pytest

from grid_codegen.workspace_rules import check_workspace_addressing, workspace_problems

SLOT = "grid_workspace_slot()*GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>()"
LOOP = "for(int k = blockIdx.x + blockIdx.y*gridDim.x; k < N; k += gridDim.x*gridDim.y){ %s }"


def kernel(body, name="some_kernel", loop=True, attributes="__launch_bounds__(tier_max_threads<TIER>())"):
    return (f"template <typename T, int TIER>\n__global__\n{attributes}\n"
            f"void {name}(T *d_out, unsigned char *d_workspace, const int N) {{\n"
            f"{LOOP % body if loop else body}\n}}\n")


@pytest.mark.parametrize("body", [
    f"T *s_temp = reinterpret_cast<T *>(&d_workspace[{SLOT} + OFFSET<T>()]); inner<T>(s_temp);",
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
    "T *s_temp = reinterpret_cast<T *>(&d_workspace[OFFSET<T>()]);",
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
    body = "T *s_temp = reinterpret_cast<T *>(&d_workspace[OFFSET<T>()]);"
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
    check_workspace_addressing(code)
    # One block may be given several states: the grid is capped at the workspace slots.
    for name in ("grid_rbd_tool_fext_kernel", "grid_rbd_contact_fext_kernel"):
        body = code.split("__global__ void " + name, 1)[1].split('extern "C"', 1)[0]
        assert "for (int k = blockIdx.x; k < batch; k += gridDim.x)" in body
