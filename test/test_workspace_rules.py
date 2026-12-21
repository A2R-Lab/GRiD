"""The generator refuses a kernel that reaches the workspace arena without its block's slice."""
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
    "T *d_ws = reinterpret_cast<T *>(&d_workspace[k*PLANT_HESSIAN_WORKSPACE_BYTES_PER_TIMESTEP<T>()]);",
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
