"""No generated function passes a null pointer that the function it calls would use.

The MuJoCo inverse dynamics gradient at TIER_MINIMAL told crba_inner to take its scratch from
the workspace argument and passed nullptr there: wrong numbers, and no memory error."""
import contextlib
import io
from pathlib import Path

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from test.null_arguments import Calls

BALL = Path(__file__).resolve().parents[1] / "external/URDFParser/tests/fixtures/mixed_spherical_arm.urdf"
BALL_MENU = ["inverse_dynamics", "crba", "minv", "forward_dynamics", "inverse_dynamics_gradient",
             "forward_dynamics_gradient", "inverse_dynamics_regressor", "end_effector_pose_hessian"]


def generate(tmp_path, robot, floating):
    ball = robot == "ball"
    with contextlib.redirect_stdout(io.StringIO()):
        GRiDCodeGenerator(URDFParser().parse(str(BALL if ball else robot_urdf(robot)), floating_base=floating)).gen_all_code(
            output_path=str(tmp_path / "grid.cuh"), **({"algorithm_list": BALL_MENU} if ball else {}))
    return (tmp_path / "grid.cuh").read_text()


@pytest.mark.parametrize("robot, floating", [("go2", True), ("fr3", True), ("ball", True), ("iiwa14", False), ("ball", False)])
def test_no_null_argument_is_used(tmp_path, robot, floating):
    calls = Calls(generate(tmp_path, robot, floating))
    checked = [(callee.name, name) for functions in calls.functions.values() for f in functions
               for callee, _, arguments in calls.calls(f.body, {}) for name, a in zip(callee.parameters, arguments) if a == "nullptr"]
    assert len(checked) > 20 and ("crba_inner", "d_workspace") in checked
    assert not calls.wrong(), "\n".join(calls.wrong())


TEXT = """
template <typename T, bool IN_SMEM = true>
__device__
void inner(T *s_out, T *s_temp, T *d_workspace, const T *d_force = nullptr) {
    if constexpr (!IN_SMEM) { s_temp = d_workspace; } else { (void)d_workspace; }
    if (d_force != nullptr) { s_out[1] = d_force[0]; }
    s_out[0] = s_temp[0];
}
template <typename T, bool IN_SMEM = true>
__device__
void outer(T *s_out, T *s_temp, T *d_workspace) {
    CALL
}
"""


@pytest.mark.parametrize("call, problem", [
    ("inner<T, IN_SMEM>(s_out, s_temp, nullptr);", "outer<IN_SMEM=false>: inner<IN_SMEM=false> uses d_workspace, given nullptr"),
    ("inner<T, false>(s_out, s_temp, nullptr);", "outer<IN_SMEM=true>: inner<IN_SMEM=false> uses d_workspace, given nullptr"),
    ("T *d_pool = nullptr; inner<T, IN_SMEM>(s_out, s_temp, d_pool);", "outer<IN_SMEM=false>: inner<IN_SMEM=false> uses d_workspace, given d_pool"),
    ("inner<T>(s_out, nullptr, d_workspace);", "outer<IN_SMEM=true>: inner<IN_SMEM=true> uses s_temp, given nullptr"),
    ("inner<T, true>(s_out, s_temp, nullptr, nullptr);", None),
    ("inner<T, false>(s_out, nullptr, d_workspace);", None),
    ("T *d_pool = nullptr; d_pool = d_workspace; inner<T, IN_SMEM>(s_out, s_temp, d_pool);", None)])
def test_the_reader_tells_a_used_null_from_an_unused_one(call, problem):
    found = Calls(TEXT.replace("CALL", call)).wrong()
    assert problem in found if problem else not found, found
