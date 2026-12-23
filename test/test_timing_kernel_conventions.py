"""A timing kernel returns what its batched kernel returns, or does not compile (CPU, generated text).

A ``_single_timing`` kernel repeats one evaluation ``NUM_TIMESTEPS`` times. Each
repetition starts by loading the raw inputs again, so a MuJoCo input conversion
that stands ahead of the loop is undone before anything reads it. Up to 0.7.7
six timing kernels had it there (the end-effector pose and its gradient, their
run-time forms, ``integrator_gradient`` and ``integrator_with_gradient``): they
accepted ``MUJOCO_OUTPUT=true`` and returned neither convention.

The rule checked here, for every timing kernel of a header that accepts the
flag: its MuJoCo-only blocks are the blocks of its batched kernel, and all of
them stand inside the repetition loop. ``mujoco_kernel_rules`` refuses the flag
in a timing kernel that converts anywhere else. The numbers are compared on a
GPU by test/cuda_equivalents/test_cuda_timing_kernels.py.
"""
from __future__ import annotations

import contextlib
import io

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from grid_codegen.mujoco_kernel_rules import refuse_unconverted_kernels, timing_kernel_conversions

FRAMES = ["frame_jacobian", "frame_jacobian_dot", "osc_inertia", "frame_velocity", "frame_acceleration",
          "frame_velocity_gradient", "frame_acceleration_gradient", "end_effector_pose_runtime",
          "end_effector_pose_gradient_runtime"]
SIX = {"end_effector_pose", "end_effector_pose_gradient", "end_effector_pose_runtime",
       "end_effector_pose_gradient_runtime", "integrator_gradient", "integrator_with_gradient"}


@pytest.fixture(scope="module", params=[("go2", True), ("fr3", True), ("iiwa14", False)],
                ids=["go2-floating", "fr3-floating-mimic", "iiwa14-fixed"])
def header(request, tmp_path_factory):
    name, floating = request.param
    path = tmp_path_factory.mktemp(name) / "grid.cuh"
    with contextlib.redirect_stdout(io.StringIO()):
        model = URDFParser().parse(str(robot_urdf(name)), floating_base=floating)
        GRiDCodeGenerator(model).gen_all_code(output_path=str(path), include_homogenous_transforms=True,
                                              algorithm_list=["all", *FRAMES], enable_mujoco_kernels=True)
    return floating, path.read_text()


def test_accepting_timing_kernels_convert_as_their_batched_kernels(header):
    floating, text = header
    rows = timing_kernel_conversions(text)
    assert rows, "no timing kernel accepts the flag: the header was not read"
    for name, count, inside, outside, batched in rows:
        assert batched is not None, f"{name} ({count} arguments) has no batched kernel to compare with"
        assert not outside, (
            f"{name}: {len(outside)} MuJoCo-only part(s) outside the repetition loop; every repetition "
            f"reloads the raw inputs, so they do not reach the result: {outside[0][:120]}")
        assert sorted(inside) == sorted(batched), (
            f"{name}: its repetition has {len(inside)} MuJoCo-only part(s), the batched kernel {len(batched)}")
        if not floating:
            assert not inside, f"{name}: a fixed base has nothing to convert"


def test_the_six_kernels_convert_on_a_floating_base(header):
    floating, text = header
    if not floating:
        pytest.skip("a fixed base has one convention")
    converting = {name.removesuffix("_kernel_single_timing"): inside for name, _, inside, _, _ in timing_kernel_conversions(text)}
    assert SIX <= set(converting), f"refused or missing: {sorted(SIX - set(converting))}"
    for name in SIX:
        assert converting[name], f"{name}_kernel_single_timing accepts the flag and converts nothing"


_BATCHED = """
    template <typename T, bool MUJOCO_OUTPUT = false>
    __global__
    void pose_kernel(T *d_out, const T *d_q, const int NUM_TIMESTEPS) {
        for(int k = blockIdx.x + blockIdx.y*gridDim.x; k < NUM_TIMESTEPS; k += gridDim.x*gridDim.y){
            load(s_q, d_q, k);
            if constexpr (MUJOCO_OUTPUT) {
                reorder(s_q);
            }
            compute(d_out, s_q);
        }
    }
"""
_TIMING = """
    template <typename T, bool MUJOCO_OUTPUT = false>
    __global__
    void pose_kernel_single_timing(T *d_out, const T *d_q, const int NUM_TIMESTEPS) {
        load(s_q, d_q, 0);
        AHEAD
        for (int rep = 0; rep < NUM_TIMESTEPS; rep++){
            reload(s_q, d_q);
            INSIDE
            compute(d_out, s_q);
        }
    }
"""
_CONVERT = "if constexpr (MUJOCO_OUTPUT) {\n            reorder(s_q);\n        }"


@pytest.mark.parametrize("ahead, inside, refused", [("", _CONVERT, False), (_CONVERT, "", True), (_CONVERT, _CONVERT, True)],
                         ids=["inside-the-loop", "ahead-of-the-loop", "both"])
def test_rule_refuses_a_conversion_outside_the_repetition(ahead, inside, refused):
    code = _BATCHED + _TIMING.replace("AHEAD", ahead).replace("INSIDE", inside)
    out = refuse_unconverted_kernels(code, floating_base=True, ball_joint=False)
    timing = out[out.index("void pose_kernel_single_timing"):]
    assert ("static_assert(!MUJOCO_OUTPUT" in timing) is refused
    assert "static_assert(!MUJOCO_OUTPUT" not in out[:out.index("void pose_kernel_single_timing")], "the batched kernel converts"
