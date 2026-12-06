"""The parameter identification family generates for a ball joint in a chain.

A ball joint is one body with four position coordinates and three velocity
slots, so every joint after it owns a position slot and a velocity slot that
differ from its body id, on a fixed base and behind a free-flyer root. These
checks read the emitted code (no GPU); the numerical comparison against the
reference is test/cuda_equivalents/test_cuda_spherical_regressor_equivalence.py.
"""
import contextlib
import io
from pathlib import Path

import pytest

from grid_codegen import GRiDCodeGenerator
from URDFParser import URDFParser

FIXTURE = Path(__file__).parents[1] / "external/URDFParser/tests/fixtures/mixed_spherical_arm.urdf"
FAMILY = ["inverse_dynamics_regressor", "inverse_dynamics_regressor_gradient",
          "forward_dynamics_parameter_gradient"]


def _robot(path, floating):
    with contextlib.redirect_stdout(io.StringIO()):
        return URDFParser().parse(str(path), floating_base=floating)


def _function(code, signature):
    """The emitted text of the first function whose definition contains `signature`."""
    start = code.index(signature)
    return code[start:code.index("\n    }\n", start)]


@pytest.mark.parametrize("floating", [False, True], ids=["fixed", "floating"])
def test_family_generates_for_a_mid_chain_ball_joint(tmp_path, floating):
    robot = _robot(FIXTURE, floating)
    header = tmp_path / "grid.cuh"
    with contextlib.redirect_stdout(io.StringIO()):
        GRiDCodeGenerator(robot, FILE_NAMESPACE="grid").gen_all_code(
            include_homogenous_transforms=True, output_path=str(header),
            algorithm_list=FAMILY, enable_mujoco_kernels=False)
    code = header.read_text()
    for kernel in ("inverse_dynamics_regressor_kernel(", "inverse_dynamics_regressor_gradient_kernel(",
                   "forward_dynamics_parameter_gradient_kernel("):
        assert kernel in code
    nb = robot.get_num_bodies()
    ball = next(j for j in range(nb) if robot.joint_is_spherical(j))
    after = ball + 1
    ball_slots = list(robot.get_joint_index_v(ball))
    after_v, after_q = robot.get_joint_index_v(after), robot.get_joint_index_q(after)
    base = 6 if floating else 0
    assert ball_slots == [base + 1, base + 2, base + 3] and after_v == base + 4
    assert after_v != after + (5 if floating else 0)  # not the all-cardinal slot

    # the regressor walk projects the ball joint by row picks onto its three slots
    walk = _function(code, "void inverse_dynamics_regressor_inner(")
    for m, slot in enumerate(ball_slots):
        assert f"s_Y[{slot}*{10 * nb} + col] += f[{m}];" in walk
    assert f"s_Y[{after_v}*{10 * nb} + col] += f[0];" in walk  # revolute about +X

    # the joint after the ball reads its own velocity and position slots
    rnea = _function(code, "void inverse_dynamics_inner_vaf(")
    assert f"s_temp[0] = s_qd[{after_v}];" in rnea and f"s_temp[0] = s_qdd[{after_v}];" in rnea
    assert f"(1) * s_qd[{after_v}]" in rnea  # the Coriolis term a += mxS(v) * qd
    update = _function(code, "void load_update_XImats_helpers(")
    block = update.split(f"// X[{after}]")[1].split("//")[0]
    nq = robot.get_num_pos()
    assert f"s_temp[{after_q}]" in block and f"s_temp[{after_q + nq}]" in block
    wrong_q = after + (6 if floating else 0)
    assert f"s_temp[{wrong_q}]" not in block and f"s_temp[{wrong_q + nq}]" not in block

    if floating:
        # the mass matrix is the generalized-block fold with the free-flyer root as
        # a six-column joint, and the bias projects the root through its subspace
        assert "T s_fh[36]; T s_fh2[36];" in _function(code, "T *s_temp, T *d_workspace) {\n        if constexpr (!TEMP_IN_SMEM)")
        bias = _function(code, "void inverse_dynamics_inner(")
        n = robot.get_num_joints()
        assert f"s_c[0] = static_cast<T>(1.0) * s_vaf[{12 * n + 3}];" in bias
        assert f"s_c[3] = static_cast<T>(1.0) * s_vaf[{12 * n}];" in bias


@pytest.mark.parametrize("floating", [False, True], ids=["fixed", "floating"])
def test_family_launch_sizes_cover_the_kernel_carves(tmp_path, floating):
    """Every kernel of the family build carves no more than its launch-size macro
    reports, at every tier: the position-wide input slots (NUM_POS > NUM_VEL) and
    the body-indexed bands are the terms a ball joint moves."""
    from test.test_shared_arena_covers_carve import (
        _check_regressor_carves, _kernel_carves, _macro_tier_counts)
    header = tmp_path / "grid.cuh"
    with contextlib.redirect_stdout(io.StringIO()):
        GRiDCodeGenerator(_robot(FIXTURE, floating), FILE_NAMESPACE="grid").gen_all_code(
            include_homogenous_transforms=True, output_path=str(header),
            algorithm_list=FAMILY, enable_mujoco_kernels=False)
    text = header.read_text()
    macros = _macro_tier_counts(text)
    _check_regressor_carves(text, macros)
    checked, short = 0, []
    for kernel, tier, with_count, without_count in _kernel_carves(text):
        stem = kernel.replace("_single_timing", "")
        stem = stem[:-len("_kernel")] if stem.endswith("_kernel") else stem
        tiers = macros.get(stem.upper())
        if tiers is None:
            continue
        todo = ([(t, with_count if t == 0 else without_count) for t in range(len(tiers))] if tier is None
                else [(min(tier, len(tiers) - 1), with_count if tier == 0 else without_count)])
        for t, want in todo:
            checked += 1
            if tiers[t] < want:
                short.append((kernel, t, tiers[t], want))
    assert checked >= 10 and not short, (checked, short)


def test_floating_ball_joint_header_does_not_announce_mujoco_twins(tmp_path):
    """The wrapper compiles its MuJoCo-convention entry points under
    GRID_RBD_WITH_MUJOCO. The inverse-dynamics gradient emits no such overload for
    a robot with a ball joint, so the default (twins on) floating build must not
    define the macro, or the wrapper fails to compile."""
    header = tmp_path / "grid.cuh"
    with contextlib.redirect_stdout(io.StringIO()):
        GRiDCodeGenerator(_robot(FIXTURE, True), FILE_NAMESPACE="grid").gen_all_code(
            output_path=str(header), algorithm_list=FAMILY + ["forward_dynamics_gradient"],
            enable_mujoco_kernels=True)
    assert "#define GRID_RBD_WITH_MUJOCO" not in header.read_text()


def test_unported_algorithm_still_raises_for_a_ball_joint(tmp_path):
    robot = _robot(FIXTURE, False)
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(NotImplementedError, match="kinetic_energy_regressor"):
        GRiDCodeGenerator(robot, FILE_NAMESPACE="grid").gen_all_code(
            output_path=str(tmp_path / "grid.cuh"), algorithm_list=["kinetic_energy_regressor"])


@pytest.mark.parametrize("algorithm", ["aba", "fdsva_so", "integrator", "frame_jacobian", "nonlinear_effects"])
def test_floating_ball_joint_refuses_algorithms_ported_for_a_fixed_base_only(tmp_path, algorithm):
    """Behind a free-flyer root only the validated dynamics subset generates; the
    rest of the fixed-base spherical list is refused, not emitted unvalidated."""
    with contextlib.redirect_stdout(io.StringIO()):
        GRiDCodeGenerator(_robot(FIXTURE, False), FILE_NAMESPACE="grid").gen_all_code(
            output_path=str(tmp_path / "fixed.cuh"), algorithm_list=[algorithm], enable_mujoco_kernels=False)
        with pytest.raises(NotImplementedError, match="behind a floating base.*" + algorithm):
            GRiDCodeGenerator(_robot(FIXTURE, True), FILE_NAMESPACE="grid").gen_all_code(
                output_path=str(tmp_path / "floating.cuh"), algorithm_list=[algorithm], enable_mujoco_kernels=False)


def test_skew_joint_after_ball_reads_its_velocity_slot(tmp_path):
    """Inverse dynamics on a skew axis after a ball joint: the Coriolis term of the
    skew level reads the joint's velocity slot (4), not its body id (2)."""
    path = tmp_path / "mixed_skew.urdf"
    path.write_text(FIXTURE.read_text().replace('<axis xyz="1 0 0"/>', '<axis xyz="1 2 3"/>'))
    robot = _robot(path, False)
    assert robot.get_joint_index_v(2) == 4 and not robot.S_is_cardinal_by_id(2)
    with contextlib.redirect_stdout(io.StringIO()):
        cg = GRiDCodeGenerator(robot)
        cg.gen_inverse_dynamics_inner(compute_c=False, use_qdd_input=True)
    assert "mxS_general_peq_scaled<T>(&s_vaf[30], &s_vaf[12], S_skew, s_qd[4]);" in cg.code_str
    assert "S_skew, s_qd[2]" not in cg.code_str
    with contextlib.redirect_stdout(io.StringIO()):
        cg = GRiDCodeGenerator(robot)
        cg.gen_inverse_dynamics_regressor_inner()
    assert "s_Y[4*30 + col] += static_cast<T>(0.2672612419124244) * f[0]" in cg.code_str
