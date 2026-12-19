"""The MuJoCo external-force surface in single precision, the precision the
signed receipt certifies.

``test_mujoco_world_wrench.py``, its frameworks sibling and
``test_mujoco_direct.py`` establish the contract in double precision and stay
outside the receipt. This module runs the same surface on ``float32`` builds:
a world-fixed ``xfrc_applied`` load with and without ``point=``, the steps that
correspond to MuJoCo, first and second order on the host path and on the kernel
twins, ``f_ext_gradient`` and ``xfrc_gradient``, the jax and torch values and
cotangents, the quaternion order of a ball joint, an omitted acceleration, the
adapters and the world-form kernels.

Three robots are built: the fixed ``signed_axis_arm``, the floating
``signed_axis_arm`` with the MuJoCo kernel twins, and the fixed
``mixed_spherical_arm`` (a ball joint between two revolute joints).

Oracles are double precision throughout. Values and steps are compared with
MuJoCo itself (``mj_forward``, ``mj_inverse``, ``mj_step``, ``mj_applyFT`` for
a point of application), on the model ``mujoco_oracles.Direct`` loads from
the same URDF. Derivatives are compared twice: with central differences of
those MuJoCo functions taken in double precision (the checks of the direct
module, at this module's tolerance), and entry by entry with the analytic
results of ``RBDReference`` and its ``WorldWrenchView``, put through the
reference's coordinate transforms on the floating base. No expectation is a
difference of single-precision values.

The inputs are representable in single precision: the MuJoCo-coordinate state
and the load are rounded to ``float32`` first and the reference's state is
derived from them, so both oracles see exactly the numbers the library sees.

Tolerance. Every comparison is bounded by ``TOL`` relative to the scale of the
quantity (``TOL * max(1, max|expected|)``), the bound the neighbouring
single-precision receipt tests use for values and analytic derivatives
(``_TOL`` in ``test_iiwa14_smoke.py``, ``test_iiwa14_f_ext.py`` and the jax and
torch smoke modules, applied relative to the scale as in their load-cotangent
checks). The largest error measured on these fixtures is 1.2e-4 of the scale
(the velocity block of ``fdsva_so`` on the floating base).

Base position. On the floating base nothing under a world-fixed load depends
on where the base is, and the single-precision bits must not either, as for
the dynamics kernels (``test_floating_base_offset_invariance.py``). The
world-form kernels therefore take their moments about the base origin; the
last test moves the base 3 m, 10 m and 1000 m from the world origin and
compares for equality.
"""
import numpy as np
import pytest

from .mujoco_oracles import Direct, check_first_order, check_force_configuration_block, check_second_order
from .wrench_fp32 import (
    TOL, SingleCase, check_adapters, check_ball_order, check_cotangents, check_derivatives,
    check_force_gradients, check_kernel_twins, check_omitted_acceleration, check_steps,
    check_thread_counts, check_translated_base, check_values, check_world_form,
)

pytestmark = pytest.mark.python_wrappers

MODELS = {"signed_axis_arm-fixed": ("signed_axis_arm", False),
          "signed_axis_arm-floating-twins": ("signed_axis_arm", True),
          "mixed_spherical_arm-fixed": ("mixed_spherical_arm", False)}


@pytest.fixture(scope="module")
def cases():
    built = {}

    def get(label):
        if label not in built:
            built[label] = SingleCase(*MODELS[label])
        return built[label]

    return get


@pytest.fixture(scope="module", params=list(MODELS))
def direct(request, cases, tmp_path_factory):
    """One robot in single precision and MuJoCo's model of the same URDF."""
    case = cases(request.param)
    made = Direct(case.model, case.floating, tmp_path_factory.mktemp("mujoco_fp32"), twins=case.floating, case=case)
    made.label = request.param
    return made


@pytest.fixture(scope="module")
def floating(cases, tmp_path_factory):
    case = cases("signed_axis_arm-floating-twins")
    return Direct(case.model, True, tmp_path_factory.mktemp("mujoco_fp32_floating"), twins=True, case=case)


@pytest.fixture(scope="module")
def ball(cases, tmp_path_factory):
    case = cases("mixed_spherical_arm-fixed")
    return Direct(case.model, False, tmp_path_factory.mktemp("mujoco_fp32_ball"), case=case)


def test_values_against_mujoco(direct):
    check_values(direct)


def test_steps_against_mujoco(direct):
    check_steps(direct)


def test_first_order_against_differences_of_mujoco(direct):
    check_first_order(direct, tol=TOL)


def test_second_order_against_second_differences_of_mujoco(direct):
    check_second_order(direct, tol=TOL)
    check_force_configuration_block(direct, tol=TOL)


def test_derivatives_against_the_reference(direct):
    check_derivatives(direct)


def test_kernel_twins_serve_the_unloaded_calls(floating):
    check_kernel_twins(floating)


def test_force_gradients_against_the_reference(direct):
    check_force_gradients(direct)


def test_cotangents_against_the_reference(direct):
    check_cotangents(direct)


def test_a_ball_joint_reads_mujoco_order(ball, cases):
    check_ball_order(ball)
    # the control: a fixed base with scalar joints only has one order
    arm = cases("signed_axis_arm-fixed")
    np.testing.assert_array_equal(arm.qpos(), arm.q)


def test_an_omitted_acceleration_is_a_zero_qacc(direct):
    check_omitted_acceleration(direct)


def test_adapters_against_the_reference(direct):
    check_adapters(direct)


def test_world_form_kernels_against_the_reference(direct):
    check_world_form(direct)


def test_kernels_return_the_same_bits_at_any_thread_count(direct):
    check_thread_counts(direct)


def test_a_world_fixed_load_gives_the_same_bits_at_any_base_position(floating):
    check_translated_base(floating)
