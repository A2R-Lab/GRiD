"""The MuJoCo interfaces against MuJoCo itself.

``test_mujoco_world_wrench.py`` checks the MuJoCo-convention paths against
``RBDReference`` seen through the reference's own coordinate transforms, which
the bindings port. Here the oracle is the ``mujoco`` package: ``mj_forward``,
``mj_inverse`` and ``mj_step`` on a model loaded from the same URDF, with and
without ``xfrc_applied``, and central differences of those three functions in
MuJoCo's tangent space (``mj_integratePos`` / ``mj_differentiatePos``) with the
load held fixed in the world. Nothing in the expectations passes through the
reference or the bindings' transforms.

The robots are registered through ``wrench_case.Case``, with the
same names and options, so the compiled libraries are the ones that module
builds. The floating arm is compared twice: built without the MuJoCo kernel
twins, where the host composition serves every MuJoCo-coordinate derivative,
and built with them (the library ``test_mujoco_world_wrench.twin_case``
builds), where the unloaded calls run the kernel twins. The twins are otherwise
compared only with the reference's transforms. The registration requests no
joint damping or friction, so the MuJoCo model's ``dof_damping`` and
``dof_frictionloss`` are set to zero; gravity is matched; the states lie inside the joint limits and no constraint is active
(asserted).

Which steps correspond. MuJoCo's ``mjINT_EULER`` updates the velocity first and
integrates the position with the new velocity: with zero joint damping this is
the library's ``semi_implicit_euler``, compared through ``mj_step``. The
library's ``euler`` integrates the position with the old velocity; MuJoCo has
no such integrator, so it is compared with ``mj_forward`` and
``mj_integratePos`` composed by hand, not with ``mj_step``. MuJoCo's
``mjINT_RK4`` is compared with ``rk4`` where the library computes it under the
MuJoCo convention (see ``RK4``). ``implicit`` and ``implicitfast`` have no
counterpart in the library, and ``constant_acceleration``, ``midpoint`` and
``trapezoidal`` have none in MuJoCo.

``mj_inverse`` returns the total generalized force, the load's part included.
The joint force next to the load is that total minus the load's generalized
force from MuJoCo's ``mj_applyFT``; a second check needs no such subtraction:
``mj_forward`` driven by the library's inverse-dynamics force returns ``qacc``.

Second order is compared with nested central differences of the MuJoCo values
themselves (a fourth-order stencil in each of two directions), the inner
difference taken in the tangent basis of the moved configuration, which is the
definition the second-order tensors and the step Hessian use.
"""
import numpy as np
import pytest

from .mujoco_oracles import (
    Direct, check_first_order, check_force_configuration_block,
    check_force_configuration_block_on_the_frameworks, check_model, check_second_order,
    check_steps, check_values,
)
from .wrench_case import GRAVITY

pytestmark = [pytest.mark.python_wrappers, pytest.mark.fp64_alpha]

MODELS = [("signed_axis_arm", False), ("signed_axis_arm", True), ("mixed_spherical_arm", False)]


@pytest.fixture(scope="module", params=MODELS, ids=lambda m: f"{m[0]}-{'floating' if m[1] else 'fixed'}")
def direct(request, tmp_path_factory):
    return Direct(*request.param, tmp_path_factory.mktemp("mujoco_direct"))


@pytest.fixture(scope="module")
def twin_direct(tmp_path_factory):
    """The floating arm built with the MuJoCo kernel twins: an unloaded
    MuJoCo-coordinate call runs the twin of its kernel."""
    return Direct("signed_axis_arm", True, tmp_path_factory.mktemp("mujoco_direct_twins"), twins=True)


def test_model_matches_the_registered_robot(direct):
    check_model(direct)


def test_values_against_mujoco(direct):
    check_values(direct)


def test_steps_against_mujoco(direct):
    check_steps(direct)


def test_first_order_against_differences_of_mujoco(direct):
    check_first_order(direct)


def test_second_order_against_second_differences_of_mujoco(direct):
    check_second_order(direct)


def test_force_configuration_block_against_second_differences_of_mujoco(direct):
    check_force_configuration_block(direct)


def check_twins_serve_the_unloaded_calls(direct):
    """The library holds the twins of the two second-order kernels, and the
    unloaded MuJoCo-coordinate call is not the host composition: the two paths
    agree to rounding but are different computations."""
    h = direct.h
    assert h._runner.has_idsva_so_mujoco and h._runner.has_fdsva_so_mujoco
    zero = np.zeros_like(direct.case.xfrc)
    twin = h.fdsva_so(direct.qpos, direct.qvel, direct.qfrc, gravity=GRAVITY, _convention="mujoco")
    host = h.fdsva_so(direct.qpos, direct.qvel, direct.qfrc, gravity=GRAVITY, f_ext=zero, _convention="mujoco")
    for a, b in zip(twin, host):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * max(1.0, np.max(np.abs(b))))
    # the twin returns the same bits at every block size
    try:
        for threads in (1, 32, 128):
            h.set_threads_per_block(threads)
            again = h.fdsva_so(direct.qpos, direct.qvel, direct.qfrc, gravity=GRAVITY, _convention="mujoco")
            for a, b in zip(again, twin):
                np.testing.assert_array_equal(a, b, err_msg=f"{threads} threads")
    finally:
        h.set_threads_per_block(0)


def test_kernel_twins_values_and_steps_against_mujoco(twin_direct):
    check_values(twin_direct)
    check_steps(twin_direct)


def test_kernel_twins_first_order_against_differences_of_mujoco(twin_direct):
    check_first_order(twin_direct)


def test_kernel_twins_second_order_against_second_differences_of_mujoco(twin_direct):
    """The four ``idsva_so`` blocks, the first three ``fdsva_so`` blocks and the
    step Hessian of the twin path (the "no load" pass) against MuJoCo."""
    check_twins_serve_the_unloaded_calls(twin_direct)
    check_second_order(twin_direct)


def test_kernel_twin_force_configuration_block_against_second_differences_of_mujoco(twin_direct):
    """The last ``fdsva_so`` block of the kernel twin, numpy, jax and torch, as
    [output, force, configuration]."""
    check_force_configuration_block(twin_direct)
    check_force_configuration_block_on_the_frameworks(twin_direct)
