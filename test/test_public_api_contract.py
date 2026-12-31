"""CPU checks for public names, convention dispatch, and CLI help."""
from types import SimpleNamespace

import pytest


def test_fd_fields_identify_the_actual_slab_axes():
    from grid_rbd import SecondOrderFD
    qq, vq, vv, uq = [object() for _ in range(4)]
    result = SecondOrderFD(qq, vq, vv, uq)
    assert result.d2qdd_dqdq is qq
    assert result.d2qdd_dvdq is vq
    assert result.d2qdd_dvdv is vv
    assert result.d2qdd_dudq is uq


@pytest.mark.parametrize("surface", ["numpy", "torch", "jax"])
def test_per_call_convention_is_validated(surface):
    if surface == "numpy":
        from grid_rbd import RobotHandle as cls
    elif surface == "torch":
        from grid_rbd.torch import TorchRobotHandle as cls
    else:
        from grid_rbd.jax import JaxRobotHandle as cls
    handle = SimpleNamespace(_output_convention="pinocchio")
    assert cls._resolve_convention(handle, None) == "pinocchio"
    assert cls._resolve_convention(handle, "mujoco") == "mujoco"
    with pytest.raises(ValueError, match="convention"):
        cls._resolve_convention(handle, "typo")


def test_error_help_includes_supported_options(capsys):
    from grid_codegen.cli import printUsage
    printUsage()
    help_text = capsys.readouterr().out
    for option in ("--plant", "--report-origins", "--report-sphere-overlap", "--warn-origin-rad"):
        assert option in help_text


def test_compiled_fp64_runner_gravity_defaults():
    import re
    core = pytest.importorskip("grid_rbd._core")
    runner = core.RunnerF64
    checked = set()
    for name in dir(runner):
        doc = getattr(runner, name).__doc__ or ""
        default = re.search(r"\bgravity:[^=,\n]+ = ([\d.eE+-]+)", doc)
        if default:
            checked.add(name)
            assert float(default.group(1)) == -9.81, name
    assert {"inverse_dynamics", "forward_dynamics"}.issubset(checked)


def test_slab_names_and_axes_with_distinct_configuration_and_velocity_widths():
    import numpy as np
    from grid_rbd import SecondOrderID, SecondOrderFD
    from grid_rbd._out_transform import shape_out_for

    raw = np.arange(2 * 4 * 3**3).reshape(2, -1)
    for key, result, fields in (
        ("idsva_so", SecondOrderID, ("d2tau_dqdq", "d2tau_dvdq", "d2tau_dvdv", "dM_dq")),
        ("fdsva_so", SecondOrderFD, ("d2qdd_dqdq", "d2qdd_dvdq", "d2qdd_dvdv", "d2qdd_dudq")),
    ):
        shaped = result(*shape_out_for(key, raw, nq=4, nv=3, nee=1, nb=1))
        assert shaped._fields == fields
        for i, field in enumerate(fields):
            block = getattr(shaped, field)
            assert block.shape == (2, 3, 3, 3)
            assert np.shares_memory(block, raw)
            assert block[1, 2, 0, 1] == raw[1, 27*i + 19]


def test_only_triangular_inverse_inertia_requests_an_identity():
    import numpy as np
    from grid_rbd._out_transform import shape_out_for

    calls = []
    def eye():
        calls.append(1)
        return np.eye(2)

    opts = dict(nq=2, nv=2, nee=1, nb=2, make_eye=eye)
    raw = np.array([[1., 2., 0., 3.]])
    shape_out_for("crba", raw, **opts)
    dense = shape_out_for("minv", raw, mjx=True, **opts)
    np.testing.assert_array_equal(dense, raw.reshape(1, 2, 2))
    assert not calls
    np.testing.assert_array_equal(shape_out_for("minv", raw, **opts), [[[1., 2.], [2., 3.]]])
    assert calls == [1]


def test_frameworks_keep_the_same_public_parameters_and_abi_coverage():
    import inspect
    from grid_codegen.abi_specs import ABI_SPECS
    from grid_rbd.jax import JaxRobotHandle
    from grid_rbd.torch import TorchRobotHandle

    def declared(cls):
        members = ((name, inspect.getattr_static(cls, name)) for name in dir(cls))
        return {name: inspect.signature(fn.fget if isinstance(fn, property) else fn)
                for name, fn in members if not name.startswith('_')
                and (isinstance(fn, property) or inspect.isfunction(fn))}

    jax, torch = declared(JaxRobotHandle), declared(TorchRobotHandle)
    assert torch.keys() - jax.keys() == {'capture'}
    assert not jax.keys() - torch.keys()
    for name in jax:
        assert jax[name].parameters == torch[name].parameters, name

    # These symbols are native composition helpers or plant-only kernels.
    internal = {
        'f_ext_contact', 'f_ext_gradient_dq', 'fk_batched',
        'integrator_world_wrench', 'world_wrench_gradient_point', 'world_wrench_hessian_point',
        'plant_com_cost', 'plant_ee_pos_cost', 'plant_momentum_cost',
        'plant_joint_position_barrier', 'plant_joint_torque_barrier',
        'plant_joint_velocity_barrier', 'plant_quadratic_input_cost', 'plant_quadratic_state_cost',
    }
    assert ABI_SPECS.keys() - jax.keys() == internal


@pytest.mark.parametrize('framework', ['jax', 'torch'])
def test_framework_outputs_keep_batch_axes_and_derivative_order(framework):
    import numpy as np
    from grid_rbd.jax import JaxRobotHandle
    from grid_rbd.torch import TorchRobotHandle

    cls = JaxRobotHandle if framework == 'jax' else TorchRobotHandle
    handle = SimpleNamespace(nq=4, nv=3, num_ees=1, nb=2)
    raw = np.arange(2*4*18).reshape(2, 4, 18)
    mass = cls._shape_out(handle, 'crba', raw[..., :9])
    assert mass.shape == (2, 4, 3, 3)
    for name in ('inverse_dynamics_gradient', 'forward_dynamics_gradient'):
        gradient = cls._shape_out(handle, name, raw)
        assert gradient.shape == (2, 4, 3, 6)
        for column in range(6):
            np.testing.assert_array_equal(gradient[..., column], raw[..., 3*column:3*column+3])
        with pytest.raises(ValueError):
            cls._shape_out(handle, name, raw[..., :-1])
