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
