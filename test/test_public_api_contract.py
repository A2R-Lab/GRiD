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
