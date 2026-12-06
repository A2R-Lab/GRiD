"""A scalar joint after a ball joint owns a velocity slot, not a body ID."""
import contextlib
import io
from pathlib import Path

import pytest

from grid_codegen import GRiDCodeGenerator
from URDFParser import URDFParser


def mixed_skew_path(tmp_path):
    source = Path(__file__).parents[1] / "external/URDFParser/tests/fixtures/mixed_spherical_arm.urdf"
    path = tmp_path / "mixed_skew.urdf"
    path.write_text(source.read_text().replace('<axis xyz="1 0 0"/>', '<axis xyz="1 2 3"/>'))
    return path


@pytest.mark.parametrize("runtime", [False, True])
def test_mixed_spherical_skew_aba_uses_dense_axis_and_velocity_slot(tmp_path, runtime):
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(str(mixed_skew_path(tmp_path)))
        assert robot.get_joint_index_v(2) == 4
        assert not robot.S_is_cardinal_by_id(2)
        cg = GRiDCodeGenerator(robot, runtime_armature=runtime,
                              armature=[.1, 0, 0, 0, .4])
        cg.gen_aba_inner()
    code = cg.code_str
    assert "mxS_general_peq_scaled<T>" in code
    assert "S_skew[r] * s_qdd[4]" in code
    assert "s_tau[4]" in code
    assert cg._armature_term_cpp(4) in code
    assert "None" not in code


FIRST_ORDER = ["inverse_dynamics", "forward_dynamics", "inverse_dynamics_gradient", "forward_dynamics_gradient"]


def _generate(tmp_path, algorithms):
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(str(mixed_skew_path(tmp_path)))
        out = tmp_path / "grid.cuh"
        GRiDCodeGenerator(robot).gen_all_code(algorithm_list=list(algorithms), output_path=str(out))
    return out.read_text()


@pytest.mark.parametrize("algorithms", [["inverse_dynamics"], ["forward_dynamics"], ["aba"], FIRST_ORDER],
                         ids=["inverse_dynamics", "forward_dynamics", "aba", "first_order"])
def test_mixed_spherical_skew_generates_without_second_order_metadata(tmp_path, monkeypatch, algorithms):
    """A header that holds no second-order kernel is generated end to end: the
    arena sizes read column counts, never the unit-axis tables of the world-frame
    second-order inner, which a skew axis does not have."""
    from grid_codegen.algorithms import _idsva_so

    def refuse(robot):
        raise AssertionError("second-order unit-axis metadata was evaluated")

    monkeypatch.setattr(_idsva_so, "_idsva_so_floating_velocity_metadata", refuse)
    code = _generate(tmp_path, algorithms)
    assert "inverse_dynamics_inner" in code or "aba_inner" in code
    assert "idsva_so_world_frame_inner" not in code
    if "inverse_dynamics" in algorithms:
        # the skew joint projects its whole axis into velocity slot 4
        assert "s_c[4] = (static_cast<T>(0.2672612419124244)) * s_vaf[" in code


@pytest.mark.parametrize("algorithm", ["idsva_so_body_frame", "idsva_so_world_frame", "fdsva_so"])
def test_mixed_spherical_skew_refuses_second_order_by_name(tmp_path, algorithm):
    """Second order on this layout needs one signed unit row per joint axis. It is
    refused when it is requested, and the message names the algorithm."""
    with pytest.raises(NotImplementedError, match="idsva_so_world_frame") as error:
        _generate(tmp_path, ["inverse_dynamics", algorithm])
    assert algorithm in str(error.value)
    assert "skew axis" in str(error.value)
