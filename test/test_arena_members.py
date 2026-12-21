"""Compare the emitted carve, byte query and release without using emitter records."""
import re

import pytest

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from URDFParser import URDFParser


def _emit(tmp_path, name, algorithms, gated):
    robot = URDFParser().parse(str(robot_urdf(name)), floating_base=name == "go2")
    gen = GRiDCodeGenerator(robot)
    path = tmp_path / "grid.cuh"
    gen.gen_all_code(algorithm_list=algorithms, output_path=str(path), emit_alloc_gating=gated)
    return path.read_text(), gen


def _function(text, start):
    return text.split("    " + start, 1)[1].split("\n    }", 1)[0]


@pytest.mark.parametrize("gated", [False, True])
def test_queries_follow_every_device_carve(tmp_path, gated):
    text, _ = _emit(tmp_path, "iiwa14", ["forward_dynamics_armature_gradient"], gated)
    query = _function(text, "size_t gridData_device_bytes(")
    counts = re.findall(r"_total \+= grid_pool_align\((.*)\);", query)
    release = _function(text, "cudaError_t release_gridData_members(")
    freed = re.findall(r"grid_cleanup_device_free\(hd_data->pool, hd_data->(\w+),", release)
    for start in ("gridData", "int NUM_TIMESTEPS"):
        init = _function(text, "cudaError_t init_gridData_checked(" + start)
        carved = re.findall(r"grid_device_alloc\(_pool, \(void\*\*\)&hd_data->(\w+), (.+?)\)\); if", init)
        assert [size for member, size in carved] == counts
        assert [member for member, size in carved] == freed
        assert freed[-2:] == ["d_dqdd_da", "d_workspace"]
    armature = "#if !defined(GRID_ALLOC_GATE) || GRID_ALLOC_FORWARD_DYNAMICS_ARMATURE_GRADIENT"
    guard = query.split(armature, 1)[1].split("#endif", 1)[0]
    assert "NUM_ARMATURE_PARAMS ?" in guard and "_ws_per_ts" not in guard
