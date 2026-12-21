"""CPU controls for independently requested geometry and single-operation builds."""
import re
from pathlib import Path

import pytest

from test.cuda_equivalents.model_codegen import generator_for, parse_from_source


@pytest.fixture(scope="module")
def floating_robot():
    path = Path(__file__).resolve().parents[1] / "grid_assets/robots/go2.urdf"
    return parse_from_source(str(path), floating_base=True)


def _emit(directory, robot, algorithms, **options):
    header = directory / "grid.cuh"
    generator_for(robot, FILE_NAMESPACE="grid").gen_all_code(
        algorithm_list=algorithms, output_path=str(header), **options)
    return header.read_text()


@pytest.fixture(scope="module")
def gated_header(tmp_path_factory, floating_robot):
    return _emit(tmp_path_factory.mktemp("gated"), floating_robot,
                 ["end_effector_pose", "crba", "coriolis_matrix", "forward_dynamics_gradient"],
                 emit_alloc_gating=True, multi_target_batch=[dict(anchor_jid=1, offset=[0.]*3)])


@pytest.mark.parametrize("key", ["CRBA", "CORIOLIS_MATRIX", "FORWARD_DYNAMICS_GRADIENT",
                                 "FORWARD_DYNAMICS_GRADIENT_MJX", "MULTI_TARGET_POSITION",
                                 "MULTI_TARGET_POSITION_GRADIENT"])
def test_single_operation_spill(gated_header, floating_robot, key):
    nv = floating_robot.get_num_vel()
    if key.startswith("MULTI_TARGET"):
        need = int(re.search(key + r"_DEVICE_INLINE_WORKSPACE_BYTES\(\).*?sizeof\(T\) \* static_cast<size_t>\((\d+)\)",
                             gated_header)[1])
    else:
        need = (3 if key.startswith("FORWARD") else 1) * nv**2
    # The same gate controls release, both constructors, and pool sizing.
    gates = [line.split(" || ") for line in gated_header.splitlines()
             if line.strip().startswith("#if !defined(GRID_ALLOC_GATE) || GRID_ALLOC_MINV ||")]
    define = "GRID_ALLOC_" + key
    assert len(gates) == 4 and all(define in gate for gate in gates)
    union = gated_header.split("size_t GRID_SO_WORKSPACE_BYTES_PER_TIMESTEP() {", 1)[1].split("return _m;", 1)[0]
    terms = re.findall(r"#if ([^\n]+)\n\s+_t = sizeof\(T\) \* static_cast<size_t>\((\d+)\);", union)
    extent = max((int(n) for condition, n in terms if define in condition.split(" || ")), default=0)
    assert extent >= need > 0
