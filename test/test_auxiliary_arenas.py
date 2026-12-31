"""CPU controls for independently requested geometry and single-operation builds."""
import re
from pathlib import Path

import pytest

from grid_codegen.algorithms._collision import build_self_cc_ranges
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


@pytest.mark.parametrize("feature", ["collision", "targets"])
def test_geometry_without_ee(tmp_path, floating_robot, feature):
    anchors = [1, 4]
    options = ({"collision_spec": dict(anchor=anchors, radius=[.02, .03], offset=[.01]*6,
                                       self_cc_ranges=build_self_cc_ranges(floating_robot, anchors))}
               if feature == "collision" else
               {"multi_target_batch": [dict(anchor_jid=i, offset=[.01]*3) for i in anchors]})
    header = _emit(tmp_path, floating_robot, ["forward_dynamics"], **options)
    for symbol in ("load_update_XmatsHom_helpers", "multi_target_position_device",
                   "multi_target_position_gradient_device"):
        assert re.search(r"^\s*void " + symbol + r"\(", header, re.M), symbol
    assert not re.search(r"^\s*void end_effector_pose_kernel\(", header, re.M)


@pytest.mark.parametrize("algorithm", [
    "end_effector_pose_gradient", "com", "ccrba", "energy",
    "cmm_time_variation", "dccrba", "osc_inertia", "end_effector_pose",
])
def test_kinematics_only_allocations(tmp_path, floating_robot, algorithm):
    # A second algorithm must not accidentally provide the missing buffer.
    header = _emit(tmp_path, floating_robot, [algorithm])
    constants = dict(re.findall(r"const int (GRID_\w+) = ([01]);", header))
    guards = re.findall(r"if \(needs_dynamics \|\| \(needs_kinematics && \(([^\n]+?)\)\)\) \{", header)
    assert len(guards) == 4  # release, two constructors, pool size
    for guard in guards:
        terms = re.sub(r"/\*.*?\*/", "", guard).split("||")
        values = [constants.get(t.strip(), t.strip()) for t in terms]
        assert set(values) <= {"0", "1"}
        assert ("1" in values) == (algorithm != "end_effector_pose"), algorithm
    # A compressed q/qd copy requires both sides of the transfer and pool space.
    compressed = algorithm in {"ccrba", "energy", "cmm_time_variation"}
    assert ("hd_data->d_q_qd,hd_data->h_q_qd," in header) == compressed
    inputs = re.findall(r"if \((needs_dynamics[^\n]*)\) \{\n[^\n]*(?:hd_data->d_q_qd\b|grid_pool_align\(2\*NUM_JOINTS\*size_t\(NUM_TIMESTEPS\)\*)", header)
    assert inputs == ["needs_dynamics || needs_kinematics" if compressed else "needs_dynamics"] * 4


@pytest.mark.parametrize("name", ["iiwa14", "fr3"])
def test_a_gated_second_order_build_reserves_its_inner_scratch(tmp_path, name):
    """fdsva_so runs idsva_so inside: on small fixed arms that scratch is the larger of the two."""
    path = Path(__file__).resolve().parents[1] / f"grid_assets/robots/{name}.urdf"
    header = _emit(tmp_path, parse_from_source(str(path), floating_base=False), ["fdsva_so"], emit_alloc_gating=True)
    union = header.split("size_t GRID_SO_WORKSPACE_BYTES_PER_TIMESTEP() {", 1)[1].split("return _m;", 1)[0]
    terms = [(condition.split(" || "), int(n)) for condition, n in
             re.findall(r"#if ([^\n]+)\n\s+_t = sizeof\(T\) \* static_cast<size_t>\((\d+)\);", union)]
    inner = max(n for gates, n in terms if "GRID_ALLOC_IDSVA_SO" in gates)
    assert max(n for gates, n in terms if "GRID_ALLOC_FDSVA_SO" in gates) >= inner > 0
