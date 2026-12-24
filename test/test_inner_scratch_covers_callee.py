"""A caller-carved scratch region must hold what the inner it is handed to writes.

CPU-only, on generated text. test_shared_arena_covers_carve.py proves each
launch size covers its carve; it cannot see a carve that is itself too small
for the callee, because the size and the carve agree on the wrong number.
Follower joints make that possible: they add bodies and no coordinates. The
native check with the sanitizer is
test/cuda_equivalents/test_cuda_mimic_scratch_bounds.py.
"""
import contextlib
import io
import re
from pathlib import Path

import pytest

from URDFParser import URDFParser
from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from grid_codegen.algorithms._centroidal import _id_bias_inner_temp_mem_size
from test.cuda_equivalents.mimic_scratch_model import scratch_last, write_follower_chain
from test.cuda_equivalents.polynomial_coupling_model import write_polynomial_chain

ALGORITHMS = ['inverse_dynamics', 'crba', 'aba', 'minv', 'forward_dynamics',
              'nonlinear_effects', 'generalized_gravity']


def _generate(name, directory):
    path = (write_follower_chain(directory) if name == 'follower_chain' else
            write_polynomial_chain(directory, 'linear') if name == 'linear_chain' else robot_urdf(name))
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(str(path), floating_base=False)
        generator = GRiDCodeGenerator(robot)
        generator.gen_all_code(algorithm_list=ALGORITHMS, emit_plant=True, enable_mujoco_kernels=False,
                               output_path=str(directory / 'grid.cuh'))
    return robot, generator, (directory / 'grid.cuh').read_text()


def _carved_scratch(header, function):
    """s_temp element counts of every arena carved inside the named function."""
    counts, current, lines = [], None, header.split('\n')
    for index, line in enumerate(lines):
        opened = re.match(r'\s*(?:__global__\s+|__device__\s+)?void (\w+)\(', line)
        if opened:
            current = opened.group(1)
        if current == function and '// GRID shared arena layout' in line:
            for region in lines[index + 1:]:
                entry = re.match(r'\s*//\s+\w+ (\w+)\[([^\]]*)\]', region)
                if not entry:
                    break
                if entry.group(1) == 's_temp':
                    counts.append(int(entry.group(2)))
    assert counts, f'{function} carves no s_temp; the emitter changed'
    return counts


@pytest.mark.parametrize('name', ['follower_chain', 'linear_chain', 'fr3'])
def test_mimic_scratch_regions_hold_the_callees_writes(tmp_path, name):
    robot, generator, header = _generate(name, tmp_path)
    bodies = robot.get_num_bodies()
    assert generator.robot_has_mimic_joints() and bodies > robot.get_num_vel()

    # inverse_dynamics_inner writes one spatial vector per body
    assert generator.gen_inverse_dynamics_inner_temp_mem_size() >= 6 * bodies
    assert _id_bias_inner_temp_mem_size(generator) >= generator.gen_inverse_dynamics_inner_temp_mem_size()
    for function in ('generalized_gravity_kernel', 'nonlinear_effects_kernel', 'generalized_gravity_device',
                     'nonlinear_effects_device', 'gravity_torque'):
        assert min(_carved_scratch(header, function)) >= 6 * bodies, function

    # the fixed-base mimic crba_inner keeps one composite inertia per body in its scratch
    assert generator.gen_crba_inner_temp_mem_size() >= 36 * bodies
    assert generator.gen_minv_inner_no_F_size() >= generator.gen_crba_inner_temp_mem_size()
    # the definition, not its entry in the interface index of the opening comment
    inner = re.search(r'void minv_inner\(.*?\n    \}\n', header[header.index('*/'):], re.S).group(0)
    assert 'crba_inner<T, true>(s_M_reduced, s_q, s_XImats, s_topology_helpers, s_temp, nullptr' in inner
    # s_F starts where the region handed to crba_inner ends
    assert int(re.search(r's_F = &s_temp\[(\d+)\]', inner).group(1)) >= 36 * bodies
    for function in ('minv_kernel', 'minv_device', 'forward_dynamics_kernel', 'forward_dynamics_device',
                     'aba_kernel', 'aba_device'):
        assert min(_carved_scratch(header, function)) >= 36 * bodies, function


def test_scratch_last_moves_every_scratch_carve_and_nothing_else(tmp_path):
    _, _, header = _generate('linear_chain', tmp_path)
    moved = scratch_last(header)
    assert moved != header and len(moved) == len(header)
    assert sorted(moved.splitlines()) == sorted(header.splitlines())
    for block in re.finditer(r'T \*s_temp = grid_arena_ptr<T>\(s_arena, s_arena_offset\);\n[^\n]*\n([^\n]*)\n', moved):
        assert 'grid_align_up(s_arena_offset, alignof(int))' not in block.group(1)


def test_go2_runtime_body_scratch_holds_forward_transforms(tmp_path):
    """The Lite tier used to spill only totals, leaving 5118 slots for 5184 values."""
    from grid_rbd import warm_robot
    from grid_rbd._compile import generate_grid_cuh
    path = robot_urdf("go2")
    options = warm_robot("go2", str(path), plan_only="options", dtype="float64",
                         floating_base=False, runtime_transform=True, cuda_arch=120)["code_options"]
    header = tmp_path / "grid.cuh"
    generate_grid_cuh(Path(path), options, header)
    text = header.read_text()
    bodies = int(re.search(r"const int NUM_BODIES = (\d+);", text)[1])
    # Xup is the twelfth 6x6 matrix per body. A whole-scratch spill instead
    # uses the global workspace and leaves only Xfixed in this shared slot.
    for kernel in ("idsva_so_body_frame_kernel", "idsva_so_body_frame_kernel_single_timing"):
        blocks = re.findall(r"void " + kernel + r"\(.*?\n        \}", text, re.S)
        assert blocks
        for block in blocks:
            sizes = _carved_scratch(block, kernel)
            placements = re.findall(r"idsva_so_body_frame_inner<T, (true|false),", block)
            assert len(placements) == len(sizes)
            for shared, size in zip(placements, sizes):
                if shared == "true":
                    assert size >= 12 * 36 * bodies
