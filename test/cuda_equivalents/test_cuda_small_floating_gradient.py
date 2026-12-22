"""First-order gradients of floating robots with very few bodies, at every resource tier.

A floating base has five more velocities than bodies, so a loop over bodies that is sized
by velocities reads past the body arrays. With one or two bodies that leaves the shared
arena at TIER_MINIMAL; larger robots only read their neighbour's scratch."""
from pathlib import Path
import subprocess

import numpy as np
import pytest
from RBDReference import RBDReference
from grid_codegen import GRiDCodeGenerator
from grid_codegen.nvcc_flags import kernel_flags
from test.cuda_equivalents.cuda_harness import _detect_cuda_arch
from test.cuda_equivalents.executable_cache import cached_nvcc_executable
from test.cuda_equivalents.free_body_contract import URDF
from test.cuda_equivalents.model_codegen import parse_from_source
from test.cuda_equivalents.sanitizer import clean_summary, sanitizer_command

pytestmark = [pytest.mark.cuda_equivalence, pytest.mark.floating_base, pytest.mark.robot_smoke]
STATES = 5
TWO_BODIES = """<robot name="two_bodies">
  <link name="base"><inertial><origin xyz="0.05 -0.02 0.03"/><mass value="3.1"/>
    <inertia ixx="0.21" iyy="0.34" izz="0.42" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="arm"><inertial><origin xyz="0.02 0.01 0.2"/><mass value="1.2"/>
    <inertia ixx="0.06" iyy="0.05" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/><origin xyz="0.1 0.2 0.3"/>
    <axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="50" velocity="10"/></joint>
</robot>"""


@pytest.fixture(scope="module", params=["one-body", "two-bodies"])
def built(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("small_floating")
    source = folder / "robot.urdf"
    source.write_text(URDF.read_text() if request.param == "one-body" else TWO_BODIES)
    robot = parse_from_source(str(source), floating_base=True)
    GRiDCodeGenerator(robot, dtype="float").gen_all_code(
        algorithm_list=["inverse_dynamics_gradient", "forward_dynamics_gradient"],
        enable_mujoco_kernels=False, output_path=str(folder / "grid.cuh"))
    exe, _ = cached_nvcc_executable(
        [Path(__file__).with_name("cuda_small_floating_gradient_runner.cu")],
        [*kernel_flags(), "-lineinfo", "-DTEST_SCALAR=float", "-arch=sm_" + _detect_cuda_arch()],
        exe_name="gradient", fallback_dir=folder, include_dirs=[folder], what="small floating gradient runner")
    nq, nv = robot.get_num_pos(), robot.get_num_vel()
    rng = np.random.default_rng(7)
    x = rng.uniform(-.6, .6, (STATES, 3 * nq)).astype(np.float32)
    x[:, 3:7] /= np.linalg.norm(x[:, 3:7], axis=1, keepdims=True)
    x.tofile(folder / "in.bin")
    ref, rows = RBDReference(robot), x.astype(float)
    split = lambda row: (row[:nq], row[nq:nq + nv], row[2 * nq:2 * nq + nv])
    expected = {"id": [ref.inverse_dynamics_gradient(*split(r)[:2], None) for r in rows],
                "fd": [np.hstack(ref.forward_dynamics_gradient(*split(r))) for r in rows]}
    return folder, exe, nv, {k: np.array(v) for k, v in expected.items()}


@pytest.mark.parametrize("tier", [0, 1, 2], ids=["shared", "lite", "minimal"])
@pytest.mark.parametrize("which", ["id", "fd"])
def test_gradient_matches_reference(built, which, tier):
    folder, exe, nv, expected = built
    first = None
    for tool, threads in ((None, 1), (None, 32), ("memcheck", 32)):
        out = folder / f"{which}-{tier}-{tool}-{threads}.bin"
        command = [*(sanitizer_command(tool) if tool else []), str(exe), str(out), which, str(tier), str(threads),
                   str(folder / "in.bin"), str(STATES)]
        ran = subprocess.run(command, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert tool is None or clean_summary(tool) in ran.stdout + ran.stderr, ran.stdout + ran.stderr
        got = np.fromfile(out, np.float32)
        first = got if first is None else first
        np.testing.assert_array_equal(got, first)
    got = first.reshape(STATES, 2 * nv, nv).transpose(0, 2, 1)
    np.testing.assert_allclose(got, expected[which], rtol=2e-4, atol=2e-5 * np.abs(expected[which]).max())
