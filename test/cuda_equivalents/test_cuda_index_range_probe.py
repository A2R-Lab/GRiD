"""The end-effector index of the plant cost templates is checked by the compiler.

``EE`` is the second template argument of ``ee_pos_cost_kernel`` and of the
``ee_pos_cost`` device functions. Up to 0.7.7 it had no range check:
``ee_pos_cost_kernel<T, grid::TIER_LITE>`` compiled as end effector 1 and, on a
robot with one end effector, read past the pose. This module compiles the
instantiations: nothing is linked or run. A valid index compiles; an index the
header has no end effector for stops at a ``static_assert`` that names the
template and the valid range. On a robot with several end effectors a tier
written in the place of the index can still be a valid index: the check bounds
the index, it cannot tell what the caller meant.
test/test_plant_index_range_checks.py reads the checks of every indexed
template from the generated text.
"""
import contextlib
import io
import shutil
from pathlib import Path

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from grid_codegen.nvcc_flags import kernel_flags
from test.cuda_equivalents.command_cache import cached_nvcc_run
from test.cuda_equivalents.cuda_harness import _detect_cuda_arch

pytestmark = [pytest.mark.cuda_equivalence, pytest.mark.robot_smoke]
PROBE = Path(__file__).parent / "cuda_index_range_probe.cu"
# robot: floating base, end effectors
ROBOTS = {"iiwa14": (False, 1), "go2": (True, 4)}
# robot, what is instantiated, the index as written, the templates whose check must stop it (none: it compiles)
CASES = [
    ("iiwa14", "KERNEL", "0", ()),
    ("iiwa14", "KERNEL", "1", ("ee_pos_cost_kernel",)),
    ("iiwa14", "KERNEL", "grid::TIER_LITE", ("ee_pos_cost_kernel",)),
    ("iiwa14", "KERNEL", "-1", ("ee_pos_cost_kernel",)),
    ("iiwa14", "DEVICE", "0", ()),
    ("iiwa14", "DEVICE", "1", ("ee_pos_cost", "ee_pos_cost_gradient", "ee_pos_cost_hessian")),
    ("go2", "KERNEL", "3", ()),
    ("go2", "KERNEL", "4", ("ee_pos_cost_kernel",)),
    ("go2", "DEVICE", "3", ()),
    ("go2", "DEVICE", "4", ("ee_pos_cost", "ee_pos_cost_gradient", "ee_pos_cost_hessian")),
]


@pytest.fixture(scope="module")
def header(tmp_path_factory):
    made = {}

    def make(robot):
        if robot not in made:
            made[robot] = folder = tmp_path_factory.mktemp(robot)
            with contextlib.redirect_stdout(io.StringIO()):
                GRiDCodeGenerator(URDFParser().parse(str(robot_urdf(robot)), floating_base=ROBOTS[robot][0])).gen_all_code(
                    output_path=str(folder / "grid.cuh"), include_homogenous_transforms=True)
        return made[robot]
    return make


@pytest.mark.parametrize("robot, what, index, refused_by", CASES,
                         ids=[f"{r}-{w.lower()}-{i.replace('grid::', '')}" for r, w, i, _ in CASES])
def test_end_effector_index(header, robot, what, index, refused_by):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc was not found; install CUDA Toolkit to run CUDA tests.")
    folder = header(robot)
    name = f"probe_{what}_{index.replace('::', '_').replace('-', 'm')}"
    built = cached_nvcc_run([nvcc, *kernel_flags(), f"-arch=sm_{_detect_cuda_arch()}", f"-I{folder}",
                             f"-I{PROBE.parents[2] / 'external' / 'GLASS'}", f"-I{PROBE.parents[2] / 'external' / 'GLASS' / 'include'}",
                             f"-DPROBE_{what}", f"-DPROBE_EE={index}", "-c", str(PROBE), "-o", str(folder / f"{name}.o")],
                            cwd=folder, capture_output=True, text=True)
    messages = built.stdout + built.stderr
    count = ROBOTS[robot][1]
    valid = "0" if count == 1 else f"0 to {count - 1}"
    if not refused_by:
        assert built.returncode == 0, f"{robot}: a valid end-effector index {index} did not compile:\n{messages[-3000:]}"
        return
    assert built.returncode != 0, f"{robot}: end-effector index {index} compiled; the header has {count} end effector(s)"
    for template in refused_by:
        assert f"{template}: EE is the end-effector index, {valid} in this header." in messages, (
            f"{robot} index {index}: no range error from {template}:\n{messages[-3000:]}")
