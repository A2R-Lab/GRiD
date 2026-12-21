"""Exact, insufficient and failing arenas around marked caller memory.

``cuda_arena_pool_runner.cu`` builds Go2 arenas inside a caller slab with marked
regions on both sides. An exact slab must be fully used, a slab one unit short of
any buffer must be refused, and every guarded CUDA call and host allocation is
made to fail once. Both checked constructors, each arena kind and both precisions
run. The launched outputs must not depend on the slot count or the allocator.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from grid_codegen.nvcc_flags import kernel_flags
from grid_assets import robot_urdf
from test.cuda_equivalents.command_cache import cached_nvcc_run
from test.cuda_equivalents.cuda_harness import _detect_cuda_arch
from test.cuda_equivalents.model_codegen import generator_for, parse_from_source

RUNNER_SOURCE = Path(__file__).with_name("cuda_arena_pool_runner.cu")
ALGORITHMS = ["forward_dynamics_armature_gradient", "inverse_dynamics_regressor_gradient"]
# build name: (armature allocated, regressor gradient allocated, allocation gates)
BUILDS = {
    "ungated": (1, 1, []),
    "armature": (1, 0, ["GRID_ALLOC_GATE=1", "GRID_ALLOC_FORWARD_DYNAMICS_ARMATURE_GRADIENT=1"]),
    "regressor": (0, 1, ["GRID_ALLOC_GATE=1", "GRID_ALLOC_INVERSE_DYNAMICS_REGRESSOR_GRADIENT=1"]),
}


@pytest.mark.cuda_equivalence
@pytest.mark.parametrize("build", BUILDS)
def test_arena_stays_inside_its_pool(tmp_path, build):
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not on PATH")
    robot = parse_from_source(str(robot_urdf("go2")), floating_base=True)
    gen = generator_for(robot, FILE_NAMESPACE="grid")
    gen.gen_all_code(algorithm_list=ALGORITHMS, output_path=str(tmp_path / "grid.cuh"),
                     enable_mujoco_kernels=False, emit_alloc_gating=True)
    # The deepest tier must really use the scratch arena.
    assert gen.inverse_dynamics_regressor_gradient_spill_tier_3way[2] > 0
    assert gen.fd_spill_tier_3way[2] > 0
    runner = tmp_path / RUNNER_SOURCE.name
    shutil.copyfile(RUNNER_SOURCE, runner)
    armature, regressor, gates = BUILDS[build]
    exe = tmp_path / "arena_pool.exe"
    cmd = ["nvcc", *kernel_flags(), f"-arch=sm_{_detect_cuda_arch()}", "-I", str(tmp_path),
           f"-DWANT_ARMATURE={armature}", f"-DWANT_REGRESSOR={regressor}",
           *(f"-D{gate}" for gate in gates), "-o", str(exe), str(runner)]
    result = cached_nvcc_run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-4000:]
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0 and run.stdout.endswith("OK\n"), run.stdout[-3000:] + run.stderr[-3000:]
    # two precisions x two constructors x two slot counts x three arena kinds
    constructions = re.findall(r"^construct .* buffers=(\d+) cuda_calls=(\d+) host_allocs=(\d+)$", run.stdout, re.M)
    assert len(constructions) == 24
    assert all(int(b) >= 4 and int(c) > int(b) and int(h) >= 4 for b, c, h in constructions), constructions
    assert re.findall(r"^launch fp=(\d+) arenas=(\d+) ", run.stdout, re.M) == [("32", "12"), ("64", "12")]
