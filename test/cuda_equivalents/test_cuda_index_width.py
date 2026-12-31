"""The generated g1 index expressions give 64-bit results on the GPU at the batch where 32 bits stop being enough.

``test/test_index_width.py`` covers the same expressions on the host. Here the compiled kernel evaluates them,
so the check sees the arithmetic of the device compiler. No model array is allocated."""
import shutil
import subprocess

import pytest

from grid_assets import robot_urdf
from grid_codegen.build_options import DEFAULT_ALGORITHMS
from grid_codegen.nvcc_flags import kernel_flags
from test.cuda_equivalents.command_cache import cached_nvcc_run
from test.cuda_equivalents.cuda_harness import _detect_cuda_arch
from test.cuda_equivalents.model_codegen import generator_for, parse_from_source
from test.index_width import probe_source

pytestmark = pytest.mark.cuda_equivalence


@pytest.mark.parametrize("restored", [False, True], ids=["generated", "one_narrow_product"])
def test_g1_index_expressions_on_the_device(tmp_path, restored):
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not on PATH")
    header = tmp_path / "grid.cuh"
    model = parse_from_source(str(robot_urdf("g1")), floating_base=True)
    generator_for(model, DEBUG_MODE=False, NEED_PRINT_MAT=False, FILE_NAMESPACE="grid").gen_all_code(
        algorithm_list=list(DEFAULT_ALGORITHMS), include_homogenous_transforms=True, output_path=str(header))
    text = header.read_text()
    if restored:
        text = text.replace("d_d2AB[size_t(k)*771750", "d_d2AB[k*771750")
    source, order = probe_source(text)
    (tmp_path / "probe.cu").write_text(source)
    built = cached_nvcc_run(["nvcc", *kernel_flags(), f"-arch=sm_{_detect_cuda_arch()}",
                             str(tmp_path / "probe.cu"), "-o", str(tmp_path / "probe")],
                            cwd=tmp_path, text=True, capture_output=True)
    assert built.returncode == 0, built.stderr
    run = subprocess.run([str(tmp_path / "probe")], text=True, capture_output=True)
    assert run.returncode == 0, run.stdout + run.stderr
    rows = [line.split() for line in run.stdout.splitlines() if line.startswith("device ")]
    assert len(rows) == len(order) > 60
    wrong = [int(r[1]) for r in rows if r[5] != r[6] or r[7] != r[8]]
    assert [order[n][1][0].name for n in wrong] == (["d_d2AB"] if restored else [])
