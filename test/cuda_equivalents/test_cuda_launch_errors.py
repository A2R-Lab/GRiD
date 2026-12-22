"""A refused launch reaches the caller of the generated host wrappers.

A sync after a refused launch succeeds: nothing was queued. The wrappers record the
error (GRID_GPUERRCHK_NO_EXIT) or exit. The runtime also keeps the last error until it
is read, so recording it without reading it failed every later call. The batched FK launcher did neither, and did
not clamp the width, so the caller read whatever the output buffer already held.
"""
import contextlib
import io
import re
import subprocess
from pathlib import Path

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from grid_codegen.nvcc_flags import kernel_flags
from test.cuda_equivalents.cuda_harness import _detect_cuda_arch
from test.cuda_equivalents.executable_cache import cached_nvcc_executable

pytestmark = [pytest.mark.cuda_equivalence, pytest.mark.robot_smoke]


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    folder = tmp_path_factory.mktemp("launch_errors")
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(str(robot_urdf("iiwa14")))
        GRiDCodeGenerator(robot).gen_all_code(algorithm_list=["end_effector_pose"], output_path=str(folder / "grid.cuh"))

    def run(no_exit, *args):
        exe, _ = cached_nvcc_executable(
            [Path(__file__).with_name("cuda_launch_errors_runner.cu")],
            [*kernel_flags(), f"-arch=sm_{_detect_cuda_arch()}", *(["-DGRID_GPUERRCHK_NO_EXIT"] if no_exit else [])],
            exe_name="launch_errors" + ("_no_exit" if no_exit else ""), fallback_dir=folder, include_dirs=[folder],
            what="launch error runner")
        ran = subprocess.run([str(exe), *args], capture_output=True, text=True)
        return ran.returncode, ran.stdout, ran.stderr

    return run


def _rows(out, name):
    return [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(-?\d+)", line)) for line in out.splitlines() if line.startswith(name)]


def test_a_refused_launch_is_reported_once(runner):
    code, out, err = runner(True)
    assert code == 0, out + err
    before, refused, after = _rows(out, "ee ")[:3]
    assert before["recorded"] == before["consumed"] == 0
    assert refused["recorded"] != 0 and refused["sync"] == 0            # the sync alone hides it
    assert refused["still"] == refused["consumed"] == refused["recorded"]
    assert after["recorded"] == after["consumed"] == 0, "a consumed error came back on a healthy call"
    assert "ee_same=1" in out


def test_an_error_left_pending_by_other_code_is_not_taken_by_consume(runner):
    """The launch check cannot tell it from its own, so the next call reports it, once."""
    code, out, err = runner(True)
    assert code == 0, out + err
    (foreign,) = _rows(out, "foreign ")
    assert foreign["pending"] != 0 and foreign["taken"] == 0 and foreign["left"] == foreign["pending"]
    first, second = _rows(out, "ee ")[3:]
    assert first["consumed"] == foreign["pending"] and second["consumed"] == 0


def test_batched_fk_reports_a_refused_launch_and_clamps_a_wide_one(runner):
    code, out, err = runner(True)
    assert code == 0, out + err
    good, wide, refused, after = _rows(out, "fk ")
    assert good["recorded"] == good["poison"] == 0
    assert refused["poison"] == 1 and refused["sync"] == 0
    assert refused["recorded"] != 0, "a batched FK launch that never ran was not reported"
    assert after["recorded"] == after["consumed"] == after["poison"] == 0 and "fk_same=1" in out
    assert wide["threads"] == 5000 and wide["recorded"] == 0 and "fk_wide_same=1" in out


def test_batched_fk_exits_on_a_refused_launch_by_default(runner):
    code, out, err = runner(False, "fk_refused")
    assert code != 0 and "survived" not in out, out
    assert "GPUassert" in err
