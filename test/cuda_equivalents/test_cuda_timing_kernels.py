"""Every timing wrapper returns what its batched wrapper returns, for both values of MUJOCO_OUTPUT.

A ``_single_timing`` kernel repeats one evaluation; with one repetition, on an
input whose first entries are zero (repetition 0 writes a zero there), it
computes on the numbers the batched kernel gets. Up to 0.7.7 six timing kernels
converted their MuJoCo inputs ahead of the repetition loop, where the reload at
the top of each repetition undoes it, and returned neither convention: the
end-effector pose and its gradient, their run-time forms, ``integrator_gradient``
and ``integrator_with_gradient``.

Compared here, in double precision at ``TIER_MINIMAL``, on a fixed base
(iiwa14), a floating base (go2) and a floating base with a mimic joint (fr3):
those six and every other timing wrapper that accepts the flag on go2. A row is
compiled with ``true`` only where the timing kernel accepts it; which rows that
must be is frozen below, so a kernel that began to refuse the flag would be
missed here and is named instead. The text of the kernels is checked without a
GPU by test/test_timing_kernel_conventions.py.

    pytest test/cuda_equivalents/test_cuda_timing_kernels.py -v
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from grid_codegen.nvcc_flags import kernel_flags
from grid_codegen.workspace_rules import _close
from test.cuda_equivalents.command_cache import cached_nvcc_run

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
_RUNNER = _HERE / "cuda_timing_kernel_runner.cu"
_FRAMES = ["frame_jacobian", "frame_jacobian_dot", "osc_inertia", "frame_velocity", "frame_acceleration",
           "frame_velocity_gradient", "frame_acceleration_gradient", "end_effector_pose_runtime",
           "end_effector_pose_gradient_runtime"]
_NV3 = "NUM_VEL*NUM_VEL*NUM_VEL"
# wrapper: (device buffer, entries, template arguments before KIND, arguments before the count)
_ROWS = {
    "end_effector_pose": ("d->d_end_effector_pose", "6*NUM_EES", "X(false,)", "NO"),
    "end_effector_pose_gradient": ("d->d_end_effector_pose_gradient", "6*NUM_VEL*NUM_EES", "X(false,)", "NO"),
    "end_effector_pose_runtime": ("d->d_eePose", "6", "X(false,)", "NO"),
    "end_effector_pose_gradient_runtime": ("d->d_eePoseGrad", "6*NUM_VEL", "X(false,)", "NO"),
    "integrator_gradient": ("d->d_dAB", "6*NUM_VEL*NUM_VEL", "X(IntegratorType::EULER,)", "X(none,T(-9.81),T(.01),)"),
    "integrator_with_gradient": ("d->d_dAB", "6*NUM_VEL*NUM_VEL", "X(IntegratorType::EULER,)", "X(none,T(-9.81),T(.01),)"),
    "com": ("d->d_com", "3+3*NUM_VEL", "X(false,)", "NO"),
    "ccrba": ("d->d_ccrba", "6*NUM_VEL+6", "X(false,)", "NO"),
    "cmm_time_variation": ("d->d_cmm_time_variation", "6*NUM_VEL", "X(false,)", "NO"),
    "energy": ("d->d_energy", "3", "X(false,)", "X(T(-9.81),)"),
    "idsva_so": ("d->d_idsva_so", "4*" + _NV3, "NO", "X(none,T(-9.81),)"),
    "fdsva_so": ("d->d_df2", "4*" + _NV3, "NO", "X(none,T(-9.81),)"),
    "inverse_dynamics_gradient": ("d->d_dc_du", "2*NUM_VEL*NUM_VEL", "X(true,false,)", "X(none,T(-9.81),)"),
    "forward_dynamics_gradient": ("d->d_df_du", "2*NUM_VEL*NUM_VEL", "X(false,)", "X(none,T(-9.81),)"),
}
_SIX = ["end_effector_pose", "end_effector_pose_gradient", "end_effector_pose_runtime",
        "end_effector_pose_gradient_runtime", "integrator_gradient", "integrator_with_gradient"]
_CENTROIDAL = ["com", "ccrba", "cmm_time_variation", "energy"]
# The wrappers whose timing kernel accepts MUJOCO_OUTPUT=true, frozen. On a fixed base the flag is
# accepted everywhere and changes nothing. With a mimic joint the gradients have no MuJoCo form.
_ACCEPTING = {
    "iiwa14": sorted(_ROWS),
    "go2": sorted(_ROWS),
    "fr3": sorted(_SIX + _CENTROIDAL),
}
_TOLERANCE = 1e-12   # relative to the largest entry


def _arch() -> str:
    from grid_codegen.cuda_env import detect_cuda_arch
    return detect_cuda_arch(os.environ.get("GRID_CUDA_ARCH"))


def _header(build_dir: Path, robot: str, floating: bool) -> str:
    from URDFParser import URDFParser
    from grid_assets import robot_urdf
    from grid_codegen import GRiDCodeGenerator
    path = build_dir / "grid.cuh"
    with contextlib.redirect_stdout(io.StringIO()):
        model = URDFParser().parse(str(robot_urdf(robot)), floating_base=floating)
        GRiDCodeGenerator(model, dtype="float64").gen_all_code(
            output_path=str(path), include_homogenous_transforms=True,
            algorithm_list=["all", *_FRAMES], enable_mujoco_kernels=True)
    return path.read_text()


def _timing_kernels_accepting(text: str) -> set[str]:
    """Wrapper names whose timing kernel declares MUJOCO_OUTPUT and does not refuse it."""
    names = set()
    for match in re.finditer(r"template\s*<([^\n]*)>\s*__global__\s*(?:__\w+__\([^\n]*\)\s*)*void\s+(\w+)_kernel_single_timing\w*\s*\(", text):
        opened = text.index("{", _close(text, match.end() - 1, "()"))
        body = text[opened:_close(text, opened)]
        if "MUJOCO_OUTPUT" in match[1] and "static_assert(!MUJOCO_OUTPUT" not in body:
            names.add(re.sub(r"_(?:world|body)_frame$", "", match[2]))
    return names


@pytest.mark.cuda_equivalence
@pytest.mark.parametrize("robot, floating", [
    ("iiwa14", False),
    pytest.param("go2", True, marks=pytest.mark.floating_base),
    pytest.param("fr3", True, marks=pytest.mark.floating_base),
], ids=["iiwa14-fixed", "go2-floating", "fr3-floating-mimic"])
def test_timing_wrappers_return_what_the_batched_wrappers_return(tmp_path, robot, floating):
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).exists():
        pytest.skip("nvcc not found")
    text = _header(tmp_path, robot, floating)
    hosts = {name for name in _ROWS if re.search(r"\bvoid " + name + r"_single_timing\(", text)}
    assert hosts == set(_ROWS), f"{robot}: the header lacks the timing wrappers {sorted(set(_ROWS) - hosts)}"
    accepting = sorted(set(_ROWS) & _timing_kernels_accepting(text)) if floating else sorted(_ROWS)
    assert accepting == _ACCEPTING[robot], (
        f"{robot}: the timing kernels that accept MUJOCO_OUTPUT=true are not the frozen list: "
        f"no longer accepting {sorted(set(_ACCEPTING[robot]) - set(accepting))}, new {sorted(set(accepting) - set(_ACCEPTING[robot]))}")
    wanted = [(name, flag) for name in sorted(_ROWS) for flag in ("false", "true") if flag == "false" or name in accepting]
    (tmp_path / "rows.inc").write_text("".join(
        f"    CMP({name}, {_ROWS[name][0]}, {_ROWS[name][1]}, {_ROWS[name][2]}, {_ROWS[name][3]}, {flag})\n" for name, flag in wanted))
    shutil.copyfile(_RUNNER, tmp_path / "runner.cu")
    exe = tmp_path / "runner.exe"
    cmd = [nvcc, *kernel_flags(), "-arch", f"sm_{_arch()}", "-Xlinker", "--wrap=__cudaLaunchKernel",
           "-DGRID_GPUERRCHK_NO_EXIT", "-DGRID_DEFAULT_RESOURCE_TIER=TIER_MINIMAL", *(["-DFLOATING_BASE"] if floating else []),
           "-diag-suppress", "177", "-diag-suppress", "174",
           f"-I{tmp_path}", f"-I{_ROOT / 'external' / 'GLASS'}", f"-I{_ROOT / 'external' / 'GLASS' / 'include'}",
           f"-I{_ROOT / 'grid_codegen' / 'collision'}", "-o", str(exe), str(tmp_path / "runner.cu")]
    built = cached_nvcc_run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert built.returncode == 0, f"the runner did not compile:\n{' '.join(cmd)}\n{built.stderr[-4000:]}"
    ran = subprocess.run([str(exe)], capture_output=True, text=True, timeout=600)
    rows = re.findall(r"^ROW (\w+) (true|false) entries (\d+) difference (\S+) largest (\S+)$", ran.stdout, re.M)
    print(ran.stdout)
    assert ran.returncode == 0 and "ERROR" not in ran.stdout, f"the runner failed:\n{ran.stdout[-3000:]}\n{ran.stderr[-2000:]}"
    assert [(name, flag) for name, flag, *_ in rows] == wanted, "the runner did not report every row"
    wrong = []
    for name, flag, entries, difference, largest in rows:
        difference, largest = float(difference), float(largest)
        assert largest > 0 and largest == largest, f"{robot} {name} MUJOCO_OUTPUT={flag}: the batched wrapper returned nothing to compare"
        if not difference <= _TOLERANCE * largest:
            wrong.append(f"{name} MUJOCO_OUTPUT={flag}: difference {difference:.3e} with largest entry {largest:.3e}")
    assert not wrong, f"{robot}: timing wrappers that do not return what the batched wrapper returns:\n  " + "\n  ".join(wrong)
