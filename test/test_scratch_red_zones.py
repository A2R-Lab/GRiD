"""Run generated writes on a CPU. This checks bounds, not races, reads or numerical values."""
import os
from pathlib import Path
import re
import signal
import subprocess

import pytest

from grid_assets import robot_urdf
from grid_rbd import warm_robot
from grid_rbd._compile import generate_grid_cuh

ROOT = Path(__file__).resolve().parents[1]
STUB = ROOT / "test/scratch"


def instrument(header):
    # Keep the launch geometry, byte count and kernel arguments from the actual call.
    header = re.sub(r"//[^\n]*", "", header)
    header = re.sub(r"/\*.*?\*/", "", header, flags=re.S)
    # Some model constants span almost a megabyte. Scan only launch lines
    # for template argument lists and fail if any call was missed.
    launch = re.compile(r"(\w+(?:<[^;{}]*?>)?)<<<([^;]+?)>>>\(")
    assert "<<<" in header
    header = "".join(launch.sub(r"for (emu::Run block(\2); block.next();) \1(", line)
                     if "<<<" in line else line for line in header.splitlines(True))
    assert "<<<" not in header
    header = re.sub(r"extern __shared__ (?:__align__\(\d+\) )?([\w ]+?) (\w+)\[\];",
                    r"\1 *\2 = reinterpret_cast<\1 *>(emu::dyn);", header)
    header = header.replace("size_t s_arena_offset =", "emu::Off s_arena_offset =")
    header = header.replace("grid_arena_ptr<", "emu_arena_ptr<")
    header, bands = re.subn(
        r"(size_t GRID_(?:GRAD_WORKSPACE|SO_WORKSPACE|FDSVA_SO_SPILL)_BYTES_PER_TIMESTEP\(\) \{ return [^;]+);",
        r"\1 + emu::pad;", header)
    assert bands == 3 and "emu::Off" in header and "emu_arena_ptr" in header
    return header


def inventory(header, floating=False):
    """Use the actual signatures. An unknown parameter or missed wrapper fails the test."""
    pattern = (r"\n\s*template <([^\n]*)>\n\s*__host__\s+(?:inline )?void (\w+)"
               r"\(([^)]*)\)\s*\{[^{}]*_errors_before =")
    wrappers = re.findall(pattern, header)
    assert len(wrappers) == header.count("_errors_before =") >= 120
    types = dict(T="T", KIND="GRID_DATA_ALL", IT="IntegratorType::RK4", RESOURCE_TIER="1",
                 USE_QDD_FLAG="false", USE_COMPRESSED_MEM="false", USE_QDD_MINV_FLAG="false",
                 MUJOCO_OUTPUT="false")
    for template, name, args in wrappers:
        timing = name.endswith("_single_timing")
        values = dict(hd_data="d", d_robotModel="model", d_f_ext="nullptr", gravity="T(-9.81)",
                      dt="T(0.01)", num_timesteps="2", block_dimms="dim3(1)" if timing else "dim3(2)",
                      thread_dimms="dim3(1)", streams="streams")

        def render(parameters, mapping, optional=False):
            return ", ".join(mapping[p.split("=")[0].split()[-1].lstrip("*")]
                             for p in re.split(r",(?![^<>]*>)", parameters) if not optional or "=" not in p)

        transfers = "false" if name.endswith("_compute_only") else "true"
        tiers = "012" if "RESOURCE_TIER" in template else "1"
        # These three families explicitly reject MUJOCO_OUTPUT at compile time.
        unsupported = {"f_ext_gradient", "f_ext_gradient_dq", "inverse_dynamics_regressor_gradient"}
        both = (floating and "MUJOCO_OUTPUT" in template and not timing
                and name.removesuffix("_compute_only") not in unsupported)
        for tier in tiers:
            for mj in (("false", "true") if both else ("false",)):
                params = dict(types, RESOURCE_TIER=tier, MUJOCO_OUTPUT=mj)
                if mj == "true":
                    params.update(IT="IntegratorType::EULER", USE_QDD_FLAG="true")
                call = f"{name}<{render(template, params)}>({render(args, values, True)})"
                yield f'exercise("{name}/{tier}/{mj}", {transfers}, [&] {{ {call}; }});\n'



def run_header(header, tmp_path, dtype, exhaustive=True, floating=False):
    (tmp_path / "inventory.inc").write_text("".join(inventory(header, floating)) if exhaustive else "")
    if "#define GRID_HAS_CONTACT_FRAMES" in header:
        wrapper = (ROOT / "bindings/grid_rbd/wrapper_template.cu").read_text()
        start = wrapper.index("__device__ __noinline__ void grid_rbd_contact_fext_state")
        end = wrapper.index('extern "C" int grid_rbd_contact_fext(', start)
        header += "\nusing T = SCALAR;\n" + wrapper[start:end]
    (tmp_path / "grid.cuh").write_text(instrument(header))
    scalar = "double" if dtype == "float64" else "float"
    exe = tmp_path / "run"
    subprocess.run(["g++", "-std=c++17", "-pthread", "-DGRID_GPUERRCHK_NO_EXIT",
                    "-DSCALAR=" + scalar, "-I", STUB, "-I", tmp_path, "-I", ROOT / "external/GLASS",
                    "-I", ROOT / "external/GLASS/src", STUB / "run.cpp", "-o", exe], check=True)
    subprocess.run([exe], cwd=tmp_path, check=True, timeout=90,
                   env=dict(os.environ, GRID_WORKSPACE_TIMESTEP_SLOTS="3"))


@pytest.mark.parametrize("robot,dtype,options", [
    ("iiwa14", "float32", {}),
    ("go2", "float64", {}),  # fixed base selects the body-frame cold-block spill
    ("go2", "float64", {"runtime_transform": True}),
    ("go2", "float64", {"floating_base": True}),
    ("go2", "float64", {"floating_base": True, "target": 35232}),  # world-frame cold spill
    ("fr3", "float64", {"enable_tool": True}),
    ("iiwa14", "float32", {"contact_frames": ["iiwa_joint_ee"]}),
])
def test_generated_writes(robot, dtype, options, tmp_path, monkeypatch):
    options = options.copy()
    exhaustive = robot == "iiwa14" and not options or options == {"floating_base": True}
    if "target" in options:
        monkeypatch.setenv("GRID_CUDA_TARGET_SHARED_MEM_BYTES", str(options.pop("target")))
    urdf = robot_urdf(robot)
    plan = warm_robot(robot, str(urdf), plan_only="options", dtype=dtype, cuda_arch=120, **options)
    path = tmp_path / "grid.cuh"
    generate_grid_cuh(urdf, plan["code_options"], path)
    run_header(path.read_text(), tmp_path, dtype, exhaustive, options.get("floating_base", False))


def test_detector_rejects_one_byte_writes(tmp_path):
    """Use real block setup and teardown, including first and last workspace pads."""
    exe = tmp_path / "corrupt"
    subprocess.run(["g++", "-std=c++17", "-I", STUB, STUB / "corrupt.cpp", "-o", exe], check=True)
    for i, region in enumerate(["scratch gap", "dynamic reservation", "allocation tail",
                                "foreign workspace slot", *["workspace band"] * 3]):
        result = subprocess.run([exe, str(i)], cwd=tmp_path, capture_output=True, text=True, timeout=10)
        assert result.returncode == -signal.SIGABRT, (region, result)
        assert result.stderr.strip() == f"launch 1 wrote 1 bytes into {region}"
