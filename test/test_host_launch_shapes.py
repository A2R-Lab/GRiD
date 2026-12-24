"""Every generated host wrapper launches a grid its kernel can cover exactly once.

A kernel numbers its blocks blockIdx.x + blockIdx.y*gridDim.x, uses that number
as its workspace slot, and strides over the states by gridDim.x*gridDim.y. A
wrapper must therefore launch at most as many blocks as there are slots, count
them without wrapping, and never pass a z layer on. A _single_timing kernel
computes state 0 in every block with one output and one slot, so it takes one
block. The arithmetic of each wrapper is cut out of the generated header and run
on the host: no GPU, and shapes far too large to launch.
"""
import contextlib
import io
import re
import subprocess
from collections import Counter

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from grid_codegen.build_options import DEFAULT_ALGORITHMS

BATCH = 7
SLOTS = (1, 3, BATCH)
SHAPES = ((1, 1, 1), (2, 1, 1), (1, 2, 1), (3, 2, 1), (7, 1, 1), (4, 3, 1), (65536, 32768, 1),
          (65536, 65535, 1), (1, 1, 2), (3, 2, 2))
_HOST = re.compile(r"^\s*(?:__host__ )?void (\w+)\(gridData<T, KIND> \*hd_data,")
_LAUNCH = re.compile(r"<<<(\w+)\s*,")
_SHAPE_LINE = re.compile(r"\b(_shape|_grid_ws_n|_ws_grid|_batch_grid|block_dimms\.x) ?=")

STUB = r'''
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#define __host__
using std::min;
enum cudaError_t { cudaSuccess, cudaErrorInvalidConfiguration = 9 };
struct dim3 { unsigned x, y, z; dim3(unsigned a, unsigned b, unsigned c) : x(a), y(b), z(c) {} };
struct Data { int workspace_timestep_slots; };
static int errors = 0;
static cudaError_t memory_check = cudaSuccess;
#define gpuErrchk(e) { if ((e) != cudaSuccess) ++errors; }
static void launch(dim3 g) { if (memory_check != cudaSuccess) std::abort(); std::printf(" %u,%u,%u", g.x, g.y, g.z); }
'''


@pytest.fixture(scope="module", params=[("iiwa14", False), ("go2", True)], ids=["iiwa14", "go2"])
def header(request, tmp_path_factory):
    name, floating = request.param
    path = tmp_path_factory.mktemp("shapes") / "grid.cuh"
    with contextlib.redirect_stdout(io.StringIO()):
        robot = URDFParser().parse(str(robot_urdf(name)), floating_base=floating)
        GRiDCodeGenerator(robot, runtime_armature=True).gen_all_code(
            algorithm_list=[*DEFAULT_ALGORITHMS, "forward_dynamics_armature_gradient"],
            output_path=str(path))
    return path.read_text()


def _hosts(text):
    """(name, uses the workspace, shape lines) of each wrapper that launches a kernel."""
    lines, found = text.split("\n"), {}
    for start, line in enumerate(lines):
        match = _HOST.match(line)
        if not match:
            continue
        indent = len(line) - len(line.lstrip())
        end = next(i for i in range(start + 1, len(lines)) if lines[i].rstrip() == " " * indent + "}")
        body = [x for x in lines[start:end] if not x.lstrip().startswith("//")]
        launches = [x for x in body if "<<<" in x]
        if not launches:
            continue  # forwards block_dimms to the wrappers that do
        # The branches of a wrapper differ in the overload, not in the grid.
        grids = {_LAUNCH.search(x).group(1) for x in launches}
        assert len(grids) == 1, (match.group(1), grids)
        at = body.index(launches[0])
        # Exercise the generated refusal before any copy or launch. Substitute only
        # the device query and verify that it checks the bytes actually launched.
        first_use = next(i for i, x in enumerate(body) if "cudaMemcpy" in x or "<<<" in x)
        guards = [x for x in body[:first_use] if "grid_check_dynamic_shared_memory_bytes(" in x]
        assert len(guards) == 1, match.group(1)
        guard = guards[0]
        if match.group(1).startswith("end_effector_pose_hessian"):
            # The target limit has a more specific message and must also stop the call.
            assert any("GRID_CUDA_TARGET_SHARED_MEM_BYTES" in x and "return;" in x
                       for x in body[:body.index(guard)])
        check = re.search(r'grid_check_dynamic_shared_memory_bytes\("[^"]+", (.+?)\);', guard)
        assert check and all(check[1] == x.split("<<<")[1].split(">>>")[0].split(",", 2)[2].strip() for x in launches), match.group(1)
        kept = [x.strip() for x in body[:at] if _SHAPE_LINE.search(x)]
        kept.insert(1, guard.replace(check[0], "memory_check;"))
        found[match.group(1)] = (any("d_workspace" in x for x in launches),
                                 [*kept, f"launch({grids.pop()});"])
    return found


def _run(text, tmp_path):
    helpers = []
    for name in ("grid_check_launch_shape", "grid_check_single_block", "grid_fit_blocks"):
        match = re.search(r"^( *)__host__ inline \w+ " + name + r"\(.*?^\1}$", text, re.S | re.M)
        helpers += [match.group(0)] if match else []
    hosts = _hosts(text)
    source = [STUB, *helpers]
    source += [f"void {name}(Data *hd_data, const int num_timesteps, dim3 block_dimms) {{\n"
               "(void)hd_data; (void)num_timesteps;\n" + "\n".join(body) + "\n}"
               for name, (_, body) in hosts.items()]
    source.append("int main() {")
    for name in hosts:
        source.append(f'{{ Data d{{1}}; errors = 0; memory_check = cudaErrorInvalidConfiguration; '
                      f'{name}(&d, {BATCH}, dim3(1,1,1)); if (errors != 1) return 1; memory_check = cudaSuccess; }}')
        for slots in SLOTS:
            for shape in SHAPES:
                source.append(f'{{ Data d{{{slots}}}; errors = 0; std::printf("{name}"); '
                              f'{name}(&d, {BATCH}, dim3{shape}); std::printf(" e%d\\n", errors); }}')
    source.append("}")
    path, exe = tmp_path / "shapes.cpp", tmp_path / "shapes"
    path.write_text("\n".join(source))
    subprocess.run(["c++", "-std=c++17", str(path), "-o", str(exe)], check=True, capture_output=True, text=True)
    rows = iter(subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.splitlines())
    for name, (scratch, _) in hosts.items():
        for slots in SLOTS:
            for shape in SHAPES:
                got, *grids, errors = next(rows).split()
                assert got == name
                yield name, scratch, slots, shape, [tuple(map(int, g.split(","))) for g in grids], int(errors[1:])


def _writes(grid):
    """How often each state is written, from the block number and stride the kernels use."""
    count = Counter()
    for _, y, x in ((z, y, x) for z in range(grid[2]) for y in range(grid[1]) for x in range(grid[0])):
        count.update(range(x + y * grid[0], BATCH, grid[0] * grid[1]))
    return [count[k] for k in range(BATCH)]


def test_each_wrapper_covers_every_state_once_within_its_slots(header, tmp_path):
    wrong, seen = [], Counter()
    for name, scratch, slots, shape, grids, errors in _run(header, tmp_path):
        single = name.endswith("_single_timing")
        seen[single, scratch] += 1
        if shape[2] > 1 or (single and shape != (1, 1, 1)):
            ok = not grids and errors == 1
        else:
            # Without a workspace idle blocks are harmless, until the int state counter wraps.
            limit = slots if scratch else 2**31 - 1 - BATCH
            ok = errors == 0 and len(grids) == 1 and grids[0][0] * grids[0][1] <= limit
            # A shape that fits is left as the caller gave it.
            ok = ok and (shape[0] * shape[1] > min(limit, BATCH) or grids[0] == shape)
            ok = ok and (single or _writes(grids[0]) == [1] * BATCH)
        if not ok:
            wrong.append((name, slots, shape, grids, errors))
    assert set(seen) == {(a, b) for a in (False, True) for b in (False, True)}
    assert min(seen.values()) >= 10 * len(SLOTS) * len(SHAPES), seen
    names = sorted({w[0] for w in wrong})
    assert not wrong, f"{len(wrong)} cases in {len(names)} wrappers, first {wrong[:8]}: {names}"


def test_kernels_use_the_block_number_and_stride_this_test_simulates(header):
    loops = re.findall(r"for ?\(int k ?= ?([^;]+); k < NUM_TIMESTEPS; k ?\+= ?([^)]+)\)", header)
    assert len(loops) > 50
    assert set(loops) == {("blockIdx.x + blockIdx.y*gridDim.x", "gridDim.x*gridDim.y")}
    assert "    return blockIdx.x + blockIdx.y*gridDim.x;" in header


def test_a_call_with_no_states_still_launches_a_valid_grid(header, tmp_path):
    fit = re.search(r"^( *)__host__ inline dim3 grid_fit_blocks\(.*?^\1}$", header, re.S | re.M).group(0)
    path, exe = tmp_path / "empty.cpp", tmp_path / "empty"
    path.write_text(STUB + fit + "\nint main() { dim3 g = grid_fit_blocks(dim3(4, 2, 1), 0); "
                    'std::printf("%u %u %u", g.x, g.y, g.z); }')
    subprocess.run(["c++", "-std=c++17", str(path), "-o", str(exe)], check=True, capture_output=True, text=True)
    assert subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout == "1 1 1"
