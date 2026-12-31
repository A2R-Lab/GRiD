"""The optional armature gradient output is sized in 64 bits at every capacity (CPU only).

g1 holds 35 x 29 entries per state, so ``NUM_VEL*NUM_ARMATURE_PARAMS*NUM_TIMESTEPS`` leaves the int range at
2,115,748 states. The probe compiles the generated expressions with undefined-behavior checks and evaluates
them without allocating anything."""
import functools
import itertools
import re
import shutil
import subprocess

import pytest

from grid_assets import robot_urdf
from grid_codegen.build_options import DEFAULT_ALGORITHMS
from test.cuda_equivalents.model_codegen import generator_for, parse_from_source
from test.index_width import narrow_products

ROBOTS = {"iiwa14": False, "go2": True, "g1": True}
ARMATURE = "forward_dynamics_armature_gradient"
SELECTIONS = {"alone": (ARMATURE,), "default": (*DEFAULT_ALGORITHMS, ARMATURE), "all": ("all", ARMATURE)}
# Both allocating constructors (a device and a host array each) and the pool query.
SITES = {"grid_device_alloc": 2, "grid_host_alloc": 2, "grid_pool_align": 1}
CAPACITIES = (1, 2115747, 2115748, 4231495, 2**31 - 1)
EXPRESSION = re.compile(r"(grid_device_alloc|grid_host_alloc|grid_pool_align)[^;]*?"
                        r"(sizeof\(T\)\*\(NUM_ARMATURE_PARAMS \? [^:;]+ : 1\))")
needs_cxx = pytest.mark.skipif(shutil.which("c++") is None, reason="host C++ compiler required")


@pytest.fixture(scope="module")
def header(tmp_path_factory):
    @functools.lru_cache(maxsize=None)
    def build(robot, selection, gated=False):
        out = tmp_path_factory.mktemp("armature_sizes") / "grid.cuh"
        model = parse_from_source(str(robot_urdf(robot)), floating_base=ROBOTS[robot])
        generator_for(model, DEBUG_MODE=False, NEED_PRINT_MAT=False, FILE_NAMESPACE="grid",
                      runtime_armature=True).gen_all_code(
            algorithm_list=list(SELECTIONS[selection]), emit_alloc_gating=gated,
            include_homogenous_transforms=True, output_path=str(out))
        return out.read_text()
    return build


def size_sites(text):
    sites = EXPRESSION.findall(text)
    assert {name: sum(site == name for site, _ in sites) for name in SITES} == SITES
    return sites


def evaluate(text, folder, params=None):
    """Bytes each generated expression yields, and what the sanitizer said, per scalar size and capacity."""
    nv, declared = (int(re.search(rf"int {key} = (\d+);", text)[1]) for key in ("NUM_VEL", "NUM_ARMATURE_PARAMS"))
    params = declared if params is None else params
    lines = "\n".join(f'  printf("%zu\\n", (size_t)({expression}));' for _, expression in size_sites(text))
    source = folder / "sizes.cpp"
    source.write_text("#include <cstdio>\n#include <cstdlib>\n"
                      f"constexpr int NUM_VEL = {nv}, NUM_ARMATURE_PARAMS = {params};\n"
                      f"template <typename T> void sizes(int NUM_TIMESTEPS) {{\n{lines}\n}}\n"
                      "int main(int, char **argv) {\n  int n = atoi(argv[2]);\n"
                      "  argv[1][0] == '4' ? sizes<float>(n) : sizes<double>(n);\n}\n")
    subprocess.run([shutil.which("c++"), "-std=c++17", "-fsanitize=undefined", str(source), "-o",
                    str(folder / "sizes")], check=True)
    for scalar, capacity in itertools.product((4, 8), CAPACITIES):
        ran = subprocess.run([str(folder / "sizes"), str(scalar), str(capacity)], capture_output=True, text=True, check=True)
        want = scalar * (nv * params * capacity if params else 1)
        yield scalar, capacity, want, [int(v) for v in ran.stdout.split()], ran.stderr


@needs_cxx
@pytest.mark.parametrize("robot", ROBOTS)
def test_every_armature_size_is_exact_at_any_capacity(header, robot, tmp_path):
    for scalar, capacity, want, got, stderr in evaluate(header(robot, "alone"), tmp_path):
        assert not stderr and got == [want] * sum(SITES.values()), (scalar, capacity, want, got, stderr)


@needs_cxx
def test_g1_reported_capacities(header, tmp_path):
    sizes = {(scalar, n): (got, stderr) for scalar, n, _, got, stderr in evaluate(header("g1", "alone"), tmp_path)}
    for n, want in ((2115747, 8589932820), (2115748, 8589936880), (4231495, 17179869700)):
        assert sizes[4, n] == ([want] * 5, "")


@needs_cxx
def test_a_robot_without_armature_parameters_keeps_one_element(header, tmp_path):
    for scalar, _, want, got, stderr in evaluate(header("iiwa14", "alone"), tmp_path, params=0):
        assert want == scalar and got == [scalar] * 5 and not stderr


@needs_cxx
def test_the_probe_detects_the_narrow_product(header, tmp_path):
    text = header("g1", "alone")
    narrow = text.replace("? size_t(NUM_VEL)*NUM_ARMATURE_PARAMS", "? NUM_VEL*NUM_ARMATURE_PARAMS")
    assert narrow != text
    wrong = {(scalar, n) for scalar, n, want, got, stderr in evaluate(narrow, tmp_path) if stderr or got != [want] * 5}
    assert wrong == set(itertools.product((4, 8), CAPACITIES[2:]))


@pytest.mark.parametrize("gated", (False, True))
@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize("robot", ROBOTS)
def test_armature_profiles_have_no_narrow_batch_product(header, robot, selection, gated):
    text = header(robot, selection, gated)
    size_sites(text)
    sites = narrow_products(text, ("NUM_TIMESTEPS",), state_index=False) + narrow_products(text)
    assert not sites, "\n".join(f"line {s.line} {s.function}: {s.product}" for s in sites[:20])
