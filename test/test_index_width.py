"""Batch positions and counts are 64 bits wide before they multiply a per-state size (CPU only).

The g1 second derivatives hold 171,500 entries per state, so ``k*171500`` leaves the int range at a batch
of 12,523. The scan checks every generated product. The probe compiles the generated expressions and
compares them with 64-bit arithmetic on both sides of each limit without allocating the arrays."""
import functools
import shutil
import subprocess
from pathlib import Path

import pytest

from grid_assets import robot_urdf
from grid_codegen.build_options import DEFAULT_ALGORITHMS
from test.cuda_equivalents.model_codegen import generator_for, parse_from_source
from test.index_width import batch_expressions, narrow_products, probe_source

REPO = Path(__file__).resolve().parents[1]
ROBOTS = {"iiwa14": False, "go2": True, "g1": True}
SELECTIONS = {"all": ("all",), "default": DEFAULT_ALGORITHMS}
BINDING_SOURCES = ("bindings/grid_rbd/wrapper_template.cu", "bindings/grid_rbd/wrapper_common.cuh", "bindings/src/_core.cpp")

# g1 sites with their entries per state and the first batch whose 32-bit product is out of range.
G1_LIMITS = {
    ("index", "d_d2AB"): (771750, 2783),           # k*771750 + ind, reached inside state 2,782
    ("index", "d_dY_dx"): (735000, 2923),
    ("length", "d_dY_dx"): (735000, 2922),         # host copy of the whole batch
    ("index", "d_f_ext_gradient_dq"): (220500, 9741),
    ("index", "d_idsva_so"): (171500, 12523),
    ("index", "d_df2"): (171500, 12523),
}


@pytest.fixture(scope="module")
def header(tmp_path_factory):
    @functools.lru_cache(maxsize=None)
    def build(robot, selection):
        out = tmp_path_factory.mktemp("index_width") / "grid.cuh"
        model = parse_from_source(str(robot_urdf(robot)), floating_base=ROBOTS[robot])
        generator_for(model, DEBUG_MODE=False, NEED_PRINT_MAT=False, FILE_NAMESPACE="grid").gen_all_code(
            algorithm_list=list(SELECTIONS[selection]), include_homogenous_transforms=True, output_path=str(out))
        return out.read_text()
    return build


@pytest.mark.parametrize("line, narrow", [
    ("x = d[k*6];", True),
    ("x = d[k*6*size_t(NV)];", True),             # the first product is already 32-bit
    ("x = d[6*k + ind];", True),
    ("x = d[(k + 1)*S];", True),
    ("x = d[size_t(k*6)];", True),
    ("x = d[(int)k * S];", True),
    ("for (int t = 0; t < batch; ++t) x = d[t * S];", True),
    ("copy(d, h, stride*batch*sizeof(T));", True),
    ("x = d[size_t(k)*6];", False),
    ("x = d[(size_t)k * 6 * NV];", False),
    ("x = d + static_cast<size_t>(k)*6*NV;", False),
    ("x = d[k * BYTES<T>()];", False),            # size_t function on the right of the first product
    ("copy(d, h, sizeof(T)*6*batch);", False),
    ("copy(d, h, size_t(3)*NV*batch*sizeof(T));", False),
    ("for (int k = 0; k < 6; ++k) x = d[k*6];", False),  # an inner counter with the same name
    ("x = d[k];", False),
])
def test_scan_follows_cxx_evaluation_order(line, narrow):
    text = ("template <typename T> size_t BYTES() { return 8; }\nvoid kernel(int NV, int S) {\n"
            "for (int k = blockIdx.x; k < n; k += gridDim.x) {\n" + line + "\n}\n}\n")
    assert bool(narrow_products(text, ("batch",))) is narrow


@pytest.mark.parametrize("robot", ROBOTS)
def test_generated_allocation_lengths_are_wide(header, robot):
    text = header(robot, "default")
    lengths = batch_expressions(text, ("NUM_TIMESTEPS",))
    assert len(lengths) > 100, "the scan did not find the arena allocations"
    sites = narrow_products(text, ("NUM_TIMESTEPS",), state_index=False)
    assert not sites, f"{len(sites)} allocation lengths multiply the capacity in 32 bits, first {sites[:3]}"


@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize("robot", ROBOTS)
def test_generated_batch_products_are_wide(header, robot, selection):
    text = header(robot, selection)
    assert len(batch_expressions(text)) > 300, "the scan did not find the generated kernels"
    sites = narrow_products(text)
    assert not sites, "\n".join(f"line {s.line} {s.function}: {s.product}" for s in sites[:20])


@pytest.mark.parametrize("wide, narrow", [
    ("d_d2AB[size_t(k)*771750", "d_d2AB[k*771750"),
    ("&d_df2[size_t(k)*171500", "&d_df2[k*171500"),
    ("*d_q_k = &d_q[size_t(k)*stride_q", "*d_q_k = &d_q[k*stride_q"),
    ("*d_coriolis_k = &d_coriolis[size_t(k)*", "*d_coriolis_k = &d_coriolis[k*"),
    ("size_t(num_timesteps)*735000", "num_timesteps*735000"),
    ("size_t(num_timesteps)*735000", "num_timesteps*735000*size_t(1)"),
])
def test_scan_reports_one_restored_narrow_product(header, wide, narrow):
    text = header("g1", "default")
    assert wide in text
    assert len(narrow_products(text.replace(wide, narrow, 1))) == 1


@pytest.mark.parametrize("source", BINDING_SOURCES)
def test_binding_batch_products_are_wide(source):
    text = (REPO / source).read_text()
    sites = narrow_products(text, ("batch", "kMaxBatch", "num_timesteps"))
    assert not sites, "\n".join(f"{source}:{s.line}: {s.product}" for s in sites[:20])


def _run_probe(text, folder):
    source, order = probe_source(text)
    path = folder / "probe.cpp"
    path.write_text(source)
    # -fwrapv defines the 32-bit result of the restored narrow product
    subprocess.run([shutil.which("c++"), "-std=c++17", "-O1", "-fwrapv", str(path), "-o", str(folder / "probe")], check=True)
    rows = [line.split()[1:] for line in subprocess.check_output([str(folder / "probe")], text=True).splitlines()]
    assert [int(r[0]) for r in rows] == list(range(len(order)))
    return [(uses, *map(int, r[1:])) for (_, uses, _), r in zip(order, rows)]


@pytest.mark.skipif(shutil.which("c++") is None, reason="host C++ compiler required")
def test_generated_g1_expressions_match_64_bit_arithmetic(header, tmp_path):
    found = {}
    for uses, entries, last_good, first_bad, *values in _run_probe(header("g1", "default"), tmp_path):
        at_good, want_good, at_bad, want_bad = values
        assert (at_good, at_bad) == (want_good, want_bad), f"{uses[0].function}: {uses[0].text} at batch {first_bad}"
        for use in uses:
            found.setdefault((use.kind, use.name), set()).add((entries, first_bad))
    for site, limit in G1_LIMITS.items():
        assert limit in found.get(site, set()), f"{site}: {found.get(site)}"


@pytest.mark.skipif(shutil.which("c++") is None, reason="host C++ compiler required")
def test_probe_detects_one_restored_narrow_product(header, tmp_path):
    text = header("g1", "default").replace("d_d2AB[size_t(k)*771750", "d_d2AB[k*771750")
    wrong = [r for r in _run_probe(text, tmp_path) if r[6] != r[7]]
    assert [(r[1], r[3], r[4] == r[5]) for r in wrong] == [(771750, 2783, True)]
