"""Adversarial inputs to the numerical checks used by the gallery and the first-result page."""
import io
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CUDA = ROOT / "examples/cuda"


@pytest.mark.parametrize("script,labels,width", [
    ("validate.py", ["inverse_dynamics_device", "inverse_dynamics_inner",
                     *(f"inverse_dynamics_batch_{i}" for i in range(4))], 7),
    ("validate_so.py", ["idsva_so_body_frame"], 4 * 7**3),
])
def test_cuda_validators_require_finite_complete_results(monkeypatch, capsys, script, labels, width):
    # Use a known finite oracle and drive each script through its real stdin parser and verdict.
    module = runpy.run_path(str(CUDA / script))
    ref = SimpleNamespace(inverse_dynamics=lambda *a, **kw: np.ones(7),
                          idsva_so_body_frame=lambda *a, **kw: [np.ones((7, 7, 7))] * 4)
    main = module["main"]
    monkeypatch.setitem(main.__globals__, "RBDReference", lambda robot: ref)
    for bad in (None, "nan", "inf", "short", "long"):
        blocks = []
        for i, label in enumerate(labels):
            values = ["1"] * width
            if i == 0 and bad:
                if bad == "short":
                    values.pop()
                elif bad == "long":
                    values.append("1")
                else:
                    values[-1] = bad
            blocks.extend([f"BEGIN {label}", " ".join(values), f"END {label}"])
        monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(blocks)))
        assert (main() == 0) == (bad is None)
        output = capsys.readouterr()
        if bad:
            assert "FAIL" in output.out or "ERROR" in output.err


@pytest.mark.parametrize("model,nq,nv", [("iiwa14", 7, 7), ("go2", 19, 18)])
def test_first_result_rejects_wrong_inverse_despite_exact_force_residual(monkeypatch, model, nq, nv):
    import grid_rbd
    # With identity mass and zero bias this solve satisfies the force residual
    # exactly, even when one recovered acceleration is wrong.
    def perturb_one(target, index, error):
        result = target.copy()
        result.flat[index] += error
        return result

    robot = SimpleNamespace(nq=nq, nv=nv,
                            inverse_dynamics=lambda q, v, t: perturb_one(t, np.abs(t).argmax(), 3e-4),
                            forward_dynamics=lambda q, v, torque: torque.copy(),
                            crba=lambda q: np.tile(np.eye(nv), (len(q), 1, 1)),
                            nonlinear_effects=lambda q, v: np.zeros_like(v))
    monkeypatch.setattr(grid_rbd, "load_robot", lambda *a, **kw: robot)
    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        runpy.run_path(str(ROOT / f"examples/first_result_{model}.py"))
    robot.inverse_dynamics = lambda q, v, t: perturb_one(t, np.abs(t).argmin(), 7e-5)
    runpy.run_path(str(ROOT / f"examples/first_result_{model}.py"))


def test_fused_example_comparison_requires_finite_complete_vectors(tmp_path):
    """Compile the example's host comparator using the same fixed seven-joint layout."""
    import subprocess
    text = (CUDA / "fused_control_step/fused_control_step.cu").read_text()
    function = text[text.index("template <typename T>\nstatic double worst_rel_err"):
                    text.index("static double median")]
    source = tmp_path / "check.cpp"
    source.write_text("""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>
namespace grid { constexpr int NUM_JOINTS = 7; }
""" + function + """
int main() {
    const std::vector<float> ref(14, 1);
    auto result = ref;
    assert(worst_rel_err(result, ref, 2) == 0);
    result.back() = std::numeric_limits<float>::quiet_NaN();
    assert(std::isinf(worst_rel_err(result, ref, 2)));
    assert(std::isinf(worst_rel_err(ref, result, 2)));
    result.pop_back();
    assert(std::isinf(worst_rel_err(result, ref, 2)));
}
""")
    exe = tmp_path / "check"
    subprocess.run(["c++", "-std=c++17", str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_downloaded_preview_accepts_explicit_urdf_without_packaged_models(monkeypatch, capsys):
    import grid_rbd
    script = ROOT / "examples/python/go2_self_clearance.py"
    monkeypatch.delattr(grid_rbd, "example_urdf")
    monkeypatch.setattr(sys, "argv", [str(script), str(ROOT / "grid_assets/robots/go2.urdf"), "--preview-only"])
    runpy.run_path(str(script), run_name="__main__")
    assert capsys.readouterr().out.strip() == "Fixed-base go2: nq=12, nv=12, 52 preview spheres"
