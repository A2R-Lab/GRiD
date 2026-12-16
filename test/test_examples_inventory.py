"""Referee for the examples: every file under examples/ is run by a named lane (CPU, no compiler).

The gallery owns its commands. This inventory owns every other lane. It
fails when a file under examples/ has no entry, when an entry has no file, when
the lane an entry names does not mention the file, when a notebook is missing
from the notebook lane's required set, and when the receipt scope does not cover
a script that the receipt-recorded gallery test runs.
"""
import ast
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
MAX_NOTEBOOK_CELLS = 12


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GALLERY = _load("test/python_wrappers/test_examples_gallery.py", "examples_gallery")
# "lane" names a separate test, "notebook" uses the notebook lane,
# "part" names the script that consumes a helper, and "text" is metadata.
# Helpers belong to the consuming script. Other lanes run independently.
OTHER_FILES = {
    "examples/README.md": ("text", None),
    "examples/preview_go2.py": ("lane", "docs/test_doc_examples.py"),
    "examples/first_result_iiwa14.py": ("lane", "test/python_wrappers/test_first_result_examples.py"),
    "examples/first_result_go2.py": ("lane", "test/python_wrappers/test_first_result_examples.py"),

    "examples/python/mujoco_convention.py": ("lane", "test/python_wrappers/test_examples_gallery_new.py"),
    "examples/python/joint_dynamics_and_armature.py": ("lane", "test/python_wrappers/test_examples_gallery_new.py"),
    "examples/python/mimic_and_ball_joints.py": ("lane", "test/python_wrappers/test_examples_gallery_new.py"),
    "examples/python/performance_knobs.py": ("lane", "test/python_wrappers/test_examples_gallery_new.py"),
    "examples/python/go2_self_clearance.cu": ("part", "examples/python/go2_self_clearance.py"),

    "examples/cuda/README.md": ("text", None),
    "examples/cuda/wrapper_types.md": ("text", None),
    "examples/cuda/.gitignore": ("text", None),
    "examples/cuda/inverse_dynamics_kernel_example.cu": ("part", "examples/cuda/build_and_validate.sh"),
    "examples/cuda/idsva_so_host_example.cu": ("part", "examples/cuda/build_and_validate.sh"),
    "examples/cuda/validate.py": ("part", "examples/cuda/build_and_validate.sh"),
    "examples/cuda/validate_so.py": ("part", "examples/cuda/build_and_validate.sh"),
    "examples/cuda/fused_control_step/fused_control_step.cu":
        ("part", "examples/cuda/fused_control_step/build_and_time.sh"),

    "examples/codegen/README.md": ("lane", "test/test_codegen_examples.py"),
    "examples/codegen/generate_multi_target.py": ("lane", "test/test_codegen_examples.py"),

    "examples/notebooks/README.md": ("text", None),
    "examples/notebooks/conftest.py": ("text", None),
    "examples/notebooks/01_quickstart_iiwa14.ipynb": ("notebook", None),
    "examples/notebooks/02_kinematics.ipynb": ("notebook", None),
    "examples/notebooks/03_gradients_secondorder.ipynb": ("notebook", None),
    "examples/notebooks/04_jax_backend.ipynb": ("notebook", None),
    "examples/notebooks/05_autograd_torch.ipynb": ("notebook", None),
    # Also run by test_examples_gallery_new.py, with the two negative controls of its closing check.
    "examples/notebooks/06_floating_base_contacts.ipynb": ("notebook", None),
    "examples/notebooks/07_plant_control.ipynb": ("notebook", None),
    "examples/notebooks/08_inline_cuda.ipynb": ("notebook", None),
}
INVENTORY = {**OTHER_FILES, **{path: ("run", args) for path, args in GALLERY.COMMANDS.items()}}
NOTEBOOK_LANE = _load("examples/notebooks/conftest.py", "examples_notebook_lane")


def _files_under_examples():
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard",
                             "--", "examples"], check=True, capture_output=True, text=True).stdout.split()
    return {name for name in listed if (ROOT / name).is_file()}


def _executed(path):
    kind, detail = INVENTORY[path]
    return kind in ("run", "lane", "notebook")


def test_every_example_file_has_an_entry_and_every_entry_a_file():
    files = _files_under_examples()
    assert files, "git listed no file under examples/"
    assert OTHER_FILES.keys().isdisjoint(GALLERY.COMMANDS)
    assert files - set(INVENTORY) == set(), "example files without an inventory entry"
    assert set(INVENTORY) - files == set(), "inventory entries without a file"


def test_each_entry_names_a_lane_that_mentions_the_file():
    for path, (kind, detail) in INVENTORY.items():
        name = Path(path).name
        if kind == "run":
            assert path in GALLERY.SCRIPTS and isinstance(detail, list), path
        elif kind == "lane":
            lane = ROOT / detail
            assert lane.is_file() and lane.name.startswith("test_"), (path, detail)
            assert name in lane.read_text() or path in lane.read_text(), f"{detail} does not mention {path}"
        elif kind == "notebook":
            assert name in NOTEBOOK_LANE.REQUIRED, path
        elif kind == "part":
            assert detail in INVENTORY and _executed(detail), (path, detail)
            owner = (ROOT / detail).read_text()
            beside = Path(path).with_suffix("") == Path(detail).with_suffix("")   # same stem, found by suffix
            assert name in owner or (beside and f'with_suffix("{Path(path).suffix}")' in owner), \
                f"{detail} does not read {path}"
        else:
            assert kind == "text" and detail is None, (path, kind)
            assert Path(path).suffix in (".md", "") or name in ("conftest.py", ".gitignore"), path


def test_no_script_or_notebook_is_filed_as_text():
    for path, (kind, _) in INVENTORY.items():
        if Path(path).suffix in (".py", ".sh", ".ipynb", ".cu") and Path(path).name != "conftest.py":
            assert kind != "text", path


def test_notebook_lane_requires_exactly_the_inventoried_notebooks():
    inventoried = {Path(path).name for path, (kind, _) in INVENTORY.items() if kind == "notebook"}
    assert inventoried == set(NOTEBOOK_LANE.REQUIRED)
    assert {path.name for path in (ROOT / "examples/notebooks").glob("*.ipynb")} == inventoried


def test_notebooks_are_short_clean_and_end_on_a_check():
    for name in NOTEBOOK_LANE.REQUIRED:
        notebook = json.loads((ROOT / "examples/notebooks" / name).read_text())
        cells = notebook["cells"]
        assert len(cells) <= MAX_NOTEBOOK_CELLS, (name, len(cells))
        assert len({cell["id"] for cell in cells}) == len(cells), name
        code = [cell for cell in cells if cell["cell_type"] == "code"]
        assert all(not cell["outputs"] and cell["execution_count"] is None for cell in code), f"{name} holds outputs"
        assert "assert" in "".join(code[-1]["source"]), f"{name} does not end on a check"


# A notebook that a receipt-recorded test also runs, with the lane file it runs under.
ALSO_RUN_BY = {
    "test_examples_gallery_new": ["examples/notebooks/06_floating_base_contacts.ipynb",
                                  "examples/notebooks/conftest.py"],
}


def test_receipt_scope_covers_what_the_recorded_tests_run():
    # Tests under test/python_wrappers are recorded in the GPU receipt, so the example files they
    # execute are correctness inputs: of the receipt, of the release policy, and of that test's shard.
    by_module = {module: list(paths) for module, paths in ALSO_RUN_BY.items()}
    for path, (kind, detail) in INVENTORY.items():
        if kind == "run" or (kind == "part" and INVENTORY[detail][0] == "run"):
            by_module.setdefault("test_examples_gallery", []).append(path)
        elif kind == "lane" and detail.startswith("test/python_wrappers/"):
            by_module.setdefault(Path(detail).stem, []).append(path)
    assert set(by_module) == {"test_examples_gallery", "test_examples_gallery_new", "test_first_result_examples"}
    scope = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["gpu_proof"]["fingerprint_paths"]
    policy = yaml.safe_load((ROOT / "test/gpu-proof-policy-release.yaml").read_text())["required_fingerprint_paths"]
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "test"))
    import run_split_suite
    for module, paths in by_module.items():
        shard_inputs = run_split_suite.wrapper_fingerprint_paths(module)
        for path in paths:
            assert path in scope, f"{path} is not in pyproject.toml fingerprint_paths"
            assert path in policy, f"{path} is not in the release policy"
            assert path in shard_inputs, f"{path} is not an input of the {module} shard"
        assert sorted(p for p in shard_inputs if p.startswith("examples/")) == sorted(paths), module
    # No example path is in the scope without a recorded test that runs it.
    recorded = {path for paths in by_module.values() for path in paths}
    assert {path for path in scope if path.startswith("examples/")} == recorded


def test_old_examples_root_is_gone_and_the_guide_links_resolve():
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--", "bindings/examples", "examples/jax"],
                             check=True, capture_output=True, text=True).stdout
    assert tracked == "", tracked
    guide = ROOT / "docs/AGENT_INTEGRATION_GUIDE.md"
    links = re.findall(r"\]\((?!https?://|#)([^)#]+)(?:#[^)]*)?\)", guide.read_text())
    assert links, "the guide links to no file"
    for link in links:
        assert (guide.parent / link).exists(), f"docs/AGENT_INTEGRATION_GUIDE.md links to a missing {link}"


def _positional_hessian_reads(source):
    """Catch direct tuple indexing/unpacking and reads of a named result in teaching examples."""
    tree = ast.parse(source)
    names = set()

    def result(expr):
        return ((isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                 and expr.func.attr in {"idsva_so", "fdsva_so"})
                or (isinstance(expr, ast.Name) and expr.id in names))

    bad = []
    for node in sorted(ast.walk(tree), key=lambda item: getattr(item, "lineno", 0)):
        if isinstance(node, ast.Assign) and result(node.value):
            for target in node.targets:
                if isinstance(target, (ast.Tuple, ast.List)):
                    bad.append(node.lineno)
                elif isinstance(target, ast.Name):
                    names.add(target.id)
        if isinstance(node, ast.Subscript) and result(node.value):
            bad.append(node.lineno)
    return bad


def test_examples_read_second_order_results_by_field():
    assert _positional_hessian_reads("h = robot.idsva_so(q, v, a)\nwrong = h[1]")
    assert _positional_hessian_reads("qq, vv, vq, mass = robot.idsva_so(q, v, a)")
    assert not _positional_hessian_reads("h = robot.idsva_so(q, v, a)\nrow = h.d2tau_dqdq[0]")
    for path in sorted((ROOT / "examples").rglob("*")):
        if path.suffix == ".ipynb":
            source = "\n".join("".join(cell["source"]) for cell in json.loads(path.read_text())["cells"]
                               if cell["cell_type"] == "code")
        elif path.suffix == ".py":
            source = path.read_text()
        else:
            continue
        assert not _positional_hessian_reads(source), path
