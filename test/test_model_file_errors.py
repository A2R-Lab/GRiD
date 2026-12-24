"""A broken model file stops every entry point before anything is generated.

URDFParser's own tests cover the checks one by one. These cover the packaged
robots and the ways into GRiD: describe_model, a registration and grid-generate.
"""
import contextlib
import io
import subprocess
import sys
from pathlib import Path

import grid_rbd
import pytest
from external.URDFParser.tests.xml_edits import broken_edits, is_well_formed
from URDFParser import URDFParseError
from URDFParser.wellformed import check_well_formed

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ROOT / "grid_assets/robots"
MODELS = sorted(p for folder in ("bindings/grid_rbd/example_models", "grid_assets/robots",
                                 "grid_codegen/collision/assets", "test/cuda_equivalents",
                                 "external/RBDReference/robot_assets", "external/URDFParser/tests/fixtures")
                for p in (ROOT / folder).glob("*.urdf"))
FIXED = ('<robot name="post"><link name="base"/><link name="top"/><joint name="weld" type="fixed">'
         '<parent link="base"/><child link="top"/></joint></robot>')


@pytest.fixture(autouse=True)
def no_compiler(monkeypatch):
    """A model that is wrongly accepted fails here instead of starting a build."""
    def reached(*args, **kwargs):
        pytest.fail("the model reached the compiler")
    monkeypatch.setattr(grid_rbd, "compile_sources", reached)


@pytest.fixture
def cut_iiwa14(tmp_path):
    """The packaged iiwa14 cut at 60 percent; it used to load as a 6-joint arm."""
    text = Path(grid_rbd.example_urdf("iiwa14")).read_text()
    path = tmp_path / "cut.urdf"
    path.write_text(text[:len(text) * 60 // 100])
    return path


def test_every_model_in_the_repository_is_accepted():
    assert len(MODELS) == 42
    for path in MODELS:
        check_well_formed(path.read_text(), path)


def test_models_that_need_an_accepted_deviation():
    """fetch.urdf uses <sensor:camera> without declaring the prefix, which XML 1.0 allows."""
    assert [p.name for p in MODELS if not is_well_formed(p.read_text())] == ["skew_planar_arm.urdf"]
    assert "<sensor:camera" in (ROBOTS / "fetch.urdf").read_text()


@pytest.mark.parametrize("name, floating, edits", [("go2", True, 1286), ("fr3", False, 1003)])
def test_every_broken_edit_is_refused(tmp_path, name, floating, edits):
    path, count, accepted = tmp_path / "edit.urdf", 0, []
    for kind, position, text in broken_edits((ROBOTS / f"{name}.urdf").read_text()):
        count += 1
        path.write_text(text)
        try:
            grid_rbd.describe_model(path, floating_base=floating)
        except URDFParseError as error:
            assert "is not well-formed XML: line " in str(error), (kind, position)
        else:
            accepted.append((kind, position))
    assert (accepted, count) == ([], edits)


@pytest.mark.parametrize("inline", [False, True])
def test_registration_builds_nothing(cut_iiwa14, tmp_path, inline):
    model = {"urdf_string": cut_iiwa14.read_text()} if inline else {"urdf_path": cut_iiwa14}
    cache = tmp_path / "cache"
    with pytest.raises(URDFParseError, match="is not well-formed XML: line 297, column "):
        grid_rbd.register_robot("cut", **model, cache_dir=cache, cuda_arch=120)
    assert not (cache / "manifest.json").exists()
    assert not list(cache.rglob("grid.cuh"))


def _generate(model, tmp_path):
    out = tmp_path / "grid.cuh"
    done = subprocess.run([sys.executable, "-m", "grid_codegen.cli", str(model), "-o", str(out)],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 1 and not out.exists()
    assert "Traceback" not in done.stderr
    return done.stdout


def test_grid_generate_names_the_place(cut_iiwa14, tmp_path):
    assert "cut.urdf' is not well-formed XML: line 297, column " in _generate(cut_iiwa14, tmp_path)


def test_robot_without_a_moving_joint(tmp_path):
    path = tmp_path / "post.urdf"
    path.write_text(FIXED)
    message = "robot 'post' has no moving joint on a fixed base (every joint is fixed: 'weld')"
    assert message in _generate(path, tmp_path)
    with pytest.raises(URDFParseError) as error, contextlib.redirect_stdout(io.StringIO()):
        grid_rbd.register_robot("post", path, cache_dir=tmp_path / "cache", cuda_arch=120)
    assert message in str(error.value)
    assert grid_rbd.describe_model(path)["nv"] == 0
