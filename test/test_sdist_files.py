"""The source distribution holds the listed files, whatever the machine that builds it has installed. CPU only.

setuptools asks every installed `setuptools.file_finders` plugin for more files. setuptools_scm is one and
returns each tracked file, so the same commit gave 263 files in a development environment and 253 in the
isolated build of CI. It also takes over the file list of an earlier build in the same folder.
MANIFEST.in starts from nothing to shut both out. These tests build real archives from a copy of the
checkout. No compiler and no network: an sdist compiles nothing.
"""
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_sdist_files", ROOT / "tools/check_sdist_files.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)
EXPECTED = tool.LIST.read_text().splitlines()


def git(folder, *args):
    return subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True, text=True).stdout


def copy_checkout(target):
    """The files git does not ignore, untracked ones included. The peers' pins are read from the real repository."""
    for part in ("", "external/GLASS", "external/RBDReference", "external/URDFParser"):
        source, copy = ROOT / part, target / part
        copy.mkdir(parents=True, exist_ok=True)
        for name in git(source, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0"):
            if name and (source / name).is_file():
                (copy / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / name, copy / name)
        (copy / ".git").write_text(f"gitdir: {git(source, 'rev-parse', '--absolute-git-dir').strip()}\n")


@pytest.fixture(scope="module")
def pristine(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pristine")
    copy_checkout(folder)
    return folder


@pytest.fixture
def tree(pristine, tmp_path):
    return Path(shutil.copytree(pristine, tmp_path / "tree"))


def build(tree, out, *plugins):
    """Files of an sdist of `tree`. setup.py imports pybind11 for the compile step, which an sdist
    does not reach and which the hosted CPU lane does not install, so a stand-in supplies the two names."""
    standin = out.parent / f"{out.name}-standin/pybind11"
    standin.mkdir(parents=True)
    (standin / "__init__.py").write_text("")
    (standin / "setup_helpers.py").write_text(
        "from setuptools import Extension\nfrom setuptools.command.build_ext import build_ext\n"
        "class Pybind11Extension(Extension):\n"
        "    def __init__(self, *a, cxx_std=0, **k): super().__init__(*a, **k)\n")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "GIT_OPTIONAL_LOCKS": "0",
           "PYTHONPATH": os.pathsep.join(map(str, (standin.parent, *plugins)))}
    run = subprocess.run([sys.executable, "setup.py", "-q", "sdist", "--formats=gztar", "--dist-dir", str(out)],
                         cwd=tree, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    archive, = out.glob("*.tar.gz")
    return archive


def everything_finder(folder):
    """An installed plugin that offers every file of the source tree, more than any real one does."""
    info = folder / "everything-1.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: everything\nVersion: 1\n")
    (info / "entry_points.txt").write_text("[setuptools.file_finders]\neverything = everything:find\n")
    (folder / "everything.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "def find(dirname):\n"
        "    names = [os.path.relpath(os.path.join(d, f)) for d, _, files in os.walk(dirname or '.') for f in files]\n"
        "    Path(__file__).with_name('asked').write_text(str(len(names)))\n"
        "    return names\n")
    return folder


HINT = "Review the difference. If it is intended: build an sdist and run tools/check_sdist_files.py --write on it."


def test_the_sdist_holds_the_listed_files(tree, tmp_path):
    archive = build(tree, tmp_path / "out")
    assert tool.differences(tool.members(archive), EXPECTED) == [], HINT


def test_a_file_finder_plugin_adds_nothing(tree, tmp_path):
    plugin = everything_finder(tmp_path / "plugin")
    archive = build(tree, tmp_path / "out", plugin)
    assert int((plugin / "asked").read_text()) > len(EXPECTED)      # it ran and offered the whole tree
    assert tool.differences(tool.members(archive), EXPECTED) == [], HINT


def test_the_file_list_of_an_earlier_build_adds_nothing(tree, tmp_path):
    build(tree, tmp_path / "first")
    sources = tree / "grid_rbd.egg-info/SOURCES.txt"
    sources.write_text("\n".join([*sources.read_text().splitlines(), "Makefile", "grid_codegen/README.md"]) + "\n")
    assert tool.differences(tool.members(build(tree, tmp_path / "second")), EXPECTED) == [], HINT


def test_a_missing_and_an_unexpected_file_are_named(tree, tmp_path, capsys):
    """Controls: the real archive of a tree with one module gone and one left lying around."""
    (tree / "grid_codegen/memory_plan.py").unlink()
    (tree / "bindings/grid_rbd/scratch.py").write_text("")
    archive = build(tree, tmp_path / "out")
    assert tool.differences(tool.members(archive), EXPECTED) == [
        "missing: grid_codegen/memory_plan.py", "unexpected: bindings/grid_rbd/scratch.py"]
    assert tool.main([str(archive)]) == 1
    assert "SDIST FILES: FAIL" in capsys.readouterr().out


def test_the_files_setuptools_writes_are_judged_by_rule_and_not_by_name():
    """Which files egg-info holds is a matter of the setuptools version, and CI installs the newest."""
    own = EXPECTED + ["grid_rbd.egg-info/PKG-INFO", "grid_rbd.egg-info/SOURCES.txt"]
    assert not [n for n in EXPECTED if "egg-info" in n or n == "setup.cfg"]
    assert tool.differences(own, EXPECTED) == []
    assert tool.differences([*own, "setup.cfg", "grid_rbd.egg-info/a_new_file.txt", "grid_rbd.egg-info/a_new_file.json"], EXPECTED) == []
    for name in ("grid_rbd.egg-info/sub/notes.txt", "grid_rbd.egg-info/_core.so", "other.egg-info/PKG-INFO", "tools/setup.cfg"):
        assert tool.differences([*own, name], EXPECTED) == [f"unexpected: {name}"]
    assert tool.differences(EXPECTED, EXPECTED) == ["missing: grid_rbd.egg-info/PKG-INFO", "missing: grid_rbd.egg-info/SOURCES.txt"]


def test_the_list_carries_what_a_build_without_git_needs():
    assert EXPECTED == sorted(set(EXPECTED))
    needed = {"LICENSE", "MANIFEST.in", "PKG-INFO", "README.md", "_build_resources.py", "pyproject.toml", "setup.py",
              "bindings/src/_core.cpp", "bindings/grid_rbd/wrapper_template.cu", "bindings/grid_rbd/wrapper_common.cuh",
              "bindings/grid_rbd/py.typed", "bindings/grid_rbd/example_models/THIRD_PARTY_LICENSES",
              "external/URDFParser/URDFParser.py", "external/RBDReference/RBDReference.py",
              "grid_codegen/_data/provenance.json", "grid_codegen/_data/GLASS/glass.cuh",
              *(f"grid_codegen/_data/licenses/{peer}/LICENSE" for peer in ("GLASS", "RBDReference", "URDFParser"))}
    assert needed <= set(EXPECTED), needed - set(EXPECTED)
