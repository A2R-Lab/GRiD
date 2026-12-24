"""tools/check_import_origin.py: controls, wrong copies, stale extensions, foreign versions. CPU only.

Every case builds its own copy of this checkout, or a directory laid out like an installed
wheel, and runs the guard on it in a fresh interpreter. No compiler, network or second
checkout is needed. A stale extension is this one with the text of one message changed,
which is what an extension built before that message was reworded looks like.
"""
import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import grid_rbd._core as core

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "tools/check_import_origin.py"
IN_SESSION = ROOT / "tools/loaded_origin.py"
CORE = Path(core.__file__).resolve()
SO = CORE.name
VERSION = re.search(r'^version = "(.+)"$', (ROOT / "pyproject.toml").read_text(), re.M)[1]
BUNDLED = [n for n in (ROOT / "tools/sdist-files.txt").read_text().splitlines() if n.startswith("grid_codegen/_data/")]
_spec = importlib.util.spec_from_file_location("check_import_origin", GUARD)
origin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(origin)


def guard(root, *extra, path, cwd):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join(map(str, path)))
    run = subprocess.run([sys.executable, str(GUARD), "--root", str(root), *map(str, extra)],
                         cwd=cwd, env=env, capture_output=True, text=True)
    return run.returncode, run.stdout + run.stderr


def rows(out, start):
    return [line for line in out.splitlines() if line.startswith(start)]


def metadata(folder, version=VERSION):
    """The record an installed grid-rbd leaves, which decides grid_rbd.__version__."""
    info = folder / f"grid_rbd-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: grid-rbd\nVersion: {version}\n")
    return info


def copy_packages(places):
    skip = shutil.ignore_patterns("__pycache__", ".git", "tests", "docs", "equivalents", "robot_assets", ".github", "_core*.so")
    for name, target in places.items():
        shutil.copytree(ROOT / origin.CHECKOUT_DIRS[name], target, ignore=skip)
    shutil.copy2(CORE, places["grid_rbd"] / SO)


class Checkout:
    """A copy of this checkout with its extension, first on the import path with its own version."""

    def __init__(self, folder):
        self.root = folder / "checkout"
        copy_packages({n: self.root / d for n, d in origin.CHECKOUT_DIRS.items()})
        shutil.copytree(ROOT / "bindings/src", self.root / "bindings/src")
        shutil.copy2(ROOT / "pyproject.toml", self.root / "pyproject.toml")
        self.source = self.root / "bindings/src/_core.cpp"
        self.core = self.root / "bindings/grid_rbd" / SO
        self.age_source(-10)      # a clone dates its files by the clone, not by the build
        metadata(folder / "record")
        self.tree = [self.root, self.root / "bindings", self.root / "external"]
        self.path = [folder / "record", *self.tree]

    def age_source(self, seconds):
        when = self.core.stat().st_mtime + seconds
        os.utime(self.source, (when, when))


@pytest.fixture
def checkout(tmp_path):
    return Checkout(tmp_path)


@pytest.fixture
def site(tmp_path):
    """The packages and the record of an installed wheel."""
    folder = tmp_path / "site"
    copy_packages({n: folder / n for n in origin.PACKAGES})
    for name in BUNDLED:                        # what the build adds
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        if name.endswith("provenance.json"):
            (folder / name).write_text("{}")
        else:
            shutil.copy2(origin.source_of(name, ROOT), folder / name)
    metadata(folder)
    rewrite_record(folder)
    return folder


def rewrite_record(site):
    """Make the wheel's record vouch for the files as they are now, as a wheel built from them would."""
    info, = site.glob("*.dist-info")
    lines = []
    for path in sorted(p for p in site.rglob("*") if p.is_file() and p.name != "RECORD" and "__pycache__" not in p.parts):
        digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()
        lines.append(f"{path.relative_to(site).as_posix()},sha256={digest},{path.stat().st_size}")
    (info / "RECORD").write_text("\n".join([*lines, f"{info.name}/RECORD,,"]) + "\n")


def make_stale(library):
    """Change one message in the binary. Its length, and so the file, stays loadable."""
    wanted = {s for s in origin.string_literals((ROOT / "bindings/src/_core.cpp").read_text()) if len(s) >= origin.MIN_LITERAL}
    data = library.read_bytes()
    message = max((s for s in wanted if s.encode() in data), key=len).encode()
    library.write_bytes(data.replace(message, b"#" + message[1:]))


def copying_setup(library):
    """A setup.py whose build is a copy: these tests check the comparison, not the compiler."""
    return ("import shutil, sys\nfrom pathlib import Path\n"
            "lib = Path(sys.argv[sys.argv.index('--build-lib') + 1]) / 'grid_rbd'\nlib.mkdir(parents=True)\n"
            f"shutil.copy({str(library)!r}, lib / {SO!r})\n")


# ---- the right copy ----

def test_checkout_passes(checkout, tmp_path):
    digest = hashlib.sha256(CORE.read_bytes()).hexdigest()
    rc, out = guard(checkout.root, "--expect-core-sha256", digest, path=checkout.path, cwd=tmp_path)
    assert rc == 0 and "ORIGIN GUARD: no check failed" in out and not rows(out, "FAIL"), out
    assert len(rows(out, "PASS origin")) == 5 and rows(out, "PASS extension strings") and rows(out, "PASS generated regions"), out


def test_installed_wheel_passes_and_equals_its_sources(site, tmp_path):
    rc, out = guard(site, "--sources", ROOT, path=[site], cwd=tmp_path)
    assert rc == 0 and rows(out, "PASS installed files") and rows(out, "PASS extension strings"), out
    (line,) = rows(out, "PASS files against sources")
    assert "1 without a counterpart: grid_codegen/_data/provenance.json" in line, out
    assert "installed files equal the sources" in "".join(rows(out, "ESTABLISHED")), out
    assert "that grid_codegen/_data/provenance.json is what a build writes" in "".join(rows(out, "NOT ESTABLISHED")), out


@pytest.mark.parametrize("name", ["grid_rbd/_memory.py", "grid_rbd/wrapper_template.cu", "grid_codegen/memory_plan.py",
                                  "URDFParser/URDFParser.py", "grid_codegen/_data/GLASS/glass.cuh",
                                  "grid_codegen/_data/launch_configs/iiwa14/rtx5090_sm120.json"])
def test_a_wheel_built_from_other_files_is_caught_by_the_sources(site, tmp_path, name):
    with open(site / name, "a") as target:
        target.write("\n")
    rewrite_record(site)
    rc, out = guard(site, path=[site], cwd=tmp_path)
    assert rc == 0 and "that the installed files are those of any sources" in "".join(rows(out, "NOT ESTABLISHED")), out
    rc, out = guard(site, "--sources", ROOT, path=[site], cwd=tmp_path)
    assert rc == 1 and f"differ: {name}" in "".join(rows(out, "FAIL files against sources")), out


def test_a_module_or_a_source_file_that_only_one_side_has(site, tmp_path):
    (site / "grid_codegen/memory_plan.py").unlink()
    (site / "grid_rbd/scratch.py").write_text("")
    rewrite_record(site)
    rc, out = guard(site, "--sources", ROOT, path=[site], cwd=tmp_path)
    (line,) = rows(out, "FAIL files against sources")
    assert rc == 1 and "not installed: grid_codegen/memory_plan.py" in line and "not in the sources: grid_rbd/scratch.py" in line, out


@pytest.mark.parametrize("name", ["grid_codegen/_data/GLASS/src/cgrps/l1.cuh", "grid_codegen/_data/provenance.json",
                                  "grid_codegen/_data/launch_configs/iiwa14/rtx5090_sm120.json", "grid_rbd/example_models/go2.urdf",
                                  "grid_codegen/_data/licenses/GLASS/LICENSE", "grid_rbd/py.typed"])
def test_a_data_file_missing_from_the_install_is_named(site, tmp_path, name):
    (site / name).unlink()
    rewrite_record(site)
    rc, out = guard(site, "--sources", ROOT, path=[site], cwd=tmp_path)
    assert rc == 1 and f"not installed: {name}" in "".join(rows(out, "FAIL files against sources")), out


def test_sources_without_the_file_list_leave_missing_data_open(checkout, site, tmp_path):
    for part in ("external/GLASS", "grid_assets/launch_configs", "external/URDFParser", "external/RBDReference"):
        shutil.copytree(ROOT / part, checkout.root / part, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git", "tests", "bench"))
    rc, out = guard(site, "--sources", checkout.root, path=[site], cwd=tmp_path)
    assert rc == 0 and "that no data file is missing" in "".join(rows(out, "NOT ESTABLISHED")), out


def test_a_rebuild_decides_for_an_install_too(checkout, site, tmp_path):
    shutil.copy2(CORE, tmp_path / "fresh.so")
    (checkout.root / "setup.py").write_text(copying_setup(tmp_path / "fresh.so"))
    for name in BUNDLED:
        source = origin.source_of(name, checkout.root)
        if source is not None:
            source.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin.source_of(name, ROOT), source)
    rc, out = guard(site, "--sources", checkout.root, "--rebuild-in", tmp_path / "one", path=[site], cwd=tmp_path)
    assert rc == 0 and "matches a rebuild of these sources" in "".join(rows(out, "ESTABLISHED")), out
    make_stale(tmp_path / "fresh.so")
    rc, out = guard(site, "--sources", checkout.root, "--rebuild-in", tmp_path / "two", path=[site], cwd=tmp_path)
    assert rc == 1 and "DIFFERS" in "".join(rows(out, "FAIL rebuild")), out


# ---- a wrong copy ----

def test_another_checkout_is_refused_before_its_code_runs(checkout, tmp_path):
    ran = tmp_path / "ran"
    for package in ("bindings/grid_rbd", "grid_codegen", "external/URDFParser", "external/RBDReference"):
        (checkout.root / package / "__init__.py").write_text(f"open({str(ran)!r}, 'w')\n")
    rc, out = guard(ROOT, path=checkout.path, cwd=tmp_path)
    assert rc == 1 and len(rows(out, "FAIL origin")) == 4 and "Nothing was imported" in out, out
    assert str(checkout.root / "bindings/grid_rbd") in out and not ran.exists(), out


def test_a_partial_path_mixes_two_checkouts(checkout, tmp_path):
    rc, out = guard(checkout.root, path=[checkout.root / "bindings", ROOT, ROOT / "external"], cwd=tmp_path)
    assert rc == 1 and rows(out, "PASS origin grid_rbd:"), out
    assert str(ROOT / "grid_codegen") in "".join(rows(out, "FAIL origin grid_codegen")), out


def test_a_checkout_on_the_path_shadows_the_installed_wheel(checkout, site, tmp_path):
    rc, out = guard(site, path=[*checkout.tree, site], cwd=tmp_path)
    assert rc == 1 and len(rows(out, "FAIL origin")) == 4 and str(checkout.root) in out, out


def test_a_missing_extension_is_named(checkout, tmp_path):
    checkout.core.unlink()
    rc, out = guard(checkout.root, path=checkout.path, cwd=tmp_path)
    assert rc == 1 and "no built extension" in out, out


def load_extension_from_elsewhere(checkout, folder):
    """An import hook, as an editable install has one, can hand out another file than the one beside the package."""
    other = folder / "other" / SO
    other.parent.mkdir()
    shutil.copy2(CORE, other)
    (folder / "record/grid_rbd_hook.py").write_text(
        "import importlib.util, sys\nclass Hook:\n"
        "    @staticmethod\n    def find_spec(name, path=None, target=None):\n"
        f"        return importlib.util.spec_from_file_location(name, {str(other)!r}) if name == 'grid_rbd._core' else None\n"
        "sys.meta_path.insert(0, Hook)\n")
    init = checkout.root / "bindings/grid_rbd/__init__.py"
    init.write_text(init.read_text().replace("from __future__ import annotations\n", "from __future__ import annotations\nimport grid_rbd_hook\n", 1))
    assert "import grid_rbd_hook" in init.read_text()
    return other


def test_an_extension_loaded_from_elsewhere_is_refused(checkout, tmp_path):
    other = load_extension_from_elsewhere(checkout, tmp_path)
    rc, out = guard(checkout.root, "--skip-generated", path=checkout.path, cwd=tmp_path)
    (line,) = rows(out, "FAIL origin grid_rbd._core")
    assert rc == 1 and str(other) in line, out


@pytest.mark.parametrize("name", ["wrapper_template.cu", "wrapper_common.cuh"])
def test_a_missing_template_is_named(checkout, tmp_path, name):
    (checkout.root / "bindings/grid_rbd" / name).unlink()
    rc, out = guard(checkout.root, "--skip-generated", path=checkout.path, cwd=tmp_path)
    (line,) = rows(out, "FAIL template")
    assert rc == 1 and name in line and "missing" in line, out


def test_a_root_that_holds_no_grid_is_refused(tmp_path):
    rc, out = guard(tmp_path, path=[], cwd=tmp_path)
    assert rc == 1 and "neither a GRiD checkout" in out, out


# ---- a stale extension ----

def test_a_stale_extension_with_a_new_file_time_is_caught_by_its_messages(checkout, tmp_path):
    make_stale(checkout.core)
    rc, out = guard(checkout.root, "--skip-generated", path=checkout.path, cwd=tmp_path)
    assert rc == 1 and rows(out, "PASS extension age"), out       # the file time alone would have passed it
    assert "it was built from other sources" in "".join(rows(out, "FAIL extension strings")), out
    assert "setup.py build_ext --inplace" in out


def test_an_extension_older_than_its_source_fails_unless_that_is_accepted_by_name(checkout, tmp_path):
    """A digest says which binary this is, not which sources built it, so it leaves the failure in place."""
    checkout.age_source(+10)
    rc, out = guard(checkout.root, "--skip-generated", path=checkout.path, cwd=tmp_path)
    assert rc == 1 and "is OLDER than" in "".join(rows(out, "FAIL extension age")), out
    digest = hashlib.sha256(CORE.read_bytes()).hexdigest()
    rc, out = guard(checkout.root, "--skip-generated", "--expect-core-sha256", digest[:12], path=checkout.path, cwd=tmp_path)
    assert rc == 1 and rows(out, "FAIL extension age") and rows(out, "PASS extension digest"), out
    rc, out = guard(checkout.root, "--skip-generated", "--accept-older-extension", path=checkout.path, cwd=tmp_path)
    assert rc == 0 and "accepted by --accept-older-extension" in "".join(rows(out, "WARN extension age")), out
    assert "that these sources build this extension" in "".join(rows(out, "NOT ESTABLISHED")), out


def test_an_edit_of_code_alone_never_reads_as_verified(checkout, tmp_path):
    """No message changed, so nothing short of a rebuild can see it, and the verdict has to say so."""
    text = checkout.source.read_text()
    assert text.count("rc >= 2000") == 1
    checkout.source.write_text(text.replace("rc >= 2000", "rc >= 3000"))
    digest = hashlib.sha256(CORE.read_bytes()).hexdigest()
    pin = ("--skip-generated", "--expect-core-sha256", digest)
    checkout.age_source(+10)                  # edited after the build: the file times tell
    rc, out = guard(checkout.root, *pin, path=checkout.path, cwd=tmp_path)
    assert rc == 1 and rows(out, "FAIL extension age"), out
    checkout.age_source(-10)                  # the old extension copied in again: nothing tells
    rc, out = guard(checkout.root, *pin, path=checkout.path, cwd=tmp_path)
    assert rc == 0 and rows(out, "ESTABLISHED: origin verified; binary identity verified"), out
    assert "that these sources build this extension" in "".join(rows(out, "NOT ESTABLISHED")), out
    assert "PASS" not in out.splitlines()[-1] and "matches a rebuild" not in out, out


def test_generated_regions_are_checked_in_the_checkout_and_not_in_the_working_directory(checkout, tmp_path):
    text = checkout.source.read_text()
    marker = "    // ── END GENERATED PYBIND METHOD BODIES ──"
    assert text.count(marker) == 1
    checkout.source.write_text(text.replace(marker, "    // edited by hand\n" + marker))
    checkout.age_source(-10)
    # From a clean checkout: `python -m` would find the clean generator and sources there first.
    rc, out = guard(checkout.root, path=checkout.path, cwd=ROOT)
    assert rc == 1 and "core_body_gen" in "".join(rows(out, "FAIL generated regions")), out
    assert rows(out, "PASS extension age") and rows(out, "PASS extension strings"), out


def test_a_digest_pin_and_a_too_short_one(checkout, tmp_path):
    digest = hashlib.sha256(CORE.read_bytes()).hexdigest()
    for pin in ("ef35345c", digest[:4]):
        rc, out = guard(checkout.root, "--skip-generated", "--expect-core-sha256", pin, path=checkout.path, cwd=tmp_path)
        assert rc == 1 and rows(out, "FAIL extension digest"), out


def test_a_rebuild_compares_bytes_and_settles_the_file_time(checkout, tmp_path):
    fresh = tmp_path / "fresh.so"
    shutil.copy2(CORE, fresh)
    (checkout.root / "setup.py").write_text(copying_setup(fresh))
    checkout.age_source(+10)
    rc, out = guard(checkout.root, "--skip-generated", "--rebuild-in", tmp_path / "one", path=checkout.path, cwd=tmp_path)
    assert rc == 0 and "equals" in "".join(rows(out, "PASS rebuild")) and rows(out, "WARN extension age"), out
    assert "matches a rebuild of these sources" in "".join(rows(out, "ESTABLISHED")) and "build this extension" not in out, out
    rc, out = guard(checkout.root, "--skip-generated", "--rebuild-in", tmp_path / "one", path=checkout.path, cwd=tmp_path)
    assert rc == 1 and "is not empty" in "".join(rows(out, "FAIL rebuild")), out
    make_stale(fresh)
    rc, out = guard(checkout.root, "--skip-generated", "--rebuild-in", tmp_path / "two", path=checkout.path, cwd=tmp_path)
    assert rc == 1 and "DIFFERS" in "".join(rows(out, "FAIL rebuild")), out
    (checkout.root / "setup.py").write_text("raise SystemExit('no compiler')\n")
    rc, out = guard(checkout.root, "--skip-generated", "--rebuild-in", tmp_path / "three", path=checkout.path, cwd=tmp_path)
    assert rc == 1 and "no compiler" in "".join(rows(out, "FAIL rebuild")), out


@pytest.mark.parametrize("change", ["extension", "module", "missing"])
def test_an_installed_file_that_changed_since_the_install(site, tmp_path, change):
    target = site / "grid_rbd" / (SO if change == "extension" else "_cache.py" if change == "module" else "py.typed")
    if change == "extension":
        make_stale(target)
    elif change == "module":
        target.write_text(target.read_text() + "# local edit\n")
    else:
        target.unlink()
    rc, out = guard(site, path=[site], cwd=tmp_path)
    assert rc == 1 and f"grid_rbd/{target.name}" in "".join(rows(out, "FAIL installed files")), out


def test_a_wheel_built_with_a_stale_extension_needs_the_sources_to_be_caught(site, tmp_path):
    """`python -m build --wheel` in a used tree ships what build/ holds, and RECORD then vouches for it."""
    make_stale(site / "grid_rbd" / SO)
    rewrite_record(site)
    rc, out = guard(site, path=[site], cwd=tmp_path)
    assert rc == 0 and rows(out, "PASS installed files"), out
    rc, out = guard(site, "--sources", ROOT, path=[site], cwd=tmp_path)
    assert rc == 1 and "it was built from other sources" in "".join(rows(out, "FAIL extension strings")), out


def add_a_message_the_compiler_drops(source):
    """A source message that no binary built from it holds, as for one behind a branch that cannot be reached."""
    source.write_text('static const char* never_used = "a message the compiler leaves out";\n' + source.read_text())


def test_an_equal_rebuild_outranks_a_message_the_compiler_dropped(checkout, tmp_path):
    fresh = tmp_path / "fresh.so"
    shutil.copy2(CORE, fresh)
    (checkout.root / "setup.py").write_text(copying_setup(fresh))
    add_a_message_the_compiler_drops(checkout.source)
    checkout.age_source(-10)
    rc, out = guard(checkout.root, "--skip-generated", path=checkout.path, cwd=tmp_path)
    (line,) = rows(out, "FAIL extension strings")
    assert rc == 1 and "or the compiler dropped them" in line and "--rebuild-in decides" in line, out
    rc, out = guard(checkout.root, "--skip-generated", "--rebuild-in", tmp_path / "one", path=checkout.path, cwd=tmp_path)
    assert rc == 0 and rows(out, "WARN extension strings") and "matches a rebuild of these sources" in "".join(rows(out, "ESTABLISHED")), out
    make_stale(fresh)          # these sources build another extension: still refused, and with every cause named
    rc, out = guard(checkout.root, "--skip-generated", "--rebuild-in", tmp_path / "two", path=checkout.path, cwd=tmp_path)
    assert rc == 1 and rows(out, "FAIL rebuild"), out
    assert "another pybind11" in out and "setup.py build_ext --inplace --force" in out, out


def test_the_rebuild_advice_is_for_the_extension_only(checkout, tmp_path):
    rc, out = guard(checkout.root, "--skip-generated", "--expect-version", "0.0.1", path=checkout.path, cwd=tmp_path)
    assert rc == 1 and "build_ext" not in out, out


# ---- a version from somewhere else ----

def test_expected_version(checkout, tmp_path):
    rc, out = guard(checkout.root, "--skip-generated", "--expect-version", "0.0.1", path=checkout.path, cwd=tmp_path)
    (fail,) = rows(out, "FAIL version")
    assert rc == 1 and "'0.0.1'" in fail and f"'{VERSION}'" in fail, out


def test_a_checkout_that_reports_the_version_of_a_foreign_install(checkout, tmp_path):
    """A checkout on PYTHONPATH of an environment that holds another grid-rbd reports that one's version."""
    foreign = metadata(tmp_path / "foreign", "0.0.1")
    path = [foreign.parent, *checkout.path]
    rc, out = guard(checkout.root, "--skip-generated", path=path, cwd=tmp_path)
    (fail,) = rows(out, "FAIL version")
    assert rc == 1 and "'0.0.1'" in fail and str(foreign) in fail, out
    assert len(rows(out, "PASS origin")) == 5 and rows(out, "WARN metadata"), out
    rc, out = guard(checkout.root, "--skip-generated", "--warn-version", path=path, cwd=tmp_path)
    assert rc == 0 and rows(out, "WARN version") and "the reported version" in "".join(rows(out, "NOT ESTABLISHED")), out


def test_wheel_metadata_shadowed_by_another_record(site, tmp_path):
    other = metadata(tmp_path / "other", "0.0.1").parent
    rc, out = guard(site, path=[other, site], cwd=tmp_path)
    assert rc == 1 and rows(out, "FAIL version") and rows(out, "FAIL metadata"), out


# ---- an option that would not be used ----

def test_an_option_for_the_other_kind_of_root_is_refused(checkout, site, tmp_path):
    rc, out = guard(checkout.root, "--sources", ROOT, path=checkout.path, cwd=tmp_path)
    assert rc == 1 and "--sources does not apply" in "".join(rows(out, "FAIL options")), out
    rc, out = guard(site, "--rebuild-in", tmp_path / "new", path=[site], cwd=tmp_path)
    assert rc == 1 and "--rebuild-in needs --sources" in "".join(rows(out, "FAIL options")), out


# ---- inside a running process ----

IN_PROCESS = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("loaded_origin", sys.argv[1])
origin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(origin)
if sys.argv[2] == "load":
    import grid_rbd._core, grid_codegen
declared = json.loads(sys.argv[3])
loaded = set(sys.modules)
try:
    print("\\n".join(origin.require_one_installation(declared)))
except origin.MixedInstallation as error:
    print("REFUSED", error)
assert not {"grid_rbd", "grid_codegen", "grid_assets"} & (set(sys.modules) - loaded), "looking must not import"
"""


def in_process(path, cwd, *, load=True, declared=None):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join(map(str, path)))
    run = subprocess.run([sys.executable, "-c", IN_PROCESS, str(IN_SESSION), "load" if load else "look", json.dumps(declared or {})],
                         cwd=cwd, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


@pytest.mark.parametrize("load", [True, False], ids=["loaded", "not-yet-loaded"])
def test_in_process_report_of_one_checkout(checkout, tmp_path, load):
    shutil.copytree(ROOT / "grid_assets", checkout.root / "grid_assets", ignore=shutil.ignore_patterns("robots", "__pycache__"))
    out = in_process(checkout.path, tmp_path, load=load)
    assert "REFUSED" not in out and f"_core sha256 {hashlib.sha256(CORE.read_bytes()).hexdigest()}" in out, out
    state = "loaded from" if load else "would load from"
    for line in (f"grid_rbd {state} {checkout.root / 'bindings/grid_rbd'}", f"grid_codegen {state} {checkout.root / 'grid_codegen'}",
                 f"grid_assets would load from {checkout.root / 'grid_assets'}", f"grid_rbd._core {state} {checkout.core}"):
        assert line in out, out


def test_in_process_sees_the_mix_that_the_separate_guard_cannot(checkout, site, tmp_path):
    """The wheel on PYTHONPATH and a checkout first on this process's own path: what pytest in a checkout does."""
    rc, out = guard(site, path=[site], cwd=checkout.root)
    assert rc == 0, out                                 # another process, another path: nothing to see
    out = in_process([site], checkout.root)             # -c puts the working directory first, as python -m pytest does
    assert "REFUSED" in out, out
    assert f"{site}: RBDReference, URDFParser, grid_rbd, grid_rbd._core" in out, out
    assert f"{checkout.root}: grid_codegen" in out, out


def test_in_process_takes_a_declared_mix_and_only_that_one(checkout, site, tmp_path):
    out = in_process([site], checkout.root, declared={"grid_codegen": str(checkout.root)})
    assert "REFUSED" not in out and "grid_codegen declared from" in out, out
    out = in_process([site], checkout.root, declared={"grid_codegen": str(tmp_path / "elsewhere")})
    assert "REFUSED" in out and "declared from" in out, out
    out = in_process([site], checkout.root, declared={"grid_codegen": str(checkout.root), "grid_assets": str(checkout.root)})
    assert "REFUSED" in out and "grid_assets was declared" in out, out          # a declaration that no longer applies
    out = in_process([site], checkout.root, declared={"numpy": "/"})
    assert "REFUSED" in out and "numpy" in out, out


def test_in_process_sees_an_extension_loaded_from_elsewhere(checkout, tmp_path):
    other = load_extension_from_elsewhere(checkout, tmp_path)
    out = in_process(checkout.path, tmp_path)
    assert "REFUSED" in out and f"grid_rbd._core loaded from {other}" in out, out


def test_in_process_reports_what_is_absent(tmp_path):
    (tmp_path / "bare").mkdir()
    blank = "import sys\nsys.meta_path[:] = [f for f in sys.meta_path if 'editable' not in repr(f).lower()]\n"
    env = {**{k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, "PYTHONDONTWRITEBYTECODE": "1"}
    run = subprocess.run([sys.executable, "-S", "-c", blank + IN_PROCESS, str(IN_SESSION), "look", "{}"],
                         cwd=tmp_path / "bare", env=env, capture_output=True, text=True)
    assert run.returncode == 0 and "grid_rbd not found" in run.stdout and "REFUSED" not in run.stdout, run.stdout + run.stderr


def test_the_session_part_never_imports_the_bindings():
    """test/conftest.py may import it, and what conftest imports is an input of every GPU shard."""
    from test.shard_inputs import _references

    names, members, _, unresolved, _ = _references("tools/loaded_origin.py", IN_SESSION.read_bytes())
    assert not [n for n in names | members if n.startswith("grid_")] and not unresolved
