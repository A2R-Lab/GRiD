"""A consumer store entry is keyed by the content of the headers GRiD ships, not by where grid_rbd is installed.

Every consumer unit is compiled with GRiD's own include directories on the command line: the static
collision header and GLASS. Until 0.7.8 the content key, the object keys and the dependency record
carried those directories as paths, so the same wheel installed at another path (a new virtual
environment) compiled every consumer entry again although no byte it compiles had changed
(night/w3-p1/log/a8store-build-moved-site-plain-a8.log). The keys now name these directories by what
they are; the bytes of every header a unit includes are still in the dependency record, digest by
digest, and the consumer's own include directories are still paths.

The stand-in compile command and dependency scan here are shaped like the real ones: the command
carries GRiD's include directories, and the scan reports the headers a unit includes from them with
their digests. `test/python_wrappers/test_consumer_artifact.py` does the same with nvcc.
"""
import hashlib
import itertools
import json
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from grid_assets import robot_urdf
from grid_rbd import _artifacts as artifacts
from test._consumer_model_fixture import FakeToolchain, generate_metadata_header
from test.test_consumer_entry_identity import _fresh_interpreter, _probe


def _row(path):
    return {"path": str(path), "resolved_path": str(Path(path).resolve()), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


@pytest.fixture
def install(tmp_path, monkeypatch):
    """A consumer build whose GRiD headers live in an "installation" that can be moved or changed."""
    work = tmp_path / "work"
    (work / "include").mkdir(parents=True)
    (work / "include" / "own.h").write_text("// the consumer's own header\n")
    (work / "kernel.cu").write_text("// consumer source\n")
    serial, lock = itertools.count(), threading.Lock()
    state = SimpleNamespace(cache=tmp_path / "cache", work=work, generated=0, compiled=0, objects=[], site=None)

    def at(name):
        """An installation directory with the two header trees GRiD ships, byte-identical each time."""
        site = tmp_path / name
        (site / "grid_codegen" / "collision").mkdir(parents=True)
        (site / "grid_codegen" / "collision" / "grid_collision_geometry.cuh").write_text("// collision geometry\n")
        (site / "GLASS" / "src" / "base").mkdir(parents=True)
        (site / "GLASS" / "glass.cuh").write_text("// glass\n")
        (site / "GLASS" / "src" / "base" / "dot.cuh").write_text("// glass dot\n")
        return site

    def use(site):
        state.site = site
        monkeypatch.setattr(artifacts, "_collision_include_dir", lambda: site / "grid_codegen" / "collision")
        monkeypatch.setattr(artifacts, "_glass_include_dirs", lambda: [site / "GLASS", site / "GLASS" / "src"])

    monkeypatch.setattr(artifacts, "artifact_identity", lambda arch: {
        "numerics": artifacts._cache._NUMERICS, "key_schema": artifacts._KEY_SCHEMA,
        "artifact_schema": artifacts.ARTIFACT_SCHEMA, "cuda_arch": arch})
    # As _compile_command builds it: the staging directory, GRiD's own directories, then the consumer's.
    monkeypatch.setattr(artifacts, "_compile_command", lambda gen, arch, incs, defs, toolchain: [
        "fake-nvcc", f"-I{gen}", f"-I{artifacts._collision_include_dir()}",
        *(f"-I{d}" for d in artifacts._glass_include_dirs()), *(f"-I{d}" for d in incs), *(f"-D{d}" for d in defs),
        *toolchain.compile_flags()])
    monkeypatch.setattr(artifacts, "_toolchain_tag", lambda: "fake-toolchain")
    monkeypatch.setattr(artifacts, "_validate_python_exports", lambda *a: None)
    monkeypatch.setattr(artifacts, "resolve_consumer_toolchain", lambda extra, link: FakeToolchain(extra, link))

    def scan(gen, sources, command, toolchain=None):
        """As discover_dependencies reports it: every header the unit includes, by path and digest."""
        gen, site = Path(gen), state.site
        included = [site / "grid_codegen" / "collision" / "grid_collision_geometry.cuh", site / "GLASS" / "glass.cuh",
                    site / "GLASS" / "src" / "base" / "dot.cuh", work / "include" / "own.h"]
        generated = {"path": "@generated/grid.cuh", "resolved_path": "@generated/grid.cuh",
                     "sha256": hashlib.sha256((gen / "grid.cuh").read_bytes()).hexdigest()}
        return {"schema": 1, "mode": "nvcc-MM", "units": {
            str(s): sorted([generated, _row(s), *map(_row, included)], key=lambda row: row["path"]) for s in sources}}

    monkeypatch.setattr(artifacts, "discover_dependencies", scan)

    def generate(urdf, opts, out):
        with lock:
            state.generated += 1
        generate_metadata_header(urdf, opts, out)

    def build(gen, sources, headers, cmd, flags, out, objects, reuse_objects, **kw):
        with lock:
            state.compiled += 1
        state.objects.append([artifacts._unit_object_key(unit, gen, headers, cmd, python_abi=kw["python_abi"],
                                                         toolchain=kw["toolchain"].identity,
                                                         dependencies=kw["dependencies"]["units"][str(unit)])
                              for unit in sources])
        out.write_text(json.dumps({"nv": json.loads((gen / "model_descriptor.json").read_text())["nv"],
                                   "headers": [Path(row["resolved_path"]).name for rows in kw["dependencies"]["units"].values() for row in rows],
                                   "link": next(serial)}))
        return {"compiled_units": 1, "units": {}}

    monkeypatch.setattr(artifacts, "generate_grid_cuh", generate)
    monkeypatch.setattr(artifacts, "_build", build)
    state.at, state.use = at, use
    state.build = lambda name="iiwa14", **kw: artifacts.build_artifact(
        "probe", name, robot_urdf("iiwa14"), sources=[work / "kernel.cu"], include_dirs=[work / "include"],
        cuda_arch=120, cache_dir=state.cache, **kw)
    state.root = state.cache / "consumers" / "probe"
    return state


def _counts(install):
    return install.generated, install.compiled


def test_same_installation_at_another_path_reuses_the_entry_and_its_objects(install):
    install.use(install.at("site A"))
    first = install.build()
    assert first.compiled and _counts(install) == (1, 1)
    install.use(install.at("another place/site B"))
    plan = install.build(plan_only=True)
    assert plan["cached"] and plan["stale_reasons"] == [] and plan["content_key"] == first.content_key
    again = install.build()
    assert not again.compiled and again.content_key == first.content_key and _counts(install) == (1, 1)
    assert again.meta == first.meta and _probe(again)["link"] == _probe(first)["link"]
    # Found by content as well, when the pointer is not there; and the objects have the same keys.
    shutil.rmtree(install.root / "bykey")
    by_content = install.build()
    assert not by_content.compiled and by_content.content_key == first.content_key and _counts(install) == (2, 1)
    forced = install.build(force_rebuild=True)
    assert forced.content_key == first.content_key and install.objects[-1] == install.objects[0]


def test_record_and_keys_name_the_shipped_headers_not_the_installation(install):
    site = install.at("site A")
    install.use(site)
    built = install.build()
    record = json.dumps(built.meta["dependencies"]) + json.dumps(json.loads((built.store_dir / "meta.json").read_text())["dependencies"])
    assert str(site) not in record and "site A" not in record
    rows = built.meta["dependencies"]["units"][str(install.work / "kernel.cu")]
    assert [row["path"] for row in rows] == sorted(row["path"] for row in rows)
    named = {row["path"]: row for row in rows}
    assert {"@GLASS/glass.cuh", "@GLASS/src/base/dot.cuh", "@grid_codegen/collision/grid_collision_geometry.cuh",
            "@generated/grid.cuh"} <= set(named)
    assert named["@GLASS/glass.cuh"]["resolved_path"] == "@GLASS/glass.cuh"
    assert named["@GLASS/glass.cuh"]["sha256"] == hashlib.sha256(b"// glass\n").hexdigest()
    # The consumer's own files keep their paths: where they are is the consumer's business.
    assert str(install.work / "include" / "own.h") in named and str(install.work / "kernel.cu") in named


@pytest.mark.parametrize("header", ["grid_codegen/collision/grid_collision_geometry.cuh", "GLASS/glass.cuh",
                                    "GLASS/src/base/dot.cuh"])
@pytest.mark.parametrize("where", ["in place", "at another path"])
def test_one_byte_changed_in_a_shipped_header_is_another_entry(install, header, where):
    """Two GRiD versions at one path, or anywhere: what they ship decides, byte for byte."""
    install.use(install.at("site A"))
    first = install.build()
    site = install.site if where == "in place" else install.at("site B")
    install.use(site)
    (site / header).write_text((site / header).read_text() + " ")
    plan = install.build(plan_only=True)
    assert not plan["cached"] and plan["stale_reasons"] == ["dependencies: selected files or contents changed (or no capture recorded)"]
    changed = install.build()
    assert changed.compiled and changed.content_key != first.content_key and _counts(install) == (2, 2)
    assert install.objects[-1] != install.objects[0], "the object is another one too"
    assert not install.build().compiled
    # Back to the first bytes: the first entry is still there and is reused.
    (site / header).write_text((site / header).read_text()[:-1])
    back = install.build()
    assert not back.compiled and back.content_key == first.content_key and _counts(install) == (3, 2)


def test_consumers_own_include_directory_at_another_path_is_still_another_build(install):
    install.use(install.at("site A"))
    first = install.build()
    moved = install.work / "moved" / "include"
    shutil.copytree(install.work / "include", moved)
    other = artifacts.build_artifact("probe", "iiwa14", robot_urdf("iiwa14"), sources=[install.work / "kernel.cu"],
                                     include_dirs=[moved], cuda_arch=120, cache_dir=install.cache)
    assert other.compiled and other.content_key != first.content_key


def test_shipped_header_shadowed_by_a_consumer_directory_is_named_by_its_path(install, monkeypatch):
    """A file of the same name found elsewhere is not the shipped one, whatever it is called."""
    install.use(install.at("site A"))
    first = install.build()
    shadow = install.work / "include" / "glass.cuh"
    shadow.write_text("// glass\n")       # the same bytes, another file
    scan = artifacts.discover_dependencies

    def shadowed(gen, sources, command, toolchain=None):
        found = scan(gen, sources, command, toolchain)
        for rows in found["units"].values():
            rows[:] = sorted([row for row in rows if not row["path"].endswith("GLASS/glass.cuh")] + [_row(shadow)],
                             key=lambda row: row["path"])
        return found

    monkeypatch.setattr(artifacts, "discover_dependencies", shadowed)
    assert not install.build(plan_only=True)["cached"]
    other = install.build()
    assert other.compiled and other.content_key != first.content_key
    assert str(shadow) in json.dumps(other.meta["dependencies"])


def test_entry_keyed_by_installation_paths_is_built_once_more_and_then_reused(install, monkeypatch):
    """What a store built before this change holds (wheel a8): paths in the key and in the record."""
    install.use(install.at("site A"))
    with monkeypatch.context() as before:
        before.setattr(artifacts, "_package_include_dirs", lambda: [])
        old = install.build()
        assert str(install.site) in json.dumps(old.meta["dependencies"])
        assert not install.build().compiled and _counts(install) == (1, 1)
    plan = install.build(plan_only=True)
    assert not plan["cached"] and plan["stale_reasons"] == ["dependencies: selected files or contents changed (or no capture recorded)"]
    assert artifacts.load_artifact("probe", "iiwa14", cache_dir=install.cache, cuda_arch=120).content_key == old.content_key
    new = install.build()
    assert new.compiled and new.content_key != old.content_key and _counts(install) == (2, 2)
    assert not install.build().compiled and install.build(plan_only=True)["cached"] and _counts(install) == (2, 2)
    assert _fresh_interpreter(install, "iiwa14")["key"] == new.content_key
    assert (install.root / "store" / old.content_key / "artifact.so").is_file(), "the old entry is left for gc"


def test_no_shipped_header_exposes_its_own_path_to_the_code_it_compiles():
    """What makes naming the shipped directories safe: nothing they hold branches on where it is.
    A failed `assert` in a GLASS header prints the path of the file it is expanded in, as one in
    the generated header prints its staging path; that text is all the installation can change.
    A header that started to use its path as a value would have to be keyed by path again."""
    import re
    forbidden = re.compile(r"__FILE__|__BASE_FILE__|__FILE_NAME__|__builtin_FILE|source_location|__INCLUDE_LEVEL__")
    # The headers a wheel carries: GLASS as the identity hashes it, and the collision header.
    glass_root, glass = artifacts._cache._glass_files()
    assert glass_root is not None and Path(glass_root) == artifacts._glass_include_dirs()[0]
    shipped = [*glass, *sorted(artifacts._collision_include_dir().glob("*.cuh"))]
    assert len(shipped) > 50 and any(path.name == "grid_collision_geometry.cuh" for path in shipped)
    for path in shipped:
        assert not forbidden.search(path.read_text(errors="replace")), f"{path} reads its own path"


# ─── from the independent review of December 23: properties that held only by reading ──────────

def test_installation_reached_through_a_symlink_is_the_same_installation(install, tmp_path):
    real = install.at("site A")
    install.use(real)
    first = install.build()
    link = tmp_path / "linked site"
    link.symlink_to(real, target_is_directory=True)
    install.use(link)       # the compiler spells the headers through the link and resolves them to the real tree
    plan = install.build(plan_only=True)
    assert plan["cached"] and plan["stale_reasons"] == []
    again = install.build()
    assert not again.compiled and again.content_key == first.content_key and _counts(install) == (1, 1)
    rows = again.meta["dependencies"]["units"][str(install.work / "kernel.cu")]
    assert not [row for row in rows if "site" in row["path"] + row["resolved_path"]]


def test_directory_whose_path_only_begins_like_a_shipped_one_keeps_its_path(install):
    """`<site>/GLASSx` is not inside `<site>/GLASS`: a consumer's header there is the consumer's."""
    site = install.at("site A")
    install.use(site)
    beside = site / "GLASSx"
    beside.mkdir()
    (beside / "glass.cuh").write_text("// not glass\n")
    neutral = artifacts._installation_neutral({"schema": 1, "mode": "nvcc-MM", "units": {"unit": [
        _row(beside / "glass.cuh"), _row(site / "GLASS" / "glass.cuh"), _row(site / "GLASS" / "src" / "base" / "dot.cuh")]}})
    rows = {row["path"]: row["resolved_path"] for row in neutral["units"]["unit"]}
    assert rows == {str(beside / "glass.cuh"): str(beside / "glass.cuh"), "@GLASS/glass.cuh": "@GLASS/glass.cuh",
                    "@GLASS/src/base/dot.cuh": "@GLASS/src/base/dot.cuh"}


def test_shipped_include_directories_enter_the_key_by_name_in_their_place_in_the_order(install):
    """Named, not dropped: which shipped directory is searched, and before or after the consumer's,
    decides which header a unit gets."""
    import hashlib as _hashlib
    site = install.at("site A")
    install.use(site)
    collision, glass, glass_src = (f"-I{path}" for _, path in sorted(artifacts._package_include_dirs()))
    gen, own = "/staging", "-I/consumer/include"

    def key(command):
        h = _hashlib.sha256()
        artifacts._hash_compile_flags(h, ["nvcc", f"-I{gen}", *command], Path(gen))
        return h.hexdigest()

    whole = key([collision, glass, glass_src, own])
    assert whole == key([collision, glass, glass_src, own])
    assert whole != key([glass, glass_src, own]), "the collision directory left out"
    assert whole != key([collision, glass_src, own]), "a GLASS directory left out"
    assert whole != key([collision, glass, glass_src]) and whole != key([own, collision, glass, glass_src])
    assert whole != key([glass, collision, glass_src, own]), "another order among the shipped ones"
    install.use(install.at("site B"))
    moved = [f"-I{path}" for _, path in sorted(artifacts._package_include_dirs())]
    assert key([*moved, own]) == whole, "and the same key wherever the installation is"
