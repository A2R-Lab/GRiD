"""An ordinary build reuses a consumer store entry only when the request, the stored header, the
record and the artifact belong together.

`test_consumer_entry_identity.py` covers an entry copied from another robot: its record names the
key it was published under, and a named load also asks the manifest. Its own residual
(`night/w1-a/log/residual-edited-record.log`, December 22): when the copied record is then edited
to name its new place, a named load still refuses it, but `build_artifact` planned it as cached,
reported a hit, and returned a 12-velocity robot for a 7-velocity request. The cases here are
that one and its relatives: a copy from another build of the same model, a header changed in
place, a pointer that leads to another request's entry. Each must be planned stale and rebuilt
by an ordinary build, on both lookups (the pointer, and the content key after generation), when
it lands during a build, and for a new process afterwards.

The stand-in compiler records what it was given, so the robot and the build behind a name can be
read back without nvcc or a GPU. The store is trusted: nothing here claims to detect an artifact
whose bytes were made to deceive.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from grid_assets import robot_urdf
from grid_rbd import _artifacts as artifacts
from test._consumer_model_fixture import FakeToolchain, compile_command, generate_metadata_header
from test.test_consumer_entry_identity import _copy_over, _edit_record, _fresh_interpreter, _probe


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Two robots and several builds of one of them, with real descriptors and headers. Unlike the
    stand-in of test_consumer_entry_identity, the compile command carries the include directories,
    the defines and the toolchain's flags as the real one does, so they reach the content key."""
    work = tmp_path / "work"
    work.mkdir()
    serial, lock = itertools.count(), threading.Lock()
    state = SimpleNamespace(cache=tmp_path / "cache", aside=tmp_path / "aside", work=work, generated=0,
                            compiled=0, reuse_objects=[], during_build=None)
    monkeypatch.setattr(artifacts, "artifact_identity", lambda arch: {
        "numerics": artifacts._cache._NUMERICS, "key_schema": artifacts._KEY_SCHEMA,
        "artifact_schema": artifacts.ARTIFACT_SCHEMA, "cuda_arch": arch})
    monkeypatch.setattr(artifacts, "_compile_command", compile_command)
    monkeypatch.setattr(artifacts, "_toolchain_tag", lambda: "fake-toolchain")
    monkeypatch.setattr(artifacts, "_validate_python_exports", lambda *a: None)
    monkeypatch.setattr(artifacts, "resolve_consumer_toolchain", lambda extra, link: FakeToolchain(extra, link))
    monkeypatch.setattr(artifacts, "discover_dependencies", lambda gen, sources, *a: {
        "schema": 1, "mode": "nvcc-MM", "units": {str(s): [] for s in sources}})

    def generate(urdf, opts, out):
        with lock:
            state.generated += 1
        generate_metadata_header(urdf, opts, out)
        if opts.get("dtype") == "float64":      # the real generator emits another header for it
            out.write_text(out.read_text() + "// T = double\n")

    def build(gen, sources, headers, cmd, flags, out, objects, reuse_objects, **kw):
        with lock:
            state.compiled += 1
            state.reuse_objects.append(reuse_objects)
        # Like nvcc: the header, the sources and the flags decide what the library does, and no
        # two links of the same inputs give the same bytes.
        out.write_text(json.dumps({
            "nv": json.loads((gen / "model_descriptor.json").read_text())["nv"],
            "double": (gen / "grid.cuh").read_text().endswith("// T = double\n"),
            "source": sources[0].read_text(), "headers": [h.read_text() for h in headers],
            "command": [a for a in cmd[1:] if a != f"-I{gen}"], "link_flags": list(flags), "link": next(serial),
            "host": kw["toolchain"].identity, "toolchain": artifacts._toolchain_tag()}))
        if state.during_build is not None:
            state.during_build(gen)
        return {"compiled_units": 1, "units": {}}

    monkeypatch.setattr(artifacts, "generate_grid_cuh", generate)
    monkeypatch.setattr(artifacts, "_build", build)

    def request(name, robot="iiwa14", source="kernel", urdf=None, **kw):
        path = work / f"{source}.cu"
        if not path.exists():
            path.write_text(f"// consumer source {source}\n")
        return artifacts.build_artifact("probe", name, urdf or robot_urdf(robot), sources=[path], cuda_arch=120,
                                        cache_dir=state.cache, **kw)

    state.build = request
    state.load = lambda name, **kw: artifacts.load_artifact("probe", name, cache_dir=state.cache, cuda_arch=120, **kw)
    state.root = state.cache / "consumers" / "probe"
    return state


def _counts(store):
    return store.generated, store.compiled


def _name_its_place(entry_dir):
    """The second half of the residual: the copied record is edited to name the entry it now sits in."""
    _edit_record(entry_dir, content_key=Path(entry_dir).name)


def _sound_afterwards(store, name, key, **request):
    """One repair, not two: the next plan, build and process use what the repair left."""
    before = _counts(store)
    plan = store.build(name, plan_only=True, **request)
    assert plan["cached"] and plan["stale_reasons"] == [] and plan["content_key"] == key
    assert not store.build(name, **request).compiled and _counts(store) == before
    assert _fresh_interpreter(store, name)["key"] == key


# ─── the residual: another robot's entry, its record edited to name its new place ─────────────

@pytest.mark.parametrize("manifest", ["kept", "lost"])
@pytest.mark.parametrize("lookup", ["pointer", "content key"])
def test_copied_entry_whose_record_names_its_new_place_is_planned_stale_and_rebuilt(store, monkeypatch, manifest, lookup):
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    assert (_probe(arm)["nv"], _probe(dog)["nv"]) == (7, 12)
    _copy_over(store, dog, arm)
    _name_its_place(arm.store_dir)
    if manifest == "lost":
        # Without the list there is no second witness outside the entry: only the request is left.
        (store.root / "manifest.json").unlink()
    plan = store.build("iiwa14", plan_only=True)
    assert not plan["cached"] and plan["content_key"] is None and plan["store_dir"] is None and plan["would"] != "load"
    assert any("stored header is not the one" in reason for reason in plan["stale_reasons"]), plan["stale_reasons"]
    before = _counts(store)
    with monkeypatch.context() as patch:
        if lookup == "content key":
            patch.setattr(artifacts, "keymap_lookup", lambda *a: None)
        rebuilt = store.build("iiwa14")          # no force_rebuild
    assert rebuilt.compiled and _counts(store) == (before[0] + 1, before[1] + 1)
    assert store.reuse_objects[-1] is True, "a repair links from the object cache, it is not a forced rebuild"
    assert rebuilt.content_key == arm.content_key
    assert (_probe(rebuilt)["nv"], rebuilt.model_descriptor["nv"]) == (7, 7)
    assert _probe(store.load("iiwa14"))["nv"] == 7
    reloaded = _fresh_interpreter(store, "iiwa14")
    assert (reloaded["nv"], reloaded["probe"]["nv"], reloaded["key"]) == (7, 7, arm.content_key)
    _sound_afterwards(store, "iiwa14", arm.content_key)
    # The entry the copy came from is untouched and still loads as itself.
    assert _probe(store.build("go2", robot="go2"))["nv"] == 12 and not store.build("go2", robot="go2").compiled
    if manifest == "kept":
        assert _probe(store.load("go2"))["nv"] == 12


@pytest.mark.parametrize("moment", ["while it compiles", "after its last look, before it publishes"])
def test_edited_copy_that_lands_during_the_build_is_replaced_before_it_is_adopted(store, monkeypatch, moment):
    """Replacement: nothing was in the entry when this build looked."""
    dog = store.build("go2", robot="go2")
    arm_key = store.build("iiwa14").content_key
    entry = store.root / "store" / arm_key
    shutil.rmtree(entry)
    publish = artifacts.publish_entry

    def copy_lands(*_):
        if not entry.exists():
            shutil.copytree(dog.store_dir, entry)
            _name_its_place(entry)

    def publish_after_the_copy(staged, target, artifact, *, force=False):
        copy_lands()
        return publish(staged, target, artifact, force=force)

    if moment == "while it compiles":
        store.during_build = copy_lands
    else:
        monkeypatch.setattr(artifacts, "publish_entry", publish_after_the_copy)
    built = store.build("iiwa14")
    store.during_build = None
    assert built.content_key == arm_key and built.compiled
    assert (_probe(built)["nv"], built.model_descriptor["nv"], _probe(store.load("iiwa14"))["nv"]) == (7, 7, 7)
    monkeypatch.undo()
    assert _fresh_interpreter(store, "iiwa14")["probe"]["nv"] == 7


def test_two_builders_that_meet_the_same_edited_copy_leave_one_sound_repair(store):
    """Concurrent replacement: the second to publish keeps the first one's repair."""
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    _name_its_place(arm.store_dir)
    both_building, first_done, order, links = threading.Barrier(2), threading.Event(), itertools.count(), []

    def wait_for_the_other(gen):
        mine = next(order)
        links.append((mine, json.loads((gen / "artifact.so").read_text())["link"]))
        both_building.wait(timeout=20)
        if mine:
            assert first_done.wait(timeout=20)

    def build(_):
        try:
            return store.build("iiwa14")
        finally:
            first_done.set()

    store.during_build = wait_for_the_other
    before = store.compiled
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(build, range(2)))
    store.during_build = None
    assert store.compiled == before + 2
    kept = store.load("iiwa14")
    assert _probe(kept)["link"] == dict(links)[0], "the first repair stays in the entry"
    assert {r.meta["model_association"]["artifact_sha256"] for r in results} == {
        kept.meta["model_association"]["artifact_sha256"]}
    assert _probe(kept)["nv"] == 7 and all(_probe(r)["nv"] == 7 for r in results)
    _sound_afterwards(store, "iiwa14", arm.content_key)


# ─── a copy from another build of the same model: the header is the same ──────────────────────

ENVIRONMENT = {"shared kernel flags": ("GRID_NVCC_FP_FLAGS", "ieee"), "device list": ("GRID_RBD_CUDA_ARCHS", "90,120")}


def _two_builds(store, differing):
    """Two builds of iiwa14 that differ in one compile input. The generated header is the same."""
    include = store.work / "include"
    include.mkdir(exist_ok=True)
    declared = store.work / "declared.h"
    one = dict(source="kernel")
    other = dict(source="kernel")
    if differing == "source file":
        other["source"] = "other"
    elif differing == "source text":
        built_one = store.build("one", **one)
        (store.work / "kernel.cu").write_text("// consumer source kernel, edited\n")
        built_other = store.build("other", **other)
        (store.work / "kernel.cu").write_text("// consumer source kernel\n")
        return built_one, built_other, one
    elif differing == "define":
        one["defines"], other["defines"] = ["MODE=1"], ["MODE=2"]
    elif differing == "include directory":
        other["include_dirs"] = [include]
    elif differing == "link flag":
        one["link_flags"], other["link_flags"] = ["-lone"], ["-lother"]
    elif differing == "extra flag":
        one["extra_flags"], other["extra_flags"] = ["-use_fast_math"], ["-use_fast_math", "-DXF=1"]
    elif differing in ("host compiler", "toolchain version"):
        # Both reach the content key and neither is an argument: the other build is made under them.
        built_one = store.build("one", **one)
        host, tag = FakeToolchain.identity, artifacts._toolchain_tag
        try:
            if differing == "host compiler":
                FakeToolchain.identity = {"host": "another-g++", "family": "fake"}
            else:
                artifacts._toolchain_tag = lambda: "another nvcc, another GLASS"
            built_other = store.build("other", **other)
        finally:
            FakeToolchain.identity, artifacts._toolchain_tag = host, tag
        return built_one, built_other, one
    elif differing in ENVIRONMENT:
        # Read from the environment by every build; the other one is made under another value.
        built_one = store.build("one", **one)
        name, value = ENVIRONMENT[differing]
        assert name not in os.environ
        os.environ[name] = value
        try:
            built_other = store.build("other", **other)
        finally:
            del os.environ[name]
        return built_one, built_other, one
    elif differing == "declared header":
        declared.write_text("// one\n")
        built_one = store.build("one", headers=[declared], **one)
        declared.write_text("// other\n")
        built_other = store.build("other", headers=[declared], **other)
        declared.write_text("// one\n")
        return built_one, built_other, dict(one, headers=[declared])
    return store.build("one", **one), store.build("other", **other), one


def _what_was_built(artifact):
    probe = _probe(artifact)
    return probe["source"], probe["headers"], probe["command"], probe["link_flags"], probe["host"], probe["toolchain"]


@pytest.mark.parametrize("lookup", ["pointer", "content key"])
@pytest.mark.parametrize("differing", ["source file", "source text", "define", "include directory", "link flag",
                                       "declared header", "extra flag", "host compiler", "toolchain version",
                                       *ENVIRONMENT])
def test_copy_from_another_build_of_the_same_model_is_rebuilt_for_this_request(store, monkeypatch, differing, lookup):
    one, other, request = _two_builds(store, differing)
    assert one.content_key != other.content_key and one.header.read_bytes() == other.header.read_bytes()
    assert one.meta["model_association"]["descriptor_id"] == other.meta["model_association"]["descriptor_id"]
    wanted = _what_was_built(one)
    assert wanted != _what_was_built(other)
    _copy_over(store, other, one)
    _name_its_place(one.store_dir)
    plan = store.build("one", plan_only=True, **request)
    # Another source file also changes the dependency capture, and another host compiler the
    # identity record, which are compared before the record's build inputs.
    reason = {"source file": "dependencies:", "host compiler": "host_cxx:"}.get(differing, "build inputs:")
    assert not plan["cached"] and any(r.startswith(reason) for r in plan["stale_reasons"]), plan["stale_reasons"]
    with monkeypatch.context() as patch:
        if lookup == "content key":
            patch.setattr(artifacts, "keymap_lookup", lambda *a: None)
        rebuilt = store.build("one", **request)
    assert rebuilt.compiled and rebuilt.content_key == one.content_key
    assert _what_was_built(rebuilt) == wanted == _what_was_built(store.load("one"))
    _sound_afterwards(store, "one", one.content_key, **request)


@pytest.mark.parametrize("lookup", ["pointer", "content key"])
@pytest.mark.parametrize("differing", ["extra flag", "host compiler", "toolchain version", *ENVIRONMENT])
def test_copy_of_another_build_beside_this_entrys_own_identity_record_is_rebuilt(store, monkeypatch, differing, lookup):
    """As above, but the identity record of the place is kept (it states this request's compilers
    and flags), so only what the entry's own record states of its build inputs can tell."""
    one, other, request = _two_builds(store, differing)
    wanted = _what_was_built(one)
    assert wanted != _what_was_built(other)
    identity = (one.store_dir / "build_inputs.json").read_bytes()
    _copy_over(store, other, one)
    (one.store_dir / "build_inputs.json").write_bytes(identity)
    _name_its_place(one.store_dir)
    plan = store.build("one", plan_only=True, **request)
    assert not plan["cached"] and plan["stale_reasons"][0].startswith("build inputs:"), plan["stale_reasons"]
    with monkeypatch.context() as patch:
        if lookup == "content key":
            patch.setattr(artifacts, "keymap_lookup", lambda *a: None)
        rebuilt = store.build("one", **request)
    assert rebuilt.compiled and rebuilt.content_key == one.content_key
    assert _what_was_built(rebuilt) == wanted == _what_was_built(store.load("one"))
    _sound_afterwards(store, "one", one.content_key, **request)


def test_record_that_does_not_state_its_build_inputs_is_relinked_once(store):
    first = store.build("iiwa14", defines=["MODE=1"])
    _edit_record(first.store_dir, defines=None)
    plan = store.build("iiwa14", defines=["MODE=1"], plan_only=True)
    assert not plan["cached"] and any("build inputs" in r and "defines" in r for r in plan["stale_reasons"])
    rebuilt = store.build("iiwa14", defines=["MODE=1"])
    assert rebuilt.compiled and store.reuse_objects[-1] is True and rebuilt.meta["defines"] == ["MODE=1"]
    _sound_afterwards(store, "iiwa14", first.content_key, defines=["MODE=1"])


# ─── the stored header itself ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("lookup", ["pointer", "content key"])
def test_header_changed_in_place_with_its_digest_rewritten_in_the_record_is_rebuilt(store, monkeypatch, lookup):
    """The record, the descriptor and the header agree with each other. Only the entry's key,
    computed from the header this request generates, says the header is not that one."""
    first = store.build("iiwa14")
    original = first.header.read_bytes()
    first.header.write_bytes(original + b"// changed in the store\n")
    association = dict(first.meta["model_association"], header_sha256=hashlib.sha256(first.header.read_bytes()).hexdigest())
    _edit_record(first.store_dir, model_association=association)
    assert artifacts.validate_model_association(first.store_dir, json.loads((first.store_dir / "meta.json").read_text()),
                                                "artifact.so")["nv"] == 7, "the entry agrees with itself"
    plan = store.build("iiwa14", plan_only=True)
    assert not plan["cached"] and any("stored header is not the one" in r for r in plan["stale_reasons"])
    with monkeypatch.context() as patch:
        if lookup == "content key":
            patch.setattr(artifacts, "keymap_lookup", lambda *a: None)
        rebuilt = store.build("iiwa14")
    assert rebuilt.compiled and rebuilt.content_key == first.content_key
    assert rebuilt.header.read_bytes() == original
    _sound_afterwards(store, "iiwa14", first.content_key)


# ─── the identity record: a hit is never an entry that a named load refuses ───────────────────

@pytest.mark.parametrize("device", [90, None, "120", [120], True], ids=repr)
def test_entry_whose_identity_record_names_no_loadable_device_is_relinked_not_reported_as_a_hit(store, device):
    """The content key covers the device, so an honest entry is recorded for it. A record that
    says otherwise is refused by a named load; a build that adopted the entry left it refused."""
    first = store.build("iiwa14")
    path = first.store_dir / "build_inputs.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), cuda_arch=device)))
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="cuda_arch"):
        store.load("iiwa14")
    assert not store.build("iiwa14", plan_only=True)["cached"]
    rebuilt = store.build("iiwa14")
    assert rebuilt.compiled and store.reuse_objects[-1] is True and rebuilt.content_key == first.content_key
    assert _probe(store.load("iiwa14"))["link"] == _probe(rebuilt)["link"]
    _sound_afterwards(store, "iiwa14", first.content_key)


@pytest.mark.parametrize("field", ["nvcc", "host_cxx", "glass_content", "nvcc_kernel_flags", "codegen_tree", "artifacts_py",
                                   "grid_rbd"])
def test_entry_whose_identity_record_was_edited_is_planned_stale_and_adopted_by_its_content_key(store, field):
    """The identity record is compared at the pointer only. The header generated again hashes to the
    same key with the request's real compilers and flags, the entry's files are checked against its
    record, and the entry is adopted: nothing is compiled, and the record stays the entry's. The
    real-compiler suite pins this for `nvcc` (test_tampered_identity_is_refused_and_the_content_key_rehits)."""
    first = store.build("iiwa14")
    path = first.store_dir / "build_inputs.json"
    edited = json.dumps(dict(json.loads(path.read_text()), **{field: "of another build"}))
    path.write_text(edited)
    plan = store.build("iiwa14", plan_only=True)
    assert not plan["cached"] and any(r.startswith(field + ":") for r in plan["stale_reasons"]), plan["stale_reasons"]
    before = _counts(store)
    again = store.build("iiwa14")
    assert not again.compiled and again.content_key == first.content_key and _counts(store) == (before[0] + 1, before[1])
    assert path.read_text() == edited and _probe(store.load("iiwa14"))["link"] == _probe(first)["link"]


def test_entry_of_a_multi_device_build_is_a_hit_for_each_of_its_devices(store, monkeypatch):
    monkeypatch.setenv("GRID_RBD_CUDA_ARCHS", "86,120")
    monkeypatch.setattr(artifacts, "artifact_identity", lambda arch: {
        "numerics": artifacts._cache._NUMERICS, "key_schema": artifacts._KEY_SCHEMA,
        "artifact_schema": artifacts.ARTIFACT_SCHEMA, "cuda_arch": arch, "cuda_archs": [86, 120]})
    first = store.build("iiwa14")
    before = _counts(store)
    assert not store.build("iiwa14").compiled and _counts(store) == before
    assert artifacts.load_artifact("probe", "iiwa14", cache_dir=store.cache, cuda_arch=86).content_key == first.content_key
    # The same header and flags requested for the other device of the list: found by content, adopted.
    monkeypatch.setattr(artifacts, "_code_options", lambda urdf, arch, **kw: {"floating_base": kw["floating_base"]})
    other = artifacts.build_artifact("probe", "iiwa14", robot_urdf("iiwa14"), sources=[store.work / "kernel.cu"],
                                     cuda_arch=86, cache_dir=store.cache)
    assert other.content_key == first.content_key and not other.compiled and store.compiled == before[1]


# ─── the pointer: it is a hint to an entry, not proof that the entry is the request's ─────────

def _pointer(store, built):
    return store.root / "bykey" / built.input_key


def test_pointer_that_leads_to_another_robots_entry_is_not_followed(store):
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    shutil.copy(_pointer(store, dog), _pointer(store, arm))
    assert artifacts.keymap_lookup(store.root, arm.input_key) == dog.content_key
    plan = store.build("iiwa14", plan_only=True)
    assert not plan["cached"] and any(r.startswith("request:") for r in plan["stale_reasons"]), plan["stale_reasons"]
    before = _counts(store)
    again = store.build("iiwa14")
    # The arm's own entry is still in the store: generating finds it, nothing is compiled.
    assert not again.compiled and _counts(store) == (before[0] + 1, before[1])
    assert again.content_key == arm.content_key and (_probe(again)["nv"], again.model_descriptor["nv"]) == (7, 7)
    assert artifacts.keymap_lookup(store.root, arm.input_key) == arm.content_key
    assert _fresh_interpreter(store, "iiwa14")["probe"]["nv"] == 7
    _sound_afterwards(store, "iiwa14", arm.content_key)
    assert _probe(store.load("go2"))["nv"] == 12


def test_pointer_that_leads_to_another_precision_of_the_same_robot_is_not_followed(store):
    """The descriptor is the same for both, so `expected_descriptor_id` could not tell them apart."""
    single, double = store.build("single"), store.build("double", dtype="float64")
    assert single.meta["model_association"]["descriptor_id"] == double.meta["model_association"]["descriptor_id"]
    assert single.content_key != double.content_key and not _probe(single)["double"] and _probe(double)["double"]
    shutil.copy(_pointer(store, single), _pointer(store, double))
    plan = store.build("double", dtype="float64", plan_only=True)
    assert not plan["cached"] and any("request:" in r and "code_options" in r for r in plan["stale_reasons"])
    again = store.build("double", dtype="float64")
    assert not again.compiled and again.content_key == double.content_key and _probe(again)["double"]
    _sound_afterwards(store, "double", double.content_key, dtype="float64")


# ─── what must keep working ───────────────────────────────────────────────────────────────────

def test_same_request_is_reused_without_generating_and_every_input_is_stated_in_its_record(store):
    declared = store.work / "declared.h"
    declared.write_text("// declared\n")
    request = dict(defines={"MODE": 1, "FAST": None}, headers=[declared], include_dirs=[store.work],
                   link_flags=["-lm"], extra_flags=["-O3"], dtype="float64")
    first = store.build("iiwa14", **request)
    before = _counts(store)
    plan = store.build("iiwa14", plan_only=True, **request)
    assert plan["cached"] and plan["stale_reasons"] == [] and plan["would"] == "load"
    second = store.build("iiwa14", **request)
    assert not second.compiled and second.meta == first.meta and _counts(store) == before
    assert first.meta["defines"] == ["FAST", "MODE=1"] and first.meta["link_flags"] == ["-lm"]
    assert first.meta["extra_flags"] == ["-O3"] and first.meta["include_dirs"] == [str(store.work)]
    assert first.meta["artifact"] == "artifact.so" and first.meta["source_paths"] == [str(store.work / "kernel.cu")]
    assert first.meta["urdf_sha256"] == hashlib.sha256(robot_urdf("iiwa14").read_bytes()).hexdigest()
    assert first.meta["code_options"]["dtype"] == "float64"


def test_two_revisions_of_a_urdf_that_generate_one_header_share_the_entry_without_compiling(store, tmp_path):
    """Two requests, one content key. The second is proved by generating the header, never by
    the first one's pointer or record, so it generates on every call and compiles on none."""
    first = store.build("iiwa14")
    revision = tmp_path / "revision.urdf"
    revision.write_bytes(robot_urdf("iiwa14").read_bytes() + b"\n<!-- a comment that changes no code -->\n")
    before = _counts(store)
    second = store.build("revision", urdf=revision)
    assert second.content_key == first.content_key and second.input_key != first.input_key
    assert not second.compiled and _counts(store) == (before[0] + 1, before[1])
    assert second.path == first.path and _probe(store.load("revision"))["link"] == _probe(first)["link"]
    plan = store.build("revision", urdf=revision, plan_only=True)
    assert not plan["cached"] and any("request:" in r and "urdf_sha256" in r for r in plan["stale_reasons"])
    assert not store.build("revision", urdf=revision).compiled and _counts(store) == (before[0] + 2, before[1])
    # The request the entry was built for still takes the pointer.
    assert not store.build("iiwa14").compiled and _counts(store) == (before[0] + 2, before[1])
    assert store.load("iiwa14").path == store.load("revision").path


def test_store_moved_whole_keeps_every_hit(store, tmp_path):
    one = store.build("one", defines=["MODE=1"])
    other = store.build("other", defines=["MODE=2"], robot="go2")
    before, links = _counts(store), {"one": _probe(one)["link"], "other": _probe(other)["link"]}
    moved = tmp_path / "another place" / "cache"
    moved.parent.mkdir()
    shutil.move(store.cache, moved)
    store.cache = moved
    for name, built, request in (("one", one, dict(defines=["MODE=1"])), ("other", other, dict(defines=["MODE=2"], robot="go2"))):
        plan = store.build(name, plan_only=True, **request)
        assert plan["cached"] and plan["stale_reasons"] == [] and plan["content_key"] == built.content_key
        assert not store.build(name, **request).compiled
        assert _probe(store.load(name))["link"] == links[name]
    assert _counts(store) == before


def test_entry_with_sampled_overlap_evidence_is_reused_through_its_pointer(store, tmp_path, monkeypatch):
    """Its content key also covers the sampled report, which the hit reads back from the record."""
    from grid_rbd._compile import generate_grid_cuh
    links = ['<link name="root"/>']
    for name, axis in zip("abc", ("1 0 0", "0 1 0", "0 0 1")):
        links.append(f"""
          <link name="{name}"><inertial><mass value="1"/>
          <inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial>
          <collision><geometry><sphere radius=".1"/></geometry></collision></link>
          <joint name="slide_{name}" type="prismatic"><axis xyz="{axis}"/>
          <parent link="root"/><child link="{name}"/>
          <limit lower="-0.01" upper="0.01" velocity="1" effort="1"/></joint>""")
    urdf = tmp_path / "three.urdf"
    urdf.write_text('<robot name="three">' + ''.join(links) + '</robot>')
    calls = []

    def generate(path, opts, out):
        calls.append(path)
        return generate_grid_cuh(path, opts, out)

    monkeypatch.setattr(artifacts, "generate_grid_cuh", generate)
    request = dict(urdf=urdf, algorithm_list=["kinematics"], collision=True, exclude_always_overlapping=True,
                   overlap_named_poses={"first": [.005, 0., 0.]}, overlap_margin_m=.02)
    first = store.build("three", **request)
    assert first.compiled and len(first.meta["sphere_overlap"]["excluded_pairs"]) == 3 and len(calls) == 1
    plan = store.build("three", plan_only=True, **request)
    assert plan["cached"] and plan["stale_reasons"] == [], plan["stale_reasons"]
    assert not store.build("three", **request).compiled and len(calls) == 1
    # And its record edited to another report is not this entry's any more.
    report = dict(first.meta["sphere_overlap"], margin_m=.03)
    _edit_record(first.store_dir, sphere_overlap=report)
    plan = store.build("three", plan_only=True, **request)
    assert not plan["cached"] and any("stored header is not the one" in r for r in plan["stale_reasons"])
    assert store.build("three", **request).meta["sphere_overlap"] == first.meta["sphere_overlap"]


def test_read_only_store_refuses_the_edited_copy_and_changes_nothing(store):
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    shutil.rmtree(store.aside)
    _name_its_place(arm.store_dir)
    assert os.geteuid() != 0, "run as an ordinary user: root writes to a read-only directory"
    snapshot = {p: p.read_bytes() for p in sorted(store.cache.rglob("*")) if p.is_file()}
    writable = [p for p in [store.cache, *store.cache.rglob("*")]]
    for path in writable:
        path.chmod(0o555 if path.is_dir() else 0o444)
    try:
        with pytest.raises(artifacts.ArtifactIncompatibleError, match="not the build that was registered"):
            store.load("iiwa14")
        assert _probe(store.load("go2"))["nv"] == 12
        plan = store.build("iiwa14", plan_only=True)
        assert not plan["cached"] and any("stored header is not the one" in r for r in plan["stale_reasons"])
        # It would have to be rebuilt, and nothing can be written here: said as an artifact error.
        with pytest.raises(artifacts.ConsumerArtifactError, match="cannot be used for artifact 'iiwa14' of 'probe'.*PermissionError"):
            store.build("iiwa14")
        assert {p: p.read_bytes() for p in sorted(store.cache.rglob("*")) if p.is_file()} == snapshot
    finally:
        for path in writable:
            path.chmod(0o755 if path.is_dir() else 0o644)


# ─── other processes: an ordinary build while one of them rebuilds the entry in place ─────────

def _run_in_processes(jobs, timeout=240):
    """Run each `(function, repetitions)` in a forked process of its own, all starting together,
    and return what every call did: the library's robot, the name of an artifact error, or a raw
    exception. Nothing is left behind: every process is joined, or killed and the test fails."""
    import multiprocessing
    context = multiprocessing.get_context("fork")       # the children inherit the stand-in compiler
    start = context.Event()

    def worker(pipe, function, repetitions):
        outcomes = []
        start.wait(60)
        for _ in range(repetitions):
            try:
                outcomes.append(("returned", _probe(function())["nv"]))
            except artifacts.ConsumerArtifactError as error:
                outcomes.append(("artifact error", f"{type(error).__name__}: {error}"[:300]))
            except BaseException as error:      # noqa: BLE001  (the point: which exception)
                outcomes.append(("raw", f"{type(error).__name__}: {error}"[:300]))
        pipe.send(outcomes)
        pipe.close()

    running = []
    for function, repetitions in jobs:
        receive, send = context.Pipe(duplex=False)
        process = context.Process(target=worker, args=(send, function, repetitions), daemon=True)
        process.start()
        send.close()
        running.append((process, receive))
    start.set()
    results, stuck = [], 0
    try:
        for process, receive in running:
            results.append(receive.recv() if receive.poll(timeout) else [("raw", "no answer from the process")])
    finally:
        for process, receive in running:
            process.join(10)
            if process.is_alive():
                stuck += 1
                process.kill()
                process.join(10)
            receive.close()
    assert not stuck, f"{stuck} process(es) had to be killed"
    return results


@pytest.mark.parametrize("lookup", ["pointer", "content key"])
def test_record_an_ordinary_build_returns_is_checked_behind_the_consumers_lock(store, monkeypatch, lookup):
    """What the processes below meet by chance, pinned: the last check of the record against its
    files, the one whose record is returned and registered, runs while the consumer's lock is held
    for writing. A rebuild in place holds that lock from publication to registration."""
    import contextlib
    first = store.build("iiwa14")
    held, checks = [], []
    lock, validate = artifacts._manifest_lock, artifacts.validate_model_association

    @contextlib.contextmanager
    def watched_lock(root, *, shared=False):
        with lock(root, shared=shared) as value:
            held.append(shared)
            try:
                yield value
            finally:
                held.pop()

    def watched_validate(*args, **kwargs):
        checks.append("for writing" if held and not held[-1] else "not held")
        return validate(*args, **kwargs)

    monkeypatch.setattr(artifacts, "_manifest_lock", watched_lock)
    monkeypatch.setattr(artifacts, "validate_model_association", watched_validate)
    if lookup == "content key":
        monkeypatch.setattr(artifacts, "keymap_lookup", lambda *a: None)
    again = store.build("iiwa14")
    assert not again.compiled and again.content_key == first.content_key
    assert checks and checks[-1] == "for writing", checks


def test_ordinary_builds_succeed_while_another_process_rebuilds_the_entry_in_place(store):
    """One process replaces the entry again and again (every replacement has other bytes). An
    ordinary build that read the record just before a replacement used to compare it with the
    files of the new build and raise a bare ValueError, in about one call in eight."""
    first = store.build("iiwa14")
    forced, ordinary, other_name = _run_in_processes([
        (lambda: store.build("iiwa14", force_rebuild=True), 40),
        (lambda: store.build("iiwa14"), 80),
        (lambda: store.build("second"), 80)])
    for outcomes in (forced, ordinary, other_name):
        assert [o for o in outcomes if o[0] != "returned"] == [], "every build returns an artifact"
        assert {o[1] for o in outcomes} == {7}
    assert len(forced) == 40 and len(ordinary) == len(other_name) == 80
    # What is left is one sound entry that both names load, in this process and in a new one.
    for name in ("iiwa14", "second"):
        loaded = store.load(name)
        assert loaded.content_key == first.content_key and _probe(loaded)["nv"] == 7
        assert _fresh_interpreter(store, name)["key"] == first.content_key
    assert store.build("iiwa14", plan_only=True)["cached"] and not store.build("iiwa14").compiled
    assert not list((store.root / "store").glob(".gen_*")), "no staging directory is left"


def test_named_loads_are_never_refused_while_another_process_rebuilds_the_entry(store):
    store.build("iiwa14")
    forced, loads = _run_in_processes([(lambda: store.build("iiwa14", force_rebuild=True), 30),
                                       (lambda: store.load("iiwa14"), 300)])
    assert [o for o in forced + loads if o[0] != "returned"] == []
