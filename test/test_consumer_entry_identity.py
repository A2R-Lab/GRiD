"""A consumer store entry must be the one its content key addresses, not only agree with itself.

Codex's review of ae4c1199 (finding 1): the complete entry of another robot copied to the
location of this one, with the manifest and the key map untouched, was loaded, planned as
cached and reused by an ordinary build. These tests build two robots (iiwa14 with 7 velocity
coordinates, Go2 with 12) with real descriptors and headers and a stand-in for nvcc whose
"library" records what it was built from, so the robot behind a name can be read back without
a compiler or a GPU.
"""
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
import itertools
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from grid_assets import robot_urdf
from grid_rbd import _artifacts as artifacts
from test._consumer_model_fixture import FakeToolchain, generate_metadata_header

NV = {"iiwa14": 7, "go2": 12}


@pytest.fixture
def store(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    serial, lock = itertools.count(), threading.Lock()
    state = SimpleNamespace(cache=tmp_path / "cache", aside=tmp_path / "aside", generated=0, compiled=0,
                            reuse_objects=[], during_build=None)
    monkeypatch.setattr(artifacts, "artifact_identity", lambda arch: {
        "numerics": artifacts._cache._NUMERICS, "key_schema": artifacts._KEY_SCHEMA,
        "artifact_schema": artifacts.ARTIFACT_SCHEMA, "cuda_arch": arch})
    monkeypatch.setattr(artifacts, "_compile_command", lambda gen, *a: ["fake-nvcc", f"-I{gen}"])
    monkeypatch.setattr(artifacts, "_toolchain_tag", lambda: "fake-toolchain")
    monkeypatch.setattr(artifacts, "_validate_python_exports", lambda *a: None)
    monkeypatch.setattr(artifacts, "resolve_consumer_toolchain", lambda *a: FakeToolchain())
    monkeypatch.setattr(artifacts, "discover_dependencies", lambda gen, sources, *a: {
        "schema": 1, "mode": "nvcc-MM", "units": {str(s): [] for s in sources}})

    def generate(urdf, opts, out):
        with lock:
            state.generated += 1
        generate_metadata_header(urdf, opts, out)

    def build(gen, sources, headers, cmd, flags, out, objects, reuse_objects, **kw):
        with lock:
            state.compiled += 1
            state.reuse_objects.append(reuse_objects)
        # Like nvcc: the header and the source decide what the library does, and no two links
        # of the same inputs give the same bytes.
        out.write_text(json.dumps({"nv": json.loads((gen / "model_descriptor.json").read_text())["nv"],
                                   "source": sources[0].read_text(), "link": next(serial)}))
        if state.during_build is not None:
            state.during_build(gen)
        return {"compiled_units": 1, "units": {}}

    monkeypatch.setattr(artifacts, "generate_grid_cuh", generate)
    monkeypatch.setattr(artifacts, "_build", build)

    def request(name, robot="iiwa14", source="kernel", **kw):
        path = work / f"{source}.cu"
        if not path.exists():
            # Whole or not there: a concurrent first request must never hash a file another is still writing.
            partial = work / f".{source}.{threading.get_ident()}.partial"
            partial.write_text(f"// consumer source {source}\n")
            os.replace(partial, path)
        return artifacts.build_artifact("probe", name, robot_urdf(robot), sources=[path], cuda_arch=120,
                                        cache_dir=state.cache, **kw)

    state.build = request
    state.load = lambda name, **kw: artifacts.load_artifact("probe", name, cache_dir=state.cache, cuda_arch=120, **kw)
    state.root = state.cache / "consumers" / "probe"
    return state


def _probe(artifact):
    """What the stand-in library was built from: the consumer's own view of the robot."""
    return json.loads(Path(artifact.path).read_text())


def _counts(store):
    return store.generated, store.compiled


def _copy_over(store, source, target):
    """Codex's steps: the target entry moved aside, the complete source entry copied to its place."""
    shutil.move(target.store_dir, store.aside)
    shutil.copytree(source.store_dir, target.store_dir)


def _edit_record(entry_dir, **changes):
    path = Path(entry_dir) / "meta.json"
    meta = json.loads(path.read_text())
    for key, value in changes.items():
        if value is None:
            meta.pop(key, None)
        else:
            meta[key] = value
    path.write_text(json.dumps(meta))


def _fresh_interpreter(store, name):
    """Named load and probe in a new process with no compiler to be found; the stubs do not exist there."""
    script = ("import json, sys\n"
              "from grid_rbd import load_artifact, ConsumerArtifactError\n"
              "try:\n"
              "    a = load_artifact('probe', sys.argv[2], cache_dir=sys.argv[1], cuda_arch=120)\n"
              "except ConsumerArtifactError as exc:\n"
              "    print(json.dumps({'refused': str(exc)}))\n"
              "else:\n"
              "    print(json.dumps({'nv': a.model_descriptor['nv'], 'probe': json.loads(a.path.read_text()),\n"
              "                      'key': a.content_key}))\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), PATH="/nonexistent",
               CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([sys.executable, "-c", script, str(store.cache), name], env=env, text=True,
                            capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


# ─── the reviewer's reproduction ─────────────────────────────────────────────

def test_entry_copied_from_another_robot_is_refused_planned_stale_and_repaired_by_an_ordinary_build(store):
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    assert (_probe(arm)["nv"], _probe(dog)["nv"]) == (7, 12) and arm.path.name == dog.path.name
    manifest, pointers = (store.root / "manifest.json").read_bytes(), sorted((store.root / "bykey").iterdir())
    _copy_over(store, dog, arm)
    assert (store.root / "manifest.json").read_bytes() == manifest
    assert sorted((store.root / "bykey").iterdir()) == pointers

    with pytest.raises(artifacts.ArtifactIncompatibleError, match="another store entry.*build_artifact"):
        store.load("iiwa14")
    assert "another store entry" in _fresh_interpreter(store, "iiwa14")["refused"]
    plan = store.build("iiwa14", plan_only=True)
    assert not plan["cached"] and plan["content_key"] is None and plan["store_dir"] is None
    assert plan["would"] != "load" and any("another store entry" in r for r in plan["stale_reasons"])
    before = _counts(store)

    repaired = store.build("iiwa14")          # no force_rebuild
    assert repaired.compiled and _counts(store) == (before[0] + 1, before[1] + 1)
    assert store.reuse_objects[-1] is True, "a repair links from the object cache, it is not a forced rebuild"
    assert repaired.content_key == arm.content_key and repaired.model_descriptor["nv"] == 7
    assert _probe(repaired)["nv"] == 7
    assert arm.meta["content_key"] == repaired.meta["content_key"] == arm.content_key == arm.store_dir.name
    reloaded = _fresh_interpreter(store, "iiwa14")
    assert (reloaded["nv"], reloaded["probe"]["nv"], reloaded["key"]) == (7, 7, arm.content_key)
    assert store.build("iiwa14", plan_only=True)["cached"]
    assert not store.build("iiwa14").compiled and _counts(store) == (before[0] + 1, before[1] + 1)
    # The entry the copy came from is untouched and still loads as itself.
    assert _probe(store.load("go2"))["nv"] == 12 and not store.build("go2", robot="go2").compiled


def test_named_load_never_needs_the_callers_descriptor_to_refuse_the_copy(store):
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    for expected in (None, arm.meta["model_association"]["descriptor_id"], dog.meta["model_association"]["descriptor_id"]):
        with pytest.raises(artifacts.ArtifactIncompatibleError, match="another store entry"):
            store.load("iiwa14", expected_descriptor_id=expected)


def test_swap_between_two_sources_for_one_model_is_refused_and_repaired(store):
    """The descriptor, the header and so `expected_descriptor_id` are the same for both entries."""
    fast, slow = store.build("fast", source="fast"), store.build("slow", source="slow")
    assert fast.content_key != slow.content_key
    assert fast.meta["model_association"]["descriptor_id"] == slow.meta["model_association"]["descriptor_id"]
    assert fast.header.read_bytes() == slow.header.read_bytes()
    _copy_over(store, slow, fast)
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="another store entry"):
        store.load("fast", expected_descriptor_id=fast.meta["model_association"]["descriptor_id"])
    plan = store.build("fast", source="fast", plan_only=True)
    assert not plan["cached"] and any("another store entry" in r for r in plan["stale_reasons"])
    repaired = store.build("fast", source="fast")
    assert repaired.compiled and "fast" in _probe(repaired)["source"]
    assert "fast" in _probe(store.load("fast"))["source"] and "slow" in _probe(store.load("slow"))["source"]
    assert not store.build("fast", source="fast").compiled


@pytest.mark.parametrize("pointer", ["kept", "lost"])
def test_copy_is_replaced_when_the_content_key_finds_it_after_generation(store, monkeypatch, pointer):
    """The second lookup: the request's pointer is gone (or its identity moved), the entry is found by content."""
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    if pointer == "lost":
        monkeypatch.setattr(artifacts, "keymap_lookup", lambda *a: None)
    rebuilt = store.build("iiwa14")
    assert rebuilt.compiled and rebuilt.content_key == arm.content_key
    assert (_probe(rebuilt)["nv"], rebuilt.model_descriptor["nv"]) == (7, 7)
    monkeypatch.undo()
    assert _fresh_interpreter(store, "iiwa14")["probe"]["nv"] == 7


@pytest.mark.parametrize("moment", ["while it compiles", "after its last look, before it publishes"])
def test_winner_published_during_the_build_is_checked_before_it_is_adopted(store, monkeypatch, moment):
    """Nothing was in the entry when this build looked. A copy lands there before it publishes."""
    dog = store.build("go2", robot="go2")
    arm_key = store.build("iiwa14").content_key
    shutil.rmtree(store.root / "store" / arm_key)
    publish = artifacts.publish_entry

    def copy_lands(*_):
        if not (store.root / "store" / arm_key).exists():
            shutil.copytree(dog.store_dir, store.root / "store" / arm_key)

    def publish_after_the_copy(staged, entry, artifact, *, force=False):
        copy_lands()
        return publish(staged, entry, artifact, force=force)

    if moment == "while it compiles":
        store.during_build = copy_lands
    else:
        monkeypatch.setattr(artifacts, "publish_entry", publish_after_the_copy)
    built = store.build("iiwa14", force_rebuild=False)
    store.during_build = None
    assert built.content_key == arm_key and built.compiled
    assert (_probe(built)["nv"], built.model_descriptor["nv"], _probe(store.load("iiwa14"))["nv"]) == (7, 7, 7)


def test_repair_that_another_builder_published_during_the_build_is_kept(store):
    """Two builders find the same copy. The second to publish adopts the first one's repair."""
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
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
    assert _probe(store.load("iiwa14"))["link"] == dict(links)[0], "the first repair stays in the entry"
    assert {r.meta["model_association"]["artifact_sha256"] for r in results} == {
        store.load("iiwa14").meta["model_association"]["artifact_sha256"]}
    assert _probe(store.load("iiwa14"))["nv"] == 7


# ─── records that are missing or contradict the entry ────────────────────────

@pytest.mark.parametrize("value", [None, 7, "", "0" * 64, "other"])
def test_record_without_the_key_or_naming_another_entry_is_refused_and_relinked_once(store, value):
    """`None` is an entry written before the key was recorded (an unreleased 0.7.8 development build)."""
    first = store.build("iiwa14")
    _edit_record(first.store_dir, content_key=dog_key(store) if value == "other" else value)
    reason = "earlier grid_rbd" if value in (None, 7) else "another store entry"
    with pytest.raises(artifacts.ArtifactIncompatibleError, match=reason + ".*build_artifact"):
        store.load("iiwa14")
    plan = store.build("iiwa14", plan_only=True)
    assert not plan["cached"] and any(reason in r for r in plan["stale_reasons"])
    before = _counts(store)
    rebuilt = store.build("iiwa14")
    assert rebuilt.compiled and store.reuse_objects[-1] is True and rebuilt.content_key == first.content_key
    assert store.load("iiwa14").meta["content_key"] == first.content_key
    # One rebuild, not two: the next build and the next process use what the first repair left.
    assert not store.build("iiwa14").compiled and _counts(store) == (before[0] + 1, before[1] + 1)
    assert _fresh_interpreter(store, "iiwa14")["key"] == first.content_key


def dog_key(store):
    return store.build("go2", robot="go2").content_key


@pytest.mark.parametrize("older", ["numerics in both records", "numerics in the identity record", "schema 1", "no key"])
def test_entry_of_an_older_version_is_refused_before_its_library_is_opened(store, monkeypatch, older):
    """Nothing reads the artifact, and no path is returned that a caller could dlopen or import."""
    first = store.build("iiwa14")
    record, inputs = first.store_dir / "meta.json", first.store_dir / "build_inputs.json"
    if older == "no key":
        _edit_record(first.store_dir, content_key=None)
    for path in (record, inputs):
        data = json.loads(path.read_text())
        if older == "numerics in both records" or (older.startswith("numerics") and path == inputs):
            data["numerics"] = "workspace-slots-2"
        if older == "schema 1":
            data["artifact_schema"] = 1
        path.write_text(json.dumps(data))
    opened = []
    read_bytes, open_ = Path.read_bytes, Path.open

    def watch_read(self, *a, **k):
        opened.append(self.name)
        return read_bytes(self, *a, **k)

    def watch_open(self, *a, **k):
        opened.append(self.name)
        return open_(self, *a, **k)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", watch_read)
        patch.setattr(Path, "open", watch_open)
        with pytest.raises(artifacts.ArtifactIncompatibleError, match="build_artifact"):
            store.load("iiwa14")
    assert first.path.name not in opened and "meta.json" in opened, opened
    assert not store.build("iiwa14", plan_only=True)["cached"]
    assert store.build("iiwa14").compiled and not store.build("iiwa14").compiled
    assert _probe(store.load("iiwa14"))["nv"] == 7


def test_copy_whose_record_was_edited_to_name_the_entry_is_refused_on_a_named_load(store):
    """The manifest is outside the entry: it still names the build that was registered."""
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    _edit_record(arm.store_dir, content_key=arm.content_key)
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="not the build that was registered.*build_artifact"):
        store.load("iiwa14")
    assert "not the build that was registered" in _fresh_interpreter(store, "iiwa14")["refused"]


# ─── what must keep working ──────────────────────────────────────────────────

def test_store_moved_whole_to_another_path_loads_and_hits_without_generating_or_compiling(store, tmp_path):
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    before = _counts(store)
    moved = tmp_path / "another place" / "cache"
    moved.parent.mkdir()
    shutil.move(store.cache, moved)
    store.cache = moved
    for name, built in (("iiwa14", arm), ("go2", dog)):
        loaded = store.load(name)
        assert loaded.content_key == built.content_key and loaded.store_dir != built.store_dir
        assert _probe(loaded)["nv"] == NV[name] == _fresh_interpreter(store, name)["probe"]["nv"]
        plan = store.build(name, robot=name, plan_only=True)
        assert plan["cached"] and plan["stale_reasons"] == []
        assert not store.build(name, robot=name).compiled
    assert _counts(store) == before


def test_store_copied_whole_leaves_both_copies_valid(store, tmp_path):
    arm = store.build("iiwa14")
    copy = tmp_path / "copy"
    shutil.copytree(store.cache, copy)
    original, store.cache = store.cache, copy
    assert _probe(store.load("iiwa14"))["link"] == _probe(arm)["link"]
    assert not store.build("iiwa14").compiled
    store.cache = original
    assert store.load("iiwa14").path == arm.path and not store.build("iiwa14").compiled


def test_two_names_for_one_entry_stay_loadable_through_a_rebuild_in_place(store):
    first = store.build("left")
    second = store.build("right")
    assert second.content_key == first.content_key and not second.compiled and second.path == first.path
    assert json.loads((store.root / "manifest.json").read_text())["artifacts"].keys() == {"left", "right"}
    old = _probe(first)["link"]
    forced = store.build("left", force_rebuild=True)
    assert forced.compiled and forced.content_key == first.content_key
    assert _probe(forced)["link"] != old, "a rebuild gives new bytes for the same key"
    for name in ("left", "right"):
        loaded = store.load(name)
        assert _probe(loaded)["link"] == _probe(forced)["link"]
        assert _fresh_interpreter(store, name)["probe"]["link"] == _probe(forced)["link"]
        assert store.build(name, plan_only=True)["cached"] and not store.build(name).compiled
    assert store.compiled == 2


def test_listing_names_each_entry_as_the_list_registers_it_also_a_second_name_for_one_entry(store):
    """The record of an entry keeps the name of the build that wrote it. Until 0.7.8 the listing
    let that name win, so two names for one entry were listed as the first name twice."""
    first, dog = store.build("left"), store.build("go2", robot="go2")
    manifest = lambda: json.loads((store.root / "manifest.json").read_text())["artifacts"]
    # No second name: the listing is each list entry as it is, under its name, keys in their order.
    plain = artifacts.list_artifacts("probe", cache_dir=store.cache)
    assert plain == [{"name": name, **entry} for name, entry in manifest().items()]
    assert [list(a) for a in plain] == [["name", *(k for k in entry if k != "name")] for entry in manifest().values()]
    assert json.dumps(plain) == json.dumps([{"name": name, **entry} for name, entry in manifest().items()])
    second = store.build("right")
    assert second.content_key == first.content_key and manifest()["right"]["name"] == "left"
    listed = artifacts.list_artifacts("probe", cache_dir=store.cache)
    assert [a["name"] for a in listed] == list(manifest()) == ["go2", "left", "right"]
    by_name = {a["name"]: a for a in listed}
    assert by_name["right"]["content_key"] == by_name["left"]["content_key"] == first.content_key
    assert {k: v for k, v in by_name["right"].items() if k != "name"} == {k: v for k, v in manifest()["right"].items() if k != "name"}
    assert [list(a) for a in listed] == [["name", *(k for k in entry if k != "name")] for entry in manifest().values()]
    for name in ("left", "right", "go2"):
        assert store.load(name).name == name and by_name[name]["content_key"] == store.load(name).content_key


def test_concurrent_rebuilds_of_one_entry_leave_every_name_loadable(store):
    """Every rebuild publishes different bytes. Whichever lands last is what both names must record."""
    key = store.build("left").content_key
    assert store.build("right").content_key == key
    for _ in range(5):
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda name: store.build(name, force_rebuild=True), ["left", "right"] * 2))
        assert {r.content_key for r in results} == {key}
        entry = json.loads((store.root / "store" / key / "meta.json").read_text())
        registered = json.loads((store.root / "manifest.json").read_text())["artifacts"]
        for name in ("left", "right"):
            assert registered[name]["model_association"] == entry["model_association"]
            assert store.load(name).meta == entry
    assert store.compiled == 21


def test_concurrent_ordinary_builds_of_a_new_entry_adopt_one_winner(store):
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda name: store.build(name), ["left", "right"] * 2))
    assert len({r.content_key for r in results}) == 1
    assert len({_probe(r)["link"] for r in results}) == 1
    for name in ("left", "right"):
        assert _probe(store.load(name))["link"] == _probe(results[0])["link"]


def test_named_load_during_a_rebuild_in_place_waits_for_the_registration_and_is_never_refused(store, monkeypatch):
    """The entry is replaced before the manifest names the new library. A load in between must
    return the new build once it is registered, not a refusal and not a record that disagrees."""
    old = _probe(store.build("left"))["link"]
    first = store.build("right")
    replaced, go_on, record = threading.Event(), threading.Event(), artifacts.keymap_record

    def between_publication_and_registration(*args):
        replaced.set()
        assert go_on.wait(timeout=30)
        return record(*args)

    monkeypatch.setattr(artifacts, "keymap_record", between_publication_and_registration)
    with ThreadPoolExecutor(3) as pool:
        rebuild = pool.submit(store.build, "left", force_rebuild=True)
        assert replaced.wait(timeout=30)
        assert _probe(first)["link"] != old, "the entry is already the new one"
        loads = [pool.submit(store.load, name) for name in ("left", "right")]
        for load in loads:
            try:
                load.result(timeout=1)      # no check against the registration: returns at once
            except FutureTimeout:
                pass                        # waiting for the builder
        go_on.set()
        forced = rebuild.result(timeout=30)
        for load in loads:
            loaded = load.result(timeout=30)
            assert _probe(loaded)["link"] == _probe(forced)["link"]
            assert loaded.meta["model_association"] == forced.meta["model_association"]


def test_manifest_that_was_lost_is_started_again_by_an_ordinary_build_without_compiling(store):
    first = store.build("iiwa14")
    before = _counts(store)
    (store.root / "manifest.json").unlink()
    with pytest.raises(artifacts.ArtifactNotFoundError):
        store.load("iiwa14")
    again = store.build("iiwa14")
    assert not again.compiled and _counts(store) == before
    assert store.load("iiwa14").path == first.path and _fresh_interpreter(store, "iiwa14")["probe"]["nv"] == 7


def test_manifest_restored_from_before_a_rebuild_is_refused_and_bound_again_without_compiling(store):
    """The restored list names a library that is no longer the one in the entry: sound, not what it registered."""
    first = store.build("iiwa14")
    saved, old = (store.root / "manifest.json").read_bytes(), _probe(first)["link"]
    forced = store.build("iiwa14", force_rebuild=True)
    assert _probe(forced)["link"] != old
    (store.root / "manifest.json").write_bytes(saved)
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="not the build that was registered.*build_artifact"):
        store.load("iiwa14")
    before = _counts(store)
    assert store.build("iiwa14", plan_only=True)["cached"], "the entry itself is sound"
    assert not store.build("iiwa14").compiled and _counts(store) == before
    assert _probe(store.load("iiwa14"))["link"] == _probe(forced)["link"]


def test_manifest_restored_unchanged_loads_at_once(store):
    first = store.build("iiwa14")
    saved = (store.root / "manifest.json").read_bytes()
    store.build("go2", robot="go2")
    (store.root / "manifest.json").write_bytes(saved)
    assert store.load("iiwa14").path == first.path
    with pytest.raises(artifacts.ArtifactNotFoundError):
        store.load("go2")
    assert not store.build("go2", robot="go2").compiled and _probe(store.load("go2"))["nv"] == 12


def test_manifest_record_without_a_content_key_is_refused(store):
    store.build("iiwa14")
    manifest = store.root / "manifest.json"
    data = json.loads(manifest.read_text())
    del data["artifacts"]["iiwa14"]["content_key"]
    manifest.write_text(json.dumps(data))
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="content key.*build_artifact"):
        store.load("iiwa14")
    assert not store.build("iiwa14").compiled and _probe(store.load("iiwa14"))["nv"] == 7


@pytest.mark.parametrize("lock", ["absent", "cannot be locked"])
def test_refused_copy_stays_a_refusal_when_the_stores_lock_cannot_be_taken(store, monkeypatch, lock):
    """A named load looks a second time behind the consumer's lock. Where there is no lock to
    take (a prepared store without the file, a filesystem without locks) the caller must get
    the refusal, not the lock's error."""
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    if lock == "absent":
        (store.root / "manifest.lock").unlink()
    else:
        flock = artifacts.fcntl.flock

        def no_shared_locks(fd, operation):
            if operation == artifacts.fcntl.LOCK_SH:
                raise OSError(37, "No locks available")
            return flock(fd, operation)

        monkeypatch.setattr(artifacts.fcntl, "flock", no_shared_locks)
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="another store entry"):
        store.load("iiwa14")
    assert _probe(store.load("go2"))["nv"] == 12
