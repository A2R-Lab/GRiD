"""`list_artifacts(compatibility=True)`: one verdict per list entry, from the records alone, by the
checks of `load_artifact`; and what a refused named load costs.

Asked for by the HJCD-IK project (point 6 of CLAUDE_REPLY_TO_HJCDIK_078_2026-12-23.md): which of a
consumer's prepared artifacts would a load refuse here, and why, without loading each one. Three
values: "incompatible" with the refusal's reasons, "compatible" on the checks performed (named,
with what was left out), "unchecked" when the records cannot be read. The device is compared only
when a `cuda_arch` is given, and nothing probes for one. The default call returns what it always
did.
"""
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
import inspect
import json
import os
import shutil
import threading
from pathlib import Path

import pytest

from grid_rbd import _artifacts as artifacts
from test.test_consumer_entry_identity import store, _copy_over, _edit_record, _probe  # noqa: F401  (fixture)

CHECKS = ["list_entry", "entry_files", "identity_record", "python_abi", "numerics", "key_schema", "artifact_schema",
          "content_key", "model_descriptor", "registration"]


def _verdicts(store, **kw):
    listed = artifacts.list_artifacts("probe", cache_dir=store.cache, compatibility=True, **kw)
    return {a["name"]: a["compatibility"] for a in listed}


def _refusal_of_a_load(store, name, **kw):
    with pytest.raises(artifacts.ArtifactIncompatibleError) as refused:
        store.load(name, **kw)
    return refused.value


def _snapshot(root):
    return {str(p): (p.read_bytes() if p.is_file() else None, p.stat().st_mtime_ns) for p in sorted(Path(root).rglob("*"))}


# ─── the default call is what it was ──────────────────────────────────────────────────────────

def test_default_listing_is_the_manifest_entries_under_their_names_byte_for_byte(store):
    store.build("iiwa14"), store.build("go2", robot="go2"), store.build("second", source="other")
    manifest = json.loads((store.root / "manifest.json").read_text())
    # What 0.7.7 and a8 return for a store where no entry has a second name: each entry of the
    # list as it is, under its name, in the list's order.
    expected = [{"name": name, **entry} for name, entry in manifest["artifacts"].items()]
    assert all(entry["name"] == name for name, entry in manifest["artifacts"].items())
    for listed in (artifacts.list_artifacts("probe", cache_dir=store.cache),
                   artifacts.list_artifacts("probe", store.cache),
                   artifacts.list_artifacts("probe", cache_dir=store.cache, compatibility=False)):
        assert listed == expected
        assert json.dumps(listed).encode() == json.dumps(expected).encode()
        assert [list(a) for a in listed] == [list(e) for e in expected], "the keys in their order"
        assert all("compatibility" not in a for a in listed)
    signature = inspect.signature(artifacts.list_artifacts)
    assert list(signature.parameters) == ["consumer", "cache_dir", "compatibility", "cuda_arch"]
    assert signature.parameters["cache_dir"].default is None
    assert signature.parameters["compatibility"].default is False and signature.parameters["cuda_arch"].default is None
    assert all(signature.parameters[p].kind is inspect.Parameter.KEYWORD_ONLY for p in ("compatibility", "cuda_arch"))
    assert artifacts.list_artifacts("nobody", cache_dir=store.cache) == []
    assert artifacts.list_artifacts("nobody", cache_dir=store.cache, compatibility=True) == []


def test_default_listing_checks_nothing_and_touches_nothing(store, monkeypatch):
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    shutil.rmtree(arm.store_dir)
    before = _snapshot(store.cache)
    monkeypatch.setattr(artifacts, "detect_cuda_arch", lambda: pytest.fail("a listing probed for a device"))
    monkeypatch.setattr(artifacts, "entry_metadata", lambda *a: pytest.fail("the default listing read an entry"))
    assert [a["name"] for a in artifacts.list_artifacts("probe", cache_dir=store.cache)] == ["go2", "iiwa14"]
    assert _snapshot(store.cache) == before


@pytest.mark.parametrize("arguments", [dict(cuda_arch=120), dict(compatibility=True, cuda_arch=0),
                                       dict(compatibility=True, cuda_arch="120"), dict(compatibility=True, cuda_arch=True),
                                       dict(compatibility=True, cuda_arch=-1)])
def test_device_is_accepted_only_as_a_compute_capability_with_the_verdicts(store, arguments):
    store.build("iiwa14")
    with pytest.raises(ValueError, match="cuda_arch"):
        artifacts.list_artifacts("probe", cache_dir=store.cache, **arguments)


def test_compatibility_must_be_a_bool(store):
    with pytest.raises(TypeError, match="compatibility"):
        artifacts.list_artifacts("probe", cache_dir=store.cache, compatibility="yes")


# ─── compatible on the checks performed ───────────────────────────────────────────────────────

def test_sound_entries_are_compatible_on_named_checks_and_no_device_is_probed(store, monkeypatch):
    store.build("iiwa14"), store.build("go2", robot="go2")
    default = artifacts.list_artifacts("probe", cache_dir=store.cache)
    before = _snapshot(store.cache)
    monkeypatch.setattr(artifacts, "detect_cuda_arch", lambda: pytest.fail("a listing probed for a device"))
    monkeypatch.setattr(artifacts, "file_digest", lambda *a: pytest.fail("a listing hashed a file"))
    monkeypatch.setattr(artifacts, "validate_model_association", lambda *a, **k: pytest.fail("a listing read the files"))
    listed = artifacts.list_artifacts("probe", cache_dir=store.cache, compatibility=True)
    assert [{k: v for k, v in a.items() if k != "compatibility"} for a in listed] == default
    for a in listed:
        assert a["compatibility"] == {"verdict": "compatible", "reasons": [], "checked": CHECKS,
                                      "not_checked": ["cuda_arch", "file_contents"]}
    with_device = artifacts.list_artifacts("probe", cache_dir=store.cache, compatibility=True, cuda_arch=120)
    for a in with_device:
        assert a["compatibility"] == {"verdict": "compatible", "reasons": [], "checked": CHECKS + ["cuda_arch"],
                                      "not_checked": ["file_contents"]}
    assert artifacts.RECORD_CHECKS == tuple(CHECKS)
    assert _snapshot(store.cache) == before, "a listing writes nothing"


def test_second_name_for_one_entry_has_its_own_verdict_under_its_own_name(store):
    store.build("left"), store.build("right")
    listed = artifacts.list_artifacts("probe", cache_dir=store.cache, compatibility=True)
    assert [a["name"] for a in listed] == ["left", "right"]
    assert [{k: v for k, v in a.items() if k != "compatibility"} for a in listed] == artifacts.list_artifacts(
        "probe", cache_dir=store.cache)
    assert _verdicts(store) == {"left": listed[0]["compatibility"], "right": listed[1]["compatibility"]}
    assert listed[1]["compatibility"]["verdict"] == "compatible"


def test_wrong_device_is_incompatible_only_when_a_device_is_given(store):
    store.build("iiwa14")
    assert _verdicts(store)["iiwa14"]["verdict"] == "compatible"
    verdict = _verdicts(store, cuda_arch=90)["iiwa14"]
    assert verdict["verdict"] == "incompatible" and verdict["reasons"] == ["cuda_arch: recorded 120 (archs None) != current 90"]
    with pytest.raises(artifacts.ArtifactIncompatibleError) as refused:
        artifacts.load_artifact("probe", "iiwa14", cache_dir=store.cache, cuda_arch=90)
    assert list(refused.value.reasons) == verdict["reasons"]
    assert _probe(store.load("iiwa14"))["nv"] == 7      # the fixture loads with 120


def test_entry_of_a_multi_device_build_is_compatible_for_each_of_its_devices(store):
    built = store.build("iiwa14")
    path = built.store_dir / "build_inputs.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), cuda_archs=[86, 120])))
    assert _verdicts(store, cuda_arch=86)["iiwa14"]["verdict"] == "compatible"
    assert _verdicts(store, cuda_arch=89)["iiwa14"]["verdict"] == "incompatible"


# ─── incompatible, with the reasons of the load ───────────────────────────────────────────────

def _damage(store, built, how):
    """Damage that the records show: what a listing can see, and a load must refuse too."""
    entry = built.store_dir
    meta, inputs = entry / "meta.json", entry / "build_inputs.json"

    def rewrite(path, **changes):
        data = json.loads(path.read_text())
        for key, value in changes.items():
            data.pop(key, None) if value is ... else data.__setitem__(key, value)
        path.write_text(json.dumps(data))

    if how == "artifact missing":
        built.path.unlink()
    elif how == "header missing":
        built.header.unlink()
    elif how == "record missing":
        meta.unlink()
    elif how == "identity record missing":
        inputs.unlink()
    elif how == "entry missing":
        shutil.rmtree(entry)
    elif how == "schema of the record":
        rewrite(meta, artifact_schema=1)
    elif how == "schema of the identity record":
        rewrite(inputs, artifact_schema=1)
    elif how == "key schema":
        rewrite(inputs, key_schema=1)
    elif how == "numerics of the record":
        rewrite(meta, numerics="workspace-slots-2")
    elif how == "numerics of the identity record":
        rewrite(inputs, numerics="workspace-slots-2")
    elif how == "ABI: declared an extension for another interpreter":
        abi = dict(artifacts._python_abi_identity(), cache_tag="cpython-39", version=[3, 9])
        rewrite(meta, python_extension=True, python_abi=abi)
        rewrite(inputs, python_abi=abi)
    elif how == "ABI: the two records disagree":
        rewrite(meta, python_extension=True, python_abi=artifacts._python_abi_identity())
    elif how == "ABI: no declaration":
        rewrite(inputs, python_abi=...)
    elif how == "descriptor file missing":
        (entry / "model_descriptor.json").unlink()
    elif how == "descriptor file of another robot":
        other = store.build("go2", robot="go2")
        shutil.copyfile(other.store_dir / "model_descriptor.json", entry / "model_descriptor.json")
    elif how == "descriptor file damaged":
        (entry / "model_descriptor.json").write_text("{}")
    elif how == "record names another entry":
        rewrite(meta, content_key="0" * 64)
    elif how == "record names no entry":
        rewrite(meta, content_key=...)
    elif how == "device of the identity record":
        rewrite(inputs, cuda_arch="120")
    else:
        raise AssertionError(how)


RECORD_DAMAGE = ["artifact missing", "header missing", "record missing", "identity record missing", "entry missing",
                 "schema of the record", "schema of the identity record", "key schema", "numerics of the record",
                 "numerics of the identity record", "ABI: declared an extension for another interpreter",
                 "ABI: the two records disagree", "ABI: no declaration", "descriptor file missing",
                 "descriptor file of another robot", "descriptor file damaged", "record names another entry",
                 "record names no entry", "device of the identity record"]


@pytest.mark.parametrize("how", RECORD_DAMAGE)
def test_entry_a_load_refuses_for_its_records_is_incompatible_with_the_loads_reasons(store, how):
    built = store.build("iiwa14")
    store.build("sound", source="other")
    _damage(store, built, how)
    refusal = _refusal_of_a_load(store, "iiwa14")
    verdicts = _verdicts(store, cuda_arch=120)
    assert verdicts["iiwa14"]["verdict"] == "incompatible", verdicts["iiwa14"]
    assert set(verdicts["iiwa14"]) == {"verdict", "reasons"}
    assert verdicts["iiwa14"]["reasons"] == list(refusal.reasons) and refusal.reasons
    for reason in refusal.reasons:
        assert reason in str(refusal)
    # Without a device the verdict is the same: none of these is about the device given.
    assert _verdicts(store)["iiwa14"] == verdicts["iiwa14"]
    # Entries beside it are judged on their own.
    assert verdicts["sound"]["verdict"] == "compatible" and _probe(store.load("sound"))["nv"] == 7
    # And the remedy in the refusal works.
    store.build("iiwa14")
    assert _verdicts(store, cuda_arch=120)["iiwa14"]["verdict"] == "compatible" and _probe(store.load("iiwa14"))["nv"] == 7


def test_entry_that_is_not_the_build_registered_is_incompatible_with_the_loads_reason(store):
    """The list keeps the association of the build it registered; the record in the entry has another."""
    first = store.build("iiwa14")
    saved = (store.root / "manifest.json").read_bytes()
    store.build("iiwa14", force_rebuild=True)
    (store.root / "manifest.json").write_bytes(saved)
    refusal = _refusal_of_a_load(store, "iiwa14")
    verdict = _verdicts(store)["iiwa14"]
    assert verdict == {"verdict": "incompatible", "reasons": list(refusal.reasons)}
    assert "not the build that was registered" in verdict["reasons"][0] and first.content_key


def test_copied_entry_is_incompatible_and_one_whose_record_was_edited_still_is(store):
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    verdicts = _verdicts(store)
    assert verdicts["go2"]["verdict"] == "compatible"
    assert verdicts["iiwa14"]["verdict"] == "incompatible" and "another store entry" in verdicts["iiwa14"]["reasons"][0]
    _edit_record(arm.store_dir, content_key=arm.content_key)
    verdict = _verdicts(store)["iiwa14"]
    assert verdict["verdict"] == "incompatible" and "not the build that was registered" in verdict["reasons"][0]
    assert verdict["reasons"] == list(_refusal_of_a_load(store, "iiwa14").reasons)


@pytest.mark.parametrize("entry", [None, [], "text", 7, {}, {"content_key": 5}, {"content_key": "0" * 64, "artifact": 123},
                                   {"content_key": "0" * 64, "artifact": "../x"}], ids=repr)
def test_malformed_list_entry_is_reported_incompatible_not_raised(store, entry):
    store.build("iiwa14")
    manifest = store.root / "manifest.json"
    data = json.loads(manifest.read_text())
    data["artifacts"]["example"] = entry
    manifest.write_text(json.dumps(data))
    refusal = _refusal_of_a_load(store, "example")
    listed = artifacts.list_artifacts("probe", cache_dir=store.cache, compatibility=True)
    assert [a["name"] for a in listed] == ["iiwa14", "example"]
    broken = listed[1]
    assert broken["compatibility"] == {"verdict": "incompatible", "reasons": list(refusal.reasons)}
    assert {k: v for k, v in broken.items() if k not in ("name", "compatibility")} == (entry if isinstance(entry, dict) else {})
    assert listed[0]["compatibility"]["verdict"] == "compatible"


# ─── what the records cannot say ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("changed", ["artifact", "header"])
def test_file_whose_bytes_changed_is_still_compatible_on_the_checks_performed_and_the_load_refuses(store, changed):
    """The limit the verdict names: no file's contents are read."""
    built = store.build("iiwa14")
    path = built.path if changed == "artifact" else built.header
    path.write_bytes(path.read_bytes() + b"\n// changed\n")
    verdict = _verdicts(store, cuda_arch=120)["iiwa14"]
    assert verdict["verdict"] == "compatible" and "file_contents" in verdict["not_checked"]
    assert "model descriptor" in str(_refusal_of_a_load(store, "iiwa14"))


def test_records_that_cannot_be_read_are_unchecked_and_the_other_entries_are_judged(store, monkeypatch):
    built = store.build("iiwa14")
    store.build("go2", robot="go2")
    real = artifacts.entry_metadata

    def unreadable(entry, artifact):
        if Path(entry) == built.store_dir:
            raise PermissionError(13, "Permission denied", str(entry / "meta.json"))
        return real(entry, artifact)

    monkeypatch.setattr(artifacts, "entry_metadata", unreadable)
    verdicts = _verdicts(store)
    assert verdicts["iiwa14"]["verdict"] == "unchecked" and set(verdicts["iiwa14"]) == {"verdict", "reasons"}
    assert "Permission denied" in verdicts["iiwa14"]["reasons"][0]
    assert verdicts["go2"]["verdict"] == "compatible"
    # The load says the same of it: not a verdict on the entry, and by name.
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="artifact 'iiwa14' of 'probe' cannot be read.*Permission denied") as refused:
        store.load("iiwa14")
    assert refused.value._unreadable and list(refused.value.reasons) == verdicts["iiwa14"]["reasons"]


def test_entry_directory_without_permission_is_unchecked(store):
    assert os.geteuid() != 0, "run as an ordinary user: root reads a directory without permission"
    built = store.build("iiwa14")
    store.build("go2", robot="go2")
    Path(built.store_dir).chmod(0)
    try:
        verdicts = _verdicts(store)
    finally:
        Path(built.store_dir).chmod(0o755)
    assert verdicts["iiwa14"]["verdict"] == "unchecked" and verdicts["go2"]["verdict"] == "compatible"


def test_read_only_store_is_listed_with_verdicts_and_nothing_is_written(store):
    assert os.geteuid() != 0, "run as an ordinary user: root writes to a read-only directory"
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    shutil.rmtree(store.aside)
    paths = [store.cache, *store.cache.rglob("*")]
    for path in paths:
        path.chmod(0o555 if path.is_dir() else 0o444)
    try:
        before = _snapshot(store.cache)
        verdicts = _verdicts(store, cuda_arch=120)
        assert verdicts["go2"]["verdict"] == "compatible" and verdicts["iiwa14"]["verdict"] == "incompatible"
        assert "another store entry" in verdicts["iiwa14"]["reasons"][0]
        assert _snapshot(store.cache) == before
        (store.root / "manifest.lock").chmod(0o000)      # cannot even be opened to wait behind
        assert _verdicts(store, cuda_arch=120) == verdicts
    finally:
        for path in paths:
            path.chmod(0o755 if path.is_dir() else 0o644)


# ─── a replacement in flight ──────────────────────────────────────────────────────────────────

def _between_publication_and_registration(store, monkeypatch):
    """A forced rebuild stopped after it replaced the entry and before the list names the new build."""
    replaced, go_on, record = threading.Event(), threading.Event(), artifacts.keymap_record

    def wait(*args):
        replaced.set()
        assert go_on.wait(timeout=30)
        return record(*args)

    monkeypatch.setattr(artifacts, "keymap_record", wait)
    return replaced, go_on


def test_listing_during_a_rebuild_in_place_waits_for_the_registration_and_reports_the_new_build(store, monkeypatch):
    store.build("left"), store.build("right")
    replaced, go_on = _between_publication_and_registration(store, monkeypatch)
    with ThreadPoolExecutor(2) as pool:
        rebuild = pool.submit(store.build, "left", force_rebuild=True)
        assert replaced.wait(timeout=30)
        listing = pool.submit(artifacts.list_artifacts, "probe", cache_dir=store.cache, compatibility=True, cuda_arch=120)
        with pytest.raises(FutureTimeout):
            listing.result(timeout=1)       # behind the builder's lock, not an "incompatible" in passing
        go_on.set()
        forced = rebuild.result(timeout=30)
        listed = listing.result(timeout=30)
    # Two list entries for one store entry, each under its own name.
    assert [(a["name"], a["compatibility"]["verdict"]) for a in listed] == [("left", "compatible"), ("right", "compatible")]
    assert all(a["model_association"] == forced.meta["model_association"] for a in listed)
    for name in ("left", "right"):
        assert store.load(name).meta["model_association"] == forced.meta["model_association"]


def test_listing_that_cannot_take_the_lock_reports_what_it_saw(store, monkeypatch):
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    flock = artifacts.fcntl.flock

    def no_shared_locks(fd, operation):
        if operation == artifacts.fcntl.LOCK_SH:
            raise OSError(37, "No locks available")
        return flock(fd, operation)

    monkeypatch.setattr(artifacts.fcntl, "flock", no_shared_locks)
    assert _verdicts(store)["iiwa14"]["verdict"] == "incompatible"
    monkeypatch.undo()
    (store.root / "manifest.lock").unlink()
    assert _verdicts(store)["iiwa14"]["verdict"] == "incompatible"


def test_listing_without_an_incompatible_entry_takes_no_lock(store, monkeypatch):
    store.build("iiwa14")
    monkeypatch.setattr(artifacts, "_manifest_lock", lambda *a, **k: pytest.fail("a sound listing waited for a lock"))
    assert _verdicts(store)["iiwa14"]["verdict"] == "compatible"


# ─── a refused named load: one device probe, the second look behind the lock ──────────────────

def _watch(monkeypatch):
    """Records each device probe and each reading of the list with whether the shared lock was held."""
    events, held = [], []
    flock, manifest = artifacts.fcntl.flock, artifacts._load_manifest

    def watched_flock(fd, operation):
        result = flock(fd, operation)
        if operation == artifacts.fcntl.LOCK_SH:
            held.append(True)
        elif operation == artifacts.fcntl.LOCK_UN and held:
            held.pop()
        return result

    def watched_manifest(root, **kw):
        events.append("list read behind the lock" if held else "list read")
        return manifest(root, **kw)

    def probe():
        events.append("device probed behind the lock" if held else "device probed")
        return 120

    monkeypatch.setattr(artifacts.fcntl, "flock", watched_flock)
    monkeypatch.setattr(artifacts, "_load_manifest", watched_manifest)
    monkeypatch.setattr(artifacts, "detect_cuda_arch", probe)
    return events


def test_refused_named_load_probes_the_device_once_and_looks_again_behind_the_lock(store, monkeypatch):
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    events = _watch(monkeypatch)
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="another store entry"):
        artifacts.load_artifact("probe", "iiwa14", cache_dir=store.cache)       # no cuda_arch: the device is detected
    assert events == ["list read", "device probed", "list read behind the lock"]


def test_accepted_load_probes_once_and_an_unknown_name_or_a_given_device_never(store, monkeypatch):
    store.build("iiwa14")
    events = _watch(monkeypatch)
    assert _probe(artifacts.load_artifact("probe", "iiwa14", cache_dir=store.cache))["nv"] == 7
    assert events == ["list read", "device probed"]
    del events[:]
    with pytest.raises(artifacts.ArtifactNotFoundError):
        artifacts.load_artifact("probe", "nobody", cache_dir=store.cache)
    assert events == ["list read"]
    del events[:]
    assert _probe(artifacts.load_artifact("probe", "iiwa14", cache_dir=store.cache, cuda_arch=120))["nv"] == 7
    assert events == ["list read"]


def test_refusal_for_the_device_detected_is_the_same_on_both_looks(store, monkeypatch):
    store.build("iiwa14")
    probes = []
    monkeypatch.setattr(artifacts, "detect_cuda_arch", lambda: probes.append(1) or 90)
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="cuda_arch: recorded 120.*current 90") as refused:
        artifacts.load_artifact("probe", "iiwa14", cache_dir=store.cache)
    assert len(probes) == 1 and list(refused.value.reasons) == ["cuda_arch: recorded 120 (archs None) != current 90"]


def test_refusal_carries_its_reasons_one_sentence_each(store):
    built = store.build("iiwa14")
    for path in (built.store_dir / "meta.json", built.store_dir / "build_inputs.json"):
        path.write_text(json.dumps(dict(json.loads(path.read_text()), numerics="older", artifact_schema=1)))
    refusal = _refusal_of_a_load(store, "iiwa14")
    assert len(refusal.reasons) == 3 and all(r in str(refusal) for r in refusal.reasons)
    assert [r.split(":")[0] for r in refusal.reasons] == ["numerics", "artifact_schema", "artifact_schema"]
    assert artifacts.ArtifactIncompatibleError("made elsewhere").reasons == ()


# ─── from the independent review of December 23 ───────────────────────────────────────────────

@pytest.mark.parametrize("where", ["the record", "the record and the list"])
@pytest.mark.parametrize("field,value", [("schema", True), ("schema", 1.0), ("schema", "1"), ("artifact_sha256", 7),
                                         ("header_sha256", "not a digest"), ("descriptor_id", None)], ids=repr)
def test_association_that_only_compares_equal_to_a_real_one_is_incompatible_as_the_load_says(store, where, field, value):
    """`True == 1` in Python; the loader compares the association as JSON. The listing must not
    call compatible what the loader then refuses for its records."""
    built = store.build("iiwa14")
    association = dict(built.meta["model_association"], **{field: value})
    _edit_record(built.store_dir, model_association=association)
    if where == "the record and the list":
        manifest = store.root / "manifest.json"
        data = json.loads(manifest.read_text())
        data["artifacts"]["iiwa14"]["model_association"] = association
        manifest.write_text(json.dumps(data))
    refusal = _refusal_of_a_load(store, "iiwa14")
    verdict = _verdicts(store, cuda_arch=120)["iiwa14"]
    assert verdict["verdict"] == "incompatible"
    assert verdict["reasons"] == list(refusal.reasons) and "model descriptor" in verdict["reasons"][0]


@pytest.mark.parametrize("value", [True, 1.0], ids=repr)
def test_list_whose_association_only_compares_equal_to_the_records_is_not_that_registration(store, value):
    """The record is sound; the list states `true` or `1.0` where the record states `1`. In Python
    the two associations are equal. As JSON, which is what both files hold, they are not."""
    built = store.build("iiwa14")
    manifest = store.root / "manifest.json"
    data = json.loads(manifest.read_text())
    data["artifacts"]["iiwa14"]["model_association"] = dict(built.meta["model_association"], schema=value)
    manifest.write_text(json.dumps(data))
    refusal = _refusal_of_a_load(store, "iiwa14")
    assert any("not the build that was registered" in r for r in refusal.reasons), refusal.reasons
    verdict = _verdicts(store, cuda_arch=120)["iiwa14"]
    assert verdict["verdict"] == "incompatible" and verdict["reasons"] == list(refusal.reasons)


@pytest.mark.parametrize("record", ["meta.json", "build_inputs.json", "model_descriptor.json"])
@pytest.mark.parametrize("content", ["[" * 100000 + "]" * 100000, "9" * 6000], ids=["nested too deep", "a number too long"])
def test_record_no_parser_takes_costs_only_its_own_entry_a_verdict(store, record, content):
    built = store.build("iiwa14")
    store.build("go2", robot="go2")
    (built.store_dir / record).write_text(content)
    listed = artifacts.list_artifacts("probe", cache_dir=store.cache, compatibility=True, cuda_arch=120)
    verdicts = {a["name"]: a["compatibility"] for a in listed}
    assert verdicts["go2"]["verdict"] == "compatible"
    assert verdicts["iiwa14"]["verdict"] == "incompatible" and verdicts["iiwa14"]["reasons"] == list(
        _refusal_of_a_load(store, "iiwa14").reasons)


def test_listing_that_finds_an_incompatible_entry_looks_again_while_it_holds_the_lock(store, monkeypatch):
    """Waiting behind the lock and then looking after releasing it would let the next rebuild in:
    the second look itself must be made under the lock, as the named load makes it."""
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    events = _watch(monkeypatch)
    verdicts = _verdicts(store)
    assert verdicts["iiwa14"]["verdict"] == "incompatible"
    assert events == ["list read", "list read behind the lock"]
    del events[:]
    with pytest.raises(artifacts.ArtifactIncompatibleError):
        artifacts.load_artifact("probe", "iiwa14", cache_dir=store.cache, cuda_arch=120)
    assert events == ["list read", "list read behind the lock"]


def test_entry_replaced_between_the_two_looks_is_judged_as_it_is_behind_the_lock(store, monkeypatch):
    """The first look sees a copied entry. Before the second, another builder repairs it and
    registers the repair. The verdict and the load are of what the lock protects."""
    arm, dog = store.build("iiwa14"), store.build("go2", robot="go2")
    _copy_over(store, dog, arm)
    lock, repaired = artifacts._manifest_lock, []

    def repair_before_the_reader_gets_the_lock(root, *, shared=False):
        if shared and not repaired:
            repaired.append(store.build("iiwa14"))      # takes and releases the lock itself
        return lock(root, shared=shared)

    monkeypatch.setattr(artifacts, "_manifest_lock", repair_before_the_reader_gets_the_lock)
    assert _verdicts(store)["iiwa14"]["verdict"] == "compatible"
    assert repaired and repaired[0].compiled
    _copy_over(store, dog, repaired[0])
    shutil.rmtree(store.aside)
    del repaired[:]
    assert _probe(store.load("iiwa14"))["nv"] == 7 and repaired
