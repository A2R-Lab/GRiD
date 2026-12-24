"""A malformed entry of a consumer's list, or a malformed record of a store entry, is an artifact
error that names the entry and says what to do, never a raw TypeError, KeyError or AttributeError.

Codex's review of December 23 reproduced `TypeError` from `list_artifacts` for a null or list-valued
entry and from `load_artifact` for a numeric artifact file name. A consumer that catches
`ConsumerArtifactError` (HJCD-IK does, and then rebuilds) was bypassed by those. The shapes below
were found by walking every value a JSON document can hold through every field the loader reads.
"""
import itertools
import json
import shutil
from pathlib import Path

import pytest

from grid_rbd import _artifacts as artifacts
from test.test_consumer_entry_identity import store, _probe  # noqa: F401  (fixture)

KEY = "0123456789abcdef" * 4
# Every kind of value a JSON document holds, and the strings that are not names.
JSON_VALUES = [None, True, False, 0, 1, 123, -1, 1.5, "", "text", " ", ".", "..", "../outside", "a/b", "/absolute",
               "name\n", [], [1], ["artifact.so"], {}, {"a": 1}]


def _write_list(root, entries):
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps({"artifact_schema": artifacts.ARTIFACT_SCHEMA, "artifacts": entries}))


def _is_artifact_error_with_name_and_remedy(error, name="example"):
    assert isinstance(error, artifacts.ConsumerArtifactError), repr(error)
    text = str(error)
    assert repr(name) in text and "'demo'" in text, text
    assert "build_artifact" in text, text
    return True


def _not_a_record(value):
    return not isinstance(value, dict)


# ─── the list entry itself ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("entry", [v for v in JSON_VALUES if not isinstance(v, dict)], ids=repr)
def test_list_entry_that_is_not_a_record_is_an_artifact_error_from_list_and_load(tmp_path, entry):
    _write_list(artifacts.consumer_root(tmp_path, "demo"), {"example": entry})
    for call in (lambda: artifacts.list_artifacts("demo", cache_dir=tmp_path),
                 lambda: artifacts.load_artifact("demo", "example", cache_dir=tmp_path, cuda_arch=120)):
        with pytest.raises(Exception) as raised:
            call()
        assert _is_artifact_error_with_name_and_remedy(raised.value)
        assert isinstance(raised.value, artifacts.ArtifactIncompatibleError)
        assert "manifest.json" in str(raised.value)


def test_malformed_entry_is_named_among_sound_ones_and_the_others_still_load(store):
    arm = store.build("iiwa14")
    manifest = store.root / "manifest.json"
    data = json.loads(manifest.read_text())
    data["artifacts"].update(broken=None, alsobroken=[])
    manifest.write_text(json.dumps(data))
    assert _probe(store.load("iiwa14"))["nv"] == 7
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="'broken', 'alsobroken'.*manifest.json.*build_artifact"):
        artifacts.list_artifacts("probe", cache_dir=store.cache)     # every one of them is named
    for name in ("broken", "alsobroken"):
        with pytest.raises(artifacts.ArtifactIncompatibleError, match=f"'{name}'.*build_artifact"):
            store.load(name)
    # The remedy the message names works, and leaves the other entries as they were.
    assert _probe(store.build("broken"))["nv"] == 7 and _probe(store.load("broken"))["nv"] == 7
    assert json.loads(manifest.read_text())["artifacts"]["alsobroken"] == []
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="'alsobroken'.*manifest.json holds a list.*build_artifact"):
        artifacts.list_artifacts("probe", cache_dir=store.cache)
    assert _probe(store.build("alsobroken"))["nv"] == 7
    assert sorted(a["name"] for a in artifacts.list_artifacts("probe", cache_dir=store.cache)) == [
        "alsobroken", "broken", "iiwa14"]
    assert store.load("iiwa14").path == arm.path


@pytest.mark.parametrize("field", ["content_key", "artifact"])
@pytest.mark.parametrize("value", JSON_VALUES + ["absent"], ids=repr)
def test_record_with_a_field_of_any_shape_loads_or_is_an_artifact_error(tmp_path, field, value):
    """The entry is a record; one of the two fields that become a path is anything at all."""
    root = artifacts.consumer_root(tmp_path, "demo")
    entry = {"content_key": KEY, "artifact": "artifact.so"}
    if value == "absent":
        del entry[field]
    else:
        entry[field] = value
    _write_list(root, {"example": entry})
    (tmp_path / "outside").mkdir()      # what "../outside" would reach if a value were used as a path
    # The default listing returns a record as it is, whatever its fields hold.
    assert artifacts.list_artifacts("demo", cache_dir=tmp_path) == [{"name": "example", **entry}]
    with pytest.raises(Exception) as raised:
        artifacts.load_artifact("demo", "example", cache_dir=tmp_path, cuda_arch=120)
    assert _is_artifact_error_with_name_and_remedy(raised.value)
    assert isinstance(raised.value, artifacts.ArtifactIncompatibleError)


def test_artifact_name_in_the_list_never_reaches_a_file_outside_the_entry(store):
    """A relative path as the artifact name would pass the "is it there" test on any file of the store."""
    store.build("iiwa14")
    manifest = store.root / "manifest.json"
    data = json.loads(manifest.read_text())
    for value in ("../../manifest.json", "meta.json/../artifact.so", "./artifact.so", "sub/artifact.so"):
        data["artifacts"]["iiwa14"]["artifact"] = value
        manifest.write_text(json.dumps(data))
        with pytest.raises(artifacts.ArtifactIncompatibleError, match="'iiwa14'.*names no artifact file.*build_artifact"):
            store.load("iiwa14")
    assert _probe(store.build("iiwa14"))["nv"] == 7 and _probe(store.load("iiwa14"))["nv"] == 7


# ─── the records of the entry the list names ──────────────────────────────────────────────────

RECORD_FIELDS = {
    "meta.json": ["artifact_schema", "numerics", "content_key", "python_extension", "python_abi", "model_association",
                  "artifact", "cuda_arch"],
    "build_inputs.json": ["artifact_schema", "numerics", "key_schema", "cuda_arch", "cuda_archs", "python_abi"],
}


def _cases():
    for record, fields in RECORD_FIELDS.items():
        for field, value in itertools.product(fields, JSON_VALUES + ["absent"]):
            # With no device given and none detectable the recorded device is trusted, so it is read.
            for device in ("given", "not detectable") if field.startswith("cuda_arch") else ("given",):
                yield pytest.param(record, field, value, device, id=f"{record}:{field}={value!r}, device {device}")


@pytest.mark.parametrize("record,field,value,device", _cases())
def test_store_record_with_a_field_of_any_shape_loads_or_is_an_artifact_error(store, monkeypatch, record, field, value, device):
    """Every field `load_artifact` reads from meta.json and build_inputs.json, holding every kind of
    value: the load succeeds or is an artifact error, and an ordinary build always repairs it."""
    built = store.build("example")
    path = built.store_dir / record
    data = json.loads(path.read_text())
    original = data.get(field, "absent")
    if value == "absent":
        data.pop(field, None)
    else:
        data[field] = value
    path.write_text(json.dumps(data))
    monkeypatch.setattr(artifacts, "detect_cuda_arch", lambda: 0)
    load = lambda: artifacts.load_artifact("probe", "example", cache_dir=store.cache,
                                           cuda_arch=120 if device == "given" else None)
    if type(value) is type(original) and value == original:
        assert load().content_key == built.content_key      # the sound value
        return
    try:
        loaded = load()
    except Exception as error:      # noqa: BLE001  (the point: which exception)
        assert isinstance(error, artifacts.ArtifactIncompatibleError), repr(error)
        assert "'example'" in str(error) and "'probe'" in str(error), "a refusal names the artifact and its consumer"
        assert "build_artifact" in str(error)
    else:
        # Accepted: then nothing the caller is handed back depends on the changed field's shape.
        assert loaded.content_key == built.content_key and isinstance(loaded.cuda_arch, int)
        assert loaded.model_descriptor["nv"] == 7
    # Never left broken: an ordinary build gives a loadable entry again.
    store.build("example")
    assert _probe(store.load("example"))["nv"] == 7


@pytest.mark.parametrize("record", ["meta.json", "build_inputs.json", "model_descriptor.json"])
@pytest.mark.parametrize("content", ["", "not json", "null", "[]", "7", '"text"', "{}"])
def test_store_record_that_is_not_a_record_is_an_artifact_error(store, record, content):
    built = store.build("example")
    (built.store_dir / record).write_text(content)
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="'example' of 'probe'.*build_artifact"):
        store.load("example")
    assert _probe(store.build("example"))["nv"] == 7 and _probe(store.load("example"))["nv"] == 7


@pytest.mark.parametrize("damage", ["descriptor file", "header", "artifact", "association in the record"])
def test_refusal_for_the_model_association_names_the_artifact(store, damage):
    built = store.build("example")
    if damage == "association in the record":
        record = built.store_dir / "meta.json"
        record.write_text(json.dumps({k: v for k, v in json.loads(record.read_text()).items() if k != "model_association"}))
    else:
        path = {"descriptor file": built.store_dir / "model_descriptor.json", "header": built.header, "artifact": built.path}[damage]
        path.write_bytes(b"{}" if damage == "descriptor file" else path.read_bytes() + b" ")
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="artifact 'example' of 'probe'.*model descriptor.*build_artifact") as refused:
        store.load("example")
    assert refused.value.reasons and all("model descriptor" in reason for reason in refused.value.reasons)
    if damage != "association in the record":       # the artifact in hand still holds the record it was built with
        with pytest.raises(artifacts.ArtifactIncompatibleError, match="artifact 'example' of 'probe'.*model descriptor.*build_artifact"):
            built.model_descriptor


def test_entry_directory_replaced_by_a_file_is_an_artifact_error(store):
    built = store.build("example")
    shutil.rmtree(built.store_dir)
    Path(built.store_dir).write_text("not a directory")
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="'example'.*incomplete.*build_artifact"):
        store.load("example")


# ─── the list as a whole (already an artifact error; kept here so the shapes are in one place) ─

@pytest.mark.parametrize("document", ["null", "[]", "7", '"text"', "{}", '{"artifact_schema": 2}',
                                      '{"artifact_schema": 2, "artifacts": []}', '{"artifact_schema": 2, "artifacts": null}',
                                      '{"artifact_schema": "2", "artifacts": {}}', "not json", ""])
def test_list_that_is_not_a_list_of_artifacts_is_an_artifact_error(tmp_path, document):
    root = artifacts.consumer_root(tmp_path, "demo")
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(document)
    with pytest.raises(artifacts.ConsumerArtifactError, match="manifest.json.*(restore|emove)"):
        artifacts.list_artifacts("demo", cache_dir=tmp_path)
    # Met for one artifact, the error about the whole list also names that artifact.
    with pytest.raises(artifacts.ConsumerArtifactError, match="manifest.json.*(restore|emove).*artifact 'example' of 'demo'"):
        artifacts.load_artifact("demo", "example", cache_dir=tmp_path, cuda_arch=120)


def test_artifact_that_is_not_listed_is_said_so_with_the_way_to_build_it(tmp_path):
    with pytest.raises(artifacts.ArtifactNotFoundError, match="no artifact 'example' for consumer 'demo'.*build_artifact"):
        artifacts.load_artifact("demo", "example", cache_dir=tmp_path, cuda_arch=120)


# ─── shapes no parser or file system takes (the independent review's generator, December 23) ──

DEEP = "[" * 100000 + "]" * 100000        # RecursionError in json
HUGE = "9" * 6000                         # ValueError in json: an integer of more than 4,300 digits


def _calls(store, name="example"):
    """Every public call on the name; each returns or raises the artifact error, nothing else."""
    outcomes = {}
    for label, call in (("list", lambda: artifacts.list_artifacts("probe", cache_dir=store.cache)),
                        ("verdicts", lambda: artifacts.list_artifacts("probe", cache_dir=store.cache, compatibility=True)),
                        ("load", lambda: store.load(name)),
                        ("plan", lambda: store.build(name, plan_only=True)),
                        ("build", lambda: store.build(name))):
        try:
            outcomes[label] = call()
        except artifacts.ConsumerArtifactError as error:
            outcomes[label] = error
        except BaseException as error:      # noqa: BLE001  (the point: which exception)
            pytest.fail(f"{label} raised {type(error).__name__}: {str(error)[:200]}")
    return outcomes


def _replace_with(path, shape):
    path = Path(path)
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)
    if shape == "a directory":
        path.mkdir()
    elif shape == "a link to itself":
        path.symlink_to(path.name)
    elif shape == "a dangling link":
        path.symlink_to("nowhere")
    elif shape == "a file":
        path.write_text("x")
    elif shape == "nested too deep":
        path.write_text(DEEP)
    elif shape == "a number too long":
        path.write_text(HUGE)
    elif shape == "not text":
        path.write_bytes(b"\xff\xfe\x00{\x80")
    else:
        raise AssertionError(shape)


@pytest.mark.parametrize("record", ["meta.json", "build_inputs.json", "model_descriptor.json"])
@pytest.mark.parametrize("shape", ["a directory", "a link to itself", "a dangling link", "nested too deep",
                                   "a number too long", "not text"])
def test_record_of_a_shape_nothing_can_parse_is_refused_by_name_and_repaired_by_a_build(store, record, shape):
    built = store.build("example")
    healthy = store.build("go2", robot="go2")
    _replace_with(built.store_dir / record, shape)
    outcomes = _calls(store)
    assert isinstance(outcomes["load"], artifacts.ArtifactIncompatibleError), outcomes["load"]
    assert "'example' of 'probe'" in str(outcomes["load"]) and "build_artifact" in str(outcomes["load"])
    assert not outcomes["plan"]["cached"]
    verdicts = {a["name"]: a["compatibility"]["verdict"] for a in outcomes["verdicts"]}
    assert verdicts == {"example": "incompatible", "go2": "compatible"}
    assert [a["name"] for a in outcomes["list"]] == ["example", "go2"]
    # The ordinary build is the remedy, and it works.
    assert outcomes["build"].compiled and _probe(outcomes["build"])["nv"] == 7
    assert _probe(store.load("example"))["nv"] == 7 and store.build("example", plan_only=True)["cached"]
    assert _probe(store.load("go2"))["link"] == _probe(healthy)["link"]


@pytest.mark.parametrize("shape", ["a file", "a link to itself", "a dangling link"])
def test_something_else_where_an_entry_belongs_is_refused_by_name_and_replaced_by_a_build(store, shape):
    built = store.build("example")
    _replace_with(built.store_dir, shape)
    outcomes = _calls(store)
    assert isinstance(outcomes["load"], artifacts.ArtifactIncompatibleError) and "'example' of 'probe'" in str(outcomes["load"])
    assert outcomes["build"].compiled and Path(outcomes["build"].store_dir).is_dir() and not Path(built.store_dir).is_symlink()
    assert _probe(store.load("example"))["nv"] == 7
    assert not list((store.root / "store").glob(".replaced_*")), "what stood there is gone"


def test_link_to_another_entry_where_an_entry_belongs_is_replaced_and_the_other_entry_is_untouched(store):
    """The link leads to a whole entry, another robot's. A build of this name removes the link, never
    what it leads to, and publishes its own entry in the link's place."""
    built = store.build("example")
    healthy = store.build("go2", robot="go2")
    there = sorted(p.name for p in healthy.store_dir.iterdir())
    shutil.rmtree(built.store_dir)
    built.store_dir.symlink_to(healthy.store_dir, target_is_directory=True)
    outcomes = _calls(store)
    assert isinstance(outcomes["load"], artifacts.ArtifactIncompatibleError) and "'example' of 'probe'" in str(outcomes["load"])
    assert not outcomes["plan"]["cached"]
    assert outcomes["build"].compiled and built.store_dir.is_dir() and not built.store_dir.is_symlink()
    assert _probe(store.load("example"))["nv"] == 7 and store.build("example", plan_only=True)["cached"]
    assert sorted(p.name for p in healthy.store_dir.iterdir()) == there
    assert _probe(store.load("go2"))["link"] == _probe(healthy)["link"] and not store.build("go2", robot="go2").compiled
    assert not list((store.root / "store").glob(".replaced_*")), "what stood there is gone"


@pytest.mark.parametrize("content", [b"", b"\xff\xfe", b"../../manifest.json\n", b"/etc\n", b"a" * 100000, b"ab\x00cd\n", b".\n", b"..\n",
                                     b"0" * 64 + b"\n", "a directory", "a link to itself"], ids=lambda c: repr(c)[:24])
def test_pointer_that_is_not_a_content_key_is_no_pointer(store, content):
    """Its content becomes a directory name. Anything but a key is a miss, and the build writes it again."""
    built = store.build("example")
    pointer = store.root / "bykey" / built.input_key
    if isinstance(content, bytes):
        pointer.write_bytes(content)
    else:
        _replace_with(pointer, content)
    outcomes = _calls(store)
    assert _probe(outcomes["load"])["nv"] == 7, "the list still names the entry"
    assert not outcomes["plan"]["cached"] and outcomes["plan"]["content_key"] is None
    again = outcomes["build"]
    assert not again.compiled and again.content_key == built.content_key, "found again by its content"
    assert pointer.read_text().strip() == built.content_key and store.build("example", plan_only=True)["cached"]


def test_pointer_whose_content_names_a_second_key_on_another_line_is_no_pointer(store):
    built = store.build("example")
    pointer = store.root / "bykey" / built.input_key
    pointer.write_text(built.content_key + "\nx\n")
    assert not store.build("example", plan_only=True)["cached"]
    assert store.build("example").content_key == built.content_key and pointer.read_text() == built.content_key + "\n"


@pytest.mark.parametrize("field", ["content_key", "artifact"])
def test_name_in_the_list_longer_than_a_file_name_is_refused_by_name(store, field):
    store.build("example")
    manifest = store.root / "manifest.json"
    data = json.loads(manifest.read_text())
    data["artifacts"]["example"][field] = "a" * 70000
    manifest.write_text(json.dumps(data))
    outcomes = _calls(store)
    assert isinstance(outcomes["load"], artifacts.ArtifactIncompatibleError)
    assert "'example' of 'probe'" in str(outcomes["load"]) and len(str(outcomes["load"])) < 2000
    assert _probe(outcomes["build"])["nv"] == 7 and _probe(store.load("example"))["nv"] == 7


@pytest.mark.parametrize("what,shape", [("manifest.json", "a directory"), ("manifest.json", "nested too deep"),
                                        ("manifest.json", "a number too long"), ("manifest.json", "not text"),
                                        ("manifest.lock", "a directory"), ("bykey", "a file"), ("store", "a file"),
                                        (".", "a file")])
def test_something_else_where_the_store_keeps_its_files_is_an_artifact_error_that_names_the_path(store, what, shape):
    store.build("example")
    path = store.root / what
    _replace_with(path, shape)
    outcomes = _calls(store)
    errors = {label: o for label, o in outcomes.items() if isinstance(o, artifacts.ConsumerArtifactError)}
    assert "build" in errors or _probe(outcomes["build"])["nv"] == 7
    for label, error in errors.items():
        assert str(store.root) in str(error) or "'example'" in str(error), (label, str(error))
        if not isinstance(error, artifacts.ArtifactNotFoundError):       # "no artifact of that name" needs no remedy
            assert any(word in str(error) for word in ("emove", "restore", "cache_dir", "build_artifact")), (label, str(error))
    if what in ("manifest.lock", "bykey", "store", "."):
        assert "build" in errors and "cannot be used for artifact 'example' of 'probe'" in str(errors["build"])
        assert str(path if what != "." else store.root) in str(errors["build"]), "the build names what is in the way"


def test_failure_no_check_foresees_costs_only_its_own_entry_a_verdict(store, monkeypatch):
    """Every damaged shape known is a verdict by the checks themselves. Behind them stands one rule:
    whatever reading one entry's records raises, the other entries keep their verdicts."""
    built = store.build("example")
    store.build("go2", robot="go2")
    check = artifacts.validate_recorded_descriptor

    def failing_disk(entry_dir, meta):
        if Path(entry_dir) == built.store_dir:
            raise OSError(5, "Input/output error")
        return check(entry_dir, meta)

    monkeypatch.setattr(artifacts, "validate_recorded_descriptor", failing_disk)
    listed = artifacts.list_artifacts("probe", cache_dir=store.cache, compatibility=True, cuda_arch=120)
    verdicts = {a["name"]: a["compatibility"] for a in listed}
    assert verdicts["go2"]["verdict"] == "compatible"
    assert verdicts["example"]["verdict"] == "unchecked" and "Input/output error" in verdicts["example"]["reasons"][0]


def test_record_that_cannot_be_read_for_its_permissions_is_said_so_and_never_taken_for_missing(store):
    """A permission failure is not a missing record: nothing is rebuilt over a store that cannot be read."""
    import os
    assert os.geteuid() != 0, "run as an ordinary user: root reads everything"
    built = store.build("example")
    store.build("go2", robot="go2")
    before = _probe(built)["link"]
    (built.store_dir / "meta.json").chmod(0)
    try:
        outcomes = _calls(store)
    finally:
        (built.store_dir / "meta.json").chmod(0o644)
    assert isinstance(outcomes["load"], artifacts.ArtifactIncompatibleError) and outcomes["load"]._unreadable
    assert "'example' of 'probe' cannot be read" in str(outcomes["load"]) and "force_rebuild" in str(outcomes["load"])
    verdicts = {a["name"]: a["compatibility"]["verdict"] for a in outcomes["verdicts"]}
    assert verdicts == {"example": "unchecked", "go2": "compatible"}
    for label in ("plan", "build"):
        assert isinstance(outcomes[label], artifacts.ConsumerArtifactError), label
        assert "'example' of 'probe'" in str(outcomes[label]) and "PermissionError" in str(outcomes[label])
    assert _probe(store.load("example"))["link"] == before, "nothing was rebuilt meanwhile"
