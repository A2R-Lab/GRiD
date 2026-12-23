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
    for call in (lambda: artifacts.list_artifacts("demo", cache_dir=tmp_path),
                 lambda: artifacts.load_artifact("demo", "example", cache_dir=tmp_path, cuda_arch=120)):
        with pytest.raises(artifacts.ConsumerArtifactError, match="manifest.json"):
            call()
