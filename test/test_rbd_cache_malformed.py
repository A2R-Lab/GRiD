"""A malformed robot cache list, list entry, record or pointer is an error that names it and says
what to do, or a miss that registration repairs. It is never a raw TypeError, KeyError,
AttributeError, JSONDecodeError, RecursionError or UnicodeDecodeError, and it never keeps a healthy
robot from being registered or loaded.

The independent review of December 23 walked 879 shapes through the robot cache: 59 raised raw
errors, and a malformed entry under one name made `register_robot` of another robot raise
`AttributeError`. The consumer store's counterpart is test_consumer_malformed_entries.py.

CPU only: the cache, its list and its records are real, generation and compilation are stand-ins.
"""
import json
import shutil
from pathlib import Path

import pytest

import grid_rbd
from grid_rbd import _cache

from test.wrapper_build_stubs import ARCH, _HandleStub, _clean_generation_env, _warm, stubs  # noqa: F401

OTHER_URDF = "<robot name='other_robot'><link name='base'/><link name='tip'/></robot>"
DEEP = "[" * 100000 + "]" * 100000        # RecursionError in json
HUGE = "9" * 6000                         # ValueError in json: an integer of more than 4,300 digits
EXPECTED = (grid_rbd.StaleRobotError, grid_rbd.RobotNotRegisteredError)


@pytest.fixture
def cache(stubs, monkeypatch):
    """Two registered robots: "probe", whose entry or record is damaged in each test, and "other"."""
    monkeypatch.setattr(grid_rbd, "RobotHandle", _HandleStub)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)
    stubs.probe = _warm(stubs, "probe")
    stubs.emitted, stubs.library, stubs.joints = "// grid.cuh of the other robot\n", b"\x7fELF-other robot", 2
    stubs.other = grid_rbd.warm_robot("other", urdf_string=OTHER_URDF, cache_dir=stubs.cache_dir, cuda_arch=ARCH)
    stubs.emitted, stubs.library, stubs.joints = "// grid.cuh v1\n", b"\x7fELF-stub", 1
    stubs.manifest = stubs.cache_dir / "manifest.json"
    return stubs


def _other(cache, **kw):
    cache.emitted, cache.library, cache.joints = "// grid.cuh of the other robot\n", b"\x7fELF-other robot", 2
    try:
        return grid_rbd.warm_robot("other", urdf_string=OTHER_URDF, cache_dir=cache.cache_dir, cuda_arch=ARCH, **kw)
    finally:
        cache.emitted, cache.library, cache.joints = "// grid.cuh v1\n", b"\x7fELF-stub", 1


def _calls(cache, name="probe"):
    """Every entry point on the name: each returns, or raises one of the robot errors or a
    RuntimeError that says what to do. Anything else fails the test."""
    outcomes = {}
    for label, call in (("list", lambda: grid_rbd.list_registered(cache_dir=cache.cache_dir)),
                        ("get", lambda: grid_rbd.get_robot(name, cache_dir=cache.cache_dir)),
                        ("get other", lambda: grid_rbd.get_robot("other", cache_dir=cache.cache_dir)),
                        ("plan", lambda: _warm(cache, name, plan_only=True)),
                        ("register other", lambda: _other(cache)),
                        ("register", lambda: _warm(cache, name))):
        try:
            outcomes[label] = call()
        except EXPECTED as error:
            outcomes[label] = error
        except RuntimeError as error:
            assert type(error) is RuntimeError, f"{label} raised {type(error).__name__}: {str(error)[:200]}"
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
    elif shape == "a file":
        path.write_text("x")
    else:
        path.write_bytes(shape if isinstance(shape, bytes) else shape.encode())


def _sound(cache):
    """Registration is the remedy: afterwards both robots load as themselves and nothing more is built."""
    built = cache.compile_calls
    assert _warm(cache, "probe")[:2] == cache.probe[:2] and cache.compile_calls == built
    assert Path(grid_rbd.get_robot("probe", cache_dir=cache.cache_dir).so_path).read_bytes() == b"\x7fELF-stub"
    assert Path(grid_rbd.get_robot("other", cache_dir=cache.cache_dir).so_path).read_bytes() == b"\x7fELF-other robot"
    assert sorted(e["name"] for e in grid_rbd.list_registered(cache_dir=cache.cache_dir)) == ["other", "probe"]


# ─── an entry of the list ─────────────────────────────────────────────────────────────────────

ENTRIES = [None, True, 0, 1.5, "", "text", "../../x", "a" * 70000, [], ["x"], {}, {"x": 1}, {"cache_key": None},
           {"cache_key": 5}, {"cache_key": ""}, {"cache_key": "../../x"}, {"cache_key": "a/b"}, {"cache_key": "a" * 70000},
           {"cache_key": ["x"]}, {"cache_key": "0" * 64, "cuda_arch": "120"}, {"cache_key": "0" * 64, "cuda_arch": [120]}]


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: repr(e)[:28])
def test_list_entry_that_is_no_registration_is_named_and_blocks_no_other_robot(cache, entry):
    data = json.loads(cache.manifest.read_text())
    data["robots"]["probe"] = entry
    cache.manifest.write_text(json.dumps(data))
    outcomes = _calls(cache)
    # The robot is not registered, said by name with the way to register it.
    assert isinstance(outcomes["get"], grid_rbd.RobotNotRegisteredError) and "'probe'" in str(outcomes["get"])
    assert "register_robot" in str(outcomes["get"])
    assert type(outcomes["list"]) is RuntimeError and "'probe'" in str(outcomes["list"])
    assert str(cache.manifest) in str(outcomes["list"]) and "register_robot" in str(outcomes["list"])
    # The healthy robot loads and registers as before.
    assert Path(outcomes["get other"].so_path).read_bytes() == b"\x7fELF-other robot"
    assert outcomes["register other"][:2] == cache.other[:2]
    # Registering the name again replaces the entry; the compiled entry was sound and is reused.
    assert outcomes["register"][:2] == cache.probe[:2]
    _sound(cache)


# ─── a registration that states something else than the entry's record ────────────────────────

@pytest.mark.parametrize("field", ["NUM_VEL", "max_batch", "cuda_arch", "dtype", "content_key"])
@pytest.mark.parametrize("value", ["deleted", None, True, 0, 1.5, "text", [1], {"x": 1}], ids=repr)
def test_registration_that_states_another_value_than_the_record_is_refused_by_name_and_bound_again(cache, field, value):
    """The handle is given the list's entry and believes it. The list sits outside the store entry,
    whose record is checked against the library and the sources; an edited list was returned as it was."""
    key, so, meta = cache.probe
    assert field in meta
    data = json.loads(cache.manifest.read_text())
    assert data["robots"]["probe"] == {"cache_key": key, **meta}, "a registration is the record, under the entry's key"
    if value == "deleted":
        del data["robots"]["probe"][field]
    else:
        data["robots"]["probe"][field] = value
    cache.manifest.write_text(json.dumps(data))
    if field == "cuda_arch" and type(value) is not int:
        return _sound_after_registration(cache)       # no registration at all: covered above
    with pytest.raises(grid_rbd.StaleRobotError, match="'probe'.*register_robot") as refused:
        grid_rbd.get_robot("probe", cache_dir=cache.cache_dir)
    assert any(r.startswith("registration:") and field in r for r in refused.value.reasons), refused.value.reasons
    assert Path(grid_rbd.get_robot("other", cache_dir=cache.cache_dir).so_path).read_bytes() == b"\x7fELF-other robot"
    _sound_after_registration(cache)


def _sound_after_registration(cache):
    built = (cache.generate_calls, cache.compile_calls)
    assert _warm(cache, "probe")[:2] == cache.probe[:2] and (cache.generate_calls, cache.compile_calls) == built
    assert json.loads(cache.manifest.read_text())["robots"]["probe"] == {"cache_key": cache.probe[0], **cache.probe[2]}
    _sound(cache)


def test_rebuild_in_place_under_one_name_keeps_the_other_names_of_the_entry_registered(cache):
    """Two names on one entry; the entry is rebuilt under one of them and its record changes with it
    (two URDF revisions can emit the same code). The other name states the record that is there."""
    key, so, meta = cache.probe
    assert _warm(cache, "second")[0] == key
    cache.joints = 3                                    # the same sources, another record
    try:
        rebuilt = _warm(cache, "second", force_rebuild=True)
    finally:
        cache.joints = 1
    assert rebuilt[0] == key and rebuilt[2]["NUM_VEL"] == 3 != meta["NUM_VEL"]
    first = grid_rbd.get_robot("probe", cache_dir=cache.cache_dir)
    assert first.entry == {"cache_key": key, **rebuilt[2]} == grid_rbd.get_robot("second", cache_dir=cache.cache_dir).entry


def test_registration_attributes_the_sampled_report_to_its_own_urdf(cache):
    """The one field a registration states differently by design: the URDF a sampled overlap report is attributed to."""
    key, so, meta = cache.probe
    report = {"margin_m": 0.02, "artifact_identity": {"urdf_sha256": "0" * 64, "content": "c"}}
    record = so.parent / "meta.json"
    record.write_text(json.dumps(dict(json.loads(record.read_text()), sphere_overlap=report)))
    data = json.loads(cache.manifest.read_text())
    mine = dict(report, artifact_identity=dict(report["artifact_identity"], urdf_sha256="1" * 64))
    data["robots"]["probe"]["sphere_overlap"] = mine
    cache.manifest.write_text(json.dumps(data))
    entry = data["robots"]["probe"]
    assert _cache.registration_reasons(entry, so.parent) == []
    entry["sphere_overlap"] = dict(mine, margin_m=0.03)
    assert _cache.registration_reasons(entry, so.parent)[0].startswith("registration:")


def test_malformed_entry_under_a_third_name_blocks_neither_robot(cache):
    data = json.loads(cache.manifest.read_text())
    data["robots"].update(ghost=None, phantom=[1])
    cache.manifest.write_text(json.dumps(data))
    outcomes = _calls(cache)
    assert Path(outcomes["get"].so_path).read_bytes() == b"\x7fELF-stub"
    assert outcomes["register"][:2] == cache.probe[:2] and outcomes["register other"][:2] == cache.other[:2]
    assert type(outcomes["list"]) is RuntimeError and "'ghost', 'phantom'" in str(outcomes["list"])
    assert json.loads(cache.manifest.read_text())["robots"]["ghost"] is None, "left as it is: it is nobody's registration"
    with pytest.raises(grid_rbd.RobotNotRegisteredError, match="'ghost'"):
        grid_rbd.get_robot("ghost", cache_dir=cache.cache_dir)


# ─── the list as a file ───────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("shape", ["", "not json", "null", "[]", "7", '"text"', '{"schema_version": 1, "robots": []}',
                                   '{"schema_version": 1, "robots": null}', DEEP, HUGE, b"\xff\xfe\x00{\x80",
                                   "a directory", "a link to itself"], ids=lambda s: repr(s)[:28])
def test_list_that_cannot_be_read_is_an_error_that_names_the_file_and_changes_nothing(cache, shape):
    _replace_with(cache.manifest, shape)
    entries = sorted(p.name for p in (cache.cache_dir / "store").iterdir())
    outcomes = _calls(cache)
    for label, outcome in outcomes.items():
        if label == "plan":
            continue        # a plan reads no list
        assert type(outcome) is RuntimeError, (label, outcome)
        assert str(cache.manifest) in str(outcome) and "emove" in str(outcome), (label, str(outcome))
    assert sorted(p.name for p in (cache.cache_dir / "store").iterdir()) == entries
    # The remedy in the message: remove the file, register again, nothing is compiled.
    _replace_with(cache.manifest, "a file")
    cache.manifest.unlink()
    built = cache.compile_calls
    assert _warm(cache, "probe")[:2] == cache.probe[:2] and _other(cache)[:2] == cache.other[:2]
    assert cache.compile_calls == built
    _sound(cache)


def test_list_without_its_robots_holds_none_and_takes_registrations(cache):
    cache.manifest.write_text(json.dumps({"schema_version": 1}))
    outcomes = _calls(cache)
    assert outcomes["list"] == [] or [e["name"] for e in outcomes["list"]] == []
    assert isinstance(outcomes["get"], grid_rbd.RobotNotRegisteredError)
    assert outcomes["register"][:2] == cache.probe[:2] and outcomes["register other"][:2] == cache.other[:2]
    _sound(cache)


def test_lock_file_that_is_a_directory_is_an_error_that_names_it(cache):
    _replace_with(cache.cache_dir / "manifest.lock", "a directory")
    outcomes = _calls(cache)
    assert Path(outcomes["get"].so_path).read_bytes() == b"\x7fELF-stub", "reading takes no lock"
    assert type(outcomes["register"]) is RuntimeError and str(cache.cache_dir / "manifest.lock") in str(outcomes["register"])


@pytest.mark.parametrize("shape", ["a file", "a link to itself", "a link to nowhere"])
def test_something_else_where_the_pointer_directory_belongs_is_an_error_that_names_it(cache, shape):
    bykey, aside = cache.cache_dir / "bykey", cache.cache_dir / "bykey-aside"
    bykey.rename(aside)
    if shape == "a link to nowhere":
        bykey.symlink_to("nothing")
    else:
        _replace_with(bykey, shape)
    outcomes = _calls(cache)
    for call in ("get", "get other"):
        assert Path(outcomes[call].so_path).is_file(), "a named lookup reads no pointer"
    for call in ("register", "register other"):
        error = outcomes[call]
        assert type(error) is RuntimeError and str(bykey) in str(error) and "Remove" in str(error), error
    built = cache.compile_calls
    bykey.unlink()                  # what the message says
    assert _warm(cache, "probe")[:2] == cache.probe[:2] and _other(cache)[:2] == cache.other[:2]
    assert cache.compile_calls == built, "the compiled robots were kept"
    _sound(cache)


# ─── the records and files of the entry the list names ────────────────────────────────────────

RECORD_SHAPES = ["", "not json", "null", "[]", "7", DEEP, HUGE, b"\xff\xfe\x00{\x80", "a directory", "a link to itself"]
# The entry's own record in these four shapes, and something else where the entry belongs, are
# read by warm_robot through `_store.entry_metadata` and `_store.publish_entry`, which
# `__init__.py` imports. They are tested where it imports the readers of `_cache` instead
# (test_rbd_cache_request.py, with the hunk for that file).
THROUGH_WARM_ROBOT = [("meta.json", shape) for shape in (DEEP, HUGE, "a directory", "a link to itself")]


@pytest.mark.parametrize("record,shape", [(record, shape) for record in ("meta.json", "build_inputs.json")
                                          for shape in RECORD_SHAPES if (record, shape) not in THROUGH_WARM_ROBOT],
                         ids=lambda v: repr(v)[:28])
def test_record_of_any_shape_is_refused_by_name_and_repaired_by_registration(cache, record, shape):
    _record_of_a_shape(cache, record, shape)


def _record_of_a_shape(cache, record, shape):
    key, so, _ = cache.probe
    _replace_with(so.parent / record, shape)
    outcomes = _calls(cache)
    assert isinstance(outcomes["get"], grid_rbd.StaleRobotError) and "'probe'" in str(outcomes["get"])
    assert "register_robot" in str(outcomes["get"])
    assert not outcomes["plan"]["cached"]
    assert Path(outcomes["get other"].so_path).read_bytes() == b"\x7fELF-other robot"
    assert outcomes["register"][:2] == (key, so) and so.read_bytes() == b"\x7fELF-stub"
    assert json.loads((so.parent / record).read_text()), "the record is whole again"
    _sound(cache)


@pytest.mark.parametrize("shape", ["a directory", "a link to itself", ""])
def test_library_that_is_not_a_file_is_refused_by_name_and_rebuilt(cache, shape):
    key, so, _ = cache.probe
    _replace_with(so, shape)
    outcomes = _calls(cache)
    assert isinstance(outcomes["get"], (grid_rbd.StaleRobotError, RuntimeError)) and "'probe'" in str(outcomes["get"])
    assert not outcomes["plan"]["cached"]
    assert outcomes["register"][:2] == (key, so) and so.read_bytes() == b"\x7fELF-stub"
    _sound(cache)


def _something_else_where_an_entry_belongs(cache, shape):
    key, so, _ = cache.probe
    _replace_with(so.parent, shape)
    outcomes = _calls(cache)
    assert not isinstance(outcomes["get"], _HandleStub) and "'probe'" in str(outcomes["get"])
    assert outcomes["register"][:2] == (key, so) and so.is_file() and not so.parent.is_symlink()
    _sound(cache)


@pytest.mark.parametrize("content", [b"", b"\xff\xfe", b"../../manifest.json\n", b"/etc\n", b"a" * 100000, b"ab\x00cd\n", b".\n",
                                     b"..\n", b"0" * 64 + b"\n", "a directory", "a link to itself"], ids=lambda c: repr(c)[:24])
def test_pointer_that_is_not_a_content_key_is_no_pointer(cache, content):
    key, so, _ = cache.probe
    plan = _warm(cache, "probe", plan_only=True)
    pointer = cache.cache_dir / "bykey" / plan["input_key"]
    assert plan["cached"] and pointer.read_text().strip() == key
    _replace_with(pointer, content)
    outcomes = _calls(cache)
    assert Path(outcomes["get"].so_path).read_bytes() == b"\x7fELF-stub", "the list still names the entry"
    assert not outcomes["plan"]["cached"]
    built = cache.compile_calls - 0
    assert outcomes["register"][:2] == (key, so), "found again by its content"
    assert pointer.read_text().strip() == key and _warm(cache, "probe", plan_only=True)["cached"]
    assert cache.compile_calls == built


def test_pointer_that_leads_out_of_the_store_is_no_pointer(cache, tmp_path):
    """A pointer names an entry of its own store by its key. One that spells a path leads to an entry
    of another cache, a whole and sound one for the same request, which every check of the entry passes."""
    key, so, _ = cache.probe
    here, cache.cache_dir = cache.cache_dir, tmp_path / "another cache"
    try:
        elsewhere = _warm(cache, "probe")
    finally:
        cache.cache_dir = here
    assert elsewhere[0] == key and elsewhere[1] != so
    plan = _warm(cache, "probe", plan_only=True)
    pointer = here / "bykey" / plan["input_key"]
    import os
    pointer.write_text(os.path.relpath(elsewhere[1].parent, here / "store") + "\n")
    assert (here / "store" / pointer.read_text().strip() / "robot.so").samefile(elsewhere[1])
    assert _cache.keymap_lookup(here, plan["input_key"]) is None
    again = _warm(cache, "probe")
    assert again[:2] == (key, so), "the entry of this store, by its key"
    assert json.loads(cache.manifest.read_text())["robots"]["probe"]["cache_key"] == key
    assert pointer.read_text().strip() == key
