"""`register_robot` reuses a robot entry only when the request leads to it again.

The residual of the copied-library fix (night/reports/p-cache.md, "a record edited by hand to name
the entry is refused by a named lookup, but a new register_robot from source accepts it"): the
complete entry of another robot copied over this one, its record edited to name its new place.
Every file agrees with every other, so the plan said "cached" and the registration returned the
other robot's library and sizes under this robot's name, and bound the name to them. Here the
plan is stale, an ordinary registration rebuilds, on both lookups and when the copy lands during
the compile, and a named lookup in the same store returns this robot afterwards.

These go through `warm_robot`, which calls `_cache.source_reasons` (test_rbd_cache_sources.py
tests that function alone).
"""
import fcntl
import json
import shutil
from pathlib import Path

import pytest

import grid_rbd
from grid_assets import robot_urdf
from grid_rbd import _cache

from test.wrapper_build_stubs import ARCH, _HandleStub, _clean_generation_env, _warm, stubs  # noqa: F401
from test.test_rbd_cache_sources import _before_proofs, _copy_in, _proofs, _relabel, robots  # noqa: F401

OTHER_URDF = "<robot name='other_robot'><link name='base'/><link name='tip'/></robot>"


def _get(cache_dir, monkeypatch, name):
    monkeypatch.setattr(grid_rbd, "RobotHandle", _HandleStub)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)
    return grid_rbd.get_robot(name, cache_dir=cache_dir)


def _calls(st):
    return st.generate_calls, st.compile_calls


@pytest.mark.parametrize("proofs", ["its own", "the copied entry's", "none (written before proofs)"])
@pytest.mark.parametrize("manifest", ["kept", "lost"])
@pytest.mark.parametrize("lookup", ["pointer", "content key"])
def test_whole_entry_of_another_robot_relabelled_for_this_one_is_planned_stale_and_rebuilt(robots, monkeypatch, manifest, lookup, proofs):
    (key, so, meta), (dog_key, dog_so, _) = robots.warm("iiwa14"), robots.warm("go2")
    assert (meta["num_vel"], so.read_bytes()) == (7, b"\x7fELF-stub nv=7")
    if proofs != "its own":
        _before_proofs(so.parent)
    if proofs == "the copied entry's":
        shutil.copytree(dog_so.parent / "requests", so.parent / "requests")
    _copy_in(dog_so.parent, so.parent)
    _relabel(so.parent)
    assert so.read_bytes() == b"\x7fELF-stub nv=12"
    # Without proofs every file agrees with every other and the record names the entry: the gap.
    assert (_cache.library_reasons(so.parent) == []) == (proofs == "none (written before proofs)")
    if manifest == "kept":
        refusal = "not the build that was registered" if proofs == "none (written before proofs)" else "not the library this entry was proved with"
        with pytest.raises(grid_rbd.StaleRobotError, match=refusal):
            _get(robots.cache_dir, monkeypatch, "iiwa14")
    else:
        (robots.cache_dir / "manifest.json").unlink()      # no second witness outside the entry
    plan = robots.warm("iiwa14", plan_only=True)
    assert not plan["cached"] and plan["content_key"] is None and plan["store_dir"] is None
    assert len(plan["stale_reasons"]) == 1 and plan["stale_reasons"][0].startswith(
        "generated sources:" if proofs == "none (written before proofs)" else "robot.so: it is not the library")
    before = _calls(robots)
    with monkeypatch.context() as patch:
        if lookup == "content key":
            patch.setattr(_cache, "keymap_lookup", lambda *a: None)
            patch.setattr(grid_rbd, "keymap_lookup", lambda *a: None)
        rebuilt_key, rebuilt_so, rebuilt = robots.warm("iiwa14")       # no force_rebuild
    assert (rebuilt_key, rebuilt_so) == (key, so) and _calls(robots) == (before[0] + 1, before[1] + 1)
    assert rebuilt["num_vel"] == 7 and rebuilt["model_descriptor"]["nv"] == 7 and so.read_bytes() == b"\x7fELF-stub nv=7"
    handle = _get(robots.cache_dir, monkeypatch, "iiwa14")
    assert handle.entry["num_vel"] == 7 and Path(handle.so_path).read_bytes() == b"\x7fELF-stub nv=7"
    # One repair: the next plan and registration use what it left.
    assert robots.warm("iiwa14", plan_only=True)["cached"]
    assert robots.warm("iiwa14")[:2] == (key, so) and _calls(robots) == (before[0] + 1, before[1] + 1)
    assert list(_proofs(so.parent)) == [robots.warm("iiwa14", plan_only=True)["input_key"]], "the repair carries its own proof only"
    # The entry the copy came from is untouched.
    assert robots.warm("go2")[:2] == (dog_key, dog_so) and dog_so.read_bytes() == b"\x7fELF-stub nv=12"


def test_library_and_record_of_another_robot_relabelled_beside_the_right_sources_are_rebuilt(robots, monkeypatch):
    (key, so, _), (_, dog_so, _) = robots.warm("iiwa14"), robots.warm("go2")
    _before_proofs(so.parent)       # an entry from before proofs: the stored header alone must tell
    _copy_in(dog_so.parent, so.parent, names=("robot.so", "meta.json"))
    _relabel(so.parent)
    assert _cache.library_reasons(so.parent) == []
    plan = robots.warm("iiwa14", plan_only=True)
    assert not plan["cached"] and plan["stale_reasons"][0].startswith("model descriptor:")
    before = _calls(robots)
    assert robots.warm("iiwa14")[2]["num_vel"] == 7 and _calls(robots) == (before[0] + 1, before[1] + 1)
    assert _get(robots.cache_dir, monkeypatch, "iiwa14").entry["num_vel"] == 7
    assert robots.warm("iiwa14", plan_only=True)["cached"]


@pytest.mark.parametrize("moment", ["while it compiles", "after its last look, before it publishes"])
@pytest.mark.parametrize("before_the_build", ["nothing in the entry", "an entry that must be replaced"])
def test_relabelled_copy_that_lands_during_the_compile_is_displaced_not_adopted(robots, monkeypatch, moment, before_the_build):
    (key, so, _), (_, dog_so, _) = robots.warm("iiwa14"), robots.warm("go2")
    entry = so.parent
    if before_the_build == "nothing in the entry":
        shutil.rmtree(entry)
    else:
        so.write_bytes(b"\x7fELF-damaged")
    landed = []

    def copy_lands():
        if not landed:
            shutil.rmtree(entry, ignore_errors=True)
            shutil.copytree(dog_so.parent, entry)
            _relabel(entry)
            landed.append(True)

    compile_sources, publish = robots.compile_sources, grid_rbd.publish_entry

    def compile_then_copy(gen_dir, meta, options, **kw):
        result = compile_sources(gen_dir, meta, options, **kw)
        copy_lands()
        return result

    def publish_after_the_copy(staged, target, artifact, *, force=False):
        copy_lands()
        return publish(staged, target, artifact, force=force)

    if moment == "while it compiles":
        monkeypatch.setattr(grid_rbd, "compile_sources", compile_then_copy)
    else:
        monkeypatch.setattr(grid_rbd, "publish_entry", publish_after_the_copy)
    built_key, built_so, built = robots.warm("iiwa14")
    assert landed and (built_key, built_so) == (key, so)
    assert built["num_vel"] == 7 and so.read_bytes() == b"\x7fELF-stub nv=7"
    assert json.loads((entry / "meta.json").read_text())["num_vel"] == 7
    assert _get(robots.cache_dir, monkeypatch, "iiwa14").entry["num_vel"] == 7


def test_entry_of_a_plain_stand_in_robot_copied_and_relabelled_is_rebuilt(stubs, monkeypatch):
    """The stand-ins of the other cache tests: a header without model metadata. The key alone decides."""
    key, so, _ = _warm(stubs, "arm")
    stubs.emitted, stubs.library, stubs.joints = "// grid.cuh of the other robot\n", b"\x7fELF-other robot", 19
    _, other_so, _ = grid_rbd.warm_robot("other", urdf_string=OTHER_URDF, cache_dir=stubs.cache_dir, cuda_arch=ARCH)
    stubs.emitted, stubs.library, stubs.joints = "// grid.cuh v1\n", b"\x7fELF-stub", 1
    _before_proofs(so.parent)
    _copy_in(other_so.parent, so.parent)
    _relabel(so.parent)
    assert _cache.library_reasons(so.parent) == []
    plan = _warm(stubs, "arm", plan_only=True)
    assert not plan["cached"] and plan["stale_reasons"][0].startswith("generated sources:")
    assert _warm(stubs, "arm")[:2] == (key, so) and so.read_bytes() == b"\x7fELF-stub"
    assert _get(stubs.cache_dir, monkeypatch, "arm").entry["NUM_JOINTS"] == 1
    assert (stubs.generate_calls, stubs.compile_calls) == (3, 3)
    assert _warm(stubs, "arm")[:2] == (key, so) and (stubs.generate_calls, stubs.compile_calls) == (3, 3)


def test_same_request_two_names_and_a_moved_store_still_hit_without_generating(robots, monkeypatch, tmp_path):
    key, so, _ = robots.warm("iiwa14")
    before = _calls(robots)
    assert robots.warm("iiwa14", "second name")[:2] == (key, so) and _calls(robots) == before
    moved = tmp_path / "elsewhere" / "cache"
    moved.parent.mkdir()
    shutil.move(robots.cache_dir, moved)
    robots.cache_dir = moved
    plan = robots.warm("iiwa14", plan_only=True)
    assert plan["cached"] and plan["stale_reasons"] is None or plan["stale_reasons"] == []
    assert robots.warm("iiwa14")[0] == key and _calls(robots) == before
    for name in ("iiwa14", "second name"):
        assert _get(moved, monkeypatch, name).entry["num_vel"] == 7


# ─── the request itself: what register_robot returns is what the request generates ────────────
# (independent review, December 23: one copied pointer file, and a relabelled library and record
# of a build with the same joints, still returned another robot's or another build's library)

def _variants(robots, tmp_path):
    """Requests that an iiwa14 request must never be served by, each with its own entry."""
    heavier = tmp_path / "iiwa14_mass.urdf"
    text = robot_urdf("iiwa14").read_text()
    assert '<mass value="5.76"/>' in text
    heavier.write_text(text.replace('<mass value="5.76"/>', '<mass value="5.77"/>', 1))
    return {"another robot": ("go2", {}), "the same joints, another mass": ("iiwa14", dict(urdf=heavier)),
            "another precision": ("iiwa14", dict(dtype="float64")), "a floating base": ("iiwa14", dict(floating_base=True)),
            "other algorithms": ("iiwa14", dict(algorithm_list=["inverse_dynamics"])),
            "another batch size": ("iiwa14", dict(max_batch_size=512)),
            "a runtime inertia table": ("iiwa14", dict(runtime_inertia=True))}


VARIANTS = ["another robot", "the same joints, another mass", "another precision", "a floating base", "other algorithms",
            "another batch size", "a runtime inertia table"]


@pytest.mark.parametrize("other", VARIANTS)
def test_pointer_file_copied_from_another_request_is_not_followed(robots, monkeypatch, tmp_path, other):
    """No record is edited. The other entry is whole and proved, for its own requests."""
    robot, options = _variants(robots, tmp_path)[other]
    key, so, _ = robots.warm("iiwa14")
    mine = so.read_bytes()
    other_key, other_so, _ = robots.warm(robot, "other", **options)
    assert other_key != key
    plan, other_plan = robots.warm("iiwa14", plan_only=True), robots.warm(robot, "other", plan_only=True, **options)
    pointers = robots.cache_dir / "bykey"
    shutil.copy2(pointers / other_plan["input_key"], pointers / plan["input_key"])
    assert _cache.keymap_lookup(robots.cache_dir, plan["input_key"]) == other_key
    planned = robots.warm("iiwa14", plan_only=True)
    assert not planned["cached"] and planned["stale_reasons"][0].startswith(("request:", "generated sources:")), planned["stale_reasons"]
    before = _calls(robots)
    again = robots.warm("iiwa14")
    # Its own entry is still in the store: generating finds it, nothing is compiled.
    assert again[:2] == (key, so) and so.read_bytes() == mine and _calls(robots) == (before[0] + 1, before[1])
    assert _cache.keymap_lookup(robots.cache_dir, plan["input_key"]) == key
    handle = _get(robots.cache_dir, monkeypatch, "iiwa14")
    assert Path(handle.so_path).read_bytes() == mine and handle.entry["num_vel"] == 7
    assert robots.warm("iiwa14", plan_only=True)["cached"] and robots.warm("iiwa14")[0] == key
    assert _calls(robots) == (before[0] + 1, before[1])
    assert robots.warm(robot, "other", **options)[0] == other_key, "the other request still has its entry"


@pytest.mark.parametrize("name", ["registered before", "never registered"])
@pytest.mark.parametrize("other", VARIANTS)
def test_pointer_and_proof_copied_together_from_another_request_are_not_followed(robots, monkeypatch, tmp_path, other, name):
    """Two files copied under this request's name, nothing edited (second review, December 23):
    a 12-joint library was returned for iiwa14 with no generation, no compile and no error."""
    robot, options = _variants(robots, tmp_path)[other]
    mine = None
    if name == "registered before":
        key, so, _ = robots.warm("iiwa14")
        mine = so.read_bytes()
    other_key, other_so, _ = robots.warm(robot, "other", **options)
    theirs = other_so.read_bytes()
    plan, other_plan = robots.warm("iiwa14", plan_only=True), robots.warm(robot, "other", plan_only=True, **options)
    pointers, proofs = robots.cache_dir / "bykey", other_so.parent / "requests"
    shutil.copy2(pointers / other_plan["input_key"], pointers / plan["input_key"])
    shutil.copy2(proofs / other_plan["input_key"], proofs / plan["input_key"])
    planned = robots.warm("iiwa14", plan_only=True)
    assert not planned["cached"] and planned["stale_reasons"][0].startswith(("request:", "generated sources:")), planned["stale_reasons"]
    before = _calls(robots)
    built_key, built_so, built = robots.warm("iiwa14")
    assert built_key != other_key and built["num_vel"] == 7 and built_so.read_bytes() != theirs
    assert mine is None or ((built_key, built_so) == (key, so) and so.read_bytes() == mine)
    assert _calls(robots) == (before[0] + 1, before[1] + (mine is None)), "compiled only when it never was"
    handle = _get(robots.cache_dir, monkeypatch, "iiwa14")
    assert Path(handle.so_path) == built_so and handle.entry["num_vel"] == 7
    assert robots.warm("iiwa14", plan_only=True)["cached"]
    # The robot the files were copied from is untouched: still a hit, and still loadable.
    before = _calls(robots)
    assert Path(_get(robots.cache_dir, monkeypatch, "other").so_path).read_bytes() == theirs
    assert robots.warm(robot, "other", **options)[0] == other_key and _calls(robots) == before


@pytest.mark.parametrize("lookup", ["pointer", "content key"])
@pytest.mark.parametrize("donor", VARIANTS)
def test_library_and_record_of_another_build_relabelled_beside_the_right_sources_are_rebuilt(robots, monkeypatch, tmp_path, donor, lookup):
    """The sources stay this request's. For the same joints the descriptor agrees too: the proofs tell."""
    robot, options = _variants(robots, tmp_path)[donor]
    key, so, _ = robots.warm("iiwa14")
    mine = so.read_bytes()
    _, donor_so, _ = robots.warm(robot, "other", **options)
    assert donor_so.read_bytes() != mine
    _copy_in(donor_so.parent, so.parent, names=("robot.so", "meta.json"))
    _relabel(so.parent)
    plan = robots.warm("iiwa14", plan_only=True)
    assert not plan["cached"] and plan["stale_reasons"][0].startswith("robot.so: it is not the library")
    with pytest.raises(grid_rbd.StaleRobotError, match="'iiwa14'"):
        _get(robots.cache_dir, monkeypatch, "iiwa14")
    before = _calls(robots)
    with monkeypatch.context() as patch:
        if lookup == "content key":
            patch.setattr(grid_rbd, "keymap_lookup", lambda *a: None)
        rebuilt = robots.warm("iiwa14")
    assert rebuilt[:2] == (key, so) and so.read_bytes() == mine and rebuilt[2]["num_vel"] == 7
    assert _calls(robots) == (before[0] + 1, before[1] + 1)
    assert Path(_get(robots.cache_dir, monkeypatch, "iiwa14").so_path).read_bytes() == mine
    assert robots.warm("iiwa14", plan_only=True)["cached"] and _calls(robots) == (before[0] + 1, before[1] + 1)


def test_library_swapped_in_place_with_its_digest_rewritten_is_rebuilt(robots, monkeypatch):
    key, so, _ = robots.warm("iiwa14")
    mine = so.read_bytes()
    so.write_bytes(b"\x7fELF-another library")
    record = so.parent / "meta.json"
    record.write_text(json.dumps(dict(json.loads(record.read_text()), library_sha256=_cache.library_sha256(so))))
    assert not robots.warm("iiwa14", plan_only=True)["cached"]
    with pytest.raises(grid_rbd.StaleRobotError, match="'iiwa14'"):
        _get(robots.cache_dir, monkeypatch, "iiwa14")
    assert robots.warm("iiwa14")[:2] == (key, so) and so.read_bytes() == mine


def test_entry_written_before_proofs_is_reused_with_one_generation_and_no_compile(robots, monkeypatch):
    """What a store built by a development build of 0.7.8 holds: no proof in any entry."""
    key, so, meta = robots.warm("iiwa14")
    second = robots.warm("iiwa14", "second name")
    for path in (robots.cache_dir / "store").iterdir():
        _before_proofs(path)
    library, record = so.read_bytes(), (so.parent / "meta.json").read_bytes()
    assert Path(_get(robots.cache_dir, monkeypatch, "iiwa14").so_path).read_bytes() == library, "a named lookup needs none"
    plan = robots.warm("iiwa14", plan_only=True)
    assert not plan["cached"] and plan["stale_reasons"][0].startswith("request:")
    before = _calls(robots)
    again = robots.warm("iiwa14")
    assert again[:2] == (key, so) and _calls(robots) == (before[0] + 1, before[1]), "generated once, nothing compiled"
    assert so.read_bytes() == library and (so.parent / "meta.json").read_bytes() == record, "the entry is the same one"
    assert list(_proofs(so.parent)) == [plan["input_key"]]
    # From then on the pointer is taken, also under the other name and in the next process.
    assert robots.warm("iiwa14", plan_only=True)["cached"]
    assert robots.warm("iiwa14")[0] == robots.warm("iiwa14", "second name")[0] == key and _calls(robots) == (before[0] + 1, before[1])


def test_entry_whose_proof_names_no_request_costs_one_generation_and_no_compile(robots):
    """What a development build of this branch wrote before proofs named their request."""
    key, so, meta = robots.warm("iiwa14")
    (proof,) = (so.parent / "requests").iterdir()
    proof.write_text(json.dumps({"content_key": key, "library_sha256": meta["library_sha256"]}))
    before = _calls(robots)
    assert robots.warm("iiwa14", plan_only=True)["stale_reasons"][0].startswith("request:")
    assert robots.warm("iiwa14")[:2] == (key, so) and _calls(robots) == (before[0] + 1, before[1])
    assert robots.warm("iiwa14", plan_only=True)["cached"] and robots.warm("iiwa14")[0] == key
    assert _calls(robots) == (before[0] + 1, before[1])


def test_registered_entry_holds_the_proof_of_its_request_and_a_rebuild_keeps_only_its_own(robots, tmp_path):
    key, so, meta = robots.warm("iiwa14")
    input_key = robots.warm("iiwa14", plan_only=True)["input_key"]
    assert _proofs(so.parent) == {input_key: {"input_key": input_key, "content_key": key,
                                                 "library_sha256": meta["library_sha256"]}}
    before = _calls(robots)
    assert robots.warm("iiwa14")[0] == key and robots.warm("iiwa14", "second name")[0] == key and _calls(robots) == before
    forced = robots.warm("iiwa14", force_rebuild=True)
    assert forced[0] == key and list(_proofs(so.parent)) == [input_key]
    assert robots.warm("iiwa14", plan_only=True)["cached"] and robots.warm("iiwa14", "second name")[0] == key
    assert _calls(robots) == (before[0] + 1, before[1] + 1)


def test_whole_entry_copied_in_from_another_store_of_the_same_request_is_bound_without_compiling(robots, monkeypatch, tmp_path):
    """Another machine's build of the same content: other bytes, with its own record and proof. Sound,
    though not what the list registered; registration binds the name again and compiles nothing."""
    key, so, _ = robots.warm("iiwa14")
    here, robots.cache_dir = robots.cache_dir, tmp_path / "another machine"
    other_key, other_so, _ = robots.warm("iiwa14")
    robots.cache_dir = here
    assert other_key == key
    # What a second link of the same sources gives there: other bytes, and a record and proof that name them.
    other_so.write_bytes(other_so.read_bytes() + b" linked elsewhere")
    digest = _cache.library_sha256(other_so)
    record = other_so.parent / "meta.json"
    record.write_text(json.dumps(dict(json.loads(record.read_text()), library_sha256=digest)))
    for proof in (other_so.parent / "requests").iterdir():
        proof.write_text(json.dumps({"input_key": proof.name, "content_key": key, "library_sha256": digest}))
    shutil.rmtree(so.parent)
    shutil.copytree(other_so.parent, so.parent)
    with pytest.raises(grid_rbd.StaleRobotError, match="not the build that was registered"):
        _get(here, monkeypatch, "iiwa14")
    before = _calls(robots)
    assert robots.warm("iiwa14", plan_only=True)["cached"]
    assert robots.warm("iiwa14")[:2] == (key, so) and _calls(robots) == before
    assert Path(_get(here, monkeypatch, "iiwa14").so_path).read_bytes().endswith(b" linked elsewhere")


# ─── damaged shapes that warm_robot itself reads (the lane's test_rbd_cache_malformed.py has the rest) ──

from test.test_rbd_cache_malformed import (THROUGH_WARM_ROBOT, _record_of_a_shape,  # noqa: E402
                                           _something_else_where_an_entry_belongs, cache)  # noqa: F401


@pytest.mark.parametrize("record,shape", THROUGH_WARM_ROBOT, ids=lambda v: repr(v)[:28])
def test_entry_record_no_parser_takes_is_refused_by_name_and_repaired_by_registration(cache, record, shape):
    _record_of_a_shape(cache, record, shape)


@pytest.mark.parametrize("shape", ["a file", "a link to itself"])
def test_something_else_where_an_entry_belongs_is_replaced_by_registration(cache, shape):
    _something_else_where_an_entry_belongs(cache, shape)


def test_planning_never_creates_store_locks(robots, monkeypatch):
    _, so, _ = robots.warm("iiwa14")
    store = so.parent.parent
    shutil.rmtree(store / ".locks")
    store.chmod(0o555)
    try:
        assert robots.warm("iiwa14", plan_only=True)["cached"]
        assert not (store / ".locks").exists()
        assert _get(robots.cache_dir, monkeypatch, "iiwa14").so_path == str(so)
        assert not (store / ".locks").exists()
    finally:
        store.chmod(0o755)


@pytest.mark.parametrize("named", [True, False])
def test_lookup_waits_for_replacement(robots, named, monkeypatch):
    import concurrent.futures
    import threading

    _, so, _ = robots.warm("iiwa14")
    blocked = threading.Event()
    flock = fcntl.flock

    def observed(fd, mode):
        # Observe actual contention, not the instant before the reader tries.
        if mode in (fcntl.LOCK_SH, fcntl.LOCK_EX):
            try:
                return flock(fd, mode | fcntl.LOCK_NB)
            except BlockingIOError:
                blocked.set()
        return flock(fd, mode)

    new = so.parent.with_name("staged")
    shutil.copytree(so.parent, new)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        with _cache.entry_lock(so.parent):
            so.parent.rename(so.parent.with_name("old"))
            monkeypatch.setattr(fcntl, "flock", observed)
            if named:
                result = pool.submit(_get, robots.cache_dir, monkeypatch, "iiwa14")
            else:
                result = pool.submit(robots.warm, "iiwa14")
            assert blocked.wait(timeout=5)
            new.rename(so.parent)
        assert result.result(timeout=10)
    assert _calls(robots) == (1, 1)


def _assert_locked(entry, *, shared):
    # A second independent descriptor sees the lock the OS actually holds.
    with (entry.parent / ".locks" / (entry.name + ".lock")).open() as probe:
        with pytest.raises(BlockingIOError):
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if shared:
            fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)


def test_named_reader_keeps_shared_lock_through_load(robots, monkeypatch):
    _, so, _ = robots.warm("iiwa14")

    def load(name, path, entry):
        _assert_locked(Path(path).parent, shared=True)
        return _HandleStub(name, path, entry)

    monkeypatch.setattr(grid_rbd, "RobotHandle", load)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)
    assert grid_rbd.get_robot("iiwa14", cache_dir=robots.cache_dir).so_path == str(so)


def test_content_lookup_and_proof_exclude_replacement(robots, monkeypatch):
    _, so, _ = robots.warm("iiwa14")
    shutil.rmtree(robots.cache_dir / "bykey")
    _before_proofs(so.parent)
    checked = []
    metadata, write = grid_rbd.entry_metadata, _cache.atomic_write_text

    def inspect(entry, artifact):
        if entry == so.parent:
            _assert_locked(entry, shared=False)
            checked.append("lookup")
        return metadata(entry, artifact)

    def publish(path, text):
        if path.parent == so.parent / _cache.REQUESTS_DIR:
            _assert_locked(so.parent, shared=True)
            checked.append("proof")
        return write(path, text)

    monkeypatch.setattr(grid_rbd, "entry_metadata", inspect)
    monkeypatch.setattr(_cache, "atomic_write_text", publish)
    assert robots.warm("iiwa14")[1] == so
    assert _calls(robots) == (2, 1)
    assert checked == ["lookup", "proof"]
