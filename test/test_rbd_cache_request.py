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
import json
import shutil
from pathlib import Path

import pytest

import grid_rbd
from grid_assets import robot_urdf
from grid_rbd import _cache

from test.wrapper_build_stubs import ARCH, _HandleStub, _clean_generation_env, _warm, stubs  # noqa: F401
from test.test_rbd_cache_sources import _copy_in, _relabel, robots  # noqa: F401

OTHER_URDF = "<robot name='other_robot'><link name='base'/><link name='tip'/></robot>"


def _get(cache_dir, monkeypatch, name):
    monkeypatch.setattr(grid_rbd, "RobotHandle", _HandleStub)
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)
    return grid_rbd.get_robot(name, cache_dir=cache_dir)


def _calls(st):
    return st.generate_calls, st.compile_calls


@pytest.mark.parametrize("manifest", ["kept", "lost"])
@pytest.mark.parametrize("lookup", ["pointer", "content key"])
def test_whole_entry_of_another_robot_relabelled_for_this_one_is_planned_stale_and_rebuilt(robots, monkeypatch, manifest, lookup):
    (key, so, meta), (dog_key, dog_so, _) = robots.warm("iiwa14"), robots.warm("go2")
    assert (meta["num_vel"], so.read_bytes()) == (7, b"\x7fELF-stub nv=7")
    _copy_in(dog_so.parent, so.parent)
    _relabel(so.parent)
    assert _cache.library_reasons(so.parent) == [] and so.read_bytes() == b"\x7fELF-stub nv=12"
    if manifest == "kept":
        with pytest.raises(grid_rbd.StaleRobotError, match="not the build that was registered"):
            _get(robots.cache_dir, monkeypatch, "iiwa14")
    else:
        (robots.cache_dir / "manifest.json").unlink()      # no second witness outside the entry
    plan = robots.warm("iiwa14", plan_only=True)
    assert not plan["cached"] and plan["content_key"] is None and plan["store_dir"] is None
    assert len(plan["stale_reasons"]) == 1 and plan["stale_reasons"][0].startswith("generated sources:")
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
    # The entry the copy came from is untouched.
    assert robots.warm("go2")[:2] == (dog_key, dog_so) and dog_so.read_bytes() == b"\x7fELF-stub nv=12"


def test_library_and_record_of_another_robot_relabelled_beside_the_right_sources_are_rebuilt(robots, monkeypatch):
    (key, so, _), (_, dog_so, _) = robots.warm("iiwa14"), robots.warm("go2")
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
