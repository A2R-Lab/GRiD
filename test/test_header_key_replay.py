"""CPU gates for the Wave A' header content-key replayer
(test/header_key_replay.py) — the SPLIT_REFRESH consumer of the A4 records.

The end-to-end case really generates a subset header twice (record side and
replay side) so the byte-identity contract is exercised against the actual
codegen, not a stub.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import header_key_replay as hkr  # noqa: E402

_ENV = {"GRID_ENABLE_MUJOCO_KERNELS": "0", "GRID_CODEGEN_PROFILE": None,
        "GRID_CUDA_TARGET_SHARED_MEM_BYTES": None,
        "GRID_CUDA_SHARED_MEM_TYPE_SIZE_BYTES": None}

_CTOR = {"DEBUG_MODE": False, "gen_print_mat": False, "file_namespace": "grid",
         "USE_JOINT_DYNAMICS": False, "MUJOCO_OUTPUT": False,
         "launch_config_profile": "host", "runtime_joint_dynamics": False,
         "launch_config_robot": False}


def _make_direct_record(tmp_path) -> dict:
    """Generate an id-only iiwa14 header the way the A4 recorder would see it
    and return the record the conftest wrapper would have emitted."""
    from grid_assets import robot_urdf
    from URDFParser import URDFParser
    from grid_codegen.GRiDCodeGenerator import GRiDCodeGenerator

    urdf = Path(robot_urdf("iiwa14"))
    out = tmp_path / "grid.cuh"
    with hkr._apply_env(_ENV), open(os.devnull, "w") as devnull, \
            contextlib.redirect_stdout(devnull):
        robot = URDFParser().parse(str(urdf), floating_base=False)
        GRiDCodeGenerator(robot, FILE_NAMESPACE="grid").gen_all_code(
            algorithm_list=["inverse_dynamics"], output_path=str(out))
    return {
        "kind": "direct", "robot": "iiwa14", "floating": False,
        "kwargs": {"algorithm_list": ["inverse_dynamics"]},
        "opaque": {}, "codegen": dict(_CTOR), "env": dict(_ENV),
        "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
        "content_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }


def test_direct_record_replays_byte_identical(tmp_path):
    record = _make_direct_record(tmp_path)
    cache: dict = {}
    ok, why = hkr.replay_record(record, cache)
    assert ok is True, why
    # a rotated content hash must be detected as staleness, and the cache must
    # serve the second verdict without regenerating (same identity key)
    rotated = dict(record, content_sha256="0" * 64)
    ok2, why2 = hkr.replay_record(rotated, cache)
    assert ok2 is False
    assert len(cache) == 1


def test_unreplayable_records_stay_conservative():
    base = {"kind": "direct", "robot": "iiwa14", "floating": False,
            "kwargs": {}, "opaque": {}, "codegen": dict(_CTOR),
            "env": {}, "content_sha256": "x" * 64}
    ok, why = hkr.replay_record(dict(base, opaque={"collision_spec": "Spec()"}))
    assert ok is None and "recipes" in why
    ok, why = hkr.replay_record(dict(base, robot=None))
    assert ok is None
    ok, why = hkr.replay_record(dict(base, codegen=dict(_CTOR, launch_config_robot=True)))
    assert ok is None and "launch_config_robot" in why
    ok, why = hkr.replay_record({"kind": "mystery", "content_sha256": "x"})
    assert ok is None
    ok, why = hkr.replay_record({"kind": "direct"})  # no content hash
    assert ok is None


def test_urdf_rotation_is_honest_staleness(tmp_path):
    record = _make_direct_record(tmp_path)
    record["urdf_sha256"] = "f" * 64  # pretend the asset changed since record
    ok, why = hkr.replay_record(record)
    assert ok is False and "urdf" in why


def test_shard_verdict_folding(monkeypatch):
    rows = [{"content_sha256": "a", "kind": "direct"},
            {"content_sha256": "b", "kind": "direct"}]
    verdicts = {"a": (True, "ok"), "b": (True, "ok")}
    monkeypatch.setattr(hkr, "replay_record",
                        lambda r, c=None: verdicts[r["content_sha256"]])
    assert hkr.shard_replay_verdict(rows)[0] is True
    verdicts["b"] = (None, "no recipe")
    assert hkr.shard_replay_verdict(rows)[0] is None
    verdicts["b"] = (False, "rotated")
    assert hkr.shard_replay_verdict(rows)[0] is False
    assert hkr.shard_replay_verdict([])[0] is None


def test_plan_refresh_per_shard_replay(monkeypatch, tmp_path):
    """A' P2 in plan_refresh: with generator inputs changed, a carried cuda
    shard whose records replay clean stays carried; one whose bytes rotated
    is demoted; a record-less shard takes the (stubbed) fallback verdict —
    computed at most once."""
    import codegen_neutrality
    import run_split_suite as rss
    monkeypatch.setattr(codegen_neutrality, "reference_inputs_changed", lambda sha: False)

    ids = ["test/cuda_equivalents/test_a.py::t1",
           "test/cuda_equivalents/test_b.py::t2",
           "test/cuda_equivalents/test_c.py::t3"]
    old = {"repo": {"commit_sha": "deadbeef"},
           "shards": [
               {"name": name, "domain": "cuda", "node_ids": [nid],
                "fingerprint": {"included_paths": rss._shard_fingerprint_paths({rss._atom_key(nid)[0]}),
                                "digest": "F"}}
               for name, nid in zip(("cuda_clean", "cuda_rotated", "cuda_norec"), ids)],
           "tests": []}
    monkeypatch.setattr(codegen_neutrality, "codegen_inputs_changed",
                        lambda sha: True)
    fallback_calls = []

    def fallback(receipt):
        fallback_calls.append(1)
        return True, "stubbed fallback carry"
    monkeypatch.setattr(codegen_neutrality, "cuda_carry_soundness", fallback)

    keys = tmp_path / "gpu-proof-header-keys.json"
    keys.write_text(json.dumps({"schema": 1, "shards": {
        "cuda_clean": [{"content_sha256": "same"}],
        "cuda_rotated": [{"content_sha256": "rot"}]}}))
    monkeypatch.setattr(rss, "HEADER_KEYS_PATH", keys)

    import header_key_replay
    monkeypatch.setattr(
        header_key_replay, "shard_replay_verdict",
        lambda rows, cache=None: (
            (None, "no records") if not rows else
            (True, "identical") if rows[0]["content_sha256"] == "same" else
            (False, "rotated")))

    # pytest-gpu-proof's own plan says every shard is carryable; the header-key
    # replay layered on top is what demotes cuda_rotated.
    all_carryable = {"receipt": {"carryable": True, "reason": "ok"},
                     "shards": [{"name": sh["name"], "verdict": "carryable",
                                 "reason": "fingerprint unchanged",
                                 "node_count": len(sh["node_ids"])}
                                for sh in old["shards"]]}
    stale, carried, _wrap, cuda_fresh = rss.plan_refresh(
        old, ids, [], {}, 7200.0, all_carryable)
    assert "cuda_clean" in carried and "cuda_norec" in carried
    assert "cuda_rotated" in stale
    assert len(fallback_calls) == 1  # lazy, computed once
    assert {s.name for s in cuda_fresh} == {"cuda_rotated"}


def test_collision_spec_record_replays(tmp_path):
    """P3 outcome: collision specs are plain JSON-clean dicts, so a
    collision-cell record replays GENERICALLY — no HEADER_RECIPES entry.
    Guards the tuples->lists JSON round-trip staying byte-identical (if a
    future spec field breaks serializability, the recorder routes it to
    `opaque` and this test's record would go conservative instead of green)."""
    from grid_assets import robot_urdf
    from URDFParser import URDFParser
    from grid_codegen.GRiDCodeGenerator import GRiDCodeGenerator
    from grid_codegen.algorithms._collision import build_self_cc_ranges

    urdf = Path(robot_urdf("iiwa14"))
    out = tmp_path / "grid.cuh"
    with hkr._apply_env(_ENV), open(os.devnull, "w") as devnull, \
            contextlib.redirect_stdout(devnull):
        robot = URDFParser().parse(str(urdf), floating_base=False)
        spec = {"anchor": [2, 4],
                "offset": [0.02, -0.01, 0.03, -0.02, 0.01, -0.03],
                "radius": [0.5, 0.5],
                "self_cc_ranges": build_self_cc_ranges(robot, [2, 4])}
        GRiDCodeGenerator(robot, FILE_NAMESPACE="grid").gen_all_code(
            codegen_profile="kinematics", output_path=str(out),
            collision_spec=spec)
    record = {
        "kind": "direct", "robot": "iiwa14", "floating": False,
        # what the recorder stores: the JSON round-trip of the kwargs
        "kwargs": json.loads(json.dumps(
            {"codegen_profile": "kinematics", "collision_spec": spec})),
        "opaque": {}, "codegen": dict(_CTOR), "env": dict(_ENV),
        "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
        "content_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    ok, why = hkr.replay_record(record)
    assert ok is True, why


def test_slider_record_binds_source_and_transformed_input(tmp_path, monkeypatch):
    """Exercise the real recorder while stopping the CUDA case before compilation."""
    from test.cuda_equivalents import conftest, test_cuda_constant_mimic as mimic

    class HeaderReady(Exception):
        pass

    def stop_before_compile():
        raise HeaderReady

    rows = tmp_path / "headers.jsonl"
    monkeypatch.setenv("GRID_HEADER_KEYS_OUT", str(rows))
    monkeypatch.setattr(mimic, "_detect_cuda_arch", stop_before_compile)
    with contextlib.contextmanager(conftest._record_header_content_keys.__wrapped__)():
        with pytest.raises(HeaderReady):
            mimic.test_constant_mimic_kinematics(tmp_path, "revolute", "float")
    record = json.loads(rows.read_text())
    fixture = record["slider_fixture"]
    assert fixture["sha256"] == hashlib.sha256((tmp_path / "constant.urdf").read_bytes()).hexdigest()
    assert fixture["sha256"] != record["urdf_sha256"]
    cache = {}
    assert hkr.replay_record(record, cache)[0] is True
    for bad in (dict(fixture, constant=False), dict(fixture, sha256="0" * 64),
                dict(fixture, unknown=True), {}, None):
        assert hkr.replay_record(dict(record, slider_fixture=bad), cache)[0] is False
    assert hkr.replay_record(dict(record, urdf_sha256="0" * 64), cache)[0] is False
    # An old row with only the original asset must still miss.
    del record["slider_fixture"]
    assert hkr.replay_record(record, cache)[0] is False


@pytest.mark.parametrize("switch,pattern", [
    ("cardinal", "0.6 0 0.8"),
    ("constant", 'mimic joint="slide"'),
    ("revolute", 'type="prismatic"'),
])
def test_slider_rejects_missing_transformation(tmp_path, monkeypatch, switch, pattern):
    from test.cuda_equivalents import slider_fixture

    name = "slider_mimic_fixed_tool"
    source = slider_fixture.robot_urdf(name).read_text()
    assert pattern in source
    changed = tmp_path / "changed.urdf"
    # Preserve the XML semantics but break one match, including a partial
    # transformation when the mimic fixture contains two identical patterns.
    alternate = pattern.replace("=", " = ") if "=" in pattern else "0.60 0 0.8"
    changed.write_text(source.replace(pattern, alternate, 1))
    monkeypatch.setattr(slider_fixture, "robot_urdf", lambda _: changed)
    output = tmp_path / "out.urdf"
    with pytest.raises(ValueError, match=switch):
        slider_fixture.parse_slider(output, name, **{switch: True})
    assert not output.exists()


@pytest.mark.parametrize("model,floating", [("go2", True), ("iiwa14", False)])
def test_stock_profile_replay_checks_source_and_table(tmp_path, monkeypatch, model, floating):
    from grid_assets import robot_urdf
    from test.cuda_equivalents import conftest, model_codegen

    # The on-disk filename and internal XML name need not be the asset ID.
    path = tmp_path / "renamed.urdf"
    path.write_bytes(robot_urdf(model).read_bytes())
    robot = model_codegen.parse_from_source(path, floating_base=floating)
    rows = tmp_path / "headers.jsonl"
    monkeypatch.setenv("GRID_HEADER_KEYS_OUT", str(rows))
    with hkr._apply_env(_ENV), contextlib.contextmanager(conftest._record_header_content_keys.__wrapped__)():
        model_codegen.generator_for(robot).gen_all_code(
            algorithm_list=["inverse_dynamics"], output_path=str(tmp_path / "grid.cuh"))
    record = json.loads(rows.read_text())
    assert record["stock_profile"] == model
    assert record["urdf_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    path.unlink()
    cache = {}
    assert hkr.replay_record(record, cache)[0] is True
    for changes in ({"stock_profile": "g1"}, {"urdf_sha256": None},
                    {"urdf_sha256": "0" * 64}, {"robot": "wrong_name"},
                    {"codegen": dict(record["codegen"], launch_config_robot=False)},
                    {"content_sha256": "0" * 64}):
        assert hkr.replay_record({**record, **changes}, cache)[0] is False
    # Earlier boolean-only evidence and unverified overrides stay opaque.
    del record["stock_profile"]
    assert hkr.replay_record(record, cache)[0] is None
