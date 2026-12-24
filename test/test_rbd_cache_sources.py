"""`_cache.source_reasons`: the generated sources stored in a robot entry are the ones its key was
computed from for this request, and its record describes the model the stored header carries.

`library_reasons` binds the library to its record and the record to the entry's name
(test_rbd_cache_identity.py). The complete entry of another robot, copied in with its record
edited to name its new place, passes that: every file agrees with every other, and only the
directory name is wrong. The key computed again from what is stored says so. The check is for
the lookups of a build; a named lookup has no request and asks the manifest instead.

CPU only: the store, the keys and the records are real, generation and compilation are stand-ins.
"""
import hashlib
import json
import multiprocessing
import os
import shutil
import signal
from pathlib import Path

import pytest

import grid_rbd
from grid_assets import robot_urdf
from grid_rbd import _cache

from test.wrapper_build_stubs import ARCH, BuildStubs, _HandleStub, _clean_generation_env  # noqa: F401  (autouse fixture)

NV = {"iiwa14": 7, "go2": 12}


class DescribedStubs(BuildStubs):
    """Stand-ins whose header carries the real model metadata of the URDF, as grid.cuh does."""
    variant = False     # a request other than plain iiwa14 or go2: its library names its sources

    def generate_sources(self, urdf_path, options, out_dir):
        from grid_codegen.model_metadata_cpp import emit_model_metadata
        self.generate_calls += 1
        out_dir = Path(out_dir)
        descriptor = grid_rbd.describe_model(urdf_path, floating_base=options.get("floating_base", False))
        # As the real generator: the precision and the model's parameters, not only its joints, are in the code.
        double = "// T = double\n" if options.get("dtype") == "float64" else ""
        model = ("// model " + hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest() + "\n"
                 + f"// algorithms {options.get('algorithm_list')}\n")
        (out_dir / "grid.cuh").write_text(emit_model_metadata(descriptor) + double + model)
        (out_dir / "model_descriptor.json").write_text(json.dumps(descriptor))
        (out_dir / "wrapper.cu").write_text("// wrapper\n")
        (out_dir / "wrapper_common.cuh").write_text("// common\n")
        (out_dir / "wrapper_core.cu").write_text("// core unit\n")
        # As generate_sources records them: a runtime table that was asked for.
        tables = {k: True for k in ("runtime_inertia", "runtime_transform", "runtime_joint_dynamics", "runtime_armature")
                  if options.get(k)}
        return {"model_descriptor": descriptor, "num_vel": descriptor["nv"], **tables}

    def compile_sources(self, gen_dir, meta, options, **kw):
        # The library says what it was compiled from; two compiles of one source give the same bytes here.
        self.library = b"\x7fELF-stub nv=%d" % meta["num_vel"]
        if self.variant:
            self.library += b" of " + hashlib.sha256((Path(gen_dir) / "grid.cuh").read_bytes()).hexdigest()[:16].encode()
        return super().compile_sources(gen_dir, meta, options, **kw)


@pytest.fixture
def robots(monkeypatch, tmp_path):
    st = DescribedStubs()
    monkeypatch.setattr(grid_rbd, "generate_sources", st.generate_sources)
    monkeypatch.setattr(grid_rbd, "compile_sources", st.compile_sources)
    monkeypatch.setattr(grid_rbd, "_warn_if_no_ffi_autotune", lambda *a, **k: None)
    st.cache_dir = tmp_path / "cache"

    def warm(robot, name=None, urdf=None, **kw):
        st.variant = urdf is not None or any(k not in ("plan_only", "force_rebuild") for k in kw)
        return grid_rbd.warm_robot(name or robot, urdf or robot_urdf(robot), cache_dir=st.cache_dir, cuda_arch=ARCH, **kw)

    def reasons(robot, entry_dir, **kw):
        """What a build of this request asks of the entry."""
        plan = warm(robot, plan_only=True, **kw)
        return _cache.source_reasons(Path(entry_dir), plan["code_options"], plan["cuda_arch"],
                                     plan["code_options"]["max_batch"], identity=plan["build_identity"])

    st.warm, st.reasons = warm, reasons
    return st


def _before_proofs(entry_dir):
    """The entry as an earlier grid_rbd left it: no proof of any request (see record_request).
    These tests are about the checks that do not need one; registration writes proofs only
    where `warm_robot` asks for them."""
    shutil.rmtree(Path(entry_dir) / "requests", ignore_errors=True)


def _relabel(entry_dir):
    record = Path(entry_dir) / "meta.json"
    record.write_text(json.dumps(dict(json.loads(record.read_text()), content_key=Path(entry_dir).name)))


def _copy_in(source, target, names=None):
    for path in source.iterdir():
        if path.is_file() and (names is None or path.name in names):
            shutil.copyfile(path, target / path.name)


def test_entry_of_this_request_has_nothing_against_it_also_after_the_store_moved(robots, tmp_path):
    for robot in ("iiwa14", "go2"):
        key, so, meta = robots.warm(robot)
        assert meta["num_vel"] == NV[robot] and so.parent.name == key
        assert robots.reasons(robot, so.parent) == []
    moved = tmp_path / "elsewhere" / "cache"
    moved.parent.mkdir()
    shutil.move(robots.cache_dir, moved)
    robots.cache_dir = moved
    for robot in ("iiwa14", "go2"):
        plan = robots.warm(robot, plan_only=True)
        assert plan["cached"] and robots.reasons(robot, plan["store_dir"]) == []


def test_whole_entry_of_another_robot_relabelled_for_this_one_is_named(robots):
    (key, so, _), (_, dog_so, _) = robots.warm("iiwa14"), robots.warm("go2")
    _before_proofs(so.parent)
    _copy_in(dog_so.parent, so.parent)
    assert any("another store entry" in r for r in _cache.library_reasons(so.parent))
    _relabel(so.parent)
    # Every file agrees with every other, and the record names the entry: the gap.
    assert _cache.library_reasons(so.parent) == []
    assert _cache.stale_hit_reasons(so.parent, robots.warm("iiwa14", plan_only=True)["build_identity"]) == []
    found = robots.reasons("iiwa14", so.parent)
    assert len(found) == 1 and found[0].startswith("generated sources:") and "copied from another robot" in found[0]
    assert robots.reasons("go2", dog_so.parent) == []


def test_library_and_record_of_another_robot_beside_the_right_sources_are_named(robots):
    (key, so, _), (_, dog_so, _) = robots.warm("iiwa14"), robots.warm("go2")
    _before_proofs(so.parent)
    _copy_in(dog_so.parent, so.parent, names=("robot.so", "meta.json"))
    _relabel(so.parent)
    assert _cache.library_reasons(so.parent) == []
    assert json.loads((so.parent / "meta.json").read_text())["num_vel"] == 12
    found = robots.reasons("iiwa14", so.parent)
    assert len(found) == 1 and found[0].startswith("model descriptor:") and "another model" in found[0]


def test_another_precision_of_the_same_robot_is_not_this_requests_entry(robots):
    """Same model descriptor; the sources and the compile options differ."""
    (key, so, _), (double_key, double_so, _) = robots.warm("iiwa14"), robots.warm("iiwa14", "double", dtype="float64")
    assert key != double_key
    assert robots.reasons("iiwa14", so.parent) == [] == robots.reasons("iiwa14", double_so.parent, dtype="float64")
    assert robots.reasons("iiwa14", double_so.parent)[0].startswith("generated sources:")
    _before_proofs(so.parent)
    _copy_in(double_so.parent, so.parent)
    _relabel(so.parent)
    assert _cache.library_reasons(so.parent) == []
    assert robots.reasons("iiwa14", so.parent)[0].startswith("generated sources:")


@pytest.mark.parametrize("change", ["header edited", "unit edited", "unit added", "common header missing",
                                    "record missing", "record not an object"])
def test_source_or_record_changed_in_the_entry_is_named(robots, change):
    key, so, _ = robots.warm("iiwa14")
    entry = so.parent
    if change == "header edited":
        (entry / "grid.cuh").write_text((entry / "grid.cuh").read_text() + "// edited\n")
    elif change == "unit edited":
        (entry / "wrapper_core.cu").write_text("// another core unit\n")
    elif change == "unit added":
        (entry / "wrapper_extra.cu").write_text("// one more unit\n")
    elif change == "common header missing":
        (entry / "wrapper_common.cuh").unlink()
    elif change == "record missing":
        (entry / "meta.json").unlink()
    else:
        (entry / "meta.json").write_text("[]")
    found = robots.reasons("iiwa14", entry)
    assert len(found) == 1 and found[0].startswith("generated sources:"), found


@pytest.mark.parametrize("damage", ["no descriptor in the record", "descriptor of the record edited",
                                    "two descriptors in the header"])
def test_record_and_header_must_carry_one_and_the_same_descriptor(robots, damage):
    key, so, _ = robots.warm("iiwa14")
    record = so.parent / "meta.json"
    meta = json.loads(record.read_text())
    if damage == "no descriptor in the record":
        del meta["model_descriptor"]
    elif damage == "descriptor of the record edited":
        meta["model_descriptor"]["model_name"] = "another"
    record.write_text(json.dumps(meta))
    if damage == "two descriptors in the header":
        # Cannot happen to a header that hashes to its key; the parser must still not pick one.
        plan = robots.warm("iiwa14", plan_only=True)
        header = (so.parent / "grid.cuh").read_text()
        line = next(l for l in header.splitlines() if "descriptor_json[]" in l)
        (so.parent / "grid.cuh").write_text(header + line + "\n")
        key = _cache.compute_content_key(so.parent, plan["code_options"], ARCH, 256, identity=plan["build_identity"])
        target = so.parent.with_name(key)
        shutil.move(so.parent, target)
        found = robots.reasons("iiwa14", target)
    else:
        found = robots.reasons("iiwa14", so.parent)
    assert len(found) == 1 and found[0].startswith("model descriptor:"), found


def test_header_without_model_metadata_states_nothing_to_contradict(tmp_path):
    """The plain stand-ins of wrapper_build_stubs, and any header from before the metadata."""
    identity = {"numerics": _cache._NUMERICS, "nvcc": "stub"}
    staged = tmp_path / "staged"
    staged.mkdir()
    for name, text in (("grid.cuh", "// grid.cuh v1\n"), ("wrapper.cu", "// wrapper\n"), ("wrapper_common.cuh", "// c\n")):
        (staged / name).write_text(text)
    (staged / "meta.json").write_text(json.dumps({"NUM_VEL": 1, "max_batch": 256, "cuda_arch": ARCH, "dtype": "float32"}))
    entry = tmp_path / _cache.compute_content_key(staged, {}, ARCH, 256, identity=identity)
    shutil.move(staged, entry)
    assert _cache.source_reasons(entry, {}, ARCH, 256, identity=identity) == []
    assert _cache.source_reasons(entry, {}, ARCH, 128, identity=identity)[0].startswith("generated sources:")
    assert _cache.source_reasons(entry, {}, ARCH + 1, 256, identity=dict(identity, nvcc="other"))[0].startswith("generated sources:")


def test_sampled_overlap_report_is_part_of_the_key_that_is_computed_again(tmp_path):
    """The key of a build with sphere-overlap sampling also covers the report, read back from the record."""
    identity = {"numerics": _cache._NUMERICS}
    report = {"pose_count": 66, "margin_m": 0.02, "excluded_pairs": [[0, 1], [0, 2]], "named_poses": {"first": 64},
              "sampled_poses": [[0.005, 0.0, 1e-17], [1 / 3, -0.0, 2.5]], "artifact_identity": {"urdf_sha256": "ab"}}
    staged = tmp_path / "staged"
    staged.mkdir()
    for name in ("grid.cuh", "wrapper.cu", "wrapper_common.cuh"):
        (staged / name).write_text("// " + name + "\n")
    built = {"max_batch": 256, "cuda_arch": ARCH, "dtype": "float32"}
    (staged / "meta.json").write_text(json.dumps({"sphere_overlap": report, **built}))
    plain = _cache.compute_content_key(staged, {}, ARCH, 256, identity=identity)
    entry = tmp_path / _cache.overlap_content_key(plain, report, True)      # as warm_robot computes it
    shutil.move(staged, entry)
    check = lambda exclude: _cache.source_reasons(entry, {}, ARCH, 256, identity=identity, overlap_exclude=exclude)
    assert check(True) == []
    assert check(False)[0].startswith("generated sources:") and check(None)[0].startswith("generated sources:")
    (entry / "meta.json").write_text(json.dumps({"sphere_overlap": dict(report, margin_m=0.03), **built}))
    assert check(True)[0].startswith("generated sources:")
    (entry / "meta.json").write_text(json.dumps(built))
    assert check(True)[0].startswith("generated sources:")


# ─── which requests an entry was proved for ───────────────────────────────────────────────────

def _proofs(entry):
    directory = Path(entry) / "requests"
    return {p.name: json.loads(p.read_text()) for p in sorted(directory.iterdir())} if directory.is_dir() else {}


def test_proof_names_the_entry_and_its_library_and_a_pointer_needs_the_requests_own(robots):
    key, so, meta = robots.warm("iiwa14")
    plan = robots.warm("iiwa14", plan_only=True)
    other = robots.warm("go2", plan_only=True)["input_key"]
    _before_proofs(so.parent)
    assert "no proof that this request leads to it" in _cache.request_reasons(so.parent, plan["input_key"])[0]
    _cache.record_request(so.parent, plan["input_key"])
    assert _proofs(so.parent) == {plan["input_key"]: {"input_key": plan["input_key"], "content_key": key,
                                                      "library_sha256": meta["library_sha256"]}}
    assert _cache.request_reasons(so.parent, plan["input_key"]) == []
    assert _cache.request_reasons(so.parent, other) and _cache.library_reasons(so.parent) == []
    before = (so.parent / "requests" / plan["input_key"]).stat().st_mtime_ns
    _cache.record_request(so.parent, plan["input_key"])
    assert (so.parent / "requests" / plan["input_key"]).stat().st_mtime_ns == before, "written once"


@pytest.mark.parametrize("proof", ["another request's, copied to this name", "one that names no request"])
def test_proof_is_accepted_only_for_the_request_it_states(robots, proof):
    """The file name alone is not a statement: a copy under another request's name is no proof of
    that request. It says nothing against the library either, so the entry stays usable."""
    key, so, meta = robots.warm("go2")
    mine, other = (robots.warm(r, plan_only=True)["input_key"] for r in ("go2", "iiwa14"))
    _cache.record_request(so.parent, mine)
    copied = so.parent / "requests" / other
    if proof == "one that names no request":
        copied.write_text(json.dumps({"content_key": key, "library_sha256": meta["library_sha256"]}))
    else:
        shutil.copy2(so.parent / "requests" / mine, copied)
    assert "no proof that this request leads to it" in "".join(_cache.request_reasons(so.parent, other))
    assert _cache.request_reasons(so.parent, mine) == [] == _cache.library_reasons(so.parent)
    # Once the request is generated and does lead here, the file becomes its proof.
    _cache.record_request(so.parent, other)
    assert _proofs(so.parent)[other]["input_key"] == other and _cache.request_reasons(so.parent, other) == []


@pytest.mark.parametrize("donor", ["another robot", "the same joints, another mass", "another precision"])
def test_library_and_record_put_in_afterwards_contradict_the_proofs(robots, tmp_path, donor):
    """Relabelled for the entry, the pair passes every check of the record against itself and,
    for the same joints, against the stored header. The proofs still name the library that was there."""
    key, so, _ = robots.warm("iiwa14")
    _cache.record_request(so.parent, robots.warm("iiwa14", plan_only=True)["input_key"])     # if registration did not
    if donor == "another robot":
        other = robots.warm("go2")
    elif donor == "another precision":
        other = robots.warm("iiwa14", "double", dtype="float64")
    else:
        heavier = tmp_path / "iiwa14_mass.urdf"
        text = robot_urdf("iiwa14").read_text()
        assert '<mass value="5.76"/>' in text
        heavier.write_text(text.replace('<mass value="5.76"/>', '<mass value="5.77"/>', 1))
        other = robots.warm("iiwa14", "heavier", urdf=heavier)
    assert other[0] != key and other[1].read_bytes() != so.read_bytes()
    _copy_in(other[1].parent, so.parent, names=("robot.so", "meta.json"))
    _relabel(so.parent)
    found = _cache.library_reasons(so.parent)
    assert len(found) == 1 and "not the library this entry was proved with" in found[0]
    if donor == "the same joints, another mass":
        assert robots.reasons("iiwa14", so.parent) == [], "the sources, the descriptor and the options say nothing against it"


@pytest.mark.parametrize("damage", ["proof of another entry", "proof of another library", "not a record", "requests is a file",
                                    "nested too deep"])
def test_damaged_proof_makes_the_entry_unusable_not_the_process(robots, damage):
    key, so, meta = robots.warm("iiwa14")
    input_key = robots.warm("iiwa14", plan_only=True)["input_key"]
    _cache.record_request(so.parent, input_key)
    proof = so.parent / "requests" / input_key
    if damage == "proof of another entry":
        proof.write_text(json.dumps({"content_key": "0" * 64, "library_sha256": meta["library_sha256"]}))
    elif damage == "proof of another library":
        proof.write_text(json.dumps({"content_key": key, "library_sha256": "0" * 64}))
    elif damage == "not a record":
        proof.write_text("[]")
    elif damage == "nested too deep":
        proof.write_text("[" * 100000 + "]" * 100000)
    else:
        shutil.rmtree(so.parent / "requests")
        (so.parent / "requests").write_text("x")
    assert len(_cache.library_reasons(so.parent)) == 1
    assert _cache.request_reasons(so.parent, input_key) or damage.startswith("proof of")


@pytest.mark.parametrize("writer", ["still writing", "killed before it wrote", "killed half way"])
def test_proof_another_process_is_writing_or_never_finished_is_not_read_as_a_proof(robots, monkeypatch, writer):
    """The real writer, in a process of its own, stopped after it created its temporary file and
    before the rename. Nothing was tampered with: the entry must stay loadable and reusable."""
    key, so, _ = robots.warm("iiwa14")
    input_key = robots.warm("iiwa14", plan_only=True)["input_key"]
    _before_proofs(so.parent)
    context = multiprocessing.get_context("fork")
    writing, go_on = context.Event(), context.Event()

    def write_the_proof():
        fdopen = os.fdopen

        def stopped(fd, *args, **kw):
            if writer == "killed half way":
                os.write(fd, b'{"content_key": "')
            writing.set()
            if writer != "still writing":
                go_on.wait(60)
                os.kill(os.getpid(), signal.SIGKILL)
            assert go_on.wait(60)
            return fdopen(fd, *args, **kw)

        os.fdopen = stopped
        _cache.record_request(so.parent, input_key)

    process = context.Process(target=write_the_proof, daemon=True)
    process.start()
    try:
        assert writing.wait(60)
        if writer != "still writing":
            go_on.set()
            process.join(60)
            assert process.exitcode == -signal.SIGKILL
        left = [p.name for p in (so.parent / "requests").iterdir()]
        assert len(left) == 1 and left[0].endswith(".tmp"), left
        assert _cache.library_reasons(so.parent) == []
        monkeypatch.setattr(grid_rbd, "RobotHandle", _HandleStub)
        monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: ARCH)
        assert Path(grid_rbd.get_robot("iiwa14", cache_dir=robots.cache_dir).so_path) == so
        assert _cache.request_reasons(so.parent, input_key), "it is no proof of the request either"
    finally:
        go_on.set()
        process.join(60)
        if process.is_alive():
            process.kill()
            process.join(10)
            pytest.fail("the writing process had to be killed")
    # The lock went with the writer, and the next writer needs no repair.
    _cache.record_request(so.parent, input_key)
    assert _cache.request_reasons(so.parent, input_key) == [] == _cache.library_reasons(so.parent)
    compiled = robots.compile_calls
    assert robots.warm("iiwa14")[:2] == (key, so) and robots.compile_calls == compiled


def test_record_that_is_not_whole_proves_nothing(robots):
    key, so, _ = robots.warm("iiwa14")
    _before_proofs(so.parent)
    (so.parent / "meta.json").write_text(json.dumps({"content_key": key}))
    _cache.record_request(so.parent, "a" * 64)
    assert _proofs(so.parent) == {}


def test_entries_without_proofs_and_whole_stores_moved_keep_their_checks(robots, tmp_path):
    """An entry from before proofs has nothing against it; a store moved whole takes its proofs along."""
    key, so, _ = robots.warm("iiwa14")
    input_key = robots.warm("iiwa14", plan_only=True)["input_key"]
    _before_proofs(so.parent)
    assert _cache.library_reasons(so.parent) == [] and _proofs(so.parent) == {}
    _cache.record_request(so.parent, input_key)
    moved = tmp_path / "elsewhere" / "cache"
    moved.parent.mkdir()
    shutil.move(robots.cache_dir, moved)
    entry = moved / "store" / key
    assert _cache.library_reasons(entry) == [] and _cache.request_reasons(entry, input_key) == []


# ─── the record against the request's compile options ─────────────────────────────────────────

@pytest.mark.parametrize("donor,field", [(dict(max_batch_size=512), "max_batch"), (dict(dtype="float64"), "dtype"),
                                         (dict(runtime_inertia=True), "runtime_inertia")], ids=lambda v: str(v)[:32])
def test_record_of_a_build_with_other_compile_options_is_not_this_librarys(robots, donor, field):
    """The record alone copied in, relabelled, and given the digest of the library that is there:
    the library is the request's, but the handle would believe another batch size or precision."""
    key, so, _ = robots.warm("iiwa14")
    _, other_so, _ = robots.warm("iiwa14", "other", **donor)
    assert robots.reasons("iiwa14", so.parent) == [] == robots.reasons("iiwa14", other_so.parent, **donor)
    _before_proofs(so.parent)
    record = json.loads((other_so.parent / "meta.json").read_text())
    (so.parent / "meta.json").write_text(json.dumps(dict(record, content_key=key, library_sha256=_cache.library_sha256(so))))
    assert _cache.library_reasons(so.parent) == []
    found = robots.reasons("iiwa14", so.parent)
    assert len(found) == 1 and found[0].startswith("compile options:") and field in found[0]


@pytest.mark.parametrize("value", [None, True, "256", 256.0, 128], ids=repr)
def test_record_whose_batch_size_is_not_the_requests_number_is_named(robots, value):
    key, so, _ = robots.warm("iiwa14")
    record = json.loads((so.parent / "meta.json").read_text())
    (so.parent / "meta.json").write_text(json.dumps(dict(record, max_batch=value)))
    assert robots.reasons("iiwa14", so.parent)[0].startswith("compile options:")


def test_record_that_states_no_precision_is_a_single_precision_build_as_the_handle_reads_it(robots):
    """`RobotHandle` takes a record without `dtype` for float32. So does the check: such a record
    is the library's for a float32 request, and asking for it costs no rebuild."""
    key, so, _ = robots.warm("iiwa14")
    path = so.parent / "meta.json"
    record = json.loads(path.read_text())
    assert record.pop("dtype") == "float32"
    path.write_text(json.dumps(record))
    assert robots.reasons("iiwa14", so.parent) == []
    path.write_text(json.dumps(dict(record, dtype="float64")))
    assert robots.reasons("iiwa14", so.parent)[0].startswith("compile options:")
    path.write_text(json.dumps(dict(record, dtype=None)))
    assert robots.reasons("iiwa14", so.parent)[0].startswith("compile options:")
