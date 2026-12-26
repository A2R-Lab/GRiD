"""Consumer artifact cache recovery and identity without CUDA or a compiler."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from grid_rbd import _artifacts as artifacts
from test._consumer_model_fixture import FakeToolchain, generate_metadata_header


@pytest.fixture
def consumer(tmp_path, monkeypatch):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text('<robot name="probe"><link name="base"/></robot>')
    source = tmp_path / "kernel.cu"
    source.write_text('// consumer\n')
    state = SimpleNamespace(generated=0, compiled=0, urdf=urdf, source=source)
    monkeypatch.setattr(artifacts, "artifact_identity", lambda arch: {
        "numerics": artifacts._cache._NUMERICS, "key_schema": artifacts._KEY_SCHEMA, "artifact_schema": artifacts.ARTIFACT_SCHEMA, "cuda_arch": arch})
    monkeypatch.setattr(artifacts, "_compile_command", lambda gen, *a: ["fake-nvcc", f"-I{gen}"])
    monkeypatch.setattr(artifacts, "_toolchain_tag", lambda: "fake-toolchain")
    monkeypatch.setattr(artifacts, "_validate_python_exports", lambda *a: None)
    monkeypatch.setattr(artifacts, "resolve_consumer_toolchain", lambda *a: FakeToolchain())
    monkeypatch.setattr(artifacts, "discover_dependencies", lambda *a: {
        "schema": 1, "mode": "nvcc-MM", "units": {str(source): []}})

    def generate(urdf, opts, out):
        state.generated += 1
        generate_metadata_header(urdf, opts, out)

    def build(gen, sources, headers, cmd, flags, out, objects, reuse_objects, **kw):
        state.compiled += 1
        out.write_bytes(b"artifact")
        return {"compiled_units": 1, "units": {}}

    monkeypatch.setattr(artifacts, "generate_grid_cuh", generate)
    monkeypatch.setattr(artifacts, "_build", build)
    state.build = lambda **kw: artifacts.build_artifact(
        "cpu-probe", "robot", urdf, sources=[source], cuda_arch=120,
        cache_dir=tmp_path / "cache", **kw)
    return state


@pytest.mark.parametrize("missing", ["artifact.so", "meta.json", "grid.cuh", "model_descriptor.json"])
def test_missing_entry_file_is_repaired(consumer, missing):
    first = consumer.build()
    (first.store_dir / missing).unlink()
    second = consumer.build()
    assert second.content_key == first.content_key
    assert (consumer.generated, consumer.compiled) == (2, 2)
    assert (second.store_dir / missing).is_file()
    consumer.build()
    assert (consumer.generated, consumer.compiled) == (2, 2)


def test_bad_metadata_is_repaired(consumer):
    first = consumer.build()
    (first.store_dir / "meta.json").write_text("not json")
    second = consumer.build()
    assert second.content_key == first.content_key and consumer.compiled == 2
    assert json.loads((second.store_dir / "meta.json").read_text())["consumer"] == "cpu-probe"


@pytest.mark.parametrize("runtime", [False, True])
def test_armature_initializer_reaches_consumer_header_and_identity(consumer, monkeypatch, runtime):
    import numpy as np
    from grid_assets import robot_urdf
    from grid_rbd._compile import generate_grid_cuh
    # Real generation and content identity; only compilation is mocked here.
    consumer.urdf.write_text(robot_urdf("iiwa14").read_text())
    def generate(path, opts, out):
        consumer.generated += 1
        return generate_grid_cuh(path, opts, out)
    monkeypatch.setattr(artifacts, "generate_grid_cuh", generate)
    opts = dict(runtime_armature=runtime, algorithm_list=["minv"],
                enable_mujoco_kernels=False)
    first = consumer.build(armature=np.full(7, .25), **opts)
    assert not consumer.build(armature=[.25] * 7, **opts).compiled
    changed = consumer.build(armature=[.5] * 7, **opts)
    assert changed.content_key != first.content_key
    restored = consumer.build(armature=[.25] * 7, **opts)
    assert restored.content_key == first.content_key and not restored.compiled
    assert consumer.compiled == 2
    marker = ("h_armature_params[0] = static_cast<T>(0.25)" if runtime else
              "case 0: return static_cast<T>(0.25)")
    assert marker in first.header.read_text()


@pytest.mark.parametrize('damage', ['descriptor', 'rehash', 'header', 'binary', 'association'])
def test_model_association_rejects_and_repairs_swapped_files(consumer, damage):
    from grid_codegen.model_descriptor import descriptor_id
    first=consumer.build()
    original=first.model_descriptor
    if damage in ('descriptor', 'rehash'):
        path=first.store_dir/'model_descriptor.json'
        d=json.loads(path.read_text())
        d['model_name']='different coordinates'
        if damage=='rehash':
            d['descriptor_id']=descriptor_id(d)
        path.write_text(json.dumps(d))
    elif damage=='association':
        path=first.store_dir/'meta.json'
        meta=json.loads(path.read_text()); meta.pop('model_association')
        path.write_text(json.dumps(meta))
    else:
        path=first.header if damage=='header' else first.path
        path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(artifacts.ArtifactIncompatibleError, match='model descriptor'):
        artifacts.load_artifact('cpu-probe', 'robot', cache_dir=consumer.urdf.parent/'cache', cuda_arch=120)
    assert not consumer.build(plan_only=True)['cached']
    repaired=consumer.build()
    assert repaired.model_descriptor==original
    assert consumer.compiled==2
    assert not consumer.build().compiled


@pytest.mark.parametrize('sidecar',['meta.json','build_inputs.json'])
@pytest.mark.parametrize('value',[1,True,2.0])
def test_schema_damage_cannot_hide_in_content_reuse(consumer,sidecar,value):
    first=consumer.build()
    path=first.store_dir/sidecar
    data=json.loads(path.read_text()); data['artifact_schema']=value
    path.write_text(json.dumps(data))
    with pytest.raises(artifacts.ArtifactIncompatibleError,match='artifact_schema'):
        artifacts.load_artifact('cpu-probe','robot',cache_dir=first.store_dir.parents[3],cuda_arch=120)
    rebuilt=consumer.build()
    assert rebuilt.content_key==first.content_key
    assert artifacts.load_artifact('cpu-probe','robot',cache_dir=first.store_dir.parents[3],
                                    cuda_arch=120).model_descriptor==first.model_descriptor
    assert not consumer.build().compiled


def test_expected_descriptor_checked_on_cold_warm_content_and_prepared_paths(consumer, monkeypatch):
    from grid_rbd import describe_model
    expected=describe_model(consumer.urdf)['descriptor_id']
    with pytest.raises(ValueError,match='expected_descriptor_id'):
        consumer.build(expected_descriptor_id='0'*64)
    assert consumer.compiled==0
    first=consumer.build(expected_descriptor_id=expected)
    assert not consumer.build(expected_descriptor_id=expected).compiled
    # Remove just the disposable test pointer to exercise a content-store reuse.
    monkeypatch.setattr(artifacts,'keymap_lookup',lambda *a: None)
    assert not consumer.build(expected_descriptor_id=expected).compiled
    consumer.urdf.unlink(); consumer.source.unlink()
    monkeypatch.setattr(artifacts,'find_nvcc',lambda: pytest.fail('prepared load used compiler'))
    from grid_codegen import model_metadata_cpp
    monkeypatch.setattr(model_metadata_cpp,'emit_model_metadata',lambda *a: pytest.fail('prepared regenerated metadata'))
    loaded=artifacts.load_artifact('cpu-probe','robot',cache_dir=first.store_dir.parents[3],
                                   cuda_arch=120,expected_descriptor_id=expected)
    assert loaded.model_descriptor['descriptor_id']==expected
    with pytest.raises(artifacts.ArtifactIncompatibleError,match='expected_descriptor_id'):
        artifacts.load_artifact('cpu-probe','robot',cache_dir=first.store_dir.parents[3],
                                 cuda_arch=120,expected_descriptor_id='0'*64)


@pytest.mark.parametrize('literal', ['"duplicate";\ninline constexpr char descriptor_id[] = "second"',
                                    '"bad\\x41"', '"bad\\777"', '"unterminated'])
def test_bad_header_literals_rejected(consumer, literal):
    import re
    first=consumer.build()
    text=first.header.read_text()
    text=re.sub(r'inline constexpr char descriptor_id\[\] = .*?;',
                lambda _: 'inline constexpr char descriptor_id[] = '+literal+';', text)
    first.header.write_text(text)
    with pytest.raises(artifacts.ArtifactIncompatibleError,match='model descriptor'):
        artifacts.load_artifact('cpu-probe','robot',cache_dir=first.store_dir.parents[3],cuda_arch=120)


def test_same_stem_sources_produce_distinct_objects_and_links(tmp_path, monkeypatch):
    gen = tmp_path / "generated"
    gen.mkdir()
    (gen / "grid.cuh").write_text("// header")
    sources = [tmp_path / "kernel.cu", tmp_path / "kernel.cpp"]
    for p in sources:
        p.write_text("// identical bytes, different source languages")
    monkeypatch.setattr(artifacts, "_toolchain_tag", lambda: "fake")
    monkeypatch.setattr(artifacts, "_build_jobs", lambda: 2)
    paths = []
    linked = []

    def nvcc(cmd, **kw):
        out = Path(cmd[cmd.index("-o") + 1])
        if "-c" in cmd:
            source = Path(cmd[cmd.index("-c") + 1])
            paths.append(out)
            out.write_bytes(source.name.encode())
        else:
            linked.extend(Path(a).read_bytes() for a in cmd if a.endswith(".o"))
            out.write_bytes(b"shared")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(artifacts.subprocess, "run", nvcc)
    artifacts._build(gen, sources, [], ["fake"], [], gen / "artifact.so", tmp_path / "objects", True,
                     validate_unit=lambda unit: None, python_abi=None, toolchain=FakeToolchain(),
                     dependencies={"units": {str(p): [] for p in sources}})
    assert len(set(paths)) == 2
    assert linked == [b"kernel.cu", b"kernel.cpp"]


def test_source_language_participates_in_object_key(tmp_path, monkeypatch):
    (tmp_path / "grid.cuh").write_text("// header")
    sources = [tmp_path / "kernel.cu", tmp_path / "kernel.cpp"]
    for source in sources:
        source.write_text("same")
    monkeypatch.setattr(artifacts, "_toolchain_tag", lambda: "fake")
    keys = [artifacts._unit_object_key(p, tmp_path, [], ["nvcc"], python_abi=None, toolchain=None,
                                       dependencies=None) for p in sources]
    assert keys[0] != keys[1]


def test_source_location_participates_in_all_reuse_keys(tmp_path, monkeypatch):
    # nvcc sees an absolute source path, which is observable through __FILE__.
    (tmp_path / "grid.cuh").write_text("header")
    sources = []
    for folder in ("first", "second"):
        source = tmp_path / folder / "same.cpp"
        source.parent.mkdir()
        source.write_text('const char *file = __FILE__;')
        sources.append(source)
    monkeypatch.setattr(artifacts, "_toolchain_tag", lambda: "fake")
    inputs = [artifacts._input_key(b"urdf", {}, [p], [], [], [], [], [], "artifact.so", {}) for p in sources]
    contents = [artifacts._content_key(tmp_path, [p], [], ["nvcc"], [], "artifact.so", python_abi=None,
                                       toolchain=None, dependencies=None) for p in sources]
    units = [artifacts._unit_object_key(p, tmp_path, [], ["nvcc"], python_abi=None, toolchain=None,
                                        dependencies=None) for p in sources]
    for keys in (inputs, contents, units):
        assert len(set(keys)) == 2


def test_collision_mesh_change_invalidates_fast_pointer(consumer):
    mesh = consumer.urdf.parent / "body.stl"
    mesh.write_bytes(b"mesh-one")
    consumer.urdf.write_text('<robot name="probe"><link name="base"><collision><geometry>'
                             '<mesh filename="body.stl"/></geometry></collision></link></robot>')
    first = consumer.build(collision=True, plan_only=True)
    consumer.build(collision=True)
    assert consumer.build(collision=True, plan_only=True)["cached"]
    mesh.write_bytes(b"mesh-two")
    second = consumer.build(collision=True, plan_only=True)
    assert first["input_key"] != second["input_key"] and not second["cached"]
    mesh.unlink()
    with pytest.raises(ValueError, match="could not be resolved"):
        consumer.build(collision=True)


def test_package_resolution_participates_in_identity(tmp_path, monkeypatch):
    urdf_dir = tmp_path / "robot"
    urdf_dir.mkdir()
    urdf = urdf_dir / "robot.urdf"
    urdf.write_text('<robot><link name="base"><collision><geometry>'
                    '<mesh filename="package://pkg/body.stl"/></geometry></collision></link></robot>')
    records = []
    for name in ("first", "second"):
        root = tmp_path / name / "pkg"
        root.mkdir(parents=True)
        (root / "body.stl").write_bytes(b"same geometry")
        monkeypatch.setenv("ROS_PACKAGE_PATH", str(root.parent))
        records.append(artifacts._collision_mesh_identity(urdf))
    assert records[0][0]["sha256"] == records[1][0]["sha256"]
    assert records[0][0]["path"] != records[1][0]["path"]


@pytest.mark.parametrize("phase", ["generate", "compile"])
@pytest.mark.parametrize("target", ["urdf", "source"])
def test_mutation_does_not_publish_under_earlier_key(consumer, monkeypatch, phase, target):
    path = getattr(consumer, target)
    original_bytes = path.read_bytes()
    name = "generate_grid_cuh" if phase == "generate" else "_build"
    original = getattr(artifacts, name)

    def mutate(*a, **kw):
        value = original(*a, **kw)
        path.write_bytes(original_bytes + b"\n")
        return value

    monkeypatch.setattr(artifacts, name, mutate)
    with pytest.raises(RuntimeError, match="inputs changed"):
        consumer.build()
    path.write_bytes(original_bytes)
    monkeypatch.setattr(artifacts, name, original)
    assert not consumer.build(plan_only=True)["cached"]
    assert consumer.build().compiled


def test_changed_source_is_rejected_before_object_publication(tmp_path, monkeypatch):
    gen = tmp_path / "gen"
    gen.mkdir()
    (gen / "grid.cuh").write_text("header")
    source = tmp_path / "kernel.cu"
    source.write_text("original")
    objects = tmp_path / "objects"
    monkeypatch.setattr(artifacts, "_toolchain_tag", lambda: "fake")

    def validate():
        if source.read_text() != "original":
            raise RuntimeError("changed source")

    def nvcc(cmd, **kw):
        source.write_text("changed")
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"object from changed source")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(artifacts.subprocess, "run", nvcc)
    with pytest.raises(RuntimeError, match="changed source"):
        artifacts._build(gen, [source], [], ["fake"], [], gen / "artifact.so", objects, True,
                         validate_unit=lambda unit: validate(), python_abi=None, toolchain=FakeToolchain(),
                         dependencies={"units": {str(source): []}})
    assert not list(objects.glob("*.o"))


def test_strict_collision_opt_out_is_keyed_and_bounded(consumer, tmp_path):
    """The default records nothing; the opt-out is part of the artifact's options, and it
    has no meaning on a supplied sphere model, which is validated rather than spherized."""
    strict = consumer.build(collision=True)
    assert "strict_collision" not in strict.meta["code_options"]
    lenient = consumer.build(collision=True, strict_collision=False)
    # The opt-out is an input of the build, so it is in the input key; the artifact is
    # content keyed, and a spherizer that raised no warning generates the same header.
    assert lenient.input_key != strict.input_key
    assert lenient.content_key == strict.content_key
    spheres = tmp_path / "spheres.urdf"
    spheres.write_text('<robot name="probe"><link name="base"/></robot>')
    with pytest.raises(ValueError, match="strict_collision=False applies to the spherizer"):
        consumer.build(spherized_urdf=spheres, strict_collision=False)


@pytest.mark.parametrize('limit,expected_exclusions', [(0.01, 3), (2., 0)])
def test_overlap_policy_separates_entries_with_or_without_exclusions(
        consumer, monkeypatch, limit, expected_exclusions):
    from grid_rbd._compile import generate_grid_cuh
    from grid_rbd.conventions import built_geometry

    # Three independent sliders carry identical spheres. At small limits all
    # pairs overlap. At wide limits zero is still a collision, but the pairs stay.
    links = ['<link name="root"/>']
    for name, axis in zip("abc", ("1 0 0", "0 1 0", "0 0 1")):
        links.append(f"""
          <link name="{name}"><inertial><mass value="1"/>
          <inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial>
          <collision><geometry><sphere radius=".1"/></geometry></collision></link>
          <joint name="slide_{name}" type="prismatic"><axis xyz="{axis}"/>
          <parent link="root"/><child link="{name}"/>
          <limit lower="{-limit}" upper="{limit}" velocity="1" effort="1"/></joint>""")
    consumer.urdf.write_text('<robot name="three">' + ''.join(links) + '</robot>')
    monkeypatch.setattr(artifacts, "generate_grid_cuh", generate_grid_cuh)
    opts = dict(algorithm_list=["kinematics"], collision=True)
    original = consumer.build(**opts)
    same = consumer.build(exclude_always_overlapping=False, **opts)
    assert same.input_key == original.input_key and same.content_key == original.content_key
    assert original.meta["sphere_overlap"]["excluded_pairs"] == []
    reduced = consumer.build(exclude_always_overlapping=True, **opts)
    assert reduced.content_key != original.content_key and reduced.input_key != original.input_key
    report = reduced.meta["sphere_overlap"]
    assert len(report["excluded_pairs"]) == expected_exclusions
    assert report["pose_count"] == len(report["sampled_poses"]) == 66
    assert report["spheres_without_active_partner"] == ([0, 1, 2] if expected_exclusions else [])
    assert len(report["pairs"]) == 3
    # Descriptor and sphere geometry stay identical independently of the pair table.
    assert reduced.model_descriptor == original.model_descriptor
    view = built_geometry(consumer.urdf, artifact=reduced)
    assert view["excluded_pairs"] == report["excluded_pairs"]
    assert view["spheres"] == built_geometry(consumer.urdf, artifact=original)["spheres"]
    if expected_exclusions:
        assert "NUM_SELF_COLLISION_PAIRS = 0;" in reduced.header.read_text()
    else:
        assert original.header.read_bytes() == reduced.header.read_bytes()
    cached = consumer.build(exclude_always_overlapping=True, **opts)
    assert not cached.compiled and cached.meta["sphere_overlap"] == report

    # A named pose changes the evidence even when it does not change the baked table.
    custom = dict(overlap_named_poses={"second": [0., 0., 0.], "first": [.005, 0., 0.]},
                  overlap_margin_m=.02)
    sampled = consumer.build(exclude_always_overlapping=True, **opts, **custom)
    assert sampled.content_key != reduced.content_key and sampled.input_key != reduced.input_key
    assert sampled.header.read_bytes() == reduced.header.read_bytes()
    evidence = sampled.meta["sphere_overlap"]
    assert evidence["pose_count"] == 68 and evidence["margin_m"] == .02
    assert evidence["sampled_poses"][evidence["named_poses"]["first"]] == [.005, 0., 0.]
    custom["overlap_named_poses"] = dict(reversed(custom["overlap_named_poses"].items()))
    reused = consumer.build(exclude_always_overlapping=True, **opts, **custom)
    assert not reused.compiled and reused.content_key == sampled.content_key
    assert reused.meta["sphere_overlap"] == evidence


def test_overlap_sampling_implementation_is_part_of_preparation_identity(consumer, monkeypatch):
    from grid_codegen import sphere_overlap_policy as policy

    identity = {"reference_sha256": "before", "numpy_version": "1"}
    monkeypatch.setattr(policy, "overlap_input_identity", lambda: dict(identity))
    plan = consumer.build(collision=True, plan_only=True)
    identity["reference_sha256"] = "after"
    updated = consumer.build(collision=True, plan_only=True)
    assert plan["input_key"] != updated["input_key"]
    assert updated["code_options"]["sphere_overlap_inputs"] == identity


def test_prepared_profile_follows_source_and_explicit_override(consumer, monkeypatch):
    from grid_assets import robot_urdf
    from grid_rbd._compile import generate_grid_cuh

    monkeypatch.setattr(artifacts, "generate_grid_cuh", generate_grid_cuh)
    opts = dict(algorithm_list=["inverse_dynamics"], enable_mujoco_kernels=False)
    stock = robot_urdf("iiwa14").read_text()
    consumer.urdf.write_text(stock)
    first = consumer.build(**opts)
    assert "launch_configs/iiwa14/" in (first.store_dir / "grid.cuh").read_text()
    consumer.urdf.write_text(stock + " ")
    unknown = consumer.build(**opts)
    assert "conservative fallback" in (unknown.store_dir / "grid.cuh").read_text()
    assert unknown.content_key != first.content_key
    explicit = consumer.build(launch_config_robot="iiwa14", **opts)
    assert (explicit.store_dir / "grid.cuh").read_bytes() == (first.store_dir / "grid.cuh").read_bytes()
    assert explicit.content_key != unknown.content_key


@pytest.mark.parametrize("value", [None, "older", True, "lie-series-1", "workspace-slots-1", "workspace-slots-2", "workspace-slots-3", "workspace-slots-4"])
def test_prepared_artifact_rejects_stale_numerics_and_rebuilds(consumer, value):
    first = consumer.build()
    record = first.store_dir / "build_inputs.json"
    data = json.loads(record.read_text())
    if value is None:
        data.pop("numerics", None)
    else:
        data["numerics"] = value
    record.write_text(json.dumps(data))
    opts = dict(cache_dir=consumer.urdf.parent / "cache", cuda_arch=120)
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="numerics.*build_artifact"):
        artifacts.load_artifact("cpu-probe", "robot", **opts)
    assert not consumer.build(plan_only=True)["cached"]
    assert consumer.build().compiled
    assert artifacts.load_artifact("cpu-probe", "robot", **opts).path == first.path


@pytest.mark.parametrize("value", [None, "workspace-slots-1"])
def test_older_artifact_copied_beside_a_current_identity_record_is_refused(consumer, value):
    """The artifact, header and meta.json agree with each other; only build_inputs.json is current."""
    first = consumer.build()
    record = first.store_dir / "meta.json"
    data = {**json.loads(record.read_text()), "numerics": value}
    record.write_text(json.dumps({k: v for k, v in data.items() if v is not None}))
    opts = dict(cache_dir=consumer.urdf.parent / "cache", cuda_arch=120)
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="numerics.*build_artifact"):
        artifacts.load_artifact("cpu-probe", "robot", **opts)
    assert not consumer.build(plan_only=True)["cached"]
    assert consumer.build().compiled
    assert artifacts.load_artifact("cpu-probe", "robot", **opts).path == first.path
    assert not consumer.build().compiled


def test_older_artifact_is_refused_when_only_the_content_key_finds_it(consumer, monkeypatch):
    first = consumer.build()
    record = first.store_dir / "meta.json"
    record.write_text(json.dumps({**json.loads(record.read_text()), "numerics": "workspace-slots-1"}))
    monkeypatch.setattr(artifacts, "keymap_lookup", lambda *a: None)
    assert consumer.build().compiled
    assert json.loads(record.read_text())["numerics"] == artifacts._cache._NUMERICS


def test_numerics_changes_consumer_pointer_content_and_object(consumer, monkeypatch):
    def unit_key():
        return artifacts._unit_object_key(consumer.source, first.store_dir, [], ["nvcc"],
                                          python_abi=None, toolchain=None, dependencies=None)

    first = consumer.build()
    previous = unit_key()
    monkeypatch.setattr(artifacts._cache, "_NUMERICS", "future")
    assert not consumer.build(plan_only=True)["cached"]
    second = consumer.build()
    assert first.content_key != second.content_key
    assert second.compiled and unit_key() != previous


def test_tangent_symmetry_is_tied_to_the_generated_plant(consumer, monkeypatch):
    from grid_assets import robot_urdf
    from grid_rbd._compile import generate_grid_cuh

    marker = "tangent_state_hessian_symmetry"
    assert marker not in consumer.build().meta["model_association"]
    monkeypatch.setattr(artifacts, "generate_grid_cuh", generate_grid_cuh)
    consumer.urdf.write_text(robot_urdf("go2").read_text())
    options = dict(floating_base=True, algorithm_list=["integrator"], enable_mujoco_kernels=False)
    built = consumer.build(**options)
    assert built.meta["model_association"][marker] == 1
    assert not consumer.build(**options).compiled
    loaded = artifacts.load_artifact("cpu-probe", "robot", cache_dir=consumer.urdf.parent/"cache",
                                     cuda_arch=120)
    assert loaded.meta["model_association"][marker] == 1
    path = built.store_dir / "meta.json"
    meta = json.loads(path.read_text())
    del meta["model_association"][marker]
    path.write_text(json.dumps(meta))
    with pytest.raises(artifacts.ArtifactIncompatibleError, match="association"):
        artifacts.load_artifact("cpu-probe", "robot", cache_dir=consumer.urdf.parent/"cache",
                                cuda_arch=120)


# ─── a store written by GRiD 0.6.0 (manifest schema 1) ───────────────────────

def _store_060(consumer):
    """The current build turned into what 0.6.0 left: schema 1 in the list and both records."""
    built = consumer.build()
    root = built.store_dir.parents[1]
    for path in (built.store_dir / "meta.json", built.store_dir / "build_inputs.json"):
        data = json.loads(path.read_text())
        data["artifact_schema"] = 1
        path.write_text(json.dumps(data))
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_text())
    data["artifact_schema"] = 1
    data["artifacts"]["other"] = data["artifacts"]["robot"]
    old_entry = built.store_dir.rename(root / "store" / ("0" * 64))
    for entry in data["artifacts"].values():
        entry["content_key"] = old_entry.name
    manifest.write_text(json.dumps(data))
    for pointer in (root / "bykey").iterdir():
        pointer.unlink()
    consumer.generated = consumer.compiled = 0
    return root


def _files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _load(root, name="robot"):
    return artifacts.load_artifact("cpu-probe", name, cache_dir=root.parents[1], cuda_arch=120)


@pytest.mark.parametrize("force", [False, True])
def test_build_keeps_an_older_manifest_and_starts_a_current_one(consumer, force):
    root = _store_060(consumer)
    before = _files(root)
    with pytest.raises(artifacts.ConsumerArtifactError, match="schema 1"):
        _load(root)
    assert _files(root) == before, "a refusal must not change the store"
    built = consumer.build(force_rebuild=force)
    assert built.compiled and _load(root).path == built.path
    after = _files(root)
    assert after.pop("manifest.schema-1.json") == before.pop("manifest.json")
    assert {k: after[k] for k in before} == before, "old entries must stay as they were"
    # A name that only the old list has is still refused, and the message says where it went.
    with pytest.raises(artifacts.ArtifactNotFoundError, match="manifest.schema-1.json"):
        _load(root, "other")
    assert not consumer.build().compiled


def test_a_second_old_manifest_never_replaces_the_first(consumer):
    root = _store_060(consumer)
    old = (root / "manifest.json").read_bytes()
    consumer.build()
    # The same list restored (a rollback) needs no second copy, a changed one does.
    (root / "manifest.json").write_bytes(old)
    consumer.build()
    assert [p.name for p in root.glob("manifest.schema-*")] == ["manifest.schema-1.json"]
    changed = json.loads(old)
    changed["artifacts"]["added"] = changed["artifacts"]["robot"]
    (root / "manifest.json").write_text(json.dumps(changed))
    consumer.build()
    assert (root / "manifest.schema-1.json").read_bytes() == old
    assert json.loads((root / "manifest.schema-1.2.json").read_text()) == changed


@pytest.mark.parametrize("text", ['{"artifact_schema": 3, "artifacts": {}}', '{"artifact_schema": true, "artifacts": {}}',
                                  '{"artifacts": {}}', '{"artifact_schema": 2}', '[]', '{broken'])
def test_unusable_manifest_stops_a_build_before_it_starts(consumer, text):
    first = consumer.build()
    root = first.store_dir.parents[1]
    (root / "manifest.json").write_text(text)
    before = _files(root)
    consumer.generated = consumer.compiled = 0
    for call in (consumer.build, lambda: consumer.build(force_rebuild=True), lambda: _load(root)):
        with pytest.raises(artifacts.ConsumerArtifactError, match="manifest.json"):
            call()
    assert (consumer.generated, consumer.compiled) == (0, 0) and _files(root) == before


def test_interrupted_manifest_change_leaves_a_list_that_a_retry_completes(consumer, monkeypatch):
    root = _store_060(consumer)
    old = (root / "manifest.json").read_bytes()
    replace = Path.replace

    def stop(self, target):
        if Path(target).name == "manifest.json":
            raise OSError("stopped before the new list was published")
        return replace(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", stop)
        with pytest.raises(OSError, match="stopped"):
            consumer.build()
    assert (root / "manifest.json").read_bytes() == (root / "manifest.schema-1.json").read_bytes() == old
    built = consumer.build()
    assert _load(root).path == built.path
    assert len(list(root.glob("manifest.schema-*"))) == 1


def _register_from_process(root, name, barrier):
    barrier.wait(timeout=60)
    artifacts._manifest_register(root, name, name * 64, {})


def test_two_processes_replace_an_older_manifest_once(consumer):
    import multiprocessing
    root = _store_060(consumer)
    old = (root / "manifest.json").read_bytes()
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    workers = [ctx.Process(target=_register_from_process, args=(root, name, barrier)) for name in ("a", "b")]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=90)
        assert worker.exitcode == 0
    current = json.loads((root / "manifest.json").read_text())
    assert current["artifact_schema"] == artifacts.ARTIFACT_SCHEMA and set(current["artifacts"]) == {"a", "b"}
    assert [p.read_bytes() for p in root.glob("manifest.schema-*")] == [old]


@pytest.mark.parametrize("damage", ["numerics", "artifact.so", "build_inputs.json", "model_descriptor.json", "older list"])
def test_every_refusal_names_the_ways_forward(consumer, damage):
    """A machine without a compiler needs to know that a store can be built elsewhere."""
    if damage == "older list":
        root = _store_060(consumer)
    else:
        entry = consumer.build().store_dir
        root = entry.parents[1]
        if damage == "numerics":
            record = entry / "build_inputs.json"
            record.write_text(json.dumps(dict(json.loads(record.read_text()), numerics="older")))
        else:
            (entry / damage).unlink()
    with pytest.raises(artifacts.ConsumerArtifactError) as exc:
        _load(root)
    text = str(exc.value)
    assert all(word in text for word in ("nvcc", "another machine", "copied here", "Restart")), text
    assert text.count("nvcc") == 1 and len(text) < 700
