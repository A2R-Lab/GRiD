"""W15 (2026-09-22): the baked launch-config profile is keyed on the device the
build targets. CPU-only."""
from __future__ import annotations

import warnings

from grid_codegen.launch_config import (LAUNCH_CONFIG_DEFAULT_GPU, _GPU_SELECT_WARNED,
                                        load_launch_config, select_launch_config_gpu)


def test_exact_arch_profile_is_selected():
    assert select_launch_config_gpu("iiwa14", 120) == "rtx5090_sm120"
    assert load_launch_config("iiwa14", False, gpu="rtx5090_sm120", profile="ffi")


def test_other_arch_falls_back_to_default_with_one_warning():
    _GPU_SELECT_WARNED.discard(("iiwa14", 89))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert select_launch_config_gpu("iiwa14", 89) == LAUNCH_CONFIG_DEFAULT_GPU
        assert select_launch_config_gpu("iiwa14", 89) == LAUNCH_CONFIG_DEFAULT_GPU
    msgs = [str(x.message) for x in w if "no profile tuned for sm_89" in str(x.message)]
    assert len(msgs) == 1, msgs


def test_unknown_robot_or_no_arch_uses_default_silently():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert select_launch_config_gpu("no_such_robot", 120) == LAUNCH_CONFIG_DEFAULT_GPU
        assert select_launch_config_gpu("iiwa14", None) == LAUNCH_CONFIG_DEFAULT_GPU
        assert select_launch_config_gpu(None, 120) == LAUNCH_CONFIG_DEFAULT_GPU
    assert not [x for x in w if "no profile tuned" in str(x.message)]


def test_generator_bakes_the_selected_profile_name(tmp_path):
    from grid_codegen import GRiDCodeGenerator
    from URDFParser import URDFParser
    from grid_assets import robot_urdf
    robot = URDFParser().parse(str(robot_urdf("iiwa14")), floating_base=False)
    gen = GRiDCodeGenerator(robot, DEBUG_MODE=False, NEED_PRINT_MAT=False, FILE_NAMESPACE="grid",
                            LAUNCH_CONFIG_ROBOT="iiwa14", LAUNCH_CONFIG_GPU="rtx5090_sm120")
    gen.gen_all_code(algorithm_list=["inverse_dynamics"], output_path=str(tmp_path / "g.cuh"),
                     enable_mujoco_kernels=False)
    assert "grid_assets/launch_configs/iiwa14/rtx5090_sm120.json" in (tmp_path / "g.cuh").read_text()


def test_profiles_are_bound_to_source_not_paths_or_names(tmp_path):
    from pathlib import Path
    import grid_rbd
    from grid_codegen.launch_config import _model_profiles, resolve_launch_robot
    from grid_assets import robot_urdf

    for robot_id in ("iiwa14", "go2", "baxter", "h1_2", "h2_plus", "g1"):
        xml = Path(robot_urdf(robot_id)).read_bytes()
        assert resolve_launch_robot(xml) == robot_id
        assert resolve_launch_robot(xml + b" ") is None
        assert resolve_launch_robot(xml, planar_base=True) is None
    assert len(_model_profiles()) == 6
    for model in ("iiwa14", "go2"):
        assert resolve_launch_robot(Path(grid_rbd.example_urdf(model)).read_bytes()) == model

    path = tmp_path / "g1_mine.urdf"
    path.write_bytes(Path(robot_urdf("iiwa14")).read_bytes())
    opts = dict(cuda_arch=120, cache_dir=tmp_path / "cache")
    auto = grid_rbd.build_plan("g1_mine", path, **opts)
    assert auto["code_options"]["launch_config_robot"] == "iiwa14"
    assert auto["input_key"] == grid_rbd.build_plan("other", urdf_string=path.read_text(), **opts)["input_key"]
    path.write_text(path.read_text() + " ")
    fallback = grid_rbd.build_plan("iiwa14", path, **opts)
    assert fallback["code_options"]["launch_config_robot"] is None
    assert "launch_config" not in fallback["code_options"]
    explicit = grid_rbd.build_plan("iiwa14", path, launch_config_robot="iiwa14", **opts)
    assert explicit["code_options"] == auto["code_options"]
    assert explicit["input_key"] != fallback["input_key"]
    assert not opts["cache_dir"].exists()


def test_unbound_robot_and_lookalikes_cannot_acquire_a_profile():
    from types import SimpleNamespace
    from grid_codegen.launch_config import baked_launch_cfg
    import pytest
    import grid_rbd

    robot = SimpleNamespace(floating_base=False, get_name=lambda: "iiwa14")
    assert not baked_launch_cfg(SimpleNamespace(robot=robot, launch_config_robot=None))
    assert not load_launch_config("g1_mine", False)
    assert not load_launch_config("iiwa", False)
    for key in ("g1_mine", "../iiwa14", "/tmp/test", "*", ""):
        with pytest.raises(ValueError, match="launch"):
            grid_rbd.build_plan("test", grid_rbd.example_urdf("iiwa14"), cuda_arch=120,
                                launch_config_robot=key)


def test_custom_table_change_rekeys_and_emits_the_planned_snapshot(tmp_path, monkeypatch):
    import json
    import grid_rbd
    from grid_rbd._compile import generate_grid_cuh
    from grid_codegen import launch_config

    table = tmp_path / "custom" / "rtx5090_sm120.json"
    table.parent.mkdir()
    monkeypatch.setattr(launch_config, "_launch_configs_dir", lambda: str(tmp_path))
    path = grid_rbd.example_urdf("iiwa14")

    def plan(threads):
        table.write_text(json.dumps({"bases": {"fixed": {"fd": {"tier": "shared", "threads": threads}}}}))
        return grid_rbd.build_plan("unrelated", path, cuda_arch=120, launch_config_robot="custom",
                                   algorithm_list=["forward_dynamics"])

    before, after = plan(96), plan(128)
    assert before["input_key"] != after["input_key"]
    for item, threads in ((before, 96), (after, 128)):
        header = tmp_path / "grid.cuh"
        meta = generate_grid_cuh(path, item["code_options"], header)
        assert meta["launch_config_robot"] == "custom"
        assert f"(({threads}) < tier_max_threads<TIER_SHARED>" in header.read_text()


def test_tier_probe_plans_original_model_and_preserves_existing_tables(tmp_path, monkeypatch):
    import grid_rbd
    import pytest
    from grid_codegen import launch_config
    from test.benchmarks import autotune_tier_matrix as matrix

    monkeypatch.setattr(matrix, "_launch_configs_dir", lambda: str(tmp_path))
    monkeypatch.setattr(launch_config, "_launch_configs_dir", lambda: str(tmp_path))
    monkeypatch.setattr(grid_rbd, "detect_cuda_arch", lambda: 120)
    path = grid_rbd.example_urdf("iiwa14")
    for tier in matrix.TIERS:
        with matrix._probe_environment("iiwa14", tier) as stem:
            matrix._preflight(stem, path, tier, ("fixed", "floating"))
            with pytest.raises(RuntimeError, match="algos not at"):
                matrix._preflight(stem, path, "lite" if tier == "shared" else "shared", ("fixed",))
        assert not (tmp_path / stem).exists()

    with matrix._probe_environment("iiwa14", "shared", keep=True) as stem:
        table = next((tmp_path / stem).glob("*.json"))
    with matrix._probe_environment("iiwa14", "shared"):
        assert table.is_file()
    table.write_text("unrelated")
    with pytest.raises(FileExistsError), matrix._probe_environment("iiwa14", "shared"):
        pass
    assert table.read_text() == "unrelated"


def test_tier_override_reaches_precompile_without_changing_the_model(monkeypatch):
    import grid_rbd
    import pytest
    from test.benchmarks import autotune_ffi

    class StopBeforeBuild(Exception):
        pass

    def intercept(name, path, **kwargs):
        assert name == "autotune_ffi_tierprobe_iiwa14_lite_fixed"
        assert path == "original.urdf"
        assert kwargs["tiers"] == [{"algorithm_list": ["inverse_dynamics"],
                                    "launch_config_robot": "tierprobe_iiwa14_lite"}]
        raise StopBeforeBuild

    monkeypatch.setattr(autotune_ffi, "get_urdf_path", {"iiwa14": "original.urdf"}.__getitem__)
    monkeypatch.setattr(grid_rbd, "precompile", intercept)
    with pytest.raises(StopBeforeBuild):
        autotune_ffi.autotune_base("iiwa14", "fixed", 1, 0, 0, {"inverse_dynamics"},
                                   build_algos=["inverse_dynamics"], launch_config_robot="tierprobe_iiwa14_lite")


def test_flagship_peers_keep_stock_launch_profiles_on_both_bases():
    """A peer pin can change the URDF without changing the bundled copy."""
    from test.cuda_equivalents import cuda_harness

    tuned = {"iiwa14", "go2", "g1", "h1_2", "baxter"}
    for base in ("fixed", "floating"):
        specs = {case.values[0].robot_id: case.values[0]
                 for case in cuda_harness.build_cuda_case_params(base)}
        assert tuned <= specs.keys()
        for name in sorted(tuned):
            path = cuda_harness.resolve_robot_spec(specs[name]).urdf_path
            assert cuda_harness.launch_robot(path) == name, (base, name, str(path))


def test_cuda_fixture_source_identity_across_both_parsers(tmp_path):
    from types import SimpleNamespace
    from grid_assets import robot_urdf
    from grid_codegen.launch_config import baked_launch_cfg
    from test.cuda_equivalents.model_codegen import generator_for, parse_from_source, project_from_source

    path = tmp_path / "g1_mine.urdf"
    source = robot_urdf("iiwa14").read_bytes()
    from URDFParser import URDFParser
    unbound = URDFParser().parse(str(robot_urdf("iiwa14")))
    assert not baked_launch_cfg(generator_for(unbound))
    expected = load_launch_config("iiwa14", False)
    assert expected
    for data, table in ((source, expected), (source + b" ", {})):
        path.write_bytes(data)
        normal = parse_from_source(path)
        strict = project_from_source(None, SimpleNamespace(urdf_path=path), "fixed").robot
        for robot in normal, strict:
            assert baked_launch_cfg(generator_for(robot)) == table


def test_compiled_profile_survives_replacement_and_missing_tables(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import grid_rbd
    from grid_codegen import launch_config
    from grid_codegen.algo_registry import launch_config_descriptors
    from grid_rbd._compile import generate_grid_cuh

    table = tmp_path / "custom" / "rtx5090_sm120.json"
    table.parent.mkdir()
    monkeypatch.setattr(launch_config, "_launch_configs_dir", lambda: str(tmp_path))

    def write_table(tier):
        row = {"fixed": {"minv": {"tier": tier, "threads": 64}}}
        table.write_text(json.dumps({
            "ffi_bases": {"fixed": {"minv": {"tier": tier, "threads": 128}}},
            "pybind_bases": row, "ffi_bases_by_n": {"16": row}, "ffi_by_n_threshold": 24,
        }))

    write_table("lite")
    header = tmp_path / "grid.cuh"
    options = {"algorithm_list": ["minv"], "launch_config_robot": "custom", "cuda_arch": 120}
    meta = generate_grid_cuh(Path(grid_rbd.example_urdf("iiwa14")), options, header)
    assert "launch_cfg<GRID_ALGO_MINV> { static constexpr int TIER = TIER_LITE;" in header.read_text()
    symbols = [d.key for d in launch_config_descriptors()]
    index = symbols.index("minv")
    handle = object.__new__(grid_rbd.RobotHandle)
    handle._meta = json.loads(json.dumps(meta, sort_keys=True))
    requests = []
    switches = {}
    handle._runner = SimpleNamespace(
        num_joints=7, num_vel=7, num_ees=1, num_bodies=7, algo_count=lambda: len(symbols),
        set_threads_for=lambda i, n: requests.append((i, n)),
        set_threads_for_n=lambda i, t, n: switches.update({i: (t, n)}),
        get_batch_switch=lambda i: switches.get(i, (0, 0)),
    )

    def report():
        info = handle.capabilities()["minv"]
        return info["tier"], info["threads"], info["batch_threshold"], info["threads_small"]

    def refused():
        requests.clear()
        switches.clear()
        assert handle.apply_profile_overlay("pybind") == 0
        assert handle.apply_batch_overlay("ffi") == 0
        assert not requests and not switches

    # The table covers more methods than this Minv-only library.
    handle._meta["baked_launch_config"]["crba"] = {"tier": "TIER_SHARED", "threads": 64}
    absent = handle.capabilities()["crba"]
    assert absent["built"] is False
    assert absent["tier"] is absent["threads"] is None

    write_table("shared")
    assert report() == ("TIER_LITE", 128, None, None)
    refused()
    write_table("lite")
    assert handle.apply_profile_overlay("pybind") == 1
    assert handle.apply_batch_overlay("ffi") == 1
    assert requests == [(index, 64)]
    assert switches == {index: (24, 64)}
    table.unlink()
    assert report() == ("TIER_LITE", 128, 24, 64)
    refused()

    write_table("lite")
    # A same-size enum permutation is not a compatible symbol order.
    handle._meta["launch_symbols"].reverse()
    refused()
    handle._meta["launch_symbols"].reverse()
    handle._meta.pop("baked_launch_config")
    assert report() == (None, None, None, None)
    refused()
