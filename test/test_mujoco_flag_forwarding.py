"""MUJOCO_OUTPUT=true returns the MuJoCo convention or does not compile.

A host wrapper that accepts the flag and launches a kernel without it, or a kernel
that ignores it, returns Pinocchio-convention numbers with no sign of the mistake."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import re
from pathlib import Path

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from test.mujoco_launches import _ASSERT, Header, split

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ["frame_jacobian", "frame_jacobian_dot", "osc_inertia", "frame_velocity", "frame_acceleration",
          "frame_velocity_gradient", "frame_acceleration_gradient", "end_effector_pose_runtime",
          "end_effector_pose_gradient_runtime"]


def generate(folder, urdf, floating, **options):
    path = folder / "grid.cuh"
    with contextlib.redirect_stdout(io.StringIO()):
        model = URDFParser().parse(str(urdf), floating_base=floating)
        GRiDCodeGenerator(model).gen_all_code(output_path=str(path), include_homogenous_transforms=True, **options)
    return Header(path.read_text())


@pytest.fixture(scope="module")
def go2(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("go2"), robot_urdf("go2"), True, algorithm_list=["all", *FRAMES],
                    multi_target_batch=[{"anchor_jid": 3, "offset": (0.0, 0.0, 0.1)}], enable_mujoco_kernels=True)


@pytest.fixture(scope="module")
def fr3(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("fr3"), robot_urdf("fr3"), True)


@pytest.fixture(scope="module", params=["go2", "go2-foot", "fr3"])
def floating(request, go2, fr3, tmp_path_factory):
    """The whole menu, the wrappers named after a fixed target, and a robot with a mimic joint."""
    if request.param == "go2":
        return go2
    if request.param == "fr3":
        return fr3
    folder = tmp_path_factory.mktemp(request.param)
    header = generate(folder, robot_urdf("go2"), True, algorithm_list=["end_effector_pose_hessian"],
                      fixed_target_name="FL_foot_joint")
    assert "end_effector_pose_hessian_FL_foot_joint_single_timing" in header.hosts
    return header


def flagged(header):
    return sorted(name for name, f in header.hosts.items() if f.flag)


def tiered(header):
    return sorted(name for name, f in header.hosts.items() if "RESOURCE_TIER" in dict(f.template))


def misplaced(header):
    """The wrappers whose last two template parameters are not the flag and then the tier.

    ``wrapper<..., KIND, true>`` on one of them sets RESOURCE_TIER to 1 and returns the
    Pinocchio convention without an error."""
    return [name for name in tiered(header)
            if [p for p, _ in header.hosts[name].template][-2:] != ["MUJOCO_OUTPUT", "RESOURCE_TIER"]]


def misforwarded(header):
    """The calls from one wrapper to another that pass a template argument of the caller in
    the place of another parameter of the callee."""
    found = []
    for name, host in header.hosts.items():
        own = {p for p, _ in host.template}
        for call in re.finditer(r"\b(\w+)<([^;{}()]*)>\(\s*hd_data\s*,", host.body):
            if call[1] in header.hosts:
                parameters = [p for p, _ in header.hosts[call[1]].template]
                found += [f"{name}: {call[1]}<{call[2]}> gives {a} to {parameters[i] if i < len(parameters) else 'nothing'}"
                          for i, a in enumerate(split(call[2])) if a in own and parameters[i:i + 1] != [a]]
    return found


def dropped(header):
    """Every accepted call that would return another convention than it was asked for."""
    return sorted({p for name in flagged(header) for values in header.calls(name)
                   if header.refusal(name, values) is None for p in header.ignored(name, values)})


def test_every_wrapper_of_the_menu_is_read(go2):
    """The audit below is empty if the reader misses wrappers or launches."""
    assert len(flagged(go2)) > 100
    names = set(flagged(go2))
    for name in ("inverse_dynamics", "inverse_dynamics_gradient", "forward_dynamics_gradient", "minv", "idsva_so",
                 "integrator", "frame_velocity", "ee_pose_fk_batched"):
        assert name in names
    for name in names:
        assert all(go2.launches(name, values) for values in go2.calls(name))


def test_every_wrapper_with_a_tier_declares_the_flag_before_it(floating):
    """Also the wrappers whose kernels have no MuJoCo convention, which then refuse the flag."""
    assert len(tiered(floating)) > 2
    assert not misplaced(floating), misplaced(floating)


def test_a_wrapper_forwards_each_template_argument_to_its_namesake(floating):
    """idsva_so calls the wrapper of one frame. Its tier must not arrive as that one's flag."""
    assert not misforwarded(floating), misforwarded(floating)
    if "idsva_so" in floating.hosts:
        assert re.search(r"\bidsva_so_world_frame<T, KIND, MUJOCO_OUTPUT, RESOURCE_TIER>\(", floating.hosts["idsva_so"].body)


def test_a_wrapper_without_a_mujoco_kernel_refuses_the_flag(go2, floating):
    """On every robot: the ones the generator never converts, and on a robot with a mimic
    joint the gradients that only convert without one."""
    for name in ("f_ext_gradient", "f_ext_gradient_dq_compute_only", "inverse_dynamics_regressor_gradient_single_timing",
                 "multi_target_position", "multi_target_position_gradient"):
        assert all(go2.refusal(name, values) for values in go2.calls(name)), name
    if "fdsva_so" in floating.hosts and floating is not go2:
        for name in ("inverse_dynamics_gradient", "forward_dynamics_gradient_compute_only", "idsva_so", "fdsva_so_single_timing"):
            assert all(floating.refusal(name, values) for values in floating.calls(name)), name


def test_a_wrapper_checks_the_type_of_its_flag_and_of_its_tier(floating):
    """``bool`` and ``int`` parameters convert a tier to a flag and a flag to a tier without
    a diagnostic. Declared ``auto``, each argument keeps its type for a static_assert."""
    for name in tiered(floating):
        host = floating.hosts[name]
        assert host.types["MUJOCO_OUTPUT"] == host.types["RESOURCE_TIER"] == "auto", name
        checks = [message for condition, message in _ASSERT.findall(host.body) if "grid_template_argument_is<decltype(" in condition]
        assert len(checks) == 2 and all(message.startswith(name + ": ") for message in checks), (name, checks)
        order = f"{name}<{', '.join(p for p, _ in host.template)}>"
        assert "decltype(MUJOCO_OUTPUT), bool>" in host.body and order in checks[0] and "write false before it" in checks[0], checks[0]
        assert "decltype(RESOURCE_TIER), int>" in host.body and order in checks[1], checks[1]
        # The first statements of the body, so that they are the first errors of a wrong call.
        assert host.body.lstrip().startswith("static_assert(grid_template_argument_is<decltype(MUJOCO_OUTPUT), bool>"), name
    untiered = [name for name in flagged(floating) if name not in tiered(floating) and floating.hosts[name].types["MUJOCO_OUTPUT"] == "auto"]
    for name in untiered:
        assert "decltype(MUJOCO_OUTPUT), bool>" in floating.hosts[name].body, name


def test_no_wrapper_drops_the_convention(floating):
    assert not dropped(floating), "\n".join(dropped(floating))


def test_only_calls_without_a_mujoco_kernel_are_refused(go2):
    """A refusal is for a call that would otherwise return the wrong convention."""
    refused = [(name, values) for name in flagged(go2) for values in go2.calls(name) if go2.refusal(name, values)]
    assert refused
    needless = [name for name, values in refused if not go2.ignored(name, values)]
    assert not needless, needless


def test_a_refusal_names_the_supported_call(go2):
    for name in flagged(go2):
        for values in go2.calls(name):
            message = go2.refusal(name, values)
            if message is not None:
                supported = re.findall(r"\b(\w+)<|\b(USE_\w+=(?:true|false))", message)
                assert message.startswith(name) and supported, (name, message)
    assert "h_qdd" in go2.refusal("inverse_dynamics", next(go2.calls("inverse_dynamics")))


def test_a_floating_robot_with_a_ball_joint_refuses_the_flag(tmp_path):
    """The kernels reorder the quaternion of the root only."""
    urdf = ROOT / "external/URDFParser/tests/fixtures/mixed_spherical_arm.urdf"
    header = generate(tmp_path, urdf, True, algorithm_list=[
        "inverse_dynamics", "crba", "minv", "forward_dynamics", "inverse_dynamics_gradient", "forward_dynamics_gradient",
        "inverse_dynamics_regressor", "forward_dynamics_parameter_gradient", "end_effector_pose_hessian"])
    assert len(flagged(header)) > 20 and not misplaced(header), misplaced(header)
    assert "inverse_dynamics_gradient" in flagged(header)
    accepted = [name for name in flagged(header) for values in header.calls(name) if header.refusal(name, values) is None]
    assert not accepted, sorted(set(accepted))


def test_a_fixed_base_wrapper_takes_the_flag_and_launches_the_same_kernels(tmp_path):
    """The template arguments are those of a floating robot, so one call is spelled the same
    on both. Without a free root or a ball joint the two conventions are the same numbers
    (the Python handles: test/python_wrappers/test_mjx_fixed_base_noop.py), so no call is
    refused and nothing in a wrapper depends on the flag."""
    header = generate(tmp_path, robot_urdf("iiwa14"), False)
    assert len(tiered(header)) > 50 and not misplaced(header) and not misforwarded(header)
    assert set(tiered(header)) <= set(flagged(header))
    forwarded = re.compile(r"\b\w+<[^;{}()]*\bMUJOCO_OUTPUT\b[^;{}()]*>\(\s*hd_data\s*,")
    for name in flagged(header):
        host = header.hosts[name]
        assert host.types["MUJOCO_OUTPUT"] == "auto" and "decltype(MUJOCO_OUTPUT), bool>" in host.body, name
        assert all(header.refusal(name, values) is None for values in header.calls(name)), name
        # Apart from the check of its type, the flag is only handed to the next wrapper.
        rest = forwarded.sub("", _ASSERT.sub("", host.body))
        assert "MUJOCO_OUTPUT" not in rest, name
        assert all(not flag for values in header.calls(name) for _, flag in header.launches(name, values)), name


def test_a_fixed_robot_with_a_ball_joint_refuses_the_flag(tmp_path):
    """The Python handles reorder its quaternion on the host. No kernel does."""
    header = generate(tmp_path, ROOT / "external/URDFParser/tests/fixtures/spherical_arm.urdf", False, algorithm_list=[
        "inverse_dynamics", "crba", "minv", "forward_dynamics", "inverse_dynamics_gradient", "forward_dynamics_gradient"])
    assert len(flagged(header)) > 15 and not misplaced(header)
    for name in flagged(header):
        for values in header.calls(name):
            assert "ball joint" in (header.refusal(name, values) or ""), name


@pytest.mark.parametrize("floats", [True, False], ids=["go2", "iiwa14"])
def test_the_batched_fk_wrapper_takes_the_flag_on_every_base(go2, tmp_path, floats):
    """ee_pose_fk_batched<T, USE_WARP, MUJOCO_OUTPUT> has no KIND and no tier. On a fixed base
    it had no flag either, so the call of a floating robot did not compile there."""
    header = go2 if floats else generate(tmp_path, robot_urdf("iiwa14"), False)
    host = header.hosts["ee_pose_fk_batched"]
    assert [p for p, _ in host.template] == ["T", "USE_WARP", "MUJOCO_OUTPUT"] and host.types["MUJOCO_OUTPUT"] == "auto"
    assert host.body.lstrip().startswith("static_assert(grid_template_argument_is<decltype(MUJOCO_OUTPUT), bool>")
    values = dict(header.bind("ee_pose_fk_batched", []), MUJOCO_OUTPUT="true")
    assert header.refusal("ee_pose_fk_batched", values) is None
    ((kernel, flag),) = set(header.launches("ee_pose_fk_batched", values))
    assert kernel.name == "ee_pose_fk_batched_kernel" and flag == floats and kernel.flag == floats
    assert header.converts(kernel) == floats and kernel.refusal is None


# ── the kernels, launched directly ───────────────────────────────────────────
# A program can launch a kernel itself. Its template order is not the wrappers':
# kernel<T, ..., RESOURCE_TIER, MUJOCO_OUTPUT>.

# The cost of an input is the same numbers in both conventions (abi_specs: no MuJoCo twin).
SAME_IN_BOTH = {"quadratic_input_cost_kernel"}
BALL_FLOATING = ["inverse_dynamics", "crba", "minv", "forward_dynamics", "inverse_dynamics_gradient", "forward_dynamics_gradient",
                 "inverse_dynamics_regressor", "forward_dynamics_parameter_gradient", "end_effector_pose_hessian"]


def flag_kernels(header):
    return [k for k in header.kernels if k.flag and k.name not in SAME_IN_BOTH]


def label(kernel):
    return f"{kernel.name}({len(kernel.parameters)})"


def silent(header):
    """The kernels that accept the flag and return the Pinocchio convention, or part of a conversion."""
    found = []
    for kernel in flag_kernels(header):
        if kernel.refusal is None:
            if not header.converts(kernel):
                found.append(label(kernel) + " ignores the flag")
            elif kernel.name.endswith("_single_timing") and header.batched(kernel).conversions - kernel.conversions:
                found.append(label(kernel) + " converts less than the batched kernel")
    return found


def test_the_kernels_of_the_menu_are_read(go2):
    assert len(go2.kernels) > 100 and len(flag_kernels(go2)) > 80
    assert sum(go2.converts(k) for k in flag_kernels(go2)) > 55


def test_a_kernel_returns_the_mujoco_convention_or_refuses_the_flag(floating):
    """The overloads without qdd, the timing kernels, and on a robot with a mimic joint the
    gradients and the second-order kernels declare the flag and never read it."""
    assert not silent(floating), "\n".join(silent(floating))


def test_a_kernel_that_converts_is_not_refused(go2):
    refused = [k for k in flag_kernels(go2) if k.refusal is not None]
    assert len(refused) > 25
    needless = [label(k) for k in refused if go2.converts(k)
                and not (k.name.endswith("_single_timing") and go2.batched(k).conversions - k.conversions)]
    assert not needless, needless
    for name, count in (("inverse_dynamics_kernel", 8), ("inverse_dynamics_gradient_kernel", 9), ("forward_dynamics_gradient_kernel", 8),
                        ("fdsva_so_kernel", 9), ("idsva_so_world_frame_kernel", 8), ("inverse_dynamics_gradient_kernel_single_timing", 9),
                        ("minv_kernel", 6), ("plant_step_hessian_kernel", 11)):
        assert go2.kernel(name, count).refusal is None, name


def test_a_kernel_refusal_names_the_kernel_and_the_launch_that_is_served(floating):
    for kernel in flag_kernels(floating):
        if kernel.refusal is not None:
            assert kernel.refusal.startswith(kernel.name + ": ") and f"Launch {kernel.name}<...> with MUJOCO_OUTPUT=false" in kernel.refusal, kernel.refusal
            # The first statement of the body, so that it is the first error of the launch.
            assert kernel.body.lstrip().startswith("static_assert(!MUJOCO_OUTPUT,"), kernel.name


def test_the_kernels_without_qdd_and_the_timing_kernels_refuse_the_flag(go2):
    for name, count in (("inverse_dynamics_kernel", 7), ("inverse_dynamics_gradient_kernel", 8), ("forward_dynamics_gradient_kernel", 10),
                        ("inverse_dynamics_kernel_single_timing", 7), ("inverse_dynamics_gradient_kernel_single_timing", 8)):
        assert "has no MuJoCo convention" in (go2.kernel(name, count).refusal or ""), name
    assert "with 8 arguments converts" in go2.kernel("inverse_dynamics_kernel", 7).refusal
    for name, count in (("crba_kernel_single_timing", 6), ("minv_kernel_single_timing", 6), ("inverse_dynamics_kernel_single_timing", 8),
                        ("end_effector_pose_hessian_kernel_single_timing", 7), ("frame_jacobian_kernel_single_timing", 7)):
        assert "this timing kernel has no MuJoCo convention" in (go2.kernel(name, count).refusal or ""), name


def test_a_robot_with_a_mimic_joint_refuses_the_flag_in_its_gradient_kernels(fr3):
    """The direct launch of the 0.7.8 review: fdsva_so_kernel<float, TIER_SHARED, true> on fr3."""
    floating = fr3
    for name, count in (("inverse_dynamics_gradient_kernel", 9), ("forward_dynamics_gradient_kernel", 8), ("fdsva_so_kernel", 9),
                        ("idsva_so_world_frame_kernel", 8)):
        assert "this kernel has no MuJoCo convention on this robot" in (floating.kernel(name, count).refusal or ""), name
    for name, count in (("inverse_dynamics_gradient_kernel_single_timing", 9), ("fdsva_so_kernel_single_timing", 9)):
        assert "this timing kernel has no MuJoCo convention" in (floating.kernel(name, count).refusal or ""), name
    assert floating.kernel("inverse_dynamics_kernel", 8).refusal is None and floating.kernel("crba_kernel", 6).refusal is None


def test_a_wrapper_that_accepts_the_flag_launches_no_kernel_that_refuses_it(floating):
    for name in flagged(floating):
        for values in floating.calls(name):
            if floating.refusal(name, values) is None:
                for kernel, flag in floating.launches(name, values):
                    assert not (flag and kernel.refusal), (name, kernel.name)


def test_the_registration_of_every_kernel_names_none_that_refuses_the_flag(floating):
    """init_grid_kernel_attrs takes the address of each MuJoCo kernel, which instantiates it."""
    registered = floating.registered("init_grid_kernel_attrs_checked")
    refused = [kernel for kernel, count in registered if floating.kernel(kernel, count).refusal is not None]
    assert not refused, refused


def test_mujoco_kernels_opt_in_to_shared_memory(go2, fr3):
    assert len(set(go2.registered("init_grid_kernel_attrs_checked"))) == 24
    assert len(set(fr3.registered("init_grid_kernel_attrs_checked"))) == 19
    # G1 needs more than 48 KiB per block. Opting in the default convention
    # does not set the attribute on the MuJoCo instantiation.
    registered = {name for name, _ in go2.registered("init_grid_kernel_attrs_checked")}
    for short in ("coriolis_matrix", "cmm_time_variation", "dccrba", "com", "ccrba", "energy",
                  "forward_dynamics_parameter_gradient", "integrator_with_gradient"):
        kernel = short + "_kernel"
        assert kernel in registered
        assert kernel in {name for name, _ in go2.registered(f"init_grid_kernel_attr_{short}_mjx_checked")}


@pytest.mark.parametrize("floats", [True, False], ids=["floating", "fixed"])
def test_every_kernel_of_a_robot_with_a_ball_joint_refuses_the_flag(tmp_path, floats):
    """A kernel reorders the quaternion of the root only, and on a fixed base nothing."""
    urdf = ROOT / "external/URDFParser/tests/fixtures/mixed_spherical_arm.urdf"
    header = generate(tmp_path, urdf, floats, algorithm_list=BALL_FLOATING)
    assert len(flag_kernels(header)) > 20
    for kernel in flag_kernels(header):
        assert "ball joint" in (kernel.refusal or ""), label(kernel)
    assert header.kernel("quadratic_input_cost_kernel", 7).refusal is None
    assert not header.registered("init_grid_kernel_attrs_checked")


def test_a_fixed_base_kernel_takes_the_flag_and_is_the_same_kernel(tmp_path):
    """Without a free root or a ball joint both conventions are the same numbers. No kernel
    refuses the flag and none compiles anything for it."""
    header = generate(tmp_path, robot_urdf("iiwa14"), False)
    assert len(flag_kernels(header)) > 60
    for kernel in flag_kernels(header):
        assert kernel.refusal is None and not header.converts(kernel), label(kernel)


def test_the_kernel_pass_reads_nothing_where_it_refuses_nothing():
    """On a fixed base without a ball joint the pass leaves the header as it is, so it must
    not be able to stop the generation of one either: text it cannot read comes back whole.
    Where it does refuse, a kernel it cannot read is an error."""
    from grid_codegen.mujoco_kernel_rules import refuse_unconverted_kernels
    unreadable = "__global__ void odd_kernel(int n) {\n}\n"
    assert refuse_unconverted_kernels(unreadable, floating_base=False, ball_joint=False) == unreadable
    for floating_base, ball_joint in ((True, False), (False, True)):
        with pytest.raises(RuntimeError, match="declaration was not recognised"):
            refuse_unconverted_kernels(unreadable, floating_base=floating_base, ball_joint=ball_joint)


def test_the_cost_of_an_input_is_the_same_kernel_in_both_conventions(go2):
    kernel = go2.kernel("quadratic_input_cost_kernel", 7)
    assert kernel.flag and kernel.refusal is None and not go2.converts(kernel)


def own_order(kernel):
    """Whether a kernel's flag and tier are not where the other kernels have them: last, the tier first."""
    names = [p for p, _ in kernel.template if p in ("RESOURCE_TIER", "MUJOCO_OUTPUT")]
    return [p for p, _ in kernel.template][-len(names):] != names or names == ["MUJOCO_OUTPUT", "RESOURCE_TIER"] or names == ["MUJOCO_OUTPUT"]


@pytest.mark.parametrize("floats", [True, False], ids=["go2", "iiwa14"])
def test_a_kernel_with_its_own_template_order_checks_the_type_of_its_flag_and_tier(go2, tmp_path, floats):
    """``momentum_cost_kernel<T, MUJOCO_OUTPUT, RESOURCE_TIER>`` and the kernels without a tier:
    as ``bool`` a tier written where the other kernels take theirs was the flag."""
    header = go2 if floats else generate(tmp_path, robot_urdf("iiwa14"), False)
    found = [k for k in header.kernels if k.flag and own_order(k)]
    assert {"momentum_cost_kernel", "quadratic_state_cost_kernel", "com_cost_kernel", "ee_pos_cost_kernel", "plant_step_kernel",
            "plant_step_gradient_kernel", "quadratic_input_cost_kernel"} <= {k.name for k in found}
    assert ("ee_pose_fk_batched_kernel" in {k.name for k in found}) == floats
    for kernel in found + [header.kernel("plant_step_hessian_kernel", 11)]:
        order = f"{kernel.name}<{', '.join(p for p, _ in kernel.template)}>"
        for parameter, kind in (("MUJOCO_OUTPUT", "bool"), ("RESOURCE_TIER", "int")):
            if parameter in kernel.types:
                assert kernel.types[parameter] == "auto", (kernel.name, parameter)
                (message,) = [m for c, m in _ASSERT.findall(kernel.body) if f"decltype({parameter}), {kind}>" in c]
                assert message.startswith(kernel.name + ": ") and order in message, message


# ── the benchmark's *_mjx rows ───────────────────────────────────────────────

def _specs():
    path = ROOT / "test/benchmarks/baselines/grid/run.py"
    spec = importlib.util.spec_from_file_location("grid_bench_run_mjx", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PER_ALGO_SPECS


SPECS = _specs()
ROWS = [(key, call) for key in SPECS if key.endswith("_mjx") for call in ("single_call", "batch_with_mem", "batch_compute_only")]


def _call(text):
    """The wrapper and the template arguments of a benchmark call."""
    name, rest = re.fullmatch(r"grid::(\w+)<(.*?)>\((.*)\)", text).group(1, 2)
    return name, [a.replace("grid::", "") for a in split(rest)]


@pytest.mark.parametrize("key,call", ROWS)
def test_a_mujoco_row_times_the_mujoco_kernel(go2, key, call):
    name, arguments = _call(SPECS[key][call])
    base = key.removesuffix("_mjx")
    assert name.removesuffix("_single_timing").removesuffix("_compute_only") == base
    values = go2.bind(name, arguments)
    assert values["MUJOCO_OUTPUT"] == "true", values
    assert go2.refusal(name, values) is None, go2.refusal(name, values)
    assert not go2.ignored(name, values)
    (kernel,) = {k.name for k, _ in go2.launches(name, values)}
    assert kernel.removesuffix("_single_timing") == base + "_kernel"


@pytest.mark.parametrize("key", sorted(k for k in SPECS if k.endswith("_mjx")))
def test_a_mujoco_row_is_given_every_input_it_reads(go2, key):
    """The benchmark's setup fills the staged inputs. A kernel must not read one it left out."""
    setup = (ROOT / "test/benchmarks/baselines/grid/timeGRiD_common.h").read_text()
    name, arguments = _call(SPECS[key]["batch_with_mem"])
    from test.mujoco_launches import live
    body = live(go2.hosts[name].body, go2.bind(name, arguments))
    read = set(re.findall(r"cudaMemcpyAsync\(hd_data->d_(\w+),hd_data->h_\1,", body))
    assert read
    for buffer in read:
        assert re.search(rf"hd_data->h_{buffer}\[[^;]*\] = ", setup), f"h_{buffer} is never filled"
        assert re.search(rf"cudaMemcpy\(hd_data->d_{buffer},hd_data->h_{buffer},", setup), f"d_{buffer} is never staged"
