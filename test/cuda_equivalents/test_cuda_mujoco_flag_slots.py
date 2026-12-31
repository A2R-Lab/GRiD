"""``wrapper<..., KIND, true>`` asks nvcc for the MuJoCo convention on every robot.

A wrapper whose kernels have no MuJoCo convention used to leave the flag out of its template.
The ``true`` of that call was then read as RESOURCE_TIER 1 and the Pinocchio convention came
back from the LITE tier with no error. test/test_mujoco_flag_forwarding.py reads the rule from the
generated text. This module compiles the calls: nothing is linked or run."""
import contextlib
import io
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from grid_codegen.nvcc_flags import CXX_STANDARD_FLAG, kernel_flags
from test.cuda_equivalents.command_cache import cached_nvcc_run
from test.cuda_equivalents.cuda_harness import _detect_cuda_arch

pytestmark = [pytest.mark.cuda_equivalence, pytest.mark.robot_smoke, pytest.mark.floating_base]
HERE = Path(__file__).parent
PROBE = HERE / "cuda_mujoco_flag_slots_probe.cu"
BALL = HERE.parents[1] / "external/URDFParser/tests/fixtures/mixed_spherical_arm.urdf"
BALL_ALGORITHMS = ["inverse_dynamics", "crba", "minv", "forward_dynamics", "inverse_dynamics_gradient", "forward_dynamics_gradient"]
FORMS = ("", "_compute_only", "_single_timing")
NO_KERNEL = "no kernel of this wrapper returns the MuJoCo convention on this robot"
BALL_JOINT = "the kernels do not reorder the quaternion of a ball joint"
FIRST, FORWARD, SECOND = ["inverse_dynamics_gradient"], ["forward_dynamics_gradient"], ["idsva_so", "fdsva_so"]
UNCONVERTED = ["f_ext_gradient", "f_ext_gradient_dq", "inverse_dynamics_regressor_gradient"]
# robot: the probes that must not compile there, with the wrappers each calls and the reason.
REFUSED = {
    "go2": {"UNCONVERTED": (UNCONVERTED, NO_KERNEL)},
    "fr3": {"FIRST_ORDER": (FIRST, NO_KERNEL), "FORWARD": (FORWARD, NO_KERNEL), "SECOND_ORDER": (SECOND, NO_KERNEL),
            "UNCONVERTED": (UNCONVERTED, NO_KERNEL)},
    "h1_2": {"FIRST_ORDER": (FIRST, NO_KERNEL), "FORWARD": (FORWARD, NO_KERNEL), "SECOND_ORDER": (SECOND, NO_KERNEL),
             "UNCONVERTED": (UNCONVERTED, NO_KERNEL)},
    "ball": {"FIRST_ORDER": (FIRST, BALL_JOINT), "FORWARD": (FORWARD, BALL_JOINT)},
    "fixed-ball": {"FIRST_ORDER": (FIRST, BALL_JOINT), "FORWARD": (FORWARD, BALL_JOINT)},
}
# robot: its description, whether its base floats, and the generator's options.
MODELS = {"ball": (BALL, True, dict(algorithm_list=BALL_ALGORITHMS)),
          # With the MuJoCo kernels switched on, which this suite's conftest switches off: the
          # header then registers them and defines init_grid_kernel_attr_<algorithm>_mjx.
          "ball-registered": (BALL, True, dict(algorithm_list=BALL_ALGORITHMS, enable_mujoco_kernels=True)),
          "fr3-registered": (robot_urdf("fr3"), True, dict(algorithm_list=BALL_ALGORITHMS, enable_mujoco_kernels=True)),
          "go2-registered": (robot_urdf("go2"), True, dict(algorithm_list=BALL_ALGORITHMS, enable_mujoco_kernels=True)),
          "fixed-ball": (BALL.with_name("spherical_arm.urdf"), False, dict(algorithm_list=BALL_ALGORITHMS)),
          "iiwa14": (robot_urdf("iiwa14"), False, {})}


@pytest.fixture(scope="module")
def header(tmp_path_factory):
    made = {}

    def make(robot):
        if robot not in made:
            made[robot] = folder = tmp_path_factory.mktemp(robot)
            urdf, floating, options = MODELS.get(robot) or (robot_urdf(robot), True, {})
            with contextlib.redirect_stdout(io.StringIO()):
                GRiDCodeGenerator(URDFParser().parse(str(urdf), floating_base=floating)).gen_all_code(
                    output_path=str(folder / "grid.cuh"), **options)
        return made[robot]
    return make


def compile_probe(folder, probes, name, standard=CXX_STANDARD_FLAG, source=PROBE):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc was not found; install CUDA Toolkit to run CUDA tests.")
    flags = [standard if flag == CXX_STANDARD_FLAG else flag for flag in kernel_flags()]
    return cached_nvcc_run([nvcc, *flags, f"-arch=sm_{_detect_cuda_arch()}", f"-I{folder}",
                            *[f"-DPROBE_{p}" for p in probes], "-c", str(source), "-o", str(folder / f"{name}.o")],
                           capture_output=True, text=True)


def instantiated(obj):
    """The demangled function templates nvcc instantiated into an object."""
    table = subprocess.run(["nm", "-C", str(obj)], capture_output=True, text=True, check=True).stdout
    return set(re.findall(r"\bvoid (grid::\w+<(?:[^<>()]|\(grid::gridDataKind\))*>)\(", table))


@pytest.mark.parametrize("robot", REFUSED)
def test_a_wrapper_without_a_mujoco_kernel_does_not_compile_with_the_flag(header, robot):
    """One error per call and form, which names the wrapper. Nothing else stops the compilation."""
    ran = compile_probe(header(robot), [f"{p}_MUJOCO" for p in REFUSED[robot]], "refused")
    log = ran.stdout + ran.stderr
    assert ran.returncode != 0, "the calls compiled"
    expected = [(name + form, why) for names, why in REFUSED[robot].values() for name in names for form in FORMS]
    for call, why in expected:
        assert re.search(rf'static assertion failed with "{call}: {why}', log), (call, log[-3000:])
    # idsva_so forwards to the wrapper of one frame, which refuses the flag in its own name.
    # A wrapper that hands the flag to its kernel gets that kernel's refusal as well.
    refusals = re.findall(rf'error: static assertion failed with "(\w+): (?:{NO_KERNEL}|{BALL_JOINT})', log)
    below = {"idsva_so_world_frame", "idsva_so_world_frame_compute_only"} | {
        f"{name}_kernel{timing}" for names, _ in REFUSED[robot].values() for name in names for timing in ("", "_single_timing")}
    assert set(refusals) - {call for call, _ in expected} <= below, refusals
    assert re.search(rf"^{len(refusals)} errors detected", log, re.M), log[-3000:]


def test_go2_compiles_the_same_calls_to_the_mujoco_kernels(header):
    """The positive control: where the kernels convert, the last ``true`` is MUJOCO_OUTPUT and
    the tier keeps its default."""
    folder = header("go2")
    ran = compile_probe(folder, ["FIRST_ORDER_MUJOCO", "FORWARD_MUJOCO", "SECOND_ORDER_MUJOCO"], "accepted")
    assert ran.returncode == 0, (ran.stdout + ran.stderr)[-3000:]
    found = instantiated(folder / "accepted.o")
    for form in FORMS:
        assert f"grid::inverse_dynamics_gradient{form}<float, true, false, (grid::gridDataKind)0, true, 0>" in found, sorted(found)
        assert f"grid::forward_dynamics_gradient{form}<float, false, (grid::gridDataKind)0, true, 0>" in found, sorted(found)
        for name in SECOND:
            assert f"grid::{name}{form}<float, (grid::gridDataKind)0, true, 0>" in found, sorted(found)
    for kernel in ("inverse_dynamics_gradient_kernel", "inverse_dynamics_gradient_kernel_single_timing",
                   "forward_dynamics_gradient_kernel", "forward_dynamics_gradient_kernel_single_timing",
                   "idsva_so_world_frame_kernel", "idsva_so_world_frame_kernel_single_timing", "fdsva_so_kernel", "fdsva_so_kernel_single_timing"):
        assert f"grid::{kernel}<float, 0, true>" in found, (kernel, sorted(found))
    # The defect instantiated the LITE tier (1) without the flag. A wrapper's untaken branch
    # still instantiates its Pinocchio kernel, at this tier.
    assert not [f for f in found if re.search(r"_kernel(_single_timing)?<float, [12]\b", f)], sorted(found)


# The wrappers also build as C++20, the standard a recent PyTorch requires of the bindings.
STANDARDS = [CXX_STANDARD_FLAG, "-std=c++20"]
ID = "grid::inverse_dynamics{}<float, {}, false, (grid::gridDataKind)0, {}>"


@pytest.mark.parametrize("robot", ["go2", "iiwa14"])
@pytest.mark.parametrize("standard", STANDARDS)
def test_a_tier_after_the_flag_selects_that_tier(header, standard, robot):
    """As an integer, as a named constant, as a launch profile's constant, by default, and
    through the address of the wrapper. The same source for a floating and a fixed base."""
    folder = header(robot)
    ran = compile_probe(folder, ["TIERS"], "tiers" + standard[-2:], standard)
    assert ran.returncode == 0, (ran.stdout + ran.stderr)[-3000:]
    found = instantiated(folder / f"tiers{standard[-2:]}.o")
    wanted = [ID.format(form, "true", "false, 1") for form in FORMS]
    wanted += [ID.format("", "true", "true, 2"), ID.format("", "false", "false, 0"), ID.format("", "true", "true, 0"),
               ID.format("", "false", "false, 2")]
    assert not set(wanted) - found, (sorted(set(wanted) - found), sorted(found))
    profile = [f for f in found if re.fullmatch(re.escape(ID.format("_compute_only", "true", "true, N")).replace("N", "[012]"), f)]
    assert len(profile) == 1, sorted(found)
    hosts = {f for f in found if "gridDataKind" in f}
    assert len(hosts) == len(wanted) + 1, sorted(hosts)
    # Each instantiation launches the kernel of its own tier and convention.
    if robot == "go2":
        for tier, flag in ((1, "false"), (2, "true"), (0, "false"), (0, "true"), (2, "false")):
            assert f"grid::inverse_dynamics_kernel<float, {tier}, {flag}>" in found, (tier, flag, sorted(found))
    else:
        # On a fixed base both conventions are the same numbers and the same kernel.
        kernels = {f for f in found if "_kernel" in f}
        assert kernels and not [k for k in kernels if "true" in k], sorted(kernels)
        for tier in (0, 1, 2):
            assert f"grid::inverse_dynamics_kernel<float, {tier}, false>" in kernels, (tier, sorted(kernels))


@pytest.mark.parametrize("robot", ["go2", "iiwa14"])
@pytest.mark.parametrize("standard", STANDARDS)
def test_an_argument_of_the_wrong_type_does_not_compile(header, standard, robot):
    """An integer is not a flag and a Boolean is not a tier. As ``bool`` and ``int`` parameters
    each took the other: ``wrapper<..., KIND, 1>`` was the MuJoCo convention at the default tier.
    On a fixed base ``wrapper<..., KIND, tier>`` was the order before 0.7.8."""
    ran = compile_probe(header(robot), ["WRONG_KIND"], "wrong", standard)
    log = ran.stdout + ran.stderr
    assert ran.returncode != 0, "the calls compiled"
    flag = "MUJOCO_OUTPUT takes true or false, and was given a value of another type"
    tier = "RESOURCE_TIER takes an int \\(TIER_SHARED, TIER_LITE or TIER_MINIMAL\\), and was given a value of another type"
    for call, why in (("inverse_dynamics", flag), ("inverse_dynamics_compute_only", flag), ("f_ext_gradient", flag),
                      ("idsva_so_single_timing", flag), ("forward_dynamics_gradient", tier), ("fdsva_so_compute_only", tier)):
        assert re.search(rf'static assertion failed with "{call}: {why}\. The template arguments are {call}<T, ', log), (call, log[-3000:])
    # Only the slot that got the wrong type complains.
    assert len(re.findall(r'static assertion failed with "\w+: MUJOCO_OUTPUT takes', log)) == 4, log[-3000:]
    assert len(re.findall(r'static assertion failed with "\w+: RESOURCE_TIER takes', log)) == 2, log[-3000:]


# ── kernels launched directly ────────────────────────────────────────────────
# A program can launch a kernel itself, as kernel<T, RESOURCE_TIER, MUJOCO_OUTPUT>. Where the
# kernel has no conversion the flag used to compile and return the Pinocchio convention.
KERNEL_PROBE = HERE / "cuda_mujoco_kernel_flag_probe.cu"
NO_CONVENTION = "this kernel has no MuJoCo convention on this robot: MUJOCO_OUTPUT=true would return the Pinocchio convention"
NO_TIMING = "this timing kernel has no MuJoCo convention: MUJOCO_OUTPUT=true would return the Pinocchio convention"
VALUES = ["inverse_dynamics_kernel", "crba_kernel", "minv_kernel", "forward_dynamics_kernel"]
GRADIENTS = ["inverse_dynamics_gradient_kernel", "forward_dynamics_gradient_kernel"]
SECOND_ORDER = ["fdsva_so_kernel", "idsva_so_world_frame_kernel"]
WITHOUT_QDD = ["inverse_dynamics_kernel", "inverse_dynamics_gradient_kernel", "forward_dynamics_gradient_kernel"]
TIMED = [name + "_single_timing" for name in VALUES]


def both(names):
    return names + [name + "_single_timing" for name in names]


def _plain(names, timing):
    return {name: NO_TIMING if name.endswith("_single_timing") else timing for name in names}


# robot: probe: the kernels that must not compile there and each one's reason.
KERNELS_REFUSED = {
    "go2": {"KERNEL_WITHOUT_QDD": _plain(WITHOUT_QDD, NO_CONVENTION), "KERNEL_TIMING": _plain(TIMED, NO_TIMING)},
    "fr3": {"KERNEL_GRADIENTS": _plain(both(GRADIENTS), NO_CONVENTION), "KERNEL_SECOND_ORDER": _plain(both(SECOND_ORDER), NO_CONVENTION),
            "KERNEL_WITHOUT_QDD": _plain(WITHOUT_QDD, NO_CONVENTION), "KERNEL_TIMING": _plain(TIMED, NO_TIMING)},
    # Asking by name for the registration of a MuJoCo kernel the robot does not have.
    "fr3-registered": {"REGISTER_GRADIENT_MUJOCO": _plain(GRADIENTS[:1], NO_CONVENTION)},
    "ball-registered": {"REGISTER_GRADIENT_MUJOCO": dict.fromkeys(GRADIENTS[:1], BALL_JOINT)},
    "h1_2": {"KERNEL_GRADIENTS": _plain(both(GRADIENTS), NO_CONVENTION), "KERNEL_SECOND_ORDER": _plain(both(SECOND_ORDER), NO_CONVENTION)},
    "ball": {"KERNEL_VALUES": dict.fromkeys(VALUES, BALL_JOINT), "KERNEL_GRADIENTS": dict.fromkeys(both(GRADIENTS), BALL_JOINT),
             "KERNEL_WITHOUT_QDD": dict.fromkeys(WITHOUT_QDD, BALL_JOINT), "KERNEL_TIMING": dict.fromkeys(TIMED, BALL_JOINT)},
    "fixed-ball": {"KERNEL_VALUES": dict.fromkeys(VALUES, BALL_JOINT), "KERNEL_GRADIENTS": dict.fromkeys(both(GRADIENTS), BALL_JOINT),
                   "KERNEL_WITHOUT_QDD": dict.fromkeys(WITHOUT_QDD, BALL_JOINT), "KERNEL_TIMING": dict.fromkeys(TIMED, BALL_JOINT)},
}
# robot: the probes that compile there, and the kernels each instantiates with the flag. This
# go2 header has the MuJoCo kernels switched off (conftest): nothing registers them, and a
# program that launches one itself still gets the kernel that converts.
KERNELS_SERVED = {
    "go2": {"KERNEL_VALUES": VALUES, "KERNEL_GRADIENTS": both(GRADIENTS), "KERNEL_SECOND_ORDER": both(SECOND_ORDER),
            "KERNEL_INPUT_COST": []},
    "fr3": {"KERNEL_VALUES": VALUES, "KERNEL_INPUT_COST": []},
    # On a fixed base the flag is accepted and changes nothing.
    "iiwa14": {"KERNEL_VALUES": VALUES, "KERNEL_GRADIENTS": both(GRADIENTS), "KERNEL_WITHOUT_QDD": WITHOUT_QDD, "KERNEL_TIMING": TIMED,
               "KERNEL_INPUT_COST": []},
}


@pytest.mark.parametrize("robot,probe", [(robot, probe) for robot, probes in KERNELS_REFUSED.items() for probe in probes])
def test_a_kernel_without_a_conversion_does_not_compile_with_the_flag(header, robot, probe):
    """One error per kernel, which names it. Nothing else stops the compilation."""
    expected = KERNELS_REFUSED[robot][probe]
    ran = compile_probe(header(robot), [probe], "kernel_refused_" + probe.lower(), source=KERNEL_PROBE)
    log = ran.stdout + ran.stderr
    assert ran.returncode != 0, "the launches compiled"
    refusals = re.findall(r'error: static assertion failed with "(\w+): ([^"]*)"', log)
    assert sorted(name for name, _ in refusals) == sorted(expected), (refusals, log[-3000:])
    for name, message in refusals:
        assert message.startswith(expected[name]) and f"Launch {name}<...> with MUJOCO_OUTPUT=false" in message, message
    assert re.search(rf"^{len(expected)} errors? detected", log, re.M), log[-3000:]


@pytest.mark.parametrize("robot", KERNELS_SERVED)
def test_a_kernel_that_is_served_compiles_with_the_flag(header, robot):
    folder = header(robot)
    ran = compile_probe(folder, list(KERNELS_SERVED[robot]), "kernel_served", source=KERNEL_PROBE)
    assert ran.returncode == 0, (ran.stdout + ran.stderr)[-3000:]
    table = subprocess.run(["nm", "-C", str(folder / "kernel_served.o")], capture_output=True, text=True, check=True).stdout
    for kernel in {k for kernels in KERNELS_SERVED[robot].values() for k in kernels}:
        assert f"void grid::{kernel}<float, 0, true>(" in table, kernel
    assert "void grid_plant::quadratic_input_cost_kernel<float, true>(" in table


def test_a_kernel_without_the_parameter_takes_no_third_argument(header):
    """The kernels that never convert are kernel<T, RESOURCE_TIER>: the flag has no place."""
    ran = compile_probe(header("go2"), ["KERNEL_WITHOUT_THE_PARAMETER"], "kernel_no_flag", source=KERNEL_PROBE)
    assert ran.returncode != 0 and "f_ext_gradient_kernel" in ran.stdout + ran.stderr, (ran.stdout + ran.stderr)[-2000:]


@pytest.mark.parametrize("robot", ["go2-registered", "fr3-registered", "ball-registered"])
def test_registering_every_kernel_compiles(header, robot):
    """init_grid_kernel_attrs takes the address of every kernel, which instantiates it: of the
    MuJoCo kernels, those that convert on this robot and no other."""
    folder = header(robot)
    ran = compile_probe(folder, ["REGISTER_EVERY_KERNEL"], "register", source=KERNEL_PROBE)
    assert ran.returncode == 0, (ran.stdout + ran.stderr)[-3000:]
    table = subprocess.run(["nm", "-C", str(folder / "register.o")], capture_output=True, text=True, check=True).stdout
    found = set(re.findall(r"\bvoid grid::(\w+)<float, 0, true>\(", table))
    wanted = {"go2-registered": set(VALUES + GRADIENTS), "fr3-registered": set(VALUES), "ball-registered": set()}[robot]
    assert found == wanted, sorted(found)


# ── kernels with a template order of their own ───────────────────────────────
# grid_plant's kernels are <T, [EE | IT], MUJOCO_OUTPUT>, momentum_cost_kernel is
# <T, MUJOCO_OUTPUT, RESOURCE_TIER> and plant_step_hessian_kernel <T, IT, RESOURCE_TIER, MUJOCO_OUTPUT>.
# ee_pose_fk_batched_kernel is <T, USE_WARP, MUJOCO_OUTPUT> on a floating base.
WRONG_FLAG = "MUJOCO_OUTPUT takes true or false, and was given a value of another type"
WRONG_TIER = "RESOURCE_TIER takes an int \\(TIER_SHARED, TIER_LITE or TIER_MINIMAL\\), and was given a value of another type"
OWN_ORDER = {"momentum_cost_kernel": "T, MUJOCO_OUTPUT, RESOURCE_TIER", "quadratic_state_cost_kernel": "T, MUJOCO_OUTPUT",
             "quadratic_input_cost_kernel": "T, MUJOCO_OUTPUT", "com_cost_kernel": "T, MUJOCO_OUTPUT",
             "ee_pos_cost_kernel": "T, EE, MUJOCO_OUTPUT", "plant_step_kernel": "T, IT, MUJOCO_OUTPUT",
             "plant_step_gradient_kernel": "T, IT, MUJOCO_OUTPUT", "plant_step_hessian_kernel": "T, IT, RESOURCE_TIER, MUJOCO_OUTPUT",
             "ee_pose_fk_batched_kernel": "T, USE_WARP, MUJOCO_OUTPUT"}


@pytest.mark.parametrize("robot", ["go2", "iiwa14"])
def test_a_tier_where_a_kernel_takes_the_flag_does_not_compile(header, robot):
    """``momentum_cost_kernel<T, grid::TIER_LITE>`` was the MuJoCo convention at the default tier."""
    probes = ["OWN_ORDER_TIER_AS_FLAG"] + (["OWN_ORDER_TIER_AS_FLAG_FLOATING"] if robot == "go2" else [])
    ran = compile_probe(header(robot), probes, "own_order_flag", source=KERNEL_PROBE)
    log = ran.stdout + ran.stderr
    assert ran.returncode != 0, "the launches compiled"
    wanted = sorted(set(OWN_ORDER) - ({"ee_pose_fk_batched_kernel"} if robot == "iiwa14" else set()))
    assert sorted(re.findall(rf'static assertion failed with "(\w+): {WRONG_FLAG}', log)) == wanted, log[-3000:]
    for kernel in wanted:
        assert f"{kernel}: {WRONG_FLAG.replace(chr(92), '')}. The template arguments are {kernel}<{OWN_ORDER[kernel]}>." in log, kernel
    assert re.search(rf"^{len(wanted)} errors detected", log, re.M), log[-3000:]


@pytest.mark.parametrize("robot", ["go2", "iiwa14"])
def test_a_boolean_where_a_kernel_takes_the_tier_does_not_compile(header, robot):
    ran = compile_probe(header(robot), ["OWN_ORDER_FLAG_AS_TIER"], "own_order_tier", source=KERNEL_PROBE)
    log = ran.stdout + ran.stderr
    assert ran.returncode != 0, "the launches compiled"
    assert sorted(re.findall(rf'static assertion failed with "(\w+): {WRONG_TIER}', log)) == ["momentum_cost_kernel", "plant_step_hessian_kernel"], log[-3000:]
    assert re.search(r"^2 errors detected", log, re.M), log[-3000:]


@pytest.mark.parametrize("robot", ["go2", "iiwa14"])
def test_a_kernel_with_its_own_order_compiles_as_declared(header, robot):
    folder = header(robot)
    ran = compile_probe(folder, ["OWN_ORDER_AS_DECLARED"], "own_order", source=KERNEL_PROBE)
    assert ran.returncode == 0, (ran.stdout + ran.stderr)[-3000:]
    table = subprocess.run(["nm", "-C", str(folder / "own_order.o")], capture_output=True, text=True, check=True).stdout
    found = set(re.findall(r"\bvoid (grid_plant::\w+<[^()]*(?:\(grid::IntegratorType\)\d)?[^()]*>)\(", table))
    for wanted in ("grid_plant::momentum_cost_kernel<float, false, 0>", "grid_plant::momentum_cost_kernel<float, true, 1>",
                   "grid_plant::quadratic_state_cost_kernel<float, true>", "grid_plant::com_cost_kernel<float, true>",
                   "grid_plant::ee_pos_cost_kernel<float, 0, true>", "grid_plant::plant_step_kernel<float, (grid::IntegratorType)0, true>",
                   "grid_plant::plant_step_hessian_kernel<float, (grid::IntegratorType)0, 0, false>"):
        assert wanted in found, (wanted, sorted(found))
    # The launch profile's tier is one of the three, with the flag still false.
    assert [f for f in found if re.fullmatch(r"grid_plant::momentum_cost_kernel<float, false, [012]>", f)], sorted(found)


@pytest.mark.parametrize("robot", ["go2", "iiwa14"])
def test_the_batched_fk_wrapper_is_called_the_same_on_every_base(header, robot):
    """ee_pose_fk_batched<T, USE_WARP, MUJOCO_OUTPUT>. On a fixed base the flag changes nothing
    and the kernel, which has no such parameter there, is the same."""
    folder = header(robot)
    ran = compile_probe(folder, ["BATCHED_FK_WRAPPER"], "fk", source=KERNEL_PROBE)
    assert ran.returncode == 0, (ran.stdout + ran.stderr)[-3000:]
    table = subprocess.run(["nm", "-C", str(folder / "fk.o")], capture_output=True, text=True, check=True).stdout
    kernels = set(re.findall(r"\bvoid grid::(ee_pose_fk_batched_kernel<[^()]*>)\(", table))
    wanted = {"ee_pose_fk_batched_kernel<float, false, true>", "ee_pose_fk_batched_kernel<float, false, false>"} if robot == "go2" else {
        "ee_pose_fk_batched_kernel<float, false>"}
    assert kernels == wanted, sorted(kernels)
    ran = compile_probe(folder, ["BATCHED_FK_WRAPPER_TIER"], "fk_tier", source=KERNEL_PROBE)
    log = ran.stdout + ran.stderr
    assert ran.returncode != 0, "the call compiled"
    assert f'"ee_pose_fk_batched: {WRONG_FLAG.replace(chr(92), "")}. The template arguments are ee_pose_fk_batched<T, USE_WARP, MUJOCO_OUTPUT>."' in log, log[-3000:]
