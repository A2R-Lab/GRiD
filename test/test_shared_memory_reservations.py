"""Every kernel launch reserves the shared memory its kernel lays out.

``grid_codegen.shared_memory_rules`` reads the generated header and the bindings' wrapper source
and compares, for every launch and every template argument list, the bytes the launch reserves
with the bytes the kernel and the device functions it calls carve from the dynamic block. No
compiler and no GPU. The first part pins the reader on small hand-written programs; the second
runs it over the robots, both bases and both precisions, as ``register_robot`` generates them.
"""
import functools
import re
from pathlib import Path

import pytest

from grid_codegen import shared_memory_rules as rules
from grid_codegen.shared_memory_rules import ReservationError

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "bindings" / "grid_rbd"


# ---------------------------------------------------------------------------------------------
# the reader, on programs small enough to check by hand
# ---------------------------------------------------------------------------------------------

def carve(t_count, int_count=3, base=None, tiered=None):
    """The statements gen_declare_shared_arena writes for ``t_count`` scalars and ``int_count`` ints."""
    lines = ["extern __shared__ __align__(16) unsigned char s_arena[];" if base is None
             else f"unsigned char *s_arena = reinterpret_cast<unsigned char *>({base});",
             "size_t s_arena_offset = 0;",
             "s_arena_offset = grid_align_up(s_arena_offset, alignof(T));",
             "T *s_a = grid_arena_ptr<T>(s_arena, s_arena_offset);",
             f"s_arena_offset += sizeof(T) * static_cast<size_t>({t_count});"]
    if tiered is not None:
        lines += ["T *s_temp;", "if constexpr (RESOURCE_TIER == TIER_SHARED) {",
                  "s_arena_offset = grid_align_up(s_arena_offset, alignof(T));",
                  "s_temp = grid_arena_ptr<T>(s_arena, s_arena_offset);",
                  f"s_arena_offset += sizeof(T) * static_cast<size_t>({tiered});", "}",
                  "else {", "s_temp = d_workspace;", "}"]
    lines += ["s_arena_offset = grid_align_up(s_arena_offset, alignof(int));",
              "int *s_topology = grid_arena_ptr<int>(s_arena, s_arena_offset);",
              f"s_arena_offset += sizeof(int) * static_cast<size_t>({int_count});",
              "(void)s_arena_offset;"]
    return "\n        ".join(lines)


PRELUDE = """
namespace grid {
    constexpr int TIER_SHARED = 0;
    constexpr int TIER_LITE = 1;
    constexpr int TIER_MINIMAL = 2;
    template <typename T, int TIER = TIER_SHARED> __host__ __device__ constexpr size_t K_BYTES() {
        return (TIER == TIER_SHARED) ? grid_shared_arena_bytes<T>(100, 3) : grid_shared_arena_bytes<T>(40, 3);
    }
    template <typename T> __host__ __device__ constexpr size_t SMALL_BYTES() { return grid_shared_arena_bytes<T>(40, 3); }
"""


def program(body):
    return PRELUDE + body + "\n}\n"


def bytes_(scalar, t_count, int_count=3):
    """Unpadded end of a carve, as the reader reports it."""
    return {"float": 4, "double": 8}[scalar] * t_count + 4 * int_count


def rows_of(text, kernel):
    report = rules.analyse(rules.Header(text))
    assert report.problems == []
    return {(row["scalar"], row["tier"]): row for row in report.rows if row["kernel"].endswith(kernel)}


TIERED_KERNEL = """
    template <typename T, int RESOURCE_TIER = TIER_SHARED>
    __global__
    void k_kernel(T *d_out, T *d_workspace) {
        %s
    }
    template <typename T, auto RESOURCE_TIER = int(TIER_SHARED)>
    __host__
    void k(T *d_out, T *d_workspace) {
        k_kernel<T, RESOURCE_TIER><<<1, 32, K_BYTES<T, RESOURCE_TIER>()>>>(d_out, d_workspace);
    }
""" % carve(40, tiered=60)


def test_a_kernel_is_read_per_tier_and_precision():
    rows = rows_of(program(TIERED_KERNEL), "k_kernel")
    assert set(rows) == {(s, t) for s in ("float", "double") for t in ("shared", "lite", "minimal")}
    for (scalar, tier), row in rows.items():
        assert row["needed"] == bytes_(scalar, 100 if tier == "shared" else 40)
        assert not row["opts_in"]  # A bare launch does not raise the default shared-memory limit.
        assert row["reserved"] >= row["needed"] and row["reserved"] - row["needed"] < 16 and row["short"] == 0


DEVICE_OWNS_THE_ARENA = """
    template <typename T>
    __device__
    void step_device(T *s_out) {
        %s
    }
    template <typename T>
    __device__
    void step(T *s_out) {
        step_device<T>(s_out);
    }
    template <typename T>
    __global__
    void step_kernel(T *d_out) {
        step<T>(d_out);
    }
    template <typename T>
    __host__
    void launch_step(T *d_out) {
        const size_t smem = %s;
        step_kernel<T><<<1, 32, smem>>>(d_out);
    }
"""


def test_overloaded_kernel_reserves_the_largest_layout():
    text = program("""
    template <typename T>
    __global__
    void k_kernel(T *a) { %s }
    template <typename T>
    __global__
    void k_kernel(T *a, T *b) { %s }
    """ % (carve(40), carve(100)))
    needs = rules.kernel_needs(rules.Header(text))["k_kernel"][2]
    assert needs == {(t,): bytes_(t, 100) for t in ("float", "double")}


def test_the_arena_of_a_called_device_function_is_charged_to_the_kernel():
    """The plant_step defect: the kernel carves nothing, the device function two calls down does."""
    text = program(DEVICE_OWNS_THE_ARENA % (carve(100), "SMALL_BYTES<T>()"))
    for scalar in ("float", "double"):
        row = rows_of(text, "step_kernel")[(scalar, None)]
        assert row["needed"] == bytes_(scalar, 100) and row["needed_by"] == "grid::step_device"
        assert row["reserved"] == rules.Header(text)._eval("SMALL_BYTES<T>()", {"T": scalar})
        assert row["short"] == row["needed"] - row["reserved"] > 0
        assert row["reserved_expression"] == "SMALL_BYTES<T>()"
    with pytest.raises(ReservationError, match=r"step_kernel<T=float> launched at grid.cuh:\d+ reserves 176 bytes "
                                               r"\(SMALL_BYTES<T>\(\)\) and lays out 412 \(in grid::step_device\): 236 bytes short"):
        rules.check_shared_memory_reservations(text)
    rules.check_shared_memory_reservations(program(DEVICE_OWNS_THE_ARENA % (carve(100), "K_BYTES<T>()")))


CALLER_SCRATCH = """
    template <typename T>
    __device__
    void cost(T *s_out, T *s_scratch) {
        %s
    }
    template <typename T>
    __device__
    void cost_gradient(T *s_out, T *s_scratch) {
        %s
    }
    template <typename T>
    __global__
    void cost_kernel(T *d_out) {
        extern __shared__ __align__(16) T s_cost_arena[];
        cost<T>(d_out, s_cost_arena);
        cost_gradient<T>(d_out, s_cost_arena);
    }
    template <typename T>
    __host__
    void launch_cost(T *d_out) {
        cost_kernel<T><<<1, 32, %s>>>(d_out);
    }
"""


def test_a_function_that_carves_its_callers_arena_is_charged_to_the_kernel():
    """The com_cost defect: the cost functions lay their scratch out from the pointer they are given."""
    short = program(CALLER_SCRATCH % (carve(30, base="s_scratch"), carve(100, base="s_scratch"), "SMALL_BYTES<T>()"))
    row = rows_of(short, "cost_kernel")[("double", None)]
    assert (row["needed"], row["needed_by"], row["short"] > 0) == (bytes_("double", 100), "grid::cost_gradient", True)
    covered = program(CALLER_SCRATCH % (carve(30, base="s_scratch"), carve(100, base="s_scratch"), "K_BYTES<T>()"))
    assert all(row["short"] == 0 for row in rows_of(covered, "cost_kernel").values())


SLOT = """
    template <typename T>
    __device__
    void inner(T *s_scratch) {
        %s
    }
    template <typename T>
    __global__
    void slot_kernel(T *d_out) {
        %s
        inner<T>(s_a);
    }
    template <typename T>
    __host__
    void launch_slot(T *d_out) {
        slot_kernel<T><<<1, 32, K_BYTES<T>()>>>(d_out);
    }
"""


def test_a_carve_larger_than_the_slot_it_is_given_is_found():
    report = rules.analyse(rules.Header(program(SLOT % (carve(60, base="s_scratch"), carve(50)))))
    assert ("grid::slot_kernel", "s_a", 200, bytes_("float", 60), "grid::inner") in report.overflows()
    with pytest.raises(ReservationError, match="grid::inner carves 252 bytes from the 200-byte buffer 's_a' of grid::slot_kernel"):
        rules.check_shared_memory_reservations(program(SLOT % (carve(60, base="s_scratch"), carve(50))))
    assert rules.analyse(rules.Header(program(SLOT % (carve(40, 3, base="s_scratch"), carve(50))))).overflows() == []


@pytest.mark.parametrize("statement, message", [
    ("s_arena_offset += sizeof(T) * static_cast<size_t>(UNKNOWN_SLOT);", "cannot evaluate"),
    ("s_arena_offset = s_arena_offset * 2;", "a carve statement this check does not read"),
    ("__shared__ T s_a[4], s_b[UNKNOWN];", "cannot evaluate"),
])
def test_what_cannot_be_read_is_refused(statement, message):
    text = program(TIERED_KERNEL.replace("(void)s_arena_offset;", statement + "\n        (void)s_arena_offset;"))
    assert any(message in problem for problem in rules.analyse(rules.Header(text)).problems)
    with pytest.raises(ReservationError, match=message):
        rules.check_shared_memory_reservations(text)


def test_a_condition_that_guards_shared_memory_must_be_decidable():
    text = program(TIERED_KERNEL.replace("if constexpr (RESOURCE_TIER == TIER_SHARED)", "if constexpr (some_trait<T>::value)"))
    with pytest.raises(ReservationError, match=r"cannot decide 'if constexpr \(some_trait<T>::value\)', which guards shared memory"):
        rules.check_shared_memory_reservations(text)


def test_an_instantiation_a_static_assert_refuses_is_not_a_launch():
    refused = TIERED_KERNEL.replace("void k_kernel(T *d_out, T *d_workspace) {",
                                    'void k_kernel(T *d_out, T *d_workspace) {\n        static_assert(RESOURCE_TIER != TIER_MINIMAL, "no minimal tier");')
    rows = rows_of(program(refused), "k_kernel")
    assert {tier for _, tier in rows} == {"shared", "lite"}


def test_a_launch_that_no_instantiation_reaches_must_be_explained():
    dead = TIERED_KERNEL.replace("k_kernel<T, RESOURCE_TIER><<<", "if constexpr (false) k_kernel<T, RESOURCE_TIER><<<")
    report = rules.analyse(rules.Header(program(dead)))
    assert any("was not read: no instantiation of its function reaches it" in problem for problem in report.problems)


def test_the_layout_assertion_of_the_generator_is_checked():
    wrong = TIERED_KERNEL.replace("(void)s_arena_offset;",
                                  "#ifdef GRID_CUDA_DEBUG_LAYOUT\n        s_arena_offset = grid_align_up(s_arena_offset, 16);\n"
                                  "        assert(s_arena_offset == grid_shared_arena_bytes<T>(41, 3));\n        #endif\n        (void)s_arena_offset;")
    with pytest.raises(ReservationError, match="the layout assertion .* does not hold"):
        rules.check_shared_memory_reservations(program(wrong))


# ---------------------------------------------------------------------------------------------
# the constants and the assertions the generator adds
# ---------------------------------------------------------------------------------------------

def test_the_header_gets_each_kernels_need_and_an_assertion_at_every_launch():
    text = program(TIERED_KERNEL + DEVICE_OWNS_THE_ARENA % (carve(100), "K_BYTES<T>()"))
    guarded = rules.guard_header(text)
    assert guarded.count("static_assert(") == text.count("<<<") == 2
    assert ("static_assert(K_BYTES<T, RESOURCE_TIER>() >= grid::shared_memory_need::k_kernel<T, RESOURCE_TIER>(), "
            '"k_kernel: the launch reserves less shared memory than the kernel lays out");') in guarded
    header = rules.Header(guarded)
    for scalar in ("float", "double"):
        for tier in (0, 1, 2):
            assert header._eval("shared_memory_need::k_kernel<T, TIER>()", {"T": scalar, "TIER": tier}) \
                == bytes_(scalar, 100 if tier == 0 else 40)
        assert header._eval("shared_memory_need::step_kernel<T>()", {"T": scalar}) == bytes_(scalar, 100)
    # the constants stand before the first kernel, and the guarded text passes the full check
    assert guarded.index("namespace shared_memory_need") < guarded.index("void step_device")
    rules.check_shared_memory_reservations(guarded)
    with pytest.raises(ReservationError, match="already holds"):
        rules.guard_header(guarded)


def test_generation_stops_on_a_short_launch_or_a_short_declared_size():
    short = program(DEVICE_OWNS_THE_ARENA % (carve(100), "SMALL_BYTES<T>()"))
    with pytest.raises(ReservationError, match="step_kernel<T=double> launched at"):
        rules.guard_header(short)
    text = program(TIERED_KERNEL)
    rules.guard_header(text, {"k_kernel": "grid::K_BYTES<T, RESOURCE_TIER>()"})
    with pytest.raises(ReservationError, match=r"k_kernel<T=float, RESOURCE_TIER=shared>: its launch size grid::SMALL_BYTES<T>\(\) "
                                               r"is 176 bytes and the kernel lays out 412: 236 bytes short"):
        rules.guard_header(text, {"k_kernel": "grid::SMALL_BYTES<T>()"})
    with pytest.raises(ReservationError, match="a launch size is declared for gone_kernel, which is no kernel of the text"):
        rules.guard_header(text, {"gone_kernel": "grid::SMALL_BYTES<T>()"})


def test_a_need_constant_that_differs_from_the_layout_is_found():
    guarded = rules.guard_header(program(TIERED_KERNEL))
    stale = guarded.replace("static_cast<size_t>(412)", "static_cast<size_t>(400)")
    assert stale != guarded
    with pytest.raises(ReservationError, match="shared_memory_need::k_kernel<T=float, RESOURCE_TIER=shared> is 400 and the kernel lays out 412"):
        rules.check_shared_memory_reservations(stale)


def test_an_assertion_of_the_text_that_does_not_hold_is_a_failure_not_a_refusal():
    guarded = rules.guard_header(program(TIERED_KERNEL))
    weak = guarded.replace("static_assert(K_BYTES<T, RESOURCE_TIER>() >=", "static_assert(SMALL_BYTES<T>() >=")
    with pytest.raises(ReservationError, match="the reservation assertion does not hold"):
        rules.check_shared_memory_reservations(weak)


LAUNCH = "k_kernel<T><<<1, 32, K_BYTES<T>()>>>(d_out, d_workspace);"


@pytest.mark.parametrize("before, placed", [
    ("        " + LAUNCH, "own line"),
    ("        if constexpr (FLAG) {" + LAUNCH + "}", "in the braces"),
    ("        else { dim3 t = clamp(threads); " + LAUNCH + " }", "after the statement"),
])
def test_the_assertion_stands_in_the_block_of_its_launch(before, placed):
    text, guarded, skipped = rules.guard_launches("    {\n" + before + "\n    }", "grid", {"k_kernel"})
    check = "static_assert(K_BYTES<T>() >= grid::shared_memory_need::k_kernel<T>(),"
    lines = text.split("\n")
    assert (guarded, skipped) == (1, [])
    if placed == "own line":
        assert lines[1].strip().startswith(check) and lines[2] == before
    else:
        assert lines[1].index(check) < lines[1].index("k_kernel<T><<<") and lines[1].count("{") == before.count("{")
    assert rules.guard_launches(text, "grid", {"k_kernel"})[0] == text      # a second pass adds nothing


def test_the_arms_of_a_run_time_if_get_their_assertions_before_the_chain():
    """Both arms are compiled, so both sizes can be checked ahead of the chain, and nothing is
    put between a launch and the error check that follows it."""
    other = LAUNCH.replace("k_kernel", "j_kernel")
    chain = ["        dim3 threads = clamp(t);", "        if (FLAG) {" + LAUNCH + "}", "        else      {" + other + "}", "        check();"]
    text, guarded, _ = rules.guard_launches("\n".join(chain), "grid", {"k_kernel", "j_kernel"})
    lines = text.split("\n")
    assert guarded == 2 and lines[0] == chain[0] and lines[3:] == chain[1:]
    assert [line.split("shared_memory_need::")[1].split("<")[0] for line in lines[1:3]] == ["k_kernel", "j_kernel"]
    assert rules.guard_launches(text, "grid", {"k_kernel", "j_kernel"})[0] == text
    # the arms of an if constexpr keep theirs: only the chosen arm is instantiated
    constexpr = "\n".join(line.replace("if (FLAG)", "if constexpr (FLAG)") for line in chain)
    kept = rules.guard_launches(constexpr, "grid", {"k_kernel", "j_kernel"})[0].split("\n")
    assert len(kept) == 4 and all("static_assert(" in line for line in kept[1:3])


@pytest.mark.parametrize("before", ["        if (flag)\n            " + LAUNCH, "        if (flag) " + LAUNCH])
def test_an_assertion_is_never_made_the_body_of_a_braceless_if(before):
    with pytest.raises(ReservationError, match="cannot place its assertion"):
        rules.guard_launches("    {\n" + before + "\n    }", "grid", {"k_kernel"})


def test_a_launch_size_in_a_local_must_be_a_constant():
    body = "    {\n        %s smem = K_BYTES<T>();\n        k_kernel<T><<<1, 32, smem>>>(d_out, d_workspace);\n    }"
    assert "static_assert(smem >= grid::shared_memory_need::k_kernel<T>()" in rules.guard_wrapper_launches(body % "const size_t")
    with pytest.raises(ReservationError, match="reserves 'smem', which is not declared 'const size_t smem"):
        rules.guard_wrapper_launches(body % "size_t")


# ---------------------------------------------------------------------------------------------
# the bindings' wrapper source
# ---------------------------------------------------------------------------------------------

def test_every_launch_of_the_wrapper_asserts_its_reservation():
    """The tool and contact wrappers check the device functions they call."""
    text = (WRAPPER / "wrapper_template.cu").read_text()
    assert rules.guard_wrapper_launches(text) == text
    code = rules.blank_comments_and_strings(text)
    launches = code.count("<<<")
    assert code.count("static_assert(") >= launches
    assert len(re.findall(r">= grid::shared_memory_need::(?:\w+_kernel\w*|GRID_RBD_\w+_KERNEL|f_ext_body(?:_runtime)?_device)<", code)) == launches


# ---------------------------------------------------------------------------------------------
# the robots, as register_robot generates them
# ---------------------------------------------------------------------------------------------

ROBOTS = ("iiwa14", "fr3", "go2", "g1", "h1_2", "h2_plus")
FULL_SHARED = {"plant_step_kernel": "grid_plant::PLANT_STEP_DYNAMIC_SHARED_MEM_BYTES<T>()",
               "ee_pos_cost_kernel": "grid_plant::EE_POS_COST_DYNAMIC_SHARED_MEM_BYTES<T>()",
               "com_cost_kernel": "grid_plant::COM_COST_DYNAMIC_SHARED_MEM_BYTES<T>()"}


@functools.lru_cache(maxsize=None)
def generated(robot, base, dtype, tmp):
    from grid_rbd import warm_robot
    from grid_rbd._compile import generate_grid_cuh
    urdf = ROOT / "grid_assets" / "robots" / f"{robot}.urdf"
    plan = warm_robot(robot, str(urdf), plan_only="options", dtype=dtype, floating_base=base == "floating", cuda_arch=120)
    header = Path(tmp) / f"{robot}-{base}-{dtype}" / "grid.cuh"
    generate_grid_cuh(urdf, plan["code_options"], header)
    return header.read_text()


def with_wrapper(header_text):
    return [("grid.cuh", header_text)] + [(name, (WRAPPER / name).read_text()) for name in ("wrapper_common.cuh", "wrapper_template.cu")]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("base", ["fixed", "floating"])
@pytest.mark.parametrize("robot", ROBOTS)
def test_every_launch_of_a_registered_robot_reserves_its_layout(robot, base, dtype, tmp_path_factory):
    text = generated(robot, base, dtype, str(tmp_path_factory.getbasetemp()))
    scalar = {"float32": "float", "float64": "double"}[dtype]
    # the header and the wrapper as one program, at the precision the handle compiles
    report = rules.check_shared_memory_reservations(None, sources=with_wrapper(text), scalar=scalar)
    assert report.short() == [] and report.overflows() == [] and report.problems == []
    # The MuJoCo specialization needs its own opt-in above CUDA's 48 KiB default.
    # Include C++-only batched kernels. Timing kernels have separate launch rules.
    if base == "floating":
        from grid_codegen.kernel_attrs import MJX_KERNEL_OVERLOADS

        large = {r["kernel"].split("::")[-1].removesuffix("_kernel") for r in report.rows
                 if r["kernel"].endswith("_kernel") and "MUJOCO_OUTPUT=true" in r["arguments"]
                 and r["reserved"] > 48 * 1024 and not r["opts_in"]}
        assert large <= MJX_KERNEL_OVERLOADS.keys(), large - MJX_KERNEL_OVERLOADS.keys()
    wrapper_sites = {row["site"] for row in report.rows if row["site"].startswith("wrapper_template.cu")}
    assert len(wrapper_sites) >= 100
    # a launch that no instantiation reaches is one a static_assert of the header refuses
    assert all("static_assert(" in refusal for _, _, refusal in report.uninstantiated)
    # the header alone, at both precisions: a C++ caller may instantiate either
    alone = rules.check_shared_memory_reservations(text, declared=FULL_SHARED)
    assert alone.short() == [] and {row["scalar"] for row in alone.rows} == {"float", "double"}
    # the three kernels without a tier reserve their layout, padded to 16 bytes and no more
    header = rules.Header(text)
    needs = rules.kernel_needs(header)
    for kernel, size in FULL_SHARED.items():
        for key, need in needs[kernel][2].items():
            reserved = header._eval(size, {"T": key[0]})
            assert 0 <= reserved - need < 16, (kernel, key, reserved, need)
    # the three surfaces of the bindings were read: C ABI, JAX and PyTorch launch the plant kernels
    step_sites = {row["site"] for row in report.rows if row["kernel"].endswith("plant_step_kernel")}
    assert len(step_sites) >= 3


@pytest.fixture
def spilled_go2(monkeypatch, tmp_path):
    """Go2 generated for 16,000 bytes of shared memory: its integrator spills at the default tier,
    as it does on the humanoids, so the tier-selected integrator arena is below integrator_device's."""
    monkeypatch.setenv("GRID_CUDA_TARGET_SHARED_MEM_BYTES", "16000")
    from grid_rbd import warm_robot
    from grid_rbd._compile import generate_grid_cuh
    urdf = ROOT / "grid_assets" / "robots" / "go2.urdf"
    plan = warm_robot("go2", str(urdf), plan_only="options", floating_base=True, cuda_arch=120)
    generate_grid_cuh(urdf, plan["code_options"], tmp_path / "grid.cuh")
    return (tmp_path / "grid.cuh").read_text()


def test_plant_step_reserves_the_device_arena_when_the_integrator_spills(spilled_go2):
    header = rules.Header(spilled_go2)
    spilled, full = (header._eval(text, {"T": "float"}) for text in
                     ("INTEGRATOR_DYNAMIC_SHARED_MEM_BYTES<T>()", "grid_plant::PLANT_STEP_DYNAMIC_SHARED_MEM_BYTES<T>()"))
    need = rules.kernel_needs(header)["plant_step_kernel"][2][("float", 0, False)]
    assert spilled < need <= full
    report = rules.check_shared_memory_reservations(None, sources=with_wrapper(spilled_go2), scalar="float")
    assert {row["reserved"] for row in report.rows if row["kernel"].endswith("plant_step_kernel")} == {full}


def test_the_old_launch_size_of_plant_step_is_caught(spilled_go2):
    """Restore the defect in the wrapper: the launches reserve the integrator kernel's arena again."""
    sources = with_wrapper(spilled_go2)
    wrapper = sources[2][1]
    old = wrapper.replace("grid_plant::PLANT_STEP_DYNAMIC_SHARED_MEM_BYTES<T>()", "grid::INTEGRATOR_DYNAMIC_SHARED_MEM_BYTES<T>()")
    assert old.count("grid::INTEGRATOR_DYNAMIC_SHARED_MEM_BYTES<T>()") == wrapper.count("grid_plant::PLANT_STEP_DYNAMIC_SHARED_MEM_BYTES<T>()") + \
        wrapper.count("grid::INTEGRATOR_DYNAMIC_SHARED_MEM_BYTES<T>()") and old != wrapper
    with pytest.raises(ReservationError, match="the reservation assertion does not hold") as caught:
        rules.check_shared_memory_reservations(None, sources=sources[:2] + [("wrapper_template.cu", old)], scalar="float")
    assert "plant_step_kernel" in str(caught.value)
    # and without the assertions, as the wrapper stood before: the launch itself is reported short
    bare = "\n".join(line for line in old.split("\n") if "shared_memory_need::" not in line)
    with pytest.raises(ReservationError, match=r"grid_plant::plant_step_kernel<.*> launched at wrapper_template.cu:\d+ reserves \d+ bytes "
                                               r"\(grid::INTEGRATOR_DYNAMIC_SHARED_MEM_BYTES<T>\(\)\) and lays out \d+ \(in grid::integrator_device\)"):
        rules.check_shared_memory_reservations(None, sources=sources[:2] + [("wrapper_template.cu", bare)], scalar="float")
    # the generator refuses the old size for the kernel as well
    with pytest.raises(ReservationError, match="plant_step_kernel<.*>: its launch size grid::INTEGRATOR_DYNAMIC_SHARED_MEM_BYTES<T>"):
        rules.check_shared_memory_reservations(spilled_go2, declared={"plant_step_kernel": "grid::INTEGRATOR_DYNAMIC_SHARED_MEM_BYTES<T>()"})


def test_force_map_launches_are_checked_in_the_finished_header(tmp_path):
    from grid_rbd import warm_robot
    from grid_rbd._compile import generate_grid_cuh
    urdf = ROOT / "grid_assets/robots/iiwa14.urdf"
    options = warm_robot("iiwa14", str(urdf), plan_only="options", cuda_arch=120,
                         dtype="float64", enable_tool=True, contact_frames=["iiwa_joint_ee"])["code_options"]
    header = tmp_path / "grid.cuh"
    generate_grid_cuh(urdf, options, header)
    sources = with_wrapper(header.read_text())
    report = rules.check_shared_memory_reservations(None, sources=sources, scalar="double")
    maps = {row["kernel"] for row in report.rows if row["kernel"].endswith("_fext_kernel")}
    assert maps == {"grid_rbd_tool_fext_kernel", "grid_rbd_contact_fext_kernel"}
    name, wrapper = sources[-1]
    for suffix in ("", "_RUNTIME"):
        expr = f"grid::F_EXT_CONTACT{suffix}_DYNAMIC_SHARED_MEM_BYTES<T>()"
        assert wrapper.count(expr) == 1
        damaged = sources[:-1] + [(name, wrapper.replace(expr, "0"))]
        with pytest.raises(ReservationError, match="reserves|reservation assertion"):
            rules.check_shared_memory_reservations(None, sources=damaged, scalar="double")


def test_unaccounted_dynamic_array_is_refused():
    text = TIERED_KERNEL.replace("size_t s_arena_offset = 0;",
                                 "extern __shared__ T hidden[]; hidden[60000] = 0; size_t s_arena_offset = 0;")
    with pytest.raises(ReservationError, match="hidden"):
        rules.check_shared_memory_reservations(program(text))


@pytest.mark.parametrize("robot", ["go2", "h2_plus"])
def test_runtime_transforms_fit_last_fdsva_spill(robot, tmp_path, monkeypatch):
    from grid_rbd import warm_robot
    from grid_rbd._compile import generate_grid_cuh
    if robot == "go2":
        monkeypatch.setenv("GRID_CUDA_TARGET_SHARED_MEM_BYTES", "4096")
    urdf = ROOT / "grid_assets" / "robots" / f"{robot}.urdf"
    plan = warm_robot(robot, str(urdf), plan_only="options", runtime_transform=True,
                      dtype="float64", floating_base=False, cuda_arch=120)
    generate_grid_cuh(urdf, plan["code_options"], tmp_path / "grid.cuh")


@pytest.mark.parametrize("joints", [1, 2, 3])
def test_small_floating_robot_reserves_mujoco_hessian_workspace(joints, tmp_path):
    from URDFParser import URDFParser
    from grid_codegen import GRiDCodeGenerator

    links = ''.join(f'<link name="l{i}"><inertial><mass value="1"/>'
                    '<inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>'
                    for i in range(joints + 1))
    chain = ''.join(f'<joint name="j{i}" type="revolute"><parent link="l{i}"/>'
                    f'<child link="l{i+1}"/><axis xyz="0 0 1"/>'
                    '<limit lower="-1" upper="1" effort="1" velocity="1"/></joint>'
                    for i in range(joints))
    urdf = tmp_path / "chain.urdf"
    urdf.write_text(f'<robot name="chain">{links}{chain}</robot>')
    model = URDFParser().parse(str(urdf), floating_base=True)
    out = tmp_path / "grid.cuh"
    GRiDCodeGenerator(model).gen_all_code(output_path=str(out))
    text = out.read_text()
    count = int(re.search(r'GRID_SO_WORKSPACE_BYTES_PER_TIMESTEP\(\) \{ return sizeof\(T\) \* static_cast<size_t>\((\d+)\)', text)[1])
    last = int(re.search(r'T \*s_d_Mi = d_mjx_scratch \+ (\d+);', text)[1])
    need = last + model.get_num_vel() ** 2
    assert need <= count
    # A single-operation build must reserve the conversion even when other algorithms are disabled.
    GRiDCodeGenerator(model).gen_all_code(output_path=str(out), emit_alloc_gating=True)
    union = out.read_text().split("size_t GRID_SO_WORKSPACE_BYTES_PER_TIMESTEP() {", 1)[1].split("return _m;", 1)[0]
    terms = re.findall(r"#if ([^\n]+)\n\s+_t = sizeof\(T\) \* static_cast<size_t>\((\d+)\);", union)
    assert max(int(n) for cond, n in terms if "GRID_ALLOC_FDSVA_SO_MJX" in cond.split(" || ")) >= need
