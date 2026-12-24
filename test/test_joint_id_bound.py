"""The generated C entries accept exactly the joint ids their kernels can index.

``target_jid`` indexes tables with one entry per joint. The entries once bounded it
by ``grid::NUM_JOINTS``, which is the configuration width nq: a robot with mimic
joints has more joints than nq, so valid ids were refused, and a floating base or a
ball joint has fewer, so ids past the last joint were launched.

CPU only. The entries run as host code against stand-ins that record a launch, so no
id outside the range is ever near a GPU.
"""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from grid_assets import robot_urdf
from grid_codegen.abi_specs import ABI_SPECS
from grid_codegen.wrapper_body_gen import template_path
from grid_rbd._compile import generate_grid_cuh

FIXTURES = Path(__file__).resolve().parents[1] / "external/URDFParser/tests/fixtures"
ENTRIES = [key for key, spec in ABI_SPECS.items() if "target_jid" in spec.trailing_runtime_args]
BAD_JOINT_ID = 16
# model, floating base, configuration width nq, number of joints
ROBOTS = [
    pytest.param(robot_urdf("iiwa14"), False, 7, 7, id="fixed"),
    pytest.param(robot_urdf("go2"), True, 19, 13, id="floating"),
    pytest.param(robot_urdf("revolute_mimic_fixed_tool"), False, 1, 2, id="mimic"),
    pytest.param(robot_urdf("fr3"), False, 8, 9, id="fr3-mimic"),
    pytest.param(robot_urdf("h1_2"), True, 46, 52, id="h1_2-floating-mimic"),
    pytest.param(robot_urdf("slider_fixed_tool"), False, 1, 1, id="fixed-joint"),
    pytest.param(FIXTURES / "mixed_spherical_arm.urdf", False, 6, 3, id="ball-joint"),
]


def joint_tables(header):
    """{function: {table: entries}} for every table a generated function reads at
    ``target_jid``: the length from the shared-memory layout over the stride."""
    found = {}
    layouts = {}
    for text in re.split(r"\n\s*(?=/\*\*)", header):
        name = re.search(r"void (\w+)\(", text)
        if name is None:
            continue
        carved = {t: int(n) for t, n in re.findall(r"//   T (\w+)\[(\d+)\]", text)}
        layouts[name[1]] = carved
        uses = re.findall(r"(\w+)\[(?:(\d+)\*)?target_jid\]", text)
        if not uses:
            continue
        offsets = sorted((int(o), t) for t, o in re.findall(r"T \*(\w+) = &s_temp\[(\d+)\];", text))
        scratch = re.search(r"s_temp is scratch of size (\d+)", text)
        end = int(scratch[1]) if scratch else carved.get("s_temp")
        lengths = dict(carved)
        for (start, table), following in zip(offsets, [o for o, _ in offsets[1:]] + [end]):
            lengths[table] = None if following is None else following - start
        found[name[1]] = {table: (lengths[table], int(stride or 1)) for table, stride in uses}
    # the scratch of the gradient helper is sized by the kernels' device functions that call it
    helper = found.get("frame_kinematics_gradient_inner", {})
    if helper:
        size = min(layouts[f"frame_{kind}_gradient_device"]["s_temp"] for kind in ("velocity", "acceleration"))
        start = int(re.search(r"T \*s_oa = &s_temp\[(\d+)\];", header)[1])
        helper["s_oa"] = (size - start, helper["s_oa"][1])
    return found


@pytest.mark.parametrize("urdf,floating,nq,joints", ROBOTS)
def test_every_table_indexed_by_the_joint_id_has_one_entry_per_joint(tmp_path, urdf, floating, nq, joints):
    # the generator supports frame_jacobian alone of the eight on a model with a ball joint
    ball = "spherical" in Path(urdf).name
    algorithms = ["frame_jacobian"] if ball else ENTRIES
    options = {"floating_base": floating, "cuda_arch": 120, "algorithm_list": algorithms}
    meta = generate_grid_cuh(Path(urdf), options, tmp_path / "grid.cuh")
    header = (tmp_path / "grid.cuh").read_text()
    constant = {name: int(value) for name, value in re.findall(r"const int (NUM_\w+) = (\d+);", header)}
    assert (constant["NUM_JOINTS"], constant["NUM_BODIES"]) == (nq, joints)
    # what the Python handles call the number of joints
    assert meta["num_bodies"] == len(meta["joint_names"]) == joints
    tables = joint_tables(header)
    assert set(tables) == {"frame_jacobian_inner"} | (set() if ball else {
        "frame_jacobian_dot_device", "frame_kinematics_gradient_inner",
        "end_effector_pose_runtime_inner", "end_effector_pose_gradient_runtime_inner"})
    for function, used in tables.items():
        for table, (length, stride) in used.items():
            # the last table of the gradient helper ends in the scratch the transform loader may widen
            if (function, table) == ("frame_kinematics_gradient_inner", "s_oa"):
                assert length >= stride * joints, (function, table)
            else:
                assert length == stride * joints, (function, table)
    for parents in re.findall(r"fkg_parent\[\] = \{([^}]*)\}", header):
        assert len(parents.split(",")) == joints


STUBS = r"""
#include <cstddef>
#include <cstring>
#include <tuple>
using T = float;
struct dim3 { unsigned x, y, z; dim3(unsigned a, unsigned b, unsigned c) : x(a), y(b), z(c) {} };
enum { cudaSuccess = 0, cudaMemcpyHostToDevice = 1 };
static const int kMaxBatch = 4;
static int launches = 0, staged = 0, launched_id = -99;
struct Slot { operator T*() const { static T sink[1 << 16]; return sink; } };
struct Data { Slot @BUFFERS@; } data_, *g_data = &data_;
static int g_robot, g_ctx, g_streams;
#define GRID_RBD_CTX_OR_RETURN(id) (void)(id)
#define GRID_RBD_WITH_MUJOCO 1
template <class... A> int cudaMemcpy(A...) { ++staged; return cudaSuccess; }
template <class... A> void pack_q_qd_u(A...) { ++staged; }
static int grid_rbd_fail(int rc) { return rc; }
static int grid_rbd_sync_consume() { return 0; }
template <int> int grid_rbd_launch_threads_n(int, int) { return 1; }
namespace grid {
static const int NUM_JOINTS = @NQ@, NUM_VEL = 1, NUM_BODIES = @JOINTS@;
enum { GRID_DATA_ALL };
enum { @ALGOS@ };
template <int> struct launch_cfg { static const int TIER = 0; };
template <int TRAILING, class... A> void launch(A... a) {
    ++launches; launched_id = std::get<sizeof...(A) - TRAILING>(std::make_tuple(a...));
}
@LAUNCHERS@
}
extern "C" int probe_launches() { return launches; }
extern "C" int probe_staged() { return staged; }
extern "C" int probe_id() { return launched_id; }
"""


def _entry(template, name):
    start = template.index(f'extern "C" int {name}(')
    return template[start:template.index("\n}\n", start) + 3]


def _host_probe(folder, nq, joints):
    """The 16 checked-in entries compiled as host code against the stand-ins."""
    template = template_path().read_text()
    names = [f"grid_rbd_{key}{twin}" for key in ENTRIES for twin in ("", "_mujoco")]
    bodies = "".join(_entry(template, name) for name in names)
    launchers = "".join(
        f"template <class U, auto... V, class... A> void {key}(A... a) "
        f"{{ launch<{2 if 'reference_frame' in ABI_SPECS[key].trailing_runtime_args else 1}>(a...); }}\n"
        for key in ENTRIES)
    text = (STUBS.replace("@NQ@", str(nq)).replace("@JOINTS@", str(joints)).replace("@LAUNCHERS@", launchers)
            .replace("@BUFFERS@", ", ".join(sorted(set(re.findall(r"g_data->(\w+)", bodies)))))
            .replace("@ALGOS@", ", ".join(sorted(set(re.findall(r"GRID_ALGO_\w+", bodies)))))
            + "".join(f"#define GRID_HAS_{key.upper()} 1\n" for key in ENTRIES) + bodies)
    (folder / "probe.cpp").write_text(text)
    subprocess.run([shutil.which("c++"), "-std=c++17", "-shared", "-fPIC", str(folder / "probe.cpp"),
                    "-o", str(folder / "probe.so")], check=True)
    return ctypes.CDLL(str(folder / "probe.so")), names


def _call(probe, name, target, batch=1):
    """(return code, launches made, operands staged) of one call."""
    spec = ABI_SPECS[name.removeprefix("grid_rbd_").removesuffix("_mujoco")]
    buffer = (ctypes.c_float * 4096)()
    values = {"batch": batch, "target_jid": target, "reference_frame": -1}
    arguments = [ctypes.c_int(values[n]) if n in values else buffer for n, _ in spec.inputs]
    before = probe.probe_launches(), probe.probe_staged()
    rc = getattr(probe, name)(ctypes.c_longlong(0), *arguments)
    return rc, probe.probe_launches() - before[0], probe.probe_staged() - before[1]


@pytest.mark.skipif(shutil.which("c++") is None, reason="host C++ compiler required")
@pytest.mark.parametrize("nq,joints", [pytest.param(p.values[2], p.values[3], id=p.id) for p in ROBOTS])
def test_entries_launch_every_joint_and_refuse_every_other_id(tmp_path, nq, joints):
    probe, names = _host_probe(tmp_path, nq, joints)
    assert len(names) == 16
    for name in names:
        # -1 is "the default end effector" for the frame entries; the runtime end-effector pair has no default
        first = -1 if "grid_rbd_frame_" in name else 0
        for target in range(first, joints):
            rc, launches, _ = _call(probe, name, target)
            assert (rc, launches, probe.probe_id()) == (0, 1, target), (name, target)
        for target in sorted({first - 1, joints, joints + 1, 2**31 - 1, -2**31}
                             | ({nq - 1, nq} - set(range(joints)))):
            assert _call(probe, name, target) == (BAD_JOINT_ID, 0, 0), (name, target)
        # the batch errors keep their own codes and come first
        assert _call(probe, name, joints, batch=0) == (1, 0, 0)
        assert _call(probe, name, joints, batch=5) == (2, 0, 0)


def test_runtime_framework_bounds(tmp_path):
    """Exercise the actual JAX and Torch guard expressions with nq on both sides of nb."""
    text = template_path().read_text()
    jax = re.findall(r"if \(([^\n]+?)\) return ffi::Error::InvalidArgument\(\"end_effector_pose(?:_gradient)?_runtime: target_jid", text)
    torch = re.findall(r'TORCH_CHECK\(([^,\n]+), "end_effector_pose(?:_gradient)?_runtime: target_jid', text)
    assert len(jax) == len(torch) == 2
    checks = [f"!({expr})" for expr in jax] + torch
    code = ["namespace grid { int NUM_BODIES, NUM_JOINTS; }",
            'extern "C" int accepted(long long target_jid, int nb, int nq) {',
            "grid::NUM_BODIES = nb; grid::NUM_JOINTS = nq;",
            "return " + " + ".join(f"int({expr})" for expr in checks) + "; }"]
    lib = tmp_path / "bounds.so"
    subprocess.run(["c++", "-x", "c++", "-shared", "-fPIC", "-", "-o", str(lib)],
                   input="\n".join(code), text=True, check=True)
    accepted = ctypes.CDLL(str(lib)).accepted
    accepted.argtypes = (ctypes.c_longlong, ctypes.c_int, ctypes.c_int)
    for nq, nb in ((8, 9), (19, 13), (6, 3)):
        for jid in (-1, 0, nq-1, nb-1, nb, 2**32):
            assert accepted(jid, nb, nq) == (4 if 0 <= jid < nb else 0)
