"""Exercise the emitted scalar reduction and Jacobian on CPU, without an nvcc build."""
import os
import shutil
import subprocess

import pytest

from grid_assets import robot_urdf
from grid_rbd._model import parse_model
from grid_codegen import GRiDCodeGenerator
from grid_codegen.algorithms._collision import _emit_self_collision_rows, build_self_cc_ranges


def test_reduced_clearance_precomputed_inputs(tmp_path):
    cxx = shutil.which("c++")
    if cxx is None:
        if os.environ.get("CI") == "true":
            pytest.fail("the clearance CPU gate requires a host C++ compiler in CI")
        pytest.skip("a host C++ compiler is required")
    gen = GRiDCodeGenerator.__new__(GRiDCodeGenerator)
    gen.code_str = ""
    gen.indent_level = 0
    # Three hip branches on go2. Sphere 4 belongs to the torso and the two
    # spheres on the last hip are excluded from one another's partner lists.
    robot = parse_model(robot_urdf("go2"), floating_base=True)
    hips = [j.get_id() for j in robot.get_joints_ordered_by_id()
            if robot.get_parent_id(j.get_id()) == 0]
    a, b, c = hips[:3]
    ranges = build_self_cc_ranges(robot, [a, b, c, c, 0])
    assert ranges == [(0, 1, 3), (1, 2, 3)]
    _emit_self_collision_rows(gen, {"n": 5, "self_cc_ranges": ranges}, nv=1)
    header, wrapper = gen.code_str.split("void self_collision_distance(T *", 1)
    assert "self_collision_distance_from_positions(s_dist," in wrapper
    assert "self_collision_gradient_from_partners(s_ddist," in wrapper
    # End before the old FK entry point's template declaration.
    header = header.rsplit("template <typename T, int RESOURCE_TIER", 1)[0]
    source = tmp_path / "clearance.cpp"
    source.write_text("""
#include <cassert>
#include <cmath>
#define __device__
inline void __syncthreads() {}
struct { int x, y; } threadIdx{0,0}, blockDim{1,1};
constexpr int NUM_COLLISION_SPHERES = 5;
""" + header + """
int main() {
    double p[15]{0,0,0, 0,2,0, 0,0,0, 0,0,0, 0,0,0};
    double r[5]{1,1,1,1,1}, d[5], n[15], grad[5];
    double jac[15]{3,4,0, 0,0,0, 1,0,0, 2,0,0, 0,0,0};
    int j[5];
    self_collision_distance_from_positions(d,n,j,p,r);
    self_collision_gradient_from_partners(grad,n,j,jac);
    assert(j[0]==2 && d[0]==-2 && n[0]==1 && n[1]==0 && n[2]==0);
    assert(grad[0]==2 && j[1]==0 && d[1]==0);
    assert(j[4]==-1 && d[4]==1e30 && grad[4]==0);
}
""")
    exe = tmp_path / "clearance"
    subprocess.run([cxx, "-std=c++17", str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
