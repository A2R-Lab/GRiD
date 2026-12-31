"""The MuJoCo conversion inside the two frame-gradient kernels, compiled for the host.

The kernel text that converts the inputs and the result is cut from a generated header and run
on the reference's Pinocchio derivatives. The answer must be the derivative of the frame's
velocity and acceleration in MuJoCo coordinates, which finite differences give.
test/cuda_equivalents/test_cuda_mujoco_frame_gradients.py launches the same kernels."""
import contextlib
import io
import re
import shutil
import subprocess

import numpy as np
import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator
from test.mujoco_tangent import FRAMES, frame_gradient, states
from test.slot_sweep.reference import State

NAMES = {"velocity": "frame_velocity_gradient", "acceleration": "frame_acceleration_gradient"}
PROGRAM = """#include <cmath>
#include <cstdio>
using std::fma;
struct {{ int x = 0, y = 0; }} threadIdx;
void __syncthreads() {{}}
#define __host__
#define __device__
#define __forceinline__ inline
{rotation}
template <typename T> void convert(T *s_q, T *s_qd, T *s_qdd, T *s_{name}, bool output) {{
    if (!output) {{ {inputs} }}
    else {{ {result} }}
}}
int main() {{
    static {T} x[3][{nq}], y[{size}]; bool output;
    int flag; if (scanf("%d", &flag) != 1) return 1; output = flag;
    for (auto &row : x) for (auto &v : row) {{ double d; if (scanf("%lf", &d) != 1) return 1; v = d; }}
    for (auto &v : y) {{ double d; if (scanf("%lf", &d) != 1) return 1; v = d; }}
    convert<{T}>(x[0], x[1], x[2], y, output);
    for (auto &row : x) for (auto &v : row) printf("%.17g\\n", double(v));
    for (auto &v : y) printf("%.17g\\n", double(v));
}}
"""


def rotation(text):
    """The header's own quaternion-to-matrix functions."""
    start = text.index("grid_quat_norm2(T qx")
    end = re.compile(r"\n *\}\n").search(text, text.index("void grid_base_rotation(", start)).end()
    return text[text.rindex("template", 0, start):end]


def conversions(text, name):
    """The bodies of the two ``if constexpr (MUJOCO_OUTPUT)`` blocks of one batched kernel."""
    body = text[text.index(f"void {name}_kernel("):]
    out = []
    for start in re.finditer(r"if constexpr \(MUJOCO_OUTPUT\) \{", body):
        depth, end = 1, start.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(body[end], 0)
            end += 1
        out.append(body[start.end():end - 1])
        if len(out) == 2:
            return out


@pytest.fixture(scope="module", params=["go2", "g1"])
def generated(request, tmp_path_factory):
    path = tmp_path_factory.mktemp(request.param) / "grid.cuh"
    with contextlib.redirect_stdout(io.StringIO()):
        GRiDCodeGenerator(URDFParser().parse(str(robot_urdf(request.param)), floating_base=True)).gen_all_code(
            algorithm_list=list(NAMES.values()), enable_mujoco_kernels=True, output_path=str(path))
    return request.param, path.read_text()


@pytest.mark.parametrize("real", ["float", "double"])
@pytest.mark.parametrize("quantity", NAMES)
def test_the_conversion_gives_the_derivative_in_mujoco_coordinates(generated, tmp_path, quantity, real):
    robot, text = generated
    reference, rows = states(robot, 2)
    nq, nv = reference.robot.get_num_pos(), reference.robot.get_num_vel()
    acceleration, name = quantity == "acceleration", NAMES[quantity]
    count = 3 if acceleration else 2
    inputs, result = conversions(text, name)
    source, exe = tmp_path / "convert.cpp", tmp_path / "convert"
    source.write_text(PROGRAM.format(rotation=rotation(text), name=name, inputs=inputs, result=result, T=real, nq=nq, size=6 * nv * count))
    subprocess.run([shutil.which("g++"), "-std=c++17", "-O1", str(source), "-o", str(exe)], check=True)

    def run(output, x, y):
        numbers = " ".join(repr(float(v)) for v in np.concatenate([x.reshape(-1), y]))
        ran = subprocess.run([str(exe)], input=f"{int(output)} {numbers}", capture_output=True, text=True, check=True)
        values = np.array(ran.stdout.split(), np.float64)
        return values[:3 * nq].reshape(3, nq), values[3 * nq:]

    wrong = {}
    leaf = reference.robot.get_joint_by_id(reference.robot.get_leaf_nodes()[0]).get_name()
    for row in rows:
        s = State(reference, row, True)
        x, _ = run(False, row, np.zeros(6 * nv * count))
        for got, want in zip(x, (s.q, s.v, s.a)[:count]):
            np.testing.assert_allclose(got[:want.size], want, atol=1e-6)
        for frame in FRAMES:
            blocks = (reference.frame_acceleration_derivatives(s.q, s.v, s.a, leaf, frame)[1:] if acceleration
                      else reference.frame_velocity_derivatives(s.q, s.v, leaf, frame))
            _, y = run(True, x, np.concatenate([np.asarray(b, np.float64).reshape(-1, order="F") for b in blocks]))
            for k, want in enumerate(frame_gradient(reference, row, frame, acceleration)):
                got = y[6 * nv * k:6 * nv * (k + 1)].reshape(6, nv, order="F")
                error = np.abs(got - want).max() / np.abs(want).max()
                if not error < (2e-6 if real == "float" else 1e-7):
                    wrong[frame, ("dq", "dqd", "dqdd")[k]] = float(error)
    assert not wrong
