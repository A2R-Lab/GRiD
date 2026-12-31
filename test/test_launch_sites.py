"""Every kernel launch limits its width to what the kernel allows and is followed by an
error check, in the generated header and in the bindings (text checks, no GPU).

A sync does not report a refused launch, so a site that skips the check returns the
previous contents of its output. Batched forward kinematics did.
"""
import contextlib
import io
import re
from pathlib import Path

import pytest
from URDFParser import URDFParser

from grid_assets import robot_urdf
from grid_codegen import GRiDCodeGenerator

GRID_RBD = Path(__file__).resolve().parents[1] / "bindings/grid_rbd"
CHECK = re.compile(r"grid_rbd_thread_error\(\)|gpuErrchkKernel\(\)|cudaGetLastError\(\)|cudaPeekAtLastError\(\)|CHECK_LAUNCH\(|grid_torch_check_launch\(")
WINDOW = 1500    # characters after the launch or the call; a check further away is not trusted


def without_comments(text):
    return re.sub(r"/\*.*?\*/", "", re.sub(r"//[^\n]*", "", text), flags=re.S)


def functions(text):
    """(name, body) of every top-level or namespace-level function, comments removed."""
    text = without_comments(text)
    for match in re.finditer(r"\b(\w+)\s*\((?:[^;{}()]|\([^;{}()]*\))*\)\s*(?:const\s*)?\{", text):
        if match.group(1) in ("if", "constexpr", "for", "while", "switch", "catch"):
            continue
        depth, end = 1, match.end()
        while depth and end < len(text):
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        yield match.group(1), text[match.end():end]


def problems(text):
    found, launches, bodies = [], 0, list(functions(text))
    for name, body in bodies:
        for launch in re.finditer(r"<<<(.*?)>>>", body, re.S):
            launches += 1
            width = launch.group(1)
            local = [w for w in re.findall(r"\b\w+\b", width) if re.search(rf"\b{w}\b\s*=\s*[^;]*clamp_threads", body)]
            if not ("clamp_threads" in width or local or re.fullmatch(r"\s*1\s*,\s*1\s*,\s*0\s*,\s*stream\s*", width)):
                found.append(f"{name}: width is not clamped: {' '.join(width.split())[:80]}")
            before, after = body[:launch.start()], body[launch.end():]
            if "_errors_before =" in body:
                stop = "if (grid_error_count() != _errors_before) { return; }"
                if "cudaMemcpyHostToDevice" in before and stop not in before.rsplit("cudaMemcpyHostToDevice", 1)[1]:
                    found.append(f"{name}: unchecked input transfer")
                if "gpuErrchkKernel(); " + stop not in after.split("cudaMemcpyDeviceToHost", 1)[0]:
                    found.append(f"{name}: unchecked launch before copy or return")
                continue
            if CHECK.search(after[:WINDOW]):
                continue
            # a helper that only launches: each caller checks
            callers = [(n, b[m.end():][:WINDOW]) for n, b in bodies if n != name for m in re.finditer(rf"\b{name}\b", b)]
            if not callers or not all(CHECK.search(rest) for _, rest in callers):
                found.append(f"{name}: launch is not checked")
    return launches, found


@pytest.mark.parametrize("robot", ["iiwa14", "go2"])
def test_generated_host_launches(robot, tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        GRiDCodeGenerator(URDFParser().parse(str(robot_urdf(robot)))).gen_all_code(output_path=str(tmp_path / "grid.cuh"))
    header = (tmp_path / "grid.cuh").read_text()
    # Every generated host launch must stop before copy-back on a new error.
    guards = [line for line in header.splitlines() if "gpuErrchkKernel();" in line]
    assert guards and all("if (grid_error_count() != _errors_before) { return; }" in line for line in guards)
    names = [name for name, body in functions(header) if "_errors_before =" in body]
    labels = re.findall(r'grid_check_(?:launch_shape|single_block)\("(\w+)"', header)
    assert len(set(names)) == len(names) >= 93 and names == labels
    # The bindings rely on these four generated helpers for preflight.
    helpers = {name: body for name, body in functions(header) if name.endswith("_check_shared_memory")}
    assert len(helpers) == 4
    for name, body in helpers.items():
        op = name.removesuffix("_check_shared_memory")
        assert f'return grid::grid_check_dynamic_shared_memory_bytes("{op} (full shared)", {op.upper()}_DYNAMIC_SHARED_MEM_BYTES<T>());' in body
    launches, found = problems(header)
    assert launches == without_comments(header).count("<<<") > 100 and found == []


@pytest.mark.parametrize("name, least", [("wrapper_template.cu", 100), ("wrapper_common.cuh", 1)])
def test_binding_launches(name, least):
    launches, found = problems((GRID_RBD / name).read_text())
    assert launches >= least and found == []


def test_the_scan_sees_the_defects():
    good = "void f(){ dim3 t = grid_clamp_threads_for(k, w); k<<<1, t>>>(a); gpuErrchkKernel(); }"
    assert problems(good) == (1, [])
    assert len(problems(good.replace("gpuErrchkKernel();", "cudaDeviceSynchronize();"))[1]) == 1
    assert len(problems(good.replace("grid_clamp_threads_for(k, w)", "w"))[1]) == 1

def test_check_after_copy_is_too_late():
    late = ("template <int N = sizeof(int)> void op(){ const unsigned _errors_before = grid_error_count(); "
            "k<<<1, grid_clamp_threads_for(k, w)>>>(a); cudaMemcpy(h,d,n,cudaMemcpyDeviceToHost); "
            "gpuErrchkKernel(); if (grid_error_count() != _errors_before) { return; } }")
    assert problems(late) == (1, ["op: unchecked launch before copy or return"])
