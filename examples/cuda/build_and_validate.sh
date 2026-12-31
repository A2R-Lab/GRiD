#!/usr/bin/env bash
# Generate, build, run and validate the two CUDA example programs.
#   bash examples/cuda/build_and_validate.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PY="${PYTHON:-.venv/bin/python}"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
EX_DIR="examples/cuda"
# Architecture of GPU 0 unless GRID_CUDA_ARCH ("120", "12.0" or "sm_120") names one. GRID_SM_ARCH is its older name.
ARCH="sm_$("$PY" -c 'import sys; from grid_codegen.cuda_env import detect_cuda_arch; print(detect_cuda_arch(sys.argv[1]))' \
    "${GRID_CUDA_ARCH:-${GRID_SM_ARCH:-}}")"
# The nvcc flags GRiD compiles generated headers with (the Python wrapper and
# the tests use the same list). Print them with: python -m grid_codegen.nvcc_flags
read -r -a GRID_NVCC_FLAGS <<< "$("$PY" -m grid_codegen.nvcc_flags)"
# The generated headers and the binaries go to a scratch directory, so the checkout stays clean.
# A header left beside the sources by an older run would be included in place of the fresh one.
for stale in "$EX_DIR/grid.cuh" "$EX_DIR/grid_so.cuh"; do
    if [ -e "$stale" ]; then echo "remove the stale $stale and run again" >&2; exit 2; fi
done
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
HEADER="$WORK/grid.cuh"
BIN="$WORK/id_example"
OUT="$WORK/id_out.txt"

echo "=== Your own kernels: inverse_dynamics (_device / _inner / batched) ==="
echo ">> [1/4] generating $HEADER (inverse_dynamics only)"
"$PY" -m grid_codegen.cli grid_assets/robots/iiwa14.urdf --algorithm-list inverse_dynamics -o "$HEADER" >/dev/null

echo ">> [2/4] compiling with nvcc ($ARCH)"
"$NVCC" -arch="$ARCH" "${GRID_NVCC_FLAGS[@]}" -I "$WORK" \
    "$EX_DIR/inverse_dynamics_kernel_example.cu" -o "$BIN"

echo ">> [3/4] running"
"$BIN" | tee "$OUT"

echo ">> [4/4] validating vs RBDReference.inverse_dynamics"
"$PY" "$EX_DIR/validate.py" < "$OUT"

echo
echo "=== Host function: idsva_so_body_frame, second order ==="
SO_HEADER="$WORK/grid_so.cuh"
SO_BIN="$WORK/so_example"
SO_OUT="$WORK/so_out.txt"

echo ">> [1/4] generating $SO_HEADER (idsva_so_body_frame only)"
"$PY" -m grid_codegen.cli grid_assets/robots/iiwa14.urdf --algorithm-list idsva_so_body_frame -o "$SO_HEADER" >/dev/null

echo ">> [2/4] compiling with nvcc ($ARCH)"
"$NVCC" -arch="$ARCH" "${GRID_NVCC_FLAGS[@]}" -I "$WORK" \
    "$EX_DIR/idsva_so_host_example.cu" -o "$SO_BIN"

echo ">> [3/4] running"
"$SO_BIN" > "$SO_OUT"

echo ">> [4/4] validating vs RBDReference.idsva_so_body_frame"
"$PY" "$EX_DIR/validate_so.py" < "$SO_OUT"
echo ">> done."
