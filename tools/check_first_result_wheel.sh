#!/usr/bin/env bash
# Installed-artifact gate for the documented first run.
#
# Builds the sdist and the wheel from it, confirms both archives carry the two
# example models and their third-party notices, installs the wheel into a
# throwaway virtual environment, and runs examples/first_result_iiwa14.py and
# examples/first_result_go2.py from an empty directory outside the checkout
# with `python -I`. The scripts are copied there unchanged: the wheel does not
# ship examples/, and the documentation shows these two files literally.
#
#   bash tools/check_first_result_wheel.sh --work DIR [--wheel WHEEL --sdist SDIST]
#                                          [--python PATH] [--build-python PATH]
#                                          [--no-build-isolation] [--keep]
#
# --work DIR             work directory outside the checkout (created; must be empty or absent)
# --wheel, --sdist       test existing archives instead of building
# --python PATH          interpreter for the throwaway venv (default: the build interpreter)
# --build-python PATH    interpreter with the `build` package (default: the checkout's .venv)
# --no-build-isolation   build with the checkout's .venv packages instead of an isolated
#                        build environment (no index access for the build requirements)
# --keep                 keep the venv after a PASS
#
# Needs nvcc and a GPU (each model is generated and compiled once into
# DIR/cache), and index access for the wheel's runtime requirements. The
# build needs clean peers at the gitlinks GRiD pins (_build_resources.py).
# GRID_RBD_BUILD_JOBS is passed through. Ends with one line:
# `first result from the wheel: PASS` or `first result from the wheel: FAIL`.
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
BUILD_PY="${REPO_ROOT}/.venv/bin/python"
VENV_PY=""; WORK=""; WHEEL=""; SDIST=""; KEEP=0; ISOLATION=()
MEMBERS=(grid_rbd/example_models/iiwa14.urdf grid_rbd/example_models/go2.urdf
         grid_rbd/example_models/THIRD_PARTY_LICENSES)

while [ $# -gt 0 ]; do
  case "$1" in
    --work) WORK="$2"; shift 2 ;;
    --wheel) WHEEL="$2"; shift 2 ;;
    --sdist) SDIST="$2"; shift 2 ;;
    --python) VENV_PY="$2"; shift 2 ;;
    --build-python) BUILD_PY="$2"; shift 2 ;;
    --no-build-isolation) ISOLATION=(--no-isolation); shift ;;
    --keep) KEEP=1; shift ;;
    -h|--help) sed -n '2,27p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "ERROR: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "${WORK}" ] || { echo "ERROR: --work DIR is required" >&2; exit 2; }
[ -n "${VENV_PY}" ] || VENV_PY="${BUILD_PY}"
[ -x "${BUILD_PY}" ] || { echo "ERROR: ${BUILD_PY} is not executable" >&2; exit 1; }
[ -x "${VENV_PY}" ] || { echo "ERROR: ${VENV_PY} is not executable" >&2; exit 1; }
mkdir -p "${WORK}"
WORK="$(cd "${WORK}" && pwd -P)"
case "${WORK}/" in "${REPO_ROOT}/"*) echo "ERROR: --work must be outside the checkout" >&2; exit 2 ;; esac
[ -z "$(ls -A "${WORK}")" ] || { echo "ERROR: ${WORK} is not empty" >&2; exit 2; }
if [ -n "${WHEEL}${SDIST}" ]; then
  [ -f "${WHEEL}" ] && [ -f "${SDIST}" ] || { echo "ERROR: pass both --wheel and --sdist" >&2; exit 2; }
  WHEEL="$(readlink -f "${WHEEL}")"; SDIST="$(readlink -f "${SDIST}")"
fi

STATUS=FAIL
finish() {
  local rc=$?
  if [ "${STATUS}" = PASS ] && [ "${KEEP}" -eq 0 ]; then rm -rf "${WORK}/venv"; fi
  echo; echo "work directory: ${WORK}"
  echo "first result from the wheel: ${STATUS}"
  exit "${rc}"
}
trap finish EXIT
trap 'echo "ERROR: step failed at line ${LINENO}" >&2; exit 1' ERR
step() { echo; echo "== $*"; }

command -v nvcc >/dev/null || { echo "ERROR: nvcc is not on PATH" >&2; exit 1; }

if [ -z "${WHEEL}" ]; then
  step "1/4 build the sdist and the wheel from it"
  cd "${REPO_ROOT}"
  "${BUILD_PY}" -m build "${ISOLATION[@]}" --outdir "${WORK}/dist"
  WHEELS=("${WORK}"/dist/*.whl); SDISTS=("${WORK}"/dist/*.tar.gz)
  [ "${#WHEELS[@]}" -eq 1 ] && [ "${#SDISTS[@]}" -eq 1 ] || { echo "ERROR: expected one wheel and one sdist" >&2; exit 1; }
  WHEEL="${WHEELS[0]}"; SDIST="${SDISTS[0]}"
else
  step "1/4 archives supplied"
fi
sha256sum "${SDIST}" "${WHEEL}"

step "2/4 the example models and their notices are in both archives"
"${BUILD_PY}" - "${WHEEL}" "${SDIST}" "${REPO_ROOT}" "${MEMBERS[@]}" <<'PY'
import hashlib, sys, tarfile, zipfile
from pathlib import Path
wheel, sdist, repo, members = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4:]
source = {m: hashlib.sha256((repo / 'bindings' / m).read_bytes()).hexdigest() for m in members}
with zipfile.ZipFile(wheel) as archive:
    names = archive.namelist()
    for member in members:
        assert member in names, f'{member} is missing from the wheel'
        assert hashlib.sha256(archive.read(member)).hexdigest() == source[member], member
        print('wheel:', member)
    notices = [n for n in names if n.endswith('THIRD_PARTY_LICENSES') and '.dist-info/' in n]
    assert notices, 'THIRD_PARTY_LICENSES is missing from the wheel metadata'
    print('wheel:', *notices)
with tarfile.open(sdist) as archive:
    names = archive.getnames()
    for member in members:
        found = [n for n in names if n.endswith('/bindings/' + member)]
        assert len(found) == 1, f'{member} is missing from the sdist'
        assert hashlib.sha256(archive.extractfile(found[0]).read()).hexdigest() == source[member], member
        print('sdist:', found[0])
PY

step "3/4 fresh venv outside the checkout; install the wheel"
"${VENV_PY}" -m venv "${WORK}/venv"
VPY="${WORK}/venv/bin/python"
"${VPY}" -m pip install --quiet --upgrade pip
"${VPY}" -m pip install --quiet --only-binary=:all: "${WHEEL}"

step "4/4 the documented first run, from an empty directory, isolated from the checkout"
RUN="${WORK}/run"; mkdir "${RUN}"
cp "${REPO_ROOT}/examples/first_result_iiwa14.py" "${REPO_ROOT}/examples/first_result_go2.py" "${RUN}/"
cp "${REPO_ROOT}/examples/python/go2_self_clearance.py" "${RUN}/"
cd "${RUN}"
export GRID_RBD_CACHE_DIR="${WORK}/cache"
env -u PYTHONPATH REPO_ROOT="${REPO_ROOT}" VENV="${WORK}/venv" "${VPY}" -I - <<'PY'
import os, sys
import grid_rbd, grid_codegen
from grid_codegen import resources
repo, venv = os.environ['REPO_ROOT'], os.environ['VENV']
assert not any(p and os.path.realpath(p).startswith(repo) for p in sys.path), sys.path
for module in (grid_rbd, grid_codegen):
    assert os.path.realpath(module.__file__).startswith(os.path.realpath(venv)), module.__file__
assert resources.checkout_root() is None, 'an installed artifact is required'
for name in ('iiwa14', 'go2'):
    path = grid_rbd.example_urdf(name)
    assert os.path.realpath(path).startswith(os.path.realpath(venv)) and os.path.isfile(path), path
    print('example_urdf:', name, '->', path)
notices = os.path.join(os.path.dirname(path), 'THIRD_PARTY_LICENSES')
assert os.path.isfile(notices), notices
assert not any(f != 'THIRD_PARTY_LICENSES' and not f.endswith('.urdf') for f in os.listdir(os.path.dirname(path)))
print('no meshes beside the models; grid_rbd', grid_rbd.__version__)
PY
for script in first_result_iiwa14.py first_result_go2.py; do
  echo "-- ${script}"
  env -u PYTHONPATH "${VPY}" -I "${script}"
done

env -u PYTHONPATH "${VPY}" -I go2_self_clearance.py --preview-only | grep -Fx "Fixed-base go2: nq=12, nv=12, 52 preview spheres"

STATUS=PASS
