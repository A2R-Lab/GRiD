"""Build the sweep's inputs: headers, case matrix, C++ programs, executions."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from grid_codegen.workspace_rules import _COMMENT, _KERNEL, _close
from test.cuda_equivalents.sanitizer import sanitizer_command
from test.slot_sweep.check import BUILT, MODES, PREPARED, SCHEMA, folder_name, program_files, sha256, validate_matrix
from test.slot_sweep.reference import DT, GRAVITY, model, references

BATCH = 8
SLOTS = (BATCH, 3, 1)  # one per state, one that does not divide the batch, serialized
THREADS = 128
TIERS = {"shared": "TIER_SHARED", "lite": "TIER_LITE", "minimal": "TIER_MINIMAL"}
CONVENTIONS = {"pin": "false", "mjx": "true"}
FIXED = {"iiwa14"}
_WRAPPER = re.compile(r"template\s*<([^>]*(?:<[^>]*>)?[^>]*)>\s*__host__\s*(?:__\w+__\s*)*void\s+(\w+)\s*\(([^)]*block_dimms[^)]*)\)\s*\{")
_COPY_OUT = re.compile(r"cudaMemcpy\w*\(\s*hd_data->h_(\w+)\s*,\s*hd_data->d_(\w+)\s*,([^;]*?),\s*cudaMemcpyDeviceToHost\b")
_LAUNCH = re.compile(r"\b(\w+_kernel)\b[^;{}]*?<<<[^;]*?>>>\s*\(([^;]*)\)\s*;")


def generate_header(robot, dtype, path):
    from grid_codegen import GRiDCodeGenerator
    from grid_codegen.build_options import DEFAULT_ALGORITHMS
    with contextlib.redirect_stdout(io.StringIO()):
        GRiDCodeGenerator(model(robot, robot not in FIXED).robot, dtype=dtype).gen_all_code(algorithm_list=list(DEFAULT_ALGORITHMS), output_path=str(path))


class Header:
    """What the batch host wrappers of one generated header launch, read and write."""

    def __init__(self, text, namespace="grid"):
        self.code = code = _COMMENT.sub(" ", text)
        self.namespace = namespace
        self.wrappers = {}
        for match in _WRAPPER.finditer(code):
            name = match[2]
            if "timing" in name or name.endswith("_compute_only") or name in self.wrappers:
                continue
            body = code[match.end() - 1:_close(code, match.end() - 1)]
            self.wrappers[name] = dict(
                template=[re.split(r"\s*=\s*", p.strip())[0].split()[-1] for p in match[1].split(",")],
                parameters=[p.strip() for p in re.split(r",(?![^<]*>)", match[3])], body=body)

    def constant(self, name):
        found = set(re.findall(rf"\b{name}\s*=\s*(\d+)\s*;", self.code))
        if len(found) != 1:
            raise ValueError(f"{name}: {len(found)} definitions in the header")
        return int(found.pop())

    def effects(self, name):
        """``(outputs, kernels, arena_kernels, scratch)`` of a wrapper and of those it calls.

        Outputs map a buffer to its size expression in bytes."""
        body = self.wrappers[name]["body"]
        outputs, kernels, arena, scratch = {}, set(), set(), set()
        for host, device, size in _COPY_OUT.findall(body):
            if host != device:
                raise ValueError(f"{name}: h_{host} is filled from d_{device}")
            outputs[host] = " ".join(size.split())
        if body.count("cudaMemcpyDeviceToHost") != len(_COPY_OUT.findall(body)):
            raise ValueError(f"{name}: a copy to the host was not recognised")
        launches = _LAUNCH.findall(body)
        if body.count("<<<") != len(launches):
            raise ValueError(f"{name}: a launch was not recognised")
        inputs = set(re.findall(r"cudaMemcpy\w*\(\s*hd_data->d_(\w+)\s*,\s*hd_data->h_", body))
        for kernel, arguments in launches:
            kernels.add(kernel)
            used = set(re.findall(r"hd_data->d_(\w+)", arguments))
            if "workspace" in used:
                arena.add(kernel)
            scratch |= used - inputs - set(outputs) - {"workspace"}
        for callee in re.findall(r"\b(\w+)<[^;{}()]*>\(\s*hd_data\s*,", body):
            if callee in self.wrappers:
                inner = self.effects(callee)
                outputs.update(inner[0])
                for mine, other in zip((kernels, arena, scratch), inner[1:]):
                    mine |= other
        if not outputs or not kernels:
            raise ValueError(f"{name}: no output or no kernel found")
        return outputs, kernels, arena, scratch - set(outputs)

    def elements(self, size):
        """Entries for BATCH states of a byte count written in the header's constants."""
        text = re.sub(r"sizeof\(T\)", "1", re.sub(r"\bsize_t\b", "", size)).replace("num_timesteps", str(BATCH))
        text = re.sub(r"\b[A-Z][A-Z_]+\b", lambda m: str(self.constant(m[0])), text)
        if not re.fullmatch(r"[\d\s*+()]+", text):
            raise ValueError(f"size not understood: {size}")
        return int(eval(text, {"__builtins__": {}}))

    def layout(self, buffer, size, kernels):
        """How the states' rows lie in an output of ``size`` bytes.

        The pitch is the one the kernels write with, not the one a reader assumes."""
        elements = self.elements(size)
        text = "".join(self.code[m.start():_close(self.code, m.start())] for m in _KERNEL.finditer(self.code) if m[1] in kernels)
        pitches = {int(n) for n in re.findall(rf"(?<!const )\bT\s*\*\s*\w+\s*=\s*&d_{buffer}\s*\[\s*size_t\(k\)\s*\*\s*(\d+)\s*\]", text)} or {elements // BATCH}
        if len(pitches) != 1:
            raise ValueError(f"d_{buffer}: rows of {sorted(pitches)} entries")
        pitch = pitches.pop()
        # Vectors over the joint velocities lie in rows as wide as a configuration.
        return dict(elements=elements, pitch=pitch, width=min(pitch, self.constant("NUM_VEL")) if buffer in ("c", "qdd") else pitch)

    def cases(self, name, floating):
        template = self.wrappers[name]["template"]
        # A wrapper whose kernels have no MuJoCo convention declares the flag and refuses it.
        refused = "static_assert(!MUJOCO_OUTPUT," in self.wrappers[name]["body"]
        conventions = CONVENTIONS if "MUJOCO_OUTPUT" in template and floating and not refused else ["pin"]
        tiers = TIERS if "RESOURCE_TIER" in template else ["shared"]
        return [f"{c}/{t}" for c in conventions for t in tiers]

    def spec(self, robot, dtype, name):
        outputs, kernels, arena, _ = self.effects(name)
        return dict(robot=robot, dtype=dtype, operation=name, cases=self.cases(name, robot not in FIXED),
                    outputs={b: self.layout(b, s, kernels) for b, s in sorted(outputs.items())},
                    kernels=sorted(kernels), arena_kernels=sorted(arena))


def make_matrix(headers, operations=None):
    """The matrix of ``{(robot, dtype): Header}``; ``operations`` restricts some of them."""
    programs = {}
    for (robot, dtype), header in headers.items():
        names = (operations or {}).get((robot, dtype)) or list(header.wrappers)
        for name in names:
            programs[f"{robot}/{dtype}/{name}"] = header.spec(robot, dtype, name)
    matrix = dict(schema=SCHEMA, batch=BATCH, slots=list(SLOTS), modes=list(MODES),
                  case_count=sum(len(p["cases"]) for p in programs.values()), programs=programs)
    validate_matrix(matrix)
    return matrix


def select(matrix, programs):
    """The same matrix restricted to some programs, for a pilot."""
    unknown = set(programs) - set(matrix["programs"])
    if unknown or not programs:
        raise ValueError(f"unknown programs {sorted(unknown)}" if unknown else "no program selected")
    chosen = {p: matrix["programs"][p] for p in matrix["programs"] if p in set(programs)}
    out = dict(matrix, programs=chosen, case_count=sum(len(p["cases"]) for p in chosen.values()))
    validate_matrix(out)
    return out


def inputs(robot, dtype, header):
    """BATCH distinct states: ``[state][q | v | third][NUM_JOINTS]``."""
    rng = np.random.default_rng(78)
    state = rng.uniform(-.8, .8, (BATCH, 3, header.constant("NUM_JOINTS"))).astype(dtype)
    if robot not in FIXED:
        state[:, 0, 3:7] /= np.linalg.norm(state[:, 0, 3:7], axis=1, keepdims=True)
    return state


def source(header, spec):
    """One program: every case of one wrapper, each on poisoned outputs and scratch."""
    name, ns = spec["operation"], header.namespace
    wrapper = header.wrappers[name]
    outputs, _, _, scratch = header.effects(name)
    # Without an acceleration the wrappers that can take one have no MuJoCo convention,
    # so those cases pass the third input column.
    accelerations = ("" if "USE_QDD_FLAG" not in wrapper["template"] else
                     "\n    std::memcpy(&d->h_qdd[k*NUM_JOINTS], &d->h_q_qd_u[(3*k + 2)*NUM_JOINTS], NUM_JOINTS*sizeof(T));")
    calls = []
    for case in spec["cases"]:
        convention, tier = case.split("/")
        known = {"T": "T", "KIND": f"{ns}::GRID_DATA_ALL", "IT": f"{ns}::IntegratorType::EULER",
                 "MUJOCO_OUTPUT": CONVENTIONS[convention], "RESOURCE_TIER": f"{ns}::{TIERS[tier]}",
                 "USE_QDD_FLAG": CONVENTIONS[convention], "USE_COMPRESSED_MEM": "false", "USE_QDD_MINV_FLAG": "false"}
        arguments = {"hd_data": "d", "d_robotModel": "m", "d_f_ext": "nullptr", "gravity": f"(T){GRAVITY}",
                     "dt": f"(T){DT}", "num_timesteps": "B", "block_dimms": "blocks", "thread_dimms": "threads", "streams": "s"}
        call = ", ".join(arguments[p.split()[-1].lstrip("*")] for p in wrapper["parameters"] if "=" not in p)
        calls.append(f'  poison(d); printf("CASE {case}\\n");\n'
                     f'  {ns}::{name}<{", ".join(known[p] for p in wrapper["template"])}>({call}); finish(d);')
    size = lambda text: re.sub(r"\bnum_timesteps\b", "B", text)
    poison = "\n".join(
        f"  std::memset(d->h_{b}, 0xff, {size(s)}); gpuErrchk(cudaMemset(d->d_{b}, 0xff, {size(s)}));" for b, s in sorted(outputs.items()))
    # Buffers a kernel is given but nobody fills for it: it must not read them.
    poison += "".join(f"\n  if (d->d_{b}) gpuErrchk(cudaMemset(d->d_{b}, 0xff, {_allocation(header, b)}));" for b in sorted(scratch - _FILLED))
    keep = "\n".join(f'  keep("{b}", d->h_{b}, ({size(s)})/sizeof(T));' for b, s in sorted(outputs.items()))
    return f'''// Generated by test/slot_sweep/program.py: {spec["robot"]} {spec["dtype"]} {name}
#include "grid.cuh"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using T = {"double" if spec["dtype"] == "float64" else "float"};
using namespace {ns};
constexpr int B = {BATCH}, NUM_TIMESTEPS = B;
static FILE *out;
// Every launch goes through here (linked with --wrap): what was launched, on how
// many blocks, and whether the runtime accepted it.
extern "C" cudaError_t __real___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void **, size_t, cudaStream_t);
extern "C" cudaError_t __wrap___cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 threads, void **args, size_t shared, cudaStream_t stream) {{
  // The header registers the default tier only.
  if (shared) cudaFuncSetAttribute((const void *)kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared);
  const char *name = nullptr;
  if (cudaFuncGetName(&name, (const void *)kernel) != cudaSuccess || !name) name = "unknown";
  const cudaError_t error = __real___cudaLaunchKernel(kernel, grid, threads, args, shared, stream);
  printf("LAUNCH %s grid=%u,%u,%u threads=%u,%u,%u error=%d\\n", name, grid.x, grid.y, grid.z, threads.x, threads.y, threads.z, (int)error);
  return error;
}}
static void keep(const char *name, const T *values, size_t n) {{
  uint64_t first = 0, second = 0;
  for (size_t i = 0; i < n*sizeof(T)/4; ++i) {{
    uint32_t word; std::memcpy(&word, reinterpret_cast<const unsigned char *>(values) + 4*i, 4);
    first += word; second += (i + 1)*word;
  }}
  printf("OUTPUT %s elements=%zu checksum=%016llx%016llx\\n", name, n, (unsigned long long)first, (unsigned long long)second);
  if (fwrite(values, sizeof(T), n, out) != n) {{ fprintf(stderr, "short write\\n"); exit(3); }}
}}
// The arena, from a larger allocation in a plain run: an overrun then lands in the
// guards, as it would in a caller's pool, where the memory checker sees nothing.
// A checked run keeps the header's own allocation, which the checker pads.
static unsigned char *pool = nullptr;
static size_t below, inside, above;
// Which entries of its slice a block wrote does not depend on the state, so every
// slice shows the same ones. A state used as an offset inside the slice breaks that
// even where it hits unused space and changes no result. An entry counts as a whole:
// half of a double just below a power of two looks like the poison.
static void footprint(const gridData<T> *d) {{
  size_t written = 0, slots = d->d_workspace ? d->workspace_timestep_slots : 0;
  uint64_t first = 0; bool same = true;
  std::vector<uint32_t> slice(slots ? inside/slots/4 : 0);
  const size_t words = sizeof(T)/4;
  for (size_t i = 0; i < slots; ++i) {{
    gpuErrchk(cudaMemcpy(slice.data(), d->d_workspace + i*(inside/slots), inside/slots, cudaMemcpyDeviceToHost));
    uint64_t hash = 1469598103934665603ull; size_t count = 0;
    for (size_t w = 0; w < slice.size(); w += words) {{
      if (slice[w] == 0xffffffffu && slice[w + words - 1] == 0xffffffffu) continue;
      hash = (hash ^ w)*1099511628211ull; ++count;
    }}
    if (!i) {{ first = hash; written = count; }}
    same = same && hash == first;
  }}
  printf("ARENA slices=%zu written=%zu footprint=%016llx same=%d\\n", slots, written, (unsigned long long)first, (int)same);
}}
static void guards() {{
  if (!pool) {{ printf("GUARD none\\n"); return; }}
  size_t changed = 0;
  for (int side = 0; side < 2; ++side) {{
    std::vector<unsigned char> bytes(side ? above : below);
    gpuErrchk(cudaMemcpy(bytes.data(), side ? pool + below + inside : pool, bytes.size(), cudaMemcpyDeviceToHost));
    for (unsigned char b : bytes) changed += b != 0xa5;
  }}
  printf("GUARD %zu\\n", changed);
}}
// NaN bytes on both sides, so a value nobody wrote cannot pass for a result.
static void poison(gridData<T> *d) {{
{poison}
  if (pool) gpuErrchk(cudaMemset(pool, 0xa5, below + inside + above));
  if (d->d_workspace) gpuErrchk(cudaMemset(d->d_workspace, 0xff, inside));
  gpuErrchk(cudaDeviceSynchronize());
}}
static void finish(gridData<T> *d) {{
  cudaError_t error = cudaDeviceSynchronize();
  if (error == cudaSuccess) error = cudaGetLastError();
  if (error != cudaSuccess) {{ printf("ERROR %s\\n", cudaGetErrorString(error)); exit(5); }}
  guards(); footprint(d);
{keep}
}}
int main(int argc, char **argv) {{
  if (argc != 5 || strlen(argv[1]) != 32) return 2;
  printf("BEGIN %s\\n", argv[1]);
  const dim3 blocks(B, 1, 1), threads({THREADS}, 1, 1);
  cudaStream_t *s = init_grid_streams<T>(); robotModel<T> *m = init_robotModel<T>(); gridData<T> *d = init_gridData<T, B>();
  FILE *in = fopen(argv[2], "rb"); out = fopen(argv[3], "wb");
  const size_t n = (size_t)3*NUM_JOINTS*B;
  if (!in || !out || fread(d->h_q_qd_u, sizeof(T), n, in) != n || fgetc(in) != EOF) return 4;
  if (fwrite(argv[1], 1, 32, out) != 32) return 3;
  for (int k = 0; k < B; ++k) {{
    std::memcpy(&d->h_q[k*NUM_JOINTS], &d->h_q_qd_u[3*k*NUM_JOINTS], NUM_JOINTS*sizeof(T));
    std::memcpy(&d->h_q_qd[2*k*NUM_JOINTS], &d->h_q_qd_u[3*k*NUM_JOINTS], 2*NUM_JOINTS*sizeof(T));{accelerations}
  }}
  // Room for any index up to twice the batch, whatever the slot count.
  unsigned char *own = d->d_workspace;
  const size_t stride = GRID_WORKSPACE_BYTES_PER_TIMESTEP<T>();
  inside = stride*d->workspace_timestep_slots;
  if (!strcmp(argv[4], "guarded") && own) {{
    below = stride; above = 2*B*stride;
    gpuErrchk(cudaMalloc((void **)&pool, below + inside + above));
    d->d_workspace = pool + below;
  }}
{chr(10).join(calls)}
  if (fclose(out)) return 3;
  printf("END %s cases={len(spec["cases"])} slots=%d\\n", argv[1], d->workspace_timestep_slots);
  d->d_workspace = own;
  if (pool) gpuErrchk(cudaFree(pool));
  close_grid<T>(s, m, d);
  return 0;
}}
'''


# Filled once by init_gridData, and an input of the runtime-target wrappers.
_FILLED = {"eepose_runtime_offset"}


def _allocation(header, buffer):
    """Bytes of a device buffer, as its allocation writes them."""
    start = re.search(rf"grid_device_alloc\([^;]*?\(void\s*\*\*\)\s*&hd_data->d_{buffer}\s*,", header.code)
    if start is None:
        raise ValueError(f"d_{buffer}: allocation not found")
    end = _close(header.code, header.code.index("(", header.code.index("grid_device_alloc", start.start())), "()")
    return " ".join(header.code[start.end():end - 1].split())


# ── the run directory ────────────────────────────────────────────────────────

def code_identity():
    """The checkout in use: its commit, what in it differs from that commit, and its submodules' contents."""
    import grid_codegen, RBDReference, URDFParser
    repo = Path(grid_codegen.__file__).resolve().parents[1]

    def git(*command):
        ran = subprocess.run(["git", "-C", str(repo), *command], capture_output=True)
        if ran.returncode:
            raise RuntimeError(f"{repo} is not a git checkout, so a run could not say what it tested: {ran.stderr.decode().strip()}")
        return ran.stdout
    changed = sorted(line[3:] for line in git("status", "--porcelain", "--untracked-files=all").decode().splitlines())
    changes = hashlib.sha256(git("diff", "HEAD", "--binary", "--submodule=diff"))
    for name in changed:
        if (repo / name).is_file():
            changes.update(name.encode() + b"\0" + (repo / name).read_bytes())
    # Code that Python takes from another place is not described by the commit.
    here = Path(__file__).resolve()
    outside = sorted(str(f) for f in {here, *(Path(m.__file__).resolve() for m in (RBDReference, URDFParser))} if repo not in f.parents)
    # Git does not look into a submodule that was copied and not initialised, so its files are hashed.
    external = {}
    for name in ("GLASS", "RBDReference", "URDFParser"):
        digest, root = hashlib.sha256(), repo / "external" / name
        for file in sorted(f for f in root.rglob("*") if f.is_file() and not {".git", "__pycache__", ".pytest_cache"} & set(f.relative_to(root).parts)):
            digest.update(f"{file.relative_to(root)}\0{sha256(file)}\n".encode())
        external[name] = digest.hexdigest()
    return dict(commit=git("rev-parse", "HEAD").decode().strip(), external=external, changed=changed + outside,
                changes_sha256=changes.hexdigest() if changed or outside else None)


class Run:
    """An append-only run directory; see ``check.py``."""

    def __init__(self, folder):
        self.folder = Path(folder)

    @classmethod
    def create(cls, folder, matrix_path):
        run = cls(folder)
        validate_matrix(json.loads(Path(matrix_path).read_text()))
        run.folder.mkdir(parents=True)  # refuses to reuse one
        for name in ("executions", "references", "headers", "programs", "inputs"):
            (run.folder / name).mkdir()
        shutil.copyfile(matrix_path, run.folder / "matrix.json")
        return run

    @property
    def matrix(self):
        return json.loads((self.folder / "matrix.json").read_text())

    def header(self, spec):
        """The header of a program's robot, generated the first time it is needed."""
        folder = self.folder / "headers" / f"{spec['robot']}_{spec['dtype']}"
        if not (folder / "grid.cuh").exists():
            folder.mkdir(exist_ok=True)
            generate_header(spec["robot"], spec["dtype"], folder / "partial")
            os.replace(folder / "partial", folder / "grid.cuh")
        header = Header((folder / "grid.cuh").read_text())
        path = self.folder / "inputs" / f"{folder.name}.bin"
        if not path.exists():
            inputs(spec["robot"], spec["dtype"], header).tofile(path)
        return header, folder / "grid.cuh", path

    def prepare(self, name):
        """Write a program's source and reference values. CPU only."""
        spec = self.matrix["programs"][name]
        header, _, path = self.header(spec)
        now = header.spec(spec["robot"], spec["dtype"], spec["operation"])
        if now != spec:
            raise ValueError(f"{name}: the header no longer matches the matrix: {now} against {spec}")
        (self.folder / "programs" / f"{folder_name(name)}.cu").write_text(source(header, spec))
        state = np.fromfile(path, spec["dtype"]).reshape(BATCH, 3, -1)
        np.savez(self.folder / "references" / folder_name(name), input_sha256=sha256(path),
                 **references(spec, state, model(spec["robot"], spec["robot"] not in FIXED)))
        self.record("prepare", name)

    def build(self, name, arch):
        """Compile a program; returns the seconds it took."""
        began_from = code_identity()
        import grid_codegen
        from grid_codegen.nvcc_flags import kernel_flags
        repo = Path(grid_codegen.__file__).parents[1]
        spec = self.matrix["programs"][name]
        program = self.folder / "programs" / folder_name(name)
        command = ["nvcc", *kernel_flags(), "-lineinfo", f"-arch=sm_{arch}", "-Xlinker", "--wrap=__cudaLaunchKernel",
                   f"-I{self.header(spec)[1].parent}", f"-I{repo / 'external' / 'GLASS'}", f"-I{repo / 'grid_codegen' / 'collision'}",
                   "-o", f"{program}.exe", f"{program}.cu"]
        began = time.monotonic()
        built = subprocess.run(command, capture_output=True, text=True)
        seconds = time.monotonic() - began
        Path(f"{program}.build.log").write_text(json.dumps(dict(argv=command, returncode=built.returncode, seconds=seconds))
                                                + "\n" + built.stdout + built.stderr)
        if built.returncode:
            raise RuntimeError(f"{name}: build failed, see {program}.build.log")
        self.record("build", name, began_from)
        return seconds

    def record(self, event, name, code=None):
        """Note the commit in use and the files of a program as they are now."""
        spec = self.matrix["programs"][name]
        kinds = PREPARED if event == "prepare" else BUILT
        self._append(dict(event=event, program=name, code=code or code_identity(),
                          files={kind: sha256(path) for kind, path in program_files(self.folder, name, spec).items() if kind in kinds}),
                     "provenance.jsonl")

    def _append(self, record, name="ledger.jsonl"):
        with open(self.folder / name, "a") as ledger:
            ledger.write(json.dumps(record) + "\n")
            ledger.flush()
            os.fsync(ledger.fileno())

    def execute(self, name, slots, mode):
        """Run one program once. Its folder must not exist yet."""
        spec = self.matrix["programs"][name]
        execution = f"{name}@{slots}-{mode}"
        folder = self.folder / "executions" / folder_name(execution)
        files = program_files(self.folder, name, spec)
        executable, header, state = files["executable"], files["header"], files["input"]
        token = secrets.token_hex(16)
        folder.mkdir()
        argv = [str(executable), token, str(state), str(folder / "output.bin"), "checked" if mode == "memcheck" else "guarded"]
        if mode == "memcheck":
            argv = [*sanitizer_command(), "--log-file", str(folder / "sanitizer.log"), *argv]
        stamp = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")
        self._append(dict(event="start", execution=execution, token=token, argv=argv, time=stamp(),
                          executable_sha256=sha256(executable), header_sha256=sha256(header), input_sha256=sha256(state)))
        env = {k: v for k, v in os.environ.items() if not k.startswith("GRID_")}
        began = time.monotonic()
        with open(folder / "stdout.log", "w") as out, open(folder / "stderr.log", "w") as err:
            code = subprocess.run(argv, stdout=out, stderr=err, env=dict(env, GRID_WORKSPACE_TIMESTEP_SLOTS=str(slots))).returncode
        self._append(dict(event="finish", execution=execution, token=token, returncode=code, time=stamp(),
                          seconds=round(time.monotonic() - began, 3),
                          files={p.name: sha256(p) for p in sorted(folder.iterdir())}))
        return code
