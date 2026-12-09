# GRiD Benchmarks

Performance comparison of GRiD vs. Pinocchio vs. MJX across 14 core algorithms,
for `iiwa14`, `baxter`, `go2`, `g1`, and `h2_plus` robots in fixed and
floating-base configurations.

The 14 rows are the first-order set (`inverse_dynamics`, `minv`, `forward_dynamics`,
`aba`, `crba`, `inverse_dynamics_gradient`, `forward_dynamics_gradient`,
`end_effector_pose`, `end_effector_pose_gradient`, `end_effector_pose_hessian`)
plus the second-order set of 4 algorithms, 3 rows per cell (`idsva_so`,
the dispatched winner; `idsva_so_body_frame`; `idsva_so_world_frame`;
`fdsva_so`). The two IDSVA-SO variants are mathematically equivalent and ship
side-by-side so the table shows the body-vs-world crossover; `idsva_so` itself
is the codegen-time dispatcher (body-frame for fixed-base, world-frame for
floating-base; the published crossover numbers are on the site's release
measurements page).

---

## Quick Start

All commands use the project virtualenv.  Create it once if it does not exist:

```bash
bash install/developer_install.sh
```

That script creates `.venv`, installs GRiD editable with every backend
(`jax[cuda12]`, a cu128 torch wheel), the Pinocchio oracle from
`install/requirements-dev.txt` (`pin<4` via cmeel; the `[dev]`
extra alone is `[all]` + pytest and does not bring Pinocchio), `frax`, and
builds CppADCodeGen from source into `/usr/local` so the codegen-accelerated
Pinocchio paths (inverse_dynamics / minv / aba / forward_dynamics / crba /
inverse_dynamics_gradient / forward_dynamics_gradient) populate; without
CppADCodeGen those algorithms appear as null in the Pinocchio results. See
*Prerequisites* below for the pieces no script installs (MJX, BARD).

Then run benchmarks:

```bash
# Full suite (GRiD + Pinocchio, all robots, fixed + floating):
.venv/bin/python test/benchmarks/run_benchmarks.py

# Include MJX:
.venv/bin/python test/benchmarks/run_benchmarks.py --baselines grid pinocchio mjx

# Just GRiD, one robot (per-exe path: one TU/exe/process per algo, RAM-safe + crash-isolated):
.venv/bin/python test/benchmarks/per_algo_bench.py --robot iiwa14 --base fixed

# Just Pinocchio, one robot:
.venv/bin/python test/benchmarks/baselines/pinocchio/run.py --robot iiwa14 --base fixed

# Just MJX, one robot:
.venv/bin/python test/benchmarks/baselines/mjx/run.py --robot iiwa14 --base fixed

# Re-use cached binaries (skip recompile):
.venv/bin/python test/benchmarks/run_benchmarks.py --no-recompile
```

Results are saved to `test/benchmarks/results/` (gitignored); the report
`test/benchmarks/benchmark.md` is generated locally by `generate_report.py`
(its default output) and is not tracked either. The curated numbers that ship
come from the release pipeline under `release/`.

---

## Prerequisites

### GRiD (CUDA)

CUDA Toolkit and `nvcc` must be on `PATH`.  These are already required to use GRiD itself.

```bash
nvcc --version   # should print CUDA release info
```

GRiD uses a vendored `glass` SIMT linalg helper subset that needs no extra
SDK. The cuBLASDx-backed `glass-nvidia` path was removed before the 0.5.0
release; `docs/design_history/cublasdx_removal_design.rst` records the
rationale and the `archive/last-cublasdx` git tag keeps the historical code
path.

### Pinocchio (CPU)

Pinocchio comes from `install/requirements-dev.txt` (`pin<4`, `cmeel-eigen`,
`cmeel-urdfdom<5`), which `install/developer_install.sh` installs. It is not
part of the `[dev]` extra (`[dev]` = `[all]` + pytest); on a hand-rolled venv
run `pip install -r install/requirements-dev.txt` yourself.

Verify:

```bash
.venv/bin/python -c "import pinocchio; print(pinocchio.__version__)"
```

#### CppADCodeGen

CppADCodeGen is recommended for an apples-to-apples comparison. The codegen-
accelerated algorithms (inverse_dynamics, minv, aba, forward_dynamics, crba,
inverse_dynamics_gradient, forward_dynamics_gradient) require CppADCodeGen
headers.  The benchmark runner detects availability automatically; if the
headers are not found, those algorithms are silently reported as null and the
direct-API algorithms
(end_effector_pose, end_effector_pose_gradient, idsva_so_body_frame, idsva_so_world_frame) still run.
The dispatched `IDSVA_SO` row mirrors whichever variant the codegen picked.
FDSVA_SO has no Pinocchio equivalent and is GRiD-only.

Two install routes work; the runner (`baselines/pinocchio/run.py::has_cppadcg`)
finds either via `pkg-config --exists cppadcg` or `cppad/cg.hpp` under the
venv's `cmeel.prefix`:

- The default route is what `install/developer_install.sh` does (skip with
  `SKIP_CPPADCG_INSTALL=1`): `apt-get install libcppad-dev cmake`, then clone
  CppADCodeGen into `.cache/CppADCodeGen` and `cmake`/`make install` it to
  `/usr/local`.
- The pip route installs into the same venv as Pinocchio:

  ```bash
  .venv/bin/pip install cmeel-cppadcodegen
  ```

  This drops `cppad/cg.hpp` into `.venv/lib/pythonX.Y/site-packages/cmeel.prefix/`.

Either way, bust the pinocchio binary cache after installing so the rebuild
picks up `-DHAVE_CPPADCG`:

```bash
rm -rf .grid_build_cache/cuda/pinocchio_benchmarks
```

#### Pinocchio C++ binding for the equivalence suite (`pin_so_ext`)

The `external/RBDReference/` suite uses Pinocchio's C++ implementation
as the golden oracle for RBDReference + CUDA equivalence tests
(particularly for second-order derivatives, where Python Pinocchio's
SO API is not directly comparable). This binding is built automatically
by `install/developer_install.sh` and on first import of the suite via
`setuptools`.

Requirements (what `developer_install.sh` installs: `pkg-config g++
libeigen3-dev liburdfdom-headers-dev` via apt, `pybind11` via
`requirements-dev.txt`; the `pin` wheel's `pinocchio.pc` lives under the venv's
`cmeel.prefix`, so the script points `PKG_CONFIG_PATH` there):

```bash
# Verify pinocchio's pkg-config resolves (with PKG_CONFIG_PATH set as the script does):
pkg-config --modversion pinocchio

# pybind11 is in requirements-dev.txt but confirm:
.venv/bin/python -c "import pybind11; print(pybind11.__version__)"
```

If `pkg-config pinocchio` does not resolve, the binding's `setup.py` falls back
to the cmeel prefix in the same venv.

To verify that the binding builds and runs:

```bash
# Builds pin_so_ext on first run (~30s); subsequent runs are cache hits.
.venv/bin/pytest external/RBDReference/tests/test_second_order_pinocchio_equivalence.py -k iiwa14 -x
```

The most common build errors and their fixes:

| Error | Fix |
|---|---|
| `pkg-config: command not found` | install pkg-config |
| `Pinocchio.hpp: No such file` | `pkg-config --cflags pinocchio` is empty; install `libpinocchio-dev` or activate the cmeel venv |
| `python.h: No such file` | install `python3-dev` (matching the venv's Python version) |

### MJX (GPU via JAX)

MJX requires JAX with GPU support and MuJoCo:

```bash
.venv/bin/pip install mujoco mujoco-mjx
.venv/bin/pip install --upgrade "jax[cuda12]"   # adjust for your CUDA version
```

Verify:

```bash
.venv/bin/python -c "import mujoco.mjx; import jax; print(jax.devices())"
```

MJX is not run by default; pass `--baselines mjx` explicitly.  MJX is also skipped on
Jetson/unified-memory platforms since JAX/XLA is not optimized for that architecture.

### CPU frequency locking (Linux; optional, recommended for Pinocchio)

Locking the CPU to the performance governor removes frequency-scaling noise from
Pinocchio timings.  The benchmark runner attempts this automatically via `sudo`:

```bash
# One-time setup (passwordless sudo for cpupower):
echo "$USER ALL=(ALL) NOPASSWD: /usr/bin/cpupower" | sudo tee /etc/sudoers.d/cpupower

# Alternatively, use the repo-bundled script:
sudo bash test/benchmarks/setCPU.sh
```

If unavailable, the benchmark still runs, with noisier timing.
On macOS / Windows, CPU freq locking is not supported and a warning is printed.

---

## Understanding the Results

### With-Memory vs. Compute-Only (GRiD)

| Label | Measures |
|-------|----------|
| with-memory | Full round-trip: `cudaMemcpy` host to device + kernel + `cudaMemcpy` device to host |
| compute-only | Kernel only (data already on GPU) |

On Jetson (unified memory), `cudaMemcpy` is a no-op: with-memory ≈ compute-only.
Compare on compute-only numbers in the Jetson appendices.

### Single vs. Batch

| Label | Measures |
|-------|----------|
| single (1) | One state, kernel loops internally for `TEST_ITERS` reps; minimizes launch overhead |
| batch (N) | Host loop launches N parallel states on the GPU |

### codegen vs. direct (Pinocchio)

| Label | Measures |
|-------|----------|
| codegen | CppAD-generated C code compiled to a shared library; the fastest Pinocchio path |
| direct | Direct Pinocchio C++ API; used for algorithms without codegen support |

### MJX Algorithm Coverage

MJX exposes a subset of algorithms via `mujoco.mjx`:

| Algorithm | MJX Function | Notes |
|-----------|-------------|-------|
| inverse_dynamics | `mjx.inverse()` | RNEA |
| forward_dynamics | `mjx.forward()` | Full forward dynamics |
| end_effector_pose | `mjx.kinematics()` | Forward kinematics |
| inverse_dynamics_gradient | `jax.jacobian(mjx.inverse)` | AD through RNEA |
| minv, crba, aba, forward_dynamics_gradient, idsva_so_body_frame, idsva_so_world_frame, fdsva_so | none | Not available in MJX |

MJX uses `jax.vmap` for batching and `jax.block_until_ready()` to ensure GPU completion
before stopping the timer. The first two calls (JIT compilation + GPU warm-up) are discarded.

### ABA vs. FD (GRiD forward dynamics)

GRiD has two forward dynamics implementations:
- `forward_dynamics`: the Minv + RNEA composition.
- `aba`: the Articulated Body Algorithm, an independent implementation.

Both are benchmarked and shown separately.

---

## g1 EE Rows

The G1 humanoid has two distinct EE use cases:

| Label | Frame (GRiD) | Frame (Pinocchio/MJX) | Use case |
|-------|-------------|----------------------|----------|
| `g1` (arm) | `right_hand_palm_joint` | `right_rubber_hand` | Manipulation |
| `g1-foot` | none (no fixed ankle joint) | `right_ankle_roll_link` | Locomotion |

Both appear as separate rows in EE kinematics sections of the generated `benchmark.md`.

---

## Reproducing the Multi-Version Comparison

Side-by-side benchmark of two GRiD versions vs three external GPU/CPU
references: pre-GLASS (git ref `d2c0d18`, the last commit before the GLASS
work), glass (HEAD with pure-SIMT GLASS), pinocchio (CPU codegen),
mjx (MuJoCo MJX on JAX-GPU), and frax (Frax on JAX-GPU,
https://github.com/danielpmorton/frax). The orchestrator manages a separate
git worktree for the pre-GLASS column. MJX exposes
inverse_dynamics/forward_dynamics/end_effector_pose/inverse_dynamics_gradient;
Frax exposes inverse_dynamics/forward_dynamics/crba/minv; the others render `—`.

### Prerequisites on a fresh machine

```bash
# 1. Clone with submodules (the pre-GLASS worktree is created by the harness, see below).
git clone --recursive https://github.com/A2R-Lab/GRiD.git
cd GRiD

# 2. Developer install: venv, every backend, Pinocchio + CppADCodeGen, frax
#    (same as Quick Start above).
bash install/developer_install.sh

# 3. CUDA toolkit + nvcc on PATH (required for all GRiD columns).
nvcc --version

# 4. MuJoCo MJX for the mjx column — installed by no script (skip with --columns if not wanted).
.venv/bin/pip install mujoco mujoco-mjx
.venv/bin/python -c "import mujoco.mjx; import jax; print(jax.devices())"

# 5. frax is installed by developer_install.sh; verify:
.venv/bin/python -c "import frax; print('frax OK')"
```

The pre-GLASS column needs no manual checkout: `run_multi_version.py`
(`setup_pre_glass_worktree`) runs `git worktree add --detach <path> d2c0d18`
from this checkout, initialises that worktree's submodules, and reuses it on
later runs (warning if its HEAD drifted). The path is
`$GRID_PRE_GLASS_WORKTREE` / `--worktree-path` (default
`../GRiD-A2R-pre-glass`); `--skip-setup` assumes it already exists.

### Running the sweep

```bash
# Where the d2c0d18 worktree gets created (defaults to ../GRiD-A2R-pre-glass).
export GRID_PRE_GLASS_WORKTREE=../GRiD-A2R-pre-glass

# Single robot/base (fastest, ~5 min on iiwa14_fixed):
.venv/bin/python test/benchmarks/run_multi_version.py \
    --robots iiwa14 --bases fixed

# Full sweep (~1.5 hours on an RTX 5090 per docs/source/contributing/benchmarks.rst;
# dominated by the g1 pinocchio cppadcg compile):
.venv/bin/python test/benchmarks/run_multi_version.py

# Skip a specific (robot, base) combo (e.g. if it hangs the compiler):
.venv/bin/python test/benchmarks/run_multi_version.py --skip iiwa14_floating

# Bump iter counts for more stable medians on fast/noisy hardware
# (default: 10000 inner reps for single-call, 100 outer reps for batch on GRiD/Pin,
#  500 reps on MJX/Frax). 5x bumps roughly 5x the run time:
.venv/bin/python test/benchmarks/run_multi_version.py \
    --single-call-iters 50000 --batch-iters 500
```

### Stability flags

| Flag | Default | When to bump |
|---|---|---|
| `--single-call-iters N` | 10000 (GRiD/Pin) | Single-call timings show high variance; bump to 50k+ for sub-µs algos |
| `--batch-iters N` | 100 (GRiD/Pin), 500 (MJX/Frax) | Batch medians noisy; bump 5–10× |
| `--pin-num-threads N` | auto (physical cores) | Sets Pinocchio's internal CPU_THREADS_GLOBAL. Auto-detect picks physical cores (not logical/SMT siblings, which hurt for batched-same-function workloads). Override if auto-detection is wrong (`PIN_PHYSICAL_CORES` env var also works). |
| `--no-rdc` | off | ptxas hangs on floating-base; first thing to try |
| `--no-licm-barrier` | off | ptxas still hangs after `--no-rdc`; strongest hammer |
| `--fixed-only` | off | Skip every floating-base combo (shortcut for `--bases fixed`). Run fixed first to get clean data, then revisit floating with the slow compile. |
| `--skip iiwa14_floating` | none | Exclude specific robot/base combos that are broken on your machine |

### Pinocchio parallelism

The Pinocchio runner uses two layers of parallelism: an outer subprocess fan-out (one per algo, for parallel cppadcg JIT compile) and an inner thread pool (`CPU_THREADS_GLOBAL` worker threads splitting the batch loop across timesteps). To avoid CPU oversubscription, the outer fan-out is `max(1, physical_cores / internal_threads)`. With the default `internal_threads = physical_cores`, that is 1 subprocess at a time (each gets all cores). Override via the `PIN_MAX_WORKERS` env var for more parallelism (e.g. when JIT compile dominates and the batch run is fast).

### Orchestrator steps

1. Creates a worktree at `$GRID_PRE_GLASS_WORKTREE` checked out to `d2c0d18`
   with the pinned submodule SHAs (idempotent; reuses it if it already exists).
2. Runs each requested column for each robot/base (pre-glass is fixed-base only).
3. Writes per-column JSONs into `test/benchmarks/results/comparison/` with names
   like `iiwa14_fixed_grid_pre_glass.json`, `iiwa14_fixed_grid_glass.json`, etc.
4. Merges them into `benchmark_multi_version_<host>.json` and renders
   `test/benchmarks/benchmark_multi_version.md` with four columns + speedup
   ratios.

### Reading the report

- The glass/pre column is the N=256 compute-only ratio. `> 1.00×` means HEAD is
  faster than the pre-GLASS baseline; `< 1.00×` means HEAD regressed on that algo.
- Floating-base rows show `—` in the pre_glass column (the harness does not
  support it at `d2c0d18`).

### Caches

Each version uses its own `.grid_build_cache/cuda/` directory
under its respective worktree (the pre-GLASS harness still writes its own
cache location under its worktree), so codegen + binary caches do not
collide. Pass `--no-recompile` to reuse cached binaries on rerun.

### ccache

ccache gives a large iteration speedup and is strongly recommended. Both the
GRiD nvcc compile and the Pinocchio g++ compile transparently route through
`ccache` if it is on `$PATH`. Install with `sudo apt install ccache` (or
`brew install ccache`).

The first compile populates the cache; subsequent compiles with the same
preprocessed source + flags are cache hits and skip the heavy ptxas /
Eigen-template work entirely, typically going from tens of seconds to
under a second per compile. It is most useful when:

- Clearing `.grid_build_cache/cuda/` (or only its `pinocchio_benchmarks/`)
  when the underlying `.cu` / `.cpp` source has not changed.
- Iterating on the harness Python code without touching codegen output.

Disable per-binary with `GRID_NO_CCACHE=1` (GRiD) or `PIN_NO_CCACHE=1`
(Pinocchio). Inspect cache stats with `ccache -s`; clear with `ccache -C`.
The default cache size is 5 GB; bump it when caching many builds:
`ccache -M 20G`.

---

## Overnight timing run

`timing_night.sh` runs the release timing work as one resumable job on a quiet
GPU. Its stages are the gap cells of the release matrix (the Frax
floating-base RNEA and FD gradients, the `grid_cuda` end-effector pose
gradient and the BARD end-effector pose gradient), the release re-collection
of `release/README.md` (core and wrappers at 300 samples, the table at 30
samples under the fp32-fd-warnings policy, the CPU and tensor baselines on
the core operations), the fused control-step microbench
(`examples/cuda/fused_control_step/build_and_time.sh`, recorded as skipped
when the example is absent) and a CPU-only diagnostic report. Before each collection and the microbench, the script checks GPU utilization,
memory use and active compute processes. A busy GPU aborts the run. Each capture and each stage leaves a done
marker under `<out>/markers/`, so a rerun skips completed work; an
interrupted capture is set aside, never merged.

The script holds no lock. The maintainer coordinates other projects' timing
before launching it.

```bash
# Plan and job counts only; nothing runs and nothing is written.
bash test/benchmarks/timing_night.sh --dry-run

# Launch in a quiet window (results under test/benchmarks/results/timing_night_<UTC date>/).
OUT=test/benchmarks/results/timing_night_$(date -u +%Y%m%d); mkdir -p "$OUT"
nohup bash test/benchmarks/timing_night.sh --out "$OUT" > "$OUT/night.log" 2>&1 &

# Continue an interrupted run, or run a subset of stages.
bash test/benchmarks/timing_night.sh --resume "$OUT"
bash test/benchmarks/timing_night.sh --stages gaps,tutorial
```

The run directory holds `provenance.json` (the collector's provenance plus the
stage list), one capture directory and log per collection, the microbench
JSON, `report/` and a final `summary.txt`. With the published repeat counts
(three process repeats, six batch sizes, 300 samples for core and wrappers,
30 for the table) the full run takes about eight to nine hours on the
release box: the core stage about two hours, wrappers about one and a half,
the table about four, the baselines and gap cells under one hour together.
The captures are inputs to the release pipeline, not website data: point
`docs/release_dataset.json` at the ones that replace published data and run
`docs/release_pipeline.py`.

---

## Results from a New Machine

1. Run the full suite on your machine:
   ```bash
   python test/benchmarks/run_benchmarks.py
   ```
2. Review `test/benchmarks/benchmark.md`, generated locally by
   `generate_report.py` and not tracked (gitignored, like `results/`).
3. Numbers that should ship go through the validation-gated release
   collector (`release/README.md`), not through this report; a new
   (robot, GPU) launch config is contributed via
   `grid_assets/launch_configs/README.md`.

---

## File Structure

Tuning and analysis tools beside the runners:

- `autotune_tier_matrix.py`: per-tier forced-probe matrix sweep; writes the launch config's `matrix` block
- `bake_by_n_bucket.py`: batch-switch bake (`ffi_bases_by_n`); `autotune_bake_from_logs.py`: re-bake surface overlays from sweep logs
- `collect_kernel_limits.py`: kernel limit collection (min_smem join for the matrix tool)
- `gpu_resident_timing.py`: GPU-resident/no-transfer timing; drives the workloads `jax_gpu_resident.py`, `torch_cuda_graphs.py` and their `_go2.py` twins as subprocesses and parses their timing lines
- `analyze_competitive.py` / `plot_benchmarks.py` / `run_competitive_gpu_baselines.sh`: competitive pipeline
- `run_tier_sweep_phased.sh`: phased tier sweep driver
- `timing_night.sh`: the resumable overnight release timing run (gap cells, re-collection, microbench, report)
- `release/`: the validation-gated release collector (see `release/README.md`)
- `test_*.py`: CPU gates over the pickers/specs/timing contracts and the release collector; these run in the CPU lane (`make test-cpu`)
- `BENCHMARK_METHODOLOGY.md`: how the numbers are taken


```
test/benchmarks/
├── README.md                    ← this file
├── run_benchmarks.py            ← main coordinator
├── per_algo_bench.py            ← per-exe GRiD orchestrator (one TU / exe / process per algo)
├── run_multi_version.py         ← multi-version comparison sweep (columns + baselines)
├── autotune_ffi.py              ← FFI-lane (bindings) launch-config autotuner
├── generate_report.py           ← JSON → benchmark.md (generated locally, gitignored)
├── timing_parser.py             ← shared output parser
├── baselines.json               ← committed curated baselines
├── setCPU.sh                    ← CPU frequency locking helper (Linux)
├── perf_regression_report.py    ← CI regression tool
├── results/                     ← GITIGNORED per-run JSON (and the generated *.md reports)
├── .gitignore
└── baselines/
    ├── grid/
    │   ├── run.py               ← GRiD runner library (PER_ALGO_SPECS)
    │   ├── timeGRiD_bindings.py ← bindings-lane timing script
    │   └── timeGRiD_common.h    ← shared timing header for the per-algo TUs
    ├── pinocchio/
    │   ├── run.py               ← Pinocchio runner
    │   ├── timePinocchio.cpp    ← timing program
    │   └── ReusableThreads/     ← submodule (plancherb1/ReusableThreads)
    ├── mjx/
    │   ├── run.py               ← MJX runner
    │   └── timeMJX.py           ← JAX/MJX timing script
    ├── frax/
    │   ├── run.py               ← Frax runner
    │   └── timeFrax.py
    ├── bard/
    │   ├── run.py               ← BARD (PyTorch CPU+GPU) runner
    │   └── timeBARD.py
    ├── curobo/
    │   ├── run.py               ← cuRobo runner
    │   └── timeCurobo.py
    ├── mujoco_warp/
    │   ├── run.py               ← MuJoCo Warp runner
    │   └── timeMujocoWarp.py
    └── util/
        ├── experiment_helpers.h
        └── getters/
            ├── GetResRNEA.hpp
            └── GettersDerivatives.hpp
```
