# CLAUDE.md — agent & contributor onboarding

Orientation for an AI agent (or a new human) working in this repo. Read this first, then the
deeper docs it points at. This file is tracked and authoritative for conventions; the gitignored
`docs/STARTUP_PROMPT.md` holds machine-local facts ONLY (GPU arch, RAM caps) — it is never a task
list, and current plans live in `docs/open-tasks/`.

## What GRiD is

A GPU-accelerated rigid body dynamics library. GRiD reads a URDF and **generates** optimized,
per-robot CUDA C++ (`grid.cuh`) implementing forward/inverse dynamics, their analytical gradients,
second-order derivatives, kinematics, centroidal quantities, and a trajectory-optimization
`grid_plant` layer. Every algorithm exists on **two surfaces tested for numerical agreement**: a
numpy oracle in `RBDReference` (validated against Pinocchio) and the generated CUDA kernels
(validated against that oracle). Keep that invariant sacred.

## Layout

- `grid_codegen/` — the code-generation engine (the heart of GRiD); emits `grid.cuh` AND the
  checked-in generated regions of `bindings/grid_rbd/wrapper_template.cu` (C-ABI bodies,
  kernel_max_threads table, mjx twins, JAX-FFI handlers, torch op bodies + op table — via
  `wrapper_body_gen.py`; the JAX/torch plant tails — via `grid_codegen/wrapper_plant_gen.py`)
  and of `bindings/src/_core.cpp` (the pybind method bodies + mjx accessors — via
  `core_body_gen.py`), all driven by the one `abi_specs.py` table. Regenerate with
  `.venv/bin/python -m grid_codegen.wrapper_body_gen` / `-m grid_codegen.core_body_gen`; never
  hand-edit inside the BEGIN/END markers. Includes
  `grid_codegen/collision/` (collision-geometry SDF header + spherized assets for two-tier `config_free`).
- `external/` — the peer-product submodules `GLASS/`, `RBDReference/`, `URDFParser/` (GPU linear
  algebra, Pinocchio-validated reference dynamics, URDF parsing). **Four separate peer products** with
  GRiD, all under `A2R-Lab`; grouped here so the top level stays about GRiD itself.
- `bindings/` — the `grid-rbd` Python package: `register_robot(...)` → numpy / jax / torch handles.
  Agent-facing API tour: `bindings/examples/AGENT_INTEGRATION_GUIDE.md`.
- `examples/` — start here: `examples/notebooks/` (Python-wrapper walkthroughs, the "start here" track;
  see `examples/README.md`), `examples/codegen/` + `examples/cuda/` (generate + validate walkthroughs).
- `test/` — pytest suites (see markers below); `test/cuda_equivalents/` (CUDA equivalence runners),
  `test/python_wrappers/` (jax/torch), `test/benchmarks/` (timing harness + orchestration scripts).
- `docs/source/` — Sphinx docs (published to https://a2r-lab.org/GRiD/).
- `docs/agent_debugging_guide.md` — **the** debugging bible: enumerated bug classes (smem init,
  beta==0 output-reads, reduction nondeterminism, false-positive racecheck, …). Append learnings here.
- `docs/open-tasks/` — gitignored planning docs / SSOT ledgers (local-only, survive across sessions).

## Generate code

```bash
bash install/base_install.sh && source .venv/bin/activate      # single `pip install -e .` + `grid-generate` CLI
grid-generate path/to/robot.urdf [-f | -p] [-t EE_JOINT] [-n NAMESPACE] [-c] [-d]
.venv/bin/python examples/codegen/generate_iiwa14.py             # fixed-base example
.venv/bin/python examples/codegen/generate_go2_floating.py       # floating-base example
```

Always use `.venv/bin/python` (never bare `python`). The editable install puts `grid_codegen`,
`URDFParser`, `RBDReference`, and `grid_rbd` on the venv path, so no `PYTHONPATH` is needed. Box CUDA
arch: `sm_120`/`compute_120` (per-machine notes belong in the gitignored `docs/STARTUP_PROMPT.md`).
Generated artifacts are content-keyed. Diagnose cache identity before removing a
cache entry; do not clear shared caches while another worker may be using them.

## Test

```bash
.venv/bin/python -m pytest -q                                   # full suite
.venv/bin/python -m pytest -m cuda_equivalence -q               # CUDA-vs-numpy equivalence (needs a GPU)
.venv/bin/python -m pytest -m python_wrappers -q                # jax/torch handles (needs GPU + grid-rbd)
.venv/bin/python -m pytest -m pinocchio_equivalence -q          # numpy oracle vs Pinocchio (CPU)
```

Markers: `pinocchio_equivalence`, `cuda_equivalence`, `python_wrappers`, `floating_base`,
`robot_smoke`, `gpu_proof`, `notebooks`, `developer_only`. Robot URDFs and launch profiles live in
`grid_assets/` (`robots/`, `launch_configs/`; renamed from `config/` 2026-10-14 — a repo-only package that
never ships in the wheel). `make test-cpu` runs the SAME file list as CI's cpu-lane; `make verify` = the
everyday-policy receipt verify. The capable-box suite floor (`test/conftest.py::_ENV_GUARD_SKIP`) is pinned
to the harness's real skip strings by `test/test_suite_floor.py`. GPU test outcomes are captured in a signed
`gpu-proof.json` receipt (launcher: `test/run_validation.py`) that CPU-only CI verifies against the committed
test fingerprints (red when correctness inputs change without a refreshed receipt).
Main requires a receipt whose collection EQUALS `test/gpu-proof-tests.txt` (policy
`required_test_manifest`); diagnostic smoke receipts do not replace that evidence. A release needs one fresh full run
verified under the RELEASE policy. pytest-gpu-proof is pinned at 0.5.3 (`install/requirements-dev.txt`, CI installs
the same pin): the driver takes its BASE carry verdicts from the tool's `plan_carry` (ancestry, receipt and per-shard
dirty flags, narrow fingerprint) and only demotes on top (oracle pin, recorded failures, wrapper fingerprint schema,
cuda byte-neutrality); `gpu-proof merge --verify-inputs` authenticates every shard receipt; the merged receipt is
verified under the everyday policy right after the merge (tree still byte-clean), before the launcher promotes it; and
a refresh with zero stale shards whose RECEIPT-LEVEL fingerprint moved (driver / pyproject / manifest edit) re-runs the
cheapest carried wrapper module so the merge can re-sign at HEAD (§7.z45). After a reviewed collection change,
plan the manifest (`test/run_split_suite.py --plan-manifest test/gpu-proof-tests.txt`)
from the primary GPU's authoritative collection and commit it BEFORE recording.
The full launcher checks exact scope before any builds. This avoids a preliminary
recording merely to discover IDs; the manifest remains a fingerprint path.

Prefer the crash-isolated split driver for full GPU passes:
`test/run_validation.py` (the receipt launcher) strips `GRID_*` from its env and sets its own
(`GRID_SPLIT_RESOURCE_PROFILE=serial`, one compile-pool worker, one GPU shard,
and `GRID_RBD_BUILD_JOBS=2`, by default). Prewarm finishes before shards start, so inline
compiles cannot overlap the pool. Admission reserves 14 GiB plus a predicted
whole-process allowance from identity-qualified history and conservative class
floors (6/8/12/16 GiB, plus the 1.3 margin; see `resource_history.py`); insufficient memory
creates a resumable PAUSE, including for the first job. This is conservative
admission, not a hard RSS limit or protection against later external pressure.
Tests that deliberately exercise concurrent builds retain their internal
concurrency; the two-unit cap is per build, not a global process limit.
It refuses a dirty tree and requires HEAD
unchanged for the whole run — the main checkout must stay BYTE-CLEAN (no edits, docs included, no
commits) until it prints "Recording complete" (use a worktree for side work).
`test/run_split_suite.py` runs `python_wrappers` as per-module shards (compile-warm
phase + one pytest subprocess per module — one module's abort can't eat the rest;
`--changed-only` skips modules whose input fingerprint matches the last green run)
and, with `--domains wrappers,cuda`, partitions `cuda_equivalents` into granular
node-id shards with module boundaries and robot/base units for the costly
integrator, output-spill and kinematics modules (rolling duration estimates;
never `-k` — explicit node-id lists with a set-equality completeness gate). Runs
are pausable: `touch <out>/PAUSE` stops cleanly between shards, Ctrl-C/SIGTERM
stops within one, and `--resume <out>` continues without re-running completed
shards. `test/run_validation.py --execute` (or the thin ad-hoc wrapper `SPLIT=1 test/run_gpu_proof.sh`) drives both domains and merges + re-signs
all shard receipts into the same repo-root `gpu-proof.json` the monolithic path
writes (`SPLIT_RESUME=<out>` to continue an interrupted pass). CPU-only gates for
the partition logic live in `test/test_split_partition.py`.
Compiles run through a RAM-aware parallel pool (`test/compile_sched.py`): Phase A
wrapper `.so` warms and CUDA flagship, integrator and second-order smoke pre-warms
(`test/prewarm_cuda_flagship.py` — reuses the tests' actual builders and cache keys;
`--inventory --node-ids test/gpu-proof-tests.txt --out inventory.json` inspects
integrator/SO hits without compiling) execute as admission-controlled parallel
workers (predicted peak RSS from a rolling ledger at `test/.split_suite/compile_rss.json`
— schema 2 since 2026-10-10: the job's whole process TREE is sampled, because
`/usr/bin/time -v`'s ru_maxrss reports only the largest single child and under-predicted a
multi-unit build ~4x; the ledger also keeps wall time so each consumer's heaviest job
launches first — conservative default + margin + MemAvailable floor). Direct
driver invocations retain the historical overlap profile by default; a shard only waits for its own compile
jobs, so the pool is the sole writer of a cache key until that shard starts (the
unlocked cache writers are never raced; a mimic robot's cells share one header and
fold into one serial job). A wrapper module's robots reach the pool from the
driver's `WARM_MANIFEST` or from the build requests recorded on the module's last clean
shard (`test/build_ledger.py`, stored in `test/.split_suite/wrapper_builds.json`), and a
native test that compiles its own program does it through `cached_nvcc_run`
(`test/cuda_equivalents/command_cache.py`), never a bare `subprocess.run([nvcc, ...])`.
`GRID_SPLIT_COMPILE_JOBS` sizes the pool (default 5;
`0` = legacy serial inline warm). The tracked primary receipt launcher selects
the conservative serial profile by default. Its opt-in `--resource-profile
bounded-overlap` uses one shared memory-admission authority for two pool builds
and one whole shard, including inline compilation, with two compiler units per
build. With that profile or `adaptive`, `--compile-slots N`, `--build-jobs N` and
`--memory-cap GIB` change the slots, the units per build and a ceiling on held
allowances (`GRID_SPLIT_MEMORY_CAP_GIB`; it lowers the budget, never raises it);
resume must repeat them. `--print-resources` reports cores, memory, budget and
both profiles' settings without compiling. A third profile,
`adaptive`, charges measured per-class peaks, scales the reserve and the build
width to the machine and waits under memory pressure (`RELEASING.md`); its
`--shard-jobs N` runs N GPU shards at once, and it recorded the 0.7.5 release
receipt with three. A test must not write inside the checkout: a shard that
finishes meanwhile records a dirty tree and the release verify refuses it
(resume re-runs those shards). Require a cold pilot before choosing
bounded overlap for a release. Pressure drains
owned work, never peers. Resume preserves the profile; serial fallback starts
a fresh full run without carried outcomes. See `RELEASING.md` for admission,
pause/resume and fallback provenance.
**Receipt policies (two-tier, user decision 2026-08-20).** The committed
`gpu-proof.json` goes stale — and CI's verify-receipt job goes RED — the
moment a push touches the correctness inputs listed in `pyproject.toml`
(generator, bindings, peer gitlinks, configuration, and GPU harness). Website
wording/figures are excluded: committed documentation-only descendants retain
the evidence. Do not edit or commit anything during an active split pass.
That red is by design, and the fix is a refresh or a full pass:
- **Everyday** (`test/gpu-proof-policy.yaml`, `allow_carried: true`):
  the everyday refresh (`test/run_validation.py --execute`; ad hoc: `SPLIT=1 SPLIT_REFRESH=1 test/run_gpu_proof.sh`) re-runs ONLY the shards
  whose narrow fingerprints changed vs the committed receipt and CARRIES the
  rest (`gpu-proof merge --carry-from`); commit the refreshed receipt and CI
  goes green — minutes-to-hours, not the full pass. A carried shard attests
  "these tests, whose files are unchanged, passed at an ancestor commit ≤30
  days old"; cross-cutting codegen/bindings changes are NOT re-proven by
  carry. `GRID_SPLIT_REFRESH_DRY=1` previews the stale/carried plan.
- **Release** (`test/gpu-proof-policy-release.yaml`, `allow_carried: false`):
  refuses carried shards outright, so a release receipt requires ONE fresh
  full `SPLIT=1` pass at the release tip — every shard executed at that exact
  commit. Verify with `--policy test/gpu-proof-policy-release.yaml`.
Internals a maintainer should know: stale shard NAMES are recycled into the
fresh partition automatically (the carry contract has no "superseded" state),
a deleted test module forces a full pass, and both compile caches are
CONTENT-keyed (header/source bytes), so byte-identical codegen edits cost
seconds of regeneration, never an nvcc rebuild.

## Durable engineering conventions

- **Single-block per kernel/robot, always** — no multi-block / cooperative groups. Big-robot
  performance comes from in-block parallelism only.
- **Thread-count invariant** — a kernel's output must be identical at 1 / 32 / any thread count.
  Test it. Floating-base reductions must also be **run-to-run bit-deterministic** (fixed-order sums).
- **Byte-identical codegen discipline** — a refactor that shouldn't change emitted code must produce
  a byte-identical `grid.cuh` (regen before/after + `diff`; harness:
  `.venv/bin/python tools/byte_gate.py <outdir>` — 8 representative cells, sha256 per cell). Never
  advance on a non-identical diff without a CUDA-equivalence sign-off.
- **Fix, don't guard** — no `xfail`/`skip`/defensive guards; fix the root cause.
- **Physics**: gravity `-9.81`; Pinocchio is authoritative. Prefer extending GLASS primitives over
  working around them (GLASS is first-party).
- **The bindings `robot.so` is a multi-unit build (2026-10-09).** `bindings/grid_rbd/wrapper_template.cu`
  stays ONE fenced file (`// [[unit: <family>]]` … `// [[unit: end]]`, `surface: jax|torch` tags, preludes);
  `grid_rbd._units` splits it into `wrapper_core.cu` + one unit per family (`abi_specs.FAMILIES` /
  `FAMILY_OF`), `_compile._build_units` compiles them `-c` in a pool (`GRID_RBD_BUILD_JOBS`, default
  `min(8, cores, MemAvailable/3 GB)`) and host-links with `-Xfatbin -compress-all`; objects are cached
  per unit under `<cache_dir>/objects/`. Invariants the tests enforce: the core unit references NO
  kernel (registration, ceiling table, torch impls, JAX handlers live in the owning family unit);
  the torch op-namespace key is a CORE-ONLY flag; every template line lands in exactly one unit.
  Generated regions carry their fences (wrapper_body_gen / wrapper_plant_gen); hand-written blocks
  carry hand fences — a new hand-written launch site MUST be fenced into its family or the core
  referee fails. Numbers: iiwa14 101 s (was 11 min), go2 128 s (was 15), g1 366 s (was 53), 12–15 GB
  per 8-unit humanoid build. Never `--split-compile` the test runners (user ruling); the bindings
  knob `GRID_RBD_SPLIT_COMPILE` is opt-in and content-keyed. Full learnings:
  `docs/agent_debugging_guide.md` §7.z43/§7.z44, design: `docs/design_history/compile_time_arc_2026-10.md`.
- **A TU compiles every kernel it address-takes.** The header's aggregate `init_grid_kernel_attrs`
  registers everything (incl. bench-only `_single_timing` twins); library and test code must register
  per algorithm through `init_grid_kernel_attr_<algo>_checked` for what it actually launches (3x on
  the bindings). The CUDA test runners do the same since 2026-10-10 (`init_grid_streams` + per-RUN-token
  twins; referee `test/test_runner_registration.py`): the h1_2 second-order cell went 3021 s / 15 GB →
  81 s / 2.1 GB, and a mimic robot's flagship cells (one full shared header) no longer each compile
  the whole robot. A NEW runner must register per algorithm too, never `grid::init_grid<T>()`.
- **Big floating-base builds are mjx-dominated.** On a floating, non-mimic robot GRiD also emits a
  MuJoCo-convention ("mjx") twin of each kernel; the second-order twins used to dwarf their pin
  kernels (`idsva_so_world_frame` twin was **28x** raw, cut to 5.5x by rolling, then to **2.42x** by
  block-parallelizing the epilogue; `fdsva_so` **1.41x**; first-order twins ~1.0x). That — not
  second-order kernel size — is why humanoid builds OOM. To shrink the mjx epilogue: it assembled each
  output slab in PER-THREAD register arrays (nv²-sized) that spilled to local memory; block-sharing
  them + spreading each op across the block removed the spill (both smaller AND faster) — see
  `docs/agent_debugging_guide.md` §1u. Build pin-only with `enable_mujoco_kernels=False`
  (`register_robot` / `gen_all_code`), or `GRID_ENABLE_MUJOCO_KERNELS=0` for a whole codegen
  session; an explicit argument always beats the env var. The CUDA equivalence suite defaults to
  pin-only (`test/cuda_equivalents/conftest.py`) — it exercises no mjx path, and that alone took a
  go2-floating second-order cell from 175 s to 20 s.
- **Verify yourself** before committing — re-run the sanitizers / equivalence / poison harness; don't
  trust a subagent's "done" (subagents can lose Bash mid-run).
- **Git**: short single-line commit messages, no Co-Authored-By footer; path-scoped `git add` (never
  `-A`/`.`); submodules committed/pushed before the parent pointer bump; push only when asked.

## Deeper reading

`docs/source/user_guide/concepts/{design_principles,codegen_architecture,resource_tier_system}.rst`
for the codegen architecture (the `*_inner`/`*_device`/`*_kernel`/host layer stack, the shared-memory
tier/spill system) and `docs/agent_debugging_guide.md` for the accumulated bug classes.
