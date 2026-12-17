# GRiD launch configs: crowdsourced per-(robot, GPU) autotuned launch parameters

GRiD kernels are single-block and thread-count-invariant (same result at any block size), so the optimal
`(resource_tier, threads_per_block)` for each algorithm is a pure performance choice that depends on the
robot (DoF/topology) and the GPU. This directory holds measured-optimal launch configs so GRiD defaults
to fast launches out of the box, instead of the register-clamped fallback that can be 100×+ too slow.

At codegen time, GRiD bakes the matching `grid_assets/launch_configs/<robot>/<gpu>.json` into the generated
`grid_launch_config.cuh`; the host kernel launchers (and therefore the python/jax/torch bindings) default their
launch config from it. If there is no entry for your (robot, GPU), GRiD falls back to a conservative default
that is correct but not optimal.

## Layout
```
grid_assets/launch_configs/<robot>/<gpu>.json
```
- `<robot>`: the exact table ID, such as `iiwa14`, `go2` or `g1`.
  Automatic selection uses the reviewed URDF byte digests in
  `grid_codegen/launch_config.py`. A filename, XML name or registration
  alias cannot select tuning. These digests identify current assets and
  do not establish which source revisions were used in historical sweeps.
  Pass `launch_config_robot="my_arm"` to registration or
  `--launch-config-robot my_arm` to the CLI to use a custom table.
  For a pre-parsed Robot without source bytes the generator defaults to
  conservative settings. Pass `LAUNCH_CONFIG_ROBOT="my_arm"` to opt in.
- `<gpu>`: a GPU key, `<model>_<arch>` lowercased, e.g. `rtx5090_sm120`.

## File format
```json
{
  "gpu": "rtx5090_sm120",
  "cuda_arch": "sm_120",
  "gpu_name": "NVIDIA GeForce RTX 5090",
  "autotune_N": 256,
  "source": "GRiD autotune sweep <date>",
  "bases": {
    "fixed":    { "crba": { "tier": "shared", "threads": 96, "us_at_optimal": 11.68 }, "...": {} },
    "floating": { "...": {} }
  }
}
```
`tier` ∈ {`shared`, `lite`, `minimal`}; `threads` is the optimal threads-per-block (single block). `us_at_optimal`
is the measured per-problem µs at N=`autotune_N` (informational).

A config may additionally carry per-surface thread-pick overlays: `ffi_bases` (jax FFI),
`pybind_bases` (numpy/pybind11), and `torch_bases`, with the same `{fixed|floating: {algo: {tier, threads}}}`
shape as `bases`, recorded by `test/benchmarks/autotune_ffi.py --surface {jax,numpy,torch}` (with
matching `ffi_meta`/`pybind_meta`/`torch_meta` provenance blocks). Each surface's bindings default
from its overlay when present, falling back to `bases`.

Two further blocks are written by newer tools and are absent on older configs:

- `matrix`: the per-tier autotune matrix, written by
  `test/benchmarks/autotune_tier_matrix.py --write`:
  `matrix.<fixed|floating>.<algo>.<shared|lite|minimal> = {batch_N, max_threads,
  max_threads_source, min_smem, suggested_threads.<profile>, us_at_optimal.<profile>}`.
  Forced-tier probe data for tier-policy design; the codegen bake does not read it.
- `ffi_bases_by_n` + `ffi_by_n_meta`: the batch-switch table, per-algo
  small-batch overrides `{algo: {n_threshold, threads[, tier]}}` applied at
  runtime by `apply_batch_overlay` (entries whose tier differs from the baked
  tier are skipped, because batch regimes share the baked tier).

## Generating a config for your robot and GPU
```
bash grid_assets/autotune_robot.sh <robot> [fixed floating]
```
This runs the GRiD autotune sweep (single-call timing off by default; RAM-safe serial build for big robots) and
writes `grid_assets/launch_configs/<robot>/<your_gpu>.json`. Re-run codegen + rebuild and the host launchers pick up your
values. The "Autotune launch config for your robot / GPU" section of
`docs/source/user_guide/performance/tuning.rst` has the full workflow.

## Contributing a (robot, GPU) config
Contributed configs build up a complete matrix.
1. Generate the config as above on a quiet GPU (timing must be isolated; close other GPU workloads).
2. Sanity-check the JSON against the format above; confirm `gpu`/`cuda_arch`/`gpu_name` are correct.
3. Open a PR adding `grid_assets/launch_configs/<robot>/<gpu>.json`. One file per (robot, GPU). Include in the PR
   description: GPU model, driver/CUDA version, and the robot's DoF/base. No code changes are needed; codegen
   auto-discovers the file.

Currently seeded: baxter, g1, go2, h1_2, h2_plus, iiwa14 on `rtx5090_sm120`. All six robots'
`torch_bases` / `pybind_bases`, and h1_2's `ffi_bases`, were baked from the N=16
batch-to-land sweep via `test/benchmarks/autotune_bake_from_logs.py`; the other five robots keep
N=256-tuned `ffi_bases` plus `ffi_bases_by_n["16"]` small-batch overlays. Treat every config as
current, not legacy.
