# Changelog

All notable changes to GRiD are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/) with the pre-1.0 caveat that minor
versions may break APIs.

GRiD was first released alongside the ICRA 2022 paper *GRiD: GPU-Accelerated
Rigid Body Dynamics with Analytical Gradients*. That implementation is preserved
in the archival [robot-acceleration/GRiD](https://github.com/robot-acceleration/GRiD)
repository. Everything below describes the packaged A2R-Lab releases.

## [0.7.8] — 2026-12-31

**0.7.7 users should rebuild and recompute affected results.** Some calls
could write outside their reserved memory. They could raise a CUDA error or
silently affect that result or a later one in the same process. There is no
reliable after-the-fact check. Rebuild registered robots, prepared artifacts
and standalone headers with 0.7.8. Restart processes that loaded the old code.

The first three rows come from comparing the reservations in generated
headers with the space the kernels lay out. For the next two rows, CPU
tests with guard regions also reproduced overwrites on smaller models.
A device may refuse a launch before any write occurs.

| Configuration | Calls to check |
|---|---|
| Floating g1, float64 | `plant_step` |
| Fixed or floating h1_2, float64 | `plant_step`, `com_cost` |
| Fixed or floating h2_plus, float32 or float64 | `plant_step`, `com_cost`, also `ee_pos_cost` in float64 |
| `runtime_transform=True`, including h2_plus | `osc_inertia` at every tier, plus `idsva_so` and `fdsva_so` when scratch spills to workspace. On fixed Go2 in float64, `idsva_so` also wrote 528 bytes past an internal buffer. |
| Fewer workspace slots than states, when integration scratch uses workspace | `integrator_gradient` and `integrator_with_gradient`, even at the shared tier on floating Go2 in float64 |
| Large g1 batches | Address overflow can start at 2,783 states for the plant step Hessian, 2,922 for the regressor gradient, 9,741 for the force gradient and 12,523 for second derivatives. |

**Other silent errors to recheck after upgrading**

* Floating `g1` and `h2_plus` MuJoCo inverse dynamics gradients,
  including automatic differentiation of inverse dynamics. The problem
  can also affect other robots that place this scratch in workspace.
* MuJoCo `frame_velocity_gradient` and `frame_acceleration_gradient`
  on floating bases in 0.7.1 through 0.7.7.
* `contact_fext` and `tool_fext` when there were fewer workspace slots
  than states. Later states could retain old forces.
* On `g1`, the plant step Hessian from 2,783 states, regressor gradient
  from 2,922, force gradient from 9,741 and second derivatives from 12,523.
  An address calculation could overflow.
* `fk_batched` after an invalid launch, including requests above 1,024
  threads. It could return the previous poses.

**Reopening and replay.** A retained exception from a failed load calculation
no longer keeps an updated default model alive after last close. PyTorch
graph calls reject reordered capture buffers and views. Clone those inputs
first. Replay copies do not retain autograd history.

**Historical performance observation.** On an RTX 5090, the a8 candidate
took 4.1% longer than 0.7.7 for Go2 FP64 contact force mapping at 1,024
states with 256 threads forced. This observation applies only to that
configuration and build.

**Framework contexts.** Compiled JAX calls now refuse a closed context.
Trace a fresh function with the current handle after last close or an
arena reset. Recompute calls made after the last owner closed, which could silently use
the original model. JAX and PyTorch dispatch to a concrete context and
retain framework storage until the runtime releases it.

**Concurrent NumPy calls.** In 0.7.1 through 0.7.7, calls overlapping
`forward_dynamics_armature_gradient` could return another thread's result.
Recompute both calls, including ordinary `forward_dynamics`, and world-load
gradients taken during a model update. Native waits now release the
interpreter lock. World-load compositions reject a model change before
publishing a result. Pause submissions while updating parameters.
Closing a handle through another name for the same loaded library now
preserves its siblings' model state. If opening a handle reports that
the runtime is closing, retry after the last owner finishes closing.

A smaller workspace can result from low free device memory, a
`GRID_WORKSPACE_TIMESTEP_SLOTS` setting or a `workspace_slots` argument.
With corrected reservations some calls exceed device limits. For example,
on h2_plus in float64 both `plant_step` and `integrator` exceed 101,376 bytes
per block. Fixed h1_2 in float64 conservatively requests 138,080 bytes for
`plant_step` and is refused at that limit. Use `integrator` for that
state update. Changing the batch size or thread count cannot shrink a
per-block reservation.

**Python callers.** PyTorch host compositions now return the robot's dtype
on the first tensor's device. This prevents truncation with integer inputs
and extra rounding with mixed precision. Pass constant `dt`, `gravity` and
`point` values where differentiation through them is unsupported. PyTorch
now rejects live gradients there. Under a world load, pass velocities,
controls and loads as tensors. Passing a list or tuple of tensors that
carry gradients raises `NotImplementedError`. Use `torch.stack` to combine tensors before
the call. Recheck gradients from earlier versions if those inputs depended
on a variable you differentiated. For float64 JAX
handles, enable x64 before registering or reloading the robot and keep it
enabled during use, including for `armature_regressor` and pullbacks.
Calling a float64 handle with x64 disabled raises `RuntimeError`.
A batch of states requires one control row per state. Calls that silently
broadcast a single control row or a single joint value under a shared
world load now raise an error.

**Other results to recheck on upgrade**

- Recompute `joint_velocity_barrier` values from 0.5.0 through 0.7.7.
  They used the wrong entries. Its gradient and Hessian were unaffected.
- On floating MuJoCo handles, `fk_batched`,
  `forward_dynamics_parameter_gradient`, `inverse_dynamics_wrt_params`
  and `forward_dynamics_wrt_params` now honor the convention. Pass MuJoCo
  coordinates and remove any manual conversion.
- With `runtime_joint_dynamics=True`, damping and friction updates now
  apply to every velocity slot, including ones that started at zero.
- If a previously accepted URDF now raises `URDFParseError`, repair the
  model and check for joints missing from the earlier build. On mimic
  models, joint IDs include mimic joints. Earlier bounds checks could
  reject valid IDs and accept invalid ones. Check IDs against the rebuilt
  model before reusing saved calls.
- `set_transform_params` validates six entries per body, even when the
  configuration has a different width. Updates affect dynamics. End-effector
  kinematics still use the original geometry.
- PyTorch and JAX reject second differentiation where it would silently
  give the wrong derivative. See the [differentiation guide](docs/source/user_guide/python/differentiation.rst).

**Known float32 limits.** Rounding can affect `fdsva_so` and the step
Hessian even on ordinary states. At low torque even first-order `forward_dynamics_gradient` can exceed the bound on floating robots. Near singular poses, `osc_inertia` can lose all
useful digits. See the [measured limits](docs/source/api_reference/cuda_support_status.rst#known-limits)
before relying on these quantities. Treat floating `h2_plus` as experimental in
float32. In a CPU replay, the velocity derivative of `forward_dynamics`
reached 1.4 times the strict bound in one of 16 states. GPU accuracy for
this case remains unverified.

**Scope of testing.** GPU checks used an RTX 5090, CUDA 13.2 and Python
3.12. The older Orin receipt covers 0.7.0. A clean checker report alone
does not establish coverage of every GRiD kernel in JAX or PyTorch.
HJCD-IK checks used freshly compiled solvers for Fetch, Panda and iiwa14.
The bundled solver and GATO were outside that check.

**Model lifetime.** A saved exception from a rejected NumPy operation,
failed graph capture or invalid replay input could keep a modified default
model alive after the last handle and graph were released. Those paths
now release temporary references. Live graphs and pinned arrays still
retain their default model.

**Generated code.** Non-exiting C++ wrappers keep errors per host thread
and stop before copying results back after a failed input transfer,
launch or kernel synchronization.
Call `grid_consume_last_error()` on the calling thread after each wrapper
call to check the first error since the last read. The internal
`idsva_so_body_frame_inner` helper no longer takes a separate fourth
template argument for the backward totals. Its scratch must stay together.
Small floating models now reserve space for all matrices in the MuJoCo
forward-dynamics Hessian conversion.

**Migrating force inputs.** With `output_convention="mujoco"`, `tool_fext`
and `contact_fext` now take MuJoCo positions and return world-frame
`xfrc_applied` rows at the centres of mass. Build with `inverse_dynamics`
as well as the appropriate tool or contact option. If you converted the
old link-frame result explicitly, remove that conversion. Leaving it in
place can silently apply the wrong load.

```python
# 0.7.7 workaround with an attached tool and a MuJoCo handle
rows = h.tool_fext(q_standard, wrench)
a = h.forward_dynamics(qpos, qvel, u, f_ext=rows, wrench_convention="grid_link_origin")

# 0.7.8 with the same tool and handle convention
rows = h.tool_fext(qpos, wrench)
a = h.forward_dynamics(qpos, qvel, u, f_ext=rows)
```

Remove any `link_wrench_to_xfrc` around those outputs too. Recompute rows
at each new position. A position derivative holds the supplied rows fixed in
their own frame, so derivatives can differ between conventions even when
the applied forces agree at that position. Existing callers supplying their
own link-frame loads can still specify `wrench_convention="grid_link_origin"`.

For frame methods, omit `target_jid` or use `None` for the generated
default. An explicit `target_jid=-1` now raises an error.

- Fixed a crash in `inverse_dynamics_gradient` and `forward_dynamics_gradient`
  for floating robots with very few bodies at `TIER_MINIMAL`. A loop over bodies
  ran five steps too far and read past shared memory. It is reproduced with one
  and two bodies. Regenerate headers and rebuild.
- Fixed repeated error reports in builds with `GRID_GPUERRCHK_NO_EXIT`, which
  the Python bindings use. After one failed launch or copy, every later call on
  that thread reported the same error again. Default C++ builds exit at the
  first error and are not affected. A failed upload or reset of `f_ext` is now
  reported by the call it belongs to, not by the next one. Regenerate headers
  and rebuild.

- Fixed `fk_batched` with more than 1024 threads per block, set through
  `set_threads_per_block`. The GPU refused the launch and the call returned the
  previous call's poses with no error; later NumPy calls on that thread then
  raised. Default settings were correct. The launcher, `ee_pose_fk_batched` in
  C++, now limits the count to what the kernel allows and checks the launch,
  like the other launchers. Versions 0.5.0 to 0.7.7 have the unchecked launch.
  **Behaviour change:** in a default C++ build a refused launch now prints the
  error and exits the process; with `GRID_GPUERRCHK_NO_EXIT` it is recorded for
  `grid_consume_last_error()`. As in the other launchers, a CUDA error left
  pending by other code on the same thread also trips the check. Regenerate
  headers and rebuild.
- Fixed C++ wrappers that accepted `MUJOCO_OUTPUT=true` on a floating base and
  returned Pinocchio-convention numbers. Now each one either converts or does
  not compile, and the error names the call to use. `inverse_dynamics` and
  `inverse_dynamics_gradient` need `USE_QDD_FLAG=true` with the acceleration in
  `h_qdd`; zeros there mean a zero `qacc`. `forward_dynamics_gradient` needs
  `USE_QDD_MINV_FLAG=false`. Most `*_single_timing` wrappers, and every wrapper
  of a robot with a ball joint, refuse the flag. The timing kernels of the two
  gradients now convert their inputs too. Python calls only use the forms that
  convert. Regenerate headers and rebuild.
- **C++ template order of the host wrappers (behaviour change).** Every host
  wrapper now takes `MUJOCO_OUTPUT` between `KIND` and `RESOURCE_TIER`, on every
  robot: `wrapper<T, ..., KIND, MUJOCO_OUTPUT, RESOURCE_TIER>`. Through 0.7.7 a
  wrapper without MuJoCo kernels left the flag out. That was every wrapper of a
  fixed base. On a floating base it was `f_ext_gradient`, `f_ext_gradient_dq`,
  `inverse_dynamics_regressor_gradient`, `forward_dynamics_armature_gradient`
  and the multi-target positions; also `inverse_dynamics_gradient`,
  `forward_dynamics_gradient`, `idsva_so` and `fdsva_so` for a robot with a
  mimic joint or a skew joint axis, and `inverse_dynamics_gradient` for one with
  a ball joint. On those, `wrapper<..., KIND, true>` set `RESOURCE_TIER` to 1
  and returned Pinocchio-convention numbers from `TIER_LITE` with no error. Now
  the flag does not compile where no kernel converts, and the error names the
  wrapper. On a fixed base without a ball joint it is accepted and changes
  nothing, as `output_convention="mujoco"` does in Python. An integer in the
  flag's place and a Boolean in the tier's place no longer compile, and a tier
  must be an `int`. **Migration:** a call that passes a tier to one of those
  wrappers adds `false` before it: `wrapper<..., KIND, tier>` becomes
  `wrapper<..., KIND, false, tier>`. Python calls are unaffected. Regenerate
  headers and rebuild. `ee_pose_fk_batched<T, USE_WARP, MUJOCO_OUTPUT>` has no
  `KIND` and no tier; it now has the flag on a fixed base too, where it changes
  nothing.
- **Kernels launched directly (behaviour change).** A `*_kernel` template
  instantiated with `MUJOCO_OUTPUT=true` now returns the MuJoCo convention or
  does not compile. Through 0.7.7 the overloads without `qdd`, most
  `_single_timing` kernels, the gradient and second-order kernels of a robot
  with a mimic joint, and every kernel of a robot with a ball joint accepted the
  flag and returned the Pinocchio convention, or a conversion of the root only.
  The error is the first statement of the kernel and names the launch to use.
  `init_grid_kernel_attrs` registers only the MuJoCo kernels that convert on the
  robot. The kernel order is not the host order: most kernels are
  `kernel<T, RESOURCE_TIER, MUJOCO_OUTPUT>`. The `grid_plant` kernels and
  `ee_pose_fk_batched_kernel` have their own orders and now check the type of
  both arguments: `momentum_cost_kernel<T, grid::TIER_LITE>` used to be the
  MuJoCo convention at the default tier and no longer compiles. In the other
  kernels a Boolean in the tier's place still compiles (`kernel<T, true>` is
  `TIER_LITE` with the Pinocchio convention); write the arguments in the
  kernel's order. No kernel's device code changes. Regenerate headers and
  rebuild.
- **Compiled robots and prepared consumer artifacts from 0.7.7 and earlier are
  refused and need one rebuild.** They keep the code they were compiled with,
  including the integrator gradient and force map defects fixed below, and GRiD
  cannot tell from a binary whether it uses them. `load_artifact` raises
  `ArtifactIncompatibleError` and `get_robot` raises `StaleRobotError` before
  anything is loaded. Call `register_robot` again, or rebuild the artifact from
  its original inputs, then restart every process that loaded the old build.
  Nothing in the store is deleted. Private 0.7.8 builds made before
  `workspace-slots-5` also need a rebuild. Non-exiting C++ builds of 0.7.7 and
  earlier private candidates could copy stale results after a failed launch.
  Some private builds also suppressed a later successful call after an unread error.

  - Without a compiler, build the store with 0.7.8 on another machine for the
    same GPU architecture, copy the whole directory over, then upgrade.
  - If others still use 0.7.7 with the same store, give 0.7.8 its own
    (`cache_dir=` or `GRID_RBD_CACHE_DIR`), or copy the store first. A rebuild
    points the name at the new build, which 0.7.7 then refuses. To go back,
    use 0.7.7 with its own store or the copy.

- A consumer store written by 0.6.0 can be rebuilt in place. Since 0.7.0 the
  build failed on the old `manifest.json`, possibly after compiling everything.
  The first build now keeps that file as `manifest.schema-1.json` and starts a
  new one. Old entries stay where they are and are still refused. A manifest
  that is damaged or from a newer version stops the build before it compiles.

- `get_robot` and `register_robot` check the compiled library before loading
  it. A `robot.so` that was cut short or copied from another build could crash
  the process or return wrong numbers. `get_robot` now raises `StaleRobotError`
  and `register_robot` rebuilds. Each lookup reads the library once, about 3 to
  5 MB for a typical robot and 41 MB for the largest build we have.

- `get_robot`, `build_plan` and `register_robot` refuse a library and
  `meta.json` copied together from another store entry. Before, the two agreed
  with each other and could load under the wrong robot name. `meta.json` now
  names the content key of its entry, and a lookup by name compares
  `manifest.json` with the entry. A store moved or copied as a whole directory
  is accepted as before, and one build can still be registered under several
  names. Entries written by a development build of 0.7.8 are refused once;
  `register_robot` relinks them from the cached objects.

- `load_artifact` and `build_artifact` do the same for prepared consumer
  artifacts. A complete entry copied from another robot or build is refused on
  load, planned as stale and replaced by an ordinary `build_artifact`; before,
  it loaded under the wrong name and an ordinary build reused it. Consumer
  entries written by a development build of 0.7.8 are refused once, and an
  ordinary `build_artifact` replaces them: it links again from the cached
  objects where the generated header is unchanged and compiles again where it
  is not. A build holds the consumer's lock from publication to
  registration, so a named load during a rebuild in place waits instead of
  failing.

- `ConsumerArtifact.compiled` is true when nvcc only linked, for example to
  replace a missing library from cached objects. It was false before, although
  it is documented as "nvcc ran in this call".

- A closed handle can no longer create a fresh context, including after an
  explicit context reports an error during teardown. Open a new handle first.
- PyTorch graph calls check every input's shape, dtype and device before
  copying. A mismatched input raises `ValueError` instead of broadcasting
  or casting into the fixed replay buffers.

- Clearer messages. A closed handle raises `RuntimeError: Cannot use a closed
  robot handle` on NumPy, JAX and PyTorch. It used to raise `AttributeError:
  'NoneType' object has no attribute ...`; code that caught `AttributeError` for
  this case must catch `RuntimeError`. When context creation cannot allocate
  device memory, the NumPy error says so and points to the `grid_rbd context
  create:` line on stderr, instead of naming a kernel sync. The hint after a
  refused launch names `set_threads_per_block(n)`; `set_threads_for` was never a
  public method. The build notice gives the path of `robot.build.log` while the
  build runs. `load_robot` explains a missing URDF file as `register_robot`
  does. A wrong `ee_joint_names` entry is reported under that name, not as a
  cost frame. A launch that the GPU refuses is explained for what it is: error 2
  from a NumPy call names both stages, context creation and the kernel launch,
  with the stderr line that tells them apart, and says that the block size does
  not change what a launch reserves. A shared-memory request above the device
  limit reports the request and device capacity when available. `plant_step_gradient`
  (`rc=209`) no longer suggests a thread count or a tier, which its kernel does
  not have, and suggests `integrator_gradient` if its tier fits. The pose Hessian's refusal prints
  the request, the header's target and the device limit on one line and no
  longer suggests a deeper fallback that does not exist.

- Fixed direct C++ cost accumulation with MuJoCo output. Raw state,
  end-effector position and center-of-mass costs now rotate only the new
  derivatives. Previously even zero weights could rotate earlier terms.
  The optional end-effector eigenvalue floor now applies to the new term
  alone in both conventions. Regenerate headers and rebuild to pick up the fix.

- Fixed `handle.mujoco.inverse_dynamics_gradient` on floating `g1` and
  `h2_plus`. With the shipped launch profiles, NumPy, Torch and JAX returned a
  gradient that was wrong by about ten times its largest entry, without an
  error. Torch and JAX gradients of `handle.mujoco.inverse_dynamics` were wrong
  for the same reason. The mass matrix in that kernel got a null scratch pointer
  whenever the scratch is in the workspace instead of shared memory. That
  depends on the robot, the tier and the precision, so a large robot of your own
  can be affected at the default tier too. In C++, with `MUJOCO_OUTPUT=true`,
  `TIER_MINIMAL` was wrong on every floating robot. In `float`, `TIER_LITE` was
  also wrong on `g1`, and every tier on `h2_plus`. In `double`, every tier was
  wrong on `g1` and `TIER_LITE` on `baxter`; `fetch` at `TIER_LITE` stopped with
  an illegal memory access. Versions 0.5.0 to 0.7.7 are affected.
  On 0.7.7 the same call with an all-zero `f_ext` is right, if the robot was
  built with `crba` and `inverse_dynamics`. Regenerate headers, and register
  the robot again.

- Fixed `frame_velocity_gradient` and `frame_acceleration_gradient` with MuJoCo
  output on a floating base, in C++, NumPy, Torch and JAX. The `d/dq` block of
  both, and the `d/dqd` block of the acceleration, were not the derivative with
  `qvel` and `qacc` held fixed. The error could be as large as the block itself.
  `d/dqdd` and Pinocchio output were right. Versions 0.7.1 to 0.7.7 are
  affected. Regenerate headers, and register the robot again.

- Generated cost Hessians evaluate both triangles of weighted Jacobian
  products in the same order. This removes roundoff skew that could reject
  a valid floating-base state cost. Regenerate headers and rebuild cached
  artifacts to pick up the change. Expect last-bit differences on fixed arms
  too. Check the generated tangent-state marker before relying on symmetry.

- Updated the bundled GLASS headers to `5313b4b` for the opt-in
  `glass::pcg_checked` solver. Generated plant code now compiles when a
  consumer includes the top-level `glass.cuh` before a vendored `grid.cuh`.

- Fixed `forward_dynamics_gradient` with `USE_QDD_MINV_FLAG`, the C++ option
  that takes the acceleration and inverse mass matrix from the caller. On a
  floating base the kernel stepped through the matrices with too large a
  stride. Every state after the first read values from the wrong place, and
  the last states of a full batch also read past the end of the buffer, so
  their gradients were wrong. At a tier that spills the matrix to the workspace, the
  kernel copied the input through an unset pointer. Versions 0.5.0 to 0.7.7
  have both errors. The Python handles do not use this option. Regenerate
  headers and rebuild.

- Fixed the `*_single_timing` kernels, which are only used for benchmarking.
  They read and wrote a fixed 1,024 element window of the output, past the end
  of a small buffer, read values they had never written and could overflow to
  NaN. Some returned a result with a few overwritten entries. Batched kernels
  are unchanged. Regenerate headers, rebuild benchmarks and measure single-call
  times again.

- Sized the optional armature gradient output in 64 bits. Past 2,115,748
  states on g1 the 32-bit product overflowed, and the requested buffer could
  be far too small. Only builds that select
  `forward_dynamics_armature_gradient` are affected.

- Fixed memory corruption in `integrator_gradient` and
  `integrator_with_gradient` when their scratch is in workspace. When the
  workspace held fewer slots than the batch had states, both wrote past its
  end. The outputs were usually still right, so nothing reported it. Versions
  0.5.0 to 0.7.7 are affected, including the bundled launch profiles that
  select these tiers. Regenerate standalone headers and rebuild registered
  robots. The generator now rejects a kernel that addresses the workspace by
  state.

- Fixed wrong forces from `contact_fext` and `tool_fext` when the workspace has
  fewer slots than the batch has states. Only the first states were computed
  and the others kept old values, at every resource tier. Slots are fewer when
  the workspace does not fit in device memory or when a context asks for
  fewer. Versions 0.5.0 to 0.7.7 are affected. Rebuild registered robots.

- A build that allocates for `fdsva_so` alone (`emit_alloc_gating`) now
  reserves the scratch of the `idsva_so` it runs inside. Small fixed-base arms
  were short at the minimal tier.

- Batch positions and counts are 64 bits wide before they multiply a per-state
  size. On g1 the plant step Hessian, the regressor gradient, the force
  gradient and the second derivatives used a wrong address from 2,783, 2,922,
  9,741 and 12,523 states. The JAX and PyTorch copies of the second derivatives
  had the same limit.

- Fixed device arena sizes in standalone headers.
  - Kinematics-only arenas now hold the scratch that the lower memory tiers
    use, and the packed position and velocity inputs of the centroidal and
    energy calls. These arenas grow. An arena for all data keeps its size.
  - The opt-in armature gradient output is now part of
    `gridData_device_bytes` and is allocated before the workspace is fitted.
    An exact-size pool was refused before.
  - Builds that allocate for a single operation (`emit_alloc_gating`) now get
    the full scratch for CRBA, the Coriolis matrix, the forward dynamics
    gradient, multiple targets and the regressor gradient.
  - Target and collision geometry can be generated without selecting a pose
    algorithm.

  Most generated headers change, so cached builds are rebuilt.

- Direct C++ host wrappers launch at most as many blocks as the workspace has
  slots, for any grid in x and y. Previously
  `forward_dynamics_armature_gradient` capped x only, so a grid with y above 1
  on a workspace fitted to few slots could write past its scratch, and very
  large shapes wrapped the block count in every wrapper. A grid with z above 1,
  or a `_single_timing` call with more than one block, now fails with
  `cudaErrorInvalidConfiguration` before any launch. Python calls are
  unaffected. Regenerate standalone headers to pick up the fix.

- Python bindings: a failed launch or copy now fails the call it belongs to and
  only that call. In JAX and in the Torch ops without a stamp check, a failed
  copy of the result returned the previous values as a success. In NumPy one
  failure made every later call on that thread raise. CUDA errors of 100 and
  above at sync are named correctly; they were reported as a different launch
  error. Rebuild cached artifacts.

## [0.7.7] — 2026-12-19

- Updated GLASS to `c846896` for more accurate small rotations in floating-base
  and spherical-joint integration and their Jacobians. Regenerate standalone
  headers. Rebuild all older named robots with `register_robot` or `precompile`
  and prepared consumer artifacts with `build_artifact`. Loads now reject
  binaries without the current numerical compatibility version, even on
  models unaffected by the fix.

- Breaking change for standalone MuJoCo converters. Replace the implicit
  free base or boolean flag with `descriptor=handle.model_descriptor` for
  configuration and velocity conversion. The new `a_to_mujoco` and
  `a_from_mujoco` take GRiD configuration and velocity in both directions
  and include the acceleration of the rotating frame.
- Launch settings now follow the exact URDF contents. A renamed stock
  model keeps its settings. Edited models use conservative defaults unless
  you select a table with `launch_config_robot=` or `--launch-config-robot`.
  Pass `LAUNCH_CONFIG_ROBOT=` to tune a pre-parsed Robot.
- `RobotHandle.capabilities()` now reports the generated feature gates,
  including world-frame force operations. Launch settings come from the
  compiled model's build record. Runtime overlays skip incompatible tiers.
- Wrapper cache reuse now accounts for the ordered compilation units, effective
  C++ standard and resolved Torch and JAX compiler and linker flags.

## [0.7.6] — 2026-12-10

Public interfaces are uniform across the generated header, the NumPy, PyTorch
and JAX handles and the CPU reference. See the 0.7.5 to 0.7.6 migration guide
for the ordered checklist.

- Fixed a first-call race observed with JAX forward dynamics on a busy GPU in
  0.7.5. Context initialization now completes its staging-buffer writes before
  handing the buffers to a framework stream. Native C++ constructors and
  runtime table setters also complete their writes before returning.
- Ball-joint models continue to require an explicit supported algorithm subset.
  Automatic subset selection and a public acceleration converter between
  spatial conventions are deferred to the 0.7.7 planning cycle.
- Development: the GPU receipt covers the MuJoCo external-force surface in
  single precision (`test/python_wrappers/test_mujoco_world_wrench_fp32.py`):
  values and steps against MuJoCo itself, derivatives against differences of
  MuJoCo taken in double precision and against the reference's analytic
  results, on the NumPy, JAX and PyTorch handles, for a fixed arm, the same arm
  on a floating base with the MuJoCo kernel twins, and a fixed arm with a ball
  joint. `mujoco` is therefore listed in `install/requirements-dev.txt`. It is
  not a runtime dependency. The double-precision tests of the same surface stay
  in the fp64 lane, outside the receipt.
- Breaking: `idsva_so` returns its blocks in the order of `fdsva_so`
  (configuration-configuration, velocity-configuration, velocity-velocity,
  fourth). Code that unpacks the 0.7.5 order by position keeps running and uses
  the wrong block. The fields of both results are renamed to say what they hold.
- Breaking: with `output_convention="mujoco"`, `use_joint_dynamics` defaults to
  on, including when `get_robot` registers a missing name. An explicit value
  wins. Existing registrations keep their baked settings. Re-register a
  model to change its damping and friction defaults.
- Batched MuJoCo force derivatives now keep each application point paired
  with its sample when splitting the calculation into smaller batches.
- Wrapper cache keys now track C++ standard overrides. Registrations that
  share a compiled wrapper report the source hash of their own URDF.
- The [first example](examples/preview_go2.py) checks a packaged go2 model
  on CPU without a CUDA toolkit or repository checkout.
- Breaking: `ee_pos_cost` and `com_cost` return tangent-state derivatives of
  width `2*nv`.
- Breaking: `crba`, `coriolis_matrix` and `kinetic_energy_regressor` no longer
  accept `gravity`, which they never used.
- External force `f_ext` is accepted by the second-order methods, nonlinear
  effects, the integrators, the plant step and its derivatives, and the
  parameter gradients, with one validated layout.
- The MuJoCo interfaces take MuJoCo's `xfrc_applied` rows as `f_ext`
  (`wrench_convention="mujoco_world_com"`, their default) and hold the force
  fixed in the world. The NumPy handle implements it for the value methods, the
  first- and second-order dynamics derivatives, the integrators, the step
  Jacobians and the step Hessian on fixed and floating bases. On a floating
  base the steps and their derivatives cover Euler and semi-implicit Euler.
  The PyTorch and JAX handles take the same load with the same signatures and
  results. Their value methods and steps run on the device, work under
  `jax.jit` and `jax.vmap`, and are differentiable to first order in `q`, `qd`,
  `u` and the load with the force held fixed in the world; on a floating base
  they need the MuJoCo kernel twins. Their derivative methods run the NumPy
  handle's composition on concrete arrays. The migration guide lists what
  raises.
- Breaking: on the PyTorch and JAX handles `inverse_dynamics` is differentiated
  in `qdd`, with `d tau / d qdd = M(q)` in the convention of the call, and
  every differentiable method is differentiated in a link-frame `f_ext`. Through
  0.7.5 both gradients were zero on JAX and absent on PyTorch, without an
  error. A step is differentiated in the load for the schemes that evaluate the
  dynamics once; a multistage scheme raises when that cotangent is requested.
  The `qdd` gradient needs `crba` in the build and raises by name without it.
  A backward pass launches only the kernels of the inputs it differentiates.
- Breaking: on the PyTorch handle a forward-only method raises
  `NotImplementedError`, naming the method, when grad mode is enabled and an
  input requires a gradient. Through 0.7.5 it returned a result without a
  gradient, so a larger computation lost that gradient without an error. Detach
  the inputs or call the method under `torch.no_grad()` to take the value.
  `grid_rbd.torch.FORWARD_ONLY_METHODS` lists the methods; the JAX handle
  already refused to differentiate the same ones. `plant_step` without a load
  is one of them on both handles (`integrator` returns the same step and is
  differentiable).
- Fixed: the cotangents added in this release check the model-version stamp of
  the forward, like every other backward pass: the `qdd` cotangent of
  `inverse_dynamics`, the cotangent of a link-frame `f_ext`, the backward of a
  world-fixed load and, on JAX, the backward of a multistage step under that
  load. A runtime model edit between the forward and the backward raises
  `model mutated between forward and backward`. The PyTorch ops `crba`,
  `xfrc_to_link_wrench`, `world_wrench_jacobian` and `world_wrench_gradient`
  take the optional stamp arguments, and the JAX library exports the matching
  `_stamped` and `_checked` handlers, so a robot library is rebuilt on first
  use.
- Fixed: the JAX error for a gradient kernel missing from a subset build names
  the algorithm to add, not the internal handler.
- `point=` on the MuJoCo interfaces moves the point of application of a
  world-fixed load from the baked centre of mass to a caller's link-frame point
  per body, on the conversion and on every method that takes the load. New
  adapters carry the reference's names: `link_wrench_to_xfrc`,
  `project_body_names`, `xfrc_from_mujoco`, `xfrc_to_mujoco`; `xfrc_points`
  returns the baked points.
- `f_ext_gradient(q)` returns the derivatives of the dynamics in a link-frame
  load, including the mixed block `dqdd_dfext_dq`; `xfrc_gradient(q)` returns
  the same for a world-fixed load. `world_wrench_jacobian(q)` returns the
  generalized force of world-fixed rows per unit row. All three handles.
- On a floating base `world_wrench_jacobian`, `world_wrench_gradient` and
  `world_wrench_hessian` take their moments about the base origin, so they
  return the same single-precision bits at any distance of the base from the
  world origin, like the dynamics kernels since 0.7.3. Every result under a
  world-fixed load that is composed from them inherits this: the gradients and
  second-order blocks in MuJoCo coordinates, and the JAX and PyTorch values and
  cotangents.
- `plant_step_hessian` is available on the PyTorch and JAX handles, computed
  through the NumPy handle on concrete arrays.
- Fixed: under the MuJoCo convention a ball joint's quaternion is read and
  returned in MuJoCo's order (`wxyz`) on fixed and floating bases, on the NumPy,
  PyTorch and JAX handles. Through 0.7.5 only the free root was reordered, so a
  fixed-base robot with a ball joint read `xyzw` there. Derivatives are
  unchanged.
- Fixed: under the MuJoCo convention on a floating base, an omitted acceleration
  is a zero `qacc` on every handle. Through 0.7.5 the NumPy `inverse_dynamics`
  evaluated it at a zero acceleration in GRiD's coordinates, which differs at a
  moving, turning base, and the NumPy `inverse_dynamics_gradient` refused it.
  The PyTorch and JAX handles already used a zero `qacc`.
- Fixed: under the MuJoCo convention on a floating base, the last block of
  `fdsva_so` (`d2qdd_dudq`) was returned as [output, configuration, force]. It
  is now [output, force, configuration], the documented layout and the one
  every other path returns. The values are unchanged; the last two indices
  were swapped. This affects the NumPy, PyTorch and JAX handles, the generated
  `fdsva_so` MuJoCo kernel and `second_order_fd_pin_to_mjx` in RBDReference,
  and is present in 0.7.5. The other three blocks, `idsva_so` and the step
  Hessian were correct.
- Fixed: a caller-owned `out` passed to a first-order gradient under a
  world-fixed load on a floating base is validated like every other `out`
  (dtype, shape, contiguity, writeable) before anything is computed.
- Fixed: a fixed-base robot with a ball joint followed by a scalar joint with
  a skew axis generates inverse dynamics, forward dynamics, their gradients,
  and second order (`idsva_so`, `fdsva_so` and the step Hessian). The
  world-frame second-order inner reads the whole joint axis on that layout.
  Second order with a skew axis is still refused by name on a floating base
  and where a fixed-base robot without a ball joint uses the world-frame
  inner.
- Fixed: second order (`idsva_so`, `fdsva_so` and the step Hessian) was wrong
  on a fixed base whose first joints are prismatic when such a joint is mounted
  at an offset with a rotated origin or slides along a skew axis. The joint is
  evaluated at zero since 0.7.3, and the transform table kept a zero in the
  cells that vary with its coordinate. The table now holds the transform at
  zero. Values, first order and robots whose root prismatic joint is unrotated
  and axis-aligned (a planar root, Fetch's torso) were not affected.
- Fixed: `nonlinear_effects`, `generalized_gravity` and the plant's
  `gravity_torque` wrote past their shared-memory arena on a fixed-base robot
  with mimic joints (an illegal memory access on a small coupled chain).
- Fixed: on a robot with a polynomial joint coupling, the derivative of a
  world-fixed load (`world_wrench_jacobian`, `world_wrench_gradient`,
  `world_wrench_hessian`, `xfrc_gradient` and the gradients under
  `wrench_convention="mujoco_world_com"`) raises the documented
  `NotImplementedError`; it reported a kernel missing from the algorithm list.
  The refusals for the missing MuJoCo kernel twins name a ball joint among
  their causes.
- Development: the receipt's single-precision force tests also cover a
  floating base with a ball joint, a prismatic root far from the world origin
  and coupled chains
  (`test/python_wrappers/test_mujoco_world_wrench_classes.py`).
- Fixed: the PyTorch parameter-gradient backward pass ignored `f_ext`.
- Fixed: a PyTorch call that raised after loading an external force could leave
  that force applied to the next call.
- Fixed: the floating-base parameter-gradient kernel could write past its
  shared-memory arena.
- Fixed: a JAX or PyTorch handle that outlived Python shutdown could abort the
  interpreter.
- RBDReference: `gravity` and `f_ext` are keyword-only on every method that
  depends on them, and the forward-dynamics, integrator and plant-step methods
  accept `gravity`. `fdsva_so` and `forward_dynamics_parameter_gradient`
  evaluated part of their result at the default gravity in 0.7.5. A force of
  the wrong shape, which was silently ignored, now raises.

- Fixed stale wrapper libraries and object files when NVCC's host compiler changes.
  Registration now tracks the compiler selected by `NVCC_CCBIN` or an explicit
  `-ccbin`, including changes to its executable or its resolution through `PATH`.

## [0.7.5] — 2026-12-05

Sphere generation reports eligible self-collision pairs that overlap at every
sampled pose. The optional JSON report records the samples, link and sphere
indices, and signed clearances. An explicit generation option can remove those
pairs from the baked self-collision table. The default retains all pairs.

GRiD 0.7.4 and earlier can return stale compiled code after a header reached
through an implicit compiler include root changes. The wrapper build keys have
changed, so every robot recompiles once on its first registration after the
upgrade. With `CPATH`, `C_INCLUDE_PATH` or `CPLUS_INCLUDE_PATH` set, every
registration compiles. Call `get_robot(name, cache_dir=...)` to reuse the
registered library.

The wrapper keys also record `NVCC_PREPEND_FLAGS` and `NVCC_APPEND_FLAGS`.
Repeated numeric defines and other supported scalar options can reuse a build.
Options such as `-I` or `-include` that can read untracked files trigger a
fresh registration.

JAX and PyTorch handles bind to the compiled artifact that their base handle
opened, so a later registration under the same name cannot redirect them.

The second-order tests compare every entry of the end-effector position
Hessian to Pinocchio on the built kinematic model. The development pins move
to pytest-gpu-proof 0.5.3 and GLASS `e0654132`; the GLASS headers are
unchanged.

## [0.7.4] — 2026-12-01

GRiD 0.7.3 and earlier releases that expose the floating-base step Hessian
return incorrect semi-implicit Euler position derivatives for some pairs
of rotation axes. The fix uses the same acceleration-derivative order for
position and velocity rows. Consumers that ship generated headers, including
GATO, must regenerate them and rebuild their kernels when updating.

- Inspect the effective fixed-base geometry, export its kinematic URDF, and
  read fitted spheres from the header associated with a prepared artifact.
- Use the selected self-clearance partner's normal when computing its
  gradient. Generated callers can also supply sphere positions and Jacobians.
- Convert spherical joint configurations between GRiD and MuJoCo quaternion
  conventions using the model's joint layout.

## [0.7.3] — 2026-11-28

Output changes from 0.7.2: for a floating root and for a root joined to the
world through prismatic joints only (a planar root, a translation root, a robot
on a rail), `idsva_so`, `fdsva_so`, `coriolis_matrix`, `ccrba`, `dccrba` and
`cmm_time_variation` now return the same single-precision bits at any distance
of the base from the world origin, so their results away from the origin differ
from 0.7.2. A fixed-base robot with a revolute first joint is unchanged.

- Make single-precision dynamics independent of the base's distance from the
  world origin. The root's 6x6 transform carried the base position, so the
  kernels that compose it down the tree lost accuracy with the square of that
  distance: floating iiwa14 `fdsva_so` was off by 3.3e-2 at 30 m and 3.1e-1 at
  100 m. The transform is now evaluated with the base position at zero. Inverse
  and forward dynamics, the mass matrix, first-order gradients and the
  integrator gradient never depended on the offset.
- Add `grid_rbd.conventions`: `PinocchioMap` converts configurations,
  velocities, accelerations and generalized forces between GRiD and Pinocchio
  for continuous, planar, floating and mimic joints, and `q_to_mujoco`,
  `q_from_mujoco`, `v_to_mujoco` and `v_from_mujoco` convert a floating base to
  and from MuJoCo. A new concepts page compares the three conventions and
  states the maps.
- Raise `RuntimeError` when one model is loaded from two cache directories in
  one process. PyTorch aborted the interpreter on the second registration of
  the same operator namespace. The error names both paths; the check and the
  load hold one lock, so two threads cannot both pass it.
- Refuse `USE_DA_DF_SPILL` at compile time on robots whose
  `inverse_dynamics_gradient_inner` has no selective band (mimic joints, skew
  axes, spherical joints). A consumer that composed the inners with the flag
  wrote out of bounds in shared memory with no diagnostic. The header emits
  `GRID_ID_DU_SELECTIVE_SPILL_AVAILABLE`.
- Compile the native CUDA tests, the examples, the benchmark and the documented
  commands with the flag list of the wrapper, held in
  `grid_codegen/nvcc_flags.py`. `grid-generate --print-nvcc-flags` prints it and
  `GRID_NVCC_FP_FLAGS` overrides the floating-point flags for experiments.
  Benchmark timings from before and after this change should not be mixed.
- Validation infrastructure: the receipt launcher gains `--print-resources`,
  memory cap, slot and unit options and an experimental `adaptive` resource
  profile; finalize accepts the regenerated tier table; the tests' own nvcc
  commands go through a content cache and wrapper builds recorded on a clean
  run are replayed in the compile pool; the integrator and kinematics
  thread-invariance runners take all samples of one thread count in one launch;
  wrapper tests no longer force rebuilds.

## [0.7.2] — 2026-11-22

Output changes from 0.7.1: generated device code computes in T throughout, so
single-precision results differ from 0.7.1 in the last bits wherever a baked
constant multiplied a variable. A MuJoCo-convention kernel given a non-unit base
quaternion now returns the result of the normalised quaternion. Every generated
header gains `grid::model::planar_base`; descriptor IDs are unchanged.

- Compute generated device code in T. Decimal literals no longer promote symbolic
  expressions to double, the configuration difference and its Jacobians stay in
  T, and integer powers are products. One printer emits all symbolic arithmetic,
  and a CPU test scans generated headers for double literals, integer `pow` and
  the word `double`. The one exemption is the second derivative of SE(3)
  integration inside GLASS.
- Write every generated sum of products as nested `fma` in a fixed order. Left
  to the compiler, the same expression was fused at some call sites and not at
  others, and a kernel that spilled its buffers out of shared memory no longer
  returned the bits of the full kernel.
- Normalise quaternions through one helper, `grid_quat_norm2`, for the floating
  base and for spherical joints. Add `assume_unit_quaternions` (`gen_all_code`,
  `register_robot`, the artifact builder, JAX and PyTorch): default false; when
  true the normalisation is compiled out, as a separate cached build.
- Add `planar_base=True` to the parser, `register_robot` on every backend,
  `build_artifact` and `grid-generate -p`. It attaches the root to the world
  through a planar joint named `planar_base_joint` with coordinates
  `[px, py, theta]`, and cannot be combined with `floating_base`. The model
  descriptor helper `planar_base_block`, the header constant and the handle
  property `planar_base` identify the block. The documentation states the planar
  convention, its mapping to Pinocchio and how unbounded coordinates appear in
  the limit table and the descriptor.
- Cover a planar root with continuous, prismatic and mimic joints in the receipt:
  dynamics and their gradients, the Euler and RK4 step and gradient, the
  end-effector pose, gradient and Hessian, the position cost, and collision.
  Before this a planar joint was tested for inverse dynamics and the mass matrix
  only.
- Repair the generated registration of the multi-target position kernels, which
  omitted the workspace argument and did not compile when used.
- Raise the gen3 floating single-precision RK4 gradient bound from 8e-3 to 2e-2
  after measuring it on fifteen kernels, and document what single precision
  costs on ill-conditioned floating-base models. No other bound changes.
- Add the consumer stage to the release collector: one dense fp32 contract for
  GRiD and the CPU baseline on the host and on the device, with every row
  checked against the oracle.
- Validation infrastructure: host memory headroom reads the v1 cgroup hierarchy
  correctly and fails closed; the provisional receipt checks evidence blobs in
  full; the refresh planner records its fallback partition; the receipt launcher
  refuses to start when the installed extension is older than its source.

## [0.7.1] — 2026-11-11

Output changes from 0.7.0: mimic and spherical inverse-mass matrices no longer
double off-diagonal entries in Python or forward-dynamics torque pullbacks;
native buffers have zeros below their symmetric upper triangle. Floating
MuJoCo integrators take the MuJoCo step and therefore have different values and
gradients. Retraction normalizes the input quaternion. Rizon4 uses vendor
inertials. Native and backend thread overrides clamp to the compiled kernel
limit, including overloaded and multitarget launches.

- Repair full six-axis bias-force projection and first derivatives for a lone
  floating body. Document body-origin base wrenches and add independent
  offset-COM discrete A/B, rotor-map and prepared-loading regressions.
- Initialize the entire reserved topology table before host-to-device upload,
  including floating/mimic padding. Reject misaligned caller-owned allocation
  slabs/cursors and overflowing requests without advancing the pool.
- Size the topology S-index section from its emitted entries as well as its
  historical padding. Small floating mimic chains previously declared fewer
  entries than their root and followers required and failed CUDA compilation.
- Preserve independent-slot armature in the polynomial embedding reference's
  torque, mass and energy. Follower rotor parameters and floating-mimic
  MuJoCo twins are not supported. Cross-feature tests cover the baked and
  runtime dynamics, the frame derivatives and both integrator conventions.
- Align pose matrix scratch inside its queried allocation to prevent optimized
  shared loads from overlapping the concurrently written matrix bank. Callers
  still need only scalar alignment; regenerate headers and use the scratch
  queries rather than hard-coded counts. Add optimized, exact-capacity
  sanitizer coverage for pose and neighboring transform-chain consumers, and
  account for trailing alignment padding in the debug arena equality check.
- Add compact armature torque regressors and explicit forward-dynamics parameter
  sensitivity on native, NumPy, JAX and PyTorch surfaces. The sensitivity reuses
  one forward solve under one model admission; ordinary builds gain no workspace.
  Add a synthetic identification example with excitation and held-out checks.
- Clamp direct backend thread overrides to compiled kernel limits, consistently
  with native host calls, including the register-heavy spherical Minv path.
- Read installed runtime inertias in the shared centroidal calculation, so
  energy, CoM and momentum follow inertia updates rather than baked defaults.
- Accept a baked `armature` initializer at generator, registration and consumer
  artifact entry points, with optional runtime tables. Expose parameter slots,
  units and immutable initial values. New contexts and prepared loads start from
  the artifact initializer; live updates do not change compilation identity.
  Thanks to Felix Mühlenberend (`felixmueh`) for the baked-armature prototype in
  PR #50 and the TIAGo application feedback.
- Preserve symmetric-upper inverse-mass storage on mimic and spherical models;
  this prevents doubled off-diagonal entries in Python outputs and control-input
  autograd. Ordinary scalar-joint recursion is unchanged.
- Validate runtime armature before precision conversion or mutation, reject
  positive values lost to narrowing or flush-to-zero, reject unsupported and
  constant-joint slots, and read installed values from their
  owning context rather than a registration-name cache. Forward the runtime
  option through JAX and PyTorch registration. Include rotor kinetic energy in
  both generated energy paths; the ten-per-body inertial regressor is unchanged.
- Joint damping and friction on a coupled (mimic) joint now fold into the
  leader's coordinate with `alpha^2 * damping` and `|alpha| * friction`
  (the congruence `G^T B G` of the follower's own torque), in the generated
  bias and gradients, the runtime joint-dynamics table and the numpy
  reference. The previous fold used a single power of `alpha`, which
  coincides on a ratio of one (fr3) and injected energy on a negative
  ratio. Polynomial followers evaluate `alpha(q)` in the fold and gain the
  `2 alpha alpha' b qd + sign(alpha) alpha' f s(qd)` term in `dtau/dq`;
  the constant per-slot `runtime_joint_dynamics` table is refused for a
  damped polynomial follower.
- `coriolis_matrix` generates for polynomial couplings: the embedding's
  reduced matrix `G^T C_f G + G^T M_f Gdot`, whose inertia term the kernel
  assembles from the composite inertias of its backward pass with `alpha(q)`
  and `alpha'(q)` read at runtime; the numpy reference projects the same
  expression and checks `C qd + g = bias` and `C + C^T = dM/dt`.
- `dccrba` and `cmm_time_variation` generate for polynomial couplings: the
  derivative of `A_y = A_f G` adds the full tree's momentum column of each
  follower times `alpha'(q)` at its leader's cell (times `qd` when
  contracted); the reference projects the same and checks the tensor
  against the chart, `Adot` along the flow and `hdot = A ydd + Adot yd`
  analytically.
- MuJoCo-convention integrators on a floating base now take the MuJoCo step:
  the velocity advances by `dt` times the MuJoCo-frame acceleration (whose
  base-linear block carries `omega x v`), the base position by the
  world-frame velocity of step k (euler) or k+1 (semi-implicit), the
  quaternion and joints as pinocchio. The value kernels of `integrator` and
  `plant_step` fed the raw world-frame base velocity and force into the
  dynamics as local quantities and rotated nothing on output; the
  `integrator_gradient` transform (numpy and kernel epilogue, and the
  forward-mode clone of the `plant_step_hessian` twin) applied the plain
  `G` reframe to the velocity rows, which disagrees with finite differences
  of the MuJoCo step at first order in `dt`. The bottom rows are now
  `[dt Fq | I + dt Fv | dt Fu]` with `F` the validated forward-dynamics
  gradient transform. The floating-base mjx integrator backward is no longer
  refused on the jax and torch surfaces and is checked against finite
  differences of a loss through it in float64.
- A polynomial follower whose leader is not on an end effector's chain (a
  gripper's cross-finger coupling) is now scaled by `alpha(q)` in the pose
  and multitarget gradients; its lone Jacobian column was treated as an
  unscaled single job. The multitarget smoke runners clamp their shared-tier
  launches to the kernel's launch bound and check the launch.
- A spherical-joint model builds with `integrator_gradient` in its algorithm
  list. Its gradient kernels support the single-stage schemes only (euler,
  semi-implicit euler, constant acceleration; the multi-stage instantiations
  are a static assertion), and the wrapper's gradient dispatch used to name
  every scheme, so the build failed to compile. The generated header now
  sets `GRID_INTEGRATOR_GRADIENT_SINGLE_STAGE_ONLY` and the integrator and
  plant-step gradient dispatch on the three surfaces names only the
  supported cases; a multi-stage request fails at call time with a message.
- `f_ext_gradient` and `f_ext_gradient_dq` generate for polynomial
  couplings: `J_y^T = G^T J_f^T` with runtime `alpha(q)`, and the
  configuration derivative adds `-(dG/dy)^T J_f^T` (the follower's own
  pushdown row times `alpha'`) to the two-table `alpha_j alpha_m` product;
  the reference projects the same and checks the affine identity in
  `f_ext` and the chart.

- Frame kinematics: `frame_velocity` (the twist `J qd` of a frame) and
  `frame_acceleration` (`J qdd + Jdot qd`, the spatial acceleration in
  `LOCAL` and `WORLD` and the classical acceleration in
  `LOCAL_WORLD_ALIGNED`) join the frame Jacobian family as opt-in generated
  kernels with batched launchers and three-mode hosts; the numpy reference
  gains the same functions, checked against Pinocchio's
  `getFrameVelocity`, `getFrameAcceleration` and
  `getFrameClassicalAcceleration`. Both are in the default `register_robot`
  algorithm list and bound on the three Python surfaces as
  `frame_velocity(q, qd, target_jid=, reference_frame=)` and
  `frame_acceleration(q, qd, qdd, ...)`, returning `(B, 6)`; a floating
  base gets the MuJoCo-convention twins (input conversion only, since the
  outputs are frame quantities). Their derivatives follow:
  `frame_velocity_gradient` (`[dv/dq | dv/dqd]`, 6 x 2 nv) and
  `frame_acceleration_gradient` (`[da/dq | da/dqd | da/dqdd]`, 6 x 3 nv) in
  the local tangent chart, on one generated inner (a world-origin Plücker
  sweep, then one thread per velocity slot), bound on the three surfaces
  with MuJoCo-convention twins (column reframe); the reference gains
  `frame_velocity_derivatives` / `frame_acceleration_derivatives`, checked
  against Pinocchio's `getFrameVelocityDerivatives` /
  `getFrameAccelerationDerivatives` and against chart finite differences on
  every robot of the manifest. Pinocchio's LOCAL_WORLD_ALIGNED
  q-derivatives hold the frame origin fixed; GRiD's differentiate the
  function, so they also carry the moving origin (and, for the
  acceleration, the classical term), which is what a task-space constraint
  needs.
- Closed loops by constraint embedding, first step: polynomial couplings. URDFParser reads `<mimic joint="l" polycoef="c0 c1
  c2 c3 c4" q0="..."/>` (the MuJoCo joint equality, q = sum c_i (q_l -
  q0)^i; a degree-one polynomial is the plain mimic) and offers
  `parse(..., reduce_couplings=False)`, the full spanning tree with the
  couplings recorded. The reference projects the full tree onto the
  independent coordinates (`RBDReference/_embedding.py`: q = F(y),
  qd = G yd, qdd = G ydd + Gdot yd, tau_y = G^T tau) for any robot with a
  polynomial follower; on a mimic robot the projection equals the reduced
  recursions to round-off. The generator evaluates alpha = dq_f/dq_l and
  its two derivatives on the device from the leader's coordinate; inverse
  dynamics, CRBA, Minv, forward dynamics, ABA and both first-order gradients
  carry the new terms (the follower accelerates by alpha' qd_l^2, the
  gradients gain the alpha' and alpha'' terms and (dG/dq)^T f) and are
  checked on the GPU against the projection on both bases; so do the
  end-effector pose and its gradient and the frame Jacobian family (J,
  Jdot with its alpha' qd_l term, the task inertia, the frame velocity and
  acceleration and their derivatives), the six integrators with their
  `[A | B]` gradients, the joint-torque regressor and the energy
  regressors, the forward-dynamics parameter gradient, the generalized
  gravity and bias, the CoM, the centroidal momentum matrix and the
  energies. Coriolis, momentum-matrix derivatives, external-force gradients
  and runtime end-effector pose also support polynomial couplings. The pose
  Hessian, regressor gradient, second-order dynamics and plant layer remain
  refused. Polynomial followers own no armature slots: a constant hand-fold
  of follower rotor inertia is not valid when alpha depends on configuration.
  Armature on independent scalar slots remains a constant reduced inertia.
- Correctness: the floating-base integrator retract built the position update
  from the raw input quaternion, so a non-unit quaternion moved the base by
  its squared norm; the retract now normalises the input like every other
  kernel (`f = f o normalize`). Unit inputs are unchanged.
- Differentiation: the integrator backward runs on floating-base and
  spherical-joint models on the jax and torch surfaces. The state cotangent
  of `x_{k+1}` is pulled onto the gradient kernel's tangent rows at `q_{k+1}`
  through the chart's output map (`integrator_state_cotangent`: `R(q)` on the
  pin linear block, `0.5 q (x) (delta, 0)` on each quaternion block, identity
  on the MuJoCo linear block), then the `q` cotangent is pulled back to the
  input quaternion as for every other op. Both surfaces refused these models
  before; jax fell back to a non-differentiable call.
- Correctness: the second-order forward dynamics kernel (`fdsva_so`) now
  forwards the model pointer to the forward dynamics inner it reuses. With
  `runtime_joint_dynamics=True` on a damped robot the inner's bias read the
  runtime table through a null pointer; builds without runtime joint dynamics
  are byte-identical.
- Codegen: `enable_floating_second_order=False` no longer warns that
  floating-base second order is "under development"; it is a plain opt-out.
- Known limit: on a free-floating arm at very high accelerations (hundreds
  to thousands of rad/s^2) the float32 `fdsva_so` kernel returns two to three
  significant digits. The inertia matrix of such a model has a condition
  number near 5e4 and the kernel applies its inverse three times. The
  behaviour is the same as in 0.7.0, and the double build agrees with the
  reference. The floating diagnostic that compares `fdsva_so` with the
  reference therefore stays opt-in
  (`GRID_CUDA_FLOATING_SECOND_ORDER_ENABLE_FDSVA=1`) for every robot and is
  outside the receipt; with the flag set, iiwa14, rizon4 and gen3 fail and
  the five other floating robots pass.
- Tests: one shared thread-sweep helper (`test/cuda_equivalents/
  thread_invariance.py`) replaces the per-module loops in fifteen CUDA
  equivalence modules; the split driver fingerprints `from
  test.cuda_equivalents import helper` imports too (two helper modules had
  escaped it). gen3 joins the frame, tool-offset, quaternion-derivative,
  dCCRBA and integrator oracle tests, with its continuous-joint round-off
  classes recorded per key; the operational-space inertia oracle test checks
  every sample through the backward-error tiers instead of skipping
  ill-conditioned ones.
- Assets: the bundled rizon4 URDF's eight inertial elements now carry the
  vendor's current table (flexiv_description `jazzy` at 7d5dd28c, 2026-10-19)
  in place of hand-rounded values; kinematics and limits are unchanged.
  `grid_assets/robots/URDF_SOURCES.md` records the provenance.
- Receipts: the first Jetson AGX Orin (sm_87) receipt,
  `receipts/gpu-proof-sm87.json` with its header-key ledger, recorded at the
  0.7.0 receipt commit 607efc2: 2056 tests, 2055 passed and the one expected
  racecheck skip. It attests the 0.7.0 source, not this release; CI verifies
  it against the commit it was recorded at. The
  compatibility page's Orin row records that receipt in place of the 0.5.1
  smoke runs.

## [0.7.0] — 2026-10-31

Consumers rebuild their prepared artifacts (schema 2), declare pybind modules
with `python_extension=True` and pass `CollisionMargins` where a scalar margin
went before; the migration steps are on the documentation's *Migrating to 0.7*
page, which this changelog does not repeat.

- Make the spherizer's warnings errors on the generated-from-mesh collision
  routes (`collision=True`, `collision_native=True`, `grid-generate -c`,
  `grid-spherize`): a mesh whose voxel fill failed and would be replaced by a
  bounding-box cover, or a model with no spheres, stops generation because
  either silently changes the clearance rows a consumer bakes.
  `strict_collision=False` on `build_artifact`, `--no-strict-collision` on the
  two command lines, and `strict=False` on `spherize_urdf` accept them with the
  warning. The opt-out is part of the artifact's input key.
- Rename `ConsumerArtifact.descriptor` to `model_descriptor`, the name the
  robot handle uses for the same metadata.
- Keep the double-precision cells of the suites added in this release in the
  fp64 alpha lane (`make test-fp64`), outside the signed receipt, the policy
  the fp64 tier has had since 0.5.3; the receipt keeps a float cell of every
  configuration those suites cover.
- Add the skew revolute mimic fixture `revolute_mimic_fixed_tool` with
  closed-form mechanics checks of the numpy oracle and the generated CUDA
  inverse dynamics, forward dynamics, ABA, mass matrix and its inverse.
- Compile the CUDA equivalence runners with `-std=c++17`, the header's
  documented standard; the generated constexpr record accessors use switch
  bodies, which the runners' former `-std=c++11` flag rejected.
- Update GLASS to `6a82320`, which declares no `__restrict__` on its own
  interfaces and carries a regression for the selected-operand miscompile
  (nvcc 11.4 through 13.2 dropped the stores of an inlined scalar joint
  transform writer whose output a restricted gemm operand selected). The scalar
  joint transform writer is inlined again; no call frame in consumer suffixes.
- Add thread-local full-configuration and independent-scalar joint transforms,
  plus compact and dense native configuration-difference Jacobians derived from
  the model descriptor's coordinate partition. Document buffer ownership,
  runtime-table limits, parameter lifetime and defect composition.
- Repair admitted fixed-spherical Euler/semi-implicit step second derivatives
  in the CPU reference and generated CUDA. Stabilize small-angle reference
  Rodrigues coefficients. Clarify that `plant_step_hessian` differentiates the
  moving-basis gradient: it is not a fixed-chart or shooting-defect Hessian.
- Add checked generated cost-menu views, explicit full-shared/deep-spill
  fixed-base plant-Hessian views with matched evaluators, gradient initialization
  extents, and exact target EE inner scratch queries. Keep allocation, collective
  synchronization, invocation ownership and actual enclosing-kernel resource
  admission explicit. Correct the plant-Hessian launch-size query's missing
  runtime-transform reserve using the same resolved layout as its kernel.
  Numerical arithmetic and tier selection are unchanged.
- Add CPU model inspection and generated host/device coordinate/frame metadata
  with explicit independent ownership, xyzw conventions and typed canonical
  identity. A single-body-pose frame composer requires no FK pass or shared
  scratch and refuses nominal runtime-transform offsets. Wrapper metadata is
  derived from the same descriptor. Consumer artifact schema 2 validates the
  descriptor/header/binary association on build, reuse and source-free prepared
  load; older prepared artifacts require rebuilding. Descriptor identity is
  not complete dynamics or artifact identity.
- Omit zero-weight reduced projections in floating-base constant-joint CRBA
  while retaining composite inertia and transport through constant ancestors.
  Add FP32/FP64 floating and fixed-base descendant dynamics tests against
  independently locked models, including first and second derivatives.
- Preserve coordinate ownership in homogeneous derivative tables and EE
  gradient/Hessian metadata when constant joints are retained. Correct empty
  coordinate generation in integrator/plant arena binders. Add zero-DoF pose
  Hessian and Euler plant-gradient device canary tests plus nonempty controls.
  Preserve non-unit mimic scaling when an EE Jacobian column has just one
  contribution, including after a constant column is removed.
- Exclude constant-joint reduced rows/columns in fixed-base mimic CRBA, preserving
  composite inertia and ancestor transport. This removes a zero-size mass-matrix
  access exposed by FP64 memcheck through the Euler plant-gradient path.
- Omit constant-joint local columns and zero-weight projection reads in generated
  inverse-dynamics derivatives, second-order folds, frame Jacobians/Jdot and
  Coriolis metadata. Retain inherited body motion and force transmission. Add
  independent locked-model, poisoned-branch and empty-buffer CUDA regressions;
  these do not establish general zero-DoF wrapper or timing support.
- Match plant-step, gradient and Hessian C ABI gravity/timestep scalars to the
  selected precision, including MuJoCo entry points. FP64 callers previously
  passed doubles to float arguments; add signature and numerical regressions.
- Size the full-shared plant-gradient arena independently of the tier-selected
  integrator allocation. Reject oversized plant-gradient calls before launching;
  retain the tiered integrator-gradient path. Share spherical scratch dimensions
  and test compiled carve bounds, canaries and device admission. Fix template
  commas in generated debug-layout assertions.
- Correct constant-mimic coordinate evaluation: fixed-leader chains keep their
  composed offset without reading an unrelated q slot. Match block and
  thread/warp FK emission and omit zero local motion/projection contributions in
  the reference while retaining body motion and transmitted forces. Add
  direct/chained, empty-coordinate and FP32/FP64 CUDA regressions.
- Do not read placeholder velocity/acceleration slots or project zero local
  contributions in generated inverse dynamics for constant joints. Add a
  branched FP32/FP64 poison regression that preserves genuine NaN inputs.
- Update GLASS first to `9a24f37` for cooperative handoff reloads under
  restricted callers (the release pin is `6a82320`, above). Add embedded FP32/FP64 solve, eigenvalue-clamp and pivoted-inverse
  regressions with poisoned scratch and thread-count checks. Update
  pytest-gpu-proof to 0.5.0, enable receipt-tooling CPU checks on Python 3.10,
  and test compiler-metadata merge refusal and legacy-field compatibility.
- Capture consumer translation-unit dependencies with `nvcc -MM` and hash the
  selected non-system header contents into artifact and per-unit reuse keys.
  Build lookups rediscover include selection, including newly shadowing headers;
  prepared loads remain compiler-free. Explicit headers supplement discovery,
  while omitted system development headers remain a documented environment
  assumption. No stat-based hashing shortcut or kernel change is introduced.
- Project fixed-base skew-axis mimic forces and mass matrices through every
  nonzero motion-subspace component instead of a cardinal-axis index. Independent
  slider mechanics now check ID/FD/ABA/M/Minv, with first derivatives on cardinal
  slider/mimic cases. This is not a claim of general skew-mimic derivative support.
- Add an executable native/Python consumer migration example and process-death
  publication recovery tests. Document the non-transactional crash boundary and
  the tested GCC/CUDA scope separately from Clang flag recognition.
- Add independent environment and self clearances to collision feasibility checks
  through `CollisionMargins<T>` and the validating host factory
  `make_collision_margins`. Scalar calls still apply one margin to both; explicit
  per-side zero overrides are supported. The trailing self toggle, raw distances,
  normals and cost derivatives retain their meanings.
- Isolate consumer-library symbols by default. Native C entry points now require
  explicit default visibility; pybind initialization exports remain visible.
  Consumer compile and link share a recorded host-compiler selection, with
  GCC-only GNU-unique suppression. GRiD's wrapper export policy is unchanged.
- Add `python_extension=True` to consumer builds. Interpreter ABI identity guards
  pointer, content and object reuse and prepared loads; native artifacts remain
  independent of Python. Builds verify the declaration against exported Python
  initialization symbols before publication.
- Repair incomplete wrapper and consumer cache entries under a per-content
  publication lock. Private staging, object, pointer and identity temporary files
  distinguish concurrent threads as well as processes. Publication I/O failures propagate
  instead of being mistaken for a completed concurrent build. Malformed identity
  records are cache misses; permission failures remain errors.
- Include resolved source paths and suffixes in consumer reuse identity (including
  path-sensitive `__FILE__` expansions), and use
  distinct output paths for same-stem sources such as `kernel.cu` and
  `kernel.cpp`. Collision requests fingerprint resolved mesh paths and bytes
  before reusing a cached artifact.
- Fix generation for all-prismatic robots with fixed tool targets, initialize
  mimic coordinates on no-trigonometry transform paths, and use typed block
  loads on those paths. One-DoF second-order contraction uses an untiled width
  of one instead of failing to select a tile.
- Floor a warm compile job's memory prediction at the largest measured peak
  among variants of the same robot. A relink measurement cannot reduce that
  floor; first-job admission and the default for unmeasured jobs are unchanged.

## [0.6.0] — 2026-10-24

- Margin-aware collision checking (HJCD-IK ask G7). `grid_collision::config_free` on the block,
  warp and capsule-row paths and the header drivers `grid_cc_config_free` and
  `grid_cc_config_free_capsule` take a trailing `margin` (metres, default 0): a configuration is a
  hit as soon as any raw clearance is below the margin, robot spheres being tested at `r + margin`
  against the environment and the margin added to one side of each self pair, so exact contact at
  the margin is free and the default verdict is unchanged. `collision_distance`, the normals and
  the cost derivatives keep the geometric signed clearance; no margin-adjusted clearance is
  emitted. Gated warp against block and against the distance surfaces at 0, 5 mm and 2 cm, with a
  sweep from just below to just above each configuration's own threshold.
- Self-collision toggle (HJCD-IK ask G10). The combined checkers take `check_self` (default true);
  false skips the baked self-pair ranges so the verdict reflects the environment alone.
- Sphere-model validation tolerates the base chain (HJCD-IK ask V2). A link with no movable
  ancestor (a root link, or one reached from a root through fixed joints only) may be absent from
  the spherized URDF or carry no collision element; the validator warns and names it, because
  the generator drops base-chain spheres at bake time. Every other link keeps the strict rule:
  present, identical kinematic frame, spheres only, not empty when the source has geometry.
- `grid-spherize --report --geometry collision|visual` (HJCD-IK ask V3). The fidelity report
  measures the sphere model against the collision geometry by default, or against the `<visual>`
  shapes, whose numbers compare with fidelity tables published against visual meshes where the
  collision hulls sit well outside the links. The header line names the geometry source; a visual
  mesh that does not resolve to a local file is named and its link skipped. Generation still reads
  the collision elements only.
- Plant block emission scope (HJCD-IK ask E1). `gen_all_code` emits the `grid_plant` namespace
  for the `all` profile, for any request that carries a plant algorithm (the integrators,
  `fdsva_so`, the end-effector pose derivatives, `com`, `ccrba`, `dccrba`), baked cost or contact
  frames, or a multi-target batch, and whenever `emit_plant=True` (`grid-generate --plant`) is
  passed. A
  header generated for kinematics alone (`kinematics`, `dynamics-core`, a bare `end_effector_pose`
  list) no longer carries the barrier families, the activations and the menu presets; a comment
  names the rule. The bindings always carry the block; every `all` header is byte-identical.
- Environment ownership (HJCD-IK ask G8a). `grid_collision::make_host_environment` builds a
  validated `HostEnvironment` from plain rows (spheres `x y z r`, capsules endpoints and
  radius, cuboids centre, unit quaternion `w x y z` and full dimensions, planes normal and
  offset), throwing `std::invalid_argument` with the row on a non-finite number, a non-positive
  radius or dimension, a zero quaternion or normal; `HostEnvironment::view()` feeds the host
  primitives. `DeviceEnvironment` deep-copies the lists to the current device, records it, hands
  out the `Environment<T>` kernels take by value, frees on destruction and is move-only;
  `make_device_environment` does both in one call; `grid_cc_cuboid_from_quaternion` is the
  shared host and device box conversion. Gated against a hand upload (identical verdicts and
  clearances), host against device primitives, move semantics and returned device memory.
- Consumer artifact build (HJCD-IK ask G9, with G8b folded in). `grid_rbd.build_artifact(consumer,
  name, urdf, sources=..., headers=..., include_dirs=..., defines=..., ...)` compiles a caller's
  translation units against the `grid.cuh` generated for the robot (the codegen keywords of
  `register_robot`, plus `emit_plant` and the collision options `collision`, `collision_res`,
  `collision_native` and `spherized_urdf`, the sphere model validated against the URDF) and
  links them into an artifact under `<cache_dir>/consumers/<consumer>/`, with the store's rules:
  an identity over the URDF, options, codegen tree, sources and headers by content, defines,
  flags, toolchain, CUDA architecture and package version; a request pointer honoured only when
  the recorded identity matches; a content key that skips `nvcc` when the bytes were built
  before; per-unit object reuse; atomic publish; a manifest under a lock. `load_artifact`
  returns a prepared artifact without a toolchain and refuses one recorded for another device;
  `list_artifacts` and `plan_only=True` inspect without building. GRiD never binds the
  consumer's symbols. `register_robot` gains no collision flag: the runtime wrapper has no
  surface for the checkers.
- `grid-spherize --rebind-to kinematic.urdf spheres.urdf --out rebound.urdf` (HJCD-IK ask V1).
  Re-attaches a sphere model to another URDF of the same robot by link name, each sphere keeping
  its offset in its link's frame so its placement follows the target's kinematics; the result
  is validated strictly against the target and opens with a provenance comment (source and
  target digests, fidelity against the target's collision geometry when its meshes resolve,
  content hash of the body). A link the target lacks is an error. Strict validation stays the
  default for every robot.

## [0.5.5] — 2026-10-23

- Floating-base cost menu. `tracking_cost_menu` and its gradient and Hessian are
  emitted on a floating base (a free-flyer root with single-axis joints; a spherical
  joint is refused by name) in the tangent layout: the state term is the new
  `state_cost_tangent` on the residual `[difference(q_des, q); qd - qd_des]` under
  any activation, with tangent-indexed bounds whose base-pose entries carry no
  bound; the input terms, the torque barrier and the linear u feature act on the
  `NUM_VEL - 6` actuated inputs; the position barrier bounds the joint positions,
  the velocity barrier the tangent velocities; the linear x feature reads
  `[q[7:]; qd]`; the gradient is `2 NUM_VEL` wide and the Hessian `2 NUM_VEL`
  square, column-major. `GRID_PLANT_MENU_TANGENT`, `GRID_PLANT_MENU_NU` and
  `GRID_PLANT_MENU_NLX` state the layout. Zero base weights under the quadratic
  activation reproduce `quadratic_state_cost_tangent`. The frame terms are
  tangent-sized on both bases (identical to the x layout on a fixed base).
- `frame_velocity_cost` on a floating base: the configuration derivative of the
  frame twist is taken along the tangent, the root entering as six columns under
  the same rigid-motion rules as a joint; oracle and CUDA cell on go2.
- The barrier families take `COUNT` and `VAR_OFFSET` templates (defaults unchanged),
  the input family an `N` template (default `NUM_VEL`) and
  `linear_feature_cost_hessian` a leading-dimension template `LD` (default `N`), so
  the preset can place slices inside a larger gradient or Hessian.
- The cuBLASDx-era linalg scratch is gone from the generated header: the
  `grid_linalg_*` wrappers lose their ignored trailing `glass_nvidia_smem`
  parameter, the inners that carried `unsigned char *s_linalg_smem` as a reserved
  last argument (the end-effector pose inners, `centroidal_inner`, `dccrba_inner`,
  the contact and multi-target inners) drop it, and the zero-returning
  `GRID_LINALG_NVIDIA_MAX_HELPER_BYTES` and `GRID_EE_LINALG_SHARED_BYTES` sizers
  and their arena byte region are removed. A consumer that passed `nullptr` in
  that position removes the argument; no shared-memory size changes (the region
  was zero bytes).
- The orientation residual's SO(3) log map and inverse right Jacobian come from
  the vendored GLASS (`glass::thread::so3_log`, `glass::thread::so3_right_jacobian_inv`)
  instead of a private copy.
- One capability constant per cost-menu piece (`GRID_PLANT_HAS_ACTIVATIONS`,
  `GRID_PLANT_HAS_STATE_COST`, `GRID_PLANT_HAS_INPUT_COST`,
  `GRID_PLANT_HAS_LINEAR_FEATURE_COST`, `GRID_PLANT_HAS_FRAME_EVAL`,
  `GRID_PLANT_HAS_FRAME_POSITION_COST`, `GRID_PLANT_HAS_FRAME_ORIENTATION_COST`,
  next to the existing `GRID_PLANT_HAS_FRAME_VELOCITY_COST`, `GRID_PLANT_HAS_COST_MENU`,
  `GRID_PLANT_HAS_GRAVITY_TORQUE` and `GRID_PLANT_HAS_COST_FRAMES`), so an adapter
  can `static_assert` on what the header emitted instead of reading the skip comments.
- Smooth hinge activation (`GRID_PLANT_ACTIVATION_SMOOTH_HINGE`, id 4) in the cost
  menu: `w (sqrt(d^2 + eps^2) - eps)` on the bound violation `d = max(0, lo - v) +
  max(0, v - hi)`, zero inside the bounds and pseudo-Huber outside, with slope and
  curvature on the diagonal like the other activations; oracle, CUDA cell and docs
  (asked by Felix Mueh on GATO issue #20).
- The Pinocchio oracle's end-effector pose gradient is analytic (frame Jacobian and
  the roll-pitch-yaw rate map) and its pose Hessian is one central difference of
  it. The installed Pinocchio has no kinematic-Hessian binding, so the previous
  path differenced a differenced gradient with a noise floor near 1e-5; the fp64
  pose-Hessian cells now pass at the fp64 tolerance class on every robot. The
  reference drops a duplicated copy of its activation block.
- Legacy code retired. `grid_codegen/_reference_impl.py`, an early numpy reference
  bound into the generator as `test_*` methods, is deleted: its `mxS` dispatched
  on a subspace entry equal to +1 and so dropped the velocity-product term of a
  revolute joint with a negative axis (GATO issue #22, reported by Felix Mueh).
  RBDReference is the one reference; `examples/codegen/print_reference_values.py`
  prints its intermediate passes. The reference manifest gains
  `signed_axis_arm` (+Z, -Z, +X and -Y revolute axes), so the signed-axis property
  is locked against Pinocchio where the reference lives and in the CUDA receipt.
- Clean break on compatibility knobs: `allow_fp64` (the fp32-compute, fp64-copy
  upcast; `dtype="float64"` is the fp64 tier), the `all-dynamics` /
  `dynamics-only` / `kinematics-only` profile aliases, the parser's
  `alpha_tie_breaker` alias of `joint_ordering`, and the parser's
  `floating_base_convention="legacy"` layout switch with its permutation helpers
  (the pinocchio layout is the only one on every surface). With that switch gone
  the identity normalize and denormalize helpers on `Robot` and `RBDReference`
  and the `normalize_input` / `public_output` keywords on the RBDReference
  dynamics entry points are removed as well; every call takes and returns the
  pinocchio layout. RBDReference drops its unused `xfail_if_mimic` helper and
  the convention test.

## [0.5.4] — 2026-10-21

- Docs: the compatibility page records the JAX 0.11 CUDA initialization
  warning under Compute Sanitizer (fabric handle support requires IMEX
  channels; reproduced without GRiD) as an accepted limitation of the
  combined sanitizer invocation, with the NumPy and PyTorch surfaces passing
  at zero errors.
- Cost menu. `grid_plant` gains the activation layer (quadratic, pseudo-Huber
  with a positive `eps`, the relaxed log barrier and the one-sided quadratic
  barrier on bounded feature values), the activated terms `state_cost` and
  `input_cost`, the linear feature residual
  `linear_feature_cost<T, M, N>` (`A v + b - target` over the state or the
  input with a caller matrix), baked cost frames (`cost_frames=` on
  `gen_all_code` and `register_robot`: named joints or fixed joints with their
  offsets, the end-effector target always frame 0) with `frame_eval`,
  `frame_position_cost`, the log-map `frame_orientation_cost` and, on fixed
  base, `frame_velocity_cost` with its analytic configuration derivative, the
  caller-scratch `gravity_torque` (RNEA at zero velocity) for gravity-holding
  torque targets, and `tracking_cost_menu` behind `cost_menu_params<T>`: a
  per-term activation choice and parameter per knot, linear features on `x`
  and `u`, the frame orientation and twist and a second frame position. Every
  existing term keeps its bytes and the quadratic activation reproduces it;
  `RBDReference` carries the same functions, checked against finite
  differences, and the CUDA plant suite compares every term with the
  reference on iiwa14, go2 and fr3 and the menu preset with the composition of
  its terms.
- Topology helpers. The header states the rule for `TOPOLOGY_HELPERS_COUNT`
  (`(not serial) * (5n + 1) + (not identical S) * n`, `n = max(NUM_POS,
  NUM_JOINTS)`: iiwa14 0, a three-joint +Z, -Z, +X arm 3, rizon4 7) in
  `examples/cuda/README.md`, `examples/cuda/wrapper_types.md` and the agent
  integration guide; emits `grid::TOPOLOGY_HELPERS_T_COUNT<T>()`, the helper
  block's footprint in T elements, next to the count so an arena sized in T
  reserves `COUNT + TOPOLOGY_HELPERS_T_COUNT<T>()`; and, in a `DEBUG_MODE`
  header, asserts at the top of every helper-reading `_inner` that the pointer
  is not null when the count is nonzero. Release headers gain the one
  constexpr line only.
- Suggested thread counts. Every header ends with `grid::<ALGO>_SUGGESTED_THREADS`
  for each algorithm it carries, plus `TRACKING_COST_SUGGESTED_THREADS` when the
  plant preset is emitted: the smallest multiple of 32 covering the widest
  block-parallel compute loop reachable from the algorithm's kernel, read back
  from the emitted code at generation time and clamped to [32, 1024]. Copy and
  zero-fill loops do not count. The constants are GPU-independent and untuned;
  a consumer that fuses several algorithms into one kernel takes the max over
  the ones it calls instead of `MAX_PERF_LEVEL_THREADS`, and `launch_cfg`
  stays the tuned override. No kernel body changes; the block reopens the
  namespace after everything else (fragment `suggested_threads`).
- Smooth joint friction. `GRiDCodeGenerator(..., FRICTION_MODEL="tanh",
  FRICTION_WIDTH=w)` and `register_robot(..., use_joint_dynamics=True,
  friction_model="tanh", friction_width=w)` replace the Coulomb term
  `friction*sign(qd)` by `friction*tanh(qd/w)` (w = 0.03 rad/s by default, one
  value for every velocity slot or one per slot). The inverse-dynamics
  gradient carries its slope `(friction/w) sech^2(qd/w)` on the velocity
  diagonal, the second-order kernels carry `-(2 friction/w^2) tanh(qd/w)
  sech^2(qd/w)` on the qd-qd triple diagonal, and the forward-dynamics
  derivatives follow by composition, so a consumer that linearizes at rest
  sees the friction slope the sign model does not have. `RBDReference(...,
  friction_model=, friction_width=)` is the matching reference. On a
  `runtime_joint_dynamics` build the width is the third row of the mutable
  table (`set_joint_dynamics(friction_width=)`, `handle.joint_friction_width`,
  `grid::JOINT_DYNAMICS_PARAMS_COUNT`). The default sign model and every
  friction-free robot emit byte-identical headers. Tests cover fr3 (friction
  and a mimic joint) at rest and inside the width on the CUDA runner, the
  numpy, jax and torch surfaces and the runtime table, and the reference
  against its own finite differences on fr3 and floating iiwa14.
- Release measurements: the core and wrapper dataset is the 21 October 2026
  session at one commit (315 workers, 1,890 measurements at 300 samples per
  repeat), replacing the stitched September and October captures. It adds the
  Hessian wrapper cells and the CPU and GPU baselines at the same protocol, so
  the published selection carries no accepted source drift. The secondary
  table keeps its 30-sample captures.
- Tests: the external-force CUDA modules run their pinocchio leg on every robot.
  gen3 was left out because the modules passed tolerance keys RBDReference did
  not have, which fell back to its 1e-7 default; the mimic robots were left out
  because the pinocchio oracle placed per-body wrenches through a mimic-free
  joint list. RBDReference (external/RBDReference) now refuses unknown tolerance
  keys, carries forward_dynamics and inverse_dynamics_gradient buckets, maps a
  wrench on every body including mimic-driven ones, and checks external forces
  on every robot against pinocchio.
- Tests: test_osc_inertia checks every sample through the normwise backward
  error of the task-space inertia (the check the frame-Jacobian suite uses)
  instead of passing over ill-conditioned samples.
- Tests: g1 floating joins the integrator gradient's float32 norm-bound class
  with a bound measured on the Jetson AGX Orin (sm_87), where the RK4 gradient at
  the most energetic sample rounds three times wider than on the RTX 5090. The
  entrywise check runs first and still passes on the 5090.
- Receipts: compute-sanitizer racecheck is unsupported on the Jetson Orin's
  integrated GPU ("GPU debugging features are disabled"); the racecheck cell
  skips on that exact message and the sm_87 receipt row carries its own
  expected-skips baseline listing that one cell. The primary baseline stays empty.
- Docker: create the sample robot's output directory before generating its
  header. The corrected 0.5.3 image builds and publishes in CI. An RTX 5090
  container smoke test passed on 2026-10-19: precompiled iiwa14 values on all
  three backends, new-robot compilation, autograd and cache-only reload.

## [0.5.3] — 2026-10-18

Published on PyPI and GitHub. Includes the changes listed under the
TestPyPI-only 0.5.2 rehearsal below.

- Fix per-sample external-force indexing in batched inverse/forward dynamics,
  ABA, their gradients, and integrator value/gradient kernels. Previously every
  sample used the first force row. Single-sample and no-force calls are unchanged.
- Add real-robot installed-wheel numerical acceptance checks to the release gate
  and signed suite, including independently varying force rows across NumPy,
  JAX and PyTorch. TestPyPI rehearsals now explicitly require exact artifact-hash
  matching, the numerical matrix, and independently installed source archives.

## [0.5.2] — TestPyPI rehearsal only

Not released on production PyPI; superseded by 0.5.3.

- Benchmark validation checks large Hessians in bounded-memory chunks and releases
  completed snapshots sooner. Checked entries, tolerances and timed calls are unchanged.
- Receipt resumption requires a successful shard and an explicit clean receipt at the
  current commit; missing-tool skips and missing receipts are rerun, not retained as proof.

- URDF parser (external/URDFParser): an `<inertial><origin rpy>` now rotates the inertia
  tensor into the link frame before the parallel-axis shift; it was taken unrotated, which
  put the UR5e's shoulder and wrist inertias 10 percent off pinocchio. A prismatic joint
  whose `<origin>` is rotated now translates through that rotation in the homogeneous
  transform used by the end-effector pose; the 6x6 motion transforms and the dynamics were
  already right. None of the ten shipped robots exercises either case in a form the receipt
  could see, so no generated header changes.
- Parser oracle: `test/test_urdf_oracle.py` checks every shipped robot and every parser
  fixture against pinocchio, body inertias and joint placements at random configurations,
  in the CPU lane; the parser's own suite gains the same oracle over its fixtures and a
  fixture with rotated inertial origins, a rotated prismatic origin, a massive fixed child
  and hyphenated joint names. The parser CI job installs the dev set so the oracle runs.
- Codegen: a fixed-joint target whose name is not a C identifier (`tool0-flange`) now
  emits valid symbols; the raw name still keys the lookup and the string macro.

- Benchmark collector: Frax's floating-base cells validate on the samples whose Euler
  chart is well conditioned (1/|cos pitch| at most 10) and record the excluded count in
  the cell and the report; every sample is still timed. Near the pitch singularity
  Frax's fp32 Cholesky solve of its Euler-chart mass matrix carries 1e-3 to 1e-2
  relative error on the GPU while the transport is exact in float64.
- Python 3.13: the wheel matrix and the classifiers add CPython 3.13; the CPU test lane
  runs on 3.10, 3.12 and 3.13 (pytest-gpu-proof needs 3.11 or newer, so its two scope
  tests skip on 3.10).
- Error messages: the bindings and `grid-generate` now say the cause and the next action
  (missing nvcc or driver, a URDF that does not parse, a missing `[torch]` or `[jax]`
  extra, a robot built without a framework, a stale or damaged cache entry); exit codes
  and exception classes are unchanged. `test/test_error_messages.py` pins the wording.
- Zero expected skips: the floating-base `end_effector_pose_gradient` and `_hessian`
  cells run by default for every robot (`GRID_CUDA_FLOATING_ALGORITHMS` only narrows);
  the plant and centroidal runners launch at a register-safe 256 threads, which brings
  back the six plant cells and go2 centroidal; the six cells that exceed the GPU's
  shared-memory or register limits at every tier are de-collected with the reason at
  the site. `test/gpu-proof-expected-skips.txt` is empty.
- Receipts by architecture: `test/gpu-proof-receipts.yaml` maps the GPU architecture to
  its receipt file; `gpu-proof.json` (sm_120) keeps gating CI, a Jetson records under
  `receipts/`, `make verify-all` checks every receipt on disk and
  `test/receipt_integrity.py --table` prints compatibility rows.
- Precision: the validated path is fp32 on the GPU. The fp64 tier (`dtype="float64"`) is kept as an
  alpha feature: its tests carry the `fp64_alpha` marker, run with `make test-fp64`, and sit outside
  the signed receipt by collection; one numpy iiwa14 parity test stays in the receipt as a canary.
  Registering an fp64 robot warns once. The dccrba smoke runner now runs in float like every other
  runner, which brings the g1-floating and h1_2-fixed cells back.
- Multi-architecture builds: `GRID_RBD_CUDA_ARCHS=86,89,90,120` compiles one robot
  library for several GPUs (cache keys include the list; launch tuning follows the
  `cuda_arch` given); the Docker image carries iiwa14 built that way.
- Release gate: `tools/release_fresh_install.sh` (`make release-check`) builds the sdist
  and wheel, installs the repaired wheel into a throwaway venv outside the checkout and
  exercises both entry points (`load_robot` on iiwa14 against RBDReference; `grid-generate`,
  `nvcc` and `examples/cuda/validate.py`). RELEASING.md requires it before freezing.
- Install recipes: `install/docker/Dockerfile` and `.github/workflows/docker.yml` publish
  `ghcr.io/a2r-lab/grid` (CUDA 13.2 devel base, grid-rbd from PyPI, `jax[cuda12]`, torch
  cu128, baked iiwa14 header; robots compile on first load); `install/environment.yml`
  (conda) and a uv recipe on the installation page. The Docker image builds in
  CI without a GPU; the 0.5.3 image also passed the RTX 5090 smoke test described
  above. The conda recipe remains unvalidated.
- Tutorials: `examples/cuda/fused_control_step/` fuses a computed-torque control step
  around `inverse_dynamics_device` in one kernel and checks and times it against the
  host-function path (`build_and_time.sh --json`); `examples/jax/ik_gradient_descent.py`
  runs `jax.grad` through `end_effector_pose` with a hand-written descent. Both have site
  pages; `docs/test_doc_examples.py` covers them on CPU.
- Docs: platform claims now state what ran (Linux x86-64, Ubuntu 24.04, CPython 3.12, CUDA
  toolkit 13.2, driver 615.71.09, torch 2.12.0 cu128, jax 0.10.0 with the cuda12 plugin, one
  RTX 5090 sm_120); "CUDA 12 or 13", "jax[cuda13]", "sm_8x remain supported" and "cu128 or
  newer" are replaced by "untested". The compatibility page has a "What we ran" table; Jetson
  Orin (sm_87) and Xavier (sm_72) rows are planned.
- Release figures: the unreferenced `stacked_all` and `grid_composition` outputs are removed
  from `docs/plot_release_figures.py`, the manifest and the tracked assets; the release
  measurements page documents how the figure set is regenerated.
- Benchmarks: the release collector covers the Frax floating-base RNEA and FD gradients
  (Euler-coordinate transport in `frax_floating.py`), the GRiD CUDA end-effector pose
  gradient and the BARD autograd end-effector pose gradient; the CUDA bridge registers one
  operation per context through `init_grid_kernel_attr_<op>_checked` and links with
  `--shared` again; `test/benchmarks/timing_night.sh` runs the gap cells, the release
  re-collection and the fused control-step microbench as one resumable overnight job.
- **Checkout layout:** `config/` is now `grid_assets/` (`robots/` for the sample
  URDFs, `launch_configs/` for the tuned per-GPU profiles). Nothing in the wheel
  changes; only paths inside a checkout (`grid_assets/robots/iiwa14.urdf`).
- Examples default to the vendored sample URDFs; `robot_descriptions` is no longer
  needed to run them.
- Developer install: `install/requirements-dev.txt` pins the Pinocchio oracle
  (`pin<4`), `install/developer_install.sh` installs the GPU frameworks (opt out
  with `SKIP_GPU_FRAMEWORKS=1`); the base install stays NumPy-only.
- Documentation consolidated: the README is a router to the site, the site has one
  story per topic, and the generated header is documented with both init paths.
- Maintainers: publishing a tag now requires a fresh release-policy receipt; the
  Pinocchio peer suites run on every PR.

## [0.5.1] — faster per-robot builds + receipt infrastructure (2026-10-11)

- **Per-robot `robot.so` builds are 4–8x faster**: multi-unit build with a
  per-unit object cache kept forever and `GRID_RBD_BUILD_JOBS` (iiwa14 ~100 s,
  was 10 min; go2-floating ~2 min, was 13; g1 pin-only ~6 min, was 48). A
  wrapper-only change rebuilds only the touched units.
- **Compile-on-first-use**: `get_robot(name, urdf_path=...)` compiles and
  registers on a cache miss with a one-line build estimate; `GRID_RBD_QUIET=1`
  silences it.
- **Cache maintenance**: `python -m grid_rbd.gc_cache` (dry run; `--execute`).
- Opt-in `GRID_RBD_SPLIT_COMPILE=N` (nvcc `--split-compile` on the heavy
  unit), content-keyed; off by default.
- `algorithm_list` closure fixes (`forward_dynamics_parameter_gradient` needs
  `forward_dynamics`; the integrator gradients need `integrator`).
- Reproducible sdist/wheel builds in CI (`SOURCE_DATE_EPOCH`); the PyPI
  digests match the CI `SHA256SUMS`.
- Maintainer-side: CUDA test runners register only the kernels they launch and
  the GPU receipt runs two shards side by side, so a full receipt takes hours
  instead of half a day. The dated engineering log is `docs/design_history/engineering_log.md`.

## [0.5.0] — first PyPI release (alpha)

The first release installable as a package. `pip install grid-rbd` gives the
code generator, the NumPy / JAX / PyTorch bindings and the pinned peer
libraries in one distribution; robot CUDA is still compiled on your machine at
`register_robot` time. The tested boundary is Linux x86-64, CPython 3.10–3.12,
CUDA 12+/13 with one RTX 5090 (sm_120). Jetson-class devices are supported by
design but not certified by this release's receipt.

### What is new since the 2022 paper code

The paper covered fixed-base RNEA, forward dynamics and their first-order
gradients as generated CUDA for a handful of arms. This release is one large
update on top of that, organised here by theme:

- **Packaging.** One `grid-rbd` distribution with `jax`, `torch`, `all` and
  `dev` extras; sdist and manylinux_2_34 wheels for CPython 3.10–3.12; a
  prebuilt CPU `_core` extension. Pinned URDFParser and RBDReference sources,
  GLASS headers, launch profiles and peer licenses are bundled with a
  provenance manifest (`grid_codegen.resources.bundled_provenance()`), so an
  installed package needs neither Git nor a retained checkout.
  `tools/check_installed_package.py` validates an installed artifact from
  outside the checkout, including NumPy / JAX / PyTorch values and autograd
  against the oracle on a GPU.
- **Floating-base support.** Free-flyer root with Pinocchio conventions
  (`q = [x, y, z, qx, qy, qz, qw]`, tangent `[linear; angular]`), a `legacy`
  ordering flag, and run-to-run bit-deterministic floating-base reductions.
- **Python bindings, `grid-rbd`.** `register_robot` / `load_robot` return
  NumPy, JAX (`jax.jit`-able FFI) and `torch.autograd`-aware handles over one
  content-addressed per-robot `.so` cache; runtime contexts with their own
  arenas, streams and launch overrides; torch CUDA-Graphs capture;
  allocate-once host round trips on all three surfaces. Cache keys hash the
  installed generator and parser sources and the GLASS header bytes,
  independent of install location.
- **Second-order derivatives.** IDSVA-SO in body and world frame with a
  codegen-time dispatcher, FDSVA-SO, the end-effector pose Hessian and the
  integrator Hessian.
- **The rest of the dynamics stack.** Direct `Minv`, CRBA, ABA, external-force
  gradients (`f_ext_gradient`, `f_ext_gradient_dq`, contact-frame wrench
  mapping via `contact_frames=`), the inertial-parameter regressor family
  (`Y`, ∂Y/∂(q,v), ∂q̈/∂π, kinetic/potential-energy regressors), and the
  centroidal family (CoM + Jacobian, CCRBA, `dccrba`, CMM time variation,
  Coriolis matrix, energy, gravity, nonlinear effects).
- **Kinematics.** End-effector pose / Jacobian / Hessian, general-frame
  `frame_jacobian` (LOCAL / WORLD / LWA) and its time derivative,
  operational-space inertia, runtime multi-target positions and gradients,
  runtime end-effector targets with per-target offsets.
- **Integrators and the `grid_plant` layer.** Euler / semi-implicit Euler
  steps with analytical gradients, quadratic state/input, CoM and momentum
  costs, joint log-barriers, `plant_step` / `plant_step_gradient` /
  `plant_step_hessian` for trajectory-optimization solvers (GATO, MPCGPU).
- **Joint coverage.** Revolute, prismatic, fixed, floating, planar and
  translation (decomposed), spherical (quaternion), arbitrary skew axes, and
  mimic joints on every algorithm including all gradients and second order.
- **Runtime-mutable model parameters.** Inertias, transforms, joint damping
  and friction, tool/payload welding (`attach_tool` / `tool_fext`) without
  regenerating or recompiling the robot.
- **Collision checking.** URDF collision geometry spherized at codegen time
  into a one- or two-tier covering-sphere model (`grid-spherize`,
  `--collision`), block-cooperative `grid_collision::config_free` with a
  race-free shared hit flag, per-pair distances, a collision cost with
  gradient, constant-memory sphere tables, and warp-scoped `config_free` /
  `collision_distance` for multi-candidate solvers (HJCD-IK).
- **MuJoCo / mjx convention twins.** Every kernel can also be emitted in
  MuJoCo's output convention (`handle.mujoco.<method>`), values and
  derivatives, for drop-in comparison against mjx.
- **Resource tiers and spill.** Shared / lite / minimal shared-memory tiers
  with surgical global-workspace spills so humanoid-scale robots (G1, H1-2,
  H2+) fit on desktop and embedded GPUs; per-GPU tuned launch configurations.
- **Peer libraries as pinned products.** [URDFParser](https://github.com/A2R-Lab/URDFParser),
  [RBDReference](https://github.com/A2R-Lab/RBDReference) (NumPy oracle
  validated against Pinocchio) and [GLASS](https://github.com/A2R-Lab/GLASS)
  (GPU small-block linear algebra) each live in their own repository and are
  pinned by commit; GRiD vendors GLASS into the generated header.
- **Validation.** Every algorithm exists on two surfaces that are tested for
  agreement (NumPy oracle vs generated CUDA); GPU results are recorded in a
  signed [pytest-gpu-proof](https://github.com/A2R-Lab/pytest-gpu-proof)
  receipt that CPU-only CI verifies against the source fingerprint. A release
  requires one fresh full run under the strict release policy with no carried
  shards (`test/run_validation.py --full` / `--finalize`); this release ships
  that receipt.
- **Performance.** Branch-major packing, bit-identical barrier fusions in the
  second-order kernels, allocate-once host round trips, and the published
  [release measurements](https://a2r-lab.org/GRiD/release_measurements.html)
  against Pinocchio, MuJoCo, mjx, MuJoCo Warp, BARD and Frax (including
  Frax's floating-base model and end-effector pose gradients for every library
  that exposes a Jacobian), a no-I/O comparison against the CPU libraries and
  a resident-wrapper group.

### Known limitations

- One compiled artifact per GPU architecture; the model and API carry over
  between machines, the binary does not.
- Collision checking is exposed through the generated CUDA interface, not yet
  through the Python handles.
- `plant_step_hessian` is NumPy/CUDA only; `fk_batched` is NumPy only.
- Closed kinematic loops are unsupported.
- No Windows, macOS, Jetson or precompiled-robot wheels.

[0.7.8]: https://github.com/A2R-Lab/GRiD/compare/v0.7.7...v0.7.8
[0.7.7]: https://github.com/A2R-Lab/GRiD/compare/v0.7.6...v0.7.7
[0.7.6]: https://github.com/A2R-Lab/GRiD/compare/v0.7.5...v0.7.6
[0.7.5]: https://github.com/A2R-Lab/GRiD/compare/v0.7.4...v0.7.5
[0.7.4]: https://github.com/A2R-Lab/GRiD/compare/v0.7.3...v0.7.4
[0.7.3]: https://github.com/A2R-Lab/GRiD/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/A2R-Lab/GRiD/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/A2R-Lab/GRiD/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/A2R-Lab/GRiD/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/A2R-Lab/GRiD/compare/v0.5.5...v0.6.0
[0.5.5]: https://github.com/A2R-Lab/GRiD/compare/v0.5.4...v0.5.5
[0.5.4]: https://github.com/A2R-Lab/GRiD/compare/v0.5.3...v0.5.4
[0.5.3]: https://github.com/A2R-Lab/GRiD/compare/v0.5.1...v0.5.3
[0.5.2]: https://github.com/A2R-Lab/GRiD/compare/v0.5.1...94f4e5c
[0.5.1]: https://github.com/A2R-Lab/GRiD/releases/tag/v0.5.1
[0.5.0]: https://github.com/A2R-Lab/GRiD/releases/tag/v0.5.0
