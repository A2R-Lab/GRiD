# GRiD agent guide — debugging, patterns, pitfalls (what works, what doesn't)

Hard-won institutional knowledge from the multi-agent campaigns on `modernizing-tests`
(F/G/H/I/J/K + the mimic-completion + perf/SO-audit rounds). **Read this before debugging a
GRiD codegen/CUDA issue or doing a refactor.** GRiD = Python codegen (`GRiDCodeGenerator`)
emitting CUDA C++ from URDFs; numpy/pinocchio reference oracle lives in `RBDReference`.

> **APPEND-ONLY: never renumber or retitle existing §IDs.** A dozen source files cite
> sections by ID (grep `§1j` / `agent_debugging_guide` to see); three legacy tail sections
> are all literally titled "7.x" — leave them, and give NEW tail sections fresh unique IDs
> (`7.z4`, `7.z5`, …). New bug classes go at the END of their numbered family.

## Symptom → section index (start here)

| Symptom you're staring at | Go to |
|---|---|
| Mimic robot: buffer overflow / garbage past `nv` entries | §1a |
| One bug appearing across MANY algorithms at once | §1b (shared linalg helper), §1j (beta=0 GEMM), §1p (stale GLASS pin) |
| All-zeros output that "ran fine" | §1c (silent launch fail), §1l (missing barrier before epilogue) |
| Floating base: wrong dynamics, no error, off-by-one-slot flavor | §1e (nq vs nv input stride) |
| mjx/`_mujoco` output "wrong" vs pin | §1k (it's a KNOWN frame transform — check the pin baseline first) |
| Kernel won't launch >48KB smem / `cudaErrorInvalidValue` on a variant | §1f (unregistered variant), §1z (probe checked the wrong kernel) |
| Results differ run-to-run at last ULP (floating base) | §1q (atomicAdd fold order) |
| "undefined `*_inner`" at nvcc time on a subset/high-DOF build | §1m (dispatcher vs emission gate), §1aa (helper gated behind unrequested algo) |
| NaNs from a direct `*_inner` call in YOUR kernel | §1n (usually caller wiring, not codegen) |
| "out of memory" on a nearly-empty GPU (big robot) | §1y (int overflow in size arithmetic), §1v (stack `const T[]`) |
| Kernel got SLOWER after adding per-thread arrays | §1u (register-array spill — block-share it) |
| Spill tier still over budget after "reducing" | §1t (reduction must apply inside the max()) |
| Sanitizer (racecheck/initcheck) findings | §1r (widened loads and timing-only reads) FIRST |
| Fixed-target EE chain silently wrong/dead | §1s (fixed jid has no link) |
| Spherical fixed-base buffer too small | §1ab (`n+fb` is not a position-space width) |
| Equivalence test flakes / stale results after codegen edit | §0 (cache discipline), §7 (test-infra gotchas) |
| FFI/jax/torch "kernel launch failed" | §7.z3 (THREE distinct causes) |
| Wrapper builds broken only on fixed-base or only floating | §1i (non-uniform signatures), §1x (backend delegation kwargs) |
| A `.so` behaves like OLD code after an edit | §7.z (bindings cache poisoning), and rebuild `_core` via `make build` |
| Driver wedged, every GPU run hangs | §7.x "SIGKILLing a running big-SO exe…" (never SIGKILL GPU exes) |
| Second derivatives wrong only at the floating root | §7.z2 (dropped dN(0) chart-slope term) |

---

## 0. The validation checklist (do these EVERY time — they each caught a real bug)
1. **Verify build identity before re-validating.** The content-keyed caches
   self-invalidate when their inputs change. Preserve them; inspect the recorded
   source/header/toolchain hashes before blaming a stale build. For an ad-hoc
   runner, explicitly regenerate its header and verify the executable embeds
   it. Do not clear shared caches while another process may be using them.
2. **Gate-A byte-identical** for any refactor or opt-in algorithm: capture the generated `grid.cuh`
   for representative robots (iiwa14-fixed + a floating + a big robot) BEFORE your change, regen
   AFTER, `diff`. Must be empty (refactor) or confined to your new opt-in kernel (additive).
3. **Floating + fixed codegen smoke, not just `py_compile`.** A floating-codegen regression (the
   single-axis-S guard hitting the 6-DoF floating root) slipped past `py_compile` — it only
   surfaced when actually generating a floating header. Use
   `gen_all_code(algorithm_list=[...])` per robot/base.
4. **AST dup-key check `external/RBDReference/tests/tolerances.py`** after any RBDReference merge — multiple
   agents add the same `(robot, algo)` key → silent duplicate dict keys.
5. **For refactors: compare the full before/after test SET, not the count.** (See §3, F1.)
6. **Confirm your merge touched ONLY the files you expect** (`git diff --stat HEAD~1 HEAD`).
7. **Propagate to docs + READMEs (main + ALL submodules) + examples** for any rename / new feature /
   convention change — grep them for the OLD names/values too. Code-only changes leave docs stale (§8).

---

## 1. Recurring bug classes (these bit us 3+ times each — check them first)

### 1a. Per-body scratch sized by NV/`num_pos`, must be NB/`num_joints` (MIMIC overflow)
**The single most common bug this session** (h1_2 RNEA `s_vaf`, B2-SO body scratch, integrator
`s_vaf`; `_centroidal.py:64,88` `s_vaf=18*n` is a latent suspect). Mimic joints carry **0 DoF**,
so for mimic robots `NUM_BODIES (NB) > NUM_VEL (NV) = NUM_POS`. Any scratch buffer that an inner
writes **body-indexed** (stride over NB) MUST be sized by `get_num_joints()`/NB, not
`get_num_pos()`/`get_num_vel()`/NV. Undersizing overflows into the adjacent buffer (e.g. `s_vaf`
→ `s_Minv`), corrupting downstream silently.
- **Symptom:** a mimic robot's output is wrong in a way that looks "random" / global, while the
  non-mimic version is exact. Often the corruption is in a DIFFERENT tensor than where the
  undersized buffer lives (it overflows into a neighbor).
- **Fix:** size by NB when `robot_has_mimic_joints()`; mirror how `_forward_dynamics_gradient.py`
  sizes its fd_du kernel. Also remember `alpha*s_sign` (the mimic multiplier + motion-subspace
  sign) folds — dropping it is the OTHER recurring mimic gradient bug.
- **Grep:** `s_vaf|s_XImats`-adjacent temps, `18*n`, `6*n` per-body buffers across `algorithms/*.py`.
- **Caller-carved scratch (2026-12-08).** The same mistake hides one level up: a caller hands an
  inner a region it sized itself. `nonlinear_effects`, `generalized_gravity` and `gravity_torque`
  gave `inverse_dynamics_inner` `6*num_pos` (it writes `6*NB`); `minv_inner` on the inv(CRBA) path
  gave `crba_inner` its own no-F region, `43*NV + 72*bfs_width` on a fixed base (it writes `36*NB`),
  which overruns once a robot has several followers per coordinate (one coordinate, four bodies:
  115 against 144, through `s_F` and out of the arena of `minv`, `forward_dynamics` and `aba`).
  fr3 and h1_2 fit, so no shipped robot showed it. Rule: a caller's region is at least the
  callee's own `*_inner_temp_mem_size()`.
- **memcheck is blind to most of these.** `s_temp` is followed by `s_topology_helpers` in every
  arena, so a short overrun lands inside the launch's shared memory (fr3's bias kernels overran by
  24 bytes into 220 bytes of topology ints: zero memcheck errors, no fault).
  `test/cuda_equivalents/mimic_scratch_model.py::scratch_last` rewrites a generated header so
  `s_temp` is carved last; the same overrun then leaves the arena and memcheck reports it.
  `test_cuda_mimic_scratch_bounds.py` runs both layouts; `test/test_inner_scratch_covers_callee.py`
  is the static twin. `test_shared_arena_covers_carve.py` cannot see this class: launch size and
  carve agree on the wrong number.

### 1b. Shared linalg-helper bugs (one bug, fleet-wide blast radius)
`gen_matmul` in `helpers/_lin_alg_helpers.py` used `36*((index/num)%NUM_JOINTS)` — for mimic
(NB>NJ) the last mimic body wrapped `%NUM_JOINTS` back to block 0 and read body-0's inertia,
corrupting the entire composite-inertia chain. **No-op for non-mimic (NB==NJ), so it hid for ages**
and only surfaced via fr3 second-order equivalence.
- **Lesson:** when a mimic algorithm is globally wrong but CRBA/Minv are green, suspect a SHARED
  helper with an NB-vs-NJ index, not the algorithm itself. Shared helpers (`_lin_alg_helpers.py`,
  `_code_generation_helpers.py`) are high-blast-radius — validate non-mimic byte-identical AND a
  mimic robot after touching them.

### 1c. Silent CUDA launch failures (zeros masquerading as results)
A heavy kernel with **no `__launch_bounds__`** (osc_inertia, ~100+ regs) fails to launch at high
thread counts ("too many resources requested for launch"). If the runner only `cudaDeviceSynchronize`s
and never checks `cudaGetLastError`, the **zeroed output looks like a real (wrong) answer**, and a
PERF harness records a **bogus-fast timing** the autotune argmin then wrongly picks as "best."
- **This was MISDIAGNOSED TWICE** as a "broken mimic-Minv-compose gap" before the real cause (a
  512-thread launch failure) was found. The mimic Minv was always correct.
- **Always** `cudaGetLastError()` + `cudaDeviceSynchronize()` after launches and FAIL LOUDLY.
  Clamp launches to `cudaFuncGetAttributes().maxThreadsPerBlock` (the register cap, which can be
  BELOW the `__launch_bounds__` thread cap). The benchmarked kernels carry launch_bounds (compiler
  fits registers) so they're safer; un-annotated opt-in kernels are the risk.
- Audit any opt-in runners that still omit this error check and add it.

### 1d. Cross-cutting convention flips miss non-uniform encodings (sign/unit changes)
Flipping a convention (R5: gravity `+9.81` → `-9.81`) by grepping ONE pattern (`*gravity`) negated
every multiply-form but MISSED the vector-assignment forms — `a_world[5] = gravity`,
`gravity_vec[]={...,gravity}`, `S_agrav[5] = -gravity` (3 idsva_so sites + the fixed-base aba
`gravity_vec`). Same physical constant, different syntax.
- **Lesson:** for any sign/unit/convention flip, enumerate EVERY encoding form: `*x`, `= x`,
  `vec[i]=x`, `{...,x}`, and existing `= -x` (which may need to become `= +x`, not a double-flip).
  Grep `\bx\b` broadly, reason per-site, never sed.
- **Validate fixed AND floating AND mimic.** The missed aba site was FIXED-base-only (floating used a
  different code path), so a floating-only validation shipped the bug. A green floating run is NOT
  evidence the fixed path is correct — different branches. (Mirror of §0/§5.)
- A pattern-based sub-agent reliably misses the non-uniform forms; reconcile its diff by grepping ALL
  forms yourself before trusting it — and never trust an agent that returns without a validation result.

### 1e. Per-timestep INPUT buffer slot sized by NV, must be NUM_JOINTS=nq (FLOATING-base stride bug)
**Found in 6 algorithms in one sweep** (crba, aba, forward_dynamics, fd_gradient, integrator,
integrator_gradient, idsva_so, fdsva_so, regressor, id_du). The canonical per-timestep input buffer
gives each field (q, qd, u/tau, qdd) a `NUM_JOINTS`(=`get_num_pos()`=nq)-wide slot: q@0, qd@nq,
u/tau@2·nq, qdd@3·nq; per-timestep stride `3*NUM_JOINTS`. The binding packs exactly this
(`pack_q_qd_u`, stride `3*num_joints`). Any field offset / load-count / host-stride / smem-arena term
built from `get_num_vel()`(nv) — `NUM_POS+nv`, `2*nv+fb`, `Q_QD_U_STRIDE=nq+2nv`, a `nv*nv` host
DtoH copy of an `nv*nv`-written matrix — is the bug.
- **Why it hid:** for FIXED base nq==nv so every nv-form coincides with the nq-form → **byte-identical,
  invisible**. Only FLOATING base (nq>nv: go2 19/18, quaternion root) diverges. AND the CUDA equivalence
  harness only exercises a SINGLE timestep via the *device function*, so the host/kernel BATCH path
  (what the binding uses) shipped wrong on floating base undetected. A whole class lurked for ages.
- **Symptom:** floating-base output wrong; the offset half breaks at **B=1** (qdd/u read from the wrong
  intra-slot offset), the stride half breaks only at **batch>1** (timestep k≥1 reads `k*(nq+2nv)`
  instead of `k*3nq`). Fixed-base identical.
- **Decisive oracle-free catch:** feed an IDENTICAL-input batch (B≥4) → every slot MUST be identical;
  and batched[b] MUST == standalone(input[b]). Then vs the oracle at **B=1** to catch the offset half
  (self-consistency alone misses it). Always confirm fixed-base BYTE-IDENTICAL (no-regression).
- **Distinguish value vs tangent outputs (don't over-flag):** VALUE outputs (qdd, coriolis vector, M,
  Minv-as-a-matrix on the host path) live in nq-wide slots; TANGENT outputs (gradients dtau/dq, SO
  tensors nv³, Jacobians 6×nv, regressors nv×params) are genuinely nv-strided and the binding reads
  them tangent-strided — those nv strides are CORRECT. Only INPUT offsets + intermediate value buffers
  flip to nq.
- **Grep:** `get_num_vel()`/`nv`/`NUM_VEL` in per-timestep INPUT offsets, `Q_QD_U_STRIDE`,
  `NUM_POS + nv`, `2*nv + ` in load-counts/slot-widths/host-strides across `algorithms/*.py` +
  the `*_DYNAMIC_SHARED_MEM_BYTES` input-slot terms in `_constants_arena.py` (post monolith-split).
- **Same family in DEBUG_MODE printf loops (2026-06-10):** a `for ind in range(n=NUM_VEL)` debug loop that
  calls `get_*_by_id(ind)` / indexes per-jid structures (`running_sum_*_per_jid[ind]`) crashes on floating
  (nv-index isn't a body id → `get_bfs_level_by_id` returns None) — invisible on fixed base. Iterate
  `range(NUM_JOINTS)` and map vel-col→body-id the way the non-debug emit does. Debug-only, but `debug_mode=True`
  codegen is how you dump kernel scratch, so it must work on floating too.

### 1f. New compile-time kernel VARIANT must be registered for `cudaFuncSetAttribute` (mjx >48KB launch fail)
**Found adding the `MUJOCO_OUTPUT=true` kernel variants (G-cross, 2026-06-09).** Adding a new compile-time
template instantiation (here `kernel<T, TIER, MUJOCO_OUTPUT=true>`) creates a DISTINCT `__global__` function
with its OWN attributes. `KERNEL_ATTR_MANIFEST`/`init_grid_kernel_attrs` registered
`cudaFuncSetAttribute(MaxDynamicSharedMemorySize)` ONLY for the pin (`false`) instantiation. The mjx twins
whose dynamic smem exceeds the 48 KB device default (fdsva_so, idsva_so-world, integrator*, id-grad on
humanoids) launched with `cudaErrorInvalidValue` ("invalid argument") while their pin twins succeeded.
- **Symptom:** `GPUassert: invalid argument` at the kernel-launch line for the mjx variant only; pin works.
- **Fix:** register the new instantiation too, up to the DEVICE max (`grid_get_max_dynamic_shared_memory_bytes`,
  ~96 KB on sm_120 — NOT a hardcoded 48 KB). >48 KB is fine once registered.
- **TRAP:** gate the registration on the ACTUAL emission condition. The mjx kernels are emitted for any
  `self.robot.floating_base` robot (the template param is added there); they are NOT gated on the
  `MUJOCO_OUTPUT` constructor arg, which the per-robot `.so` build (`_compile.py`) never sets. Gating the
  registration on `self.MUJOCO_OUTPUT` silently emitted nothing → no-op fix. Gate on `self.robot.floating_base`.
- **2nd instance — a non-type-template (IntegratorType) value, not just MJX (TRAPEZOIDAL, 2026-06-18).**
  Ungating the floating TRAPEZOIDAL integrator gradient made `integrator_gradient_kernel<T,TRAPEZOIDAL,...>`
  a NEW distinct `__global__`. The `KERNEL_ATTR_MANIFEST` integrator entries enumerated ITs as
  `EULER/SI/MIDPOINT/RK3/RK4` — TRAPEZOIDAL omitted (it had been fixed-base-only / floating-refused, so
  address-taking it tripped the old static_assert). go2-floating crashed `GPUassert: invalid argument` at
  the gradient launch at TIER_SHARED but PASSED at TIER_LITE — the spilled tier's dynamic smem is ≤48 KB so
  it needs no opt-in, which is exactly what makes this class hide on small/spilled cases. Same fix: add the IT
  to the 3 non-mjx manifest tuples (leave mjx euler/si-only). **GUARD ADDED:**
  `test/test_kernel_attr_manifest_consistency.py` asserts every non-mjx integrator family registers exactly
  `_INTEGRATOR_TYPES` — pure-Python, catches any future emitted-but-unregistered IT before a GPU run.
- **General rule:** ANY new fully-instantiated kernel (new template TYPE, new non-type VALUE like an IT, new
  flag) is a new `__global__` needing its own `cudaFuncSetAttribute`. Tier-spill HIDES the omission (spilled
  ≤48 KB launches fine), so test the UNSPILLED tier on a robot whose arena exceeds 48 KB, and prefer a static
  manifest-parity test over relying on a GPU run to surface it.

### 1g. In-kernel mjx OUTPUT-BAND scratch must be spill-aware (aliases spilled buffers → state-dependent garbage)
**Found in fdsva_so mjx (2026-06-09; closed 2026-06-10 by 6b96d3e2, the epilogue recomputes into a disjoint `d_mjx_scratch` band, unguarded in 8c0fbb46 and validated against the oracle on go2; this entry stayed marked open until 2026-11-03).** An mjx epilogue that writes a large output band into
"dead" scratch (`s_temp`) is WRONG on robots where the algorithm SPILLS: `s_temp`==`d_workspace`, and the
spilled live buffers (`s_df_du`, `s_Minv`) ALSO live in `d_workspace` → the band overlaps them →
state-dependent garbage (the result depends on the PREVIOUS kernel call's `d_workspace` contents; jax≠torch
in an interleaved test but deterministic in isolation — the tell-tale signature).
- **Diagnostic:** run the op 3× in isolation (deterministic? → not uninitialized-per-launch) AND interleaved
  after a different op (changes? → reads cross-call global state = a spilled-buffer alias).
- **Rule:** an in-kernel scratch band must be provably DEAD *and* DISJOINT in BOTH the smem and the spilled
  layouts. A buffer that's disjoint in smem can alias in `d_workspace`. (Reusing `s_idsva_so` made fdsva_so
  deterministic but still wrong — `s_df_du`/`s_Minv` were clobbered before the epilogue read them, the
  second liveness bug; the fix recomputes Minv, qdd and the first-order gradients fresh into their own
  spill-disjoint band.) This is the general **mjx-vs-tier-spill** hazard: the spill classifier never saw
  the mjx epilogue's scratch usage.

### 1h. Templating a wrapper on a flag that only ONE kernel overload carries
**Found in torch_inverse_dynamics/_gradient (2026-06-09).** A kernel with an optional-input overload set
(qdd present vs absent) may carry the new template flag (MUJOCO_OUTPUT) on only the qdd-input overload (the
bias/no-qdd overload is `<T, TIER>`, no MUJOCO). Templating the wrapper `<bool MUJOCO>` and passing
`<T, TIER, MUJOCO>` to BOTH branches fails to compile the no-qdd branch ("no instance matches"). Route the
mjx path through the flag-carrying overload — for ID-grad, the bias path zeros `d_qdd` and uses the qdd
overload (matches the jax handler, which always passes qdd) under `if constexpr(MUJOCO)`.

**Sibling (2026-06-10): wrapper gated on the wrong capability macro → mimic/skew robots fail to build.**
The binding's mjx (`*_mujoco`) C-ABI handlers instantiate `grid::*<...,MUJOCO_OUTPUT=true>`, but codegen EMITS
those template overloads only for `floating && !mimic && !skew` (the `mjx_inner`/`mjx_device` gates). They were
`#ifdef GRID_FLOATING_BASE` — defined for ANY floating robot — so a floating+mimic robot (h1_2, 12 mimic joints)
compiled the wrapper against overloads codegen never emitted → `grid::fdsva_so<T,GRID_DATA_ALL,true>` "no matching
function." Fix: emit a DEDICATED capability macro whose condition mirrors the codegen emission EXACTLY
(`GRID_RBD_WITH_MUJOCO`, defined iff `floating && !mimic && !skew`) and gate the wrapper + pybind on it; the
pybind side already used `opt_sym` (nullptr-tolerant) so only the wrapper's compile-time instantiation was the
hard failure. RULE: a wrapper that references a conditionally-emitted kernel variant must gate on a macro that
tracks the EMISSION condition, not a looser proxy (floating ⊋ mjx-capable).

### 1i. Non-uniform kernel SIGNATURES break the whole fixed-base binding build (and torch's optional-dep masks it in CI)
**Found during P-tier1 (2026-06-10).** The §1f-1h fixes had codegen DROP the `bool MUJOCO_OUTPUT` template
param from kernels for non-mjx robots (`if mjx_kernel: <T,TIER,MUJOCO> else: <T,TIER>`), so fixed/mimic/skew
robots emitted a 2-param `*_kernel`, while the wrapper unconditionally launches `*_kernel<T,TIER,MUJOCO>`
(3 args). Result: EVERY fixed-base / floating+mimic binding build fails to compile (`inverse_dynamics_kernel`,
then `momentum_cost_kernel`, then `plant_step_kernel`, … — a CHAIN, since nvcc stops after a few errors). It
went unnoticed because the binding build only compiles the torch op block when torch is installed, and CI
**skips torch** (optional dep) — so `test_iiwa14_torch_smoke` / even `_jax_smoke` for a FIXED robot never
exercised this path. Detection: build the bindings for a FIXED-base robot in a torch-installed env.
**Fix = UNIFORMITY, not a per-call workaround:** make the codegen emit the SAME kernel template signature for
every robot class (`template <typename T, int RESOURCE_TIER = ..., bool MUJOCO_OUTPUT = false>` always — the
plant cost/step kernels likewise; integrator kernels carry `IntegratorType IT` too). Keep the mjx BODY
(`if constexpr(MUJOCO_OUTPUT){...}`) gated on `mjx_kernel` so non-mjx robots emit NO mjx body (it would
reference floating-only constructs) — only the SIGNATURE is unconditional. The `false` instantiation is
byte-identical PTX (unused defaulted param, mjx body absent), so the pinocchio path is preserved and floating
non-mimic codegen is unchanged (it already took the 3-param branch). RULE: a kernel the wrapper calls with N
template args must emit N params on ALL robot classes — prefer making the DEFINITION uniform over branching
every call site. (Validated bit-exact on iiwa14-fixed + go2-floating + fr3-mimic, jax+torch.)

### 1j. `beta=0` GEMM still READS C → uninitialized-scratch `0*NaN` poisoning (load-dependent thread-inv flake)
**Found in spherical CRBA (2026-06-11).** A composite-inertia fold emitted `grid_linalg_gemm<...,false,true>(.., &s_temp[off], 1, 0, ..)` — alpha=1, **beta=0**, into a scratch slot. GLASS's with-beta gemm kernel computes `C[i] = alpha*res + beta*C[i]`, i.e. it **reads C even when beta=0**. On the slot's COLD first use that scratch is uninitialized; whenever the leftover bit-pattern happened to be NaN/Inf, `0*NaN == NaN` poisoned the whole fold (and M, minv, fd downstream). It presented as a *thread-invariance flake on `mixed_spherical_arm` under heavy concurrent build load*: at `threads=1` the work serializes and the slot is effectively always overwritten cleanly; at `threads>1` it intermittently surfaced (slot contents are nondeterministic across launches). Equivalence-vs-oracle (single isolated run) almost always passed — so it hid as "1×/15 under load." Fix: **zero the gemm temp slot once before the first beta=0 write** (a tiny `parallel_loop` + `sync`). RULES: (1) `beta=0` is NOT "write-only" in GLASS — a destination that a beta gemm writes must be initialized (or use a beta-less / overwrite kernel variant). (2) A *thread-count-dependent* discrepancy that vanishes when isolated is almost always an **uninitialized/under-initialized shared-scratch read** (or a missing sync), not a hardware blip — hunt the cold scratch slot. (3) Reproduce flakes by running the thread-inv check 20–30× **under concurrent GPU load**, not isolated. (Gate-A byte-identical for cardinal robots — the fix is in the spherical-only emit path.)

### 1k. pin↔mjx is a KNOWN frame transform — don't "debug" the reframe; check the pin baseline FIRST
**Cost a long session 2026-06-19.** GRiD exposes BOTH pinocchio (default) and mujoco/mjx output conventions
(intentional, user directive — keep both; flag = handle `output_convention` / the per-call `handle.mujoco`
view / C-ABI `*_mujoco` twins). They differ by a **documented, validated** base-frame transform, NOT a bug:
pinocchio = quat **xyzw** + free-joint velocity `[v_lin LOCAL; ω LOCAL]`; mujoco = quat **wxyz** + `qvel
[v_lin GLOBAL; ω LOCAL]`. Transform `G(q)=blockdiag(R, I_3)` on the leading 6 tangent DOF (R = base rotation);
G orthogonal ⇒ `G^{-1}=G^T`. Gradient base-linear maps `grad_mjx = R·grad_pin`; GN-hessian by congruence
`G X Gᵀ`; velocity inputs `v_pin = Rᵀ v_mjx`. **SSOT: `RBDReference/equivalents/mujoco_convention.py`** +
`docs/open-tasks/archive/mjx_output_convention_flag.md`. CUDA emit: `_code_generation_helpers.py`
(`gen_mjx_base_rotate`/`gen_mjx_congruence`/`_gen_mjx_build_R_lines`) + `_plant.py` (`_gen_cost_mjx_kernel_input`).
- **THE TRAP:** `test_mujoco_kernel` (and friends) are a CONSISTENCY check `mjx_kernel(q) == G·pin_kernel(q_pin)`.
  When one fails, the reflex "the reframe is broken / centroidal base columns are stale" is almost always WRONG.
- **DO THIS FIRST:** dump the mjx kernel's INTERNAL pre-reframe value (a one-line `printf` in `gen_mjx_base_rotate`
  before the `R*b` write) and compare to **RBDReference** (pinocchio). In the com_cost case the pre-reframe
  base-linear gradient `b=[-0.3356,-0.1297,0.0157]` bit-matched RBDReference exactly, and `R·b=[0.2405,…]` was the
  correct mjx value — i.e. **the reframe was perfect**. If `b` matches the pin oracle, the reframe is fine and the
  discrepancy is in the PIN BASELINE the oracle reframes (or a stale/version-rotated build), not the mjx path.
- **CHECK THE CORE IS VALIDATED:** the CUDA `com_cost` gradient (incl. floating base block) is already verified vs
  RBDReference by `test_cuda_plant_centroidal_costs_match_reference` (go2:floating, via the standalone `.cu` harness).
  A passing plant-equiv ⇒ the centroidal/cost CORE is correct ⇒ a binding-layer mjx test failure is in the bindings
  wiring or build staleness, not the kernel math. (Don't re-derive a "kernel bug" the .cu harness already disproved.)
- **STALE-BUILD GOTCHA (updated 2026-06-21):** the grid_rbd compile cache key hashes URDF + options + arch +
  package version + `_wrapper_template_hash()` + `_codegen_source_hash()` (the latter hashes all `*.py` under
  `grid_codegen/` + `URDFParser/`, AND now `bindings/grid_rbd/_compile.py`). So a codegen-SOURCE edit DOES
  rotate the key (no `force_rebuild` needed). The historical trap was narrower: editing the codegen INVOCATION in
  `_compile.py` (algorithm_list / `enable_*` flags) was NOT hashed → a flag change silently reused an old .so. That
  gap is now closed (`_compile.py` hashed). Still verify with `stat` if suspicious. NOTE: re-keying invalidates ALL
  cached robots → every robot's next build is a fresh (slow) compile; expected, not a failure.

### 1l. In-device mjx epilogue reading parallel-written scratch needs a barrier FIRST (race → zeros, printf masks it)
**Found in integrator_gradient mjx (2026-06-19).** The `_emit_integrator_gradient_mjx_output` epilogue runs
IN the device function right after `gen_integrator_gradient_dAB_assembly`, whose parallel loop writes `s_dAB`
with **NO trailing `__syncthreads()`**. The epilogue's Phase 1 reads `s_dAB` across all threads — so the
**high-column entries (the du-block), written by high-index threads, are read before they land → zeros** in
exactly the bottom-half base rows. The pin path is safe because the kernel-level output copy supplies a
barrier; the in-device mjx epilogue had none. Symptom: `integrator_gradient mjx != oracle max|d|=0.5`, with
CUDA **pin** dAB matching RBDReference to 1.5e-5 (so the algorithm is correct — bug is in the mjx epilogue).
**HEISENBUG TELL:** adding a `printf` reading `s_dAB` at the epilogue top made the test PASS (the read/serialize
perturbed scheduling enough to hide the race). RULES: (1) any in-device epilogue (mjx or otherwise) that READS
a buffer a prior **parallel loop WROTE must `__syncthreads()` first** — don't assume the writer synced.
(2) "a `printf` makes the failure disappear" ≈ race / missing sync / uninitialized read — never ship the
printf; find the barrier. (3) localize value bugs by comparing the **pin** path to RBDReference first: if pin
matches, the bug is in the mjx transform/epilogue, not the algorithm. Fix: `gen_add_sync()` at the epilogue
start. (Pairs with §1j's "thread-dependent discrepancy = scratch race".)

### 1m. Codegen-time DISPATCHER predicate must match the EMISSION gate (else "undefined inner" at compile)
**Cost a build cycle 2026-06-21; broke ALL high-DOF fixed-base robots (g1/h1_2/h2_plus fixed) on pushed
modernizing-tests.** `idsva_so` picks body- vs world-frame at codegen time via `_idsva_so_use_world_frame(self)`
(= floating OR spherical OR NV≥`NV_FIXED_WORLD_THRESHOLD`-fixed; `_idsva_so.py:20`). The dispatcher + `idsva_so_device`
EMIT a call to `idsva_so_world_frame_inner` whenever that predicate is true — but the world-frame *emission*
(`gen_idsva_so_world_frame()`, which DEFINES the inner) was gated on `floating_base` only, in TWO places
(`GRiDCodeGenerator.py` default + the `_compile.py` binding kwarg). For a high-DOF FIXED robot the predicate routes
to world, the inner is CALLED, but never DEFINED → `error: identifier "idsva_so_world_frame_inner" is undefined`.
- **THE RULE:** any "pick variant X at codegen time" predicate used by a dispatcher/device wrapper MUST be the SAME
  predicate that gates EMISSION of X. Don't write the selection logic twice. Fix here: emission default now reuses
  `_idsva_so_use_world_frame` (`b4719cc`); binding defers to it via `enable_*=None` (`b75eefa`).
- **WHY THE GATE MISSED IT:** the pre-push gate built only low-DOF (iiwa14/go2, NV<threshold) + floating, where the
  predicate and the floating-only gate happen to agree. **Always compile at least ONE high-DOF FIXED robot
  (g1-fixed) when touching idsva_so/fdsva_so frame selection** — that's where dispatch and emission diverge.
- Relevant to the perf-cleanup idsva_so agents (11a/11b): they rework exactly this body/world emission.
- **2026-09-08 recurrence, WRAPPER flavor (the "h1_2 idsva_so unlaunchable" myth):** the jax FFI + torch
  handlers for `idsva_so` picked body- vs world-frame via `#ifdef GRID_RBD_WITH_MUJOCO` — the mjx-TWINS
  gate (floating AND non-mimic AND non-skew), NOT the dispatch predicate. A floating MIMIC robot (h1_2)
  has no `WITH_MUJOCO`, so the handlers launched the 3.0MB body-frame no-ladder diagnostic → launch fail
  at every thread count → the 09-05 autotune verdict "genuinely unlaunchable" (the DISPATCHED world frame
  needs 15KB and runs fine — proven by the numpy path, which goes through `grid::idsva_so` itself). The
  same wrong gate silently ran body-frame on high-DOF FIXED robots (g1-fixed: 98KB body vs the intended
  33KB world). Fix: both handlers now fork on `GRID_IDSVA_SO_DISPATCHES_WORLD_FRAME` (the macro codegen
  emits FROM the dispatch predicate), with the MUJOCO_OUTPUT template param forked separately on
  `GRID_RBD_SIG_MJX_IDSVA_SO` (floating-mimic world kernels carry the param; high-DOF-fixed ones don't).
  **Tell:** numpy path works, FFI/torch path "launch failed", error names a kernel the dispatcher
  wouldn't pick. **Rule addendum:** `WITH_MUJOCO` gates TWIN existence, never frame/variant selection.

### 1n. Consumer NaN from direct `*_inner` calls is USUALLY caller wiring, not codegen (triage before "fixing")
**A consumer (GATO) filed "iiwa14 7-DoF `forward_dynamics` → NaN for every input, indy7 6-DoF fine, DoF-specific,
initcheck→finite, racecheck→NaN+0 hazards" (2026-06-21).** Signature screams "real uninitialized-shared codegen bug."
It was NOT. The `*_device` wrappers (`forward_dynamics_device`, `minv_device`, …) do two things for you that the
`*_inner` functions deliberately push to the caller; consumers who call the `_inner` directly must replicate BOTH:
1. **Load XImats first.** `*_inner` READS `s_XImats` but never writes it. The wrapper calls
   `load_update_XImats_helpers(s_XImats, s_q, s_topology_helpers, d_robotModel, s_temp)` + `__syncthreads()` before
   the inner. Skip it → inner reads uninitialized shared → NaN, race-clean, initcheck-fixable.
2. **Size `s_temp` to `FD_INNER_SMEM_BYTES<T, MINV_F_IN_SMEM>()` (resp. `MINV_INNER_SMEM_BYTES`).** At
   `MINV_F_IN_SMEM=true` the `6*NV*NV` Minv-F band lives in the **TAIL of `s_temp`**; `d_workspace`/workspace-bytes is
   0 but that does NOT mean the band is free — it moved into `s_temp`. A caller who sizes `s_temp` short (e.g. reuses a
   smaller-DoF constant) makes the inner read its own never-written band → NaN. **DoF-specific because the band scales
   as `6*NV*NV`** (indy7 216 fits the slack; iiwa14 294 overflows). This is the "why only 7-DoF" tell.
- **THE RULE / triage order:** before touching codegen for a consumer-reported NaN, reproduce **correct GRiD usage** in
  a standalone harness — `*_device<T, TIER_SHARED>` (and the correctly-wired `*_inner`) on zero input. If that's finite
  (it was: float+double, 1+32 threads, sensible gravity qdd), the codegen is fine and the bug is the call site:
  unloaded/partial XImats, under-sized `s_temp` (missing the band), wrong `MINV_F_IN_SMEM`/`nullptr` pairing, or scratch
  overwritten mid-call. Harnesses kept at `/tmp/fdbug/{fd_repro,fd_repro2}.cu` (device path + inner-direct misuse modes).
- **Doc hardening (so the next consumer doesn't trip):** the `forward_dynamics_inner`/`minv_inner` emitted docstrings now
  carry an explicit "CALLER CONTRACT" block (`_forward_dynamics.py` func_notes, `_minv.py` func_notes); the recommended
  consumer path is always `*_device` (sizes + loads everything). `nq=NUM_JOINTS` vs `nv=NUM_VEL` arena confusion is the
  same family as §1a/§1e.

### 1o. Frame-index convention mismatch — anchoring a target/sphere to the WRONG frame (ANTICIPATED — W3 collision)
Not yet encountered, but flagged in the collision design (`docs/open-tasks/archive/design_W3_collision_2026-07-07.md` (gitignored local ledger))
as the #1 silent-wrong-answer risk, and it is the same *index-convention* family as §1a/§1e. A "target" (named EE
point, or a foam collision sphere) is a fixed offset off a link; its world position/gradient reads
`s_Xworld[16*anchor_jid]`. Different tools index links DIFFERENTLY: **foam's `sphere_to_joint` uses an
actuated-joint COUNT** (base=0, +1 per revolute/prismatic/continuous, fixed joints don't advance), while HJCD's
`utils.cuh` *also* carries a rival URDF-link-ORDINAL table (hand=9 vs 7). **GRiD must map each target's link to
ITS OWN frame/joint id (the `s_Xhom`/`s_Xworld` slot) via `URDFParser`, NOT copy either external table.** A
mismatch silently checks collision / places the target on the wrong link with NO error — positions look
plausible. Guard: assert the mapping against a base-0-monotone-down-chain property (port foam's
`test_foam_spheres.py` UR10e assertion) and cross-check one sphere's world position vs an independent numpy FK.

### 1p. Consumer "uninitialized-`s_vaf` read" is USUALLY a STALE GLASS pin (§1j), not a GRiD read-before-write — the NaN-poison harness settles it
**PDDP filed (2026-07-09):** `grid_plant::plant_step_gradient` → the emitted `[A|B]` B-block (the
`d(qd_next)/dx` rows) goes NaN whenever garbage/NaN is resident in shared memory (a diverged rollout);
poison-bisect showed zeroing **only** the `s_vaf` slice restores immunity → looks like a genuine
`s_vaf` read-before-write in the du-gradient chain. **It is not.** It is §1j (a `beta==0` GLASS gemm
that still READS its destination `C`, `0*NaN=NaN`) landing on an `s_vaf` slot — and it was **already
fixed upstream** by GLASS PR#19 (`beta_blend`, pinned `08b98a7`). A consumer only still hits it if its
vendored GLASS predates PR#19 (PDDP's checked-in header was GLASS `5caa6d0`).
- **THE TRIAGE (do this before touching any emitter):** generate the header at *current* GRiD HEAD and
  diff the whole chain function-by-function against the consumer's header
  (`plant_step_gradient` → `integrator_gradient_device` → `forward_dynamics_gradient_device` →
  `inverse_dynamics_gradient_inner` / `inverse_dynamics_inner` / `minv_inner`). If **every
  GRiD-generated function is byte-identical** and only the vendored GLASS block differs, the fix is a
  **GLASS pin bump + REGEN**, not a codegen change. (Verified: current HEAD, GLASS `08b98a7`, is
  poison-immune with no zeroing; PDDP's `5caa6d0` header reproduces 98 NaN, deterministic.)
- **THE TOOL — NaN-poison harness** (reusable; the arbiter for every "is this arena slot read before
  written?" question, since **initcheck is blind to shared memory** and **racecheck doesn't flag a
  never-written read**): (1) a `poison_kernel` fills the block's dynamic smem with `0xFF` bytes (`=NaN`
  for float AND double) over `8*numSMs` blocks + `cudaDeviceSynchronize`; (2) launch the target kernel
  with **finite** inputs; (3) assert the output is finite. A genuine read-before-write then fails
  **first-iteration, every run** (deterministic — no "1×/15 under load" flake). **MANDATORY positive
  control:** a twin kernel that carves the same arena and reads the suspect slice *without writing it*
  must come back NaN — otherwise an `ALL_FINITE` just means the poison didn't land (wrong smem size /
  scheduling), not that the path is clean. Reference harness + scrub-bisect (`zero=none|vaf|df_du|…`)
  in this session's scratch `poison/` + `poison_pddp/`; the poison recipe mirrors PDDP
  `docs/agent_debugging_guide.md` "Bug class 8".
- **RESOLUTION for consumers (PDDP et al.):** bump the GLASS pin to `≥08b98a7` (via a GRiD submodule
  bump), then **regenerate `grid.cuh`** — a *gitignored/per-robot* header does NOT auto-regen when you
  bump the submodule pointer (PDDP's did not, which is why they believed "08b98a7 still reproduces").
  Then drop any caller-side `s_vaf` zero-fill workaround. GRiD itself needs no change: the `beta==0`
  contract is GLASS's (`beta_blend`), and current HEAD already pins the fix.
- Same family as §1j (root), §1n (consumer-NaN triage-before-fixing), §1a (`s_vaf` sizing).

### 1q. Floating-base shared-parent `atomicAdd` folds are run-to-run NON-DETERMINISTIC (last-ULP) — replace with a parent-major fixed-order sum (also FASTER)

**Found 2026-07-09 (Inc6), fixed GCG `bc6c75a`.** Branched floating-base robots (quadruped legs, e.g.
go2-floating) fold each child link's spatial contribution onto the SHARED floating root (parent 0) via
`atomicAdd` into a shared-memory cell. `atomicAdd` sums in **warp-scheduling order**, which varies
launch-to-launch → the reduction's last **1–2 ULP** drift run-to-run on the SAME binary + SAME input.
It hit `crba` (composite-inertia IC fold), `minv` (IA fold), and `inverse_dynamics_gradient` (df/du
floating path); crba's jitter propagated into `forward_dynamics_gradient`. **Deterministic at 1 thread**
(serial), non-deterministic only at >1 thread — the tell for a scheduling-order reduction (vs a
compile-time FMA-contraction difference, which is stable run-to-run). NOT an init/poison defect: 0 NaN
under the §1p 0xFF sweep — the slots ARE written, only their *summation order* varies.
- **THE FIX (root cause, not a guard):** replace the slot-major `atomicAdd` with a **parent-major
  fixed-order sum** — iterate over the UNIQUE-parent cells (one thread owns each `(parent,row,col)`),
  sum the child slots in FIXED ascending slot order with a plain `+=` (single writer per cell → no
  atomics, no race). Wrap each per-BFS-level emission in its own `{}` scope so multi-branch humanoids
  don't redeclare the `s_upar_lvl` table. This is deterministic BY CONSTRUCTION and thread-count-invariant.
- **IT'S ALSO FASTER (measured, not assumed).** A/B on go2-floating (quiet GPU, cudaEvent, batch=2000×15,
  min-of-reps): crba **−8.0%** @288 / −3.7% @448, minv −3.6/−1.2%, id_grad −3.3/−1.5%, fd_grad
  −1.9/−1.2%; an untouched control kernel (aba) matched to 0.01% (noise floor). Removing shared-memory
  atomic contention (all leg threads racing into the SAME root cells) BOTH kills the nondeterminism AND
  cuts latency. **So convert these folds unconditionally — no opt-in perf flag.** Harness:
  `scratchpad/eqaudit/abtiming.cu`.
- **VERIFY: correctness, not the symptom.** The nondeterminism is INTERMITTENT (a warp-race needs
  scheduling contention — on a quiet box even the pre-fix binary is often bit-stable across dozens of
  trials), so don't try to reproduce the jitter as your gate. Instead verify the conversion is
  numerically correct: equivalence-vs-oracle still passes + `grid.cuh` byte-identical for robots the
  fold doesn't exercise (fixed-base) → identical-in-exact-arithmetic by construction (pure summation
  reorder). The new values land inside the old atomicAdd jitter band (old = oracle-passing).
- **DURABLE GATE (§0-style):** `test_cuda_executable_equivalence.py` now runs the equivalence runner
  TWICE at `num_threads==0` (MAX_PERF) on floating robots and asserts byte-identical stdout
  (`_first_differing_block` names the culprit). Non-vacuous because the runner prints float32 at
  `setprecision(10)` (2–3 digits past float precision). It's a PROBABILISTIC catch-net (can't force an
  intermittent race), zero-cost when deterministic.
- **TAIL (same class, not yet converted — do the same parent-major treatment when you touch them):**
  `aba` fixed-base fold (`_aba.py`, unexercised by the current matrix — go2-fixed's only repeated-parent
  BFS level is 0, skipped by the `bfs_level!=0` guard; fr3 mimic collapses; iiwa14 is a chain),
  `idsva_so` SO sibling folds (`_idsva_so.py:2780,3849`), `dccrba`/cmm (`_dccrba.py:345-350`),
  `coriolis` mimic (`_coriolis.py:448`), and the `inverse_dynamics_gradient` FIXED-base sparsity path
  (`_inverse_dynamics_gradient.py:1010-1012`, high-risk compressed indexing — only the floating path was
  converted). Same family as §1b (a shared-reduce fix has fleet-wide blast radius — prefer the narrowest
  per-fold change, Gate-A byte-identical on fixed-base).

### 1r. Sanitizer triage: widened loads and timing-only reads (updated 2026-11-07)

Classify distinct sites from source ownership AND optimized machine accesses.
WARN severity, equal current/incoming bytes and repeatable numerical answers
are not general proofs of safety. Preserve the raw report and exact compiler.

**(a) `racecheck` "Potential WAR hazard (Warp Level Programming)" in `end_effector_pose_kernel`.**
The earlier constant-slot/between-timestep explanation was incorrect. A single
TIAGo evaluation reproduces three sites on CUDA 13.2/sm_120. Source-level reads
and writes use disjoint ping-pong halves with barriers between products, but a
float-aligned scratch pointer can be 4 mod 16. The compiler then emits an
`LDS.128` starting one word before the requested column, plus a scalar last-word
load. The first register from the wide load is unused by the arithmetic; its
physical read overlaps the last word of the concurrently written other half.
Racecheck sees that overlap correctly. A standalone generic-matrix reproducer
also reports it when the current/incoming bytes DIFFER, without GRiD or GLASS.

The narrow repair reserves three extra T elements in the pose scratch count
and aligns the live matrix banks inside that allocation. Every bank and column
then starts at a 16-byte boundary. The caller still needs only `alignof(T)`;
native arenas, global workspace and public queries must all include the same
headroom. No new barriers, volatile arithmetic, optimizer switches or warning
suppression. Rebuild consumers with the new queries; hard-coded old sizes are
not sufficient.

Preserve the original pointer when aligning: compute the low-bit padding, then
add that many T elements. Rounding an integer address and converting it back
lost shared-address-space information in CUDA 13.2/sm_120: the iiwa pose kernel
used generic LD/ST instructions instead of LDS/STS and measured about 5–6%
slower. Pointer-preserving padding restores shared-specific accesses without
requiring a stronger caller alignment. Alignment assumptions alone do not move
the pointer and cannot replace the padding. A reported local stack allocation
is not automatically a register spill: inspect ptxas spill counts and the
executed paths (the initial variant's stack belonged to large-angle trig code).

Permanent coverage: `test_cuda_ee_workspace_queries.py` uses optimized code,
exact-size canary allocations at every T-aligned residue, independent numerical
oracles, thread-count checks and strict zero-hazard racecheck/memcheck/synccheck.
`test_cuda_transform_scratch.py` stresses related gradient, Hessian, frame and
energy-regressor world-transform paths without preemptively changing their
layouts. Keep those tests optimized: debug and ptxas -O0 hid the original issue.
Inspect SASS access width, address and register use when source ownership looks
correct; don't generalize this specific diagnosis to uninspected solver reports.

The same audit caught a debug-only accounting error: arena carves ended at the
last live slot, but `grid_shared_arena_bytes` rounds the capacity to 16 bytes.
`GRID_CUDA_DEBUG_LAYOUT` now rounds the final offset before its exact equality
check. This is not a relaxed bound or extra release-mode work. Exercise this
guard in the optimized public-pose regression; a Go2 control reproduced the
old assertion failure with a correctly sized allocation.

**(b) `initcheck` "Uninitialized __global__ memory read" in EVERY `*_kernel_single_timing`.**
This is the **anti-LICM feedback by design**, and it is FLEET-WIDE, not specific to any one algo.
`gen_anti_licm_input_reload` injects a loop-carried dependency by reading a PRIOR rep's output slot —
`d_<out>[(rep + 0x3FF) & 0x3FF]` — which on rep 0 has never been written (the buffer is `cudaMalloc`'d,
not zeroed). The value is **deliberately garbage-tolerant**: it only perturbs the input so ptxas cannot
hoist the rep loop. Timing-only path; it never reaches a correctness output.
  * **Control that proves it:** build a binary calling ONLY an existing single_timing algo (e.g.
    `end_effector_pose_single_timing`) and run initcheck — it reports the same **6 errors per kernel**.
    Any new algo will show 6×(number of its single_timing kernels).
  * Do NOT "fix" by zeroing the buffer or changing `gen_anti_licm_*` — that is a SHARED primitive
    (fleet-wide blast radius, §1b family) and zeroing would weaken the LICM barrier it exists to provide.

**⚠ But `memcheck` on the SAME path DID find a real bug — don't let (b) desensitize you.** The anti-LICM
feedback indexes up to slot **1023**, so `gen_anti_licm_*` silently REQUIRE the output buffer to have
**≥ 1024 elements**. Every legacy algo satisfies this by accident (`ee_pose` = `6*NUM_EES*256` = 1536),
but any algo whose output scales with a *user-supplied batch* can under-allocate: a 1-target
`multi_target` batch is only `3*1*256` = 768 < 1024 → **out-of-bounds read**, surfacing as
`cudaErrorLaunchFailure (719)` under memcheck. Fixed by flooring the DEVICE buffer at 1024 elements in
`gen_init_gridData` (the D2H copy still moves only the natural size). **If you add an algo whose output
size depends on a batch/config count, check this floor.**

---

### 1s. A FIXED-target jid has NO link — resolving its parent via `get_link_by_id` silently kills the whole chain-up (2026-07-11, GATO Ask-4)

**Symptom.** On a **BRANCHED** robot (go2), `end_effector_pose_inner_<target>` for a named fixed
kinematic target returned a pose that *looked* plausible — it matched the parent joint's world frame
exactly — instead of the target frame (go2 `FR_foot_joint`: the 0.213 m foot origin was missing).
On a **SERIAL** robot (iiwa14) the same feature worked perfectly, which is why it survived so long.

**Root cause.** Moving joints and fixed joints live in **separate tables** with **disjoint id spaces**
(go2: moving 0-11, fixed 12-40). The branched chain-up resolved each level's parent with
`get_link_by_id(jid).get_parent_id()` — but a *fixed-target* jid (32) has **no link**, so that returned
`None` → the `-1` root sentinel. The emitted code therefore read
`int parent_jid = (ind < 16) * -1;` at **every** level, and the guard `if(parent_jid == -1){continue;}`
skipped **every single compose**. The chain-up never ran. The serial path was immune because it
resolves the first hop through the fixed-joint table
(`get_fixed_joint_by_id(jid).get_parent()` → `get_joint_by_name(...).get_id()`).

**Why it looked right (the dangerous part).** With no level ever writing, the extract read a
**never-written half of `s_temp`** — an uninitialized shared-memory read (§1a/§1p family). It happened
to return the parent joint's world transform *only because a prior `end_effector_pose` call in the same
block had left one there*. Call it in isolation and you get garbage; call it after the generic EE fn
and you get a confidently wrong answer. **A plausible-looking value is not evidence the chain ran.**

**Fix.** Resolve a fixed-target jid through the fixed-joint table before falling back to the link table
(`_parent_or_root` in `_eepose_gradient_hessian.py`). Moving jids are unaffected
(`get_fixed_joint_by_id` → `None`), so generic/all-leaf emission stays **byte-identical** on every robot.

**Lessons.**
- **Two id spaces ⇒ two lookups.** Any helper that walks a topology by jid must say what it does when
  handed a *fixed* jid. Returning the root sentinel is the worst option: it fails **silently**.
- **A `continue` guard is a chain-up kill switch.** If a sentinel can be produced by a *lookup failure*
  rather than by genuinely reaching the root, the guard turns a bug into a no-op.
- **Test the feature on a BRANCHED robot.** Serial chains take a completely separate emission path here
  (`robot.is_serial_chain()`), so an iiwa-only test proves nothing about go2/h1.
- The gradient/hessian inners were **already correct** — they chain through the shared world-FK pass
  (`s_Xworld`, which bakes fixed targets), not this per-level parent walk. Verified vs pinocchio
  `getFrameJacobian(LOCAL_WORLD_ALIGNED)` at 2.8e-17. Don't assume a whole family shares a bug.

---

### 1t. A spill rung must apply its reduction INSIDE the `max()`, not subtract it from the total (2026-07-13)

**Symptom.** `fdsva_so_kernel` threw **"an illegal memory access"** on **go2-floating @ TIER_SHARED at
EVERY thread count** (32..1024) and every batch size (died on the first launch, N=16). memcheck:
`Invalid __shared__ write of size 4` at `0x190fc` = **102652 B — 252 B past the 100 KiB HW cap**.

**Blast radius (why this cost us a whole robot's autotune).** The batch binary runs every algo in ONE
process and `gpuErrchk` does `exit(code)`. So one kernel's death **killed the entire shared-tier
binary**, and *every* algo on go2-floating lost its shared-tier probes (`shared=0 / lite=240 /
minimal=192`). SHARED is the no-spill tier and usually the fastest ⇒ the autotune silently fell back to
lite/minimal and **GRiD under-reported its own performance on that robot**. The picks were not *wrong*,
they were *pessimistic* — a far quieter failure than a crash.

**Root cause.** The spill pool is a **`max` over three INDEPENDENT consumers**:

    fdsva_temp_full = max(idsva_inner, contraction 4·nv³, fd_grad_inline) + rt

The `idsva_cold` rung spills the idsva world inner's *cold quad* to global — which shrinks **only the
idsva term**. But the rung formula subtracted it from the **total**:

    base + fdsva_temp_full - cold_floats          # WRONG

On go2-floating the max is dominated by the **contraction**, not the idsva inner
(`idsva=3030, contraction=23328, fdg=10494`), so shrinking idsva `3030 → 1938` changes the max by
**nothing** — yet the formula still cut 1092 elements off the arena. Correct:

    base + max(idsva_inner - cold_floats, 4·nv³, fd_grad_inline) + rt     # RIGHT

**The kernel was correct all along; the ARENA FORMULA lied.** The kernel carved the full pool (25311
elems) while the launch reserved the fraudulent 24234 → **short by 1077 elems (4308 B)** → OOB write.

**Why the "does it fit" guard didn't catch it.** `grid_check_dynamic_shared_memory_bytes` compares the
*computed* arena against `GRID_CUDA_TARGET_SHARED_MEM_BYTES` (98304). The fraudulent 24234 (= 97396 B)
**passed** the check; the honest 25326 (= 101764 B) does **not** — so with the fix the picker correctly
rejects the rung and falls to `workspace_temp` (spilling the contraction to global). **An under-counted
arena doesn't just under-reserve — it defeats the fits-check that exists to prevent exactly this.**

**Lessons.**
- **A reduction that targets ONE term of a `max` must be applied to that term, inside the max.**
  Subtracting it from the total is only valid if that term *is* the max — which is a robot-dependent
  fact, so it is never safe to assume. This is a whole *class*: audit every rung whose formula does
  `pool - something`.
- **Invariant worth asserting in codegen:** for every algo/tier, `DYNAMIC_SHARED_MEM_BYTES` must be
  **≥ the sum of the regions the kernel actually carves**. Here they disagreed by 1077 elems and nothing
  caught it. (Cross-check: `inverse_dynamics` 1468 == 1468 and `idsva_so_world_frame` 4023 == 4023 —
  fdsva_so was the ONLY algo where macro ≠ carve, which is how it was localized.)
  **★ NOW ENFORCED — `test/test_shared_arena_covers_carve.py` (2026-07-13).** Purely static on the
  GENERATED header (no compile, no GPU, zero blast radius on codegen): `gen_declare_shared_arena` already
  emits every carve as a `// GRID shared arena layout` comment block, so the test sums each `__global__`
  kernel's regions per tier branch and asserts its launch-sizing macro covers them. **Positive control
  run:** re-introducing the bad rung makes it fail with
  `fdsva_so_kernel: tier 0 macro reports 24234 but the kernel CARVES 25311 (short by 1077)` — i.e. it
  names the algo, the tier, and the exact shortfall. Matrix: iiwa14-fixed, go2-floating, go2-fixed,
  fr3(mimic); 48 kernel/tier pairs checked. The assert is `>=`, not `==`: a spill ladder legitimately
  leaves slack (the arena is a max over rungs and the picked rung may not be the argmax). **Slack is
  waste; under-count is corruption.**
  Note the pre-existing `#ifdef GRID_CUDA_DEBUG_LAYOUT` assert in `gen_declare_shared_arena` does NOT
  cover this — it checks the carve against the SAME t_buffers list it was built from (self-consistent by
  construction) and never against the macro the HOST uses to size the launch. That was the whole gap.
- **Sanitizers find this instantly, tier sweeps don't.** The bug needs (floating base) × (TIER_SHARED) ×
  (contraction-dominated pool) — a corner no default run hits. It sat here from before the Inc3 arena
  fold (verified: pre-Inc3 `4381096` emits the identical wrong 24234).
- **A dead value must still be CORRECT.** The in-gen 9-tuple's arena column is unused since Step 3.4
  (the composer supplies arenas) — but it carried the same wrong formula. Leaving a stale-but-wrong
  number next to the right one is a trap; fix both or delete one.

### 1u. A large per-thread REGISTER ARRAY in a single-block kernel spills → huge SASS AND slow; block-share it (2026-07-25)

**The mjx second-order epilogues (idsva_so / fdsva_so) assembled each output slab "thread-per-k": every
thread owned some k-slabs and built them in PER-THREAD register arrays** — idsva `T work1[nv^2],
work2[nv^2]` (648 floats @ nv=18), fdsva SIX nv^2 arrays (`work1/work2/inner_u` + sensitivities
`d_dq/d_dqd/d_Mi` = 1944 floats). That far exceeds the register budget → ptxas **spills to local memory**,
and the spill/reload code is the DOMINANT SASS (it *looks* like "irreducible dense math" in a nulling
experiment, but it is spill traffic). It is also slow: only ~nv of the ~448 launched threads are active,
and every op hits local memory.

**Fix = BLOCK-PARALLEL: move the work matrices to block-shared scratch (here `d_mjx_scratch`, global,
tier-safe) and spread each nv^2 op across the whole block (block-strided loop + a `__syncthreads()`
between producer and consumer). Keep the cheap per-k SCALARS (R, the j-vectors, Rd, the 3 base-linear
sensitivities) per-thread register-local — every thread recomputes them deterministically, so per-element
results stay BIT-IDENTICAL.** Measured go2-floating: idsva mjx SASS 5.53x→2.42x + runtime 1.44x; fdsva
2.97x→1.41x + runtime 2.44x. Block-strided loops also carry a runtime bound (`blockDim`) so nvcc cannot
unroll them → they roll for free (no `#pragma unroll 1` needed).

- **Tell:** a nulling experiment shows a slab "costs" a lot of SASS, but the slab's actual FLOPs are
  O(nv) (only 3 rotated cols/rows) — the size is spill, not compute. Check the kernel's local-memory
  frame (`nvcc -Xptxas -v` → "stack frame" / "spill stores"); a big frame on a single-block kernel is the
  smell.
- **Gotcha:** each block-parallel op needs a `__syncthreads()` before any read of an element a DIFFERENT
  thread wrote (rot_rows/gd/reframe cross rows or cols). Sync-after-every-op is correct; racecheck
  validates. `+=` accumulate blocks that write a fixed 3×3 base sub-block must be parallelized over the
  column index `a∈[0,3)`, NOT left to all threads (all-threads += is a WAW corruption).
- **Validate fast:** golden-compare the new kernel's output to the OLD (committed) kernel bit-for-bit
  (per output tensor) — a refactor that preserves per-element math is bit-identical; no numpy oracle
  needed for the inner loop. Harness pattern in `scratchpad/glass_slabs/` (git-stash the one edited file
  to regen the baseline header, compile both, diff device output). Then run the real oracle + 4 sanitizers.
- Same "single-block perf comes from in-block parallelism" mental model as §4; the trap is that the
  register-array form looked already-parallel (over k) but under-utilized threads and spilled.

### 1v. A NON-static local `const T[]` array lands on the per-thread STACK → `cudaLaunchKernel` OOMs on a big robot (2026-07-26)

**A kernel that bakes robot topology as function-local `const T foo[] = {...}` (NOT `static`) puts the
array on the per-thread STACK.** For a small robot this is invisible; for a big one it is fatal. The
analytic `f_ext_gradient_dq` kernel baked its sub-job 6-vecs as `const T fegdq_Sj[]`/`fegdq_Sm[]`; on
H2 (nv=81, nsub=8022) each is 48 k floats = 192 KB, so the kernel's **stack frame hit 385 KB**
(`cuobjdump -res-usage` → `STACK:385088`). The driver reserves local memory = stack_frame ×
max_resident_threads across the WHOLE device (≈ threads/SM × #SMs), so 385 KB × ~270 k threads ≈ 100 GB →
`cudaLaunchKernel` returns **`cudaErrorMemoryAllocation` "out of memory"** (error 2). Small robots
launch; only the largest one fails.

- **Fix = `static const`.** A function-local `static const` array with constant initializers goes to
  constant/global memory (read-only, shared by all threads), NOT the stack. Stack frame drops to ~0.
  Values are unchanged → **bit-identical output** (a storage-class change only; prior equivalence still
  holds). Integer topology arrays (`fegdq_pre[]` etc.) were already `static const`; the float ones were
  the leak.
- **Tell:** `cudaErrorMemoryAllocation` on the *launch* (not a `cudaMalloc`) of ONLY the biggest robot,
  q-independent (baked arrays don't depend on inputs). Confirm with `cuobjdump -res-usage <exe>` — a
  large `STACK:` on a single-block kernel is the smell (same probe as §1u's register spill, different
  cause: DATA on the stack vs WORKING arrays spilling).
- **Gotcha:** the error surfaces at the *next* `gpuErrchkKernel`/sync after the failed launch, so the
  reported `grid.cuh` line points at the sync, not the array. Distinct from §1u (that was per-thread
  working arrays spilling to local; this is per-thread const DATA sitting on the stack). Sweep for the
  same pattern in sibling emitters (the value −Jᵀ path's `feg_job_S[]` had the same latent leak).

---

### 1w. A CUDA-graph "replay slower than eager" is usually the TIMING LOOP, and the wall clock is the wrong axis when GPU-bound (2026-08-01)

**The overnight torch cell showed graph replay at 0.71–0.94× vs eager — a graph "losing" to
eager.** Two stacked causes, neither a kernel bug:

- **Harness artifact (the headline number):** the timed loop called `GraphCallable.__call__`,
  which D→D-copies every input into `static_in` before `graph.replay()` — 3 extra copy launches
  (~2.5 us GPU + ~8 us CPU dispatch) per iteration that the eager loop never pays, on inputs that
  never changed. For repeated identical launches the apples-to-apples graph number is
  **`replay()` only** (update `static_in` in place outside the timed region, symmetric with eager
  reading the same tensors).
- **Genuine structural fact:** at B ∈ {64…1024} a GRiD fd kernel is 14–80 us of GPU work vs
  ~13 us of CPU submission — the loop is **GPU-execution-bound**, so collapsing launch overhead
  cannot move the wall clock (replay ≈ eager, 0.9–1.0×; even a 140-node 20-step captured rollout
  is 1.00–1.02×). The graph win is real but lives on the **CPU-submission axis**: enqueue drops
  ~13 us → ~1.9 us (≈7×), i.e. a freed python thread, not a faster GPU. A single-op capture is
  also only ~5 graph nodes (pack-memcpys + kernel + copy-out) — `cudaGraphLaunch` fixed cost eats
  most of what 5 pipelined async enqueues cost anyway.
- **Tells:** replay-vs-eager ratio ~1.0 that *degrades* when input copies are inside the loop;
  `torch.profiler` showing kernel self-CUDA time ≈ wall/iter (GPU-bound); submit-only timing
  (no sync inside the timer) collapsing under the graph while wall does not.
- **Measure both axes:** wall time (sync at end) AND submission time (sync outside the timer);
  report the copy-in variant separately. Always assert `torch.equal(eager, replay)` — bit-equal
  is the expectation, drift means a capture bug.

---

### 1x. Pin-only FLOATING bindings builds broke twice: a dropped kwarg in backend delegation + a signature switch keyed on the wrong macro (2026-08-01)

Found building the first `floating_base=True, enable_mujoco_kernels=False` robot through the
jax/torch BINDINGS (go2 gpu-resident examples). Two independent bugs:

- **Dropped kwarg in backend delegation:** top-level `grid_rbd.register_robot(backend="jax"/"torch")`
  forwards to `grid_rbd.{jax,torch}.register_robot(...)` with an EXPLICIT kwarg list — and
  `enable_mujoco_kernels` wasn't in it, so the flag silently reverted to True and the build got the
  full mjx twins (different cache key, double compile time; a humanoid would OOM). The numpy backend
  honored it. **Tell:** two cache entries whose grid.cuh differ by `#define GRID_RBD_WITH_MUJOCO`.
  When a backend wrapper mirrors a long kwarg list, every new register_robot option must be added in
  THREE places (top-level → backend fn signature → backend's base call) — grep all delegation sites.
- **Wrapper signature switch keyed on the mjx-KERNELS gate instead of the emitted SIGNATURE:**
  grid.cuh emits host launchers as `<..., KIND, MUJOCO_OUTPUT, RESOURCE_TIER>` on FLOATING robots
  (per-algo exceptions: fdsva_so/fd_gradient drop it on mimic/skew; id_gradient also on spherical) —
  INDEPENDENT of `enable_mujoco_kernels`. The wrapper's pin call sites chose the 3-vs-4-template-arg
  form via `#if defined(GRID_RBD_WITH_MUJOCO)` (= enable && floating && !mimic && !skew). On any
  floating build where those diverge (pin-only floating; floating mimic/skew), the 3-arg form binds
  the explicit TIER into the `bool MUJOCO_OUTPUT` slot: **TIER=2 → hard nvcc error** ("narrowing
  conversion of '2' to bool", seen on fdsva_so), **TIER=1 → silently compiles with
  MUJOCO_OUTPUT=true + default RESOURCE_TIER** (mjx-convention output from the pin entry point).
  **Fix (no rule duplication — §1m):** `_compile._mjx_signature_flags()` scans the JUST-GENERATED
  grid.cuh for each host fn's template line and passes `-DGRID_RBD_SIG_MJX_<FN>` iff it carries
  MUJOCO_OUTPUT; the wrapper's 13 signature switches key on those per-fn flags. Ground truth = the
  emitted header, so the switch can never drift from codegen's per-algo rules.
- **Still latent (out of scope 2026-08-01):** a floating SPHERICAL non-mimic robot with mjx enabled
  — `GRID_RBD_WITH_MUJOCO` is defined but id_gradient's mjx overload/signature is not emitted, so
  the wrapper's mjx ENTRY POINT for it should fail to compile. Same class, needs the entry-point
  gates audited against the per-algo `mjx_host` rules.

### 1y. Host-side alloc/memcpy SIZE arithmetic overflows int on big robots — "out of memory" on a nearly-empty card (2026-08-01)

Found smoking the chunked-workspace seam on h2_plus (nv=81) at N=1024: `cudaMalloc` for
`d_f_ext_gradient_dq` reported OOM with the card nearly empty. The emitted size was
`NUM_VEL*6*NUM_BODIES*NUM_VEL*NUM_TIMESTEPS*sizeof(T)` — every factor an `int`, and C++ evaluates
left-to-right, so the ELEMENT COUNT (81·6·76·81·1024 ≈ 3.06e9 > INT_MAX) wrapped NEGATIVE **before**
`sizeof(T)` entered and promoted it: the negative int converts to a ~1.8e19 `size_t` → instant OOM.
Same class in `d_idsva_so`/`d_df2` (`SECOND_ORDER_TENSOR_SIZE*NUM_TIMESTEPS` = 2.18e9) and the SO
wrappers' D2H `cudaMemcpy` sizes. Latent since those emissions existed — every prior h2_plus SO
"device OOM at init" partially had THIS cause, mislabeled as genuine footprint.

- **Fix pattern: `sizeof(T)` LEADS the product** (`sizeof(T)*A*B*N`) so the arithmetic is `size_t`
  from the first multiply. One-token reorder, no casts.
- **Tell:** OOM on an alloc whose hand-computed size fits comfortably; or element count within ~2×
  of 2^31. Grep audit: any emitted `malloc/cudaMalloc/cudaMemcpy` whose size expression ENDS with
  `*sizeof(T)` and can exceed 2^31 elements on nv≈80+ robots.
- **Related, currently safe by construction:** per-timestep grid-stride offsets inside kernels
  (`k*stride`) stay under INT_MAX because the chunked launches cap k<C (C=512·2.99e6 ≈ 1.53e9);
  an UNCHUNKED N=1024 launch on an nv=81 robot would overflow there too — if such a config ever
  becomes reachable, the kernel-side index arithmetic needs the same size_t promotion.

### 1z. A launchability PROBE must check the kernel the DISPATCHER actually launches, not a fixed variant (2026-08-02)

h2_plus `idsva_so` reported "SKIPPED (242,816 B shared mem exceeds device cap)" at EVERY tier —
looked like a hard smem wall. It was the bench's skip probe: `PER_ALGO_SPECS["idsva_so"]`
checked `IDSVA_SO_BODY_FRAME_DYNAMIC_SHARED_MEM_BYTES` (the floating no-ladder DIAGNOSTIC path),
but `grid::idsva_so` forwards AT CODEGEN TIME to the WORLD frame on floating/spherical/high-DOF
robots — which fits (84 KB shared / 23 KB lite+minimal). The cell was never actually blocked.
- **Tell:** "skipped for resource X" where the probed constant belongs to a DIFFERENT emitted
  variant than the dispatcher's forward target; the per-tier constants in the generated header
  (grep `*_DYNAMIC_SHARED_MEM_BYTES`) disagree with the skip message's number.
- **Fix pattern:** emit the dispatch decision as a header macro
  (`GRID_IDSVA_SO_DISPATCHES_WORLD_FRAME`, from the same predicate the dispatcher emit uses) and
  make the probe `#if` on it (undefined → old behavior, so stale headers keep working).
- **General rule:** any consumer-side gate keyed to "algorithm X" must resolve X the way the
  PUBLIC entry point does. Same class as §1x (wrapper switch keyed on the wrong macro).

### 1aa. Restricted `algorithm_list` emits a CALLER whose shared HELPER is gated behind an unrequested algorithm (2026-08-02)

`algorithm_list=[idsva_so_body_frame,fdsva_so]` + `enable_floating_second_order=True` emitted the
floating integrator-hessian SE(3) block (calls `grid_dIntegrate_{q,v}_block` /
`grid_d2Integrate_block`) but NOT `gen_lie_group_helpers` — every full-profile header gets those
helpers from ANOTHER consumer (integrator / f_ext_gradient / d2ee / frame_jacobian_dot), so the
gap only reproduces under a restricted list → nvcc "identifier undefined" deep in grid.cuh.
- **Fix pattern:** the EMITTER that emits the caller calls the (idempotent) helper emitter itself
  — `gen_lie_group_helpers` guards with `_lie_helpers_emitted`, so a duplicate call is a no-op
  and full-profile headers stay byte-identical.
- **Audit rule:** a helper emitted at ORCHESTRATION level (gen_all_code deciding "algorithm A is
  in the list so emit helper H") is a latent restricted-list bug for every OTHER emitter that
  uses H. Idempotent helper emitters called at the point of use are the robust shape.

### 1ab. `n+fb` (or `2n+fb`) as a stand-in for a POSITION-space width silently under-sizes fixed-base spherical buffers (2026-08-18)

Caught by the first full granular gpu-proof pass: `gen_arena_carve_struct(integrator_du_arena)`
failed its emission-time exactness check (resolved t-count 1047 != sizer 1049) on the spherical
fixtures only. Two buffers in `_integrator_du_extra_t_buffers` sized position-space storage with
velocity-space arithmetic: `s_q_orig` as `n+fb` and `s_x_kp1` as `2n+fb`. Those equal `nq` /
`nq+nv` for plain fixed base (nq==nv) AND floating (nq-nv==1==fb) — the only two shapes the
9-robot flagship set exercises — but a FIXED-base spherical robot has nq-nv = #spherical-joints
with fb==0, so each buffer came up short by nq-nv and the q-retract tail would overrun the next
arena buffer (the kernel emitter shares the same list). Sibling of the §7 "nq==nv makes
tight==slotted, fixed-base proves nothing" input-ABI trap, now on the SMEM-arena side.
- **Fix pattern:** size q-shaped storage with `nq` (and next-state with `nq+nv`) directly; never
  reconstruct it from nv+fb. Byte-identical for all non-spherical robots by the identities above.
- **Audit rule:** grep emitters for `+ fb` / `+ NUM_POS - NUM_VEL`-flavored arithmetic feeding a
  buffer that holds q or [q; qd]; each is a latent fixed-base-spherical bug.
- **Meta:** the carve struct's `expected_t_count` emission-time equality check (GATO ASK6) is what
  surfaced this — a `total <= sizer` slack check would have hidden the kernel-side under-sizing
  forever. Prefer exact-count invariants over upper bounds when two walks must agree.

---

## 2. Debugging methodology (what actually localizes a bug fast)

- **Validate the DEPENDENCY standalone first.** Before assuming "Λ = J·M⁻¹·Jᵀ is broken for mimic,"
  check: is mimic `direct_minv` itself correct vs the oracle? (It was — the bug was elsewhere.) A
  wrong composite output is often a correct-component + a wiring/infrastructure artifact.
- **Decisive isolation inputs.** Set `q≠0, qd=qdd=0, gravity=0` (or similar) to zero out whole
  terms and see WHICH output tensor is wrong. "d2tau_dvdq correct(0) but dM_dq wrong" instantly
  narrows from "the whole algorithm" to "the q+inertia-dependent path."
- **Dump the internal buffer cell-by-cell vs the oracle einsum.** For SO/Hessian tensors, patch
  the fold to emit the raw internal `4*NB^3` slab and diff against the oracle's
  `np.einsum('ia,ijk,jb,kc->abc', ...)` captured by hooking the numpy reference. The first
  divergent `(a,b,c)` cell points at the emitter.
- **A block that should be ~0 but isn't is the highest-signal lead** (stale/mis-strided read).
- **Cross-check a fold in numpy before trusting CUDA.** e.g. `R-fold(oracle_internal) == oracle_public`
  to 0.0 proves the fold table is right, so the bug must be in the CUDA sweep, not the fold.

---

## 3. Refactor traps (looks-fine-but-isn't)

- **An identical public surface does NOT mean identical behavior.** The F1 RBDReference split had
  all 126 public methods present (126/126) and 824 tests passing — but **131 failed vs the main
  baseline's 38** (~93 regressions from mis-wired mixin MRO / cross-`self.` helper references).
  ALWAYS diff the full before/after failing-test SET (same failures, not same count), not just the
  surface or the pass count. For a big class→mixin split, do it **incrementally** (one mixin →
  full suite green → repeat), never all-at-once.
- **`py_compile` ≠ it codegens.** (See §0.3.)
- **Underscore-prefixed names are skipped by `from x import *`.** A shared helper
  (`_emit_fb_bfs_level_indexing`) caused an ImportError until explicitly exported. If you add a
  `_`-prefixed function others import, add it to `__all__` or import it explicitly.
- **Removing an input alias needs EVERY caller form found first.** Dropping the short-form
  `algorithm_list` aliases (`id`→`inverse_dynamics`) broke callers a token-pattern grep missed:
  list literals `["id"]`, comma-strings `"id,minv,..."`, dash-forms `"fd-gradient"`, and module-level
  vars (`_MIMIC_SAFE_ALGORITHMS`) — each surfaced as a separate `ValueError` only when that one test
  ran (whack-a-mole). Find them definitively with `grep -rn "algorithm_list\s*="` (catches list AND
  string) and by codegen-ing EVERY distinct value, not by grepping for a token.

---

## 4. Optimization patterns that worked (and the mental model)

**Mental model:** on a 5090 the GPU SMs are NOT the bottleneck — **nvcc compile time + host RAM**
are. So prefer MORE parallelism (more threads/blocks) even for single-block accuracy; don't leave
work serial to "save" SM occupancy. Justify every serial block.

**The three structural parallelism levers — AUDIT every algorithm against all three (canonical doc:
`docs/source/user_guide/concepts/parallelism_patterns.rst`; status table: `docs/open-tasks/archive/parallelism_audit.md`).
A serial block with no P1/P2/P3 justification is a bug to file, not a style choice:**
- **P1 — Depth/BFS-level batching of tree recursions.** Bodies at the same tree DEPTH are independent;
  emit the recursion as a serial loop over LEVELS (O(depth)) and fan all bodies in a level across
  threads (one sync/level), parent←children via atomicAdd/segmented reduce. Turns O(NB) serial steps
  into O(depth) — big on branched humanoids (depth≪NB), neutral on chains (never hurts). Templates:
  `_aba.py` forward (`segmented_row_strided_gemv`), floating `_crba.py` backward (per-level fan + atomicAdd).
  Cue: any `for jid in range(...)` emitting a per-body 6×6 + block sync.
- **P2 — Parallel independent columns** (gradients/Jacobians/Hessians have independent columns/(j,k) cells):
  compute the recursion ONCE, then fan per-column/per-cell work across threads (e.g. 2·n² for an n×n grad
  pair). Templates: id_du per-element fan, d2ee per-cell, idsva_so per-column. Cue: an outer `for col`/`for (j,k)`
  wrapping otherwise-independent algebra.
- **P3 — Loop-invariant hoist → store temps → batch-parallel after.** Work inside a serial recursion that
  does NOT depend on the loop's serial carry: stash its per-iteration inputs during the walk, then do it as
  ONE parallel pass AFTER. Differs from P1 (which keeps work in the recursion) — P3 removes loop-independent
  work entirely. Costs a (cold, write-once) scratch band → interacts with the spill tiers (keep in smem when
  it fits, spill to d_workspace when not). Cue: a sub-expr inside the body-walk whose inputs are all
  per-iteration-local and whose output is consumed after the walk.
- **P4 — Offline memory layout: sparse compaction + coalesced distribution + topology-helper indirection.**
  GRiD is a code GENERATOR that knows the robot's topology + matrix sparsity OFFLINE — spend that to make
  online reads cheap: (a) **compact** to only structurally-nonzero entries (fewer bytes → higher tier fits;
  don't loop/store over known zeros); (b) **lay out** data (SoA/stride/padding) offline so the thread→data
  map reads CONTIGUOUS aligned addresses per warp — an uncoalesced strided access can erase a P1/P2 fan-out
  win, so lay per-level bodies / per-column data contiguous to the access order; (c) **bake topology-helper
  arrays** (`parent[]`, BFS-level/branch offsets, sparsity offsets, column/support maps) into the robotModel
  so the kernel does cheap coalesced array LOOKUPS, not branchy per-thread index math (these helpers are also
  what make P1/P2 expressible without divergence). P4 keeps the MEMORY path up with P1–P3's shortened compute
  path. Cue: dense passes over known zeros; per-thread index arithmetic that could be a baked lookup; strided
  warp reads; data interleaved against access order.
- **CAVEAT (learned the hard way, 2026-06-06): P1 level-batching is NOT automatically a win — A/B-TIME it, and
  PRESERVE the GLASS ops.** A serial per-body backward loop already calls tuned GLASS `gemm`/`gemv` that
  parallelize each 6×6's inner reduction across threads. If you "level-batch" by replacing those with hand-rolled
  per-output-element `dot_prod` (a serial 6-elem reduction per thread), you TRADE GLASS's intra-op parallelism
  for a shorter sync chain — and for *modest level widths* (most branched robots) that LOSES (measured ABA g1
  ~2% SLOWER → reverted). Sync-count reduction only helps when per-op thread-utilization isn't already the
  bottleneck. Correct P1: keep the GLASS ops and batch by interleaving them across a level WITHOUT per-op block
  syncs (harder; may still not beat serial-GLASS for narrow levels) — and ALWAYS A/B time at N=256 before
  keeping the refactor (per perf-cleanup discipline: revert a regression). Also: **verify the benchmarked robot
  actually COMPILES the path you're optimizing** — h1_2 is MIMIC (12 mimic joints, `robot_has_mimic_joints()==True`
  on the loaded URDF), so its fixed-base ABA routes through the compose path `qdd=Minv·(τ−rnea)` (= CRBA/Minv),
  NOT the ABA backward recursion. Check `robot_has_mimic_joints()` for the EXACT URDF the sweep loads; don't
  trust in-code "all non-mimic" comments (`baselines/grid/run.py:455` is wrong for h1_2).
  - **UPDATE (2026-06-06, ISOLATED micro-bench — the premise above FLIPS in isolation):** a clean standalone
    micro-bench (`/tmp/perf_microbench/`) of the GEMV-replacement tradeoff — GLASS-serial-per-body `gemv` vs a
    `dot_prod`-batched level fan — at PRODUCTION thread counts (32–352) shows **`dot_prod`-batched WINS from level
    width L≥4 (1.3× at L=4 up to ~11–13× at L=32); GLASS-serial only ties at L=2.** Reason: GLASS's intra-op
    parallelism on a single 6×6 is only **6 lanes wide**, so the **serial-over-bodies loop is the real cost**, not
    the inner reduction; removing the per-body sync barely moved variant A (compute/serialization-bound, not
    sync-bound). So the "GLASS intra-op parallelism beats a shorter sync chain for modest widths" premise is FALSE
    in isolation. **BUT this does NOT by itself greenlight #2/#6** — the full-kernel ABA/CRBA reverts almost
    certainly regressed on **occupancy/register pressure** (the exact mechanism that sank #3 frame_jacobian: a
    local parallel fan raised whole-kernel register use → spill → regression at high thread counts), and the
    h1_2/CRBA reverts were partly MIS-TARGETED (h1_2 mimic routes through the serial mimic fold, not the GLASS
    per-jid path). **Net: #2 (RNEA-backward, compounds across fd/fd_du/idsva_so/fdsva_so) + #6 (minv-backward)
    RE-OPEN as MEASURE-FIRST FULL-KERNEL experiments** — gate on a full-kernel A/B at N=256 + production threads
    watching occupancy/spill, and use `segmented_row_strided_gemv<TRANSPOSE,ATOMIC_Y>` (already in GLASS). The
    micro-bench can't rule out the occupancy regression — only the full-kernel A/B can.
  - **RESOLVED (2026-06-06, full-kernel A/B measured): #2 is NEUTRAL → reverted; #6 not pursued.** Implemented
    #2 (RNEA-backward → segmented per-level GEMV), fully correctness-validated across ALL composing algos
    (id/fd/fd_du/aba/crba/idsva_so/fdsva_so/centroidal/regressor, fixed+floating+mimic, thread-invariant),
    then isolated A/B at N=256 + autotuned production threads on iiwa14-fixed (canary) AND go2-floating (the
    level-width-4 "win region"): **B/A = 0.99–1.01 on EVERY algo** — no regression (occupancy fear didn't
    materialize; the descriptors are cheap `static const int[]`), but **NO WIN either**, including the direct
    RNEA path (inverse_dynamics B/A=0.99). **The isolated micro-bench win is real but does NOT translate
    because the RNEA backward is a tiny FRACTION of the full kernels** (fdsva_so is 800µs on go2; its backward
    pass is single-digit %). Classic Amdahl. **#6 (minv-backward) inherits the same structure (the backward
    is a small fraction of the minv kernel) → not pursued** (predictable neutral; not worth the hours).
    **THE LESSON: a micro-bench win on a kernel STAGE only moves the needle if that stage is a meaningful
    fraction of the full-kernel runtime. Always (a) measure the FULL kernel, and (b) weight the isolated win
    by the stage's fraction of total before investing.** The #2 diff is preserved at
    `/tmp/perf_wip/rnea_backward_2.diff` and the GLASS wrapper TRANSPOSE/ATOMIC_Y extension it added is reverted
    too (unused → bloat); reapply both if a future use makes the backward a larger fraction.
- **CAVEAT 2 (P2 column-fan, 2026-06-06): fanning a thread-0-serial assembly over threads can REGRESS when the
  serial body materializes large baked `const T[]` job-tables — REVERTED frame_jacobian #3.** Audit item #3
  (`_frame_jacobian.py` Step 3+4, the "adds parallelism where there was NONE / Effort M, risk Low, upside High"
  target) was implemented exactly per spec (P2 column fan + P4 per-target `[start,len)` support map, eepose Step-3b
  template for the mimic v-slot fold), passed full equivalence (iiwa14-fixed, g1-floating, fr3-fixed J/Jdot;
  h1_2-fixed J/Jdot too — the lone h1_2 Lambda-WORLD fail is a PRE-EXISTING osc_inertia float32-inverse flake,
  byte-identical on clean HEAD) AND thread-invariance (6/6, threads 1/2/16/32/256). But A/B at N=256 was a **mixed
  net loss → reverted**: g1-floating (nv=36, deep chains) **1.29× FASTER** (1189→922 us), but **iiwa14-fixed
  (nv=7) up to 7× SLOWER (7→53 us)** — and the slowdown SCALES WITH THREAD COUNT (t=8 ≈parity 8.6 vs 8.1 us;
  t=64 1.6×; t=352 7×) while the serial baseline is FLAT (~7 us at every thread count, since only thread 0 works).
  Root cause: Step 3 bakes `const int fj_jj[njobs]` + `const T fj_ang[3·njobs]`/`fj_lin[3·njobs]` (+`fj_off_*`) as
  FUNCTION-LOCAL arrays. In the serial version one thread instantiates them; the parallel `for(job_idx)` makes ALL
  block threads instantiate them (nvcc spills the big ones to local memory) → local-mem traffic ∝ thread count
  swamps the fan-out gain except where the serial column-walk is genuinely long (big floating). The autotuner picks
  high thread counts for kinematics, so production hits the slow side. **Lesson:** a thread-0-serial block isn't
  automatically a free parallelization target — if its body declares big baked `const[]` tables (P4 "bake into
  const arrays" pattern), parallelizing multiplies that materialization cost across the block. Either hoist the
  tables to `__shared__`/`__constant__` (one materialization, all threads read), or cap the parallel loop's active
  lanes, or just leave tiny-fan-out assemblies serial. A/B at MULTIPLE thread counts (not just MAX) — a
  thread-count-SCALING regression is the tell. (#3 stays open in the audit with this caveat; the win is real only
  for big floating robots and would need the const-table-hoist redesign to not regress the common small case.)
- **GLASS is VENDORED (inlined) into every generated `grid.cuh` at codegen time — a GLASS change does NOT reach
  GRiD's emit until you also do the GRiD-side plumbing.** Mechanism (`grid_codegen/helpers/_lin_alg_helpers.py`):
  `gen_grid_linalg_backend_helpers` reads each file in the curated list `_GLASS_BASE_FILES` *fresh from the GLASS
  submodule* and inlines it into the header (`// BEGIN/END GLASS ...`), pinning the GLASS commit in a comment.
  GRiD code never `#include`s GLASS — it's embedded, so the generated header is self-contained. Three consequences
  any GLASS-touching agent MUST handle: **(1)** the vendoring is automatic *on regen*, so editing an
  already-listed file (e.g. `src/base/L2/gemv_segmented.cuh`) reaches GRiD on the next `gen_all_code` — but
  **(2)** a NEW GLASS file is invisible to GRiD until you add it to `_GLASS_BASE_FILES` (so keep additions inside
  an already-vendored file when you can); and **(3)** GRiD calls GLASS ONLY through the `grid_linalg_*` wrappers
  in the same file (e.g. `grid_linalg_gemm → glass::gemm`) — a new GLASS *capability/flag* (e.g. the L2
  `TRANSPOSE`/`ATOMIC_Y` flags) is present-but-uncallable until you EXTEND the wrapper to pass it. So "land a GLASS
  feature for GRiD" = GLASS change + (file in `_GLASS_BASE_FILES`) + wrapper exposing it + regen to verify it
  vendored. The committed example headers (`./grid.cuh`, `examples/cuda/grid.cuh`) are stale snapshots — regen them
  if they must track GLASS. (Caller compat: don't reorder GLASS template params *before* a param a `grid_linalg_*`
  wrapper or emitter passes positionally; GRiD callers pass `<T,M,N,ROW_STRIDE,FUSE>` and no `IDX_T`, so appending
  flags before `IDX_T` was safe — verify this when generalizing a vendored signature.)

- **Parallelize independent COLUMNS in gradients/hessians.** d2ee (per-slot Step-2 + per-cell
  Step-5b), id_du branched-fixed (per-output-element fan, 2·NJ → 2·n² threads), idsva_so world
  forward-sweep. Keep the recursion (body-walk) serial with a per-body `__syncthreads`; fan the
  inner per-column work.
- **Surgical spill, not whole-arena.** Keep HOT / serially-built / randomly-accessed buffers in
  smem; spill only COLD / write-once / dead-before-hot / large-returned-output buffers to L2-pinned
  `d_workspace`. De-alias buffers so a cold one can be repointed independently. Whole-arena spill
  stays only as the guaranteed-fit MINIMAL fallback. (g1-spill: 135→94 KB, 99→75 KB, PERF arena
  byte-identical.)
- **Internal-coordinate sweep + alpha-fold for mimic.** Run the per-body sweep in unique-per-body
  INTERNAL coords (n_int = NB or total S-column count) into a `4*NB^3`/`4*n_int^3` slab, then
  scatter-fold `public[v(i),v(j),v(k)] += α_iα_jα_k · internal[i,j,k]` to the reduced `4*NV^3`
  output (atomicAdd). The per-root-DoF treatment for the floating root EMERGES from per-column
  internal slotting (its 6 columns get 6 distinct slots, alpha=1) — no separate 6-DoF root code.
- **Reuse existing infrastructure before writing new code.** Repeatedly, the "missing" piece was
  already there: the v-slot reduction already sums shared columns; the mimic effective-angle q-fold
  is already baked into `s_XmatsHom` upstream; the floating-mimic ee fold needed NO new code (6
  independent root v-slots flow through the existing per-column path). **Check what the existing
  emit already does before adding a fold.**
- **THE mimic column-fold template** is `_eepose_gradient_hessian.py` Step 3b (alpha-weighted
  geometric-Jacobian column accumulate onto the shared reduced v-slot). It was reused verbatim for
  f_ext_gradient and frame_jacobian mimic. When you need a mimic-reduced gradient fold, start there.
- **Dedup byte-identically.** Two near-identical emitters (timed/untimed, Xdown fixed/floating) →
  one helper parameterized on the differing token. Prove byte-identical generated output.
- **Mixed-precision device sub-blocks: do a tiny FD in `double` inside a float32 kernel to match a
  float64 oracle.** The floating `plant_step_hessian` needs `d2Integrate` = FD of the 6×6 SE(3)
  `dIntegrate` blocks. A float32 FD there is too noisy to hit the equivalence bucket, but the blocks
  are tiny (6×6×6), so compute the FD by calling the `T`-templated helper as `grid_dIntegrate_*_block<double>`
  (h=1e-3, 4th-order), then cast the result to `T`. The float32 kernel then matches the float64 oracle
  to ~1e-6 while paying double only on a negligible sub-computation.
- **Reuse the freed inner pool for follow-on scratch (inner-owns-placement).** After a composed
  `*_device` call returns and you `__syncthreads()`, its `s_temp` pool is dead — a follow-on stage can
  carve small block-shared scratch from its front (`s_se3 = SCRATCH_IN_SMEM ? s_temp : d_workspace`),
  with NO new smem allocation. It works whether the pool is in smem or routed to `d_workspace` (the
  spilled tier). Just floor the kernel's pool sizing at `max(inner_pool, new_scratch)`.
- **Gate a new emit path with a numpy mirror BEFORE the nvcc loop.** A floating-header `-O0` compile is
  ~5 min; mirroring the exact CUDA index arithmetic (block lookups, transposes, the t1/t2/t3 contractions)
  in numpy and diffing vs the oracle catches index/transpose/sign bugs in *seconds*. Only spend the
  compile once the mirror is 0-error. (Caught the velocity-row `(a,b)` transpose + the un-symmetrized
  Euler position fill before any GPU build.)
- **An `if(loop_var==k){…}` ladder over many cells with IDENTICAL arithmetic = a P4 baked-table win
  (compile-time + code-size, byte-identical numerics).** When a per-cell parallel body differs ONLY in a
  handful of integer offsets (not its op SHAPE), the legacy "inline the body once per cell behind
  `if(d2m_cell==k)`" emits O(n_cells) copies → the nvcc compile-time / Python-codegen / header-size
  blow-up. Replace with a baked `static const int tab[6*n] = {…}` of per-cell offsets and ONE shared body
  that reads `&tab[6*loop_var]` (pattern templates: `_inverse_dynamics.py` seg-offset tables,
  `_f_ext_gradient.py feg_*`). Keep cells whose op SHAPE varies per cell (axis literals, variable-length
  sums — e.g. eepose same-joint rev/pris and mimic block-pair) in the residual ladder; index the table
  cells `[0,n_cross)` first, the shape-varying cells `[n_cross,n_cells)` after, so the launch geometry /
  total cell count / values are unchanged. Numerics are byte-identical (same scalar ops, offsets just
  sourced from the table instead of being compile-time constants) — the win is purely emit-shape.
  **Measured (2026-06-06, eepose `ee_pose_hessian` Step-5b, the documented h1_2/big-floating gap):** the
  win SCALES with cell count and is huge on the gap target. h1_2-floating (2600 cells, 1780 cross):
  Python codegen 1607s→412s (−74%), generated header 16.8MB→8.9MB (−47%), `*_inner` region
  254.9k→96.6k lines, nvcc(`-O3`, sm_120, single-kernel TU) 73.4s→21.3s (−71%), obj 5.48MB→2.27MB
  (−59%). Smaller robots scale down (iiwa14-fixed 49 cells: nvcc 1.3s→1.0s). Equivalence stayed green at
  identical tolerances on iiwa14-fixed, go2-floating, AND h1_2-fixed (mimic — proves the table coexists
  with the residual mimic-block-pair ladder). NB the table is `static const` declared inside the parallel
  `for` loop body but BEFORE the `if(loop_var<n_cross)` guard — fine (compiler hoists to one static
  instance; threads with `loop_var>=n_cross` skip the body so no OOB on `&tab[6*loop_var]`).
- **SHAPE-VARYING cells collapse too — via SHAPE-BUCKETED tables (2026-07-07, W1a, extends the above).**
  The prior guidance ("keep shape-varying same-joint rev/pris + mimic cells in the residual `if==k`
  ladder") is superseded for the same-joint family. When a residual cell's op SHAPE varies over a SMALL
  fixed set (eepose same-joint = {rev-rev, mixed lin-ang, pris-pris}), bake a `shape` code + the offsets
  + the shape's constants into a per-cell table and emit ONE shared body with an internal
  `if(shape==0)…else if(shape==1)…` switch — each shape's arm appears ONCE, not once-per-cell. This
  collapses the residual ladder with the same emit-shape win, O(1) bodies instead of O(cells). (mimic
  block-pair, whose SUM length varies, stays in the small ladder — rare, mimic-robots-only.)
  - **Bit-identity trick for baked axis coefficients**: a world-axis emit that inline-DROPS near-zero
    coefficient terms becomes, in the table body, all-3-terms `X0*t0 + X1*t1 + X2*t2` with the near-zero
    coeff baked as exact `0.0`. This is BIT-identical (`X*0.0==0.0`, `sum+0.0==sum` in IEEE; no
    signed-zero/NaN in play) — same argument the gradient inner's `eeg_job_ax` table already relies on.
    Snap `|c|<1e-15→0.0` when baking and format `{:.17g}` so the loaded `const T` equals the old inline
    literal exactly. Gate = CUDA numerical equivalence (grid.cuh TEXT changes — that's the win — so it
    is NOT a byte-diff gate). Validated 2026-07-07 (GCG b8bc31e): CUDA equivalence PASSED on iiwa14-fixed
    (rev-rev + tail) AND go2-floating (mixed + off-diagonal + pris-pris, all three shape arms).
- **PERF TIMING — measure in ISOLATION; concurrently-measured verdicts are PROVISIONAL (2026-06-07).**
  Correctness (equivalence + thread-invariance) runs in per-test `tmp_path` dirs + a content-hashed
  header cache → contention changes how LONG a run takes, not pass/fail, so **parallelize correctness
  freely**. TIMING is the opposite: several agents timing on the SAME GPU contend for SMs / memory
  bandwidth / host-CPU-during-compile → µs numbers inflate and destabilize. So **decouple the two**:
  implementation agents do codegen + equivalence + thread-invariance and DEFER timing; **serialize ALL
  A/B timing into one isolated pass** (GPU quiet, one measurement at a time) that commits-win / reverts-
  no-win off clean numbers. Treat any win/no-win verdict measured under concurrency as PROVISIONAL until
  re-timed isolated — the 4 reverts above (CRBA, ABA, #3, #10) + the "hand-rolled `dot_prod` < GLASS"
  claim were concurrent-measured, so the META-finding (don't parallelize cheap serial work) is robust
  across 4 mechanisms but the individual MAGNITUDES (incl. CAVEAT/CAVEAT 2's 1.29×/7×) await isolated
  re-timing. **(SETTLED for the `dot_prod`<GLASS claim, 2026-06-06: an isolated micro-bench FLIPPED it —
  `dot_prod`-batched wins the GEMV tradeoff from L≥4; the full-kernel reverts were occupancy/register +
  h1_2-mimic mis-targeting, not the inner-reduction tradeoff. #2/#6 re-open as measure-first full-kernel.
  See the §4 P1-CAVEAT UPDATE.)** The standing META-finding still holds for genuinely-cheap serial work
  (tiny folds with zero sync cost); the nuance is that a SERIAL-OVER-MANY-BODIES loop calling a narrow
  (6-lane) GLASS op is NOT "cheap serial work" — it's under-parallelized, and batching it can win IF the
  whole-kernel occupancy survives. **A/B at PRODUCTION thread counts** (autotuner-picked, HIGH) not th=1 — a th=1-only or
  isolated-microbench measure falsely greenlit #3 and #10 (both won only at th=1). And **never use a
  long serial float32 accumulation as a thread-invariance oracle** — it amplifies the benign tree-sum
  reassociation into a false FAIL; use the float64-oracle equivalence harness + a single-call checksum.

- **NEW robot or NEW GPU → run the launch-config autotune so it defaults to a FAST launch (A1).** The
  per-`(robot, base, algo)` optimal `(tier, threads)` is device- AND robot-specific (register-clamped big
  kernels want LOW threads; it is NOT "bigger → more threads"). Codegen bakes
  `grid_assets/launch_configs/<robot>/<gpu>.json` into `grid_launch_config.cuh` so the host launchers (and every
  python/jax/torch binding) default to it — fixing the FFI thread-default pathology at the C++ root. If a
  `(robot, GPU)` pair has no entry, GRiD falls back to a conservative (slow) default. To generate one:
  `bash grid_assets/autotune_robot.sh <robot> [fixed floating]` (RAM-safe serial build; single-call timing OFF —
  it needs the `-rdc` shim; tunes on batch N=256). It auto-detects the GPU key `<model>_sm<arch>` (override
  with `GPU_KEY=`), writes the override JSON via `grid_assets/autotune_to_launch_config.py`, then you re-codegen +
  rebuild to pick it up, and optionally PR the JSON (`grid_assets/launch_configs/README.md`) to crowdsource the matrix.
  Run it on a QUIET GPU (timing must be isolated). Full workflow:
  `docs/source/user_guide/tutorials/benchmarks.rst` ("Autotune launch config for your robot / GPU").

---

## 5. Merge discipline (multi-agent, file-isolated clones)

- Agents clone off varying bases → expect **3-way merges**. File-isolated agents merge clean; the
  ONE collision zone is `GRiDCodeGenerator.py`'s **`(historical: `_MIMIC_GRADIENT_ALGORITHMS`, removed 2026-08-27 — mimic refusals fully ungated)`** set (every mimic
  ungate touches it). Hand-reconcile to the **UNION** of removals.
- **`set()` not `{}`** for an empty refusal set — `{}` is a dict and `dict |= set` raises.
- **API 529 / an agent that dies MID-process** leaves UNVALIDATED partial edits in its file. PRESERVE
  the diff (`/tmp`), REVERT the file to clean, and re-dispatch when the API is stable — never build the
  next step on a half-applied edit.
- **Bring new parent-level test files by COPYING from the clone**, then bump submodule pointers
  yourself — do NOT merge the clone's parent commit (its submodule pointers reference the clone's
  local SHAs).
- **Main owns the session-handoff notes (`docs/notes/`) + the memory system** — discard agents' edits to them.
- Per merge: no conflict markers, `py_compile`, targeted codegen smoke, confirm only-expected-files.
- **Agents that end mid-turn without a complete report** (the heavy-iteration "d2ee class") leave
  work UNCOMMITTED in their clone. Inspect the clone's working tree, validate yourself, commit for
  reproducibility, THEN merge — don't trust a truncated report.

---

## 6. Oracle / reference gotchas

- **Pinocchio's reduced model OMITS mimic bodies**, so its column/output dims differ from GRiD's
  complete (NB-wide) outputs (e.g. f_ext_gradient: pin gives nv×6·(NB−1), GRiD/RBDReference give
  nv×6·NB). For mimic robots, **skip the pinocchio cross-check and treat RBDReference as
  authoritative** (CUDA matches it exactly). The RBDReference numpy ref IS mimic-aware.
- **The RBDReference numpy suite has ~38 PRE-EXISTING failures** (h1_2 minv, plant-floating,
  floating-quaternion d2tau, rk4 floating) — pinocchio-alignment gaps, not your regression. Always
  diff against a fresh main baseline, don't assume green.
- Per-robot float32 conditioning floors are real (e.g. g1 fd: `|Minv|≈3.2e3` round-off ⇒ ~0.2
  absolute residual at a static sample where the float64 ref cancels to ~0). Gate via the per-robot
  tolerance bucket, NEVER loosen a global tolerance. Confirm it's conditioning (high-energy samples
  agree to ~1e-6 RELATIVE) not a structural bug (which is O(magnitude)).
- **The RBDReference numpy oracle can be PATHOLOGICALLY SLOW for big mimic robots — it looks like a
  hang, not a bug.** `crba`/`minv`/`fd` rebuild a fresh `sympy.lambdify` of each joint's transform
  PER BODY PER CALL (`URDFParser.Joint.get_transformation_matrix_function`), and `fd_grad_at`
  finite-differences the whole chain ~2·nv × {euler,midpoint,rk3,rk4} × samples — so h1_2 triggered
  ~1e4–1e5 lambdify builds and the reference took >25 min (SIGABRT'd mid-`lambdify`). FIX: memoize the
  pure lambdify getters (per-instance `_lambdify_cache`; the mimic multiplier is applied to numeric q
  BEFORE the call, so the lambda is constant) → 25 min → **0.16 s**, value-identical. Lesson: a
  "hanging" big-robot equivalence test is often the slow PYTHON oracle, not the CUDA side — `faulthandler`
  the stack first (see §7). RBDReference already had the pattern (`_spatial_xmat_*_func_cache`); finish
  it (backlog PS3) and watch for the SAME trap in any per-call pure-sympy rebuild.
- **Mimic reduction commutes — the fold IS exact (corrected via PS4).** URDF `<mimic>` is ALWAYS linear
  (`q_m = mult·q_t + offset`), so the coupling Jacobian **G is CONSTANT**. Therefore reduction commutes with
  BOTH inversion and differentiation: the existing fold path computes `minv = inv(GᵀMG)` (the correct reduced
  inverse, NOT `Gᵀ M_full⁻¹ G`) and the reduced GRADIENTS are likewise exact (validated to ~1e-13 vs both a
  native-reduced-RNEA finite-difference and the numpy oracle on fr3). So the earlier "reduction⊥inversion don't
  commute" worry was WRONG for linear mimic. **Pinocchio 3.9 native mimic** (`pin.transformJointIntoMimic` —
  NOT `buildReducedModel`, which *locks* DoF instead of coupling) gives an INDEPENDENT reduced-space oracle,
  but pin 3.9 only supports `crba`/`rnea`/`generalizedGravity` on a mimic model — `computeMinverse`/`aba`/
  `compute{RNEA,ABA}Derivatives` RAISE "does not support Joint Mimic". So native mimic = a clean independent
  oracle for **crba/minv only**; gradients/2nd-order stay on the (provably-exact) fold. (RBDReference
  `pinocchio_backend.py` now routes mimic minv/crba through the native model; PS4 commit `c9883da`.)
- **FD-of-Jacobian oracles near the Lie-group identity: a *bigger* step is better, not smaller.** When you
  finite-difference a Lie-group derivative (`d2Integrate` = ∂/∂v of `dIntegrate`) and validate at `v_dt→0`,
  a "precise" tiny step (`h=1e-6`) is WORSE: the perturbed increments land in the ill-conditioned small-angle
  regime of the *exact* closed forms (`(1-cos θ)/θ²`, `(θ-sin θ)/θ³`, the SE(3) Q-block — same cancellation the
  `_se3_Q_block` `θ<1e-4` Taylor guard exists for), so `1-cos(1e-6)≈5e-13` carries ~1e-4 relative error and the
  derivative is wrong at the 5th digit. A **4th-order central stencil** (`(8(f(h)-f(-h)) - (f(2h)-f(-2h)))/(12h)`)
  with `h≈1e-3` (≈ `eps**(1/5)`, the roundoff/truncation optimum) clears the cliff AND minimizes error → ~1e-8.
  Rule: pick the FD step to dodge the conditioning cliff of the function you're differencing, not to be
  "small." (RBDReference `d2Integrate`, default `fd_step=1e-3`.)
- **Anchor an FD oracle with a closed form somewhere, or the test is tautological.** `d2Integrate`(FD-of-our-
  `dIntegrate`) vs `pin.d2Integrate`(FD-of-`pin.dIntegrate`) only re-confirms `dIntegrate≈pin.dIntegrate` (already
  known) — it can't catch a conceptually-wrong second-order object. Add an independent closed-form anchor at a
  special point: at `v_dt=0` the leading-order SE(3) expansions give exact block structure — `∂J_r^SE3/∂v` has
  `-½[e_k]_x` in the top-right (ρ-dir) and the two diagonal blocks (φ-dir); `∂Ad(exp(-v))/∂v` is the same with
  factor `-1`. Those pin the signs and the ½-vs-1 factor with zero dependence on pin or on our own FD.
- **The pinocchio adapter returns VIEWS into reused `self.data` buffers.** Any FD loop that calls
  `forward_dynamics_gradient` / `integrator_gradient` / similar repeatedly MUST `np.array(..., copy=True)` each
  result — successive calls alias the same `pin.Data` storage and silently overwrite your stencil's earlier
  evaluations. The tell: a derivative that comes out *constant across genuinely-different configurations* (a
  phantom "connection term" ≈ a fixed value like 9.81 was chased for several iterations before this was the cause).
- **A finite-difference "Hessian" of a vector-valued gradient is NOT (a,b)-symmetric on a Lie group.** For a
  free-flyer, `dIntegrate(ARG0)` (the q-side Jacobian) is q-INDEPENDENT, so the q-perturbation row of
  `∂(plant gradient)/∂z` is exactly 0 while the qd-perturbation row carries the whole cross term. Fill the
  second-order tensor **un-symmetrized** (do NOT average `H[o,a,b]` with `H[o,b,a]`); the FD-of-pin ground truth
  is itself asymmetric. (Only the genuinely-symmetric fixed-base case lets you get away with symmetrizing.)
- **Mind the axis order when an assembly helper and its consumer disagree.** `_d2qdd_tangent` returns
  `[out, column, perturb]` (b before a); `plant_step_hessian` needs `[out, perturb, column]` → `transpose(0,2,1)`.
  Invisible on a fixed base (D2qdd is a true Hessian → (a,b)-symmetric, transpose is a no-op) but **load-bearing**
  on the floating q-q block, which is genuinely asymmetric. When the symmetric case hides a transpose bug, the
  asymmetric (floating / off-diagonal) case is where it bites — test there.
- **Floating-base world-position trap: reuse the CoM/FK path, don't re-derive R,p from the spatial 6×6.**
  Reconstructing a body's world position by inverting the *spatial* `get_Xmat_Func_by_id` transform gave a wrong
  (≈2× on one term) floating-base potential energy. For any quantity that must match a CoM/PE oracle (PE
  regressor, etc.), share the **homogeneous, mimic-aware `_world_transforms`** the CoM path already uses rather
  than rebuilding (R,p) from the spatial transform.
- **rpy pose-gradient gimbal lock is a recurring MULTI-TARGET hazard.** A test that sweeps ALL leaf EEs over ALL
  samples (vs one curated leaf) WILL eventually hit pitch=±π/2 and blow up the `[xyz;rpy]` Jacobian's `E⁻¹` on
  BOTH the analytic oracle and pin-FD. Guard with a pitch-band skip; the pose position + rotation matrix stay
  valid and should still be checked. (Codegen should prefer a quaternion / rotation-matrix pose output, or
  document the rpy limitation.) Also: `pin.dccrba(model,data,q,v)` is the exact analytic `Adot` oracle (= ∂A/∂t,
  NOT the ∂A/∂q tensor — they differ; ∂A/∂q contracts to Adot over the DOF axis and to dh_dq over the column axis).
- **MuJoCo/mjx free-joint convention: ACCELERATION is not a frame rotation (cost us a wrong gradient model).**
  Converting GRiD↔MuJoCo for a floating base, the velocity is a simple root-block rotation `G=blockdiag(R,I)`
  (mjx base-linear vel is GLOBAL `ṗ=R·v_local`), BUT acceleration carries an extra `ω×v` term:
  `a_mjx_lin = R(a_pin_lin + ω×v_local)`. Skipping it matches gravity + the `M·a` inertial term but is O(1) wrong
  on the **Coriolis** term — invisible to FD-self-consistency (which differentiates your *own* value def), caught
  ONLY by cross-checking real MuJoCo (`mj_inverse`/`mj_fullM`/`mj_forward`; pip-installable, load a matched
  hand-MJCF + URDF for the SAME tiny model → machine-precision diff). Lesson: when matching an EXTERNAL convention,
  an internal FD round-trip is necessary but NOT sufficient — cross-check the real external tool. MuJoCo's `d/dqpos`
  also holds qvel/qacc FIXED IN MJX FRAME → base-rotation gradient columns pick up Coriolis/inertial/`ω×v`
  couplings. Full derivation + validated oracle: `RBDReference/equivalents/mujoco_convention.{py,md}`.
- **mjx oracle is COMPLETE (2026-06-08) — mirror it, don't re-derive.** `mujoco_convention.py` now has
  every floating output transform, each FD/MuJoCo-validated (`tests/test_mujoco_convention.py`, 12 passing).
  Three recurring shapes cover almost everything: `base_rotate` (covector rows `G·`), `jacobian` (column
  reframe `J·G⁻¹`), `congruence` (`G·X·Gᵀ`). The `ω×v` trap recurs anywhere a quantity is "evaluated at
  qacc_mjx=0" or reads qd: `nonlinear_effects` (=`G·ID(q,qd,−ω×v)`, naive covector off by 32.7),
  `dccrba` dh/dq (needs `+A·_cross_cols(v_lin,−1)`, naive off by 23.6), the hdot/gradient families. The
  full convention map (formula + class + verified error per function) is the *Convention map* section of `docs/source/user_guide/concepts/mjx_convention.rst` (promoted 09-23 from the gitignored ledger).
- **Test the HOST-WRAPPER BATCH path, not just the single-timestep device fn (2026-06-08).** The
  floating nq-vs-nv matrix-buffer stride bug (Minv/M/dc_du/df_du host malloc+copy at nq² while the
  kernel writes nv²) corrupted only BATCHED floating (`init_gridData<T,B>`, B>1, slot k>0) — silent
  on fixed base (nq==nv) AND on batch=1. It survived because every CUDA equivalence test drove either
  the `*_device` functions or kernels with single-timestep buffers it owned, never the gridData `h_*`
  host-wrapper copy at B>1. New regression guard: `test/cuda_equivalents/test_cuda_batched_host_wrapper.py`
  (batched `grid::minv`/`grid::crba` host wrappers, every slot vs oracle, floating + fixed control).
  **Rule:** any new output buffer needs a batch>1 FLOATING host-wrapper equivalence test; a
  single-timestep or device-fn check cannot see a per-timestep stride bug.
- **EE-Hessian (and any coordinate-Hessian) validation trap (cost a cycle, 2026-06-08).** GRiD's analytic
  `end_effector_pose_hessian` is the SYMMETRIC coordinate Hessian (2nd derivative of the scalar value along
  the retract), NOT `d/dξ[gradient]`. To FD-validate it, use the symmetric 2nd central-difference of the
  VALUE along the retract — `d/dξ_mjx[gradient_mjx]` carries retract-connection curvature, is non-symmetric
  (asym≈17 on go2), and a symmetric analytic Hessian can never match it (you'll see ~asym/2 residual and
  chase a phantom bug). The mjx transform is a double column-reframe + a ½-symmetrized frame correction.
- **`RBDReference.inverse_dynamics_gradient` floating-root `da_dq` term (FIXED 2026-06-08, f22b391).**
  `inverse_dynamics_gradient_fpass_dq` indexed the BODY axis with a floating-base velocity-DOF index
  (`da_dq[:,c,ii]`, ii∈0..5) — crashed on NB≤6 models and only avoided it on NB≥7 (e.g. go2) because the
  floating root's own `dv_dq` is identically zero so the term was structurally a no-op. Fixed: the floating
  root contributes nothing to that term (validated byte-identical on go2/other floating robots vs pin).
- **Spatial-vs-hom transform CONVENTION DRIFT for multi-DOF joints (FIXED 2026-08-02, spherical ee
  grad/hess arc).** `URDFParser.Joint` composed the multi-DOF (floating/planar/spherical) HOMOGENEOUS
  transform as `hom_free * origin` while the SPATIAL `Xmat_sp = X_free * X_origin` (Featherstone
  parent→child) corresponds to hom = `origin ∘ free` (pinocchio `M_placement * exp(q)`). Net effect: a
  mid-chain ball joint's hom ROTATED ABOUT ITS PARENT'S ORIGIN, not its own anchor — EE world POSITION
  diverged from pinocchio whenever the ball's `<origin xyz>` ≠ 0 while ROTATIONS matched exactly, and
  the whole DYNAMICS suite stayed green (it consumes only the spatial X). Detection recipe that caught
  it: FD the pose ON THE MANIFOLD (`integrate` retraction) against the geometric-Jacobian gradient —
  the position rows disagreed by a constant lever-arm RATIO (1.75×) with perfect angular rows, i.e.
  "right axis, wrong fixed point". Also beware `origin.Xmat_sp_hom_fixed`: it is a MIXED object
  (TRANSPOSED frame rotation E + forward translation), not a composable forward hom — build
  `[[E.T, p],[0,1]]` explicitly before composing. Lesson: any joint type whose hom and spatial
  transforms are built by separate code paths needs BOTH a dynamics-vs-pin AND a hom-FK-vs-pin gate;
  dynamics green proves nothing about the hom chain.

---

## 7. Test-infra gotchas

- **A runner's support-header include silently kills every test that compiles it from an
  isolated dir (2026-08-02, `grid_runner_select.cuh`).** The 07-28 split scaffold added an
  UNGUARDED `#include "grid_runner_select.cuh"` to `cuda_equivalence_runner.cu`; the flagship
  harness copies the selector next to its runner copy, but three OTHER tests (fext,
  continuous_joint, fd_du_output_spill) copy only the runner into a tmp build dir → quote-include
  searches the includer's dir (NOT cwd, NOT the source tree) → fatal missing-include → those
  tests were compile-dead for five days and nobody noticed because no FULL `-m cuda_equivalence`
  pass ran in the window (night scripts run benches; day gates ran targeted tests). Lessons:
  (1) when adding a support header to a shared runner, grep for EVERY test that copies that
  runner and give each the copy (or add `-I` to the source dir); (2) a suite that hasn't run
  END-TO-END since a change to shared test infra has an unbounded blind spot — after touching
  shared runners/conftest, run the full marker suite once, not just the neighbor test.

- **NUM_JOINTS-framed dumps of NUM_VEL-strided buffers read unwritten memory on floating robots
  — and pass while fresh allocations happen to be zero (2026-08-02, fd_du go2 flake).** The
  monolith runner's FIXED-base section printed id/fd gradients as `NUM_JOINTS^2` blocks with the
  qd half at offset `NJ*NJ`, over a buffer the kernels write `2*NV*NV`-strided. Fixed non-mimic
  robots (nq==nv) are exactly right; but `test_cuda_fd_du_output_spill` compiled the runner
  WITHOUT `-DGRID_CUDA_FLOATING_BASE=1` for its go2-floating case, so the floating header ran
  the fixed section: the "qd" block (offset 361 > written extent 324) read allocation tail —
  zeros on a fresh GPU (weeks of green), garbage under memory pressure (today's 63/361 flake,
  run-to-run NONdeterministic in BOTH arms). Diagnostics that localized it fast: (a) run each
  exe TWICE — uninit reads are run-to-run nonidentical, real rung divergence is deterministic;
  (b) look at the VALUES — denormals/1e8 garbage vs the reference's exact ±0.0 means uninit
  read, not arithmetic; (c) map flat mismatch indices to (row, col) — a clean "last rows only"
  pattern is a framing/stride bug, not math. Fixes: the test passes the floating define, and the
  fixed-path prints are now NV-framed (byte-identical for every robot that legitimately reaches
  them). The bug predated 07-20 — a bisect chasing "what broke it" was chasing memory-pressure
  weather; characterize the failure mode BEFORE bisecting.

- **Zero-only sample coverage hides input-LAYOUT bugs (2026-07-30, the floating q_qd_u shear).**
  The equivalence runner packed the floating `q_qd_u` buffer TIGHT (`nq + 2*nv`, stride 40) while
  every generated kernel unpacks canonical nq-wide slots (`s_qd = &buf[nq]`, `s_tau = &buf[2*nq]`,
  stride `3*nq`) — qd/u sheared one slot, ~100% wrong output on any energetic state. It survived
  for weeks because the floating suite's default sample set was `{zero}` (a shear of zeros is
  zeros), and fixed-base coincides (`nq == nv` → tight == slot layout). Lessons: (1) any harness
  that PACKS a multi-segment input buffer must be validated against a sample where EVERY segment
  is nonzero and distinct — zero/identity states satisfy any layout; (2) when a suite gates a
  whole base-mode to one sample "for time", the un-run samples are an ACTIVE blind spot — record
  it as debt (this one is now fixed: default floating set = zero + velocity_only + mixed_sign +
  floating_quat_mixed); (3) a kernel that is right on `zero` and ~100% wrong (not noise-wrong) on
  energetic states with error scaling by input magnitude is an input-layout/stride suspect BEFORE
  it is a math suspect — diff the harness's pack offsets against the kernel's unpack offsets first.

- **GPU is SHARED-OK for CORRECTNESS, ISOLATED-only for TIMING (orchestration rule).** Equivalence /
  Gate-A / thread-invariance / batch runs are correctness checks — run MANY concurrently (sized to
  cores + RAM; an nvcc compile peaks ~5 GB, so cap concurrency by free RAM, not just core count). Only
  **performance timing** (single-call µs sweeps, tier sweeps, A/B) must run one-at-a-time on a quiet GPU
  — contention skews the numbers, and that is the ONLY reason to serialize. So the right pattern for a
  feature run is: fan out file-isolated correctness agents in parallel (each does its own Gate-A +
  equivalence), and quarantine the perf sweep to its own isolated phase at the end. "No concurrent heavy
  GPU builds" applies to TIMING, not to correctness builds. See [[feedback_parallel_equivalence_testing]],
  [[feedback_safe_dev_and_timing_methodology]].
- A test must not pass `force_rebuild=True` to avoid a stale build (updated 2026-11-23). The wrapper cache is
  content-keyed in three places in `bindings/grid_rbd/_cache.py` and `_compile.py`: the stage-1 input key hashes
  the URDF bytes, the options, the arch, the package version, the wrapper template, the `grid_codegen` and
  `URDFParser` sources and the build identity (toolchain, GLASS content, env knobs); the content key hashes the
  generated `grid.cuh`, `wrapper.cu` and `wrapper_common.cuh` bytes with the compile flags and compiler; the
  per-unit object key hashes each unit's compile inputs. A codegen, option, flag or compiler change therefore
  rebuilds exactly the units it affects, and an unchanged build is a cache hit. `force_rebuild=True` adds nothing
  to that except a recompile of every nvcc unit and a replaced store entry: in the last release receipt
  `test_joint_dynamics` and `test_joint_dynamics_ffi` took 1,453 s each because of it. The robot name is not part
  of any key. It is a manifest label that is rebound to the current content key on every registration
  (`manifest_register`), so two registrations that share a name and differ in options load two different
  binaries. An earlier version of this entry said the opposite ("a test that validates a codegen emit must
  force_rebuild"); it was written 2026-06-11, when the key covered only the build inputs, and it is why the flag
  spread to 26 wrapper test sites, all removed on 2026-11-23. Keep `force_rebuild=True` only in a test whose
  subject is the forced rebuild itself (`test/test_unit_object_cache.py`, `test/test_consumer_dependencies.py`).
  A test that needs a real codegen and nvcc build regardless of the shared cache should pass an empty temporary
  `cache_dir`, as the `test_subset_build*` modules do.
- With `CPATH`, `C_INCLUDE_PATH` or `CPLUS_INCLUDE_PATH` set, wrapper registration builds a fresh
  library and every object in it. An unchanged directory name can select new bytes after a nested
  header edit, a symlink update or a new earlier search match. Use `build_plan` to see which variables
  triggered the rebuild. Name-only `get_robot` still loads the exact library last registered.
  The native test caches have separate rules.
- **VENDORED dependency content is a codegen INPUT — the cache key must track it (GLASS bump, 2026-06-18).**
  The CUDA-equivalence header cache (`test_cuda_executable_equivalence._header_cache_key`) hashed
  `_hash_tree(GRiDCodeGenerator, ".py")` but NOT the GLASS submodule commit — yet GLASS sources are vendored
  VERBATIM into every generated `grid.cuh` (`helpers/_lin_alg_helpers.py::_emit_glass_source_file`). So after
  a GLASS bump the cache would FALSELY HIT headers vendored from the OLD GLASS — a silent stale-codegen
  validation, the same family as the grid-rbd build-cache trap above. Fix: fold `_glass_commit()` into the
  cache-key payload (git HEAD of the GLASS submodule, with a hash-of-`src/base` fallback for exported trees).
  **General rule:** anything copied INTO generated output (vendored headers, baked tables, template files) is a
  codegen input; if the cache key only tracks the generator's own source, a dependency bump goes undetected.
  When in doubt after bumping a vendored dep, clear `.grid_build_cache/cuda` to force regeneration.
- **The `grid::grid::` per-tier macro trap.** `GRID_DEFAULT_RESOURCE_TIER` is `#define`d BARE (`TIER_SHARED`).
  Algos emitting INSIDE `namespace grid` (11 of 12) reference it bare; `_plant` emits its kernel +
  `*_DYNAMIC_SHARED_MEM_BYTES` OUTSIDE the namespace so it correctly qualifies `grid::GRID_DEFAULT_RESOURCE_TIER`
  (bare would not resolve there — NOT a uniformity wart, do not "fix" it). The trap: a `-D` tier override must
  MATCH the bare `#define` style — passing `-DGRID_DEFAULT_RESOURCE_TIER=grid::TIER_*` makes `_plant` expand to the
  illegal `grid::grid::TIER_*` and breaks EVERY per-tier build. Pass bare `-D...=TIER_*`. (Cost a per-tier build
  break this session; fixed in `baselines/grid/run.py`.)
- **The bench harness `timeGRiD_{batch,single}.cu` + `timeGRiD_common.h` are NOT subset-aware.** Only the
  SO/integrator measure block is `#if GRID_HAS_*`-gated; the 10 CORE measures (id/minv/fd/aba/crba/id_du/fd_du/
  ee_pose{,_gradient,_hessian}) — both their CALLS and their `measure_*` / `*_single_timing` DEFINITIONS — reference
  `grid::<algo>` unconditionally. So a `GRID_BENCH_ALGORITHM_LIST` subset build fails to link on every omitted core
  algo. Gating the CALLS is necessary but NOT sufficient (the DEFINITIONS in `timeGRiD_common.h` + the
  `_single_timing`/`_batch_timing` wrappers must also be `#if GRID_HAS_*`-wrapped — bench analogue of C1, still TODO).
  Gating CALLS only is timing-neutral for FULL builds (`#if 1`), a safe partial step. After any gating edit, verify a
  full build still TIMES all 10 core algos (a wrong macro name silently drops an algo from the sweep).
- **Single-CALL timing is OPT-IN / DEFAULT-OFF (`run.py --single-timing` / env `GRID_BENCH_SINGLE_TIMING=1`; B8,
  2026-06-12).** The bench builds TWO timing binaries per cell: `timeGRiD_single.cu` (single-call latency,
  `-rdc=true`) and `timeGRiD_batch.cu` (batch throughput, `-rdc=false`). The single binary NEEDS `-rdc=true` for its
  anti-LICM shim, but under `-rdc` nvcc does NOT inline `inverse_dynamics_inner_vaf` (140 regs) into the
  `__launch_bounds__(128)` kernels (fdsva_so / integrator(_with)_gradient / id-gradient), so ptxas FATALLY errors on
  BIG FLOATING robots (g1/h1_2): `Entry function <kernel> with max regcount of 128 calls <inner> with regcount of 140`.
  There is no way to satisfy that under `-rdc`, and the doomed compile still burns ~50 min/tier before giving up — an
  overnight g1-floating autotune ran 7+ hours. The BATCH binary (`-rdc=false` → inner inlined → no regcount error) is
  the ONLY thing the autotune MATRIX uses. So `compile_binaries(build_single=...)` defaults the single build OFF; the
  flag/env opt back in. When OFF, NO single TU is compiled + NO single run happens in BOTH the standard path AND the
  `--autotune-threads` path (`build_tier_binaries` passes `build_single=(mode=='single')`, so batch autotune never
  touches it), with no "single-call build failed" / "skipping single run" churn. `run_multi_version.py` threads
  `--single-timing` through too (so `run_a1b_*.sh` are default-OFF). Opt in only when you actually need single-call
  latency on small/fixed robots; never expect it to build on g1/h1_2 floating.
- **Two DISTINCT caches in the bench path — a subset request must be in BOTH or a stale full-set artifact is served.**
  `run.py generate_header` keys a `codegen_hash` cache (hashes the GCG `.py` tree, so codegen edits self-invalidate);
  it now ALSO includes `GRID_BENCH_ALGORITHM_LIST` (else a cached full-set header is reused and the subset silently
  ignored). The binary `runner_key` includes `header_hash` so it follows. SEPARATE from the bindings `grid-rbd`
  content-cache above (which is NOT codegen-keyed). Don't conflate them.
- **pytest-xdist needs deterministic collection.** Per-process randomness (a random default thread
  count) → "different tests collected between workers." Make defaults deterministic.
- The CUDA equivalence harness has graceful-skip idioms: `GRID_SKIP_IF_KERNEL_TOO_BIG` (smem cap)
  prints a parseable `SKIPPED` line the parser nulls. The timing parser overwrites with the LAST
  numeric `Single Call X` line and ignores non-numeric ones.
- **Static `__shared__` in a smoke-runner kernel is capped at 48 KB (0xC000) even on sm_120** — a
  `ptxas error: uses too much shared data` at COMPILE time, distinct from the launch-time *dynamic*
  smem opt-in cap (~99–101 KB). A large output band staged in static smem (e.g. a 2nv×3nv×3nv plant
  Hessian = 6174 floats ≈ 24 KB for nv=7, *plus* the fdsva_so scratch) blows past it. Fix in the
  smoke runner: pass the **global output pointer straight in as the device fn's output arg** (the fold
  scatters into it; no smem staging) and size the device fn's `s_temp` to the actual inner-pool need,
  not a round over-allocation. (The *generated* kernel stages its output in DYNAMIC smem under the
  ~99 KB cap, which is fine for small robots; big robots need the global workspace band — deferred.)
- **The plant smoke runner's `plant_step_kernel` / `plant_kernel` use big STATIC `__shared__` arrays
  (`s_dAB`, `s_D_qdd_stage`, `s_XImats`, `s_temp[4096]`…) and DO NOT compile for big robots** — g1
  (nv=29) overflows the 48 KB static cap (`ptxas: plant_step_kernel uses too much shared data
  0xe1d0`). This is pre-existing and independent of any one algorithm: `GRID_CUDA_PLANT_ROBOTS=g1`
  fails at *compile* on the sibling kernel before the kernel-under-test even builds. So **validate
  big-robot plant surfaces (e.g. `plant_step_hessian`) via the BINDINGS** (`grid_rbd`, a separate TU
  whose kernels are all dynamic-smem + `cudaFuncSetAttribute`), not the cuda_equivalents smoke runner.
  Making the smoke runner's plant kernels dynamic-smem (mirroring the hessian kernel, which already is)
  is the proper infra fix to unblock big-robot plant smoke — a separate, bounded task.
- **Force a spill tier on a SMALL robot to validate the spill *code path* without a big-robot compile.**
  `GRID_CUDA_TARGET_SHARED_MEM_BYTES=10000` makes `select_shared_tier_3way` pick the deep-spill tier
  even for iiwa14, so the equivalence test exercises the exact `d_workspace`-band / pool-aliasing kernel
  body (the one g1 would use) in a ~3-min iiwa14 compile instead of a ~17-min g1 build. Pair it with a
  codegen-only header regen of the big robot to confirm its per-tier smem macro fits the ~99 KB cap.
- **Plant kernels are NOT in `KERNEL_ATTR_MANIFEST`, so they get no automatic `cudaFuncSetAttribute`.**
  `init_grid_kernel_attrs` raises `MaxDynamicSharedMemorySize` only for the manifest's kernels; the
  plant kernels (`plant_step_gradient_kernel`, `plant_step_hessian_kernel`) aren't listed, so when a
  plant kernel's dynamic-smem arena exceeds the 48 KB default (the hessian's 18·nv³ `s_d2AB` band pushes
  iiwa14 to ~53 KB) the **binding launcher must call `cudaFuncSetAttribute(kernel<T,IT>, MaxDynamicSharedMemorySize, bytes)`
  itself per template instantiation**, or the launch fails with `cudaErrorInvalidValue` (the C-ABI rc=100+e).
  The gradient launcher dodges this only because its arena fits 48 KB. To size the launch, emit a
  `*_DYNAMIC_SHARED_MEM_BYTES<T>()` helper next to the kernel whose `t_count` mirrors the kernel arena
  exactly (extra_t_buffers + XI_size + inner pool); a wrong count silently under/over-allocates.
- **Binding a kernel templated on an enum some of whose values `static_assert` out: the C-ABI dispatch
  switch must NOT name the unsupported cases.** Even an unreached `case FN<RK4>(...)` *instantiates* the
  template and trips the device `static_assert` at compile time. Use a restricted dispatch macro
  (e.g. `GRID_RBD_IT_DISPATCH_HESSIAN` lists only EULER/SI-EULER) and return rc=3 for the rest.
- Parallel equivalence runs go through `test/run_split_suite.py` (RAM-aware compile pool in `test/compile_sched.py`); the old `run_parallel.sh` xdist wrapper was retired 2026-09-08.
  correctness-only and safe to run concurrent; the PERF sweep must run ISOLATED (no other GPU/CPU,
  it skews timing).
- **The editable `grid_rbd` install can point at a STALE sibling worktree.** `.venv` is under main
  but `pip install -e .` may have last run from another worktree (e.g. `GRiD-H-roadmap`), so a
  bare `import grid_rbd` silently loads OLD bindings — `AttributeError: 'RobotHandle' has no
  attribute 'inverse_dynamics_gradient'` for a method that exists in main. pytest under the repo tree
  passes (repo-relative `sys.path`) while a notebook/example fails. Confirm with
  `python -c "import grid_rbd, inspect; print(inspect.getfile(grid_rbd))"`; the editable `.pth`
  merely *appends*, so `sys.path.insert(0, '<main>/bindings')` (or `PYTHONPATH`) reliably overrides it
  for validation. The real fix is `pip install -e .` from the intended tree. (Sibling of the
  §0/B5 stale-compiled-binary class: always verify you imported the tree you think you did.)
- **A bare detached `pytest -n6` over the CUDA-equiv suite HANGS and NEVER notifies completion.** The
  xdist controller wedges (`Sl`, 0 %CPU) after its workers drain on a slow big-robot compile; workers
  vanish, no progress, no summary. Seen ≥2×. NOT OOM. `pytest-timeout`/`pytest-forked` are NOT
  installed. FIX: run validation as **sequential coreutils-`timeout`-bounded chunks**, verbose
  (`for cell: timeout <s> pytest -k $cell -n3 -v -rfE`): no long-lived controller to wedge, a hang is
  force-killed and the loop continues, `-v` captures each PASS incrementally even if a later chunk
  times out (EXIT 124 = timeout, NOT a failure — grep `FAILED` to confirm 0 real fails).
- **Distinguish "slow compile" from "hung" by process inspection, not the dot count.** Slow =
  `cicc`/`ptxas` at 99 %CPU (R) + staggered `nvcc` ages (youngest started recently) + load avg ≈ workers;
  the xdist controller being `Sl 0%` is NORMAL (it idles while workers compile). HUNG = zero
  `nvcc`/`cicc`/`ptxas`, GPU 0 %, controller `Sl 0%`, **log mtime frozen for many minutes**, workers gone.
- **`faulthandler` pinpoints WHERE a process is stuck.** Run `timeout --signal=ABRT <s> python -X
  faulthandler -m pytest ...`; on timeout the SIGABRT dumps the live Python stack — instantly tells you
  codegen-loop vs `subprocess.wait`(nvcc) vs the slow numpy reference (§6) vs `cudaDeviceSynchronize`.
  This is how the "h1_2 hang" was traced to sympy, not CUDA.
- **Big-robot (g1/h1_2) second-order kernels compile 20–40 min EACH** (`idsva_so`/`fdsva_so`/
  `ee_hessian`); a per-robot gate/sweep chunk of ~30 such cells at -n4 will EXIT 124 on a 60 min budget.
  Budget big-robot chunks generously, or isolate the slow 2nd-order algos into their own long-budget chunk.
  **It is COMPILATION, not code-generation, that is slow** — Python codegen emits the full `grid.cuh` in
  ~20 s (fast `ccode` string-printing); the 20–40 min is one `cicc` process (nvcc's NVVM/LLVM optimizer)
  at 99.9 %CPU, SINGLE-THREADED, on the enormous single-block fully-unrolled kernel (cicc's reg-alloc/
  sched/LICM scale superlinearly with function size; ptxas is a smaller tail). So: a "stuck" big-robot
  build = check `cicc` age (a single 60+ min cicc is the pathological threshold; 30–40 min is normal).
  For DEV iteration on big robots, trade compile-time via the sweep's `--split-compile` /
  `--ofast-compile {min,mid,max}` / `--ptxas-opt-level` knobs; a MEASURING sweep wants full opt.
- **Header cache key does NOT hash codegen source** (only schema/robot/nq/nv/urdf) → a comment-only or
  internal codegen change is cache-invisible. `rm -rf .grid_build_cache/cuda` to force a fresh emit when
  you NEED to test new codegen; conversely, a proven comment-only change reuses the cache validly (the
  compiled binary is identical) — no wipe needed.
- **A STRUCTURALLY ZERO reference makes a norm guard vacuous — and only an absolute floor is
  meaningful** (2026-08-03, fetch fd-gradient-q). The `norm_rtol` escape hatch computes
  `||diff|| / max(||expected||, 1e-12)`; when the reference matrix is identically zero that ratio
  explodes (observed `norm_rel = 9.9e8`) and the guard can NEVER bind, so the entrywise `atol` is
  the only thing holding the test. Fetch's fixed-base model carries a TRANSLATIONAL BASE DOF, so
  every zero-torque sample free-falls — `qdd = (0,0,-9.81,0...)`, no internal relative
  acceleration — and that is configuration-INDEPENDENT, making `dqdd/dq` structurally zero. The
  CUDA float32 residual (5.3e-4) was pure cancellation amplified by `||Minv||_inf ~9e2`
  (cond(M) ~2e4), and it drifted just past a 5e-4 floor. Diagnostics, in order: (1) `scale=2.1e-14`
  in the failure message already says the reference is zero — READ IT before assuming a numeric
  regression; (2) compare the quantity across ALL robots at the same sample (every other robot was
  O(40-250); fetch alone ~1e-12 — that isolation IS the finding); (3) finite-difference the
  oracle's OWN forward dynamics to prove the analytic zero is right, not a dropped term;
  (4) bound the float32 floor as `||Minv||_inf * eps32 * max|dID/dq|` and set `atol` just above it.
  Because `atol_eff = max(atol, rtol*scale)`, raising `atol` this way canNOT loosen the
  informative samples — anything with `scale >= atol/rtol` is still governed by `rtol`. Beware the
  mirror-image trap: a vacuously-zero comparison also PASSES vacuously, so a test that only ever
  sees a free-fall config validates nothing.

### 7.x SIGKILLing a running big-SO exe can WEDGE the NVIDIA driver — and the wedge is silent, sticky, and poisons every later leg (2026-08-09)

The 20260808 night queue: leg A1's `timeout` killed `per_algo_bench` mid-run while a
`solo_batch_f_ext_gradient*` exe (h2_plus, nv=81, ~31 GB device arena) was inside a
kernel/teardown. The exe became a ZOMBIE whose driver-side context cleanup never
completed: 31 GB stayed allocated, and from then on ANY process touching the driver
(`nvidia-smi`, the next leg's mjx/XLA init, even gnome-shell/VSCode's GPU process)
entered uninterruptible D-state. Symptoms to recognize:
- a timing leg with a **0-byte log for hours** (it's blocked in CUDA init, not slow);
- `gpu_guard`-style `nvidia-smi` probes reporting **0% util but ~full memory.used**
  right after a killed leg — that line IS the alarm; do not start the next leg on it;
- `nvidia-smi` itself hanging (D-state) — at that point `timeout`/`kill -9` cannot
  help (D-state ignores signals) and every further GPU probe adds another unkillable
  process. **Stop touching the GPU; only a reboot (user's call) clears it.**
Prevention: (1) don't wall-clock-kill timing legs in a dedicated window
(user rule, 2026-08-09 — one finished leg beats none); (2) if a leg must be stopped,
signal the PYTHON orchestrator with SIGINT/SIGTERM and give the exe time to exit its
sync + frees — never SIGKILL a process with tens of GB of live device allocations;
(3) inter-leg guards must VERIFY memory returned to baseline and FAIL LOUDLY instead
of proceeding (the A2 leg "passed" in 60 s on a card with 31 GB held — its numbers
are suspect, not bankable); (4) treat "util 0% + memory high + no owning process" as
a wedged-teardown signature, not as idle.

**ROOT CAUSE FOUND 2026-08-23 (second box freeze, NO kill involved): the
driver's LAZY vidmem free races the next launch.** With the timeout removed,
the same h2_plus f_ext autotune arm froze the box again — and the kernel log
shows the true first event: a NULL-pointer Oops in the NVIDIA open kernel
module's OWN kthread (`vidmem lazy fre`, nvidia_uvm `free_chunk` →
`uvm_pmm_gpu_process_lazy_free`) at 05:38:11, five seconds BEFORE the Xid
109/31 — those and the soft lockup are wreckage, not cause. Mechanism: exe #N
exits and its ~30 GB frees LAZILY in a background driver thread; the sweep
immediately launches exe #N+1 which allocates into the still-freeing memory —
serial processes, but DRIVER-INTERNAL concurrency — and 610.57.04 (open
kmod) races to the NULL deref. Only h2_plus triggers it: ~30 GB/invocation on
a 32 GB card × dozens of rapid autotune invocations. This also reframes
08-22's zombie (same teardown subsystem) and largely EXONERATES the GRiD
kernels (memcheck-clean arms stand; the Xid-31 "OOB write" was post-Oops).
- **FIX: the settle gate** (`gridrun.settle_gpu_before_launch`, wired into
  every bench exe launch path): before each launch, wait until memory.used is
  back at the process-start baseline (+1 GB margin, 120 s cap); refuse loudly
  on non-settle AND on a dirty-GPU process start (a fresh process must never
  adopt a wedged residue as baseline).
- **Audit rule:** any harness that launches GPU exes back-to-back needs the
  gate; "serial" at the process level is NOT serial in the driver.
- **System-level:** the NULL deref is an upstream driver bug (open kmod
  610.57.04) — a driver update / proprietary kmod may remove the race
  entirely; worth reporting upstream.

**RECURRED 2026-08-22 (campaign-1 night-1) — a PYTHON-LEVEL timeout is the same
SIGKILL.** `per_algo_bench._run_one` used `subprocess.run(timeout=900)`;
Python's `TimeoutExpired` path SIGKILLs the child. h2_plus's f_ext cell blew
the 900s default mid-op (~30 GB live) → zombie whose driver context cleanup
never completed → GPU 0% util with 29.9 GB held by a DEFUNCT pid for 9+ hours,
the whole night stalled silently behind it. New variant notes: `nvidia-smi`
stayed RESPONSIVE (softer than the full 2026-08-09 wedge) and the zombie was
UNREAPABLE even after its parents exited (kernel thread stuck in the driver
exit path) — reboot required all the same. FIX: per-exe timeout now defaults
0 = DISABLED (hang detection is output-progress, per the standing rule); a
positive timeout escalates SIGTERM → 120s grace → mark "hung" and LEAVE the
process. AUDIT RULE: grep every bench/orchestration harness for
`subprocess.run(...timeout=` / `communicate(timeout=` around GPU exes — each
is a latent SIGKILL of a process with live device allocations.

**CLOSED 2026-08-21 — h2_plus DE-QUARANTINED.** Root cause was the init-copy
async race fixed @660e626 (garbage q under concurrent load → wild indices →
OOB → Xid-31). Supervised repro at the fixed tree (fe55531, exes REBUILT —
the earlier sanitizer arms had run pre-fix binaries): 20× TWO concurrent plain
`solo_batch_f_ext_gradient.exe floating` (10 simultaneous + 10 staggered
starts, covering init-vs-init and init-vs-kernel interleavings) — every
iteration rc=0/rc=0, memory back to baseline, zero kernel-log events,
nvidia-smi responsive. f_ext_gradient_dq: solo clean at the fixed tree;
concurrent dq+fegrad is VRAM-INFEASIBLE at N=1024 on 32 GB (outputs are not
slot-clamped; the exe refuses with a clean cudaMalloc OOM exit(2) — run dq
arms SERIALLY, as the night scripts always did). h2_plus timing cells may
run again; the SIGKILL prevention rules above remain in force regardless
(they are about teardown, not this bug). Repro protocol + logs:
test/benchmarks/results/wedge_20260821/run_wedge_repro.sh. Verify Xid claims
via `journalctl -k` (dmesg is permission-blocked for this user — and beware
`cmd 2>/dev/null | tail` readability probes: the pipe eats the failure).

### 7.x Compile-RAM crash discipline for big-robot bench builds (salvaged from the 2026-07-23 one-off scripts before deletion)

Two desktop-crashing OOMs taught the g1-floating build schedule; the durable rules
(the dated `run_g1_*`/`probe_*` scripts that carried them are deleted — this entry
is their tombstone):
- `--ram-per-compile-gb` is only a PRE-ADMISSION check — it cannot throttle a
  compile that balloons after admission. **Both crashes came from trusting it.**
  The real guard is a hard cgroup cap applied by the caller
  (`systemd-run --user -p MemoryMax=...`), which lets the kernel kill a ballooning
  cicc instead of taking the desktop down.
- `run_multi_version --build-jobs 1` SKIPS the RAM-managed build phase entirely
  (that exact combination crashed the box at 01:59) — to serialize big compiles,
  drive `per_algo_bench --compile-jobs 1` directly instead.
- Schedule shape that works: non-SO algos parallel (small TUs), SO monsters
  strictly serial (24-36 GB each observed on g1-floating; worst non-SO single
  compile 17 GB), and no `set -e` in the night script so a late failure can't
  discard earlier banked exes (everything is content-cached and resumable).
- 2026-08-08 addendum: `GRID_ENABLE_MUJOCO_KERNELS=0` (pin-only) shrinks the same
  h2_plus SO-family compiles to ~1 min each — always build pin-only for timing
  cells; the mjx twins are what made these "monster" compiles.

---

### 7.x Error-message walk (2026-10-15, hardening batch B)
- `URDFParser` raises typed errors (`URDFParseError`, `UnsupportedJointTypeError`); `grid_codegen/cli.py`'s
  `validateRobot` None path is dead in practice. The CLI now catches those (and the collision-geometry and
  algorithm-name `ValueError`s) and prints a `[!Error]` line with the next action, exit code 1 as before.
- Binding messages that say "re-register" must name the call: `register_robot(name=..., urdf_path=..., force_rebuild=True)`.
  Several CPU tests match substrings ("predates", "re-register", "jax[cuda12]", the `k: recorded X != current Y` reason
  format); keep them inside any reworded text. `test/test_error_messages.py` pins the wording for every CPU-reachable path.
- The torch "no kernel image is available" failure has no grid_rbd raise site: it is torch's own error from the VJP
  contraction kernels. The only place to guide the user is the `_require_torch` hint and the docs.

### 7.y nvcc splits a -D value on commas (2026-10-15)
- `-DX=86,120` becomes `-DX=86 -D120` and nvcc fails with "macro names must be identifiers". Pass list-valued
  defines with another separator (`-DGRID_RBD_ARCHS=86:120`) and stringify in the template (`GRID_RBD_STRINGIFY`).

### 7.z47 Degenerate samples and a no-op sweep found by widening the matrix (2026-10-16)
- A zero-torque sample puts a floating-base robot in free fall, where the exact parameter gradient of the
  acceleration is identically zero and the comparison measures float32 forward-dynamics noise through the
  mass-matrix inverse. The parameter-gradient suite now drives every sample with u = ID(q, qd, qdd_sample),
  the integrator suite's approach, which removed the g1-only absolute floor as well.
- `test_cuda_fd_du_output_spill.py` set `GRID_NTHREADS`, which the equivalence runner never reads (it takes
  argv[1]), so its thread-count sweep had run every build at the default width. When a sweep is cheap to
  pass, check that the knob reaches the process.
- Widening a family to all nine robots is what exposed both, plus the mimic `s_vaf` overflow in 7.z46. A
  family validated on three robots is validated on three robots.

## 8. Process meta-lessons

- **The backlog drifts — verify "is this still open?" before dispatching.** This session found 5
  "open" items already done (C1-float, C3, mxS-ndim warning, mimic regressor-Y, FD param-grad). A
  cheap grep/check beats an agent redoing landed work.
- **Gate/overflow/"not-emitted" claims in WRAPPER COMMENTS and dated MEMORIES go stale as ladders/folds
  land — re-derive from code before trusting them.** The 2026-06-10 audit re-flagged ~6 items that were
  already resolved: "h1_2 integrator/idsva_so OOB" (the per-tier spill ladder now fits — verify by reading
  `*_t_count_per_tier` × `cuda_shared_mem_type_size_bytes` vs the 98KB cap, no nvcc needed); "mimic centroidal
  NOT emitted" (it IS — verify by calling `_normalize_codegen_algorithms("all")` and checking the algo set for
  a mimic robot like fr3/h1_2, + the validating runner); "prismatic `theta` undeclared" (the substitution was
  already in `_eepose_gradient_hessian.py`); "eePos/deePos rename pending" (grep finds only the clean current
  name). CHEAP CHECKS THAT SETTLE IT WITHOUT A BUILD: (a) instantiate `GRiDCodeGenerator(robot)` +
  `gen_add_constants_helpers()` and print per-tier arena bytes vs cap; (b) `_normalize_codegen_algorithms`
  to see what's actually emitted; (c) grep the validating smoke-runner/test for the robot. A wrapper comment
  that says "NOT emitted for mimic / returns rc=3" is describing the `#else` branch, NOT proof the `#ifdef`
  is off — confirm which branch a real mimic robot takes. When you find a stale comment, FIX IT in the same pass.
  Also: grep for the WRAPPING MACRO, not just the literal API — "smoke runners miss `cudaGetLastError`" was a false
  positive; every runner checks launches via the `gpuErrchkKernel()` macro (count `gpuErrchk` ≥ `<<<`, not `cudaGetLastError`).
- **A sharp deferral beats a wrong value path.** When a fix can't be made bit-exact, REVERT and
  document a precise resume hint (which tensor/cell/stride, what was ruled out) rather than ship
  silently-wrong numbers. Several "deferred" items came back and landed fast because the prior
  agent left a cell-level diagnosis.
- **Scope-discipline for big features:** land the smallest fully-validated slice FIRST (E2: frame
  Jacobian J solid before J̇/Λ; partial-but-green beats broad-but-unvalidated).
- **Docs + READMEs are part of "done" — propagate EVERY change to keep the project UNIFIED.** A code
  change (rename, new feature, convention shift, API tweak) that doesn't also update the user-facing
  docs + ALL relevant READMEs (top-level AND every submodule: RBDReference / URDFParser /
  GRiDCodeGenerator / python) + examples/notebooks leaves the project inconsistent. The verbose rename
  touched code but left `docs/source/**`, the `RBDReference/README.md` submodule README, and a `rnea.rst`
  page stale (audit A3). For any change: in the SAME pass update its doc page, the relevant main+submodule
  README(s), examples/notebooks, and do the cleanup (names/tokens/dead code/comments). After a rename/
  convention change, grep docs/READMEs/submodule-READMEs for the OLD names/values too — code-only greps
  miss them. Keep it consistent + clean + COMPACT.
- **Internal renames: prove safety with a before/after HEADER BYTE-DIFF.** Regen the same robots
  pre- and post-rename and diff the emitted `grid.cuh`. If every delta is a `//`-comment line, the
  emitted CUDA is functionally IDENTICAL (compiled-identical) → no equivalence re-run needed for those
  cells. Classify each token: **Tier-1** pure-Python identifiers (byte-identical output) / **Tier-2**
  abbreviations inside emitted COMMENT strings (`gen_add_func_doc`) (equiv-safe, comment-only diff) /
  **Tier-3** emitted SYMBOLS — struct fields/buffers (`d_eePos`, `d_did_du_dfext`), printf labels —
  which are the C-ABI surface referenced by bindings (`wrapper_template.cu`/`_handle.py`) + `printGRiD.cu`
  + example notebooks; renaming those is high-blast-radius and MUST be a single lockstep change across
  emit+bindings+printGRiD+examples with full re-validation (NEVER piecemeal). Before a blind substring
  replace, SENTINEL-PROTECT the Tier-3 emitted symbols so the rename can't corrupt the ABI.
- **`pkill -f '<pattern>'` can self-terminate the job** if `<pattern>` appears in your OWN command line
  (the script that runs the pkill). It silently kills the wrapper before the real work runs (empty log,
  exit 1). Kill by explicit PID (from `ps -C python`/`ps -o pid`), or use `TaskStop` for harness tasks —
  never a pattern that matches yourself.
- **Parallel doc/rename agents race on code STATE.** A docs agent that reads the codegen attr names
  *before* a sibling rename-agent commits will "correctly" leave a doc referencing the OLD names — which
  the rename then makes stale. After any parallel batch where one agent renames symbols another agent
  documents, the orchestrator must reconcile the docs against the post-rename state.
- **An agent that dies before committing still leaves its work in the shared tree.** Verify the diff and
  RE-RUN its validation yourself (don't trust its claimed numbers), then commit sole-committer,
  path-scoped. Background agents/jobs survive `/compact`; but a SILENT hang (e.g. wedged xdist, §7) never
  notifies — put a watchdog on every long job (poll for a done-marker / process-death / a timeout, and
  re-snapshot).
- **Keep the ON-DISK todo / backlog current as work lands — not just the ephemeral in-session list (USER
  PREFERENCE).** The harness TodoWrite list is per-session and disappears at `/compact`; the durable state
  lives in `docs/open-tasks/archive/session_progress_*.md` (live commit log) + the authoritative forward backlog
  (`backlog_*_post_features.md`) + the `feedback_*`/`project_*` memories + `MEMORY.md` pointers. Update
  these AS each slice commits (mark done, append the commit SHA, move/refresh outstanding items, supersede
  stale lists) so a fresh context can resume losslessly. When a doc goes stale (an item it lists is now
  done), fix it IN THE SAME PASS and add a "SUPERSEDED -> <new doc>" header rather than leaving two
  conflicting lists. Treat the on-disk todo/backlog as a first-class deliverable of every work session.
- **GPU sharing: PARALLEL for correctness, SERIAL only for performance timing (USER PREFERENCE; see §7).**
  Equivalence / Gate-A / thread-invariance / batch builds are correctness checks — fan them out
  concurrently (file-isolated agents, each doing its own Gate-A + equivalence), sized to cores + free RAM
  (an nvcc compile peaks ~5 GB). The ONLY thing that must run one-at-a-time on a quiet GPU is PERFORMANCE
  TIMING (single-call us sweeps, tier sweeps, A/B) — contention skews the numbers. So the default shape of
  a feature run is: many concurrent correctness agents (scope -> verify -> merge), then a quarantined
  isolated perf-timing phase at the end. "No concurrent heavy GPU builds" applies to TIMING, never to
  correctness. [[feedback_parallel_equivalence_testing]] [[feedback_safe_dev_and_timing_methodology]]

## 9. Lessons (2026-06-15 — runtime_transform + autonomous-run session)

- **Shared-helper scratch must be reserved in EVERY per-algo arena `t_count` (a SILENT OOB class).** When a SHARED device
  helper (e.g. `load_update_XImats_helpers`) writes a new block into `s_temp` (runtime_transform appended a 36·NB `Xfixed`
  block at offset 2·num_pos), growing the helper's OWN declared temp size is NOT enough — every algorithm's arena `t_count`
  (grid_codegen/_constants_arena.py (arena/tier section; moved in the 2026-08-27 monolith split), feeding `grid_shared_arena_bytes(t_count,…)`) must reserve it too, or the helper writes past
  the kernel's dynamic-shared allocation. NO compile error, and the functional test can pass on small data — only
  **`compute-sanitizer --tool memcheck`** catches the "Invalid __shared__ write … out of bounds". A purely-additive `+= reserve`
  per arena is safe when the block is consumed inside the helper (dead after). The M descriptor table kills this class via an
  auto-injected reservation region (`design_descriptor_table_spec.md`).
- **Don't trust a subagent's "done" — capture the verdict yourself** (recurred 3× this session). Codegen agents end their turn
  with "waiting for the Monitor event" while their OWN detached validation (nvcc + `/tmp/validate_*.py`) is still building, so
  they report nothing and commit nothing. After an agent returns: `git diff --stat`, `ps` for a detached `nvcc`/`validate_*`,
  wait on the PID, then RE-RUN the validation yourself — definitive gate = compute-sanitizer + a committed equivalence test.
  Memory `feedback_capture_subagent_verdict_yourself`. (Also: pass `isolation: worktree` so WIP isn't left on the main tree.)
- **Editing codegen invalidates the .so cache → every robot is a FRESH 28-57min rebuild.** The cache key hashes the
  GRiDCodeGenerator+URDFParser source (the J fix), so after any codegen commit ALL robots cache-miss. This paces GPU
  validation; keep it serial, prefer light robots (iiwa14/fr3) for correctness, reserve g1/h2_plus SO builds for when needed.
- **"Already built but unvalidated" is the dominant backlog state.** This session confirmed mimic, damping/friction,
  install-extras, runtime_inertia were ALL already implemented — the work was VALIDATION (run the test) + closing narrow gaps,
  not building. Always grep/run-the-test before authoring a "missing" feature.

### 7.x Cross-surface ABI drift: widen a kernel input on ONE binding surface, silently break the twins (2026-08-04)
The tool-welding feature widened the runtime-EE offset from a 3-float point to a 16-float
col-major SE(3) `X_tool` — kernel + numpy C-ABI were upgraded, but the parallel jax-FFI and
torch-op surfaces kept 3-float semantics. Result: jax sent `off.reshape(-1)[:3]` of the NEW
16-float layout = **R_tool column 0** (`[1,0,0]` — not the translation, which lives at
`[12..14]`), staged onto a shared device buffer whose other 13 entries held whatever the
numpy surface last wrote; torch handed a 3-element tensor's pointer straight to the kernel's
16-float parameter = device OOB read (and a process-killing abort mid-suite). Lessons:
- **An input-layout change must be swept across EVERY surface that packs it** (numpy C-ABI,
  jax FFI impl + handler-symbol attrs, torch op + TORCH_CHECK, and BOTH Python wrappers) —
  grep the buffer/parameter name repo-wide before calling the feature done.
- **The failure signature identifies the mechanism**: position diff bounded by `2|t|` with
  rotation diff EXACTLY zero = the offset was dropped (stale identity), not misapplied in the
  wrong frame. Frame bugs perturb rotation too.
- **Default-value tests cannot catch it**: with `X_tool = I`, writing `[1,0,0]` over the
  first 3 entries of an identity is a no-op — only a NON-default offset exposes the drift
  (same shape as the fixed-base-hides-floating-slot-padding class: the degenerate case
  coincides bit-exactly with the wrong layout).
- Shared per-.so staging buffers (`d_eepose_runtime_offset`) make the wrong path's output
  depend on the OTHER surface's last call → order-dependent test outcomes; suspect a shared
  buffer whenever a failure appears/disappears with test ordering.

### 7.x Worktree A/B arms fail SILENTLY three ways (2026-07-31, the night-2 prebuild)
Building an old-commit arm for an interleaved A/B via `git worktree` has three traps that
compose into a "clean" prebuild with ZERO binaries in one arm (rcA=0, no error lines):
1. **`git worktree add` does not populate submodules** → codegen dies on missing GLASS.
   Always `git -C $WT submodule update --init external/...` after creating one.
2. **Relative paths resolve against the WORKTREE root** in the worktree's harness (its
   `run.py` prepends its own repo root): a relative `--build-dir` bakes a relative
   `GRID_HEADER_FILE` into nvcc, which then can't find the header. Pass ABSOLUTE dirs.
3. **`per_algo_bench --compile-only` (pre-af27345) exited 0 on failed compiles** — the
   BUILD-phase philosophy ("failures surface in the measure phase") is wrong for A/B
   prebuilds, where the measure phase would time a one-armed pair and produce
   plausible-looking garbage. Fixed at HEAD (af27345: nonzero exit + missing list), but
   OLD worktree arms keep the silent behavior forever → orchestration scripts must ALSO
   verify expected exe COUNTS per build dir and hard-abort the timing leg on a shortfall.
Detection heuristic: a build phase that "succeeds" suspiciously fast + an empty
`ls build_dir/*.exe`. The exe count is the ground truth, not the exit code.

### 7.y Post-emission transform passes: "must have matched" invariants break restricted profiles (2026-08-10)
A codegen pass that rewrites emitted text (e.g. the host-thread-clamp pass) needs a
drift tripwire — but `raise if rewrites == 0` is the WRONG invariant. Restricted
`algorithm_list` regens (the 13 aux equivalence tests, plant-only headers) legitimately
emit ZERO of the pattern, so the global invariant turned every narrow-profile test into
a hard failure while all full-profile gates stayed green. Correct postcondition is
per-site accounting: every matched site is either rewritten or CONSCIOUSLY skipped
(`rewritten + skipped == total`), and "pattern token present in the file but zero
launch lines matched" is the real drift signal. Corollary: gate transform passes on at
least one RESTRICTED-profile regen, not just full-profile byte-identity — the failure
mode lives exactly where the full-profile gate can't see. (Mapped from a dots-only
suite log via the `--collect-only` order-replay trick, §triage.)
Second escape from the SAME wave, same lesson inverted: an emission that only fires
on SOME robots (±inf limit defaults — only robots with unlimited slots) compiled on
the one robot the gate compiled (iiwa14, full limit tags → zero inf rows) and broke
everywhere else (`std::numeric_limits` with no `<limits>` in grid.cuh). Text-grep
gates don't catch uncompilable spellings; compile gates must cover a robot that
actually EMITS the new lines. grid.cuh deliberately has C-header includes only —
prefer `INFINITY`/math.h forms over `std::` in emitted code.
Third escape, same family: emitting a CALL to a new `glass::` primitive without
adding its source file to the `_lin_alg_helpers.py` vendoring list — the name
resolves in the GLASS checkout but not in the emitted, self-contained grid.cuh.
Any new glass:: reference in an emitter needs (a) the vendor-list entry (ordered
after its dependencies) and (b) a compile gate on a header that emits the call.

### 7.y2 Copy-on-streams[0] + launch-on-default-stream = input race under NONBLOCKING streams (2026-08-11)
Root cause of the ps5 ordering-dependent failure (fr3 dccrba: module-run fails
1.33 / solo passes / EVERY sanitizer passes with 0 findings). Every generated
host wrapper does `cudaMemcpyAsync(d_q, h_q, ..., streams[0])` then launches the
kernel on the DEFAULT stream — an ordering that is only safe via legacy
default-stream implicit sync, which `cudaStreamNonBlocking` (in init_grid since
the original codebase) explicitly disables. The race hid for years because:
(a) large pageable copies take the driver's synchronous path, (b) a process's
FIRST launch is slow (module load) so the copy wins, (c) all sanitizers
serialize. A WARM process making the FIRST call on a SECOND robot's handle with
a TINY copy (144 B) loses the race deterministically → kernel computes a
structurally-valid answer for a GARBAGE q. Diagnostic signature that finally
cracked it: wrong values that are (1) no rearrangement/permutation of the
correct tensor, (2) zero exactly in q-independent slices, (3) "cured" by every
sanitizer, (4) dependent on prior in-process GPU activity. Fix: create streams
with `cudaStreamDefault` (blocking) — one emitter line; the whole
copy->launch->copy pattern then inherits legacy ordering. ⚠Bench numbers are
not silently comparable across this change (stricter sync). ⚠Suspected same
mechanism behind the h2_plus f_ext Xid-31 OOB-write wedge under concurrent
load (garbage inputs -> wild indices); the supervised 2-process repro is the
confirmation experiment. Rule: any async producer op must share a stream (or
an event) with its consumer — grep new wrappers for `<<<` launches whose
inputs were last touched on a different stream.

### 7.z Bindings .so cache poisoning: disk-hash key, loaded-module emission (2026-08-11)
`register_robot` keys the compile cache by hashing the ON-DISK `grid_codegen/`
tree (`_cache.py`), but the code it compiles is emitted by the ALREADY-IMPORTED
modules. A long-running pytest session (15h equivalence pass) imported codegen at
00:13; a codegen commit landed at 12:38; wrapper tests registering robots after
that wrote store entries whose KEY says post-commit but whose CONTENT is
pre-commit emission. A later "verification" run at the new tip then cache-hits a
poisoned entry and proves nothing — detectable only because an 11.7s wall time
was too fast to contain the expected rebuild. Rules: (a) treat a suspiciously
fast post-codegen-change wrapper run as a cache hit to INVESTIGATE, not a pass
(wall-clock is the tell, same spirit as §7.x's exe-count rule); (b) after
committing codegen changes while any long pytest session is alive, purge store
entries newer than the commit (`stat -c %Y` vs `git show -s --format=%ct`).
Root fix (backlogged): key the cache on the EMITTED bytes (generate first,
hash the generated header + template + flags) — content-addressed emission is
immune to the loaded-vs-disk skew by construction.

---

*Companion: `docs/design_history/idsva_so_inner_refactor_notes.md` (SO internals + resume hints).*

### 7.z2 Lie-chart second derivatives: the dN(0) chart-slope term is easy to drop (2026-08-11)

Building the tangent-space Newton hessian of a manifold cost
`g(delta) = cost(integrate(q, delta))` by chain-ruling through
`e(delta) = difference(q_des, integrate(q, delta))`:
the FIRST derivative at delta=0 is just `J_diff = dIntegrate(q_des, e, 'v')^-1`
(the chart factor `N(delta) = dIntegrate(q, delta, 'v')` is identity at 0), so
any gradient FD gate passes. But the SECOND derivative differentiates BOTH
factors of `de/ddelta = M(e)^-1 N(delta)`: the `-J (dM) J` term through e AND
`J^T`-composed `dN(0)` — and `dN(0) != 0` even though `N(0) = I` (it is the
right-Jacobian slope, `dJ_r/dphi_k|_0 = -1/2 skew(e_k)`; in RBDReference,
`d2Integrate(q, 0, 'v', 'v')`). Dropping it produced a hessian wrong by O(1)
(max err 1.48 on go2) while the gradient was FD-perfect.
Rules: (a) a gradient-level FD gate proves NOTHING about a chart hessian —
gate the hessian against 4-point second-order VALUE differences taken in the
SAME chart (perturb delta at the evaluation point, never FD the gradient
across charts); (b) any identity of the form `M(e(delta)) J(delta) = I` you
derived at a point should be re-checked away from that point before
differentiating it — here the correct identity is `M J = N(delta)`.
Landed use: `quadratic_state_cost_tangent` (RBDReference/_plant.py), gates in
tests/test_tangent_state_cost.py. The CUDA ASK3 preset must carry both terms.

### 7.z3 FFI "kernel launch failed" masks THREE distinct causes (2026-09-05, h1_2 autotune)

The jax/torch FFI handlers report every post-launch `cudaGetLastError() != cudaSuccess`
as `"<name>_kernel launch failed"` — but that sticky error can be (a) a real launch-config
error, (b) an error from the handler's OWN pre-launch async memcpys, or (c) **launch-time
`cudaErrorMemoryAllocation`**: the runtime could not allocate the kernel's local-memory
pool because VRAM was exhausted. Cause (c) was the h1_2 story: XLA preallocates 75% of
VRAM at backend init, and `test/conftest.py`'s `XLA_PYTHON_CLIENT_PREALLOCATE=false`
guard only covers pytest — every STANDALONE driver ran unguarded, so heavy kernels
(fd/minv/fdgrad on a 46-joint humanoid) failed at launch while light ones (id) passed,
mimicking a per-kernel smem bug. Now guarded at the top of
`test/benchmarks/baselines/grid/timeGRiD_bindings.py` (imported by the drivers before jax).

Triage recipe for FFI "launch failed":
1. Run the SAME call on the numpy/pybind surface in the SAME process — it goes through the
   generated host wrapper with `gpuErrchk` file:line + rc=100+cudaError, naming the real
   error (rc=102 = memory allocation). Fastest isolator.
2. If pybind passes standalone but fails alongside jax → VRAM pressure (prealloc class).
3. If ALL surfaces fail at 32 threads → check `<ALGO>_DYNAMIC_SHARED_MEM_BYTES` in the
   generated header vs `sharedMemPerBlockOptin` (99KB on sm_120). h1_2's
   IDSVA_SO_BODY_FRAME bakes 782,584 floats ≈ 3.0MB at EVERY tier — unlaunchable on any
   GPU, the legitimate hardware-limit skip class (real fix = SO memory wave-2).

### 7.z4 Inline-function statics in grid.cuh UNIFY across dlopened robot .so's (2026-09-09, device-pool)

**Symptom.** Two robots in one process; the second robot's `grid_rbd_init()`
fails with `GPUassert: out of memory` on a GPU with tens of GB free — and the
assert's `__FILE__` cites the FIRST robot's generated header path.

**Cause.** A `__host__ inline` function in grid.cuh holding a function-local
`static` (the device-pool state) compiles to a WEAK symbol with default
visibility in every robot `.so`. When a process dlopens a second robot, the
dynamic linker binds that weak symbol to the first `.so`'s copy — so robot
B's `init_gridData` carved from robot A's (already exhausted) slab and its
`grid_device_alloc` returned `cudaErrorMemoryAllocation`. Alone, each robot
is green; only multi-`.so` processes break, which is exactly the pattern the
per-module split suite never exercises — a probe/bench process caught it.

**Fix + rule.** Mark any state-carrying inline accessor emitted into grid.cuh
`__attribute__((visibility("hidden")))` (the local static's guard/storage
inherit the function's visibility, so each `.so` keeps its own copy). File-
scope `static` state in wrapper_template.cu is already internal-linkage and
safe. RULE: any NEW mutable state emitted into the HEADER must be either
hidden-visibility or moved into the wrapper TU; test it with a two-robot
one-process repro, not just single-robot suites.

### 7.z5 Singleton-buffer residue across surface handlers (2026-09-09, jax f_ext)

**Symptom.** A jax gradient/integrator result silently changes after an
earlier `f_ext=`-carrying value call in the same process — values stay
correct, only the f_ext-less consumers drift (repro measured 21.2 max).

**Cause.** Singleton device state (`g_data->d_f_ext`) written by handlers
that TAKE the input but read by handlers that DON'T. The C-ABI bodies reset
f_ext in their epilogue and torch has `grid_torch_f_ext_reset`; the
hand-written jax FFI section had NO reset anywhere — the classic risk of the
same contract hand-copied across three surfaces (found by the surface-gen
survey, not by any test: every suite exercised f_ext and gradients in
separate processes/fixtures).

**Fix + rule.** Every handler that WRITES a singleton input buffer resets it
after the kernel consumes it, stream-ordered (`cudaMemsetAsync` on the same
stream, sized to THIS call's batch — inductively clean because every writer
resets its own extent; `tool_fext` sizes kMaxBatch for its own known trap).
When auditing a new surface, grep for every `g_data->d_*` a launch passes
and check who zeroes it. Regression: test_iiwa14_f_ext.py::
test_jax_no_f_ext_residue_after_f_ext_call.

### 7.z6 TF32 matmul precision poisons jax jacobians of custom VJPs (2026-09-10, vjp_ops)

**Symptom.** `jax.jacobian`/`jacrev` of a custom_vjp op is off by a SMALL
RELATIVE amount (~2–5e-4: 0.013 on O(64) entries) vs the analytic gradient,
while (a) the analytic-gradient FFI itself is bit-equal to numpy and (b) an
EAGER per-one-hot `jax.vjp` of the same op is bit-exact. Deterministic —
same wrong floats every run — so it does not look like a race.

**Cause.** The backward's cotangent contraction was spelled as broadcast
matmul (`ct[..., None, :] @ G`). Under jacrev the backward runs vmapped, the
batched matmul lowers to an XLA gemm, and at jax's DEFAULT matmul precision
that gemm is TF32-eligible on this GPU (10-bit input mantissa). Eager and
`jax.default_matmul_precision("highest")` avoid the tensor-core path — that
asymmetry is the diagnostic signature.

**Fix + rule.** Spell framework-shared contractions as broadcast multiply +
`.sum(-2)` (lowers to exact fp32 multiply/reduce on jax AND torch; the old
einsum spelling was in this exact class, which is why the pre-collapse code
never hit it). RULE: in shared numeric code that must match analytic kernels
bitwise, do not introduce `@`/`matmul`/`bmm` on fp32 CUDA without either an
explicit highest-precision guarantee or an A/B under `jax.jacobian` (not
just eager `jax.vjp` — the failing kernel selection only appears vmapped).

### 7.z7 Derived-code transcription drops function-local decls (2026-09-10, gridData_device_bytes)

**Symptom.** `grid.cuh` fails to COMPILE (`identifier "MT_POS_SLOTS" is
undefined` inside `gridData_device_bytes`) — but only for multi-target
robots; every byte-identity baseline robot is clean.

**Cause.** `_derive_device_bytes_lines` transcribes each `cudaMalloc` SIZE
EXPRESSION from the init_gridData line list into the derived bytes function,
and copies structural lines (#if/needs_/}) — but silently DROPPED plain
statements, including the `const int MT_*_SLOTS = ...;` locals the MT malloc
sizes reference. The MT block is the only init site whose malloc size uses
function-locals instead of header constexprs, so no baseline covered it.

**Fix + rule.** The deriver now carries `const int` / `const size_t` decl
lines into the derived body. RULE for any derive-from-the-same-lines
generator: a transcribed expression's free identifiers must be resolvable in
the DERIVED context — carry local decls along (or raise on unknown
identifiers), and remember byte-identity gates only cover configurations the
baseline robots actually emit (Python-conditional blocks need their own
gate robot; here = a multi-target register).

### 7.z8 Mid-run COMMITS poison a receipted split run (2026-09-11)

**Symptom.** Every shard green, then the FINAL merge refuses:
`shards disagree on repo.commit_sha ... a merged receipt must come from ONE
commit/config`. Hours of proof stranded one step from a receipt.

**Cause.** Per-shard receipts record `repo.commit_sha` AT SHARD RUN TIME.
"My edit isn't in any shard's fingerprint" is NOT sufficient safety during a
receipted run — fingerprints gate staleness, but the merge separately pins
one commit across all fresh shards. A commit between shard N and shard N+1
splits the run across two SHAs (and an uncommitted edit is worse: the later
shards' receipts record dirty=true, which no future refresh can anchor on).

**Fix + rule.** RULE: from receipted-run launch to merged receipt, the repo
is FROZEN — no edits (fingerprint race), no commits (sha divergence). Draft
in the scratchpad; land after. Recovery is now mechanical: resume's
`load_prior_results` prunes clean rows whose shard receipt sha differs from
HEAD (they re-run at the current commit; test_resume_prunes_sha_divergent_
clean_rows is the referee) — the cost is re-running the divergent shards,
which is exactly why the rule exists.

### 7.z9 XLA-pool accumulation across sequential registrations in ONE process (2026-09-13)
A jax-surface process that registers robot A (XLA's allocator grows through
the sweep/tests), then registers a BIG robot B, can fail B's `grid_rbd_init`
with `GPUassert: out of memory` at the gridData arena cudaMalloc — XLA never
returns its grown pool. First hit: autotune_ffi `--base both` on h1_2 (fixed
sweep first, floating init OOM) — this was the REAL cause of the 08-28
"h1_2 n16 launch-fail", not a kernel/config misfit. Rule: one process per
base/robot for jax-surface sweeps (fresh process releases the pool);
torch/numpy surfaces are unaffected. Related: the test/conftest.py
`XLA_PYTHON_CLIENT_PREALLOCATE=false` opt-out REMAINS justified — re-triaged
2026-09-13: an 8-module monolithic wrapper run with prealloc=ON passes
(150/150) but peaks at 28.0 GiB of 32 — the historical SIGABRT ceiling —
so the full suite would still be at risk. The durable fix direction is the
jax-C-API slab + MEM_FRACTION integration (see _install_xla_device_pool).
LANDED 2026-09-13 (canonical-plan S5): conftest now sets
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.35` instead of the prealloc opt-out —
XLA's preallocating allocator stays ON but bounded at 11.2 GiB (of 32),
which with the slab carve keeps GRiD fed from inside the pool and leaves
torch the rest of the card. Validated same day on a live wrapper module
run; the first post-flip SPLIT_REFRESH re-executed the whole wrapper
domain under the new setting.

### 7.z10 Receipt verify must match CI's invocation — bare verify FAILs on pinned skips (2026-09-14)
`gpu-proof verify --receipt gpu-proof.json --policy test/gpu-proof-policy.yaml`
alone prints `FAIL: 141 marked test(s) were skipped` — those are the PINNED
baseline skips, not a regression. CI's job (.github/workflows/
verify-gpu-proof.yml) always adds `--expected-skips
test/gpu-proof-expected-skips.txt`; do the same locally, and compare local
green against CI's EXACT cpu-lane module list from that workflow before
pushing codegen-surface changes (the S1 launch-check helpers passed 297
crosscheck referees locally, then CI's `test_plant_launch_hygiene.py` —
absent from the crosscheck set — went red on the unrecognized helper names).

### 7.z11 Post-pass string rewrites vs recorded positions in generated code (2026-09-14, header fragments)
Two traps from slicing gen_all_code's emission into fragments:
1. `_apply_host_thread_clamp_pass` (and any whole-file post-pass) INSERTS
   lines, so character/line OFFSETS recorded during emission are dead on
   arrival — record boundaries as unique SENTINEL COMMENT LINES instead;
   comment lines ride through the pass untouched and are stripped after.
   (Also: the pass carries global state — an overload census, one injection
   anchor, a monotonically numbered clamp var — so applying it per-fragment
   does NOT compose to the whole-file result.)
2. Reconstructing the stripped file by CONCATENATING fragment texts leaks
   one newline per EMPTY fragment (adjacent sentinels); build the stripped
   text by FILTERING the sentinel lines from the original line list. Both
   were caught by the byte-gate (tools/byte_gate.py before/after via
   `git stash`) — run it on ANY emission-path change, even "observational"
   ones.

### 7.z12 Launch-config rows outlive the kernels they measured (2026-09-15, g1 idsva_so stale bake)
`grid_assets/launch_configs/<robot>/<gpu>.json` rows are MEASUREMENTS, and nothing
re-measures them when codegen changes what a row's symbol actually launches.
Two sub-classes, both found by the 2026-09-15 parked-list audit:
1. **Dispatch re-routing**: EXP-1 (@6ef48ff, 2026-06-17) re-routed g1-fixed
   `idsva_so` from the body-frame to the world-frame inner, but the config's
   `bases.fixed.idsva_so` row kept the body-era pick (shared/256/1220.9µs)
   through THREE later bakes — the host path launched the world inner ~22%
   off its optimum (lite/224/958µs) for three months. RULE: a commit that
   re-routes an algo's dispatch (or otherwise changes which kernel a config
   row times) must re-sweep or at least flag that row in the same arc.
2. **Sweep-era drift between redundant rows**: `grid::idsva_so` forwards to
   the routed frame family's host wrapper — the SAME kernel — so its row and
   the `idsva_so_<frame>` row measure one kernel twice, at whatever dates
   their sweeps ran. Rows carry NO per-row provenance, so a large alias-vs-
   frame µs gap (g1-floating 29%, go2-floating 50% at audit time) means one
   row is stale — but WHICH one needs a fresh sweep, not a CI referee
   (baxter's alias row was the FRESHER of its pair). Don't write cross-row
   consistency referees against this data; re-sweep the suspect cell.
Related receipt hygiene (same day): gpu-proof signing counts UNTRACKED files
as dirty (gitignored ones are fine) — the §7.z8 freeze includes CREATING new
files inside the repo; stage them in the session scratchpad until the receipt
lands. Recovery is cheap: drop the dirty shards' rows from the resume
ledger (`results.json`, keyed on "shard"), rm their receipts, and
`SPLIT_RESUME=<out>` re-runs only those shards and re-merges.
Workflow discipline that FOUND all this: archive planning docs with a verdict
block the moment an arc closes, and reconcile any parked item against
tree+git BEFORE scheduling it (9 of 19 "parked" items were already done) —
memory: feedback_plan_archive_and_audit_discipline.

### 7.z13 The cuda-carry covering-matrix proves LOGIC, not per-robot DATA (2026-09-15, rizon4 URDF)
SPLIT_REFRESH's cuda-carry soundness has three rungs: header-key replay
(per-shard, byte-precise), else the 6-row covering-matrix byte-neutrality
prover, else re-run. The matrix rows are SIX FIXED ROBOTS chosen to cover
Python-conditional emission families — so an edit to ONE robot's URDF
(grid_assets/robots/rizon4.urdf's healed <inertial>s) left all 6 rows
byte-identical and the fallback printed "PROVEN byte-neutral" while rizon4's
own emission changed; its carried shards kept attesting skips the tree no
longer produces. FIX (@ this commit): codegen_neutrality.changed_robot_assets
names robots whose assets differ vs the old receipt's sha, and plan_refresh
demotes carried cuda shards covering those robots BEFORE trusting the
fallback verdict (replay, when records exist, stays authoritative — a
comment-only URDF edit that replays byte-identical still carries). Gated by
test_split_partition.py::test_plan_refresh_asset_change_demotes_covering_shards.
General form: a covering proof only covers what its rows vary — data keyed
by an identifier outside the rows (robot, GPU, dtype) needs its own change
detector.

**7.z13 addendum (same day, leg 2 + two git gotchas):** the equivalence
fleet resolves vendored URDFs from the RBDReference SUBMODULE's
robot_assets/ (manifest resolver), NOT grid_assets/robots/ — the rizon4 fix
had to land in BOTH copies, and an ORACLE-side asset change is invisible
even to header-key replay (emitted headers never rotate) while it flips test
outcomes, so the asset gate demotes BEFORE replay and
changed_robot_assets() diffs the submodule between the old receipt's
recorded pin and the current submodule state. Git gotchas found doing it:
(1) `git ls-tree <sha> external` returns the TREE ENTRY itself — you need
the trailing slash (`external/`) to list the submodule commit entries;
this had made _submodule_pins_match vacuously True since it was written.
(2) gpu-proof receipts count UNTRACKED repo files as dirty (see §7.z12).

### 7.z14 Header-cache flavor collision: env knobs that change emission MUST be in the cache key (2026-09-16)
The equivalence harness's `_header_cache_key` folded in three env knobs
(TARGET_SHARED_MEM, SHARED_MEM_TYPE_SIZE, CODEGEN_PROFILE) but NOT
`GRID_ENABLE_MUJOCO_KERNELS` — and for a floating non-mimic robot that
toggle changes the emitted header wholesale (mjx twins). The pin-only and
with-mjx flavors therefore shared ONE cache entry: whichever context
generated first poisoned every later lookup of the other flavor. Latent
because both flavors PASS the pin tests (the with-mjx header is a
superset — correctness attestations stayed valid; compile time/perf
differ); EXPOSED when header-key replay records (seeded 2026-09-15)
failed to round-trip on an unchanged tree — 62/311 records "rotated",
all iiwa14-FLOATING flagship subsets, on BOTH the changed and unchanged
trees (the round-trip probe that separated "my change rotated it" from
"the record never round-tripped": run replay in a pre-change git
worktree; also note a worktree needs the external/ submodules symlinked
in). FIX: the env var joins the key payload. RULE: any env var that
changes gen_all_code's emission must be in the header cache key — when
adding such a knob, grep _header_cache_key. Diagnostic tip: a
direct-gen_all_code probe BYPASSES the harness cache — byte-identical
probes with rotating replay = suspect the cache layer, not codegen.

### 4.z Profile-first pays: the fdsva_so "FMA hotspot" was an LSU/coalescing bug fixed by a lane remap (2026-09-19)
The 4*n^3 `iL,Ljk->ijk` -Minv contraction in `fdsva_so_contract` was twice
"optimized" on the assumption it was FMA-bound (cuBLASDx gemm, coalesced-dot
primitive — both rejected). The first in-context Nsight Compute capture (ncu
unblocked by `NVreg_RestrictProfilingToAdminUsers=0`) said otherwise: on
g1-floating (n=35, lite tier) the loop was 67% of the kernel's warp-stall
samples with the FMA pipe 1.3% busy — stalls were MIO throttle + scoreboards,
global loads at 14 sectors/request. Root cause was NOT the buffer layout
(`[L][k][j]` is a fine GEMM B operand) but the LANE mapping: `k = ind % n`
was the fastest thread index, so each warp gathered `inner[j + k*n + L*n^2]`
at a stride of n floats. Making `j` the fastest lane index (one emitted
decode line) made the gather contiguous: g1 fdsva_so 18.2 ms -> 5.7 ms at
N=256 (3.2x), outputs BIT-IDENTICAL (same dot, same summation order, still
one writer per cell), iiwa14/go2 unchanged. Lessons:
- For a `parallel_loop("ind", ...)` that decodes `ind -> (i,j,k)`, the
  FASTEST-varying decoded index is the lane index: make it the index that is
  contiguous in the loop's dominant load, not whatever the output layout
  suggests. Loads outnumber stores n:1 in a contraction — coalesce the loads.
- Permuting which thread computes which cell is a free, provably
  output-identical transformation (verify with a raw-uint32 `array_equal`
  before/after through the numpy handle — cheap and stronger than tolerance).
- How to read a GRiD kernel profile: `ncu --set full --import-source yes` on a
  `-lineinfo` bench exe (`GRID_BENCH_EXTRA_NVCC_FLAGS=-lineinfo` +
  `--build-dir` in per_algo_bench), then `--page source --print-source
  cuda,sass --csv` and attribute EVERY SASS instruction to the nearest
  preceding algorithm-level source line (helpers like dot/gemm are inlined
  and would otherwise absorb the cost under their own line). Plain
  `--print-source cuda` carries no metrics. Pick the launch with
  `--launch-skip 800` = the first N=256 launch in the bench exe (100 iters x
  2 loops per N, N order 16,32,64,128,256,...).
- Small robots have a DIFFERENT profile: iiwa14 fdsva_so is I-cache-bound
  (`no_instruction` 42% of stalls, ~485 KB of SASS) at 19% occupancy from
  168 regs — the contract loop is 3% there. Don't generalize one robot's
  hotspot to the family.

### 7.z15 Opt-in features in SUBSET builds: own your emission gate AND your smem constant (2026-09-19)
Two bug classes surfaced the moment `register_robot(contact_frames=[...])` met a
dynamics-only `algorithm_list`:
1. **Emission nested inside another feature's gate.** `gen_f_ext_contact` was
   called inside `if include_any_kinematics:` in gen_all_code, so a subset
   with no kinematics algorithm silently emitted NO contact section
   (`GRID_HAS_CONTACT_FRAMES` absent, `grid_rbd_num_contact_frames()==0`,
   and the numpy handle then failed a shape check with a misleading message).
   Hoisting it out exposed its real dependency — the value-form
   `load_update_XmatsHom_helpers`, which only the kinematics block emitted —
   so the contact block now emits that loader itself when the kinematics
   block did not (tracked by `_xmatshom_helpers_emitted`; full builds stay
   byte-identical because emission ORDER is unchanged).
2. **A constant TABLE gated on another feature.** The XmatsHom loader copies
   its homogeneous-transform block out of `d_XImats[baseXI_size + ind]`, and
   that block is appended to the XImats table only when
   `include_homogenous_transforms` is on — which gen_all_code derived from
   "any kinematics requested". A dynamics-only subset + contact_frames
   therefore compiled AND ran, reading d_XImats PAST THE TABLE: on go2 the
   last BFS joint's world transform came back NaN, and since the inner
   rotates EVERY body's (zero) wrench through its transform, 0*NaN put NaN in
   body 12 for every call. Only a live numeric run showed it (iiwa14 passed —
   a serial chain whose over-read happened to land on valid slack). Fix: the
   contact families now imply include_homogenous_transforms. Diagnostic that
   found it: a subset+end_effector_pose build was finite, so the missing piece
   was something kinematics EMITS, not the kernel. While there, the launchers
   also stopped sizing smem on `max(F_EXT_GRADIENT, EE_POSE)+4096` (constants
   of families a subset may not build): the contact family emits its OWN
   `F_EXT_CONTACT{,_RUNTIME}_DYNAMIC_SHARED_MEM_BYTES<T,TIER>()` (same shape
   as MULTI_TARGET_POSITION's). RULE: a launcher sizes on its own family's
   constant, and an opt-in feature declares EVERY table/helper it composes.
Nets that now catch both: `test/test_algo_profiles_closure.py` — every
requestable registry singleton's header must define every `*_inner` /
`load_update_*_helpers` it references (comments stripped; definitions matched
as `name(...) {` with any return type), plus a dynamics-only+contact_frames
subset case; and the hygiene test forces examples onto subset builds so a
subset regression shows up in an example run, not in a user's script.
Also from this audit round: `forward_dynamics` and
`forward_dynamics_parameter_gradient` had NO dependency rows in
_algo_profiles (bare singletons emitted nvcc-rejected headers), and
`canonicalize("dynamics-core")` rewrote the PROFILE key into `dynamics_core`
and missed it. The first fix (profiles first) then turned the ALGORITHM
`frame_jacobian` into the `frame-jacobian` PROFILE (which also pulls
frame_jacobian_dot + osc_inertia) and broke every spherical-arm kinematics
receipt cell. Rule now: exact spelling decides the ambiguous pair (hyphen =
profile, underscore = algorithm); other spellings resolve as an algorithm
first, then a profile. Both directions are pinned in the closure net.

### 6.z Floating-base q cotangents are a PULLBACK, not a pad; jax backward must carry f_ext (audit W01/W02/W03, 2026-09-19)
- **W01.** `_vjp_common.vjp_backward` tail-padded EVERY input cotangent from nv
  to nj — right for qd/qdd/u (transport pad slot), WRONG for `q`: the position
  buffer is `[pos(3), quat_xyzw(4), joints]`, so joints landed one slot early,
  the last joint's gradient was 0, and quaternion slots carried raw ω
  cotangents. No test compared a floating-base jax/torch q-gradient against
  finite differences (only tangent Jacobians vs the oracle), so it survived.
  Conventions were PROVED numerically before coding (`w01_convention_probe.py`
  pattern): the kernels' tangent is lin=LOCAL, ang=LOCAL (Pinocchio; ID alone
  cannot distinguish the linear frame — it is translation-invariant — the
  EE pose can), the kernels evaluate R(p/|p|) so the public function is
  `f∘normalize` on the ambient quaternion, and the exact pullback is
  `g_pos = R g_lin`, `g_quat = 2·[w g0−z g1+y g2, z g0+w g1−x g2,
  −y g0+x g1+w g2, −x g0−y g1−z g2]/|p|` (x,y,z,w = p/|p|), joints shifted
  by one — verified to 1e-10 against ambient central differences, radial
  direction a null direction. `_configuration_cotangent` does this; the
  driver takes the saved `q` (every jax/torch call site passes `q=q`).
  Torch `end_effector_pose` had NO autograd Function (q.grad None) — added.
  mjx twins (output_convention="mujoco"): chart = linear WORLD, angular
  LOCAL, quat wxyz (G = blockdiag(R, I) vs pin), and the twins do NOT
  renormalize (radial ambient FD component ≠ 0): the returned cotangent is
  the on-manifold pullback — test it on the TANGENTIAL projection.
- **W02.** The jax custom_vjp residuals omitted `f_ext` and the JAX gradient
  FFI handlers took no force buffer (they launched with whatever d_f_ext held
  = zeros): q/qd gradients under a nonzero wrench were the zero-force ones.
  Torch already threaded `ctx.f_ext`; the C-ABI rows already took f_ext.
  Fix = `_JAX_BUFFER_INPUTS` rows for both gradient handlers + residuals +
  bwd calls (+ explicit zero buffers on the sysID paths, zero force by design).
- **W03.** `_f_ext_or_zeros` only checked the last dim; the FFI copies
  `batch*6*NB` sized by the STATE batch → a (1, 6nb) force for batch 8 read
  past its buffer. Now broadcasts are materialized on the jax surface, other
  leading shapes rejected, and BOTH native boundaries (jax handler, torch
  `grid_torch_f_ext_apply`) check `f_ext.dim(0) == batch`.
- Nets: `test_floating_q_cotangent.py` (jax+torch, go2, unit AND non-unit
  quaternion, ID/FD/EE vs ambient FD) and `test_f_ext_backward_and_shapes.py`
  (force-conditioned grads vs FD, jit no-capture, jax==torch, shapes).
  RULE: a floating-base autodiff test must difference the PUBLIC function over
  the PUBLIC q; comparing two paths that share `_pad_tail` proves nothing.


### 7.z16 numpy path vs framework streams: drain before staging into shared g_data buffers (2026-09-20)
The 2026-09-19 receipt run turned `test_jax_f_ext_parity_vs_numpy` red with a
DENSE mismatch (numpy inverse dynamics computed against a zeroed `d_f_ext`).
Standalone it passes every time; under two concurrent codegen jobs 2/20 fail.
Cause: the jax/torch handlers enqueue H2D copies, the kernel and the trailing
`cudaMemsetAsync(d_f_ext, 0)` on THEIR (non-blocking) streams into the same
`g_data` buffers the numpy path stages synchronously on the legacy default
stream; a numpy call issued while a jax result was still un-materialized could
have its staged force zeroed before its launch. The receipt's Phase-A compile
pool delays XLA dispatch enough to open the window — the test suites never do.
Fix: `cudaDeviceSynchronize()` at `pack_q_qd_u` entry (the common staging point
of every numpy op incl. tool/contact/fk) and before runtime parameter-table
writes; net = `test_numpy_vs_async_framework_race.py` (interleaves un-materialized
jax calls with numpy calls 200x). Framework-vs-framework overlap (jax and torch
on different streams) is the same class and remains W04-B (context design).
RULE: a load-dependent, standalone-green receipt failure is a race until proven
otherwise — reproduce under CPU load (two codegen jobs), not by rerunning quietly.

### 7.z17 Two-stage cache: the stage-1 pointer must carry the FULL build identity (2026-09-22, audit W05/W06)
The bindings' `bykey/<input_key>` pointer returned the stored `.so` before the
content key (the one that knew about nvcc and GLASS) was ever recomputed, so
anything outside the caller's options — a toolkit upgrade, a dirty GLASS
checkout at the same commit, a generation-time env knob
(`GRID_CUDA_TARGET_SHARED_MEM_BYTES`, `GRID_NO_LICM_BARRIER`, …), an edit to
`_compile.py` — could hand back a stale artifact while the fast path looked
"warm". Fix (`_cache.build_identity`): one readable dict of every
artifact-shaping non-option input, folded into the stage-1 key AND persisted
beside each entry as `build_inputs.json`; a pointer is honoured only if that
record equals the current identity (missing record = miss; a rejected pointer
logs its reasons at INFO). GLASS is keyed by header CONTENT (top-level `*.cuh`
+ `src/**`), never by the submodule commit. A `_KEY_SCHEMA` number is part of
the identity: bump it whenever the key's input set changes — old pointers
become unreachable (selective rebuild), the content-keyed store is untouched,
and identical generated bytes still re-hit their `.so` without nvcc. RULES:
(1) an env var that `gen_all_code` reads joins `GENERATION_ENV_KNOBS` (mirror of
§7.z14 for the bindings cache); (2) anything nvcc consumes that is not in the
generated bytes joins the identity; (3) never validate a cache hit by
regenerating — record the identity at publish time and compare. W06 rode
along: `manifest_register` is an unlocked read-modify-write no more — an
advisory `flock` on `manifest.lock` serializes writers (the split driver's
compile pool registers robots concurrently; two writers loading the same
snapshot lost the first's binding). Test: `test/test_rbd_cache_identity.py`
(CPU-only, stubbed generate/compile halves counting their calls; every
identity input rotates the key; a tampered/missing record is rejected; 24
threads register without a lost update).

### 7.z18 Generated initializers must be library-safe: status-returning, rollback, publish-on-success (2026-09-22, HJCD ask)
`init_robotModel()` built the struct member by member with `gpuErrchk` around
every alloc/copy: default policy `cudaDeviceReset(); exit(code)` (kills an
embedding interpreter), and under `GRID_GPUERRCHK_NO_EXIT` the sticky slot
just recorded the error and the function CONTINUED — returning a partially
built struct whose earlier members leaked and whose later members were
garbage; `free_robotModel` then trusted a device struct that may never have
been completed. The fix is in the GENERATOR (`_topology_helpers.py` +
`_gpu_err.py`), one implementation, two spellings: every table initializer
emits `init_X_checked(T **out, const char **failed_op)` (null `*out` first,
checked `calloc`, guarded `cudaMalloc`+`cudaMemcpy` through the host-only
`GRID_CUDA_CALL`/`GRID_HOST_ALLOC` seams, release-on-failure, publish on
success), `init_robotModel_checked` composes them with a reverse-order
rollback (`release_robotModel_members`), `free_robotModel_checked` validates
device affinity (`cudaPointerGetAttributes`), treats nullptr as a no-op and a
failed copy-back as "touch nothing, report, documented leak"; the legacy
names are thin wrappers calling the checked function INTO A LOCAL and then
`grid_legacy_check(e, op, ...)`. RULES: (1) never pass `f(&op), op` in one
argument list — C++ argument evaluation order is unspecified and the op read
raced the call that set it (caught by the runner's message check);
(2) a new owned member of `robotModel<T>` joins `_robotModel_members()` and
NOTHING else — construction, rollback and destruction all iterate that list;
(3) the fault-injection runner (`test/cuda_equivalents/cuda_safe_init_runner.cu`)
is the proof: fail EVERY call index in the construction sequence and assert
error-returned / out-null / ledger `frees == successful mallocs`; a
sanitizer run on the success path is supplementary, not a substitute;
(4) `exit()` tests run in a subprocess, never inside pytest's process.

**7.z18 addendum (part 2: arena / streams / close, same day).** The batch
arena has ~80 allocation sites behind `#if`/`needs_*` gating, and `close_grid`
carried a HAND-WRITTEN free list that had already drifted (buffers with no
matching free). The checked constructor, its rollback and
`close_grid_checked` are now all DERIVED from the one `code_lines` list in
`gen_init_gridData` (`_checked_init_lines` / `_release_lines`), the way
`gridData_device_bytes` already was — RULE: never hand-write a second copy
of an emitted resource list; derive it. Three traps met on the way: (1) a
legacy wrapper `void f(){ e = f_checked<T>(&op); ... }` must be emitted
AFTER the checked template — an undeclared dependent template-id parses as
comparisons; (2) verbatim lines carried into the release body referenced
the constructor's `NUM_TIMESTEPS` template parameter — the release transform
keeps only structural lines (`#if`, `needs_`, braces) and frees, and a
dropped line that opens a block drops the block; (3) in the fault-injection
runner, resetting the ledger between a dry init and its dry close makes
every destroy look unmatched — clear only the injection index between a
paired acquire/release.

### 7.z19 Emitter refactors: gate on FULL headers under the runners' -std=c++11, and grep for QUALIFIED spellings (2026-09-23)
The constexpr-sizer change was gated on an ID-only header and a generic
`if constexpr (TIER ==` grep. Both missed the one chain that mattered: the
plant's `INTEGRATOR_HESSIAN_DYNAMIC_SHARED_MEM_BYTES` spells the tier symbols
`grid::TIER_SHARED` (it is emitted inside `grid_plant`), so the grep never saw
it, and no ID-only header emits the plant — 14 red receipt cells (3 shards),
every one a C++11 "constexpr function must contain exactly one return". RULES:
(1) an emitter change is gated by generating FULL all-profile headers for
iiwa14-fixed, go2-floating (+mjx twins) and fr3 (mimic) and compiling each with
`nvcc -std=c++11 -c` (~3 min total) — the equivalence runners are C++11;
(2) when sweeping emitted text, grep BOTH the bare and the namespace-qualified
spellings (`TIER_SHARED` and `grid::TIER_SHARED`); (3) the local gate ceiling is
g1 — h1_2/h2_plus SO compiles (20-30 min each) belong to the real receipt only;
(4) prefer the exact 14 red cells as the re-run set over a fleet-wide `-k`.
Mechanical-refactor traps met the same day: a non-greedy `\[(.*?)\]\)` regex
stops at the FIRST `])` — which sits INSIDE an emitted string
(`streams[0]));}`); scan with a quote-aware bracket walker instead; and fold
sites by asserting an exact shape match per site (skip + report the rest),
never by best-effort substitution. Byte gate before AND after (8 cells).

### 7.z20 `get_robot` must validate LOAD compatibility — the manifest is a bare name→key binding (2026-09-24)
`grid_rbd.get_robot("iiwa14")` on a cache whose entry predated the build-identity
record dlopen'ed an August `.so` and died with `undefined symbol:
grid_rbd_device_pool_bytes`. `register_robot` validated its stage-1 pointer
against the full identity (W05), but `get_robot` took the manifest binding at
face value. Fix: `_cache.load_incompat_reasons` checks the LOAD subset
(`LOAD_IDENTITY_KEYS` = key_schema, cuda_arch, wrapper_template, torch_abi,
jax_ffi) and `get_robot` raises `StaleRobotError` with the reasons + the rebuild
instruction; a missing sidecar is refused too. Provenance keys (nvcc, host_cxx,
GLASS content, compile flags, generation env) deliberately do NOT block a load —
a shipped cache must load on a box without the build toolchain. jax/torch
`get_robot` route through the numpy lookup and inherit the check. Test:
`test_rbd_cache_identity.py::test_get_robot_loads_a_registered_entry_and_refuses_an_incompatible_one`
(handle + arch stubbed; CPU-only). RULE: every reader of a persisted pointer
validates what the pointer implies before dereferencing it — a name binding
carries no proof of ABI compatibility.

### 7.z21 Header caches must key EVERY generation-time env knob from one list (2026-09-24)
The L2 A/B toggled `GRID_FDSVA_SO_MINV_TILE=1` between two per_algo_bench builds;
both came back untiled. The bench header cache keyed the codegen tree hash plus a
hand-picked `GRID_NO_LICM_BARRIER`, so the second build was served the first
build's header — the A/B was comparing a header to itself (the same trap the
runtime-param A/B hit in 2026-07). Three caches each hand-listed a different
subset: the bench (`baselines/grid/run.py`), the CUDA equivalence harness
(`cuda_harness._header_cache_key`) and the bindings store (`_cache.GENERATION_ENV_KNOBS`).
Fix: `grid_codegen/env_knobs.py` is the single list (`GENERATION_ENV_KNOBS`,
`generation_env()`), every cache folds it, and `test/test_generation_env_knobs.py`
asserts the list equals the `os.environ` reads in grid_codegen and that each cache
references it. RULES: (1) a new `os.environ.get("GRID_…")` in grid_codegen goes into
that list in the same commit (the test fails otherwise); (2) an A/B script asserts
the variant marker is present/absent in EACH built header before timing (l2_ab.py
does, which is how this was caught) — never trust a cache to honour a knob.

### 7.z22 Fusing barrier-separated stages: PROVE the write set disjoint per topology first (2026-09-24, L1a)
The world-frame idsva_so inner spent 68% of its stall samples on barriers because it
ran two block barriers per ancestor velocity column with 72 work items. Fusing all
pairs of a body column into one stage is only sound if no two pairs write the same
output cell. Rather than trusting the algebra, enumerate it: a 40-line Python model
of the loop nest (the emitter's own write list, the baked wf_parent/wf_body_v_start
tables) lists every (tensor, cell) each (j, t, k, r) tuple writes and reports cells
with writers from different pairs. On go2/g1 exactly one class appeared — the
symmetric `dM_dq` fill when `k == j` on a multi-column body — and the model also showed
the sequential last writer is always the tuple with `vel_j > vel_k`, so a guard making
it the sole writer reproduces the old values bit-for-bit (proved by the fdsva_so runner
at 32/256/max threads, float and double, then racecheck). RULES: (1) fuse only with a
per-topology write-set proof in the perf note; (2) reproduce the SEQUENTIAL last-writer,
never "either writer, they are equal" (rounding differs → run-to-run drift); (3) the
per-item math must be copied verbatim from the sequential emitter (the patch script
re-emits the emitter's own switch and kr body rather than retyping them); (4) gate =
byte gate cells named, c++11 parse, bit-identity runner pre/post, thread invariance,
equivalence modules, racecheck, THEN the n≥5 timing A/B against the pre-declared bar.

### 7.z23 Codegen was 185× slower than it had to be: `self.code_str += line` (2026-09-24, hygiene 10)
cProfile on a full g1 generation (206 s under the profiler, ~148 s real): 123 s of it
was `gen_add_code_line`'s `self.code_str += ...`. CPython's in-place string append
only works when the string's refcount is 1; an attribute string has more, so every
one of the 80,612 emitted lines copied the whole multi-MB buffer — quadratic. The
other 80 s was sympy `is_constant()` running `simplify()` on the 195 floating-root
quaternion d²X cells (~0.2 s each) even though they visibly vary. Fixes: (1) the
generator keeps a list of parts and exposes `code_str` as a lazily joined, cached
property (reads/reassignments unchanged); (2) `custom_is_constant` first evaluates
the expression at two fixed real points and returns False when the values differ
(exactly sympy's answer for a varying expression), so only the "numerically
constant" handful still pays for the symbolic proof. Both byte-identical. g1
148 s → 0.8 s, go2 68 → 0.5 s, iiwa14 23 → 0.1 s. RULES: profile before assuming
"codegen is inherently slow"; never `+=` onto an attribute string in a loop; when a
symbolic predicate is only ever consumed as a boolean, refute numerically first.

### 7.z24 Retiring a per-.so singleton: shadow locals + a deleted global = a compile-time completeness check (2026-09-24, W04-B B1)
The wrapper's `g_data / g_robot / g_streams / g_plant` were used at ~600 sites
across hand-written and generated code. Instead of rewriting every reference,
B1 deleted the globals and made every entry point start with a guard macro
(`GRID_RBD_CTX_OR_RETURN/OR_FFI/OR_THROW(ctx_id)`) that resolves the context
by id and declares SHADOW LOCALS with the old names — bodies stay textually
identical, and any function that still reaches a global without the guard fails
to compile, which is how the last stragglers were found. Lessons from the
four compile rounds it took: (1) internal helpers take `GridCtx *ctx` and
declare the same locals — a helper must NOT also carry the guard (double
declaration; the guard is for ENTRY points only); (2) thin delegating wrappers
(the joint barriers, the quadratic-cost pair, the jax/torch `_impl<N>`
forwarders) have no prologue of their own and are invisible to a
prologue-driven rewrite — grep the compile errors, not the prologues; (3) a
function defined inside an anonymous namespace does not satisfy a file-scope
`static` forward declaration (the .so loads with an undefined `_ZL…` symbol) —
put lifecycle helpers the close path needs at file scope, always compiled,
never behind a surface gate; (4) torch op schemas live in THREE places (the
generated X-macro table, the plant generator, and hand-written `m.def` rows):
a schema whose kernel gained an argument fails at LOAD time (`Inferred operator
schema … doesn't match`), so every spelling must change together, and a trailing
`int ctx_id=0` default keeps it legal after defaulted tensors; (5) a mechanical
signature rewrite must insert once per FUNCTION, not once per prologue
occurrence (`#if` branches carry two prologues).

### 7.z25 Execution-time model versions for autograd, and the schema trap that keeps returning (2026-09-24, W04-B B2)
A mutation counter read in Python is trace-time, not execution-time: a jitted
JAX function bakes attributes when traced, so "record `version` in the
residuals" would either falsely reject after a legitimate mutation or
silently pass a stale forward. The honest mechanism is a DEVICE stamp: the
differentiable forward writes the version it was admitted under into a
caller-owned int32 slot with a 1-thread kernel on its own stream, INSIDE its
admission scope (so nothing can mutate between admission and the write), and
the backward hands that slot to every gradient op, which reads it (4-byte
D2H + stream sync, inside its own admission scope) and refuses on mismatch.
JAX gets separate `_stamped` (extra S32 result) / `_checked` (leading S32
operand) handler symbols generated from the vjp role table, with the handler
body split into `_body(GridCtx*, …)` + entry shims so both twins share one
launch; torch gets optional trailing `Tensor? stamp_out=None` /
`Tensor? stamp_expect=None` args so every existing call site and captured
graph is untouched. The admission lock itself is a `std::shared_mutex` on
the context (compute = shared, mutators = exclusive), taken AFTER the
registry mutex is released (lock order registry → admission; a long setter
must not stall other contexts' lookups) and released BEFORE `inflight--`
(close frees at zero). RULES: (1) anything autograd must compare across a
deferred backward has to be produced on the device by the forward itself;
(2) an `int32` stamp keeps JAX out of x64 mode; (3) §7.z24 (4) struck again —
`inverse_dynamics`, `inverse_dynamics_gradient`, `integrator`,
`integrator_gradient` and `forward_dynamics_parameter_gradient` are BESPOKE
torch bodies whose schema rows are GENERATED: after any schema-table change,
grep `^torch::Tensor torch_<key>(` for every affected key and diff the arg
lists against the `Tensor? …` rows, or the .so aborts at dlopen with
"Inferred operator schema … doesn't match" (found only when a test process
loads it); (4) the crosscheck's body extractor must look for `_body(` before
`_impl(` once a key is split.

### 7.z26 A consistently generated omission passes every generator-consistency gate (2026-09-24, codex R1)
Thirty generated `grid_rbd_<op>_mujoco` C-ABI twins lacked the new leading
`long long ctx_id` while their bodies named it. Every gate stayed green: the
generated-block drift test faithfully reproduced the broken generator, the
signature crosscheck only inspected the primary symbol, and the wrapper
smokes build a FIXED-base artifact, where the twins are `#ifdef`'d out. The
same class hid a hand-written mjx-only JAX forwarder
(`quadratic_state_cost_mujoco_impl`) that dropped `ctx_id`. RULES: (1) a
signature contract test must enumerate every emitted VARIANT (primary, twin,
`_stamped`/`_checked`), not the spec stem; (2) any feature that is gated by a
build option needs a gate that BUILDS with that option — here
`test/python_wrappers/test_mjx_twins_contexts.py` (go2 floating subset with
`enable_mujoco_kernels=True`, numpy/torch/jax twins, explicit context);
(3) "the generator and the template agree" proves consistency, never
correctness — a test that only agrees with its generator cannot detect a
consistently generated omission (codex's phrasing; keep it).

### 7.z27 A native lock held across Python code needs GIL-free waiters (2026-09-24, codex follow-up)
The replay-admission token (R5) holds the context's shared admission across
`graph.replay()` in Python. Any pybind method that then WAITS on that
admission with the GIL held — a runtime-parameter setter (exclusive), a
launch override, `ctx_close`/`close_arena` (drain), or the token bracket
itself — deadlocks: the token holder needs the GIL to reach `graph_end()`,
the waiter holds it. Reproduced deterministically (child hung, rc 124) and
fixed by releasing the GIL around every such native wait (`GridNoGil`:
`py::gil_scoped_release` guarded by `PyGILState_Check`), taking array data
pointers BEFORE the released section and touching no Python object inside
it. The last-owner `release()` also stopped draining under the owners mutex:
decide under the mutex, drain outside it, re-acquire the GIL before the
`py::object` pool handle is dropped. RULES: (1) whenever a native lock can
be held across Python, audit every waiter for the GIL; (2) test the race in a
SUBPROCESS with a hard timeout so a regression fails instead of hanging the
suite; (3) never `pkill -f <pattern>` from a command whose own text contains
the pattern — kill by PID (the bracket trick is not reliable here; rc 144).

### 7.z28 Helper sin/cos scratch overran a small inner arena → NaN pose rows (g1 end_effector_pose, 2026-09-25)
Found by the release timing collection: `end_effector_pose` on g1 returned whole rows of
NaN on every surface (NumPy C ABI, JAX resident and host), nondeterministically per block
(6 of 40 calls at B=256 on NumPy, 47 of 80 on JAX; iiwa14 never, go2 never observed),
with every other row exact. Racecheck on the NumPy path: 20 WAW hazards inside
`end_effector_pose_kernel_right_hand_palm_joint` ("Current Value: 3, Incoming Value: 121").
Root cause: the kernel's arena carve sized `s_temp` from the INNER's need
(`gen_end_effector_pose_inner_temp_mem_size` = 2×16 = 32 floats for one target) but
`load_update_XmatsHom_helpers` writes `sin(q[k])` to `s_temp[k]` and `cos(q[k])` to
`s_temp[k+num_pos]` — 72 floats on g1 — so the cos block overlapped
`s_topology_helpers[0..39]`, which the same prologue fills from another loop. Whichever
write landed last won; a topology sentinel (-1 = 0xFFFFFFFF) read back as a NaN cosine
and poisoned the whole transform chain. The launch-size macro (828 floats, from the
descriptor composer) always COVERED the carve (714), so `test_shared_arena_covers_carve`
could not see it: the overrun was inside the carve, region into region. The XImats
helper has the same contract (documented as "inners stash ≥ 2*num_pos"), which the
dynamics inners satisfy by size, not by construction.
Fix: `_helpers_sincos_temp_floor` (2*num_pos, 3*NB for mimic) applied in BOTH
`gen_XImats_helpers_temp_shared_memory_code` and `gen_XmatsHom_helpers_temp_shared_memory_code`
before `_resolve_arena_layout` — byte-identical for every kernel whose inner scratch
already exceeds it (all 8 byte-gate cells identical; the change reaches only small-EE
subsets on robots with num_pos > 16). After the fix: g1 carve `s_temp[72]`, 0/40 NumPy,
racecheck clean. Regression test: `test/test_helper_sincos_scratch_fits.py` (parses the
carve of a one-target end_effector_pose subset for g1/go2/iiwa14/fr3 against the floor).
RULES: (1) a helper that writes into a caller-provided scratch region must have its
requirement floored INTO the carve, never assumed from "inners are always bigger";
(2) whole-row NaN that is nondeterministic per block and bitwise-exact elsewhere =
racecheck first (`compute-sanitizer --tool racecheck`), the hazard names the kernel even
without -lineinfo; (3) the collector's oracle gate caught this at B=256 only because
the race is more likely with more blocks in flight — a passing B=16 smoke is not evidence.

#### 7.z28 addendum — the floor's first version broke the spill tiers (2026-09-26)
The floor as first committed (21c652f) applied to EVERY arena, including tiers whose temp
is NOT in shared memory: the global-temp spill rungs pass `temp_mem_size = 0` and point
`s_temp` at the per-block workspace, and the tier-workspace rungs pass a workspace
expression. Flooring those to 2*num_pos carved a 72-float shared region in front of
`s_topology_helpers` that the launch-size macro (descriptor composer) does not know
about → the carve outgrew the macro (g1 inverse_dynamics_gradient lite/minimal: 5418 vs
5346) → memcheck "Invalid __shared__ write ... out of bounds" on the first launch of every
lite/minimal-tier gradient / world-frame-Hessian kernel of g1 and go2 (release collection
2026-09-26: g1 ∇RNEA, g1 ∇ABA, g1 ∇²ABA, go2 ∇²RNEA). The smoke passed because it built
only shared-tier cells. Fix: floor only when `tier_workspace_expr is None and temp > 0`
(a real shared temp) — byte-identical to the pre-floor tree on all byte-gate cells, and
`test_shared_arena_covers_carve` now includes g1 (its matrix had no robot with a
workspace-backed gradient tier, so the under-count was invisible). RULES: (4) a carve
change must be checked against the composer macro on EVERY tier and on the biggest
robot — add the robot to the coverage matrix before trusting a smoke; (5) `temp = 0` is a
routing decision, not a size request.

### 7.z29 Public widths are physical; the padded `q|qd|u` slots are internal to the .so (2026-09-26, width contract)

The kernels stage inputs in three `NUM_JOINTS`-wide slots (`d_q_qd_u`, stride 3·nq) and
index velocities by tangent index, so a velocity row is "leading nv entries, then pad" on
every model. For years that internal layout leaked to every public surface: NumPy, JAX,
torch and the C ABI took `qd`/`qdd`/`u` at nq and returned torques/accelerations at nq,
with a Python guard (`_check_nq_width`) that REJECTED the nv-wide arrays every Pinocchio
or MuJoCo user naturally writes, and a VJP bridge that sliced and re-padded cotangents.
Clean break: the `.so` boundary is now nv-wide. The strided staging copies that already
existed (`cudaMemcpy2DAsync` into the padded slots in the FFI/torch handlers, the host
memcpy in `pack_q_qd_u`) simply copy nv entries per row; `pack_qdd`/`unpack_rows` do the
same for the nj-pitched `h_qdd`/`h_c`; `AbiSpec.out_pitch_expr` marks the three padded
vector outputs so every emitter (C ABI, mjx twins, FFI, torch, pybind) copies nv per
nj-pitched row. The pad column of `d_q_qd_u`/`d_qdd` is zeroed once at context creation
and never written again. No path gained an XLA/torch op. RULES: (1) a "convenient"
internal stride must never become a public width — fix it at the boundary the moment a
guard has to explain it; (2) when the kernel indexes by tangent index, one strided copy
converts widths for free — reach for `cudaMemcpy2D` before a pad/slice op; (3) the
old-width array must still be REJECTED with a migration message (`tangent width` in the
error), never silently sliced, or a padded caller gets plausible wrong dynamics on the
last joint; (4) `grid.cuh` and its raw buffer contract (`test_cuda_input_abi.py`) are
unchanged, so kernel timings survive — only wrapper-boundary timings on nq != nv robots
need re-collection.

#### 7.z29 addendum — hand-written FFI tails also need the width migration (2026-09-27)

Updating the generated handlers did not update the hand-written `idsva_so` handler
or the shared integrator/gradient packer. They still validated/copied velocity-like
operands using NQ. For Go2/G1, public rows are NV wide but the internal slots remain
NQ wide. Using NQ as the **source pitch** shifts every row after the first and can
read past the operand. The Hessian's velocity-independent blocks can still pass,
so a partly correct tensor is not evidence of harmless roundoff. Check all three
quantities independently: source pitch NV, copy width NV, destination pitch 3*NQ;
q alone uses NQ source width. Validate each secondary operand's batch too. Test a
floating model at B>1 with distinct nonzero velocity AND acceleration rows, eager
and JIT, against the correctly packed C ABI. Fixed-base-only tests cannot detect
this bug. CPU source guards cover the exceptions outside generated regions;
`test_jax_floating_input_widths.py` provides the numerical regression.

### 7.z30 Preserve mapped input precision for analytical fp64 baselines (2026-09-27)

The release Pinocchio adapter normalized fp32 fixture quaternions in fp64, then
rounded them back to fp32 for a float-pointer C ABI. Its analytical Hessian path
promoted them to double again without restoring the unit-quaternion invariant.
The fp64 oracle kept the normalized double values. On G1's FD Hessian, that tiny
input perturbation reproduced the three sparse entrywise failures at samples
203/377/638, despite blockwise relative L2 errors around 4e-7. CPU composition with
the old mapped input reproduced saved outputs within 1.82e-12; preserving the
fp64 mapping matched the saved oracle blocks exactly. The problem was input
transport, not evidence that the analytical algorithm needs looser tolerances.
Use double-pointer entry points for analytical fp64 routines (including FK),
keep genuine fp32 algorithms on their existing float path, and record input
storage precision separately from arithmetic/output precision. Validate the
rebuilt bridge and the entire failing batch before accepting replacement data;
a tiny initial-prefix smoke never reaches these samples.

### 7.z31 An fp32-vs-fp64 test can measure the step, not the kernel (2026-09-28, RK4 integrator)

**Symptom.** Integrator RK4 CUDA equivalence fails at dt=0.1 on go2, fr3 and g1, and at
dt=0.01 on h1_2, with identical diagnostics in every memory tier. Outputs are enormous
(G1 x_kp1 ~4e20, go2 dAB ~8e12). The first failing sample is always an energetic one.

**Cause.** The test fed `DynamicsSample.qdd`, an acceleration of up to 50, in as the
control torque. On light distal links that is a first-stage acceleration near 1e5. An
explicit step then diverges through its stages (G1 stage-4 qdd ~2e22), and the step map
becomes so ill-conditioned that fp32 round-off alone exceeds rtol.

**How it was proven (CPU only).**
1. Inject relative noise into every forward-dynamics evaluation of the fp64 reference.
   One fp32 ulp already reproduces the observed violation counts, and fitting the
   logged GPU entries gives 3e-7..1e-6 per evaluation.
2. Re-implement RK4 with plausible stage-algebra mutations. Every mutant fails cells the
   GPU passed, so the kernel's algebra is exonerated.

**Fix.** Drive with `u = ID(q, qd, qdd)` (`_torque_driven`) so the stage-1 acceleration
is the sample's qdd. `test/test_integrator_sample_conditioning.py` guards the
float32-reachability of every value sample. Do NOT widen tolerances or skip samples.
Measure the reference's own noise sensitivity first. dt·ρ(J) is not a usable
predictor here: g1 high_velocity at 8.9 is well-conditioned.

**Related gap.** The narrow shard fingerprint only knew the same-stem
`cuda_X_runner.cu`, so the `*_smoke_runner.cu` files were never fingerprinted.
`_module_local_dependencies` now adds named runner sources and local helper modules
(e.g. `executable_cache.py`) to the importing shards.

### 7.z32 Floating base × mimic: every "floating first" branch is suspect (2026-09-29, h1_2)

**Symptom.** h1_2 floating integrator Euler at dt=0.001 off by ~90% (norm), in both tiers and
in a double build. Velocity-dependent: exact at qd=0, and exactly quadratic in qd. Fixed-base
h1_2 and every non-mimic floating robot are fine.

**Causes (all generator ordering; mimic joints are bodies without a velocity slot):**
1. ID `a += (v×S)·qd` chose `s_qd[jid + 5]` because `floating_base` was checked before
   `HAS_MIMIC`. `jid + 5` is the v-slot only until the first mimic joint. Use `_id_qd(jid)`.
2. The signed S index was read at `s_topology_helpers[nv + jid]`, but the table is
   `parent_inds[NJ] | S_inds[NJ + 5 (floating root = 6 entries)]`. It agreed only while
   nv == NJ + 5 (no mimic). Use `_s_inds_stride()`.
3. `gen_aba_inner` sent floating robots to the recursion before the mimic check. The recursion
   cannot fold mimic joints, so only the Minv·(τ − c) decomposition is valid. It is also
   un-split, so its surgical rung must keep the whole arena, in BOTH the kernel
   (`_aba_surgical_inner_smem_size`) and the launch size (`ArenaCtx.aba_surgical_inner`).
   Otherwise the kernel runs off its dynamic smem (illegal memory access at TIER_LITE).

**Why it hid.**
- The floating flagship suite compared only the `zero` sample: its non-zero defaults are
  corner samples, but it passes `include_corner_samples=False`.
- h1_2 FD/ABA had 1% norm guards blamed on conditioning.
- `codegen_neutrality.MATRIX` has no mimic robot.

**How it was found fast.** Build a value-only / ABA-only header in double (`run<double>()`,
TIER_MINIMAL if the SHARED arena exceeds the cap; ~7 min, not the full hour). Compare against
RBDReference and a Pinocchio full-URDF model reduced by hand with G from `<mimic>`. Use unit
velocities one joint at a time: the error appears only on bodies whose parent moves, and
patching the header by hand proves each cause before touching the generator.

### 7.z33 Never invert a transform with `invert_matrix` (2026-09-29, floating ABA)

**Symptom.** Recursive floating ABA returned all-NaN qdd at sample `floating_quat_positive`
(quat xyzw 0.5·(1,1,1,1)) on every non-mimic floating robot. FD at the same state was fine.
Quats perturbed by 1e-7, and rounded poses such as yaw 90° or roll 90°, were fine.

**Cause.** The second forward pass computed base-frame gravity as −X0⁻¹[:,5]·g by
inverting the root transform X0 with `invert_matrix` (glass `inv_dense`: Gauss-Jordan,
**no pivoting**). At axis-permutation orientations R has an exactly zero diagonal, so
the first pivot is 0.

**Fix.** Use the closed form. For X = [[E,0],[−E r×,E]], X⁻¹[:,5] = [0; X(5,3:6)ᵀ]. That is
the same root term `inverse_dynamics` already emits:
`row < 3 ? 0 : −X[6*row+5]·g`.

**Rules.**
- `invert_matrix` is only for SPD (or diagonally dominant) inputs: D, M, and the Ia blocks.
- Spatial transforms have analytic inverses; use them.
- Guard test: `test/test_floating_aba_codegen.py`.

**Why it hid.** Same as §7.z32. The floating flagship compared only the `zero` sample
(quat identity), and the permutation quat lives in the corner samples.

### 7.z34 Re-measure tolerance overrides after a bug fix: "ill-conditioning" was the bugs (2026-09-30)

**What happened.** After the floating×mimic fixes (§7.z32) and the X0-inversion fix (§7.z33),
every per-robot override in `CUDA_ROBOT_ALGORITHM_TOLERANCES` and the integrator scopes were
re-measured.
- **Method:** a throwaway harness patch (`docs/open-tasks/archive/diag-tolerance-audit-20260930.patch`,
  never committed) logged every comparison's error against the strict default and never raised.
  It ran over both bases, every robot, all samples plus random samples, and the integrator
  with scopes removed.
- **Result:** 18 of 25 overrides were unneeded.
  - h1_2's "cond ~5e6" guards (2.5e-2 per entry, 1e-2 norm) now pass the strict default at
    2.8% of the allowance.
  - g1 CRBA's atol 1.25 and the go2/g1/fr3 ABA guards: same story.
  - The h1_2-floating integrator "value-only, rest-state-only, rel ~0.27 conditioning floor"
    now matches entrywise on every sample and dt, gradient included.
  - RBDReference's fp64 h1_2 buckets (e.g. ABA atol 6e-2, Minv atol 1.0) cover a
    RBDReference-vs-Pinocchio gap that is now ~1e-15.
- **A skip that hid the same bug:** the harness also excused a non-finite floating ABA as
  "float32 ABA fragility" whenever FD matched. That was §7.z33's NaN, and the excuse is
  deleted.
- **What stays:** only the floating-base FD-gradient norm guards (iiwa14, g1, fr3, gen3, rizon4).
  That residual is float32 rounding through the floating Minv (cond ~3e4–6e4 floating,
  ~5e3 fixed). Proven with an fp64 build of the same cell: norm_rel ≤ 8e-8. The ~1e-8 floor
  there is the harness writing samples to stdin as float32.

**Rules.**
- A tolerance note's condition-number story must match arithmetic. In fp64, cond 5e6 gives
  ~1e-9 relative, never percent-level. If the note claims more, suspect a bug.
- When a fix lands in a path an override covers, re-measure the override.
- Guards are full-matrix norm bounds at ≤ ~3× the measured worst, applied only after the
  entrywise check fails. Never loosen one without the numbers.
- Tools: `probes/audit_summary.py` (per robot × base, worst default excess), the fp64 plugin
  (generator `dtype="double"` + `GRID_EQUIV_T=double`), and `probes/fdgrad_noise.py`
  (fp32 noise model).

### 7.z35 Session-random compile flags poison a content-keyed cache; shards can share a cache only with per-key locks (2026-10-01)

**Symptom.** Every receipt paid ~1.5 h of nvcc for `test_cuda_second_order_fallback`
(h1_2 ~47 min, g1 ~22 min) although nothing in those cells had changed. The executable
cache held the SAME header built at 251 and at 347 threads.

**Cause.** The test drew a session-random block thread count and baked it into the nvcc
command (`-DGRID_CUDA_SECOND_ORDER_TEST_THREADS=<n>`). `executable_cache` keys on every
input byte plus the flags, so a different random value is a different key: a guaranteed
miss, every session, forever. The runner only used the value as a runtime `int`.

**Fix.** The count travels as `argv[1]` (the flagship runner's existing pattern); the test
prints it and `GRID_CUDA_SECOND_ORDER_TEST_THREADS=<n>` reproduces a run. Two executables
per header (the `ENABLE_FDSVA` flag) instead of one per session.

**Rules.**
- Nothing random, time-, host- or session-dependent goes into the compile inputs of a
  content-keyed artifact. Vary behaviour at RUNTIME (argv, stdin, env read by the
  program) and record the value in the test output.
- When a receipt is slow, read `test/.split_suite/durations.json` first: the eight humanoid
  nvcc builds (integrator ×2 tiers, SO fallback) were ~4 h of a ~9.5 h serial cuda domain,
  and compile-time fixes only pay when those are MISSES. A CPU-only predictor (regenerate
  the header, recompute the key, test for the manifest) tells you before launching.
- Predicting hits OUTSIDE pytest: set `GRID_ENABLE_MUJOCO_KERNELS=0` (the suite's
  conftest and `run_split_suite.cuda_worker_env()` do). Without it floating robots gain
  their mjx twins, every floating key changes, and "fixed hits, floating misses" looks
  like a codegen change when it is only the knob.

**Sharing the cache between shards.** The harness header/runner caches had NO writer
locking, which is why `run_split_suite.phase_run` ran GPU shards one at a time. They now
take a per-key exclusive flock (`cuda_harness._cache_key_lock`, the `executable_cache`
idiom) around check-then-build, the runner executable is published by `os.replace`
from a `.partial`, and `GRID_SPLIT_SHARD_JOBS` (driver default 1) runs that many shards side by
side. Host RAM, not the GPU, is the bound: a shard's inline humanoid nvcc builds are not
pool-admitted. The 2026-10-01 pilot (two at a time, ~800 MiB VRAM each, ~1.8x throughput) was
clean, and since 2026-10-10 the receipt launcher sets 2 (runners now register only what they
launch, so inline builds are small). Guard:
`test/test_cuda_cache_locking.py`.
### 7.z36 "Pageable D2H" was a misdiagnosis: the numpy path copied twice; fix by retargeting the mirror, not by pinning the destination (2026-10-01)

**Symptom.** The W14 report blamed the numpy path's large-output cost on a pageable
device→host copy and proposed pinned output arrays. A probe that passed a page-locked
destination to the C ABI measured NO change (67.3 vs 67.8 ms on g1 idsva_so @1024).

**Cause.** The generated `grid::<op>` host wrapper already copies D2H into the page-locked
`g_data->h_<out>` mirror; the C ABI then `std::memcpy`'d the whole slab into the caller's
array (~28 ms of 67), and the handle added further copies (~53 ms). The destination's
pinnedness was never the variable.

**Fix.** `GridMirrorRetarget` (wrapper_template.cu hand region): the C-ABI body points
`g_data->h_<out>` at the caller's buffer for the duration of the call, so the wrapper's own
D2H lands there; an RAII destructor restores the mirror on EVERY exit path (the first draft
restored it after the sync and would have left the context aimed at freed numpy memory on a
launch-check or sync early return). OPT-IN per spec (`abi_specs.cabi_direct`; 16 rows after the
2026-10-02 corrections in §7.z37 — the three baked EE-pose rows left, four device-direct rows joined):
the exact audit (`test/test_cabi_direct_mirror_sizes.py`, regenerated fixed + floating
headers) showed three wrappers copy `NUM_JOINTS`-strided rows into their mirror
(`generalized_gravity`, `nonlinear_effects`, `integrator_gradient`) — one extra float per
row on a floating base, harmless behind a memcpy that reads `batch*NUM_VEL`, a heap overflow
if the copy were aimed at a caller's buffer — and five copy by another pattern. Those keep the
memcpy. `handle.pinned_empty` + `out=` make the buffer page-locked so the copy runs at the
PCIe rate.

**Rules.**
- Measure the mechanism before fixing it: one C-ABI call with a pinned vs pageable
  destination settled this in a minute (drafts/host_transfer_probe.py).
- Any code that temporarily redirects a context pointer restores it by destructor, never by
  a statement after the call.
- The pybind shim does not link cudart: anything needing the CUDA runtime from Python goes
  through an export in the per-robot `.so` (here `grid_rbd_pinned_alloc/free/is_pinned`),
  and a buffer that outlives the call keeps the Runner alive via its capsule.

### 7.z37 A generator branch that REMOVES code needs its twin: the MuJoCo C-ABI bodies returned unwritten buffers (2026-10-02)

**Symptom.** None in any gate. Found by reading a generated body while extending the
retarget: `grid_rbd_idsva_so_mujoco` ended `sync_consume(); return 0;` with no copy into
`out` at all. Fifteen twin bodies were like it.

**Cause.** `_out_copy_lines` is shared by `gen_body` and `gen_mjx_body`; for a
`cabi_direct` row it returns no copy because the retarget guard delivers the output. Only
`gen_body` emitted the guard. The twins lost the memcpy and gained nothing, so the numpy
MuJoCo-convention calls returned the freshly allocated result array unwritten — finite
garbage. The 11 new GPU tests were fixed-base (twins `#ifdef`'d out); the one receipt-path
twin module asserted `isfinite` on numpy outputs; the referee's docstring said "the
mjx-twin bodies retarget too" and nothing checked it.

**Fix.** `gen_mjx_body` emits the same guard. Two gates: a CPU referee over EVERY generated
body, primary and twin — output delivered exactly once, by a guard or by a copy into the
out pointer (`test_cabi_direct_mirror_sizes.py`; it reports all 15 on the old generator) —
and a GPU test comparing numpy twins with the torch twins, which copy device-to-device and
never touch the mirror (`test_mjx_twins_contexts.py`).

**Same pass, the other direction.** Four C-ABI bodies (`crba`, `minv`, both first-order
gradients) downloaded the device buffer into the caller's array AFTER the host wrapper had
already downloaded it into the pinned mirror — a second full D2H per call, left over from a
mirror-stride workaround the generator has since fixed. They are `cabi_direct` now: one
download, into the caller's buffer.

**And a third defect, found by the receipt (segfault, rc=-11).** The baked EE-pose family
was `cabi_direct`. Its public size is `6*GRID_RBD_NUM_EES*…` — a WRAPPER-side macro that a
named-target build (`ee_joint_names=[one joint]`) sets to 1 — while the generated host
function still downloads all `grid::NUM_EES` leaves into the mirror. Behind a memcpy that
is harmless (the first slot is the named target); retargeted, the download overran the
caller's array 4x on go2 (the gradient and pose calls before it corrupted the heap
silently; the Hessian finally faulted). The size referee had evaluated both sides with one
header's constants and `GRID_RBD_NUM_EES := NUM_EES`, i.e. only the multi-leaf build. The
three rows are back on the memcpy, and the referee refuses any direct row whose
`out_size_expr` names a wrapper-side macro.

**Rules.**
- A size proof that evaluates two expressions under one set of constants proves nothing
  about a name the two sides can bind differently. Either the expressions name the same
  header constants, or every binding is enumerated.
- When a shared emitter starts returning nothing for some rows, enumerate every caller and
  show where each one delivers the removed effect instead.
- `isfinite` is not a value check. Uninitialised memory is usually finite. Compare against
  an independent path.
- A feature that changes generated twins needs a floating-base GPU test in the receipt
  path; fixed-base smokes compile the twins out.

### 7.z38 A wrapper-only refresh empties the cuda rows of test/gpu-proof-header-keys.json (2026-10-02)

**Symptom.** After `SPLIT=1 SPLIT_REFRESH=1` re-ran 39 wrapper modules and carried the 4 cuda
shards, the committed header-key aggregate went from 4 shards / 321 records to 0 / 0.

**Cause.** `run_split_suite.aggregate_header_keys` keeps an old shard's rows only when the shard
is in the run's ledger (`results`). Carried shards never execute, so they are not in the
ledger, and their rows are dropped. The next refresh then cannot carry them by header-key
replay and falls back to the codegen-neutrality verdict (which still worked here).

**Fix (2026-10-03, branch overnight-hygiene).** `aggregate_header_keys(rdir, results, merged)`
now takes the MERGED receipt and keeps the committed rows for every shard it attests (fresh
or carried) that has no fresh sidecar; only shards the receipt no longer names are dropped.
CPU test `test_aggregate_header_keys_keeps_rows_for_receipt_carried_shards` reproduces the
wrapper-only ledger. Before that fix the receipt launchers saved/restored the file around the
run (the 10-02 receipt commit restored the rows by hand from HEAD~1).


### 7.z39 Barrier stall share is not wall-clock: narrowing a stage to one warp lost 21–31 %, fusing same-idx stages won 13 % (2026-10-03, L1b)

**Context.** ncu put 63 % of the g1 `idsva_so_world_frame_kernel` stall samples on
`__syncthreads`; the per-(i,p) A-matrix prologue costs four block barriers for stages of
42 / 12 / 36 / 36 work items on a 512-thread block.

**Experiment 1 (lost).** Run the four stages on warp 0 with `__syncwarp` between them and
keep one block barrier before the u-stage (3 barriers saved per (i,p)). Quiet-window A/B
(noise floor 0.27 %): g1 idsva_so compute +21.6 %, go2 +28–31 %, fdsva_so +12–27 %.
Each 36/42-item stage became TWO lane-rounds on one warp; that serial latency is far larger
than three barriers. Threads "stalled on a barrier" are mostly waiting for the one warp that
does the stage's work — the barrier is where the wait is *measured*, not what causes it.

**Experiment 2 (kept, c34ae88).** Stage 4 (`A2..A7[idx]`) reads only *its own idx* of stage 3
(`A0/Bphi/Bpsid[idx]`) plus helper vectors published two barriers earlier, so the two
36-item loops fuse into one with the stage-3 values held in registers: one barrier fewer per
(i,p), zero extra work, same expressions in the same order → bit-identical (verified raw
output pre/post on go2 + g1, float + double, 32/256/max threads). A/B (floor 0.50 %): g1
idsva_so compute −13.1 % at N=256 and N=1024, fdsva_so −8 %; go2 idsva_so −17 %, fdsva_so
−14 %; every N and both metrics faster.

**Rule.** Before touching a barrier, classify its consumer: if every item of the next stage
reads only its own index (or values already published earlier), the barrier is free to
delete (fuse the loops). If the next stage reads other threads' outputs, the barrier is
real — and shrinking the producer's participation to cut barriers trades a cheap barrier for
expensive serial latency. Count rounds (`items / participating threads`), not barriers.
The remaining prologue barriers (helpers → A5/A7 vectors → A-matrices) are real cross-thread
dependences; the next lever there would be recomputing the 6-vector helpers per item, which
adds work and is not obviously a win — measure before funding.

### 7.z40 Static barrier audit: four bit-identical ways to delete a `__syncthreads` (2026-10-03)

**Tool.** `.venv/bin/python tools/barrier_audit.py <generated grid.cuh> [--func REGEX] [--all]`
walks every device function, pairs each barrier with the stages before/after it (a stage = one
block-parallel `for(... threadIdx ...)` loop or one thread-0 block) and runs a greedy pass:
`pending` = the stages since the last KEPT barrier; a barrier is deletable iff every stage of the
next group is `independent` (no RAW/WAR/WAW with any pending stage) or `same-idx` (every read
of a pending write is at the same loop index, AND the producer's write index is an injective
function of its loop variable — `h_idx % 6` is NOT: several iterations/threads write the
same slot) of every pending stage. Pointer aliases (`T *Xdn = &s_oXi[..]`, function-level
`T *p1 = t;`) are range accesses on the base array; helper calls that take pointers (`gemm`,
`matmul`, `grid_id_du_temp_ptr`) make the pair `calls` (unknown → look by hand); sequential
loop boundaries / if-else / calls make it `opaque`. Independence is only half the story:
also check the stage AFTER the next barrier (the greedy pass does), and loop-carried
pairs (last stage of iteration k vs first stage of k+1) by hand.

**Four deletions that are bit-identical by construction** (all verified with the raw-output
harness, float+double, 32/256/max threads, before any A/B):
1. *Independent* — the consumer never touches the producer's arrays: delete, both ride the
   next barrier. (World-frame fwd sweep 3/body, body-frame 5, crba, coriolis, integrator.)
2. *Same-idx* — fuse the loops, keep the producer's value in a register (§7.z39).
3. *Recompute-instead-of-share* — a stage that only materialises a small intermediate for a
   later stage (6-vector helper, 6x6 outer product, a 6x6 matrix column) can be deleted and
   the consumer re-forms the value in registers with the SAME expression in the SAME
   operation order. Bit-identical pitfalls: a stored product `0 + a*b` is +0 when the product
   is −0 (glass `gemm`'s `res = 0; res += a*b; C = alpha*res`), so re-form it as
   `static_cast<T>(0) + a*b`, not `a*b`; keep the k-order of `dot_strided` (m + 6n); the
   rounded sub-values must stay rounded (an fma can only fuse the final multiply with the
   add it feeds — it cannot reassociate across a stored value, so `res += (a*b) * D[k]`
   equals the slab version). Body-frame idsva_so: t1..t9 (9 fill stages + 9 barriers) and
   p1..p6 gone; world-frame: I·Xup column + IC·v gone (2 barriers/body).
4. *Replay the exact fold order* — a serial chain `v[j] = v[parent] + vJ[j]` (NB barriers)
   is, per element, the left-nested sum down the root→j path; one thread per (body, row)
   evaluating that nesting from a baked path table stores the same bits. The backward
   `X[parent] += X[child]` walk is, per body, `X[j]` folded with the children's totals in the
   legacy visiting order (BFS level descending, then `get_ids_by_bfs_level` order) — emit the
   per-body subtree expression straight-line (post-order temporaries, `switch (jid)`), write
   into a free region, repoint the consumers. NB-1 barriers → 1. The originals are never
   written in place, so no hazard.

**Numbers (static, per launch).** iiwa14 body-frame idsva_so inner ~65 → ~31 barriers (the
remaining: the Xup matmul chain, eight output-assembly stages whose output-entry RAW crosses
thread indices — a per-entry gather rewrite would remove them — and the real cross-thread
ones); world-frame forward sweep 9 → 4 per body. Arena: body-frame 36·pairs t/p scratch →
78·NB totals region (iiwa14 3744 → 3282 floats). The A/B decides what is kept.

**Harness.** `docs/open-tasks/archive/bitident_2026_10_03.py` (gitignored): generates PRE (main) and
POST (worktree) headers for one robot, compiles a stdin runner against each, same inputs,
`BEGIN <tag> … END <tag>` block must be byte-identical and thread-invariant. The general
`cuda_equivalence_runner.cu` works with `--defines GRID_RUN_SPLIT=1,RUN_<ALGO>=1`.

### 7.z41 A deep-chain pose error can be an oracle mimic bug, not fp32 conditioning (2026-10-05)

The H1 runtime-EE thumb error persisted in fp64: 2.79 cm position and about
1 radian wrapped RPY. The reference pose/rotation helpers indexed the independent
q slot directly, ignoring the thumb's 1.6 mimic multiplier; the generated CUDA
and the reference gradient already handled it. Use `robot.q_for_joint` on every
transform in both articulated and fixed-frame chains. Pinocchio matched the
corrected transform to 1.7e-16 m. Add mimic targets to the Pinocchio comparisons,
not just the ordinary root/leaf choices. Remove obsolete chain-depth exemptions
after the fix; the runtime GPU gate now checks H1 in fp32/fp64 and at 1/32/100/256
threads with 2e-5 relative / 2e-6 absolute tolerances (plus the RPY singularity guard).

G1 floating FD-parameter-gradient cancellation was different: a near-zero tensor
had fp32 residual 0.388, versus about 8e-10 with diagnostic fp64 arithmetic and
global scratch. Its production fp64 shared arena does not fit the RTX 5090.
The narrow 0.45 near-zero floor stays; diagnostic scratch is not a production fix.

Complete collision meshes also stress tests built for partial geometry. Pair
outputs grow quadratically; use caller-owned global output buffers instead of
oversized static-shared arrays in the test harness. For tiny (~1e-6) clearance
derivatives, central FD at h=1e-6 amplifies ~1e-16 value rounding into ~1e-10
derivative noise. A step sweep separated truncation from cancellation; the gates
now check h=1e-4 and 3e-4 with the SAME 1e-6 relative threshold, not a looser one.

Receipt implication: byte-identical generated headers say nothing about changed
CPU expectations. Oracle gitlink changes must invalidate carries independently
of header replay, for both CUDA and wrapper shards.

### 7.z42 A completion waiter must never `pgrep -f` its own command line (2026-10-07, release lane)

An `until ! pgrep -f "test.benchmarks.release.collect"; do sleep 60; done` loop waited two
hours after the collection had finished: `pgrep -f` matches the full command line of every
process, including the `bash -c '... pgrep -f "test.benchmarks.release.collect" ...'` shell
running the loop itself. The pattern therefore always matched, and the waiter looked like a
still-running job. Nothing was lost, but the quiet-window hours were.

Rules: (1) wait on STATE, not on process names — poll the job's own state file, output
directory or `gh run` status; (2) if a process check is unavoidable, anchor it on the real
executable (`pgrep -f "^.*\.venv/bin/python -m test\.benchmarks"`) or use the PID recorded
at launch (`kill -0 $PID`), never a bare substring; (3) a Monitor that reads a state file
cannot self-match. Related: kill by PID only (the `pkill` bracket trick is unreliable).

### 7.z43 Compile-time arc: what actually decides nvcc wall time and RAM (2026-10-09/10, multi-TU build)

Measured on an RTX 5090 / 24-core host while splitting the bindings `robot.so` into one core
unit + 13 family units (SSOT: `docs/open-tasks/archive/multi_tu_arc_2026-10-09.md`; design note:
`docs/design_history/compile_time_arc_2026-10.md`). The facts, in the order they bit us:

1. **Whoever address-takes a kernel compiles it.** The header's aggregate
   `init_grid_kernel_attrs` registers EVERY kernel (incl. the bench-only `_single_timing` twins
   and overloads nothing launches). Any TU that calls it instantiates the whole robot. The
   bindings got **3x** (iiwa14 618 → 203 s) from registering per algorithm through the checked
   twins (`init_grid_kernel_attr_<algo>_checked`) and dropping the twins, before any TU split.
   The CUDA test runners used to call `grid::init_grid<T>()` → the aggregate → every cell
   of a mimic robot (shared full header) compiled the entire robot (h1_2 second-order prewarm:
   50 min, 15 GB). Fixed 2026-10-10 (`init_grid_streams` + per-RUN-token checked twins;
   referee `test/test_runner_registration.py`): that cell is now 81 s / 2.1 GB, the g1
   floating integrator SHARED cell 2253 s → 635 s. Rule: a TU registers only what it
   launches — a NEW runner must never call `init_grid<T>()`.
2. **cicc is single-threaded per TU; ptxas is superlinear in kernel size.** One giant TU
   (full g1: 48 min, 8 GB) is bounded by the slowest kernel chain; N units in parallel are
   bounded by the slowest UNIT (g1: `integrator_gradient` 362 s). Partition by measured unit
   cost, heavy families as singletons, and launch heavy-first (the pool's makespan is the
   last-started straggler).
3. **`-c` objects carry UNCOMPRESSED fatbins** (nvcc compresses only at its own final link):
   the linked `.so` was 19.8 MB vs 4.2 MB. `-Xfatbin -compress-all` on each unit restores it.
4. **`--split-compile N`** = 3–4x wall on a unit but ~3x its RAM, and ptxas register allocation
   CHANGES (SASS differs). A/B on g1 `integrator_gradient`: outputs bitwise identical, kernel
   time +1.3 % (noise). Policy (user, 10-10): opt-in knob for bindings builds
   (`GRID_RBD_SPLIT_COMPILE`, in the content key), NEVER on the test runners (the receipt
   certifies the binary users get), never a default.
5. **Opt-in gate macros are INDENTED `#define`s** inside `#if` blocks in grid.cuh — anchor on
   `^\s*#define`, never `^#define` (two prototype runs were mis-gated by this).
6. **Core must reference no kernel.** The referee (`test/test_wrapper_units.py`) greps the
   core unit for `<<<`, `init_grid_kernel_attr_`, `GRID_KERNEL_CEIL(`, `m.impl(`,
   `XLA_FFI_DEFINE_HANDLER_SYMBOL(`, `grid::*_kernel<`, `torch_*<true|false>`. Anything that
   address-takes a kernel (registration, ceiling table, torch impl table, JAX handler symbol)
   lives in the family unit that owns the kernel; core only dispatches by name.
7. **The torch op-namespace key is a core-only compile flag.** It used to be a `-D` for every
   unit, which would have made every family object unique per store entry and the object cache
   useless. Family units register through `grid_rbd_torch_def_/impl_<family>(torch::Library&)`;
   core's single `TORCH_LIBRARY` calls them. Two robots in one process still get distinct
   namespaces (receipt shard `test_two_robot_process`).
8. **Per-unit object cache key = exactly that unit's compile inputs** (unit text, grid.cuh,
   wrapper_common.cuh, flags WITHOUT the staging dir's own `-I`, toolchain tags). The staging
   dir is `.gen_<pid>_…` and differs per build — hashing its path would miss every time. A
   wrapper comment edit then costs one unit + core (iiwa14 119 → 22 s).
9. **RAM: a humanoid unit peaks ~2.5 GB; a full 8-unit build 12–15 GB** (MemAvailable drop,
   sampler — NOT `/usr/bin/time -v`: `ru_maxrss` of a parent reports the LARGEST child, not the
   sum, so it under-reports a parallel build ~4x; `test/compile_sched.py`'s ledger has this
   blind spot). Default jobs = `min(8, cores, MemAvailable/3 GB)`, evaluated per process at
   start — concurrent builds don't coordinate; the receipt launcher caps units per job at 4.
10. **Gate hygiene under a split build:** run `python_wrappers` modules one per process (the
    torch op namespace collides across modules in one process); never edit
    `wrapper_template.cu` / `_compile.py` while a GPU gate runs (the hash changes mid-run →
    `StaleRobotError` / "cache hit took 208 s" artifacts); objects/outputs of a killed build
    are published atomically (`os.replace`) so a concurrent builder of the same key is safe.

### 7.z44 Everyday receipt mechanics under the multi-unit build (2026-10-10)

- `test/run_validation.py` strips every `GRID_*` variable from the driver's environment — a
  cap or knob must be SET INSIDE `validation_env()`, not exported around the launcher.
- The launcher refuses a dirty tree and verifies `HEAD == candidate` at the end: **no commits
  in the main checkout for the whole run** (12 h). Do side work in a worktree on another
  branch (`git worktree add -b <tmp> /tmp/... HEAD`), never on the receipt's branch.
- **The main checkout must stay BYTE-CLEAN for the whole run — no edits either, docs
  included** (2026-10-10, the hard way). Every shard's receipt records `repo.dirty` from
  `git status` at ITS record time, so an uncommitted edit to any tracked file (a CHANGELOG
  line, a docs page, a ledger that is not gitignored) while a shard records makes that shard
  dirty; `gpu-proof merge` folds it into the merged `/repo/dirty`, the launcher's post-step
  refuses the tree, and `--finalize` / `gpu-proof verify` (policy `allow_dirty: false`) fails.
  Nothing can be hand-patched afterwards (the receipt is signed), and a `--resume` keeps
  every green shard — a dirty-but-green shard included — unless the driver demotes dirty
  shards (fixed 2026-10-10, `load_prior_results`). An overnight 42/42-green run was lost to one
  docs edit. Write notes in gitignored ledgers (`docs/open-tasks/*.md` are ignored unless
  tracked) or in a worktree, and `git status --porcelain` must stay empty until the launcher
  prints "Recording complete".
- Fingerprints: a codegen or bindings edit stales ALL 42 shards; a change to grid.cuh bytes
  (even additive) also misses every CUDA equivalence header cache — 160 prewarms, ~4.5 h once
  BEFORE the runners registered per algorithm (2026-10-10; the h1_2 flagship job alone was 4.5 h,
  now each cell compiles only its own kernels); a runner-source edit re-keys only the executables.
  The pool now launches each consumer's heaviest job first and sizes admissions from sampled
  process-tree peaks (ledger schema 2 — a legacy ru_maxrss ledger is dropped on load, so the
  first run after the upgrade predicts the 8 GB default everywhere). Two GPU shards run side by
  side (`GRID_SPLIT_SHARD_JOBS=2` in the launcher). Re-budget from the first receipt under
  this configuration (the 2026-10-1x release run) rather than from the numbers above.
- Watch the driver's `[hh:mm:ss] <shard>: OK|FAIL` lines; `[pool] +/- prewarm_*` lines show the
  compile pool; a long silence with `cicc`/`ptxas` at 100 % CPU is a big header compiling, not a
  stall (the h1_2 second-order runner: 50 min).

### 7.z45 A refresh with ZERO stale shards is not a no-op when the receipt-level fingerprint moved (2026-10-13, 0.4.1 re-pin)

Shard carry is decided on NARROW fingerprints (each shard's test module + the
bindings source for wrappers); the merged receipt also carries a RECEIPT-LEVEL
fingerprint over every `tool.gpu_proof.fingerprint_paths` entry (the driver,
`pyproject.toml`, the test manifest, …). Editing one of those paths that is in
no shard's narrow set (this batch: `test/run_split_suite.py`, the manifest
move, `pyproject.toml`) therefore produced a dry plan of "0 stale / 44 carried
— nothing stale", while `gpu-proof verify` on the committed receipt already
FAILED on "source fingerprint does not match the checked-out tree". The
launcher's no-op path would have verified that stale receipt and died after
the planning step. `gpu-proof merge` needs at least one fresh shard to
re-sign, so the driver now recomputes the receipt-level digest when nothing
is stale (`recompute_fingerprint(old["fingerprint"])`, the tool's own helper)
and, if it moved, re-runs the cheapest carried WRAPPER module
(`resign_module_if_fingerprint_moved`) so the merge re-signs at HEAD with
every other shard carried. Lessons: (1) a planner that only consults narrow
fingerprints must still compare the receipt-level digest before declaring a
no-op; (2) exercise the real tool on the real receipt (`GRID_SPLIT_REFRESH_DRY=1
… --refresh-from gpu-proof.json` plus `gpu-proof verify`) after any driver edit
— the unit suite with synthetic receipts cannot see this class.

Also from the re-pin: pytest-gpu-proof 0.4.1's `plan_carry` is now the BASE
carry verdict (ancestry, receipt and per-shard dirty flags, narrow
fingerprint) and GRiD's rules (oracle pin, recorded failures, wrapper
fingerprint schema, cuda byte-neutrality) only demote; `merge --verify-inputs`
authenticates every shard receipt's signature; the scope gate is the policy's
`required_test_manifest` (EXACT set, `test/gpu-proof-tests.txt`) verified by
the driver right after the merge while the tree is still byte-clean — before
the launcher promotes the receipt — not a GRiD-side subset check.

### 7.z46 A per-body scratch sized by NUM_POS hides behind a spilled output slot (2026-10-16, h1_2 regressor)

`test_cuda_regressor[h1_2-fixed]` and `[h1_2-floating]` returned O(1) to O(1e4)
entries of Y in DOF rows 0..4 of body columns 1..5 only (the first leg chain),
every other row, body and the twelve mimic hand joints exact. The same cell
passed with a smem target large enough to keep s_Y in shared memory, and
g1 passed on the forced spill path, so the symptom looked like a workspace
offset or aliasing bug in the spilled s_Y band. It was bug class 1a. The
regressor kernel carved `s_vaf` as `18*NUM_POS` (702 floats on h1_2 fixed)
while `inverse_dynamics_inner` indexes it by raw body id over
`get_num_joints()` bodies (51, so 918 floats). The f writes of bodies 15..50
ran 216 floats past the slot. The arena order is `s_vaf | s_Y | s_XImats`.
At an in-smem tier the overflow lands in s_Y, which the inner zeroes right
after the forward sweep, so it is harmless and invisible. At a spilled tier
the s_Y slot is zero bytes and the same 216 floats are exactly the X
matrices of bodies 0..5; every column whose chain propagates through X[1..5]
(the left leg) is wrong in its ancestor rows, which is the observed pattern
(row 5, the leaf's own projection, is applied before the corrupted X). The
ID kernel had already been fixed to `18*NJ` for mimic robots (section 1a);
the regressor, the fd parameter gradient (a clone of the same spill) and the
kinetic-energy regressor kernels and device wrappers had not, and their
arena descriptors in `algo_registry.py` carried the matching `18*c.n`. Fix:
size by `get_num_joints()` when `robot_has_mimic_joints()` (the `nb_vaf`
idiom) and use `c.id_vaf` in the descriptors; non-mimic robots are
byte-identical. How it was localized: print the bad (row, body, param)
set per sample rather than the max error, count the overflow in units of
the neighbour (216 floats is six 6x6 transforms) and read the generated
arena comment block of the failing kernel; a corrupted-X hypothesis
predicts exactly which rows and columns fail, an offset bug does not.
Lesson: a buffer that only overflows into a later-zeroed slot is still a
bug, and any spill rung that shrinks a slot to zero re-exposes every such
overflow behind it. Grep every `("s_vaf", 18 *` and `18*c.n` site when a
mimic robot fails only on a spilled rung.

### 7.z48 A float32 inverse cannot be compared entrywise above cond 1e5; use the normwise backward error (2026-10-16, osc_inertia)

Widening `test_cuda_frame_jacobian.py` to all nine robots failed g1-fixed and
h1_2-fixed only in the Lambda block, only in the WORLD frame, at one
ill-conditioned configuration each (5 of 36 and 1 of 36 entries, relative
1.5e-2 against rtol 5e-3). J and Jdot were exact everywhere. cond(J Minv J^T)
was 1.2e7 and 2.9e6 at the two failures and below 1e5 at every passing sample.
The kernel was not wrong: a float32 inverse of A carries an entrywise relative
error of about u times cond(A), u = 2^-24, so at cond 1e5 the error already
reaches the 5e-3 class and at cond 1e7 it is percent level. A CPU float32
inverse of the same A_ref measured 1.6e-3 at the g1 sample, the same class as
the device. The raw residual max|Lambda A_ref - I| with a fixed tolerance is
not a fix: it is bounded by the same u times cond (the CPU float32 inverse
gives 8e-2 at cond 1.2e7 and 1e2 at a singular corner). The check that is
valid at every conditioning is the normwise backward error of each column
x_j of Lambda as the solution of A_ref x = e_j, eta_j = ||A_ref x_j - e_j|| /
(||A_ref|| ||x_j||) (Rigal and Gaches, 1967), the smallest relative
perturbation of A_ref for which x_j is exact. It measured 1e-11 to 9e-8 on
every well-conditioned sample of every robot and at most 3e-6 at the cond
1e14 corner samples, independent of cond, and is held to the harness float32
class 2e-4. The entrywise comparison stays in force below cond 1e5, where
float32 represents the inverse to the class. At an A_ref that is singular at
float32 working precision (cond at or above 2^24: the q=0 corner of iiwa14
and of h1_2) both the device and a CPU float32 inverse return non-finite
values, because the inverse does not exist; that outcome is accepted only
there, and a finite Lambda is always held to the backward error. The checks
live in `check_osc_inertia` in `test_cuda_frame_jacobian.py` and are shared
by the host and spill-F tests, which previously dropped samples at cond 1e8
with a silent continue. Lesson: before loosening a tolerance on an inverse,
compute cond(A) and the backward error; if the backward error is at unit
roundoff the kernel is right and the entrywise comparison was the ill-posed
object. The same reasoning applies to Minv and to any output formed by
inverting a float32 matrix.

### 7.z49 A composed gradient inherits the float32 class of its pieces; price the cell with the noise model before touching the bound (2026-10-16, rizon4-floating RK4)

Widening `test_cuda_integrator_equivalence.py` to all nine robots failed
rizon4-floating at TIER_LITE on one check: the RK4 gradient at
high_acceleration, dt 0.1, missed 2 of 1014 entries by at most 1.49 times
the scale-relative allowance (max relative 5.1e-3, norm_rel 7.8e-4), the
same at 32, 96 and the suggested thread count, so not a race. rizon4 is the
worst member of the float32 floating FD-gradient class in `cuda_harness`
(forward_dynamics_gradient_q norm_rel 1.6e-3, exact in fp64), and the RK4
gradient composes four FD-gradient evaluations through the stage chain, so
the class reaches the integrator. The question was whether the deviation is
that class or a kernel error, and the suite's own model (7.z31) answers it
without a GPU: inject the measured class noise into every evaluation of the
fp64 reference (1.6e-3 norm_rel on each J_qq, 2e-4 on J_qv and Minv, 1e-6
per forward-dynamics value), compose the reference RK4 gradient 200 times
and read the spread. With the class noise the model misses a median of 11
entries per trial (max 28), its per-entry sigma at the two failing entries
is 1.9 and 1.7 (the device sat at 1.3 and 0.9 sigma) and its norm_rel runs
median 1.5e-3, max 2.2e-3; the device is quieter than the model. With only
the strict 2e-4 gradient noise the model misses no entry (max 0.72 of the
allowance, norm_rel max 4.0e-4), so nothing but the floating-Minv class
explains the device. The failing log hid the cell's real worst, because
pytest stops at the first assertion: a sweep of every sample, dt and
integrator against the cached executable found energetic_random_1 at 3.93
times the allowance, norm_rel 2.06e-3, where the model gives norm_rel
median 4.0e-3, max 5.8e-3 (device entries at 0.5 to 1.4 sigma; the strict
control stays at or below 7.6e-4). The bound was then set from the model
at that worst sample, not from either diff: the full-matrix norm fallback
the floating mimic cells already use (`_FLOATING_FDGRAD_NORM_RTOL`, rizon4
6e-3, the model's max rounded up, the device at a third of it), with the
entrywise check still first. Lessons: a cell that composes an operator
inherits that operator's float32 class, so check the harness table for the
pieces before reading the diff as a kernel error; run the noise model both
with and without the suspected class, because only the pair proves the
class is necessary and sufficient; sweep the whole cell before deriving a
bound, since the first failure is rarely the worst; and write the measured
numbers into the comment so the next audit can re-measure, as 7.z34 did.

### 7.z50 A test helper that reads a numpy-only handle attribute fails the moment it is handed a backend handle (2026-10-16, floating q cotangent float32 twins)

The float32 twins added to `test_floating_q_cotangent.py` on 2026-10-15 take
their finite-difference oracle from the float64 `RBDReference`, and the
helper that builds that oracle, `_reference_cases(ref, h)`, read the
quaternion block layout as `h.configuration_layout`. Only the numpy
`RobotHandle` exposes that attribute; the jax and torch handles delegate
`name`, `num_vel` and `num_ees` to their underlying numpy handle but not the
layout, so all twelve jax and torch float32 ids died with `AttributeError`
while the twelve spherical float32 ids passed, because that test already
passed the numpy handle. The float64 variants never reach the helper (their
oracle is the public function itself), which is why the fp64 lane stayed
green. The fix reads the layout from the numpy handle of the same
registration, `grid_rbd.get_robot(h.name).configuration_layout`, which
works for every backend handle without touching the bindings. Lesson: a
helper shared between the numpy and backend handles must take only the
delegated surface or go through `get_robot(name)`; when a new variant is
added to one test and not its sibling, run the sibling on the GPU before
the receipt rather than reading the fp64 pass as coverage.

### 7.z51 A caller-placed per-body scratch sized by NV in a runner is the 1a bug living in test infrastructure (2026-10-16, fr3-fixed plant pass-through)

The plant runner's `plant_step_kernel` hands `grid_plant::plant_step_gradient`
caller-placed scratch and declared `s_vaf[18 * NV]`. The generated
integrator-gradient inner writes `s_vaf` body-indexed, three 6-vectors per
body, and the generator sizes it `18 * get_num_joints()` on mimic robots
(fr3: 9 bodies, 8 velocities, 162 floats) and `18 * nv` otherwise, so on
fr3 the inner's last body landed 18 floats past the runner's buffer, into
the adjacent `s_Minv`. The cell had never been green: before 2026-10-15 it
could not launch at `MAX_PERF_LEVEL_THREADS` at all, and the first launch at
256 showed 37 of 384 dAB entries wrong at nominal, up to 77 at
high_velocity. The evidence that it was a scratch overflow and not the
mimic fold in the generator: the mismatch set was identical at 128 and 256
threads on every sample (a race would move), it sat only in rows 8 to 14 of
dAB (the qd rows, the block that passes through Minv; the q rows and the
last row stayed within tolerance), and the `grid::integrator_gradient` host path, which
sizes its own arena from the generator, was the side the test trusted.
With `s_vaf[18 * (NB > NV ? NB : NV)]`, `NB = grid::NUM_BODIES`, plant dAB
is bit-identical to the integrator oracle on all eighteen samples at both
widths; iiwa14 (NB == NV) is unchanged by construction. Lessons: 1a applies
to every caller-placed buffer in a test runner, not only to the generator,
so when a runner declares scratch for a generated inner, copy the
generator's count expression (or carve from the emitted arena struct)
rather than restating it from NV; read the header's own `@param` line for
the buffer, which states `3*6*NUM_JOINTS = 162` and would have given the
answer in one grep; and a mimic-only failure in a cell that is exact on a
non-mimic robot is a NB versus NV count until proven otherwise.

### 7.z52 A competitor cell that fails only at a few samples of a large batch is a chart-conditioning problem, not a transport bug (2026-10-16, Frax floating-base gradients)

Symptom: the Frax forward_dynamics_gradient gap cell on go2 and g1 passed at batch 16 (relative L2 1e-4, the fp32 class) and failed the 1e-3 gross-error backstop at every larger batch, with block errors up to 1e-2 and single entries off by hundreds. The first reading, "the collector rule is too tight", came from measuring batch 16 only.

Diagnosis in three CPU steps. (1) Per-sample errors from the saved failure.npz against the inputs.npz: every bad sample had |cos(pitch)| between 0.01 and 0.1, that is within a few degrees of the intrinsic XYZ Euler singularity of Frax's floating base; the median sample sat at 1e-4. (2) Replaying the worst samples through the same transport in float64 on the CPU reproduced the oracle to 1e-12, so the transport (frax_floating.py) is right. (3) Replaying in fp32 on the CPU gave 3e-6, but on the GPU 1e-2 under full fp32 and NaN under TF32: Frax solves M_frax = G^T M G by Cholesky, and that matrix's condition number grows like 1/cos^2(pitch) (1e6 at the bad samples), so the fp32 solve is at the mercy of the implementation; the CPU path happens to do better.

Rule: the quantity exists and the mapping is exact; what cannot be validated is the backend's fp32 arithmetic in its own ill-conditioned chart. The collector now takes a validation scope from the adapter (worker.py, `validation_scope`): Frax floating cells validate on the samples with chart condition at most CHART_CONDITION_MAX = 10 (about 1 sample in 100 excluded) and the cell records the counts; timing covers every sample. The threshold came from a sweep over the captured errors (retained relative L2 below 3e-4 at every batch). Do not widen the backstop for everyone to admit one backend's singular chart, and do not change the shared fixture: the other backends validate at those samples.

### 7.z54 Single calls pass but batched force calls fail: inspect every operand's sample stride (2026-10-17)

The installed-wheel acceptance probes exposed a shared generator bug across
NumPy, JAX and PyTorch: dynamics and gradients used force row zero for every
sample. Thirty robot/backend/operator combinations agreed with an FP64 oracle
deliberately fed row zero (worst scaled error 5.4e-7), while correct per-row
references differed by up to 0.23. Single calls were correct. This is an indexing
bug, not FP32 conditioning; agreement among backends sharing a kernel proves
neither the convention nor the math.

Select `d_f_ext + size_t(k) * 6 * NUM_BODIES` at the batched kernel boundary,
preserving null pointers. Use sample `k`, not `blockIdx.x`, because one block can
process multiple samples. Inner/device functions receive one force row and must
not offset again. Audit sibling consumers: integrator values and gradients had
the same missing offset. Do not change single-input timing kernels.

Regression inputs must vary every batched operand independently. The old force
test varied forces across bodies but repeated the same row at every sample,
masking this bug. Require distinct/repeated/zero forces, permutations, single-
versus-batch and per-row FP64 comparisons; CUDA tests also cover fewer blocks
than samples and null forces. Run real-robot numerical checks on the actual
downloaded wheel, not just a tiny smoke or the source checkout.

### 7.z53 A parser is only as right as its oracle matrix: two rotation-direction bugs invisible to every shipped robot (2026-10-16, URDFParser inertial origins and prismatic origins)

Symptom, relayed from GATO: the UR5e came out 7 to 10 percent off pinocchio on every inertia probe, and rewriting its three rotated inertial tensors into the link frame fixed it. Root cause in `Link.build_spatial_inertia`: the `<inertial><origin rpy>` rotation was never applied; only the translation's parallel-axis term was. The link-frame tensor is E^T I E with the parser's Featherstone E = R^T (equivalently R I R^T with URDF's R = Rz Ry Rx). The receipt never saw it because none of the ten shipped robots rotates an inertial origin.

A second bug fell out of the oracle written for the first: a prismatic joint whose `<origin>` is rotated mis-places its child in the homogeneous transform (the variable translation was rotated by E instead of E^T), while the 6x6 motion transform, and so every dynamics kernel, was right. fr3_finger_joint2 is exactly this case with a yaw of pi, and pi's rotation is its own transpose, so the one shipped instance could not show it.

Method that found both and keeps them found: pinocchio as the oracle over every URDF, two checks. Per body, the parser's spatial inertia against `model.inertias[j].matrix()` with the block order swapped (pinocchio is linear-first, the parser angular-first), fixed-joint children folded on both sides and parser-decomposed multi-DOF joints mapped through the link's frame. Per joint, the composed homogeneous transforms against `oMi` at random configurations, with continuous joints fed as (cos, sin) and a decomposed planar joint fed as pinocchio's [x, y, cos, sin]. Two things the oracle must respect: build pinocchio from the URDF with every rpy snapped to the quarter-turn grid the parser snaps to (a URDF that writes 3.14159 describes a robot 2.7e-6 rad away from the parser's; RBDReference's backend snaps the same way), and know which fixtures have no URDF oracle at all (helical, spherical and translation joints are parser extensions; pinocchio's URDF reader ignores a planar axis). The GRiD-level copy runs every shipped robot in seconds in the CPU lane (`test/test_urdf_oracle.py`); the parser repo runs the same over its fixtures.

Rule: when a relayed number is "N percent off on every probe", suspect a frame or rotation-direction error before a numerical one, reproduce it on a synthetic fixture that isolates the feature, and test the fix with the independent oracle, both ways round, before writing it down. A convention bug that is symmetric for the one shipped instance (yaw of pi, identity rpy) will pass every receipt until a new robot arrives.

### 7.z54 A tolerance table with a default fallback hides a misspelled key (2026-10-20, gen3 external forces and the mimic wrench mapping)

Symptom: on 2026-10-16 the gen3 cells of the two external-force CUDA modules failed their RBDReference-vs-pinocchio leg by 5e-3 absolute at output scale 7.5e3, while every other robot passed. The leg was left out for gen3 "until RBDReference adds a bucket". Measured on 2026-10-20 with wrenches on every body and every dynamics sample, gen3's residual is 1.2e-6 to 2.7e-5 relative to scale, inside the continuous-joint buckets RBDReference already had.

Cause: the modules passed keys the table did not have ("forward_dynamics", "f_ext_grad", "f_ext_grad_so"; the parameter-gradient module passed "fd"), and `get_tolerance` returned the 1e-7 default for an unknown key. gen3's bucket never applied because it was keyed on a name nobody asked for. The same fallback hid a second gap inside RBDReference: "inverse_dynamics_gradient" existed only as the gen3 override, so every other robot's gradient tests compared under the default with the same numbers by accident.

Fix: `get_tolerance` raises on an unknown algorithm and the module refuses an override whose algorithm has no bucket (RBDReference `tests/tolerances.py`, `tests/test_tolerances.py`); "forward_dynamics" and "inverse_dynamics_gradient" are real keys, the robots whose inverse-dynamics bucket is widened (gen3, h1_2) carry the same widening on forward dynamics, and the GRiD modules use the table's names. A strict lookup turned a silent default into a collection error, which is what found the second gap.

Second finding from the same measurement: the pinocchio oracle placed the project's per-body wrenches through its mimic-free joint-name list (`project_scalar_joint_names`), so on h1_2, whose mimic joints sit mid-chain, every body after the first mimic joint received its neighbour's wrench and the mimic bodies none (residual 1.4 relative). The f_ext gradient column already mapped every body by name through the mimic-inclusive `scalar_joint_names`; `_build_pin_fext` now does the same, `tests/test_external_force_equivalence.py` proves inverse dynamics, forward dynamics, ABA and the inverse-dynamics gradients with wrenches on every body of every robot against pinocchio, and the mimic exclusion of the pinocchio leg in GRiD's `test_cuda_fext_equivalence.py` is gone.

Rule: a tolerance lookup must be closed over a known key set. When a cell fails only on one robot by an amount far above that robot's documented round-off class, check which bucket actually applied before measuring anything.

### 7.z55 A float32 class is machine-sized: measure the noise at the states the cell visits, on the machine that misses (2026-10-20, g1 floating RK4 on the Jetson Orin)

Symptom: the sm_87 receipt (Jetson AGX Orin) missed g1-floating `integrator_rk4` dAB at high_velocity_accel, dt=0.1, on 2 of 7350 entries, at both tiers and both thread counts, while the RTX 5090 passes the same cell entrywise with margin. Nothing else on the Orin deviated.

Diagnosis in three CPU-plus-one-cell steps, none of them a tolerance edit. First, the integrator cell was rerun on both GPUs through a script that drives the test's own runner and prints norm_rel and the entry ratio per sample, step and thread count: only that one sample and integrator deviate (sm_87 norm_rel 1.45e-3, sm_120 4.06e-4), and 32 and 256 threads agree to the bit, so it is not a reduction-order race. Second, the fp32 noise model from 7.z31 with the 5090's measured class noise predicts a worst entry at 0.73 of the allowance, so the desktop class does not explain a 1.48x miss. Third, the forward_dynamics_gradient kernel itself was run on both GPUs at the four RK4 stage states of that sample (recomputed from the reference's Butcher table): at dt=0.1 the stages escalate from |qd| 10 to 567, and the stage-3 gradient_q block alone is 3.77e-4 norm_rel on sm_120 and 1.15e-3 on sm_87, with every other stage and the gradient_qd blocks bit-identical across the machines. The sm_87 code rounds the same float32 floating-Minv composition differently, and one extreme stage evaluation dominates the cell.

Fix: g1 joins `_FLOATING_FDGRAD_NORM_RTOL` with the bound the model gives from the sm_87 measurement (2.5e-3; sm_87 sits at 0.58 of it), the measurement written in the table's comment. The entrywise check still runs first and passes on sm_120.

Rule: a per-robot norm bound is justified by the machine's own measured class noise at the states the cell actually evaluates, not by the failing diff and not by the desktop's number. When a second architecture misses a cell the first one passes, measure the kernel's deviation per evaluation on that architecture before reading anything into the composed result. The two scripts live in the plan ledger (g1_rk4_diag.py, g1_stage_noise.py) and take a repo path, so they run unchanged on a Jetson.

### 7.z56 A non-smooth model term needs its derivative on every surface, or a consumer that linearizes at rest stalls (2026-10-21, smooth joint friction)

Symptom: a GATO user enabled joint friction on a TIAGo arm and the SQP controller returned the initial zero-torque plan on every tick; damping alone worked, friction alone stalled. GRiD emitted `b*qd + c*sign(qd)` with the documented derivative `d(c*sign(qd))/dqd = 0` almost everywhere. The linearization at rest saw no friction slope, every trial step was rejected by a merit function that evaluates the true term, and nothing in GRiD's tests could see it: every joint-dynamics sample kept `|qd| >= 0.5` so that the sign was locally constant and the analytic zero matched the finite difference.

Diagnosis: the derivative was right for the model and the model was wrong for the consumer. The place to fix a non-smooth term is the model, with the derivative carried on every surface it touches, not a guard in the consumer. The smooth model `c*tanh(qd/w)` has the slope `(c/w) sech^2(qd/w)` and the curvature `-(2c/w^2) tanh(qd/w) sech^2(qd/w)`, so the change reaches the value path (inverse dynamics, ABA), the first-order emitter (the velocity diagonal), the second-order emitters (the qd-qd triple diagonal of both idsva_so inners, which fdsva_so composes), the runtime table (a third row for the width), the bindings surface and the oracle.

Fix: `FRICTION_MODEL="tanh"` with `FRICTION_WIDTH`, default `"sign"` so every existing header is byte-identical (the byte gate's six default cells are unchanged; the two runtime-table cells gain one constant). The tests sample exactly where the old model could not differentiate: at rest and inside the width, on fr3 (friction plus a mimic fold) and floating iiwa14, with the reference pinned against its own finite differences at first and second order before the CUDA cells were compared to it. Two rules carry over. A derivative test whose samples avoid the non-smooth region proves nothing about that region; put a sample there. A second-order term added after a mimic fold must be added on the reduced slab with the reduced velocity, with one power of the mimic multiplier, because the fold already applied the rest.

### 7.z57 A submodule checkout that moves during a receipt dirties every shard that finishes after it (2026-10-23, 0.5.5 release receipt)

Symptom: the release receipt at the 0.5.5 tip ran six hours with 44 of 44 shards passing, and the final merge refused the result. Twenty-two wrapper shards, every one recorded between 10:32 and 11:21, carried `repo.dirty: true`; the eighteen recorded before 10:25 and the CUDA shards did not. `git status` on the recording tree showed the two peer gitlinks modified and nothing else.

Diagnosis: a waiter that merged the peer pull requests had then pulled inside `external/RBDReference` and `external/URDFParser`, moving both checkouts from the pinned branch tips to their merge commits. The trees are identical, so every test read the same bytes, but the plugin decides dirtiness with `git status --porcelain --ignore-submodules=untracked` and fingerprints a gitlink with the submodule's checked-out HEAD rather than the committed pointer, and it samples both when the session finishes. A shard that was clean when it started is dirty if the checkout moved before it ended, and its fingerprint no longer matches the commit the receipt names.

Fix: `git submodule update --checkout` put the pinned commits back while the run was still going; the shard in flight recorded clean because the sample is taken at its end. `SPLIT_RESUME` on the same run directory re-ran only the dirty rows through the 2026-10-10 dirty prune and kept the rest, about seventy-five minutes instead of six hours. The rules that follow: nothing moves a submodule checkout while a receipt records, a waiter that merges peer pull requests stops at the merge and never pulls inside `external/`, and a gitlink bump is a commit on the branch, which needs its own receipt in any case because the gitlinks are fingerprint paths. When a merge refuses at the end of a run, read `repo.dirty` and the gitlink commits in the per-shard receipts before anything else.

### 7.z58 A CI waiter gates on a check's status, never on its conclusion (2026-10-23, release lane)

Symptom: the waiter for the release pull request merged it seconds after the push, while the peer suites and the receipt verification on the new head were still running.

Diagnosis: the GraphQL status rollup reports an in-progress check run with an empty-string conclusion, not a null one. jq's `//` operator replaces only `null` and `false`, so a filter of the form `.conclusion // "PENDING"` passed the empty string through, the pending sentinel never appeared, and a unique list of `""` and `SUCCESS` read as green. The head had one commit over a fully green parent, the receipt commit, so no bad code reached main, but the rule is merge on green and the tag waited for the merge commit's own CI before it was pushed.

Fix: a waiter decides on `.status == "COMPLETED"` for every check (and on the `status` column of `gh run list` for workflows), treats an empty check list as pending, and only then reads conclusions, with `SKIPPED` and `NEUTRAL` accepted and anything else red. The companion rule is 7.z42: a waiter that cannot name what it is waiting for is not a gate.

### 7.z59 A kernel that calls a generated device function launches with that function's dynamic arena (2026-10-24, consumer kernels and the collision runners)

Symptom: two runners written in one night failed the same way, an illegal memory access on the first synchronize. One evaluated `config_free` next to `collision_distance` from a kernel launched with no dynamic shared memory; the other was a consumer unit that evaluated the end-effector pose and, in a second build, the collision verdict, launched with the pose's arena.

Diagnosis: every generated `_device` function that runs a batched pass (the multi-target extractor inside `config_free`, the pose chain-up, the dynamics passes) carves its scratch from the kernel's dynamic shared arena, `extern __shared__`, and the header states each function's requirement as `<ALGO>_DYNAMIC_SHARED_MEM_BYTES<T>()`. A launch that omits the third launch parameter, or sizes it for a smaller function, hands the device code an arena that ends before its scratch does; the fault lands on the first write past the end, far from the call that sized the launch.

Fix: a kernel that calls several generated functions launches with the maximum of their arena sizes, after `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` when that maximum exceeds the default. The collision runners take `MULTI_TARGET_POSITION_DYNAMIC_SHARED_MEM_BYTES<T>()` for the checkers; the consumer unit takes the larger of that and the pose's. The rule for a consumer author is in the integration guide: read the `_DYNAMIC_SHARED_MEM_BYTES` of every generated function the kernel calls, launch with the maximum.

### 7.z60 A float boundary test needs offsets the arithmetic can represent, not the next float (2026-10-24, margin-aware checking)

Symptom: the exact-boundary check of the margin rule, built from `nextafterf`, reported a hit at the margin plus one ulp as free.

Diagnosis: the checker tests `d^2 - (r + margin + r_obstacle)^2 < 0`. With radii 0.25 and 0.25 and a margin of 0.5 the sum is exactly 1; one ulp of 0.5 is 2^-24, which survives the first addition (0.75 has ulp 2^-24) and is then rounded away by the second (1 has ulp 2^-23, and the tie rounds to even), so the sum is exactly 1 again and the verdict is free, correctly for the number the arithmetic saw.

Fix: perturb by an amount every intermediate can represent, here 2^-21, four ulps of a metre, so the sum lands on a representable value above or below the threshold. The generated-code gate does not rely on such cases: it compares the warp and block verdicts with the distance surfaces outside a stated rounding band, and sweeps each configuration's own clearance from 1e-4 below to 1e-4 above, which is where a user's margin lives.

### 7.z61 A plant trigger list has to name the algorithm the plant actually consumes (2026-10-24, release receipt at 3afb7b3)

Symptom: the first 0.6.0 release receipt failed all 36 cells of `test_cuda_momentum_contract` with an nvcc error, `grid_plant` is not a namespace, while the CPU lane, the byte gate and the plant emission tests were green.

Diagnosis: the emission rule from ask E1 emits the `grid_plant` block when the resolved algorithm set carries a plant algorithm, and the list named `ccrba` but not `dccrba`. The momentum cost is the plant's full-state cost and is built on `dccrba`, so the contract runner, which generates with `algorithm_list=["dccrba"]`, received a header without the block. The CPU lane cannot see this: it checks which headers carry the block, not whether a runner that needs the block compiles, and the runners that do compile against `grid_plant` all use profiles that trigger it.

Fix: `dccrba` joins `PLANT_TRIGGER_ALGORITHMS`, with the docs, the changelog and the emission test following. The lesson for any opt-out rule: enumerate the consumers of the thing being dropped (here `grep grid_plant:: test/**/*.cu` and the sibling tests' codegen calls) and run one compile of each before the receipt, because a receipt-only discovery costs a full re-run when the fix lands in a fingerprinted path.

### 7.z62 Every runner probes the device architecture; a fixed default only works on the box it was written on (2026-10-24, Orin sm_87 receipt at v0.5.4)

Symptom: the last shard of the Orin receipt failed both cells of `test_cuda_mjx_tier_invariance` with `no kernel image is available for execution on the device`, after the other thirty-six shards passed.

Diagnosis: the test read `GRID_CUDA_ARCH` with a default of 120 and passed `-arch sm_120` to nvcc, while the sixty-one other compile sites go through `detect_cuda_arch`, which probes the first GPU and lets the variable override it. The test dates from July and had only ever run on the 5090; the sm_87 table row had no earlier receipt to catch it.

Fix: the test probes like the others. For the v0.5.4 receipt, whose tree cannot change, the shard is resumed with `GRID_CUDA_ARCH=87` in the environment, which is the override the test documents and gives the harness sites the same answer as the probe. Audit before any new architecture row: `grep -n '"-arch"' test/cuda_equivalents/test_*.py test/python_wrappers/test_*.py | grep -v 'sm_{arch}\|cuda_arch()'` must come back empty.

### 7.z63 Compile-pool peak ledger: a same-robot warm variant measured after its sibling is a near-free relink, and its tiny peak admits it concurrently next time

The Orin v0.6.0 receipt (10-24) died six minutes in and the box hard-rebooted
with no shutdown record. The pool had admitted warm00 (iiwa14, mb=8), warm01
(go2), warm08 (iiwa14, mb=64) and warm20 (iiwa14, mb=256) together because the
ledger predicted the two extra iiwa14 variants at under 1 GiB. Those numbers
came from the v0.5.4 run, where the pool happened to start them after warm00
had finished: the object cache made each a 15 s relink at 0.7 GiB, status
BUILT, so `report_pool` recorded them as real builds. On a cold cache the same
three iiwa14 specs are three full 14 GiB compiles, plus go2, about 56 GiB on a
61 GB Jetson with 2 GB of swap; the 10 GiB MemAvailable floor is checked only
at admission. Symptoms: `[pool] + ...` lines whose `avail` falls by tens of
GiB per minute, a log that stops mid-pool, `last -x reboot` with no matching
shutdown, and `~/GRiD/test/.split_suite/compile_rss.json` entries for
`warm:<robot>,mb=NN` keys far below their `warm:<robot>,mb=8` sibling.
Rule: a warm job's peak is a property of the robot family and the cache state,
not of the key, so a warm prediction must not fall below the largest recorded
peak of any key for the same robot. Until that lands in `compile_sched`, launch
Jetson receipts with `GRID_SPLIT_COMPILE_JOBS=2` (two full compiles fit with
30 GiB to spare). Cause confirmation needs the user: `sudo journalctl -b -1`
grep for oom or panic; the agent cannot read the journal.

### 7.z64 All-prismatic fixed tools reach previously hidden no-trig paths

HJCD G13 reproduces with a single prismatic joint and a fixed tool, each with
nonzero origin rotation and translation. The homogeneous transform list mixes
symbolic movable transforms with NumPy fixed transforms. Calling `.atoms` on
every matrix crashes when no earlier revolute transform short-circuits the trig
scan. Normalize each matrix to a symbolic matrix for the scan only.

Do not stop at removing the exception. The no-trig XI loader still emitted an
undeclared cooperative group `tgrp`, and passed element counts to a byte-copy
API. Use typed block loads. Mimic coordinate substitution reads folded scratch
even when all joints are prismatic, so both XI and homogeneous loaders need
the mimic fold on their no-trig paths. A one-DoF full-profile generation also
exposed an empty contraction-tile candidate set; the untiled width of one is
valid. CPU FK/Jacobian checks for the skew slider match an independent transform.
The direct CUDA gate passes pose/Jacobian, thread/warp FK, and thread-count
invariance for the slider and its negative-multiplier, nonzero-offset mimic
variant at 1/32/64/128 threads. A runner's target is a body index:
`NUM_JOINTS` is the reduced coordinate count here, so the last articulated
frame is `NUM_BODIES - 1`, not `NUM_JOINTS - 1`. Request the gradient explicitly
and use the named fixed-target entry points when checking the tool frame.

### 7.z65 A content key does not make incomplete-entry repair race safe

Both wrapper and consumer stores could rebuild after a missing binary, then
interpret a failed directory rename as evidence that another builder had
published a complete winner. The old incomplete directory could instead win
again. Metadata loss could also fail on a content hit before any repair.
Use shared completeness checks and a per-content lock whose inode is outside
the replaceable entry. Keep the old entry until publication succeeds, restore
it after a failed replacement, and propagate I/O errors. Use unique staging
and object temporary names even within one process. A process ID alone does
not distinguish concurrent threads. The same rule applies after the artifact
publish: `bykey` pointers and legacy identity-sidecar backfills also need private
temporaries. Barrier tests reproduced their rename races. Identity readers must
validate the JSON object type and must not turn permission errors into cache
misses; otherwise repair can hide a real access failure.

Consumer object names must retain the source suffix: `kernel.cu` and
`kernel.cpp` are distinct units even when their stems or bytes coincide.
Collision mesh bytes and resolution paths are request inputs, not just the
URDF text. Validate detected input changes before publishing objects as well
as the final artifact; rejecting only the final publication can leave a bad
object cached under an earlier key. Caller inputs must remain immutable:
before/after comparisons cannot rule out edits restored between the reads.

### 7.z66 Consumer extensions need ABI identity before lookup and private statics

A generated header and unchanged consumer source do not imply a reusable Python
extension. The interpreter ABI must enter the input pointer, content and per-unit
object keys before lookup. Checking only at prepared load leaves incompatible
content/object reuse open. `python_extension=True` declares the build up front;
the exported `PyInit_*` symbols validate the declaration before publication.
Native C artifacts do not need a Python ABI dependency. Prepared loads require
the recorded declaration but not a compiler. The focused fixture separates its
pybind `.cpp` unit from its generated-header `.cu` unit: including CUDA device
code in a `.cpp` unit makes nvcc select the wrong source language.

Consumer-only hidden visibility and GCC's `-fno-gnu-unique` keep function-local
template state private across robot modules. Explicit C exports and pybind's
initialization export remain visible. Do not copy this policy blindly to the
wrapper, whose dlsym/framework exports have their own contract. The consumer
test loads two robots in both orders in fresh processes, checks distinct state
addresses and independent writes, and inspects dynamic symbols.

Resolve the actual nvcc host compiler, not whichever `c++` happens to be first
on PATH. Compile and link must use the same selected driver. Preserve its driver
spelling (a `clang++` symlink can select different link behavior from `clang`),
record its binary and version, and distinguish GCC from Clang before selecting
GNU-only flags. Flatten nvcc prepend/append flags once so the compiler choice
and flags used by child processes agree with the recorded identity.

The full CPU oracle also exposed a naming assumption in the new mimic fixture:
URDF joints and links may share a name. Pinocchio frame lookup must request the
BODY frame explicitly, not search every frame type. Keep the inertia/FK
comparisons and their tolerances unchanged.

Both pointer and content hits must check agreement between ABI metadata and the
identity sidecar. Checking only prepared loads permits a fast build lookup to
return an artifact its own loader refuses. Fault injection into each file is
needed; a sidecar-only test does not cover damaged metadata.

Consumer paths are compile inputs too: nvcc receives an absolute source path and
`__FILE__` exposes it. Same basename, suffix and bytes in two directories must not
alias in pointer, content or unit-object keys. The compiled regression exports
`__FILE__` and checks both actual locations, not just key inequality.

### 7.z67 Separate feasibility margins must reach every tier and surface

Resolve a common margin and optional environment/self overrides once on the host.
Zero is an explicit override, never an inheritance sentinel. Pass the effective
pair to block, warp and native-capsule feasibility checks; the same per-side
margin must reach broad and fine tiers. Self inflation belongs to one member of
the pair, not both. Keep distance, normal and cost paths independent.

Replacing a templated scalar parameter with a value object can break inferred
template calls even if the object has a converting constructor. Put that argument
in a non-deduced context, and compile tests for inferred as well as explicit T.
Keep the trailing boolean in place so an existing self-toggle call is not silently
reinterpreted as another scalar. Test the consumer's environment-only plus empty-env
self calls against the combined call, and use independent raw clearances and
exactly representable boundary cases rather than relying on mutual agreement alone.

### 7.z68 Compose joint properties in the projection, not only the forward pass

A skew-axis joint and a mimic joint can each work alone while their combination
fails. The mimic RNEA force extraction still selected a single signed S row;
fixed-base mimic CRBA did the same for IC*S and both diagonal/ancestor S^T*f
projections. Use the full motion column, scaled by the mimic multiplier at each
reduced-coordinate projection. Preserve the existing cardinal emission rather
than changing its arithmetic during a targeted repair.

The all-prismatic two-body fixture gives an independent check: a mass-1 slider
and mass-.7 follower with absolute displacement q/2+offset have generalized mass
1+.7/4, not 1+.7/2 or 1+.7. Gravity projects with 1+.7/2. Test mass, inverse mass,
inverse/forward dynamics and ABA at rest and nonzero state/input, with thread
invariance. This fixture's zero q/qd derivatives do not prove nonzero curvature,
floating-base skew-mimic support or general skew-mimic gradients.

### 7.z69 Process death is not a caught publication exception

Fault injection that raises OSError exercises rollback, not abrupt termination.
Spawn a writer and exit it at each rename boundary while it holds the entry
lock, then recover from a separate process with bounded waits. The lock inode
must remain stable and the OS must release its ownership. A crash after moving
the previous entry may leave a missing entry and a `.replaced_*` backup; a crash
after installation leaves a complete winner and possibly a backup. Retry must
repair/adopt correctly without deleting reusable objects. This is recovery,
not durable atomic replacement or reader snapshot isolation. Do not purge
backups or shared caches automatically as part of a regression test.

### 7.z70 Header selection is a build input, not just a directory name

Hashing a caller's source and explicit header list misses unlisted transitive
headers and a new header earlier on the include path. Discover dependencies
with the actual compiler and effective flags on every consumer build lookup,
then hash selected paths and bytes per unit. A stored list alone cannot detect
a previously absent earlier match. Generated staging paths must be normalized
so a fresh generation directory does not defeat content reuse.
Retain the compiler-selected spelling as well as the resolved target: a new
symlink alias can change a header's `__FILE__` while its bytes stay identical.

Parse the compiler's Make format, including whitespace before the target colon,
escaped spaces and line continuations. nvcc leaves `#` and `$` literal, so do not
apply Make variable/comment evaluation or dollar unescaping. Its POSIX backslash
filename rewriting can yield an unreadable dependency; report that failure rather
than guessing or accepting an old artifact. Fail closed on preprocessing failure;
never return the old artifact as a fallback. Recheck before publishing objects
and the completed entry while inputs are immutable. This does not create a
filesystem snapshot. Prepared loading is a separate compiler-free operation.
Check each unit's own dependencies around its compilation and all dependencies
before artifact publication; rescanning every unit around every other unit makes
the number of preprocessor invocations quadratic without protecting that unit's
object any better. No stat-based digest reuse is needed for this reduction.
`-MM` deliberately omits system headers: compiler identity is not evidence that
all development packages stayed unchanged. Record that assumption explicitly.

### 7.z71 Cooperative barriers do not cancel restricted-pointer load reuse

GLASS fix `e537364` reloads values published by other threads through narrowly
volatile cooperative loads. An inlined restricted caller can otherwise reuse a
thread's earlier value across a barrier. The barrier remains necessary; volatile
does not grant arbitrary pointer aliasing or make an unsynchronized read safe.
The single-thread barrier specialization retains ordinary loads.

GRiD embeds the affected triangular solve, pivoted inverse and adaptive symmetric
eigensolve bodies. Test the generated header, not only the standalone dependency:
`test_cuda_glass_handoff.py` uses disjoint restricted inputs/arena/outputs, two
independent blocks, poisoned/reused shared and global scratch, FP32/FP64 independent
NumPy references and 1/17/32/64/128/256 threads. The existing robot PSD-clamp gate
checks the enclosing cost path. This does not certify other consumer algorithms
or pre-Blackwell hardware. A compiler-version field in a receipt describes PATH
nvcc; it must agree with the compiler selected by the actual build.

### 7.z72 Constant mimic joints have no input coordinate

A mimic chain ending at a fixed joint has a constant local coordinate, not a
scaled read from dense slot zero. Resolve its effective multiplier to zero and
retain the composed offset. Return/emit the offset before indexing q: zero times
an invalid read is still invalid, and zero times NaN is still NaN. The ordinary
transform fold and thread/warp FK must use the same rule; the latter previously
looked up target -1 directly.

The body still transmits ancestor motion and inertia. Omit only its zero local
derivative contribution, not the whole body traversal. A retained dense scatter
placeholder is not coordinate ownership. Test fixed leaders both before and
after the follower, chains, poisoned/empty q, and an independent rigidly locked
model. A constant-only FK pass does not establish zero-DoF support for every
dynamics routine; audit velocity reads and reduced-output writes separately.

### 7.z73 A tier name does not imply a full-shared layout

The plant-gradient kernel and binder kept every band in shared memory, but
advertised the integrator's tier-selected reservation. G1 FP32 carved 124256
bytes from an advertised 84128. A debug inequality using that same wrong sizer
does not repair the allocation. Give the full-shared surface its own exact
sizer and reject unsupported device admission; retain the separately validated
tiered integrator path. Composed callers must budget their own additional storage.

Use the common integrator scratch definitions rather than copying older
``nv+floating`` pose dimensions or a fixed 36-element spherical derivative slab.
Exercise the actual emitted carve with field-end writes, canaries and sanitizer,
and test both fitting and rejected public calls. Enabling debug layout also
exposed ``assert(expr<T, TIER>())``: wrap the whole expression in parentheses so
the preprocessor does not treat the template comma as a second macro argument.

### 7.z74 C ABI scalar arguments must match the selected precision

The six handwritten plant step/gradient/Hessian entry points declared gravity
and timestep as float, while the CAbi<CT> function pointer passed CT. FP32 tests
therefore passed and FP64 calls corrupted the scalar values without a linker
error. Match these parameters to T, just like their typed array arguments and
the generated launchers. Include the MuJoCo twins in the signature regression.

Test an actual FP64 binding against both the typed integrator and the reference;
a source-only declaration test cannot establish runtime agreement. The failing
iiwa gradient had reference agreement near 1e-14 through the integrator, but plant
errors near 1e17 through the mismatched C boundary. Keep this distinct from an
arena sizing defect or numerical tolerance issue.

### 7.z75 A constant body's placeholder slot is not a derivative column

A zero mimic multiplier removes local coordinate ownership, not the body. Skip
its local velocity reads, derivative columns and reduced force/tensor projection
before evaluating the expression. Multiplying an unrelated NaN or an invalid
empty-buffer read by zero is not safe. Preserve inherited motion, derivatives
and force transmission: removing the complete body traversal would lose the
inertial contribution of a rigid attachment.

Apply this rule to metadata job lists as well as scalar expressions. Frame
Jacobian and Coriolis columns exclude constant bodies; second-order folds cover
only active internal tensor cells. An empty fold has no jobs but still needs a
legal inert initializer in generated device storage. Topology allocation and
loading must use the same body-based query for mimic models, not a reduced
coordinate count that may be zero.

The constant derivative regressions compare with an independently locked robot,
use NaNs in an unrelated branch without sanitizing the owning branch, and pass
actual null q/v/a pointers when their lengths are zero. Output canaries and
1/17/32/64/256-thread checks complement memcheck and synccheck. Composed inners
need their own caller kernel for this thread matrix; a generated kernel's
explicit launch bound is not permission to launch it with more threads.

Keep the support claim bounded. These checks exercise ID gradients, frame
Jacobians/Jdot, body/world ID second derivatives, Coriolis and frame-velocity
cost pieces. They do not certify every zero-DoF dynamics wrapper, floating
constant-joint derivative combination or timing kernel. Generated zero-trip
timing expressions can still contain division by zero; do not suppress warnings
or infer support from a different inner's successful compilation.

The broader generation audit exposed the same error in homogeneous derivative
ownership and EE gradient/Hessian job lists. A retained constant joint must not
overwrite a real q owner's entry (including the floating quaternion block) or
create a Hessian pair. The empty pose-Hessian device test caught a real output
canary overwrite before this correction. Follow generation tests with actual
device calls: successful header emission alone did not detect that write.
The zero-DoF Euler plant-gradient call is separately checked at its emitted
32-thread maximum; this is not a blanket claim about all integrator modes or
Python empty-batch/empty-coordinate handling.

Do not stop at unchanged canaries: FP64 memcheck found an invalid shared read
through Minv/CRBA even though the zero-DoF plant-gradient numerical test passed.
CRBA emitted `s_M[0] += 0 * ...` into a zero-sized reduced matrix. Skip the
constant body's mass projection after propagating composite inertia. When an
active body's ancestor is constant, keep the spatial transport through that
ancestor but omit its reduced matrix entry. Use a nonempty locked-model control
as well as the empty call; a global early return would not test this distinction.

Filtering jobs can change which emission path a surviving column takes. The
pose-Jacobian disjoint-column path writes an unscaled axis; a lone non-unit mimic
job must still take the weighted path. A constant intermediary followed by a
cross-branch mimic with multiplier -0.5 reproduced a yaw derivative of +1 before
this correction. Test the survivor's scale, not just removal of the zero job.

The floating CRBA fold follows the same ownership rule: accumulate every body's
composite inertia, but omit a constant body's reduced projection. A constant
ancestor still transports an active descendant's force to earlier active joints
and the floating base. The bounded dynamics audit covers both precisions,
nontrivial base quaternion/velocity/acceleration and five thread counts against
independently locked models for CRBA, ID gradients and body/world second order.

When composing these tests, obey the selected entry point's contract. A kernel's
arena-byte query does not size a differently carved device wrapper. The optimized
fixed-base body-SO inner intentionally uses a transposed mixed-derivative block;
the generated public-output epilogue restores the public layout. Floating
body-SO also requires its gravity-Hessian global workspace even on a small model.
Supply that workspace and reuse the generator's epilogue in a composed audit;
do not transpose the oracle opportunistically or change production math to fix
an incomplete caller. Preserve failed harness evidence separately from defects.

### 7.z76 Coordinate identity is not physical identity or a prepared-artifact proof

The schema-1 descriptor owns coordinate/frame meaning, not inertia, actuation or
compiled-code identity. Changing mass should preserve descriptor ID while changing
artifact identity. A dependent joint has null owned slices even when its leader
owns slot zero. Test descriptor-only FK against an independent reference and hand
anchors; comparing two emitters from one wrong table is not enough.

Prepared consumer loading validates descriptor structure/digest, the embedded
header representation, and header/binary hashes. Parse the saved finite literal
grammar; do not regenerate headers or require URDF/compiler access to check a
prepared artifact. These hashes detect stale/mixed files, not an attacker who
replaces a complete coherent store. Check pointer hits, content hits, concurrent
publication winners and prepared loads, not just the first build.

Metadata is an additive generated fragment before the final suggested-thread
block. Strip only its marked block when proving prior algorithm bytes unchanged.
An independently emitted metadata-only header can compile with an ordinary host
C++ compiler; the complete grid.cuh remains CUDA and needs a `.cu` translation
unit (or an explicit CUDA language selection), even for a host-only accessor.

### 7.z77 Workspace views need composition tests, not just size equality

Share the ordered slots and scratch authorities with the production caller.
Resource-tier names do not identify storage: a shared tier can select deep
Hessian spill. Pair an explicit full/deep view with its evaluator flags and give
each concurrent invocation its own global slot. Capacity/alignment validation
does not establish that static plus dynamic storage fits the enclosing kernel.

Poison and reuse the allocation, keep other caller regions live, check guards and
run 1/17/32/64/256 threads. Gradient composition must initialize the full public
vaf extent. Menu bounds remain valid even when their weights are zero. An input
initialization loop followed by a single-thread override needs a barrier; the
workspace test's quaternion/activation initialization exposed this under
racecheck although its numerical checks passed. Fence between collective calls
when their scratch is reused, even if today's specialization happens to fence.

Use the agreed numerical policy. The extra strict entrywise FP32 diagnostic on
iiwa found near-zero cancellation in both the new caller and the byte-identical
stock-kernel output; it did not establish a binder regression. Preserve the
diagnostic failure, compare with the stock kernel exactly, and retain the pinned
consumer's tensor-norm Hessian criterion alongside its entrywise step/gradient,
symmetry, zero-block and finite-difference tests. FP64 keeps its tighter analytic
criterion. Do not silently relabel an exploratory diagnostic as a passed gate.

Include a branched runtime-transform configuration. Its stock plant-Hessian
launch query omitted the extra 36 scalars per retained body while the actual
carve included them; FP64 memcheck found topology writes beyond dynamic shared
memory. Resolve the launch count through the same layout authority. The composed
view was already sized correctly, so a successful composed call alone would have
missed the production-kernel defect. A manually composed transform loader must
also select the runtime-transform template flag; the default baked loader is not
the same operation in a runtime-transform header.

Separate cross-kernel rounding from nondeterminism. The extra branched FP64
runtime-transform composition test differed from the stock kernel in six entries
by at most 8.14e-20, while reference error was below 1e-15 and both storage layouts
and all thread counts were bit-identical. Brian approved a 64-epsilon relative
cross-kernel bound for this one fixture on 2026-10-30, with no absolute floor;
other stock comparisons remain exact. Independent oracle/finite-difference,
finite-output, poison/reuse and exact thread/storage checks are unchanged.
Negative controls reject nonfinite results, zero/nonzero differences and an
above-bound perturbation. Preserve the original diagnostic failures.

Historical Package 3 EE scratch evidence retained a known-warning disposition,
not clean sanitizer passes. The November 7 investigation in §1r supersedes the
constant-slot explanation. `test/ee_constant_slot_warnings.py` remains only for
interpreting those archived reports; new scratch acceptance requires zero
hazards and must not call that classifier to waive a finding.

### 7.z78 Fixed base does not mean affine coordinates

A fixed-base spherical joint retracts on SO(3). Do not select the affine
second-order path using only `floating_base`: use the independent manifold
blocks. Package 4 reproduced zero spherical d2Integrate and missing plant
position-row curvature, then checked the repair against Pinocchio derivatives
and finite differences of the moving gradient. Test the minimum single spherical
joint as well as shifted/mixed blocks. Its topology has one joint, four stored
coordinates and three velocities; topology subspace queries must use joint IDs,
not `range(nq)`. The public shared/spilled pool authority must also cover the
minimum model's retract scratch, not merely larger typical robots.

The plant tensor differentiates moving-basis G; it is not a fixed-chart or
shooting-defect Hessian. A scalarized fixed-chart finite difference and a
nonzero antisymmetric moving-G component make this distinction executable.
For differences near identity, direct `(1-cos(theta))/theta**2` can cancel well
above 1e-8. Compare independent matrix series and Pinocchio, use stable
coefficients, and do not enlarge tolerances to accommodate the cancellation.

### 7.z79 Standalone thread primitives do not prove composed callers

The Package 4 scalar transform passed standalone divergent-lane tests but gave
incorrect FP32 matrices in a suffix caller that selects between local and shared
transform pointers before thread GEMM. The legacy helper passed. Memcheck,
racecheck, synccheck and initcheck all reported clean: none is an arithmetic
oracle for register/local-value reuse. Independent descriptor-only FK caught it.
Forcing inline, initializing the local output, adding an output restrict qualifier
and consolidating return sites did not fix the reproducer. A scalar device-call
boundary, a private always-local input copy, and a private plain multiplication
each passed. This isolates an optimization-sensitive composition, not a general
proof of a GLASS or compiler defect. Keep the scalar writer call boundary and
the permanent actual-shape suffix regression; do not silently replace consumer
GEMM, require an extra full-q copy, or waive the failed arithmetic.

The tested seven-joint FP32 caller used 96 local bytes versus 32 for the legacy
helper (registers 62/64 versus 56); the 32-joint caller used 62 versus 66 registers
but retained the extra local storage. These are resource measurements, not
timings. Consumer acceptance and a separately authorized focused runtime check
must resolve whether the new path is suitable for production adoption.

Root cause found 2026-10-31. The failure is not FP32-specific and not a GRiD
emitter defect: a standalone 241-line reproducer with no GRiD or GLASS include
(docs/open-tasks/z79_restrict_select_miscompile_2026-10-31/repro.cu) fails the
same way in FP32 and FP64, nondeterministically between two repeats of one
launch, with `-Xptxas -O0` still failing and `-G` passing, so the fault is in
nvcc 13.2's NVVM stage. The enabler is `__restrict__` on the B operand of the
single-thread product: with the writer inlined, the noalias scopes let the
optimiser treat the writer's stores to the local array as unrelated to the
loads through B, which is that array on one path of the local-or-shared select
(twelve fewer `st.local` in the failing PTX). Removing `__restrict__` from B
alone on `gemm_impl_ct` (GLASS gemm.cuh line 325 at 9a24f37) makes the inlined
writer pass at 56 registers and 32 local bytes; removing it from A or C alone
does nothing; the full-q `joint_transform` route passes in the same pattern.
Fix lands in GLASS (handoff_to_glass_restrict_select_miscompile_2026-10-31.md);
GRiD keeps the boundary until the re-pin, then removes it and relies on the
suffix regression, which fails without the boundary on the unfixed GLASS.
Lesson: a read operand that a caller may select between address spaces or
objects must not be `__restrict__`; this is the third restrict incident on this
toolchain after 1g and the GATO bdsv case.

Fixed upstream 2026-10-31. GLASS `ef4533c` (receipt `6a82320`) declares no
`__restrict__` on any parameter of its own functions and carries the
regression (`test/cuda/test_select.cu`, both precisions); GRiD re-pinned to
`6a82320` and removed the `__noinline__` boundary from `joint_transform_scalar`
(5f3f219). The GLASS agent reproduced the class on sm_120 / CUDA 13.2, sm_87 /
CUDA 13.2 and sm_72 / CUDA 11.4, so it is long-standing NVVM behaviour, not a
13.2 regression. Verified on the re-pinned wheel: the suffix regression passes
in both precisions, and HJCD's Package 4 probe (Panda and the 24-joint high
fixture; build, check and prepared modes) passes with the HJCD suffix kernel
losing its call frame: Panda FP32 48 registers / 64 stack bytes to 56 / 0, FP64
80 / 176 to 94 / 40; high24 FP32 56 / 64 to 72 / 0, FP64 88 / 176 to 144 / 40.
The FP64 register growth lowers that probe kernel's thread ceiling (Panda 768
to 640, high24 640 to 384); the solver kernels are unchanged. Whether the
inlined writer is faster is the timing night's question, not a correctness one.
Policy for GRiD's own emitters stays: no `__restrict__` on a read operand a
caller may select between address spaces or objects.

### 7.z80 A consumer-probe wave does not run the equivalence runners

Found 2026-10-31 by the Package 6 skew revolute mimic fixture: its CUDA test
failed to compile with "statement may not appear in a constexpr function" at
the generated `joint(int id, joint_record &)` accessor. The accessor has a
`switch` body and is `constexpr`, legal from C++14 on; the equivalence runner
harness (`cuda_harness._linalg_backend_compile_flags`) and eleven test files
still compiled with `-std=c++11`, a cuBLASDx-era pin. Every generated header
failed the same way (iiwa14: 101 errors under C++11, none under C++17), so the
whole `cuda_equivalents` domain had been red since d559d3e (Codex Package 1,
2026-10-26) and nobody saw it: the wave closed packages on exact-wheel
consumer probes, which compile with the consumers' own C++17 flags, and no
receipt or split-suite run happened between 10-24 and 10-31. Two generator
comments (`_constants_arena.py`, `_plant.py`) recorded the C++11 single-return
rule the accessors broke. Fix: the runners compile with `-std=c++17`, the
header's documented standard; the accessors are an accepted public contract
and stay as they are. Lessons: a generated construct that raises the language
floor must be checked against the harness standard, not only against consumer
builds; and a wave that changes codegen must run at least one equivalence
shard before a package closes, whatever the probes say. The two-pass receipt
would have caught this on pass one, at the cost of a pass.

### 7.z81 An opt-out that does not change the header is in the input key, not the content key (2026-10-31, strict_collision)

`build_artifact(strict_collision=False)` is recorded in the code options only when
a consumer opts out, so it is part of the artifact's input key. It is not in the
content key unless the spherizer actually took a different route, because the
content key hashes the generated header and the consumer's units, and a spherizer
that raised no warning generates the same header either way. A CPU test that asserts
`lenient.content_key != strict.content_key` for a model without mesh trouble is
asserting the wrong key; the right assertions are a different input key and the
same content key. The same holds for any switch whose effect is "fail instead of
warn": it changes what can be built, not what was built.

Two harness conventions from the same day. First, a CUDA test that compiles its own
probe goes through `test/cuda_equivalents/executable_cache.py::cached_nvcc_executable`
with `sources=[runner]`, `include_dirs=[dir holding grid.cuh]` and every nvcc flag
except `-I`, `-o` and the source path; the key follows the quoted-include closure
through the include directories, so the generated header's bytes are in it, and a
second receipt pass or a sweep reuses the executable. Hand-rolled `subprocess.run`
nvcc calls cost the second pass every compile again. Second, helpers shared between
CPU tests and GPU suites (the descriptor-only forward kinematics, the manifold
oracle, the constant-joint fixture robot) live in helper modules under
`test/cuda_equivalents/`, where the split driver's helper-import rule fingerprints
them into every shard that imports them. Importing a test module for its helper
needs a hand-written special case in `run_split_suite._module_fingerprint_paths`,
which is exactly what rotted last time.

### 7.z82 A lifetime probe must be process-local; device-global free memory moves under a shared GPU (2026-11-01, collision environment runner)

The environment runner's lifetime check compared `cudaMemGetInfo` free memory before
the owned environment was built and after it was destroyed. Free memory is a
device-global counter: the receipt runs two GPU shards side by side, and a sibling
shard's allocations between the two readings failed the check in pass 1 of the
0.7.0 receipt (deltas of 256 KiB and 2 MiB, both cases, the shard that overlapped
another cuda shard and a wrapper shard). The runner passes alone and failed five of
six runs next to a process that only allocates and frees.

The probe now captures the environment's four device pointers before destruction,
confirms each is `cudaMemoryTypeDevice`, and after destruction confirms each reports
`cudaMemoryTypeUnregistered` from `cudaPointerGetAttributes`, queried before anything
can reuse the address. That is process-local and deterministic. The same rule applies
to any runner: never compare `cudaMemGetInfo`, `nvidia-smi` memory or any other
device-wide counter across a window in which another process may run; a receipt
shard always has to assume a neighbour.

### 7.z83 A Jetson receipt ends with the merge refused, not with a failure (2026-11-02, Orin sm_87 at 0.7.0)

The Orin recorded the 0.7.0 collection at the receipt commit in 24 hours, 82
shards, 2056 ids, one expected racecheck skip, and the driver still exited 1:
its final `gpu-proof merge --verify-inputs` refuses the unsigned shards that
`--gpu-proof-signing-backend none` produces, and because the merge failed the
driver never wrote the receipt, the header-key ledger or the durations. A
watcher keyed on the exit code reports the run dead; the shard board above the
merge line is the truth to read first.

The landing is done on the desktop, where the signing key is: copy the run
directory's `receipts/` (the shard receipts and the 41 `*.header_keys.jsonl`
sidecars, 4 MB without `compile/`), branch from the release tip, `gpu-proof
merge --out receipts/gpu-proof-sm87.json --repo .` over the shard receipts,
then build the ledger with the driver's own `aggregate_header_keys` after
pointing its module-level `HEADER_KEYS_PATH` at
`receipts/gpu-proof-sm87-header-keys.json` (load the module through
`importlib` and register it in `sys.modules` before `exec_module`, or its
dataclasses fail to resolve). Commit the receipt and the ledger together before
`make verify-all`: the release policy refuses a dirty verification tree, and an
untracked receipt is dirt, so the verify fails on both architectures until the
commit exists. The primary ledger `test/gpu-proof-header-keys.json` must stay
untouched by the secondary landing; check `git diff --stat` on it.

Fixed 2026-11-03: `shard_receipts_unsigned` and `merge_command` in the driver
merge an all-unsigned shard set with `--unsigned`, verify it with
`--allow-unsigned`, and still write the durations and the ledger; a mixed set
is refused before the merge; `run_gpu_proof.sh` never publishes an unsigned
receipt and prints the desktop re-sign command; CI verifies every committed
secondary receipt with `receipt_integrity.py --verify-all`.

### 7.z84 A convention twin's gradient must be checked against its own value, block by block (2026-11-03, mjx integrator_gradient)

The MuJoCo-convention twin of `integrator_gradient` had only ever been checked for
packing against the numpy surface. The first ambient finite-difference test of a
loss through it (the floating integrator VJP work) failed on the quaternion slots,
and the guess "the chart map is wrong" was wrong: probing the twin block by block
showed its configuration rows exact in the world-linear, local-angular chart
(8e-11) and its velocity rows off (angular columns of d qd_{k+1}/dq by 7e-2, the
qd block by 1e-2). Rules: when a new VJP disagrees with finite differences, split
the chain and test each piece against finite differences of the kernel's own
value in its own chart before touching the maps; a twin that passes a packing
test and a tier-invariance test has not been validated numerically. Both
surfaces now refuse the floating-base mjx integrator backward until the twin's
velocity block is fixed.

Resolution (2026-11-03, evening): two defects, one semantic. (1) The integrator
and plant_step VALUE kernels reordered only the quaternion and fed the raw
world-frame base velocity and force into the pin dynamics as local quantities,
while the gradient kernel converted its inputs: the twins computed different
functions, so no gradient could match the value. (2) The gradient transform
applied the plain G reframe to the velocity rows ("a velocity output, no omega x v
term"), but MuJoCo's step is `qvel += dt * qacc` with the MuJoCo-frame acceleration,
whose base-linear block is `R (a + omega x v)`; the two differ by `dt R (omega x v)`,
first order in dt, and its derivatives are exactly the measured residuals
(`dt R ((e_a x omega) x v)` on the rotation columns, `dt R (omega x R^T e_a)` and
`dt R (e_a x v)` on the velocity columns). The bottom rows are now `[dt Fq | I + dt Fv
| dt Fu]` with F the validated fd gradient transform, which also fixed the numpy
Hessian for free (complex step through the gradient). Lesson: a convention twin
needs its semantics written down as the reference library's own step
(`mj_Euler`), not derived from "what kind of quantity the output is"; and a value
kernel that converts only part of its inputs is wrong even when its packing test
passes, because the joints-match-pin check at 2e-3 never looked at the base rows.

### 7.z85 Pinocchio's LOCAL_WORLD_ALIGNED frame derivatives hold the frame origin fixed (2026-11-03, frame velocity and acceleration derivatives)

The reference's `frame_velocity_derivatives` / `frame_acceleration_derivatives`
(world-origin Plücker form, `dA_k/dq_j = A_j x A_k` for every column at or
below j) matched chart finite differences of the reference's own
`frame_velocity` / `frame_acceleration` to 1e-9 on every robot of the
manifest, mimic and floating included, and matched Pinocchio's
`getFrameVelocityDerivatives` / `getFrameAccelerationDerivatives` to 1e-15 in
LOCAL and WORLD, yet disagreed with Pinocchio in LOCAL_WORLD_ALIGNED by O(1)
whenever qd was nonzero. The hypothesis "Pinocchio differentiates with the
frame origin held fixed" was testable in one line: `pin + [w x dp_f/dq; 0]`
(and `[wdot x dp_f/dq; 0]` for the acceleration) reproduced the reference to
1e-13. Pinocchio's LWA q-derivatives are the WORLD derivatives shifted to the
current origin; the derivative of the function `q -> v_lwa(q, qd)` also moves
the origin. GRiD keeps the derivative of the function (it is what a task-space
constraint Jacobian needs and what finite differences through the chart give)
and the Pinocchio backend converts before the comparison. Rules: when an
oracle matches its own chart finite differences but not the external library
in one frame only, suspect a definitional difference in that frame before a
bug, and write the suspected correction as a numerical test; and never make
the external library's convention the oracle's by default when the project's
own finite differences disagree with it.

### 7.z86 A ratio of one hides the power of alpha (2026-11-03, joint dynamics on mimic followers)

The damping and friction fold of a mimic follower carried a single power of alpha
(`tau_l += alpha*b*qd_l`) for a year, with the reference, the generator, their tests
and a docstring agreeing that this was intentional. Every test ran on fr3, whose
finger follower has a multiplier of exactly one, where `alpha` and `alpha^2`
coincide; the tests were also built from the same formula they checked. The physical
fold is `alpha^2 b qd_l + |alpha| f sign(qd_l)` (the follower's own torque, projected
through alpha; the congruence `G^T B G`), and the single-alpha version injects energy
on a negative ratio. Lessons: (1) a convention test needs a parameter value at which
the candidate conventions differ, here a ratio other than one and a negative one;
(2) an expected value built from the implementation's own formula is a regression
lock, not an oracle, so prefer a witness that involves no reduced-coordinate
convention at all (the projection of a full spanning tree that carries the quantity
itself) plus an invariant (dissipated power non-negative); (3) Pinocchio ignores
`model.damping` in rnea and aba, so joint dynamics has no external oracle and must be
pinned this way. Witness: `RBDReference/tests/test_joint_dynamics_coupling_fold.py`,
`test/cuda_equivalents/test_cuda_polynomial_coupling.py::test_coupled_joint_dynamics_match_reference`.

### 7.z87 A smoke runner's hardcoded thread count can exceed a production kernel's launch bound, and only cudaGetLastError says so (2026-11-03, multitarget runners)

The multitarget runners launched the production `*_kernel<T, TIER_SHARED>` with 128
threads. The generator sizes `MAX_PERF_LEVEL_THREADS` from the topology, and
`__launch_bounds__(tier_max_threads<TIER>())` makes it a hard cap: a four-joint branched
chain gets 96, the launch fails with cudaErrorInvalidValue, the output buffer keeps its
zeros, and `cudaDeviceSynchronize` reports nothing because a launch-configuration error
is not a sticky device error. The runner's tier self-check then blamed the kernel
("tier non-bit-identical 2.4e-1"). The production host never hits this (it clamps
through grid_host_clamp_threads), and the shipped robots all cap above 128, so only the
tiny synthetic chains of the coupling tests exposed it. Rules: a runner that launches a
generated kernel clamps its thread count to `grid::tier_max_threads<TIER>()` (or the
host clamp) and checks `cudaGetLastError()` right after the launch; a "tier mismatch"
where one tier is all zeros is a failed launch until proven otherwise.

Found on the way: a polynomial follower whose leader is not on the anchor's chain (the
cross-finger coupling of a gripper) is a lone Jacobian job, and `group_jacobian_jobs`
took it for an unscaled single job because the placeholder multiplier compares equal to
one. Test the kind (`_alpha_is_variable`), never the placeholder's value. The branched
chain of `polynomial_coupling_model.py` (`branched=True`) is the witness.

### 7.z88 Runtime parameter readback follows model ownership, not registration names (2026-11-05, armature audit)

The initial runtime-armature implementation cached reported values in a Python
dictionary keyed by registration name. That is not the owner of the device table:
two contexts of one artifact have independent tables under the same name, while
different aliases may share an artifact's default context. CPU diagnostics using
the actual RobotHandle methods with fake runners reproduced both mismatches and
readback after close. The repair reads through the admitted native context.
Fixed and floating iiwa GPU regressions cover independent contexts, NumPy/JAX/
PyTorch aliases, re-registration, direct native updates, rejected-update epochs,
close and independent Minv results. Memcheck and synccheck pass on those cases.
The later baked/runtime regressions also cover different-artifact rebinding,
backend views keyed by the loaded artifact rather than the rebound name,
runtime mutation between PyTorch forward/backward, and fresh-process prepared
initialization with compilation forbidden. The narrower ownership tests alone
do not establish these properties.

Use owner-backed native readback, or a state object whose identity and lifetime
exactly match the native owner. A name, a metadata dictionary and a raw reusable
context address are not sufficient identities. Cover independent contexts,
aliases, different artifacts, native updates and close/recreate. Validate shape,
finite/nonnegative values and supported slots at the native boundary as well as
the Python boundary; the initial reference setter accepted nonfinite values and
the Python setter accepted negative armature. Rejected input must not install
data or advance the model epoch. A device write failure after validation is a
different case and must retain conservative autograd invalidation. Validate
before converting to the kernel precision as well: a negative or unsupported
tiny value can otherwise become zero, while a large finite value can overflow.

The full CPU lane also caught a missing option in both backend registration
signatures. The root API forwarded `runtime_armature`, but JAX and PyTorch
rejected it before reaching the common registration path. Exercise construction
through every advertised entry point, not only backend lookup of a NumPy-built
artifact. The existing forwarding referee caught this omission without a GPU.

### 7.z89 A diagonal dynamics addition must reach energy and coordinate ownership (2026-11-05, armature audit)

Adding armature to CRBA changes the reference kinetic energy automatically,
because it computes `0.5 * qd.T * M * qd`. The generated energy routine instead
sums body spatial energies and initially omitted the rotor term. Fixed iiwa and
floating Go2 GPU regressions reproduced a zero energy increment after installing
nonzero armature. Fixing only `energy_device` did not repair the public kernel:
its spill-aware epilogue computes energy separately. Both now call one rotor-term
emitter. A CPU regression checks the device, ordinary kernel and single-timestep
kernel bodies. GPU checks on iiwa, floating Go2 and mimic fr3 at 1, 32 and 128
threads agree with the reference and reconstruct kinetic energy from the inertial
regressor plus `0.5 * sum(a * qd**2)`. The regressor itself stays unchanged.
Those nine cases also pass memcheck and synccheck without reported errors.
Test total kinetic energy with nonzero armature, not only ID, FD and Minv; audit
each public execution path rather than assuming it delegates to a device helper.

Similarly, a body's velocity placeholder is not evidence that it owns an armature
parameter. A parsed zero-DoF constant-mimic fixture produced armature slot `[0]`
despite `nv=0`. Derive supported slots from independent coordinate owners,
excluding constant bodies, floating-root and spherical blocks. Include empty
coordinate and floating constant-body controls; an ordinary one-joint fixture
can hide a bad placeholder by aliasing its valid slot zero.

### 7.z90 Dense fallback output is not symmetric-upper storage (2026-11-05, armature acceptance)

The mimic/spherical Minv fallback inverts CRBA into a full dense matrix. Ordinary
Minv recursion returns only the upper triangle, with a zero lower triangle.
The Python output adapter reconstructs a symmetric matrix by adding the buffer
to its transpose and subtracting its diagonal. A full fallback buffer therefore
doubles every off-diagonal entry. Nonzero-armature FR3 acceptance reproduced
this at 1, 32 and 128 threads; baked and runtime modes agreed with each other
but disagreed with the independent reference. The defect is not specific to
armature. Control-input autograd also consumes the adapted Minv.

Normalize the fallback to the documented storage contract immediately after
inversion: a block-stride loop clears the lower triangle, followed by the
existing block synchronization pattern. No new scratch, allocation, backend
branch or inversion algorithm is needed. The scalar recursion is unchanged.
The numerical matrix is unchanged in its authoritative upper triangle.

Test the raw native buffer as well as the public matrix, compare with an
independent inverse, and assert M times Minv is identity on mimic and spherical
models. Comparing backends to the same adapted NumPy output would accept the
bug. Likewise, checking the control-input gradient against that same faulty
public Minv is circular; use the independent CRBA inverse. Keep these tests
separate from armature mode parity and include zero-armature builds.

During the combined branch merge, the incoming polynomial CUDA test still
expected the old dense fallback buffer. Preserve its independent dense oracle,
but first assert the raw lower triangle is zero and reconstruct symmetry once.
Do not restore dense kernel storage merely to satisfy a stale test, or drop the
storage assertion while adapting it. The cold resource pilot exposed this test
mismatch; a failed correctness leg is not usable throughput evidence.

Choose thread counts from the compiled kernel ceiling, not the hardware's
1024-thread maximum. This spherical fixture reports 96 for Minv: the native
host wrapper clamps a request for 128, but the direct JAX FFI launch honors
the request and CUDA rejects it. The regression exercises 1, 32 and the
reported ceiling (capped at 128), rather than counting a clamped host call as
128-thread evidence. The host/direct-launch policy asymmetry is a separate
follow-up; this repair does not change admission or raise a resource limit.

Construction/cache acceptance also needs a stable source snapshot: changing
even code comments during a live run can invalidate its input-cache identity.
A test that forbids rebuilding then correctly fails. Preserve that diagnostic
and rerun against fixed inputs; do not remove the no-compilation assertion.

### 7.z91 Parameter sensitivities must use one admitted model (2026-11-06)

The armature sensitivity is `-Minv[:, slots] * qdd[slots]`. Its short formula
does not make two separately admitted wrapper calls safe: a setter between
forward dynamics and Minv would mix two physical models. Reuse the FD inner's
inverse scratch in one kernel under one context admission, with a barrier before
reading it. Test against parameter finite differences with nonzero loads, not
only another implementation of this formula. Include floating mimic coordinates,
independent contexts and runtime inertia composition. Identification remains
opt-in; do not enlarge ordinary dynamics workspace to hold a dense regressor.

The thread-override follow-up in 7.z90 now uses the existing kernel-specific
clamp on direct Torch/JAX launch sites too. A 1024-thread request must execute
correctly at the lower compiled ceiling. This is launch normalization, not a
raised resource limit or a performance measurement. Keep generated launch edits
in `wrapper_body_gen.py`; the remaining hand-written launches use the same helper.

### 7.z92 Runtime inertia must reach centroidal consumers (2026-11-06)

The armature composition audit scaled the installed link inertias and compared
energy with independently updated reference inertias. FD and its sensitivity followed the
updated table; energy did not. `centroidal_inner` read the immutable inertia
region of `d_XImats`, bypassing the runtime table used by dynamics. Both energy
surfaces and CoM/momentum share this inner. Runtime builds now read its mass,
first moment and angular-inertia entries from the existing ten-parameter table;
baked emission, scratch layout and serial/per-body parallelism are unchanged.
Nonuniform body scaling distinguishes a real CoM update from a uniform mass
rescaling that would leave CoM unchanged. Test energy, momentum, CoM and its
derivatives against independently updated reference body inertias.

### 7.z93 A kernel tier is not an inline-helper arena (2026-11-06)

The new armature helper initially documented the FD kernel's shared-memory size
as its allocation requirement. Source audit found that even `TIER_SHARED` can
choose a surgical Minv-F spill on a larger model, while this collective helper
keeps its complete inner scratch in shared memory. Those arenas are not
interchangeable. The helper now exposes its own exact unspilled byte count,
including its qdd staging, using the existing aligned arena-size calculation.
Callers must admit that requirement plus their static storage; the separate
kernel/host API supports workspace-backed execution. Keep a forced-spill CPU
size regression, a numerical workspace-backed kernel test and native-helper
checks using the exact published allocation, not an oversized arena that masks
an accounting error.
Opt-in allocation gates must also include a new kernel in the workspace-user
list, not just allocate its output; otherwise a gated consumer can receive a
null spill workspace even though an ordinary wrapper build passes.

### 7.z94 Release the GIL around admitted parameter sensitivities (2026-11-07)

The barrier-coordinated armature setter/sensitivity test passed normally but
stalled under memcheck with one Python thread in each native call. The identical
C ABI called through ctypes, which releases the GIL, passed the same assertions.
The generated pybind sensitivity now uses the existing GridNoGil guard. Capture
input and output pointers before releasing the GIL, retain their Python owners
until return, and perform error conversion after reacquiring it. Do not access
Python array methods inside the released scope. A CPU emitter regression pins
that boundary; the unmodified numerical interleaving test must also pass both
memcheck and synccheck. Preserve the failed diagnostic rather than treating a
normal unsanitized pass as sufficient. This does not make shared staging buffers
safe for simultaneous compute submissions: concurrent pipelines use separate
contexts, while mutation is serialized by the existing exclusive admission.

### 7.z95 Rounded allocation sizes do not align a caller-owned slab (2026-11-08)

The generated device pool rounded each allocation to 256 bytes but accepted an
arbitrary base and cursor. Every subsequent allocation inherited a misaligned
base. The generated-allocator regression now rejects all 255 nonzero residues
of either base or cursor, checks exact-capacity allocation and verifies refusal
leaves the cursor unchanged and clears the result pointer. Size rounding and
capacity addition also need overflow-safe checks before pointer arithmetic.
Keep these checks at allocation time, not in numerical kernels. Do not pad every
shared slot: typed arenas promise natural alignment, while a stronger inner
contract must establish its own alignment and reserve the required headroom.

### 7.z96 A root-only free-flyer is not a one-coordinate robot (2026-11-08)

The single-body floating fixture has one body, seven stored positions and six
velocity coordinates. Its body-level S helper returns a root sentinel, not a
valid scalar spatial-axis index. Inverse-dynamics force projection and the
initial gradient cross-product pass used that sentinel in dof loops, producing
wrong bias forces and A even though mass matrices and B looked plausible.
Those two root-only paths now use the six explicit linear-then-angular axes.
Permanent tests compare full values and discrete A/B to independent offset-COM
Newton--Euler/SE(3) equations, with each force axis, nonzero rates, two timesteps,
both precisions, thread variation, repeats and strict sanitizers. A/B must use
the same fixed nominal output chart; an acceleration-only check is insufficient.

The same fixture exposed a host topology upload that copied the reserved count
(seven ints) from an inferred-size six-int initializer. Explicit array capacity
now zero-initializes any reserved tail. CPU regression checks copied capacity
against the host extent on scalar, floating, mimic and root-only models. Device
memcheck alone cannot establish that a host source extent was valid. Keep body,
position, velocity and reserved-capacity counts distinct in both code and tests.

### 7.z97 A compile-pool limit does not limit inline compilers (2026-11-08)

The primary receipt could run three prewarm jobs and two test shards together.
Each shard could start its own multi-unit wrapper build outside the RAM-aware
pool. Reducing only the pool's worker count left that overlap intact; a quiet
GPU was not evidence of enough host RAM. The candidate also had no local peak
ledger, and its private correctness caches were not the receipt's defaults.

The primary launcher now selects serial resource phases: one prewarm worker,
then one test shard, with two wrapper compiler units. Strict admission checks
the first job too, retaining the legacy progress exception only for other
profiles. A resource refusal preserves results and leaves PAUSE for explicit
resume, never a passing row or reduced collection. CPU regressions cover exact
admission boundaries, memory pressure between shards, prewarm drain, pause and
resume. Measure the whole worker session/process tree, not just GNU time's
largest descendant. Estimates plus a host reserve reduce risk; they cannot
guarantee against a larger unmeasured build or later external memory pressure.
Do not confuse shard serialization with internal test serialization: the
consumer artifact race regression intentionally starts two builders. Preserve
that coverage and account for all descendants in the whole-shard allowance.
The fresh-checkout live probe also caught a missing parent directory when
persisting the first measured peak. Ledger writes now create that directory;
a CPU regression starts from an absent nested path and verifies reload and
the retained peak after a cheaper build. GPU test success alone does not prove
the reporting/ledger phase completed successfully.

### 7.z98 Parameter narrowing and flush-to-zero must agree with readback (2026-11-10)

A positive armature value can be finite before conversion yet disappear in a
float kernel, either during narrowing or under flush-to-zero compilation.
Validate the original input against the selected precision's smallest normal
value before changing the model epoch or device table. The Python constructor,
Python setter and native Runner must agree. Typed native table setters also
reject subnormal entries. Test zero, the smallest normal value, a subnormal and
a value that rounds to zero, including unchanged readback and epoch on rejection.
Rebuild the native extension before exercising a changed C++ validator: an
editable Python checkout does not rebuild the already loaded extension.

### 7.z99 Mixed joint families must compose their motion subspaces (2026-11-10)

The fixed-base ABA dispatch chooses the spherical path for the entire robot,
not only the ball joint's level. Its scalar-joint branches assumed a cardinal
axis, so a downstream skew joint raised in generation. The skew-only branch
was not reached; changing that branch's armature index alone would not repair
the mixed model. Use the existing dense S projection in the spherical path's
bias, articulated-inertia and acceleration stages, retaining the parser's
velocity slots. Keep cardinal emission unchanged. Permanent CPU and CUDA tests
combine revolute, spherical and skew joints, with baked and runtime armature,
and compare standalone ABA against the reference mass-matrix solve at several
thread counts.

### 7.z100 Host launch clamps must select overloaded kernels (2026-11-10)

Taking the address of a kernel with qdd and no-qdd overloads is ambiguous.
Leaving those launches unclamped made the native host path reject oversized
blocks while the backend launchers clamped them. Select the unique emitted
parameter signature for the launch's arity and cast its kernel pointer before
querying the limit. Reject ambiguous signatures instead of silently omitting
the clamp. Count nested call arguments correctly. An else branch that selects
a different overload needs its declaration inside the branch, not between if
and else. Generation tests inspect both branches; the full floating default
registration test compiles them and compares oversized NumPy/JAX/PyTorch
launches against a legal thread count. Keep that deliberate all-default build
in the compile-hygiene exception list with its reason rather than reducing its
algorithm coverage.

### 7.z101 Topology capacity must cover emitted sections (2026-11-10)

A small floating mimic chain emitted ten S-index entries into a nine-entry
table. A floating root contributes six entries while scalar followers still
contribute body entries; neither the reduced coordinate count nor the body
count alone bounds their sum. Size the S-index section from its actual emitted
length, retaining historical padding when it is larger. Keep offsets and slot
semantics unchanged. CPU tests count initializer entries on serial and branched
linear and polynomial followers; a floating wrapper regression compiles and
checks values, frame derivatives and integrator backward. Larger robots can
hide this under-allocation because their unrelated padding is sufficient.

### 7.z102 Reduced references need independent parameter additions (2026-11-10)

The polynomial embedding reference delegates dynamics to a full spanning tree.
That delegation bypassed the reduced model's installed armature: a correct CUDA
implementation then disagreed with its oracle. Add the independent-coordinate
rotor torque, diagonal mass and kinetic energy at the reduced boundary. Derive
forward dynamics and its sensitivity from that augmented mass matrix. Do not
put a follower rotor into the independent table: a variable coupling would
require configuration-dependent reflected inertia and velocity terms. Test the
reference independently on fixed and floating embeddings before using it as a
GPU oracle. A floating mimic model still has no MuJoCo twin; test that refusal
and use a supported ordinary floating model for MuJoCo composition.

### 7.z103 One-pass planning separates source gates from evidence gates (2026-11-10)

Planning the larger manifest made a CPU test compare new scope with the previous
release's receipt. That creates a circular pre-freeze gate: the fresh recording
cannot exist until the new manifest is frozen. Keep exact equality, but enforce
it on the completed receipt before promotion and at finalization. Check both
the declared collection and actual outcome IDs, including duplicates. Permanent
CPU cases reject missing, extra and duplicate rows and exercise non-promotion
through the launcher. Both external policies continue to require the current
manifest, so verification of old evidence remains red. Do not fabricate a new
receipt, change the skip baseline or waive scope to resolve this transition.

### 7.z104 Shared sample slots can conflate acceleration and torque (2026-11-11)

The second-order smoke runner reads its third slot as acceleration for IDSVA
and generalized force for FDSVA. Reusing one sample therefore applies its six
base acceleration values as a base wrench in the floating FD check. To test an
unactuated free base, construct a separate torque input with six zero base
entries and unchanged joint entries; keep the IDSVA sample unchanged. Assert
that constructing this input does not mutate or alias the acceleration array.

Do not equate an unexpected input role with a kernel exoneration. A generalized
base wrench is a valid mathematical input, although it does not describe an
unactuated base. Conditioning can amplify small FP32 intermediate errors through
FD-gradient and second-order composition; epsilon times a condition number is
not a lower bound proving an accuracy target impossible. In the November 11
iiwa14/rizon4/gen3 checks, zeroing the base wrench still failed the unchanged
acceptance. Preserve both input cases and their errors, and stop for numerical
investigation rather than adjusting the sample again, relaxing tolerances, or
replacing FP32 acceptance with FP64 results.

Final investigation: correcting acceleration alone still failed with actual
FP32 downstream derivative arithmetic. Neither the base wrench nor acceleration
alone explains the loss. The release restores the same opt-in diagnostic default
for every robot and documents the lost standalone receipt coverage. Preserve
both inputs behind the flag for algorithm-level follow-up; a mixed-precision
private diagnostic is evidence, not an approved product implementation.

### Multi-target registration casts must include workspace (2026-11-19)

The multi-target position and gradient production kernels accept an
`unsigned char *d_workspace` after the output pointer, including their
`_single_timing` twins. Their attribute manifest omitted that argument, so
address-taking in checked and unchecked registration failed to compile even
though direct device-function runners passed. Keep a compile-only regression
that instantiates both registration surfaces for float and double. The paired
floating-base GPU regression exercises shared and minimal workspace tiers;
successful compilation alone is not evidence that either kernel ran correctly.
Run the explicit compiler regression with
`python -m test.cuda_equivalents.test_cuda_multitarget_registration --compile-only`;
keep it out of the compile-free CPU pytest lane.

### Receipt tiers and numerical attribution (2026-11-14)

Historical receipt validity and current release freshness are separate gates.
Verify historical source identity at the recorded ancestor with trusted policy;
never make an old receipt current by relaxing the release policy. Contributor
scope, signer and policy come from the PR base and event identity, not its code.
An optional time budget can decline another complete unit, not hide a failed one.
When splitting an old refresh shard, keep its name covered by a fresh replacement;
additional pieces need collision-free names and exact aggregate node ownership.

Large raw tensor error does not identify the dominant final-output error. In the
64-capture CPU study, replacing only dM/dq removed seven of nine counterfactual
failures, including all four gen3 failures; replacing the largest-looking tensor
block did not do so. Preserve entrywise gate results, per-block substitutions and
captured-input identity. CPU local-frame CRBA differentiation is a candidate
algorithm, not a device-accuracy claim: reduction order, generated transforms
and candidate-dependent tensor errors still need end-to-end validation.

For future warp/thread ports, audit mutable function-local shared arrays as
well as barriers and GLASS calls. ID's polynomial-coupling alpha/alpha-prime
tables are block-shared even when a caller supplies an arena; changing the
linear-algebra namespace alone would alias multiple problems in one block.
An emitter AST inventory does not resolve generated C++ calls or dynamic Python
registration. Missing graph edges and unmeasured build context prohibit narrowed
reuse; a report-only key match is not evidence that a test or compile may be omitted.

### CPU Hessian attribution and generated dependency evidence (2026-11-14)

Compare frame formulations at identical rounded spatial inputs, not just the
same nominal q. Different quaternion normalization precision can confound a
float32 arithmetic experiment. Check the float64 algebraic identity before
studying roundoff; preserve the ordered Lie-tangent root Hessian rather than
symmetrizing it. In the 64-capture CPU follow-up, a local RNEA q-Hessian passed
the unchanged composed gates in two summation orders. Reassociating the existing
world-frame expressions moved failures between samples. Neither result is
device evidence: bias/gradient substitutions and transplanted tensor error
still require an end-to-end referee. Error amplified by the inverse is not
necessarily cancellation in the final contraction; inspect signed entrywise
contributions before assigning the cause.

Generated entry-body equality is weaker than object-input equality. The bounded
ID regeneration experiment changed an out-of-line helper, a robot mass and a
runtime-inertia option; all changed the complete header while both ID root
definitions remained byte-identical. Keep broad invalidation until transitive
helper/table/configuration/header edges have independent coverage. A successful
mutation set is a bounded check, not a compiler-closure proof or reuse permission.

### Precision audit and standalone GPU scratch (2026-11-15)

A float32 output dtype does not prove float32 arithmetic inside a library.
This NumPy version's `linalg.solve` chooses its double LAPACK loop and casts
back to float32. The CPU local-frame study initially used it for root gravity.
Use the analytic rotation when available; otherwise inspect the selected
backend routine. The corrected chain uses explicit float32 root rotation and
SciPy's single-precision Cholesky routines, with regressions against silently
reintroducing the NumPy solve. Preserve preliminary evidence and label the
limitation rather than retroactively calling it pure float32.

For a GPU numerical candidate, separate supplied intermediates from values
computed on device. A tensor-only probe composed with CPU solves is an
intermediate gate; the end-to-end probe must upload only model constants and
q/qd/u before establishing a device accuracy result. Poison output storage,
check all CUDA errors, compare raw bytes across launch shapes and repeats,
and retain sanitizer results separately from numerical acceptance.

A standalone kernel fitting 48 KiB is not proof that it fits a product inner's
scratch contract. Include gradients, factors, transforms and simultaneously
live outputs in the placement/lifetime proof across every spill tier. The
private local-frame probe deliberately repeats directional work; neither its
smaller tensor scratch nor passing tests establishes runtime speed.

The reciprocal caveat applies to disassembly: seeing DMUL in a float kernel is
not by itself evidence of a double dynamics algorithm. Compile-only CUDA 13.2
sentinels for `sinf(float)` and `cosf(float)` also contain a DMUL, unlike the
division/sqrt/square-power sentinels. Keep source precision, library internals
and executed instruction paths distinct; static inspection is not a dynamic
instruction count. Never replace math APIs with fast approximations merely to
make an instruction grep empty.

The existing correctness launcher takes a shared reservation against timing,
not an exclusive correctness-queue slot. Two correctness invocations may both
enter. Enforce the one-owned-GPU-job ceiling by observing completion before
launching the next job, or by a fail-closed prerequisite tied to the exact run.
Do not assume that invoking the coordinator queues work behind another
correctness process, and never inspect or manipulate the timing lock directly.

### Generated device code computes in T, and a rewrite keeps the rounding (2026-11-20)

Every generated function is templated on T and computes in T. A decimal literal is a
double and promotes the expression it meets, so symbolic expressions are printed by
`grid_codegen/helpers/_expr_printer.py::expr_T` only. `test/test_generated_code_pure_T.py`
scans whole headers: the functions it can parse, and every line GRiD writes after the
vendored GLASS section, at any indentation. The second check exists because the first
missed the model primitives, whose functions start at column zero with a signature over
two lines; they computed the configuration difference in double for months. The test is a
scan of the text for known forms (a floating literal that is neither cast to T nor merely
stored, an integer `pow`, the word `double`), with canaries for each. It is a regression
check, not a proof about the arithmetic: a promotion that needs type information to see
passes it. Its exemptions are whole statements and exact function names, compared after
comments and string contents are removed. The one
exemption is the second derivative of SE(3) integration, which lives in GLASS
(`se3_retract_hessian`) and is double inside for any T. It is slow on a GPU with reduced
double throughput.

A quaternion (floating base, spherical joint) is normalised through one helper,
`grid_quat_norm2`, which returns 1 when the header is generated with
`assume_unit_quaternions`. The option removes the normalisation in the rotation loaders
and the convention blocks GRiD generates. The GLASS Lie primitives the integrator calls
keep their own. The helper returns the squared norm, not its reciprocal. The
first version returned the reciprocal, so the transform loaders computed `x*(1/n)` where
they had computed `x/n`. The two round differently. Every double gate and every float
gate that was run passed, and the gen3 floating `integrator_rk4` gradient at
`energetic_random_1` (float32, cond(M) 6e4) went from inside its measured bound to
1.12e-2 against 8e-3. A rewrite of an expression that feeds the floating forward
dynamics gradient in single precision is a numerical change even when it is the same
mathematics. Compare the regenerated header with the old one after substituting the
helper call back: the loaders should be textually identical. Include a gen3 or rizon4
floating integrator cell in the gate of any such change; go2 and iiwa14 do not see it.

Keeping the division restored that sample. It is not a stability cure. The same file's
`high_velocity` sample went from 3.16e-3 on the parent commit to 7.64e-3 when the printer
began to cast constants to T, and passes with 5 percent of the bound left. Headers that
take a few transform assignments from the other version give 1.3e-3 to 7.8e-3 on
`high_velocity` and 4.7e-4 to 1.16e-2 on `energetic_random_1`, on the same GPU and build
flags. In every one the error is in the gradient of the next velocity with respect to q.
The cell is sensitive to how the transforms are rounded; which stage amplifies it
(transform formation, the inverse mass matrix, the gradient, the RK4 composition) is not
isolated yet. Do not read a pass or a fail of this cell after such a change as a
statement about the change alone, and do not raise the bound on that argument: measure
the stages first.

### Sums of products in T are fused per call site, so tiers stop agreeing (2026-11-21)

Once the printer cast constants to T, a transform entry such as
`static_cast<T>(0.0012914)*s_temp[0] + static_cast<T>(0.055325)*s_temp[14]` became float
arithmetic. Before, the double literals made the whole sum a double that was rounded to
float once. The compiler may fuse `a*b + c` into one multiply-add, and it decides per call
site: the same helper inlined next to shared memory and next to workspace memory was fused
differently. Five output-spill tests, which require a spilled tier to return the bits of
the full tier, failed in the receipt (coriolis on g1, h1_2 and fetch; the forward dynamics
gradient on floating g1 and baxter). On fetch the difference is one entry at 2.9e-12; on
floating g1 the gradient moves by 2.9e-3, the same fp32 amplification as gen3 above.
Compiling the same headers with `-fmad=false` removes every mismatch, which is how to
confirm this class.

The printer now writes every sum that contains a product as nested `fma(a, b, acc)` in a
fixed order, and `grid_quat_norm2` does the same, so the fused form is in the source and
no choice is left to the compiler. Divisions stay divisions. When you add an emitter that
prints symbolic arithmetic, send it through `expr_T`; when you hand-write `a*b + c` in a
helper that is inlined into kernels of more than one tier, write the `fma`.

Two process lessons from the same day. The wide gate before a merge that changes emitted
arithmetic must include the output-spill modules (`test_cuda_*_spill.py`), since they are
the only tests that compare two layouts bit for bit. And the installed `grid_rbd._core` is
built once by `pip install -e .`: a checkout that pulled the armature bindings without a
rebuild failed 33 wrapper tests seven hours into a refresh. `test/installed_extension.py`
now refuses that before the launcher starts; `make build` repairs it.

### A float32 error that grows with distance from the world origin (2026-11-23)

Second derivatives of a floating iiwa14 were 1925 times over the gate with the base 30 m
from the origin, and the forward dynamics second derivative of an arm on a planar base was
8% wrong at 30 m. It looked like a kernel bug. It was rounding. The test that tells the
two apart: build the same generated kernel as float32 and float64 and compare each
against its own output at 0 m. The float64 build was invariant to 1e-9 at 100 m, and the
ratio of the two errors stayed near eps32/eps64 at every offset, which a logic error
cannot do.

The root's 6x6 spatial transform carries the base position in its lower-left block. A
kernel that composes it down the tree (`idsva_so`, `fdsva_so`, `coriolis_matrix`) works
about the world origin and cancels terms of size mass times distance squared. The
centroidal sweep (`ccrba`, `dccrba`, `cmm_time_variation`) did the same through the world
homogeneous transforms. Inverse and forward dynamics, CRBA, Minv and the first-order
gradients never read the position and never moved.

The outputs are body-frame quantities, so the position can be set to zero exactly.
`_root_at_origin` in `_topology_helpers.py` does it for a floating root and for prismatic
joints joined to the world through prismatic joints only, which is how the parser emits a
planar or translation root. `_emit_world_transform_chainup(root_at_origin=True)` does it
for the centroidal sweep, which then adds the base position back to the centre of mass.
The homogeneous transforms used for poses and the integrator keep the true position.

When you add a kernel that consumes the spatial transforms, nothing is needed. When you
add one that builds world transforms and returns a quantity that does not depend on the
base position, ask for `root_at_origin`. Add the kernel to
`test/python_wrappers/test_floating_base_offset_invariance.py`, which requires the same
bits at 0 m, 30 m and 1000 m.

### A consumer that composes the inners must check which gradient layout it has (2026-11-23)

GATO passed `USE_DA_DF_SPILL = true` to `inverse_dynamics_gradient_inner` on a robot
with mimic joints and shrank `s_temp` by `ID_DU_TEMP_SPILL_COUNT`. The dense inner
(mimic joints, skew axes, spherical joints) has no selective band and writes its whole
pool through `s_temp`, so it wrote past the shared arena (813 memcheck errors). GRiD's
own kernels never choose that rung for a dense robot; a consumer had no way to know.
The dense inner now carries `static_assert(!USE_DA_DF_SPILL)` and the header emits
`GRID_ID_DU_SELECTIVE_SPILL_AVAILABLE` (1 sparse, 0 dense). A new template flag on an
inner that only one layout honours needs the same pair: a constant that says so and an
assertion in the layout that ignores it.

### Pinocchio 4.1.0 derivatives on a composite planar root (2026-11-23)

Reported by GATO: `computeABADerivatives` is wrong on a
`JointModelComposite(PX, PY, RZ)` root (it disagrees with central differences of its
own `aba`). Three separate joints PX, PY, RZ, or `JointModelPlanar`, give correct
derivatives. GRiD's planar oracles use `JointModelPlanar`. Do not build an oracle on
the composite root.

### A check before a load and a record after it are three steps, not one (2026-11-24)

Two faults of the same shape came out of an independent review of work that had
passed a full receipt.

The Torch namespace guard checked the artifact, loaded it, then recorded the
owner. Two threads loading two cache files of one model could both pass the
check before either recorded, and both reached the native loader. The three
steps now run under one process lock (`_load_artifact` in
`bindings/grid_rbd/_handle.py`). The lock is replaced in a forked child, where
the parent's holder does not exist; the owners are kept, because the child
inherits the loaded images. The native loader opens the image before it looks
up its symbols, so a load that fails after the open still holds the namespace.

The lock alone left a second gap, found on re-review: the owner was recorded
after the loader returned, so an interrupt at that point, or a fork taken by
another thread while the loader ran, left a registered image with no owner.
The claim is now made before the loader runs and given back only when the open
itself failed, and only for a namespace this call claimed. When a state cannot
be told apart from "registered", the record has to say registered.

The class history wrote through one temporary name per process, and the pool
thread and the shard loop share the object. Two writes at once lost one rename
with `FileNotFoundError`. Two objects on one file each wrote their own
snapshot, so the later, smaller one replaced a larger stored peak. A unique
temporary name fixes the first and not the second: the write has to reload and
merge the maxima under a file lock.

The tests for both called the helpers in sequence, which cannot show either
fault. A guard of this kind needs a test that holds one caller inside the
middle step while a second arrives.

A related rule from the same review: a planner and the admission it plans for
must compute the charge with one function. `largest_kb` capped a measured peak
at the class floor and `predict_kb` did not, so the planner could choose a
width that admission would never accept.

## A test that compiles its own program pays for it on every run unless the build is keyed (2026-11-26)

The full receipt at `671f2fce` took 8.2 h. The compile pool was done in the
first hour, and the single GPU shard chain ran alone for the next 7.3 h. Much
of that chain was compiling. Two kinds of test built inside their shard.

About 55 native test modules each carried their own copy of a direct
`subprocess.run([nvcc, ...])` into the test's temporary directory. No cache
saw these builds, so a run with every other cache present compiled them all
again: the output-spill module alone took 49 minutes of every run. They now
call `cached_nvcc_run` (`test/cuda_equivalents/command_cache.py`) with the
same command. The key is every source and header the compiler reads from the
repository, the flags and the toolkit, with paths left out. A hit returns the
stored compiler messages, so a test that reads warnings sees them. A failed
command is never stored.

33 wrapper modules registered robots the driver's hand-kept warm list did not
name, so their libraries were built in the shard. The list cannot keep up: the
options are computed in the tests and several models are written to temporary
files. The driver now records each module's build requests during a clean
shard (`test/build_ledger.py`) and hands them to the pool on the next run.

When a run is slow, sum the junit times per module before assuming the tests
are slow. A handful of tests taking minutes each in a module of small programs
is a compile, and the first question is which cache should have had it.

A cache only helps a build whose command is the same on the next run. Five
of the converted modules drew a thread count per run and passed it as a `-D`
flag, so every run had a new key and compiled again. The first warm run showed
it: 90 of 501 commands missed, all from those five modules. The count now
reaches the runner as its first argument, as the second-order runner already
did. A value that varies per run belongs at run time. Read the hit and miss
lines of a second run before trusting a cache, and
`test/test_command_cache.py` refuses a thread count in a compile flag.

Not every slow module is a compile. The kinematics thread-invariance module
starts one process per sample and thread count (1792 launches at batch 256),
and each launch creates a CUDA context. Its time is execution.

The fix for that is one launch per thread count. A runner loops over the
samples on its input until the input ends and prints a `NEXT_SAMPLE` line
before each sample after the first, so the output of a single sample is
unchanged and every other user of the runner is unaffected. The test sends all
samples with `_run_samples` (`test/cuda_equivalents/cuda_harness.py`) and
checks that each block echoes the `input_q` it was sent. On the RTX 5090 the
kinematics thread-invariance module went from about 2270 s to under 134 s
together with the frame Jacobian module, and the integrator module from 3605 s
to under 829 s together with the polynomial coupling module. Two things to
check when a runner gains the loop: state that one sample leaves for the next
(the shared runner zeroes the external force again before each later sample),
and buffers allocated per sample, which must be freed inside the loop.

A runner that gains the sample loop also stops tolerating input after its
sample. `test_cuda_fd_du_output_spill` appended 400 zeros to its one sample,
which the shared runner had never read. The looping runner took them as a
second sample and exited 2 with "Failed to read input value", and the first
full receipt after the change failed 15 of that module's 18 tests (0.7.3,
2026-11-27). The change had been checked on the modules it edited and on part
of the flagship module, not on every caller of the runner. Before changing how
a shared runner reads its input, list every file that starts it (grep the
runner's file name under `test/`) and run each of those modules.

The other three spill cases (iiwa14, rizon4 and gen3, all floating) consume
40 scalars per sample. The padding supplied ten complete extra samples and
the old parser accepted the first reply. Check both the process exit code
and the reply count. For batch state leaks, rerun the last, first and last
samples in a fresh process at the same width and compare each named output
with the original. This checks equality at the precision printed by the runner.

For the shared-memory poison smoke test, inspect the nested JUnit results.
Each robot should pass all six selected value cells at 32 threads. A dynamics
gradient produces both q and qd blocks from one launch, so count launches by
enabled algorithm when checking how many times shared memory was poisoned.

### A ball joint behind a free-flyer breaks every `jid + 5` and `jid + 6` (2026-12-06)

Removing the generator gate for the parameter identification family on
spherical joints (`inverse_dynamics_regressor`, its state gradient,
`forward_dynamics_parameter_gradient`) took one projection branch on a fixed
base: the regressor walk had the free-flyer, skew and cardinal projections and
no branch for a ball joint, whose three angular-identity columns are row picks
onto its three velocity slots. The floating layout failed earlier and for a
different reason. No dynamics kernel had ever generated for a floating root with
a ball joint inside the chain, although the gate listed the algorithms as
supported. Four sites assumed that body `jid` owns velocity slot `jid + 5` and
position slot `jid + 6`:

- the transform update read `sin`/`cos` of `s_q[jid + 6]` for every single-DoF
  body (`_config_symbol_subst`), so the joint after the ball joint used a
  quaternion component as its angle. Outputs were finite and wrong only in the
  columns of the bodies after the ball joint, which is how it was found: print
  the error per (row, body) block, not the maximum;
- inverse dynamics read `s_qd[jid + 5]` in the level sweep and in the Coriolis
  term, called the single-index topology helper on the ball joint's level in
  the backward pass, and had no free-flyer branch in the spherical bias
  extraction;
- floating CRBA walked scalar joints by `jid + 5`. It now ends in the
  generalized-block fold of the fixed spherical inner, with the root as a
  six-column joint from the parser's motion subspace, which also gives the
  public [linear; angular] order without a separate reindex.

Fix pattern: on a robot with a ball joint read the parser's maps
(`get_joint_index_q`, `get_joint_index_v`, `get_S_by_id`) on both bases and
keep the `jid + 5` spelling only for all-cardinal floating robots, where it is
byte-identical. Two fixed-base sites had the same mistake and no robot that
reached them: the Coriolis term of a skew joint after a ball joint, and of a
level with several scalar joints after one, read `s_qd[jid]`.
Audit rule: grep an emitter for `+ 5`, `+ 6` and bare `s_qd[jid` before
trusting it on a model whose bodies and velocity slots are not in step.
Once inverse dynamics generated on that layout, every algorithm that composes
it started to generate too (integrator, second-order kernels, armature
gradient), none of them checked there. The gate now has a second list for a
ball joint behind a floating base, holding only what is validated against the
reference; the rest raise `NotImplementedError` as they effectively did before.
Widening an emitter that others compose widens them all: probe the whole
supported list on the new layout and gate what is not validated.
Not covered: the MuJoCo-convention twins on a floating robot with a ball joint
(the tests build pin-only), and any robot with both a skew axis and a ball
joint through `gen_all_code`, which stops in the second-order sizing
(`_idsva_so_floating_velocity_metadata`) whatever algorithm is requested.

### A stamp check only refuses what reads its kernel's output (2026-12-07)

The `_checked` FFI twins refuse a stale model by returning an error from the
handler. On JAX that error reaches the caller only through an array computed
from the handler's output. Eagerly the call is dispatched and its error is
raised when a dependent array is awaited; if nothing depends on it, the error
appears at interpreter exit ("Exception ignored in atexit callback ...
model mutated between forward and backward") and the backward returns as if
nothing happened. Under `jax.jit` the call is removed as dead code. Two
backward rules of the world-fixed load hit this. The rows cotangent `G^T ct`
was read from the Jacobian saved by the forward, so a checked gradient kernel
launched next to it protected only the `q` cotangent. A checked launch placed
in front of the re-evaluated multistage recurrence as a gate protected nothing.
The rule: every cotangent a backward returns is computed from the output of a
checked kernel. The rows cotangent now launches the Jacobian again under the
stamp, and the recurrence takes its applied force from checked kernels
(`force_under`). torch does not have the problem: its ops run when called and
`TORCH_CHECK` raises on the spot. Test a stamp check by differentiating in one
input alone, eagerly and through `jax.jit` of the pullback, so no other
checked kernel can raise in its place
(`test_runtime_contexts.py::test_jax_new_cotangents_reject_a_mutated_model`).
