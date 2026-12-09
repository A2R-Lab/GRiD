Python Wrappers (``grid-rbd``)
==============================

The ``grid-rbd`` package wraps GRiD's per-robot CUDA codegen behind a
two-tier Python API: a slow one-time ``register_robot()`` step that
generates and compiles a per-robot ``.so``, and fast subsequent
algorithm calls on the returned handle.

``register_robot`` accepts a ``backend=`` argument, ``"numpy"`` (the
default, returning a ``RobotHandle``), ``"jax"`` (a ``JaxRobotHandle``)
or ``"torch"`` (a ``TorchRobotHandle``), and a ``urdf_string=`` argument
to register from inline URDF text instead of a file on disk. All three
backends share the same content-addressed ``.so`` cache.

Source: ``bindings/`` in the GRiD repo.

.. seealso::

   :doc:`../getting_started/fast_robot_setup` is the short canonical
   path: one-call ``load_robot``, cache anatomy and warm-up recipes.

Install
-------

.. code-block:: shell

   pip install grid-rbd            # numpy backend; add [jax], [torch] or [all]

To develop GRiD, use an editable install from a checkout instead
(``pip install -e ".[all]"`` from the repository root, or
``bash install/base_install.sh``); it builds a small pybind11 extension
(``grid_rbd._core``) at install time. ``nvcc`` is not required for either
install. It is required only by :py:func:`grid_rbd.register_robot`, which
compiles a per-robot ``.so`` on first call. See
:doc:`../getting_started/installation`.

Register-then-run UX
--------------------

.. code-block:: python

   import grid_rbd

   # One-time per (robot, options, GRiD version, CUDA arch).
   # cold: one nvcc build (the cold/warm table on Fast Robot Setup has the
   # per-robot numbers); warm: seconds.
   # Cached under ~/.cache/grid-rbd/ by content key.
   handle = grid_rbd.register_robot(
       name="iiwa14",
       urdf_path="path/to/iiwa.urdf",
       floating_base=False,
       max_batch_size=256,
   )

   # Fast inference. All methods are 2D-batched on axis 0.
   import numpy as np
   q  = np.random.randn(64, handle.num_joints).astype(np.float32)
   qd = np.random.randn(64, handle.num_joints).astype(np.float32)
   u  = np.random.randn(64, handle.num_joints).astype(np.float32)

   qdd = handle.forward_dynamics(q, qd, u)   # shape (64, NV)
   M   = handle.crba(q)                      # shape (64, NV, NV)  (fixed base: NV == NJ)

A complete walkthrough exercising every bound method is at
``bindings/examples/quickstart_iiwa14.py``.

Method surface
--------------

Inputs are 2D arrays of any float dtype, cast to ``float32`` on the way in
(see Precision below), with the batch on axis 0. A configuration has
``num_joints`` entries (``NJ``, the configuration width ``nq``) on axis 1. On
a floating base that is ``NV + 1``, because the base quaternion has four
entries; a velocity, acceleration or torque is passed at the tangent width
``NV`` (``num_vel``). Outputs are batched on axis 0 with the shapes below:
dynamics vectors, matrices, Jacobians and gradients are ``NV``-wide (on a
fixed base with scalar joints ``NV == NJ``). ``gravity`` is the
signed gravitational acceleration, default ``-9.81`` (standard downward
gravity). This is the same convention as
``RBDReference.inverse_dynamics(..., gravity=-9.81)`` and pinocchio, so
pass the same value to both for cross-validation.

.. list-table::
   :header-rows: 1
   :widths: 35 30 35

   * - Method
     - Returns
     - Notes
   * - ``inverse_dynamics(q, qd, qdd=None)``
     - ``(B, NV)``
     - Inverse dynamics bias (RNEA); alias ``rnea``. ``qdd=None`` gives the
       bias ``c = h − g``; a nonzero ``qdd`` adds the ``M·qdd`` term.
   * - ``minv(q)``
     - ``(B, NV, NV)``
     - Direct mass-matrix inverse.
   * - ``forward_dynamics(q, qd, u)``
     - ``(B, NV)``
     - ``M⁻¹·(τ − c)``; alias ``fd``.
   * - ``aba(q, qd, u)``
     - ``(B, NV)``
     - Articulated body algorithm FD.
   * - ``crba(q)``
     - ``(B, NV, NV)``
     - Composite-rigid-body mass matrix.
   * - ``end_effector_pose(q)``
     - ``(B, 6*NUM_EES)``
     - ``[xyz, rpy]`` per EE.
   * - ``end_effector_pose_gradient(q)``
     - ``(B, 6*NUM_EES, NV)``
     - EE pose Jacobian ``d(pose)/dv`` in tangent space (matches pinocchio).
       Fixed-base ``NV == NJ``; floating-base ``NV = 6 + n_joints`` (spatial
       twist, ``[omega; v]``) rather than the older quaternion-derivative columns.
   * - ``end_effector_pose_hessian(q)``
     - ``(B, 6*NUM_EES, NV, NV)``
     - EE pose Hessian (∂²ee/∂q²).
   * - ``inverse_dynamics_gradient(q, qd, qdd=None)``
     - ``(B, NV, 2*NV)``
     - ``[dc_dq | dc_dqd]``.
   * - ``forward_dynamics_gradient(q, qd, u)``
     - ``(B, NV, 2*NV)``
     - ``[df_dq | df_dqd]``.
   * - ``idsva_so(q, qd, qdd=None)``
     - tuple of 4 ``(B, NV, NV, NV)``
     - Second-order ID (dispatched).
   * - ``fdsva_so(q, qd, u)``
     - tuple of 4 ``(B, NV, NV, NV)``
     - Second-order FD.
   * - ``com(q)`` / ``ccrba(q, qd)`` / ``energy(q, qd)``
     - varies
     - Centroidal kinematics (CoM + CoM Jacobian; CMM ``A`` + momentum ``h``;
       KE/PE/mechanical energy).
   * - ``coriolis_matrix(q, qd)``
     - ``(B, NV, NV)``
     - Coriolis matrix ``C(q,q̇)`` (``C·q̇ + g = nonlinear_effects``).
   * - ``kinetic_energy_regressor(q, qd)`` / ``potential_energy_regressor(q)``
     - ``(B, 10*NB)``
     - Inertial-parameter energy regressors (``E = y·π``).
   * - ``dccrba(q)``
     - ``(B, 6, NV, NV)``
     - ∂A/∂q tensor (centroidal-momentum-matrix derivative).
   * - ``cmm_time_variation(q, qd)``
     - ``(B, 6, NV)``
     - Ȧ = ``Σ_i (∂A/∂q_i)·q̇_i``.
   * - ``frame_jacobian(q)`` / ``frame_jacobian_dot(q, qd)`` / ``osc_inertia(q)``
     - ``(B, 6, NV)`` / ``(B, 6, NV)`` / ``(B, 6, 6)``
     - General-frame J / J̇ (runtime ``target_jid`` + ``reference_frame``) and
       operational-space inertia Λ.
   * - ``frame_velocity(q, qd)`` / ``frame_acceleration(q, qd, qdd)``
     - ``(B, 6)`` / ``(B, 6)``
     - Frame twist ``J q̇`` and frame acceleration ``J q̈ + J̇ q̇`` (runtime
       ``target_jid`` + ``reference_frame``): pinocchio's ``getFrameVelocity``
       and ``getFrameAcceleration`` in LOCAL and WORLD, the classical
       acceleration in LOCAL_WORLD_ALIGNED.
   * - ``frame_velocity_gradient(q, qd)`` / ``frame_acceleration_gradient(q, qd, qdd)``
     - ``(B, 6, 2*NV)`` / ``(B, 6, 3*NV)``
     - ``[dv/dq | dv/dq̇]`` and ``[da/dq | da/dq̇ | da/dq̈]`` of the two above
       in the local tangent chart (pinocchio's ``getFrameVelocityDerivatives``
       / ``getFrameAccelerationDerivatives`` in LOCAL and WORLD; in
       LOCAL_WORLD_ALIGNED the q block also moves the frame origin).
   * - ``end_effector_pose_runtime(q, ee_joint_names=None, ee_offsets=None)``
     - ``(B, 6*NUM_EES)``
     - Runtime arbitrary multi-EE pose (runtime target joints + per-target
       offset); ``end_effector_pose_gradient_runtime`` returns its Jacobian.
   * - ``inverse_dynamics_regressor(q, qd, qdd=None)``
     - ``(B, NV, 10*NB)``
     - Joint-torque inertial-parameter regressor ``Y`` (``tau = Y·π``);
       bound on all three backends.
   * - ``inverse_dynamics_wrt_params(q, qd, params)`` /
       ``forward_dynamics_wrt_params(q, qd, u, params)``
     - ``(B, NV)``
     - jax/torch only: ID / FD as differentiable-in-π ops; autograd flows
       the analytic ``∂c/∂π = Y`` / ``∂q̈/∂π = −M⁻¹Y`` to ``params``.
   * - ``forward_dynamics_parameter_gradient(q, qd, u)``
     - ``(B, NV, 10*NB)``
     - jax/torch only: the FD inertial-parameter gradient ``∂q̈/∂π = −M⁻¹Y``.
   * - ``attach_tool(joint, mass=..., ...)`` / ``detach_tool()`` /
       ``tool_fext(q, wrench)``
     - varies / none / ``(B, 6*NB)``
     - Runtime welded tool/payload (``enable_tool=True``): numpy computes
       the composed payload inertia + tool-tip frame and delegates to the
       runtime tables; ``tool_fext`` maps a world-aligned tool-tip wrench to
       joint-local ``f_ext``.
   * - ``contact_fext(q, f_c)`` (+ the ``contact_frames`` property)
     - ``(B, 6*NB)``
     - Multi-contact: maps per-contact-frame world-aligned wrenches to
       joint-local ``f_ext``; needs a ``register_robot(contact_frames=[...])``
       build.
   * - ``xfrc_to_link_wrench(q, xfrc, point=None)`` /
       ``link_wrench_to_xfrc(q, f_ext, point=None)``
     - ``(B, NB, 6)``
     - MuJoCo ``xfrc_applied`` rows (per body ``[force; torque]``, world-aligned,
       at the body centre of mass or at ``point``) converted on the GPU to
       link-frame ``f_ext`` at ``q``, and the inverse. The MuJoCo interfaces
       take such rows directly as ``f_ext``
       (``wrench_convention="mujoco_world_com"``, their default) and keep the
       force fixed in the world across integrator stages, on the NumPy, JAX
       and PyTorch handles; ``jax.grad`` and PyTorch ``backward`` through the
       value methods differentiate with the force held fixed in the world.
       ``point=`` on those methods moves the point of application
       (``xfrc_points`` holds the baked one).
   * - ``project_body_names()`` / ``xfrc_from_mujoco(mujoco_body_names, xfrc_applied)`` /
       ``xfrc_to_mujoco(mujoco_body_names, xfrc)``
     - ``(NB, 6)`` / ``(nbody, 6)``
     - The link name of each row of an ``xfrc`` argument, and the rows of a raw
       ``data.xfrc_applied`` reordered to them by name and back. A nonzero row
       on a body GRiD does not model raises.
   * - ``f_ext_gradient(q)`` / ``xfrc_gradient(q, point=None)``
     - dict of ``(B, NV, 6*NB)`` and ``(B, NV, 6*NB, NV)`` blocks
     - Derivatives of the dynamics in the load: ``dtau_dfext``,
       ``dqdd_dfext``, ``did_du_dfext_dq``, ``did_du_dfext_dqd`` and the mixed
       block ``dqdd_dfext_dq`` for a link-frame load; ``dtau_dxfrc``,
       ``dqdd_dxfrc`` and ``dqdd_dxfrc_dq`` for a world-fixed load on the
       MuJoCo interfaces. Composed on the host from the dynamics kernels at
       unit loads.
   * - ``world_wrench_jacobian(q, point=None)``
     - ``(B, NV, 6*NB)``
     - ``G`` with ``τ_ext = G xfrc``: the generalized force of world-fixed rows
       per unit row. ``−G`` is ``dtau_dxfrc`` and ``M⁻¹G`` is ``dqdd_dxfrc``.
       Standard coordinates.
   * - ``world_wrench_gradient(q, xfrc, point=None)``
     - ``(B, NV, NV)``
     - ``C = ∂τ_ext/∂q`` of world-fixed ``xfrc`` rows: the MuJoCo interfaces
       return ``∂τ/∂q = ∂ID/∂q − C`` and ``∂q̈/∂q = −M⁻¹(∂ID/∂q − C)``, with
       the unloaded ``∂ID/∂q``, under
       ``wrench_convention="mujoco_world_com"``. On a floating base the two
       gradients are composed in the standard coordinates and then mapped to
       MuJoCo coordinates on the host. The step Jacobians
       (``integrator_gradient``, ``plant_step_gradient``) take the same load on
       a fixed base for every scheme and on a floating base for Euler and
       semi-implicit Euler.
   * - ``world_wrench_hessian(q, xfrc, point=None)``
     - ``(B, NV, NV, NV)``
     - ``H = ∂C/∂q`` of world-fixed ``xfrc`` rows, entry ``[k, m, l]`` the
       derivative of ``C[k, m]`` along tangent direction ``l``. Under
       ``wrench_convention="mujoco_world_com"`` on a fixed base ``idsva_so``
       returns the unloaded configuration block minus ``H`` and ``fdsva_so``
       composes its configuration block from it; the other second-order blocks
       do not depend on how the force is held. On a floating base the tensors
       composed this way are mapped to MuJoCo coordinates on the host.
       ``plant_step_hessian`` takes the same load for Euler and semi-implicit
       Euler on both bases. ``H`` is not symmetric in its last two indices on
       a robot with spherical joints or a floating base.
   * - ``set_inertia_params(t)`` / ``set_transform_params(t)`` /
       ``set_joint_dynamics(damping=, friction=, friction_width=)`` /
       ``set_armature(a)``
     - none
     - Runtime-mutable model tables (flag-gated builds; no recompile).
       ``friction_width`` is accepted on a ``friction_model="tanh"`` build;
       ``set_armature`` on a ``runtime_armature`` build.
   * - ``fk_batched(q)``
     - ``(B, 7)``
     - Large-batch forward kinematics for the leaf EE frame
       (``[xyz, quat wxyz]``); ``use_warp=True`` selects the warp-cooperative
       variant.

Validation against ``RBDReference`` lives at
``test/python_wrappers/test_iiwa14_smoke.py``, which compares the numerical
methods at float32 precision.

Precision
---------

GRiD computes in fp32 on the GPU. Inputs of any float dtype are cast to
``float32`` before the launch and outputs are ``float32``; the signed receipt
and the release timing both ran this path.

Single precision has a cost on ill-conditioned models. On a floating-base robot
with light distal links the mass matrix has a condition number of 1e4 to 1e5, and
at high joint velocity the acceleration is much smaller than the terms that form
it. Forward dynamics is then accurate to 1e-5 to 5e-4 instead of 1e-6, and its
gradient in ``q`` to about 1e-2 of the gradient's norm. The integrator gradients
inherit this, most visibly RK4 at a large step. The validation suite records the
measured bound per robot (Kinova Gen3 on a floating base is the worst case it
covers, at 2e-2 through one RK4 step of 0.1 s). Moderate states are far from
these figures. If an application needs tighter derivatives in such states, use
the fp64 tier below.

``dtype="float64"`` selects the fp64 tier, an alpha feature. It builds a
separate ``.so`` (``-DGRID_WRAPPER_T_DOUBLE`` and the codegen knob that
re-derives the shared-memory spill tiers for 8-byte values) whose handle takes
and returns ``float64`` arrays computed end to end in double, on the numpy,
jax and torch backends. The tier is kept in full but it is not validated by
the receipt: its tests are collected in a separate lane (``make test-fp64``),
it is not guaranteed to build or fit on every robot (double arenas halve the
headroom under the per-block shared-memory cap, and big-robot kernels that
already spill fully at fp32 are left unregistered and raise when called), and
``register_robot`` emits one warning per process when it is selected. Full
fp64 support is on the roadmap.

Build cost on large floating-base robots
----------------------------------------

On a floating-base, non-mimic robot GRiD emits two variants of each
kernel: the Pinocchio-convention ("pin") kernel and a MuJoCo-convention
("mjx") twin applying the ``G = blockdiag(R, I)`` output basis change.
The convention change costs little in principle but was expensive in
generated code; the second-order mjx epilogues are block-parallelized, which
cut them substantially. Current mjx SASS relative to pin (measured on
go2-floating, ``nv=18``):

.. list-table::
   :header-rows: 1

   * - Kernel
     - mjx / pin
   * - ``idsva_so_world_frame``
     - 2.42x (previously 5.5x rolled / 28x raw)
   * - ``fdsva_so``
     - 1.41x (previously 3.0x)
   * - ``inverse_dynamics_gradient``, ``forward_dynamics``, ``minv``, ``crba``
     - ~1.0x

The second-order mjx twins remain the largest kernels in a humanoid build,
so a pin-only build is lighter to compile when the MuJoCo convention is not
needed.

To build pin-only:

.. code-block:: python

   handle = grid_rbd.register_robot(
       name="g1", urdf_path="g1.urdf", floating_base=True,
       enable_mujoco_kernels=False,
   )

On g1-floating the mjx twins roughly double the build; the dated cold/warm
table is on :doc:`../getting_started/fast_robot_setup`. Fixed-base and mimic
robots (e.g. ``h1_2``) never get mjx twins, so the flag is a no-op there. It
is mutually exclusive with ``output_convention="mujoco"``, and participates
in the ``.so`` cache key only when ``False``, so existing caches stay valid.
The generator emits a warning naming this flag when it detects a large
floating-base non-mimic robot.

For test suites and codegen sessions, ``GRID_ENABLE_MUJOCO_KERNELS=0``
makes pin-only the default for every ``gen_all_code`` call that does not
pass the argument explicitly (an explicit argument always wins). It does
not affect ``register_robot``/``precompile``, whose ``.so`` is cached
under the option dict: an env var that changed the build without changing
the cache key would return a stale ``.so``.

Cache layout
------------

.. code-block:: text

   ~/.cache/grid-rbd/
   ├── manifest.json              # name -> content key (writers take manifest.lock)
   ├── bykey/<input_key>          # stage-1 pointer -> content key
   ├── objects/<unit>-<key>.o     # per-unit object cache (multi-unit build)
   └── store/<content_key>/
       ├── grid.cuh
       ├── wrapper.cu             # the fenced wrapper source of truth
       ├── wrapper_common.cuh     # + wrapper_<unit>.cu: the units nvcc compiles
       ├── robot.so
       ├── meta.json
       ├── build_inputs.json      # the build identity this entry was built under
       └── robot.build.log        # per-unit rc / seconds / cache hits, then the link

The cache uses two keys. The stage-1 input key is the SHA-256 of
``urdf_bytes + canonical_json(options) + grid_rbd_version`` plus the
codegen-source hash (every ``grid_codegen/``/``URDFParser`` file) and the
build identity: CUDA arch, ``nvcc`` path + version, host C++ compiler, the
content of the vendored GLASS headers, ``_compile.py``, the wrapper template,
the torch/jax ABI tags and the environment knobs. The knobs are the one list
in ``grid_codegen/env_knobs.py``: the generation-time knobs
``GRID_CUDA_TARGET_SHARED_MEM_BYTES``, ``GRID_CUDA_TARGET_LITE_SHARED_MEM_BYTES``,
``GRID_CUDA_SHARED_MEM_TYPE_SIZE_BYTES``, ``GRID_NO_LICM_BARRIER``,
``GRID_FDSVA_SO_MINV_TILE``, ``GRID_GLASS_REVISION`` and
``GRID_ENABLE_MUJOCO_KERNELS`` (``GENERATION_ENV_KNOBS``), plus the
bindings-only build knobs ``GRID_RBD_CXX_STD``, ``GRID_RBD_SPLIT_COMPILE`` and
``GRID_RBD_SPLIT_COMPILE_UNITS`` (``BINDINGS_ENV_KNOBS``, read by ``grid_rbd``
only). The benchmark and equivalence header caches key the generation list,
and a test keeps it equal to the reads in the tree. The identity also records
the resolved nvcc flag list (``grid_codegen/nvcc_flags.py``, printed by
``python -m grid_codegen.nvcc_flags``), so the experiment override
``GRID_NVCC_FP_FLAGS`` (``COMPILE_ENV_KNOBS``) never reuses a library compiled
under another flag set.

The stage-2 content key is the SHA-256 of exactly what ``nvcc`` compiled
(generated bytes + flag drivers + toolchain); the ``.so`` lives under it. A
stage-1 pointer is honoured only when the entry's ``build_inputs.json`` equals
the current identity, so a toolkit upgrade or a dirty GLASS checkout can never
return a stale ``.so``. A codegen edit whose emitted bytes are unchanged
re-runs generation only (no ``nvcc``), and ``force_rebuild`` is never needed
for correctness.

Below the content key sits the per-unit object cache. The ``.so`` is linked
from one object per wrapper unit (core + one per algorithm family), each keyed
by exactly its own compile inputs (unit text, ``grid.cuh``,
``wrapper_common.cuh``, flags, toolchain), so a content-key miss recompiles
only the units whose inputs changed: a wrapper-template edit to one family
costs that family's unit, and a ``grid.cuh`` change costs every unit.
``force_rebuild`` recompiles every unit and refreshes the object cache.
Objects are kept forever, like ``store/`` entries; ``GRID_RBD_OBJECT_CACHE_DAYS=N``
opts in to pruning objects not built or linked from in N days. Because CUDA
arch and toolchain are in the key, a roaming home directory (e.g. NFS-mounted
between a laptop and a desktop) safely keeps separate ``.so`` files per
machine.

.. _wrapper-compiler-environment:

Compiler include paths and wrapper reuse
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If your compiler environment defines ``CPATH``, ``C_INCLUDE_PATH`` or
``CPLUS_INCLUDE_PATH``, wrapper registration recompiles every unit into a new
store entry. Those search paths can select a different header even while their
values stay the same. This also applies when a variable is defined as an empty
string. The keys also cover the ordered values of ``NVCC_PREPEND_FLAGS`` and
``NVCC_APPEND_FLAGS``. A repeated scalar define such as ``-DROWS=8`` can hit
the cache. Injected include paths, response files, compiler-forwarding flags
and other unrecognized options trigger a fresh registration. The string alone
cannot identify every file such options read.

Plain ``-ccbin`` and ``--compiler-bindir`` selectors take precedence over
``NVCC_CCBIN``. Wrapper registration keys the selected host driver's path and
executable bytes and first version line, including the C++ link driver when
nvcc selects a companion. A driver without a readable version bypasses reuse.
If a launcher changes backends while reporting the same version and retaining
the same executable bytes, use ``force_rebuild=True`` to refresh the cached units.

A fresh registration under untracked include settings leaves shared object files and input-key pointers untouched.
Use ``build_plan`` to see the variables that triggered the rebuild and
``get_robot(name)`` to load the library you already registered. Removing these
variables restores normal reuse. On upgrading from 0.7.4, the first ordinary
registration rebuilds once because older cached objects could contain headers
from those search paths.

Override the cache root with ``$GRID_RBD_CACHE_DIR`` or
``cache_dir=...`` on ``register_robot``.

Garbage collection
~~~~~~~~~~~~~~~~~~

The store is content-addressed and never overwrites: re-registering a name
after a codegen, bindings or toolchain change binds it to a new entry and
leaves the old one behind, so a dev box accumulates entries no name points
to. ``python -m grid_rbd.gc_cache`` (or ``grid_rbd.gc_cache()``) reports
them (store entries no manifest name binds, dangling ``bykey`` pointers, dead
staging dirs) and ``--execute`` deletes them. Nothing a name still binds is
touched, and the per-unit objects are kept unless ``--objects-days N`` is
passed.

Compile on first use
~~~~~~~~~~~~~~~~~~~~

A first call pays the one-time build and says so: a one-line notice on stderr
(a ``WARNING`` on the ``grid_rbd`` logger, so it shows with no logging setup)
names the robot, the unit count and cores, the rough expectation it prints
("typically 1–3 min for an arm or quadruped", "about 10 min for a humanoid";
the measured numbers are in the cold/warm table on
:doc:`../getting_started/fast_robot_setup`) and the cache location; a second
line reports the elapsed time. When an implicit include path triggers a fresh
build, the notices name the variables and give the ``get_robot(name)`` call that
loads the result. ``GRID_RBD_QUIET=1`` silences both.
``get_robot(name, urdf_path=...)`` makes a miss compile and register that
URDF under ``name`` (``floating_base=`` and the other ``register_robot``
options are forwarded); a hit ignores the URDF. A name alone is never enough
to build from: the URDF bytes are the identity.

Dimensions, layouts and differentiability
-----------------------------------------

Every handle exposes three read-only widths (the legacy names remain as
aliases):

.. list-table::
   :header-rows: 1
   :widths: 14 22 64

   * - Name
     - Legacy alias
     - Meaning
   * - ``nq``
     - ``num_joints``
     - Configuration width: ``q`` is ``(B, nq)``. Fixed base: the joint
       count. Floating base: ``7 + joints``, ``[p(3), quat xyzw(4), joints]``.
   * - ``nv``
     - ``num_vel``
     - Tangent width: matrix and gradient outputs are ``nv``-wide
       (``minv`` is ``(B, nv, nv)``, ``*_gradient`` blocks are ``nv`` columns).
       Floating base: ``6 + joints``, ``[v_lin(3), omega(3), joints]`` in the
       pinocchio ``LOCAL`` convention (``output_convention="mujoco"`` flips the
       root block, see :doc:`../concepts/mjx_convention`).
   * - ``nb``
     - ``num_bodies``
     - Body count (base included on a floating base): ``f_ext`` is
       ``(B, nb, 6)`` or ``(B, 6*nb)``, one wrench per body in the link frame.

Velocity-space inputs and dynamics vector outputs are nv-wide. ``qd``,
``qdd`` and ``u`` are passed at the tangent width ``nv`` on every surface
(NumPy, JAX, PyTorch and the C ABI), and ``inverse_dynamics``,
``forward_dynamics``, ``aba``, ``nonlinear_effects`` and
``generalized_gravity`` return ``(B, nv)``. This is the Pinocchio and MuJoCo
convention; on a scalar-joint fixed base ``nq == nv`` and nothing changes. An
``nq``-wide padded array on a floating-base robot raises a ``ValueError``
naming the tangent width rather than being sliced silently. The kernels'
padded staging layout (:doc:`../concepts/input_output_abi`) is internal to
the compiled wrapper.

``jax`` and ``torch`` handles attach an analytic backward (a batched VJP
through the ``*_gradient`` kernels) to exactly the methods below; everything
else is forward-only on every backend. Differentiating a forward-only method
raises on both handles and never returns a zero gradient. On jax it is jax's
own ``ValueError`` for an FFI call without a rule ("The FFI call to ...
cannot be differentiated"). On torch it is a ``NotImplementedError`` that
names the method, raised when grad mode is enabled and an input requires a
gradient: detach the inputs or call the method under ``torch.no_grad()`` to
take the value alone. ``grid_rbd.torch.FORWARD_ONLY_METHODS`` lists the
methods. ``plant_step`` is forward-only without a load (``integrator``
returns the same step and is differentiable) and differentiable under a
world-fixed load, on both handles.

.. list-table::
   :header-rows: 1
   :widths: 30 26 44

   * - Method
     - Differentiable inputs
     - Notes
   * - ``forward_dynamics`` / ``aba``
     - ``q``, ``qd``, ``u``, ``f_ext``
     - ``∂qdd/∂u = M⁻¹``. A link-frame load enters through its generalized
       force, ``∂qdd/∂f_ext = M⁻¹ Jᵀ`` with ``J`` the stacked link-frame body
       Jacobians.
   * - ``inverse_dynamics``
     - ``q``, ``qd``, ``qdd``, ``f_ext``
     - ``∂τ/∂qdd = M(q)``, from the ``crba`` kernel in the convention of the
       call, and ``∂τ/∂f_ext = -Jᵀ``. An omitted ``qdd`` is a constant zero
       and has no cotangent.
   * - ``end_effector_pose``
     - ``q``
     - the derivative of the returned coordinates ``[xyz, rpy]`` (6 per EE),
       i.e. a coordinate, not a geometric, orientation derivative.
       ``fk_batched`` is the 7-coordinate position + quaternion surface and is
       forward-only.
   * - ``integrator``
     - ``q``, ``qd``, ``u``, ``f_ext``
     - through the baked ``integrator_with_gradient`` kernel (the same fused
       step + Jacobian that ``integrator_gradient`` / ``plant_step_gradient``
       return); ``dt``/steps are static. A link-frame load is differentiated
       for the schemes that evaluate the dynamics once (``euler``,
       ``semi_implicit_euler``, ``constant_acceleration``), where it adds
       ``Jᵀ f_ext`` to ``u``; a multistage scheme raises when its load
       cotangent is requested. On a floating base or a spherical
       joint the state cotangent of ``x_{k+1}`` is pulled onto the kernel's
       tangent rows at ``q_{k+1}`` by the chart's output map (``R(q_{k+1})``
       on the pin linear block, ``0.5 q (x) (delta, 0)`` on each quaternion
       block), then the ``q`` cotangent is pulled back to the input
       quaternion as for every other op.
   * - ``inverse_dynamics_wrt_params``
     - ``params``, ``q``, ``qd``, ``f_ext``
     - local parameter sensitivity (``∂τ/∂π`` via the regressor at
       ``qdd = 0``) plus the ordinary ``q``/``qd``/``f_ext`` cotangents; see
       below.
   * - ``forward_dynamics_wrt_params``
     - ``params``, ``q``, ``qd``, ``u``, ``f_ext``
     - local parameter sensitivity (``∂qdd/∂π = -M⁻¹Y``) plus the ordinary
       ``q``/``qd``/``u``/``f_ext`` cotangents; see below.

A backward pass launches only the kernels of the inputs that are
differentiated, and a build is asked only for those. Differentiating
``inverse_dynamics`` in ``qdd`` needs ``crba`` in the ``algorithm_list``; the
cotangent of a link-frame ``f_ext`` needs the world-form kernels, which are
generated with ``inverse_dynamics`` for a robot without polynomial joint
coupling. A build that lacks the kernel raises at differentiation time and
names it. No differentiable input returns a zero in place of its derivative.
The kernels behind the ``qdd`` and ``f_ext`` cotangents check the
model-version stamp of the forward like every other gradient kernel, so a
backward pass that differentiates in those inputs alone also refuses a
runtime model edit made after the forward.

Each of these is a reverse-mode VJP only. There is no forward-mode
(``jax.jvp`` / ``jax.jacfwd`` through them fails) and no higher-order
autograd (differentiating the backward again is not supported; use the
explicit second-order kernels ``idsva_so`` / ``fdsva_so`` /
``end_effector_pose_hessian``, which are forward-only outputs), and
``jax.vmap`` composes only along the batch axis. The ``q`` cotangent on a
floating base is the exact ambient pullback through the kernel's quaternion
normalization (pinocchio handles) or the on-manifold pullback (``mjx``
handles); see *Gradient semantics* under the PyTorch section.

``*_wrt_params`` are local sensitivities, not parameterized functions.
``inverse_dynamics_wrt_params(q, qd, params)`` returns the same torque the
baked (or current runtime) inertial table gives, whatever ``params`` is
passed; the operand exists so that the backward can supply ``∂τ/∂π`` through
the regressor VJP. Use them as the linearization point for sysID /
calibration (the gradient with respect to ``π`` at the current model), not
as a function evaluated at a different ``π``. To change the model, call
``set_inertia_params`` (``runtime_inertia=True`` builds). The API does not
offer a functional parameterized forward.

.. warning::

   Joint damping and friction are off by default, except on the MuJoCo
   interfaces. With ``output_convention="mujoco"`` the default is on, because
   MuJoCo applies both by default, so the same robot gives different
   accelerations under the two conventions unless ``use_joint_dynamics`` is set
   explicitly. With the option on, GRiD and MuJoCo agree while a joint is
   moving and differ at rest, where MuJoCo's friction is a constraint and
   GRiD's is a torque that vanishes at zero velocity. See
   :doc:`../getting_started/migrating_to_0_7_6`.

Joint damping and friction are opt-in on the standard interfaces. ``register_robot(use_joint_dynamics=True)``
applies the URDF ``<dynamics damping= friction=>`` values as the joint-local
bias ``damping*qd + friction*s(qd)`` (a mimic follower's folds into its
leader's slot as ``alpha^2*damping`` and ``|alpha|*friction``, see
:doc:`/user_guide/concepts/closed_loops`) in ``inverse_dynamics``,
``forward_dynamics`` and ``aba``, and carries its derivative through the
gradients. The shape ``s`` is ``friction_model``: ``"sign"`` (the default)
applies ``sign(qd)``, whose derivative is zero almost everywhere, so a
linearization at rest sees no friction slope. ``"tanh"`` applies
``tanh(qd/w)`` with the width ``friction_width`` (0.03 rad/s unless given,
one scalar or one value per velocity slot); its slope ``(friction/w)
sech^2(qd/w)`` enters the velocity diagonal of ``inverse_dynamics_gradient``
and, through composition, ``forward_dynamics_gradient``, and its second
derivative ``-(2 friction/w^2) tanh(qd/w) sech^2(qd/w)`` enters the qd-qd
triple diagonal of ``idsva_so`` and ``fdsva_so``. The reference is
``RBDReference(robot, use_joint_dynamics=True, friction_model=,
friction_width=)``. A ``runtime_joint_dynamics`` build stores the width as the
third row of the mutable table, so ``set_joint_dynamics(friction_width=)``
changes it without a recompile; the handle reports ``friction_model`` and
``joint_friction_width``.

Rotor armature
~~~~~~~~~~~~~~

Pass ``armature=a`` to ``register_robot``, ``load_robot``, ``warm_robot`` or
``build_artifact`` to bake reflected rotor inertia. The vector has shape
``(nv,)`` in native reduced velocity order. Values must be finite and
nonnegative; floating-root and spherical slots must be zero. Omitting the
vector means zero armature. Baked execution adds no mutable table.
Positive values below the selected precision's smallest normal number are
rejected, including values that would round to zero. This keeps host readback
consistent with kernels compiled with flush-to-zero arithmetic.

``handle.armature_slots`` gives the independent scalar slots in compact column
order. ``handle.num_armature_params`` is their count and ``handle.armature_units``
gives kg m^2 for angular slots and kg for prismatic slots. Mimic followers do
not own additional columns. A mimic coordinate's value is effective reduced
inertia, not an automatically inferred motor inertia for every follower.
For a constant-ratio transmission a caller may supply the effective inertia
on its independent slot. This hand fold does not apply to a polynomial
follower: its configuration-dependent ratio would add both variable inertia
and velocity terms. Follower rotor identification is not supported.

Add ``runtime_armature=True`` only when explicit updates are needed. Each new
context starts from the artifact's supplied vector. ``set_armature(a)`` changes
that context without compiling; aliases observe the same table. Another
``context()`` starts from the initializer, not the parent's current values.
``handle.initial_armature`` returns a copy of that immutable initializer and
``handle.armature`` returns a copy of current values in either storage mode.
Runtime readback may synchronize and belongs outside the inner loop.

Construction values and the runtime flag enter artifact identity. Changing a
construction vector may compile another artifact. Re-registering the same
artifact does not reset its live table. A fresh-process prepared load needs
neither URDF parsing nor nvcc and restores the compiled initializer. Deploy
fitted values by baking them, or save them separately and call the setter after
loading a runtime artifact. A prepared artifact does not save live mutations.

Armature adds ``diag(a)`` to the effective mass matrix and ``a*qdd`` to inverse
dynamics. Total kinetic energy includes ``0.5*sum(a*qd**2)``. The existing
ten-per-body inertial regressor retains its columns; rotor terms are separate.
This is a reduced-coordinate inertia model, not explicit rotor-body dynamics.

For generated C++ consumers, pass ``armature=a`` to the generator constructor.
Runtime builds provide ``validate_armature_params``,
``set_armature_params_checked`` and ``get_armature_params_checked`` with a
buffer length and CUDA error return. Callers own synchronization around their
model. Python contexts serialize mutation with admitted calls and invalidate
deferred state-autograd work; invalid input changes neither values nor epoch.
A failed device copy does not promise rollback.

Armature identification
~~~~~~~~~~~~~~~~~~~~~~~

``handle.armature_regressor(qdd)`` returns the compact block
``diag(qdd) S``, where column ``c`` of ``S`` selects
``handle.armature_slots[c]``. Its shape is ``(..., nv, num_armature_params)``;
it depends on acceleration, not on the current armature values. NumPy, JAX and
PyTorch evaluate this small selection directly; JAX and PyTorch can differentiate
it with respect to acceleration. Floating-root and spherical coordinates own no
columns. A model with no supported scalar coordinates has an empty column block.

Request ``"forward_dynamics_armature_gradient"`` in ``algorithm_list`` for
``handle.forward_dynamics_armature_gradient(q, qd, u, f_ext=...)``. It returns
``-Minv[:, armature_slots] * qdd[armature_slots]`` in the same compact column
order. Here ``qdd`` is the actual forward acceleration at the supplied torque,
gravity and external loads, using the installed inertia, joint-dynamics and
armature parameters. The derivative holds those inputs and other parameters
fixed. Baked and runtime armature use the same formula. This API currently uses
native/Pinocchio coordinates; it refuses a floating MuJoCo view. It provides
explicit first parameter derivatives, not automatic higher derivatives.

The sensitivity executes one forward-dynamics operation, consuming its retained
inverse before scratch reuse. One context admission spans the calculation, so a
setter cannot change the model between acceleration and inverse evaluation. It
does not compose separately admitted Python ``forward_dynamics`` and ``minv``
calls. The NumPy sensitivity releases the Python GIL during its admitted native
call. Keep input buffers unchanged until return. This mutation-ordering contract
does not permit simultaneous compute submissions into the same context's staging
buffers; use separate contexts for concurrent pipelines.
Ordinary builds allocate no additional identification output; opt-in
builds add ``nv * num_armature_params`` output elements per batch entry but no
new dynamics workspace.

For generated CUDA, ``armature_regressor_device(out, qdd)`` is a collective
block-stride write; keep its output disjoint from its acceleration input and
synchronize before consuming its result.
``forward_dynamics_armature_gradient_device`` is a shared-tier collective that
returns synchronized output. Reserve
``FORWARD_DYNAMICS_ARMATURE_GRADIENT_DEVICE_SHARED_MEM_BYTES<T>()`` and keep its
inputs and output disjoint from that dynamic arena. The kernel and host surfaces
support the existing forward-dynamics workspace-backed tiers. Native consumers
own the model's lifetime and synchronization; the device helper cannot serialize
external setters. Both outputs are row-major ``nv`` by the compact column count.
The helper's size is unspilled even if a kernel tier chooses a workspace-backed
layout. Check that it and the caller's static storage fit the device's shared
memory limit before launching; use the kernel surface when they do not.

The ten-per-body regressor is unchanged. To fit link inertia and armature
together, concatenate ``[Y_inertia, Y_armature]`` and subtract known friction and
external-load contributions from measured torque. This equation does not imply
that those contributions are part of the inertial or armature columns. For
batched states and accelerations in the native coordinate convention, a NumPy
stacking recipe is:

.. code-block:: python

   # Request "inverse_dynamics_regressor" when registering handle.
   Y_inertia = handle.inverse_dynamics_regressor(q, qd, qdd)
   Y_armature = handle.armature_regressor(qdd)
   Y = np.concatenate((Y_inertia, Y_armature), axis=-1)
   # theta = [ten-per-body inertial parameters in the regressor's order,
   #          armature[handle.armature_slots]], not the full nv-slot table.
   design = Y.reshape(-1, Y.shape[-1])
   target = (measured_torque - known_bias).reshape(-1)
   theta, residuals, rank, singular_values = np.linalg.lstsq(
       design, target, rcond=None)

Here ``known_bias`` contains independently known friction and external-load
torques with their inverse-dynamics signs, at the same states as the samples.
Do not subtract gravity: its inertial contribution is already in
``Y_inertia``. This unconstrained least-squares recipe does not enforce physical
inertias or nonnegative armature, and does not imply
full identifiability: excitation and parameter dependencies can make the joint
design rank deficient. The example ``examples/armature_identification.py`` keeps
link inertias known, reports singular values and held-out torque error, and
rejects an unexcited negative control. It uses synthetic, noise-free state and
torque measurements. It is not a general system-identification solver.
The example is distributed in the source repository, not the wheel. With GRiD
installed, run ``python examples/armature_identification.py /path/to/robot.urdf``
from a source checkout; add ``--floating-base`` for a floating model.

Thread overrides are requests, not permission to exceed a compiled kernel's
resource limit. Native, JAX and PyTorch launches clamp to that kernel's
``maxThreadsPerBlock``. The requested value is not evidence of the executed
thread count; inspect ``kernel_max_threads`` for algorithms that expose it.

Runtime geometry limits
~~~~~~~~~~~~~~~~~~~~~~~

Runtime tables reach dynamics, not baked kinematics. ``runtime_inertia``,
``runtime_transform``, ``runtime_joint_dynamics`` and ``runtime_armature`` rebuild the dynamics
tables from a mutable device table once per launch, so ``inverse_dynamics``,
``forward_dynamics``, their gradients and the second-order kernels follow
``set_*_params`` with no recompile. The homogeneous-transform path used by
``end_effector_pose`` / ``end_effector_pose_gradient`` / ``_hessian`` /
``frame_jacobian`` / ``fk_batched`` reads the baked joint origins: after
``set_transform_params`` the kinematics still report the URDF geometry. This
is a documented partial capability that cannot be worked around from Python;
consistent kinematic updates are a separate feature (register item).
Runtime inertia updates do reach energy, CoM, centroidal momentum and their
centroidal derivatives; those quantities use the live body inertia table while
retaining the baked joint geometry.

End-effector target selection
-----------------------------

By default ``register_robot`` uses GRiD's default EE choice (all leaf
nodes). Pass ``ee_joint_names=["iiwa_joint_7"]`` to bake a specific
fixed-joint target into the codegen:

.. code-block:: python

   handle = grid_rbd.register_robot(
       name="iiwa14_wrist",
       urdf_path="iiwa.urdf",
       ee_joint_names=["iiwa_joint_7"],
   )

A different ``ee_joint_names`` value lands in a separate cache entry, so
both targets can coexist in the cache.

Contact frames and welded tools
-------------------------------

``register_robot(contact_frames=[...])`` takes a list of fixed-joint names
and bakes the contact family into the build: the handle gains the
``contact_fext`` method (per-contact-frame world-aligned wrenches to
joint-local ``f_ext``) and a ``contact_frames`` property. The kwarg
re-keys the ``.so`` cache, so contact and non-contact builds coexist. It
is accepted by every backend's ``register_robot`` (NumPy, JAX, PyTorch)
and composes with a subset ``algorithm_list``; e.g.
``algorithm_list=["inverse_dynamics", "forward_dynamics"]`` plus
``contact_frames=[...]`` builds only the dynamics cores and the contact
family (the ``bindings/examples/multi_contact_fext.py`` recipe).

The baked contact set also exposes its origins to CUDA/plant consumers:
``grid::contact_frame_positions_device`` (the
``3*NUM_CONTACT_FRAMES`` world positions of the points ``f_ext_body`` takes
the wrench about, registration order) and
``grid::contact_frame_positions_gradient_device`` (``3 x NUM_VEL`` per
frame, layout ``[3*NUM_VEL*f + 3*vi + row]``, floating tangent
``[v_lin; omega; joints]``), with the caller-scratch wrappers
``grid_plant::contact_frame_positions[_gradient](…, s_scratch, …)`` sized by
``CONTACT_FRAME_POSITIONS[_GRADIENT]_DYNAMIC_SHARED_MEM_COUNT``. They ride
the multi-target emitters, so a dynamics-only ``algorithm_list`` still gets
them. There is no Python method yet; the device/plant layer is the consumer.
The same caller-scratch pair exists for the default multi-target batch (the
``multi_target_batch`` option / collision spheres):
``grid_plant::multi_target_position[_gradient](…, s_scratch, …)`` with
``s_scratch`` sized by the constexpr
``MULTI_TARGET_POSITION[_GRADIENT]_DYNAMIC_SHARED_MEM_BYTES<T>()``. This is
the raw evaluator a consumer's own FK carve would otherwise have to compose.

``register_robot(enable_tool=True)`` enables the runtime welded-tool
surface (``attach_tool`` / ``detach_tool`` / ``tool_fext``) by turning
on the runtime inertia table + runtime contact surface, all with no
recompile at attach time. See
``bindings/examples/AGENT_INTEGRATION_GUIDE.md`` and
``bindings/examples/tool_use.py`` for the full recipes.

.. _jax-ffi-quickstart:

Host round trips (numpy): allocate once, reuse
----------------------------------------------

The numpy methods return a fresh array per call. For the large outputs
(``idsva_so`` / ``fdsva_so``: ``4·NV³`` floats per batch item, 702 MB on g1
at batch 1024) that costs a device-to-host copy into the context's
page-locked mirror plus a host memcpy into the new array, and ~120 ms per
call. The robotics pattern is to allocate once and reuse:
``handle.pinned_empty(shape)`` returns a page-locked array in the compute
dtype, and ``out=`` makes the generated host wrapper copy device-to-host
straight into it, with no host memcpy, at the PCIe rate. The returned
tensors are views of ``out``. ``out`` may also be an ordinary C-contiguous
array (then the copy is driver-staged, still without the extra memcpy);
wrong shape/dtype/contiguity is refused with a clear error.

.. code-block:: python

   h = grid_rbd.get_robot("g1")
   out = h.pinned_empty((B, 4 * h.num_vel ** 3))          # once
   for q, qd, qdd in trajectory:                           # many
       so = h.idsva_so(q, qd, qdd, out=out)                # so.d2tau_dqdq, so.dM_dq, ...

Measured (g1 ``idsva_so`` @1024): ~40 ms with a pinned ``out``
versus 120 ms through a fresh array; see the torch/JAX sections below for the
same pattern on those surfaces. Page-locked memory is a limited resource, so
do not allocate it per call.

The first-order gradients take ``out=`` too. Their buffer is the flat
``(B, 2·NV²)`` block the device writes, one column-major ``NV × 2NV`` matrix
per item, and the returned ``(B, NV, 2NV)`` array is a view of it, so no
array is allocated and nothing is re-laid-out on the host:

.. code-block:: python

   out = h.pinned_empty((B, 2 * h.num_vel ** 2))            # once
   for q, qd, qdd in trajectory:                             # many
       dtau = h.inverse_dynamics_gradient(q, qd, qdd, out=out)   # view of out
       dtau_dq, dtau_dqd = dtau[..., :h.num_vel], dtau[..., h.num_vel:]

The view is column-major per item (not C-contiguous); wrap it in
``np.ascontiguousarray`` if a consumer needs C order. Reusing ``out`` on the
next call overwrites the values the earlier view shows.

JAX FFI (``grid_rbd[jax]``)
---------------------------

Install with ``pip install -e ".[jax]"`` to get the JAX bridge.
The same per-robot ``.so`` is shared with the plain wrapper, so there is no
recompile on first ``grid_rbd.jax.register_robot``:

.. code-block:: python

   import grid_rbd.jax as grid_jax
   import jax

   handle = grid_jax.register_robot(name="iiwa14", urdf_path="iiwa.urdf")

   @jax.jit
   def step(q, qd, u):
       return handle.forward_dynamics(q, qd, u)

Methods slot into the JAX FFI machinery as ``ffi_call`` targets
running on JAX-supplied CUDA streams. Inputs may be numpy or
``jax.Array``; JAX moves data to device transparently before the
handler runs, and outputs stay device-resident.

Keep outputs resident when the next consumer is on the GPU. When numpy is
needed, ``grid_rbd.jax.to_host(outputs)`` moves an array or any pytree of
arrays through XLA's ``pinned_host`` memory kind and returns zero-copy numpy
views: on a 702 MB ``idsva_so`` output (g1, batch 1024) it takes 41 ms
against 141 ms for ``jax.device_get``. The pinned route costs about 20 µs
per array, so by default (``pinned="auto"``) only arrays of at least 256 KiB
take it and smaller ones go through ``jax.device_get``; ``pinned=True`` /
``pinned=False`` force either route. It falls back to ``jax.device_get`` on
devices without that memory kind. For device-side allocate-once reuse,
``jax.jit(..., donate_argnums=...)`` lets XLA write an output into a donated
input buffer.

JAX surface: the core dynamics / kinematics / SO methods are bound via
FFI and JIT-compatible (the SO methods ``idsva_so`` / ``fdsva_so`` follow
the plain wrapper's tuple-of-four convention), with autograd-aware
``inverse_dynamics`` / ``forward_dynamics`` (qdd-aware), ``end_effector_pose``,
``f_ext`` parity, and the inertial-parameter (π) regressor VJP path. The
centroidal / kinematics value ops (``generalized_gravity``,
``nonlinear_effects``, ``energy``, ``com``, ``ccrba``, ``dccrba``,
``cmm_time_variation``, ``coriolis_matrix``, ``frame_jacobian`` /
``frame_jacobian_dot``, ``frame_velocity`` / ``frame_acceleration`` and
their gradients, ``osc_inertia``, and the KE/PE regressors) are
exposed on the jax and torch surfaces too (forward-only, no autograd).

PyTorch backend (``backend="torch"``)
-------------------------------------

``register_robot(..., backend="torch")`` returns a ``TorchRobotHandle``
whose methods return ``torch.Tensor``. The differentiable
algorithms (``inverse_dynamics`` / ``forward_dynamics`` / ``aba`` /
``end_effector_pose`` / ``integrator``) are autograd-aware: their backward
passes are analytic, reusing the existing ``*_gradient`` kernels. The
remaining methods are forward-only ops and raise when an input requires a
gradient under grad mode (see the table above). The ``.so`` is shared with the
numpy/JAX surfaces; the torch op block is compiled in under
``-DGRID_RBD_WITH_TORCH`` when torch is present at register time.

.. code-block:: python

   import grid_rbd, torch

   h = grid_rbd.register_robot("iiwa14", urdf_path="iiwa.urdf", backend="torch")

   q  = torch.randn(64, h.num_joints, device="cuda", requires_grad=True)
   qd = torch.randn(64, h.num_joints, device="cuda", requires_grad=True)
   u  = torch.randn(64, h.num_joints, device="cuda", requires_grad=True)

   qdd = h.forward_dynamics(q, qd, u)   # autograd-aware torch.Tensor
   qdd.sum().backward()                 # gradients flow to q, qd, u

Gradient semantics
~~~~~~~~~~~~~~~~~~

The gradients mean the same thing on both backends.

On a floating base, with respect to ``q``, the analytic kernels
differentiate in the Pinocchio free-flyer tangent chart (``[v_lin local, ω
local, joints]``, nv-wide; that is what ``inverse_dynamics_gradient`` etc.
return). The public ``q`` is ``[pos(3), quat_xyzw(4), joints]`` (nq = nv+1),
and ``jax.grad`` / ``q.grad`` return the exact pullback to that layout: the
kernels evaluate ``R(p/|p|)``, so the value is ``f ∘ normalize`` on the
ambient quaternion and the gradient is its true ambient derivative (central
differences over any ``q`` component agree, including for a non-unit
quaternion; the radial direction is a null direction). Under
``output_convention="mujoco"`` the twins use the mjx free-joint chart
(linear world, angular local, ``quat_wxyz``) and expect a unit quaternion
(they do not renormalize): the returned ``q`` cotangent is the on-manifold
pullback (zero radial component). To obtain the tangent-space gradient
instead, contract the cotangent with the ``*_gradient`` Jacobian. Spherical
joints have their own four-position/three-tangent quaternion blocks. Their
pullbacks use the model's per-joint coordinate offsets, not a floating-root
assumption. Old spherical artifacts without this layout metadata must be
re-registered before using framework autodiff.

A link-frame ``f_ext`` is a differentiated input, and the ``q``/``qd``
gradients are taken at the given force (a fixed body-local wrench has
q-dependent joint torques). ``f_ext`` is ``(B, num_bodies, 6)`` or
``(B, 6*num_bodies)``; a single unbatched force, ``(num_bodies, 6)`` or
``(6*num_bodies,)``, is applied to every row, and a shape that does not match is rejected
before the FFI call (the native handlers reject a batch mismatch too).

Shared runtime lifetime
~~~~~~~~~~~~~~~~~~~~~~~

Backend handles referring to the same compiled artifact share its model and
arena. Closing or collecting one handle does not reset the others.
Framework-allocated arena buffers are retained by the shared native owner
until the last Runner closes, and outstanding device work is completed
before that buffer is released. A fresh runtime allocates lazily on its
first operation or parameter update, so CUDA allocation errors can surface
there rather than during registration. A framework view opened after a NumPy
arena is already live reuses it; it does not replace the allocator or erase
inertia, transform, or tool updates. Isolation is opt-in: ``handle.context()``
(numpy, jax and torch handles alike) opens a runtime context of its own on
the same artifact, with its own arena, tables, streams and launch overrides;
see the *Runtime contexts* concepts page. Concurrent operations on one
context's scratch are still not independently safe (per-call leases are a
later increment). Runtime-parameter mutations (``set_inertia_params``,
``attach_tool`` …) are serialized against every in-flight call and bump
``handle.model_version``; a torch or JAX backward whose forward ran under an
older version raises (``model mutated between forward and backward``) instead
of differentiating the new model, so recompute the forward after mutating.

For fixed-batch, low-launch-overhead replay (MPC / training),
``handle.capture(method, *example_inputs, **kwargs)`` returns a
``GraphCallable`` backed by a CUDA graph. A mandatory off-graph warmup
runs the one-time >48 KB dynamic-smem opt-in (illegal during capture)
before the graph is recorded. A graph bakes device addresses and the model
epoch it was captured at: every replay takes a replay admission on its
context and is refused (``RuntimeError``) after a runtime-parameter mutation
(recapture) or after the context was closed; ``static_out`` is overwritten by
the next replay, so clone it to keep a value (see the *Runtime contexts*
concepts page):

.. code-block:: python

   g = h.capture("forward_dynamics", q, qd, u)   # warmup + capture
   qdd = g(q_new, qd_new, u_new)                 # copy_ + replay

Host round trips on the torch surface follow the allocate-once pattern.
``.cpu()`` on a large device output goes through a pageable staged copy
(~3 GB/s here). Allocate page-locked mirrors once with
``grid_rbd.torch.pinned_host_like(out)`` (a tensor or a tuple, e.g.
``g.static_out``) and fill them with ``grid_rbd.torch.copy_to_host(host, out)``
or, for a captured graph, ``g.replay_into(host)``: a ``non_blocking`` copy at
the PCIe rate followed by a stream sync. Measured on g1 ``idsva_so`` at
batch 1024 (702 MB): 39.5 ms vs 238 ms for ``.cpu()``. Inputs can take the
same route: ``torch.from_numpy(a).pin_memory().to("cuda", non_blocking=True)``.

.. code-block:: python

   g = h.capture("idsva_so", q, qd, qdd)
   host = grid_rbd.torch.pinned_host_like(g.static_out)   # once
   for q_new in trajectory:                                # many
       g.static_in[0].copy_(q_new)
       so = g.replay_into(host)                            # so.d2tau_dqdq, so.dM_dq, ...

.. note::

   The backward VJP contractions run torch's own CUDA kernels, so the
   installed torch wheel must carry kernels for the GPU's compute capability.
   We run torch 2.12.0 cu128 on an RTX 5090 (sm_120) with a CUDA 13.2 nvcc
   toolkit; the wheel's CUDA 12.8 runtime and the toolkit are separate things.
   A torch wheel without sm_120 kernels fails in the backward with torch's "no
   kernel image is available" error. Other torch wheels are untested. The
   ``grid`` / ``grid_plant`` kernels themselves are always nvcc-built for the
   detected arch and are unaffected.

``grid_plant`` cost / barrier / plant-step methods
--------------------------------------------------

The handle also exposes the generated ``grid_plant`` trajectory-
optimization surface (validated against ``RBDReference._PlantMixin``).
All take/return 2D arrays with axis 0 = batch; cost methods return
``(value, grad, hess)`` and barriers return ``(value, grad, hess_diag)``.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Method
     - Returns
   * - ``quadratic_state_cost(x, x_des, Q)``
     - ``value (B,)``, ``grad (B, NX)``, ``hess (B, NX, NX)``
   * - ``quadratic_input_cost(u, u_des, R)``
     - ``value (B,)``, ``grad (B, NV)``, ``hess (B, NV, NV)``
   * - ``ee_pos_cost(q, p_des, W)``
     - ``value (B,)``, ``grad (B, 2*NV)``, Gauss-Newton ``hess (B, 2*NV, 2*NV)``
   * - ``com_cost(q, p_des, W)``
     - ``value (B,)``, ``grad (B, 2*NV)``, Gauss-Newton ``hess (B, 2*NV, 2*NV)`` (CoM tracking)
   * - ``momentum_cost(q, qd, h_des, W)``
     - ``value (B,)``, ``grad (B, 2*NV)``, Gauss-Newton ``hess (B, 2*NV, 2*NV)``
       in tangent ``[dq | dv]`` order, configuration and cross blocks included
       (built on ``dccrba``; an exact cost Hessian is not implied)
   * - ``joint_position_barrier(var, lower, upper, mu)``
     - ``value (B,)``, ``grad (B, NP)``, ``hess_diag (B, NP)``
   * - ``joint_velocity_barrier(var, lower, upper, mu)``
     - as above over ``NV``
   * - ``joint_torque_barrier(var, lower, upper, mu)``
     - as above over ``NV``
   * - ``plant_step(x, u, dt, integrator_type="euler")``
     - ``(B, NX)`` next state
   * - ``plant_step_gradient(x, u, dt, integrator_type="euler")``
     - ``(B, 2*NV, 3*NV)`` ``[A|B]`` = ``d x_{k+1}/d(x,u)``
   * - ``plant_step_hessian(x, u, dt, integrator_type="euler")``
     - ``(B, 2*NV, 3*NV, 3*NV)`` second-order sensitivity ``d²x_{k+1}/d(x,u)²``
       (fixed- and floating-base, euler/semi-implicit-euler; RK deferred)

``plant_step_hessian`` is computed by the NumPy handle; the JAX and PyTorch
handles run it through that handle on concrete arrays and return a framework
array (a traced or gradient-carrying call raises). See :doc:`../concepts/algorithms/integrators_and_plant` for
input layouts, diagonal weights and derivative scope.

``plant_step_gradient`` uses a full shared-memory arena. It rejects a model
whose arena exceeds the active device's per-block capacity; use
``integrator_gradient(q, qd, u, dt)`` for the equivalent state-transition
Jacobian through the tiered workspace path. The two allocations are not
interchangeable: a spill-selected integrator allocation can be smaller than
the plant layout. Native callers of ``plant_step_gradient_arena<T>::carve``
must allocate
``grid_plant::PLANT_STEP_GRADIENT_DYNAMIC_SHARED_MEM_BYTES<T>()`` bytes.
An enclosing kernel must also budget its own static and dynamic storage.

External forces (``f_ext``)
---------------------------

Per-body external forces are an opt-in feature of the underlying CUDA
codegen and the ``RBDReference`` oracle (link frame, subtracted from the
per-body force; ``None`` reproduces the no-force path). The generated host
wrappers carry the ``d_f_ext`` argument, and an ``f_ext=`` kwarg is exposed
on the ``RobotHandle`` methods whose result depends on it:
``inverse_dynamics``, ``forward_dynamics``, ``aba`` and their gradients,
``nonlinear_effects``, ``idsva_so``, ``fdsva_so``, the ``integrator`` and
``plant_step`` families and the parameter gradients. The same methods take
``wrench_convention`` and ``point``; on the MuJoCo interfaces ``f_ext`` is
MuJoCo's ``xfrc_applied`` by default.

See also
--------

* :doc:`benchmarks`: bench harness and what the methods cost.
* :doc:`../concepts/algorithms/index`: algorithm-level docs.
* :doc:`../../api_reference/model_coordinates`: the handle's ``model_descriptor``,
  coordinate ownership and named frames.
* :doc:`../../api_reference/integration_conventions`: what ``plant_step_gradient``
  and ``plant_step_hessian`` differentiate on a floating base or a spherical joint.
