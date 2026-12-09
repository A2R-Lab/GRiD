Collision code generation
=========================

GRiD generates CUDA routines for self- and environment-collision checks from
URDF collision geometry. This is collision checking, not a contact-dynamics
simulator. The collision interface is generated CUDA C++, not a promise that
every collision operation is exposed through the NumPy, JAX, or PyTorch handles.

Generate collision routines
---------------------------

After the :doc:`installation <../getting_started/installation>`, run from the
repository root with a URDF whose collision assets resolve on your machine:

.. code-block:: shell

   grid-generate path/to/robot.urdf --collision --collision-res 0.10,0.05

This enables collision code generation and a coarse-to-fine covering-sphere
representation. The generated ``grid_collision::config_free`` device routine
checks a configuration against the configured self-collision pairs and obstacle
environment. It is called from your CUDA code, with device model/environment
data and the required scratch storage.

``--collision-native`` selects a representation using native sphere/capsule
rows where supported; remaining geometry uses covering spheres. It is a
different approximation and must be labeled separately in a comparison.

The repository example ``examples/codegen/generate_collision.py`` shows the
programmatic two-tier flow. See ``grid_codegen/cli.py`` for the current CLI and
``grid_codegen/collision/grid_collision_geometry.cuh`` for geometry types.
The integration notes in ``grid_codegen/collision/HANDOFF.md`` describe scratch
layouts and device calls; older module-name examples there predate the current
``grid-generate`` entry point.

Device API surfaces
-------------------

Two device entry points share the same baked sphere batch (``NUM_COLLISION_SPHERES`` spheres,
``sphere_anchor`` / ``sphere_offset`` / ``sphere_radius`` in ``namespace grid_collision``,
``_broad``-suffixed twins for the broad tier of a two-tier model):

* ``grid_collision::config_free<T>(s_q, d_robotModel, env, ...)``: the block-cooperative check
  from joint positions: it runs the batched sphere extractor, then checks self pairs and the
  environment thread-per-range / thread-per-sphere and returns one block-uniform verdict. With a
  two-tier model the broad tier runs first and the fine tier only for the links it flags; the
  verdict equals a fine-only check.
* ``grid_collision::warp::config_free<T>(s_Xworld, env, w_scratch)`` and
  ``grid_collision::warp::collision_distance<T>(s_Xworld, env, s_dist, s_normal, w_scratch)``: the
  same verdict / per-sphere clearance for a caller that already holds the joint world transforms
  (column-major 4x4 per movable joint, e.g. from ``ee_pose_inner_warp``), evaluated by one warp
  with lanes striding the spheres (``w_scratch`` = ``grid_collision::warp::W_SCRATCH_FLOATS``
  floats per warp). This is the entry point for multi-warp solvers that need a verdict inside one
  warp of a block (one IK candidate per warp); sphere positions are formed in ``float`` even for
  ``T = double``. The two surfaces are gated against each other on random configurations and
  environments (``test/cuda_equivalents/test_cuda_collision_warp.py``).

Both checkers take two trailing optional arguments: ``margins`` and ``check_self``.
A scalar in the margin position still applies to both environment and self checks;
the default is zero. To choose them independently, pass ``CollisionMargins<T>``
(``CollisionMargins<float>`` for the warp surface). Its fields are
``environment_margin`` and ``self_margin``, in metres. The host factory validates
finite, nonnegative inputs and resolves optional overrides:

.. code-block:: cpp

   auto same = grid_collision::make_collision_margins<float>(0.02f);
   auto separate = grid_collision::make_collision_margins<float>(0.02f, 0.03f, 0.0f);
   // Common 2cm, environment 3cm, self explicitly zero.
   auto self_only = grid_collision::make_collision_margins<float>(0.02f, std::nullopt, 0.005f);
   // Environment inherits 2cm; self overrides to 5mm.

Pass the resolved value into the kernel and then into the existing margin position.
Direct host/device construction ``CollisionMargins<T>{environment, self}`` is a
low-level path with the same finite/nonnegative precondition, without runtime
validation. No negative or NaN sentinel means inheritance. ``check_self`` remains
the final argument (default ``true``); setting it to ``false`` skips both self
passes irrespective of ``self_margin``.

A hit occurs when a raw clearance is below the corresponding margin. Environment
checks inflate the robot radius; self checks inflate only one pair member, not
both. Exact contact at the threshold is free, subject to floating-point rounding.
Both tiers use the same per-side values, preserving the covering argument.
``collision_distance``, normals and derivatives still report raw geometric values;
``collision_cost`` retains its own independent scalar margin. Tests cover asymmetric
and inherited margins, explicit zero, the previous two-call consumer pattern,
block/warp agreement, capsule rows and exactly representable boundary cases.

The obstacle set itself comes from plain arrays. ``grid_collision::make_host_environment``
takes one row per obstacle (spheres as ``x y z r``, capsules as the two endpoints and a
radius, cuboids as centre, unit quaternion ``w x y z`` and full dimensions, planes as a
normal and offset), validates every row and returns a ``HostEnvironment`` whose ``view()``
feeds the host instantiations of the primitives. ``DeviceEnvironment`` copies those lists to
the current device, records it, hands out the ``Environment`` kernels take by value, frees on
destruction and can be moved but not copied; ``make_device_environment`` does both in one
call. The gate compares the owned view with a hand upload of the same lists (identical
verdicts and clearances), the host primitives with the device ones, and the free device
memory before construction and after destruction
(``test/cuda_equivalents/test_cuda_collision_environment.py``).

Geometry coverage and correctness
---------------------------------

* Sphere spacing controls geometry resolution and work. Coarse-to-fine checks
  are intended to match the fine-only verdict for the same representation.
* Covering geometry is an approximation of the original robot. Agreement with
  a fine-tier sphere check is not proof of exact mesh collision detection.
* Missing or unusable meshes fail generation. A failed voxel fill and a model
  with no spheres are errors as well, because either would silently change the
  clearance rows a consumer bakes; ``strict_collision=False`` on
  ``build_artifact`` (``--no-strict-collision`` on ``grid-generate`` and
  ``grid-spherize``) accepts the bounding-box cover or the empty model with a
  warning instead. Geometry is never dropped to produce a partial model.
  Self-collision pair exclusions must also match your application.
* Correctness tests live under ``test/cuda_equivalents/test_cuda_collision_*``;
  they cover geometry, pairs, tiering, costs, and native representations.

The :doc:`release measurements <../../release_measurements>` do not include
collision timings. When benchmarking collisions, report latency alongside
geometry coverage and fine-tier verdict agreement.

Sphere models and fidelity reports
------------------------------------------------------------

Generate an interchangeable sphere URDF without compiling CUDA::

   python -m grid_codegen.spherize robot.urdf --out spheres.urdf --mesh-mode bounded-bulge --report
   grid-generate robot.urdf --spherized-urdf spheres.urdf

``grid-spherize`` is the installed entry point for the same module. The
bounded-bulge mode uses one fixed mesh policy: 2.5 mm voxels and a 10 mm bulge
budget relative to the voxel approximation. Coarse candidate centres fall
back to the full lattice for thin geometry. Primitive geometry retains its
analytic sphere cover. The input is the URDF's collision geometry, not
its visual meshes. Unresolved assets and incomplete fits are errors.

For ``package://`` meshes, the importer checks paths relative to the URDF and
explicit ``ROS_PACKAGE_PATH`` roots (either a package directory or its parent).
It never downloads assets. Drake's collision meshes for iiwa14 links 6 and 7
are bundled under ``grid_assets/robots/drake`` with their upstream licenses,
revision and hashes; the bundled URDF resolves them without environment setup.
The historical iiwa14 sphere asset omits those meshes and is not a complete
replacement for the source collision model.

The complete-model CUDA gate checks the supplied-model CLI, every transformed
sphere against CPU forward kinematics, and collision verdicts at 1, 32 and
100 threads (``test_cuda_collision_complete.py``).

To evaluate an existing model against the original collision geometry::

   python -m grid_codegen.spherize robot.urdf --report spheres.urdf

The per-link report gives sphere count, voxel-estimated maximum/p99 bulge,
and the uncovered fraction of 2,000 seeded mesh-surface samples. Bulge uses
400 samples per sphere. These are reproducible diagnostics, not a proof
of continuous mesh coverage or a certified bulge bound. Primitive meshes
used for this report are tessellated. Inspect the report alongside the model.
``--geometry visual`` measures against the ``<visual>`` shapes instead of the
collision geometry, for comparison with fidelity tables published against
visual meshes (on some robots the collision hulls sit well outside the visible
links); the header line names the geometry source, and a visual mesh that does
not resolve to a local file is named and its link skipped. Generation always
reads the collision elements.

A sphere model built on another URDF of the same robot (foam's Panda model
places the finger joints differently from the kinematic URDF most consumers
use) does not pass the frame check. ``--rebind-to`` re-attaches it instead of
loosening the check::

   python -m grid_codegen.spherize spheres.urdf --rebind-to kinematic.urdf --out rebound.urdf --report

Each sphere keeps its offset in its parent link's frame and is attached to the
target's link of the same name, so its placement follows the target's
kinematics (the source's world placements are not preserved). The result is
validated strictly against the target and opens with a provenance comment: the
source and target digests, the fidelity against the target's collision geometry
when its meshes resolve, and the content hash of the body that follows. A link
that carries spheres in the source but is absent from the target is an error.

``--spherized-urdf`` rejects missing collision links, non-sphere geometry,
invalid spheres, and mismatched joint frames. The one tolerance is the base
chain: a link with no movable ancestor may be absent from the sphere model or
carry no collision element, with a warning naming it, because spheres on such
a link never move and the generator drops them at bake time. It cannot prove that an
arbitrary supplied sphere model covers its source mesh. The sole named
lookup is ``foam``; it requires an optional local
``external/foam/assets/panda/smaller_panda_spherized.urdf``. GRiD does not
download that asset or substitute another model when absent. Pass an explicit
path to a model from your own checkout instead. No cuRobo or fairness-study
assets are bundled by this mechanism.

Reusing world-space sphere positions
------------------------------------

A fused CUDA consumer that already has the finest-tier sphere centres can call
the generated block functions directly. Supply contiguous world positions in
metres as pos[N][3] and radii as radius[N], in baked sphere order. All threads
in the block must reach each call. Synchronize input writes before entering.
Both functions finish with a block barrier.

.. code-block:: cpp

   grid_collision::self_collision_distance_from_positions(distance, normal, partner, pos, radius);
   grid_collision::self_collision_gradient_from_partners(gradient, normal, partner, pos_jac);

For each sphere the first function writes its minimum signed clearance in
metres, the selected partner index and the world unit normal pointing from the
partner to the sphere. Equal distances select the first eligible partner in
baked order. For centres at most 1e-12 metres apart the selected direction is
positive world x. Sphere pairs on the same or directly adjacent bodies are
excluded. An empty partner list yields distance 1e30, partner -1 and a zero
gradient row.

The second function projects both endpoints' position Jacobians along that
normal. Its input layout is pos_jac[N][nv][3] and its output layout is
gradient[N][nv]. Use partners, normals and Jacobians from the same state to
differentiate the selected distance. Ties and coincident centres can have
multiple valid directions. The returned row uses the selection above.


Inspect a sphere cover before choosing a self-clearance margin
--------------------------------------------------------------

A fitted cover can intersect itself at a usable robot pose. During sphere
generation GRiD checks eligible pairs on the finest tier with its CPU reference
kinematics. It warns when a pair has negative signed distance at every sampled
pose and gives both sphere indices, their links and the largest observed
clearance. The default build keeps those pairs.

Provide the URDF and the sphere spacing used by your consumer. This example
uses a fixed Gen3, a named ready pose and a 20 mm reporting margin::

   grid-generate gen3.urdf --collision --collision-res 0.15 \
       --report-sphere-overlap gen3-pairs.json --overlap-margin-m 0.02 \
       --overlap-poses ready.json -o grid.cuh

For a seven-coordinate Gen3, ``ready.json`` can contain::

   {"ready": [0, 0.262, 3.14, -2.269, 0, 0.96, 1.57]}

The report records joint zero, the joint-limit midpoint, 64 seeded random
configurations and each supplied pose in GRiD joint order. Continuous joints
sample a full turn. An unbounded prismatic joint stays at zero and appears in
the report. A rigid motion of the floating base preserves the distance between
its spheres. Each reported pair has sphere and link identities, minimum and
maximum clearance in metres, fraction of sampled poses in overlap and clearance
at each named pose. A requested margin adds the fraction below that margin.
Touching spheres have zero clearance. The output records pose vectors and the
artifact identity for replay.

Use a prepared consumer artifact to inspect the cover baked into its header::

   from grid_rbd import load_artifact
   from grid_rbd.conventions import sphere_overlap_report

   artifact = load_artifact("controller", "gen3")
   report = sphere_overlap_report("gen3.urdf", artifact=artifact, margin_m=0.02)
   for pair in report["always_overlapping_pairs"]:
       print(pair["link_i"], pair["link_j"], pair["max_clearance_m"])

**Opt-in exclusion.** First inspect the sampled pairs in the workspace where
your robot will run. ``--exclude-always-overlapping`` removes an eligible
pair from the fine self-collision table when its clearance is strictly
negative at every sampled pose. ``build_artifact`` and ``register_robot``
accept ``exclude_always_overlapping=True``. The exclusion participates in the
build identity. Partial overlaps remain eligible. A pair that only falls below
the reporting margin also remains eligible. Read ``excluded_pairs`` and
``spheres_without_active_partner`` in the report to explain inactive checks.
A sphere with no active partner returns partner index ``-1``, distance
``1e30`` and a zero gradient row.

This option disables each selected pair at all future poses. Sampling can
miss a configuration where that pair separates or a later contact matters.
Record the chosen cover and poses with your application and verify the
clearance constraints over its operating range.

.. _go2-first-run:

From a bundled robot to self-clearance
--------------------------------------

Download the :download:`Python script <../../../examples/go2_self_clearance.py>`,
:download:`CUDA source <../../../examples/go2_self_clearance.cu>`,
and :download:`go2.urdf <../../../../grid_assets/robots/go2.urdf>` into the same
directory. This example fixes the base and uses only primitive geometry.

**Inspect the model on CPU.** In a fresh virtual environment on Linux x86-64
with a supported Python wheel (see :doc:`../getting_started/installation`), run::

    python -m pip install 'grid-rbd==0.7.5'
    python go2_self_clearance.py go2.urdf --preview-only

Expect ``Fixed-base go2: nq=12, nv=12, 52 preview spheres``. Here ``nq`` counts
configuration coordinates and ``nv`` counts velocity coordinates. The spheres
are fitted from the URDF at 0.075 m resolution. This stage needs only the base
package and runs without a GPU.

**Compute clearance for two poses.** Use a :doc:`supported NVIDIA GPU
<../getting_started/compatibility>`, a compatible driver, the CUDA toolkit with ``nvcc`` on
``PATH``, a supported C++ host compiler, and GNU ``nm`` (binutils).
Allow minutes and several GB
of available host RAM for the first compilation. For scale, the
:ref:`build measurements <robot-build-costs>` include an older full
floating-go2 build that used 11 GB with eight parallel compilation jobs.
The example uses ``grid_rbd.build_artifact`` to compile the downloadable CUDA
source against a generated go2 header. With all three files in the same
directory, run::

    GRID_RBD_BUILD_JOBS=1 python go2_self_clearance.py go2.urdf

The GPU runs the shipped ``grid_collision::self_collision_distance`` function
on the 52 baked spheres and takes the smallest of its per-sphere clearances.
The script also copies the world centres to the host. **NumPy** checks the
minimum across all 1,078 eligible pairs using those centres, the baked radii,
and the parent-body exclusions. The two reductions share forward kinematics.
The script checks the two GPU results against independent reference values of
approximately 0.112681 m and 0.111041 m (within 0.000002 m).

Starting with an empty cache, run the command twice to see ``Compiled CUDA consumer.``
on the first run and ``Reused CUDA build.`` on the second.

For the mesh-based Gen3 example and inspection of the cover baked into a
prepared artifact, see :doc:`../python/coordinate_conventions`.
