Collision code generation
=========================

GRiD generates CUDA routines for self-collision and environment-collision
checks from URDF collision geometry. This is collision checking, not contact
dynamics. The interface is generated CUDA C++; not every collision operation
is available on the NumPy, JAX or PyTorch handles. A complete first run on
the bundled go2 is at :ref:`the end of this page <go2-first-run>`.

Generate collision routines
---------------------------

After the :doc:`installation <../getting_started/installation>`, run from the
repository root with a URDF whose collision assets resolve on your machine:

.. code-block:: shell

   grid-generate path/to/robot.urdf --collision --collision-res 0.10,0.05

The two resolutions give a coarse and a fine tier of covering spheres. The
generated device routine ``grid_collision::config_free`` checks one
configuration against the configured self-collision pairs and the obstacle
environment. Call it from your CUDA code with the device model, the
environment and the required scratch.

``--collision-native`` uses native sphere and capsule rows where supported
and covering spheres elsewhere. It is a different approximation; label it
separately in a comparison.

``examples/codegen/generate_collision.py`` shows the two-tier flow from
Python. Geometry types are in
``grid_codegen/collision/grid_collision_geometry.cuh``, and scratch layouts
and device calls in ``grid_codegen/collision/HANDOFF.md``.

Device API surfaces
-------------------

Two device entry points share the baked sphere batch
(``NUM_COLLISION_SPHERES`` spheres; ``sphere_anchor``, ``sphere_offset`` and
``sphere_radius`` in ``namespace grid_collision``, with ``_broad`` twins for
the coarse tier).

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Entry point
     - Use
   * - ``grid_collision::config_free<T>(s_q, d_robotModel, env, ...)``
     - Block-cooperative check from joint positions. It computes the sphere
       positions, checks self pairs and the environment, and returns one
       verdict for the block. With two tiers the coarse tier runs first and
       the fine tier only for the links it flags; the verdict equals a
       fine-only check.
   * - ``grid_collision::warp::config_free<T>(s_Xworld, env, w_scratch)``,
       ``grid_collision::warp::collision_distance<T>(s_Xworld, env, s_dist,
       s_normal, w_scratch)``
     - The same verdict, or the clearance per sphere, evaluated by one warp
       for a caller that already holds the joint world transforms
       (column-major 4x4 per movable joint, for example from
       ``ee_pose_inner_warp``). ``w_scratch`` holds
       ``grid_collision::warp::W_SCRATCH_FLOATS`` floats per warp. Sphere
       positions are formed in ``float`` even for ``T = double``. Use it in a
       multi-warp solver with one candidate per warp.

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
Both tiers use the same per-side values.
``collision_distance``, normals and derivatives report raw geometric values;
``collision_cost`` has its own scalar margin.

The obstacle set comes from plain arrays, one row per obstacle.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Obstacle
     - Row
   * - Sphere
     - ``x y z r``
   * - Capsule
     - the two endpoints and a radius
   * - Cuboid
     - centre, unit quaternion ``w x y z`` and full dimensions
   * - Plane
     - a normal and an offset

``grid_collision::make_host_environment`` validates every row and returns a
``HostEnvironment`` whose ``view()`` feeds the host instantiations of the
primitives. ``DeviceEnvironment`` copies the lists to the current device,
records that device, provides the ``Environment`` that kernels take by value
and frees its memory on destruction. It can be moved and not copied.
``make_device_environment`` does both steps in one call.

Geometry coverage and correctness
---------------------------------

* Sphere spacing sets the geometric resolution and the amount of work. A
  two-tier check matches the fine-only verdict for the same representation.
* Covering geometry approximates the robot. Agreement with a fine-tier
  sphere check is not exact mesh collision detection.
* A missing or unusable mesh fails generation. So do a failed voxel fill and
  a model with no spheres, since either would silently change the clearance
  rows. ``strict_collision=False`` on ``build_artifact``
  (``--no-strict-collision`` on ``grid-generate`` and ``grid-spherize``)
  accepts the bounding-box cover or the empty model with a warning. Geometry
  is never dropped to produce a partial model.
* Self-collision pair exclusions must match your application.
* The tests are ``test/cuda_equivalents/test_cuda_collision_*``.

The :doc:`release measurements <../../release_measurements>` contain no
collision timings. When benchmarking collisions, report latency together
with geometry coverage and fine-tier verdict agreement.

Sphere models and fidelity reports
------------------------------------------------------------

Generate an interchangeable sphere URDF without compiling CUDA::

   python -m grid_codegen.spherize robot.urdf --out spheres.urdf --mesh-mode bounded-bulge --report
   grid-generate robot.urdf --spherized-urdf spheres.urdf

``grid-spherize`` is the installed entry point for the same module. The
bounded-bulge mode uses 2.5 mm voxels and a 10 mm bulge budget relative to
the voxel approximation. Coarse candidate centres fall back to the full
lattice for thin geometry. Primitive geometry keeps its analytic sphere
cover. The input is the URDF's collision geometry, not its visual meshes.
Unresolved assets and incomplete fits are errors.

For ``package://`` meshes, the importer checks paths relative to the URDF
and explicit ``ROS_PACKAGE_PATH`` roots (a package directory or its parent).
It never downloads assets. Drake's collision meshes for iiwa14 links 6 and 7
are bundled under ``grid_assets/robots/drake`` with their upstream licenses,
revision and hashes. The older iiwa14 sphere asset omits those meshes and is
not a complete replacement for the source collision model.

To evaluate an existing model against the original collision geometry::

   python -m grid_codegen.spherize robot.urdf --report spheres.urdf

The per-link report gives the sphere count, the voxel-estimated maximum and
p99 bulge (400 samples per sphere), and the uncovered fraction of 2,000
seeded mesh-surface samples. These are reproducible diagnostics, not a proof
of continuous coverage or a certified bulge bound. Primitive geometry is
tessellated for the report.

``--geometry visual`` measures against the ``<visual>`` shapes, for
comparison with fidelity tables published against visual meshes. The header
line of the report names the geometry source. A visual mesh that does not
resolve to a local file is named and its link skipped. Generation always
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
invalid spheres and mismatched joint frames. One exception is allowed: a
link with no movable ancestor may be absent from the sphere model or carry
no collision element, with a warning that names it, because the generator
drops spheres that never move. The check cannot prove that a supplied sphere
model covers its source mesh. The only named lookup is ``foam``, which needs
a local ``external/foam/assets/panda/smaller_panda_spherized.urdf``. GRiD
does not download that asset or substitute another; pass an explicit path
instead.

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

Excluding pairs that always overlap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

First inspect the sampled pairs in the workspace where your robot will run.
``--exclude-always-overlapping`` removes an eligible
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

.. _inspecting-the-fitted-geometry:

Inspecting the fitted geometry
------------------------------

:func:`grid_rbd.conventions.built_geometry` reads the geometry GRiD built for
a fixed-base tree of revolute, continuous or prismatic joints, from a source
URDF in well-formed XML. Linear mimic joints are supported. The result holds
the model descriptor, a placement for every retained joint and welded frame,
and one list of fitted sphere centres and radii in the retained link frames.

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Argument
     - Source of the spheres (reported as ``sphere_source``)
   * - ``artifact=prepared``
     - The finest sphere tier of a
       :class:`grid_rbd._artifacts.ConsumerArtifact`, read from its validated
       generated header. The source URDF must match the recorded SHA256. A
       pre-spherized cover has no fitted spacing.
   * - ``preview_sphere_resolution_m=0.05``
     - A preview fitted from the source.

.. code-block:: python

   from grid_rbd import load_artifact
   from grid_rbd.conventions import built_geometry

   prepared = load_artifact("my_consumer", "gen3")
   view = built_geometry("gen3.urdf", artifact=prepared)

For each placement, the origin report gives the translation difference in
metres and the relative rotation angle in radians, both along the path from
the same retained parent at zero displacement. A welded chain therefore
contributes its full transform on both sides.

:func:`grid_rbd.conventions.kinematic_urdf` writes this geometry as a URDF
string for pose and clearance checks in other tools. The export holds joint
axes, joint limits and fitted collision spheres. It omits inertials, visuals and
actuation. It also omits base-link spheres, because the generator drops them. Importing a
composed fixed chain back into GRiD can snap a rotation again if it lands
within the parser's 1e-5 tolerance. Provide the original URDF and its
collision meshes when fitting spheres.

``docs/examples/gen3_clearance.py`` compares one cover at source and baked
placements with Pinocchio. With an installed wheel, download the
:download:`clearance script <../../../examples/gen3_clearance.py>` and the
:download:`Gen3 URDF <../../../../grid_assets/robots/gen3.urdf>` into one
directory. The pinned Kinova checkout supplies the meshes. With Pinocchio and
pycollada installed, run from that directory::

    git clone https://github.com/Kinovarobotics/ros2_kortex.git /tmp/ros2_kortex
    git -C /tmp/ros2_kortex checkout ca433b079d672100cb1d42ee27049da548c08e2c
    python gen3_clearance.py gen3.urdf \
        --kortex-description /tmp/ros2_kortex/kortex_description

The example rewrites the mesh locations in a temporary copy and fits a source
preview. To compare the cover inside an existing artifact, pass the exact XML
file from preparation and the registered consumer and artifact names. For a
Gen3 artifact registered as ``geometry/gen3`` in a private cache::

    GRID_RBD_CACHE_DIR=/path/to/cache python gen3_clearance.py \
        /path/to/prepared-input.urdf --artifact geometry gen3

Both modes apply the same joint configuration to the exported and source
models, then compare sphere centres and clearance against the same obstacle.
The placement comparison can also run during generation::

    grid-generate grid_assets/robots/gen3.urdf --algorithm-list end_effector_pose \
        --report-origins --warn-origin-rad 0.000005 -o /tmp/gen3.cuh

The report lists each joint's translation and rotation differences relative to
its retained parent. The warning limits are optional and independent;
``--warn-origin-m`` is the translation limit in metres. A zero limit warns on
every strictly positive difference. Generation uses the same transforms at
every limit.

.. _go2-first-run:

From a bundled robot to self-clearance
--------------------------------------

This walkthrough computes the self-clearance of the bundled go2 at two
poses. Download the :download:`Python script <../../../../examples/python/go2_self_clearance.py>`,
:download:`CUDA source <../../../../examples/python/go2_self_clearance.cu>`,
and :download:`go2.urdf <../../../../grid_assets/robots/go2.urdf>` into the same
directory. This example fixes the base and uses only primitive geometry.

Step 1, inspect the model on CPU. In a fresh virtual environment on Linux x86-64
with a supported Python wheel (see :doc:`../getting_started/installation`), run::

    python -m pip install 'grid-rbd==0.7.5'
    python go2_self_clearance.py go2.urdf --preview-only

Expect ``Fixed-base go2: nq=12, nv=12, 52 preview spheres``. Here ``nq`` counts
configuration coordinates and ``nv`` counts velocity coordinates. The spheres
are fitted from the URDF at 0.075 m resolution. This stage needs only the base
package and runs without a GPU.

Step 2, compute the clearance for two poses. Use a :doc:`supported NVIDIA GPU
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
The script also copies the world centres to the host. NumPy checks the
minimum across all 1,078 eligible pairs using those centres, the baked radii,
and the parent-body exclusions. The two reductions share forward kinematics.
The script checks the two GPU results against independent reference values of
approximately 0.112681 m and 0.111041 m (within 0.000002 m).

Starting with an empty cache, run the command twice to see ``Compiled CUDA consumer.``
on the first run and ``Reused CUDA build.`` on the second.

For the mesh-based Gen3 example and inspection of the cover baked into a
prepared artifact, see :doc:`../python/coordinate_conventions`.
