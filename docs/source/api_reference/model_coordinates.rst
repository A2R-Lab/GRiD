Model coordinates and named frames
==================================

A model descriptor records the coordinates and frames of a generated model.
Use it to interpret states and attach tools without parsing generated
functions or keeping a second joint table. It does not define actuation,
select a solver or certify every operation for every model.

Inspecting a model
------------------

.. code-block:: python

   from grid_rbd import describe_model

   model = describe_model("robot.urdf", floating_base=True)
   print(model["nq"], model["nv"], model["descriptor_id"])

The call needs neither a GPU nor a compiler. Unknown options and schema
versions are errors. Schema 1 uses quaternion coordinates; the raw
generator's Euler-coordinate path does not emit schema-1 metadata.

.. list-table:: Where the descriptor is available
   :header-rows: 1
   :widths: 36 64

   * - Place
     - Form
   * - ``describe_model(...)``
     - a dictionary
   * - generated header
     - ``grid::model``
   * - library generation
     - ``model_descriptor.json`` beside the header
   * - Python handle
     - ``model_descriptor``, an independent copy. It is always in GRiD's
       native convention, including when the handle's output convention is
       MuJoCo.

Coordinate ownership
--------------------

``nq`` counts configuration entries, ``nv`` velocity (tangent) entries,
``nj`` effective joints and ``nb`` effective bodies. The root reference has
body ID -1 and is not counted in ``nb``. Effective joint and body IDs follow
the parsed tree, not XML tag order. Fixed joints are merged, and planar and
non-root floating joints may become scalar joints; the descriptor reports
the effective joints.

Each joint records its parent and child body. Index bodies through those
mappings, not through coordinate offsets. A floating base is an effective
body. A decomposition body is a body even when it has no mass.

Independent joints own disjoint ``q_start`` and ``v_start`` blocks, and
their ``local_nq`` and ``local_nv`` widths partition the input vectors
exactly. ``configuration_layout`` is a view of these blocks sorted by q
start. The Python property ``num_joints`` equals ``nq``. ``joint_names`` is
indexed by effective joint ID, not by q or v slot.

``joint_names`` and ``configuration_layout`` are members of the NumPy handle.
A JAX or PyTorch handle ``h`` gives the same information through its
descriptor. ``capabilities()`` is a member of every handle and describes the
build that handle holds:

.. code-block:: python

   joints = h.model_descriptor["joints"]
   names = [j["name"] for j in joints]                       # by joint ID
   blocks = [(j["name"], j["q_start"], j["local_nq"]) for j in joints]
   built = h.capabilities()["minv"]["built"]                 # this handle's build

Do not look a handle up again by name to inspect it.
``grid_rbd.get_robot(h.name)`` reads the default cache directory, where the
name can be missing or can mean another build, and it applies the NumPy launch
profile to the runtime context that ``h`` uses. A key of the result is a native
operation of the build. A few are not methods of every handle
(:ref:`python-backend-interfaces`), and ``built`` says nothing about
differentiability.

.. list-table:: Local parameterizations
   :header-rows: 1

   * - Kind
     - Configuration
     - Velocity
   * - Revolute / continuous
     - Angle in radians
     - Radians per second
   * - Prismatic
     - Displacement in metres
     - Metres per second
   * - Helical / screw
     - Angle; pitch in metres per radian
     - Radians per second
   * - Spherical
     - Unit quaternion [x,y,z,w]
     - Three local angular components
   * - Floating root
     - [x,y,z,qx,qy,qz,qw]
     - Local [vx,vy,vz,wx,wy,wz]

Internal spatial vectors often place angular before linear components. They
are not the public floating velocity vector. A quaternion velocity is a
tangent vector, not four quaternion rates. Metadata inspection does not
normalize an invalid quaternion.

A mimic joint keeps its body and owns no configuration block: both starts
are null. Its relation is ``theta = multiplier * q[leader.q_start] +
offset``, and its local velocity is ``multiplier * v[leader.v_start]``. A
null leader denotes a constant joint, with multiplier zero and no input
slot. Local widths describe the joint motion, not additional independent
coordinates.

Limits are attached to each effective joint. Null means no finite bound,
not zero. A continuous joint has no position interval, and no box is
invented for a quaternion. Ownership and effort bounds do not define a
control dimension, a transmission or an underactuation policy.

Comparing imported models
-------------------------

For MuJoCo 3.9.0 URDF comparisons, set ``fusestatic="false"`` on the
MuJoCo compiler element to retain fixed links. With default fusion, some
rotated inertias produced different link offsets in our comparisons,
including on ``fr3`` and ``g1``. Check masses, centres of mass and frames
before comparing accelerations.

The bundled URDF parser rounds spatial inertia entries within ``1e-10``
of zero to zero before code generation. This affects ten small finger
inertias on ``h2_plus`` even in a float64 build. Check the parsed model
against the original description when these terms matter.

Transforms and frames
---------------------

``T_AB`` maps coordinates in B into A: ``p_A = T_AB p_B``. JSON stores a
4-by-4 nested row array; generated C++ records use column-major arrays with
index ``r + 4*c``. For each joint,
``T_parent_child(q) = T_parent_joint_zero * M_joint(q)``.
The zero placement includes merged fixed ancestors, evaluated before any
mimic offset. It is not necessarily the original URDF origin matrix.

The signed unit axis is expressed in the local zero-motion joint frame.
Spherical and floating joints have no single axis. Floating motion is
``[R(quaternion), xyz; 0, 1]``. World composition is parent world pose times
local pose. A fixed named frame F on body B has
``T_world_frame = T_world_body * T_body_frame``.

Frame IDs have their own namespace: root first, effective joints in ID order,
then retained fixed joints in parser order. IDs are stable only within one
descriptor identity. Joint frames have identity offsets; fixed frames retain
their accumulated placement. This is not an alias table for every original
URDF link discarded during reduction. Names are opaque UTF-8 strings.
Use frame kind as well as name when identifying the typed root entry.

Planar base and unbounded coordinates
-------------------------------------

The schema has no planar-base field. A planar base is recognised by structure:
``grid_codegen.model_descriptor.planar_base_block(descriptor)`` returns
``(q_start, v_start, 3)``, which is ``(0, 0, 3)``, when joints 0, 1 and 2 are
``planar_base_joint__sub0`` (prismatic), ``planar_base_joint__sub1`` (prismatic)
and ``planar_base_joint__sub2`` (continuous), the first attached to the root
reference, each of the others to the previous one, and every other joint
below the third. It returns ``None`` otherwise. The block holds
``[px, py, theta]`` as described in :doc:`urdf`. Both the ``planar_base``
option and a URDF that declares the ``planar_base_joint`` planar joint from
its root link are recognised, and they give the same descriptor ID. For such
a model the generated header carries
``inline constexpr bool planar_base = true;`` in ``grid::model`` and the
Python handles report ``planar_base`` as true. Every other header carries the
same constant with the value ``false``, so a consumer can read it for any
model. ``floating_base`` is false for a planar base in both places.

Position limits follow the URDF. In the descriptor ``limits.position`` is
``None`` for a continuous joint, and ``[lower, upper]`` for the other scalar
joints with ``None`` on a side that has no finite bound. The three planar
sub-joints are therefore ``[None, None]``, ``[None, None]`` and ``None``. The
generated limit table (``init_joint_limits``) is indexed by configuration
slot, lower bounds first and upper bounds second, and holds ``-INFINITY`` and
``+INFINITY`` for every slot without a finite bound: the planar coordinates,
continuous joints, and the floating-base and spherical blocks. A mimic
follower owns no slot and has no entry.

Generated access
----------------

``grid::model::joint(id, joint_record&)`` and
``grid::model::frame(id, frame_record&)`` are constexpr host/device accessors.
They return false for invalid IDs without changing the destination. Numeric
device access does not index host-only arrays. ``joint_name`` and ``frame_name``
are host constexpr accessors; invalid IDs return null. ``descriptor_json`` and
``descriptor_id`` are host-readable constants.

``compose_frame_from_body(frame_id, body_id, world_body, world_frame)`` accepts
one already-computed body-world pose and writes one frame-world pose. The two
16-element column-major buffers must be disjoint. This is a thread-scope
operation: no allocation, hidden synchronization, second FK, or world-pose
array is needed. Caller-managed fences still govern data shared across threads.
The function checks the attachment ID and leaves output unchanged on failure.

With ``runtime_transform=True``, placements describe the nominal baked model,
not current mutable origin parameters. The static composer refuses such models.
Existing runtime-transform operations remain available through their own APIs.

.. _prepared-artifacts:

Identity and prepared deployment
--------------------------------

The descriptor ID covers coordinate geometry, names, limits and ownership.
It deliberately excludes inertias, runtime values, algorithms, precision,
compiler options and artifact bytes. Different physical dynamics and binaries
can share a descriptor ID. Use the artifact content identity for build reuse.

Schema 1 hashes a typed canonical encoding of all fields except
``descriptor_id``. Null, bool, integer, float, string, list and map have separate
tags. Integer payloads are decimal strings. Floats are finite IEEE binary64
big-endian lowercase hex, with signed zero normalized to positive zero.
Strings retain their Unicode spelling and are UTF-8 encoded; unpaired
surrogates are rejected. Maps sort keys by Unicode code point. The tagged
tree uses compact JSON without ASCII escaping, then SHA256. The implementation
and golden vectors live in ``grid_codegen/model_descriptor.py`` and
``test/test_model_descriptor.py``. Pretty-printing descriptor JSON does not
change its identity. Readers also validate structural invariants; rehashing an
invalid ownership table does not make it valid.

The exact tag forms are ``["null"]``, ``["bool", value]``,
``["int", decimal_string]``, ``["f64", hex_string]``, ``["str", value]``,
``["list", encoded_elements]`` and
``["map", [[key, encoded_value], ...]]``. A map's keys remain plain strings;
its values are recursively tagged. The top-level digest field alone is omitted.

.. code-block:: python

   from grid_rbd import describe_model, build_artifact, load_artifact

   model = describe_model("robot.urdf")
   art = build_artifact("myapp", "robot", "robot.urdf",
                        sources=["kernel.cu"],
                        algorithm_list=["end_effector_pose"],
                        expected_descriptor_id=model["descriptor_id"])
   # later, without a compiler or the URDF:
   art = load_artifact("myapp", "robot",
                       expected_descriptor_id=model["descriptor_id"])

``build_artifact(..., expected_descriptor_id=model["descriptor_id"])`` checks
a previously inspected model on cold and reused builds. The returned
``ConsumerArtifact.model_descriptor`` is validated metadata. Prepared
``load_artifact(..., expected_descriptor_id=...)`` checks the saved descriptor,
its generated-header representation, and the header/binary hashes without
reading the original source or invoking a compiler. These are consistency
checks, not authentication against an attacker replacing all files and hashes.

``build_artifact`` reuses a stored entry only if the entry records the same
request, compile options, compiler and devices, and its files have the recorded
digests. An entry is found by the content of the headers GRiD ships, so another
installation of the same GRiD version reuses it, wherever it is installed.
Consumer source and include paths are build inputs. Keep those paths stable
when rebuilding. For deployment, stop readers, replace the complete store
and restart readers. ``force_rebuild=True`` replaces an entry.

* The checks find stale, damaged and copied files. They do not find an artifact
  that was replaced and whose digest was rewritten in the record to match.
* A forced rebuild replaces an entry in place. A process that kept the path of
  the earlier build finds the new files there.

``list_artifacts(consumer, compatibility=True)`` adds a ``"compatibility"``
record to each entry, from the records in the store alone. It loads nothing,
reads no file contents and probes no device.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - ``"verdict"``
     - Meaning
   * - ``"incompatible"``
     - ``load_artifact`` would refuse the entry; ``"reasons"`` says why.
   * - ``"compatible"``
     - Every check that was made passed. ``"not_checked"`` names the others: always
       the file contents, and the device unless you pass ``cuda_arch=``. It is not
       a promise that the load succeeds.
   * - ``"unchecked"``
     - The records could not be read.

Consumer artifact schema 2 requires this association. Rebuild an older
prepared artifact; do not copy a new descriptor onto an old binary.

Support boundary
----------------

A model with zero independent coordinates has valid empty ownership metadata.
That does not promise every wrapper, empty-batch operation, integrator or timing
tool supports it. Existing operation-specific validation remains authoritative.
This interface supplies geometry and coordinate meaning, not general dynamics
providers, contact differentiation, incremental FK caches or solver policies.
