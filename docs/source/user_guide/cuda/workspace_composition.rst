Composing generated workspaces
==============================

A generated ``grid_plant`` view describes the storage of a device call made
inside your own kernel. A view does not allocate memory, launch a kernel,
initialize numerical inputs or choose a stream. Use ``float`` or ``double``
consistently with the model. A view belongs to the header that defines it:
its layout and byte count do not carry over to another model or generation
option.

Preparation and lifetime
------------------------------

Byte and alignment queries are ``constexpr`` on host and device. The checked
``bind`` functions are not collective. They return false for null, short or
misaligned storage and leave the output view unchanged. A successful bind
establishes capacity and alignment only: the caller must supply a real
allocation of that capacity, with disjoint live regions, in the right
address space.

Before a launch, check the enclosing kernel's static shared memory plus its
requested dynamic shared memory against both the target budget and the
device opt-in limit, set the kernel's opt-in attribute and respect its
thread limit. The binders do not make this check. A full-shared view can be
well formed when no kernel on the device can launch it.

Numerical evaluators are block collective:

* Every participating thread must take the same call path.
* Separate input staging, output consumption and scratch reuse with block
  synchronization.
* Concurrent blocks, streams or graph replays must not share a mutable spill
  slot.
* Keep the model and every input, output and workspace allocation alive
  until the asynchronous work completes. Sharing a model read-only does not
  make concurrent mutation of it safe.

Caller-owned device pools
-------------------------

The generated ``grid_device_pool_t`` is a slab used at allocation time. It
is separate from the per-call workspaces below.

* Its base and its allocation cursor must be 256-byte aligned. A subview of
  a framework buffer does not necessarily satisfy this, and rounding
  allocation sizes cannot align a misaligned base.
* The allocator refuses a misaligned base or cursor with
  ``cudaErrorInvalidValue``, and a short pool or an overflowing size with
  ``cudaErrorMemoryAllocation``. A refusal clears the returned pointer and
  leaves the cursor unchanged.
* The caller owns the slab and keeps it alive until all contexts and
  asynchronous users have finished.

Cost menus
----------

``tracking_cost_menu_arena<T, MX, MU>`` is emitted when
``GRID_PLANT_HAS_COST_MENU`` is enabled. It owns two views, ``s_frame`` and
``s_scratch``, used by the menu value, gradient and Hessian calls. Its queries are
``alignment()``, ``scratch_offset()``, ``scratch_bytes()`` and ``bytes()``.

``MX`` and ``MU`` are the nonnegative linear-feature row counts used to instantiate
the corresponding menu calls. They are not the stored state width, tangent state
width, feature input width or control width. Zero rows are supported. Size the
view for the largest instantiated row counts when one allocation is reused.

``carve(base)`` is the unchecked hot-path equivalent. Use it only after preparation
has established the full allocation capacity and the caller has constructed a
16-byte-aligned address. It performs pointer arithmetic only. Retain checked
``bind`` at untrusted boundaries; unchecked carving is not a resource-check bypass.

For example, inside a block whose dynamic arena has already been admitted:

.. code-block:: cuda

   using Menu = grid_plant::tracking_cost_menu_arena<float, MX, MU>;
   extern __shared__ __align__(16) unsigned char storage[];
   Menu menu;
   if (!Menu::bind(storage, Menu::bytes(), menu)) return; // uniform result
   // Stage valid x, u and params, then synchronize the block.
   __syncthreads();
   grid_plant::tracking_cost_menu<float, MX, MU>(
       value, x, u, params, menu.s_frame, menu.s_scratch, model);
   __syncthreads();

Bounds, activation parameters, outputs, contact-force scatter and solver storage
remain caller owned. In particular, the menu's barrier bound arrays must remain
valid even when their weight is zero. The view does not replace a weighted
dynamics-Hessian contraction workspace. If an outer arena is only ``alignof(T)``
aligned, account for padding when aligning the menu's starting address to 16
bytes; rounding an inner offset alone is insufficient.

Plant gradients
---------------

``plant_step_gradient_arena<T>`` exposes ``bytes()``, ``alignment()`` and
``bind(base, capacity, out)`` in addition to the existing unchecked ``carve``.
The query describes its full-shared layout, not the tier-selected integrator
kernel layout. Generated element counts such as ``s_vaf_count`` are part of the
initialization contract; they count elements, not bytes.

For a raw composed ``plant_step_gradient`` call, stage ``s_x`` and ``s_u`` and
zero all ``s_vaf_count`` entries before the block enters the evaluator. Reinitialize
that band when reusing poisoned or unrelated storage. Pass all other fields from
the matching view, including topology and runtime-transform scratch. Do not derive
these extents from ``nv``: retained bodies, mimic topology and runtime transforms
can require different storage. The plant gradient may mutate its staged state.

Plant Hessians
--------------

``GRID_PLANT_HAS_HESSIAN_ARENA`` is one for the current fixed-base ``nq == nv > 0``
composition interface, and zero otherwise. A zero capability does not remove or
redefine the existing tiered floating-base Hessian kernels.

.. code-block:: cuda

   using Layout = grid_plant::plant_hessian_layout;
   using Hessian = grid_plant::plant_step_hessian_arena<double, Layout::deep_spill>;
   Hessian h;
   const bool ok = Hessian::bind(shared, shared_capacity,
                                 spill_slot, spill_capacity, h);
   // Handle failure uniformly before entering a collective operation.
   if (!ok) return;
   // Stage h.s_x and h.s_u cooperatively, then synchronize.
   __syncthreads();
   h.evaluate<grid::IntegratorType::EULER>(model, gravity, dt);
   __syncthreads();
   // Consume h.s_d2AB before reusing either region.

``full_shared`` and ``deep_spill`` are explicit storage layouts, not resource-tier
labels. Use ``shared_bytes()`` and ``workspace_bytes()`` for the selected layout;
both regions have 16-byte alignment. Full-shared uses no global workspace and
permits a null spill pointer. Deep-spill places the Hessian, second-order tensors
and contraction pool in the invocation's global slot while retaining the small
hot bands in shared memory. The view's ``evaluate`` selects the matching storage
flags; do not substitute flags inferred from a tier name.

Euler and semi-implicit Euler are supported by this interface. Output
``s_d2AB`` has the existing row-major ``[2*nv, 3*nv, 3*nv]`` layout, with perturbation
axis before gradient-column axis. Controls here are generalized torques of width
``nv``; coordinate metadata is not an actuator map. No multistage Hessian,
manifold-provider or custom-actuation contract is introduced by these views.

End-effector inner scratch
------------------------------

``grid::EE_POSE_INNER_SCRATCH_BYTES<T>()`` sizes the all-leaf pose inner.
The existing ``EE_GRAD_INNER_SMEM_BYTES<T>()`` sizes the generic all-leaf gradient
inner. When target aliases are generated, use
``EE_TARGET_POSE_INNER_SCRATCH_BYTES<T>()`` and
``EE_TARGET_GRAD_INNER_SCRATCH_BYTES<T>()`` for their selected target. These queries
describe only the inner's temporary pool, not its input, output, XI tables or a
complete enclosing kernel. A fixed named target can have a smaller pool than the
generic all-leaf call. Scratch from one entry point must not be used to size a
differently carved wrapper.

Pose scratch queries include internal 16-byte alignment headroom. The caller
still supplies only a ``T``-aligned pointer and exactly the queried capacity;
the inner aligns its two matrix banks within that allocation. Do not hard-code
``32 * number_of_targets`` elements or round the supplied pointer yourself
without accounting for the lost capacity. The same rule applies when the pose
scratch is placed in global workspace. When updating GRiD, regenerate consumer
headers and rebuild their allocations together.

Enclosing plant helpers
~~~~~~~~~~~~~~~~~~~~~~~

``grid_plant::ee_pos``, ``ee_pos_gradient``, ``ee_pos_cost`` and
``ee_pos_cost_gradient`` take a complete caller-owned shared arena in
``s_scratch``, not just the inner temporary pool. Their public contract remains
a 16-byte-aligned base, with capacity in elements of ``T`` of at least
``END_EFFECTOR_POSE_DYNAMIC_SHARED_MEM_COUNT`` for the value helpers or
``END_EFFECTOR_POSE_GRADIENT_DYNAMIC_SHARED_MEM_COUNT`` for the gradient helpers.
Their separately supplied inputs and outputs are not included in that capacity.

These helpers carve homogeneous transforms, a temporary pool and any topology
helpers from the arena. Typed slot offsets preserve scalar alignment; they do
not make every slot 16-byte aligned. The pose inner aligns its own matrix banks
inside its padded temporary pool. The inner's scalar-alignment rule therefore
does not relax the enclosing arena's contract, and an inner-only byte query
must not replace an enclosing helper's count.

.. _native-contact-frame-positions:

Contact-frame and multi-target positions
----------------------------------------

The contact set baked by ``contact_frames`` is also available to CUDA callers. There is no Python
method for these.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Function
     - Output
   * - ``grid::contact_frame_positions_device``
     - The ``3*NUM_CONTACT_FRAMES`` world positions of the points
       ``f_ext_body`` takes the wrench about, in registration order.
   * - ``grid::contact_frame_positions_gradient_device``
     - ``3 x NUM_VEL`` per frame, layout ``[3*NUM_VEL*f + 3*vi + row]``, in
       the floating tangent ``[v_lin; omega; joints]``.
   * - ``grid_plant::contact_frame_positions[_gradient](…, s_scratch, …)``
     - The same with caller scratch, sized by
       ``CONTACT_FRAME_POSITIONS[_GRADIENT]_DYNAMIC_SHARED_MEM_COUNT``.
   * - ``grid_plant::multi_target_position[_gradient](…, s_scratch, …)``
     - The same pair for the default multi-target batch (the
       ``multi_target_batch`` option and collision spheres), with scratch
       sized by ``MULTI_TARGET_POSITION[_GRADIENT]_DYNAMIC_SHARED_MEM_BYTES<T>()``.

These functions are emitted with the multi-target code, so a build with a
dynamics-only ``algorithm_list`` still has them.

.. _native-armature-functions:

Armature functions
------------------

For generated C++, pass ``armature=a`` to the generator constructor. Runtime
builds provide ``validate_armature_params``, ``set_armature_params_checked``
and ``get_armature_params_checked`` with a buffer length and a CUDA error
return. The caller owns synchronization around its model.

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Function
     - Contract
   * - ``armature_regressor_device(out, qdd)``
     - A collective block-stride write. Keep the output disjoint from the
       acceleration input and synchronize before reading the result.
   * - ``forward_dynamics_armature_gradient_device``
     - A shared-tier collective that returns synchronized output. Reserve
       ``FORWARD_DYNAMICS_ARMATURE_GRADIENT_DEVICE_SHARED_MEM_BYTES<T>()``
       and keep inputs and output disjoint from that arena. The size is
       unspilled even if a kernel tier uses a workspace-backed layout: check
       that it and the caller's static storage fit the device's shared-memory
       limit, and use the kernel entry point when they do not.

Both outputs are row-major, ``nv`` by the compact column count. Native callers
own the model's lifetime and synchronization.
