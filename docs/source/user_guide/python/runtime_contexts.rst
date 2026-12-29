Runtime contexts
================

A compiled robot library is immutable and owns no device memory. Everything a
call needs at run time lives in a runtime context: the device arena and the
allocator pool it was carved from, the robot tables (inertias, transforms,
joint dynamics, attached tools), the CUDA streams, the per-algorithm launch
overrides and a device profile captured at creation. Every call on every
backend names its context and resolves it at call time. Contexts isolate
concurrent pipelines on one GPU; they are not a multi-GPU mechanism.

The default context
-------------------

A handle from ``register_robot``, ``get_robot`` or ``load_robot`` uses the
library's default context (``handle.ctx_id == 0``). It is created on the first
call, shared by every handle over the same library that did not ask for its
own, closed by the last owner or by the runner's ``close_arena()``, and
created again on the next call. Each creation has a new model epoch, so work
captured against an earlier one is refused. An arena reset keeps the
framework's reserved buffer installed for reuse.

JAX tracing can create the default context. A compiled call stores its
concrete ID, which is valid only in this process for the life of that
context. Closing one ordinary handle leaves the compiled call usable
while another owner keeps that context alive. After the last owner closes
or the arena resets, the old executable raises a context error, even if
you reopen the same robot. Trace a new function that captures the current handle. Reusing the
same jitted callable after ``close_arena()`` can select the old executable.
The process-specific ID also prevents persistent JAX compilation cache
hits across processes for functions containing it.

Pinned arrays allocated through the runner and captured PyTorch graphs
can keep the runner and its default model alive after the handle closes.
Release these owners too before relying on a fresh default model.
Interactive sessions can retain handles, graphs or arrays through saved
exceptions. Close handles explicitly and release any remaining owners.
When a specific model is required, set the parameters before the first
calculation on a reopened handle.
After a teardown error, retained storage can remain until the next
successful last close or process exit.

Explicit contexts
-----------------

``handle.context(workspace_slots=...)`` creates a new context on the same
library and returns a handle bound to it, on the numpy, jax and torch handles.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Property
     - Rule
   * - Isolation
     - The context has its own arena, allocator pool, tables and launch
       overrides. A mutation of one context (``set_inertia_params``,
       ``attach_tool``, ``set_threads_per_block``, …) is invisible to the others,
       and an allocation failure in one leaves the others usable.
   * - Ownership
     - The handle is the one owner of its context. A jax or torch view
       references the handle, never the context.
   * - Closing
     - ``close()`` is idempotent. No new call is admitted, admitted calls
       drain, the device completes, then the memory is released. A handle
       dropped without ``close()`` is finalized at garbage collection. A call
       on a closed handle raises ``RuntimeError: Cannot use a closed robot
       handle`` on the NumPy, JAX and PyTorch handles. Through 0.7.7 it raised
       ``AttributeError``.
   * - ``workspace_slots=N``
     - Caps the per-block workspace slot count; ``0`` fits it automatically.
       The explicit cap beats ``GRID_WORKSPACE_TIMESTEP_SLOTS``, which beats
       the automatic fit. A batch above the cap is processed in strides.

.. _identity-rules:

Context ids are 64-bit and salted per loaded library.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Id
     - Result
   * - Minted by another robot's library
     - Rejected: ``unknown context id, or a context of another robot
       artifact``.
   * - Closed
     - Never resolves again (``context is closed``) and never aliases a new
       context.
   * - In the middle of closing
     - Refuses new calls (``context is closing``).

A call that was admitted always runs against a live context, even if another
thread closes the context concurrently.

Handles that open the same loaded robot library share its default context.
Closing one handle leaves its siblings and their model updates intact. If
you open a new handle while the last owner is closing, GRiD can raise
``RuntimeError`` with ``robot runtime is closing``. Wait for the close to
finish before retrying.

Device profile
--------------

``handle.device_profile`` is the record captured when the handle's context was
created: the device compute capability and the one the library was compiled
for (a mismatch refuses to create the context), total and free device memory,
the arena bytes and workspace slot count that were fitted, the compiled
``max_batch``, the shared-memory cap and whether the arena was carved from a
caller-owned slab. A slab too small for the arena fails at creation with
nothing published.

Mutation, model versions and autograd
-------------------------------------

Compute calls hold their context's admission lock shared. Every model mutation
(``set_inertia_params``, ``set_transform_params``, ``set_joint_dynamics``,
``attach_tool``, ``detach_tool``) and every launch override
(``set_threads_per_block``, ``apply_batch_overlay``, …) holds it exclusive.
Each native call uses a single model. Some NumPy methods, including
``forward_dynamics_gradient`` and ``fdsva_so`` with a world-fixed load,
combine multiple calls. The force columns in ``xfrc_gradient`` and
``f_ext_gradient`` can also span multiple batches. If the model changes
during one of these calculations, in ``link_wrench_to_xfrc``, or in
``tool_fext`` and ``contact_fext`` with MuJoCo output, GRiD raises ``RuntimeError`` and leaves any supplied ``out`` unchanged.
Retry after the update finishes.

Use one submitting thread per context and pause readers before updating
the model. Continuous reads can delay a setter indefinitely. NumPy calls
release the Python interpreter lock during native waits and serialize
access to host staging buffers across handles. Keep input and output
arrays unchanged until the call returns. Join workers before closing a
handle or exiting Python. Use separate contexts for independent pipelines.
Start fresh worker processes with ``spawn`` instead of forking a process
with active native threads.

For JAX and PyTorch, wait for submitted work to finish before changing
parameters, including through a sibling handle. Value calls and steps (including
single-stage steps) with a world-fixed load and the floating-base MuJoCo
``forward_dynamics_parameter_gradient`` each span multiple native calls.
Concurrent updates are unsupported and can mix model versions silently.
Use JAX ``block_until_ready()`` or PyTorch ``torch.cuda.synchronize()``
after stopping submissions.

Each model mutation gives its context a strictly larger
``handle.model_version``. Versions are drawn from one counter per library,
which also advances on every context creation, so the values are not
contiguous. A new context or a re-created default context gets a fresh value.
Launch overrides do not change it.

A thread override is a request. A launch lowers it to the limit of the
compiled kernel without a warning (:ref:`requested-and-actual-threads`).

The version keeps autograd correct across mutations. A torch or JAX forward
stamps the version it ran under on the device when it executes, also under
``jax.jit``. Each gradient kernel of the backward reads the stamp and refuses
to run if the model has changed: ``model mutated between forward and backward
(version A -> B); recompute the forward``.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Case
     - Result
   * - A jitted ``jax.grad`` called after ``set_inertia_params``
     - Differentiates the new model: its forward and backward run in one
       execution.
   * - A forward whose backward is deferred across a mutation, or across a
       re-creation of the default context
     - The backward raises.
   * - ``end_effector_pose_runtime`` offsets
     - Inputs of the call, not model state. They change no version.

The check costs each backward one 4-byte device-to-host read, which is a
stream synchronization. Direct gradient calls do not pay it.

Captured graphs (torch ``capture`` / ``GraphCallable``)
--------------------------------------------------------

A captured graph holds device addresses and the model epoch of its capture,
which is frozen: a graph never observes a later model.

* A replay after a model mutation raises ``RuntimeError``; capture again.
* A replay after the context was closed raises. Closing an explicit
  context invalidates replay. A live ``GraphCallable`` retains the runner
  for a default context even after you close the ordinary handle. Release
  the graph too when finished.
* Replays of one graph are serialized.
* ``static_out`` is an owned tensor that the next replay overwrites. Clone it
  to keep a value, and order a reader on another stream (``wait_stream``)
  before the next replay.
* Capturing a backward is not supported.

Synchronisation limits
----------------------

The admission lock orders submissions. It does not wait for outstanding GPU
work.

* Setters synchronize the whole device, which guarantees that a mutation
  never lands under a kernel still reading the table.
* The numpy input pack drains the device.
* The stamp check of each backward is a synchronization point.
* Concurrent asynchronous calls on one context share its scratch buffers.
  Use one context per pipeline.

Execution is therefore not fully asynchronous.
:doc:`../getting_started/compatibility` lists the other stated limits.

Code that includes ``grid.cuh`` directly is unaffected: ``init_gridData``,
``init_gridData_checked`` and ``close_grid`` keep their signatures (the checked
initializer has an optional trailing allocator-pool argument), and the
``grid_device_alloc`` and ``grid_device_free`` overloads without a pool remain
the default-pool spellings.
