JAX and PyTorch
===============

The JAX and PyTorch handles share the compiled library of the NumPy handle, so
choosing another backend does not recompile. Their outputs stay on the
device. :doc:`differentiation` lists the methods that carry a backward
pass; every other method is forward-only.

After the last owner closes or the arena resets, trace a new JAX
function over the current handle. Pass whole batches directly to plant
steps, costs and barriers instead of applying ``vmap`` to individual rows.

PyTorch graph replay is for inference. Copies do not retain input
gradients. You can also update the buffers in place and call ``replay()``.

.. _jax-ffi-quickstart:

JAX
---

.. _jax-ffi-grid-rbd-jax:

Install the ``jax`` extra and a CUDA build of jax
(:doc:`../getting_started/installation`).

.. code-block:: python

   import grid_rbd
   import jax

   handle = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"), backend="jax")

   @jax.jit
   def step(q, qd, u):
       return handle.forward_dynamics(q, qd, u)

The methods are ``ffi_call`` targets that run on the CUDA streams JAX supplies
and work under ``jax.jit``. Inputs may be numpy arrays or ``jax.Array``; JAX
moves them to the device before the call, except an array committed to another
device (:doc:`../../api_reference/operand_validation`). ``idsva_so`` and ``fdsva_so`` return
the same named blocks as on the NumPy handle.

PyTorch
-------

.. _pytorch-backend-backend-torch:

``register_robot(..., backend="torch")`` returns a ``TorchRobotHandle`` whose
methods return ``torch.Tensor``. The torch operators are compiled into the
library when torch is present at registration.

.. code-block:: python

   import grid_rbd, torch

   h = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"), backend="torch")

   q  = torch.randn(64, h.nq, device="cuda", requires_grad=True)
   qd = torch.randn(64, h.nv, device="cuda", requires_grad=True)
   u  = torch.randn(64, h.nv, device="cuda", requires_grad=True)

   qdd = h.forward_dynamics(q, qd, u)   # autograd-aware torch.Tensor
   qdd.sum().backward()                 # gradients flow to q, qd, u

.. note::

   The backward pass runs torch's own CUDA kernels, so the installed torch
   wheel must carry kernels for the GPU's compute capability. On an RTX 5090
   (sm_120) we use a cu128 wheel. A torch wheel without kernels for your GPU
   fails in the backward with torch's "no kernel image is available" error.
   GRiD's own kernels are built by ``nvcc`` for the detected architecture and
   are not affected. :doc:`../getting_started/compatibility` lists the wheels
   we ran.

Captured CUDA graphs
~~~~~~~~~~~~~~~~~~~~

For inference at a fixed batch with low launch overhead, as in MPC,
``handle.capture(method, *example_inputs, **kwargs)`` returns a
``GraphCallable`` backed by a CUDA graph. A warm-up call runs before the graph
is recorded.

.. code-block:: python

   g = h.capture("forward_dynamics", q, qd, u)   # warmup + capture
   qdd = g(q_new, qd_new, u_new)                 # copy_ + replay

Each input to ``g(...)`` must match the corresponding example's shape, dtype
and device. Only the captured input itself can reuse its buffer in the
same position. Clone overlapping inputs, including DLPack views. A mismatch
or unsafe overlap raises ``ValueError`` before any input is copied.
``static_out`` is overwritten by the next replay, so clone it to keep a value.
Use ordinary calls for methods that copy data from the CPU during capture.
On iiwa14 and go2 we observed capture refusals for the runtime end-effector
pose and its gradient, ``armature_regressor``, and calls to ``xfrc_to_link_wrench``
or ``world_wrench_*`` with an explicit ``point`` table. These methods prepare the
table on the CPU even when you pass a CUDA tensor. Use an ordinary call when
you need a point other than the default. See :doc:`runtime_contexts` for
replay restrictions.

.. _host-round-trips-numpy-allocate-once-reuse:

Host round trips: allocate once, reuse
--------------------------------------

Keep outputs on the device when the next consumer is on the GPU. When a large
output must reach the host, copy it into page-locked memory that is allocated
once. Measured on g1 ``idsva_so`` at batch 1024, a 702 MB output
(``4·NV³`` floats per batch item):

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - Handle
     - Default route
     - Page-locked route
   * - NumPy
     - A fresh array per call: about 120 ms
     - ``out=`` a ``handle.pinned_empty(shape)`` array: about 40 ms
   * - JAX
     - ``jax.device_get``: 141 ms
     - ``grid_rbd.jax.to_host(outputs)``: 41 ms
   * - PyTorch
     - ``.cpu()``: 238 ms
     - ``grid_rbd.torch.copy_to_host(host, out)`` or ``g.replay_into(host)``
       into ``grid_rbd.torch.pinned_host_like(out)``: 39.5 ms

Page-locked memory is a limited resource. Do not allocate it per call.

NumPy. ``handle.pinned_empty(shape)`` returns a page-locked array in the
compute dtype. For the unloaded calls below, the device writes directly
into ``out``. A writable C-contiguous NumPy array of the same shape and
dtype also works. The returned blocks are views of ``out``.

With a world-fixed force, GRiD computes the derivatives in a temporary
buffer and copies them to ``out`` only after checking that the model stayed
unchanged. Allow space for that buffer even when ``out`` is page-locked.

.. code-block:: python

   h = grid_rbd.get_robot("g1")
   out = h.pinned_empty((B, 4 * h.nv ** 3))          # once
   for q, qd, qdd in trajectory:                           # many
       so = h.idsva_so(q, qd, qdd, out=out)                # so.d2tau_dqdq, so.dM_dq, ...

The first-order gradients take ``out=`` too. Their buffer is the flat
``(B, 2·NV²)`` block the device writes, one column-major ``NV × 2NV`` matrix
per item, and the returned ``(B, NV, 2NV)`` array is a view of it.

.. code-block:: python

   out = h.pinned_empty((B, 2 * h.nv ** 2))            # once
   for q, qd, qdd in trajectory:                             # many
       dtau = h.inverse_dynamics_gradient(q, qd, qdd, out=out)   # view of out
       dtau_dq, dtau_dqd = dtau[..., :h.nv], dtau[..., h.nv:]

The view is column-major per item and not C-contiguous; wrap it in
``np.ascontiguousarray`` if a consumer needs C order. Reusing ``out`` on the
next call overwrites the values an earlier view shows.

JAX. ``grid_rbd.jax.to_host`` moves an array or any pytree of arrays through
XLA's ``pinned_host`` memory kind and returns zero-copy numpy views. The
page-locked route costs about 20 µs per array, so by default
(``pinned="auto"``) only arrays of at least 256 KiB take it;
``pinned=True`` and ``pinned=False`` force either route. It falls back to
``jax.device_get`` on devices without that memory kind. To reuse a buffer on
the device, ``jax.jit(..., donate_argnums=...)`` lets XLA write an output into
a donated input.

PyTorch. Allocate the host mirrors once with
``grid_rbd.torch.pinned_host_like(out)``, for a tensor or a tuple such as
``g.static_out``, and fill them with ``copy_to_host`` or, for a captured
graph, ``replay_into``: a ``non_blocking`` copy followed by a stream sync.
Inputs can take the same route with
``torch.from_numpy(a).pin_memory().to("cuda", non_blocking=True)``.

.. code-block:: python

   g = h.capture("idsva_so", q, qd, qdd)
   host = grid_rbd.torch.pinned_host_like(g.static_out)   # once
   for q_new in trajectory:                                # many
       g.static_in[0].copy_(q_new)
       so = g.replay_into(host)                            # so.d2tau_dqdq, so.dM_dq, ...

Shared runtime lifetime
-----------------------

Handles of any backend that refer to the same compiled library share its model
and device arena. Closing or collecting one handle does not reset the others,
and a framework handle opened after a NumPy arena is live reuses it, with its
inertia, transform and tool updates. The runtime allocates on its first
operation or parameter update, so a CUDA allocation error can surface there
and not at registration.

``handle.context()`` on any backend opens an isolated runtime context on the
same library. Runtime-parameter mutations are serialized against every call in
flight and change ``handle.model_version``; a backward whose forward ran under
an older version raises, so recompute the forward after a mutation.
:doc:`runtime_contexts` specifies ownership, versions and the concurrency
limits.
