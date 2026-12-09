JAX and PyTorch
===============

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
