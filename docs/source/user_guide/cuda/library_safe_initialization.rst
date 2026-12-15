Library-safe initialization and cleanup
=======================================

A generated ``grid.cuh`` builds its per-robot device tables once, on the
host: the spatial transforms and inertias (``d_XImats``), the topology
helpers, the joint limits and, when enabled, the runtime tables (inertia,
transform, joint dynamics). There are two forms of every initializer. The
legacy form follows the ``gpuErrchk`` policy: on a CUDA error it prints,
calls ``cudaDeviceReset()`` and exits the process. The checked form returns
the error. Use the checked form in a library, a Python extension or a
long-lived service.

The contract
------------

.. code-block:: cpp

   #include "grid.cuh"

   grid::robotModel<float> *model = nullptr;
   const char *failed_op = nullptr;
   cudaError_t e = grid::init_robotModel_checked<float>(&model, &failed_op);
   if (e != cudaSuccess) {
       // model == nullptr; nothing acquired by this attempt is still allocated
       throw std::runtime_error(std::string(failed_op) + ": " + cudaGetErrorString(e));
   }
   float *limits = nullptr;
   e = grid::init_joint_limits_checked<float>(&limits, &failed_op);
   ...
   e = grid::free_robotModel_checked<float>(model, &failed_op);   // reportable cleanup

* ``init_robotModel_checked``, ``init_joint_limits_checked``,
  ``init_XImats_checked``, ``init_topology_helpers_checked`` and the
  ``init_*_params_checked`` runtime-table initializers return
  ``cudaError_t``. They never call ``exit``, ``abort`` or
  ``cudaDeviceReset``. Construction stops at the first failed operation and
  releases everything that attempt acquired, in reverse order. ``*out`` is
  written on complete success only. Host allocations are checked as well: a
  failed ``calloc`` reports ``cudaErrorMemoryAllocation``.
* ``failed_op`` (optional) receives a static string that names the failed
  operation, for example ``"cudaMalloc(d_XImats)"``,
  ``"cudaMemcpy(d_robotModel)"`` or ``"calloc(h_inertia_params)"``. The
  returned error is the primary one; a cleanup failure during rollback never
  replaces it.
* ``free_robotModel_checked(model, &failed_op)`` accepts ``nullptr`` and
  returns ``cudaSuccess``. It copies the struct back to recover the nested
  device pointers. If that copy fails, it returns the copy error, touches
  nothing else, and the nested arrays leak. Cleanup continues past a failed
  ``cudaFree`` and returns the first error.
* A model is bound to the device that was current when it was built.
  ``free_robotModel_checked`` checks this with ``cudaPointerGetAttributes``.
  If another device is current it returns ``cudaErrorInvalidDevice`` and
  frees nothing.
* After a sticky error that invalidates the context
  (``cudaErrorIllegalAddress`` and similar) every CUDA call fails. The
  checked functions report the failure and clean up as far as they can. They
  cannot recover the context.
* The checked functions keep no shared state, so concurrent construction of
  different models on one device is well defined. The legacy error slot
  described below is a single non-atomic slot for the whole process and is
  outside this contract.

Streams, arena and teardown
---------------------------

The same contract covers streams, kernel attributes and the batch arena:

.. code-block:: cpp

   cudaStream_t *streams = nullptr; grid::robotModel<float> *model = nullptr;
   grid::gridData<float> *data = nullptr; const char *op = nullptr;
   cudaError_t e = grid::init_grid_checked<float>(&streams, &op);          // kernel attrs + streams
   if (e == cudaSuccess) e = grid::init_robotModel_checked<float>(&model, &op);
   if (e == cudaSuccess) e = grid::init_gridData_checked<float, N>(&data, &op);   // or (n, &data, &op)
   if (e != cudaSuccess) {
       grid::close_grid_checked<float>(streams, model, data);   // null stages are no-ops
       throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(e));
   }
   ...
   e = grid::close_grid_checked<float>(streams, model, data, &op);

* ``init_grid_kernel_attrs_checked`` returns the first
  ``cudaFuncSetAttribute`` or shared-memory fit error and names the kernel.
  ``init_grid_streams_checked`` destroys every stream it created before
  reporting a later failure. ``init_grid_checked`` composes the two.
* The aggregate registers every kernel in the header, so the translation
  unit compiles every kernel. ``init_grid_kernel_attr_<algo>_checked<T>(&op)``
  registers one algorithm's kernels. Pair one call per launched algorithm
  with ``init_grid_streams_checked``; :doc:`codegen` shows both forms.
* ``init_gridData_checked`` checks every device and host allocation of the
  batch arena and the copies between them. One generated list feeds the
  constructor, the rollback and ``close_grid_checked``, so allocation and
  release cannot disagree. Host staging buffers are pinned, with a pageable
  fallback.
* ``close_grid_checked(streams, model, data, &op)`` accepts ``nullptr`` for
  any argument. Cleanup continues past a failed free or destroy, the first
  error is returned and named, and a caller-installed device pool is rewound
  afterwards.

The ``grid_rbd`` bindings use the checked calls. A failed registration
leaves nothing allocated and raises a Python exception that names the
operation.

Owning handle
-------------

``grid::robotModel_owner<T>`` is a noncopyable, movable RAII wrapper:

.. code-block:: cpp

   grid::robotModel_owner<float> owner;
   if (owner.init(&failed_op) != cudaSuccess) { ... }
   use(owner.get());
   cudaError_t ce = owner.free(&failed_op);   // explicit, reportable
   // or let the destructor free best-effort; release() hands the raw pointer back

Legacy spellings
----------------

``init_grid``, ``init_grid_streams``, ``init_grid_kernel_attrs``,
``init_gridData``, ``close_grid``, ``init_robotModel()``,
``init_joint_limits()``, ``init_XImats()``, ``init_topology_helpers()``,
``init_*_params()`` and ``free_robotModel()`` are thin wrappers over the
checked functions. They print the failed operation and then call
``gpuAssert``, which resets the device and exits by default. Under
``-DGRID_GPUERRCHK_NO_EXIT`` they instead record the first error in a slot
readable through ``grid_last_error()`` and ``grid_consume_last_error()`` and
return ``nullptr``.

Testing the failure paths
-------------------------

Two host-only macros allow fault injection. ``GRID_CUDA_CALL(expr)`` wraps
every CUDA runtime call the checked initializers make, and
``GRID_HOST_ALLOC(expr)`` every host allocation. By default each is the bare
expression. A test translation unit defines them before including
``grid.cuh`` to fail the N-th call deterministically, as
``test/cuda_equivalents/test_cuda_safe_init.py`` does.
