Operand validation
==================

This page lists what each surface checks before a kernel runs. Every input
of every algorithm belongs to one operand class, and each surface applies
the rule of that class in one place.

Input behavior in 0.7.8
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Input or operation
     - Behavior
   * - Batch larger than the configured maximum
     - NumPy raises ``ValueError``. Native PyTorch operations raise
       ``RuntimeError``.
   * - CPU input to JAX
     - NumPy arrays can be transferred automatically. A JAX array committed
       to the CPU can fail at dispatch. Place it on the GPU first.
   * - Wrong shape in JAX
     - Python validation raises ``ValueError``. Compiled checks can raise
       ``jax.errors.JaxRuntimeError``.
   * - Empty batch
     - NumPy and PyTorch refuse it. JAX can return an empty result but
       host compositions can refuse it. Supply at least one state.
   * - PyTorch tensors with different dtype, layout or device
     - Native methods generally require contiguous GPU inputs in the handle
       dtype. Host compositions can convert inputs, including for
       ``integrator`` and ``plant_step`` with world loads. Results use the
       handle dtype on the first tensor's device.
   * - Wrong shape for PyTorch ``params``
     - Expect ``ValueError``.
   * - JAX plant steps, costs and barriers
     - Pass a complete batch. Mapping single states with ``vmap`` is unsupported.
   * - PyTorch CUDA graph capture
     - Nine tested variants involving runtime poses, the armature regressor
       or point arguments refused capture. Use eager calls for these variants.

The rule set
------------

.. list-table::
   :header-rows: 1
   :widths: 18 30 26 26

   * - Operand class
     - Rule
     - Members
     - Not checked
   * - ``configuration``
     - ``(B, num_joints)`` for ``q`` and the position-width operands,
       ``(B, num_vel)`` for ``qd``, ``qdd``, ``qdd_opt``, ``u`` and ``u_des``
       (the tangent width, as in Pinocchio and MuJoCo); the handle dtype;
       ``1 <= B <= max_batch``;
       every operand of a call carries the same ``B`` as the leading one.
       A per-sample ``(num_joints,)`` input is accepted on numpy (batch of
       one, 1D result). JAX supports ``vmap`` on forward dynamics.
       Pass the batch directly to ``plant_step``, ``plant_step_gradient``,
       costs and barriers. Mapping over individual rows can raise ``ValueError``
     - ``q``, ``qd``, ``qdd``, ``qdd_opt``, ``u``, ``var``, ``lower``,
       ``upper``, ``u_des``
     - finite values, joint limits, unit quaternion on a floating base
   * - ``force``
     - ``(B, 6 * num_bodies)`` body-major ``[angular; linear]`` local-frame
       wrenches. All three handles expand one shared load (unbatched or
       one row) to the state batch before the native call. A control
       ``u`` still needs one entry per velocity and one row per state,
       even with a world-fixed load. ``xfrc`` has the same
       shape with MuJoCo ``xfrc_applied`` rows, ``[force; torque]``
       world-aligned at each body centre of mass. ``point`` is the optional
       application point of those rows, ``(B, 3 * num_bodies)`` at the
       native boundary (the Python methods broadcast a ``(num_bodies, 3)``
       table); absent, the baked centres of mass are used
     - ``f_ext``, ``xfrc``, ``point``
     - frame consistency
   * - ``state``
     - ``(B, num_pos + num_vel)`` plant state; same ``B``
     - ``x``, ``x_des``
     - finite values
   * - ``plant operand``
     - ``(B, n)`` with ``n`` fixed per cost (``3`` for a point target, ``6``
       for a momentum target, ``num_joints`` / ``num_vel`` for the barriers);
       same ``B``
     - ``p_des``, ``W``, ``Q``, ``R``, ``h_des``
     - positive semi-definiteness of weights
   * - ``tool operand``
     - ``wrench`` ``(6,)`` and ``rc`` ``(3,)`` per call
     - ``wrench``, ``rc``
     - none
   * - ``runtime offset``
     - 16 numbers (a 4x4 column-major SE(3) transform) or none; the target
       joint id must be from 0 to ``num_bodies - 1``. The frame methods take
       ``None`` for the default end effector and refuse ``-1``, and
       ``reference_frame`` must be one of its three values
     - ``offset``, ``target_jid``
     - orthonormality of the rotation block
   * - ``scalar``
     - Python floats / ints (``gravity``, ``dt``, ``it``, ``mu``); the
       integrator kind is validated by name on every surface
     - none
     - finiteness, ``dt > 0``

Joint ids count joints, mimic joints included, not configuration entries, so on
a robot with mimic joints they go past ``nq``. A bad ``target_jid`` or
``reference_frame`` raises ``ValueError`` before any launch on the three handles.
``params`` of the two ``*_wrt_params`` is ``(B, 10*num_bodies)``; PyTorch also
takes one vector for the whole batch.

An ``nq``-wide ``qd``, ``qdd`` or ``u`` on a floating or spherical model is
refused: with a hint that names ``nv`` on the NumPy and JAX surfaces, and by
the generic last-dimension rule on PyTorch. Nothing is padded or sliced for
the caller.

Where each surface enforces the rules
-------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 14 30 30 26

   * - Surface
     - Coercion
     - Shape / batch
     - Error type
   * - numpy
     - ``np.ascontiguousarray(x, dtype)`` in the handle, and the pybind
       ``py::array_t<c_style | forcecast>`` boundary (a non-contiguous or
       differently typed array is copied and cast, never rejected)
     - The Python and pybind checks enforce rank, width, matching batches
       and ``1 <= batch <= max_batch`` before the native call. Direct C ABI
       callers get return code 2 above the limit.
     - ``ValueError`` (shape, ``max_batch``), ``RuntimeError`` (rc codes)
   * - torch
     - Native ops require contiguous CUDA tensors of the handle dtype.
       Some Python methods prepare a copy before calling the native op.
     - ``grid_torch_check`` per tensor (CUDA, contiguous, dtype, 2D, last
       dim); ``grid_torch_batch`` (``1 <= B <= max_batch``);
       ``grid_torch_check_rows`` for every operand after the leading one
       (inside the shared input pack, so no op can skip it); ``f_ext`` batch
     - ``RuntimeError`` (``TORCH_CHECK``) or ``ValueError`` for Python checks
       such as the shape of ``params``
   * - JAX
     - ``jnp.asarray(x, dtype)`` in ``_prep_2d`` / ``_prep_plant``; device
       placement is XLA's
     - Python checks configuration widths and matching batches. Plant
       widths and some world-load shapes reach the native FFI checks,
       including in traced programs. These use ``GRID_RBD_FFI_VALIDATE_2D`` on the leading
       operand, ``GRID_RBD_FFI_VALIDATE_ROWS`` on every other one,
       ``1 <= B <= max_batch``
     - ``ValueError`` (Python), ``jax.errors.JaxRuntimeError`` (native)

On PyTorch the methods composed on the host (``plant_step_hessian``,
``f_ext_gradient``, ``xfrc_gradient``, ``link_wrench_to_xfrc`` and the derivatives
under a world-fixed load) cast inputs to the handle dtype for computation.
Results use the **handle dtype** on the first tensor's device. The
``world_wrench_*`` methods and ``xfrc_to_link_wrench`` can also accept
non-contiguous inputs. Host compositions require concrete inputs. Use
eager JAX or PyTorch with gradients disabled for these methods. The
differentiable value methods accept world-fixed loads on the device.
Pass ``point``, ``dt`` and ``gravity`` as constants. PyTorch raises
``NotImplementedError`` when a call would discard their gradients.
Forward-mode tangents remain active under ``torch.no_grad()``. Pass the primal
values alone. In JAX, tracing these constants can raise a tracer conversion
error. Keep x64 enabled throughout the use of a float64 handle.
A shared world load does not broadcast the controls. Supply one control
row per state.

The host force derivatives ``f_ext_gradient`` and ``xfrc_gradient`` split
unit-force evaluations into batches that fit the handle. Their input can
exceed ``max_batch`` but must contain at least one sample.

Put all JAX inputs on the GPU explicitly when using arrays committed to
a CPU. For example, use ``jax.device_put(x, jax.devices("gpu")[0])``. A
CPU dispatch can fail with "No FFI handler registered".

The native checks are the contract. The Python checks run first to give a
clearer message. An empty batch is refused on NumPy and PyTorch (``batch
must be >= 1``). On JAX, XLA can remove a zero-sized custom call and return
an empty result. Methods that convert world loads first can reject an
empty batch before that happens. Use at least one sample on every backend.

``test/test_operand_validation_table.py`` checks the classification against
the ABI table, so a new algorithm cannot add an unlisted operand.
``test/python_wrappers/test_operand_validation.py`` passes malformed inputs
of the configuration and force classes through all three surfaces, including
the native JAX handler without the Python checks. The first test proves the
classification is complete, not that every class is exercised on every
surface.
