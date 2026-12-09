Operand validation
==================

This page lists what each surface checks before a kernel runs. Every input
of every algorithm belongs to one operand class, and each surface applies
the rule of that class in one place.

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
       one, 1D result) and on JAX under ``vmap``
     - ``q``, ``qd``, ``qdd``, ``qdd_opt``, ``u``, ``var``, ``lower``,
       ``upper``, ``u_des``
     - finite values, joint limits, unit quaternion on a floating base
   * - ``force``
     - ``(B, 6 * num_bodies)`` body-major ``[angular; linear]`` local-frame
       wrenches; the native buffer must physically carry the state's ``B``
       (numpy and torch refuse a broadcast ``(1, 6NB)``; the JAX method
       materializes a supported broadcast before the FFI call, whose handler
       still refuses a mismatched physical batch). ``xfrc`` has the same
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
       joint index must be in ``[0, num_joints)``
     - ``offset``, ``target_jid``
     - orthonormality of the rotation block
   * - ``scalar``
     - Python floats / ints (``gravity``, ``dt``, ``it``, ``mu``); the
       integrator kind is validated by name on every surface
     - none
     - finiteness, ``dt > 0``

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
     - ``check_array_2d`` in the pybind core for every array: 2D, last
       dim, same batch, ``batch >= 1``; ``batch > max_batch`` is the C ABI's
       rc 2
     - ``ValueError`` (shape), ``RuntimeError`` (``max_batch``, rc codes)
   * - torch
     - none: a CPU tensor, a non-contiguous tensor or a wrong dtype is
       refused (the op never copies an input)
     - ``grid_torch_check`` per tensor (CUDA, contiguous, dtype, 2D, last
       dim); ``grid_torch_batch`` (``1 <= B <= max_batch``);
       ``grid_torch_check_rows`` for every operand after the leading one
       (inside the shared input pack, so no op can skip it); ``f_ext`` batch
     - ``RuntimeError`` (``TORCH_CHECK``)
   * - JAX
     - ``jnp.asarray(x, dtype)`` in ``_prep_2d`` / ``_prep_plant``; device
       placement is XLA's
     - Python: 2D or 1D-under-``vmap``, last dim, same batch, ``max_batch``.
       Native (every FFI handler, so a traced program or a direct handler
       call is covered too): ``GRID_RBD_FFI_VALIDATE_2D`` on the leading
       operand, ``GRID_RBD_FFI_VALIDATE_ROWS`` on every other one,
       ``1 <= B <= max_batch``
     - ``ValueError`` (Python), ``XlaRuntimeError`` (native)

The native checks are the contract. The Python checks run first to give a
clearer message. An empty batch is refused on NumPy and PyTorch (``batch
must be >= 1``). On JAX it returns an empty result, because XLA removes a
zero-sized custom call and no handler runs.

``test/test_operand_validation_table.py`` checks the classification against
the ABI table, so a new algorithm cannot add an unlisted operand.
``test/python_wrappers/test_operand_validation.py`` passes malformed inputs
of the configuration and force classes through all three surfaces, including
the native JAX handler without the Python checks. The first test proves the
classification is complete, not that every class is exercised on every
surface.
