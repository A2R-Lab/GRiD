Input / Output ABI (``h_q_qd_u``)
=================================

This page is the contract for the raw input buffer of the generated kernels.
It concerns only code that calls the kernels from its own CUDA and packs the
buffer by hand. The Python handles do not expose this buffer: they take ``q``
at ``nq`` and velocities at ``nv`` and stage the padded layout themselves
(:doc:`../python/coordinate_conventions`).

The per-timestep input block
----------------------------

Every algorithm that takes ``(q, qd, u)`` reads one contiguous block per
timestep out of ``h_q_qd_u`` / ``d_q_qd_u``. That block is three slots, each
``NUM_POS`` wide:

.. code-block:: text

   stride = Q_QD_U_STRIDE = 3 * NUM_POS          # NUM_JOINTS == NUM_POS
   timestep k occupies  [k*stride, (k+1)*stride)

       block + 0            q
       block + NUM_POS      qd
       block + 2*NUM_POS    u        (or qdd, for the q|qd|qdd kernels)

The header emits the slot offsets as named constants::

   grid::GRID_Q_OFFSET     // 0
   grid::GRID_QD_OFFSET    // NUM_POS
   grid::GRID_U_OFFSET     // 2*NUM_POS
   grid::GRID_QDD_OFFSET   // == GRID_U_OFFSET (qdd shares slot 2 with u)

Derive offsets from these constants, or from ``NUM_POS`` and
``Q_QD_U_STRIDE``, not from hardcoded integers. Size the buffer as
``3 * NUM_JOINTS * NUM_TIMESTEPS``, which is what ``init_gridData`` allocates.

.. warning::

   Do not pack ``q|qd|u`` tightly. The slots are ``NUM_POS`` wide, not
   ``NUM_VEL`` wide. On a fixed base with scalar joints ``nq == nv``, so a
   tight packing produces identical bytes and the mistake is invisible. On a
   floating base ``nq == nv + 1``, and each spherical joint adds one more. A
   tight packing then writes ``u`` at ``NUM_POS + NUM_VEL`` while every kernel
   reads it from ``2*NUM_POS``. That read is in bounds, so nothing traps and
   the result is plausible and wrong. Fixed-base code that works proves
   nothing about a floating-base packing.

Floating base
-------------

.. code-block:: text

   q  (NUM_POS = 7 + n_joints)   [ translation(3) | quaternion xyzw(4) | joint positions ]
   qd (NUM_VEL = 6 + n_joints)   [ linear vel(3)  | angular vel(3)     | joint velocities ]

``qd`` and ``u`` occupy ``NUM_POS``-wide slots: their ``NUM_VEL`` values fill
the leading entries and the trailing entries are padding, written as zero. The
kernels index velocities by tangent index, so this rule holds for every model,
floating or spherical. The quaternion is ``xyzw`` and the identity is
``[0, 0, 0, 1]``. The root velocity is ordered ``[linear; angular]``; GRiD
permutes it internally into the ``[angular; linear]`` spatial order.

Only the input slots are padded. Mass matrices, ``Minv`` and the dynamics
gradients are ``NUM_VEL`` wide.

.. raw:: html

   <span id="protection-by-surface"></span>

Stability
---------

``Q_QD_U_STRIDE == 3 * NUM_POS`` and the three slot offsets are a published
ABI, pinned by a test on fixed and floating robots. A change to them is
announced, since it breaks every caller that packs the buffer.
