First result
============

.. Stub page. Its content is pending a decision on how a wheel user obtains the
   iiwa14 model (a packaged resource or a version-pinned download). Until then
   it holds only the ``load_robot`` passage below, moved verbatim from the former
   Fast Robot Setup page.

The three-line path
-------------------

.. code-block:: python

   import grid_rbd
   handle = grid_rbd.load_robot("path/to/robot.urdf")
   qdd = handle.forward_dynamics(q, qd, u)

:py:func:`grid_rbd.load_robot` is the single-call entry point: it needs no
name and no separate registration call. It derives a stable, content-addressed
name from the URDF bytes (``{stem}_{fixed|floating}_{sha256(urdf)[:12]}``), so:

* the first call generates ``grid.cuh``, compiles the per-robot ``.so``
  with ``nvcc``, and caches it;
* later calls reuse compatible cached builds. Source, toolchain, GPU
  architecture, options or cache changes can require regeneration or
  recompilation even when the URDF bytes are unchanged.

Pass ``name="my_arm"`` for a human-friendly handle instead, and
``floating_base=True`` for free-base robots (the fixed and floating loads of
one URDF get distinct, stable names and distinct cache entries). Any
``register_robot`` keyword (``ee_joint_names``, ``max_batch_size``,
``algorithm_list``, ``dtype``, …) passes straight through.
