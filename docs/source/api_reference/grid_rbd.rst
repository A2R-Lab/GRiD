grid_rbd (Python bindings)
==========================

The ``grid-rbd`` package is the surface most users call: it turns a
URDF into a cached per-robot ``.so`` and hands back a batched handle on the
numpy, JAX, or PyTorch backend.

See :ref:`python-backend-interfaces` for a source-checked
method inventory and :ref:`fixed-and-floating-input-packing` and
:ref:`constructing-a-regressor-parameter-vector` for
CPU-tested packing and inertial-parameter examples.

.. code:: python

   from grid_rbd import register_robot

   h = register_robot("iiwa", "path/to/iiwa14.urdf")     # numpy handle
   tau = h.inverse_dynamics(q, qd, qdd)                  # (batch, nv) float32

   hj = register_robot("iiwa", "path/to/iiwa14.urdf", backend="jax")
   ht = register_robot("iiwa", "path/to/iiwa14.urdf", backend="torch")

See :doc:`../user_guide/python/robot_handle` for the guided tour and
``bindings/examples/AGENT_INTEGRATION_GUIDE.md`` for the agent-facing
lifecycle notes.

Model inspection
----------------

See :doc:`model_coordinates` for coordinate ownership, frame conventions and
prepared-artifact identity.

.. autofunction:: grid_rbd.describe_model

Coordinate conventions
----------------------

See :doc:`../user_guide/python/coordinate_conventions` for the conventions
of GRiD, Pinocchio and MuJoCo and the maps between them.

.. autoclass:: grid_rbd.conventions.PinocchioMap
   :members:

.. autofunction:: grid_rbd.conventions.sphere_overlap_report

.. autofunction:: grid_rbd.conventions.q_to_mujoco

.. autofunction:: grid_rbd.conventions.q_from_mujoco

.. autofunction:: grid_rbd.conventions.v_to_mujoco

.. autofunction:: grid_rbd.conventions.v_from_mujoco

Registration
------------

.. autofunction:: grid_rbd.register_robot

.. autofunction:: grid_rbd.load_robot

.. autofunction:: grid_rbd.example_urdf

.. autofunction:: grid_rbd.get_robot

Cache tools
-----------

.. autofunction:: grid_rbd.precompile

.. autofunction:: grid_rbd.build_plan

.. autofunction:: grid_rbd.gc_cache

Consumer artifacts
------------------

A consumer's own CUDA sources compiled against the header GRiD generates for a
robot, under the store's rules, in a namespace of the cache directory that
belongs to the consumer (``<cache_dir>/consumers/<consumer>/``). GRiD never
binds the consumer's symbols; the caller loads the artifact itself.

.. autofunction:: grid_rbd.build_artifact

.. autofunction:: grid_rbd.load_artifact

.. autofunction:: grid_rbd.list_artifacts

.. autoclass:: grid_rbd.ConsumerArtifact
   :members:

.. autoexception:: grid_rbd.ConsumerArtifactError

.. autoexception:: grid_rbd.ArtifactNotFoundError

.. autoexception:: grid_rbd.ArtifactIncompatibleError

The numpy handle
----------------

.. autoclass:: grid_rbd.RobotHandle
   :members:
   :undoc-members:
   :exclude-members: __init__, plant_step_hessian

Step Hessian
~~~~~~~~~~~~

.. py:method:: grid_rbd.RobotHandle.plant_step_hessian(x, u, dt, *, integrator_type="euler", gravity=-9.81, f_ext=None, wrench_convention=None, point=None)

   Return the second derivative of the step with shape
   ``(B, 2*NV, 3*NV, 3*NV)`` for ``x`` of shape ``(B, NQ+NV)`` and ``u`` of
   shape ``(B, NV)``. Input derivative axes are ``[dq; dqd; du]`` and output
   rows are position tangent followed by velocity.

   The value is the moving-gradient sensitivity defined in
   :doc:`integration_conventions`: the derivative of the native step gradient
   along each input tangent direction, where every evaluated gradient uses its
   own input tangent basis and predicted-output anchor. On scalar coordinates
   this is the ordinary component Hessian. On a floating base or a spherical
   joint it is not the symmetric Hessian in one fixed chart and not the
   curvature of a nonzero shooting defect, and it need not be symmetric.
   Euler and semi-implicit Euler are supported on admitted fixed, floating
   and fixed-spherical models; multi-stage schemes are unsupported. The JAX
   and PyTorch handles run this method through the NumPy handle on concrete
   arrays. ``f_ext`` is a link-frame wrench, or on the MuJoCo interfaces a
   world-fixed ``xfrc_applied`` load acting at the body centres of mass or at
   ``point`` (:ref:`world-fixed-loads`). The
   generated artifact must include its ``fdsva_so`` dependency. See
   :doc:`../user_guide/algorithms/integrators_and_plant`.

JAX and torch handles
---------------------

``JaxRobotHandle`` (``grid_rbd.jax``) and ``TorchRobotHandle``
(``grid_rbd.torch``) expose framework-native value, explicit derivative,
integrator and selected plant methods. They are not exact mirrors:
``fk_batched`` is NumPy-only; ``capture`` is
PyTorch-only. ``plant_step_hessian`` and the other derivative methods that
the NumPy handle composes on the host run through that handle on concrete
arrays. Supported differentiable operations use ``custom_vjp`` /
``autograd.Function``; explicit Hessian outputs do not imply support for
nested higher-order autodiff. Their modules import ``jax`` / ``torch`` at load time, so they are
documented in the guided tour (:doc:`../user_guide/python/robot_handle`)
rather than autodoc'd here; the docstrings in
``bindings/grid_rbd/jax/__init__.py`` and ``bindings/grid_rbd/torch/__init__.py``
are the authoritative per-method reference.
