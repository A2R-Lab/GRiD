External forces, contacts, tools
================================

External forces (``f_ext``)
---------------------------

``f_ext`` is one wrench per body, in that body's link frame about the link
origin, ordered ``[angular; linear]`` and held constant in the link frame. It
is keyword-only, and ``None`` (the default) means no force.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Shape
     - Meaning
   * - ``(B, NB, 6)`` or ``(B, 6*NB)``
     - One force per batch row.
   * - ``(NB, 6)`` or ``(6*NB,)``
     - One force applied to every row.
   * - Any other shape
     - Raises.

The methods that take ``f_ext`` are ``inverse_dynamics``,
``forward_dynamics``, ``aba`` and their gradients, ``nonlinear_effects``,
``idsva_so``, ``fdsva_so``, the ``integrator`` and ``plant_step`` families and
the parameter gradients. The CPU reference ``RBDReference`` takes the same
argument with the same layout.

.. warning::

   On the MuJoCo interfaces (``handle.mujoco`` or
   ``output_convention="mujoco"``) ``f_ext`` is MuJoCo's ``xfrc_applied`` by
   default: ``[force; torque]`` rows in world axes, held fixed in the world.
   The same methods take ``wrench_convention`` and ``point`` to select the
   meaning and the point of application (:ref:`world-fixed-loads`).

Force methods
-------------

.. list-table::
   :header-rows: 1
   :widths: 40 22 38

   * - Method
     - Returns
     - Notes
   * - ``f_ext_gradient(q)``
     - dict of blocks
     - Derivatives of the dynamics in a link-frame load: ``dtau_dfext``
       and ``dqdd_dfext``, ``(B, NV, 6*NB)``; ``did_du_dfext_dq``,
       ``did_du_dfext_dqd`` and the mixed block ``dqdd_dfext_dq``,
       ``(B, NV, 6*NB, NV)``. Composed on the host from the dynamics kernels
       at unit loads.
   * - ``contact_fext(q, f_c)``
     - ``(B, 6*NB)``
     - World-aligned wrenches at the registered contact frames, mapped to
       link-frame ``f_ext``. Needs ``contact_frames=[...]`` at registration.
   * - ``tool_fext(q, wrench)``
     - ``(B, 6*NB)``
     - A world-aligned wrench at the tool tip, mapped to link-frame
       ``f_ext``. Needs ``enable_tool=True``.
   * - ``attach_tool(joint, mass=..., ...)`` / ``detach_tool()``
     - varies / none
     - Welds a tool or payload to a joint at run time and removes it. Needs
       ``enable_tool=True``.
   * - ``xfrc_to_link_wrench(q, xfrc, point=None)`` /
       ``link_wrench_to_xfrc(q, f_ext, point=None)``
     - ``(B, NB, 6)``
     - ``xfrc_applied`` rows converted to link-frame ``f_ext`` at ``q`` on
       the GPU, and the inverse.
   * - ``project_body_names()`` /
       ``xfrc_from_mujoco(mujoco_body_names, xfrc_applied)`` /
       ``xfrc_to_mujoco(mujoco_body_names, xfrc)``
     - names / ``(NB, 6)`` / ``(nbody, 6)``
     - The link name of each ``xfrc`` row, and a raw ``data.xfrc_applied``
       reordered to those rows by name and back.
   * - ``xfrc_gradient(q, point=None)``
     - dict of blocks
     - ``dtau_dxfrc``, ``dqdd_dxfrc`` and ``dqdd_dxfrc_dq`` for a world-fixed
       load, on the MuJoCo interfaces.
   * - ``world_wrench_jacobian(q, point=None)``
     - ``(B, NV, 6*NB)``
     - Generalized force of world-fixed rows per unit row.
   * - ``world_wrench_gradient(q, xfrc, point=None)``
     - ``(B, NV, NV)``
     - Its configuration derivative for given rows.
   * - ``world_wrench_hessian(q, xfrc, point=None)``
     - ``(B, NV, NV, NV)``
     - The derivative of that gradient. Not symmetric in its last two indices
       on a robot with spherical joints or a floating base.

The last five rows are specified under :ref:`world-fixed-loads`.
:doc:`differentiation` covers ``jax.grad`` and PyTorch ``backward`` in
``f_ext``.

The generated header also holds the CUDA kernels ``f_ext_gradient`` and
``f_ext_gradient_dq``, which have no Python binding, and ``f_ext_contact``,
the kernel behind the contact and tool wrench mapping. Their coverage by base
and joint type is on the :doc:`support matrix
<../../api_reference/cuda_support_status>`.

Contact frames and welded tools
-------------------------------

``register_robot(contact_frames=[...])`` takes a list of fixed-joint names and
bakes the contact family into the build. The handle gains ``contact_fext`` and
a ``contact_frames`` property. The option is part of the cache key, so builds
with and without contacts coexist. It is accepted on the three backends and
composes with ``algorithm_list``:
``algorithm_list=["inverse_dynamics", "forward_dynamics"]`` with
``contact_frames=[...]`` builds only the dynamics and the contact family.
``examples/notebooks/06_floating_base_contacts.ipynb`` applies a foot force on
go2 and checks it against the contact Jacobian.

``register_robot(enable_tool=True)`` enables ``attach_tool``, ``detach_tool``
and ``tool_fext``. It turns on the runtime inertia table and the runtime
contact surface, so attaching a tool does not recompile.
``examples/python/tool_payload.py`` attaches a payload and applies a tip wrench.

The baked contact set is also available to CUDA callers:
:ref:`native-contact-frame-positions`.
