External forces, contacts, tools
================================

External forces (``f_ext``)
---------------------------

Per-body external forces are an opt-in feature of the underlying CUDA
codegen and the ``RBDReference`` oracle (link frame, subtracted from the
per-body force; ``None`` reproduces the no-force path). The generated host
wrappers carry the ``d_f_ext`` argument, and an ``f_ext=`` kwarg is exposed
on the ``RobotHandle`` methods whose result depends on it:
``inverse_dynamics``, ``forward_dynamics``, ``aba`` and their gradients,
``nonlinear_effects``, ``idsva_so``, ``fdsva_so``, the ``integrator`` and
``plant_step`` families and the parameter gradients. The same methods take
``wrench_convention`` and ``point``; on the MuJoCo interfaces ``f_ext`` is
MuJoCo's ``xfrc_applied`` by default.

Contact frames and welded tools
-------------------------------

``register_robot(contact_frames=[...])`` takes a list of fixed-joint names
and bakes the contact family into the build: the handle gains the
``contact_fext`` method (per-contact-frame world-aligned wrenches to
joint-local ``f_ext``) and a ``contact_frames`` property. The kwarg
re-keys the ``.so`` cache, so contact and non-contact builds coexist. It
is accepted by every backend's ``register_robot`` (NumPy, JAX, PyTorch)
and composes with a subset ``algorithm_list``; e.g.
``algorithm_list=["inverse_dynamics", "forward_dynamics"]`` plus
``contact_frames=[...]`` builds only the dynamics cores and the contact
family (the ``bindings/examples/multi_contact_fext.py`` recipe).

The baked contact set also exposes its origins to CUDA/plant consumers:
``grid::contact_frame_positions_device`` (the
``3*NUM_CONTACT_FRAMES`` world positions of the points ``f_ext_body`` takes
the wrench about, registration order) and
``grid::contact_frame_positions_gradient_device`` (``3 x NUM_VEL`` per
frame, layout ``[3*NUM_VEL*f + 3*vi + row]``, floating tangent
``[v_lin; omega; joints]``), with the caller-scratch wrappers
``grid_plant::contact_frame_positions[_gradient](…, s_scratch, …)`` sized by
``CONTACT_FRAME_POSITIONS[_GRADIENT]_DYNAMIC_SHARED_MEM_COUNT``. They ride
the multi-target emitters, so a dynamics-only ``algorithm_list`` still gets
them. There is no Python method yet; the device/plant layer is the consumer.
The same caller-scratch pair exists for the default multi-target batch (the
``multi_target_batch`` option / collision spheres):
``grid_plant::multi_target_position[_gradient](…, s_scratch, …)`` with
``s_scratch`` sized by the constexpr
``MULTI_TARGET_POSITION[_GRADIENT]_DYNAMIC_SHARED_MEM_BYTES<T>()``. This is
the raw evaluator a consumer's own FK carve would otherwise have to compose.

``register_robot(enable_tool=True)`` enables the runtime welded-tool
surface (``attach_tool`` / ``detach_tool`` / ``tool_fext``) by turning
on the runtime inertia table + runtime contact surface, all with no
recompile at attach time. See
``bindings/examples/AGENT_INTEGRATION_GUIDE.md`` and
``bindings/examples/tool_use.py`` for the full recipes.
