Generate CUDA for a robot
==============================

The code generator (``grid_codegen/``) writes a robot-specific header,
``grid.cuh``. Generating the header does not compile or run CUDA. The
``grid-generate`` command is in the ``grid-rbd`` wheel
(:doc:`installation <../getting_started/installation>`); a source checkout
also needs its Git submodules.

Generate a header
-----------------

**Wheel-only · CPU.** Generate a header for the bundled iiwa14 from any
directory. You can also supply your own URDF path.

.. code-block:: shell

   urdf=$(python -c 'from grid_rbd import example_urdf; print(example_urdf("iiwa14"))')
   grid-generate "$urdf" --algorithm-list dynamics -o /tmp/iiwa_grid.cuh

``--algorithm-list`` restricts the header to named algorithms or profiles.
``-f`` selects a floating base. ``--no-mujoco-kernels`` omits the
MuJoCo-convention kernels. ``--dtype`` accepts ``float32`` (default) or
``float64`` and sizes the generated scratch for that type. Collision geometry
is on :doc:`collisions`. See :ref:`baked-launch-profile` for automatic
model matching and the ``--launch-config-robot`` override.

Profiles
--------

``--algorithm-list`` (``algorithm_list=`` or ``codegen_profile=`` in Python)
accepts algorithm keys, which use underscores (``inverse_dynamics``), and
profile names, which use hyphens. Each name is expanded with its
dependencies. Without the option, the header holds the same selection as
Python registration: the ``all`` profile plus the frame, runtime
end-effector and step-Hessian operations the binding exposes. The profiles
are defined in ``grid_codegen/_algo_profiles.py``.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Profile
     - Selects
   * - ``all`` (explicit profile)
     - every default algorithm: dynamics, gradients, second order, kinematics,
       integrators, regressors, centroidal and energy terms (the opt-in keys
       must be named: the seven frame operations of ``frame-jacobian``,
       ``end_effector_pose_runtime``, ``end_effector_pose_gradient_runtime``,
       ``idsva_so_world_frame``, ``integrator_hessian`` and
       ``forward_dynamics_armature_gradient``)
   * - ``dynamics``
     - inverse / forward dynamics, ``minv``, ``aba``, ``crba``, both
       first-order gradients, the second-order pair, and the integrator
       family
   * - ``dynamics-core``
     - ``inverse_dynamics``, ``minv``, ``forward_dynamics``
   * - ``dynamics-gradients``
     - the core three plus ``inverse_dynamics_gradient``,
       ``forward_dynamics_gradient``, ``f_ext_gradient``
   * - ``second-order``
     - the core three, both first-order gradients, ``idsva_so_body_frame``,
       ``fdsva_so``
   * - ``integrators``
     - the core three, both first-order gradients, ``integrator``,
       ``integrator_gradient``, ``integrator_with_gradient``
   * - ``kinematics``
     - ``end_effector_pose`` (alias: ``kinematics-only``)
   * - ``kinematics-derivatives``
     - ``end_effector_pose`` with its gradient and Hessian
   * - ``frame-jacobian``
     - ``end_effector_pose``, ``minv``, ``frame_jacobian``,
       ``frame_jacobian_dot``, ``osc_inertia``, ``frame_velocity``,
       ``frame_acceleration`` and the gradients of the last two
   * - ``regressor``
     - ``inverse_dynamics``, ``inverse_dynamics_regressor`` and the kinetic /
       potential energy regressors
   * - ``energy-regressor``
     - ``inverse_dynamics``, ``end_effector_pose`` and the kinetic / potential
       energy regressors
   * - ``fd-param-gradient``
     - the core three, ``inverse_dynamics_regressor``,
       ``forward_dynamics_parameter_gradient``
   * - ``f-ext-gradient``
     - ``inverse_dynamics``, ``minv``, ``f_ext_gradient``

The ``grid_plant`` block (costs, barriers, the plant step and the cost menu)
is generated for ``all``; for any request that names a plant algorithm (the
integrators, ``fdsva_so``, the end-effector pose derivatives, ``com``,
``ccrba``), baked cost or contact frames, or a multi-target batch; and
whenever ``--plant`` (``emit_plant=True`` in Python) is given. A
``kinematics`` or ``dynamics-core`` header has no plant block unless asked.

Generate from Python
--------------------

.. code-block:: python

   from grid_rbd import example_urdf
   from URDFParser import URDFParser
   from grid_codegen import GRiDCodeGenerator

   robot = URDFParser().parse(example_urdf("iiwa14"))
   generator = GRiDCodeGenerator(robot)
   generator.gen_all_code(
       algorithm_list=["dynamics"],
       output_path="/tmp/iiwa_grid.cuh",
   )

.. _codegen-glass-options:

The header vendors the GLASS device-side linear algebra by default.

.. list-table:: GLASS options of ``gen_all_code``
   :header-rows: 1
   :widths: 34 66

   * - Option
     - Effect
   * - ``vendor_glass=False``
     - The header includes ``glass.cuh`` from your include path
       (``-I<GLASS root>``) and aliases ``grid::glass`` to ``::glass``. Use
       one GLASS per translation unit.
   * - ``glass_revision="<sha>"`` or ``GRID_GLASS_REVISION=<sha>``
     - Labels the GLASS revision when generating from a source archive with
       no ``.git``. The header then equals the one a git checkout produces.
       A live checkout that disagrees is an error.
       ``gen.glass_revision_source`` reports ``git``, ``git-verified``,
       ``supplied-unverified``, ``unknown`` or, for a distribution artifact,
       ``bundled``.

Every ``*_DYNAMIC_SHARED_MEM_BYTES<T[, TIER]>()`` sizer is ``constexpr``.

Use the generated code
----------------------

* From Python, ``grid_rbd.load_robot(...)`` generates, compiles and caches
  for you; see :doc:`../python/robot_handle`.
* From CUDA, include the header in your own translation unit (next
  section). The entry-point layers are on
  :doc:`../../api_reference/gridcodegen`, and allocation and cleanup on
  :doc:`library_safe_initialization`.

Include it in your kernel
-------------------------

The header is self-contained, so a kernel that includes it needs only
``nvcc``. Every algorithm has a ``_device`` routine that runs inside your
block on shared-memory operands:

.. code-block:: cuda

   #include "grid.cuh"   // generated: grid-generate robot.urdf -o grid.cuh

   template <typename T>
   __global__ void my_kernel(T *d_tau, const T *d_q, const T *d_qd, const T *d_qdd,
                             const grid::robotModel<T> *model, T gravity) {
       __shared__ T s_q[grid::NUM_JOINTS], s_qd[grid::NUM_JOINTS],
                    s_qdd[grid::NUM_JOINTS], s_tau[grid::NUM_JOINTS];
       for (int i = threadIdx.x; i < grid::NUM_JOINTS; i += blockDim.x) {
           s_q[i] = d_q[i]; s_qd[i] = d_qd[i]; s_qdd[i] = d_qdd[i];
       }
       __syncthreads();
       grid::inverse_dynamics_device<T>(s_tau, s_q, s_qd, s_qdd, model,
                                        /*d_f_ext=*/nullptr, gravity);
       __syncthreads();   // fuse your own math on s_tau here
       for (int i = threadIdx.x; i < grid::NUM_JOINTS; i += blockDim.x) d_tau[i] = s_tau[i];
   }
   // host: see "Initialising the header" below for the two init spellings;
   // auto *model = grid::init_robotModel<float>();
   // my_kernel<float><<<1, 128, grid::INVERSE_DYNAMICS_DEVICE_DYNAMIC_SHARED_MEM_BYTES<float>()>>>(...);

.. code-block:: shell

   nvcc -arch=sm_120 $(python -m grid_codegen.nvcc_flags) my_kernel.cu -o my_kernel   # pick your GPU's arch

``python -m grid_codegen.nvcc_flags`` (also ``grid-generate
--print-nvcc-flags``) prints the flag list GRiD compiles generated headers
with: ``-std=c++17 -O3 -ftz=true -prec-div=false -prec-sqrt=false
-fmad=true``. The Python wrapper, the CUDA equivalence tests and the examples
build with it, so a kernel compiled with this command uses the floating-point
settings the tests validate. ``-ftz``, ``-prec-div``, ``-prec-sqrt`` and
``-fmad`` change device-code floating point; ``-O`` affects host code only.
The environment variable ``GRID_NVCC_FP_FLAGS`` replaces the four
floating-point flags: ``ieee`` selects ``-ftz=false -prec-div=true
-prec-sqrt=true -fmad=true``, and a space-separated list sets individual
flags. Every compiled-binary cache key includes the resolved list.

Initialising the header: aggregate or per algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before the first launch, register the kernels' dynamic shared-memory
attributes and create the host streams. There are two forms:

.. code-block:: cuda

   // (a) aggregate — simplest. Registers EVERY kernel in the header, so the
   //     translation unit also compiles every one of them.
   cudaStream_t *streams = grid::init_grid<float>();

   // (b) per algorithm — register only what you launch; what the test
   //     runners and the grid_rbd bindings use.
   cudaStream_t *streams = grid::init_grid_streams<float>();
   gpuErrchk(grid::init_grid_kernel_attr_inverse_dynamics_checked<float>());
   // one init_grid_kernel_attr_<algo>_checked<T>() per algorithm you launch

A translation unit compiles every kernel whose address it takes, so compile
time and peak memory grow with the number of kernels registered, not the
number called. ``init_grid<T>()`` suits a header generated with a short
``--algorithm-list``. With a full header it makes a small ``.cu`` file take
minutes to compile; use ``init_grid_streams<T>()`` and one
``init_grid_kernel_attr_<algo>_checked<T>()`` per algorithm you launch
(search the header for ``init_grid_kernel_attr_``). The ``_checked`` form
returns ``cudaError_t`` and never exits. The full contract and the teardown
are on :doc:`library_safe_initialization`.

Compile time and footprint
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - To reduce
     - Do
   * - Kernels generated
     - Use ``--algorithm-list`` with a profile, and ``--no-mujoco-kernels``
       on a floating base, where the MuJoCo-convention twins roughly double
       a build.
   * - Kernels compiled
     - With a full header, register per algorithm.
   * - Shared memory
     - Choose a :doc:`resource tier <resource_tier_system>`. Only the tier
       you instantiate is compiled.

Cold-build times, memory and the warm path for the Python wrapper, which
compiles the same header, are on
:doc:`../getting_started/building_and_caching`.

``examples/cuda/`` holds the full version of this kernel, with the
``_device`` call and the ``_inner`` call with explicit workspace, and
``build_and_validate.sh``, which generates the header, builds, runs and
checks the output against the reference. The notebook
``examples/notebooks/08_inline_cuda.ipynb`` is the same walkthrough. Each
``_device`` routine's dynamic shared-memory requirement is
``grid::<ALGO>_DEVICE_DYNAMIC_SHARED_MEM_BYTES<T>()``.

.. list-table:: What a kernel that includes the header can rely on
   :header-rows: 1
   :widths: 40 60

   * - Page
     - Specifies
   * - :doc:`../../api_reference/model_coordinates`
     - coordinate ownership, joint and frame identifiers, the ``grid::model``
       accessors
   * - :doc:`../../api_reference/integration_conventions`
     - the native difference, step derivatives, the thread-local transform
       and difference primitives
   * - :doc:`workspace_composition`
     - the ``grid_plant`` workspace views that size and bind storage inside
       your kernel

Code that builds and reloads compiled artifacts through ``grid_rbd`` starts
from :ref:`prepared-artifacts`.
