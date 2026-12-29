Installation
============

New to GRiD? Follow :doc:`first_result`: it installs the package, checks it and
computes a first result. This page has the details and the other ways to
install.

GRiD is published on PyPI as ``grid-rbd`` for Linux x86-64 and CPython 3.10 to
3.13. The wheels need glibc 2.34 or newer (Ubuntu 22.04 and later). One
distribution holds the code generator, the ``grid-generate`` and
``grid-spherize`` command-line tools and the ``grid_rbd`` Python package with
its NumPy, JAX and PyTorch handles.

Install from PyPI
~~~~~~~~~~~~~~~~~

Install into a virtual environment. The system Python of Ubuntu 24.04 refuses
``pip install`` outside one (``error: externally-managed-environment``); if
``python3 -m venv`` is missing there, install the ``python3-venv`` package.

.. code-block:: shell

   python3 -m venv .venv
   . .venv/bin/activate
   python -m pip install grid-rbd

This is the base install. It requires NumPy, compiles no robot code and does
not touch a GPU. For the JAX or PyTorch handle, install
``"grid-rbd[jax]"``, ``"grid-rbd[torch]"`` or ``"grid-rbd[all]"``, and install
a CUDA build of that framework for your GPU yourself: the extras set only a
minimum framework version. Neither GRiD nor the extras install the NVIDIA
driver or the CUDA Toolkit.

On a platform without a matching wheel, pip builds the source distribution,
whose small Python extension needs a C++17 compiler.

GRiD is alpha software. A public interface may change between releases, always
with a `changelog <https://github.com/A2R-Lab/GRiD/blob/main/CHANGELOG.md>`_
entry and a migration step (:doc:`compatibility`).

Requirements
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Activity
     - Requirements
   * - Import ``grid_codegen`` or generate ``grid.cuh``
     - Python 3.10 or later. No GPU and no ``nvcc``.
   * - First ``register_robot``, ``load_robot`` or ``warm_robot`` of a robot
     - The CUDA Toolkit's ``nvcc`` on ``PATH`` (the toolkit that matches your
       driver), a host C++ compiler and an NVIDIA GPU. The compute capability
       is read from ``nvidia-smi`` unless you pass ``cuda_arch=``.
   * - Later loads and every numeric method
     - A GPU of the architecture the library was built for. ``get_robot`` needs
       no ``nvcc``. ``load_robot`` and ``register_robot`` compare the compiler
       with the one that built the library, so they need the same ``nvcc`` on
       ``PATH``, or they compile again.
   * - ``backend="jax"`` or ``backend="torch"``
     - The matching extra and a CUDA build of the framework for your GPU
       architecture. We run ``jax[cuda12]`` and a cu128 torch wheel on a CUDA
       13.2 toolkit; ``jax[cuda13]`` and other torch wheels are outside the
       x86-64 receipt. A missing framework or a CPU-only jax is reported at
       ``register_robot`` time.
   * - Equivalence tests, the Pinocchio oracle, the documentation
     - The developer install (:ref:`source-install-for-contributors`).

The primary test platform is Linux x86-64 (Ubuntu 24.04) with CUDA toolkit
13.2, driver |primary-driver| and |primary-gpu|. :doc:`compatibility` lists the
full environment. CUDA 12 toolkits are untested. Windows and macOS are not
supported. NVIDIA's `CUDA downloads page
<https://developer.nvidia.com/cuda-downloads>`_ has the toolkit installers.

The host compiler must accept C++17 (``g++ >= 7`` or ``clang++ >= 5``). With
the ``[torch]`` extra the per-robot library is compiled with the standard that
the installed torch's ATen headers demand, which is C++20 from torch 2.14 on.
That build needs an ``nvcc`` and a host compiler that accept C++20 (CUDA 12 or
later, ``g++ >= 10``). ``GRID_RBD_CXX_STD`` forces the standard. These are the
language requirements. Each CUDA toolkit also sets an upper limit on the
host compiler version. Check that range when selecting g++. We have tested
g++ 13.3 only. Other g++ versions and all clang++ versions are untested.

Header-only use
~~~~~~~~~~~~~~~

After installing the package, generate a header for the bundled iiwa14
on CPU. Run these commands in an empty directory. Neither the CUDA Toolkit
nor a checkout is needed for generation.

.. code-block:: shell

   urdf=$(python -c 'from grid_rbd import example_urdf; print(example_urdf("iiwa14"))')
   grid-generate "$urdf" --algorithm-list inverse_dynamics -o grid.cuh
   test -s grid.cuh

Include ``grid.cuh`` in your CUDA program. Compilation needs ``nvcc`` and
a supported host compiler. Choose the architecture for the target GPU.
The executable runs without Python.

``python -m grid_codegen.nvcc_flags`` (or ``grid-generate --print-nvcc-flags``)
prints the flags the Python package and the tests compile generated headers
with. :doc:`../cuda/codegen` explains them and has a minimal kernel and the
validated example under ``examples/cuda/``.

Containers
~~~~~~~~~~

GRiD publishes ``ghcr.io/a2r-lab/grid:<version>`` and ``:latest`` after each
release. The image is ``nvidia/cuda:13.2.0-devel-ubuntu24.04`` with
``grid-rbd`` pinned to the release, ``jax[cuda12]``, a cu128 torch wheel and
the generated iiwa14 header at ``/opt/grid/iiwa14/grid.cuh``. Run it with the
NVIDIA Container Toolkit:

.. parsed-literal::

   docker run --rm -it --gpus all -v grid-cache:/var/cache/grid-rbd ghcr.io/a2r-lab/grid:\ |release|

The image's cache holds one compiled robot library: iiwa14 for sm_86, sm_89,
sm_90 and sm_120, compiled with the sm_120 launch configuration. For every
other robot, and for iiwa14 on another GPU, the first ``load_robot`` or
``register_robot`` in a container compiles for the host GPU and caches under
``GRID_RBD_CACHE_DIR`` (``/var/cache/grid-rbd``). Mount that directory as a
named volume, as above, to keep the cache across containers; Docker seeds an
empty named volume with the image's cache. The header-only path needs no
generation step:
``nvcc -arch=sm_90 $(python -m grid_codegen.nvcc_flags) -I /opt/grid/iiwa14 my_kernel.cu``
builds against the header in the image.

The image is built in CI without a GPU and no receipt exercises it. It was last
checked on an RTX 5090 at version 0.7.0. The other embedded GPU architectures
are not validated.

To build the image yourself, run this from the repository root.
``GRID_RBD_VERSION`` selects the PyPI version and ``GRID_ARCHS`` the compute
capabilities of the precompiled iiwa14 library.

.. parsed-literal::

   docker build -f install/docker/Dockerfile --build-arg GRID_RBD_VERSION=\ |release| -t grid:\ |release| .

For your own image, start from a CUDA ``-devel`` base that matches your toolkit
and target compute capability: ``nvcc`` and the CUDA headers must be in the
image, and the GPU driver comes from the host. Robot code is compiled at
``register_robot`` time, so run ``grid_rbd.precompile`` in the image build
(:doc:`building_and_caching`) if production must never compile. This recipe is
a starting point and is not tested in CI.

.. code-block:: dockerfile

   FROM nvidia/cuda:13.2.0-devel-ubuntu24.04
   RUN apt-get update && apt-get install -y --no-install-recommends \
           python3 python3-venv python3-pip g++ \
       && rm -rf /var/lib/apt/lists/*
   RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install grid-rbd
   ENV PATH="/opt/venv/bin:${PATH}"
   CMD ["bash"]

.. code-block:: shell

   docker build -t grid:dev .
   docker run --rm -it --gpus all grid:dev

Conda and uv
~~~~~~~~~~~~

``install/environment.yml`` creates a conda environment named ``grid`` with
Python 3.12, ``grid-rbd[jax,torch]`` pinned to the release, ``jax[cuda12]``
and a cu128 torch wheel. The CUDA Toolkit and the NVIDIA driver come from the
system.

.. code-block:: shell

   conda env create -f install/environment.yml
   conda activate grid

With `uv <https://docs.astral.sh/uv/>`_, the ``jax[cuda12]`` extra and the
torch index select the CUDA builds of the frameworks:

.. code-block:: shell

   uv venv .venv --python 3.12
   uv pip install --python .venv/bin/python "grid-rbd[jax,torch]" "jax[cuda12]"
   uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128

Neither recipe is exercised on our test machine.

Bundled provenance
~~~~~~~~~~~~~~~~~~

Wheels and source distributions bundle the URDFParser and RBDReference Python
sources at GRiD's exact submodule commits, the GLASS headers and the launch
profiles. They do not resolve newer peer versions during installation. Inspect
the commit IDs and hashes with::

   from grid_codegen.resources import bundled_provenance
   print(bundled_provenance())

Third-party licenses are under ``grid_codegen/_data/licenses``. The wheel
includes iiwa14 and go2 through ``grid_rbd.example_urdf()``. The rest of
the checkout's robot collection and the optional foam checkout are separate.
For your own model, supply its URDF and the meshes it references.

.. _upgrading-from-0-7-7:

Upgrading from 0.7.7
~~~~~~~~~~~~~~~~~~~~

Rebuild every robot and every prepared artifact once. One rebuild covers all
the changes below. 0.7.8 refuses a library
compiled by 0.7.7 or earlier: ``get_robot`` raises ``StaleRobotError`` and
``load_artifact`` raises ``ArtifactIncompatibleError`` before anything is
loaded, and ``register_robot`` rebuilds. Nothing in the store is deleted.
:ref:`troubleshooting-rebuild` gives the calls, and what to do on a machine
without a compiler or with a store that an older release still uses.

Regenerate every standalone ``grid.cuh`` and recompile the code that includes
it. In C++, a host wrapper now takes ``MUJOCO_OUTPUT`` between ``KIND`` and
``RESOURCE_TIER`` on every robot. A call that passes a tier to a wrapper that
had no flag before, which is every wrapper of a fixed base, adds ``false``
before the tier:

.. code-block:: cuda

   // 0.7.7, fixed base
   grid::inverse_dynamics_gradient<float, true, false, grid::GRID_DATA_ALL, grid::TIER_LITE>(d, m, nullptr, g, N, blocks, threads, streams);
   // 0.7.8, every robot
   grid::inverse_dynamics_gradient<float, true, false, grid::GRID_DATA_ALL, false, grid::TIER_LITE>(d, m, nullptr, g, N, blocks, threads, streams);

The old spelling does not compile. :ref:`host-wrapper-template-arguments` lists
the wrappers concerned and what the flag does on each kind of robot.

Check your code for these changes. The first three rows give no error if you miss
them.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - If you use
     - Do this
   * - ``tool_fext`` or ``contact_fext`` with ``output_convention="mujoco"``
     - They now read ``qpos`` and return ``xfrc_applied`` rows, the default layout
       of ``f_ext=``. Delete the ``wrench_convention="grid_link_origin"`` or the
       ``link_wrench_to_xfrc(...)`` that went with these rows
       (:ref:`mujoco-tool-and-contact-rows`).
   * - ``fk_batched``, ``forward_dynamics_parameter_gradient`` or a
       ``*_wrt_params`` method with ``output_convention="mujoco"`` on a floating
       base
     - They ignored the convention and now follow it. Pass MuJoCo coordinates and
       delete your own conversions.
   * - ``runtime_joint_dynamics=True`` without ``use_joint_dynamics=True``
     - The table starts at zero and ``joint_damping`` reports zero. Values that you
       set now act on every velocity slot; before, some or all were ignored.
   * - PyTorch operations composed on the host
     - Results now use the handle dtype on the first tensor's device. Recheck
       any stored results that used integer or lower-precision inputs.
       Recheck gradients if ``point``, ``dt`` or ``gravity`` required a gradient.
       Earlier calls could silently omit their contribution. Pass these
       inputs as constants.
   * - A compiled JAX function after the last owner closes or the arena resets
     - Trace a new function over the current handle.
   * - Captured PyTorch graphs
     - Match the shape, dtype and device of every input. Clone views or
       reordered capture buffers before passing them to the graph.
   * - A shared world load
     - Supply a control row for each state, even when the load is shared.
   * - A float64 JAX handle
     - Keep x64 enabled from registration or loading through the last call.
       For speed, use float32
       and allow for rounding that can accumulate across steps. Float64
       can reduce that error at a performance cost.
   * - ``target_jid=-1``
     - Pass ``None`` for the default end effector. Ids outside the robot raise
       ``ValueError``.
   * - A second PyTorch or JAX differentiation through a GRiD method
     - It raises where the result would be wrong
       (:doc:`../python/differentiation`).
   * - A URDF that is refused with ``URDFParseError``
     - Repair the file. If the robot loaded before, compare its joints with what
       you expect (:doc:`../../api_reference/urdf`).
   * - ``except AttributeError`` around a call on a closed handle
     - Catch ``RuntimeError``.

Stack PyTorch tensors carrying gradients with ``torch.stack`` before
passing a world load. Passing a list of such tensors now raises
``NotImplementedError``. For float64 JAX handles, enable x64 and keep
it enabled. The handle raises if x64 is off.

Recompute results that came from these calls in 0.7.7 or earlier:

* Both sides of any overlapping NumPy calls involving
  ``forward_dynamics_armature_gradient`` on a shared robot in 0.7.1
  through 0.7.7. Even ordinary ``forward_dynamics`` could return a
  different thread's result. Also recompute world-load gradients taken
  during a model update.
* Compiled JAX calls after the last handle closed. These could silently
  use the original model instead of your updated parameters.

* Floating ``g1`` and ``h2_plus`` MuJoCo inverse dynamics gradients,
  including automatic differentiation of inverse dynamics. The problem
  can also affect other robots that place this scratch in workspace.
* MuJoCo ``frame_velocity_gradient`` and ``frame_acceleration_gradient``
  on floating bases in 0.7.1 through 0.7.7.
* ``contact_fext`` and ``tool_fext`` when there were fewer workspace slots
  than states. Later states could retain old forces.
* On ``g1``, the plant step Hessian from 2,783 states, regressor gradient
  from 2,922, force gradient from 9,741 and second derivatives from 12,523.
  An address calculation could overflow.
* ``fk_batched`` after an invalid launch, including requests above 1,024
  threads. It could return the previous poses.
* The value of ``joint_velocity_barrier``, on every robot and handle. It was
  computed from the wrong entries. Its gradient and Hessian, the other barriers
  and the composed tracking costs were right.
* Dynamics and their gradients if you set damping or friction with
  ``runtime_joint_dynamics=True`` on a slot whose URDF value was zero,
  or on any slot with ``use_joint_dynamics=False``. Earlier builds ignored
  those settings.
* Any result of a robot whose URDF is now refused and that had fewer joints.
* The six methods in the first two rows of the table, and second derivatives taken
  by differentiating a PyTorch or JAX gradient again.
* ``plant_step`` on floating ``g1`` in float64, on ``h1_2`` in float64 and on
  ``h2_plus`` in float32; ``com_cost`` on ``h1_2`` in float64 and on ``h2_plus``
  in float32; ``ee_pos_cost`` on ``h2_plus`` in float64. The kernels wrote past
  the shared memory they had reserved. The same holds in a build with
  ``runtime_transform=True`` for ``osc_inertia`` on every robot, and for
  ``idsva_so`` and ``fdsva_so`` when scratch moves into workspace,
  including on ``h2_plus``. With this option on fixed ``go2`` in float64,
  ``idsva_so`` also wrote past an internal buffer.
* ``integrator_gradient`` and ``integrator_with_gradient`` when scratch was
  in workspace and there were fewer slots than states. This includes the
  shared tier on floating ``go2`` in float64. Low device memory or an
  explicit slot limit can cause this condition.

An out-of-bounds write could affect later calls without an error. Restart
the process after rebuilding and recompute those results too. A device
may refuse a corrected reservation (:ref:`known-limits`).

.. _upgrading-from-0-7-6:

Upgrading from 0.7.6
~~~~~~~~~~~~~~~~~~~~

Rebuild every robot, including fixed arms, to pick up the small-rotation
correction. Allow time for a full compile. Keep your original URDF and
generation options. :ref:`troubleshooting-rebuild` gives the call for named
robots, prepared artifacts, standalone headers and machines without a compiler.

Standalone MuJoCo conversions now require the model descriptor. Use the
descriptor for the robot that produced each state. For example, replace
the following 0.7.6 calls for a fixed arm and a floating robot::

   from grid_rbd import conventions as c

   arm_v_mj = c.v_to_mujoco(arm_q, arm_v, floating_base=False)
   base_q_mj = c.q_to_mujoco(base_q, floating_base=True)
   base_v_mj = c.v_to_mujoco(base_q, base_v)

With 0.7.7, use the corresponding handles::

   arm_v_mj = c.v_to_mujoco(arm_q, arm_v, descriptor=arm.model_descriptor)
   d = floating.model_descriptor
   base_q_mj = c.q_to_mujoco(base_q, descriptor=d)
   base_v_mj = c.v_to_mujoco(base_q, base_v, descriptor=d)

Both directions of configuration and velocity conversion use ``descriptor=``.
The new acceleration converters take GRiD configuration and velocity in
both directions, so they can account for rotation of the base::

   a_mj = c.a_to_mujoco(base_q, base_v, base_a, descriptor=d)
   base_a = c.a_from_mujoco(base_q, base_v, a_mj, descriptor=d)

See :doc:`../python/coordinate_conventions` for the frame conventions. If you
are upgrading from 0.7.5 or earlier, also follow :doc:`migrating_to_0_7_6`.

Source install for contributors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The checkout install, the ``dev`` branch and the developer install script are
described under :ref:`source-install-for-contributors`.
