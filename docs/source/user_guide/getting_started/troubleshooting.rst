Troubleshooting
===============

Find the message you see, or go to the section for the step that failed. The
messages are quoted from the start and shortened. Three commands answer the
first questions about an installation:

.. code-block:: shell

   python -c "import grid_rbd; print(grid_rbd.__version__, grid_rbd.default_cache_dir())"
   nvcc --version
   nvidia-smi

Installation and the first build
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Message
     - Cause and remedy
   * - ``error: externally-managed-environment``
     - The system Python refuses ``pip install``. Create a virtual environment
       first (:doc:`installation`).
   * - ``nvcc not found on PATH``
     - Install the CUDA Toolkit, or add its ``bin`` directory, usually
       ``/usr/local/cuda/bin``, to ``PATH``. The GPU driver does not
       include ``nvcc``.
   * - ``Could not detect the GPU compute capability``
     - ``nvidia-smi`` is missing or reports no GPU. To build for another
       machine, pass its architecture, for example ``cuda_arch=120`` for
       sm_120.
   * - ``GPU architecture mismatch`` with ``sm_0`` (rc=13)
     - CUDA could not identify a GPU. Check ``CUDA_VISIBLE_DEVICES`` and
       ``nvidia-smi`` in the same environment before rebuilding. For a real
       architecture mismatch, build for the device named in the message.
   * - ``Unsupported gpu architecture`` or ``unsupported GNU version``
     - Choose a CUDA toolkit that supports the GPU and a host compiler in
       the range supported by that toolkit (:doc:`installation`).
   * - ``No space left on device`` or ``PermissionError`` in a build cache
     - Check free space and permissions in the temporary directory and
       cache. Set ``GRID_RBD_CACHE_DIR`` to a writable directory if needed.
       After freeing space, retry normally to reuse cached object files.
       For a read-only deployment, load a registered robot with
       ``get_robot`` and keep its files readable by the user running it.
   * - A damaged robot cache list (``manifest.json``)
     - Restore the list from a backup. If none is available, set the
       damaged file aside and register the robots again. Registration can
       reuse compatible compiled entries still in the store.
   * - A PyTorch kernel received a CPU tensor
     - Move all tensor operands to the robot's CUDA device. Use the
       robot's dtype for floating-point inputs. Moving only the first
       tensor can leave other inputs on the CPU.
   * - ``The CUDA compiler failed (nvcc exit N) while building the ... part``
     - The compiler output follows in the same exception. If a compiler process
       was killed, the machine ran out of memory: set
       ``GRID_RBD_BUILD_JOBS=1``, or request fewer algorithms with
       ``algorithm_list=``. If the error names a C++ standard or the host
       compiler, see the requirements on :doc:`installation`. A failed build
       removes its temporary ``robot.build.log``. Keep the exception text.
   * - ``no FFI-autotuned thread config for ...``
     - A warning, not an error. There is no tuned thread count for this robot,
       so GRiD uses a default. The results are the same
       (:doc:`../performance/tuning`).
   * - ``URDFParseError``
     - The URDF is damaged or its links do not form one tree. The message gives
       the line and column, or names the joint or link
       (:doc:`../../api_reference/urdf`).
   * - ``Unknown GRiD algorithm selection: ...``
     - ``algorithm_list`` takes the method names of the handle, for example
       ``inverse_dynamics``.
   * - ``ee_joint_names entry '...' is neither a joint nor a fixed joint of
       this URDF``, or ``cost frame '...' is neither a joint nor a fixed joint
       of this URDF``
     - A name in ``ee_joint_names`` or in ``cost_frames`` is not a joint of the
       URDF. End effectors are named by joint, not by link.
   * - ``grid_rbd.jax requires JAX`` or ``grid_rbd.torch requires PyTorch``
     - Install the extra and a CUDA build of the framework
       (:doc:`installation`).
   * - ``This robot's compiled library has no JAX surface`` or ``... no PyTorch
       surface``
     - The robot was compiled before the framework was installed. Register it
       again with ``force_rebuild=True``.
   * - ``no kernel image is available`` in a PyTorch backward pass
     - The PyTorch wheel has no kernels for your GPU. GRiD's own library is not
       the cause (:doc:`../python/jax_and_pytorch`).

A first build takes minutes and prints one notice when it starts and one when it
ends. The first notice gives the path of a ``robot.build.log`` that receives a
line for each part as it finishes. Later calls with the same inputs load the
stored library.
:ref:`Build times <robot-build-costs>` lists what we measured.

.. _troubleshooting-rebuild:

After an upgrade
----------------

``pip install --upgrade`` replaces the generator and the Python package. It does
not touch the robots already compiled. Each compiled library records the GRiD
numerics it was generated with, its GPU architecture and the JAX and PyTorch
builds it was compiled against. GRiD compares that record before it loads the
library, and refuses a library that does not match.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Exception
     - What to do
   * - ``StaleRobotError`` from ``get_robot``
     - Call ``register_robot`` or ``precompile`` with the original URDF and
       options. ``precompile`` takes build options such as ``algorithm_list``
       inside ``tiers=[{...}]``. ``get_robot(name, urdf_path=...)`` does not
       rebuild a name that already exists.
   * - ``RobotNotRegisteredError`` from ``get_robot``
     - The name is not in this cache. Check ``grid_rbd.list_registered()`` and
       whether ``GRID_RBD_CACHE_DIR`` or ``cache_dir=`` differs from the
       process that built it.
   * - ``ArtifactIncompatibleError`` from ``load_artifact``
     - Rebuild the artifact with ``build_artifact`` from its original sources.

``load_robot`` and ``register_robot`` read the URDF, so they rebuild on their
own when it is needed. Then:

* Regenerate every standalone ``grid.cuh`` and recompile the code that includes
  it. Nothing checks a header that you compiled yourself.
* Restart processes that loaded the old library. A running process keeps it.
* On a machine without a compiler, build the cache on another machine with the
  same GPU architecture and copy the whole directory.
* The old entries stay in the store. ``python -m grid_rbd.gc_cache`` lists those
  that no name uses, and ``--execute`` deletes them.

``build_plan`` shows whether a call would rebuild and why
(:ref:`build-inspection-build-plan`). For the changes you must make in your own
code, see :ref:`upgrading-from-0-7-7`, :ref:`upgrading-from-0-7-6` and
:doc:`migrating_to_0_7_6`.

.. _troubleshooting-gpu-memory:

Out of GPU memory
-----------------

A handle allocates its device memory on the first call, in one arena.
``plant_step_hessian`` alone allocates more, on its own first call.

* Inputs and outputs are sized for ``max_batch_size`` states, 256 by default,
  whatever batch you then pass. The algorithms in the build determine which
  output buffers exist.
* Scratch that does not fit in shared memory is in the workspace. It is divided
  into slots, and each running block uses one.

When the workspace for a full batch does not fit, GRiD reduces the number of
slots until it does: the NumPy handle fits them to 90 percent of the free
memory, and the JAX and PyTorch handles ask the framework for a smaller
allocation. With fewer slots than states, GRiD launches one block per slot and
each block computes several states in turn. All states are computed and the
results are the same. Fewer states run at the same time.

``handle.device_profile`` reports the result: ``arena_bytes``,
``workspace_slots``, ``max_batch`` and the free memory at the start.

The call fails if the arena does not fit even with one slot. The NumPy handle
then raises ``CUDA error 2 = cudaErrorMemoryAllocation: a device memory
allocation failed``, and the line
``grid_rbd context create: ... failed: out of memory`` on the standard error
output names the buffer. After you free memory, the same handle works.

The same error without that line comes from a kernel launch: see
:ref:`the table below <troubleshooting-calls-and-launches>`. The steps here
free memory for a launch, but they do not reduce what the launch itself
reserves. To use less memory, in order of effort:

#. Close handles and contexts that you no longer need, and look for other
   processes in ``nvidia-smi``. JAX reserves most of the GPU when it starts. Its
   own handle takes its memory from that reservation, but a NumPy handle in the
   same process cannot. Set ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` before
   importing JAX in that case.
#. Request fewer slots with ``handle.context(workspace_slots=N)``, or
   ``GRID_WORKSPACE_TIMESTEP_SLOTS=N`` for the whole process. Neither needs a
   rebuild. This leaves memory for other users of the GPU. It does not shrink
   the inputs and outputs, so it does not help when one slot already fails.
#. Build with a smaller ``max_batch_size``, and call the handle on parts of the
   batch.
#. Build only what you call, with ``algorithm_list=``. The outputs of
   ``idsva_so`` and ``fdsva_so`` grow with the cube of ``nv``.

:doc:`../python/runtime_contexts` has the rules for several contexts, and
:ref:`gpu-memory-and-the-framework-allocator-pool` those of the framework pool.

.. _troubleshooting-calls-and-launches:

Calls and launches
------------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Message
     - Cause and remedy
   * - ``batch=N > max_batch=M``, or ``batch N > compiled-in max_batch M`` on
       PyTorch
     - Pass at most ``max_batch_size`` states per call, or register again with a
       larger value. It is a build option.
   * - ``... not built into this robot .so``
     - The robot was built with an ``algorithm_list`` that leaves the method
       out, or the method does not exist for this kind of robot
       (:doc:`../../api_reference/cuda_support_status`). Add it to
       ``algorithm_list`` and register again.
   * - ``... must be (batch, nv=N)``
     - ``qd``, ``qdd`` and ``u`` have ``handle.nv`` columns, not ``handle.nq``
       (:doc:`../python/coordinate_conventions`).
   * - ``CUDA error ... at kernel LAUNCH`` from NumPy, or ``<kernel> launch
       failed: ...`` on JAX and PyTorch
     - The GPU refused the launch and nothing was computed. NumPy says this for
       a launch that the library makes itself and for error 701, and
       ``at context creation, kernel launch or sync`` for the other errors of a
       launch inside a generated host function. The handles already
       limit the thread count to what the kernel accepts, so look at the
       shared memory and at the free device memory: see the next two rows.
       ``set_threads_per_block(n)`` lowers the thread count of every kernel of
       a handle; it changes neither of the two.
   * - ``GRID shared-memory request for ... is N bytes, but this device supports
       M bytes per block`` on the standard error output; NumPy raises
       ``cudaErrorInvalidConfiguration``
     - The kernel needs N bytes of shared memory per block and the GPU allows
       M. N is a constant of the kernel's resource tier and of the precision,
       fixed when the robot is built: no thread count changes it. A tier that
       keeps less in shared memory, ``TIER_LITE`` or ``TIER_MINIMAL``
       (:doc:`../cuda/resource_tier_system`), lowers N for some kernels; the
       launch table sets the tier at build time
       (:doc:`../performance/tuning`). Where every tier asks for more than M,
       the algorithm does not fit this GPU at this precision.
       ``plant_step_gradient`` has no tiers: call ``integrator_gradient``,
       which returns the same matrices from a kernel that has them.
   * - ``cudaErrorMemoryAllocation`` with ``GPUassert: out of memory`` on the
       standard error output and no ``grid_rbd context create:`` line
     - A kernel launch found too little free device memory, usually for the
       thread stacks of the kernel. The driver sizes them for every thread
       the GPU can run, not for the block, so ``set_threads_per_block(n)``
       does not help. Free device memory
       (:ref:`troubleshooting-gpu-memory`, step 1) and call again.
   * - ``a device scratch allocation failed`` from ``plant_step_hessian``
     - Its buffers are sized by ``max_batch_size``, whatever batch you pass, and
       do not fit in the free memory. Register the robot again with a smaller
       ``max_batch_size``. The first buffer stays allocated until the context
       closes (:ref:`known-limits`).
   * - ``GRID ... takes a grid of blocks in x and y, got ...: z must be 1``
     - In C++, launch ``dim3(num_timesteps, 1, 1)`` blocks. GRiD reduces a grid
       that has more blocks than states or slots.
   * - ``GRID ... times one state in one block``
     - A ``*_single_timing`` function takes ``dim3(1, 1, 1)`` blocks. Use the
       function without that suffix for a batch.
   * - ``Cannot use a closed robot handle``
     - The handle was closed with ``close()`` or at the end of a ``with`` block.
       Load the robot again or create a new context
       (:doc:`../python/runtime_contexts`).
   * - ``model mutated between forward and backward``
     - Inertias, transforms, joint dynamics or a tool changed after the forward
       pass. Run the forward pass again.
   * - ``graph replay refused``
     - The model changed after ``capture``. Capture again.

When you launch a GRiD kernel yourself, pass
``<ALGO>_DYNAMIC_SHARED_MEM_BYTES<T>()`` as the third launch argument, call
``init_grid`` once before the first launch, and keep the block within
``maxThreadsPerBlock`` of ``cudaFuncGetAttributes``. Check ``cudaGetLastError()``
immediately after launch and check synchronization separately. A successful
synchronization does not rule out an earlier launch failure. Discard the result
if either check fails. With ``GRID_GPUERRCHK_NO_EXIT``, call
``grid_consume_last_error()`` on the same host thread after each
generated wrapper call, before reading its output. The first unread error
stays recorded, even if a later call succeeds. A successful call still
writes its result. A new launch or synchronization failure stops that
call before it copies results back to the host.

Accumulation
------------

No Python method adds to an earlier result. An external force ``f_ext`` applies
to the call that received it. PyTorch itself adds to ``.grad`` on every
``backward()``: clear it between steps, as for any other operator.

In C++, the cost functions of ``grid_plant`` have a template parameter
``ACCUMULATE``, ``false`` by default. With ``false`` the function overwrites its
output. With ``true`` it adds to it. The joint barrier functions have no such
parameter and always add:

.. code-block:: cuda

   grid_plant::quadratic_state_cost<T>(s_cost, s_x, s_x_des, s_Q, s_scratch);        // cost  = state term
   __syncthreads();
   grid_plant::quadratic_input_cost<T, true>(s_cost, s_u, s_u_des, s_R, s_scratch);  // cost += input term
   __syncthreads();
   grid_plant::joint_position_barrier<T>(s_cost, s_x, s_lower, s_upper, mu, s_scratch);  // cost += barrier
   __syncthreads();

The calls share ``s_cost`` and ``s_scratch``, so synchronize the block between
them. If the first term adds as well, set the buffer to zero before it. A
gradient or Hessian must already be in the convention that you request: do not
add a term with ``MUJOCO_OUTPUT=true`` to a buffer in Pinocchio coordinates.
:doc:`../algorithms/integrators_and_plant` states what each cost adds and how the
eigenvalue floor of the end-effector Hessian acts on a sum.

How long buffers live
---------------------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Buffer
     - Valid until
   * - Arrays returned by a handle
     - They are yours. A later call does not change them.
   * - An ``out=`` array, and the blocks returned with it
     - The next call that receives the same array. The blocks are views of it.
   * - ``static_out`` of a captured PyTorch graph
     - The next replay. Clone it to keep a value.
   * - ``hd_data->d_*`` and ``h_*`` outputs in C++
     - The next call that writes the same member. ``d_c`` is shared by
       ``inverse_dynamics``, ``nonlinear_effects`` and
       ``generalized_gravity``, and ``d_qdd`` by ``forward_dynamics`` and
       ``aba``.
   * - ``hd_data->d_workspace``
     - The end of the launch. A block reuses its slot for each state, so the
       contents afterwards have no meaning.
   * - ``s_*`` arrays inside a kernel
     - The next state that the block computes.
   * - The arena of a context
     - ``close()``, or the end of the last handle that uses it.

Two launches that run at the same time on one ``gridData`` or one context share
the scratch and the outputs. Give each pipeline its own context
(:doc:`../python/runtime_contexts`), or its own ``gridData`` in C++.
