Adding an algorithm
===================

This page is the procedure for adding a rigid body dynamics algorithm to
GRiD, with ``fdsva_so`` (second-order forward dynamics) as the worked
example. The rules it applies are on :doc:`design_principles`, the emission
layers on :doc:`codegen_architecture`, and the tiers on
:doc:`../user_guide/cuda/resource_tier_system`.

Generator functions
-------------------

Every algorithm ``X`` ships as one Python file at
``grid_codegen/algorithms/_X.py`` exposing a set of ``gen_*``
emitter functions. The functions are:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Generator function
     - Emits / returns
   * - ``gen_X_inner_temp_mem_size``
     - Python int: number of ``T`` scratch slots needed by the
       single-step computational core (``_inner``). Read by every
       caller that sizes scratch arenas.
   * - ``gen_X_inner_function_call``
     - A string-emitting helper that callers (other algorithms,
       composing kernels) use to invoke ``X_inner`` with the right
       argument list. Hides the helper-pointer plumbing.
   * - ``gen_X_inner``
     - Emits the placement-free C++ ``__device__ X_inner(...)``. This is
       the math. Inputs are already in shared memory; takes ``s_temp``
       (already placed by the caller). Templated on placement flags
       (``SCRATCH_IN_SMEM`` and any surgical sub-flags).
   * - ``gen_X_device``
     - Emits the canonical ``__device__ X_device(...)``. Caller-supplied
       buffers + the placement flags. Owns scratch placement via the
       top-of-body ``if constexpr (!SCRATCH_IN_SMEM) { s_temp = d_workspace; }``
       repoint. Calls any sub-step ``_inner`` helpers; for composing
       algorithms also calls other algorithms' ``_inner``.
   * - ``gen_X_kernel``
     - Emits ``__global__ X_kernel(...)``. Allocates ``__shared__`` smem
       from the per-tier ``X_DYNAMIC_SHARED_MEM_BYTES<T, TIER>()``
       macro, runs a grid-stride loop over timesteps, loads inputs,
       calls ``X_device``, saves outputs.
   * - ``gen_X_host``
     - Emits the host launcher ``__host__ X(...)``: wraps ``X_kernel``
       with H2D/D2H copies for inputs and outputs.
   * - ``gen_X``
     - Runs all of the above generators in the right order. The
       top-level driver ``GRiDCodeGenerator.gen_all_code`` calls this
       for every registered algorithm.

Each algorithm also adds one ``AlgoDescriptor`` row to ``algo_registry.py``
and, if it has a Python binding, one ``AbiSpec`` row to
``grid_codegen/abi_specs.py``, followed by a regeneration of the wrapper's
generated regions (``.venv/bin/python -m grid_codegen.wrapper_body_gen``).
Do not edit inside the ``BEGIN/END GENERATED`` markers; the ``--check`` gate
in ``test/test_wrapper_generated_block.py`` fails CI on such edits. The
arena and tier arithmetic is in ``grid_codegen/_constants_arena.py``. Both
tables are described on :doc:`codegen_architecture`.

Step-by-step recipe (worked example: ``fdsva_so``)
--------------------------------------------------

#. Pick the canonical references.

   The Python reference for the algorithm should already live in our
   ``RBDReference`` submodule (or get added there first; see the
   ``RBDReference`` README). For ``fdsva_so`` that is
   ``RBDReference.fdsva_so(...)`` returning ``(d2qdd_dqdq, d2qdd_dvdq,
   d2qdd_dvdv, d2qdd_dudq)``. The CUDA equivalence test compares the
   generated GPU output against this reference numerically.

#. Lay out the inner's scratch budget.

   Decide which intermediate values are needed and how big each is. For
   ``fdsva_so``, the rank-3 contraction sub-step needs a ``4·nv³``
   working buffer. Write the size-getter:

   .. code:: python

      def gen_fdsva_so_contract_temp_mem_size(self):
          return 4 * self.robot.get_num_vel() ** 3

   The orchestrator (``fdsva_so_device``) also embeds ``minv``
   and ``forward_dynamics`` and the IDSVA-SO sub-algorithms. Sum their
   smem footprints (or take the ``max`` for arenas that get reused
   across phases) to size the outer scratch arena.

#. Write the inner.

   ``gen_fdsva_so_contract`` (the rank-3 contraction sub-step) emits a
   block-cooperative loop over the ``nv²`` output positions, using
   ``glass::gemv`` / ``dot_prod`` via the ``grid_linalg_*`` wrappers and
   the codegen's parallel-loop helper:

   .. code:: python

      def gen_fdsva_so_contract(self):
          n = self.robot.get_num_vel()
          # ... function signature emit ...
          self.gen_add_code_line(
              "template <typename T, bool SCRATCH_IN_SMEM = true>"
          )
          self.gen_add_code_line("__device__")
          self.gen_add_code_line(func_def, True)

          # Inner-owns-placement: the FIRST line of the body.
          self.gen_add_code_line(
              "if constexpr (!SCRATCH_IN_SMEM) { s_temp = d_workspace; }"
              " else { (void)d_workspace; }"
          )
          # ... emit the actual loop using gen_add_parallel_loop /
          # grid_linalg_gemv / dot_prod / etc.
          self.gen_add_end_function()

   The conventions:

   - Inputs that already live in shared memory keep the ``s_`` prefix.
   - Globals that get spilled use the ``d_`` prefix.
   - Templated on ``SCRATCH_IN_SMEM = true`` by default so small
     robots' tiers are byte-identical; the first body line is the
     ``if constexpr`` repoint.
   - Use the existing block-cooperative GLASS primitives
     (``glass::gemv``, ``glass::gemm``, ``glass::trsm``) rather than
     hand-written loops. The codegen helpers (``grid_linalg_gemm`` etc.) wrap
     them with a consistent signature.

#. Write the orchestrator (``gen_X_device``).

   For a composing algorithm like ``fdsva_so`` that builds on
   ``minv``, ``forward_dynamics``, and the IDSVA-SO sub-inners,
   the device wrapper does one ``XImats`` load and then calls each
   sub-algorithm's placement-free ``_inner`` with the same ``s_temp``:

   .. code:: python

      # In gen_fdsva_so_device:
      self.gen_add_code_line(
          "if constexpr (!SCRATCH_IN_SMEM) { s_temp = d_workspace; }"
          " else { (void)d_workspace; }"
      )
      self.gen_load_update_XImats_helpers_function_call()
      self.gen_minv_inner_function_call(f_in_smem_expr="true")
      self.gen_add_code_line(
          "forward_dynamics_inner<T, true>(s_qdd, s_q, s_qd, s_u, "
          + self.gen_insert_helpers_function_call()
          + "s_temp, nullptr, gravity);"
      )
      # ... IDSVA-SO sub-inners ...
      self.gen_fdsva_so_contract_function_call()

   The ``XImats`` load is paid once here and shared by every sub-inner.

#. Write the kernel (``gen_X_kernel``).

   The kernel is mechanical: allocate ``__shared__`` smem from the
   per-tier ``*_DYNAMIC_SHARED_MEM_BYTES`` macro, run a grid-stride
   loop over timesteps, load inputs to smem, call ``X_device``, store
   outputs:

   .. code:: cuda

      template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER, bool MUJOCO_OUTPUT = false>
      __global__ void fdsva_so_kernel(/*...*/) {
          extern __shared__ unsigned char s_arena[];   // FDSVA_SO_DYNAMIC_SHARED_MEM_BYTES<T, RESOURCE_TIER>() bytes
          // ... carve s_inputs, s_outputs and s_temp out of s_arena ...
          for (int k = blockIdx.x; k < NUM_TIMESTEPS; k += gridDim.x) {
              // ... load inputs ...
              fdsva_so_device<T, ...>(/* placement flags chosen per RESOURCE_TIER */);
              // ... save outputs ...
          }
      }

   The kernel never repoints ``s_temp`` itself; the device owns
   that. The kernel's only job is to size the arena, load/save IO, and
   pass the per-tier placement flags as template arguments.

   A kernel that the bindings launch with ``<T, TIER, MUJOCO_OUTPUT>`` keeps
   that template line on every robot, also on a fixed base where no MuJoCo
   body is generated. Only the body is conditional. A robot-dependent
   template line breaks the binding build for the robots that lack the
   parameter.

#. Register the tier picks.

   Tell ``GRiDCodeGenerator.py`` how to choose a spill rung per tier
   for this robot:

   .. code:: python

      # Inside _constants_arena.py, in the per-robot tier table build:
      fdsva_so_inner_idsva_so_temp_count = ...   # sub-algorithm scratch
      fdsva_so_contract_temp_count = self.gen_fdsva_so_contract_temp_mem_size()

      # 3-way selection: SHARED / LITE / MINIMAL → choose a rung (0..N-1).
      rung_arenas = [...]   # list of (rung_name, bytes_needed, flag_tuple)
      self.fdsva_so_spill_tier_3way = self.select_shared_tier_3way(*rung_arenas)

   ``select_shared_tier_3way`` picks the lowest-byte rung that fits the
   per-tier target. ``SHARED`` falls through to the most-spilled rung if
   nothing fits, so big robots spill at ``SHARED`` too.

#. Add the host wrapper and the descriptor-table row.

   ``gen_X_host`` follows the other host wrappers. Add one
   ``AlgoDescriptor`` row and its ``ALGO_REGISTRY`` entry in
   ``grid_codegen/algo_registry.py``. The descriptor row holds the
   algorithm's metadata (autotune keys, ``gate_attr``, ``bytes_macro``
   overrides). The registry entry adds the algorithm to the benchmark, the
   equivalence runner and the per-algorithm translation units.
   ``test/test_algo_descriptor_parity.py`` checks the table against the
   generated output.

#. Add a CUDA equivalence test.

   For a small robot (start with iiwa14), regenerate the header and
   run:

   .. code:: shell

      PATH="/usr/local/cuda/bin:.../bin:$PATH" \
      GRID_CUDA_RANDOM_SAMPLES=2 \
      pytest -x -q \
        test/cuda_equivalents/test_cuda_executable_equivalence.py \
        -k iiwa14-fixed

   The runner compares the kernel's output against ``RBDReference.X``
   (the Python truth) for several sample states. Match it to
   ``rtol = 2e-4`` for float32 at ``SHARED``.

   Also exercise a forced-spill tier to validate the spill path:

   .. code:: shell

      GRID_CUDA_TARGET_SHARED_MEM_BYTES=30000 pytest ...

   ``SHARED`` validates the math; a forced deep spill validates that the
   spilled rung is byte-identical (only the pointer moves). Otherwise
   that rung ships untested.

#. Cross-check shape conventions.

   GRiD outputs are typically column-major (Fortran-order) on
   ``s_temp`` / ``s_M`` / ``s_end_effector_pose_hessian`` etc. The CUDA equivalence
   runner has shape-aware comparators in
   ``test/cuda_equivalents/test_cuda_executable_equivalence.py``; an
   algorithm with a non-standard output shape adds it there. The
   pre-existing ``end_effector_pose_hessian`` shape is ``6 * NUM_VEL² * NUM_EE``
   per timestep (row-major in the EE / column / row axes), for
   example.

Common pitfalls
---------------

The placement errors (a caller that repoints ``s_temp``, a null ``s_temp``
passed to a load helper, a single-valued macro used as a per-rung flag, a
spill rung that changes the numbers) are listed once, under the anti-patterns
on :doc:`design_principles`. Two more apply to a new algorithm:

* A single-thread Gauss-Jordan inverse. Use ``glass::invertMatrix_dense``,
  which is block-cooperative. An algorithm that needs an inverse or a
  factorization should use GLASS first.
* An assumed block size. Use ``gen_add_parallel_loop``, which emits a
  block-stride loop that is correct at any block size. Do not assume
  ``blockDim.x == MAX_PERF_LEVEL_THREADS``.

Code-generation helpers
-----------------------

Most useful helpers (in ``grid_codegen/helpers/``):

* ``gen_add_code_line(line)`` / ``gen_add_code_lines([...])``: emit
  text into the current function.
* ``gen_add_parallel_loop(var_name, max_val, block_level=False)``: emit a
  block-stride ``for (i = tid; i < max_val; i += blockDim...)``
  (``block_level=True`` strides over ``blockIdx`` instead).
* ``gen_add_sync()``: emit ``__syncthreads()``.
* ``gen_add_serial_ops()``: wrap the next block
  in an ``if (threadIdx.x == 0 && threadIdx.y == 0)`` (use sparingly;
  serial work is the bottleneck class to avoid).
* ``gen_add_func_doc(func_desc, notes=[], params=[], return_val=None)``:
  emit a Doxygen-style header.
* ``gen_kernel_load_inputs(name, amount, name2=None, amount2=1, name3=None,
  amount3=1, stride=None, stride2=None, stride3=None)`` and
  ``gen_kernel_save_result(store_to_name, amount, load_from_name=None,
  stride=None, sync=True)``: boilerplate for global/shared memory
  transfer in the kernel; batched kernels pass ``stride`` to address
  timestep ``k``'s slot, single-call kernels omit it.
* Sub-algorithm calls take keyword overrides, e.g.
  ``gen_minv_inner_function_call(updated_var_names=None,
  f_in_smem_expr="true")`` and
  ``gen_fdsva_so_contract_function_call(updated_var_names=None,
  scratch_in_smem_expr="true")``; ``updated_var_names`` renames the
  default ``s_*`` operands when the caller's buffers differ.
* ``grid_linalg_gemm<T, M, N, K>`` / ``grid_linalg_gemv<T, M, N>``:
  thin wrappers around ``glass::gemm`` / ``glass::gemv``. Always
  prefer these over hand-written loops.

The helpers take no thread-group argument.

Submitting the algorithm
------------------------

Open a PR against GRiD (the generator lives in ``grid_codegen/`` in this
repository) with:

#. The new ``_X.py`` algorithm file.
#. The ``algo_registry.py`` entry.
#. Any top-level ``GRiDCodeGenerator.py`` / ``_constants_arena.py`` edits
   (imports, tier selection).
#. The ``abi_specs.py`` row + regenerated wrapper regions (if the algorithm
   is bound to Python); ``python -m grid_codegen.wrapper_body_gen --check``
   must pass.
#. A CUDA equivalence test that exercises iiwa14 fixed and floating at
   ``SHARED`` and at a forced spilled tier.
#. A bench entry in ``run.py`` to have the algorithm timed in the
   standard sweep.
#. Documentation updates (algorithm description in
   ``docs/source/user_guide/algorithms/``).

Reviewers check three things: the inner owns its placement, the kernel size
matches the per-tier macro, and the CUDA test passes at ``SHARED`` and at a
forced spilled tier.
