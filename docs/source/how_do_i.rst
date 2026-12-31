How do I…?
==========

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Task
     - Page
   * - Get a first result
     - :doc:`user_guide/getting_started/first_result`
   * - Install on another platform, or add JAX or PyTorch
     - :doc:`user_guide/getting_started/installation`
   * - Fix an install, build, memory or launch error
     - :doc:`user_guide/getting_started/troubleshooting`
   * - Upgrade from an older release
     - :ref:`upgrading-from-0-7-7`, then the sections after it
   * - Call GRiD from Python
     - :doc:`user_guide/python/robot_handle`
   * - Keep data on the GPU with JAX or PyTorch
     - :doc:`user_guide/python/jax_and_pytorch`
   * - Differentiate through a call
     - :doc:`user_guide/python/differentiation`
   * - Solve inverse kinematics with ``jax.grad``
     - :doc:`user_guide/python/jax_ik_gradient_descent`
   * - Use MuJoCo-convention inputs and outputs
     - :doc:`user_guide/python/mjx_convention`
   * - Convert between GRiD, Pinocchio and MuJoCo coordinates
     - :doc:`user_guide/python/coordinate_conventions`
   * - Know which shapes, dtypes and devices a call accepts
     - :doc:`api_reference/operand_validation`
   * - Run several pipelines on one GPU without shared scratch
     - :doc:`user_guide/python/runtime_contexts`
   * - Change inertias, attach a tool or set joint dynamics at run time
     - :doc:`user_guide/python/runtime_model_parameters`
   * - Generate CUDA for a new robot
     - :doc:`user_guide/cuda/codegen`
   * - Call GRiD inside my own kernel
     - :doc:`user_guide/cuda/fused_cuda_control_step`
   * - Check collisions, starting with the go2 walkthrough
     - :ref:`go2-first-run`
   * - Use my own GLASS, or label its revision
     - :ref:`GLASS options <codegen-glass-options>`
   * - Embed the header in a library without ``exit()`` on CUDA errors
     - :doc:`user_guide/cuda/library_safe_initialization`
   * - Fit a large robot's build in memory, or make it faster
     - :doc:`user_guide/getting_started/building_and_caching`
   * - See what a registration would build, or warm the cache
     - :doc:`user_guide/getting_started/building_and_caching`
   * - Understand why something recompiled
     - :ref:`wrapper-compiler-environment`
   * - Tune launch configurations for my GPU
     - :doc:`user_guide/performance/tuning`
   * - Know what a release supports and does not
     - :doc:`user_guide/getting_started/compatibility` and the
       :doc:`support matrix <api_reference/cuda_support_status>`
   * - Understand the generated code
     - :ref:`trace-inverse-dynamics`
   * - Add an algorithm
     - :doc:`contributing/adding_an_algorithm` and
       :doc:`contributing/parallelism_patterns`
   * - Run the tests, or fix a failing receipt check
     - :doc:`contributing/cuda_validation`
   * - Benchmark GRiD
     - :doc:`contributing/benchmarks`
   * - Debug a mismatch between CUDA and the reference
     - `debugging guide <https://github.com/A2R-Lab/GRiD/blob/main/docs/agent_debugging_guide.md>`_
