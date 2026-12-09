Glossary
========

Terms used on this site. Two different things are called a tier; both are
defined here.

.. glossary::

   resource tier
      The shared-memory budget a kernel is compiled for: ``TIER_SHARED``
      (all scratch in shared memory), then ``TIER_LITE`` and
      ``TIER_MINIMAL``, which move progressively more scratch to the global
      ``d_workspace``. Selected per algorithm and robot at generation time
      (:doc:`cuda/resource_tier_system`) and dispatched through the
      ``RESOURCE_TIER`` template parameter. An unqualified "tier" means this.

   precompile variants
      The other use of "tier": ``grid_rbd.precompile(..., tiers=...)`` builds
      several compiled option variants of one robot. They are unrelated to
      resource tiers.

   arena
      A kernel's flat shared-memory scratch pool (``s_temp``), laid out at
      generation time with compile-time offsets and sized by the per-tier
      ``*_DYNAMIC_SHARED_MEM_BYTES`` macros.

   spill rung
      One buffer or group of buffers moved from the arena to
      ``d_workspace``. Rungs are applied in a fixed order until the arena
      fits the target.

   ``_inner`` / ``_device`` / ``_kernel`` / host
      The four generated layers of an algorithm: the computational core,
      which places no scratch; the ``__device__`` function that owns scratch
      placement; the ``__global__`` batch entry point; and the host wrapper
      that performs the host-device copies
      (:doc:`../contributing/codegen_architecture`).

   mjx / twin / pin
      *pin*: the Pinocchio convention, GRiD's standard kernels, inputs and
      outputs. *mjx*: the MuJoCo convention (``wxyz`` quaternions, world-frame
      linear velocity of a free joint). A *twin* is the mjx variant of a
      kernel, emitted only for floating-base robots without mimic joints,
      skew joint axes or ball joints (:doc:`python/mjx_convention`).

   receipt / shard / carry
      The receipt is the signed ``gpu-proof.json`` at the repository root. It
      attests GPU test outcomes so that CI without a GPU can gate merges. A
      *shard* is one crash-isolated slice of the test suite with its own
      fingerprint. A *carried* shard is one whose files are unchanged since a
      passing run at an ancestor commit and is reused, not re-executed. A
      release receipt refuses carried shards.

   fingerprint
      A content hash that binds GPU evidence to its inputs. The receipt's
      fingerprint covers the generator, the bindings, the peer-library
      commits, the configuration and the GPU test harness. Website wording
      and figures are outside it, so a documentation-only change keeps a
      completed receipt and a code change does not.

   GLASS
      The A2R Lab's GPU linear-algebra header library (``external/GLASS``),
      vendored into each generated header by default.

   ffi_bases
      The per-algorithm ``{tier, threads}`` block of a robot's tuned launch
      configuration (``grid_assets/launch_configs/<robot>/<gpu>.json``) used
      by the jax and torch launch path. ``pybind_bases`` and ``torch_bases``
      are runtime overlays over the same baked values.

   batch-to-land
      Benchmark metric: wall time for a batch including the device-to-host
      copy of the result, as opposed to kernel-only time.

   mimic joint
      A URDF joint tied to another through ``<mimic>`` (``q_child =
      m·q_parent + o``). It owns no coordinate, so ``nv`` is below the joint
      count. Mimic robots never get MuJoCo twins.

   subset build / ``algorithm_list``
      Building only the named algorithms and their dependencies into a
      robot's library. A method that was not built raises an error that
      says to add it to ``algorithm_list``.
