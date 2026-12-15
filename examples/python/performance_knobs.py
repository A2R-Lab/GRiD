"""Where the launch and memory settings of a built robot live, and that changing them does not change a result."""
import numpy as np

import grid_rbd

robot = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"))

rng = np.random.default_rng(0)
batch = 64
q = rng.uniform(-1.0, 1.0, (batch, robot.nq)).astype(np.float32)
qd = rng.uniform(-1.0, 1.0, (batch, robot.nv)).astype(np.float32)
u = rng.uniform(-10.0, 10.0, (batch, robot.nv)).astype(np.float32)

# What the build holds, per method: whether it was generated, its output shape per sample, the tuned
# threads per block when a launch profile exists for this robot, and the kernel's compiled ceiling.
for method in ("forward_dynamics", "inverse_dynamics_gradient", "idsva_so"):
    print(method, robot.capabilities()[method])

# What the runtime context measured on this GPU when it was created.
print("device profile:", robot.device_profile)

# Threads per block. One sample is one block; its threads share the work of that sample. -1 means each
# kernel launches at its own baked count. Here we compare the default with 32 threads on iiwa14 forward dynamics.
qdd = robot.forward_dynamics(q, qd, u)
print("threads_per_block =", robot.threads_per_block)
robot.set_threads_per_block(32)
qdd_32 = robot.forward_dynamics(q, qd, u)
print("threads_per_block =", robot.threads_per_block, " max |change in qdd| =", np.abs(qdd_32 - qdd).max())

# Page-locked output. Allocate once and pass it as out= on every call: the result is copied from the
# device straight into it, and the returned array is that buffer.
out = robot.pinned_empty((batch, robot.nv * 2 * robot.nv))        # out= is flat per sample
gradient = robot.inverse_dynamics_gradient(q, qd, qdd, out=out)
print("pinned:", robot.is_pinned(out), " result shape:", gradient.shape,
      " result shares the buffer:", np.shares_memory(gradient, out))

assert np.shares_memory(gradient, out)

# A second runtime context on the same build: its own streams, tables and launch settings, for a
# second pipeline in the same process. It starts without the override set above.
with robot.context() as other:
    print("context ids:", robot.ctx_id, other.ctx_id, " its threads_per_block =", other.threads_per_block)
    qdd_other = other.forward_dynamics(q, qd, u)

# Compare the exact iiwa14 forward-dynamics results for these inputs and launch settings.
assert np.array_equal(qdd, qdd_32) and np.array_equal(qdd, qdd_other)
print("forward dynamics is bit-identical at 32 threads per block and in the second context")
