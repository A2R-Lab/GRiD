"""PyTorch on the GPU: resident calls, autograd, and CUDA graph capture and replay.

The PyTorch handle takes and returns CUDA tensors, so a dynamics call sits in a
pipeline with no host copy. ``loss.backward()`` runs GRiD's analytic gradient
kernels. For a loop that repeats one call, ``handle.capture(...)`` records the
launch as a CUDA graph: ``graph(q, qd, u)`` copies new inputs in and replays,
and ``graph.replay()`` reruns it on the captured buffers, which removes most of
the per-call launch work on the CPU. The timing harness for this path is
``test/benchmarks/torch_cuda_graphs.py``.
"""
import torch

import grid_rbd

robot = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"), backend="torch")

generator = torch.Generator(device="cuda").manual_seed(0)
q, qd, u = (torch.rand(64, n, device="cuda", generator=generator) * 2 - 1 for n in (robot.nq, robot.nv, robot.nv))

# Resident call: inputs and output stay on the device.
qdd = robot.forward_dynamics(q, qd, u)
print("forward_dynamics:", tuple(qdd.shape), "on", qdd.device)

# Autograd through the analytic backward pass.
q_leaf, u_leaf = q.clone().requires_grad_(True), u.clone().requires_grad_(True)
robot.forward_dynamics(q_leaf, qd, u_leaf).pow(2).mean().backward()
print("gradients:", tuple(q_leaf.grad.shape), tuple(u_leaf.grad.shape), "on", q_leaf.grad.device)

# Capture once, then replay. A replay with new inputs is one copy and one graph launch.
# Every replay writes into the graph's own output buffer, so clone a result that must outlive the next one.
graph = robot.capture("forward_dynamics", q, qd, u)
replayed = graph(q, qd, u).clone()
u_next = 0.5 * u
replayed_next = graph(q, qd, u_next).clone()

# A replay is the same kernel on the same inputs, so it matches the eager call bit for bit.
assert torch.equal(replayed, qdd)
assert torch.equal(replayed_next, robot.forward_dynamics(q, qd, u_next))
print("graph replay equals the eager call bit for bit")
