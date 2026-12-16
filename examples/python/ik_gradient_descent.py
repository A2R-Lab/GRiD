#!/usr/bin/env python3
"""Inverse kinematics by plain gradient descent through GRiD's JAX handle.

GRiD provides one differentiable primitive here: ``end_effector_pose(q)``, a
batched FFI call whose backward is GRiD's analytic end-effector Jacobian. JAX
provides everything else: ``jax.grad`` to turn the position error into a
gradient, ``jax.jit`` and ``jax.lax.fori_loop`` to run the whole descent as one
GPU program, and the batch axis to solve several targets in one call. No
optimiser library is involved.

The targets are end-effector positions of known joint configurations, so each
one is reachable and the final error is a direct measure of convergence.

    python ik_gradient_descent.py [--steps 300] [--batch 8]

The default is the iiwa14 shipped in the wheel. Use --urdf to supply another
fixed-base arm with the same seven-joint layout. The posture, step size and
convergence check are tuned for the iiwa14.

Needs ``pip install "grid-rbd[jax]"`` with a CUDA jax wheel, nvcc on PATH and
a GPU. The first call compiles the iiwa14 kernels once (the build-time table
is on the Building and caching page); later runs load them from the cache.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--urdf", type=Path, help="seven-joint arm URDF (default: packaged iiwa14)")
    ap.add_argument("--steps", type=int, default=300, help="gradient-descent iterations")
    ap.add_argument("--batch", type=int, default=8, help="targets solved in one call")
    ap.add_argument("--lr", type=float, default=1.5, help="step size")
    ap.add_argument("--tol", type=float, default=1e-3, help="pass threshold on the final error [m]")
    args = ap.parse_args()

    import grid_rbd

    if args.urdf is None:
        urdf = Path(grid_rbd.example_urdf("iiwa14"))
    else:
        urdf = args.urdf.expanduser()
        if not urdf.is_file():
            sys.exit(f"URDF not found: {urdf}")

    import jax
    import jax.numpy as jnp

    robot = grid_rbd.load_robot(str(urdf), backend="jax")
    nq, B = robot.nq, args.batch
    if nq != 7 or robot.nv != 7:
        sys.exit("This example needs a fixed-base arm with seven scalar joints.")
    print(f"{urdf.stem} through grid_rbd.jax: nq={nq}, batch={B}, jax backend={jax.default_backend()}")

    # Deterministic start configurations and targets. The targets are the
    # end-effector positions at q_goal, which sits within 0.5 rad of q0 per joint.
    # q_nom is a bent-elbow posture: the iiwa14 zero configuration is fully
    # stretched, where the position Jacobian is singular and descent stalls.
    q_nom = jnp.array([0.0, 0.6, 0.0, -1.2, 0.0, 0.9, 0.0], jnp.float32)
    joint = jnp.arange(nq, dtype=jnp.float32)
    item = jnp.arange(B, dtype=jnp.float32)[:, None]
    q0 = q_nom + 0.2 * jnp.sin(0.9 * joint + 0.3 * item)
    q_goal = q0 + 0.5 * jnp.sin(1.7 * joint + 0.8 * item + 1.0)
    p_goal = robot.end_effector_pose(q_goal)[:, :3]

    def loss(q):
        p = robot.end_effector_pose(q)[:, :3]
        return 0.5 * jnp.sum((p - p_goal) ** 2)

    grad = jax.grad(loss)

    lr = args.lr

    @jax.jit
    def descend(q, steps):
        return jax.lax.fori_loop(0, steps, lambda _, q: q - lr * grad(q), q)

    def position_error(q):
        return jnp.linalg.norm(robot.end_effector_pose(q)[:, :3] - p_goal, axis=1)

    q = q0
    chunk = max(args.steps // 10, 1)
    done = 0
    print(f"step {done:4d}  max error {float(position_error(q).max()):.3e} m")
    while done < args.steps:
        n = min(chunk, args.steps - done)
        q = descend(q, n)
        done += n
        print(f"step {done:4d}  max error {float(position_error(q).max()):.3e} m")

    err = position_error(q)
    jax.block_until_ready(err)
    worst = float(err.max())
    print(f"final error per target [m]: {[f'{e:.2e}' for e in err.tolist()]}")
    print(f"final max error {worst:.3e} m after {args.steps} steps (threshold {args.tol:.0e})")
    assert worst < args.tol, f"IK did not converge: max error {worst:.3e} >= {args.tol:.0e}"
    return 0


if __name__ == "__main__":
    sys.exit(main())
