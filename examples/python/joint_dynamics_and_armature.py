"""Joint damping and rotor armature as runtime tables: change them on a built robot and see the dynamics follow."""
import numpy as np

import grid_rbd

# use_joint_dynamics bakes the URDF's damping and friction into the dynamics. The two runtime options
# put damping, friction and armature in device tables that can be rewritten without a rebuild.
robot = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"), use_joint_dynamics=True,
                            runtime_joint_dynamics=True, runtime_armature=True)

rng = np.random.default_rng(0)
batch = 4
q = rng.uniform(-1.0, 1.0, (batch, robot.nq)).astype(np.float32)
qd = rng.uniform(-1.0, 1.0, (batch, robot.nv)).astype(np.float32)
u = rng.uniform(-10.0, 10.0, (batch, robot.nv)).astype(np.float32)

# Damping. The joint force it adds is -damping * qd, so doubling it changes M qdd by -damping * qd.
damping = robot.joint_damping
print("damping from the URDF  =", damping)
print("friction from the URDF =", robot.joint_friction, "model:", robot.friction_model)
M = robot.crba(q)
qdd_before = robot.forward_dynamics(q, qd, u)
robot.set_joint_dynamics(damping=2.0 * damping)
qdd_after = robot.forward_dynamics(q, qd, u)
residual = np.einsum("bij,bj->bi", M, qdd_after - qdd_before) + damping * qd
print("damping doubled: max |qdd change| =", np.abs(qdd_after - qdd_before).max(), "(the wrist inertias are small)")
print("max |M (qdd_after - qdd_before) + damping * qd| =", np.abs(residual).max())
# A float32 solve against a float32 mass matrix: 1e-3 of the added joint force.
assert np.abs(residual).max() < 1e-3 * np.abs(damping * qd).max()

# Armature. A reflected rotor inertia per joint, added to the diagonal of the mass matrix.
armature = np.linspace(0.1, 0.4, robot.nv).astype(np.float32)   # kg m^2
robot.set_armature(armature)
M_armature = robot.crba(q)
change = M_armature - M
print("armature set: diagonal of the change in M[0] =", np.diag(change[0]))
# One float32 addition per diagonal entry of a matrix whose entries are of order 1.
assert np.abs(change - np.diag(armature)).max() < 1e-5

# The equations of motion hold with both tables changed.
qdd = robot.forward_dynamics(q, qd, u)
residual = np.einsum("bij,bj->bi", M_armature, qdd) + robot.nonlinear_effects(q, qd) - u
print("max |M qdd + c - u| =", np.abs(residual).max())
assert np.abs(residual).max() < 5e-4 * np.abs(u).max()
