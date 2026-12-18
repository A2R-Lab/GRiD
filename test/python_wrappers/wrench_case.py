"""Robot cases, reference transforms and framework adapters for world-load checks."""
from pathlib import Path

import grid_rbd
import numpy as np


GRAVITY = -2.3
MODELS = [("signed_axis_arm", False), ("signed_axis_arm", True),
          ("fr3", False), ("mixed_spherical_arm", False)]
ALGORITHMS = ["inverse_dynamics", "forward_dynamics", "aba", "nonlinear_effects", "minv", "crba",
              "inverse_dynamics_gradient", "forward_dynamics_gradient",
              "idsva_so_body_frame", "fdsva_so",
              "integrator", "integrator_gradient", "integrator_hessian"]


# The floating arm with the MuJoCo kernel twins. The jax and torch handles run the
# twins for every unloaded MuJoCo operator, so the list holds the value, gradient
# and step operators their world-load paths compose.
TWIN_ALGORITHMS = ["inverse_dynamics", "forward_dynamics", "aba", "nonlinear_effects", "minv", "crba",
                   "inverse_dynamics_gradient", "forward_dynamics_gradient", "idsva_so_body_frame", "fdsva_so",
                   "inverse_dynamics_regressor", "integrator", "integrator_gradient", "integrator_hessian"]


def _urdf(model):
    root = Path(__file__).resolve().parents[2] / "external"
    path = root / "RBDReference/robot_assets" / f"{model}.urdf"
    return path if path.exists() else root / "URDFParser/tests/fixtures" / f"{model}.urdf"


class Case:
    """One robot: the handle, the reference, and a two-row state in both conventions."""

    def __init__(self, model, floating, *, twins=False, algorithms=ALGORITHMS, dtype="float64", path=None):
        from URDFParser import URDFParser
        from RBDReference import RBDReference
        from RBDReference.equivalents import mujoco_convention as mc
        from grid_codegen.model_descriptor import descriptor_from_robot

        self.mc, self.floating, self.model = mc, floating, model
        # ``path`` names the URDF of a robot outside the peers' fixture folders
        self.path = path = _urdf(model) if path is None else Path(path)
        robot = URDFParser().parse(str(path), floating_base=floating)
        self.ref = RBDReference(robot)
        self.name = (f"world_wrench_{model}_{int(floating)}" + ("_twins" if twins else "")
                     + ("" if dtype == "float64" else "_" + dtype))
        self.handle = grid_rbd.register_robot(
            self.name, str(path), dtype=dtype, max_batch_size=2, floating_base=floating,
            enable_mujoco_kernels=twins, algorithm_list=algorithms)
        h = self.handle
        rng = np.random.default_rng(2206)
        neutral = np.zeros(h.num_joints)
        for joint in descriptor_from_robot(robot)["configuration_layout"]:
            if joint["nq"] != joint["nv"]:
                neutral[joint["q_start"] + joint["nq"] - 1] = 1
        # pinocchio-convention state (the reference's); the MuJoCo interfaces take
        # MuJoCo's coordinates, built from it below (wxyz for the free root and for
        # every ball joint, on a fixed base as well)
        self.descriptor = h.model_descriptor
        self.q = np.stack([self.ref.integrate(neutral, rng.normal(0, 0.4, h.num_vel)) for _ in range(2)])
        self.v, self.a, self.u = rng.normal(0, 0.5, (3, 2, h.num_vel))
        self.xfrc = rng.normal(0, 1.5, (2, h.num_bodies, 6))
        self.rng = rng

    # coordinates of the MuJoCo interface (identity on a fixed base without ball joints)
    def to_mujoco(self, q):
        """MuJoCo's configuration for rows of the reference's, through the public converter."""
        from grid_rbd.conventions import q_to_mujoco
        return np.stack([q_to_mujoco(row, descriptor=self.descriptor) for row in np.atleast_2d(q)])

    def from_mujoco(self, qpos):
        from grid_rbd.conventions import q_from_mujoco
        return np.stack([q_from_mujoco(row, descriptor=self.descriptor) for row in np.atleast_2d(qpos)])

    def state_to_mujoco(self, x):
        """A reference state ``[q; v]`` of a fixed base with its configuration in MuJoCo's order."""
        nq = self.handle.num_joints
        x = np.atleast_2d(np.asarray(x, float))
        return np.concatenate((self.to_mujoco(x[:, :nq]), x[:, nq:]), axis=1)

    def rotation(self, i):
        return self.mc.base_rotation(self.q[i]) if self.floating else None

    def rows(self, fn):
        return np.stack([fn(i) for i in range(2)])

    def qpos(self):
        return self.to_mujoco(self.q)

    def qvel(self):
        return self.rows(lambda i: self.mc.v_pin_to_mjx(self.v[i], self.rotation(i))) if self.floating else self.v

    def qacc(self):
        if not self.floating:
            return self.a
        return self.rows(lambda i: self.mc.accel_pin_to_mjx(self.a[i], self.v[i], self.rotation(i)))

    def qfrc(self):
        # a generalized force maps like the inverse-dynamics output
        return self.rows(lambda i: self.mc.id_tau_pin_to_mjx(self.u[i], self.rotation(i))) if self.floating else self.u

    def tau_out(self, tau, i):
        return self.mc.id_tau_pin_to_mjx(np.ravel(tau), self.rotation(i)) if self.floating else np.ravel(tau)

    def acc_out(self, acc, i):
        return self.mc.fd_qdd_pin_to_mjx(np.ravel(acc), self.v[i], self.rotation(i)) if self.floating else np.ravel(acc)

    def view(self, xfrc):
        from RBDReference.equivalents.mujoco_wrench import WorldWrenchView
        return WorldWrenchView(self.ref, xfrc)


def _floating_second_order_oracle(case, oracle, i, link=None):
    """The reference's pin tensors and first-order gradients under ``oracle`` (the
    world-fixed view, or the reference itself with a link-frame load), put through
    the reference's pin-to-MuJoCo second-order transforms."""
    mc, nv = case.mc, case.handle.num_vel
    q, v, a, u, R = case.q[i], case.v[i], case.a[i], case.u[i], case.rotation(i)
    load = {} if link is None else dict(f_ext=link)
    M, Minv = np.asarray(case.ref.crba(q)), np.asarray(case.ref.minv(q))
    tau = np.ravel(oracle.inverse_dynamics(q, v, a, gravity=GRAVITY, **load)[0])
    acc = np.ravel(oracle.forward_dynamics(q, v, u, gravity=GRAVITY, **load))
    id_grad = np.asarray(oracle.inverse_dynamics_gradient(q, v, a, gravity=GRAVITY, **load))
    fd_grad = oracle.forward_dynamics_gradient(q, v, u, gravity=GRAVITY, **load)
    id_so = mc.second_order_id_pin_to_mjx(
        tuple(np.asarray(t) for t in oracle.idsva_so(q, v, a, gravity=GRAVITY, **load)),
        id_grad[:, :nv], id_grad[:, nv:], M, tau, v, a, R)
    fd_so = mc.second_order_fd_pin_to_mjx(
        tuple(np.asarray(t) for t in oracle.fdsva_so(q, v, u, gravity=GRAVITY, **load)),
        np.asarray(fd_grad[0]), np.asarray(fd_grad[1]), Minv, acc, v, u, R)
    return id_so, fd_so


def _floating_step_oracle(case, oracle, i, dt, scheme, link=None):
    """The reference's MuJoCo step Jacobian and step Hessian of row ``i`` under
    ``oracle``: its pin results through the reference's pin-to-MuJoCo step transforms."""
    mc = case.mc
    q, v, u, R = case.q[i], case.v[i], case.u[i], case.rotation(i)
    load = dict(gravity=GRAVITY) if link is None else dict(gravity=GRAVITY, f_ext=link)
    acc = np.ravel(oracle.forward_dynamics(q, v, u, **load))
    grad = np.asarray(oracle.integrator_gradient(q, v, u, dt, scheme, **load))
    hess = np.asarray(oracle.plant_step_hessian(q, v, u, dt, scheme, **load))
    Minv = np.asarray(case.ref.minv(q))
    return (mc.integrator_gradient_pin_to_mjx(grad, Minv, acc, v, u, R, dt, scheme),
            mc.integrator_hessian_pin_to_mjx(hess, grad, acc, v, u, R, dt, scheme))


def _points(case, seed=41):
    """A point of application on every body, away from the baked centre of mass."""
    rng = np.random.default_rng(seed)
    return case.handle.xfrc_points + rng.normal(0, 0.2, (case.handle.num_bodies, 3))


def _host(value):
    import torch
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _ambient(case, tangent, qpos):
    """The configuration cotangent autodiff returns for a tangent-space cotangent in
    the coordinates of a MuJoCo-interface call: the chart map of every quaternion
    block, in MuJoCo's order."""
    from grid_rbd._vjp_common import _configuration_cotangent
    h = case.handle
    if h.num_joints == h.num_vel:
        return tangent
    layout = h.configuration_layout
    if case.floating:
        return _configuration_cotangent(tangent, qpos, mjx=True, layout=layout)
    to_grid, to_mujoco = h._mujoco_ball_orders()[:2]
    return _configuration_cotangent(tangent, qpos[..., to_grid], mjx=False, layout=layout)[..., to_mujoco]


def _state_tangent(case, weight, state):
    """A state cotangent pulled onto the tangent rows of the step Jacobian."""
    from grid_rbd._vjp_common import integrator_state_cotangent
    h = case.handle
    nq, nv = h.num_joints, h.num_vel
    if nq == nv:
        return weight
    layout = h.configuration_layout
    if case.floating:
        return integrator_state_cotangent(weight, state, nq=nq, nv=nv, mjx=True, layout=layout)
    order = h._mujoco_ball_orders()[2]
    return integrator_state_cotangent(weight[..., order], state[..., order], nq=nq, nv=nv, mjx=False, layout=layout)
