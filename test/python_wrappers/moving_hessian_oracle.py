"""Independent float64 moving-gradient oracle for the scalar-joint go2 MuJoCo fixture."""
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation


class MujocoStepOracle:
    def __init__(self, urdf, descriptor):
        self.model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        # Pinocchio may traverse siblings in a different order from the GRiD model.
        joints = [self.model.joints[self.model.getJointId(j["name"])]
                  for j in descriptor["joints"][1:]]
        assert all(j.nq == j.nv == 1 for j in joints)
        self.q_slots = [j.idx_q for j in joints]
        self.v_slots = [j.idx_v for j in joints]
        assert sorted(self.v_slots) == list(range(6, self.model.nv))

    def step(self, q, v, u, dt, scheme):
        """Unconstrained ABA; world-linear and local-angular MuJoCo free-joint state."""
        R = Rotation.from_quat(q[3:7], scalar_first=True)
        qpin = np.empty(self.model.nq)
        qpin[:3], qpin[3:7], qpin[self.q_slots] = q[:3], R.as_quat(), q[7:]
        vpin = np.empty(self.model.nv)
        upin = np.empty_like(vpin)
        for dest, src in ((vpin, v), (upin, u)):
            dest[:3], dest[3:6], dest[self.v_slots] = R.inv().apply(src[:3]), src[3:6], src[6:]
        a = pin.aba(self.model, self.data, qpin, vpin, upin)
        # The world-linear acceleration includes the time derivative of the body frame.
        accel = np.r_[R.apply(a[:3] + np.cross(vpin[3:6], vpin[:3])), a[3:6], a[self.v_slots]]
        v_next = v + dt * accel
        v_step = {"euler": v, "semi_implicit_euler": v_next}[scheme]
        return _retract(q, dt * v_step), v_next

    def hessian(self, q, v, u, dt, scheme, width):
        """Differentiate a freshly anchored Jacobian in every input tangent direction."""
        nv = len(v)
        dz = np.eye(3 * nv) * width

        def gradient(q0, v0, u0):
            anchor, _ = self.step(q0, v0, u0, dt, scheme)
            R0 = Rotation.from_quat(anchor[3:7], scalar_first=True)
            def output(delta):
                qp, vp = self.step(*_perturb(q0, v0, u0, delta), dt, scheme)
                omega = (R0.inv() * Rotation.from_quat(qp[3:7], scalar_first=True)).as_rotvec()
                return np.r_[qp[:3] - anchor[:3], omega, qp[7:] - anchor[7:], vp]
            return np.stack([(output(col) - output(-col)) / (2 * width) for col in dz], axis=1)

        return np.stack([(gradient(*_perturb(q, v, u, axis)) -
                          gradient(*_perturb(q, v, u, -axis))) / (2 * width)
                         for axis in dz], axis=1)


def _retract(q, dq):
    # Global additive translation, quaternion right-local rotation, additive hinges.
    R = Rotation.from_quat(q[3:7], scalar_first=True)
    return np.r_[q[:3] + dq[:3], (R * Rotation.from_rotvec(dq[3:6])).as_quat(scalar_first=True),
                 q[7:] + dq[6:]]


def _perturb(q, v, u, delta):
    dq, dv, du = np.split(delta, 3)
    return _retract(q, dq), v + dv, u + du
