"""Finite differences of the frame kinematics in MuJoCo's own coordinates.

The values come from RBDReference; the derivatives from differencing them, so nothing here
repeats the chain rule that the generated kernels implement."""
import numpy as np

from test.slot_sweep.reference import State, model

FRAMES = ("LOCAL", "WORLD", "LOCAL_WORLD_ALIGNED")


def moved(q, tangent):
    """``q`` after MuJoCo's position step: the base translates in the world, turns in its own frame."""
    q = q.copy()
    q[:3] += tangent[:3]
    w0, xyz = q[3], q[4:7].copy()
    angle = np.linalg.norm(tangent[3:6])
    c, s = np.cos(angle / 2), tangent[3:6] * (np.sin(angle / 2) / angle if angle else 0.5)
    q[3:7] = np.r_[w0 * c - xyz @ s, w0 * s + c * xyz + np.cross(xyz, s)]
    q[7:] += tangent[6:]
    return q


def states(name, count):
    """The reference model and ``count`` rows ``[q, qd, qdd]`` in MuJoCo coordinates, each nq wide."""
    reference = model(name, True)
    nq, rng = reference.robot.get_num_pos(), np.random.default_rng(907)
    x = rng.uniform(-0.8, 0.8, (count, 3, nq))
    x[:, 1:, -1] = 0
    x[:, 0, 3:7] = rng.standard_normal((count, 4)) + [1, 0, 0, 0]
    x[:, 0, 3:7] /= np.linalg.norm(x[:, 0, 3:7], axis=1, keepdims=True)
    return reference, x


def frame_gradient(reference, row, frame, acceleration, h=1e-6):
    """``[d/dqpos, d/dqvel]`` of a leaf's velocity, or ``[d/dqpos, d/dqvel, d/dqacc]`` of its
    acceleration, by central differences: a list of 6 x NV blocks."""
    robot = reference.robot
    leaf = robot.get_joint_by_id(robot.get_leaf_nodes()[0]).get_name()

    def value(row):
        s = State(reference, row, True)
        return np.asarray(reference.frame_acceleration(s.q, s.v, s.a, leaf, frame) if acceleration
                          else reference.frame_velocity(s.q, s.v, leaf, frame), np.float64)

    def shifted(block, tangent):
        out = np.array(row, np.float64)
        if block == 0:
            out[0] = moved(out[0], tangent)
        else:
            out[block, :tangent.size] += tangent
        return out

    step = h * np.eye(robot.get_num_vel())
    return [np.stack([(value(shifted(b, t)) - value(shifted(b, -t))) / (2 * h) for t in step], axis=1)
            for b in range(3 if acceleration else 2)]
