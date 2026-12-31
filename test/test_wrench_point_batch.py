"""Check the real host-side force column expansion without CUDA."""
import numpy as np
import pytest

from grid_rbd import RobotHandle


class _RevoluteZ:
    """One joint at q=0 with unit inertia and the COM on the axis."""
    num_joints = num_vel = num_ees = num_bodies = 1
    has_xfrc_to_link_wrench = has_world_wrench_gradient = has_world_wrench_jacobian = True

    # The world-load guard queries the same immutable model on every call.
    def ctx_id(self):
        return 1

    def ctx_version(self, ctx):
        assert ctx == self.ctx_id()
        return 0

    def xfrc_to_link_wrench(self, q, rows):
        return np.column_stack((rows[:, 3:], rows[:, :3]))

    def inverse_dynamics(self, q, qd, qdd, gravity, link):
        return -link[:, 2:3]

    def forward_dynamics(self, q, qd, u, gravity, link):
        return link[:, 2:3]

    def minv(self, q):
        return np.ones_like(q)

    def inverse_dynamics_gradient(self, q, *args):
        return np.zeros((len(q), 2))

    forward_dynamics_gradient = inverse_dynamics_gradient

    def world_wrench_gradient_point(self, q, rows, point):
        return -np.sum(rows[:, :2] * point[:, :2], axis=1, keepdims=True)


@pytest.mark.parametrize("capacity", [2, 5, 12, 256])
def test_world_force_columns_use_their_own_sample_point(capacity):
    h = object.__new__(RobotHandle)
    h._dt = np.float64
    h._runner = _RevoluteZ()
    h._runner.max_batch = capacity
    h._meta = {"floating_base": False}
    h._output_convention = "pinocchio"
    h._xfrc_points_cache = np.zeros((1, 3))
    gradient = h.mujoco.xfrc_gradient
    q = np.zeros((2, 1))
    points = np.array([[[1., 3., 0.]], [[2., -5., 0.]]])
    # At theta=0, torque is x*Fy - y*Fx + Tz. Differentiate the
    # moment arm Rz(theta) @ point at fixed world force.
    for p in (points, points.reshape(2, 3), points[0]):
        x, y = np.broadcast_to(p.reshape(-1, 3), (2, 3))[:, :2].T
        torque = np.zeros((2, 6))
        torque[:, 0], torque[:, 1], torque[:, 5] = -y, x, 1
        mixed = np.zeros_like(torque)
        mixed[:, 0], mixed[:, 1] = -x, -y
        got = gradient(q, point=p)
        np.testing.assert_array_equal(got["dtau_dxfrc"][:, 0], -torque)
        np.testing.assert_array_equal(got["dqdd_dxfrc"][:, 0], torque)
        np.testing.assert_array_equal(got["dqdd_dxfrc_dq"][:, 0, :, 0], mixed)
    with pytest.raises(ValueError, match="point has 12 tables for a batch of 2"):
        gradient(q, point=np.zeros((12, 1, 3)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_world_fd_qq_keeps_configuration_axes_and_precision(dtype):
    """Check both ordered derivatives with asymmetric data and explicit sums."""
    from grid_rbd._handle import _world_fd_qq

    rng = np.random.default_rng(304)
    # Small integers make the products exactly representable in either dtype.
    def values(rank):
        return rng.integers(-4, 5, size=(2,) + (3,) * rank).astype(dtype)

    inv, id_qq, dm, fd_q = values(2), values(3), values(3), values(2)
    got = _world_fd_qq(inv, id_qq, dm, fd_q)
    assert got.dtype == dtype
    expected = np.empty_like(id_qq)
    for b, i, j, k in np.ndindex(expected.shape):
        rhs = id_qq[b, :, j, k].copy()
        for l in range(3):
            rhs += dm[b, :, l, k] * fd_q[b, l, j] + dm[b, :, l, j] * fd_q[b, l, k]
        expected[b, i, j, k] = -inv[b, i] @ rhs
    assert not np.array_equal(expected, expected.swapaxes(-1, -2))
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("method", ["f_ext_gradient", "xfrc_gradient"])
def test_model_change_between_force_columns_is_rejected(method):
    class Model(_RevoluteZ):
        max_batch = 2
        version = 0

        def world_wrench_gradient(self, q, rows):
            return np.zeros_like(q)

        def ctx_version(self, ctx):
            return self.version

    h = object.__new__(RobotHandle)
    h._dt = np.float64
    h._runner = Model()
    h._meta = {"floating_base": False}
    h._output_convention = "mujoco" if method == "xfrc_gradient" else "pinocchio"
    h._xfrc_points_cache = np.zeros((1, 3))
    q = np.zeros((1, 1))
    evaluate = getattr(h, method)
    expected = evaluate(q)
    columns = h._unit_load_columns

    def update_between_groups(*args, **kwargs):
        result = columns(*args, **kwargs)
        h._runner.version += 1
        return result

    h._unit_load_columns = update_between_groups
    with pytest.raises(RuntimeError, match="model changed"):
        evaluate(q)
    h._unit_load_columns = columns
    for key, result in evaluate(q).items():
        np.testing.assert_array_equal(result, expected[key])
