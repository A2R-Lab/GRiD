"""Entrywise identities for the numerical device checks."""
import numpy as np


def assert_scalar_step_hessian_rows(H, dt, scheme, first_scalar):
    """Check every coefficient of q_next = q + dt * (v or v_next) in float32."""
    H = np.asarray(H, dtype=np.float32)
    assert H.ndim == 3
    nv = H.shape[0] // 2
    assert H.shape == (2 * nv, 3 * nv, 3 * nv)
    assert np.isfinite(H).all()
    assert 0 <= first_scalar < nv
    position = H[first_scalar:nv]
    if scheme == "euler":
        np.testing.assert_array_equal(position, 0)
    else:
        assert scheme == "semi_implicit_euler"
        expected = np.float32(dt) * H[nv + first_scalar:]
        np.testing.assert_array_max_ulp(position, expected, maxulp=4)


def assert_velocity_hessian_symmetric(block):
    """Velocity inputs form a vector space, including for floating configurations."""
    vv = np.asarray(block)
    assert np.isfinite(vv).all()
    np.testing.assert_allclose(vv, vv.swapaxes(-2, -1), rtol=2e-4, atol=2e-4)


def assert_bitwise_symmetric(matrix, label):
    """Check both triangles, including the sign of zero. Reject nonfinite pairs."""
    a = np.asarray(matrix)
    assert a.ndim == 2 and a.shape[0] == a.shape[1], label
    assert np.isfinite(a).all(), label
    assert a.tobytes() == a.T.tobytes(), f"{label}: max skew {np.max(np.abs(a - a.T))}"
