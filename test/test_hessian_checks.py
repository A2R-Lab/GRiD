"""CPU mutations for two blind spots in the release's second-order comparisons."""
import numpy as np
import pytest

from test.cuda_equivalents.cuda_harness import _assert_close
from test.cuda_equivalents.hessian_checks import (
    assert_scalar_step_hessian_rows,
    assert_velocity_hessian_symmetric,
)


def test_small_scalar_coefficient_next_to_large_coefficient():
    nv = 8
    H = np.zeros((2 * nv, 3 * nv, 3 * nv), dtype=np.float32)
    H[nv + 6, 0, 0] = 1.e5
    H[nv + 7, 0, 1] = 1.e-3
    dt = np.float32(.025)
    H[6:nv] = dt * H[nv + 6:]
    assert_scalar_step_hessian_rows(H, dt, "semi_implicit_euler", 6)
    H[7, 0, 1] = 0.
    with pytest.raises(AssertionError):
        assert_scalar_step_hessian_rows(H, dt, "semi_implicit_euler", 6)
    with pytest.raises(AssertionError):
        assert_scalar_step_hessian_rows(H, dt, "euler", 6)


def test_small_velocity_mixed_partial_ignores_unrelated_large_entry():
    vv = np.zeros((2, 2, 2))
    vv[0, 0, 0] = 1.e5
    vv[1, 0, 1] = vv[1, 1, 0] = .001
    assert_velocity_hessian_symmetric(vv)
    vv[1, 1, 0] = 0.
    with pytest.raises(AssertionError):
        assert_velocity_hessian_symmetric(vv)


def test_flagship_position_hessian_does_not_borrow_angular_budget():
    expected = np.zeros((1, 6))
    expected[0, 4] = 1.e3
    actual = expected.copy()
    actual[0, 1] = .01
    with pytest.raises(AssertionError, match="position Hessian"):
        _assert_close("mutated", actual, expected, "go2", "end_effector_pose_hessian", n_leaves=1)


def test_bitwise_cost_check_rejects_one_ulp_signed_zero_and_paired_nan():
    from test.cuda_equivalents.hessian_checks import assert_bitwise_symmetric

    for dtype in (np.float32, np.float64):
        matrix = np.array([[5e3, .001], [.001, 5e3]], dtype=dtype)
        assert_bitwise_symmetric(matrix, 'control')
        for a, b in [(matrix[0, 1], np.nextafter(matrix[0, 1], dtype(1))),
                     (0., -0.), (np.nan, np.nan)]:
            matrix[0, 1], matrix[1, 0] = a, b
            with pytest.raises(AssertionError):
                assert_bitwise_symmetric(matrix, 'mutant')
