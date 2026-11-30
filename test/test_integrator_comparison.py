"""CPU regressions for data that must never pass the CUDA numerical gates."""
import numpy as np
import pytest

from test.cuda_equivalents.test_cuda_integrator_equivalence import _assert_close_scaled
from test.cuda_equivalents.test_cuda_second_order_fallback import _assert_allclose_with_optional_norm_guard


@pytest.mark.parametrize("compare", [_assert_close_scaled, _assert_allclose_with_optional_norm_guard])
@pytest.mark.parametrize("actual,expected", [
    ([np.nan, 1], [0, 1]), ([np.nan, 1], [np.nan, 1]),
    ([np.inf, 1], [np.inf, 1]), ([0, 1], [0, np.inf]),
    ([[1, 2]], [[1, 2], [1, 2]]),
])
def test_guard_rejects_invalid_inputs(compare, actual, expected):
    with pytest.raises(AssertionError):
        compare(actual, expected, rtol=1e-5, atol=1e-6, norm_rtol=1e-2, err_msg="fixture")


@pytest.mark.parametrize("compare", [_assert_close_scaled, _assert_allclose_with_optional_norm_guard])
def test_guard_still_accepts_finite_norm_only_match(compare):
    compare([0.001, 1.0], [0.0, 1.0], rtol=1e-5, atol=1e-6, norm_rtol=1e-2, err_msg="fixture")
