"""Run the native go2 MuJoCo-coordinate dynamics and step Hessian checks in the receipt.

Import the original fixture and case so both entry points exercise the same
production registration and numerical oracles.
"""
import pytest

from bindings.tests.test_mujoco_kernel import (
    go2_floating as go2_floating,
    test_native_mjx_plant_step_hessian_matches_oracle as test_native_mjx_plant_step_hessian_matches_oracle,
    test_native_mjx_fdsva_so_matches_oracle as test_native_mjx_fdsva_so_matches_oracle,
)

pytestmark = pytest.mark.python_wrappers
