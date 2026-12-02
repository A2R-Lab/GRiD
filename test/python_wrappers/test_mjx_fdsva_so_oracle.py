"""Run the developer suite's go2 MuJoCo-convention FD Hessian oracle in the receipt.

Import the original fixture and case so both entry points exercise the same
production build options, input batches, four tensors and tolerances.
"""
import pytest

from bindings.tests.test_mujoco_kernel import (
    go2_floating as go2_floating,
    test_native_mjx_plant_step_hessian_matches_oracle as test_native_mjx_plant_step_hessian_matches_oracle,
    test_native_mjx_fdsva_so_matches_oracle as test_native_mjx_fdsva_so_matches_oracle,
)

pytestmark = pytest.mark.python_wrappers
