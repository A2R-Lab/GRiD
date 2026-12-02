"""Validate the generated cooperative self-clearance kernel in the GPU receipt."""
import pytest

pytestmark = pytest.mark.python_wrappers


def test_branched_self_clearance():
    from test.diagnostics.branched_clearance import main

    main()


def test_excluded_self_clearance():
    from test.diagnostics.excluded_clearance import main

    main()
