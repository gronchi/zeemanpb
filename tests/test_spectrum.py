"""Air wavelengths (Peck & Reeder, NIST ranges)."""

import numpy as np
import pytest

import zeemanpb as zpb


def test_vacuum_to_air_nist():
    assert zpb.vacuum_to_air(2000.648) == pytest.approx(2000.000, abs=1e-3)   # NIST ASD example
    assert zpb.vacuum_to_air(6564.614) == pytest.approx(6562.801, abs=1e-3)   # H-alpha
    edges = np.array([1215.67, 2000.0, 20000.0, 40512.0])                      # vacuum outside 2000-20000 A
    np.testing.assert_array_equal(zpb.vacuum_to_air(edges), edges)
