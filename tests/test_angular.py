"""Angular algebra: Wigner symbols, Clebsch-Gordan coefficients and backends."""

import numpy as np
import pytest

import zeemanpb as zpb


def test_wigner_symbols():
    assert zpb.wigner3j(1, 1, 0, 1, -1, 0) == pytest.approx(1 / np.sqrt(3))
    assert zpb.wigner6j(1, 1, 1, 1, 1, 1) == pytest.approx(1 / 6)
    assert zpb.wigner6j(0.5, 0.5, 1, 0.5, 0.5, 0) == pytest.approx(0.5)   # (-1)^(a+b+c)/sqrt((2a+1)(2b+1))
    assert zpb.wigner6j(2, 1, 1, 1, 2, 1) == pytest.approx(-0.22360679774997896)  # = -1/sqrt(20) (sympy)
    s = sum(zpb.clebsch_gordan(2, m1, 1, 1 - m1, 3, 1) ** 2 for m1 in range(-2, 3))   # CG orthonormality
    assert s == pytest.approx(1.0)


def _symbol_grid(two_jmax=12):
    """All 3j (with m) and 6j symbols up to 2j = two_jmax, sampled, doubled arguments."""
    import itertools
    import random
    rng = random.Random(3)
    s3, s6 = [], []
    for a, b, c in itertools.product(range(two_jmax + 1), repeat=3):
        for ma in range(-a, a + 1, 2):
            for mb in range(-b, b + 1, 2):
                s3.append((a, b, c, ma, mb, -ma - mb))
    def tri(a, b, c):
        return abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0
    r = range(two_jmax + 1)
    for a, b, c, d, e, f in itertools.product(r, repeat=6):
        if tri(a, b, c) and tri(a, e, f) and tri(d, b, f) and tri(d, e, c):
            s6.append((a, b, c, d, e, f))
    return rng.sample(s3, 4000), rng.sample(s6, 2000)


def test_angular_backends_agree():
    from zeemanpb import angular
    if angular.set_backend("auto") != "pywigxjpf":
        pytest.skip("pywigxjpf not installed")
    s3, s6 = _symbol_grid()
    fast3 = [angular._wigner3j_doubled(*x) for x in s3]
    fast6 = [angular._wigner6j_doubled(*x) for x in s6]
    try:
        angular.set_backend("exact")
        exact3 = [angular._wigner3j_doubled(*x) for x in s3]
        exact6 = [angular._wigner6j_doubled(*x) for x in s6]
    finally:
        angular.set_backend("auto")
    assert np.max(np.abs(np.subtract(fast3, exact3))) < 1e-15
    assert np.max(np.abs(np.subtract(fast6, exact6))) < 1e-15
    assert sum(v != 0 for v in exact3) > 500 and sum(v != 0 for v in exact6) > 50     # non-trivial sample


def test_angular_exact_backend_and_arguments():
    from fractions import Fraction
    from zeemanpb import angular
    try:
        assert angular.set_backend("exact") == "exact"
        assert zpb.wigner3j(0.5, 0.5, 1, 0.5, -0.5, 0) == pytest.approx(1 / np.sqrt(6))
        assert zpb.wigner3j(Fraction(1, 2), Fraction(1, 2), 1, Fraction(1, 2), Fraction(-1, 2), 0) == \
            zpb.wigner3j(0.5, 0.5, 1, 0.5, -0.5, 0)
    finally:
        angular.set_backend("auto")
    with pytest.raises(ValueError):
        zpb.wigner3j(0.3, 0.5, 1, 0.5, -0.5, 0)
    with pytest.raises(ValueError):
        angular.set_backend("other")
