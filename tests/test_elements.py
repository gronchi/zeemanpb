"""Spectrum names (spectroscopic and charge notation) and hydrogen-like ions of any element."""
import warnings

import numpy as np
import pytest

import zeemanpb as zpb
from zeemanpb.elements import from_roman, to_roman
from zeemanpb.hydrogen_like import MAX_VALIDATED_Z


def test_roman_round_trip():
    for n in range(1, 200):
        assert from_roman(to_roman(n)) == n
    assert to_roman(18) == "XVIII" and to_roman(74) == "LXXIV"
    for bad in ("IIII", "VX", "", "ABC"):
        with pytest.raises(ValueError):
            from_roman(bad)


@pytest.mark.parametrize("text, expect", [
    ("Ar XVIII", ("Ar", 18, 17)), ("Ar17+", ("Ar", 18, 17)), ("Ar 17+", ("Ar", 18, 17)),
    ("ar xviii", ("Ar", 18, 17)), ("C+", ("C", 6, 1)), ("C++", ("C", 6, 2)), ("He", ("He", 2, 0)),
    ("He0+", ("He", 2, 0)), ("D I", ("D", 1, 0)), ("W LXXIV", ("W", 74, 73)),
])
def test_parse_spectrum(text, expect):
    sp = zpb.parse_spectrum(text)
    assert tuple(sp) == expect
    assert zpb.parse_spectrum(sp.name) == sp                 # the name is canonical


@pytest.mark.parametrize("text", ["Xx II", "C VII", "C 6+", "C IIII", "Ar 17", "17+", ""])
def test_parse_spectrum_errors(text):
    with pytest.raises(ValueError):
        zpb.parse_spectrum(text)


def test_both_notations_give_the_same_ion():
    assert zpb.hydrogen_like("C5+") is zpb.hydrogen_like("C VI") is zpb.hydrogen_like("c vi")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = zpb.hydrogen_like("Ar XVIII"), zpb.hydrogen_like("Ar 17+")
    assert (a.name, a.Z, a.mass_amu) == (b.name, b.Z, b.mass_amu) == ("Ar XVIII", 18, 39.95)
    assert a.tested_n_ranges is None
    with pytest.raises(ValueError, match="hydrogen-like"):
        zpb.hydrogen_like("C V")


def test_masses():
    assert zpb.hydrogen_like("D I").mass_amu == pytest.approx(2.013553)        # nuclear mass
    he3 = zpb.hydrogen_like("He II", mass_amu=3.0149)
    assert he3.mass_amu == 3.0149 and he3.tested_n_ranges == zpb.hydrogen_like("He II").tested_n_ranges
    assert zpb.hydrogen_like("He II").mass_amu == 4.0026                       # the table is unchanged
    with pytest.raises(ValueError, match="mass_amu"):
        zpb.hydrogen_like("U XCII")                                             # no tabulated weight
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert zpb.hydrogen_like("U XCII", mass_amu=238.05).Z == 92


def test_high_z_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zpb.hydrogen_like("Ne X")                                               # Z = 10: validated
    with pytest.warns(UserWarning, match="validated range"):
        zpb.hydrogen_like("Na XI")
    assert MAX_VALIDATED_Z == 10


@pytest.mark.parametrize("ion, ritz, tol", [
    ("C VI", (33.73417110, 33.73957711), 1e-5),
    ("Ar XVIII", (3.73109987, 3.73651509), 2e-4),
    ("Fe XXVI", (1.77801471, 1.78344041), 5e-4),
])
def test_lyman_alpha_against_nist(ion, ritz, tol):
    """Lyman alpha at B = 0 against the NIST Ritz wavelengths: the error grows with Z (1s
    Lamb shift underestimated by the fit): about 4e-6 (C VI), 1e-4 (Ar), 3e-4 (Fe)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = zpb.hydrogen_like(ion).transition(2, 1, check_n_range=False).components(0.0)
    lam = np.unique(np.round(c.wavelength_vacuum_A, 8))
    np.testing.assert_allclose(lam[[0, -1]], ritz, rtol=tol)


def test_stark_model_and_nist_accept_charge_notation():
    assert zpb.StarkLineModel("C5+", 8, 7).name == zpb.StarkLineModel("C VI", 8, 7).name
