"""StarkLineModel: hydrogen-like lines in B and a static electric field at any angle."""

import numpy as np
import pytest

import zeemanpb as zpb
from zeemanpb.constants import ELECTRON_MASS_U
from zeemanpb.stark import STARK_CM_PER_V_M


def _binned(k, s, centres, tol=1e-6):
    return np.array([s[np.abs(k - c) < tol].sum() for c in centres])


@pytest.mark.parametrize("ion,nu,nl,B", [("D I", 3, 2, 1.0), ("He II", 4, 3, 2.0)])
@pytest.mark.parametrize("theta", [90.0, 35.0, 0.0])
@pytest.mark.parametrize("pol", ["all", "none"])
def test_zero_field_equals_b_only_model(ion, nu, nl, B, theta, pol):
    stark = zpb.StarkLineModel(ion, nu, nl)
    b_only = zpb.LineModel(zpb.hydrogen_like(ion).transition(nu, nl))
    a = stark.discrete_spectrum(B, 0.0, theta_deg=theta, phi_deg=20.0, polarization=pol)
    b = b_only.discrete_spectrum(B, theta_deg=theta, polarization=pol)
    centres = np.unique(np.round(b.wavenumber_cm, 5))
    np.testing.assert_allclose(_binned(a.wavenumber_cm, a.strength, centres),
                               _binned(b.wavenumber_cm, b.strength, centres), rtol=1e-10, atol=1e-12)
    assert a.strength.sum() == pytest.approx(b.strength.sum(), rel=1e-12)


def test_linear_stark_limit():
    """B = 0 and F large: upper levels (3/2) n k e a_mu F / Z, k = n1 - n2 = -(n-1) .. n-1."""
    ion, n, F = zpb.hydrogen_like("D I"), 3, 3e8                     # Stark >> fine structure
    model = zpb.StarkLineModel(ion, n, 2)
    p = model._parts[0]
    E = np.linalg.eigvalsh(p["H0"] + F * p["Zf"])
    unit = 1.5 * n * STARK_CM_PER_V_M * (1 + ELECTRON_MASS_U / ion.mass_amu) * F / ion.Z
    k = np.round(E / unit)
    assert np.max(np.abs(E / unit - k)) < 2e-3                        # fine structure / Stark ~ 1e-3
    assert sorted(set(k.astype(int))) == list(range(-(n - 1), n))


def test_field_direction_invariance_without_b():
    """At B = 0 only the angle between F and the line of sight matters."""
    model = zpb.StarkLineModel("D I", 3, 2)
    a = model.discrete_spectrum(0.0, 1e6, field_angle_deg=0.0, theta_deg=0.0, polarization="all")   # F along k
    b = model.discrete_spectrum(0.0, 1e6, field_angle_deg=90.0, theta_deg=90.0, phi_deg=0.0)         # F along k
    assert np.sum(a.strength * a.wavenumber_cm) / a.strength.sum() == pytest.approx(
        np.sum(b.strength * b.wavenumber_cm) / b.strength.sum(), abs=1e-9)
    assert a.strength.sum() == pytest.approx(b.strength.sum(), rel=1e-12)


def test_unpolarized_is_sum_of_two_crossed_polarizers():
    model = zpb.StarkLineModel("He II", 4, 3)
    kw = dict(B=2.0, F=2e6, field_angle_deg=60.0, theta_deg=70.0, phi_deg=25.0)
    total = model.discrete_spectrum(**kw, polarization="all").strength
    s0, s90 = model.discrete_spectrum(**kw, polarization=0.0).strength, model.discrete_spectrum(**kw, polarization=90.0).strength
    s30, s120 = model.discrete_spectrum(**kw, polarization=30.0).strength, model.discrete_spectrum(**kw, polarization=120.0).strength
    np.testing.assert_allclose(s0 + s90, total, atol=1e-12 * total.max())
    np.testing.assert_allclose(s30 + s120, total, atol=1e-12 * total.max())


def test_fixed_length_and_cache():
    model = zpb.StarkLineModel("D I", 3, 2)
    assert len(model.discrete_spectrum(1.0, 0.0).wavenumber_cm) == len(model.discrete_spectrum(2.0, 1e6, 30.0).wavenumber_cm) == len(model)
    first = model.amplitudes(2.0, 1e6, 30.0)
    assert model.amplitudes(2.0, 1e6, 30.0) is first


def test_spectrum_runs():
    model = zpb.StarkLineModel("D I", 3, 2)
    wl = np.linspace(6555, 6566, 1500)
    I = model.spectrum(wl, B=2.0, F=1e6, field_angle_deg=90.0, theta_deg=80.0, Ti_eV=10.0)
    assert np.all(np.isfinite(I)) and I.max() > 0

def test_nearly_extinguished_longitudinal_dipoles():
    model = zpb.StarkLineModel("D I", 3, 2)
    _, x, y, z, _ = model.amplitudes(1.0)
    longitudinal = (abs(x) + abs(y) < 1e-20) & (abs(z) > 1e-3)
    assert np.any(longitudinal)
    theta = 1e-7
    s = model.discrete_spectrum(1.0, theta_deg=theta).strength
    expected = (np.sin(np.deg2rad(theta)) * z[longitudinal]) ** 2
    np.testing.assert_allclose(s[longitudinal], expected, atol=0, rtol=1e-10)
