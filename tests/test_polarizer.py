"""Polarizer (ideal linear polarizer) and Stokes I, Q, V of the magnetic-only route."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

import zeemanpb as zpb
from zeemanpb import Polarizer

THETAS = (0.0, 35.0, 90.0, 140.0, 180.0)
ANGLES = (0.0, 20.0, 45.0, 90.0, 133.0)


@pytest.fixture(scope="module")
def model():
    return zpb.LineModel("He I 5876")


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("psi", ANGLES)
def test_crossed_polarizers_add_to_unpolarized(model, theta, psi):
    total = model.discrete_spectrum(3.0, theta).strength
    a = model.discrete_spectrum(3.0, theta, Polarizer(psi)).strength
    b = model.discrete_spectrum(3.0, theta, Polarizer(psi + 90.0)).strength
    np.testing.assert_allclose(a + b, total, rtol=1e-13, atol=1e-15)
    assert np.all(a >= 0)


@pytest.mark.parametrize("theta", THETAS)
def test_polarizer_equals_stokes_combination(model, theta):
    k, I, Q, V = model.stokes_discrete(3.0, theta)
    np.testing.assert_allclose(I, model.discrete_spectrum(3.0, theta).strength, rtol=1e-14, atol=0)
    for psi in ANGLES:
        s = model.discrete_spectrum(3.0, theta, Polarizer(psi)).strength
        np.testing.assert_allclose(s, 0.5 * (I + Q * np.cos(2 * np.deg2rad(psi))), rtol=1e-13, atol=1e-15)
    assert np.all(np.abs(Q) <= I + 1e-15) and np.all(np.abs(V) <= I + 1e-15)


def test_known_limits():
    I, Q, V = zpb.stokes_weights(np.array([0, 1, -1]), 90.0)        # across B: linear, no V
    np.testing.assert_allclose([I, Q, V], [[1, 0.5, 0.5], [1, -0.5, -0.5], [0, 0, 0]], atol=1e-15)
    I, Q, V = zpb.stokes_weights(np.array([0, 1, -1]), 0.0)         # along B: sigma fully circular
    np.testing.assert_allclose([I, Q, V], [[0, 1, 1], [0, 0, 0], [0, 1, -1]], atol=1e-15)
    _, _, V180 = zpb.stokes_weights(np.array([1, -1]), 180.0)       # reversed B: V changes sign
    np.testing.assert_allclose(V180, [-1, 1], atol=1e-15)
    w_pi, w_sigma = Polarizer(0.0).class_weights(90.0)               # pi passes, sigma blocked
    assert (w_pi, w_sigma) == pytest.approx((1.0, 0.0), abs=1e-15)
    w_pi, w_sigma = Polarizer(90.0).class_weights(90.0)
    assert (w_pi, w_sigma) == pytest.approx((0.0, 0.5), abs=1e-15)


@pytest.mark.parametrize("theta, psi", [(90.0, 0.0), (60.0, 30.0), (30.0, 75.0), (120.0, 160.0)])
def test_matches_dipole_vectors_of_the_stark_model(theta, psi):
    """At F = 0 the Stark model projects each dipole vector on the polarizer: same profile."""
    stark = zpb.StarkLineModel("C VI", 8, 7)
    line = zpb.LineModel(zpb.hydrogen_like("C VI").transition(8, 7))
    grid = np.linspace(5285.0, 5296.0, 1500)
    a = stark.spectrum(grid, B=2.5, F=0.0, theta_deg=theta, Ti_eV=50.0, polarization=Polarizer(psi))
    b = line.spectrum(grid, B=2.5, theta_deg=theta, Ti_eV=50.0, polarization=Polarizer(psi))
    assert np.max(np.abs(a - b)) < 1e-13 * b.max()
    np.testing.assert_array_equal(a, stark.spectrum(grid, B=2.5, F=0.0, theta_deg=theta, Ti_eV=50.0,
                                                    polarization=psi))


def test_profiles_and_components(model):
    wl = np.linspace(5873.0, 5879.0, 1500)
    kw = dict(Ti_eV=5.0, instrument_fwhm_A=0.05)
    for theta in (20.0, 90.0):
        I, Q, V = model.stokes_spectrum(wl, 3.0, theta, **kw)
        ref = model.spectrum(wl, 3.0, theta, **kw)
        assert np.max(np.abs(I - ref)) < 1e-13 * ref.max()
        for psi in (0.0, 25.0, 90.0):
            pol = model.spectrum(wl, 3.0, theta, polarization=Polarizer(psi), **kw)
            expect = 0.5 * (I + Q * np.cos(2 * np.deg2rad(psi)))
            assert np.max(np.abs(pol - expect)) < 1e-13 * ref.max()
    c = zpb.ls_line("He I 5876").components(3.0)
    direct = zpb.line_profile(c, wl, theta_deg=60.0, polarization=Polarizer(10.0), **kw)
    weighted = c.weighted(60.0, Polarizer(10.0))
    assert np.sum(weighted) > 0
    assert trapezoid(direct, wl) == pytest.approx(np.sum(weighted), rel=1e-6)


def test_options_and_cache(model):
    with pytest.raises(ValueError):
        Polarizer(float("nan"))
    with pytest.raises(TypeError):
        model.stokes_spectrum(np.linspace(5873, 5879, 100), 3.0, normalize=True, Ti_eV=5.0)
    w1 = model.weights(60.0, Polarizer(30.0))
    assert model.weights(60.0, Polarizer(30.0)) is w1                # cached per geometry
    assert hash(Polarizer(30.0)) == hash(Polarizer(30.0))


def test_stark_polarizer_follows_the_ezsss_axes():
    """With an oblique electric field the sense of rotation matters: the polarizer is
    e = cos(psi) e_A + sin(psi) e_B, e_A the projected +B, e_B = (-sin phi, cos phi, 0)."""
    stark = zpb.StarkLineModel("C VI", 8, 7)
    theta, phi = 70.0, 30.0
    kw = dict(B=2.5, F=3e5, field_angle_deg=50.0, theta_deg=theta, phi_deg=phi)
    t, f = np.deg2rad(theta), np.deg2rad(phi)
    e_a = np.array([-np.cos(t) * np.cos(f), -np.cos(t) * np.sin(f), np.sin(t)])
    e_b = np.array([-np.sin(f), np.cos(f), 0.0])
    k = np.array([np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)])
    np.testing.assert_allclose([e_a @ k, e_b @ k, e_a @ e_b], 0.0, atol=1e-15)
    assert e_a @ np.array([0.0, 0.0, 1.0]) > 0                       # towards +B
    _, ax, ay, az, _ = stark.amplitudes(2.5, 3e5, 50.0)
    for psi in (25.0, -25.0, 60.0):
        e = np.cos(np.deg2rad(psi)) * e_a + np.sin(np.deg2rad(psi)) * e_b
        expect = (e[0] * ax + e[2] * az) ** 2 + (e[1] * ay) ** 2
        got = stark.discrete_spectrum(polarization=Polarizer(psi), **kw).strength
        np.testing.assert_allclose(got, expect, rtol=1e-12, atol=1e-14 * expect.max())
    plus = stark.discrete_spectrum(polarization=25.0, **kw).strength
    minus = stark.discrete_spectrum(polarization=-25.0, **kw).strength
    assert np.max(np.abs(plus - minus)) > 1e-2 * plus.max()
