"""Line profiles: area, polarization and the fast paths against scipy's Voigt."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

import zeemanpb as zpb


def test_profile_area_and_polarization():
    c = zpb.ls_line("He I 5876").components(2.0)
    wl = np.linspace(5870, 5882, 20000)
    I = zpb.line_profile(c, wl, Ti_eV=10.0, theta_deg=90.0)
    assert trapezoid(I, wl) == pytest.approx(c.weighted(90.0).sum(), rel=1e-4)
    I_pi = zpb.line_profile(c, wl, Ti_eV=10.0, theta_deg=90.0, polarization="pi")
    I_sigma = zpb.line_profile(c, wl, Ti_eV=10.0, theta_deg=90.0, polarization="sigma")
    assert I_pi + I_sigma == pytest.approx(I, rel=1e-9, abs=1e-12)
    assert zpb.line_profile(c, wl, Ti_eV=10.0, theta_deg=0.0, polarization="pi").max() == 0.0   # no pi along B
    with pytest.raises(ValueError):
        zpb.line_profile(c, wl, Ti_eV=10.0, polarization="circular")


@pytest.mark.parametrize("kw", [dict(Ti_eV=3.0), dict(lorentz_fwhm_A=0.05), dict(Ti_eV=3.0, lorentz_fwhm_A=0.05)])
def test_profile_matches_scipy_voigt(kw):
    """Gaussian and Lorentzian fast paths agree with scipy's Voigt profile."""
    from scipy.special import voigt_profile
    from zeemanpb.broadening import doppler_sigma
    c = zpb.ls_line("He I 5876").components(2.0)
    wl = np.linspace(5870, 5882, 4000)
    lam, w = c.wavelength_air_A, c.weighted(90.0)
    sigma = doppler_sigma(lam, kw.get("Ti_eV", 0.0), c.mass_amu)
    ref = sum(wi * voigt_profile(wl - li, si, 0.5 * kw.get("lorentz_fwhm_A", 0.0)) for li, wi, si in zip(lam, w, sigma))
    assert zpb.line_profile(c, wl, **kw) == pytest.approx(ref, rel=1e-10, abs=1e-12 * ref.max())


@pytest.mark.parametrize("grid", ["uniform", "descending", "2d", "nonuniform"])
def test_voigt_fft_matches_direct(grid):
    """FFT convolution (uniform grids) agrees with per-component Voigt evaluation."""
    c = zpb.hydrogen_like("C VI").transition(8, 7).components(2.5)
    wl = np.linspace(5285, 5296, 3000)
    if grid == "descending":
        wl = wl[::-1]
    elif grid == "2d":
        wl = wl.reshape(30, 100)
    elif grid == "nonuniform":
        wl = np.sort(np.random.default_rng(0).uniform(5285, 5296, 3000))
    for kw in (dict(Ti_eV=300.0, lorentz_fwhm_A=0.05), dict(Ti_eV=5.0, lorentz_fwhm_A=0.4, v_los_kms=30.0)):
        fast = zpb.line_profile(c, wl, theta_deg=60.0, **kw)
        ref = zpb.line_profile(c, wl, theta_deg=60.0, use_fft=False, **kw)
        assert fast.shape == wl.shape
        assert fast == pytest.approx(ref, rel=1e-10, abs=1e-11 * ref.max())


def test_gaussian_paths_agree(monkeypatch):
    """numexpr and numpy Gaussian sums agree; components far outside the grid contribute nothing."""
    from zeemanpb import broadening as profile
    c = zpb.hydrogen_like("C VI").transition(8, 7).components(2.5)
    wl = np.linspace(5288, 5292, 2000)
    a = zpb.line_profile(c, wl, Ti_eV=20.0)
    monkeypatch.setattr(profile, "_numexpr", None)
    b = zpb.line_profile(c, wl, Ti_eV=20.0)
    assert a == pytest.approx(b, rel=1e-13, abs=1e-15 * b.max())
    assert zpb.line_profile(c, wl + 100.0, Ti_eV=1.0).max() == 0.0


@pytest.mark.parametrize("use_numexpr", [True, False])
def test_far_tails_clamped_exp(monkeypatch, use_numexpr):
    """Narrow lines on a wide grid (exp arguments far below -745, clamped for speed) match scipy's Voigt."""
    from scipy.special import voigt_profile
    from zeemanpb import broadening
    if not use_numexpr:
        monkeypatch.setattr(broadening, "_numexpr", None)
    monkeypatch.setattr(broadening, "NUMEXPR_MIN_ELEMENTS", 1)       # force numexpr for every block
    c = zpb.ls_line("C III 4647").components(2.1)
    wl = np.linspace(4600, 4700, 6000)                                # ~500 sigma wide at 1 eV
    I = zpb.line_profile(c, wl, Ti_eV=1.0, theta_deg=90.0)
    s = broadening.doppler_sigma(c.wavelength_air_A, 1.0, c.mass_amu)
    ref = sum(w * voigt_profile(wl - x, sg, 0.0) for w, x, sg in zip(c.weighted(90.0), c.wavelength_air_A, s))
    assert I == pytest.approx(ref, rel=1e-10, abs=1e-13 * ref.max())
    assert max(I[0], I[-1]) < 1e-290 * I.max()                         # exp(-700) floor: zero in practice


def test_normalization_is_independent_of_wavelength_order():
    c = zpb.ls_line("He I 5876").components(2.0)
    wl = np.linspace(5870, 5882, 1000)
    baseline = zpb.line_profile(c, wl, Ti_eV=2.0, normalize=True)
    assert trapezoid(baseline, wl) == pytest.approx(1.0)
    for order in (np.arange(wl.size)[::-1], np.random.default_rng(0).permutation(wl.size)):
        profile = zpb.line_profile(c, wl[order], Ti_eV=2.0, normalize=True)
        np.testing.assert_allclose(profile, baseline[order])


@pytest.mark.parametrize("name,value", [
    ("Ti_eV", -1.0), ("Ti_eV", np.nan),
    ("instrument_fwhm_A", -0.1), ("lorentz_fwhm_A", -0.1),
    ("lorentz_fwhm_A", np.inf), ("mass_amu", 0.0),
])
def test_invalid_profile_parameters(name, value):
    c = zpb.ls_line("He I 5876").components(2.0)
    options = {"Ti_eV": 2.0, name: value}
    with pytest.raises(ValueError, match=name):
        zpb.line_profile(c, [5875.0], **options)


@pytest.mark.parametrize("method", ["auto", "direct", "split"])
@pytest.mark.parametrize("lorentz_fwhm_A", [1e-30, 1e-200])
@pytest.mark.filterwarnings("error")
def test_narrow_voigt_avoids_oversized_fft(method, lorentz_fwhm_A):
    c = zpb.ls_line("He I 5876").components(2.0)
    wl = np.linspace(5870, 5882, 300)
    options = dict(Ti_eV=3.0, lorentz_fwhm_A=lorentz_fwhm_A)
    reference = zpb.line_profile(c, wl, use_fft=False, **options)
    np.testing.assert_allclose(zpb.line_profile(c, wl, method=method, **options), reference)
