"""method="split" (Gaussian splitting + one FFT convolution) against the direct methods.

Split reorders the arithmetic and is exact up to FFT round-off, so every case is
held to TOL of the peak against an independent reference: the direct Gaussian sum
for Gaussian profiles, scipy's Voigt per component for Voigt profiles.
"""

import numpy as np
import pytest
from scipy.integrate import trapezoid

import zeemanpb as zpb
from zeemanpb import broadening

TOL = 5e-11                    # of the peak; the measured worst case is ~1.5e-11

LINES = {
    "He I 5876": lambda: zpb.ls_line("He I 5876"),
    "C III 4647": lambda: zpb.ls_line("C III 4647"),
    "D I 3-2": lambda: zpb.hydrogen_like("D I").transition(3, 2),
    "C VI 8-7": lambda: zpb.hydrogen_like("C VI").transition(8, 7),
}
PROFILES = {                   # line_profile options; "lorentz_fwhm_A" > 0 means a Voigt profile
    "doppler": dict(Ti_eV=5.0),
    "cold, wide grid": dict(Ti_eV=0.5),
    "doppler + instrument": dict(Ti_eV=20.0, instrument_fwhm_A=0.3),
    "instrument only": dict(instrument_fwhm_A=0.2),
    "voigt narrow L": dict(Ti_eV=5.0, lorentz_fwhm_A=0.02),
    "voigt wide L": dict(Ti_eV=50.0, lorentz_fwhm_A=0.5, instrument_fwhm_A=0.1),
    "voigt, instrument only": dict(instrument_fwhm_A=0.1, lorentz_fwhm_A=0.1),
}
GRIDS = {                      # (half window [A], points): coarse (dx > sigma), fine, very fine
    "coarse": (3.0, 60),
    "fine": (4.0, 400),
    "very fine": (4.0, 4000),
}


def _components(line, B=3.0):
    tr = LINES[line]()
    return tr.components(B)


def _centre(c):
    return float(np.average(c.wavelength_A(True), weights=c.strength))


def _reference(c, wl, **kw):
    """Direct sum for Gaussian profiles; scipy's Voigt per component for Voigt profiles."""
    if kw.get("lorentz_fwhm_A", 0.0) > 0:
        return zpb.line_profile(c, wl, method="direct", use_fft=False, **kw)
    return zpb.line_profile(c, wl, method="direct", **kw)


def _err(a, ref):
    return np.max(np.abs(a - ref)) / ref.max()


@pytest.fixture(scope="module")
def components():
    return {name: _components(name) for name in LINES}


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("line", LINES)
def test_split_matches_reference(components, line, profile, grid):
    c = components[line]
    half, n = GRIDS[grid]
    lam0 = _centre(c)
    wl = np.linspace(lam0 - half, lam0 + half, n)
    kw = dict(theta_deg=60.0, **PROFILES[profile])
    ref = _reference(c, wl, **kw)
    split = zpb.line_profile(c, wl, method="split", **kw)
    assert ref.max() > 0
    assert _err(split, ref) < TOL


@pytest.mark.parametrize("kw", [dict(Ti_eV=5.0), dict(Ti_eV=5.0, lorentz_fwhm_A=0.1)])
@pytest.mark.parametrize("option", [
    dict(polarization="pi"), dict(polarization="sigma"), dict(theta_deg=0.0, polarization="sigma"),
    dict(v_los_kms=-80.0), dict(air=False), dict(mass_amu=4.0),
])
def test_split_profile_options(components, kw, option):
    c = components["He I 5876"]
    lam0 = _centre(c) if option.get("air", True) else float(np.average(c.wavelength_A(False), weights=c.strength))
    wl = np.linspace(lam0 - 4.0, lam0 + 4.0, 1000)
    kw = {**kw, **option}
    ref = _reference(c, wl, **kw)
    assert _err(zpb.line_profile(c, wl, method="split", **kw), ref) < TOL


@pytest.mark.parametrize("kw", [dict(Ti_eV=5.0), dict(Ti_eV=5.0, lorentz_fwhm_A=0.1)])
def test_split_grid_shapes(components, kw):
    """Descending and 2-D grids, normalization, and a grid off to one side of the line."""
    c = components["C III 4647"]
    lam0 = _centre(c)
    wl = np.linspace(lam0 - 3.0, lam0 + 3.0, 1200)
    ref = _reference(c, wl, **kw)
    assert _err(zpb.line_profile(c, wl[::-1], method="split", **kw)[::-1], ref) < TOL
    assert _err(zpb.line_profile(c, wl.reshape(30, 40), method="split", **kw).ravel(), ref) < TOL
    norm = zpb.line_profile(c, wl, method="split", normalize=True, **kw)
    assert trapezoid(norm, wl) == pytest.approx(1.0, rel=1e-12)
    side = np.linspace(lam0 + 1.0, lam0 + 6.0, 500)             # line centre outside the grid
    ref_side = _reference(c, side, **kw)
    assert np.max(np.abs(zpb.line_profile(c, side, method="split", **kw) - ref_side)) < TOL * ref.max()


def test_split_far_grid_is_zero(components):
    c = components["He I 5876"]
    wl = np.linspace(6000.0, 6010.0, 300)
    assert zpb.line_profile(c, wl, Ti_eV=5.0, method="split").max() == 0.0


def test_split_area(components):
    """The integral equals the sum of the weighted strengths (Gaussian and Voigt)."""
    c = components["C VI 8-7"]
    lam0 = _centre(c)
    total = c.weighted(60.0).sum()
    wl = np.linspace(lam0 - 10.0, lam0 + 10.0, 8001)
    g = zpb.line_profile(c, wl, Ti_eV=5.0, theta_deg=60.0, method="split")
    assert trapezoid(g, wl) == pytest.approx(total, rel=1e-10)
    wl = np.linspace(lam0 - 2000.0, lam0 + 2000.0, 400001)     # Lorentzian wings: wide window
    v = zpb.line_profile(c, wl, Ti_eV=5.0, lorentz_fwhm_A=0.05, theta_deg=60.0, method="split")
    assert trapezoid(v, wl) == pytest.approx(total, rel=1e-4)


@pytest.mark.parametrize("fft_cost", [0.0, broadening.SPLIT_FFT_COST, 1e9])
@pytest.mark.parametrize("gamma", [0.0, 0.03])
@pytest.mark.parametrize("seed", range(4))
def test_split_width_groups(monkeypatch, fft_cost, gamma, seed):
    """Random components with widths spread by up to 4x: many width groups (fft_cost = 0),
    one wide group (1e9) and the cost-chosen split all match the reference."""
    monkeypatch.setattr(broadening, "SPLIT_FFT_COST", fft_cost)
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 300))
    centre = 5000.0 + rng.normal(0.0, 1.0, n)
    weight = rng.random(n)
    sigma = 0.02 + 0.06 * rng.random(n)
    grid = np.linspace(4994.0, 5006.0, int(rng.integers(50, 3000)))
    if gamma == 0:
        ref = broadening._gaussian_sum(grid, centre, weight, sigma)
    else:
        ref = broadening._voigt_direct(grid, centre, weight, sigma, gamma)
    out = broadening._split_fft(grid, centre, weight, sigma, gamma)
    assert _err(out, ref) < TOL


@pytest.mark.parametrize("use_numexpr", [True, False])
@pytest.mark.parametrize("gamma", [0.0, 0.05])
def test_split_numpy_and_numexpr_paths(monkeypatch, components, use_numexpr, gamma):
    if use_numexpr:
        pytest.importorskip("numexpr")
        monkeypatch.setattr(broadening, "NUMEXPR_MIN_ELEMENTS", 1)
    else:
        monkeypatch.setattr(broadening, "_numexpr", None)
    c = components["C VI 8-7"]
    lam0 = _centre(c)
    wl = np.linspace(lam0 - 3.0, lam0 + 3.0, 2000)
    kw = dict(Ti_eV=1.0, lorentz_fwhm_A=2 * gamma)
    assert _err(zpb.line_profile(c, wl, method="split", **kw), _reference(c, wl, **kw)) < TOL


def test_split_falls_back_off_uniform_grids(components):
    """Non-uniform grids, single points and use_fft=False give exactly the direct result."""
    c = components["He I 5876"]
    lam0 = _centre(c)
    rng = np.random.default_rng(0)
    for wl in (np.sort(lam0 + rng.uniform(-3, 3, 500)), np.array([lam0])):
        for kw in (dict(Ti_eV=5.0), dict(Ti_eV=5.0, lorentz_fwhm_A=0.1)):
            assert np.array_equal(zpb.line_profile(c, wl, method="split", **kw),
                                  zpb.line_profile(c, wl, method="direct", **kw))
    wl = np.linspace(lam0 - 3, lam0 + 3, 500)
    kw = dict(Ti_eV=5.0, lorentz_fwhm_A=0.1, use_fft=False)
    assert np.array_equal(zpb.line_profile(c, wl, method="split", **kw),
                          zpb.line_profile(c, wl, method="direct", **kw))
    lorentz = dict(lorentz_fwhm_A=0.1)                            # no Gaussian part: Lorentzian sum
    assert np.array_equal(zpb.line_profile(c, wl, method="split", **lorentz),
                          zpb.line_profile(c, wl, method="direct", **lorentz))


def test_auto_method_choice(components):
    """auto: split for Voigt profiles and large Gaussian ones, direct for small Gaussian ones."""
    c = components["He I 5876"]
    lam0 = _centre(c)
    small = np.linspace(lam0 - 3, lam0 + 3, 200)
    assert len(small) * len(c.strength) < broadening.SPLIT_AUTO_ELEMENTS
    for wl, kw, expect in ((small, dict(Ti_eV=5.0), "direct"),
                           (small, dict(Ti_eV=5.0, lorentz_fwhm_A=0.1), "split")):
        assert np.array_equal(zpb.line_profile(c, wl, **kw), zpb.line_profile(c, wl, method=expect, **kw))
    big = components["C VI 8-7"]
    wl = np.linspace(_centre(big) - 3, _centre(big) + 3, 4000)
    assert np.array_equal(zpb.line_profile(big, wl, Ti_eV=5.0),
                          zpb.line_profile(big, wl, Ti_eV=5.0, method="split"))


def test_method_through_models():
    model = zpb.LineModel("C III 4647")
    wl = np.linspace(4640, 4655, 800)
    kw = dict(B=2.5, Ti_eV=5.0, theta_deg=70.0, lorentz_fwhm_A=0.05)
    ref = model.spectrum(wl, method="direct", use_fft=False, **kw)
    assert _err(model.spectrum(wl, method="split", **kw), ref) < TOL
    stark = zpb.StarkLineModel("C VI", 8, 7)
    wl = np.linspace(5288.0, 5296.0, 1500)
    kw = dict(B=3.0, F=1e6, Ti_eV=5.0, theta_deg=60.0)
    ref = stark.spectrum(wl, method="direct", **kw)
    assert ref.max() > 0
    assert _err(stark.spectrum(wl, method="split", **kw), ref) < TOL


def test_invalid_method(components):
    with pytest.raises(ValueError):
        zpb.line_profile(components["He I 5876"], np.linspace(5870, 5880, 10), Ti_eV=5.0, method="fast")
