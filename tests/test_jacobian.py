"""Profile Jacobians (line_profile_jacobian, LineModel / StarkLineModel.spectrum_and_jacobian).

Every derivative is compared with a Richardson-extrapolated central difference of the
profile itself, which is accurate to about 1e-9 of the largest derivative here.
"""

import numpy as np
import pytest
from scipy.optimize import least_squares

import zeemanpb as zpb

TOL = 2e-6                     # of the largest |derivative|
STEP = {"Ti_eV": 1e-3, "v_los_kms": 2e-2, "theta_deg": 1e-2, "polarizer_angle_deg": 1e-2,
        "instrument_fwhm_A": 1e-4, "lorentz_fwhm_A": 1e-4}

MODELS = {
    "He I 5876": (lambda: zpb.LineModel("He I 5876"), np.linspace(5873, 5879, 3000), 2.0),
    "C VI 8-7": (lambda: zpb.LineModel(zpb.hydrogen_like("C VI").transition(8, 7)), np.linspace(5285, 5296, 4000), 300.0),
}


@pytest.fixture(scope="module", params=list(MODELS))
def case(request):
    make, wl, Ti = MODELS[request.param]
    return make(), wl, Ti


def _numerical(f, x0, h):
    """Richardson-extrapolated central difference."""
    d1 = (f(x0 + h) - f(x0 - h)) / (2 * h)
    d2 = (f(x0 + h / 2) - f(x0 - h / 2)) / h
    return (4 * d2 - d1) / 3


def _check(model, wl, base, wrt, scale=None):
    I, J = model.spectrum_and_jacobian(wl, wrt=wrt, **base)
    # the same profile; spectrum() may pick the direct sum, which agrees with split to ~1e-11
    assert np.max(np.abs(I - model.spectrum(wl, **base))) < 1e-10 * I.max()
    assert J.shape == wl.shape + (len(wrt),)
    for k, name in enumerate(wrt):
        if name == "polarizer_angle_deg":
            x0 = base["polarization"].angle_deg
            f = lambda x: model.spectrum(wl, **dict(base, polarization=zpb.Polarizer(x)))
        else:
            x0 = base[name]
            f = lambda x: model.spectrum(wl, **dict(base, **{name: x}))
        h = STEP[name] * (scale.get(name, 1.0) if scale else 1.0)
        num = _numerical(f, x0, h)
        assert np.max(np.abs(J[:, k] - num)) < TOL * np.max(np.abs(num)), name


def test_voigt_parameters(case):
    model, wl, Ti = case
    base = dict(B=2.5, theta_deg=60, Ti_eV=Ti, instrument_fwhm_A=0.03, lorentz_fwhm_A=0.02, v_los_kms=5.0)
    _check(model, wl, base, ("Ti_eV", "v_los_kms", "theta_deg", "instrument_fwhm_A", "lorentz_fwhm_A"),
           scale={"Ti_eV": Ti})


def test_gaussian_with_polarizer(case):
    model, wl, Ti = case
    base = dict(B=2.5, theta_deg=70, Ti_eV=Ti, polarization=zpb.Polarizer(30.0), v_los_kms=-3.0)
    _check(model, wl, base, ("Ti_eV", "v_los_kms", "theta_deg", "polarizer_angle_deg"), scale={"Ti_eV": Ti})


@pytest.mark.parametrize("polarization", ["pi", "sigma", "sigma+"])
def test_selected_polarizations(polarization):
    model, wl = zpb.LineModel("He I 5876"), np.linspace(5873, 5879, 3000)
    _check(model, wl, dict(B=3.0, theta_deg=50, Ti_eV=2.0, polarization=polarization), ("theta_deg", "Ti_eV"))


def test_normalized_profile():
    model, wl = zpb.LineModel("He I 5876"), np.linspace(5873, 5879, 3000)
    base = dict(B=3.0, theta_deg=40, Ti_eV=2.0, instrument_fwhm_A=0.02, normalize=True)
    _check(model, wl, base, ("Ti_eV", "theta_deg", "instrument_fwhm_A"))


@pytest.mark.parametrize("instrument", [zpb.GaussianSum([0.0, 0.25], [0.08, 0.10], [1.0, 0.15]),
                                        zpb.TrapezoidInstrument(0.06, 0.16)], ids=["gaussian sum", "trapezoid"])
def test_with_instrument_function(instrument):
    model, wl = zpb.LineModel("He I 5876"), np.linspace(5873, 5879, 3000)
    base = dict(B=3.0, theta_deg=60, Ti_eV=0.5, v_los_kms=2.0, instrument=instrument)
    _check(model, wl, base, ("Ti_eV", "v_los_kms", "theta_deg"))


def test_descending_grid():
    model, wl = zpb.LineModel("He I 5876"), np.linspace(5873, 5879, 3000)
    base = dict(B=3.0, theta_deg=60, Ti_eV=2.0, lorentz_fwhm_A=0.02)
    wrt = ("Ti_eV", "lorentz_fwhm_A", "theta_deg")
    I, J = model.spectrum_and_jacobian(wl, wrt=wrt, **base)
    Id, Jd = model.spectrum_and_jacobian(wl[::-1], wrt=wrt, **base)
    assert np.max(np.abs(Id[::-1] - I)) < 1e-12 * I.max()
    assert np.max(np.abs(Jd[::-1] - J)) < 1e-10 * np.abs(J).max()


def test_non_uniform_grid_gaussian():
    """Direct summation on any grid, against the split rows on a uniform one."""
    model = zpb.LineModel("He I 5876")
    rng = np.random.default_rng(4)
    wl = np.sort(rng.uniform(5873, 5879, 2500))
    base = dict(B=3.0, theta_deg=60, Ti_eV=2.0, v_los_kms=4.0, instrument_fwhm_A=0.02)
    _check(model, wl, base, ("Ti_eV", "v_los_kms", "theta_deg", "instrument_fwhm_A"))
    uniform = np.linspace(5873, 5879, 3000)
    c = model.components(3.0)
    wrt = ("Ti_eV", "v_los_kms", "theta_deg")
    opts = dict(Ti_eV=2.0, theta_deg=60, v_los_kms=4.0)
    I_split, J_split = zpb.line_profile_jacobian(c, uniform, wrt=wrt, **opts)
    I_direct, J_direct = zpb.line_profile_jacobian(c, uniform + 1e-7 * rng.uniform(size=uniform.size), wrt=wrt, **opts)
    assert np.max(np.abs(J_direct - J_split)) < 1e-4 * np.abs(J_split).max()   # grids differ by 1e-7 A


@pytest.mark.parametrize("n_points", [60, 3000])
def test_direct_and_split_agree(n_points):
    """Small problems take the direct sum under "auto"; both methods give the same rows."""
    c = zpb.LineModel("C III 4647").components(2.24)
    wl = np.linspace(4645.8, 4653.3, n_points)
    wrt = ("theta_deg", "Ti_eV", "v_los_kms", "instrument_fwhm_A")
    opts = dict(Ti_eV=17.0, theta_deg=70.0, v_los_kms=2.0, instrument_fwhm_A=0.2, wrt=wrt)
    I_d, J_d = zpb.line_profile_jacobian(c, wl, method="direct", **opts)
    I_s, J_s = zpb.line_profile_jacobian(c, wl, method="split", **opts)
    I_a, J_a = zpb.line_profile_jacobian(c, wl, **opts)
    assert np.max(np.abs(I_d - I_s)) < 1e-10 * I_d.max()
    assert np.max(np.abs(J_d - J_s)) < 1e-10 * np.abs(J_d).max()
    assert np.array_equal(J_a, J_d if n_points == 60 else J_s)


def test_stark_profile_parameters():
    stark = zpb.StarkLineModel("D I", 3, 2)
    wl = np.linspace(6558, 6564, 3000)
    base = dict(B=2.0, F=1e5, theta_deg=80, Ti_eV=5.0, v_los_kms=3.0, lorentz_fwhm_A=0.05)
    wrt = ("Ti_eV", "v_los_kms", "lorentz_fwhm_A")
    I, J = stark.spectrum_and_jacobian(wl, wrt=wrt, **base)
    for k, name in enumerate(wrt):
        num = _numerical(lambda x: stark.spectrum(wl, **dict(base, **{name: x})), base[name], STEP[name])
        assert np.max(np.abs(J[:, k] - num)) < TOL * np.max(np.abs(num)), name
    with pytest.raises(ValueError, match="theta_deg"):
        stark.spectrum_and_jacobian(wl, wrt=("theta_deg",), **base)


@pytest.mark.parametrize("descending", [False, True])
def test_narrow_lorentzian_on_uniform_grid(descending):
    model = zpb.LineModel("He I 5876")
    wl = np.linspace(5873, 5879, 1000)
    if descending:
        wl = wl[::-1]
    base = dict(B=2.5, Ti_eV=2.0, v_los_kms=2.0, theta_deg=50.0,
                instrument_fwhm_A=0.03, lorentz_fwhm_A=1e-6)
    _check(model, wl, base, tuple(base)[1:], scale={"lorentz_fwhm_A": 0.005})


def test_repeated_lorentzian_column():
    model = zpb.LineModel("He I 5876")
    wl = np.linspace(5873, 5879, 1000)
    _, J = model.spectrum_and_jacobian(wl, B=2.5, Ti_eV=2, lorentz_fwhm_A=0.1,
                                       wrt=("lorentz_fwhm_A", "Ti_eV", "lorentz_fwhm_A"))
    assert np.abs(J[:, 0]).max() > 0
    np.testing.assert_array_equal(J[:, 0], J[:, 2])


def test_fit_with_jacobian():
    model = zpb.LineModel("He I 5876")
    wl = np.linspace(5873, 5879, 1500)
    truth = dict(B=3.0, Ti_eV=2.4, v_los_kms=6.0)
    rng = np.random.default_rng(5)
    data = 2.0 * model.spectrum(wl, theta_deg=60, instrument_fwhm_A=0.02, **truth) + 0.1
    data = data + 1e-3 * data.max() * rng.standard_normal(wl.size)
    wrt = ("Ti_eV", "v_los_kms")

    def residual(p):
        Ti, v, area, background = p
        return area * model.spectrum(wl, B=3.0, Ti_eV=Ti, v_los_kms=v, theta_deg=60, instrument_fwhm_A=0.02) + background - data

    def jacobian(p):
        Ti, v, area, background = p
        I, J = model.spectrum_and_jacobian(wl, B=3.0, Ti_eV=Ti, v_los_kms=v, theta_deg=60,
                                           instrument_fwhm_A=0.02, wrt=wrt)
        return np.column_stack([area * J, I, np.ones_like(I)])

    x0 = [1.5, 0.0, 1.0, 0.0]
    with_jac = least_squares(residual, x0, jac=jacobian)
    with_fd = least_squares(residual, x0)
    assert with_jac.success and with_fd.success
    assert np.allclose(with_jac.x, with_fd.x, rtol=1e-5, atol=1e-6)
    assert abs(with_jac.x[0] - 2.4) < 0.05 and abs(with_jac.x[1] - 6.0) < 0.2


def test_errors():
    model, wl = zpb.LineModel("He I 5876"), np.linspace(5873, 5879, 1000)
    with pytest.raises(ValueError, match="cannot differentiate"):
        model.spectrum_and_jacobian(wl, B=3.0, Ti_eV=2.0, wrt=("B",))
    with pytest.raises(ValueError, match="Polarizer"):
        model.spectrum_and_jacobian(wl, B=3.0, Ti_eV=2.0, wrt=("polarizer_angle_deg",))
    with pytest.raises(ValueError, match="positive Lorentzian"):
        model.spectrum_and_jacobian(wl, B=3.0, Ti_eV=2.0, wrt=("lorentz_fwhm_A",))
    rng = np.random.default_rng(6)
    with pytest.raises(ValueError, match="uniform"):
        model.spectrum_and_jacobian(np.sort(rng.uniform(5873, 5879, 1000)), B=3.0, Ti_eV=2.0,
                                    lorentz_fwhm_A=0.02, wrt=("Ti_eV",))
    with pytest.raises(ValueError, match="Doppler or Gaussian"):
        model.spectrum_and_jacobian(wl, B=3.0, lorentz_fwhm_A=0.02, wrt=("lorentz_fwhm_A",))
    with pytest.raises(ValueError, match="method"):
        model.spectrum_and_jacobian(wl, B=3.0, Ti_eV=2.0, method="fast")
    with pytest.raises(ValueError, match="Gaussian profiles"):
        model.spectrum_and_jacobian(wl, B=3.0, Ti_eV=2.0, lorentz_fwhm_A=0.02, method="direct")
