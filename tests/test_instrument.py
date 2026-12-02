"""Instrument functions (zeemanpb.instrument) in line_profile.

References are independent of the FFT evaluation: a sum of Gaussians is the sum of
shifted, widened direct profiles; other kernels are a brute-force convolution of the
direct profile on a much finer grid; a measured function is checked against the exact
transform of its linear interpolant and against the function it samples.
"""

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.signal import fftconvolve

import zeemanpb as zpb
from zeemanpb.instrument import _e2

LINES = {
    "He I 5876": (lambda: zpb.ls_line("He I 5876").components(3.0), 2.0, 3.0),
    "C VI 8-7": (lambda: zpb.hydrogen_like("C VI").transition(8, 7).components(2.5), 300.0, 6.0),
}
GAUSS_SUM = zpb.GaussianSum(offsets_A=[0.0, 0.08, -0.05], fwhm_A=[0.02, 0.05, 0.03], weights=[1.0, 0.3, 0.1])


@pytest.mark.parametrize("direction", [1, -1])
def test_centroid_of_asymmetric_linear_response(direction):
    x = np.array([0, 0.1, 0.3]) + 5000
    y = np.array([0, 1, 0])
    inst = zpb.MeasuredInstrument(x[::direction], y[::direction])
    # The centroid of this triangle is the mean of its three vertex coordinates.
    assert inst.center_A == pytest.approx(x.mean(), abs=1e-12)
    assert abs(inst.transfer(1e-4).imag) < 1e-14


@pytest.fixture(scope="module", params=list(LINES))
def line(request):
    make, Ti, half = LINES[request.param]
    c = make()
    lc = float(np.average(c.wavelength_A(True), weights=c.strength))
    return c, Ti, np.linspace(lc - half, lc + half, 3000)


def _err(a, ref):
    return np.max(np.abs(a - ref)) / ref.max()


def _brute_force(c, wl, instrument, factor=20, **kw):
    """Direct profile on a grid `factor` times finer (containing `wl`), convolved with the
    kernel averaged over each fine cell (so steps and corners cost no accuracy)."""
    dx = (wl[-1] - wl[0]) / (len(wl) - 1)
    h = dx / factor
    k = int(np.ceil(instrument.half_width_A / h)) + 1
    fine = wl[0] + h * np.arange(-k, (len(wl) - 1) * factor + k + 1)
    S = zpb.line_profile(c, fine, method="direct", **kw)
    if isinstance(instrument, zpb.TrapezoidInstrument):      # exact cell integrals (steps, corners)
        K = np.diff(_trapezoid_cdf(instrument, h * (np.arange(-k, k + 2) - 0.5)))
    else:
        u = (np.arange(32) + 0.5) / 32 - 0.5
        K = instrument.kernel(h * np.arange(-k, k + 1)[:, None] + h * u[None, :]).mean(axis=1) * h
    conv = fftconvolve(S, K, mode="valid")                    # conv[j]: fine point j + k
    return conv[::factor][:len(wl)]


def _trapezoid_cdf(inst, d):
    """Integral of the trapezoid kernel from -inf to d."""
    a, b = 0.5 * (inst.base_A + inst.top_A), 0.5 * (inst.base_A - inst.top_A)
    x = np.clip(np.abs(d), 0.0, 0.5 * inst.base_A)
    h = 1.0 / a                                               # height
    inner = np.minimum(x, 0.5 * inst.top_A) * h               # flat part
    r = np.clip(x - 0.5 * inst.top_A, 0.0, b)                 # into the ramp
    ramp = h * r - 0.5 * h * r * r / b if b > 0 else 0.0
    half = inner + ramp
    return 0.5 + np.sign(d) * half


# ---------------------------------------------------------------- folded shapes

def test_single_gaussian_is_instrument_fwhm():
    c = zpb.ls_line("He I 5876").components(3.0)
    wl = np.linspace(5873, 5879, 2000)
    ref = zpb.line_profile(c, wl, Ti_eV=2.0, instrument_fwhm_A=0.04)
    assert np.array_equal(zpb.line_profile(c, wl, Ti_eV=2.0, instrument=zpb.GaussianInstrument(0.04)), ref)
    shifted = zpb.line_profile(c, wl, Ti_eV=2.0, instrument=zpb.GaussianInstrument(0.04, offset_A=0.1))
    assert _err(shifted, zpb.line_profile(c, wl - 0.1, Ti_eV=2.0, instrument_fwhm_A=0.04)) < 1e-12


def test_voigt_instrument_adds_widths():
    c = zpb.ls_line("He I 5876").components(3.0)
    wl = np.linspace(5873, 5879, 2000)
    ref = zpb.line_profile(c, wl, Ti_eV=2.0, instrument_fwhm_A=0.03, lorentz_fwhm_A=0.05 + 0.02)
    out = zpb.line_profile(c, wl, Ti_eV=2.0, lorentz_fwhm_A=0.05,
                           instrument=zpb.VoigtInstrument(gauss_fwhm_A=0.03, lorentz_fwhm_A=0.02))
    assert _err(out, ref) < 1e-12


def test_instrument_fwhm_and_instrument_combine():
    c = zpb.ls_line("He I 5876").components(3.0)
    wl = np.linspace(5873, 5879, 2000)
    a = zpb.line_profile(c, wl, Ti_eV=2.0, instrument_fwhm_A=0.03, instrument=zpb.GaussianInstrument(0.04))
    b = zpb.line_profile(c, wl, Ti_eV=2.0, instrument_fwhm_A=0.05)
    assert _err(a, b) < 1e-12


# ---------------------------------------------------------------- sums of Gaussians (exact reference)

@pytest.mark.parametrize("kw", [dict(), dict(lorentz_fwhm_A=0.03), dict(instrument_fwhm_A=0.02)],
                         ids=["doppler", "voigt", "doppler + instrument_fwhm"])
def test_gaussian_sum_exact(line, kw):
    c, Ti, wl = line
    out = zpb.line_profile(c, wl, Ti_eV=Ti, instrument=GAUSS_SUM, **kw)
    sigma_extra = kw.get("instrument_fwhm_A", 0.0)
    ref = 0.0
    for offset, fwhm, w in zip(GAUSS_SUM.offsets_A, GAUSS_SUM.fwhm_A, GAUSS_SUM.weights):
        options = dict(kw, instrument_fwhm_A=float(np.hypot(fwhm, sigma_extra)))
        if kw.get("lorentz_fwhm_A"):
            ref = ref + w * zpb.line_profile(c, wl - offset, Ti_eV=Ti, method="direct", use_fft=False, **options)
        else:
            ref = ref + w * zpb.line_profile(c, wl - offset, Ti_eV=Ti, method="direct", **options)
    assert _err(out, ref) < 1e-9


def test_descending_and_coarse_grids():
    c = zpb.ls_line("He I 5876").components(3.0)
    wl = np.linspace(5873, 5879, 3000)
    up = zpb.line_profile(c, wl, Ti_eV=2.0, instrument=GAUSS_SUM)
    assert _err(zpb.line_profile(c, wl[::-1], Ti_eV=2.0, instrument=GAUSS_SUM)[::-1], up) < 1e-12
    coarse = np.linspace(5873, 5879, 41)                      # step 0.15 A, wider than the widths
    ref = sum(w * zpb.line_profile(c, coarse - o, Ti_eV=2.0, instrument_fwhm_A=f, method="direct")
              for o, f, w in zip(GAUSS_SUM.offsets_A, GAUSS_SUM.fwhm_A, GAUSS_SUM.weights))
    assert _err(zpb.line_profile(c, coarse, Ti_eV=2.0, instrument=GAUSS_SUM), ref) < 1e-9


# ---------------------------------------------------------------- trapezoids

@pytest.mark.parametrize("top, base", [(0.03, 0.09), (0.06, 0.06), (0.0, 0.08)],
                         ids=["trapezoid", "rectangle", "triangle"])
def test_trapezoid_against_brute_force(line, top, base):
    c, Ti, wl = line
    inst = zpb.TrapezoidInstrument(top, base)
    out = zpb.line_profile(c, wl, Ti_eV=Ti, instrument=inst)
    assert _err(out, _brute_force(c, wl, inst, Ti_eV=Ti)) < 2e-6


def test_trapezoid_kernel_and_transfer():
    for top, base in [(0.03, 0.09), (0.06, 0.06), (0.0, 0.08)]:
        inst = zpb.TrapezoidInstrument(top, base)
        d = np.linspace(-0.06, 0.06, 240001)                 # steps of a rectangle: O(step) error
        assert trapezoid(inst.kernel(d), d) == pytest.approx(1.0, abs=2e-5)
        assert inst.transfer(np.array([0.0]))[0] == pytest.approx(1.0)
        for w in (10.0, 50.0, 200.0):
            numeric = trapezoid(inst.kernel(d) * np.exp(-1j * w * d), d)
            assert abs(inst.transfer(np.array([w]))[0] - numeric) < 1e-5


# ---------------------------------------------------------------- measured functions

def _measured(spacing=0.005, half=0.3, **kw):
    x = np.arange(-half, half + spacing / 2, spacing)
    return zpb.MeasuredInstrument(x, GAUSS_SUM.kernel(x), **kw)


def test_measured_transfer_is_exact_for_the_interpolant():
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(-0.2, 0.25, 40))                 # irregular samples
    y = np.exp(-0.5 * (x / 0.05) ** 2) + 0.05 * rng.uniform(size=x.size)
    m = zpb.MeasuredInstrument(x, y)
    d = np.linspace(m.offset_A[0], m.offset_A[-1], 400001)
    for w in (0.0, 1e-3, 5.0, 40.0, 300.0):
        numeric = trapezoid(m.kernel(d) * np.exp(-1j * w * d), d)
        assert abs(m.transfer(np.array([w]))[0] - numeric) < 1e-6


def test_measured_converges_to_the_sampled_function(line):
    c, Ti, wl = line
    ref = zpb.line_profile(c, wl, Ti_eV=Ti, instrument=GAUSS_SUM)
    errors = [_err(zpb.line_profile(c, wl, Ti_eV=Ti, instrument=_measured(s, center=0.0)), ref)
              for s in (0.01, 0.005, 0.0025)]
    assert errors[-1] < 1e-4
    assert errors[0] > errors[1] > errors[2]                  # linear interpolation: about 4x per halving


def test_measured_against_brute_force(line):
    c, Ti, wl = line
    m = _measured(0.01, center=0.0)
    assert _err(zpb.line_profile(c, wl, Ti_eV=Ti, instrument=m), _brute_force(c, wl, m, Ti_eV=Ti)) < 2e-6


def test_measured_center_and_order():
    x = np.linspace(-0.3, 0.3, 121) + 5000.0                  # absolute wavelengths
    y = GAUSS_SUM.kernel(x - 5000.0)
    centroid = float(np.sum(GAUSS_SUM.weights * GAUSS_SUM.offsets_A))
    assert zpb.MeasuredInstrument(x, y).center_A == pytest.approx(5000.0 + centroid, abs=1e-4)
    assert zpb.MeasuredInstrument(x, y, center="peak").center_A == pytest.approx(5000.0, abs=1e-9)
    known = zpb.MeasuredInstrument(x, y, center=5000.0)
    assert known.center_A == 5000.0
    reverse = zpb.MeasuredInstrument(x[::-1], y[::-1], center=5000.0)
    assert np.array_equal(reverse.offset_A, known.offset_A) and np.array_equal(reverse.values, known.values)
    assert trapezoid(known.values, known.offset_A) == pytest.approx(1.0)


def test_transfer_cache():
    for inst in (_measured(), GAUSS_SUM):
        w = np.linspace(0, 100, 50)
        a = inst._transfer_cached(w)
        assert inst._transfer_cached(w) is a
        assert np.array_equal(a, inst.transfer(w))
        assert not np.array_equal(inst._transfer_cached(w * 2), a)


def test_measured_uniform_and_irregular_formulas_agree():
    x = np.linspace(-0.3, 0.3, 121)
    uniform = zpb.MeasuredInstrument(x, GAUSS_SUM.kernel(x))
    nudged = x.copy()
    nudged[60] += 1e-7                                        # breaks the equal spacing
    irregular = zpb.MeasuredInstrument(nudged, GAUSS_SUM.kernel(x), center=uniform.center_A)
    w = np.linspace(0, 2000, 3001)
    assert np.max(np.abs(uniform.transfer(w) - irregular.transfer(w))) < 1e-5


@pytest.mark.parametrize("x, y", [([0, 1], [1, 1]), ([0, 1, 1], [1, 2, 1]), ([0, 1, 2], [0, -1, 0]),
                                  ([0, 1, np.nan], [1, 2, 1])])
def test_measured_rejects_bad_input(x, y):
    with pytest.raises(ValueError):
        zpb.MeasuredInstrument(x, y)


def test_e2_series_meets_closed_form():
    z = np.array([0.5 - 1e-12, 0.5, -0.5 + 1e-12, -0.5])
    assert np.allclose(_e2(z[:1]), _e2(z[1:2]), atol=1e-12)
    assert np.allclose(_e2(z[2:3]), _e2(z[3:]), atol=1e-12)
    assert _e2(np.array([0.0]))[0] == 0.5


# ---------------------------------------------------------------- common behavior

@pytest.mark.parametrize("inst", [GAUSS_SUM, zpb.TrapezoidInstrument(0.03, 0.09), _measured()],
                         ids=["gaussian sum", "trapezoid", "measured"])
def test_area_is_conserved(inst):
    c = zpb.ls_line("He I 5876").components(3.0)
    wl = np.linspace(5870, 5882, 6000)
    total = c.weighted(60, "all").sum()
    assert trapezoid(zpb.line_profile(c, wl, Ti_eV=2.0, theta_deg=60, instrument=inst), wl) == pytest.approx(total, rel=1e-9)
    assert trapezoid(zpb.line_profile(c, wl, theta_deg=60, instrument=inst), wl) == pytest.approx(total, rel=1e-4)


def test_lines_without_width_are_the_kernel():
    c = zpb.ls_line("He I 5876").components(3.0)
    rng = np.random.default_rng(2)
    wl = np.sort(rng.uniform(5873, 5879, 3000))               # any grid
    inst = zpb.TrapezoidInstrument(0.03, 0.09)
    w = c.weighted(90, "all")
    ref = sum(wi * inst.kernel(wl - li) for wi, li in zip(w, c.wavelength_A(True)) if wi > 0)
    assert _err(zpb.line_profile(c, wl, instrument=inst), ref) < 1e-12


def test_models_and_stokes_pass_the_instrument():
    model = zpb.LineModel("He I 5876")
    wl = np.linspace(5873, 5879, 2000)
    c = model.components(3.0)
    ref = zpb.line_profile(c, wl, Ti_eV=2.0, theta_deg=60, instrument=GAUSS_SUM)
    assert _err(model.spectrum(wl, B=3.0, theta_deg=60, Ti_eV=2.0, instrument=GAUSS_SUM), ref) < 1e-12
    I, Q, V = model.stokes_spectrum(wl, B=3.0, theta_deg=60, Ti_eV=2.0, instrument=GAUSS_SUM)
    assert _err(I, ref) < 1e-9
    stark = zpb.StarkLineModel("D I", 3, 2)
    wl_d = np.linspace(6558, 6564, 2000)
    out = stark.spectrum(wl_d, B=2.0, F=1e5, Ti_eV=5.0, instrument=zpb.TrapezoidInstrument(0.05, 0.1))
    assert np.all(np.isfinite(out)) and out.max() > 0


def test_errors():
    c = zpb.ls_line("He I 5876").components(3.0)
    wl = np.linspace(5873, 5879, 2000)
    trap = zpb.TrapezoidInstrument(0.03, 0.09)
    with pytest.raises(ValueError, match="uniform"):
        zpb.line_profile(c, np.sort(np.random.default_rng(3).uniform(5873, 5879, 2000)), Ti_eV=2.0, instrument=trap)
    with pytest.raises(ValueError, match="split"):
        zpb.line_profile(c, wl, Ti_eV=2.0, instrument=trap, method="direct")
    with pytest.raises(ValueError, match="Doppler or Gaussian"):
        zpb.line_profile(c, wl, lorentz_fwhm_A=0.05, instrument=trap)
    with pytest.raises(TypeError):
        zpb.line_profile(c, wl, Ti_eV=2.0, instrument=0.05)
    for bad in (lambda: zpb.TrapezoidInstrument(0.1, 0.05), lambda: zpb.GaussianSum([0], [0.0]),
                lambda: zpb.GaussianSum([0, 1], [0.1]), lambda: zpb.VoigtInstrument(0, 0),
                lambda: zpb.GaussianSum([0], [0.1], weights=[0])):
        with pytest.raises(ValueError):
            bad()
