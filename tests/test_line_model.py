"""LineModel (fast repeated evaluation) against LSTransition.components."""

import numpy as np
import pytest

import zeemanpb as zpb


def _binned(wavenumber, delta_m, strength, tol=1e-6):
    """Strength summed per (delta_m, wavenumber within tol): independent of degenerate eigenvectors."""
    out = {}
    for dm in (-1, 0, 1):
        sel = delta_m == dm
        k, s = wavenumber[sel], strength[sel]
        for k0 in np.unique(np.round(k, 5)):
            out[(dm, k0)] = s[np.abs(k - k0) < tol].sum()
    return out


LINES = [lambda: zpb.ls_line("C III 4647"), lambda: zpb.ls_line("He I 5876"),
         lambda: zpb.hydrogen_like("D I").transition(3, 2)]


@pytest.mark.parametrize("make", LINES)
@pytest.mark.parametrize("B", [0.0, 0.4, 2.1])
def test_matches_components(make, B):
    line = make()
    model = zpb.LineModel(line)
    c = line.components(B, keep_zero=True)
    st = model.discrete_spectrum(B, theta_deg=60.0)
    assert len(st.wavenumber_cm) == len(c)
    np.testing.assert_allclose(np.sort(st.wavenumber_cm), np.sort(c.wavenumber_cm), rtol=0, atol=1e-9)
    a = _binned(c.wavenumber_cm, c.delta_m, c.weighted(60.0))
    b = _binned(st.wavenumber_cm, st.delta_m, st.strength)
    assert a.keys() == b.keys()
    for key in a:
        assert b[key] == pytest.approx(a[key], rel=1e-10, abs=1e-14)


def test_fixed_component_list_and_cache():
    model = zpb.LineModel("C III 4647")
    s1 = model.discrete_spectrum(2.1, 90.0)
    s0 = model.discrete_spectrum(0.0, 90.0)
    assert len(s1.wavenumber_cm) == len(s0.wavenumber_cm) == len(model)
    np.testing.assert_array_equal(s1.delta_m, s0.delta_m)
    k_before = model.raw(2.1)[0]
    assert model.raw(2.1)[0] is k_before                      # same B: cached, no recomputation
    pi = model.discrete_spectrum(2.1, 90.0, "pi")
    assert np.all(pi.strength[pi.delta_m != 0] == 0)


def test_spectrum_matches_line_profile():
    line = zpb.ls_line("C III 4647")
    model = zpb.LineModel(line)
    wl = np.linspace(4645, 4655, 2000)
    ref = zpb.line_profile(line.components(2.1), wl, Ti_eV=5.0, theta_deg=70.0, instrument_fwhm_A=0.05)
    fast = model.spectrum(wl, B=2.1, theta_deg=70.0, Ti_eV=5.0, instrument_fwhm_A=0.05)
    np.testing.assert_allclose(fast, ref, rtol=1e-10, atol=1e-12 * ref.max())


def test_closed_form_2x2_matches_eigh():
    from zeemanpb._engine import _eigh_2x2
    rng = np.random.default_rng(1)
    H = rng.normal(size=(200, 2, 2))
    H = H + H.transpose(0, 2, 1)
    H[0] = [[1.0, 0.0], [0.0, 1.0]]                       # degenerate
    H[1] = [[2.0, 0.0], [0.0, -3.0]]                      # diagonal, descending
    H[2] = [[-1.0, 0.0], [0.0, 1e6]]                      # padded 1x1 block
    w, v = _eigh_2x2(H)
    w_ref = np.linalg.eigvalsh(H)
    np.testing.assert_allclose(w, w_ref, rtol=0, atol=1e-12 * np.abs(w_ref).max())
    np.testing.assert_allclose(H @ v, v * w[:, None, :], atol=1e-9)              # eigen-equation
    np.testing.assert_allclose(v.transpose(0, 2, 1) @ v, np.broadcast_to(np.eye(2), H.shape), atol=1e-14)
