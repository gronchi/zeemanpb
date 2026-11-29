"""LS multiplets: component counts, sum rules, weak- and strong-field limits, coupled terms."""

import numpy as np
import pytest

import zeemanpb as zpb
from zeemanpb.constants import G_SPIN, BOHR_MAGNETON_CM, ELECTRON_MASS_U


@pytest.mark.parametrize("name", zpb.list_lines())
def test_component_count_and_sum_rules(name):
    tr = zpb.ls_line(name)
    c0 = tr.components(0.0, keep_zero=True)
    m = lambda t: [M for v in t["levels"] for M in np.arange(-v["J"], v["J"] + 1)]
    assert len(c0) == sum(abs(a - b) <= 1 for a in m(tr.data["upper"]) for b in m(tr.data["lower"]))
    c = tr.components(5.0)
    total = c.strength.sum()
    assert total == pytest.approx(c0.strength.sum(), rel=1e-10)
    for dm in (-1, 0, 1):                       # pi : sigma+ : sigma- = 1 : 1 : 1 at any field
        assert c.strength[c.delta_m == dm].sum() == pytest.approx(total / 3, rel=1e-9)


# ---------------------------------------------------------------- physics limits
def test_known_wavelengths():
    c = zpb.hydrogen_like("C VI").transition(8, 7).components(0.0)
    assert c.mean_wavelength_A() == pytest.approx(5290.5, abs=0.2)
    c = zpb.hydrogen_like("H I").transition(3, 2).components(0.0)
    assert c.mean_wavelength_A() == pytest.approx(6562.8, abs=0.1)
    for name in ["He I 5876", "He I 6678", "He I 7065", "He I 4471"]:
        tr = zpb.ls_line(name)
        assert tr.components(0.0).mean_wavelength_A() == pytest.approx(tr.data["wavelength_A"], abs=2e-3)


def test_singlet_normal_zeeman():
    """He I 6678 (1P-1D, S=0): exact normal Zeeman triplet at any field."""
    c = zpb.ls_line("He I 6678").components(4.0)
    nu = c.wavenumber_cm
    for dm in (-1, 0, 1):
        assert np.ptp(nu[c.delta_m == dm]) < 1e-3 * BOHR_MAGNETON_CM * 4.0   # one position per polarisation
    shift = nu[c.delta_m == 1].mean() - nu[c.delta_m == 0].mean()
    assert shift == pytest.approx(BOHR_MAGNETON_CM * 4.0, rel=2e-3)


def test_paschen_back_limit_He5876():
    """At very high B the 3P-3D pattern collapses to a normal triplet (L, S decoupled)."""
    c = zpb.ls_line("He I 5876", use_tabulated_g=False).components(200.0)
    w, nu = c.strength, c.wavenumber_cm
    pi = np.average(nu[c.delta_m == 0], weights=w[c.delta_m == 0])
    sp = np.average(nu[c.delta_m == 1], weights=w[c.delta_m == 1])
    sm = np.average(nu[c.delta_m == -1], weights=w[c.delta_m == -1])
    assert sp - pi == pytest.approx(BOHR_MAGNETON_CM * 200.0, rel=2e-3)
    assert pi - sm == pytest.approx(BOHR_MAGNETON_CM * 200.0, rel=2e-3)


def test_weak_field_anomalous_zeeman():
    """Weak field: shifts equal (g_u M_u - g_l M_l) mu_B B (first-order Zeeman)."""
    tr = zpb.ls_line("He I 7065")    # 3S1 - 3P0,1,2, lower fine structure ~1 cm-1
    B = 1e-3
    c = tr.components(B)
    up, lo = tr.data["upper"]["levels"], tr.data["lower"]["levels"]
    S, g_L = tr.data["spin"], 1 - ELECTRON_MASS_U / tr.data["mass_amu"]

    def lande(L, J):                 # exact LS g_J (tabulated g where the data give one)
        jj, ll, ss = J * (J + 1), L * (L + 1), S * (S + 1)
        return 0.0 if J == 0 else g_L * (jj + ll - ss) / (2 * jj) + G_SPIN * (jj - ll + ss) / (2 * jj)
    g_lo = {v["J"]: v.get("g", lande(tr.data["lower"]["L"], v["J"])) for v in lo}
    g_up = {v["J"]: v.get("g", lande(tr.data["upper"]["L"], v["J"])) for v in up}
    for i in range(len(c)):
        Ju, Jl = float(c.upper_labels[i][1]), float(c.lower_labels[i][1])
        nu0 = up[0]["energy_cm"] - [v["energy_cm"] for v in lo if v["J"] == Jl][0]
        expect = nu0 + (g_up[Ju] * c.M_upper[i] - g_lo[Jl] * c.M_lower[i]) * BOHR_MAGNETON_CM * B
        assert c.wavenumber_cm[i] == pytest.approx(expect, abs=2e-5)   # 2nd-order shift ~3e-6 cm-1


def test_singlet_triplet_mixing_extension():
    """Two-term manifold: without mixing identical to separate lines; with mixing, intercombination appears."""
    g_L = 1 - ELECTRON_MASS_U / 4.0026
    levels = lambda name, side: {v["J"]: v["energy_cm"] for v in zpb.find_line(name)[side]["levels"]}
    up = zpb.LSManifold([zpb.LSTerm("3d 1D", 2, 0, levels("He I 6678", "upper")),
                       zpb.LSTerm("3d 3D", 2, 1, levels("(4)He I 5876", "upper"))], g_L=g_L)
    lo = zpb.LSManifold([zpb.LSTerm("2p 1P", 1, 0, levels("He I 6678", "lower")),
                       zpb.LSTerm("2p 3P", 1, 1, levels("(4)He I 5876", "lower"))], g_L=g_L)
    r = zpb.ls_reduced_element(2, 1, 2, 1, 0)
    tr = zpb.LSTransition(up, lo, {(0, 0): r, (1, 1): r}, "He I 3d-2p", 4.0026)
    c = tr.components(3.0)
    ref = zpb.ls_line("He I 5876", use_tabulated_g=False).components(3.0)
    triplet = np.array([u[0] == "3d 3D" for u in c.upper_labels])
    assert c.strength[triplet].sum() == pytest.approx(ref.strength.sum(), rel=1e-10)
    assert np.sort(c.wavenumber_cm[triplet]) == pytest.approx(np.sort(ref.wavenumber_cm), abs=1e-9)
    up.mixing = [(0, 1, 2, 0.05)]
    tr.reset()
    cm = tr.components(3.0)
    intercombination = np.array([(u[0][-2] != l[0][-2]) for u, l in zip(cm.upper_labels, cm.lower_labels)])
    assert intercombination.any() and cm.strength[intercombination].sum() > 0
    assert cm.strength.sum() == pytest.approx(c.strength.sum(), rel=1e-10)
