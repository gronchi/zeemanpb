"""Hydrogen-like ions: radial integrals, field limit and l populations."""

import numpy as np
import pytest

import zeemanpb as zpb


def test_radial_integrals():
    from zeemanpb.hydrogen_like import radial_integral as R
    assert R(1, 2, 1, 1, 0) == pytest.approx(128 * np.sqrt(6) / 243, rel=1e-15)   # <2p|r|1s>
    assert R(1, 1, 0, 2, 1) == R(1, 2, 1, 1, 0)                                    # symmetric
    assert R(6, 2, 1, 1, 0) == pytest.approx(R(1, 2, 1, 1, 0) / 6, rel=1e-15)      # 1/Z scaling
    # Bethe & Salpeter (1957), Table 13: 3p-2s, 3s-2p, 3d-2p
    assert abs(R(1, 3, 1, 2, 0)) == pytest.approx(3.065, abs=5e-4)
    assert abs(R(1, 3, 0, 2, 1)) == pytest.approx(0.9384, abs=5e-5)
    assert abs(R(1, 3, 2, 2, 1)) == pytest.approx(4.748, abs=5e-4)
    assert R(1, 3, 2, 3, 1) == pytest.approx(-1.5 * 3 * np.sqrt(5))               # same n
    # no overflow at high n; Halpha line strength S = sum 2 l_max R^2 = 110.72 a.u. (f = 0.6407)
    assert np.isfinite(R(1, 500, 250, 499, 249)) and np.isfinite(R(1, 300, 1, 299, 0))
    c = zpb.hydrogen_like("H I").transition(3, 2).components(0.5)
    assert c.strength.sum() == pytest.approx(110.721089352499, rel=1e-12)


@pytest.mark.parametrize("sign", [-1, 1])
def test_hydrogen_like_field_limit(sign):
    tr = zpb.hydrogen_like("H I").transition(20, 3)
    stark = zpb.StarkLineModel("H I", 3, 2)
    for model in (tr, zpb.LineModel(tr), stark):
        assert len(model.components(sign * model.field_limit))
        with pytest.raises(ValueError, match="exceeds the validity limit"):
            model.components(sign * 2 * model.field_limit)


def test_l_population_weighting():
    ion = zpb.hydrogen_like("C VI")
    base = ion.transition(8, 7).components(2.0)
    w = ion.transition(8, 7, l_population={6: 3.0}).components(2.0)
    from_l6 = np.array([u[0].startswith("8i") for u in base.upper_labels])
    assert w.strength.sum() == pytest.approx(base.strength.sum() + 2.0 * base.strength[from_l6].sum(), rel=1e-12)

def test_high_n_cancellation():
    from zeemanpb.hydrogen_like import dirac_energy, radial_integral
    # Gordon formula evaluated independently with 160 decimal digits.
    assert radial_integral(1, 500, 1, 250, 0) == pytest.approx(4.7543469406461666, rel=2e-15)
    rydberg = 109737.0
    assert dirac_energy(1, 1_000_000, 0.5, rydberg) == pytest.approx(-rydberg / 1e12, rel=1e-10)


def test_orbital_labels_and_mass_validation():
    ion = zpb.hydrogen_like("H I")
    assert "[l=21]" in ion.nl_manifold(22, 21).terms[0].label
    for mass in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="mass_amu"):
            zpb.hydrogen_like("H I", mass_amu=mass)


def test_invalid_ls_quantum_numbers_are_rejected():
    with pytest.raises(ValueError, match="half-integers"):
        zpb.LSTerm("invalid J", 1, 0, {1.1: 0})
    with pytest.raises(ValueError, match="half-integers"):
        zpb.LSTerm("invalid spin", 1, 0.49, {0.5: 0})

@pytest.mark.parametrize("bad_weight", [-1.0, np.nan, np.inf])
def test_invalid_populations(bad_weight):
    with pytest.raises(ValueError, match="l_population"):
        zpb.hydrogen_like("D I").transition(3, 2, l_population={1: bad_weight})
    with pytest.raises(ValueError, match="l_population"):
        zpb.StarkLineModel("D I", 3, 2, l_population={1: bad_weight})
