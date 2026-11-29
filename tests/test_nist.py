"""nist_line: LS line entries from NIST ASD level tables (offline, with saved extracts in tests/data)."""
import os

import numpy as np
import pytest

import zeemanpb as zpb
from zeemanpb.nist import infer_active_electron, read_nist_levels

DATA = os.path.join(os.path.dirname(__file__), "data")


def _levels(spectrum):
    return read_nist_levels(os.path.join(DATA, f"nist_{spectrum.replace(' ', '_')}.csv"))


def test_read_table():
    rows = _levels("C I")
    ground = [r for r in rows if r["configuration"] == "2s2.2p2" and r["term"] == "3P"]
    assert [r["J"] for r in ground] == [[0], [1], [2]]
    assert ground[0]["energy_cm"] == 0.0
    assert ground[1]["g"] == pytest.approx(1.5010623)                 # "1.5010623(50)" in the table
    with pytest.raises(ValueError):
        read_nist_levels("a,b\n1,2\n")


def test_he_i_5876_equals_the_catalogue():
    entry = zpb.nist_line("He I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3D"), mass_amu=4.0026,
                          levels=_levels("He I"), name="He I 5876 from NIST")
    ref = zpb.find_line("(4)He I 5876")
    for side in ("upper", "lower"):
        assert [v["J"] for v in entry[side]["levels"]] == [v["J"] for v in ref[side]["levels"]]
        np.testing.assert_array_equal([v["energy_cm"] for v in entry[side]["levels"]],
                                      [v["energy_cm"] for v in ref[side]["levels"]])
        assert (entry[side]["l"], entry[side]["L"]) == (ref[side]["l"], ref[side]["L"])
    assert (entry["spin"], entry["L_parent"]) == (1, 0)
    assert entry["wavelength_A"] == pytest.approx(ref["wavelength_A"], abs=1e-4)
    assert entry["source"].startswith("NIST ASD")
    a = zpb.ls_line(entry).components(2.0)
    b = zpb.ls_line(ref).components(2.0)
    np.testing.assert_allclose(np.sort(a.wavenumber_cm), np.sort(b.wavenumber_cm), rtol=0, atol=1e-9)


def test_nist_g_and_default_mass():
    entry = zpb.nist_line("C I", lower=("2s2.2p2", "1S"), upper=("2s2.2p.3s", "1P*"), levels=_levels("C I"))
    assert entry["mass_amu"] == zpb.nist.ATOMIC_WEIGHT["C"]
    assert entry["upper"]["levels"] == [{"J": 1, "energy_cm": entry["upper"]["levels"][0]["energy_cm"], "g": 0.97}]
    assert "g" not in entry["lower"]["levels"][0]                     # J = 0
    no_g = zpb.nist_line("C I", lower=("2s2.2p2", "1S"), upper=("2s2.2p.3s", "1P*"), levels=_levels("C I"),
                         use_nist_g=False)
    assert "g" not in no_g["upper"]["levels"][0]
    triplet = zpb.nist_line("C I", lower=("2s2.2p2", "3P"), upper=("2s2.2p.3s", "3P*"), levels=_levels("C I"))
    assert [v.get("g") for v in triplet["lower"]["levels"]] == [None, pytest.approx(1.5010623),
                                                                 pytest.approx(1.5010469)]
    assert (triplet["lower"]["l"], triplet["upper"]["l"], triplet["L_parent"]) == (1, 0, 1)


@pytest.mark.parametrize("lower, upper, expect", [
    ("1s.2p", "1s.3d", (1, 2, 0)),
    ("2s2.2p2", "2s2.2p.3s", (1, 0, 1)),                 # one p electron left in the core
    ("2s2.2p3.(4S*).3s", "2s2.2p3.(4S*).3p", (0, 1, 0)), # explicit parent
    ("3p6.4s.4p", "3p6.4s.4d", (1, 2, 0)),
    ("2s2.2p2", "2s.2p3", None),                         # equivalent-electron core: ambiguous
    ("1s2.2s.3d", "1s2.2p.(2P*).3s", None),              # two electrons change
])
def test_infer_active_electron(lower, upper, expect):
    assert infer_active_electron(lower, upper) == expect


def test_errors():
    he = _levels("He I")
    with pytest.raises(ValueError, match="cannot infer"):
        zpb.nist_line("C I", lower=("2s2.2p2", "3P"), upper=("2s.2p3", "3D*"), levels=_levels("C I"))
    with pytest.raises(ValueError, match="no NIST level"):
        zpb.nist_line("He I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3F"), levels=he)
    with pytest.raises(ValueError, match="intercombination"):
        zpb.nist_line("He I", lower=("1s.2p", "3P*"), upper=("1s.3d", "1D"), levels=he)
    with pytest.raises(ValueError, match="LS term"):              # jK coupling
        zpb.nist_line("Ne I", lower=("2s2.2p5.(2P*<1/2>).3s", "2[1/2]*"),
                      upper=("2s2.2p5.(2P*<1/2>).3p", "2[1/2]"), levels=_levels("Ne I"))
    with pytest.raises(TypeError, match="unexpected keyword"):
        zpb.nist_line("He I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3D"), levels=he, mass=4.0)
    with pytest.raises(ValueError, match="atomic weight"):              # U: no tabulated weight
        zpb.nist_line("U I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3D"), levels=he)
    with pytest.raises(ValueError, match="unknown element"):
        zpb.nist_line("Xx I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3D"), levels=he)


@pytest.mark.skipif(not os.environ.get("ZEEMANPB_NETWORK_TESTS"), reason="set ZEEMANPB_NETWORK_TESTS=1 to query NIST")
def test_download(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEEMANPB_CACHE", str(tmp_path))
    entry = zpb.nist_line("He I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3D"))
    assert (tmp_path / "nist" / "He_I.csv").exists()
    assert len(entry["upper"]["levels"]) == 3
