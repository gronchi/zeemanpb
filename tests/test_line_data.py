"""Line data: the JSON line file, manual dict input and validation."""
import copy

import numpy as np
import pytest

import zeemanpb as zpb

HE_7065 = {
    "name": "My He I 7065",
    "mass_amu": 4.0026,
    "spin": 1,
    "L_parent": 0,
    "upper": {"l": 0, "L": 0, "levels": [{"J": 1, "energy_cm": 183236.79}]},
    "lower": {"l": 1, "L": 1, "levels": [{"J": 0, "energy_cm": 169087.83},
                                         {"J": 1, "energy_cm": 169086.84},
                                         {"J": 2, "energy_cm": 169086.77}]},
}


def test_package_file_loads():
    lines = zpb.load_lines()
    assert len(lines) == len(zpb.list_lines()) == 60
    assert all(d["upper"]["levels"] and d["lower"]["levels"] for d in lines)


def test_dict_input_matches_line_data():
    """A dict with the same levels and g as the line data gives the same components."""
    d = copy.deepcopy(zpb.find_line("He I 7065"))
    d["name"] = "manual"
    a = zpb.ls_line("He I 7065").components(3.0, keep_zero=True)
    b = zpb.ls_line(d).components(3.0, keep_zero=True)
    assert np.array_equal(a.wavenumber_cm, b.wavenumber_cm) and np.array_equal(a.strength, b.strength)


def test_dict_without_g_uses_ls_lande():
    """Without g the calculated LS values are used, as with use_tabulated_g=False."""
    a = zpb.ls_line(HE_7065).components(2.0)
    d = copy.deepcopy(HE_7065)
    for side in ("upper", "lower"):
        for v in d[side]["levels"]:
            v["g"] = 1.7
    b = zpb.ls_line(d, use_tabulated_g=False).components(2.0)
    assert np.allclose(a.wavenumber_cm, b.wavenumber_cm, rtol=0, atol=1e-12)


def test_save_load_round_trip_and_user_file(tmp_path):
    path = tmp_path / "my_lines.json"
    zpb.save_lines([HE_7065], path)
    lines = zpb.load_lines(path)
    assert lines == [zpb.validate_line(HE_7065)]
    tr = zpb.ls_line("My He I 7065", lines=lines)
    assert zpb.list_lines(lines) == ["My He I 7065"]
    assert len(tr.components(1.0)) > 0
    with pytest.raises(KeyError):
        zpb.ls_line("My He I 7065")                 # not in the package's lines


def test_save_duplicate_names_preserves_catalogue(tmp_path):
    path = tmp_path / "lines.json"
    zpb.save_lines([HE_7065], path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="repeated line names"):
        zpb.save_lines(iter([HE_7065, HE_7065]), path)
    assert path.read_bytes() == original


def test_package_file_is_in_save_format(tmp_path):
    """The package file is exactly what save_lines writes, so edits can be re-saved without noise."""
    path = tmp_path / "copy.json"
    zpb.save_lines(zpb.load_lines(), path)
    from importlib import resources
    original = resources.files("zeemanpb").joinpath("data", "ls_lines.json").read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("change, message", [
    (lambda d: d.pop("mass_amu"), "missing"),
    (lambda d: d.update(spn=1), "unknown keys"),
    (lambda d: d["upper"]["levels"][0].update(enrgy=1.0), "unknown keys"),
    (lambda d: d["upper"]["levels"].append({"J": 1, "energy_cm": 1.0}), "given twice"),
    (lambda d: d["lower"]["levels"][0].update(J=3), "not allowed"),
    (lambda d: d["upper"].update(l=1, L=1), "change l by 1"),
    (lambda d: d["upper"].update(L=2), "cannot be formed"),
    (lambda d: d.update(spin=0.3), "half-integer"),
])
def test_validation_errors(change, message):
    d = copy.deepcopy(HE_7065)
    change(d)
    with pytest.raises(ValueError, match=message):
        zpb.ls_line(d)


def test_jk_levels_measured_g_are_consistent():
    """Kr I 4p5 5s: the two J = 1 levels mix 3P1 and 1P1, so their measured g_J add up to
    g(3P1) + g(1P1) = 3 g_L / 2 + g_s / 2 (g-sum rule); a level shared by two entries has the
    same energy and g in both."""
    from zeemanpb.constants import ELECTRON_MASS_U, G_SPIN
    level = lambda name, side: zpb.find_line(name)[side]["levels"][0]
    s32, s12 = level("Kr I 1236", "upper"), level("Kr I 1165", "upper")    # 5s[3/2]1, 5s'[1/2]1
    assert level("Kr I 7587", "lower") == s32 and level("Kr I 7685", "lower") == s12
    g_L = 1 - ELECTRON_MASS_U / zpb.find_line("Kr I 1236")["mass_amu"]
    assert s32["g"] + s12["g"] == pytest.approx(1.5 * g_L + 0.5 * G_SPIN, abs=2e-3)
    for name in ("Kr I 1165", "Kr I 1236", "Kr I 7587", "Kr I 7685", "Ne I 5852"):
        assert "without field mixing" in zpb.find_line(name)["note"]


def test_c_iv_2524_upper_interval_is_hydrogenic_estimate():
    """C IV 5f 2F: NIST lists one energy; the catalog uses the 1.0 cm-1 Dirac estimate
    (Z_core = 4) about that energy as center of gravity, J = 7/2 above J = 5/2."""
    from zeemanpb.constants import FINE_STRUCTURE, RYDBERG_CM
    levels = {lv["J"]: lv["energy_cm"] for lv in zpb.find_line("C IV 2524")["upper"]["levels"]}
    split = levels[3.5] - levels[2.5]
    assert split == pytest.approx(1.0, abs=1e-9)
    centroid = (8 * levels[3.5] + 6 * levels[2.5]) / 14
    assert centroid == pytest.approx(449939.8, abs=0.005)
    # leading Dirac interval for n = 5, l = 3 with the +4 core charge
    dirac = FINE_STRUCTURE**2 * RYDBERG_CM * 4**4 / 5**3 * (1 / 3 - 1 / 4)
    assert dirac == pytest.approx(0.9973, abs=1e-4)
    assert split == pytest.approx(dirac, rel=0.01)


def test_tied_levels_only_where_documented():
    """Only Be I 2494 keeps tied fine-structure energies (NIST, unresolved), with a note."""
    tied = []
    for d in zpb.load_lines():
        for side in ("upper", "lower"):
            energies = [lv["energy_cm"] for lv in d[side]["levels"]]
            if len(set(energies)) < len(energies):
                tied.append(d["name"])
    assert tied == ["Be I 2494"]
    assert "millitesla" in zpb.find_line("Be I 2494")["note"]
