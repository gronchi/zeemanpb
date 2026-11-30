# zeemanpb — Spectral line modeling from Zeeman to Paschen–Back

zeemanpb is a standalone Python package for calculating atomic spectral line
components and broadened profiles. One Hamiltonian solver connects zero field,
weak-field normal and anomalous Zeeman splitting, intermediate-field mixing,
and the Paschen–Back regime. The package calculates component wavelengths,
strengths and polarization for:

* LS multiplets of many-electron atoms and ions, such as **He I** (60 lines in `zeemanpb/data/ls_lines.json`; add your own, see *Line data*);
* hydrogen-like ions of any element (validated for **H I, D I, T I, He II, C VI, Ne X**),
  named as `"Ar XVIII"` or `"Ar17+"`.

For hydrogen-like lines, `StarkLineModel` also supports a static electric field
at an arbitrary angle to the magnetic field.

The [documentation](https://gronchi.github.io/zeemanpb/) covers the physics, the line
data, the observation geometry and polarization, the profiles, fitting, the tests and the
API. The [theory and user manual (PDF)](docs/manual.pdf) covers the same material in one
document; rebuild it with `python docs/build_manual.py` (needs `pdflatex`), and the HTML
pages with `sphinx-build -M html docs/source docs/build` (needs the `docs` extra).

## Installation

```
pip install .                    # from this folder; needs numpy and scipy
pip install -e ".[test]"         # editable, for development, with pytest (python -m pytest -q)
pip install ".[plot,fast]"       # optional extras: matplotlib (examples); numexpr (faster profiles)
pip install ".[wigner]"          # optional: exact Wigner symbols in C (needs a C compiler on Windows)
pip install ".[docs]"            # optional: Sphinx, for the HTML documentation
```

The examples need the `plot` extra.

## Usage

```python
import numpy as np
import zeemanpb as zpb

# He I 5876 (2p 3P – 3d 3D) at 3 T, Ti = 2 eV, instrument FWHM 0.02 Å
he = zpb.LineModel("He I 5876")
wl = np.linspace(5874, 5878, 3000)
I = he.spectrum(wl, B=3.0, Ti_eV=2.0, instrument_fwhm_A=0.02)

# C VI 5290 Å (n = 8 → 7) at 2.5 T, Ti = 300 eV, and its π / σ components
cvi = zpb.LineModel(zpb.hydrogen_like("C VI").transition(8, 7))
wl6 = np.linspace(5285, 5296, 4000)
I6 = cvi.spectrum(wl6, B=2.5, Ti_eV=300)
c6 = cvi.components(B=2.5)          # wavelength_air_A, strength, delta_m (0: π, ±1: σ±)

# non-statistical (e.g. charge-exchange) l populations, relative per sub-level
cvi_cx = zpb.LineModel(zpb.hydrogen_like("C VI").transition(8, 7, l_population={5: 2.0, 6: 1.5}))
```

A model is built once and then evaluated at any B, so the same call goes straight into a
fit. The defaults are θ = 90° (line of sight perpendicular to B), all polarizations, no
Doppler shift and air wavelengths; at least one width (`Ti_eV`, `instrument_fwhm_A` or
`lorentz_fwhm_A`) is needed. The profile is area-normalized: fit an amplitude.

![He I 5876 at 3 T and C VI 8→7 at 2.5 T: components and profiles](examples/output/usage.png)

The profiles of this code, with the π, σ⁺ and σ⁻ components of C VI
(`examples/example_usage.py`).

### Line data

The LS multiplets are in `zeemanpb/data/ls_lines.json`. Their level energies are those of
NIST ASD (retrieved 2026-11-27; `"source"` of each entry). g_J is given only where it is
measured: the jK-coupled Kr I and Ne I levels, the C I ground term and C I 2p3s ¹P₁
(NIST); other levels use the exact LS value (g_s = 2.00232, g_L = 1 − m_e/M). The Kr I and
Ne I levels are treated as isolated levels with their measured g: field mixing with the
other levels of their configuration (≥ 650 cm⁻¹ away) is neglected, which shifts components
by at most 0.1 mÅ (Kr I 1165, 1236) to 8 mÅ (Kr I 7685) at 5 T, scaling as B² (each
entry's `note`). To add a line, add an entry
to that file. Alternatively, keep your own file or pass a dict directly; both use the
same format:

```python
line = {
    "name": "He I 7065 test",                # unique name
    "transition": "1s 2p 3P - 1s 3s 3S",     # optional, free text
    "mass_amu": 4.0026,                          # emitter mass [u]
    "wavelength_A": 7065.2511,                 # optional reference wavelength [Å]
    "spin": 1,                               # total spin S
    "L_parent": 0,                           # parent (core) orbital momentum
    "upper": {"l": 0, "L": 0,                # radiating electron l, term L
              "levels": [{"J": 1, "energy_cm": 183236.8906, "g": 2.0}]},      # energy [cm⁻¹]
    "lower": {"l": 1, "L": 1,
              "levels": [{"J": 0, "energy_cm": 169087.93412},                 # g optional:
                         {"J": 1, "energy_cm": 169086.946208},                # LS value if absent
                         {"J": 2, "energy_cm": 169086.869782}]},
    "source": "NIST ASD",                    # optional
}
tr = zpb.ls_line(line)                           # manual input

zpb.save_lines([line], "my_lines.json")          # or write the JSON by hand
mine = zpb.load_lines("my_lines.json")
tr = zpb.ls_line("He I 7065 test", lines=mine)   # look up in your own file
all_lines = zpb.load_lines() + mine              # the package's lines and yours
```

A line can also be built directly from the NIST ASD levels, with the configurations and
terms as NIST writes them:

```python
entry = zpb.nist_line("He I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3D"))  # downloads once, cached
tr = zpb.ls_line(entry)
levels = zpb.read_nist_levels("He_I_levels.csv")   # or a CSV saved from the NIST web form (offline)
entry = zpb.nist_line("He I", ("1s.2p", "3P*"), ("1s.3d", "3D"), levels=levels)
```

S and L come from the term symbol, g_J from NIST where listed, the mass from the standard
atomic weight (pass `mass_amu=` for an isotope). The radiating electron's l and the parent L
are inferred when one electron changes subshell and the core is closed, has one electron
or hole, or names its parent (e.g. `(4S*)`); otherwise pass `l=(l_lower, l_upper)` and
`L_parent`. Terms not in LS notation (jK coupling) are refused. The table is cached in
`~/.cache/zeemanpb` (or `ZEEMANPB_CACHE`); nothing is downloaded unless you call these.

Every entry is validated when it is loaded or passed in. A misspelled or missing key,
a J that L and S don't allow, a repeated J, an l that doesn't change by 1, or an L
that the parent and l can't form all raise an error naming the line. Levels keep
their order in the file. `save_lines` writes one level per text line, which is the
format of the package file.

### Fitting

`LineModel` keeps its components in the same length and order at every field
(components that vanish at a given B stay, with zero strength), which keeps residuals
and Jacobians smooth. It caches the last field's solution, so changing only Ti, the
shift, the angle or the polarization costs no new diagonalization.
`discrete_spectrum(B)` gives the unbroadened components (`wavenumber_cm`, observed
`strength`, `delta_m`).

```python
from scipy.optimize import least_squares

def residual(p):                     # data: measured spectrum on wl
    B, Ti, area, background = p
    return area * he.spectrum(wl, B=B, Ti_eV=Ti, instrument_fwhm_A=0.02) + background - data

fit = least_squares(residual, x0=[3.0, 2.0, 1.0, 0.0])

# hydrogen-like lines in B and a static electric field F [V/m] at any angle to B
stark = zpb.StarkLineModel("C VI", 8, 7)
I = stark.spectrum(np.linspace(5285, 5296, 4000), B=2.5, F=2e5, field_angle_deg=90,
                   theta_deg=80, Ti_eV=300)
```

`StarkLineModel` diagonalizes the full n shell (2n² states), so the electric field
mixes l and M. Its components therefore have no single ΔM (`delta_m` is `None`).
The polarization is either unpolarized (`"all"`), unweighted (`"none"`) or a
polarizer angle.

### Coupled terms (singlet–triplet mixing)

An `LSManifold` can hold several terms of one configuration, with an optional zero-field
intermediate-coupling admixture. Field-induced singlet–triplet mixing and
intercombination components then appear, as in He I 3¹D₂/3³D₂:

```python
from zeemanpb.constants import ELECTRON_MASS_U
g_L = 1 - ELECTRON_MASS_U / 4.0026
up = zpb.LSManifold([zpb.LSTerm("3d 1D", 2, 0, {2: 186105.06984}),
                   zpb.LSTerm("3d 3D", 2, 1, {1: 186101.69622, 2: 186101.65204, 3: 186101.6495})],
                  mixing=[(0, 1, 2, alpha)], g_L=g_L)          # alpha = admixture amplitude
lo = zpb.LSManifold([zpb.LSTerm("2p 1P", 1, 0, {1: 171135.0}),
                   zpb.LSTerm("2p 3P", 1, 1, {0: 169087.93412, 1: 169086.946208, 2: 169086.869782})], g_L=g_L)
r = zpb.ls_reduced_element(2, 1, 2, 1, 0)
tr = zpb.LSTransition(up, lo, {(0, 0): r, (1, 1): r}, "He I 3d-2p", 4.0026)
```

No default value of `alpha` is supplied; take it from an atomic-structure calculation.
After changing `mixing` on an existing object, call `tr.reset()`.

### Options

* `use_tabulated_g=True` (default) uses the tabulated (measured) g_J values of
  the line data for the diagonal Zeeman terms; `False` uses calculated LS values.
* `keep_zero=True` keeps components with zero strength.

### Angular algebra

`wigner3j`, `wigner6j` and `clebsch_gordan` use the optional package
[pywigxjpf](https://pypi.org/project/pywigxjpf/) (WIGXJPF, exact prime-factor arithmetic
in C) when it is installed, and otherwise exact Racah sums in Python. Both agree to
within rounding of the final double; results are cached.

```python
from zeemanpb import angular
angular.BACKEND                 # "pywigxjpf" or "exact"
angular.set_backend("exact")    # force the pure-Python code ("auto" restores the default)
```

pywigxjpf has no Windows wheels. It builds with the Microsoft C++ Build Tools once
one missing define is supplied:

```powershell
$env:CL = "/DTRAIL_ARRAY_EMPTY"
pip install --no-build-isolation pywigxjpf      # needs numpy, cffi and pycparser installed
python -c "from zeemanpb import angular; print(angular.BACKEND)"   # check: prints pywigxjpf
```

The gain shows only in the first calculation of a line, before the symbols are cached.

A new object builds its basis, dipole matrices and component list once (cached on
the object), so reuse the object when scanning the field. At each field the M blocks
of all its manifolds are centered on their mean energy, padded into one stack and
diagonalized in a single call: a closed form for 2×2 blocks (every hydrogen-like
line), one batched `eigh` otherwise.

### Profile evaluation

`line_profile` uses the optional package [numexpr](https://pypi.org/project/numexpr/)
(multi-threaded exponentials, included in Anaconda) for large blocks when it is
installed; for small blocks its thread start-up costs more than it saves. Gaussian
components more than 12 σ from a block of grid points are skipped, so narrow lines on
wide grids cost less, and exponents far in the tails are clamped at −700, where exp
would underflow.

## Examples (`examples/`, outputs in `examples/output/`)

| Script | Content |
|---|---|
| `example_usage.py` | the figure above |
| `example_HeI_CVI.py` | He I and C VI profiles in high fields |
| `example_HeI6678_12p5T.py` | He I 6678 at 12.5 T, Ti = 0.2, 1, 5 eV |
| `example_DT_Balmer_alpha.py` | D and T Balmer α, 12.5 T and 0 T |
| `resolution_requirements.py` | instrument FWHM needed to resolve the isotopes |

## Limitations

* The Hamiltonian includes the magnetic interaction linear in B and diagonalizes
  it together with fine structure across the Zeeman and Paschen–Back regimes.
  The quadratic (diamagnetic) term and its l-mixing are omitted. Hydrogen-like
  calculations check a field limit by default.
* Stark effect only for hydrogen-like lines, and only for a static field
  (`StarkLineModel`). There is no microfield distribution or Stark broadening.
* Intensities are line strengths, assuming statistically populated upper sub-levels
  (except with `l_population`). The ν³ factor across a line is neglected.
* The line data give level energies but no singlet–triplet mixing amplitudes.
* No hyperfine structure.

Check [docs/missing_physics.md](docs/missing_physics.md) for more details.
