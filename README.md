# zeemanpb — Spectral line modeling from Zeeman to Paschen–Back

zeemanpb is a standalone Python package for calculating atomic spectral line
components and broadened profiles. One Hamiltonian solver connects zero field,
weak-field normal and anomalous Zeeman splitting, intermediate-field mixing,
and the Paschen–Back regime. The package calculates component wavelengths,
strengths and polarisation for:

* LS multiplets of many-electron atoms and ions, such as **He I** (60 lines in `zeemanpb/data/ls_lines.json`; add your own, see *Line data*);
* hydrogen-like ions of any element (validated for **H I, D I, T I, He II, C VI, Ne X**),
  named as `"Ar XVIII"` or `"Ar17+"`.

For hydrogen-like lines, `StarkLineModel` also supports a static electric field
at an arbitrary angle to the magnetic field.

The [theory and user manual (PDF)](docs/manual.pdf) covers the calculation workflow,
the Hamiltonians, example spectra, numerical methods and validity limits. Rebuild
it from [the LaTeX source](docs/manual.tex) with `python docs/build_manual.py`
and a TeX distribution that provides `pdflatex`. The HTML documentation (manual pages
and API reference) is built with Sphinx:

```
pip install ".[docs]"
sphinx-build -M html docs/source docs/build      # open docs/build/html/index.html
```

## Physics

For each upper and lower level group (a *manifold* of LS terms with fine-structure
levels J and zero-field energies E_J), the Hamiltonian in a field B is

```
H = H0 + μB·B·(g_L L_z + g_s S_z)
  = H0 + μB·B·[ g_J M  (diagonal)  +  (g_s − g_L)⟨J M|S_z|J±1 M⟩  (off-diagonal) ]
```

M is conserved, so H is block-diagonal in M, and each M block is diagonalised
numerically. This works for any number of J levels and for several coupled terms.

Component strengths are |⟨u|d_q|l⟩|². The eigenvectors are expanded on the LS basis,
and the reduced element is

|⟨L‖d‖L′⟩|² = l_max (2L+1)(2L′+1) {l l′ 1; L′ L L_parent}² R².

The phases of both the Zeeman and the dipole operator come from one Clebsch–Gordan
(Condon–Shortley) convention.

Hydrogen-like ions use the same machinery, with each (n l) term handled as a
j = l ± ½ doublet. The field does not couple different l, so a line is the sum of
its l → l′ multiplets. The ingredients are:

* Dirac energies with the reduced-mass Rydberg constant, plus the Lamb shift from Bethe-logarithm fits;
* radial integrals from Gordon's closed form (Ann. Phys. 394, 1031, 1929; `radial_integral`),
  evaluated with exact rational polynomials before the final square root;
* the validity limit |B| ≤ Z²·5·10⁴ / n⁴ T (`HydrogenLikeIon.field_limit`).

Ions are named in spectroscopic notation (`"Ar XVIII"`, the notation of NIST ASD) or by
charge (`"Ar17+"`, `"Ar 17+"`); `zpb.parse_spectrum` reads both and gives the element, Z
and charge. `hydrogen_like(ion)` builds any hydrogen-like ion: H I, D I, T I, He II, C VI and
Ne X carry the n ranges validated against reference data; other ions are not range-checked.
The mass is the nuclear mass for H, D and T and the standard atomic weight otherwise
(`hydrogen_like("He II", mass_amu=3.0149)` for an isotope). Above Z = 10 a warning is issued:
the Lamb shift is a Bethe-logarithm fit and finite nuclear size, higher-order QED and
bound-electron g corrections are not included. Against the NIST Ritz wavelengths, Lyman α
is short by 0.15 mÅ for C VI (4·10⁻⁶), 0.38 mÅ for Ar XVIII (1·10⁻⁴) and 0.50 mÅ for
Fe XXVI (3·10⁻⁴, 2 eV), mostly from the underestimated 1s Lamb shift.

Observation geometry and polarisation:

* π components are weighted by sin²θ and σ components by (1+cos²θ)/2, where θ is the
  angle between the line of sight and B.
* `polarization` selects components: `"all"` (angle-weighted π+σ, the default),
  `"none"` (no angular weighting), `"pi"`, `"sigma"`, `"sigma+"`, `"sigma-"`.
* σ⁺ means ΔM = M_upper − M_lower = +1. The label identifies the magnetic
  selection rule, and the wavelength comes from the two dressed energies.
* `polarization=zpb.Polarizer(angle_deg)`: an ideal linear polarizer whose axis is at
  `angle_deg` from the projection of B on the sky (0 passes the π light at θ = 90°).
  It changes only the class weights before the convolution, to sin²θ cos²ψ for π and
  (cos²θ cos²ψ + sin²ψ)/2 for σ±; two crossed polarizers add up to `"all"`. The same
  object works in `line_profile`, `Components`, `LineModel` and `StarkLineModel`. The
  axes follow the EZSSS theory manual: ψ turns from ê_A (the projection of +B on the
  sky) towards ê_B = (−sin φ, cos φ, 0); the sense of rotation matters only with an
  oblique electric field.
* Stokes vector (optional, separate methods): `stokes_weights`, `Components.stokes`,
  `LineModel.stokes_discrete` and `LineModel.stokes_spectrum` / `stokes_profile` return
  I, Q, V (U = 0, Q referred to the projected B; V = positive minus negative helicity):
  π: (sin²θ, sin²θ, 0), σ±: ((1+cos²θ)/2, −sin²θ/2, ±cos θ). A polarizer at ψ transmits
  (I + Q cos 2ψ)/2 and a circular analyser (I ± V)/2, so one Stokes evaluation serves
  any polarizer angle.

Wavelengths between 2000 and 20 000 Å are converted to air with the Peck & Reeder formula of NIST ASD (standard air); outside that range they stay in vacuum, as in NIST ASD and StarkZee.

Profiles are Voigt functions per component. The Gaussian width combines Doppler
(Ti) and instrument FWHM in quadrature; the Lorentzian width is given directly.
Profiles are area-normalised, so their integral equals the sum of the weighted strengths.
How they are evaluated:

* Pure Gaussian and pure Lorentzian profiles are summed directly.
* All components share one Lorentzian width, so a Voigt profile is computed as the
  Gaussian sum convolved with one Lorentzian. On a uniform wavelength grid (such as
  `np.linspace`) this is an FFT convolution, exact to about 10⁻¹² of the peak.
  Other grids, or `use_fft=False`, use `scipy.special.voigt_profile` per component.
* `method="split"` (uniform grids): components are grouped by width (sort and split),
  and in each group every Gaussian width is split as σᵢ² = σ_r,g² + σ_s,ᵢ². Every
  component is spread on a fine grid as a narrow Gaussian (σ_s,ᵢ); each group is
  transformed once and multiplied by its common Gaussian (σ_r,g), and the sum of the
  groups by the Lorentzian, with one inverse FFT. Gaussian ∗ Gaussian is a Gaussian, so
  this is the same profile, to about 10⁻¹¹ of the peak (FFT round-off).
  `method="direct"` is the evaluation above. The default `method="auto"` uses split
  for Voigt profiles and for Gaussian ones with at least 2¹⁷ grid points ×
  components, where it is faster. Non-uniform grids, `use_fft=False`, pure Lorentzian
  profiles and fine grids beyond the FFT size limit always use the direct path.

Physical constants come from `scipy.constants` (`zeemanpb/constants.py`).

## Installation

```
pip install .                    # from this folder; needs numpy and scipy
pip install -e ".[test]"         # editable, for development, with pytest
pip install ".[plot,fast]"       # optional extras: matplotlib (examples); numexpr (faster profiles)
pip install ".[wigner]"          # optional: exact Wigner symbols in C (needs a C compiler on Windows)
pip install ".[docs]"            # optional: Sphinx, for the HTML documentation
```

The examples need the `plot` extra.

## Usage

```python
import numpy as np
import zeemanpb as zpb

# He I 5876 (2p 3P – 3d 3D) at 3 T
he = zpb.ls_line("He I 5876")
c = he.components(B=3.0)            # wavenumber_cm, strength, delta_m, M_upper, M_lower, labels
print(c.sorted().table(theta_deg=90))
wl = np.linspace(5874, 5878, 3000)
I = zpb.line_profile(c, wl, Ti_eV=2.0, theta_deg=90, polarization="all", instrument_fwhm_A=0.02)

# C VI 5290 Å (n = 8 → 7) at 2.5 T, Ti = 300 eV
cvi = zpb.hydrogen_like("C VI").transition(8, 7)
c6 = cvi.components(B=2.5)
I6 = zpb.line_profile(c6, np.linspace(5285, 5296, 4000), Ti_eV=300, theta_deg=90)

# non-statistical (e.g. charge-exchange) l populations, relative per sub-level
cvi_cx = zpb.hydrogen_like("C VI").transition(8, 7, l_population={5: 2.0, 6: 1.5})
```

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

Every entry is validated when it is loaded or passed in. A misspelt or missing key,
a J that L and S don't allow, a repeated J, an l that doesn't change by 1, or an L
that the parent and l can't form all raise an error naming the line. Levels keep
their order in the file. `save_lines` writes one level per text line, which is the
format of the package file.

### Fitting

`LineModel` and `StarkLineModel` prepare a line once and then evaluate it quickly
at each new set of parameters. They return a `DiscreteSpectrum` (`wavenumber_cm`,
observed `strength`, `delta_m`) of fixed length and order at every field, which
keeps fit residuals smooth. The last field's solution is cached, so changing only
the viewing angle, the polarization or the profile parameters costs no new
diagonalization.

```python
model = zpb.LineModel("He I 5876")                        # or an LSTransition / TransitionSum
s = model.discrete_spectrum(B=3.0, theta_deg=90)          # s.wavenumber_cm, s.strength, s.delta_m
I = model.spectrum(wl, B=3.0, theta_deg=90, Ti_eV=5.0)    # broadened, as line_profile

# hydrogen-like lines in B and a static electric field F [V/m] at any angle to B
stark = zpb.StarkLineModel("C VI", 8, 7)
s = stark.discrete_spectrum(B=2.5, F=2e5, field_angle_deg=90, theta_deg=80)
```

`StarkLineModel` diagonalizes the full n shell (2n² states), so the electric field
mixes l and M. Its components therefore have no single ΔM (`delta_m` is `None`).
The polarization is either unpolarized (`"all"`), unweighted (`"none"`) or a
polarizer angle.

Hot time per call (B changed every call; Windows, numpy with MKL):

| line | `components(B)` | `LineModel` | `StarkLineModel` |
|---|---|---|---|
| C III 4647 | 72 µs | 52 µs | |
| He I 5876 | 88 µs | 65 µs | |
| D I 6561 (3→2) | 65 µs | 44 µs | 137 µs |
| He II 4686 (4→3) | 81 µs | 57 µs | 252 µs |
| C VI 5290 (8→7) | 168 µs | 116 µs | 1.5 ms |

### Main names

| Object | Purpose |
|---|---|
| `ls_line(name or dict)`, `list_lines()`, `find_line(name)` | LS multiplets from the line data or a dict |
| `load_lines(path)`, `save_lines(lines, path)`, `validate_line(entry)` | JSON line files |
| `hydrogen_like(ion).transition(n_upper, n_lower)` | hydrogen-like lines (`TransitionSum`) |
| `LSTransition.components(B)` → `Components` | component wavenumbers, strengths, `delta_m`, M values, labels |
| `Components.weighted(theta_deg, polarization)` | angle- and polarisation-weighted strengths |
| `Components.discrete_spectrum(theta_deg, polarization)` → `DiscreteSpectrum` | observed discrete spectrum |
| `Components.wavelength_air_A`, `.wavelength_vacuum_A` | component wavelengths [Å] |
| `line_profile(components, wavelength_A, Ti_eV, ...)` | broadened spectrum |
| `LineModel(line)` | fast repeated evaluation for fitting (B, angle, polarization, profile) |
| `StarkLineModel(ion, n_upper, n_lower)` | hydrogen-like lines in B and a static electric field |
| `LSTerm`, `LSManifold`, `LSTransition`, `TransitionSum` | build your own level groups and lines |
| `LSManifold.eigenstates(B)` | energies, eigenvectors, M values, labels |
| `vacuum_to_air`, `polarization_weight` | air wavelengths; π/σ angular weights |
| `wigner3j`, `wigner6j`, `clebsch_gordan`, `m_values` | exact angular-momentum algebra |

### Package layout

| Module | Content |
|---|---|
| `radiator.py` | the radiator: `LSTerm`, `LSManifold`, `Eigenstates`, `LSTransition`, `TransitionSum` (Hamiltonian, dipole matrix) |
| `_engine.py` | private block engine shared by all routes: M blocks of all manifolds diagonalized in one call |
| `spectrum.py` | results: `Components`, `DiscreteSpectrum`, `POLARIZATIONS`, `polarization_weight`, `vacuum_to_air` |
| `line_model.py` | `LineModel`: repeated evaluation for fitting |
| `stark.py` | `StarkLineModel`: hydrogen-like n shells in magnetic and electric fields |
| `broadening.py` | `line_profile`, `doppler_sigma`: Doppler, instrument and Lorentzian broadening |
| `multiplets.py` | LS multiplets: `list_lines`, `find_line`, `ls_line`, `ls_reduced_element` |
| `line_data.py` | JSON line files: `load_lines`, `save_lines`, `validate_line`; the entry format |
| `data/ls_lines.json` | the LS multiplets (level energies, J, g_J, masses) |
| `hydrogen_like.py` | hydrogen-like ions: Dirac + Lamb energies, radial integrals, `hydrogen_like(ion)` |
| `elements.py` | element symbols, standard atomic weights, `parse_spectrum` (spectroscopic or charge notation) |
| `angular.py` | Wigner symbols and Clebsch–Gordan coefficients |
| `constants.py` | physical constants from `scipy.constants` |
| `plotting.py` | optional matplotlib helpers |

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
Timings for C VI 8→7 (392 states, 994 component pairs):

| | exact | pywigxjpf |
|---|---|---|
| first call (empty symbol cache) | 22 ms | 17 ms |
| new `LSTransition` object, cached symbols | 12 ms | 12 ms |
| `components(B)` again on the same object (new field) | 0.17 ms | 0.17 ms |

A new object builds its basis, dipole matrices and component list once (cached on
the object), so reuse the object when scanning the field. At each field the M blocks
of all its manifolds are centred on their mean energy, padded into one stack and
diagonalized in a single call: a closed form for 2×2 blocks (every hydrogen-like
line), one batched `eigh` otherwise.

### Profile speed

`line_profile` uses the optional package [numexpr](https://pypi.org/project/numexpr/)
(multi-threaded exponentials, included in Anaconda) when it is installed. For the
C VI 8→7 line (994 components, 4000 points):

| profile | split (auto) | direct, numexpr | direct, numpy | per-component scipy Voigt |
|---|---|---|---|---|
| Gaussian (Ti = 300 eV) | 3.9 ms (5.1 ms without numexpr) | 13 ms | 28 ms | |
| Voigt (Ti = 300 eV, Lorentz FWHM 0.05 Å) | 6.1 ms (7.3 ms without numexpr) | 31 ms | 60 ms | 490 ms |

Split against direct, one `line_profile` call (B = 3 T, θ = 60°, 4000-point grid):

| line | Gaussian, Ti = 5 eV | Gaussian + instrument | Voigt, L = 0.05 Å | Voigt, L = 0.5 Å |
|---|---|---|---|---|
| He I 5876 | 1.18 → 0.62 ms | 1.55 → 0.71 ms | 1.69 → 1.10 ms | 2.6 → 1.6 ms |
| C III 4647 | 0.50 → 0.48 ms | 0.47 → 0.52 ms | 1.03 → 0.87 ms | 1.06 → 1.02 ms |
| D I 3→2 | 1.00 → 0.68 ms | 1.01 → 0.81 ms | 1.83 → 1.46 ms | 3.6 → 2.4 ms |
| C VI 8→7 | 8.8 → 1.3 ms | 11.9 → 2.1 ms | 8.4 → 1.5 ms | 12.6 → 2.4 ms |

On 200-point grids split is faster for Voigt profiles (by 1.1–3.4×) and about
100 µs slower for small Gaussian ones, which is why `auto` keeps those on the direct sum.

Gaussian components more than 12 σ from a block of grid points are skipped, so narrow
lines on wide grids cost less. numexpr is used only for large blocks: for small ones its thread start-up costs
more than it saves. Exponents far in the tails are clamped at −700, because exp is
7–17× slower when it underflows. That made narrow lines on wide grids 1.6–2.2× faster
(C III 4647 at 5 eV: 1.2 → 0.51 ms on 4000 points).

## Examples (`examples/`, outputs in `examples/output/`)

| Script | Content |
|---|---|
| `example_HeI_CVI.py` | He I and C VI profiles in high fields |
| `example_HeI6678_12p5T.py` | He I 6678 at 12.5 T, Ti = 0.2, 1, 5 eV |
| `example_DT_Balmer_alpha.py` | D and T Balmer α, 12.5 T and 0 T |
| `resolution_requirements.py` | instrument FWHM needed to resolve the isotopes |

## Tests

`python -m pytest tests -q` runs the physics checks:

| File | Checks |
|---|---|
| `test_ls_lines.py` | component counts and sum rules (total strength conserved, π : σ⁺ : σ⁻ = 1 : 1 : 1); weak-field anomalous Zeeman shifts, the singlet normal triplet, the Paschen-Back limit; coupled terms |
| `test_line_data.py` | the JSON file, dict input, save/load round trip, validation errors |
| `test_hydrogen_like.py` | radial integrals, field limit, l populations |
| `test_dense_reference.py` | the block engine against an independent dense diagonalization |
| `test_line_model.py` | `LineModel` against `components`; the closed-form 2×2 solver |
| `test_stark.py` | `StarkLineModel`: F = 0 equals `LineModel`, linear Stark limit, field-direction invariance, polarizers, cache |
| `test_broadening.py` | profile area and polarisation; FFT Voigt and numexpr paths against `scipy.special.voigt_profile` |
| `test_split.py` | `method="split"` against the direct sum and scipy's Voigt (4 lines × 7 profiles × 3 grids, options, grid shapes, area, random width groups, numpy/numexpr, fallbacks, `auto`, both models), to 5·10⁻¹¹ of the peak |
| `test_spectrum.py` | air wavelengths (NIST example, vacuum cut-offs) |
| `test_nist.py` | `nist_line` from saved NIST extracts (`tests/data`): He I 5876 equals the catalogue, NIST g, parent inference, errors; the download test runs with `ZEEMANPB_NETWORK_TESTS=1` |
| `test_elements.py` | spectrum names in both notations, hydrogen-like ions of any element, masses, the high-Z warning, Lyman α against NIST |
| `test_polarizer.py` | `Polarizer`: crossed polarizers add to the unpolarized spectrum, equal (I + Q cos 2ψ)/2, limits of I, Q, V, agreement with the dipole vectors of `StarkLineModel` at F = 0 |
| `test_angular.py` | Wigner symbols against sympy values; both backends |

ADAS603/xPaschen, the historical reference for the project, was used for local
comparisons (not distributed). zeemanpb differs from it where the C code approximates:
it uses the exact factor g_s − g_L for the coupling of the J levels of a term (the C code
uses 1, a shift of up to about 3 mÅ at intermediate fields) and exact LS g_J values. The
package runs independently of ADAS603 and xPaschen.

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

[docs/missing_physics.md](docs/missing_physics.md) lists each missing effect with the conditions
where it matters, its size in MCF plasmas, the work to add it and its estimated speed cost.
