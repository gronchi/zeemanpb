# Missing physics in zeemanpb

zeemanpb is built for fast line fitting in magnetic-confinement fusion (MCF) plasmas.
This document lists the physics it leaves out. For each item it gives when the item
starts to matter, how large it is under typical MCF conditions, how much work adding
it would take, and how it would change the hot-call time of a fit.

## What is included

* Linear Zeeman effect, μ_B·B·(g_L L_z + g_s S_z), with exact (g_s − g_L) off-diagonal
  terms and g_L = 1 − m_e/M. It is solved by full diagonalization in each M block, so
  B = 0, the anomalous Zeeman, intermediate and Paschen-Back regimes all come from the
  same code.
* LS multiplets from the JSON line data. Several terms can share a manifold, with a
  zero-field admixture (singlet–triplet mixing), when the user builds the `LSManifold`.
* Hydrogen-like ions: Dirac energies with the reduced-mass Rydberg constant, Lamb
  shift, and Gordon radial integrals.
* `StarkLineModel`: a static electric field at any angle to B for hydrogen-like lines,
  using the full n shell (linear Stark effect, l and M mixing).
* π/σ angular weights, polarization selection, and a polarizer angle in `StarkLineModel`.
* Air wavelengths (Peck & Reeder, with the NIST ranges).
* Profiles: Gaussian (Doppler ⊕ instrument) and one common Lorentzian width, evaluated
  by Gaussian splitting with one FFT convolution (`method="split"`, the default for
  Voigt profiles) or directly with an FFT Voigt.

## Summary

Hot-call times are for one `LineModel` / `StarkLineModel` evaluation at a new B
(Windows, numpy + MKL). "Work" is the development effort including tests:
**S** ≈ up to a day, **M** ≈ a few days, **L** ≈ a week or more.

| # | Missing physics | Starts to matter (MCF) | Typical size | Work | Hot-call time: now → with it (est.) | Advice |
|---|---|---|---|---|---|---|
| 1 | Diamagnetic (B²) Zeeman, part within each l | B ≳ 5–10 T, low Z, n ≥ 3 | D Balmer α at 12.5 T: 2–4 mÅ; C VI 8→7 at 2.5 T: < 0.1 mÅ | S (hydrogen-like), M (LS: needs ⟨r²⟩ data) | unchanged (+ ~1–3 µs) | Worth adding as an option |
| 1b | Diamagnetic l-mixing (Δl = ±2) | Near or above `field_limit` (B ~ Z²·5·10⁴/n⁴ T) | Small below the limit | M | D I: 44 → ~85 µs; C VI: 116 µs → ~1.5–2.8 ms | Only via `StarkLineModel`'s full-shell route; not for fits |
| 2 | Hyperfine structure | ³He triplet lines; H/D/T, ⁹Be, ¹¹B only at high resolution and low Ti | ³He 2³S/2³P ≈ 0.2 cm⁻¹ (≈ 0.07 Å at 5876 vs 0.26 Å Doppler at 1 eV); D ≤ 3 mÅ | M (LS + JSON fields), L (cross-J terms, quadrupole) | He I 5876: 65 → ~140 µs; D I 3→2: 44 → ~230 µs | Only for ³He triplets |
| 3 | Singlet–triplet mixing data in the line file | He I near level crossings (3¹D/3³D at ≈ 3.6 T), intercombination lines | α ~ 10⁻²: intensities ~10⁻⁴, except near crossings | S (JSON format for multi-term manifolds + data) | He I 6678: ~20 → ~85 µs | Cheap; add when the data exist |
| 4 | Motional Stark field of thermal ions (v×B) | Hardly ever: single-field tests give up to about 0.35 % change in RMS width for C VI, He II, D at MCF Ti and B | Negligible | M (velocity average) | ×N_v (10–30) of `StarkLineModel` | Not needed |
| 4b | Motional Stark for beams and fast ions (MSE, beam emission, fast-ion D-α) | E = v×B ~ 10⁶–10⁷ V/m | Dominant (Stark ≫ Zeeman) | already possible (`StarkLineModel` at the beam's E) | as `StarkLineModel` | Already covered |
| 5 | Quadratic Stark / mixing between n shells | Beam emission at E ≳ 10⁷ V/m; high n | D n = 3 at 5·10⁶ V/m: ~0.02 cm⁻¹ (~8 mÅ), 10⁻³ of the linear term | M | D I: 137 → ~400 µs; C VI: 1.5 → ~13 ms | Add only for MSE work at high beam energy |
| 6 | Plasma microfield (Stark) broadening | High n, low Z, n_e ≳ 10²⁰ m⁻³ (divertor, detachment) | Balmer α at 10²⁰ m⁻³: ~0.02 Å; high-n Balmer: dominant | L | 10–1000× (profile from a microfield distribution) | Out of scope: use StarkZee |
| 7 | Field-induced forbidden components of LS lines (e.g. He I 4471/4922 2p–4f, 2p–4d) | n_e ≳ 10¹⁹–10²⁰ m⁻³ | Density diagnostic; forbidden components grow ∝ F² | L | as 6 | Out of scope: use StarkZee |
| 8 | Different Lorentzian width per component | Natural or impact widths that differ between components | Small for MCF lines | S | Profile: split Voigt 6 ms + one Lorentzian factor per width class (direct FFT Voigt 31 ms × N_widths; per-component scipy Voigt ~490 ms) | Add width classes if ever needed |
| 9 | Non-statistical sub-level populations (alignment) | Beam- or CX-excited, anisotropic excitation | Up to a few % in π/σ ratios | S (M-population weights); M (density matrix) | unchanged | Small, optional |
| 10 | B and v varying along the line of sight | Long chords, high field gradient | Broadening comparable to Zeeman spread | S (sum over B points); M (batched call) | ×N_B hot calls (batched: est. ~0.3–0.5× per extra point) | Add batched B evaluation if LOS integration is used |
| 11 | Polarization optics in the Zeeman route (Stokes vector, polarizer angle) | Polarimetric measurements | — (geometry, not a correction) | S | unchanged | Done: `Polarizer`, Stokes I, Q, V |
| 12 | ν³ / ν⁴ intensity factor across the line | Never for single lines | ≈ 4·Δλ/λ ≈ 10⁻³ | S | unchanged | Not needed |
| 13 | Bound-electron g-factor (relativistic) corrections | Never in MCF | C VI n = 8: ~2·10⁻⁵ of the Zeeman splitting (~10⁻⁵ Å) | S | unchanged | Not needed |
| 14 | Magnetic-dipole / electric-quadrupole (forbidden) lines | Highly charged heavy ions (W M1 lines) | — (other lines) | M | unchanged | Out of scope |
| 15 | Radiative transfer (opacity) | Optically thick Lyman/Balmer lines in dense divertors | Line-shape distortion | L | — | Out of scope |

## Details

### 1. Diamagnetic (quadratic) Zeeman term

**Physics.** H_dia = e²B²/(8 m_e)·r² sin²θ = k·B²·r² sin²θ, with
k = 4.97·10⁻⁷ cm⁻¹ per T² per a0², and for hydrogen-like states
⟨r²⟩ = n²(5n² + 1 − 3l(l+1))/(2Z²) a0². The operator has rank 0 and rank 2 in L. It
conserves M_L, M_S and so M_J, and couples l with l and l ± 2. Isler's code and the
xPaschen C code leave it out too; StarkZee includes it (`quadratic_zeeman=True`).

**When it matters.** It grows as B²·n⁴/Z², so low-Z, high-n lines at high field are
affected most. Line shifts (upper minus lower, averaged over M):

| Line | B | Shift | Linear Zeeman scale μ_B·B |
|---|---|---|---|
| D I 3→2 (Balmer α) | 12.5 T | 2–4·10⁻³ Å (0.005–0.009 cm⁻¹) | 5.8 cm⁻¹ |
| He I 3d→2p (6678, 5876) | 12.5 T | ≈ 2·10⁻³ Å | 5.8 cm⁻¹ |
| He II 4→3 | 5 T | 1–2·10⁻⁴ Å | 2.3 cm⁻¹ |
| C VI 8→7 | 2.5 T | 3–7·10⁻⁵ Å | 1.2 cm⁻¹ |

This is far below Doppler widths (0.1–4 Å), but it is a systematic shift of the
components. It matters for D/T and He I fits at ITER-like fields when mÅ positions are
needed, for example for the isotope-ratio work.

**Implementation.**
* *Part within each l (option 1).* The Δl = 0 part couples only states already in the
  same M block (j = l ± ½ for hydrogen-like ions, J, J ± 1, J ± 2 of one LS term), so
  the blocks don't change. Precompute a third template per block and solve
  H = H0 + x·Z + x²·Q, with x = μ_B·B. This is one more multiply-add on the stack, so
  the hot call gets only a few µs slower. Hydrogen-like ions have ⟨r²⟩ in closed form
  (S). LS lines need ⟨r²⟩ of the radiating electron, from a hydrogenic estimate
  (quantum defect) or a new JSON field (M).
* *Full l-mixing (option 1b).* Δl = ±2 merges all l of a shell into one manifold per
  M_J. Measured on the engine structure for C VI 8→7: 994 → 3266 component pairs and
  2×2 → 15×15 blocks, so 116 µs → ~2.8 ms. The dense full-shell route of
  `StarkLineModel` does the same physics in ~1.5 ms; for that model the B² operator is
  just one more fixed matrix, at no extra cost. Below `field_limit` the l-mixing
  correction is small, so option 1 is the one for fitting.

### 2. Hyperfine structure

**Physics.** A·I·J (+ B quadrupole for I ≥ 1, J ≥ 1), and the nuclear Zeeman term
−g_I μ_N B I_z. M_F = M_J + m_I is conserved. When electronic Zeeman splittings dominate the hyperfine interaction, the
nuclear and electronic projections approximately decouple. For an electric-dipole
transition with conserved nuclear projection, the leading hyperfine shift is
proportional to (m_I(A_u M_u-A_l M_l)). The observable spacing depends on both
levels and may vanish.

**When it matters.**
* ⁴He, ¹²C, ¹⁶O, ²⁰Ne, ⁴⁰Ca: I = 0, so there is none.
* H, D, T: splittings of the n = 2, 3 levels ≤ 0.006 cm⁻¹ (≤ 3 mÅ at 6563 Å). Negligible
  against Doppler widths.
* ⁹Be, ¹¹B (I = 3/2): ≈ 0.01–0.05 cm⁻¹ (about 2 mÅ at 3000 Å); negligible against a
  10 eV Doppler width (~0.1 Å).
* ³He (I = ½): 2³S and 2³P splittings ≈ 0.2 cm⁻¹, comparable to the fine structure
  (≈ 0.07 Å at 5876 Å, against a 0.26 Å Doppler FWHM at 1 eV). It matters for the ³He
  triplet lines (5876, 3889, 7065, 4471) at Ti ≲ 5 eV. For the singlet line 6678 it is
  < 10⁻³ Å, except near the 3¹D/3³D crossing.

**Implementation.**
* *M.* Optional JSON fields per line: `I`, `mu_I` and `A` (and `B`) per J level. Then
  a basis |term J M_J m_I⟩ (or |J I F M_F⟩), blocks by M_F, and the hyperfine and
  nuclear-Zeeman operators added to H0 and Z. The engine itself doesn't change.
  AtomSpect (`Zeeman_func_HFS`) has the same model and its Rb-87 benchmarks, which
  would give an independent check.
* *L.* A·I·J terms between J levels (AtomSpect leaves them out). They matter when the
  hyperfine and fine-structure splittings are similar, as in ³He 3³D. They fit our
  manifolds naturally, because those already couple J levels.

**Speed (engine structure, measured on synthetic blocks).**
* He I 5876 with I = ½: 24 → 48 states, 3×3 → 6×6 blocks, 71 → 272 pairs; about ×2.2,
  so 65 → ~140 µs.
* D I 3→2 with I = 1: 54 → 412 pairs; about ×5, so 44 → ~230 µs.

Lines without nuclear spin keep today's speed.

### 3. Singlet–triplet mixing in the line data

The engine already handles several terms per manifold with a zero-field admixture
(see the README section on coupled terms). What's missing is a JSON format
for multi-term manifolds and the mixing amplitudes, which come from
atomic-structure calculations.

* **When it matters:** He I near level anticrossings (3¹D/3³D at ≈ 3.6 T), and to
  bring in intercombination components. With α ~ 10⁻², those components carry
  ~10⁻⁴ of the intensity away from crossings.
* **Work:** S.
* **Speed:** He I 6678 alone has 1×1 blocks, about 20 µs. With 3¹D+3³D / 2¹P+2³P it
  has 4×4 blocks and 130 pairs, about 85 µs.

### 4. Motional Stark field (v×B)

**Thermal ions.** E = v×B is spread over the velocity distribution, so a correct
treatment averages `StarkLineModel` over v⊥ (N_v ≈ 10–30 points). The effect is very
small at MCF conditions. Measured with `StarkLineModel` at E = v_th·B, perpendicular
to B, observing at 90°:

| Line | B, Ti | v_th·B | RMS width change | Doppler FWHM |
|---|---|---|---|---|
| C VI 8→7 | 2.5 T, 300 eV | 1.7·10⁵ V/m | 579.7 → 579.8 mÅ | 2.0 Å |
| C VI 8→7 | 5.3 T, 1 keV | 6.7·10⁵ V/m | 722.8 → 725.1 mÅ | 3.7 Å |
| He II 4→3 | 5.3 T, 100 eV | 3.7·10⁵ V/m | 406.6 → 407.9 mÅ | 1.8 Å |
| D I 3→2 | 12.5 T, 1 eV | 1.2·10⁵ V/m | 1777.1 → 1777.3 mÅ | 0.36 Å |

These single-field comparisons estimate sensitivity. A thermal line shape requires a velocity average that retains the correlation between Doppler shift and motional field.

**Beams and fast ions** (beam emission, MSE, fast-ion D-α): E ~ 10⁶–10⁷ V/m and the
Stark effect dominates. `StarkLineModel` already covers this with the beam's E and
angle.

### 5. Quadratic Stark effect (mixing between n shells)

`StarkLineModel` keeps one n shell per level. The second-order shift is
≈ −(F²/16)·n⁴(17n² − 3(n1 − n2)² − 9m² + 19) in atomic units.

* **Size:** for D n = 3 at 5·10⁶ V/m (an 80 keV beam at 2 T) it is ≈ 0.02 cm⁻¹ (~8 mÅ),
  about 10⁻³ of the linear Stark splitting. It grows as F² n⁶.
* **Work:** M. Add the n ± 1 shells to the basis, with the n ≠ n′ elements of z from
  the existing Gordon integrals.
* **Speed:** the dense eigh of the upper shell goes from 128 to 388 states for C VI
  (0.78 → 8.2 ms), and the lower from 98 to 298 (0.48 → 4.3 ms). So C VI gets about
  1.5 → ~13 ms; D I 3→2 (18 → 58 and 8 → 28 states) about 137 → ~400 µs.

### 6–7. Plasma microfield broadening and field-induced forbidden components

These are the core of StarkZee: microfield distributions, ion dynamics, electron
impact operators (PPP/FFM), and E-field coupling between the LS terms of one n (He I
4d–4f–4p).

* **Size:** Balmer α at n_e = 10²⁰ m⁻³ has a Stark FWHM of order 0.02 Å, against a
  0.36 Å Doppler width at 1 eV. High-n Balmer lines in divertor and detached plasmas
  are Stark-dominated.
* **Speed:** a profile needs many field values or a frequency-domain solver, so it is
  10–1000× slower than the hot calls here.
* **Advice:** keep it out of zeemanpb and use StarkZee.

### 8. Per-component Lorentzian widths

Today all components share one Lorentzian, so a Voigt profile is one FFT convolution:
6.1 ms for C VI 8→7 on 4000 points with the split method (31 ms with the direct FFT
Voigt). The split method already sums its width groups in Fourier space before the
Lorentzian factor; different Lorentzian widths would group the components by width
class as well and apply one Lorentzian factor per class before the single inverse FFT,
a small extra cost. The alternative is the per-component scipy Voigt (490 ms). For MCF
lines the natural and impact widths are small and nearly equal across a multiplet, so
this isn't needed.

### 9. Non-statistical sub-level populations

* `l_population` already handles non-statistical l for hydrogen-like ions.
* M-dependent populations (alignment from beam or CX excitation) would need weights per
  eigenstate (S), or a density matrix in the basis for coherent excitation (M).
* They change the π/σ ratios by up to a few % and cost nothing in speed.

### 10. Line-of-sight variation of B and v

A chord sees a range of B (∝ 1/R) and flows. Summing `LineModel` over N_B points costs
N_B hot calls, because the cache holds only the last field. A batched call for an
array of B values, with all fields in one block stack, would cut the fixed per-call
overhead. That is an estimated 0.3–0.5× of a single call per extra point; it hasn't
been measured.

### 11–15. Small or out of scope

* **Polarization optics (11):** done. `Polarizer(angle)` (ideal linear polarizer) works
  in both routes, and the Zeeman route returns Stokes I, Q, V; both are weights per
  component class, with no speed cost on the default path.
* **ν³/ν⁴ factor (12):** ≈ 4·Δλ/λ ≈ 10⁻³ across a line. Not needed.
* **Bound-electron g corrections (13):** about (Zα)²/n² relative, ~2·10⁻⁵ for C VI
  n = 8. Not needed.
* **M1/E2 lines (14)** and **radiative transfer (15):** other physics, out of scope.

## How the estimates were made

* **Engine structures (items 1b, 2, 3).** A synthetic benchmark builds each case's
  exact M-block sizes and |ΔM| ≤ 1 pair list, then times the engine's hot path (padded
  stack, closed-form 2×2 or batched `eigh`, gathered amplitudes) on random matrices.
  On today's structures it reproduces the measured hot calls to 85–90 % (He I 5876: 57
  vs 65 µs; D I 3→2: 37 vs 44 µs; C VI 8→7: 106 vs 116 µs). The ratio of new to
  current synthetic time is applied to the measured time.
* **`StarkLineModel` items (1b, 5).** Dense `numpy.linalg.eigh` timings for the shell
  sizes involved.
* **Physical sizes.** Analytic hydrogenic ⟨r²⟩ and Stark formulas (items 1, 5),
  direct `StarkLineModel` runs (item 4), and literature hyperfine constants (item 2).
  The values are order-of-magnitude, meant to show when an effect matters, not to
  correct a fit.
