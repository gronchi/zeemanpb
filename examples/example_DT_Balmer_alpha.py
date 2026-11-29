"""Balmer alpha (n = 3 -> 2) of deuterium and tritium, theta = 90 deg, Te = Ti = 0.2, 1, 5 eV,
at B = 12.5 T and 0 T.

Model (zeemanpb hydrogen-like ions):
  * every n l j level: Dirac energy with the isotope's reduced-mass Rydberg + Lamb shift,
    so the D-T isotope shift (~0.6 A) comes out of the calculation, not as an input,
  * Zeeman / Paschen-Back mixing of j = l +- 1/2 within each (n l) term,
  * Doppler broadening with the isotope mass; no instrument function.
  * F_T is the tritium fraction of the emitting atoms (illustrative value).

Not included (model limitations, important for hydrogen):
  * Stark effect.  The motional field v x B (~1.2 kV/cm for D at 1 eV, 12.5 T) alone would
    split n = 3 by ~0.5 cm-1, but E perp B only couples levels that the Zeeman effect
    has already separated by mu_B B = 5.8 cm-1, so at 12.5 T it is reduced to shifts of
    ~0.04 cm-1 (~0.02 A) and ~1 % intensity mixing (estimate).  Plasma microfields add
    Stark broadening at high electron density.
  * Te does not enter (only Ti, via Doppler).

Run from the repository root:  python examples/example_DT_Balmer_alpha.py
Writes examples/output/DT_Balmer_alpha_12p5T.png
"""
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({                                         # large fonts for slides (16:9)
    "font.size": 16, "axes.titlesize": 17, "axes.labelsize": 17, "xtick.labelsize": 15,
    "ytick.labelsize": 15, "legend.fontsize": 15, "figure.titlesize": 19, "lines.linewidth": 2.0,
})

import zeemanpb as zpb

B, THETA, TEMPS = 12.5, 90.0, [0.2, 1.0, 5.0]
F_T = 0.5                                                     # T / (D + T)

trD = zpb.hydrogen_like("D I").transition(3, 2)
trT = zpb.hydrogen_like("T I").transition(3, 2)

print(f"Balmer alpha, theta = {THETA:g} deg, T fraction = {F_T}")
for Bf in (B, 0.0):
    for lab, tr in [("D", trD), ("T", trT)]:
        c = tr.components(Bf)
        s, lam = c.weighted(THETA), c.wavelength_air_A
        cen = [np.average(lam[c.delta_m == q], weights=s[c.delta_m == q]) for q in (1, 0, -1)]
        print(f"  B = {Bf:4.1f} T  {lab}: {len(c):3d} components, centroids sigma+ {cen[0]:.4f}  "
              f"pi {cen[1]:.4f}  sigma- {cen[2]:.4f} A")

lc = 0.5 * (trD.components(0.0).mean_wavelength_A() + trT.components(0.0).mean_wavelength_A())
wl = np.linspace(lc - 5.5, lc + 5.5, 8000)

fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
cols = []
for row, Bf in enumerate([B, 0.0]):
    cD, cT = trD.components(Bf), trT.components(Bf)
    for j, T in enumerate(TEMPS):
        ID = (1 - F_T) * zpb.line_profile(cD, wl, Ti_eV=T, theta_deg=THETA)
        IT = F_T * zpb.line_profile(cT, wl, Ti_eV=T, theta_deg=THETA)
        It = ID + IT
        cols += [ID, IT, It]
        ax = axes[row, j]
        ax.plot(wl, It, "k", lw=2.6, label="total")
        ax.plot(wl, ID, color="#2a6fdb", label="D")
        ax.plot(wl, IT, color="#d1495b", label="T")
        ax.grid(alpha=0.25)
        ax.set_title(f"B = {Bf:g} T,  T = {T:g} eV")
        ax.set_xticks(np.arange(np.ceil(wl[0] / 2) * 2, wl[-1], 2))
    axes[row, 0].set_ylabel("intensity [arb.]")
for ax in axes[1]:
    ax.set_xlabel("wavelength (air) [Å]")
axes[0, 0].legend(frameon=False, loc="upper left")
fig.suptitle(f"Balmer α (D, T),  θ = {THETA:g}°,  Te = Ti,  T fraction = {F_T:g}")
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "DT_Balmer_alpha_12p5T.png"), dpi=200)
plt.show()

print("written", os.path.join(out, "DT_Balmer_alpha_12p5T.png"))
