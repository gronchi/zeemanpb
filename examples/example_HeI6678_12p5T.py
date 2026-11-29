"""Example: He I 6678 A (2p 1P1 - 3d 1D2) at B = 12.5 T, theta = 90 deg,
for Te = Ti = 0.2, 1 and 5 eV.

Note: in this model only Ti enters the profile (Doppler broadening);
Te would matter only through Stark/electron-impact broadening, which is not
included.  Te = Ti is therefore equivalent to setting Ti alone.

Run from the repository root:   python examples/example_HeI6678_12p5T.py
Produces examples/output/HeI6678_12p5T.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import zeemanpb as zpb

out = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(out, exist_ok=True)

B, theta = 12.5, 90.0
temps = [0.2, 1.0, 5.0]                                  # Te = Ti [eV]

tr = zpb.ls_line("He I 6678")
c = tr.components(B)
print(f"He I 6678 at B = {B} T, theta = {theta} deg: {len(c)} components")
print(c.sorted().table(theta_deg=theta))

lc = c.mean_wavelength_A()
wl = np.linspace(lc - 4.5, lc + 4.5, 6000)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2, 1]})
colours = ["#2a6fdb", "#e07b00", "#c0392b"]
profiles = {}
for T, col in zip(temps, colours):
    I = zpb.line_profile(c, wl, Ti_eV=T, theta_deg=theta)
    Ipi = zpb.line_profile(c, wl, Ti_eV=T, theta_deg=theta, polarization="pi")
    Isg = zpb.line_profile(c, wl, Ti_eV=T, theta_deg=theta, polarization="sigma")
    profiles[T] = (I, Ipi, Isg)
    fwhm = 2.3548 * zpb.doppler_sigma(lc, T, tr.mass_amu)
    ax1.plot(wl, I, color=col, lw=1.6, label=f"Te = Ti = {T:g} eV (Doppler FWHM {fwhm:.3f} Å)")

# discrete spectrum (observed strength at theta)
lam, s = c.wavelength_air_A, c.weighted(theta)
ymax = max(p[0].max() for p in profiles.values())
for q, col in [(0, "k"), (1, "#7b2cbf"), (-1, "#2d6a4f")]:
    m = c.delta_m == q
    ax1.vlines(lam[m], 0, 0.15 * ymax * s[m] / s.max(), color=col, lw=2)
ax1.set_xlabel("wavelength (air) [Å]")
ax1.set_ylabel("intensity [arb./Å]")
ax1.set_title(f"He I 6678  B = {B} T  θ = {theta:g}°   (lines: σ⁺ / π / σ⁻ components)")
ax1.legend(frameon=False, fontsize=8, loc="upper right")
ax1.grid(alpha=0.25)

# zoom on the red sigma component to show the line shape vs temperature
cen_sm = np.average(lam[c.delta_m == -1], weights=s[c.delta_m == -1])
z = (wl > cen_sm - 1.2) & (wl < cen_sm + 1.2)
for T, col in zip(temps, colours):
    I = profiles[T][0]
    ax2.plot(wl[z], I[z] / I[z].max(), color=col, label=f"{T:g} eV")
ax2.set_title("σ⁻ (red) component, peak-normalised")
ax2.set_xlabel("wavelength (air) [Å]")
ax2.grid(alpha=0.25)
ax2.legend(frameon=False)
fig.tight_layout()
fname = os.path.join(out, "HeI6678_12p5T.png")
fig.savefig(fname, dpi=140)
plt.close(fig)

# centroids
for q, n in [(1, "sigma+"), (0, "pi"), (-1, "sigma-")]:
    m = c.delta_m == q
    print(f"  {n:7s} centroid {np.average(lam[m], weights=s[m]):.4f} A")
print(f"  pi-sigma splitting: {np.average(lam[c.delta_m == 0], weights=s[c.delta_m == 0]) - np.average(lam[c.delta_m == 1], weights=s[c.delta_m == 1]):.4f} A")

print("written", fname)
