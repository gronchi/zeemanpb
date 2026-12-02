"""Example: viewing angle and polarization for He I 6678 (2p 1P1 - 3d 1D2, the normal
Zeeman triplet) at B = 3 T, Ti = 1 eV.

Left: unpolarized profiles at several angles theta between the line of sight and B.
Middle: theta = 90 deg behind a linear polarizer along (psi = 0) and across (psi = 90 deg)
the projected B. Right: theta = 30 deg behind an ideal circular analyzer, (I + V)/2 and
(I - V)/2 from the Stokes profiles.

Run from the repository root:   python examples/example_polarization.py
Writes examples/output/polarization.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import zeemanpb as zpb

out = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(out, exist_ok=True)

B, Ti = 3.0, 1.0
model = zpb.LineModel("He I 6678")
lc = model.components(B).mean_wavelength_A()
wl = np.linspace(lc - 1.5, lc + 1.5, 3000)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)

ax = axes[0]
for theta, color in zip((90, 60, 30, 0), ("k", "#2a6fdb", "#e07b00", "#c0392b")):
    ax.plot(wl, model.spectrum(wl, B=B, theta_deg=theta, Ti_eV=Ti), color=color, lw=1.4,
            label=f"θ = {theta}°")
ax.set(title="Unpolarized, viewing angle θ", ylabel="intensity [1/Å]")

ax = axes[1]                        # the two add up to the unpolarized profile
for psi, color, what in ((0, "#2a6fdb", "π"), (90, "#c0392b", "σ")):
    ax.plot(wl, model.spectrum(wl, B=B, theta_deg=90, Ti_eV=Ti, polarization=zpb.Polarizer(psi)),
            color=color, lw=1.4, label=f"polarizer ψ = {psi}° ({what})")
ax.set(title="θ = 90°, linear polarizer")

ax = axes[2]
I, Q, V = model.stokes_spectrum(wl, B=B, theta_deg=30, Ti_eV=Ti)
ax.plot(wl, I, color="0.6", lw=1, ls="--", label="I")
ax.plot(wl, (I + V) / 2, color="#2a6fdb", lw=1.4, label="(I + V)/2")
ax.plot(wl, (I - V) / 2, color="#c0392b", lw=1.4, label="(I − V)/2")
ax.set(title="θ = 30°, circular analyzer")

for ax in axes:
    ax.set(xlim=(wl[0], wl[-1]), ylim=(0, None), xlabel="wavelength (air) [Å]")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, frameon=False)
fig.suptitle(f"He I 6678 (normal Zeeman triplet)   B = {B:g} T,  Ti = {Ti:g} eV", y=0.99)
fig.tight_layout()
fname = os.path.join(out, "polarization.png")
fig.savefig(fname, dpi=120)
plt.close(fig)
print("written", fname)
