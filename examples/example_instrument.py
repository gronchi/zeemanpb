"""Example: instrument functions for He I 5876 at B = 3 T, Ti = 0.5 eV, theta = 90 deg.

Top: four instrument functions (unit area): a Gaussian, a Gaussian with a ghost, a
trapezoid and a measured function (here synthetic: an asymmetric peak sampled every
0.01 A with 1 % noise). Bottom: the line without an instrument function and convolved
with each of them; the areas are the same.

Run from the repository root:   python examples/example_instrument.py
Writes examples/output/instrument.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

import zeemanpb as zpb

out = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(out, exist_ok=True)

# a "measured" instrument function: Gaussian core with a red tail, on 0.01 A pixels
rng = np.random.default_rng(0)
pixels = np.arange(-0.3, 0.3001, 0.01)
shape = np.exp(-0.5 * (pixels / 0.04) ** 2) + 0.35 * np.exp(-np.clip(pixels, 0, None) / 0.06) * (pixels > 0)
measured = shape + 0.01 * rng.standard_normal(pixels.size)

instruments = {
    "Gaussian, FWHM 0.12 Å": zpb.GaussianInstrument(fwhm_A=0.12),
    "Gaussian with a ghost": zpb.GaussianSum(offsets_A=[0.0, 0.25], fwhm_A=[0.08, 0.10], weights=[1.0, 0.15]),
    "trapezoid, top 0.06 Å, base 0.16 Å": zpb.TrapezoidInstrument(top_A=0.06, base_A=0.16),
    "measured (synthetic)": zpb.MeasuredInstrument(pixels, measured, center="peak"),
}

B, Ti = 3.0, 0.5
model = zpb.LineModel("He I 5876")
wl = np.linspace(5874.6, 5876.9, 4000)
plain = model.spectrum(wl, B=B, Ti_eV=Ti)
offsets = np.linspace(-0.35, 0.45, 2000)

fig, axes = plt.subplots(2, 4, figsize=(16, 6.4), gridspec_kw={"height_ratios": [1, 1.6]})
for col, (label, inst) in enumerate(instruments.items()):
    ax = axes[0, col]
    if isinstance(inst, zpb.MeasuredInstrument):
        ax.plot(inst.offset_A, inst.values, "o", ms=2.5, color="0.45", label="samples")
    ax.plot(offsets, inst.kernel(offsets), color="#c0392b", lw=1.4)
    ax.set(title=label, xlim=(offsets[0], offsets[-1]), xlabel="offset [Å]")
    ax.axhline(0, color="0.8", lw=0.8)
    ax.grid(alpha=0.25)

    ax = axes[1, col]
    ax.plot(wl, plain, color="0.55", lw=1.0, label="no instrument")
    ax.plot(wl, model.spectrum(wl, B=B, Ti_eV=Ti, instrument=inst), color="#2a6fdb", lw=1.5,
            label="convolved")
    ax.set(xlim=(wl[0], wl[-1]), ylim=(0, None), xlabel="wavelength (air) [Å]")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.grid(alpha=0.25)
axes[0, 0].set_ylabel("instrument function [1/Å]")
axes[1, 0].set_ylabel("intensity [1/Å]")
axes[1, 0].legend(fontsize=9, frameon=False)
axes[0, 3].legend(fontsize=9, frameon=False)
fig.suptitle(f"He I 5876   B = {B:g} T,  Ti = {Ti:g} eV,  θ = 90°", y=0.995)
fig.tight_layout()
fname = os.path.join(out, "instrument.png")
fig.savefig(fname, dpi=120)
plt.close(fig)
print("written", fname)
