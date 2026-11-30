"""Example: the first code of the README (He I 5876 at 3 T; C VI 8-7 at 2.5 T with its components).

Run from the repository root:   python examples/example_usage.py
Writes examples/output/usage.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import zeemanpb as zpb
from zeemanpb.plotting import plot_components

out = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(out, exist_ok=True)

# He I 5876 (2p 3P - 3d 3D) at 3 T, Ti = 2 eV, instrument FWHM 0.02 A
he = zpb.LineModel("He I 5876")
wl = np.linspace(5874, 5878, 3000)
I = he.spectrum(wl, B=3.0, Ti_eV=2.0, instrument_fwhm_A=0.02)

# C VI 5290 A (n = 8 -> 7) at 2.5 T, Ti = 300 eV
cvi = zpb.LineModel(zpb.hydrogen_like("C VI").transition(8, 7))
wl6 = np.linspace(5285, 5296, 4000)
I6 = cvi.spectrum(wl6, B=2.5, Ti_eV=300)
c6 = cvi.components(B=2.5)          # wavelength_air_A, strength, delta_m (0: pi, +-1: sigma+-)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(wl, I, color="k", lw=1.4)
axes[0].set(xlim=(wl[0], wl[-1]), ylim=(0, None), xlabel="wavelength (air) [Å]", ylabel="intensity [1/Å]",
            title="He I 5876   B = 3 T,  Ti = 2 eV,  θ = 90°")
axes[0].grid(alpha=0.25)
plot_components(c6, wl6, I6, theta_deg=90, xlim=(wl6[0], wl6[-1]), ax=axes[1],
                title="C VI 8→7   B = 2.5 T,  Ti = 300 eV,  θ = 90°")
fig.tight_layout()
fname = os.path.join(out, "usage.png")
fig.savefig(fname, dpi=120)
plt.close(fig)
print("written", fname)
