"""Example: He I and C VI line profiles in high magnetic fields.

Run from the repository root:   python examples/example_HeI_CVI.py
Produces PNG files in examples/output/.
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

# --------------------------------------------------------------------------
# 1) He I 5876 (2p 3P - 3d 3D): transition from anomalous Zeeman to Paschen-Back
# --------------------------------------------------------------------------
he = zpb.ls_line("He I 5876")
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
for ax, B in zip(axes.flat, [0.1, 1.0, 3.0, 8.0]):
    c = he.components(B)
    wl = np.linspace(5874.0, 5877.5, 3000)
    I = zpb.line_profile(c, wl, Ti_eV=2.0, theta_deg=90.0, instrument_fwhm_A=0.02)
    plot_components(c, wl, I, theta_deg=90, xlim=(wl[0], wl[-1]), ax=ax, title=f"He I 5876   B = {B} T")
fig.tight_layout()
fig.savefig(os.path.join(out, "HeI5876_vs_B.png"), dpi=140)
plt.close(fig)

# He I 6678 singlet (normal Zeeman) and 7065 triplet at 3 T, observed at 60 deg
for name, half in [("He I 6678", 1.5), ("He I 7065", 1.5), ("He I 4471", 1.0)]:
    tr = zpb.ls_line(name)
    c = tr.components(3.0)
    lc = c.mean_wavelength_A()
    wl = np.linspace(lc - half, lc + half, 3000)
    I = zpb.line_profile(c, wl, Ti_eV=2.0, theta_deg=60.0, instrument_fwhm_A=0.02)
    plot_components(c, wl, I, theta_deg=60, xlim=(wl[0], wl[-1]),
                    fname=os.path.join(out, name.replace(" ", "") + "_3T.png"))

# --------------------------------------------------------------------------
# 2) C VI 5290.5 A (n = 8 -> 7), charge-exchange line, B = 2.5 T, Ti = 1 keV
# --------------------------------------------------------------------------
cvi = zpb.hydrogen_like("C VI").transition(8, 7)
c = cvi.components(2.5)
print(f"C VI 8-7 at 2.5 T: {len(c)} components, mean lambda = {c.mean_wavelength_A():.4f} A")
wl = np.linspace(5286, 5295, 4000)
fig, ax = plt.subplots(figsize=(10, 4.8))
for Ti, col in [(10.0, "#888888"), (100.0, "#2a6fdb"), (1000.0, "k")]:
    for pol, ls in [("all", "-")]:
        I = zpb.line_profile(c, wl, Ti_eV=Ti, theta_deg=90.0, polarization=pol)
        ax.plot(wl, I / I.max(), ls, color=col, label=f"Ti = {Ti:g} eV")
Ipi = zpb.line_profile(c, wl, Ti_eV=10.0, theta_deg=90.0, polarization="pi")
Isg = zpb.line_profile(c, wl, Ti_eV=10.0, theta_deg=90.0, polarization="sigma")
norm = (Ipi + Isg).max()
ax.plot(wl, Ipi / norm, ":", color="#2a6fdb", label=r"$\pi$ (10 eV)")
ax.plot(wl, Isg / norm, ":", color="#d1495b", label=r"$\sigma$ (10 eV)")
ax.set_xlabel("wavelength (air) [Å]")
ax.set_ylabel("normalised intensity")
ax.set_title("C VI n = 8 → 7, B = 2.5 T, θ = 90°")
ax.legend(frameon=False)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(out, "CVI_8-7_2p5T.png"), dpi=140)
plt.close(fig)

# zoom on the fine/Zeeman structure (discrete spectrum + 1 eV Doppler)
wl = np.linspace(5288.5, 5292.5, 4000)
I = zpb.line_profile(c, wl, Ti_eV=1.0, theta_deg=90.0)
plot_components(c, wl, I, theta_deg=90, xlim=(wl[0], wl[-1]),
                fname=os.path.join(out, "CVI_8-7_2p5T_discrete_spectrum.png"))

# --------------------------------------------------------------------------
# 3) Field scan: centroid and pi/sigma separation of He I 5876
# --------------------------------------------------------------------------
Bs = np.linspace(0, 10, 41)
cen = {q: [] for q in (-1, 0, 1)}
for B in Bs:
    cc = he.components(B)
    for q in cen:
        m = cc.delta_m == q
        cen[q].append(np.average(cc.wavelength_air_A[m], weights=cc.strength[m]))
print("He I 5876 sigma+ / pi / sigma- centroids at 10 T:",
      [f"{cen[q][-1]:.4f}" for q in (1, 0, -1)])

print("plots written to", out)
