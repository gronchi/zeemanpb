"""Instrument resolution needed to resolve He I 6678 (4He/3He) and Balmer-alpha (D/T) features
at B = 12.5 T and 0 T, theta = 90 deg.

Criterion (Rayleigh-like): two features are "resolved" when the total profile has a dip
between them of at least DIP (20 %) below the weaker of the two peaks.  The instrument
function is a Gaussian of FWHM w_instr, convolved with the Doppler profile (Ti) and all
Zeeman/fine-structure components (zeemanpb).  For each feature and Ti the largest w_instr
that still satisfies the criterion is found by bisection.

Run from the repository root:  python examples/resolution_requirements.py
Writes examples/output/resolution_*.png
"""
import os
import sys
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import zeemanpb as zpb

plt.rcParams.update({"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 17,
                     "ytick.labelsize": 17, "legend.fontsize": 16, "lines.linewidth": 2.6})

B, THETA = 12.5, 90.0
DIP = 0.20                                                    # required dip below weaker peak
DLAMBDA_3HE, M_3HE = 0.498, 3.016029
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- component sets
def he(Bf):
    c4 = zpb.ls_line("He I 6678").components(Bf)
    dsig = DLAMBDA_3HE * 1e8 / c4.mean_wavelength_A() ** 2
    return c4, replace(c4, wavenumber_cm=c4.wavenumber_cm - dsig, mass_amu=M_3HE)


def dt(Bf):
    return (zpb.hydrogen_like("D I").transition(3, 2).components(Bf),
            zpb.hydrogen_like("T I").transition(3, 2).components(Bf))


def centroid(c, q):
    s = c.weighted(THETA)
    m = c.delta_m == q
    return np.average(c.wavelength_air_A[m], weights=s[m])


def fs_positions(c):
    """Strongest red (3d5/2-2p3/2) and blue (3d3/2-2p1/2) fine-structure lines at B = 0."""
    s, lam = c.weighted(THETA), c.wavelength_air_A
    red = lam[np.argmax(s)]
    blue_m = lam < red - 0.1
    return lam[blue_m][np.argmax(s[blue_m])], red


# ---------------------------------------------------------------- criterion
def profile(comps, wl, Ti, w):
    return sum(f * zpb.line_profile(c, wl, Ti_eV=Ti, theta_deg=THETA, instrument_fwhm_A=w) for c, f in comps)


def dip_ok(comps, a, b, Ti, w):
    a, b = min(a, b), max(a, b)
    d = b - a
    wl = np.linspace(a - 0.5 * d, b + 0.5 * d, 1201)
    I = profile(comps, wl, Ti, w)
    # genuine local maxima only: a shoulder or the wing of one merged peak is not "resolved"
    peaks = np.where((I[1:-1] > I[:-2]) & (I[1:-1] >= I[2:]))[0] + 1
    if len(peaks) < 2:
        return False
    ia = peaks[np.argmin(np.abs(wl[peaks] - a))]
    ib = peaks[np.argmin(np.abs(wl[peaks] - b))]
    if ia == ib or abs(wl[ia] - a) > 0.4 * d or abs(wl[ib] - b) > 0.4 * d:
        return False
    between = I[min(ia, ib):max(ia, ib) + 1].min()
    return between <= (1 - DIP) * min(I[ia], I[ib])


def max_instr(comps, a, b, Ti):
    if not dip_ok(comps, a, b, Ti, 1e-4):
        return 0.0                                            # Doppler-limited
    lo, hi = 1e-4, 4.0
    while hi - lo > 1e-6:                                     # 1e-6 A, far below quoted precision
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if dip_ok(comps, a, b, Ti, mid) else (lo, mid)
    return lo


# ---------------------------------------------------------------- features
def features():
    he_B, he_0 = he(B), he(0.0)
    dt_B, dt_0 = dt(B), dt(0.0)
    F = []
    c4 = he_B[0]
    F.append(("He I 6678", "Zeeman π–σ", f"{B:g} T", [(c4, 1.0)], centroid(c4, 0), centroid(c4, 1)))
    F.append(("He I 6678", "⁴He–³He isotope", f"{B:g} T", [(he_B[0], .5), (he_B[1], .5)],
              centroid(he_B[0], 0), centroid(he_B[1], 0)))
    F.append(("He I 6678", "⁴He–³He isotope", "0 T", [(he_0[0], .5), (he_0[1], .5)],
              he_0[0].mean_wavelength_A(), he_0[1].mean_wavelength_A()))
    cD = dt_B[0]
    F.append(("Balmer α", "Zeeman π–σ", f"{B:g} T", [(cD, 1.0)], centroid(cD, 0), centroid(cD, 1)))
    F.append(("Balmer α", "D–T isotope", f"{B:g} T", [(dt_B[0], .5), (dt_B[1], .5)],
              centroid(dt_B[0], 0), centroid(dt_B[1], 0)))
    F.append(("Balmer α", "D–T isotope", "0 T", [(dt_0[0], .5), (dt_0[1], .5)],
              dt_0[0].mean_wavelength_A(), dt_0[1].mean_wavelength_A()))
    for lab, c in [("D", dt_0[0]), ("T", dt_0[1])]:
        a, b = fs_positions(c)
        F.append(("Balmer α", f"fine structure ({lab})", "0 T", [(c, 1.0)], a, b))
    return F


if __name__ == "__main__":
    TI_TABLE = [0.2, 1.0, 5.0]
    feats = features()
    print(f"Max Gaussian instrument FWHM [A] for a >= {DIP:.0%} dip  (0 = Doppler-limited, not resolvable)")
    print(f"{'line':10s} {'feature':22s} {'B':>7s} {'sep[A]':>7s} " + " ".join(f"{t:>8g}eV" for t in TI_TABLE))
    for line, feat, Bs, comps, a, b in feats:
        w = [max_instr(comps, a, b, T) for T in TI_TABLE]
        print(f"{line:10s} {feat:22s} {Bs:>7s} {abs(b - a):7.3f} " + " ".join(f"{x:10.3f}" for x in w))

    # ---- chart: required instrument FWHM vs Ti
    Tgrid = np.geomspace(0.05, 10, 22)
    sel = [(1, "#2a6fdb", "-", "He I 6678 ⁴He–³He (12.5 T)"), (4, "#e07b00", "-", "Balmer α D–T (12.5 T)"),
           (6, "#7a4fb5", "--", "Balmer α fine structure, D (0 T)"),
           (7, "#c0392b", "--", "Balmer α fine structure, T (0 T)")]
    fig, ax = plt.subplots(figsize=(12, 7.2))
    for idx, col, ls, lab in sel:
        _, _, _, comps, a, b = feats[idx]
        w = np.array([max_instr(comps, a, b, T) for T in Tgrid])
        m = w > 0
        ax.plot(Tgrid[m], w[m], ls, color=col, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("ion temperature Ti [eV]")
    ax.set_ylabel("max instrument FWHM [Å]")
    ax.set_ylim(0, None)
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "resolution_vs_Ti.png"), dpi=150)
    plt.close(fig)

    # ---- example profiles at 1 eV with 0.1 A and 0.3 A instruments
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4))
    for ax, (comps, lo, hi, title) in zip(axes, [
            ([(c, .5) for c in he(B)], 6674.5, 6682.5, "He I 6678 (⁴He + ³He), 12.5 T, Ti = 1 eV"),
            ([(c, .5) for c in dt(B)], 6556.5, 6565.0, "Balmer α (D + T), 12.5 T, Ti = 1 eV")]):
        wl = np.linspace(lo, hi, 4000)
        for w, col in [(0.0, "#14213d"), (0.1, "#2a6fdb"), (0.3, "#e07b00"), (0.6, "#9aa3b2")]:
            I = profile(comps, wl, 1.0, w)
            ax.plot(wl, I / I.max(), color=col, label=("Doppler only" if w == 0 else f"instrument {w:g} Å"))
        ax.set_title(title)
        ax.set_xlabel("wavelength (air) [Å]")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("normalized intensity")
    axes[0].legend(frameon=False, loc="upper left", fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "resolution_profiles_1eV.png"), dpi=150)
    plt.close(fig)
    print("written", OUT)
