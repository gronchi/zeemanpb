"""Matplotlib helpers (optional dependency)."""
from __future__ import annotations

POLARIZATION_STYLE = {0: ("#2a6fdb", r"$\pi$"), 1: ("#d1495b", r"$\sigma^+$"), -1: ("#2e9e6a", r"$\sigma^-$")}


def plot_components(comps, wavelength_A=None, profile=None, theta_deg=90.0, polarization="all", air=True, xlim=None,
                    ax=None, fname=None, title=None):
    """Discrete spectrum of the components (coloured by polarization) and an optional profile."""
    import matplotlib
    if fname and ax is None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=(9, 4.8))
    lam = comps.wavelength_A(air)
    s = comps.weighted(theta_deg, polarization)
    s_max = s.max() if s.max() > 0 else 1.0
    p_max = profile.max() if profile is not None and profile.max() > 0 else 1.0
    for dm, (colour, label) in POLARIZATION_STYLE.items():
        m = (comps.delta_m == dm) & (s > 0)
        if m.any():
            ax.vlines(lam[m], 0, s[m] / s_max, color=colour, lw=1.0, alpha=0.8, label=label)
    if profile is not None:
        ax.plot(wavelength_A, profile / p_max, color="k", lw=1.4, label="profile")
    ax.set_xlabel(f"wavelength ({'air' if air else 'vac'}) [Å]")
    ax.set_ylabel("normalised intensity")
    ax.set_ylim(0, 1.08)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_title(title or f"{comps.name}   B = {comps.B:g} T,  θ = {theta_deg:g}°")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.25)
    if own_figure:
        fig.tight_layout()
        if fname:
            fig.savefig(fname, dpi=150)
            plt.close(fig)
    return ax
