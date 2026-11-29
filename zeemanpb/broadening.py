r"""Spectral line profiles from Zeeman / Paschen-Back components.

Each component is broadened by a Voigt function. Its Gaussian part combines the
Doppler (ion temperature) and instrument widths in quadrature; its Lorentzian part
represents natural, pressure or Stark broadening. Pure Gaussian and pure Lorentzian
profiles are evaluated directly. Profiles are area-normalized, so the integrated
intensity equals the sum of the angle-weighted component strengths.

Evaluation:

- **Gaussian**: direct sum over components, in blocks of grid points small enough to
  stay in the CPU cache; components farther than ``GAUSS_CUTOFF_SIGMA`` from a block
  are skipped. Large blocks use numexpr (multithreaded) when it is installed, small
  ones numpy. Exponents far in the tails are clamped at -700, because underflowing
  exp is 7-17 times slower (the clamped values, about 1e-304, are zero in practice).
- **Voigt**: all components share one Lorentzian width, so the profile is the
  Gaussian sum convolved with a single Lorentzian. On a uniform wavelength grid the
  convolution is done by FFT on a fine grid aligned with the output points (the
  trapezoid sum is exact to double precision for steps below :math:`\sigma/2` and
  :math:`\gamma/4`); other grids use :func:`scipy.special.voigt_profile` per component.
- **Split** (``method="split"``, uniform grids): the components are grouped by width,
  and in group g every Gaussian variance is split as
  :math:`\sigma_i^2 = \sigma_{r,g}^2 + \sigma_{s,i}^2`. Each component is spread on a
  fine grid as a narrow Gaussian (:math:`\sigma_{s,i}`, cut at :math:`9\sigma_s`; its
  width in fine steps comes from a cost estimate); each group is transformed once and
  multiplied by its Gaussian (:math:`\sigma_{r,g}`), and the sum of the groups by the
  Lorentzian of a Voigt profile, with one inverse FFT. A Gaussian convolved with a
  Gaussian is a Gaussian, so the result is the direct profile to about 1e-11 of the
  peak (FFT round-off), with far fewer exponentials when many components overlap.
  Non-uniform grids, ``use_fft=False``, pure Lorentzian profiles and fine grids
  beyond the FFT size limit use the direct path.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.integrate import trapezoid

from .constants import ATOMIC_MASS_KG, ELECTRON_VOLT_J, SPEED_OF_LIGHT
from .spectrum import Components, stokes_weights

try:                                            # optional, faster exponentials
    import numexpr as _numexpr
except ImportError:                             # pragma: no cover
    _numexpr = None

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
SQRT_2PI = np.sqrt(2.0 * np.pi)
GAUSS_CUTOFF_SIGMA = 12.0   # Gaussian components beyond 12 sigma are skipped (exp(-72) ~ 5e-32)
BLOCK_ELEMENTS = 1 << 16    # grid points x components per block of direct evaluation (~0.5 MB)
NUMEXPR_MIN_ELEMENTS = 1 << 15   # smaller blocks use numpy: numexpr's thread start-up costs more than it saves
EXP_FLOOR = -700.0          # exp arguments are clamped here: underflowing exp (< -745) is 7-17x slower;
                            # exp(-700) ~ 1e-304, so the profile is unchanged
MAX_FFT_POINTS = 1 << 22    # larger fine grids use the direct Voigt evaluation
SPLIT_FRACTION = 0.5        # split: spread width / smallest sigma (sets the fine step, sigma_min * SPLIT_FRACTION / 2)
SPLIT_FFT_COST = 1.5        # split: cost of one FFT point relative to one spread exponential
SPLIT_CUTOFF_SIGMA = 9.0    # split: spread Gaussians cut at 9 sigma_s (exp(-40.5) ~ 3e-18)
SPLIT_AUTO_ELEMENTS = 1 << 17   # method="auto": Gaussian profiles split from this many grid points x components
METHODS = ("auto", "direct", "split")
UNIFORM_TOL = 1e-9          # grid accepted as uniform if off by < UNIFORM_TOL * min(sigma, gamma)


def doppler_sigma(wavelength, Ti_eV, mass_amu):
    """Gaussian standard deviation of the Doppler profile.

    Parameters
    ----------
    wavelength : float or array_like
        Component wavelength (any unit; the result has the same unit).
    Ti_eV : float
        Ion temperature [eV].
    mass_amu : float
        Emitter mass [u].

    Returns
    -------
    float or ndarray
        Standard deviation, in the unit of ``wavelength``.
    """
    return wavelength * np.sqrt(Ti_eV * ELECTRON_VOLT_J / (mass_amu * ATOMIC_MASS_KG)) / SPEED_OF_LIGHT


def line_profile(comps: Components, wavelength_A, Ti_eV: float = 0.0, mass_amu: Optional[float] = None,
                 theta_deg: float = 90.0, polarization: str = "all", instrument_fwhm_A: float = 0.0,
                 lorentz_fwhm_A: float = 0.0, v_los_kms: float = 0.0, air: bool = True,
                 normalize: bool = False, use_fft: bool = True, method: str = "auto"):
    r"""Synthetic spectrum :math:`I(\lambda)` of the components on the grid ``wavelength_A``.

    Parameters
    ----------
    comps : Components
        Components of the line (e.g. ``LSTransition.components(B)``).
    wavelength_A : array_like
        Wavelength grid [Å] (any shape and order).
    Ti_eV : float
        Nonnegative ion (Doppler) temperature [eV].
    mass_amu : float, optional
        Emitter mass [u]; default ``comps.mass_amu``.
    theta_deg : float
        Angle between the line of sight and B [deg].
    polarization : str or Polarizer
        Component selection (a key of ``POLARIZATIONS``) or an ideal linear polarizer.
    instrument_fwhm_A : float
        FWHM of the Gaussian instrument function [Å].
    lorentz_fwhm_A : float
        Lorentzian FWHM [Å], common to all components.
    v_los_kms : float
        Line-of-sight velocity [km/s] (positive: red shift).
    air : bool
        Air wavelengths (default) or vacuum.
    normalize : bool
        Scale to unit area over the sampled wavelengths.
    use_fft : bool
        Voigt profiles on uniform grids by FFT convolution (False: per-component Voigt).
    method : {"auto", "direct", "split"}
        ``"direct"`` sums over the components (Voigt by FFT unless ``use_fft=False``);
        ``"split"`` uses Gaussian splitting and an FFT convolution (uniform grids; the
        same profile to about 1e-11 of the peak); ``"auto"`` uses split for Voigt profiles
        and for Gaussian ones with at least ``SPLIT_AUTO_ELEMENTS`` grid points times
        components, where it is the faster of the two.

    Returns
    -------
    ndarray
        Intensity on ``wavelength_A`` [strength / Å]; its integral is the sum of the
        weighted component strengths (1 with ``normalize=True``).
    """
    grid = np.asarray(wavelength_A, dtype=float)
    mass = comps.mass_amu if mass_amu is None else mass_amu
    for name, value in (("Ti_eV", Ti_eV), ("instrument_fwhm_A", instrument_fwhm_A),
                        ("lorentz_fwhm_A", lorentz_fwhm_A)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if Ti_eV > 0 and (not np.isfinite(mass) or mass <= 0):
        raise ValueError("mass_amu must be finite and positive for Doppler broadening")
    centre = comps.wavelength_A(air) * (1.0 + v_los_kms * 1e3 / SPEED_OF_LIGHT)
    weight = comps.weighted(theta_deg, polarization)
    keep = weight > 0
    centre, weight = centre[keep], weight[keep]
    sigma_instrument = instrument_fwhm_A * FWHM_TO_SIGMA
    sigma_doppler = doppler_sigma(centre, Ti_eV, mass) if Ti_eV > 0 else 0.0
    sigma = np.broadcast_to(np.hypot(sigma_doppler, sigma_instrument), centre.shape)
    gamma = 0.5 * lorentz_fwhm_A
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if np.any(sigma == 0) and gamma == 0:
        raise ValueError("need a finite Doppler temperature, instrument width or Lorentz width")
    shape = grid.shape
    grid = grid.ravel()
    split = method == "split" or (method == "auto" and (gamma > 0 or grid.size * centre.size >= SPLIT_AUTO_ELEMENTS))
    out = None
    if not grid.size or not centre.size:
        out = np.zeros_like(grid)
    elif split and use_fft and sigma.min() > 0:
        out = _split_fft(grid, centre, weight, sigma, gamma)
    if out is None:
        out = _direct(grid, centre, weight, sigma, gamma, use_fft)
    if normalize:
        if np.any(grid[1:] < grid[:-1]):
            order = np.argsort(grid)
            area = trapezoid(out[order], grid[order])
        else:
            area = trapezoid(out, grid)
        if area > 0:
            out /= area
    return out.reshape(shape)


def stokes_profile(comps: Components, wavelength_A, Ti_eV: float = 0.0, theta_deg: float = 90.0,
                   **profile_options):
    r"""Broadened Stokes I, Q, V of the components on ``wavelength_A`` (U = 0).

    Three profiles, of the π, σ⁺ and σ⁻ components with unit weights, are combined with
    the weights of :func:`zeemanpb.stokes_weights`; Q is referred to the projection of B
    on the sky. A linear polarizer at ψ from that axis transmits :math:`(I + Q\cos2\psi)/2`,
    an ideal circular analyser :math:`(I \pm V)/2`.

    Parameters
    ----------
    comps : Components
        Components of the line.
    wavelength_A : array_like
        Wavelength grid [Å].
    Ti_eV : float
        Ion temperature [eV].
    theta_deg : float
        Angle between the line of sight and B [deg].
    **profile_options
        Options of :func:`line_profile` except ``polarization`` and ``normalize``.

    Returns
    -------
    tuple of ndarray
        ``(I, Q, V)`` [strength / Å].
    """
    for key in ("polarization", "normalize"):
        if profile_options.get(key):
            raise TypeError(f"stokes_profile does not take {key}")
        profile_options.pop(key, None)
    w_I, w_Q, w_V = (stokes_weights(np.array([0, 1, -1]), theta_deg))
    profiles = []
    for dm in (0, 1, -1):
        keep = comps.delta_m == dm
        if not np.any(keep):
            profiles.append(np.zeros(np.shape(wavelength_A)))
            continue
        part = comps._take(np.flatnonzero(keep))
        profiles.append(line_profile(part, wavelength_A, Ti_eV=Ti_eV, theta_deg=theta_deg,
                                     polarization="none", **profile_options))
    p_pi, p_sp, p_sm = profiles
    I = w_I[0] * p_pi + w_I[1] * (p_sp + p_sm)
    Q = w_Q[0] * p_pi + w_Q[1] * (p_sp + p_sm)
    V = w_V[1] * (p_sp - p_sm)
    return I, Q, V


# ---------------------------------------------------------------- evaluation
def _direct(grid, centre, weight, sigma, gamma, use_fft):
    """method="direct": Gaussian sum, Lorentzian sum, or Voigt (FFT on uniform grids, else per component)."""
    if gamma == 0:
        return _gaussian_sum(grid, centre, weight, sigma)
    if np.all(sigma == 0):
        return _lorentzian_sum(grid, centre, weight, gamma)
    out = _voigt_fft(grid, centre, weight, sigma, gamma) if use_fft else None
    return _voigt_direct(grid, centre, weight, sigma, gamma) if out is None else out


def _rows(n_components):
    """Grid points per block so that a block of the (points x components) matrix fits in cache."""
    return max(16, BLOCK_ELEMENTS // max(n_components, 1))


def _gaussian_sum(y, centre, weight, sigma):
    """sum_i weight_i * N(y; centre_i, sigma_i) for any grid y (1-D)."""
    order = np.argsort(centre)
    centre, weight, sigma = centre[order], weight[order], sigma[order]
    inv = 1.0 / sigma
    amp = weight * inv / SQRT_2PI
    reach = GAUSS_CUTOFF_SIGMA * sigma.max()
    inv_max = float(inv.max())
    perm = np.argsort(y, kind="stable")
    ys = y[perm]
    res = np.zeros(len(y))
    rows = _rows(len(centre))
    for s in range(0, len(ys), rows):
        yb = ys[s:s + rows]
        a = np.searchsorted(centre, yb[0] - reach)              # components that can reach this block
        b = np.searchsorted(centre, yb[-1] + reach, side="right")
        if a == b:
            continue
        c, i = centre[a:b], inv[a:b]
        far = max(yb[-1] - centre[a], centre[b - 1] - yb[0]) * inv_max   # bound on |y - c| / sigma (sorted)
        clamp = 0.5 * far * far > -EXP_FLOOR                               # some exp may underflow (slow)
        if _numexpr is not None and len(yb) * (b - a) >= NUMEXPR_MIN_ELEMENTS:
            expr = ("exp(where(((g - c) * i) ** 2 > f, f, ((g - c) * i) ** 2) * -0.5)" if clamp
                    else "exp(-0.5 * ((g - c) * i) ** 2)")
            x = _numexpr.evaluate(expr, local_dict={"g": yb[:, None], "c": c, "i": i, "f": -2.0 * EXP_FLOOR})
        else:
            x = np.subtract.outer(yb, c)
            x *= i
            np.square(x, out=x)
            x *= -0.5
            if clamp:
                np.maximum(x, EXP_FLOOR, out=x)
            np.exp(x, out=x)
        res[s:s + rows] = x @ amp[a:b]
    out = np.empty_like(res)
    out[perm] = res
    return out


def _lorentzian_sum(y, centre, weight, gamma):
    """sum_i weight_i * L(y; centre_i, gamma)."""
    out = np.empty(len(y))
    amp = weight * gamma / np.pi
    rows = _rows(len(centre))
    for s in range(0, len(y), rows):
        x = np.subtract.outer(y[s:s + rows], centre)
        np.square(x, out=x)
        x += gamma * gamma
        np.reciprocal(x, out=x)
        out[s:s + rows] = x @ amp
    return out


def _voigt_direct(y, centre, weight, sigma, gamma):
    """sum_i weight_i * V(y; centre_i, sigma_i, gamma), per-component Faddeeva evaluation."""
    from scipy.special import voigt_profile                   # imported only when needed
    out = np.empty(len(y))
    rows = _rows(len(centre))
    for s in range(0, len(y), rows):
        out[s:s + rows] = voigt_profile(np.subtract.outer(y[s:s + rows], centre), sigma, gamma) @ weight
    return out


def _uniform_step(grid, tol):
    """Step of an ascending uniform grid (within tol), or None."""
    n = len(grid)
    if n < 2:
        return None
    dx = (grid[-1] - grid[0]) / (n - 1)                       # not grid[1] - grid[0]: cancellation error
    if not dx > 0 or np.max(np.abs(grid - (grid[0] + dx * np.arange(n)))) > tol:
        return None
    return dx


def _spread_width(n_components, width_range, fft_size):
    """Widest spread Gaussian [fine steps] for the split method, from a cost estimate.

    width_range: (sigma_max^2 - sigma_min^2) / h^2. Wider spreads cost more exponentials
    per component; narrower ones need more width groups, each one FFT of fft_size.
    """
    best = None
    for kappa in (3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0):
        groups = int(width_range / (kappa * kappa - 4.0)) + 1
        cost = n_components * (2 * SPLIT_CUTOFF_SIGMA * kappa + 1) + SPLIT_FFT_COST * groups * fft_size
        if best is None or cost < best[0]:
            best = (cost, kappa)
        if groups == 1:
            break
    return best[1]


def _split_fft(grid, centre, weight, sigma, gamma):
    """Gaussian or Voigt sum by Gaussian splitting and one FFT convolution; None if the grid is not uniform.

    Components are grouped by width (sorted, greedy) so that in each group the spread
    widths sigma_s,i = sqrt(sigma_i^2 - sigma_r,g^2) stay within kappa fine steps
    (kappa from a cost estimate). Each group has its own common width sigma_r,g,
    applied in Fourier space; the Lorentzian is one linear convolution for all.
    """
    from scipy import fft
    if grid[-1] < grid[0]:                                    # descending grid
        out = _split_fft(grid[::-1], centre, weight, sigma, gamma)
        return None if out is None else out[::-1]
    s_min = float(sigma.min())
    dx = _uniform_step(grid, UNIFORM_TOL * (min(s_min, gamma) if gamma > 0 else s_min))
    if dx is None:
        return None
    n_out = len(grid)
    if gamma == 0:                                            # far components contribute < exp(-72)
        reach = GAUSS_CUTOFF_SIGMA * sigma
        near = (centre + reach >= grid[0]) & (centre - reach <= grid[-1])
        if not near.any():
            return np.zeros(n_out)
        centre, weight, sigma = centre[near], weight[near], sigma[near]
    target = SPLIT_FRACTION * s_min / 2
    if gamma > 0:
        target = min(target, 0.25 * gamma)
    max_size = 4 * MAX_FFT_POINTS
    span_wavelength = max(grid[-1], centre.max()) - min(grid[0], centre.min())
    target = min(dx, target)
    if not target > 0 or target <= span_wavelength / max_size:
        return None
    m = int(np.ceil(dx / target))                             # fine points per output step
    h = dx / m
    s_lo = 2.0 * h                                            # narrowest spread width: 2 fine steps
    order = np.argsort(sigma)
    centre, weight, sigma = centre[order], weight[order], sigma[order]
    s2 = sigma * sigma
    kc = np.rint((centre - grid[0]) / h).astype(np.int64)
    Rr = int(np.ceil(GAUSS_CUTOFF_SIGMA * sigma[-1] / h))     # padding for the common Gaussians
    n_est = max((n_out - 1) * m, int(kc.max())) - min(0, int(kc.min())) + 1
    size_est = (3 * n_est if gamma > 0 else n_est) + 4 * Rr
    if size_est > max_size:
        return None
    kappa = _spread_width(len(s2), float(s2[-1] - s2[0]) / (h * h), size_est)
    # groups by width (sorted, greedy): sigma^2 within (kappa^2 - 4) h^2 of the group's smallest
    span = (kappa * kappa - 4.0) * h * h
    groups, i = [], 0
    while i < len(s2):
        j = int(np.searchsorted(s2, s2[i] + span, side="right"))
        groups.append((i, j))
        i = j
    # fine grid: index 0 = grid[0]; covers the grid and every spread
    R = int(np.ceil(SPLIT_CUTOFF_SIGMA * kappa)) + 1          # spread half-width [fine steps]
    k0 = min(0, int(kc.min()) - R)
    k1 = max((n_out - 1) * m, int(kc.max()) + R)
    n = k1 - k0 + 1
    L = n - 1 + Rr if gamma > 0 else 0                        # Lorentzian kernel half-length
    size = fft.next_fast_len(n + 2 * L + 2 * Rr + 1, real=True)
    if size > max_size:
        return None
    omega = 2.0 * np.pi * fft.rfftfreq(size, h)
    off = np.arange(-R, R + 1, dtype=float)
    F = np.zeros(size // 2 + 1, dtype=complex)
    for a, b in groups:
        sr2 = max(s2[a] - s_lo * s_lo, 0.0)                   # common width^2 of this group
        inv = 1.0 / np.sqrt(np.maximum(s2[a:b] - sr2, s_lo * s_lo))
        base = (grid[0] + h * kc[a:b] - centre[a:b]) * inv    # (fine point - centre) / sigma_s at offset 0
        step = h * inv
        amp = weight[a:b] * inv / SQRT_2PI
        if _numexpr is not None and len(base) * len(off) >= NUMEXPR_MIN_ELEMENTS:
            x = _numexpr.evaluate(
                "exp(where((o * s + c) ** 2 > f, -0.5 * f, -0.5 * (o * s + c) ** 2)) * w",
                local_dict={"o": off[None, :], "s": step[:, None], "c": base[:, None],
                            "w": amp[:, None], "f": -2.0 * EXP_FLOOR})
        else:
            x = off[None, :] * step[:, None]
            x += base[:, None]
            np.square(x, out=x)
            x *= -0.5
            np.maximum(x, EXP_FLOOR, out=x)
            np.exp(x, out=x)
            x *= amp[:, None]
        idx = (kc[a:b] - k0)[:, None] + np.arange(-R, R + 1)[None, :]
        S = np.bincount(idx.ravel(), weights=x.ravel(), minlength=n)
        Fg = fft.rfft(S, size)
        if sr2 > 0:
            Fg *= np.exp(-0.5 * sr2 * omega * omega)          # Gaussian(sigma_r) kernel, centred at 0
        F += Fg
    if gamma > 0:
        d = h * np.arange(-L, L + 1)
        F *= fft.rfft((gamma * h / np.pi) / (d * d + gamma * gamma), size)
    conv = fft.irfft(F, size)
    start = -k0 + L                                           # output j at fine index j m
    return np.ascontiguousarray(conv[start:start + (n_out - 1) * m + 1:m])


def _voigt_fft(grid, centre, weight, sigma, gamma):
    """Voigt sum as (Gaussian sum) * Lorentzian by FFT; None if the grid is not uniform or too fine."""
    from scipy.signal import fftconvolve
    n = len(grid)
    if n < 2 or sigma.min() <= 0:
        return None
    if grid[-1] < grid[0]:                                    # descending grid
        out = _voigt_fft(grid[::-1], centre, weight, sigma, gamma)
        return None if out is None else out[::-1]
    dx = (grid[-1] - grid[0]) / (n - 1)                       # not grid[1] - grid[0]: cancellation error
    if not dx > 0:
        return None
    if np.max(np.abs(grid - (grid[0] + dx * np.arange(n)))) > UNIFORM_TOL * min(sigma.min(), gamma):
        return None
    lo = min(grid[0], (centre - GAUSS_CUTOFF_SIGMA * sigma).min())
    hi = max(grid[-1], (centre + GAUSS_CUTOFF_SIGMA * sigma).max())
    target = min(dx, 0.5 * sigma.min(), 0.25 * gamma)
    if not target > 0 or target <= (hi - lo) / MAX_FFT_POINTS:
        return None
    m = int(np.ceil(dx / target))                             # fine points per output step
    h = dx / m
    k0, k1 = int(np.floor((lo - grid[0]) / h)), int(np.ceil((hi - grid[0]) / h))
    n_fine = k1 - k0 + 1
    if n_fine > MAX_FFT_POINTS:
        return None
    G = _gaussian_sum(grid[0] + h * np.arange(k0, k1 + 1), centre, weight, sigma)
    d = h * np.arange(-(n_fine - 1), n_fine)
    lorentz = (gamma / np.pi) / (d * d + gamma * gamma)
    conv = fftconvolve(lorentz, G, mode="valid") * h          # conv[j] = profile at fine point j
    return np.ascontiguousarray(conv[-k0::m][:n])
