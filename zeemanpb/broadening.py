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
  :math:`\gamma/4`); other grids use :obj:`scipy.special.voigt_profile` per component.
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
- **Instrument functions** (``instrument=``, :mod:`zeemanpb.instrument`): a single
  Gaussian or a Voigt adds to the widths; other shapes multiply the transform in the
  split path by their exact Fourier transform.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.integrate import trapezoid

from .constants import ATOMIC_MASS_KG, ELECTRON_VOLT_J, SPEED_OF_LIGHT
from .instrument import Instrument, kernel_sum
from .spectrum import _SELECTED, Components, Polarizer, stokes_weights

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
                 normalize: bool = False, use_fft: bool = True, method: str = "auto",
                 instrument: Optional[Instrument] = None):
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
    instrument : Instrument, optional
        Instrument function (:mod:`zeemanpb.instrument`), applied in addition to
        ``instrument_fwhm_A``. A single Gaussian or a Voigt adds to the component widths;
        other shapes need a uniform grid and a Doppler or Gaussian width (they use the
        split evaluation), or no width at all (each component is then the kernel itself).

    Returns
    -------
    ndarray
        Intensity on ``wavelength_A`` [strength / Å]; its integral is the sum of the
        weighted component strengths (1 with ``normalize=True``).
    """
    grid = np.asarray(wavelength_A, dtype=float)
    p = _setup(comps, Ti_eV, mass_amu, theta_deg, polarization, instrument_fwhm_A, lorentz_fwhm_A,
               v_los_kms, air, instrument)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    center, weight, sigma, gamma, kernel = p.center, p.weight, p.sigma, p.gamma, p.kernel
    shape = grid.shape
    grid = grid.ravel()
    split = method == "split" or (method == "auto" and (gamma > 0 or grid.size * center.size >= SPLIT_AUTO_ELEMENTS))
    out = None
    if not grid.size or not center.size:
        out = np.zeros_like(grid)
    elif kernel is not None:
        out = _with_instrument(grid, center, weight, sigma, gamma, kernel, method, use_fft)
    elif split and use_fft and sigma.min() > 0:
        out = _split_fft(grid, center, weight, sigma, gamma)
    if out is None:
        out = _direct(grid, center, weight, sigma, gamma, use_fft)
    if normalize:
        area = _area(grid, out)
        if area > 0:
            out /= area
    return out.reshape(shape)


def _area(grid, values):
    """Integral over the sampled wavelengths, in wavelength order (``values`` may have leading rows)."""
    if np.any(grid[1:] < grid[:-1]):
        order = np.argsort(grid)
        return trapezoid(values[..., order], grid[order])
    return trapezoid(values, grid)


class _Inputs:
    """Components and widths of a profile, after the selections and the instrument folding."""
    __slots__ = ("center", "weight", "sigma", "gamma", "kernel", "keep", "lam0", "vfac", "sigma2_per_eV",
                 "sigma_instrument", "mass")


def _setup(comps, Ti_eV, mass_amu, theta_deg, polarization, instrument_fwhm_A, lorentz_fwhm_A,
           v_los_kms, air, instrument):
    mass = comps.mass_amu if mass_amu is None else mass_amu
    for name, value in (("Ti_eV", Ti_eV), ("instrument_fwhm_A", instrument_fwhm_A),
                        ("lorentz_fwhm_A", lorentz_fwhm_A)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if Ti_eV > 0 and (not np.isfinite(mass) or mass <= 0):
        raise ValueError("mass_amu must be finite and positive for Doppler broadening")
    if instrument is not None and not isinstance(instrument, Instrument):
        raise TypeError("instrument must be an Instrument (see zeemanpb.instrument)")
    p = _Inputs()
    p.mass = mass
    p.vfac = 1.0 + v_los_kms * 1e3 / SPEED_OF_LIGHT
    weight = comps.weighted(theta_deg, polarization)
    p.keep = weight > 0
    p.lam0 = comps.wavelength_A(air)[p.keep]
    center, p.weight = p.lam0 * p.vfac, weight[p.keep]
    shift, sigma_folded, gamma_folded, p.kernel = (0.0, 0.0, 0.0, None) if instrument is None else instrument._fold()
    p.sigma_instrument = float(np.hypot(instrument_fwhm_A * FWHM_TO_SIGMA, sigma_folded))
    p.sigma2_per_eV = doppler_sigma(center, 1.0, mass) ** 2 if np.isfinite(mass) and mass > 0 else None
    sigma_doppler = doppler_sigma(center, Ti_eV, mass) if Ti_eV > 0 else 0.0
    p.center = center + shift                                 # after the Doppler width: an instrument offset
    p.sigma = np.broadcast_to(np.hypot(sigma_doppler, p.sigma_instrument), p.center.shape)
    p.gamma = 0.5 * lorentz_fwhm_A + gamma_folded
    if np.any(p.sigma == 0) and p.gamma == 0 and p.kernel is None:
        raise ValueError("need a finite Doppler temperature, instrument width or Lorentz width")
    return p


def stokes_profile(comps: Components, wavelength_A, Ti_eV: float = 0.0, theta_deg: float = 90.0,
                   **profile_options):
    r"""Broadened Stokes I, Q, V of the components on ``wavelength_A`` (U = 0).

    Three profiles, of the π, σ⁺ and σ⁻ components with unit weights, are combined with
    the weights of :func:`zeemanpb.stokes_weights`; Q is referred to the projection of B
    on the sky. A linear polarizer at ψ from that axis transmits :math:`(I + Q\cos2\psi)/2`,
    an ideal circular analyzer :math:`(I \pm V)/2`.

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


#: Parameters that :func:`line_profile_jacobian` differentiates with respect to.
JACOBIAN_PARAMETERS = ("Ti_eV", "v_los_kms", "theta_deg", "polarizer_angle_deg", "instrument_fwhm_A",
                       "lorentz_fwhm_A")


def line_profile_jacobian(comps: Components, wavelength_A, wrt=("Ti_eV",), Ti_eV: float = 0.0,
                          mass_amu: Optional[float] = None, theta_deg: float = 90.0, polarization="all",
                          instrument_fwhm_A: float = 0.0, lorentz_fwhm_A: float = 0.0,
                          v_los_kms: float = 0.0, air: bool = True, normalize: bool = False,
                          instrument: Optional[Instrument] = None, method: str = "auto"):
    r"""Profile of :func:`line_profile` and its derivatives with respect to the parameters in ``wrt``.

    The derivatives are exact and reuse the profile's own evaluation: with
    :math:`I = \sum_i w_i\,V_i(\lambda - \lambda_i)`, each parameter changes the
    weights :math:`w_i` (``theta_deg``, ``polarizer_angle_deg``), the centers
    :math:`\lambda_i` (``v_los_kms``) or the Gaussian variances :math:`\sigma_i^2`
    (``Ti_eV``, ``v_los_kms``, ``instrument_fwhm_A``), with
    :math:`\partial V/\partial\sigma^2 = \tfrac12\,\partial^2 V/\partial\lambda^2`, or the
    Lorentzian half-width (``lorentz_fwhm_A``). Uniform grids use the split FFT
    evaluation, where a wavelength derivative is a factor :math:`i\omega`; Gaussian
    profiles on other grids, and small Gaussian problems on any grid, use direct
    summation. A Voigt profile on a uniform grid that exceeds the FFT size limit
    uses direct evaluation of the Faddeeva function and its derivatives.

    Parameters
    ----------
    comps : Components
        Components of the line.
    wavelength_A : array_like
        Wavelength grid [Å].
    wrt : sequence of str
        Parameters, from ``JACOBIAN_PARAMETERS``: ``"Ti_eV"`` [per eV], ``"v_los_kms"``
        [per km/s], ``"theta_deg"`` and ``"polarizer_angle_deg"`` [per degree; the latter
        needs a :class:`~zeemanpb.Polarizer`], ``"instrument_fwhm_A"`` and
        ``"lorentz_fwhm_A"`` [per Å; the Lorentzian derivative needs a positive width].
    Ti_eV, mass_amu, theta_deg, polarization, instrument_fwhm_A, lorentz_fwhm_A, v_los_kms, air, normalize, instrument
        As in :func:`line_profile`.
    method : {"auto", "direct", "split"}
        ``"direct"`` sums over the components (Gaussian profiles without an instrument
        function, any grid); ``"split"`` uses the split FFT evaluation (uniform grids);
        ``"auto"`` uses direct summation for Gaussian profiles when grid points times
        components times (1 + derivative rows) is below ``SPLIT_AUTO_ELEMENTS``.

    Returns
    -------
    tuple of ndarray
        ``(I, J)``: the profile, shaped like ``wavelength_A``, and the derivatives, with a
        last axis of length ``len(wrt)`` (for a 1-D grid ``J[:, k]`` is the derivative with
        respect to ``wrt[k]``, the layout of ``scipy.optimize.least_squares``).
    """
    wrt = tuple(wrt)
    for name in wrt:
        if name not in JACOBIAN_PARAMETERS:
            raise ValueError(f"cannot differentiate with respect to {name!r}; choose from {JACOBIAN_PARAMETERS}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    grid = np.asarray(wavelength_A, dtype=float)
    p = _setup(comps, Ti_eV, mass_amu, theta_deg, polarization, instrument_fwhm_A, lorentz_fwhm_A,
               v_los_kms, air, instrument)
    shape = grid.shape
    grid = grid.ravel()
    w, strength = p.weight, comps.strength[p.keep]
    deg = np.pi / 180.0
    coef, kinds, owner = [], [], []                           # rows: coefficients, kind, parameter index
    lorentz_columns = []
    for k, name in enumerate(wrt):
        if name == "Ti_eV":
            if p.sigma2_per_eV is None:
                raise ValueError("mass_amu must be finite and positive for the Ti_eV derivative")
            coef.append(0.5 * w * p.sigma2_per_eV); kinds.append(2); owner.append(k)
        elif name == "v_los_kms":
            dlam = p.lam0 * 1e3 / SPEED_OF_LIGHT
            coef.append(w * dlam); kinds.append(1); owner.append(k)
            if Ti_eV > 0:                                     # the Doppler width follows the shifted center
                coef.append(w * Ti_eV * p.sigma2_per_eV * (1e3 / SPEED_OF_LIGHT) / p.vfac); kinds.append(2)
                owner.append(k)
        elif name in ("theta_deg", "polarizer_angle_deg"):
            dw = _weight_derivative(comps.delta_m[p.keep], theta_deg, polarization, name) * deg
            coef.append(strength * dw); kinds.append(0); owner.append(k)
        elif name == "instrument_fwhm_A":
            coef.append(w * instrument_fwhm_A * FWHM_TO_SIGMA ** 2); kinds.append(2); owner.append(k)
        else:                                                 # lorentz_fwhm_A
            if not p.gamma > 0:
                raise ValueError("the lorentz_fwhm_A derivative needs a positive Lorentzian width")
            lorentz_columns.append(k)
    coef = np.array(coef).reshape(len(kinds), len(w))
    J = np.zeros((len(wrt), grid.size))
    if not grid.size or not w.size:
        out = np.zeros(grid.size)
    else:
        if not p.sigma.min() > 0:
            raise ValueError("the Jacobian needs a Doppler or Gaussian width (Ti_eV or instrument_fwhm_A > 0)")
        gaussian = p.gamma == 0 and p.kernel is None
        if method == "direct" and not gaussian:
            raise ValueError("method='direct' supports Gaussian profiles without an instrument function")
        direct = gaussian and (method == "direct" or (
            method == "auto" and grid.size * w.size * (1 + len(kinds)) < SPLIT_AUTO_ELEMENTS))
        res = None if direct else _split_fft(grid, p.center, w, p.sigma, p.gamma, p.kernel,
                                             (coef, kinds, bool(lorentz_columns)))
        if res is None:
            if p.kernel is not None:
                raise ValueError("this instrument function needs a uniform wavelength grid "
                                 "and a fine grid within the FFT size limit")
            if p.gamma > 0:
                ascending = grid[::-1] if grid[-1] < grid[0] else grid
                if _uniform_step(ascending, UNIFORM_TOL * p.sigma.min()) is None:
                    raise ValueError("the Jacobian of a Voigt profile needs a uniform wavelength grid")
                res = _direct_voigt_rows(grid, p.center, w, p.sigma, p.gamma, coef, kinds, bool(lorentz_columns))
            else:
                res = _direct_gaussian_rows(grid, p.center, w, p.sigma, coef, kinds)
        out, rows = res
        for r, k in enumerate(owner):
            J[k] += rows[r]
        for column in lorentz_columns:
            J[column] = 0.5 * rows[-1]                        # gamma = lorentz_fwhm_A / 2
    if normalize:
        area = _area(grid, out)
        if area > 0:
            out = out / area
            J = (J - out[None, :] * _area(grid, J)[:, None]) / area
    return out.reshape(shape), np.moveaxis(J, 0, -1).reshape(shape + (len(wrt),))


def _weight_derivative(delta_m, theta_deg, polarization, name):
    """d(polarization weight)/d(angle) [per radian] for theta_deg or polarizer_angle_deg."""
    t = np.deg2rad(theta_deg)
    pi, sigma = delta_m == 0, np.abs(delta_m) == 1
    if isinstance(polarization, Polarizer):
        psi = np.deg2rad(polarization.angle_deg)
        if name == "theta_deg":
            d_pi, d_sigma = np.sin(2 * t) * np.cos(psi) ** 2, -0.5 * np.sin(2 * t) * np.cos(psi) ** 2
        else:
            d_pi, d_sigma = -np.sin(t) ** 2 * np.sin(2 * psi), 0.5 * np.sin(t) ** 2 * np.sin(2 * psi)
        return np.where(pi, d_pi, np.where(sigma, d_sigma, 0.0))
    if name == "polarizer_angle_deg":
        raise ValueError("the polarizer_angle_deg derivative needs polarization=Polarizer(angle)")
    if polarization == "none":
        return np.zeros(delta_m.shape)
    keep_pi, keep_plus, keep_minus = _SELECTED[polarization]
    d_pi, d_sigma = np.sin(2 * t), -0.5 * np.sin(2 * t)
    return np.where(pi, d_pi * keep_pi, np.where(delta_m == 1, d_sigma * keep_plus,
                                                  np.where(delta_m == -1, d_sigma * keep_minus, 0.0)))


def _direct_gaussian_rows(grid, center, weight, sigma, coef, kinds):
    """Gaussian profile and derivative rows by direct summation (any grid)."""
    out = np.zeros(grid.size)
    rows = np.zeros((len(kinds), grid.size))
    inv2 = 1.0 / (sigma * sigma)
    step = max(1, BLOCK_ELEMENTS // max(1, len(center)))
    for s in range(0, grid.size, step):
        x = grid[s:s + step, None] - center[None, :]
        E = np.exp(np.maximum(-0.5 * x * x * inv2, EXP_FLOOR)) / (SQRT_2PI * sigma)
        out[s:s + step] = E @ weight
        for r, kind in enumerate(kinds):
            if kind == 0:
                rows[r, s:s + step] = E @ coef[r]
            elif kind == 1:                                   # -G'(x) = (x / sigma^2) G
                rows[r, s:s + step] = (E * x * inv2) @ coef[r]
            else:                                             # d2G/dx2 = (x^2/s^4 - 1/s^2) G
                rows[r, s:s + step] = (E * (x * x * inv2 - 1.0) * inv2) @ coef[r]
    return out, rows


# ---------------------------------------------------------------- evaluation
def _direct_voigt_rows(grid, center, weight, sigma, gamma, coef, kinds, lorentz_row):
    """Voigt profile and derivative rows when the fine FFT grid is too large."""
    from scipy.special import wofz
    out = np.empty(grid.size)
    rows = np.empty((len(kinds) + int(lorentz_row), grid.size))
    scale = 1 / (np.sqrt(2) * sigma)
    norm = 1 / (SQRT_2PI * sigma)
    step = max(1, BLOCK_ELEMENTS // len(center))
    for start in range(0, grid.size, step):
        block = slice(start, start + step)
        z = (grid[block, None] - center + 1j * gamma) * scale
        w = wofz(z)
        first = 2j / np.sqrt(np.pi) - 2 * z * w
        second = -2 * (w + z * first) if 2 in kinds else None
        # The recurrences subtract nearly equal terms far from the core.
        # Differentiate the large-z series w(z) ~ i/sqrt(pi) * (1/z + 1/(2z^3) + ...).
        far = np.abs(z) > 32
        if far.any():
            inv = 1 / z[far]
            term = 1j / np.sqrt(np.pi) * inv
            d1 = -term * inv
            d2 = 2 * term * inv**2
            for power in (3, 5, 7, 9, 11, 13):
                term *= (power - 2) * 0.5 * inv**2
                d1 -= power * term * inv
                d2 += power * (power + 1) * term * inv**2
            first[far] = d1
            if second is not None:
                second[far] = d2
        profile = norm * w.real
        out[block] = profile @ weight
        derivatives = {0: profile}
        if 1 in kinds:
            derivatives[1] = -norm * scale * first.real       # derivative in the center
        if second is not None:
            derivatives[2] = norm * scale**2 * second.real
        for r, kind in enumerate(kinds):
            rows[r, block] = derivatives[kind] @ coef[r]
        if lorentz_row:
            rows[-1, block] = (-norm * scale * first.imag) @ weight
    return out, rows


def _direct(grid, center, weight, sigma, gamma, use_fft):
    """method="direct": Gaussian sum, Lorentzian sum, or Voigt (FFT on uniform grids, else per component)."""
    if gamma == 0:
        return _gaussian_sum(grid, center, weight, sigma)
    if np.all(sigma == 0):
        return _lorentzian_sum(grid, center, weight, gamma)
    out = _voigt_fft(grid, center, weight, sigma, gamma) if use_fft else None
    return _voigt_direct(grid, center, weight, sigma, gamma) if out is None else out


def _rows(n_components):
    """Grid points per block so that a block of the (points x components) matrix fits in cache."""
    return max(16, BLOCK_ELEMENTS // max(n_components, 1))


def _gaussian_sum(y, center, weight, sigma):
    """sum_i weight_i * N(y; center_i, sigma_i) for any grid y (1-D)."""
    order = np.argsort(center)
    center, weight, sigma = center[order], weight[order], sigma[order]
    inv = 1.0 / sigma
    amp = weight * inv / SQRT_2PI
    reach = GAUSS_CUTOFF_SIGMA * sigma.max()
    inv_max = float(inv.max())
    perm = np.argsort(y, kind="stable")
    ys = y[perm]
    res = np.zeros(len(y))
    rows = _rows(len(center))
    for s in range(0, len(ys), rows):
        yb = ys[s:s + rows]
        a = np.searchsorted(center, yb[0] - reach)              # components that can reach this block
        b = np.searchsorted(center, yb[-1] + reach, side="right")
        if a == b:
            continue
        c, i = center[a:b], inv[a:b]
        far = max(yb[-1] - center[a], center[b - 1] - yb[0]) * inv_max   # bound on |y - c| / sigma (sorted)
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


def _lorentzian_sum(y, center, weight, gamma):
    """sum_i weight_i * L(y; center_i, gamma)."""
    out = np.empty(len(y))
    amp = weight * gamma / np.pi
    rows = _rows(len(center))
    for s in range(0, len(y), rows):
        x = np.subtract.outer(y[s:s + rows], center)
        np.square(x, out=x)
        x += gamma * gamma
        np.reciprocal(x, out=x)
        out[s:s + rows] = x @ amp
    return out


def _voigt_direct(y, center, weight, sigma, gamma):
    """sum_i weight_i * V(y; center_i, sigma_i, gamma), per-component Faddeeva evaluation."""
    from scipy.special import voigt_profile                   # imported only when needed
    out = np.empty(len(y))
    rows = _rows(len(center))
    for s in range(0, len(y), rows):
        out[s:s + rows] = voigt_profile(np.subtract.outer(y[s:s + rows], center), sigma, gamma) @ weight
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


def _with_instrument(grid, center, weight, sigma, gamma, instrument, method, use_fft):
    """Profile convolved with a non-Gaussian instrument function (see :mod:`zeemanpb.instrument`)."""
    if np.all(sigma == 0) and gamma == 0:                     # lines: each component is the kernel
        return kernel_sum(instrument, grid, center, weight)
    if not sigma.min() > 0:
        raise ValueError("this instrument function needs a Doppler or Gaussian width "
                         "(Ti_eV or instrument_fwhm_A > 0)")
    if method == "direct" or not use_fft:
        raise ValueError("this instrument function is applied in the split FFT evaluation: "
                         'use method="auto" or "split" and use_fft=True')
    out = _split_fft(grid, center, weight, sigma, gamma, instrument)
    if out is None:
        raise ValueError("this instrument function needs a uniform wavelength grid "
                         "(and a fine grid within the FFT size limit)")
    return out


def _split_fft(grid, center, weight, sigma, gamma, instrument=None, rows=None):
    """Gaussian or Voigt sum by Gaussian splitting and one FFT convolution; None if the grid is not uniform.

    Components are grouped by width (sorted, greedy) so that in each group the spread
    widths sigma_s,i = sqrt(sigma_i^2 - sigma_r,g^2) stay within kappa fine steps
    (kappa from a cost estimate). Each group has its own common width sigma_r,g,
    applied in Fourier space; the Lorentzian is one linear convolution for all.

    ``rows`` (optional, see :func:`line_profile_jacobian`): ``(coefficients, kinds,
    lorentz)``. Row r is the sum over components of ``coefficients[r, i]`` times the
    component's profile (kind 0), minus its first derivative in wavelength (kind 1) or
    plus its second derivative (kind 2); ``lorentz`` adds a last row, the derivative
    with respect to the Lorentzian half-width. They reuse the spread exponentials, and
    the function then returns ``(profile, rows)``.
    """
    from scipy import fft
    if grid[-1] < grid[0]:                                    # descending grid
        res = _split_fft(grid[::-1], center, weight, sigma, gamma, instrument, rows)
        if res is None:
            return None
        return res[::-1] if rows is None else (res[0][::-1], res[1][:, ::-1])
    reach_instrument = 0.0 if instrument is None else float(instrument.half_width_A)
    s_min = float(sigma.min())
    dx = _uniform_step(grid, UNIFORM_TOL * (min(s_min, gamma) if gamma > 0 else s_min))
    if dx is None:
        return None
    n_out = len(grid)
    if rows is not None:
        coef, kinds, lorentz_row = rows
        n_rows = len(kinds) + (1 if lorentz_row else 0)
    if gamma == 0:                                            # far components contribute < exp(-72)
        reach = GAUSS_CUTOFF_SIGMA * sigma + reach_instrument
        near = (center + reach >= grid[0]) & (center - reach <= grid[-1])
        if not near.any():
            return np.zeros(n_out) if rows is None else (np.zeros(n_out), np.zeros((n_rows, n_out)))
        center, weight, sigma = center[near], weight[near], sigma[near]
        if rows is not None:
            coef = coef[:, near]
    target = SPLIT_FRACTION * s_min / 2
    if gamma > 0:
        target = min(target, 0.25 * gamma)
    max_size = 4 * MAX_FFT_POINTS
    span_wavelength = max(grid[-1], center.max()) - min(grid[0], center.min())
    target = min(dx, target)
    if not target > 0 or target <= span_wavelength / max_size:
        return None
    m = int(np.ceil(dx / target))                             # fine points per output step
    h = dx / m
    s_lo = 2.0 * h                                            # narrowest spread width: 2 fine steps
    order = np.argsort(sigma)
    center, weight, sigma = center[order], weight[order], sigma[order]
    if rows is not None:
        ratio = coef[:, order] / weight                       # per component: row coefficient / weight
        constant = np.array([np.ptp(r) <= 1e-14 * max(np.abs(r).max(), 1e-300) for r in ratio], dtype=bool)
        varying = np.flatnonzero(~constant)
    s2 = sigma * sigma
    kc = np.rint((center - grid[0]) / h).astype(np.int64)
    Rr = int(np.ceil(GAUSS_CUTOFF_SIGMA * sigma[-1] / h))     # padding for the common Gaussians
    Ri = int(np.ceil(reach_instrument / h))                   # padding for the instrument function
    n_est = max((n_out - 1) * m, int(kc.max())) - min(0, int(kc.min())) + 1
    size_est = (3 * n_est if gamma > 0 else n_est) + 4 * Rr + 4 * Ri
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
    L = n - 1 + Rr + Ri if gamma > 0 else 0                   # Lorentzian kernel half-length
    size = fft.next_fast_len(n + 2 * L + 2 * Rr + 2 * Ri + 1, real=True)
    if size > max_size:
        return None
    omega = 2.0 * np.pi * fft.rfftfreq(size, h)
    off = np.arange(-R, R + 1, dtype=float)
    F = np.zeros(size // 2 + 1, dtype=complex)
    if rows is not None:
        FV = np.zeros((len(varying), size // 2 + 1), dtype=complex)
    for a, b in groups:
        sr2 = max(s2[a] - s_lo * s_lo, 0.0)                   # common width^2 of this group
        inv = 1.0 / np.sqrt(np.maximum(s2[a:b] - sr2, s_lo * s_lo))
        base = (grid[0] + h * kc[a:b] - center[a:b]) * inv    # (fine point - center) / sigma_s at offset 0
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
        common = np.exp(-0.5 * sr2 * omega * omega) if sr2 > 0 else None   # Gaussian(sigma_r), centered at 0
        if common is not None:
            Fg *= common
        F += Fg
        if rows is not None and len(varying):
            flat = idx.ravel()
            SV = np.stack([np.bincount(flat, weights=(x * ratio[r, a:b, None]).ravel(), minlength=n)
                           for r in varying])
            FVg = fft.rfft(SV, size, axis=-1)
            if common is not None:
                FVg *= common
            FV += FVg
    if rows is not None:                                      # derivative rows, before the Lorentzian
        D = np.zeros((n_rows, size // 2 + 1), dtype=complex)
        v = 0
        for r, kind in enumerate(kinds):
            if constant[r]:
                D[r] = F * ratio[r, 0]
            else:
                D[r] = FV[v]
                v += 1
            if kind == 1:
                D[r] *= -1j * omega                           # minus d/dlambda
            elif kind == 2:
                D[r] *= -omega * omega                        # d2/dlambda2
    if gamma > 0:
        d = h * np.arange(-L, L + 1)
        lorentz = fft.rfft((gamma * h / np.pi) / (d * d + gamma * gamma), size)
        if rows is not None:
            if lorentz_row:                                   # d/dgamma of the sampled Lorentzian
                D[-1] = F * fft.rfft((h / np.pi) * (d * d - gamma * gamma) / (d * d + gamma * gamma) ** 2, size)
            D[:len(kinds)] *= lorentz
        F *= lorentz
    if instrument is not None:                                # exact: the profile is band-limited here
        transfer = instrument._transfer_cached(omega)
        F *= transfer
        if rows is not None:
            D *= transfer
    conv = fft.irfft(F, size)
    start = -k0 + L                                           # output j at fine index j m
    out = np.ascontiguousarray(conv[start:start + (n_out - 1) * m + 1:m])
    if rows is None:
        return out
    convD = fft.irfft(D, size, axis=-1)
    return out, np.ascontiguousarray(convD[:, start:start + (n_out - 1) * m + 1:m])


def _voigt_fft(grid, center, weight, sigma, gamma):
    """Voigt sum as (Gaussian sum) * Lorentzian by FFT; None if the grid is not uniform or too fine."""
    from scipy.signal import fftconvolve
    n = len(grid)
    if n < 2 or sigma.min() <= 0:
        return None
    if grid[-1] < grid[0]:                                    # descending grid
        out = _voigt_fft(grid[::-1], center, weight, sigma, gamma)
        return None if out is None else out[::-1]
    dx = (grid[-1] - grid[0]) / (n - 1)                       # not grid[1] - grid[0]: cancellation error
    if not dx > 0:
        return None
    if np.max(np.abs(grid - (grid[0] + dx * np.arange(n)))) > UNIFORM_TOL * min(sigma.min(), gamma):
        return None
    lo = min(grid[0], (center - GAUSS_CUTOFF_SIGMA * sigma).min())
    hi = max(grid[-1], (center + GAUSS_CUTOFF_SIGMA * sigma).max())
    target = min(dx, 0.5 * sigma.min(), 0.25 * gamma)
    if not target > 0 or target <= (hi - lo) / MAX_FFT_POINTS:
        return None
    m = int(np.ceil(dx / target))                             # fine points per output step
    h = dx / m
    k0, k1 = int(np.floor((lo - grid[0]) / h)), int(np.ceil((hi - grid[0]) / h))
    n_fine = k1 - k0 + 1
    if n_fine > MAX_FFT_POINTS:
        return None
    G = _gaussian_sum(grid[0] + h * np.arange(k0, k1 + 1), center, weight, sigma)
    d = h * np.arange(-(n_fine - 1), n_fine)
    lorentz = (gamma / np.pi) / (d * d + gamma * gamma)
    conv = fftconvolve(lorentz, G, mode="valid") * h          # conv[j] = profile at fine point j
    return np.ascontiguousarray(conv[-k0::m][:n])
