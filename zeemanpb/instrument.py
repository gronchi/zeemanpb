r"""Instrument functions: the spectrometer's response to a monochromatic line.

The instrument function is common to all the components of a line, so the observed
profile is the plasma profile convolved once with it. Pass an instrument as
``instrument=`` to :func:`~zeemanpb.line_profile` (and so to
:meth:`~zeemanpb.LineModel.spectrum`, :meth:`~zeemanpb.StarkLineModel.spectrum` and
:func:`~zeemanpb.stokes_profile`).

Each instrument has unit area and gives its kernel :math:`K(d)` [1/Å] at an offset
:math:`d = \lambda - \lambda_0` [Å] and its Fourier transform

.. math::

   \hat K(\omega) = \int K(d)\, e^{-i\omega d}\, \mathrm{d}d, \qquad \hat K(0) = 1 .

A single centered Gaussian and a Voigt add to the Gaussian and Lorentzian widths of
the components, which keeps every evaluation path and costs nothing. The other
shapes multiply the Fourier transform of the plasma profile by :math:`\hat K` in the
Gaussian-splitting FFT evaluation (uniform grids). The plasma profile is sampled
well below its Gaussian width there, so it is band-limited and the product is the
exact convolution, also for kernels with corners or steps. Without any Doppler,
Gaussian or Lorentzian width the components are lines and the profile is
:math:`\sum_i S_i K(\lambda - \lambda_i)`, on any grid.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import ndtr

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
CUTOFF_SIGMA = 9.0          # a Gaussian part reaches 9 sigma from its offset (exp(-40.5) ~ 3e-18)
_SQRT_2PI = np.sqrt(2.0 * np.pi)


class Instrument:
    """Base class of the instrument functions (unit area, offsets in Å)."""

    #: half-width [Å] beyond which the kernel is zero (or negligible)
    half_width_A: float = 0.0

    def kernel(self, offset_A):
        """Kernel :math:`K(d)` [1/Å] at the offsets ``offset_A`` [Å]."""
        raise NotImplementedError

    def transfer(self, omega):
        r"""Fourier transform :math:`\hat K(\omega)` at angular frequencies ``omega`` [rad/Å]."""
        raise NotImplementedError

    def _fold(self) -> Tuple[float, float, float, Optional["Instrument"]]:
        """(shift [Å], Gaussian sigma [Å], Lorentzian gamma [Å], remaining instrument or None)."""
        return 0.0, 0.0, 0.0, self

    def _transfer_cached(self, omega):
        """:meth:`transfer` with the last frequency grid cached (a fit keeps its wavelength grid)."""
        cache = self.__dict__.get("_cache")
        if cache is not None and cache[0].shape == omega.shape and np.array_equal(cache[0], omega):
            return cache[1]
        out = self.transfer(omega)
        self._cache = (np.array(omega, copy=True), out)
        return out


class GaussianSum(Instrument):
    """Weighted sum of Gaussians, e.g. a main peak with a shoulder or a ghost.

    Parameters
    ----------
    offsets_A : sequence of float
        Center of each Gaussian relative to the line [Å].
    fwhm_A : sequence of float
        FWHM of each Gaussian [Å] (positive).
    weights : sequence of float, optional
        Relative areas (nonnegative, not all zero); default equal. They are scaled to
        a unit total.
    """

    def __init__(self, offsets_A: Sequence[float], fwhm_A: Sequence[float],
                 weights: Optional[Sequence[float]] = None):
        offsets = np.atleast_1d(np.asarray(offsets_A, dtype=float))
        fwhm = np.atleast_1d(np.asarray(fwhm_A, dtype=float))
        w = np.ones_like(offsets) if weights is None else np.atleast_1d(np.asarray(weights, dtype=float))
        if not (offsets.ndim == fwhm.ndim == w.ndim == 1 and len(offsets) == len(fwhm) == len(w) > 0):
            raise ValueError("offsets_A, fwhm_A and weights need the same length (at least 1)")
        if not (np.all(np.isfinite(offsets)) and np.all(np.isfinite(fwhm)) and np.all(fwhm > 0)):
            raise ValueError("offsets_A must be finite and fwhm_A finite and positive")
        if not (np.all(np.isfinite(w)) and np.all(w >= 0) and w.sum() > 0):
            raise ValueError("weights must be finite, nonnegative and not all zero")
        self.offsets_A, self.fwhm_A, self.weights = offsets, fwhm, w / w.sum()
        self.sigma_A = fwhm * FWHM_TO_SIGMA
        self.half_width_A = float(np.max(np.abs(offsets) + CUTOFF_SIGMA * self.sigma_A))

    def kernel(self, offset_A):
        d = np.asarray(offset_A, dtype=float)[..., None]
        z = (d - self.offsets_A) / self.sigma_A
        return np.sum(self.weights / (_SQRT_2PI * self.sigma_A) * np.exp(-0.5 * z * z), axis=-1)

    def transfer(self, omega):
        w = np.asarray(omega, dtype=float)[..., None]
        return np.sum(self.weights * np.exp(-0.5 * (self.sigma_A * w) ** 2 - 1j * self.offsets_A * w), axis=-1)

    def _fold(self):
        if len(self.weights) == 1:                    # one Gaussian: a shift and a width
            return float(self.offsets_A[0]), float(self.sigma_A[0]), 0.0, None
        return 0.0, 0.0, 0.0, self

    def __repr__(self):
        return (f"GaussianSum(offsets_A={self.offsets_A.tolist()}, fwhm_A={self.fwhm_A.tolist()}, "
                f"weights={self.weights.tolist()})")


class GaussianInstrument(GaussianSum):
    """One Gaussian of FWHM ``fwhm_A`` [Å] centered at ``offset_A`` (the same as ``instrument_fwhm_A``)."""

    def __init__(self, fwhm_A: float, offset_A: float = 0.0):
        super().__init__([offset_A], [fwhm_A])

    def __repr__(self):
        return f"GaussianInstrument(fwhm_A={self.fwhm_A[0]}, offset_A={self.offsets_A[0]})"


class VoigtInstrument(Instrument):
    """Voigt instrument function: Gaussian FWHM ``gauss_fwhm_A`` and Lorentzian FWHM ``lorentz_fwhm_A`` [Å].

    It adds to the Gaussian and Lorentzian widths of the components, so it costs the
    same as ``instrument_fwhm_A`` and ``lorentz_fwhm_A``.
    """

    def __init__(self, gauss_fwhm_A: float, lorentz_fwhm_A: float):
        if not (np.isfinite(gauss_fwhm_A) and np.isfinite(lorentz_fwhm_A)
                and gauss_fwhm_A >= 0 and lorentz_fwhm_A >= 0 and gauss_fwhm_A + lorentz_fwhm_A > 0):
            raise ValueError("the widths must be finite, nonnegative and not both zero")
        self.gauss_fwhm_A, self.lorentz_fwhm_A = float(gauss_fwhm_A), float(lorentz_fwhm_A)
        self.sigma_A, self.gamma_A = self.gauss_fwhm_A * FWHM_TO_SIGMA, 0.5 * self.lorentz_fwhm_A
        self.half_width_A = np.inf

    def kernel(self, offset_A):
        from scipy.special import voigt_profile
        return voigt_profile(np.asarray(offset_A, dtype=float), self.sigma_A, self.gamma_A)

    def transfer(self, omega):
        w = np.abs(np.asarray(omega, dtype=float))
        return np.exp(-0.5 * (self.sigma_A * w) ** 2 - self.gamma_A * w).astype(complex)

    def _fold(self):
        return 0.0, self.sigma_A, self.gamma_A, None

    def __repr__(self):
        return f"VoigtInstrument(gauss_fwhm_A={self.gauss_fwhm_A}, lorentz_fwhm_A={self.lorentz_fwhm_A})"


class TrapezoidInstrument(Instrument):
    """Symmetric trapezoid with flat top ``top_A`` and base ``base_A`` [Å] (full widths).

    ``top_A = base_A`` is a rectangle (e.g. a wide slit), ``top_A = 0`` a triangle (e.g.
    equal entrance and exit slits). The trapezoid is a rectangle of width
    ``(base + top) / 2`` convolved with one of width ``(base - top) / 2``.
    """

    def __init__(self, top_A: float, base_A: float):
        if not (np.isfinite(top_A) and np.isfinite(base_A) and 0 <= top_A <= base_A and base_A > 0):
            raise ValueError("need 0 <= top_A <= base_A and base_A > 0")
        self.top_A, self.base_A = float(top_A), float(base_A)
        self.half_width_A = 0.5 * self.base_A

    def kernel(self, offset_A):
        d = np.abs(np.asarray(offset_A, dtype=float))
        height = 2.0 / (self.top_A + self.base_A)
        ramp = 0.5 * (self.base_A - self.top_A)
        if ramp == 0:
            return np.where(d <= 0.5 * self.base_A, height, 0.0)
        return height * np.clip((0.5 * self.base_A - d) / ramp, 0.0, 1.0)

    def transfer(self, omega):
        w = np.asarray(omega, dtype=float)
        a, b = 0.5 * (self.base_A + self.top_A), 0.5 * (self.base_A - self.top_A)
        return (np.sinc(w * a / (2 * np.pi)) * np.sinc(w * b / (2 * np.pi))).astype(complex)

    def __repr__(self):
        return f"TrapezoidInstrument(top_A={self.top_A}, base_A={self.base_A})"


def _e1(z):
    r""":math:`\int_0^1 e^{-izv}\,dv`."""
    return np.exp(-0.5j * z) * np.sinc(z / (2 * np.pi))


def _e2(z):
    r""":math:`\int_0^1 v\,e^{-izv}\,dv` (series near 0, where the closed form cancels)."""
    z = np.asarray(z, dtype=float)
    out = np.empty(z.shape, dtype=complex)
    small = np.abs(z) < 0.5
    zs = z[small]
    term, total = np.ones_like(zs, dtype=complex), np.zeros_like(zs, dtype=complex)
    for n in range(14):                               # sum (-iz)^n / (n! (n + 2))
        total += term / (n + 2)
        term = term * (-1j * zs) / (n + 1)
    out[small] = total
    zl = z[~small]
    e = np.exp(-1j * zl)
    out[~small] = 1j * e / zl + (e - 1.0) / (zl * zl)
    return out


class MeasuredInstrument(Instrument):
    """Instrument function measured on a calibration line, linear between the samples.

    The samples are taken as they are: subtract the background and cut or taper noisy
    wings before. The function is scaled to unit area, zero outside the samples, and
    its zero offset is set by ``center``. That zero is the wavelength reference of the
    fitted line, so it matters for shifts and velocities.

    Parameters
    ----------
    offset_A : array_like
        Sample positions [Å] (wavelengths, or offsets from the calibration line),
        strictly increasing or decreasing.
    values : array_like
        Measured intensity at each sample (any units; total area positive).
    center : {"centroid", "peak"} or float
        Zero of the offsets: the centroid of the samples (default), the highest sample,
        or this position [Å] (e.g. the known wavelength of the calibration line).
    """

    def __init__(self, offset_A, values, center: Union[str, float] = "centroid"):
        x = np.asarray(offset_A, dtype=float).ravel()
        y = np.asarray(values, dtype=float).ravel()
        if len(x) != len(y) or len(x) < 3:
            raise ValueError("offset_A and values need the same length (at least 3)")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("offset_A and values must be finite")
        if x[0] > x[-1]:
            x, y = x[::-1], y[::-1]
        if np.any(np.diff(x) <= 0):
            raise ValueError("offset_A must be strictly monotonic")
        area = trapezoid(y, x)
        if not area > 0:
            raise ValueError("the measured function must have a positive area")
        y = y / area
        if isinstance(center, str):
            if center == "centroid":
                # Integrate x*y on each linear segment, relative to the first sample.
                dx = np.diff(x)
                segment_area = dx * (y[:-1] + y[1:]) / 2
                moment = dx**2 * (y[:-1] + 2 * y[1:]) / 6
                c = x[0] + np.sum((x[:-1] - x[0]) * segment_area + moment)
            elif center == "peak":
                c = x[np.argmax(y)]
            else:
                raise ValueError('center must be "centroid", "peak" or a number')
        else:
            c = float(center)
        self.offset_A, self.values, self.center_A = x - c, y, c
        self.half_width_A = float(max(abs(self.offset_A[0]), abs(self.offset_A[-1])))

    def kernel(self, offset_A):
        return np.interp(np.asarray(offset_A, dtype=float), self.offset_A, self.values, left=0.0, right=0.0)

    def transfer(self, omega):
        r"""Exact transform of the piecewise-linear function, segment by segment.

        On a segment :math:`[x_k, x_k + L]`, :math:`\int (y_k(1-v) + y_{k+1} v)\, L\,
        e^{-i\omega(x_k + Lv)}\,dv`. Equally spaced samples (e.g. detector pixels) sum the
        segments as a polynomial in :math:`e^{-i\omega L}` (Horner's rule).
        """
        w = np.asarray(omega, dtype=float)
        x, y = self.offset_A, self.values
        steps = np.diff(x)
        if np.all(np.abs(steps - steps.mean()) <= 1e-9 * steps.mean()):
            L = steps.mean()
            z = w * L
            e1, e2 = _e1(z), _e2(z)
            a, b = e1 - e2, e2                                # segment k: y_k a + y_{k+1} b
            q = np.exp(-1j * z)
            acc = np.zeros(w.shape, dtype=complex)
            for k in range(len(x) - 2, -1, -1):               # sum_k (y_k a + y_{k+1} b) q^k
                acc = acc * q + (y[k] * a + y[k + 1] * b)
            return L * np.exp(-1j * w * x[0]) * acc
        out = np.zeros(w.shape, dtype=complex)
        wf = w.ravel()
        for k0 in range(0, len(x) - 1, 64):           # blocks of segments: bounded memory
            k1 = min(k0 + 64, len(x) - 1)
            L = np.diff(x[k0:k1 + 1])[:, None]
            z = L * wf[None, :]
            e1, e2 = _e1(z), _e2(z)
            seg = L * np.exp(-1j * x[k0:k1, None] * wf[None, :]) * (
                y[k0:k1, None] * (e1 - e2) + y[k0 + 1:k1 + 1, None] * e2)
            out += seg.sum(axis=0).reshape(w.shape)
        return out

    def __repr__(self):
        return (f"MeasuredInstrument({len(self.offset_A)} samples, "
                f"{self.offset_A[0]:.4g} to {self.offset_A[-1]:.4g} A, center_A={self.center_A:.6g})")


def kernel_sum(instrument: Instrument, grid, center, weight):
    """:math:`\\sum_i w_i K(\\lambda - \\lambda_i)` on any grid (components without width)."""
    out = np.zeros(grid.shape)
    rows = max(1, (1 << 16) // max(1, len(center)))
    for s in range(0, len(grid), rows):
        g = grid[s:s + rows]
        near = (center >= g.min() - instrument.half_width_A) & (center <= g.max() + instrument.half_width_A)
        if near.any():
            out[s:s + rows] = instrument.kernel(g[:, None] - center[near][None, :]) @ weight[near]
    return out
