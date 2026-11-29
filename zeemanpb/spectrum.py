r"""Results of a line calculation: components, discrete spectra, polarization and air wavelengths.

- :class:`Components`: the labelled Zeeman / Paschen-Back components of a line
  (``LSTransition.components``), with unweighted line strengths;
- :class:`DiscreteSpectrum`: wavenumbers and observed (angle- and
  polarization-weighted) strengths, as returned by ``LineModel`` and ``StarkLineModel``;
- :func:`polarization_weight`: π ∝ :math:`\sin^2\theta`, σ ∝
  :math:`(1+\cos^2\theta)/2`, or the transmission of a :class:`Polarizer`;
- :func:`stokes_weights`: Stokes I, Q, V weights of the π / σ⁺ / σ⁻ classes;
- :func:`vacuum_to_air`: Peck & Reeder air wavelengths, with the NIST ASD ranges.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence

import numpy as np

from .constants import WAVENUMBER_TO_EV

# --------------------------------------------------------------------------
# polarisation and observation geometry
# --------------------------------------------------------------------------

POLARIZATIONS = {
    "all": "pi + sigma, weighted by the observation angle",
    "none": "all components, no angular weighting",
    "pi": "pi only (Delta M = 0)",
    "sigma": "sigma+ and sigma-",
    "sigma+": "sigma+ only (Delta M = M_upper - M_lower = +1)",
    "sigma-": "sigma- only (Delta M = -1)",
}

# polarization -> which of (pi, sigma+, sigma-) is kept
_SELECTED = {"all": (1, 1, 1), "pi": (1, 0, 0), "sigma": (0, 1, 1), "sigma+": (0, 1, 0), "sigma-": (0, 0, 1)}


@dataclass(frozen=True)
class Polarizer:
    r"""Ideal linear polarizer in front of the detector.

    The transmission axis lies in the plane of the sky at ``angle_deg`` (ψ) from the
    projection of B on that plane (0: along the projected B, which passes the π light at
    θ = 90°; 90: across it). With B alone the emission is symmetric about B, so only ψ and
    θ matter; the sense of rotation matters only with an electric field
    (:class:`~zeemanpb.StarkLineModel`: from :math:`\hat e_A`, the projected +B, towards
    :math:`\hat e_B = (-\sin\phi, \cos\phi, 0)`, the EZSSS convention).

    Pass it as ``polarization=Polarizer(angle)`` to ``line_profile``, ``Components``,
    ``LineModel`` or ``StarkLineModel``. Behind it the class weights
    (:math:`|\hat\epsilon\cdot\mathbf d|^2`, with the normalization of
    ``polarization="all"``) are

    .. math::

       w_\pi = \sin^2\theta\cos^2\psi,\qquad
       w_{\sigma^\pm} = \tfrac12\left(\cos^2\theta\cos^2\psi + \sin^2\psi\right),

    so two crossed polarizers add up to the unpolarized weights; equivalently
    :math:`(I + Q\cos2\psi)/2` with the weights of :func:`stokes_weights`.

    Parameters
    ----------
    angle_deg : float
        Polarizer angle ψ [deg].
    """
    angle_deg: float

    def __post_init__(self):
        if not np.isfinite(self.angle_deg):
            raise ValueError("Polarizer angle must be finite")

    def class_weights(self, theta_deg: float):
        """Weights of the π and σ classes behind the polarizer at viewing angle theta_deg.

        Returns
        -------
        tuple of float
            ``(pi weight, sigma weight)``.
        """
        t, p = np.deg2rad(theta_deg), np.deg2rad(self.angle_deg)
        c2 = np.cos(p) ** 2
        return np.sin(t) ** 2 * c2, 0.5 * (np.cos(t) ** 2 * c2 + np.sin(p) ** 2)


def stokes_weights(delta_m, theta_deg: float):
    r"""Stokes I, Q, V weights of components with :math:`\Delta M` = ``delta_m`` (U = 0).

    Q is referred to the projection of B on the sky, :math:`Q = I_\parallel - I_\perp`; a
    linear polarizer at ψ from that axis transmits :math:`(I + Q\cos2\psi)/2`. V is the
    positive-minus-negative helicity intensity (photon spin along / against its direction
    of travel); an ideal circular analyser transmits :math:`(I \pm V)/2`.

    .. math::

       (I, Q, V)_\pi = \sin^2\theta\,(1, 1, 0),\qquad
       (I, Q, V)_{\sigma^\pm} = \left(\tfrac{1+\cos^2\theta}{2},\,
       -\tfrac{\sin^2\theta}{2},\, \pm\cos\theta\right).

    Parameters
    ----------
    delta_m : array_like
        :math:`M_{upper} - M_{lower}` of each component.
    theta_deg : float
        Angle between the line of sight and B [deg].

    Returns
    -------
    tuple of ndarray
        ``(I, Q, V)`` weights.
    """
    delta_m = np.asarray(delta_m)
    t = np.deg2rad(theta_deg)
    s2, c = np.sin(t) ** 2, np.cos(t)
    pi, sp, sm = delta_m == 0, delta_m == 1, delta_m == -1
    sigma = sp | sm
    I = np.where(pi, s2, np.where(sigma, 0.5 * (1.0 + c * c), 0.0))
    Q = np.where(pi, s2, np.where(sigma, -0.5 * s2, 0.0))
    V = np.where(sp, c, np.where(sm, -c, 0.0))
    return I, Q, V


def polarization_weight(delta_m, theta_deg: float, polarization="all"):
    r"""Angular and polarization weight of components with :math:`\Delta M` = ``delta_m``.

    π components emit :math:`\propto \sin^2\theta` and σ components
    :math:`\propto (1+\cos^2\theta)/2`, with θ the angle between the line of sight and B;
    the common factor :math:`3/(8\pi)` is omitted.

    Parameters
    ----------
    delta_m : array_like
        :math:`M_{upper} - M_{lower}` of each component.
    theta_deg : float
        Angle between the line of sight and B [deg].
    polarization : str or Polarizer
        A key of ``POLARIZATIONS`` or a :class:`Polarizer`.

    Returns
    -------
    ndarray
    """
    delta_m = np.asarray(delta_m)
    if isinstance(polarization, Polarizer):
        w_pi, w_sigma = polarization.class_weights(theta_deg)
        return np.where(delta_m == 0, w_pi, np.where(np.abs(delta_m) == 1, w_sigma, 0.0))
    if polarization == "none":
        return np.ones(delta_m.shape, dtype=float)
    if polarization not in _SELECTED:
        raise ValueError(f"polarization must be one of {list(POLARIZATIONS)}, got {polarization!r}")
    keep_pi, keep_sigma_plus, keep_sigma_minus = _SELECTED[polarization]
    theta = np.deg2rad(theta_deg)
    w_pi = np.sin(theta) ** 2
    w_sigma = 0.5 * (1.0 + np.cos(theta) ** 2)
    return np.where(delta_m == 0, w_pi * keep_pi,
                    np.where(delta_m == 1, w_sigma * keep_sigma_plus,
                             np.where(delta_m == -1, w_sigma * keep_sigma_minus, 0.0)))


# --------------------------------------------------------------------------
# air wavelength (Peck & Reeder 1972, the formula and ranges of NIST ASD, as in StarkZee)
# --------------------------------------------------------------------------

def vacuum_to_air(wavelength_vacuum_A):
    r"""Air wavelength [Å] from vacuum wavelength [Å], with the Peck & Reeder formula of NIST ASD.

    Standard air (15 °C, 101 325 Pa, 0.033 % CO2); the formula was fitted over
    1850-17000 Å:

    .. math::

       (n - 1)\,10^8 = 8060.51 + \frac{2480990}{132.274 - s^2} + \frac{17455.7}{39.32957 - s^2},

    with :math:`s = 10^4/\lambda_{vac}` [µm⁻¹] (E. R. Peck and K. Reeder, J. Opt. Soc. Am.
    62, 958, 1972). As in NIST ASD (and StarkZee), the vacuum wavelength is returned
    unchanged for wavenumbers ≥ 50 000 cm⁻¹ (λ ≤ 2000 Å) and ≤ 5000 cm⁻¹
    (λ ≥ 20 000 Å); the 2000 Å limit is a convention, not the edge of the fit.
    """
    lv = np.asarray(wavelength_vacuum_A, dtype=float)
    s2 = (1e4 / np.clip(lv, 2000.0, 20000.0)) ** 2           # [um^-2], inside the converted range
    n_air = 1.0 + 1e-8 * (8060.51 + 2480990.0 / (132.274 - s2) + 17455.7 / (39.32957 - s2))
    in_air = (lv > 2000.0) & (lv < 20000.0)                   # 5000 < wavenumber < 50 000 cm^-1
    return np.where(in_air, lv / n_air, lv)


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------

class DiscreteSpectrum(NamedTuple):
    """Unbroadened line spectrum: one entry per component (from LineModel, StarkLineModel or Components).

    ``strength`` is the observed, angle- and polarization-weighted strength.
    ``delta_m`` is :math:`M_{upper} - M_{lower}` (0 π, +1 σ⁺, −1 σ⁻); it is None for
    StarkLineModel, whose components mix M when the electric field is not along B.
    """
    wavenumber_cm: np.ndarray   # [cm^-1]
    strength: np.ndarray
    delta_m: Optional[np.ndarray] = None

    @property
    def wavelength_vacuum_A(self):
        """Vacuum wavelengths [Å]."""
        return 1e8 / self.wavenumber_cm

    @property
    def wavelength_air_A(self):
        """Air wavelengths [Å] (Peck & Reeder between 2000 and 20 000 Å, vacuum outside; see :func:`vacuum_to_air`)."""
        return vacuum_to_air(self.wavelength_vacuum_A)

    def wavelength_A(self, air: bool = True):
        """Air (default) or vacuum wavelengths [Å]."""
        return self.wavelength_air_A if air else self.wavelength_vacuum_A

    @property
    def energy_eV(self):
        """Transition energies [eV]."""
        return self.wavenumber_cm * WAVENUMBER_TO_EV


@dataclass
class Components:
    r"""Zeeman / Paschen-Back components of a line, with labels (from ``LSTransition.components``).

    ``strength`` is the unweighted line strength :math:`|\langle u|d|l\rangle|^2` (it sums
    to the multiplet strength); :meth:`weighted` and :meth:`discrete_spectrum` apply the
    observation angle and polarization selection.
    """
    wavenumber_cm: np.ndarray    # [cm^-1]
    strength: np.ndarray         # line strength (sums to the multiplet strength)
    delta_m: np.ndarray          # M_upper - M_lower (0 pi, +-1 sigma+-)
    M_upper: np.ndarray
    M_lower: np.ndarray
    upper_labels: list           # adiabatic labels (term label, J)
    lower_labels: list
    B: float
    name: str = ""
    mass_amu: float = 0.0

    @property
    def wavelength_vacuum_A(self):
        """Vacuum wavelengths [Å]."""
        return 1e8 / self.wavenumber_cm

    @property
    def wavelength_air_A(self):
        """Air wavelengths [Å] (Peck & Reeder between 2000 and 20 000 Å, vacuum outside; see :func:`vacuum_to_air`)."""
        return vacuum_to_air(self.wavelength_vacuum_A)

    def wavelength_A(self, air: bool = True):
        """Air (default) or vacuum wavelengths [Å]."""
        return self.wavelength_air_A if air else self.wavelength_vacuum_A

    @property
    def energy_eV(self):
        """Transition energies [eV]."""
        return self.wavenumber_cm * WAVENUMBER_TO_EV

    def __len__(self):
        return len(self.strength)

    def weighted(self, theta_deg: float = 90.0, polarization="all"):
        """Strengths weighted by the observation angle and the polarization selection (or a :class:`Polarizer`)."""
        return self.strength * polarization_weight(self.delta_m, theta_deg, polarization)

    def discrete_spectrum(self, theta_deg: float = 90.0, polarization="all") -> DiscreteSpectrum:
        r"""Wavenumbers, observed (weighted) strengths and :math:`\Delta M`, as a :class:`DiscreteSpectrum`."""
        return DiscreteSpectrum(self.wavenumber_cm, self.weighted(theta_deg, polarization), self.delta_m)

    def stokes(self, theta_deg: float = 90.0):
        """Stokes I, Q, V strengths of every component (see :func:`stokes_weights`; U = 0)."""
        I, Q, V = stokes_weights(self.delta_m, theta_deg)
        return self.strength * I, self.strength * Q, self.strength * V

    def sorted(self):
        """Copy ordered by polarization (σ⁺, π, σ⁻), then by wavenumber."""
        return self._take(np.lexsort((self.wavenumber_cm, -self.delta_m)))

    def _take(self, order):
        return Components(self.wavenumber_cm[order], self.strength[order], self.delta_m[order],
                          self.M_upper[order], self.M_lower[order],
                          [self.upper_labels[i] for i in order], [self.lower_labels[i] for i in order],
                          self.B, self.name, self.mass_amu)

    @staticmethod
    def concatenate(parts: Sequence["Components"], name="", mass_amu=0.0):
        """Components of several lines or parts as one (empty parts skipped)."""
        parts = [p for p in parts if len(p)]
        if not parts:
            raise ValueError("no components")
        cat = lambda a: np.concatenate([getattr(p, a) for p in parts])
        return Components(cat("wavenumber_cm"), cat("strength"), cat("delta_m"), cat("M_upper"), cat("M_lower"),
                          sum((p.upper_labels for p in parts), []), sum((p.lower_labels for p in parts), []),
                          parts[0].B, name, mass_amu)

    def mean_wavelength_A(self, air=True, theta_deg=None, polarization="all"):
        """Strength-weighted mean wavelength [Å] (observed weights if ``theta_deg`` is given)."""
        w = self.strength if theta_deg is None else self.weighted(theta_deg, polarization)
        return float(np.sum(w * self.wavelength_A(air)) / np.sum(w))

    def table(self, air=True, theta_deg=None, polarization="all"):
        r"""Text table: :math:`\Delta M`, M values, labels, wavelength [Å] and strength (observed if ``theta_deg`` is given)."""
        wl = self.wavelength_A(air)
        s = self.strength if theta_deg is None else self.weighted(theta_deg, polarization)
        rows = ["  #  dM  M_up   M_lo   upper            lower             lambda[A]      strength"]
        for i in range(len(self)):
            rows.append(f"{i + 1:4d} {int(self.delta_m[i]):+3d} {self.M_upper[i]:+6.1f} {self.M_lower[i]:+6.1f}"
                        f"   {_format_label(self.upper_labels[i]):16s} {_format_label(self.lower_labels[i]):16s}"
                        f" {wl[i]:12.4f}  {s[i]:12.6g}")
        return "\n".join(rows)


def _format_label(label):
    term, J = label
    return f"{term} J={J}"
