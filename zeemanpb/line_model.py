r"""Repeated evaluation of one line for fitting: :class:`LineModel`.

:class:`LineModel` and :meth:`LSTransition.components` share one engine: every M block
of every manifold of the line (upper and lower, and all l → l' parts of a
hydrogen-like line) is diagonalized in a single call, and each (upper, lower) pair's
amplitude is a small gathered product. ``components()`` adds labels, M values and a
strength threshold on top; :class:`LineModel` returns plain arrays instead:

- a fixed list of components: every eigenstate pair with :math:`|\Delta M| \le 1`,
  with the same length and order at every B (components that vanish at a given B are
  kept with zero strength), which keeps fit residuals and Jacobians smooth;
- angle and polarization weights from the π / σ⁺ / σ⁻ class of each component,
  cached per geometry;
- the last field's result is cached, so changing only the viewing angle, the
  polarization or the profile parameters does not repeat the diagonalization.

Unweighted results (:meth:`LineModel.raw`) are those of :meth:`LSTransition.components`
with ``keep_zero=True``, in the same order.
"""
from __future__ import annotations

import numpy as np

from .constants import BOHR_MAGNETON_CM
from ._engine import _ComponentEngine
from .radiator import TransitionSum
from .spectrum import _SELECTED, POLARIZATIONS, Components, DiscreteSpectrum, Polarizer, stokes_weights


class LineModel:
    r"""A line prepared for fast repeated evaluation (fitting).

    Parameters
    ----------
    line : str, LSTransition or TransitionSum
        A line name of the LS table (as for :func:`ls_line`), or a prepared transition
        (e.g. ``hydrogen_like("C VI").transition(8, 7)``).
    bohr_magneton : float
        :math:`\mu_B` [cm⁻¹/T].
    check_field_limit : bool
        For hydrogen-like lines, refuse ``abs(B)`` above the validity limit (as
        :meth:`TransitionSum.components`).

    Examples
    --------
    >>> model = LineModel("C III 4647")
    >>> s = model.discrete_spectrum(B=2.1, theta_deg=90.0)          # fixed-length arrays
    >>> I = model.spectrum(wl, B=2.1, theta_deg=90.0, Ti_eV=5.0)
    """

    def __init__(self, line, bohr_magneton: float = BOHR_MAGNETON_CM, check_field_limit: bool = True):
        if isinstance(line, str):
            from .multiplets import ls_line
            line = ls_line(line)
        parts = line.parts if isinstance(line, TransitionSum) else [line]
        self.name, self.mass_amu = line.name, line.mass_amu
        self.field_limit = getattr(line, "field_limit", None) if check_field_limit else None
        self._engine = _ComponentEngine(parts)
        self._bohr_magneton = bohr_magneton
        self.delta_m = self._engine.delta_m
        self._pi, self._sp, self._sm = (self.delta_m == 0), (self.delta_m == 1), (self.delta_m == -1)
        self._cache_B = None
        self._weights = {}

    def __len__(self):
        return len(self.delta_m)

    # ---------------------------------------------------------------- field-dependent part
    def raw(self, B: float):
        """Unweighted components at B [T], cached for the last B.

        Returns
        -------
        tuple of ndarray
            ``(wavenumber_cm, strength)``.
        """
        if B != self._cache_B:
            if self.field_limit is not None and abs(B) > self.field_limit:
                raise ValueError(f"B = {B} T exceeds the validity limit {self.field_limit:.3g} T for "
                                 f"{self.name} (quadratic Zeeman effect neglected)")
            self._cache_B, self._cache = B, self._engine.discrete_spectrum(self._bohr_magneton * B)
        return self._cache

    # ---------------------------------------------------------------- angle / polarization
    def weights(self, theta_deg: float = 90.0, polarization="all"):
        """Angular and polarization weight of every component, cached per (theta, polarization).

        Parameters
        ----------
        theta_deg : float
            Angle between the line of sight and B [deg].
        polarization : str or Polarizer
            A key of ``POLARIZATIONS`` or a :class:`~zeemanpb.Polarizer`.
        """
        key = (theta_deg, polarization)
        w = self._weights.get(key)
        if w is None:
            if isinstance(polarization, Polarizer):
                w_pi, w_sigma = polarization.class_weights(theta_deg)
                w = w_pi * self._pi + w_sigma * (self._sp | self._sm)
            elif polarization == "none":
                w = np.ones(len(self))
            else:
                if polarization not in _SELECTED:
                    raise ValueError(f"polarization must be one of {list(POLARIZATIONS)}, got {polarization!r}")
                keep_pi, keep_sp, keep_sm = _SELECTED[polarization]
                theta = np.deg2rad(theta_deg)
                w_pi, w_sigma = np.sin(theta) ** 2, 0.5 * (1.0 + np.cos(theta) ** 2)
                w = w_pi * keep_pi * self._pi + w_sigma * (keep_sp * self._sp + keep_sm * self._sm)
            if len(self._weights) > 64:
                self._weights.clear()
            self._weights[key] = w
        return w

    def discrete_spectrum(self, B: float, theta_deg: float = 90.0, polarization="all") -> DiscreteSpectrum:
        """Discrete spectrum at B, seen at theta_deg from B; same length and order at every B.

        Parameters
        ----------
        B : float
            Magnetic field [T].
        theta_deg : float
            Angle between the line of sight and B [deg].
        polarization : str or Polarizer
            ``"all"``, ``"none"``, ``"pi"``, ``"sigma"``, ``"sigma+"`` or ``"sigma-"`` (see
            ``POLARIZATIONS``), or a :class:`~zeemanpb.Polarizer` (ideal linear polarizer at an
            angle from the projected B).

        Returns
        -------
        DiscreteSpectrum
        """
        k, s = self.raw(B)
        return DiscreteSpectrum(k, s * self.weights(theta_deg, polarization), self.delta_m)

    def components(self, B: float) -> Components:
        """The components at B as :class:`~zeemanpb.Components` (unweighted, without labels), e.g. for :func:`line_profile`."""
        k, s = self.raw(B)
        nan = np.full(len(self), np.nan)
        return Components(k, s, self.delta_m, nan, nan, [None] * len(self), [None] * len(self),
                          B, self.name, self.mass_amu)

    # ---------------------------------------------------------------- broadened spectrum
    def stokes_discrete(self, B: float, theta_deg: float = 90.0):
        r"""Stokes strengths of every component at B (U = 0; see :func:`~zeemanpb.stokes_weights`).

        Q is referred to the projection of B on the sky: a linear polarizer at ψ from it
        transmits :math:`(I + Q\cos2\psi)/2`.

        Parameters
        ----------
        B : float
            Magnetic field [T].
        theta_deg : float
            Angle between the line of sight and B [deg].

        Returns
        -------
        tuple of ndarray
            ``(wavenumber_cm, I, Q, V)``.
        """
        k, s = self.raw(B)
        I, Q, V = stokes_weights(self.delta_m, theta_deg)
        return k, s * I, s * Q, s * V

    def stokes_spectrum(self, wavelength_A, B: float, theta_deg: float = 90.0, Ti_eV: float = 0.0,
                        **profile_options):
        """Broadened Stokes I, Q, V on ``wavelength_A`` [Å] (see :func:`zeemanpb.stokes_profile`)."""
        from .broadening import stokes_profile
        return stokes_profile(self.components(B), wavelength_A, Ti_eV=Ti_eV, theta_deg=theta_deg,
                              **profile_options)

    def spectrum(self, wavelength_A, B: float, theta_deg: float = 90.0, Ti_eV: float = 0.0,
                 polarization="all", **profile_options):
        """Broadened spectrum on ``wavelength_A`` [Å]: :func:`line_profile` of the cached components.

        Parameters
        ----------
        wavelength_A : array_like
            Wavelength grid [Å].
        B : float
            Magnetic field [T].
        theta_deg : float
            Angle between the line of sight and B [deg].
        Ti_eV : float
            Ion temperature [eV].
        polarization : str or Polarizer
            As in :meth:`discrete_spectrum`.
        **profile_options
            ``instrument_fwhm_A``, ``lorentz_fwhm_A``, ``v_los_kms``, ``air``, ``normalize``,
            ``use_fft``, ``method``, ``mass_amu`` (see :func:`zeemanpb.line_profile`).
        """
        from .broadening import line_profile
        return line_profile(self.components(B), wavelength_A, Ti_eV=Ti_eV, theta_deg=theta_deg,
                            polarization=polarization, **profile_options)

    def spectrum_and_jacobian(self, wavelength_A, B: float, theta_deg: float = 90.0, Ti_eV: float = 0.0,
                              polarization="all", wrt=("Ti_eV",), **profile_options):
        """:meth:`spectrum` and its derivatives with respect to ``wrt`` (see :func:`zeemanpb.line_profile_jacobian`).

        Returns
        -------
        tuple of ndarray
            ``(I, J)``; for a 1-D grid ``J[:, k]`` is the derivative with respect to ``wrt[k]``.
        """
        from .broadening import line_profile_jacobian
        return line_profile_jacobian(self.components(B), wavelength_A, wrt=wrt, Ti_eV=Ti_eV,
                                     theta_deg=theta_deg, polarization=polarization, **profile_options)
