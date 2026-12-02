r"""Hydrogen-like lines in magnetic and static electric fields at any angle: :class:`StarkLineModel`.

The B-only treatment handles each (n l) term on its own, because the magnetic field
does not couple different l. A static electric field F couples l and l ± 1 inside a
shell (linear Stark effect) and, at an angle to B, mixes M. Each shell (upper n, lower
n') is therefore one manifold of all its :math:`2n^2` states :math:`|n l j M\rangle`,
and the Hamiltonian

.. math::

   H = H_0 + \mu_B B\,(g_L L_z + g_s S_z) + eF\,(x\sin\alpha + z\cos\alpha)

(B along z, F in the x-z plane at α from B) is diagonalized as a full matrix.
:math:`H_0` holds the Dirac and Lamb energies of the B-only model. The Stark operator
uses the reduced-mass Bohr radius :math:`a_\mu = a_0(1 + m_e/M)`; component strengths
are in :math:`a_0^2`, as in the B-only model. The radial integrals are the signed
hydrogenic ones (:func:`~zeemanpb.hydrogen_like.radial_integral`,
:math:`-\tfrac32 n\sqrt{n^2-l^2}/Z` inside a shell).

Neglected, as in the B-only model: the diamagnetic (:math:`B^2`) term and mixing with
other shells (quadratic Stark effect); both grow with n. The static field is a single
given field (e.g. a motional :math:`v\times B` field), not a plasma microfield
distribution.

The emitted intensity of a component seen along the unit vector :math:`\hat k` is
:math:`|\mathbf d|^2 - |\hat k\cdot\mathbf d|^2` (unpolarized), or
:math:`|\hat\epsilon\cdot\mathbf d|^2` behind a linear polarizer
:math:`\hat\epsilon`, with :math:`\mathbf d = \langle u|\mathbf r|l\rangle` the
dipole vector: with M mixed, components are no longer pure π or σ.
"""
from __future__ import annotations

from math import sqrt
from typing import Optional

import numpy as np
from scipy.constants import e as _E, h as _H, c as _C, physical_constants as _pc

from .angular import _wigner3j_doubled
from .constants import BOHR_MAGNETON_CM, ELECTRON_MASS_U, G_SPIN
from .hydrogen_like import (HydrogenLikeIon, dirac_energy, orbital_label, lamb_shift,
                            population_weights, radial_integral)
from .radiator import LSManifold, LSTerm
from .spectrum import Components, DiscreteSpectrum, Polarizer

# e a0 / (h c): Stark energy [cm^-1] per (V/m) and per a0 of displacement
STARK_CM_PER_V_M = _E * _pc["Bohr radius"][0] / (_H * _C * 100.0)


def shell_manifold(ion: HydrogenLikeIon, n: int) -> LSManifold:
    """All (n l j M) states of shell n as one LSManifold (terms l = 0 … n−1)."""
    g_L, rydberg = ion.orbital_g(), ion.reduced_rydberg()
    terms = []
    for l in range(n):
        js = [l - 0.5, l + 0.5] if l else [0.5]
        levels = {j: dirac_energy(ion.Z, n, j, rydberg) + lamb_shift(g_L, ion.Z, n, l, j) for j in js}
        terms.append(LSTerm(f"{n}{orbital_label(l).lower()} 2{orbital_label(l)}", l, 0.5, levels))
    man = LSManifold(terms, g_L=g_L, g_s=G_SPIN)
    man._build_basis()
    return man


def _spherical_r(man_a, n_a, man_b, n_b, Z):
    """<a| r_q |b> [a0], q = -1, 0, +1, between the coupled bases of two shell manifolds.

    Uncoupled one-electron elements <l m_l m_s| r_q |l' m_l' m_s> =
    (-1)^(l - m_l) (l 1 l'; -m_l q m_l') <l||C1||l'> R(n l; n' l'), with
    <l||C1||l'> = (-1)^l sqrt((2l+1)(2l'+1)) (l 1 l'; 0 0 0); then rotated to the
    coupled |l j M> bases with the Clebsch-Gordan matrices of the manifolds.
    """
    ua, ub = man_a._uncoupled, man_b._uncoupled
    la = [man_a.terms[it].L for it, _, _ in ua]
    lb = [man_b.terms[it].L for it, _, _ in ub]
    R = {q: np.zeros((len(ua), len(ub))) for q in (-1, 0, 1)}
    reduced = {}
    for i, (ita, ml_a, ms_a) in enumerate(ua):
        l1 = la[i]
        for j, (itb, ml_b, ms_b) in enumerate(ub):
            l2 = lb[j]
            if abs(l1 - l2) != 1 or ms_a != ms_b:
                continue
            q = ml_a - ml_b
            if abs(q) > 1:
                continue
            key = (l1, l2)
            if key not in reduced:
                c1 = (-1) ** l1 * sqrt((2 * l1 + 1) * (2 * l2 + 1)) * _wigner3j_doubled(2 * l1, 2, 2 * l2, 0, 0, 0)
                reduced[key] = c1 * radial_integral(Z, n_a, l1, n_b, l2)
            w = _wigner3j_doubled(2 * l1, 2, 2 * l2, -2 * ml_a, 2 * q, 2 * ml_b)
            R[q][i, j] = (-1) ** ((l1 - ml_a) % 2) * w * reduced[key]
    Ta, Tb = man_a._to_uncoupled, man_b._to_uncoupled
    return {q: Ta @ R[q] @ Tb.T for q in R}


def _cartesian(R):
    """(x, y/i, z) from spherical components: x = (r_-1 - r_+1)/sqrt2, y = i (r_-1 + r_+1)/sqrt2."""
    s = 1.0 / sqrt(2.0)
    return (R[-1] - R[1]) * s, (R[-1] + R[1]) * s, R[0]


class StarkLineModel:
    r"""n_upper → n_lower line of a hydrogen-like ion in B and a static electric field F at any angle.

    Built once; :meth:`discrete_spectrum` and :meth:`spectrum` are then cheap for new
    fields and geometries (the last field's eigen-solution is cached, so a new geometry or
    profile parameter does not repeat the diagonalization).

    Geometry: B along z; F in the x-z plane at ``field_angle_deg`` from B; the line of
    sight at ``theta_deg`` from B and azimuth ``phi_deg`` from the B-F plane. At F = 0 the
    result equals the B-only model (:class:`~zeemanpb.LineModel`).

    Parameters
    ----------
    ion : HydrogenLikeIon or str
        E.g. ``hydrogen_like("C VI")`` or ``"C VI"``.
    n_upper, n_lower : int
        Principal quantum numbers.
    l_population : dict, optional
        ``{l: w}``, relative population per magnetic sub-level of the upper n l states
        (1 = statistical). Populations are taken incoherent in the :math:`|n l j M\rangle`
        basis and projected on the field eigenstates.
    check_field_limit : bool
        Refuse ``abs(B)`` above the validity limit of the linear Zeeman treatment.

    Examples
    --------
    >>> m = StarkLineModel("C VI", 8, 7)
    >>> s = m.discrete_spectrum(B=2.5, F=2e5, field_angle_deg=90, theta_deg=80, phi_deg=30)
    """

    def __init__(self, ion, n_upper: int, n_lower: int, l_population: Optional[dict] = None,
                 bohr_magneton: float = BOHR_MAGNETON_CM, check_field_limit: bool = True):
        if isinstance(ion, str):
            from .hydrogen_like import hydrogen_like
            ion = hydrogen_like(ion)
        if not (0 < n_lower < n_upper):
            raise ValueError("need 0 < n_lower < n_upper")
        self.ion, self.n_upper, self.n_lower = ion, n_upper, n_lower
        self.name = f"{ion.name} n={n_upper}-{n_lower}"
        self.mass_amu = ion.mass_amu
        self.field_limit = ion.field_limit(n_upper) if check_field_limit else None
        a_mu = 1.0 + ELECTRON_MASS_U / ion.mass_amu                     # a_mu / a0
        up, lo = shell_manifold(ion, n_upper), shell_manifold(ion, n_lower)
        self._parts = []
        for man, n in ((up, n_upper), (lo, n_lower)):
            h0 = man._h0
            e_ref = float(np.mean(np.diag(h0)))
            x, _, z = _cartesian(_spherical_r(man, n, man, n, ion.Z))     # F lies in the x-z plane
            self._parts.append(dict(
                e_ref=e_ref, H0=h0 - e_ref * np.eye(len(h0)), Z=bohr_magneton * man._zeeman,
                X=STARK_CM_PER_V_M * a_mu * x, Zf=STARK_CM_PER_V_M * a_mu * z,
                l=np.array([man.terms[it].L for it, _, _ in man._coupled])))
        dx, dy, dz = _cartesian(_spherical_r(up, n_upper, lo, n_lower, ion.Z))
        self._D = (dx, dy, dz)          # [a0]: strengths in the units of the B-only model; y-component is i * dy
        l_population = population_weights(l_population)
        pop = None
        if l_population is not None:
            pop = np.array([float(l_population.get(l, 1.0)) for l in self._parts[0]["l"]])
        self._pop = pop
        nu, nl = len(self._parts[0]["H0"]), len(self._parts[1]["H0"])
        self.shape = (nu, nl)
        self._cache_key = None

    def __len__(self):
        return self.shape[0] * self.shape[1]

    # ---------------------------------------------------------------- field-dependent part
    def amplitudes(self, B: float, F: float = 0.0, field_angle_deg: float = 90.0):
        """Dipole amplitudes of all pairs at B and F, cached for the last field.

        The dipole vector of a pair is :math:`(a_x, i a_y, a_z)` [a0]; the population weights
        the upper state.

        Parameters
        ----------
        B : float
            Magnetic field [T].
        F : float
            Electric field [V/m].
        field_angle_deg : float
            Angle between F and B [deg].

        Returns
        -------
        tuple of ndarray
            ``(wavenumber_cm, ax, ay, az, population)``.
        """
        key = (B, F, field_angle_deg)
        if key != self._cache_key:
            if self.field_limit is not None and abs(B) > self.field_limit:
                raise ValueError(f"B = {B} T exceeds the validity limit {self.field_limit:.3g} T for "
                                 f"{self.name} (quadratic Zeeman effect neglected)")
            alpha = np.deg2rad(field_angle_deg)
            fx, fz = F * np.sin(alpha), F * np.cos(alpha)
            E, V = [], []
            for p in self._parts:
                w, v = np.linalg.eigh(p["H0"] + B * p["Z"] + fx * p["X"] + fz * p["Zf"])
                E.append(w)                                   # relative to the shell's mean energy
                V.append(v)
            (Eu, El), (Vu, Vl) = E, V
            amps = tuple((Vu.T @ D @ Vl).ravel() for D in self._D)
            ref = self._parts[0]["e_ref"] - self._parts[1]["e_ref"]
            k = (Eu[:, None] - El[None, :]).ravel() + ref    # small differences first, then the offset
            pop = None if self._pop is None else np.repeat((Vu * Vu).T @ self._pop, self.shape[1])
            self._cache_key, self._cache = key, (k,) + amps + (pop,)
        return self._cache

    # ---------------------------------------------------------------- geometry / polarization
    @staticmethod
    def _line_of_sight(theta_deg, phi_deg):
        """Unit vectors: line of sight k and the sky axes e_A, e_B (as in EZSSS).

        e_A is the projection of +B on the sky (in the plane of k and B, pointing to
        +B's side); e_B = (-sin phi, cos phi, 0) is horizontal. A polarizer at psi
        transmits e = cos(psi) e_A + sin(psi) e_B (EZSSS OBS.POL.ANG convention).
        """
        t, f = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
        k = np.array([np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)])
        e_a = np.array([-np.cos(t) * np.cos(f), -np.cos(t) * np.sin(f), np.sin(t)])     # projected +B
        e_b = np.array([-np.sin(f), np.cos(f), 0.0])
        return k, e_a, e_b

    def discrete_spectrum(self, B: float, F: float = 0.0, field_angle_deg: float = 90.0,
                          theta_deg: float = 90.0, phi_deg: float = 0.0, polarization="all") -> DiscreteSpectrum:
        r"""Discrete spectrum (``delta_m`` None); same length and order for every field and geometry.

        Parameters
        ----------
        B : float
            Magnetic field [T].
        F : float
            Electric field [V/m].
        field_angle_deg : float
            Angle between F and B [deg].
        theta_deg, phi_deg : float
            Polar angle of the line of sight from B and its azimuth from the B-F plane [deg].
        polarization : str, float or Polarizer
            ``"all"``: unpolarized, :math:`|\mathbf d|^2 - |\hat k\cdot\mathbf d|^2` (the π weight
            :math:`\sin^2\theta` and σ weight :math:`(1+\cos^2\theta)/2` of the B-only model at
            F = 0); ``"none"``: :math:`|\mathbf d|^2`, no angular weighting; a
            :class:`~zeemanpb.Polarizer` or a number: a linear polarizer at that angle [deg]
            from the projection of B on the sky (0: along B, i.e. π light at θ = 90°; 90:
            across B), rotating from :math:`\hat e_A` toward
            :math:`\hat e_B = (-\sin\phi, \cos\phi, 0)` as in EZSSS.

        Returns
        -------
        DiscreteSpectrum
        """
        k, ax, ay, az, pop = self.amplitudes(B, F, field_angle_deg)
        if isinstance(polarization, Polarizer):
            polarization = polarization.angle_deg
        if isinstance(polarization, str) and polarization == "none":
            s = ax * ax + ay * ay + az * az
        elif isinstance(polarization, str) and polarization == "all":
            _, e1, e2 = self._line_of_sight(theta_deg, phi_deg)
            # Sum transverse powers to preserve nearly extinguished components.
            s = ((e1[0] * ax + e1[2] * az) ** 2 + (e1[1] * ay) ** 2
                 + (e2[0] * ax + e2[2] * az) ** 2 + (e2[1] * ay) ** 2)
        else:
            _, e1, e2 = self._line_of_sight(theta_deg, phi_deg)
            psi = np.deg2rad(float(polarization))
            ev = np.cos(psi) * e1 + np.sin(psi) * e2
            re, im = ev[0] * ax + ev[2] * az, ev[1] * ay
            s = re * re + im * im
        if pop is not None:
            s = s * pop
        return DiscreteSpectrum(k, s)

    def components(self, B: float, F: float = 0.0, field_angle_deg: float = 90.0, theta_deg: float = 90.0,
                   phi_deg: float = 0.0, polarization="all") -> Components:
        """The weighted components as :class:`~zeemanpb.Components` (``delta_m`` undefined: 0), for ``line_profile`` with ``polarization="none"``."""
        st = self.discrete_spectrum(B, F, field_angle_deg, theta_deg, phi_deg, polarization)
        n = len(st.wavenumber_cm)
        nan = np.full(n, np.nan)
        return Components(st.wavenumber_cm, st.strength, np.zeros(n, dtype=int), nan, nan, [None] * n,
                          [None] * n, B, self.name, self.mass_amu)

    def spectrum(self, wavelength_A, B: float, F: float = 0.0, field_angle_deg: float = 90.0,
                 theta_deg: float = 90.0, phi_deg: float = 0.0, Ti_eV: float = 0.0, polarization="all",
                 **profile_options):
        """Broadened spectrum on ``wavelength_A`` [Å]: :func:`~zeemanpb.line_profile` of the weighted discrete spectrum.

        Parameters
        ----------
        wavelength_A : array_like
            Wavelength grid [Å].
        B, F, field_angle_deg, theta_deg, phi_deg, polarization
            As in :meth:`discrete_spectrum`.
        Ti_eV : float
            Ion temperature [eV].
        **profile_options
            ``instrument_fwhm_A``, ``lorentz_fwhm_A``, ``v_los_kms``, ``air``, ``normalize``,
            ``use_fft``, ``method``, ``mass_amu``.
        """
        from .broadening import line_profile
        c = self.components(B, F, field_angle_deg, theta_deg, phi_deg, polarization)
        return line_profile(c, wavelength_A, Ti_eV=Ti_eV, theta_deg=theta_deg, polarization="none",
                            **profile_options)

    def spectrum_and_jacobian(self, wavelength_A, B: float, F: float = 0.0, field_angle_deg: float = 90.0,
                              theta_deg: float = 90.0, phi_deg: float = 0.0, Ti_eV: float = 0.0,
                              polarization="all", wrt=("Ti_eV",), **profile_options):
        """:meth:`spectrum` and its derivatives with respect to profile parameters.

        ``wrt`` takes ``"Ti_eV"``, ``"v_los_kms"``, ``"instrument_fwhm_A"`` and
        ``"lorentz_fwhm_A"`` (see :func:`zeemanpb.line_profile_jacobian`); the viewing
        angles enter the Stark weights and are not differentiated here.
        """
        from .broadening import line_profile_jacobian
        for name in wrt:
            if name in ("theta_deg", "polarizer_angle_deg"):
                raise ValueError(f"StarkLineModel.spectrum_and_jacobian does not differentiate {name}")
        c = self.components(B, F, field_angle_deg, theta_deg, phi_deg, polarization)
        return line_profile_jacobian(c, wavelength_A, wrt=wrt, Ti_eV=Ti_eV, theta_deg=theta_deg,
                                     polarization="none", **profile_options)
