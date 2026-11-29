r"""Hydrogen-like ions (H, D, T, He II, C VI, Ne X, ...): n → n' lines in a magnetic field.

- Level energies: Dirac energy with the reduced-mass Rydberg constant, plus the Lamb
  shift from Bethe-logarithm fits.
- Radial integrals: Gordon's closed form (Ann. Phys. 394, 1031, 1929), evaluated with exact rational polynomials.
- Each (n l) term with :math:`j = l \pm 1/2` is a Paschen-Back doublet. The magnetic
  field does not couple different l, so a line is the sum of its l → l' multiplets
  (a static electric field does couple them: see :class:`zeemanpb.StarkLineModel`).
- Validity limit :math:`|B| \le Z^2\, 5\cdot10^4 / n^4` T (the quadratic Zeeman effect is
  neglected).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from fractions import Fraction
from math import factorial, isfinite, ldexp, log, sqrt
from typing import Dict, Optional, Tuple

from .elements import ATOMIC_WEIGHT, parse_spectrum
from .constants import ELECTRON_MASS_U, FINE_STRUCTURE, G_SPIN, LAMB_S_CONSTANT, LAMB_SCALE_CM, RYDBERG_CM
from .radiator import LSManifold, LSTerm, LSTransition, TransitionSum

L_LETTERS = "SPDFGHIKLMNOQRTUVWXYZ"
l_letters = L_LETTERS.lower()

# Bethe logarithm fit ln k0(n, l) ~ a + b / n^1.5, for l = 0, 1, 2 (zero for l > 2)
BETHE_LOG_FIT = {0: (2.7185294, 0.2655991), 1: (-0.04913053, 5.406207e-2), 2: (-9.844099e-3, 2.396466e-2)}


def bethe_log(n, l):
    """Fitted Bethe logarithm of the (n, l) level."""
    if l in BETHE_LOG_FIT:
        a, b = BETHE_LOG_FIT[l]
        return a + b / (n * sqrt(n))
    return 0.0


def lamb_shift(orbital_g, Z, n, l, j):
    """Lamb shift [cm⁻¹] of the (n, l, j) level.

    Parameters
    ----------
    orbital_g : float
        :math:`g_L = 1 - m_e/M`.
    Z : int
        Nuclear charge.
    n, l : int
        Principal and orbital quantum numbers.
    j : float
        Total angular momentum.
    """
    scale = LAMB_SCALE_CM * Z ** 4
    if l == 0:
        self_energy = LAMB_S_CONSTANT - 2.0 * log(Z * FINE_STRUCTURE) + orbital_g - 1.0 - bethe_log(n, l)
        anomalous_moment = 0.375 * orbital_g
    else:
        self_energy = -bethe_log(n, l)
        two_l = 2 * l
        anomalous_moment = -0.75 / (two_l * (two_l + 1)) if j < l else 0.75 / ((two_l + 2) * (two_l + 1))
    return scale * (orbital_g * self_energy + anomalous_moment) * (2.0 * orbital_g - 1.0) / n ** 3


def dirac_energy(Z, n, j, reduced_rydberg, fine_structure=FINE_STRUCTURE):
    """Dirac level energy [cm⁻¹], negative, relative to the ionization limit.

    Parameters
    ----------
    Z : int
        Nuclear charge.
    n : int
        Principal quantum number.
    j : float
        Total angular momentum.
    reduced_rydberg : float
        Reduced-mass Rydberg constant [cm⁻¹].
    fine_structure : float
        Fine-structure constant.
    """
    k = j + 0.5
    za_sq = (Z * fine_structure) ** 2
    defect = za_sq / (k + sqrt(k * k - za_sq))
    effective_n = n - defect
    root = sqrt(1.0 + za_sq / effective_n ** 2)
    return -2 * reduced_rydberg * (Z / effective_n) ** 2 / (root * (1 + root))


def _hyp2f1_terminating(m, b, c, x):
    """Evaluate the terminating Gordon polynomial in exact rational arithmetic."""
    term = total = Fraction(1)
    for k in range(1, min(m, -b) + 1):
        term *= x * Fraction((k - m - 1) * (b + k - 1), (c + k - 1) * k)
        total += term
    return total


def population_weights(population):
    """Validate relative populations per upper magnetic sublevel."""
    if population is None:
        return None
    weights = {l: float(value) for l, value in population.items()}
    if any(not isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError("l_population weights must be finite and nonnegative")
    return weights


def orbital_label(l):
    """Spectroscopic letter, or an explicit orbital quantum number beyond Z."""
    return L_LETTERS[l] if l < len(L_LETTERS) else f"[l={l}]"


def radial_integral(Z, n_a, l_a, n_b, l_b):
    r"""Signed radial dipole integral :math:`\langle n_a l_a | r | n_b l_b\rangle` [a0].

    Gordon's closed form (W. Gordon, Ann. Phys. 394, 1031 (1929); Bethe & Salpeter
    Eq. 63.2) for :math:`n_a \ne n_b`, and :math:`-\tfrac32 n\sqrt{n^2-l^2}/Z` (l the
    larger l) for :math:`n_a = n_b`. Radial functions are positive near the origin. The
    squared prefactor and terminating polynomials are exact rationals. Only the final
    square root and charge scaling use floating point.

    Parameters
    ----------
    Z : int
        Nuclear charge.
    n_a, l_a, n_b, l_b : int
        Quantum numbers of the two states, with :math:`|l_a - l_b| = 1`.
    """
    if Z <= 0 or not (0 <= l_a < n_a and 0 <= l_b < n_b):
        raise ValueError("need Z > 0 and 0 <= l < n for both states")
    if abs(l_a - l_b) != 1:
        raise ValueError("|l_a - l_b| must be 1")
    if l_a > l_b:                                    # larger-l state (n1, L), smaller-l state (n2, L - 1)
        n1, L, n2 = n_a, l_a, n_b
    else:
        n1, L, n2 = n_b, l_b, n_a
    if n1 == n2:
        return -1.5 * n1 * sqrt(n1 * n1 - L * L) / Z
    diff, total = n1 - n2, n1 + n2
    e_diff = total - 2 * L - 2                       # power of diff in the prefactor (>= -1)
    # prefactor^2 = num / den exactly
    num = factorial(n1 + L) * factorial(n2 + L - 1) * (4 * n1 * n2) ** (2 * L + 2)
    den = factorial(n1 - L - 1) * factorial(n2 - L) * 16 * factorial(2 * L - 1) ** 2 * total ** (2 * total)
    if e_diff >= 0:
        num *= (diff * diff) ** e_diff
    else:
        den *= diff * diff
    sign = -1.0 if (n2 - L) % 2 else 1.0
    if diff < 0 and e_diff % 2:
        sign = -sign
    x = Fraction(-4 * n1 * n2, diff * diff)
    f1 = _hyp2f1_terminating(n1 - L - 1, -(n2 - L), 2 * L, x)
    f2 = _hyp2f1_terminating(n1 - L + 1, -(n2 - L), 2 * L, x)
    bracket = f1 - Fraction(diff, total) ** 2 * f2
    squared = Fraction(num, den) * bracket ** 2
    if not squared:
        return 0.0
    # Scale before converting to float: the square can underflow before its root.
    exponent = squared.numerator.bit_length() - squared.denominator.bit_length()
    exponent -= exponent % 2
    scaled = squared / (Fraction(2) ** exponent)
    return sign * (1 if bracket > 0 else -1) * ldexp(sqrt(float(scaled)), exponent // 2) / Z


def radial_integral_squared(Z, n_up, l_up, n_lo, l_lo):
    r"""Squared radial integral :math:`|\langle n_{up} l_{up} | r | n_{lo} l_{lo}\rangle|^2` [a0²].

    See :func:`radial_integral`; requires :math:`|l_{up} - l_{lo}| = 1`.
    """
    return radial_integral(Z, n_up, l_up, n_lo, l_lo) ** 2


MAX_VALIDATED_Z = 10     # highest Z compared with reference data (Ne X)


@dataclass
class HydrogenLikeIon:
    r"""A hydrogen-like ion: name, nuclear charge Z, mass [u] and the validated n ranges.

    :meth:`transition` builds a line (a :class:`~zeemanpb.TransitionSum` of its
    l → l' parts). Above Z = ``MAX_VALIDATED_Z`` a warning is issued: the Lamb shift is
    a Bethe-logarithm fit, and finite nuclear size, higher-order QED and bound-electron
    g-factor corrections (relative size about :math:`(Z\alpha)^2/n^2`) are not included,
    so line positions lose accuracy as Z grows.

    Parameters
    ----------
    name : str
        Spectroscopic name (e.g. ``"C VI"``).
    Z : int
        Nuclear charge.
    mass_amu : float
        Emitter mass [u]: the nuclear mass for H, D and T, otherwise the standard atomic
        weight unless given.
    tested_n_ranges : dict, optional
        ``{n_lower: (n_upper_min, n_upper_max)}`` validated against reference data;
        None for ions without such a comparison (no n-range check).
    """
    name: str
    Z: int
    mass_amu: float
    tested_n_ranges: Optional[Dict[int, Tuple[int, int]]] = None

    def __post_init__(self):
        if not isfinite(self.mass_amu) or self.mass_amu <= 0:
            raise ValueError("mass_amu must be finite and positive")
        if self.Z > MAX_VALIDATED_Z:
            warnings.warn(f"{self.name}: Z = {self.Z} is above the validated range (Z <= {MAX_VALIDATED_Z}); "
                          "the Lamb-shift fit, finite nuclear size, higher-order QED and bound-electron "
                          "g corrections limit the accuracy of the line positions", UserWarning, stacklevel=3)

    def orbital_g(self):
        """Orbital g factor :math:`g_L = 1 - m_e/M`."""
        return 1.0 - ELECTRON_MASS_U / self.mass_amu

    def reduced_rydberg(self):
        """Reduced-mass Rydberg constant [cm⁻¹]."""
        return RYDBERG_CM / (1.0 + ELECTRON_MASS_U / self.mass_amu)

    def field_limit(self, n_upper):
        """Largest B [T] for which the quadratic Zeeman effect may be neglected."""
        return self.Z ** 2 * 5e4 / n_upper ** 4

    def nl_manifold(self, n, l):
        """LSManifold of the (n l) doublet."""
        g_L, rydberg = self.orbital_g(), self.reduced_rydberg()
        js = [l - 0.5, l + 0.5] if l else [0.5]
        levels = {j: dirac_energy(self.Z, n, j, rydberg) + lamb_shift(g_L, self.Z, n, l, j) for j in js}
        term = LSTerm(f"{n}{orbital_label(l).lower()} 2{orbital_label(l)}", l, 0.5, levels)
        return LSManifold([term], g_L=g_L, g_s=G_SPIN)

    def transition(self, n_upper, n_lower, check_n_range=True,
                   l_population=None) -> TransitionSum:
        """All fine-structure / Zeeman components of the n_upper → n_lower line.

        Parameters
        ----------
        n_upper, n_lower : int
            Principal quantum numbers.
        check_n_range : bool
            Refuse (n_upper, n_lower) outside ``tested_n_ranges`` (ions without tested
            ranges are not checked).
        l_population : dict, optional
            ``{l: w}``, relative population per magnetic sub-level of the upper n l states
            (1 = statistical; missing l → 1), e.g. for charge-exchange-populated C VI.

        Returns
        -------
        TransitionSum
        """
        if not (0 < n_lower < n_upper):
            raise ValueError("need 0 < n_lower < n_upper")
        if check_n_range and self.tested_n_ranges is not None:
            rng = self.tested_n_ranges.get(n_lower)
            if rng is None or not (rng[0] <= n_upper <= rng[1]):
                raise ValueError(f"{self.name} {n_upper}->{n_lower} outside the tested n ranges "
                                 f"{self.tested_n_ranges}; pass check_n_range=False to override")
        l_population = population_weights(l_population)
        parts = []
        for l_up in range(n_upper):
            for l_lo in range(n_lower):
                if abs(l_up - l_lo) != 1:
                    continue
                r_sq = radial_integral_squared(self.Z, n_upper, l_up, n_lower, l_lo)
                if l_population is not None:
                    r_sq *= float(l_population.get(l_up, 1.0))
                up = self.nl_manifold(n_upper, l_up)
                lo = self.nl_manifold(n_lower, l_lo)
                parts.append(LSTransition(up, lo, {(0, 0): sqrt(max(l_up, l_lo) * r_sq)},
                                        f"{self.name} {n_upper}{orbital_label(l_up).lower()}-{n_lower}{orbital_label(l_lo).lower()}",
                                        self.mass_amu))
        return TransitionSum(parts, f"{self.name} n={n_upper}-{n_lower}", self.mass_amu, self.field_limit(n_upper))


HYDROGEN_LIKE = {
    "H I": HydrogenLikeIon("H I", 1, 1.007276, {1: (2, 20), 2: (3, 20), 3: (4, 20)}),
    "D I": HydrogenLikeIon("D I", 1, 2.013553, {1: (2, 20), 2: (3, 20), 3: (4, 20)}),
    "T I": HydrogenLikeIon("T I", 1, 3.015007, {1: (2, 20), 2: (3, 20), 3: (4, 20)}),
    "He II": HydrogenLikeIon("He II", 2, 4.0026, {2: (3, 20), 3: (4, 20), 4: (5, 20), 5: (8, 20), 6: (12, 20)}),
    "C VI": HydrogenLikeIon("C VI", 6, 12.011, {4: (5, 5), 5: (6, 8), 6: (7, 20), 7: (8, 20), 8: (9, 20),
                                                 9: (11, 20), 10: (12, 20), 11: (14, 20)}),
    "Ne X": HydrogenLikeIon("Ne X", 10, 20.1797, {7: (8, 9), 8: (9, 12), 9: (10, 17), 10: (11, 20),
                                                   11: (12, 20), 12: (13, 20), 13: (15, 20)}),
}


def hydrogen_like(ion: str, mass_amu: Optional[float] = None) -> HydrogenLikeIon:
    """Hydrogen-like ion of any element, by name.

    The name is spectroscopic (``"C VI"``, ``"Ar XVIII"``) or a charge (``"C5+"``,
    ``"Ar 17+"``); see :func:`zeemanpb.elements.parse_spectrum`. H I, D I, T I, He II, C VI
    and Ne X carry the n ranges validated against reference data; other ions are not
    range-checked.

    Parameters
    ----------
    ion : str
        The hydrogen-like spectrum (one bound electron).
    mass_amu : float, optional
        Emitter mass [u]. Default: the nuclear mass for H, D and T, otherwise the standard
        atomic weight (required for elements without a tabulated weight).

    Returns
    -------
    HydrogenLikeIon
    """
    sp = parse_spectrum(ion)
    if sp.electrons != 1:
        raise ValueError(f"{sp.name} has {sp.electrons} electrons; a hydrogen-like ion has charge Z - 1 = {sp.Z - 1}"
                         f" ({sp.symbol} {sp.Z - 1}+)")
    known = HYDROGEN_LIKE.get(sp.name)
    if known is not None:
        return known if mass_amu is None else replace(known, mass_amu=float(mass_amu))
    if mass_amu is None:
        if sp.symbol not in ATOMIC_WEIGHT:
            raise ValueError(f"no standard atomic weight for {sp.symbol}; pass mass_amu=")
        mass_amu = ATOMIC_WEIGHT[sp.symbol]
    return HydrogenLikeIon(sp.name, sp.Z, float(mass_amu))
