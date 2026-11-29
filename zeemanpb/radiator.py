r"""The radiator: LS terms, level manifolds and electric-dipole transitions in a magnetic field.

- Each radiating level group (a *manifold*) consists of one or more LS terms
  :math:`|\gamma L S J M\rangle` with known zero-field (fine-structure) energies
  :math:`E_J`.
- In a magnetic field B the Hamiltonian of a manifold is

  .. math::

     H = H_0 + \mu_B B\,(g_L L_z + g_s S_z)
       = H_0 + \mu_B B\left[g_J M + (g_s - g_L)\langle J M|S_z|J' M\rangle\right],
       \qquad J' = J \pm 1 .

  M is conserved, so H is block-diagonal in M. Upper and lower manifolds are treated
  the same way; the blocks are diagonalized by the engine.
- Component line strengths are :math:`|\langle u|d_q|l\rangle|^2`, with the
  eigenvectors expanded on the zero-field LS basis and the dipole matrix built from
  Clebsch-Gordan coefficients and the reduced elements :math:`\langle L\|d\|L'\rangle`.
  One Clebsch-Gordan phase convention is used for both the Zeeman and the dipole
  operator, so the relative phases are consistent.

Several terms of one configuration may share a manifold and be given a zero-field
intermediate-coupling admixture (e.g. He I :math:`n\,^1D_2 / n\,^3D_2`); the field then
mixes them further and intercombination components appear.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from ._engine import _ComponentEngine, _ManifoldEngine
from .angular import _wigner3j_doubled as wigner3j_doubled
from .angular import clebsch_gordan_doubled, m_values
from .constants import BOHR_MAGNETON_CM, G_SPIN
from .spectrum import Components


@dataclass
class LSTerm:
    """An LS term with its fine-structure levels.

    Parameters
    ----------
    label : str
        Term label (e.g. ``"3d 3D"``).
    L : int
        Total orbital angular momentum.
    S : float
        Total spin.
    energies_cm : dict
        ``{J: energy [cm⁻¹]}`` (absolute or relative; only differences between upper and
        lower manifolds matter).
    g : dict, optional
        ``{J: g_J}`` replacing the calculated Landé factor (e.g. measured values).
    """
    label: str
    L: int
    S: float
    energies_cm: Dict[float, float]
    g: Optional[Dict[float, float]] = None

    def __post_init__(self):
        if int(self.L) != self.L or self.L < 0:
            raise ValueError(f"{self.label}: L must be a nonnegative integer")
        self.L = int(self.L)
        for value in (self.S, *self.energies_cm, *(self.g or {})):
            twice = 2 * Fraction(value)
            if twice.denominator != 1 or twice < 0:
                raise ValueError(f"{self.label}: S and J must be nonnegative integers or half-integers")
        self.S = Fraction(self.S)
        self.energies_cm = {Fraction(J).limit_denominator(2): float(E) for J, E in self.energies_cm.items()}
        if self.g is not None:
            self.g = {Fraction(J).limit_denominator(2): float(v) for J, v in self.g.items()}
        for J in self.energies_cm:
            if not (abs(self.L - self.S) <= J <= self.L + self.S) or (J - self.L - self.S).denominator != 1:
                raise ValueError(f"{self.label}: J={J} not allowed for L={self.L}, S={self.S}")


class Eigenstates(NamedTuple):
    """Result of :meth:`LSManifold.eigenstates`: energies, eigenvectors, M values and labels."""
    energy_cm: np.ndarray   # eigen-energies [cm^-1]
    vectors: np.ndarray     # eigenvectors as columns, in the coupled |term J M> basis
    m: np.ndarray           # magnetic quantum number of each eigenstate
    labels: list            # dicts: 'adiabatic' (term, J), 'dominant' (term, J), 'purity'


@dataclass
class LSManifold:
    r"""A set of terms coupled by the magnetic field (an upper or lower level group).

    The Zeeman operator :math:`g_L L_z + g_s S_z` couples the J levels of a term through
    :math:`(g_s - g_L)\langle J M|S_z|J' M\rangle`.

    Parameters
    ----------
    terms : list of LSTerm
        The LS terms of the group, each with its J levels.
    mixing : list of tuple, optional
        ``(term_a, term_b, J, amplitude)``: a zero-field intermediate-coupling admixture;
        the physical level of term a is :math:`\sqrt{1-a^2}\,|a\rangle + a\,|b\rangle` (the
        energies in ``energies_cm`` are the physical ones).
    g_L : float
        Orbital g factor, :math:`1 - m_e/M`.
    g_s : float
        Spin g factor.
    """
    terms: List[LSTerm]
    mixing: List[Tuple[int, int, float, float]] = field(default_factory=list)
    g_L: float = 1.0
    g_s: float = G_SPIN

    def reset(self):
        """Discard the cached basis (call after changing terms or mixing)."""
        self._basis_built = False
        self._engine = None

    def _build_basis(self):
        """Coupled/uncoupled bases, Zeeman operator and zero-field Hamiltonian (independent of B, cached).

        Magnetic quantum numbers are handled as doubled integers (2M) internally.
        """
        if getattr(self, "_basis_built", False):
            return
        half = {}                                       # 2M -> Fraction(M), for the state tuples

        def frac(m2):
            f = half.get(m2)
            if f is None:
                f = half[m2] = Fraction(m2, 2)
            return f

        coupled = []    # (term index, J, M)
        uncoupled = []  # (term index, M_L, M_S)
        c_term, c_J2, c_M2 = [], [], []
        u_ML, u_MS2, u_offset = [], [], []
        for it, t in enumerate(self.terms):
            S2 = int(2 * t.S)
            for J in sorted(t.energies_cm):
                J2 = int(2 * J)
                for M2 in range(-J2, J2 + 1, 2):
                    coupled.append((it, J, frac(M2)))
                    c_term.append(it)
                    c_J2.append(J2)
                    c_M2.append(M2)
            u_offset.append(len(uncoupled))             # uncoupled states of a term: M_L outer, M_S inner
            for ML in range(-t.L, t.L + 1):
                for MS2 in range(-S2, S2 + 1, 2):
                    uncoupled.append((it, ML, frac(MS2)))
                    u_ML.append(ML)
                    u_MS2.append(MS2)
        n = len(coupled)
        to_uncoupled = np.zeros((n, len(uncoupled)))
        for i in range(n):
            it, J2, M2 = c_term[i], c_J2[i], c_M2[i]
            L, S2 = self.terms[it].L, int(2 * self.terms[it].S)
            for MS2 in range(-S2, S2 + 1, 2):
                ML2 = M2 - MS2
                if ML2 % 2 or abs(ML2) > 2 * L:
                    continue
                col = u_offset[it] + (ML2 // 2 + L) * (S2 + 1) + (MS2 + S2) // 2
                to_uncoupled[i, col] = clebsch_gordan_doubled(2 * L, ML2, S2, MS2, J2, M2)
        zeeman_diag = self.g_L * np.array(u_ML, dtype=float) + self.g_s * (0.5 * np.array(u_MS2, dtype=float))
        zeeman = (to_uncoupled * zeeman_diag) @ to_uncoupled.T     # exact Zeeman operator (units mu_B B)
        for i, (it, J, M) in enumerate(coupled):                    # tabulated g_J override
            g_table = self.terms[it].g
            if g_table is not None and J in g_table:
                zeeman[i, i] = g_table[J] * (0.5 * c_M2[i])
        c_term, c_J2, c_M2 = np.array(c_term), np.array(c_J2), np.array(c_M2)
        h0 = np.diag([self.terms[it].energies_cm[J] for (it, J, M) in coupled])
        if self.mixing:
            coupled_index = {s: k for k, s in enumerate(coupled)}
            for (ta, tb, J, amp) in self.mixing:
                J = Fraction(J).limit_denominator(2)
                Ea, Eb = self.terms[ta].energies_cm[J], self.terms[tb].energies_cm[J]
                ca = np.sqrt(1.0 - amp * amp)
                rot = np.array([[ca, -amp], [amp, ca]])                 # columns: physical a', b'
                sub = rot @ np.diag([Ea, Eb]) @ rot.T
                for M in m_values(J):
                    ia, ib = coupled_index[(ta, J, M)], coupled_index[(tb, J, M)]
                    h0[np.ix_([ia, ib], [ia, ib])] = sub
        # Eigenstates are output M block by M block (ascending M), in energy order inside a block.
        # Blocks of equal size are diagonalised together: idx[b, r] = basis index, pos[b, c] = output index.
        e0 = np.diag(h0)
        basis_label = [s[:2] for s in coupled]
        state_label = [(self.terms[it].label, J) for (it, J, M) in coupled]
        by_size = {}
        out_m = np.empty(n)
        out_adiabatic, out_label = [None] * n, [None] * n
        start = 0
        for M2 in np.unique(c_M2):
            idx = np.nonzero(c_M2 == M2)[0]
            size = len(idx)
            zero_field_order = sorted(idx.tolist(), key=lambda i: (e0[i], i))   # adiabatic (no-crossing) labels
            for c, i in enumerate(zero_field_order):
                out_adiabatic[start + c] = basis_label[i]
                out_label[start + c] = state_label[i]
            out_m[start:start + size] = 0.5 * M2
            by_size.setdefault(size, []).append((idx, np.arange(start, start + size)))
            start += size
        self._groups = [(np.array([b[0] for b in blocks]), np.array([b[1] for b in blocks]))
                        for blocks in by_size.values()]
        self._coupled, self._uncoupled, self._u_offset = coupled, uncoupled, u_offset
        self._to_uncoupled, self._zeeman, self._h0 = to_uncoupled, zeeman, h0
        self._basis_label, self._out_m = basis_label, out_m
        self._out_adiabatic, self._out_label = out_adiabatic, out_label
        self._basis_built = True

    def eigenstates(self, B: float, bohr_magneton: float = BOHR_MAGNETON_CM) -> Eigenstates:
        r"""Eigen-decomposition at field B.

        Adiabatic labels follow the energy order inside each M block (no-crossing rule);
        ``"dominant"`` is the basis state with the largest weight.

        Parameters
        ----------
        B : float
            Magnetic field [T].
        bohr_magneton : float
            :math:`\mu_B` [cm⁻¹/T].

        Returns
        -------
        Eigenstates
        """
        self._build_basis()
        if getattr(self, "_engine", None) is None:
            self._engine = _ManifoldEngine(self)
        energy, vectors, dominant, purity = self._engine.solve(bohr_magneton * B)
        basis_label = self._basis_label
        labels = [{"adiabatic": a, "dominant": basis_label[d], "purity": p}
                  for a, d, p in zip(self._out_adiabatic, dominant.tolist(), purity.tolist())]
        return Eigenstates(energy, vectors, self._out_m.copy(), labels)

@dataclass
class LSTransition:
    """Electric-dipole transition between two manifolds.

    Parameters
    ----------
    upper, lower : LSManifold
        Upper and lower level groups.
    reduced_elements : dict
        ``{(upper term index, lower term index): <L||d||L'>}`` (only pairs with equal S
        contribute).
    name : str
        Line name.
    mass_amu : float
        Emitter mass [u] (for the Doppler width).
    """
    upper: LSManifold
    lower: LSManifold
    reduced_elements: Dict[Tuple[int, int], float]
    name: str = ""
    mass_amu: float = 0.0

    def reset(self):
        """Discard cached matrices (call after changing either manifold)."""
        self.upper.reset()
        self.lower.reset()
        self._dipole = None
        self._engine = None

    def _component_engine(self):
        """The cached component engine of this transition."""
        if getattr(self, "_engine", None) is None:
            self._engine = _ComponentEngine([self])
        return self._engine

    def _dipole_matrix(self):
        """Dipole matrix in the coupled bases of upper and lower manifold (cached)."""
        if getattr(self, "_dipole", None) is not None:
            return self._dipole
        self.upper._build_basis()
        self.lower._build_basis()
        up, lo = self.upper, self.lower
        D = np.zeros((len(up._uncoupled), len(lo._uncoupled)))      # uncoupled bases |M_L M_S>
        for (tu, tl), r in self.reduced_elements.items():
            if not r:
                continue
            term_u, term_l = up.terms[tu], lo.terms[tl]
            if term_u.S != term_l.S:                    # the dipole operator does not act on spin
                continue
            Lu, Ll, ns = term_u.L, term_l.L, int(2 * term_u.S) + 1
            for ML in range(-Lu, Lu + 1):
                odd = (Lu - ML) % 2
                for ML2 in range(max(-Ll, ML - 1), min(Ll, ML + 1) + 1):      # q = ML - ML2 = -1, 0, +1
                    w = wigner3j_doubled(2 * Lu, 2, 2 * Ll, -2 * ML, 2 * (ML - ML2), 2 * ML2)
                    value = (-w if odd else w) * r
                    i0 = up._u_offset[tu] + (ML + Lu) * ns
                    j0 = lo._u_offset[tl] + (ML2 + Ll) * ns
                    for s in range(ns):                 # same M_S
                        D[i0 + s, j0 + s] = value
        self._dipole = self.upper._to_uncoupled @ D @ self.lower._to_uncoupled.T
        return self._dipole

    def components(self, B: float, bohr_magneton: float = BOHR_MAGNETON_CM, keep_zero: bool = False,
                   rel_tol: float = 1e-12) -> Components:
        r"""All Zeeman / Paschen-Back components at magnetic field B.

        For repeated evaluation (fitting) use :class:`~zeemanpb.LineModel`, which skips labels.

        Parameters
        ----------
        B : float
            Magnetic field [T].
        bohr_magneton : float
            :math:`\mu_B` [cm⁻¹/T].
        keep_zero : bool
            Return every eigenstate pair with :math:`|\Delta M| \le 1` (fixed count and
            order), including those without strength; otherwise only those above
            ``rel_tol`` times the strongest.
        rel_tol : float
            Relative strength threshold.

        Returns
        -------
        Components
        """
        return self._component_engine().components(bohr_magneton * B, B, self.name, self.mass_amu, keep_zero, rel_tol)


@dataclass
class TransitionSum:
    """Sum of independent transitions (e.g. all n l → n' l' of a hydrogen-like line)."""
    parts: List[LSTransition]
    name: str = ""
    mass_amu: float = 0.0
    field_limit: Optional[float] = None

    def components(self, B: float, bohr_magneton: float = BOHR_MAGNETON_CM, keep_zero=False,
                   check_field_limit=True):
        r"""Components of all parts at B, computed together (one block stack).

        Parameters
        ----------
        B : float
            Magnetic field [T].
        bohr_magneton : float
            :math:`\mu_B` [cm⁻¹/T].
        keep_zero : bool
            As in :meth:`LSTransition.components`; otherwise each part keeps the components
            above 1e-12 times its own strongest.
        check_field_limit : bool
            Refuse ``abs(B)`` above ``field_limit`` (quadratic Zeeman effect neglected).

        Returns
        -------
        Components
        """
        if check_field_limit and self.field_limit is not None and abs(B) > self.field_limit:
            raise ValueError(f"B = {B} T exceeds the validity limit {self.field_limit:.3g} T for {self.name} "
                             "(quadratic Zeeman effect neglected); pass check_field_limit=False to override")
        if getattr(self, "_engine", None) is None:
            self._engine = _ComponentEngine(self.parts)            # all parts in one block stack
        c = self._engine.components(bohr_magneton * B, B, self.name, self.mass_amu, keep_zero, 1e-12)
        if not len(c):
            raise ValueError("no components")
        return c

    def reset(self):
        """Discard cached matrices (call after changing any part)."""
        for p in self.parts:
            p.reset()
        self._engine = None
