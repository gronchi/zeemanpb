"""LS multiplets: look-up in the line data (``data/ls_lines.json``) and LSTransition builders."""
from __future__ import annotations

import re
from math import sqrt
from typing import List, Optional, Sequence, Union

from .angular import wigner6j
from .constants import ELECTRON_MASS_U, G_SPIN
from .hydrogen_like import orbital_label
from .line_data import LS_LINES, validate_line
from .radiator import LSManifold, LSTerm, LSTransition


def ls_reduced_element(l_up, l_lo, L_up, L_lo, L_parent, radial_sq=1.0):
    r"""Reduced dipole element :math:`\langle (L_{parent}\, l) L \| d \| (L_{parent}\, l') L'\rangle`.

    .. math::

       |\langle L\|d\|L'\rangle|^2 = l_{max}\,(2L+1)(2L'+1)
       \begin{Bmatrix} l & l' & 1\\ L' & L & L_{parent}\end{Bmatrix}^2 R^2,
       \qquad l_{max} = \max(l, l').

    Parameters
    ----------
    l_up, l_lo : int
        Orbital momentum of the radiating electron in the upper and lower term.
    L_up, L_lo : int
        Total orbital momentum of the upper and lower term.
    L_parent : int
        Orbital momentum of the parent (core).
    radial_sq : float
        Squared radial integral :math:`R^2`.
    """
    l_max = max(l_up, l_lo)
    six_j = wigner6j(l_up, l_lo, 1, L_lo, L_up, L_parent)
    return sqrt(l_max * (2 * L_up + 1) * (2 * L_lo + 1) * six_j * six_j * radial_sq)


def _normalized(name):
    return re.sub(r"[\s()]", "", name).lower().replace("4hei", "hei")


def list_lines(lines: Optional[Sequence[dict]] = None) -> List[str]:
    """Names of all LS lines in ``lines`` (default: the package's line file)."""
    return [d["name"] for d in (LS_LINES if lines is None else lines)]


def find_line(name: str, lines: Optional[Sequence[dict]] = None) -> dict:
    """Line entry by name (``"He I 5876"``) or by a unique part of its name or transition.

    Parameters
    ----------
    name : str
        Name or unique part of it.
    lines : sequence of dict, optional
        Entries to search (e.g. ``load_lines("my_lines.json")``); default the package's.
    """
    lines = LS_LINES if lines is None else lines
    k = _normalized(name)
    hits = [d for d in lines if _normalized(d["name"]) == k]
    if not hits:
        hits = [d for d in lines if k in _normalized(d["name"]) or k in _normalized(d.get("transition", ""))]
    if not hits:
        raise KeyError(f"line '{name}' not found; available: {list_lines(lines)}")
    if len(hits) > 1:
        raise KeyError(f"'{name}' is ambiguous: {[h['name'] for h in hits]}")
    return hits[0]


def _term(t, S, use_tabulated_g):
    label = f"{int(round(2 * S + 1))}{orbital_label(t['L'])}"
    g = {v["J"]: v["g"] for v in t["levels"] if "g" in v} if use_tabulated_g else None
    return LSTerm(label, t["L"], S, {v["J"]: v["energy_cm"] for v in t["levels"]}, g or None)


def ls_line(line: Union[str, dict], use_tabulated_g: bool = True,
            lines: Optional[Sequence[dict]] = None) -> LSTransition:
    """LSTransition for an LS multiplet.

    Parameters
    ----------
    line : str or dict
        A name of the line data (``"He I 5876"``, ``"C IV 5805"``), or a line entry as a
        dict (manual input, format in :mod:`zeemanpb.line_data`).
    use_tabulated_g : bool
        Use the entry's :math:`g_J` (where given) for the diagonal Zeeman terms; False
        uses calculated LS values.
    lines : sequence of dict, optional
        Entries to look the name up in (default: the package's).

    Returns
    -------
    LSTransition
    """
    d = validate_line(line) if isinstance(line, dict) else find_line(line, lines)
    S = d["spin"]
    up, lo = d["upper"], d["lower"]
    g_L = 1.0 - ELECTRON_MASS_U / d["mass_amu"]
    mu = LSManifold([_term(up, S, use_tabulated_g)], g_L=g_L, g_s=G_SPIN)
    ml = LSManifold([_term(lo, S, use_tabulated_g)], g_L=g_L, g_s=G_SPIN)
    element = ls_reduced_element(up["l"], lo["l"], up["L"], lo["L"], d["L_parent"])
    if element == 0.0:
        raise ValueError(f"{d['name']}: the reduced dipole element vanishes for these l, L and L_parent")
    tr = LSTransition(mu, ml, {(0, 0): element}, d["name"], d["mass_amu"])
    tr.data = d
    return tr
