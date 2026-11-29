"""Element symbols, standard atomic weights and spectrum names.

A spectrum (an element in one ionization stage) can be written in spectroscopic
notation, with the stage as a Roman numeral (``"Ar XVIII"``, the notation of NIST ASD),
or by its charge (``"Ar17+"``, ``"Ar 17+"``; ``"Ar+"`` for charge 1). Both give the same
:class:`Spectrum`; its :attr:`~Spectrum.name` is the spectroscopic form. The hydrogen
isotopes are written ``"D I"`` and ``"T I"`` (or ``"D"``, ``"T"`` for the neutral atom).
"""
from __future__ import annotations

import re
from typing import NamedTuple

SYMBOLS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te",
    "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm",
    "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
ATOMIC_NUMBER = {s: z for z, s in enumerate(SYMBOLS, start=1)}
ATOMIC_NUMBER.update(D=1, T=1)                       # hydrogen isotopes

# standard atomic weights [u] (IUPAC, abridged); pass mass_amu= for other elements or isotopes
ATOMIC_WEIGHT = {
    "H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.0122, "B": 10.81, "C": 12.011, "N": 14.007,
    "O": 15.999, "F": 18.998, "Ne": 20.180, "Na": 22.990, "Mg": 24.305, "Al": 26.982,
    "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "Ar": 39.95, "K": 39.098, "Ca": 40.078,
    "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996, "Mn": 54.938, "Fe": 55.845,
    "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38, "Ga": 69.723, "Ge": 72.630,
    "As": 74.922, "Se": 78.971, "Br": 79.904, "Kr": 83.798, "Mo": 95.95, "Xe": 131.29,
    "W": 183.84,
}

_ROMAN = ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"),
          (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))


def to_roman(number: int) -> str:
    """Roman numeral of a positive integer (``18 -> "XVIII"``)."""
    if not (isinstance(number, int) and number > 0):
        raise ValueError(f"Roman numerals need a positive integer, got {number!r}")
    out = []
    for value, letters in _ROMAN:
        count, number = divmod(number, value)
        out.append(letters * count)
    return "".join(out)


def from_roman(text: str) -> int:
    """Integer value of a Roman numeral (``"XVIII" -> 18``); refuses non-canonical forms."""
    t = text.strip().upper()
    if not t or not set(t) <= set("MDCLXVI"):
        raise ValueError(f"not a Roman numeral: {text!r}")
    values = {"M": 1000, "D": 500, "C": 100, "L": 50, "X": 10, "V": 5, "I": 1}
    total = 0
    for a, b in zip(t, t[1:] + " "):
        v = values[a]
        total += -v if b != " " and values[b] > v else v
    if to_roman(total) != t:
        raise ValueError(f"not a canonical Roman numeral: {text!r}")
    return total


class Spectrum(NamedTuple):
    """An element in one ionization stage."""
    symbol: str      # element symbol as written ("D" and "T" are kept for the hydrogen isotopes)
    Z: int           # nuclear charge
    charge: int      # ion charge: 0 for the neutral atom (spectrum I)

    @property
    def name(self) -> str:
        """Spectroscopic name, e.g. ``"Ar XVIII"`` (the notation of NIST ASD)."""
        return f"{self.symbol} {to_roman(self.charge + 1)}"

    @property
    def electrons(self) -> int:
        """Number of bound electrons."""
        return self.Z - self.charge


def parse_spectrum(text: str) -> Spectrum:
    """Element and ionization stage from ``"Ar XVIII"``, ``"Ar17+"``, ``"Ar 17+"`` or ``"Ar+"``.

    The element symbol is case-insensitive (``"ar xviii"`` works); a symbol alone is the
    neutral atom (``"He"`` is He I).

    Parameters
    ----------
    text : str
        Spectrum in spectroscopic or charge notation.

    Returns
    -------
    Spectrum

    Raises
    ------
    ValueError
        Unknown element, malformed stage, or a charge above Z.
    """
    s = " ".join(str(text).replace("(", " ").replace(")", " ").split())
    m = re.fullmatch(r"([A-Za-z]{1,2})\s*(?:(\d+)\s*\+|(\++)|\s([IVXLCDMivxlcdm]+))?", s)
    if not m:
        raise ValueError(f"cannot read the spectrum {text!r}: use e.g. 'Ar XVIII' or 'Ar17+'")
    raw, digits, pluses, roman = m.groups()
    symbol = raw[0].upper() + raw[1:].lower()
    if symbol not in ATOMIC_NUMBER:
        raise ValueError(f"unknown element {raw!r} in {text!r}")
    Z = ATOMIC_NUMBER[symbol]
    if digits is not None:
        charge = int(digits)
    elif pluses is not None:
        charge = len(pluses)
    elif roman is not None:
        charge = from_roman(roman) - 1
    else:
        charge = 0
    if not 0 <= charge <= Z - 1:
        raise ValueError(f"{text!r}: charge {charge} is not possible for {symbol} (Z = {Z}, at most {Z - 1}+ "
                         "with a bound electron)")
    return Spectrum(symbol, Z, charge)
