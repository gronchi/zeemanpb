"""LS-multiplet line data: JSON line files and dictionary entries.

The package's lines are in ``data/ls_lines.json``. To add a line, add an entry there,
or keep your own file and pass it with ``load_lines(path)``; a single entry can also
be given directly as a dict to ``ls_line``. An entry is::

    {"name": "He I 5876",                     # unique name, used by find_line / ls_line
     "transition": "1s2p 3P - 1s3d 3D",       # optional, free text (searched by find_line)
     "mass_amu": 4.0026,                          # emitter mass [u]
     "wavelength_A": 5875.62,                   # optional reference wavelength [A] (air above 2000 A)
     "spin": 1,                               # total spin S
     "L_parent": 0,                           # orbital momentum of the parent (core)
     "upper": {"l": 2, "L": 2,                # radiating electron l, term L
               "levels": [{"J": 1, "energy_cm": 186101.546, "g": 0.5},     # energy [cm^-1]
                          ...]},
     "lower": {"l": 1, "L": 1, "levels": [...]},
     "source": "...",                         # optional, where the data come from
     "note": "..."}                           # optional

``g`` (the Landé factor of the diagonal Zeeman term) is optional; without it the
exact LS value is calculated. Energies are absolute or relative: only the
differences between upper and lower levels matter. The upper and lower terms must
have the same spin and parent, and the radiating electron changes l by 1.

A line file is a JSON list of entries, or an object with the list under ``"lines"``.
"""
from __future__ import annotations

import json
import os
from fractions import Fraction
from importlib import resources
from typing import Iterable, List, Optional, Union

_LINE_KEYS = {"name", "mass_amu", "spin", "L_parent", "upper", "lower"}
_OPTIONAL_LINE_KEYS = {"transition", "wavelength_A", "source", "note"}
_TERM_KEYS = {"l", "L", "levels"}
_LEVEL_KEYS = {"J", "energy_cm"}
_OPTIONAL_LEVEL_KEYS = {"g"}


def _half_integer(x, what):
    f = Fraction(x).limit_denominator(2)
    if f != x or f < 0:
        raise ValueError(f"{what} must be a non-negative integer or half-integer, got {x!r}")
    return f


def _check_keys(d, required, optional, what):
    if not isinstance(d, dict):
        raise ValueError(f"{what} must be a dict, got {type(d).__name__}")
    missing = required - set(d)
    unknown = set(d) - required - optional
    if missing:
        raise ValueError(f"{what}: missing {sorted(missing)}")
    if unknown:
        raise ValueError(f"{what}: unknown keys {sorted(unknown)} (allowed: {sorted(required | optional)})")


def validate_line(entry: dict) -> dict:
    """Check one line entry and return a normalized copy.

    Numbers become int or float; the levels keep their order.

    Parameters
    ----------
    entry : dict
        A line entry (see the module documentation).

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        Naming the line and the problem: missing or misspelled keys, J values not allowed
        by L and S, a repeated J, l not changing by 1, or a parent that cannot couple to
        l and L.
    """
    _check_keys(entry, _LINE_KEYS, _OPTIONAL_LINE_KEYS, "line")
    name = entry["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"line name must be a non-empty string, got {name!r}")
    mass = float(entry["mass_amu"])
    if not mass > 0:
        raise ValueError(f"{name}: mass must be positive [u], got {entry['mass_amu']!r}")
    S = _half_integer(entry["spin"], f"{name}: spin")
    Lp = int(entry["L_parent"])
    if Lp != entry["L_parent"] or Lp < 0:
        raise ValueError(f"{name}: L_parent must be a non-negative integer")
    out = {k: entry[k] for k in _OPTIONAL_LINE_KEYS if k in entry}
    if "wavelength_A" in out:
        out["wavelength_A"] = float(out["wavelength_A"])
    out.update(name=name, mass_amu=mass, spin=float(S), L_parent=Lp)
    for side in ("upper", "lower"):
        t = entry[side]
        _check_keys(t, _TERM_KEYS, set(), f"{name}: {side}")
        l, L = int(t["l"]), int(t["L"])
        if l != t["l"] or L != t["L"] or l < 0 or L < 0:
            raise ValueError(f"{name}: {side} l and L must be non-negative integers")
        if not abs(Lp - l) <= L <= Lp + l:
            raise ValueError(f"{name}: {side} L = {L} cannot be formed from L_parent = {Lp} and l = {l}")
        if not t["levels"]:
            raise ValueError(f"{name}: {side} has no levels")
        levels, seen = [], set()
        for lev in t["levels"]:
            _check_keys(lev, _LEVEL_KEYS, _OPTIONAL_LEVEL_KEYS, f"{name}: {side} level")
            J = _half_integer(lev["J"], f"{name}: {side} J")
            if not (abs(L - S) <= J <= L + S) or (J - L - S).denominator != 1:
                raise ValueError(f"{name}: {side} J = {J} not allowed for L = {L}, S = {S}")
            if J in seen:
                raise ValueError(f"{name}: {side} J = {J} given twice")
            seen.add(J)
            level = {"J": int(J) if J.denominator == 1 else float(J), "energy_cm": float(lev["energy_cm"])}
            if lev.get("g") is not None:
                level["g"] = float(lev["g"])
            levels.append(level)
        out[side] = {"l": l, "L": L, "levels": levels}
    if abs(out["upper"]["l"] - out["lower"]["l"]) != 1:
        raise ValueError(f"{name}: the radiating electron must change l by 1 "
                         f"(upper l = {out['upper']['l']}, lower l = {out['lower']['l']})")
    return out


def load_lines(path: Optional[Union[str, os.PathLike]] = None) -> List[dict]:
    """Validated line entries from a JSON line file.

    Parameters
    ----------
    path : str or path-like, optional
        The file; default the package's ``data/ls_lines.json``.

    Returns
    -------
    list of dict
    """
    if path is None:
        text = resources.files(__package__).joinpath("data", "ls_lines.json").read_text(encoding="utf-8")
    else:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("lines", None)
    if not isinstance(data, list):
        raise ValueError(f"{path or 'ls_lines.json'}: expected a list of lines, or an object with a 'lines' list")
    return _validate_catalogue(data, path or "ls_lines.json")


def _validate_catalogue(data, path):
    lines = [validate_line(d) for d in data]
    names = [d["name"] for d in lines]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"{path}: repeated line names {repeated}")
    return lines


def save_lines(lines: Iterable[dict], path: Union[str, os.PathLike]):
    """Write line entries (validated) to a JSON line file, one level per text line.

    Parameters
    ----------
    lines : iterable of dict
        Line entries.
    path : str or path-like
        Output file.
    """
    lines = _validate_catalogue(lines, path)
    order = ["name", "transition", "mass_amu", "wavelength_A", "spin", "L_parent", "upper", "lower", "source", "note"]
    blocks = []
    for d in lines:
        rows = []
        for k in order:
            if k not in d:
                continue
            if k in ("upper", "lower"):
                t = d[k]
                levels = ",\n".join("       " + json.dumps(v) for v in t["levels"])
                rows.append(f'  "{k}": {{"l": {t["l"]}, "L": {t["L"]}, "levels": [\n{levels}]}}')
            else:
                v = d[k]
                if k == "spin" and float(v).is_integer():
                    v = int(v)
                rows.append(f'  "{k}": {json.dumps(v, ensure_ascii=False)}')
        blocks.append(" {\n" + ",\n".join(rows) + "}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("[\n" + ",\n".join(blocks) + "\n]\n")


LS_LINES = load_lines()
