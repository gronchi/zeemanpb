"""LS line entries from NIST ASD energy levels.

:func:`nist_line` builds a line entry (the format of ``data/ls_lines.json``, see
:mod:`zeemanpb.line_data`) from the NIST Atomic Spectra Database levels of one
spectrum, for :func:`zeemanpb.ls_line`::

    entry = nist_line("He I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3D"))
    tr = ls_line(entry)

The level table is downloaded once per spectrum from
``https://physics.nist.gov/cgi-bin/ASD/energy1.pl`` (CSV output) and cached on disk
(``ZEEMANPB_CACHE`` or ``~/.cache/zeemanpb``); nothing is downloaded unless one of
these functions is called. :func:`read_nist_levels` reads a CSV saved from the NIST
web form instead, for offline use (pass the result as ``levels=``).

From the selected levels:

- S and L come from the term symbol (``"3P*"``: S = 1, L = 1, odd parity); terms not
  in LS notation (e.g. jK coupling, ``"2[3/2]*"``) are refused;
- every J of the term with a listed energy is used; :math:`g_J` is the NIST Landé
  factor where it is listed, otherwise the package uses the exact LS value;
- the radiating electron's l and the parent (core) L are inferred from the two
  configurations when one electron changes subshell and the core is unambiguous
  (closed, one electron, one hole, or an explicit parent term such as ``(4S*)``);
  otherwise pass ``l=(l_lower, l_upper)`` and ``L_parent``;
- the mass is the standard atomic weight of the element (pass ``mass_amu`` for an isotope).
"""
from __future__ import annotations

import csv
import datetime
import io
import os
import re
import urllib.parse
import urllib.request
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .elements import ATOMIC_WEIGHT, parse_spectrum
from .line_data import validate_line

NIST_LEVELS_URL = "https://physics.nist.gov/cgi-bin/ASD/energy1.pl"
_L_LETTERS = "SPDFGHIKLMNOQRTUVWXYZ"
_l_LETTERS = "spdfghik"
_FULL = {"s": 2, "p": 6, "d": 10, "f": 14, "g": 18}



# ---------------------------------------------------------------- level table

def _cell(text: str) -> str:
    text = text.strip()
    if text.startswith('="') and text.endswith('"'):          # NIST wraps cells as ="..."
        text = text[2:-1]
    return text.strip()


def read_nist_levels(source) -> List[dict]:
    """Parse a NIST ASD energy-level table in CSV format.

    Rows whose energy is not a plain number (e.g. with an unknown offset ``+x``) are
    skipped.

    Parameters
    ----------
    source : str or path-like
        The CSV text, or a path to a file.

    Returns
    -------
    list of dict
        One dict per row: ``configuration``, ``term``, ``J`` (list of Fractions; NIST may
        list several J on one row), ``energy`` [cm⁻¹], ``g`` (Landé factor or None) and
        ``reference``.
    """
    if isinstance(source, (str, os.PathLike)) and "\n" not in str(source) and Path(source).exists():
        source = Path(source).read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(source))
    try:
        header = [h.strip() for h in next(reader)]
    except StopIteration:
        raise ValueError("empty NIST level table")
    if "Configuration" not in header or "Term" not in header or "J" not in header:
        raise ValueError("not a NIST ASD energy-level table in CSV format (columns Configuration, Term, J, Level)")
    level_col = next((h for h in header if h.startswith("Level")), None)
    if level_col is None:
        raise ValueError("the NIST table has no Level column")
    rows = []
    for raw in reader:
        if len(raw) < len(header):
            continue
        d = {h: _cell(v) for h, v in zip(header, raw)}
        text = d[level_col].strip("[]() ?")
        try:
            energy = float(text)
        except ValueError:
            continue
        js = []
        for part in d["J"].split(","):
            try:
                js.append(Fraction(part.strip()))
            except (ValueError, ZeroDivisionError):
                pass
        if not js:
            continue
        g = None
        if d.get("Lande"):
            try:
                g = float(re.sub(r"\(\d+\)", "", d["Lande"]))   # "1.5010623(50)": drop the uncertainty
            except ValueError:
                g = None
        rows.append({"configuration": d["Configuration"], "term": d["Term"], "J": js, "energy_cm": energy,
                     "g": g, "reference": d.get("Reference", "")})
    return rows


def _cache_dir() -> Path:
    return Path(os.environ.get("ZEEMANPB_CACHE", Path.home() / ".cache" / "zeemanpb")) / "nist"


def nist_levels(spectrum: str, cache: bool = True, refresh: bool = False, timeout: float = 60.0) -> List[dict]:
    """Energy levels of ``spectrum`` from NIST ASD, cached on disk.

    Parameters
    ----------
    spectrum : str
        E.g. ``"He I"``, ``"C III"`` or ``"C2+"``.
    cache : bool
        Read and write the on-disk cache.
    refresh : bool
        Download again even if the table is cached.
    timeout : float
        Network timeout [s].

    Returns
    -------
    list of dict
        As :func:`read_nist_levels`.
    """
    spectrum = parse_spectrum(spectrum).name          # "C3+" -> "C IV", the NIST notation
    path = _cache_dir() / (spectrum.replace(" ", "_") + ".csv")
    if cache and path.exists() and not refresh:
        return read_nist_levels(path.read_text(encoding="utf-8"))
    query = {"de": 0, "spectrum": spectrum, "submit": "Retrieve Data", "units": 0, "format": 2,
             "output": 0, "page_size": 15, "multiplet_ordered": 0, "conf_out": "on", "term_out": "on",
             "level_out": "on", "unc_out": 1, "j_out": "on", "lande_out": "on", "perc_out": "on",
             "biblio": "on", "temp": ""}
    request = urllib.request.Request(NIST_LEVELS_URL + "?" + urllib.parse.urlencode(query),
                                     headers={"User-Agent": "zeemanpb"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode("utf-8", errors="replace")
    rows = read_nist_levels(text)              # raises if NIST returned an error page
    if not rows:
        raise ValueError(f"NIST ASD returned no levels for {spectrum!r}")
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return rows


# ---------------------------------------------------------------- line entry

def _ls_term(term: str) -> Tuple[Fraction, int]:
    m = re.fullmatch(r"(\d+)([A-Z])\*?", term.strip())
    if not m or m.group(2) not in _L_LETTERS:
        raise ValueError(f"term {term!r} is not an LS term symbol (e.g. '3P*'); enter non-LS levels "
                         "(e.g. jK coupling) by hand with their g_J")
    return Fraction(int(m.group(1)) - 1, 2), _L_LETTERS.index(m.group(2))


def _subshells(configuration: str):
    """(Counter {(n, l letter): electrons}, explicit parent L or None) of a NIST configuration."""
    parent = None
    m = re.search(r"\((\d+)([A-Z])\*?(?:<[^>]*>)?\)", configuration)
    if m:
        parent = _L_LETTERS.index(m.group(2))
    shells = Counter()
    for part in re.sub(r"\([^)]*\)", "", configuration).split("."):
        m = re.fullmatch(r"(\d+)([a-z])(\d*)", part.strip())
        if m:
            shells[(int(m.group(1)), m.group(2))] += int(m.group(3) or 1)
    return shells, parent


def infer_active_electron(lower_configuration: str, upper_configuration: str):
    """Orbital momenta of a one-electron jump from the two configurations.

    Returns
    -------
    tuple of int or None
        ``(l_lower, l_upper, L_parent)``, or None if they cannot be inferred.
    """
    lo, p_lo = _subshells(lower_configuration)
    up, p_up = _subshells(upper_configuration)
    lo_only, up_only = lo - up, up - lo
    if sum(lo_only.values()) != 1 or sum(up_only.values()) != 1:
        return None                                       # not a single electron changing subshell
    (n_lo, l_lo), = lo_only
    (n_up, l_up), = up_only
    parent = p_lo if p_lo is not None else p_up
    if parent is None:
        core = [(k, v) for k, v in (lo - lo_only).items() if v < _FULL[k[1]]]
        if not core:
            parent = 0
        elif len(core) == 1 and (core[0][1] == 1 or _FULL[core[0][0][1]] - core[0][1] == 1):
            parent = _l_LETTERS.index(core[0][0][1])      # one electron or one hole outside closed shells
        else:
            return None
    return _l_LETTERS.index(l_lo), _l_LETTERS.index(l_up), parent


def _select(levels, configuration, term, spectrum):
    want = term.replace("*", "").strip()
    rows = [r for r in levels if r["configuration"] == configuration and r["term"].replace("*", "").strip() == want]
    if not rows:
        terms = sorted({r["term"] for r in levels if r["configuration"] == configuration})
        hint = f" (terms of {configuration}: {', '.join(terms)})" if terms else " (configuration not found)"
        raise ValueError(f"{spectrum}: no NIST level {configuration} {term}{hint}")
    out = {}
    for r in rows:
        for J in r["J"]:
            out.setdefault(J, (r["energy_cm"], r["g"]))
    return out


def nist_line(spectrum: str, lower: Tuple[str, str], upper: Tuple[str, str], name: Optional[str] = None,
              mass_amu: Optional[float] = None, l: Optional[Tuple[int, int]] = None,
              L_parent: Optional[int] = None, use_nist_g: bool = True,
              levels: Optional[Sequence[dict]] = None, **download) -> dict:
    """Line entry for :func:`zeemanpb.ls_line` from the NIST ASD levels of ``spectrum``.

    Parameters
    ----------
    spectrum : str
        E.g. ``"He I"`` or ``"C3+"`` (spectroscopic or charge notation).
    lower, upper : tuple of str
        ``(configuration, term)`` as NIST writes them, e.g. ``("1s.2p", "3P*")``.
    name : str, optional
        Entry name (default: spectrum and configurations).
    mass_amu : float, optional
        Emitter mass [u] (default: the standard atomic weight of the element).
    l : tuple of int, optional
        ``(l_lower, l_upper)`` of the radiating electron, when it cannot be inferred.
    L_parent : int, optional
        Parent orbital momentum, when it cannot be inferred.
    use_nist_g : bool
        Take :math:`g_J` from NIST where it is listed.
    levels : list of dict, optional
        A parsed level table (:func:`read_nist_levels`) instead of the download.
    **download
        Options of :func:`nist_levels` (``cache``, ``refresh``, ``timeout``).

    Returns
    -------
    dict
        A validated line entry, with ``source`` and the reference ``wavelength_A``.
    """
    sp = parse_spectrum(spectrum)
    spectrum = sp.name                                   # "C3+" -> "C IV", the NIST notation
    unknown = set(download) - {"cache", "refresh", "timeout"}
    if unknown:
        raise TypeError(f"nist_line() got unexpected keyword arguments {sorted(unknown)}")
    if levels is None:
        levels = nist_levels(spectrum, **download)
    (conf_lo, term_lo), (conf_up, term_up) = lower, upper
    S_lo, L_lo = _ls_term(term_lo)
    S_up, L_up = _ls_term(term_up)
    if S_lo != S_up:
        raise ValueError(f"{spectrum}: intercombination line ({term_lo} - {term_up}); build it with LSManifold mixing")
    if l is None or L_parent is None:
        inferred = infer_active_electron(conf_lo, conf_up)
        if inferred is None and (l is None or L_parent is None):
            raise ValueError(f"{spectrum}: cannot infer the radiating electron and parent from "
                             f"{conf_lo} - {conf_up}; pass l=(l_lower, l_upper) and L_parent")
        if l is None:
            l = inferred[:2]
        if L_parent is None:
            L_parent = inferred[2]
    element = sp.symbol
    if mass_amu is None:
        if element not in ATOMIC_WEIGHT:
            raise ValueError(f"no standard atomic weight for {element!r}; pass mass_amu=")
        mass_amu = ATOMIC_WEIGHT[element]

    def side(configuration, term, l_side, L):
        found = _select(levels, configuration, term, spectrum)
        out = []
        for J in sorted(found):
            energy, g = found[J]
            level = {"J": int(J) if J.denominator == 1 else float(J), "energy_cm": energy}
            if use_nist_g and g is not None and J > 0:
                level["g"] = g
            out.append(level)
        return {"l": int(l_side), "L": int(L), "levels": out}

    S = S_lo
    entry = {
        "name": name or f"{spectrum} {conf_lo} {term_lo} - {conf_up} {term_up}",
        "transition": f"{conf_lo} {term_lo} - {conf_up} {term_up}",
        "mass_amu": float(mass_amu),
        "spin": int(S) if S.denominator == 1 else float(S),
        "L_parent": int(L_parent),
        "upper": side(conf_up, term_up, l[1], L_up),
        "lower": side(conf_lo, term_lo, l[0], L_lo),
        "source": f"NIST ASD energy levels (retrieved {datetime.date.today().isoformat()})",
    }
    validate_line(entry)
    from .multiplets import ls_line
    entry["wavelength_A"] = round(ls_line(entry).components(0.0).mean_wavelength_A(), 4)
    return entry
