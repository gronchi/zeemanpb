"""Angular-momentum algebra: Wigner 3j and 6j symbols and Clebsch-Gordan coefficients.

All routines accept integer or half-integer arguments (int, float or Fraction).
Two interchangeable back ends compute the symbols:

- ``"pywigxjpf"`` (used when the optional package pywigxjpf is installed): the WIGXJPF
  library (Johansson & Forssen, SIAM J. Sci. Comput. 38, A376, 2016), exact
  prime-factor arithmetic in C, rounded once to double;
- ``"exact"`` (always available): Racah formulae with exact Python integers and
  fractions.

Both give the symbol to within rounding of the final double. Symbols with 2j above
``MAX_TWO_J`` use the exact back end in either case. Results are cached.
"""
from fractions import Fraction
from functools import lru_cache
from math import factorial, sqrt

MAX_TWO_J = 400          # pywigxjpf table size (largest doubled j); larger symbols use "exact"

_wig = None              # pywigxjpf module when active
BACKEND = "exact"


def _init_pywigxjpf():
    """Load pywigxjpf and allocate its tables; return the module or None."""
    try:
        import pywigxjpf as wig
        wig.wig_table_init(MAX_TWO_J, 6)       # factorial tables sized for 3j and 6j symbols
        wig.wig_temp_init(MAX_TWO_J)
        if abs(wig.wig3jj(1, 1, 2, 1, -1, 0) - 0.4082482904638631) > 1e-15:   # (1/2 1/2 1; 1/2 -1/2 0)
            return None
        return wig
    except Exception:                          # not installed, or failed to load / initialise
        return None


def set_backend(name="auto"):
    """Select the back end of the angular algebra.

    Parameters
    ----------
    name : {"auto", "pywigxjpf", "exact"}
        ``"auto"`` uses pywigxjpf when it is installed, otherwise the exact Python code.

    Returns
    -------
    str
        The active back end. The symbol caches are cleared.
    """
    global _wig, BACKEND
    if name not in ("auto", "pywigxjpf", "exact"):
        raise ValueError(f"unknown back end {name!r}")
    if name == "exact":
        _wig = None
    else:
        if _wig is None:
            _wig = _init_pywigxjpf()
        if _wig is None and name == "pywigxjpf":
            raise ImportError("pywigxjpf is not available")
    BACKEND = "pywigxjpf" if _wig is not None else "exact"
    _wigner3j_doubled.cache_clear()
    _wigner6j_doubled.cache_clear()
    return BACKEND


# ---------------------------------------------------------------- arguments
def _doubled(x):
    """2x as an int; x must be an integer or half-integer."""
    if type(x) is int:
        return 2 * x
    if type(x) is float:
        t = 2.0 * x
        if t.is_integer():
            return int(t)
        raise ValueError(f"{x} is not an integer or half-integer")
    if type(x) is Fraction:
        if x.denominator == 1:
            return 2 * x.numerator
        if x.denominator == 2:
            return x.numerator
        raise ValueError(f"{x} is not an integer or half-integer")
    t = Fraction(x) * 2
    if t.denominator != 1:
        raise ValueError(f"{x} is not an integer or half-integer")
    return int(t)


# ---------------------------------------------------------------- exact Racah formulae
def _triangle(a2, b2, c2):
    """Squared triangle coefficient Delta(abc) as (numerator, denominator); None if not allowed.

    Arguments are doubled angular momenta.
    """
    if (a2 + b2 + c2) % 2 or c2 < abs(a2 - b2) or c2 > a2 + b2:
        return None
    return (factorial((a2 + b2 - c2) // 2) * factorial((a2 - b2 + c2) // 2) * factorial((-a2 + b2 + c2) // 2),
            factorial((a2 + b2 + c2) // 2 + 1))


def _wigner3j_exact(j1, j2, j3, m1, m2, m3):
    """3j symbol with all arguments doubled (ints), exact Racah sum."""
    if m1 + m2 + m3 != 0:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if (j1 + m1) % 2 or (j2 + m2) % 2 or (j3 + m3) % 2:
        return 0.0
    tri = _triangle(j1, j2, j3)
    if tri is None:
        return 0.0
    f = factorial
    pre_num = tri[0] * f((j1 + m1) // 2) * f((j1 - m1) // 2) * f((j2 + m2) // 2) \
        * f((j2 - m2) // 2) * f((j3 + m3) // 2) * f((j3 - m3) // 2)
    pre_den = tri[1]
    k_min = max(0, (j2 - j3 - m1) // 2, (j1 - j3 + m2) // 2)
    k_max = min((j1 + j2 - j3) // 2, (j1 - m1) // 2, (j2 + m2) // 2)
    total = Fraction(0)
    for k in range(k_min, k_max + 1):
        den = (f(k) * f((j1 + j2 - j3) // 2 - k) * f((j1 - m1) // 2 - k)
               * f((j2 + m2) // 2 - k) * f((j3 - j2 + m1) // 2 + k)
               * f((j3 - j1 - m2) // 2 + k))
        total += Fraction((-1) ** k, den)
    if total == 0:
        return 0.0
    phase = -1 if ((j1 - j2 - m3) // 2) % 2 else 1
    if total < 0:
        phase = -phase
    return phase * sqrt(float(total * total * Fraction(pre_num, pre_den)))


def _wigner6j_exact(j1, j2, j3, j4, j5, j6):
    """6j symbol with all arguments doubled (ints), exact Racah sum."""
    triangles = [_triangle(j1, j2, j3), _triangle(j1, j5, j6), _triangle(j4, j2, j6), _triangle(j4, j5, j3)]
    if None in triangles:
        return 0.0
    num = den = 1
    for t_num, t_den in triangles:
        num, den = num * t_num, den * t_den
    pre = Fraction(num, den)
    a1, a2 = (j1 + j2 + j3) // 2, (j1 + j5 + j6) // 2
    a3, a4 = (j4 + j2 + j6) // 2, (j4 + j5 + j3) // 2
    b1, b2, b3 = (j1 + j2 + j4 + j5) // 2, (j2 + j3 + j5 + j6) // 2, (j3 + j1 + j6 + j4) // 2
    f = factorial
    total = Fraction(0)
    for t in range(max(a1, a2, a3, a4), min(b1, b2, b3) + 1):
        total += Fraction((-1) ** t * f(t + 1),
                          f(t - a1) * f(t - a2) * f(t - a3) * f(t - a4) * f(b1 - t) * f(b2 - t) * f(b3 - t))
    if total == 0:
        return 0.0
    return (1.0 if total > 0 else -1.0) * sqrt(float(total * total * pre))


# ---------------------------------------------------------------- dispatch (cached)
@lru_cache(maxsize=None)
def _wigner3j_doubled(j1, j2, j3, m1, m2, m3):
    """3j symbol with all arguments doubled (ints)."""
    if _wig is not None and max(j1, j2, j3) <= MAX_TWO_J and min(j1, j2, j3) >= 0:
        try:
            return _wig.wig3jj(j1, j2, j3, m1, m2, m3) + 0.0     # + 0.0 turns -0.0 into 0.0
        except Exception:
            pass
    return _wigner3j_exact(j1, j2, j3, m1, m2, m3)


@lru_cache(maxsize=None)
def _wigner6j_doubled(j1, j2, j3, j4, j5, j6):
    """6j symbol with all arguments doubled (ints)."""
    if _wig is not None and max(j1, j2, j3, j4, j5, j6) <= MAX_TWO_J and min(j1, j2, j3, j4, j5, j6) >= 0:
        try:
            return _wig.wig6jj(j1, j2, j3, j4, j5, j6) + 0.0
        except Exception:
            pass
    return _wigner6j_exact(j1, j2, j3, j4, j5, j6)


# ---------------------------------------------------------------- public API
def wigner3j(j1, j2, j3, m1, m2, m3):
    r"""Wigner 3j symbol :math:`\begin{pmatrix} j_1 & j_2 & j_3\\ m_1 & m_2 & m_3\end{pmatrix}`."""
    return _wigner3j_doubled(_doubled(j1), _doubled(j2), _doubled(j3), _doubled(m1), _doubled(m2), _doubled(m3))


def clebsch_gordan(j1, m1, j2, m2, J, M):
    r"""Clebsch-Gordan coefficient :math:`\langle j_1 m_1\, j_2 m_2 \mid J M\rangle` (Condon-Shortley phases)."""
    return clebsch_gordan_doubled(_doubled(j1), _doubled(m1), _doubled(j2), _doubled(m2), _doubled(J), _doubled(M))


def clebsch_gordan_doubled(a, ma, b, mb, c, mc):
    r"""Clebsch-Gordan coefficient with every argument doubled (integers :math:`2j_1, 2m_1, \ldots`)."""
    w = _wigner3j_doubled(a, b, c, ma, mb, -mc)
    if w == 0.0:
        return 0.0
    phase = -1 if ((a - b + mc) // 2) % 2 else 1
    return phase * sqrt(c + 1) * w


def wigner6j(j1, j2, j3, j4, j5, j6):
    r"""Wigner 6j symbol :math:`\begin{Bmatrix} j_1 & j_2 & j_3\\ j_4 & j_5 & j_6\end{Bmatrix}`."""
    return _wigner6j_doubled(_doubled(j1), _doubled(j2), _doubled(j3), _doubled(j4), _doubled(j5), _doubled(j6))


def m_values(j):
    r"""Magnetic quantum numbers :math:`-j, \ldots, j` as Fractions."""
    j = Fraction(j)
    return [-j + k for k in range(int(2 * j) + 1)]


set_backend("auto")
