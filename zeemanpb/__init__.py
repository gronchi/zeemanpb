"""zeemanpb - Zeeman / Paschen-Back line components and synthetic profiles.

Wavelengths, strengths and polarizations of the components of LS-coupled
multiplets of many-electron atoms and ions (e.g. He I) and of hydrogen-like
ions (e.g. C VI, D I) in arbitrary magnetic fields, plus broadened line profiles.
Hydrogen-like lines can also be computed in a static electric field at any
angle to B (StarkLineModel).

Two routes share one engine: ``LSTransition.components`` returns labeled
components (M values, (term, J) labels, tables) for inspection; ``LineModel``
and ``StarkLineModel`` return plain arrays of fixed length for fitting, with
the last field's solution cached.

Quick start
-----------
>>> import numpy as np, zeemanpb as zpb
>>> he = zpb.ls_line("He I 5876")
>>> c = he.components(B=3.0)                          # Paschen-Back components at 3 T
>>> wl = np.linspace(5873, 5879, 2000)
>>> I = zpb.line_profile(c, wl, Ti_eV=5.0, theta_deg=90)

>>> c6 = zpb.hydrogen_like("C VI").transition(8, 7)   # C VI 5290 A
>>> c = c6.components(B=2.5)

Fitting (B, viewing angle, temperature, ...):

>>> model = zpb.LineModel("He I 5876")
>>> s = model.discrete_spectrum(B=3.0, theta_deg=90)   # DiscreteSpectrum: wavenumber_cm, strength, delta_m
>>> I = model.spectrum(wl, B=3.0, theta_deg=90, Ti_eV=5.0)

Behind a linear polarizer at 30 deg from the sky projection of B, and Stokes I, Q, V:

>>> I = model.spectrum(wl, B=3.0, theta_deg=60, Ti_eV=5.0, polarization=zpb.Polarizer(30))
>>> I, Q, V = model.stokes_spectrum(wl, B=3.0, theta_deg=60, Ti_eV=5.0)

>>> stark = zpb.StarkLineModel("C VI", 8, 7)            # B and a static electric field F [V/m]
>>> s = stark.discrete_spectrum(B=2.5, F=2e5, field_angle_deg=90, theta_deg=80)
"""
from .angular import clebsch_gordan, m_values, wigner3j, wigner6j
from .line_model import LineModel
from .stark import StarkLineModel
from .hydrogen_like import HYDROGEN_LIKE, HydrogenLikeIon, hydrogen_like
from .line_data import load_lines, save_lines, validate_line
from .nist import nist_levels, nist_line, read_nist_levels
from .elements import Spectrum, parse_spectrum
from .multiplets import find_line, list_lines, ls_line, ls_reduced_element
from .broadening import JACOBIAN_PARAMETERS, doppler_sigma, line_profile, line_profile_jacobian, stokes_profile
from .instrument import (GaussianInstrument, GaussianSum, Instrument, MeasuredInstrument,
                         TrapezoidInstrument, VoigtInstrument)
from .radiator import Eigenstates, LSManifold, LSTerm, LSTransition, TransitionSum
from .spectrum import (POLARIZATIONS, Components, DiscreteSpectrum, Polarizer, polarization_weight,
                       stokes_weights, vacuum_to_air)

try:                                                    # version from git tags (setuptools-scm)
    from importlib.metadata import PackageNotFoundError, version as _version
    __version__ = _version("zeemanpb")
except PackageNotFoundError:                            # not installed: the file written at build time
    try:
        from ._version import __version__
    except ImportError:
        __version__ = "0.0.0.dev0"
