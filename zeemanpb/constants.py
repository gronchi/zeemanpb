"""Physical constants in spectroscopic units (energies in cm⁻¹, wavelengths in Å).

All values come from ``scipy.constants`` (CODATA as shipped with SciPy).
"""
from math import pi

import scipy.constants as _sc

_pc = _sc.physical_constants

FINE_STRUCTURE = _sc.alpha                                                    # alpha
RYDBERG_CM = _sc.Rydberg * 1e-2                                               # R_inf [cm^-1]
ELECTRON_MASS_U = _pc["electron mass in u"][0]                                # m_e [u]
G_SPIN = -_pc["electron g factor"][0]                                         # free-electron spin g factor (> 0)
BOHR_MAGNETON_CM = _pc["Bohr magneton in inverse meter per tesla"][0] * 1e-2  # mu_B / (h c) [cm^-1 / T]

ATOMIC_MASS_KG = _sc.atomic_mass                                              # u [kg]
SPEED_OF_LIGHT = _sc.c                                                        # [m/s]
ELECTRON_VOLT_J = _sc.e                                                       # [J / eV]
WAVENUMBER_TO_EV = _pc["inverse meter-electron volt relationship"][0] * 1e2   # [eV per cm^-1]

# Lamb shift: overall scale 8 alpha^3 R / (3 pi) and the s-state constant 11/24 - 1/5
LAMB_SCALE_CM = 8.0 * FINE_STRUCTURE ** 3 * RYDBERG_CM / (3.0 * pi)
LAMB_S_CONSTANT = 11.0 / 24.0 - 1.0 / 5.0
