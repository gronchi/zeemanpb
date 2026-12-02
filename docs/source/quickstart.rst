Quick start
===========

A profile
---------

.. code-block:: python

    import numpy as np
    import zeemanpb as zpb

    # He I 5876 (2p 3P – 3d 3D) at 3 T, Ti = 2 eV, instrument FWHM 0.02 Å
    he = zpb.LineModel("He I 5876")
    wl = np.linspace(5874, 5878, 3000)
    I = he.spectrum(wl, B=3.0, Ti_eV=2.0, instrument_fwhm_A=0.02)

    # C III 4647 (2s3s 3S – 2s3p 3P°: 4647.4, 4650.3, 4651.5 Å) at 2.5 T, Ti = 10 eV
    ciii = zpb.LineModel("C III 4647")
    wl3 = np.linspace(4645, 4654, 3000)
    I3 = ciii.spectrum(wl3, B=2.5, Ti_eV=10)

    # C VI 5290 Å (n = 8 → 7) at 2.5 T, Ti = 300 eV, and its π / σ components
    cvi = zpb.LineModel(zpb.hydrogen_like("C VI").transition(8, 7))
    wl6 = np.linspace(5285, 5296, 4000)
    I6 = cvi.spectrum(wl6, B=2.5, Ti_eV=300)
    c6 = cvi.components(B=2.5)          # wavelength_air_A, strength, delta_m (0: π, ±1: σ±)

    # non-statistical (e.g. charge-exchange) l populations, relative per sub-level
    cvi_cx = zpb.LineModel(zpb.hydrogen_like("C VI").transition(8, 7, l_population={5: 2.0, 6: 1.5}))

The defaults are θ = 90°, both polarizations summed, zero line-of-sight velocity and air
wavelengths (pass ``air=False`` for a vacuum grid); at least one width (``Ti_eV``,
``instrument_fwhm_A`` or ``lorentz_fwhm_A``) is needed. Each component's area equals its
viewing-weighted strength; ``normalize=True`` gives the profile unit area on the grid.

The components are needed only to inspect or plot them: ``Components`` has
``wavenumber_cm`` [cm⁻¹], ``energy_eV`` [eV], ``wavelength_air_A`` and
``wavelength_vacuum_A`` [Å], ``strength`` and ``delta_m``. The transition's own
``components(B)`` adds the M values and labels, and ``sorted().table()`` prints them:
``zpb.ls_line("He I 5876").components(3.0).sorted().table(theta_deg=90)``.
Components weaker than 1e-12 of the strongest are dropped unless ``keep_zero=True``.

Fitting
-------

.. code-block:: python

    from scipy.optimize import least_squares

    def residual(p):                     # data: measured spectrum on wl
        B, Ti, area, background = p
        return area * he.spectrum(wl, B=B, Ti_eV=Ti, instrument_fwhm_A=0.02) + background - data

    fit = least_squares(residual, x0=[3.0, 2.0, 1.0, 0.0])

    # hydrogen-like lines in B and a static electric field F [V/m] at any angle to B
    stark = zpb.StarkLineModel("C VI", 8, 7)
    I = stark.spectrum(wl6, B=2.5, F=2e5, field_angle_deg=90, theta_deg=80, Ti_eV=300)

See :doc:`fitting`.

Polarization
------------

.. code-block:: python

    # behind a linear polarizer at 30° from the sky projection of B
    I = he.spectrum(wl, B=3.0, theta_deg=60, Ti_eV=5.0, polarization=zpb.Polarizer(30))
    # Stokes I, Q, V: any polarizer angle psi then transmits (I + Q cos 2 psi) / 2
    I, Q, V = he.stokes_spectrum(wl, B=3.0, theta_deg=60, Ti_eV=5.0)

See :doc:`geometry`.

A line from NIST ASD
--------------------

.. code-block:: python

    entry = zpb.nist_line("He I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3D"))
    tr = zpb.ls_line(entry)

See :doc:`line_data`.
