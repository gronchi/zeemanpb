Quick start
===========

Components and a profile
------------------------

.. code-block:: python

    import numpy as np
    import zeemanpb as zpb

    # He I 5876 (2p 3P – 3d 3D) at 3 T
    he = zpb.ls_line("He I 5876")
    c = he.components(B=3.0)       # wavenumber_cm, strength, delta_m, M_upper, M_lower, labels
    print(c.sorted().table(theta_deg=90))
    wl = np.linspace(5874, 5878, 3000)
    I = zpb.line_profile(c, wl, Ti_eV=2.0, theta_deg=90, instrument_fwhm_A=0.02)

    # C VI 5290 Å (n = 8 → 7) at 2.5 T, Ti = 300 eV
    cvi = zpb.hydrogen_like("C VI").transition(8, 7)
    I6 = zpb.line_profile(cvi.components(B=2.5), np.linspace(5285, 5296, 4000),
                          Ti_eV=300, theta_deg=90)

    # non-statistical (e.g. charge-exchange) l populations, relative per sub-level
    cvi_cx = zpb.hydrogen_like("C VI").transition(8, 7, l_population={5: 2.0, 6: 1.5})

``Components`` has ``wavenumber_cm`` [cm⁻¹], ``energy_eV`` [eV], ``wavelength_air_A`` and
``wavelength_vacuum_A`` [Å]. Profiles use air wavelengths by default; pass ``air=False`` for a vacuum grid.

Fitting
-------

.. code-block:: python

    model = zpb.LineModel("He I 5876")                        # or an LSTransition / TransitionSum
    s = model.discrete_spectrum(B=3.0, theta_deg=90)          # wavenumber_cm, strength, delta_m
    I = model.spectrum(wl, B=3.0, theta_deg=90, Ti_eV=5.0)    # broadened, as line_profile

    # hydrogen-like lines in B and a static electric field F [V/m] at any angle to B
    stark = zpb.StarkLineModel("C VI", 8, 7)
    s = stark.discrete_spectrum(B=2.5, F=2e5, field_angle_deg=90, theta_deg=80)

See :doc:`fitting`.

Polarization
------------

.. code-block:: python

    # behind a linear polarizer at 30° from the sky projection of B
    I = model.spectrum(wl, B=3.0, theta_deg=60, Ti_eV=5.0, polarization=zpb.Polarizer(30))
    # Stokes I, Q, V: any polarizer angle psi then transmits (I + Q cos 2 psi) / 2
    I, Q, V = model.stokes_spectrum(wl, B=3.0, theta_deg=60, Ti_eV=5.0)

See :doc:`geometry`.

A line from NIST ASD
--------------------

.. code-block:: python

    entry = zpb.nist_line("He I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3D"))
    tr = zpb.ls_line(entry)

See :doc:`line_data`.
