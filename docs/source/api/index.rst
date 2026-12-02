API reference
=============

.. toctree::
   :maxdepth: 1

   radiator
   multiplets
   line_data
   nist
   hydrogen_like
   line_model
   stark
   spectrum
   broadening
   instrument
   angular
   elements
   constants

The top-level package ``zeemanpb`` re-exports the main names of these modules.

Main names
----------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Name
     - Purpose
   * - ``ls_line(name or dict)``, ``list_lines()``, ``find_line(name)``
     - LS multiplets from the line data or a dict
   * - ``load_lines(path)``, ``save_lines(lines, path)``, ``validate_line(entry)``
     - JSON line files
   * - ``nist_line(spectrum, lower, upper)``, ``read_nist_levels(csv)``
     - line entries from NIST ASD levels
   * - ``hydrogen_like(ion).transition(n_upper, n_lower)``
     - hydrogen-like lines (``TransitionSum``)
   * - ``LSTransition.components(B)`` → ``Components``
     - component wavenumbers, strengths, ``delta_m``, M values, labels
   * - ``Components.weighted(theta_deg, polarization)``
     - angle- and polarization-weighted strengths
   * - ``Components.discrete_spectrum(theta_deg, polarization)`` → ``DiscreteSpectrum``
     - observed discrete spectrum
   * - ``Components.wavelength_air_A``, ``.wavelength_vacuum_A``
     - component wavelengths [Å]
   * - ``line_profile(components, wavelength_A, Ti_eV, ...)``
     - broadened spectrum
   * - ``GaussianInstrument``, ``GaussianSum``, ``VoigtInstrument``, ``TrapezoidInstrument``, ``MeasuredInstrument``
     - instrument functions, passed as ``instrument=``
   * - ``line_profile_jacobian(components, wavelength_A, wrt, ...)``
     - profile and its derivatives (``JACOBIAN_PARAMETERS``)
   * - ``LineModel(line)``
     - repeated evaluation for fitting (B, angle, polarization, profile); ``spectrum_and_jacobian``
   * - ``StarkLineModel(ion, n_upper, n_lower)``
     - hydrogen-like lines in B and a static electric field
   * - ``Polarizer(angle_deg)``, ``stokes_weights``, ``stokes_profile``
     - linear polarizer; Stokes I, Q, V
   * - ``LSTerm``, ``LSManifold``, ``LSTransition``, ``TransitionSum``
     - build your own level groups and lines
   * - ``LSManifold.eigenstates(B)``
     - energies, eigenvectors, M values, labels
   * - ``parse_spectrum(name)``
     - spectrum names: ``"C VI"`` or ``"C5+"``
   * - ``vacuum_to_air``, ``polarization_weight``
     - air wavelengths; π/σ angular weights
   * - ``wigner3j``, ``wigner6j``, ``clebsch_gordan``, ``m_values``
     - exact angular-momentum algebra

Package layout
--------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Module
     - Content
   * - ``radiator.py``
     - the radiator: ``LSTerm``, ``LSManifold``, ``Eigenstates``, ``LSTransition``, ``TransitionSum`` (Hamiltonian, dipole matrix)
   * - ``_engine.py``
     - private block engine shared by all routes: M blocks of all manifolds diagonalized in one call
   * - ``spectrum.py``
     - results: ``Components``, ``DiscreteSpectrum``, ``Polarizer``, ``polarization_weight``, ``vacuum_to_air``
   * - ``line_model.py``
     - ``LineModel``: repeated evaluation for fitting
   * - ``stark.py``
     - ``StarkLineModel``: hydrogen-like n shells in magnetic and electric fields
   * - ``broadening.py``
     - ``line_profile``, ``doppler_sigma``: Doppler, instrument and Lorentzian broadening; ``line_profile_jacobian``
   * - ``instrument.py``
     - instrument functions: ``GaussianSum``, ``VoigtInstrument``, ``TrapezoidInstrument``, ``MeasuredInstrument``
   * - ``multiplets.py``
     - LS multiplets: ``list_lines``, ``find_line``, ``ls_line``, ``ls_reduced_element``
   * - ``line_data.py``
     - JSON line files: ``load_lines``, ``save_lines``, ``validate_line``; the entry format
   * - ``data/ls_lines.json``
     - the LS multiplets (level energies, J, g_J, masses)
   * - ``nist.py``
     - NIST ASD level tables: ``read_nist_levels``, ``nist_levels``, ``nist_line``
   * - ``hydrogen_like.py``
     - hydrogen-like ions: Dirac + Lamb energies, radial integrals, ``hydrogen_like(ion)``
   * - ``elements.py``
     - element symbols, standard atomic weights, ``parse_spectrum``
   * - ``angular.py``
     - Wigner symbols and Clebsch–Gordan coefficients
   * - ``constants.py``
     - physical constants from ``scipy.constants``
   * - ``plotting.py``
     - optional matplotlib helpers
