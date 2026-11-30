Tests
=====

``python -m pytest`` (from the repository root) runs the physics checks in ``tests/``:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - File
     - Checks
   * - ``test_ls_lines.py``
     - component counts and sum rules (total strength conserved, π : σ⁺ : σ⁻ = 1 : 1 : 1);
       weak-field anomalous Zeeman shifts, the singlet normal triplet, the Paschen–Back
       limit; coupled terms
   * - ``test_line_data.py``
     - the JSON file, dict input, save/load round trip, validation errors; measured g of
       the jK levels (g-sum rule)
   * - ``test_hydrogen_like.py``
     - radial integrals, field limit, l populations
   * - ``test_dense_reference.py``
     - the block engine against an independent dense diagonalization
   * - ``test_line_model.py``
     - ``LineModel`` against ``components``; the closed-form 2×2 solver
   * - ``test_stark.py``
     - ``StarkLineModel``: F = 0 equals ``LineModel``, linear Stark limit, field-direction
       invariance, polarizers, cache
   * - ``test_broadening.py``
     - profile area and polarization; FFT Voigt and numexpr paths against
       ``scipy.special.voigt_profile``
   * - ``test_split.py``
     - ``method="split"`` against the direct sum and scipy's Voigt over lines, profiles,
       grids, width groups and fallbacks, to :math:`5\cdot10^{-11}` of the peak
   * - ``test_spectrum.py``
     - air wavelengths (NIST example, vacuum cut-offs)
   * - ``test_nist.py``
     - ``nist_line`` from saved NIST extracts (``tests/data``): He I 5876 equals the
       catalog, NIST g, parent inference, errors; the download test runs with
       ``ZEEMANPB_NETWORK_TESTS=1``
   * - ``test_elements.py``
     - spectrum names in both notations, hydrogen-like ions of any element, masses, the
       high-Z warning, Lyman α against NIST
   * - ``test_polarizer.py``
     - ``Polarizer``: crossed polarizers add to the unpolarized spectrum and equal
       (I + Q cos 2ψ)/2; limits of I, Q, V; agreement with the dipole vectors of
       ``StarkLineModel`` at F = 0
   * - ``test_angular.py``
     - Wigner symbols against reference values; both backends
