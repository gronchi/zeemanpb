Limitations
===========

- The Hamiltonian includes the magnetic interaction linear in B, diagonalized together
  with fine structure across the Zeeman and Paschen–Back regimes. The quadratic
  (diamagnetic) term and its l-mixing are omitted; hydrogen-like calculations check a
  field limit by default.
- The Stark effect is available only for hydrogen-like lines and only for a static
  field (:class:`~zeemanpb.StarkLineModel`); there is no microfield distribution or
  Stark broadening.
- Intensities are line strengths, assuming statistically populated upper sub-levels
  (except with ``l_population``). The :math:`\nu^3` factor across a line is neglected.
- The bundled line data give level energies but no singlet–triplet mixing amplitudes;
  custom :class:`~zeemanpb.LSManifold` objects can include them.
- The jK-coupled Kr I and Ne I levels are treated as isolated levels with measured
  :math:`g_J` (see :doc:`line_data`).
- No hyperfine structure.
- Each profile evaluates one field and one line-of-sight velocity; a chord with varying
  field, flow or emissivity needs a weighted sum of local profiles. The optically thin
  model omits absorption and radiative transfer.
- Ideal polarizers only: no finite extinction, retarders, partially polarizing optics
  or magneto-optical effects; :class:`~zeemanpb.StarkLineModel` has no Stokes output.

``docs/missing_physics.md`` lists each missing effect with the conditions where it
matters, its size in magnetic-confinement fusion plasmas, the work to add it and its
estimated speed cost.

ADAS603/xPaschen, the historical reference of the project, differs where the C code
approximates: zeemanpb uses the exact factor :math:`g_s - g_L` for the coupling of the J
levels of a term (the C code uses 1, a shift of up to about 3 mÅ at intermediate
fields) and exact LS :math:`g_J` values.
