zeemanpb
========

**Spectral line modeling from Zeeman to Paschen–Back.**

zeemanpb calculates atomic spectral line components and broadened profiles. One
Hamiltonian solver connects zero field, weak-field normal and anomalous Zeeman
splitting, intermediate-field mixing and the Paschen–Back regime, and gives the
wavelength, strength and polarization of every component for

- LS multiplets of many-electron atoms and ions, such as He I (60 multiplets with
  NIST ASD level energies are bundled; add your own or build them from NIST);
- hydrogen-like ions of any element (validated for H I, D I, T I, He II, C VI, Ne X;
  named ``"Ar XVIII"`` or ``"Ar17+"``), including a static electric
  field at any angle to B (:class:`~zeemanpb.StarkLineModel`).

It is built for fast line fitting in magnetic-confinement fusion plasmas: a line
is prepared once and re-evaluated in tens of microseconds per field.

.. code-block:: python

    import numpy as np
    import zeemanpb as zpb

    he = zpb.ls_line("He I 5876")
    components = he.components(B=3.0)                 # Paschen-Back components at 3 T
    wavelength_A = np.linspace(5874.0, 5878.0, 3000)
    intensity = zpb.line_profile(components, wavelength_A, Ti_eV=2.0, theta_deg=90,
                                 instrument_fwhm_A=0.02)

The :download:`theory and user manual (PDF) <../manual.pdf>` covers the same
material in one document; rebuild it with ``python docs/build_manual.py``.

----

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   installation
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: Manual

   physics
   line_data
   geometry
   profiles
   fitting
   limitations

.. toctree::
   :maxdepth: 1
   :caption: Examples and tests

   examples
   testing

.. toctree::
   :maxdepth: 1
   :caption: API reference

   api/index
