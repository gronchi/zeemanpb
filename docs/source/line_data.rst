Line data
=========

The bundled multiplets
----------------------

``zeemanpb/data/ls_lines.json`` holds 60 LS multiplets (:func:`~zeemanpb.list_lines`).
Their level energies are those of NIST ASD (each entry's ``"source"``). :math:`g_J` is
given only where it is measured:

- the C I ground term and C I 2p3s :math:`^1P_1` (NIST);
- the jK-coupled Kr I and Ne I levels, which NIST does not list and the LS formula
  cannot produce.

Other levels use the exact LS value (:math:`g_s = 2.00232`, :math:`g_L = 1-m_e/M`).
The Kr I and Ne I levels are treated as isolated levels with their measured g: field
mixing with the other levels of their configuration (≥ 650 cm⁻¹ away) is neglected,
which shifts components by at most 0.1 mÅ (Kr I 1165, 1236) to 8 mÅ (Kr I 7685) at
5 T, scaling as :math:`B^2` (each entry's ``note``).

The entry format
----------------

The same format serves the package file, your own files and a dict passed directly:

.. code-block:: python

    line = {
        "name": "He I 7065 test",                # unique name
        "transition": "1s 2p 3P - 1s 3s 3S",     # optional, free text
        "mass_amu": 4.0026,                          # emitter mass [u]
        "wavelength_A": 7065.2511,                 # optional reference wavelength [Å]
        "spin": 1,                               # total spin S
        "L_parent": 0,                           # parent (core) orbital momentum
        "upper": {"l": 0, "L": 0,                # radiating electron l, term L
                  "levels": [{"J": 1, "energy_cm": 183236.8906}]},     # energy [cm⁻¹]
        "lower": {"l": 1, "L": 1,
                  "levels": [{"J": 0, "energy_cm": 169087.93412},
                             {"J": 1, "energy_cm": 169086.946208, "g": 1.5},   # g optional
                             {"J": 2, "energy_cm": 169086.869782}]},
        "source": "NIST ASD",                    # optional
    }
    tr = zpb.ls_line(line)

    zpb.save_lines([line], "my_lines.json")
    mine = zpb.load_lines("my_lines.json")
    tr = zpb.ls_line("He I 7065 test", lines=mine)
    all_lines = zpb.load_lines() + mine

Every entry is validated when it is loaded or passed in: a misspelled or missing key, a
J that L and S do not allow, a repeated J, an l that does not change by 1, or an L that
the parent and l cannot form raise an error naming the line.

From NIST ASD
-------------

:func:`~zeemanpb.nist_line` builds an entry from the NIST ASD energy levels of one
spectrum, with the configurations and terms as NIST writes them:

.. code-block:: python

    entry = zpb.nist_line("He I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3D"))
    tr = zpb.ls_line(entry)

    levels = zpb.read_nist_levels("He_I_levels.csv")   # a CSV saved from the NIST form
    entry = zpb.nist_line("He I", ("1s.2p", "3P*"), ("1s.3d", "3D"), levels=levels)

- S and L come from the term symbol; terms not in LS notation (jK coupling) are refused;
- :math:`g_J` comes from NIST where it is listed;
- the mass is the standard atomic weight (pass ``mass_amu=`` for an isotope);
- the radiating electron's l and the parent L are inferred when one electron changes
  subshell and the core is closed, has one electron or one hole, or names its parent
  (e.g. ``(4S*)``); otherwise pass ``l=(l_lower, l_upper)`` and ``L_parent``.

The table is downloaded once per spectrum and cached in ``~/.cache/zeemanpb`` (or
``ZEEMANPB_CACHE``); nothing is downloaded unless these functions are called.
