Repeated evaluation for fitting
===============================

:class:`~zeemanpb.LineModel` and :class:`~zeemanpb.StarkLineModel` prepare a line once
and then evaluate it quickly at each new set of parameters. They return a
:class:`~zeemanpb.DiscreteSpectrum` (``wavenumber_cm``, observed ``strength``, ``delta_m``) of
fixed length and order at every field, with zero-strength components kept, which keeps
fit residuals and Jacobians smooth. The last field's solution is cached, so changing
only the viewing angle, the polarization or the profile parameters costs no new
diagonalization; the angular weights are cached per geometry.

.. code-block:: python

    model = zpb.LineModel("He I 5876")                        # or an LSTransition / TransitionSum
    s = model.discrete_spectrum(B=3.0, theta_deg=90)
    I = model.spectrum(wl, B=3.0, theta_deg=90, Ti_eV=5.0)

    stark = zpb.StarkLineModel("C VI", 8, 7)
    s = stark.discrete_spectrum(B=2.5, F=2e5, field_angle_deg=90, theta_deg=80)
    I = stark.spectrum(wl, B=2.5, F=2e5, field_angle_deg=90, theta_deg=80, Ti_eV=300)

:class:`~zeemanpb.StarkLineModel` diagonalizes the full n shell (:math:`2n^2` states);
its components have no single ΔM (``delta_m`` is ``None``). Its polarization is
unpolarized (``"all"``), unweighted (``"none"``) or a linear polarizer.

Reuse the same object when scanning the field: a new object builds its basis, dipole
matrices and component list once.
