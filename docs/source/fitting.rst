Repeated evaluation for fitting
===============================

:class:`~zeemanpb.LineModel` and :class:`~zeemanpb.StarkLineModel` prepare a line once
and then evaluate its profile quickly at each new set of parameters. The components keep
a fixed length and order at every field, with zero-strength components kept, which keeps
fit residuals and Jacobians smooth. The last field's solution is cached, so changing
only the viewing angle, the polarization or the profile parameters costs no new
diagonalization; the angular weights are cached per geometry.

.. code-block:: python

    from scipy.optimize import least_squares

    model = zpb.LineModel("He I 5876")                        # or an LSTransition / TransitionSum

    def residual(p):                     # data: measured spectrum on wl
        B, Ti, area, background = p
        return area * model.spectrum(wl, B=B, theta_deg=90, Ti_eV=Ti) + background - data

    fit = least_squares(residual, x0=[3.0, 5.0, 1.0, 0.0])

    stark = zpb.StarkLineModel("C VI", 8, 7)
    I = stark.spectrum(wl, B=2.5, F=2e5, field_angle_deg=90, theta_deg=80, Ti_eV=300)

To inspect the components the fit uses, ``discrete_spectrum`` gives them unbroadened, with
the viewing geometry applied and in the same order, as a :class:`~zeemanpb.DiscreteSpectrum`
(``wavenumber_cm``, observed ``strength``, ``delta_m``).

:class:`~zeemanpb.StarkLineModel` diagonalizes the full n shell (:math:`2n^2` states);
its components have no single ΔM (``delta_m`` is ``None``). Its polarization is
unpolarized (``"all"``), unweighted (``"none"``) or a linear polarizer.

Reuse the same object when scanning the field: a new object builds its basis, dipole
matrices and component list once.
