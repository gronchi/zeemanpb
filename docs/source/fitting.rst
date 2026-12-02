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

Analytic derivatives
--------------------

:meth:`LineModel.spectrum_and_jacobian <zeemanpb.LineModel.spectrum_and_jacobian>` returns
the profile and its exact derivatives with respect to the parameters in ``wrt``, from
:data:`~zeemanpb.broadening.JACOBIAN_PARAMETERS`: ``Ti_eV``, ``v_los_kms``, ``theta_deg``,
``polarizer_angle_deg``, ``instrument_fwhm_A`` and ``lorentz_fwhm_A``.
:func:`~zeemanpb.line_profile_jacobian` does the same for any components, and
:meth:`StarkLineModel.spectrum_and_jacobian <zeemanpb.StarkLineModel.spectrum_and_jacobian>`
covers the profile parameters of hydrogen-like lines in B and F.

With :math:`I = \sum_i w_i V_i(\lambda - \lambda_i)`, each parameter changes the weights
:math:`w_i` (θ, the polarizer angle), the centers :math:`\lambda_i` (the velocity) or the
Gaussian variances :math:`\sigma_i^2` (Ti, the velocity, the instrument width), with

.. math::

   \frac{\partial V}{\partial \sigma^2} = \frac12\,\frac{\partial^2 V}{\partial\lambda^2},

or the Lorentzian width. The derivative rows reuse the profile's own evaluation. On the
split FFT path a wavelength derivative is a factor :math:`i\omega`, and small Gaussian
problems are summed directly, as in :func:`~zeemanpb.line_profile`. One call therefore costs
less than a finite-difference step for each parameter, and the optimizer usually needs
fewer evaluations. The derivative with respect to B is not analytic yet; take it by a
central difference:

.. code-block:: python

    WRT = ("theta_deg", "Ti_eV", "v_los_kms")

    def jacobian(p):                     # columns in the order of p
        B, theta, Ti, v, area, background = p
        opts = dict(theta_deg=theta, Ti_eV=Ti, v_los_kms=v, instrument_fwhm_A=0.2)
        I, J = model.spectrum_and_jacobian(wl, B=B, wrt=WRT, **opts)   # J[:, k] = dI/d WRT[k]
        h = 1e-4 * B
        dB = (model.spectrum(wl, B=B + h, **opts) - model.spectrum(wl, B=B - h, **opts)) / (2 * h)
        return np.column_stack([area * dB, area * J, I, np.ones_like(I)])

    fit = least_squares(residual, x0, jac=jacobian, bounds=bounds)

Two properties of the model matter for any fit:

* The instrument width must be known. Doppler and instrument Gaussians add in quadrature,
  so the spectrum fixes only their combined width, not Ti.
* Bound θ to 0–90°. θ and 180° − θ give the same spectrum.

Example: a synthetic C III 4647 spectrum
----------------------------------------

``examples/example_fit_CIII4647.py`` makes a C III 4647 spectrum at B = 2.24 T,
θ = 70°, Ti = 17 eV and v = 2 km/s. The spectrum uses a known 0.2 Å Gaussian instrument
function, 0.12 Å pixels and a background, with read and shot noise drawn with a fixed
seed. The script fits B, θ, Ti, v, the area and the background three ways:

* with finite differences;
* with the analytic Jacobian;
* when JAX is installed, with the same Gaussian sum written in JAX (``jax.jit``,
  derivatives by ``jax.jacfwd``).

The components still come from zeemanpb at each B. All three fits reach the same
parameters, within their errors of the true values, and the script prints the time of
each.

.. figure:: ../../examples/output/fit_CIII4647.png
   :width: 90%

   Synthetic data (±1σ), the fit, the components at the fitted field and angle, and the
   residuals in units of σ.

JAX pays off for small problems like this one, with few components on a short grid,
because a compiled call has little overhead. Its direct sum grows as components ×
pixels, so for many components (C VI 8→7 has about a thousand) the split FFT of zeemanpb
is faster.
