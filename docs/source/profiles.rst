Line profiles
=============

Broadening
----------

Each component is a Voigt function. The Gaussian standard deviation combines Doppler
and instrument widths in quadrature and the Lorentzian half-width is common to the line:

.. math::

   \sigma_i^2 = \left(\frac{\lambda_i}{c}\right)^2 \frac{T_i\,(1\,\mathrm{eV})}{m}
     + \left(\frac{W_{\rm inst}}{2\sqrt{2\ln2}}\right)^2,\qquad
   \gamma = \frac{W_{\rm Lorentz}}{2},

.. math::

   I(\lambda) = \sum_i S_i^{\rm obs}\,[G_{\sigma_i} * L_\gamma](\lambda - \lambda_i).

Profiles are area-normalized: over the full wavelength axis the integral equals the sum
of the observed strengths; ``normalize=True`` rescales the sampled integral to one.

Instrument functions
--------------------

The response of the spectrometer to a monochromatic line, the instrument function K, is
the same for all components, so the observed profile is the plasma profile convolved
once with it:

.. math::

   I_{\rm obs}(\lambda) = \int I(\lambda - d)\,K(d)\,\mathrm{d}d,\qquad
   \int K(d)\,\mathrm{d}d = 1 .

``instrument_fwhm_A`` is a Gaussian K. Other shapes (:mod:`zeemanpb.instrument`) are
passed as ``instrument=`` to :func:`~zeemanpb.line_profile`,
:meth:`~zeemanpb.LineModel.spectrum`, :meth:`~zeemanpb.LineModel.stokes_spectrum` and
:meth:`~zeemanpb.StarkLineModel.spectrum`:

.. code-block:: python

    zpb.GaussianInstrument(fwhm_A=0.12, offset_A=0.0)
    zpb.GaussianSum(offsets_A=[0.0, 0.25], fwhm_A=[0.08, 0.10], weights=[1.0, 0.15])  # a ghost
    zpb.VoigtInstrument(gauss_fwhm_A=0.05, lorentz_fwhm_A=0.02)
    zpb.TrapezoidInstrument(top_A=0.06, base_A=0.16)   # top = base: rectangle; top = 0: triangle
    zpb.MeasuredInstrument(offset_A, values, center="centroid")   # or "peak", or a wavelength

    I = he.spectrum(wl, B=3.0, Ti_eV=0.5, instrument=inst)     # inst: one of the above

.. figure:: ../../examples/output/instrument.png
   :width: 100%

   Instrument functions (top) and He I 5876 at 3 T and Ti = 0.5 eV without them and
   convolved with each (bottom); the areas are equal. The measured function is
   synthetic: an asymmetric peak sampled every 0.01 Å with 1 % noise
   (``examples/example_instrument.py``).

- A sum of Gaussians describes shoulders, ghosts and asymmetric peaks; a rectangle a
  wide slit; a triangle equal entrance and exit slits.
- A measured function is linear between its samples and zero outside them. Its zero
  offset is the centroid of the samples, the highest sample or a given wavelength (e.g.
  the known wavelength of the calibration line). That zero is the wavelength reference
  of the fitted line, so it matters for shifts and velocities.
- A measured function is used as given: subtract the background and cut or taper noisy
  wings before. It also contains the width of the calibration line; when that width is
  not negligible, fit a ``GaussianSum`` or ``VoigtInstrument`` to the measurement with
  the line width included, rather than deconvolving it.
- ``instrument_fwhm_A`` and ``instrument=`` may be combined.

A single Gaussian and a Voigt add to :math:`\sigma_i` and :math:`\gamma`, so they keep
every evaluation path at no cost. The other shapes are applied in the split evaluation,
which multiplies the Fourier transform of the plasma profile by the exact transform of
the kernel, :math:`\hat K(\omega) = \int K(d)\,e^{-i\omega d}\,\mathrm{d}d`:

- sum of Gaussians: :math:`\hat K = \sum_j w_j \exp(-\sigma_j^2\omega^2/2 - i\omega\delta_j)`;
- trapezoid, a rectangle of width :math:`a = (W_{\rm base} + W_{\rm top})/2` convolved with
  one of width :math:`b = (W_{\rm base} - W_{\rm top})/2`:
  :math:`\hat K = \mathrm{sinc}(\omega a/2)\,\mathrm{sinc}(\omega b/2)`, with
  :math:`\mathrm{sinc}\,x = \sin x / x`;
- measured: the integral over each linear segment in closed form; for equally spaced
  samples the segments are summed as a polynomial in :math:`e^{-i\omega\Delta}`.

The fine grid resolves the narrowest Gaussian of the plasma profile, so the sampled
profile is band-limited and the product is the exact convolution, also for kernels with
steps or corners. The transform is cached for the last frequency grid, so a fit on a
fixed wavelength grid calculates it once. These shapes therefore need a uniform grid and
a Doppler or Gaussian width. Without any width the components are lines and the profile
is :math:`\sum_i S_i^{\rm obs} K(\lambda - \lambda_i)`, on any grid.

Methods
-------

``method="direct"`` sums Gaussian or Lorentzian kernels directly. For Voigt profiles on
uniform grids it convolves the Gaussian sum with the common Lorentzian by FFT; with
``use_fft=False``, or a grid that is too large or not uniform, it evaluates the Voigt
function per component.

``method="split"`` uses that a Gaussian convolved with a Gaussian is a Gaussian. The
components are sorted by width and grouped; in group g each variance is split into a
common part and a narrow remainder,

.. math::

   \sigma_i^2 = \sigma_{r,g}^2 + \sigma_{s,i}^2,\qquad
   I(\lambda) = \Bigl[\sum_g G_{\sigma_{r,g}} * \sum_{i\in g} S_i^{\rm obs}\,
   G_{\sigma_{s,i}}(\cdot-\lambda_i)\Bigr] * L_\gamma .

The narrow Gaussians are spread on a fine grid aligned with the output points (step at
most :math:`\sigma_{\min}/4` and :math:`\gamma/4`) and cut at :math:`9\sigma_{s,i}`.
Each group is transformed once and multiplied by the analytic transform of
:math:`G_{\sigma_{r,g}}`; the groups are summed in Fourier space, multiplied by the
transform of the sampled Lorentzian and transformed back once. The reordering is exact:
the profile agrees with the direct sum to about :math:`10^{-11}` of the peak.

The default ``method="auto"`` uses the split path for every Voigt profile and for
Gaussian profiles with at least :math:`2^{17}` grid points × components. Non-uniform
grids, ``use_fft=False``, pure Lorentzian profiles and fine grids beyond the FFT size
limit use the direct path.

Speed
-----

:func:`~zeemanpb.line_profile` uses numexpr (multithreaded exponentials) for large
blocks when it is installed.

Gaussian components more than 12 σ from a block of grid points are skipped, and
exponents far in the tails are clamped at −700, where exp would underflow.
