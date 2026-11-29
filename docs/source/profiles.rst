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
blocks when it is installed. For C VI 8→7 (994 components, 4000 points):

.. list-table::
   :header-rows: 1

   * - profile
     - split (auto)
     - direct, numexpr
     - direct, numpy
     - per-component scipy Voigt
   * - Gaussian (Ti = 300 eV)
     - 3.9 ms (5.1 ms without numexpr)
     - 13 ms
     - 28 ms
     -
   * - Voigt (Ti = 300 eV, Lorentz FWHM 0.05 Å)
     - 6.1 ms (7.3 ms without numexpr)
     - 31 ms
     - 60 ms
     - 490 ms

Gaussian components more than 12 σ from a block of grid points are skipped, and
exponents far in the tails are clamped at −700 (underflowing exp is 7–17× slower).
