Observation geometry and polarization
=====================================

Viewing angle
-------------

For a line of sight at θ to B the observed strength is the intrinsic strength times

.. math::

   w_\pi = \sin^2\theta \quad (q=0),\qquad
   w_{\sigma^\pm} = \frac{1+\cos^2\theta}{2} \quad (q=\pm1).

``polarization`` selects components: ``"all"`` (angle-weighted π + σ, the default),
``"none"`` (no angular weighting), ``"pi"``, ``"sigma"``, ``"sigma+"``, ``"sigma-"``.
σ⁺ means :math:`\Delta M = M_{\rm upper} - M_{\rm lower} = +1`.

Sky axes
--------

The axes follow the EZSSS theory manual. The line of sight is
:math:`\hat{\mathbf k} = (\cos\phi\sin\theta, \sin\phi\sin\theta, \cos\theta)` with
B along z. The sky plane is spanned by

.. math::

   \hat{\mathbf e}_A = (-\cos\theta\cos\phi,\, -\cos\theta\sin\phi,\, \sin\theta),\qquad
   \hat{\mathbf e}_B = (-\sin\phi,\, \cos\phi,\, 0),

where :math:`\hat{\mathbf e}_A` is the projection of +B on the sky (the reference of
Stokes Q) and :math:`\hat{\mathbf e}_B` is horizontal.

Linear polarizer
----------------

An ideal linear polarizer, ``polarization=zpb.Polarizer(psi)``, transmits
:math:`\hat{\boldsymbol\epsilon} = \cos\psi\,\hat{\mathbf e}_A + \sin\psi\,\hat{\mathbf e}_B`.
With B alone the emission is symmetric about B, so θ and ψ fix the geometry.
Projecting the dipole vectors, :math:`|\hat{\boldsymbol\epsilon}\cdot\mathbf d|^2`,
gives the class weights

.. math::

   w_\pi = \sin^2\theta\cos^2\psi,\qquad
   w_{\sigma^\pm} = \tfrac12\left(\cos^2\theta\cos^2\psi + \sin^2\psi\right),

which replace the unpolarized ones before the convolution; the weights at ψ and
ψ + 90° add up to them. The same object works in :func:`~zeemanpb.line_profile`,
:class:`~zeemanpb.Components`, :class:`~zeemanpb.LineModel` and
:class:`~zeemanpb.StarkLineModel`. With an oblique electric field the sense of
rotation matters: ψ turns from :math:`\hat{\mathbf e}_A` toward :math:`\hat{\mathbf e}_B`
(the ``OBS.POL.ANG`` convention of EZSSS).

Stokes vector
-------------

With Q referred to the projected B (U = 0) and V the positive-minus-negative helicity
intensity,

.. math::

   (I,Q,V)_\pi = \sin^2\theta\,(1,1,0),\qquad
   (I,Q,V)_{\sigma^\pm} = \left(\tfrac{1+\cos^2\theta}{2},\,-\tfrac{\sin^2\theta}{2},\,\pm\cos\theta\right).

A linear polarizer at ψ transmits :math:`(I + Q\cos2\psi)/2`, an ideal circular
analyzer :math:`(I\pm V)/2`. :func:`~zeemanpb.stokes_weights`,
:meth:`~zeemanpb.Components.stokes`, :meth:`~zeemanpb.LineModel.stokes_discrete` and
:meth:`~zeemanpb.LineModel.stokes_spectrum` return them, so one evaluation serves every
polarizer angle.

Example
-------

He I 6678 (:math:`2p\,^1P_1 - 3d\,^1D_2`) has the normal Zeeman triplet, which shows
the weights directly (``examples/example_polarization.py``):

.. code-block:: python

    model = zpb.LineModel("He I 6678")
    I = model.spectrum(wl, B=3.0, theta_deg=60, Ti_eV=1.0)                  # unpolarized
    I_pi = model.spectrum(wl, B=3.0, theta_deg=90, Ti_eV=1.0,
                          polarization=zpb.Polarizer(0))                    # along projected B
    I, Q, V = model.stokes_spectrum(wl, B=3.0, theta_deg=30, Ti_eV=1.0)
    right, left = (I + V) / 2, (I - V) / 2                                  # circular analyzer

.. figure:: ../../examples/output/polarization.png
   :width: 100%

   He I 6678 at 3 T, Ti = 1 eV. Left: the π component fades as :math:`\sin^2\theta` and
   the σ components grow as :math:`(1+\cos^2\theta)/2` toward θ = 0. Middle: at θ = 90° a
   linear polarizer along the projected B (ψ = 0°) passes only π, across it (ψ = 90°) only
   σ; the two add up to the unpolarized profile. Right: at θ = 30° a circular analyzer
   separates σ⁺ and σ⁻, while π (V = 0) is split equally between them.

Spectral coordinates
--------------------

:math:`\lambda_{\rm vac}[\text{Å}] = 10^8/\tilde\nu`. Air wavelengths use the Peck &
Reeder formula of NIST ASD (standard air) strictly inside 2000–20 000 Å and vacuum
outside. A positive ``v_los_kms`` shifts the line to longer wavelengths by
:math:`1 + v_{\rm los}/c`.
