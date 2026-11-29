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
rotation matters: ψ turns from :math:`\hat{\mathbf e}_A` towards :math:`\hat{\mathbf e}_B`
(the ``OBS.POL.ANG`` convention of EZSSS).

Stokes vector
-------------

With Q referred to the projected B (U = 0) and V the positive-minus-negative helicity
intensity,

.. math::

   (I,Q,V)_\pi = \sin^2\theta\,(1,1,0),\qquad
   (I,Q,V)_{\sigma^\pm} = \left(\tfrac{1+\cos^2\theta}{2},\,-\tfrac{\sin^2\theta}{2},\,\pm\cos\theta\right).

A linear polarizer at ψ transmits :math:`(I + Q\cos2\psi)/2`, an ideal circular
analyser :math:`(I\pm V)/2`. :func:`~zeemanpb.stokes_weights`,
:meth:`~zeemanpb.Components.stokes`, :meth:`~zeemanpb.LineModel.stokes_discrete` and
:meth:`~zeemanpb.LineModel.stokes_spectrum` return them, so one evaluation serves every
polarizer angle.

Spectral coordinates
--------------------

:math:`\lambda_{\rm vac}[\text{Å}] = 10^8/\tilde\nu`. Air wavelengths use the Peck &
Reeder formula of NIST ASD (standard air) strictly inside 2000–20 000 Å and vacuum
outside. A positive ``v_los_kms`` shifts the line to longer wavelengths by
:math:`1 + v_{\rm los}/c`.
