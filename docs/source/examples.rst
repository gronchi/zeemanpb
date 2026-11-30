Examples
========

The scripts are in ``examples/`` and write their figures to ``examples/output/``. They
need the ``plot`` extra; run them from the repository root, e.g.
``python examples/example_HeI_CVI.py``.

Quick start
-----------

``example_usage.py``: the first example of the README, He I 5876 at 3 T and C VI 8→7
at 2.5 T.

.. figure:: ../../examples/output/usage.png
   :width: 90%

   Profiles, with the π, σ⁺ and σ⁻ components of C VI.

He I and C VI in high fields
----------------------------

``example_HeI_CVI.py``: He I 5876 from 0.1 to 8 T, and C VI 8→7 at 2.5 T viewed
perpendicular to B for several ion temperatures.

.. figure:: ../../examples/output/HeI5876_vs_B.png
   :width: 90%

   He I 5876 (:math:`2\,^3P \to 3\,^3D`) components from 0.1 to 8 T; the field changes the
   eigenstates as well as the splitting.

.. figure:: ../../examples/output/CVI_8-7_2p5T.png
   :width: 90%

   C VI 8→7 at 2.5 T: increasing Doppler width blends the fine and magnetic structure.

He I 6678 at 12.5 T
-------------------

``example_HeI6678_12p5T.py``: He I 6678 (:math:`2p\,^1P_1 - 3d\,^1D_2`) at 12.5 T,
θ = 90°, Ti = 0.2, 1 and 5 eV.

.. figure:: ../../examples/output/HeI6678_12p5T.png
   :width: 90%

D and T Balmer α
----------------

``example_DT_Balmer_alpha.py``: deuterium and tritium Balmer α at 12.5 T and 0 T; the
isotope shift comes from the reduced-mass Rydberg constant.

.. figure:: ../../examples/output/DT_Balmer_alpha_12p5T.png
   :width: 90%

Resolution requirements
-----------------------

``resolution_requirements.py``: the largest Gaussian instrument FWHM that still resolves
selected features (a 20 % dip between them) as a function of Ti.

.. figure:: ../../examples/output/resolution_vs_Ti.png
   :width: 90%
