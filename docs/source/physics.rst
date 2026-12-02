Physics and numerical formulation
=================================

Magnetic Hamiltonian
--------------------

For each upper and lower level group (a *manifold* of LS terms with fine-structure
levels J and zero-field energies :math:`E_J`), the Hamiltonian in a field B is

.. math::

   H = H_0 + \mu_B B\,(g_L L_z + g_s S_z)
     = H_0 + \mu_B B\left[g_J M \;+\; (g_s - g_L)\,\langle J M|S_z|J{\pm}1\, M\rangle\right],

with :math:`g_L = 1 - m_e/M_{\rm atom}` and :math:`g_s` from ``scipy.constants``.
Since :math:`L_z + S_z = J_z` is diagonal, the coupling between the J levels of a
term is exactly :math:`(g_s-g_L)\langle J M|S_z|J' M\rangle` at any field. M is
conserved, so H is block-diagonal in M and each block is diagonalized numerically.
This covers any number of J levels and several coupled terms:

- **weak field**: the eigenvectors keep their zero-field J character and the
  component shifts are :math:`(g_u M_u - g_l M_l)\mu_B B` (anomalous Zeeman effect;
  a singlet line gives the normal triplet);
- **intermediate field**: comparable magnetic and fine-structure scales mix the J
  states of the same M and transfer strength between branches;
- **Paschen–Back limit**: the states approach the uncoupled
  :math:`|L M_L, S M_S\rangle` basis.

The solver always diagonalizes the full Hamiltonian, and these limits describe what its
solution reduces to.

A tabulated (measured) :math:`g_J` replaces the calculated diagonal factor where the
line data give one (``use_tabulated_g=True``, the default).

Component positions and strengths
---------------------------------

With :math:`U_u`, :math:`U_l` the dressed eigenvectors and :math:`D_q` the electric
dipole matrix in the original basis,

.. math::

   \tilde\nu_{ul} = \mathcal E_u - \mathcal E_l,\qquad
   S_{ul} = \left|\left(U_u^\dagger D_q U_l\right)_{ul}\right|^2,\qquad
   q = M_u - M_l .

For one active electron in an LS multiplet the reduced orbital factor is

.. math::

   |\langle L_u\|d\|L_l\rangle|^2 = \max(l_u,l_l)\,(2L_u+1)(2L_l+1)
   \begin{Bmatrix} l_u & l_l & 1\\ L_l & L_u & L_{\rm parent}\end{Bmatrix}^2 R_{ul}^2 .

The phases of the Zeeman and dipole operators come from one Clebsch–Gordan
(Condon–Shortley) convention. Strengths are line strengths, suitable for relative
profiles with statistically populated upper sub-levels.

Coupled terms
-------------

A :class:`~zeemanpb.LSManifold` can hold several terms of one configuration, with an
optional zero-field intermediate-coupling admixture ``(term_a, term_b, J, amplitude)``.
Field-induced singlet–triplet mixing and intercombination components then appear,
as near the He I :math:`3\,^1D_2/3\,^3D_2` anticrossing:

.. code-block:: python

    from zeemanpb.constants import ELECTRON_MASS_U
    g_L = 1 - ELECTRON_MASS_U / 4.0026
    up = zpb.LSManifold([zpb.LSTerm("3d 1D", 2, 0, {2: 186105.06984}),
                       zpb.LSTerm("3d 3D", 2, 1, {1: 186101.69622, 2: 186101.65204, 3: 186101.6495})],
                      mixing=[(0, 1, 2, alpha)], g_L=g_L)      # alpha from atomic structure
    lo = zpb.LSManifold([zpb.LSTerm("2p 1P", 1, 0, {1: 171135.0}),
                       zpb.LSTerm("2p 3P", 1, 1, {0: 169087.93412, 1: 169086.946208, 2: 169086.869782})],
                      g_L=g_L)
    r = zpb.ls_reduced_element(2, 1, 2, 1, 0)
    tr = zpb.LSTransition(up, lo, {(0, 0): r, (1, 1): r}, "He I 3d-2p", 4.0026)

No default admixture is supplied; after changing ``mixing`` call ``tr.reset()``.

Hydrogen-like ions
------------------

Each (n l) term is a :math:`j = l \pm \tfrac12` doublet; the field does not couple
different l, so a line is the sum of its :math:`l \to l'` multiplets. The ingredients:

- Dirac energies with the reduced-mass Rydberg constant, plus the Lamb shift from
  Bethe-logarithm fits;
- radial integrals from Gordon's closed form (Ann. Phys. 394, 1031, 1929), with exact rational polynomials
  before the final square root;
- the validity limit :math:`|B| \le Z^2\cdot 5\cdot 10^4/n^4` T (quadratic Zeeman effect
  neglected), checked by default.

Ions are named in spectroscopic notation (``"Ar XVIII"``, as NIST ASD) or by charge
(``"Ar17+"``, ``"Ar 17+"``); :func:`~zeemanpb.parse_spectrum` reads both.
:func:`~zeemanpb.hydrogen_like` builds any hydrogen-like ion: H I, D I, T I, He II, C VI
and Ne X carry the n ranges validated against reference data, other ions are not
range-checked. The mass is the nuclear mass for H, D and T and the standard atomic weight
otherwise (``mass_amu=`` for an isotope).

Above Z = 10 a warning is issued: the Lamb shift is a Bethe-logarithm fit, and finite
nuclear size, higher-order QED and bound-electron g corrections (relative size about
:math:`(Z\alpha)^2/n^2`) are not included. Against the NIST Ritz wavelengths, Lyman α is
short by 0.15 mÅ for C VI (:math:`4\cdot10^{-6}`), 0.38 mÅ for Ar XVIII
(:math:`1\cdot10^{-4}`) and 0.50 mÅ for Fe XXVI (:math:`3\cdot10^{-4}`, 2 eV), mostly from
the underestimated 1s Lamb shift.

Static electric field
---------------------

:class:`~zeemanpb.StarkLineModel` puts the electric field F in the xz plane at an
angle α to B and adds, within each upper and lower n shell (:math:`2n^2` states),

.. math::

   \mathcal H_E = \frac{eF}{hc}\,(x\sin\alpha + z\cos\alpha)

in wavenumber units. The field couples different l and mixes M when the fields are
oblique, so its components have no single ΔM.

Engine
------

A new transition builds its basis, dipole matrices and component list once. At each
field the M blocks of all its manifolds are centered on their mean energy, padded into
one stack and diagonalized in a single call: a closed form for 2×2 blocks (every
hydrogen-like line), one batched ``eigh`` otherwise.
