"""Independent reference: the engine (M blocks, padding, closed-form 2x2) against a plain dense solver.

The reference diagonalizes each manifold's full Hamiltonian H0 + mu_B B Z with
numpy.linalg.eigh (no M blocks, no padding, no closed form) and forms all
amplitudes with full matrix products. Exact or accidental degeneracies between
different M blocks may mix states in the dense solution, so the comparison is
made per (energy, polarization) bin, which is invariant under such rotations.
"""

import numpy as np
import pytest

import zeemanpb as zpb
from zeemanpb.constants import BOHR_MAGNETON_CM


def _dense(tr, B):
    """(wavenumber, strength, q) of every upper x lower eigenstate pair and q = -1, 0, +1."""
    E, V, Mb = [], [], []
    for man in (tr.upper, tr.lower):
        man._build_basis()
        ref = np.mean(np.diag(man._h0))           # centered: absolute energies (~1e5 cm^-1) would cost digits
        w, v = np.linalg.eigh(man._h0 - ref * np.eye(len(man._h0)) + BOHR_MAGNETON_CM * B * man._zeeman)
        E.append(w + ref)
        V.append(v)
        Mb.append(np.array([float(M) for _, _, M in man._coupled]))
    D = tr._dipole_matrix()
    k, s, q = [], [], []
    for dq in (-1, 0, 1):
        Dq = np.where(np.isclose(Mb[0][:, None] - Mb[1][None, :], dq), D, 0.0)   # the q part of D
        amp = V[0].T @ Dq @ V[1]
        k.append((E[0][:, None] - E[1][None, :]).ravel())
        s.append((amp * amp).ravel())
        q.append(np.full(amp.size, dq))
    return np.concatenate(k), np.concatenate(s), np.concatenate(q)


def _bins(k, s, q, centers, tol=1e-7):
    return np.array([[s[(q == dq) & (np.abs(k - c) < tol)].sum() for c in centers] for dq in (-1, 0, 1)])


def _parts(line):
    return line.parts if isinstance(line, zpb.TransitionSum) else [line]


LINES = [lambda: zpb.ls_line("C III 4647"), lambda: zpb.ls_line("He I 5876"), lambda: zpb.ls_line("He I 4471"),
         lambda: zpb.hydrogen_like("D I").transition(3, 2), lambda: zpb.hydrogen_like("C VI").transition(8, 7)]


@pytest.mark.parametrize("make", LINES)
@pytest.mark.parametrize("B", [0.0, 0.37, 2.1, 6.0])
def test_engine_matches_dense_solver(make, B):
    line = make()
    if isinstance(line, zpb.TransitionSum):
        line.field_limit = None
    c = line.components(B, keep_zero=True)
    ref = [_dense(p, B) for p in _parts(line)]
    k_ref = np.concatenate([r[0] for r in ref])
    s_ref = np.concatenate([r[1] for r in ref])
    q_ref = np.concatenate([r[2] for r in ref])
    centers = np.unique(np.round(k_ref[s_ref > 1e-14], 6))
    got = _bins(c.wavenumber_cm, c.strength, c.delta_m, centers)
    want = _bins(k_ref, s_ref, q_ref, centers)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12 * want.max())
    assert c.strength.sum() == pytest.approx(s_ref.sum(), rel=1e-12)          # nothing lost or added


@pytest.mark.parametrize("make", LINES[:3])
def test_eigenstates_match_dense_solver(make):
    man = make().upper
    B = 1.7
    e = man.eigenstates(B)
    ref = np.mean(np.diag(man._h0))
    H = man._h0 - ref * np.eye(len(man._h0)) + BOHR_MAGNETON_CM * B * man._zeeman
    E = e.energy_cm - ref
    np.testing.assert_allclose(np.sort(E), np.linalg.eigvalsh(H), atol=1e-10)
    np.testing.assert_allclose(H @ e.vectors, e.vectors * E[None, :], atol=1e-10)       # eigen-equation
    np.testing.assert_allclose(e.vectors.T @ e.vectors, np.eye(len(H)), atol=1e-12)     # orthonormal
