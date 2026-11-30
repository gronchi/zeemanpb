"""Block engine shared by every route (private).

The M blocks of all manifolds of a line (upper and lower, and every part of a
TransitionSum) are centered on their manifold's mean energy, padded into one
stack and diagonalized in a single call: a closed form for 2x2 blocks (every
hydrogen-like line), one batched eigh otherwise.

* ``_ManifoldEngine``: ``LSManifold.eigenstates``.
* ``_ComponentEngine``: ``LSTransition.components``, ``TransitionSum.components``
  and ``LineModel``: all |Delta M| <= 1 eigenstate pairs in a fixed order.

The engine reads the cached basis of an ``LSManifold`` (``_build_basis``) and the
dipole matrix of an ``LSTransition`` (``_dipole_matrix``).
"""
from __future__ import annotations

import numpy as np

from .spectrum import Components


def _eigh_2x2(H):
    """Closed-form eigen-decomposition of a stack of real symmetric 2x2 matrices (ascending, as eigh)."""
    a, c, d = H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]
    m, h = 0.5 * (a + d), 0.5 * (a - d)
    r = np.hypot(h, c)
    w = np.stack((m - r, m + r), axis=1)
    theta = 0.5 * np.arctan2(c, h)                   # tan(2 theta) = 2 c / (a - d)
    cs, sn = np.cos(theta), np.sin(theta)
    v = np.empty_like(H)
    v[:, 0, 0], v[:, 1, 0] = -sn, cs                 # eigenvector of m - r
    v[:, 0, 1], v[:, 1, 1] = cs, sn                  # eigenvector of m + r
    return w, v


class _BlockStack:
    """The M blocks of several manifolds, padded into one (n_blocks, S, S) stack.

    Each manifold is centered on its mean zero-field energy (e_ref) before its
    blocks are stacked. Padding rows are decoupled and placed above the
    Gershgorin bound of the stack, so every block's eigenvalues come out first,
    in ascending order, exactly as in the unpadded problem. 2x2 stacks (every
    hydrogen-like line) use a closed form, larger ones one batched eigh.
    """

    def __init__(self, manifolds):
        for man in manifolds:
            man._build_basis()
        S = max(idx.shape[1] for man in manifolds for idx, _ in man._groups)
        H0, Z, e_ref, basis = [], [], [], []
        self.out = []                     # per manifold: (block, column) of each eigenstate (output order)
        nb = 0
        for man in manifolds:
            n = len(man._h0)
            ref = float(np.mean(np.diag(man._h0)))
            h0p, zp = np.zeros((n + 1, n + 1)), np.zeros((n + 1, n + 1))    # last row/column zero: index -1
            h0p[:n, :n] = man._h0 - ref * np.eye(n)
            zp[:n, :n] = man._zeeman
            g_of, c_of = np.empty(n, dtype=int), np.empty(n, dtype=int)
            for idx, pos in man._groups:                         # all blocks of one size at once
                count, size = idx.shape
                rows = np.full((count, S), -1, dtype=int)        # basis index of each block row (-1: padding)
                rows[:, :size] = idx
                H0.append(h0p[rows[:, :, None], rows[:, None, :]])
                Z.append(zp[rows[:, :, None], rows[:, None, :]])
                basis.append(rows)
                e_ref.append(np.full(count, ref))
                g_of[pos] = (nb + np.arange(count))[:, None]
                c_of[pos] = np.arange(size)[None, :]
                nb += count
            self.out.append((g_of, c_of))
        self.S, self.nb = S, nb
        self.H0, self.Z = np.concatenate(H0), np.concatenate(Z)
        self.basis = np.concatenate(basis)
        b, r = np.nonzero(self.basis < 0)
        pad = np.zeros((nb, S, S))
        pad[b, r, r] = 1.0
        self.pad = pad if len(b) else None
        self.e_ref = np.concatenate(e_ref)
        self.h0_bound = float(np.abs(self.H0).sum(axis=-1).max())     # Gershgorin: |eigenvalue| <= h0 + |x| z
        self.z_bound = float(np.abs(self.Z).sum(axis=-1).max())

    def eigen(self, x):
        """Eigenvalues (nb, S) and eigenvectors (nb, S, S) (columns) at x = mu_B B [cm^-1]."""
        H = self.H0 + x * self.Z
        if self.pad is not None:
            H += (self.h0_bound + abs(x) * self.z_bound + 1.0) * self.pad
        if self.S == 2:
            return _eigh_2x2(H)
        if self.S == 1:
            return H[:, :, 0].copy(), np.ones_like(H)
        return np.linalg.eigh(H)


class _ManifoldEngine:
    """LSManifold.eigenstates on the block stack: energies, full eigenvector matrix, dominant state, purity."""

    def __init__(self, man):
        self.stack = st = _BlockStack([man])
        g, c = st.out[0]
        n, S = len(g), st.S
        self.n = n
        self.flat = g * S + c                                   # (block, column) of each eigenstate
        self.e_ref = st.e_ref[g]
        rows, cols, src = [], [], []
        for p in range(n):
            for r in range(S):
                a = st.basis[g[p], r]
                if a >= 0:
                    rows.append(a), cols.append(p), src.append((g[p] * S + r) * S + c[p])
        self.rows, self.cols, self.src = np.array(rows), np.array(cols), np.array(src)
        self.block_basis = st.basis[g]                          # (n, S): basis index of each row of a state

    def solve(self, x):
        """(energy, eigenvector matrix, dominant basis index, purity) at x = mu_B B [cm^-1]."""
        st = self.stack
        w, v = st.eigen(x)
        energy = w.reshape(-1).take(self.flat) + self.e_ref
        vectors = np.zeros((self.n, self.n))
        vectors[self.rows, self.cols] = v.reshape(-1).take(self.src)
        col = v.transpose(0, 2, 1).reshape(st.nb * st.S, st.S).take(self.flat, axis=0)   # (n, S)
        weight = col * col
        best = np.argmax(weight, axis=1)
        purity = weight[np.arange(self.n), best]
        dominant = self.block_basis[np.arange(self.n), best]
        return energy, vectors, dominant, purity


class _ComponentEngine:
    """All |Delta M| <= 1 (upper, lower) eigenstate pairs of one or more transitions, in a fixed order.

    The order is that of the transitions, and inside each the row-major order of
    (upper, lower) eigenstate indices. For each pair the dipole sub-matrix between
    its two M blocks is stored, so a call costs one block-stack diagonalization
    and a gathered product per pair.
    """

    def __init__(self, transitions):
        mans = []
        for tr in transitions:
            mans += [tr.upper, tr.lower]
        self.stack = st = _BlockStack(mans)
        S = st.S
        iu, il, dsub, Mu, Ml, lab_u, lab_l, counts = [], [], [], [], [], [], [], []
        for t, tr in enumerate(transitions):
            D = tr._dipole_matrix()                             # coupled bases, upper x lower
            (gu, cu), (gl, cl) = st.out[2 * t], st.out[2 * t + 1]
            mu, ml = tr.upper._out_m, tr.lower._out_m
            i, j = np.nonzero(np.abs(mu[:, None] - ml[None, :]) <= 1)     # row-major pair order
            counts.append(len(i))
            Dp = np.zeros((D.shape[0] + 1, D.shape[1] + 1))    # last row/column zero: basis index -1 (padding)
            Dp[:-1, :-1] = D
            bu, bl = st.basis[gu[i]], st.basis[gl[j]]           # (pairs, S) basis index of each block row
            dsub.append(Dp[bu[:, :, None], bl[:, None, :]])
            iu.append(gu[i] * S + cu[i]), il.append(gl[j] * S + cl[j])
            Mu.append(mu[i]), Ml.append(ml[j])
            lab_u += [tr.upper._out_label[k] for k in i.tolist()]
            lab_l += [tr.lower._out_label[k] for k in j.tolist()]
        self.iu, self.il = np.concatenate(iu).astype(int), np.concatenate(il).astype(int)
        self.D = np.concatenate(dsub).reshape(len(self.iu), S, S)
        self.ref = st.e_ref[self.iu // S] - st.e_ref[self.il // S]
        self.M_upper, self.M_lower = np.concatenate(Mu).astype(float), np.concatenate(Ml).astype(float)
        self.delta_m = np.rint(self.M_upper - self.M_lower).astype(int)
        self.labels_upper = np.empty(len(lab_u), dtype=object)
        self.labels_lower = np.empty(len(lab_l), dtype=object)
        self.labels_upper[:] = lab_u
        self.labels_lower[:] = lab_l
        self.counts = np.array(counts, dtype=int)               # pairs per transition (contiguous)
        self.starts = np.concatenate(([0], np.cumsum(self.counts)[:-1]))

    def __len__(self):
        return len(self.iu)

    def discrete_spectrum(self, x):
        """(wavenumber [cm^-1], strength) of every pair at x = mu_B B [cm^-1]."""
        st = self.stack
        w, v = st.eigen(x)
        w = w.reshape(-1)
        vt = v.transpose(0, 2, 1).reshape(st.nb * st.S, st.S)  # row (block, column): that eigenvector
        k = w.take(self.iu) - w.take(self.il) + self.ref
        a = np.einsum("ks,kst,kt->k", vt.take(self.iu, axis=0), self.D, vt.take(self.il, axis=0))
        return k, a * a

    def components(self, x, B, name, mass, keep_zero, rel_tol):
        """Components at x = mu_B B: all pairs, or those above rel_tol x the largest strength of their transition."""
        k, S = self.discrete_spectrum(x)
        if keep_zero:
            keep = slice(None)
        else:
            nonempty = self.counts > 0
            top = np.zeros(len(self.counts))
            top[nonempty] = np.maximum.reduceat(S, self.starts[nonempty])
            keep = np.nonzero(S > rel_tol * np.repeat(top, self.counts))[0]
        return Components(k[keep], S[keep], self.delta_m[keep], self.M_upper[keep], self.M_lower[keep],
                          self.labels_upper[keep].tolist(), self.labels_lower[keep].tolist(), B, name, mass)
