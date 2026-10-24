"""Structurally independent correct estimator (positive control `comparator`).

The same exact likelihood machinery as the reference (solution/estimate.py, imported: graph chain, expm propagator,
windowed forward-backward, EM with SQUAREM), but different model classes for every unstated function and a
different discretisation:
  * G0: a sum of Gaussian radial basis functions (centres every 0.9 nm, width 0.75 nm) instead of a cubic B-spline;
  * path deviations: Gaussian bumps (centres every 1.2 nm, width 1.0 nm) multiplied by the window
    sin^2(pi (x - xl) / (xr - xl)), which vanishes at the junctions, instead of cubic B-splines with zero end
    coefficients;
  * ln D: piecewise linear between nodes every 2 nm instead of a cubic B-spline;
  * grid cell 0.28 nm instead of 0.33 nm.
"""
import math
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

try:
    import oracle_core as O                    # inside a control directory
except ImportError:                             # in the repository: solution/evidence/ -> solution/
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import estimate as O

H_CMP = 0.28


def rbf(x, centres, w):
    return np.exp(-0.5 * ((np.asarray(x, float)[:, None] - centres[None, :]) / w) ** 2)


def hats(x, nodes):
    x = np.clip(np.asarray(x, float), nodes[0], nodes[-1])
    B = np.zeros((len(x), len(nodes)))
    j = np.clip(np.searchsorted(nodes, x) - 1, 0, len(nodes) - 2)
    t = (x - nodes[j]) / (nodes[j + 1] - nodes[j])
    B[np.arange(len(x)), j] = 1 - t
    B[np.arange(len(x)), j + 1] = t
    return B


class Comparator(O.Model):
    def __init__(self, segs, conds, lo, hi, xl, xr):
        old = O.H
        O.H = H_CMP
        try:
            super().__init__(segs, conds, lo, hi, xl, xr)
        finally:
            O.H = old
        self.cG = np.arange(lo - 1.0, hi + 1.0 + 1e-9, 0.9)
        self.cP = np.arange(xl + 0.6, xr - 0.6 + 1e-9, 1.2)
        self.nodes = np.linspace(lo, hi, max(4, int(round((hi - lo) / 2.0)) + 1))
        self.BG = rbf(self.xs, self.cG, 0.75)
        Bp = self.path_basis(self.xs)
        self.nP = Bp.shape[1] + 2                     # keep the parent's "free = 1 .. nP - 2" convention
        self.free = np.arange(1, self.nP - 1)
        pad = np.zeros((len(self.xs), 1))
        Bp = np.hstack([pad, Bp, pad])
        self.B1 = Bp * (self.lab == 1)[:, None]
        self.B2 = Bp * (self.lab == 2)[:, None]
        self.BD = hats(self.xe, self.nodes)
        self.nG, self.nD = len(self.cG), len(self.nodes)
        nf = len(self.free)
        self.sizes = (self.nG, nf, nf, self.nD, 1)

    def path_basis(self, x):
        x = np.asarray(x, float)
        w = np.where((x > self.xl) & (x < self.xr), np.sin(np.pi * (x - self.xl) / (self.xr - self.xl)) ** 2, 0.0)
        return rbf(x, self.cP, 1.0) * w[:, None]

    def mfpt(self, th, force, a, b):
        c, p1, p2, d, _ = self.split(th)
        xs, lab, ei, ej, xe, h = O.build_graph(self.lo, self.hi, O.H_FINE, self.xl, self.xr)
        Bp = self.path_basis(xs)
        G = rbf(xs, self.cG, 0.75) @ c + np.where(lab == 1, Bp @ p1, 0.0) + np.where(lab == 2, Bp @ p2, 0.0)
        U = G - force * xs / O.KT
        aD = np.exp(hats(xe, self.nodes) @ d) / h ** 2
        dU = U[ej] - U[ei]
        N = len(xs)
        Q = sp.coo_matrix((np.concatenate([aD * np.exp(-dU / 2), aD * np.exp(dU / 2)]),
                           (np.concatenate([ei, ej]), np.concatenate([ej, ei]))), shape=(N, N)).tocsr()
        Q = (Q - sp.diags(np.asarray(Q.sum(1)).ravel())).tocsc()
        ia = int(np.argmin(np.where(lab == 0, abs(xs - a), np.inf)))
        ib = int(np.argmin(np.where(lab == 0, abs(xs - b), np.inf)))
        out = []
        for s, t in ((ia, ib), (ib, ia)):
            keep = np.delete(np.arange(N), t)
            T = spl.spsolve(Q[keep][:, keep].tocsc(), -np.ones(N - 1))
            out.append(float(T[s if s < t else s - 1]))
        return out[0], out[1]


def initial(model, segs, conds):
    """The reference's start (tilted histograms, moment estimates of sigma and D) projected onto this model's bases,
    then the symmetry-breaking path deviations (path 1 raised over the inner half, lowered over the outer half)."""
    ref = O.Model(segs[:1], conds[:1], model.lo, model.hi, model.xl, model.xr)
    th = O.initial(ref, segs, conds)
    G = ref.BG @ th[:ref.nG]
    c = np.linalg.lstsq(model.BG, np.interp(model.xs, ref.xs, G), rcond=None)[0]
    lnD = ref.split(th)[3][0]
    xk = model.cP
    phi = np.sin(2 * np.pi * (xk - model.xl) / (model.xr - model.xl))
    return np.concatenate([c, phi, -phi, np.full(model.nD, lnD), [th[-1]]])


def estimate_times(segs, conds, target, a, b, xl, xr):
    allY = np.concatenate(segs)
    lo = float(np.quantile(allY, 0.0005)) - 1.0
    hi = float(np.quantile(allY, 0.9995)) + 1.0
    sub = [y[: max(2000, len(y) // 4)] for y in segs]
    m1 = Comparator(sub, conds, lo, hi, xl, xr)
    th = initial(m1, segs, conds)
    th, _ = O.run_em(m1, th, 40, O.T0 + 0.4 * O.TIME_BUDGET, tol=0.2)
    m2 = Comparator(segs, conds, lo, hi, xl, xr)
    th, _ = O.run_em(m2, th, 40, O.T0 + 0.85 * O.TIME_BUDGET, tol=0.5)
    th = O.run_lbfgs(m2, th, 40, O.T0 + O.TIME_BUDGET)
    return m2.mfpt(th, target, a, b)
