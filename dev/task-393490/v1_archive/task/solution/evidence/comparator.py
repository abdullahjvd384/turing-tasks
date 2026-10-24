"""Structurally independent correct estimator (positive control `comparator`).

The same exact likelihood machinery as the reference (solution/estimate.py, imported: finite-volume chain,
expm propagator, windowed forward-backward, EM with SQUAREM), but different model classes for both unstated
functions and a different discretisation:
  * G0: a sum of Gaussian radial basis functions (centres every 0.9 nm, width 0.75 nm) instead of a cubic
    B-spline with knots every 0.75 nm;
  * ln D: piecewise linear between nodes every 2 nm instead of a cubic B-spline with 14 functions;
  * grid cell 0.28 nm instead of 0.33 nm.
The MFPTs follow from the fitted functions by the same closed-form quadrature.
"""
import math
import os
import sys

import numpy as np

try:
    import oracle_core as O                    # inside a control directory
except ImportError:                             # in the repository: solution/evidence/ -> solution/
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import estimate as O

H_CMP = 0.28
RBF_STEP, RBF_W, D_STEP = 0.9, 0.75, 2.0


def rbf(x, centres):
    return np.exp(-0.5 * ((np.asarray(x)[:, None] - centres[None, :]) / RBF_W) ** 2)


def hats(x, nodes):
    x = np.clip(np.asarray(x, float), nodes[0], nodes[-1])
    B = np.zeros((len(x), len(nodes)))
    j = np.clip(np.searchsorted(nodes, x) - 1, 0, len(nodes) - 2)
    t = (x - nodes[j]) / (nodes[j + 1] - nodes[j])
    B[np.arange(len(x)), j] = 1 - t
    B[np.arange(len(x)), j + 1] = t
    return B


class Comparator(O.Model):
    def __init__(self, segs, conds, lo, hi):
        old = O.H
        O.H = H_CMP
        try:
            super().__init__(segs, conds, lo, hi, lamG=0.05, lamD=0.5)
        finally:
            O.H = old
        self.centres = np.arange(lo - 1.0, hi + 1.0 + 1e-9, RBF_STEP)
        self.nodes = np.linspace(lo, hi, max(4, int(round((hi - lo) / D_STEP)) + 1))
        self.BG = rbf(self.x, self.centres)
        self.BD = hats(self.edges[1:-1], self.nodes)
        self.nG, self.nD = len(self.centres), len(self.nodes)

    def mfpt(self, th, force, a, b, nq=20001):
        c, d, _ = self.split(th)
        xq = np.linspace(self.lo, self.hi, nq)
        U = rbf(xq, self.centres) @ c - force * xq / O.KT
        lnD = hats(xq, self.nodes) @ d
        m = U.min()
        w = np.exp(-(U - m))
        cw = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * (xq[1] - xq[0]))])
        sel = (xq >= a) & (xq <= b)
        g = np.exp(U[sel] - m - lnD[sel])
        return float(np.trapz(g * cw[sel], xq[sel])), float(np.trapz(g * (cw[-1] - cw[sel]), xq[sel]))


def initial(model, segs, conds):
    """Start: the reference's moment-based noise SD and diffusivity and its tilted-histogram landscape, projected
    onto this model's bases."""
    ref = O.Model(segs[:1], conds[:1], model.lo, model.hi)
    th = O.initial(ref, segs, conds)
    G = ref.BG @ th[:ref.nG]
    Gm = np.interp(model.x, ref.x, G)
    c = np.linalg.lstsq(model.BG, Gm, rcond=None)[0]
    return np.concatenate([c, np.full(model.nD, th[ref.nG]), [th[-1]]])


def estimate_times(segs, conds, target, a, b):
    allY = np.concatenate(segs)
    lo = float(np.quantile(allY, 0.0005)) - 1.0
    hi = float(np.quantile(allY, 0.9995)) + 1.0
    sub = [y[: max(2000, len(y) // 4)] for y in segs]
    m1 = Comparator(sub, conds, lo, hi)
    th = initial(m1, segs, conds)
    th = O.run_em(m1, th, 40, O.T0 + 0.35 * O.TIME_BUDGET, tol=0.2)
    m2 = Comparator(segs, conds, lo, hi)
    th = O.run_em(m2, th, 40, O.T0 + 0.85 * O.TIME_BUDGET, tol=0.5)
    th = O.run_lbfgs(m2, th, 40, O.T0 + O.TIME_BUDGET)
    return m2.mfpt(th, target, a, b)
