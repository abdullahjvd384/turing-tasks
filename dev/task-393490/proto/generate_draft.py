"""Generator of every dataset of the task and of its ground truth (draft of tests/generate_data.py).

Each dataset: trajectories of the extension x (nm) of one molecule held at constant force f (pN), a 1D
Smoluchowski diffusion with stationary density prop. to exp(-U_f), U_f(x) = G0(x) - f x / kT (kT = 4.11 pN nm),
diffusivity D(x) (nm^2/ms), sampled every dt ms from a stationary start, plus i.i.d. N(0, sigma^2) noise.
Exact sampling: the diffusion is replaced by its finite-volume reversible chain on a 1600-cell grid over
[-12, 40] nm (cell 0.0325 nm; the chain's MFPTs agree with the continuum ones to 1e-4 relative, recorded), whose
propagator over dt is expm(Q dt); a uniform position inside the cell is added.
Ground truth: the MFPTs a -> b and b -> a at the target force, by quadrature of the closed form
T_ab = int_a^b e^{U(y)} / D(y) int_{-inf}^{y} e^{-U(z)} dz dy (and the mirror), on 200001 points.
"""
import json
import math
import sys
from pathlib import Path

import numba as nb
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import expm

KT = 4.11
XLO, XHI, NFINE = -12.0, 40.0, 1600


def landscape(cx, cu, f_ref, wall_k=2.0):
    """G0 (kT) from the potential at f_ref through control points (clamped cubic spline), quadratic walls."""
    cx = np.asarray(cx, float); cu = np.asarray(cu, float)
    cs = CubicSpline(cx, cu, bc_type="clamped")
    lo, hi = cx[0], cx[-1]

    def G0(x):
        x = np.asarray(x, float)
        u = cs(np.clip(x, lo, hi))
        u = np.where(x < lo, cu[0] + wall_k * (x - lo) ** 2, u)
        u = np.where(x > hi, cu[-1] + wall_k * (x - hi) ** 2, u)
        return u + f_ref * x / KT
    return G0


def log_d(base, bumps):
    def f(x):
        x = np.asarray(x, float)
        out = np.full_like(x, math.log(base))
        for a, c, w in bumps:
            out = out + a * np.exp(-(x - c) ** 2 / (2 * w * w))
        return out
    return f


@nb.njit(cache=False)
def _walk(cum, s, u):
    n = cum.shape[1]
    out = np.empty(len(u), np.int64)
    for k in range(len(u)):
        out[k] = s
        lo, hi = 0, n - 1
        row = cum[s]
        r = u[k]
        while lo < hi:
            m = (lo + hi) // 2
            if row[m] < r:
                lo = m + 1
            else:
                hi = m
        s = lo
    return out


def fine_chain(G0, logD, force):
    edges = np.linspace(XLO, XHI, NFINE + 1)
    xc = 0.5 * (edges[1:] + edges[:-1]); h = edges[1] - edges[0]
    U = G0(xc) - force * xc / KT
    a = np.exp(logD(edges[1:-1])) / h ** 2
    dU = np.diff(U)
    Q = np.zeros((NFINE, NFINE)); i = np.arange(NFINE - 1)
    Q[i, i + 1] = a * np.exp(-dU / 2); Q[i + 1, i] = a * np.exp(dU / 2)
    Q[np.arange(NFINE), np.arange(NFINE)] = -Q.sum(1)
    return xc, h, U, Q


def simulate_traj(G0, logD, force, dt, nobs, sigma, rng):
    xc, h, U, Q = fine_chain(G0, logD, force)
    P = np.clip(expm(Q * dt), 0.0, None)
    cum = np.cumsum(P / P.sum(1, keepdims=True), 1); cum[:, -1] = 1.0
    pi = np.exp(-(U - U.min())); pi /= pi.sum()
    s0 = min(int(np.searchsorted(np.cumsum(pi), rng.random())), NFINE - 1)
    idx = _walk(cum, s0, rng.random(nobs))
    x = xc[idx] + (rng.random(nobs) - 0.5) * h
    return x + sigma * rng.standard_normal(nobs)


def mfpt(G0, logD, force, a, b, lo=-15.0, hi=45.0, n=200001):
    x = np.linspace(lo, hi, n)
    U = G0(x) - force * x / KT
    m = U.min()
    w = np.exp(-np.minimum(U - m, 700.0))
    cw = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * (x[1] - x[0]))])
    sel = (x >= a) & (x <= b)
    g = np.exp(U[sel] - m - logD(x[sel]))
    return float(np.trapz(g * cw[sel], x[sel])), float(np.trapz(g * (cw[-1] - cw[sel]), x[sel]))
