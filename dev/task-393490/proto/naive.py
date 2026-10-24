"""Naive estimators: two-state HMM rates per force + Bell / DHS extrapolation; histogram landscape +
Kramers-Moyal diffusivity + MFPT quadrature."""
import math
import numpy as np
import numba as nb
from scipy.optimize import minimize


@nb.njit(cache=False)
def _fb2(E, A, p0):
    K = E.shape[0]
    al = np.zeros((K, 2)); c = np.zeros(K)
    a = p0 * E[0]; c[0] = a.sum(); al[0] = a / c[0]
    for k in range(1, K):
        a0 = (al[k - 1, 0] * A[0, 0] + al[k - 1, 1] * A[1, 0]) * E[k, 0]
        a1 = (al[k - 1, 0] * A[0, 1] + al[k - 1, 1] * A[1, 1]) * E[k, 1]
        c[k] = a0 + a1; al[k, 0] = a0 / c[k]; al[k, 1] = a1 / c[k]
    be = np.ones(2); g = np.zeros((K, 2)); xi = np.zeros((2, 2))
    g[K - 1] = al[K - 1]
    for k in range(K - 1, 0, -1):
        t0 = E[k, 0] * be[0] / c[k]; t1 = E[k, 1] * be[1] / c[k]
        for i in range(2):
            xi[i, 0] += al[k - 1, i] * A[i, 0] * t0
            xi[i, 1] += al[k - 1, i] * A[i, 1] * t1
        b0 = A[0, 0] * t0 + A[0, 1] * t1; b1 = A[1, 0] * t0 + A[1, 1] * t1
        be[0] = b0; be[1] = b1
        g[k - 1, 0] = al[k - 1, 0] * b0; g[k - 1, 1] = al[k - 1, 1] * b1
    return g, xi
KT = 4.11


def hmm2(y, dt, iters=60):
    """Two-state Gaussian HMM by Baum-Welch; returns rates k12 (low->high state) and k21 per ms."""
    q1, q2 = np.quantile(y, [0.2, 0.8])
    mu = np.array([q1, q2]); sd = np.array([1.5, 2.0]); A = np.array([[0.999, 0.001], [0.001, 0.999]])
    p0 = np.array([0.5, 0.5])
    K = len(y)
    for _ in range(iters):
        E = np.exp(-0.5 * ((y[:, None] - mu) / sd) ** 2) / sd
        g, xi = _fb2(E, A, p0)
        A = xi / xi.sum(1, keepdims=True)
        w = g.sum(0)
        mu = (g * y[:, None]).sum(0) / w
        sd = np.sqrt((g * (y[:, None] - mu) ** 2).sum(0) / w)
        p0 = g[0]
    order = np.argsort(mu)
    A = A[np.ix_(order, order)]
    return -math.log(A[0, 0]) / dt, -math.log(A[1, 1]) / dt


def bell_extrap(forces, k_list, ftarget):
    f = np.asarray(forces); lk = np.log(k_list)
    c = np.polyfit(f, lk, 1)
    return math.exp(np.polyval(c, ftarget))


def dhs_extrap(forces, k_list, ftarget, nu=2 / 3):
    """k(f) = k0 (1 - nu f x/dG)^(1/nu - 1) exp(dG [1 - (1 - nu f x/dG)^(1/nu)]), f x in kT units."""
    f = np.asarray(forces) / KT; lk = np.log(k_list)
    s = 1.0 if np.polyfit(f, lk, 1)[0] > 0 else -1.0

    def model(p, ff):
        lk0, lx, ldG = p
        x = s * math.exp(lx); dG = math.exp(ldG)
        r = 1 - nu * ff * x / dG
        r = np.maximum(r, 1e-9)
        return lk0 + (1 / nu - 1) * np.log(r) + dG * (1 - r ** (1 / nu))

    best = None
    for lx0 in np.log([1, 3, 6, 10]):
        for ldG0 in np.log([5, 10, 20, 40]):
            r = minimize(lambda p: ((model(p, f) - lk) ** 2).sum(), [lk.mean(), lx0, ldG0], method="Nelder-Mead",
                         options=dict(maxiter=4000, xatol=1e-8, fatol=1e-12))
            if best is None or r.fun < best.fun:
                best = r
    return math.exp(model(best.x, np.array([ftarget / KT]))[0])


def hist_km(ys, forces, dt, target, a, b, h=0.33):
    """Landscape from the force-tilted histograms (no deconvolution); D(x) from the Kramers-Moyal
    second moment of the increments at lag dt, binned by position; MFPT by quadrature."""
    allY = np.concatenate(ys)
    lo, hi = np.quantile(allY, 0.001), np.quantile(allY, 0.999)
    edges = np.arange(lo, hi + h, h); x = 0.5 * (edges[1:] + edges[:-1])
    acc = np.zeros(len(x)); wt = np.zeros(len(x)); m2 = np.zeros(len(x)); m2w = np.zeros(len(x))
    for y, f in zip(ys, forces):
        hc, _ = np.histogram(y, edges)
        U = -np.log((hc + 0.5) / hc.sum())
        acc += (U + f * x / KT) * hc; wt += hc
        dy = np.diff(y); bi = np.clip(np.searchsorted(edges, y[:-1]) - 1, 0, len(x) - 1)
        np.add.at(m2, bi, dy ** 2); np.add.at(m2w, bi, 1)
    G = acc / np.maximum(wt, 1)
    D = np.where(m2w > 20, m2 / np.maximum(m2w, 1) / (2 * dt), np.nan)
    D = np.interp(x, x[~np.isnan(D)], D[~np.isnan(D)])
    U = G - target * x / KT
    w = np.exp(-(U - U.min())); cw = np.cumsum(w) * h
    sel = (x >= a) & (x <= b)
    g = np.exp(U[sel] - U.min()) / D[sel]
    return (g * cw[sel]).sum() * h, (g * (cw[-1] - cw[sel])).sum() * h
