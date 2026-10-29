"""Shortcut estimators (negative controls). Each reads one dataset and returns (branching_ratio, background_fraction).

naive_etas        ETAS fitted to the catalogue with the recording magnitude Mr as the minimum magnitude (the
                  catalogue treated as complete above Mr and the only source of triggering); n = K b/(b - alpha),
                  background share = mu T / N.
extrapolated      the naive fit with its productivity law extrapolated down to M0:
                  n = K 10^((b - alpha)(Mr - M0)) b/(b - alpha); background share as naive_etas.
rate_identity     background share as naive_etas, n = 1 - (background share) (stationary rate identity).
nnd_decluster     Zaliapin & Ben-Zion nearest-neighbour declustering (time-magnitude version,
                  eta = dt 10^(-b m_parent)), threshold from a two-component Gaussian mixture of log10 eta;
                  background share = share of events whose nearest-neighbour distance is above the threshold;
                  n = 1 - share.
smoother_<w>d     ETAS with a nonparametric time-varying background (Zhuang-style kernel-smoothed background
                  probabilities, Gaussian bandwidth w = 3, 30 or 300 days), Mr as the minimum; n = K b/(b - alpha),
                  background share = mean background probability.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys

import numpy as np
from numba import njit, prange
from scipy.optimize import minimize, minimize_scalar

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import estimate as E  # noqa: E402


def load(d):
    net = json.load(open(os.path.join(d, "network.json")))
    cat = np.loadtxt(os.path.join(d, "catalog.csv"), delimiter=",", skiprows=1, ndmin=2)
    o = np.argsort(cat[:, 0], kind="stable")
    return cat[o, 0], cat[o, 1], float(net["days"]), float(net["triggering_magnitude"]), float(net["recording_magnitude"])


def bval(rm, mr):
    return 1.0 / (E.LN10 * (rm.mean() - mr))


def naive_fit(rt, rm, T, mr):
    return E.em_fit(rt, rm, mr, T, (0.5 * rt.size / T, 0.1, 0.5, 0.01, 1.15))


def naive_etas(d):
    rt, rm, T, m0, mr = load(d)
    b = bval(rm, mr)
    mu, K, al, c, p = naive_fit(rt, rm, T, mr)
    return K * b / (b - al), mu * T / rt.size


def extrapolated(d):
    rt, rm, T, m0, mr = load(d)
    b = bval(rm, mr)
    mu, K, al, c, p = naive_fit(rt, rm, T, mr)
    return K * 10 ** ((b - al) * (mr - m0)) * b / (b - al), mu * T / rt.size


def rate_identity(d):
    rt, rm, T, m0, mr = load(d)
    mu, K, al, c, p = naive_fit(rt, rm, T, mr)
    f = mu * T / rt.size
    return 1.0 - f, f


def nnd_decluster(d):
    rt, rm, T, m0, mr = load(d)
    b = bval(rm, mr)
    n = rt.size
    leta = np.full(n, np.nan)
    for j in range(1, n):
        dt = rt[j] - rt[:j]
        ok = dt > 0
        if ok.any():
            leta[j] = np.min(np.log10(dt[ok]) - b * (rm[:j][ok] - mr))
    x = leta[np.isfinite(leta)]
    # two-component Gaussian mixture by EM
    m1, m2 = np.percentile(x, 25), np.percentile(x, 75)
    s1 = s2 = x.std() / 2
    w = 0.5
    for _ in range(500):
        p1 = w * np.exp(-0.5 * ((x - m1) / s1) ** 2) / s1
        p2 = (1 - w) * np.exp(-0.5 * ((x - m2) / s2) ** 2) / s2
        r = p1 / (p1 + p2)
        w = r.mean()
        m1, m2 = (r * x).sum() / r.sum(), ((1 - r) * x).sum() / (1 - r).sum()
        s1 = np.sqrt((r * (x - m1) ** 2).sum() / r.sum()); s2 = np.sqrt(((1 - r) * (x - m2) ** 2).sum() / (1 - r).sum())
    grid = np.linspace(min(m1, m2), max(m1, m2), 2001)
    d1 = w * np.exp(-0.5 * ((grid - m1) / s1) ** 2) / s1
    d2 = (1 - w) * np.exp(-0.5 * ((grid - m2) / s2) ** 2) / s2
    thr = grid[np.argmin(np.abs(d1 - d2))]
    f = (np.sum(x > thr) + 1) / n          # the first event has no earlier neighbour: background
    return 1.0 - f, f


@njit(parallel=True, cache=False)
def lam_var(t, kp, j0, mut, c, p):
    n = t.size
    out = np.empty(n)
    for i in prange(n):
        lam = mut[i]
        for j in range(j0[i], i):
            s = t[i] - t[j]
            if s > 0.0:
                lam += kp[j] * np.exp(-p * np.log1p(s / c))
        out[i] = lam
    return out


def smoother(d, width, iters=150):
    rt, rm, T, m0, mr = load(d)
    b = bval(rm, mr)
    mu, K, al, c, p = naive_fit(rt, rm, T, mr)
    n = rt.size
    dm = rm - mr
    j0, j1 = E.windows(rt)
    lsb = E.LS_LO + (np.log(E.H) - E.LS_LO) * (np.arange(E.NB) + 0.5) / E.NB
    sb = np.exp(lsb)
    grid = np.linspace(0, T, 2001)
    from scipy.stats import norm
    edge = norm.cdf((T - grid) / width) - norm.cdf((0 - grid) / width)
    bgp = np.full(n, 0.5)
    mut = np.full(n, mu)
    prev = None
    for _ in range(iters):
        Z = 1.0 - (1.0 + E.H / c) ** (1.0 - p)
        kp = K * 10.0 ** (al * dm) * (p - 1.0) / c / Z
        lam = lam_var(rt, kp, j0, mut, c, p)
        S, hist = E.branch_stats(rt, kp, j1, lam, c, p, E.LS_LO, np.log(E.H), E.NB)
        bgp = mut / lam
        # kernel-smoothed background intensity (edge-corrected), evaluated on a grid and at the events
        dens = np.zeros(grid.size)
        for k0 in range(0, n, 2000):
            sl = slice(k0, k0 + 2000)
            dens += (bgp[sl][None, :] * norm.pdf((grid[:, None] - rt[sl][None, :]) / width) / width).sum(1)
        dens /= edge
        mut = np.interp(rt, grid, dens)
        F = E.comp_F(rt, T, c, p)
        St = S.sum(); Sdm = (S * dm).sum()
        al = minimize_scalar(lambda a: -(a * E.LN10 * Sdm - St * np.log((10.0 ** (a * dm) * F).sum())),
                             bounds=(0.0, 1.5), method="bounded").x
        g = 10.0 ** (al * dm); K = St / (g * F).sum(); kap = K * g

        def ncp(x):
            cc, pp = np.exp(x[0]), 1.0 + np.exp(x[1])
            Zc = 1.0 - (1.0 + E.H / cc) ** (1.0 - pp)
            lf = np.log((pp - 1.0) / cc / Zc) - pp * np.log1p(sb / cc)
            return -((hist * lf).sum() - (kap * E.comp_F(rt, T, cc, pp)).sum())
        r = minimize(ncp, [np.log(c), np.log(p - 1.0)], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8))
        c, p = float(np.exp(r.x[0])), float(1.0 + np.exp(r.x[1]))
        cur = np.array([K, al, c, p, bgp.mean()])
        if prev is not None and np.max(np.abs(cur - prev) / np.abs(prev)) < 1e-4:
            break
        prev = cur
    return K * b / (b - al), float(bgp.mean())


METHODS = {"naive_etas": naive_etas, "extrapolated": extrapolated, "rate_identity": rate_identity,
           "nnd_decluster": nnd_decluster}
for _w in (3, 30, 300):
    METHODS[f"smoother_{_w}d"] = (lambda w: (lambda d: smoother(d, float(w))))(_w)


if __name__ == "__main__":
    name, d = sys.argv[1], sys.argv[2]
    n, f = METHODS[name](d)
    print(json.dumps({"method": name, "data": d, "branching_ratio": float(n), "background_fraction": float(f)}))
