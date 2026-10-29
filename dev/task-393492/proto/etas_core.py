"""ETAS core for the C1 prototype: simulator, masking, EM fitter with a truncated Omori kernel.

Kernel f(s) = (p-1)/c (1+s/c)^(-p) / Z on 0 < s <= H, Z = 1 - (1+H/c)^(1-p).
Productivity kappa(m) = K 10^(alpha (m - m0)).  GR magnitudes above m0 with b (truncated at mmax).
"""
import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar

LN10 = np.log(10.0)
NB = 600
LS_LO = np.log(1e-7)


def simulate(mu, K, alpha, b, c, p, H, T, m0, rng, mmax=7.5, level=None):
    """level: optional callable giving background multiplier on [0,T] (mean 1) via thinning bound lmax."""
    beta = b * LN10
    def mags(k):
        u = rng.random(k)
        return m0 - np.log(1 - u * (1 - np.exp(-beta * (mmax - m0)))) / beta
    if level is None:
        nb = rng.poisson(mu * T)
        tb = rng.uniform(0, T, nb)
    else:
        L, lmax = level
        nb = rng.poisson(mu * lmax * T)
        tb = rng.uniform(0, T, nb)
        tb = tb[rng.random(nb) < L(tb) / lmax]
    ts = [tb]; ms = [mags(tb.size)]
    gt, gm = ts[0], ms[0]
    Zc = 1 - (1 + H / c) ** (1 - p)
    while gt.size:
        k = rng.poisson(K * 10 ** (alpha * (gm - m0)))
        par = np.repeat(np.arange(gt.size), k)
        if par.size == 0:
            break
        u = rng.random(par.size) * Zc
        dt = c * ((1 - u) ** (-1.0 / (p - 1)) - 1)
        nt = gt[par] + dt
        keep = nt < T
        gt = nt[keep]; gm = mags(gt.size)
        ts.append(gt); ms.append(gm)
    t = np.concatenate(ts); m = np.concatenate(ms)
    o = np.argsort(t)
    return t[o], m[o]


@njit(cache=False)
def mask(t, m, A, G, horizon):
    n = t.size
    rec = np.ones(n, dtype=np.bool_)
    for i in range(n):
        j = i - 1
        while j >= 0 and t[i] - t[j] < horizon:
            dt = t[i] - t[j]
            env = 99.0 if dt <= 0 else m[j] - A - G * np.log10(dt)
            if m[i] <= env:
                rec[i] = False
                break
            j -= 1
    return rec


@njit(cache=False)
def estep(t, m, mu, K, al, c, p, H, m0, nbins, lslo):
    n = t.size
    Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
    pref = (p - 1.0) / c / Z
    kap = np.empty(n)
    for j in range(n):
        kap[j] = K * 10.0 ** (al * (m[j] - m0))
    S = np.zeros(n)
    hist = np.zeros(nbins)
    bg = 0.0
    ll = 0.0
    lshi = np.log(H)
    w = (lshi - lslo) / nbins
    j0 = 0
    for i in range(n):
        while t[i] - t[j0] > H:
            j0 += 1
        lam = mu
        for j in range(j0, i):
            s = t[i] - t[j]
            if s > 0:
                lam += kap[j] * pref * (1.0 + s / c) ** (-p)
        ll += np.log(lam)
        bg += mu / lam
        for j in range(j0, i):
            s = t[i] - t[j]
            if s > 0:
                r = kap[j] * pref * (1.0 + s / c) ** (-p) / lam
                S[j] += r
                b = int((np.log(s) - lslo) / w)
                if b < 0:
                    b = 0
                if b >= nbins:
                    b = nbins - 1
                hist[b] += r
    return bg, S, hist, ll, kap


def comp_F(t, T, c, p, H):
    Z = 1 - (1 + H / c) ** (1 - p)
    u = np.minimum(H, T - t)
    return (1 - (1 + u / c) ** (1 - p)) / Z


def loglik(t, m, th, H, m0, T):
    mu, K, al, c, p = th
    _, _, _, ll, kap = estep(t, m, mu, K, al, c, p, H, m0, NB, LS_LO)
    return ll - mu * T - (kap * comp_F(t, T, c, p, H)).sum()


def em_fit(t, m, m0, T, H, th0=None, iters=400, tol=1e-7, fix_cp=False):
    mu, K, al, c, p = th0 if th0 is not None else (0.5 * t.size / T, 0.1, 0.6, 0.01, 1.15)
    lsb = LS_LO + (np.log(H) - LS_LO) * (np.arange(NB) + 0.5) / NB
    sb = np.exp(lsb)
    dm = m - m0
    prev = -np.inf
    for it in range(iters):
        bg, S, hist, ll, kap = estep(t, m, mu, K, al, c, p, H, m0, NB, LS_LO)
        F = comp_F(t, T, c, p, H)
        L = ll - mu * T - (kap * F).sum()
        mu = bg / T
        St = S.sum()
        def nal(a):
            g = 10 ** (a * dm)
            return -(a * LN10 * (S * dm).sum() - St * np.log((g * F).sum()))
        al = minimize_scalar(nal, bounds=(0.0, 1.5), method="bounded", options=dict(xatol=1e-6)).x
        g = 10 ** (al * dm)
        K = St / (g * F).sum()
        kap = K * g
        if not fix_cp:
            def ncp(x):
                cc, pp = np.exp(x[0]), 1 + np.exp(x[1])
                Z = 1 - (1 + H / cc) ** (1 - pp)
                lf = np.log((pp - 1) / cc / Z) - pp * np.log1p(sb / cc)
                return -((hist * lf).sum() - (kap * comp_F(t, T, cc, pp, H)).sum())
            r = minimize(ncp, [np.log(c), np.log(p - 1)], method="Nelder-Mead",
                         options=dict(xatol=1e-6, fatol=1e-8, maxiter=400))
            c, p = np.exp(r.x[0]), 1 + np.exp(r.x[1])
        if abs(L - prev) < tol * abs(L):
            break
        prev = L
    return (mu, K, al, c, p), L, it


def bvalue(m, mc):
    return 1.0 / (LN10 * (m[m >= mc] - mc).mean())


def nbranch(K, al, b):
    return K * b / (b - al) if al < b else np.inf
