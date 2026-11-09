"""Prototype ETAS EM fit (deterministic EM, constant background) on a given event list.
Used for: complete catalog (information wall) and recorded catalog (naive fit)."""
import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar

NB = 3000
LO, HI = -7.0, 2.0  # log10 days


@njit(cache=True)
def gfun(s, c, p, tt):
    z = 1.0 - (1.0 + tt / c) ** (1.0 - p)
    return (p - 1.0) / c * (1.0 + s / c) ** (-p) / z


@njit(cache=True)
def estep(t, m, muv, K, alpha, c, p, tt, nb, lo, hi):
    n = t.size
    nchild = np.zeros(n)
    hist = np.zeros(nb)
    bg = np.zeros(n)
    start = 0
    prod = K * np.exp(alpha * m)
    ll = 0.0
    w = np.empty(n)
    for k in range(n):
        while t[k] - t[start] > tt:
            start += 1
        den = muv[k]
        for l in range(start, k):
            d = t[k] - t[l]
            v = prod[l] * gfun(d, c, p, tt)
            w[l] = v
            den += v
        ll += np.log(den)
        bg[k] = muv[k] / den
        for l in range(start, k):
            d = t[k] - t[l]
            r = w[l] / den
            nchild[l] += r
            x = np.log10(max(d, 1e-12))
            b = int((x - lo) / (hi - lo) * nb)
            if b < 0:
                b = 0
            if b >= nb:
                b = nb - 1
            hist[b] += r
    return bg, nchild, hist, ll


def Gcum(s, c, p, tt):
    z = 1.0 - (1.0 + tt / c) ** (1.0 - p)
    return (1.0 - (1.0 + s / c) ** (1.0 - p)) / z


def beta_mle(m, mmax):
    def nll(b):
        return -(m.size * np.log(b) - b * m.sum() - m.size * np.log1p(-np.exp(-b * mmax)))
    return minimize_scalar(nll, bounds=(0.5, 5.0), method="bounded").x


def mean_prod(alpha, beta, mmax):
    d = beta - alpha
    return beta * (1.0 - np.exp(-d * mmax)) / (d * (1.0 - np.exp(-beta * mmax)))


def fit(t, m, T, tt, mmax, iters=60, init=None, verbose=False, binw=None):
    t = np.ascontiguousarray(t, float)
    m = np.ascontiguousarray(m, float)
    mu, K, alpha, c, p = init or (0.5 * t.size / T, 0.1, 1.5, 0.01, 1.15)
    edges = np.linspace(LO, HI, NB + 1)
    ctr = 10 ** (0.5 * (edges[:-1] + edges[1:]))
    rem = np.minimum(T - t, tt)
    for it in range(iters):
        if binw:
            nbin = int(np.ceil(T / binw)); bi = np.minimum((t // binw).astype(np.int64), nbin - 1)
            if it == 0:
                mub = np.full(nbin, mu)
            muv = mub[bi]
        else:
            muv = np.full(t.size, mu)
        bg, nch, hist, ll = estep(t, m, muv, K, alpha, c, p, tt, NB, LO, HI)
        if binw:
            lens = np.minimum(binw, T - np.arange(nbin) * binw)
            mub = np.bincount(bi, weights=bg, minlength=nbin) / lens
        mu = bg.sum() / T
        G = Gcum(rem, c, p, tt)
        S = nch.sum()

        def nll_a(a):
            Kh = S / np.sum(np.exp(a * m) * G)
            return -(S * np.log(Kh) + a * np.dot(nch, m) - Kh * np.sum(np.exp(a * m) * G))
        alpha = minimize_scalar(nll_a, bounds=(0.2, 3.0), method="bounded").x
        K = S / np.sum(np.exp(alpha * m) * G)
        ea = K * np.exp(alpha * m)

        def nll_cp(x):
            cc, pp = np.exp(x[0]), 1.0 + np.exp(x[1])
            lg = np.log(gfun(ctr, cc, pp, tt))
            return -(np.dot(hist, lg) - np.sum(ea * Gcum(rem, cc, pp, tt)))
        r = minimize(nll_cp, [np.log(c), np.log(p - 1.0)], method="Nelder-Mead",
                     options=dict(xatol=1e-5, fatol=1e-4))
        c, p = np.exp(r.x[0]), 1.0 + np.exp(r.x[1])
        if verbose and it % 10 == 0:
            print(it, ll, mu, K, alpha, c, p)
    beta = beta_mle(m, mmax)
    n = K * mean_prod(alpha, beta, mmax)
    return dict(mu=mu, K=K, alpha=alpha, c=c, p=p, beta=beta, n=n, ll=ll,
                bgfrac=float(bg.sum() / t.size))
