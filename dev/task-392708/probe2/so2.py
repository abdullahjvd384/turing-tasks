"""Strong second-order fit: pair-lag histogram vs timer + gamma renewal density, shared load correlation, meter errors."""
import numpy as np
from numba import njit
from scipy.optimize import least_squares
from scipy.special import gammainc

BW = 20.0
U = 3600.0


def hist(t):
    n = int(U / BW)
    c = np.zeros(n)
    hi = np.searchsorted(t, t + U)
    _accum(t, hi, c, BW)
    return c


@njit(cache=False)
def _accum(t, hi, c, bw):
    n = len(c)
    for i in range(len(t)):
        for j in range(i + 1, hi[i]):
            k = int((t[j] - t[i]) / bw)
            if k < n:
                c[k] += 1.0


@njit(cache=False)
def renew(f):
    n = len(f)
    h = np.zeros(n)
    for i in range(n):
        s = f[i]
        for j in range(i):
            s += f[i - 1 - j] * h[j]
        h[i] = s
    return h


def own_density(tau, a, mean_x, sig):
    """renewal density per second on the BW grid, the excess scale mixed over a static lognormal load (5 nodes)."""
    n = int(U / BW)
    edges = np.arange(n + 1) * BW
    nodes, wts = np.polynomial.hermite_e.hermegauss(5)
    wts = wts / wts.sum()
    out = np.zeros(n)
    for z, w in zip(nodes, wts):
        m = np.exp(sig * z - 0.5 * sig * sig)
        sc = mean_x / a / m
        F = gammainc(a, np.maximum(edges - tau, 0.0) / sc)
        out += w * renew(np.diff(F))
    return out / BW


def model(p, K, Lam):
    s, d, tau, a, sig, v, ell = p
    M = (1 - s) * Lam
    nu = s * Lam
    mean_int = K * d / M
    mean_x = max(mean_int - tau, 10.0)
    h = own_density(tau, a, mean_x, sig)
    u = (np.arange(len(h)) + 0.5) * BW
    rho = 1 + v * np.exp(-u / ell)
    return (M * d * h + M * M * rho * (K - 1) / K + 2 * M * nu + nu * nu) / Lam ** 2


def fit_K(c, Lam, T, K):
    gobs = c / (Lam * Lam * T * BW)
    wt = np.sqrt(c + 1) / np.maximum(gobs, 1e-6)      # Poisson-like weights on the ratio
    best = None
    for tau0 in (180.0, 300.0):
        for a0 in (3.0, 6.0):
            x0 = [0.12, 0.88, tau0, a0, 0.3, 0.15, 3000.0]
            lb = [0.0, 0.5, 60.0, 1.0, 0.0, 0.0, 300.0]
            ub = [0.5, 1.0, 600.0, 20.0, 1.0, 1.0, 40000.0]
            try:
                r = least_squares(lambda p: wt * (model(p, K, Lam) - gobs), x0, bounds=(lb, ub), max_nfev=60)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
    return best.cost * 2, best.x


def fit(t, T, Ks):
    c = hist(t)
    Lam = len(t) / T
    return {K: fit_K(c, Lam, T, K) for K in Ks}
