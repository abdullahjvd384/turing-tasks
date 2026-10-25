"""Negentropy J = H(N(0,1)) - H(s) of unit-variance source laws after Gaussian blur b (numerical)."""
import numpy as np
from scipy import stats

x = np.linspace(-40, 40, 2 ** 17)
dx = x[1] - x[0]
HG = 0.5 * np.log(2 * np.pi * np.e)


def base_density(kind, par):
    """(density on grid or None, atoms list of (value, prob))"""
    if kind == "bpsk":
        return None, [(-1, .5), (1, .5)]
    if kind == "pam4":
        return None, [(v / np.sqrt(5), .25) for v in (-3, -1, 1, 3)]
    if kind == "ternary0":
        c = np.sqrt(3)
        return None, [(-c, 1 / 6), (0, 2 / 3), (c, 1 / 6)]
    if kind == "skew0":
        p = (1 - np.sqrt(1 / 3)) / 2
        return None, [(np.sqrt((1 - p) / p), p), (-np.sqrt(p / (1 - p)), 1 - p)]
    if kind == "uniform":
        return stats.uniform(-np.sqrt(3), 2 * np.sqrt(3)).pdf(x), []
    if kind == "arcsine":
        f = np.zeros_like(x)
        m = np.abs(x) < np.sqrt(2)
        f[m] = 1 / (np.pi * np.sqrt(2 - x[m] ** 2))
        f /= f.sum() * dx
        return f, []
    if kind == "laplace":
        return stats.laplace(scale=1 / np.sqrt(2)).pdf(x), []
    if kind == "gamma":
        k = par["k"]
        return stats.gamma(k, loc=-np.sqrt(k), scale=1 / np.sqrt(k)).pdf(x), []
    if kind == "sparse":
        q = par["q"]
        return q * stats.norm(scale=1 / np.sqrt(q)).pdf(x), [(0, 1 - q)]
    if kind == "impulsive":
        q, nu = par["q"], par["nu"]
        sc = 1 / np.sqrt(q * nu / (nu - 2))
        return q * stats.t(nu, scale=sc).pdf(x), [(0, 1 - q)]
    raise ValueError(kind)


def negentropy(kind, par, b):
    f, atoms = base_density(kind, par)
    a = np.sqrt(1 - b * b)
    dens = np.zeros_like(x)
    if f is not None:
        # density of a*S: f(x/a)/a ; then convolve with N(0, b^2)
        fa = np.interp(x / a, x, f) / a
        if b > 0:
            k = stats.norm(scale=b).pdf(x)
            dens += np.real(np.fft.ifft(np.fft.fft(fa) * np.fft.fft(np.fft.ifftshift(k)))) * dx
        else:
            dens += fa
    if atoms:
        if b == 0:
            return np.inf
        for v, p in atoms:
            dens += p * stats.norm(a * v, b).pdf(x)
    dens = np.clip(dens, 1e-300, None)
    m = dens > 1e-250
    H = -np.sum(dens[m] * np.log(dens[m])) * dx
    return HG - H


worst = {"gamma": {"k": 4.0}, "sparse": {"q": 0.3}, "impulsive": {"q": 0.3, "nu": 6.0}}
for kind in ("bpsk", "pam4", "uniform", "arcsine", "laplace", "sparse", "impulsive", "gamma", "ternary0", "skew0"):
    par = worst.get(kind, {})
    print(f"{kind:10s} J(b=0)={negentropy(kind, par, 0.0):.4f}  J(b=0.35)={negentropy(kind, par, 0.35):.4f}")
