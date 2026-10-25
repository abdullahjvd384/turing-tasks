import numpy as np
from scipy import stats, optimize

x = np.linspace(-12, 12, 48001)


def cdf(kind):
    if kind == "laplace":
        return stats.laplace(scale=1 / np.sqrt(2)).cdf(x)
    if kind == "uniform":
        return stats.uniform(-np.sqrt(3), 2 * np.sqrt(3)).cdf(x)
    if kind == "bpsk":
        return 0.5 * (x >= -1) + 0.5 * (x >= 1)
    if kind == "ternary0":
        c = np.sqrt(3)
        return (x >= -c) / 6 + (x >= 0) * 2 / 3 + (x >= c) / 6
    if kind.startswith("t"):
        nu = float(kind[1:])
        return stats.t(nu, scale=1 / np.sqrt(nu / (nu - 2))).cdf(x)
    if kind == "skew0":
        p = (1 - np.sqrt(1 / 3)) / 2
        hi, lo = np.sqrt((1 - p) / p), -np.sqrt(p / (1 - p))
        return (1 - p) * (x >= lo) + p * (x >= hi)
    if kind == "arcsine":
        return stats.arcsine(loc=-np.sqrt(2), scale=2 * np.sqrt(2)).cdf(x)
    if kind == "gamma2":
        return stats.gamma(2.0, loc=-2 / np.sqrt(2), scale=1 / np.sqrt(2)).cdf(x)
    if kind == "pam4":
        v = np.array([-3, -1, 1, 3]) / np.sqrt(5)
        return sum((x >= a) / 4 for a in v)
    if kind == "bern_gauss":
        q = 0.15
        return (1 - q) * (x >= 0) + q * stats.norm(scale=1 / np.sqrt(q)).cdf(x)
    raise ValueError(kind)


def ks_to_gauss(F):
    def f(p):
        m, ls = p
        G = stats.norm(m, np.exp(ls)).cdf(x)
        # sup over both one-sided limits at jumps: evaluate F and F(x-)
        Fm = np.concatenate([[0], F[:-1]])
        return max(np.max(np.abs(F - G)), np.max(np.abs(Fm - G)))
    best = min((optimize.minimize(f, [m0, ls0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-7})
                for m0 in (-0.3, 0, 0.3) for ls0 in (-0.5, 0, 0.3)), key=lambda r: r.fun)
    return best.fun


for k in ["laplace", "uniform", "bpsk", "ternary0", "t4.5", "t5", "t6", "skew0", "arcsine", "gamma2", "pam4",
          "bern_gauss"]:
    print(f"{k:12s} KS to nearest Gaussian = {ks_to_gauss(cdf(k)):.4f}")
