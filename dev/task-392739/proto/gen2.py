"""Prototype generator v2: source families with exact unit variance; zero-kurtosis laws (symmetric and
skewed), impulsive heavy-tailed bursts (finite 4th, infinite 8th moment), optional Gaussian blur."""
import numpy as np

KURT0 = ("ternary0", "skew0")
FAMILIES = ("bpsk", "pam4", "uniform", "arcsine", "laplace", "sparse", "impulsive", "gamma", "ternary0", "skew0")


def base(kind, n, g, par):
    if kind == "bpsk":
        return g.choice([-1.0, 1.0], n)
    if kind == "pam4":
        return g.choice([-3.0, -1.0, 1.0, 3.0], n) / np.sqrt(5)
    if kind == "uniform":
        return g.uniform(-np.sqrt(3), np.sqrt(3), n)
    if kind == "arcsine":
        return np.sqrt(2) * np.sin(g.uniform(0, 2 * np.pi, n))
    if kind == "laplace":
        return g.laplace(size=n) / np.sqrt(2)
    if kind == "sparse":                      # Bernoulli(q) x Gaussian
        q = par["q"]
        return g.standard_normal(n) * (g.random(n) < q) / np.sqrt(q)
    if kind == "impulsive":                   # Bernoulli(q) x Student t(nu), nu in (4, 8]
        q, nu = par["q"], par["nu"]
        return g.standard_t(nu, n) * (g.random(n) < q) / np.sqrt(q * nu / (nu - 2))
    if kind == "gamma":                       # skewed
        k = par["k"]
        return (g.gamma(k, size=n) - k) / np.sqrt(k)
    if kind == "ternary0":                    # P(0) = 2/3: third and fourth cumulants vanish
        return g.choice([-1.0, 0.0, 1.0], n, p=[1 / 6, 2 / 3, 1 / 6]) * np.sqrt(3)
    if kind == "skew0":                       # two-point law, fourth cumulant 0, skewness sqrt 2
        p = (1 - np.sqrt(1 / 3)) / 2
        hi, lo = np.sqrt((1 - p) / p), -np.sqrt(p / (1 - p))
        return np.where(g.random(n) < p, hi, lo)
    raise ValueError(kind)


def draw_params(kind, g):
    par = {}
    if kind == "sparse":
        par["q"] = float(g.uniform(0.1, 0.3))
    if kind == "impulsive":
        par["q"] = float(g.uniform(0.1, 0.3))
        par["nu"] = float(g.uniform(6.0, 8.0))
    if kind == "gamma":
        par["k"] = float(g.uniform(1.0, 2.5))
    atomic = kind in ("bpsk", "pam4", "ternary0", "skew0", "sparse", "impulsive")
    par["blur"] = float(g.uniform(0.0, 0.2)) if atomic and g.random() < 0.6 else 0.0
    par["scale"] = float(g.uniform(0.8, 1.25))
    return par


def source(kind, n, g, par):
    b = par["blur"]
    s = np.sqrt(1 - b * b) * base(kind, n, g, par) + b * g.standard_normal(n)
    return par["scale"] * s


def mixing(d, r, g, min_angle_deg):
    while True:
        A = g.standard_normal((d, r))
        A /= np.linalg.norm(A, axis=0)
        G = np.abs(A.T @ A)
        np.fill_diagonal(G, 0)
        if np.degrees(np.arccos(G.max())) >= min_angle_deg:
            return A


def make(seed, d=5, r=7, T=400_000, kinds=None, noise=(0.03, 0.3), min_angle=25.0, n_kurt0=None):
    g = np.random.default_rng(seed)
    A = mixing(d, r, g, min_angle)
    if kinds is None:
        nk = int(g.integers(1, 3)) if n_kurt0 is None else n_kurt0
        others = [f for f in FAMILIES if f not in KURT0]
        kinds = [str(x) for x in g.choice(KURT0, nk)] + [str(x) for x in g.choice(others, r - nk)]
        kinds = [kinds[i] for i in g.permutation(r)]
    pars = [draw_params(k, g) for k in kinds]
    S = np.stack([source(k, T, g, p) for k, p in zip(kinds, pars)])
    Q, _ = np.linalg.qr(g.standard_normal((d, d)))
    lam = g.uniform(noise[0], noise[1], d)
    N = (Q * np.sqrt(lam)) @ g.standard_normal((d, T))
    X = (A @ S + N).T.astype(np.float32)
    return X, A, kinds, pars
