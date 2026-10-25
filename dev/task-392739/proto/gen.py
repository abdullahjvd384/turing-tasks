"""Prototype generator: overcomplete instantaneous mixtures, non-Gaussian sources of many forms,
spatially coloured Gaussian noise."""
import numpy as np

FAMILIES = ["laplace", "uniform", "bpsk", "ternary0", "t5", "skew0", "arcsine", "gamma2", "pam4",
            "bern_gauss", "smooth_ternary0", "t6"]


def source(kind, n, g):
    """unit-variance source samples"""
    if kind == "laplace":
        return g.laplace(size=n) / np.sqrt(2)
    if kind == "uniform":
        return g.uniform(-np.sqrt(3), np.sqrt(3), n)
    if kind == "bpsk":
        return g.choice([-1.0, 1.0], n)
    if kind == "ternary0":  # P(0)=2/3: excess kurtosis exactly 0
        return g.choice([-1.0, 0.0, 1.0], n, p=[1 / 6, 2 / 3, 1 / 6]) * np.sqrt(3)
    if kind in ("t5", "t6"):
        nu = 5.0 if kind == "t5" else 6.0
        return g.standard_t(nu, n) / np.sqrt(nu / (nu - 2))
    if kind == "skew0":  # two-point law with excess kurtosis exactly 0 (skewness sqrt 2)
        p = (1 - np.sqrt(1 / 3)) / 2
        hi, lo = np.sqrt((1 - p) / p), -np.sqrt(p / (1 - p))
        return np.where(g.random(n) < p, hi, lo)
    if kind == "arcsine":
        return np.sqrt(2) * np.sin(g.uniform(0, 2 * np.pi, n))
    if kind == "gamma2":
        return (g.gamma(2.0, size=n) - 2.0) / np.sqrt(2.0)
    if kind == "pam4":
        return g.choice([-3.0, -1.0, 1.0, 3.0], n) / np.sqrt(5)
    if kind == "bern_gauss":
        return g.standard_normal(n) * (g.random(n) < 0.15) / np.sqrt(0.15)
    if kind == "smooth_ternary0":
        # 2/3 N(0,s^2) + 1/6 N(+-c, s^2); kurtosis zero when c^4/3 = ... solved numerically below
        s = 0.35
        # moments: m2 = s^2 + c^2/3, m4 = 3 s^4 + 2 s^2 c^2 + c^4/3 ; need m4 = 3 m2^2
        # 3 s^4 + 2 s^2 c^2 + c^4/3 = 3 (s^4 + 2 s^2 c^2/3 + c^4/9) -> c^4/3 = c^4/3 ... identity?
        raise NotImplementedError
    raise ValueError(kind)


def mixing(d, r, g, min_angle_deg):
    while True:
        A = g.standard_normal((d, r))
        A /= np.linalg.norm(A, axis=0)
        G = np.abs(A.T @ A)
        np.fill_diagonal(G, 0)
        if np.degrees(np.arccos(G.max())) >= min_angle_deg:
            return A


def make(seed, d=6, r=10, T=300_000, kinds=None, noise=(0.05, 0.25), min_angle=20.0):
    g = np.random.default_rng(seed)
    A = mixing(d, r, g, min_angle)
    if kinds is None:
        fam = [f for f in FAMILIES if f != "smooth_ternary0"]
        kinds = list(g.choice(fam, r))
    S = np.stack([source(k, T, g) for k in kinds])
    Q, _ = np.linalg.qr(g.standard_normal((d, d)))
    lam = g.uniform(noise[0], noise[1], d)
    N = (Q * np.sqrt(lam)) @ g.standard_normal((d, T))
    X = (A @ S + N).T.astype(np.float32)
    return X, A, kinds
