"""Prototype generator: dynamic logit with misclassified reports, heterogeneity alpha, persistent W chain."""
import numpy as np
from scipy.stats import norm


def F(z):
    return 1.0 / (1.0 + np.exp(-z))


def stat_dist(P):
    w, v = np.linalg.eig(P.T)
    p = np.real(v[:, np.argmin(abs(w - 1))])
    p = np.clip(p / p.sum(), 0, None)
    return p / p.sum()


def w_chain(kind):
    """Return (levels, P, pi) of a finite-state stationary Markov chain, mean shifted to 0."""
    if kind == "switch2":            # two regimes
        lv = np.array([-1.3, 1.1]); q = 0.06
        P = np.array([[1 - q * 0.9, q * 0.9], [q * 1.1, 1 - q * 1.1]])
    elif kind == "ar15":             # Tauchen-discretised AR(1), rho 0.9, sd 1.2
        n, rho, sd = 15, 0.90, 1.2
        lv = np.linspace(-2.6, 2.6, n); h = lv[1] - lv[0]
        se = sd * np.sqrt(1 - rho ** 2); P = np.zeros((n, n))
        for i in range(n):
            m = rho * lv[i]; cdf = norm.cdf((lv - m + h / 2) / se)
            P[i] = np.diff(np.r_[0, cdf[:-1], 1])
    elif kind == "twoscale":         # slow 2-state x fast 3-level redraw
        a = np.array([-0.9, 0.9]); qa = 0.015
        Pa = np.array([[1 - qa, qa], [qa, 1 - qa]])
        b = np.array([-1.0, 0.0, 1.0]); pb = np.array([0.3, 0.4, 0.3]); qb = 0.18
        Pb = (1 - qb) * np.eye(3) + qb * np.tile(pb, (3, 1))
        lv = (a[:, None] + b[None, :]).ravel(); P = np.kron(Pa, Pb)
    elif kind == "skewjump":         # rare deep troughs, redraw from stationary marginal
        lv = np.array([-2.4, -0.4, 0.5, 1.2]); pm = np.array([0.12, 0.3, 0.38, 0.2]); q = 0.12
        P = (1 - q) * np.eye(4) + q * np.tile(pm, (4, 1))
    elif kind == "none":
        lv = np.array([0.0]); P = np.ones((1, 1))
    pi = stat_dist(P); lv = lv - pi @ lv
    return lv, P, pi


def lag1corr(lv, P, pi):
    m = pi @ lv; v = pi @ (lv - m) ** 2
    return float((pi * (lv - m)) @ P @ (lv - m) / v) if v > 0 else 1.0


def alpha_law(kind):
    """Return (support, weights) of a fine discretisation of the alpha law."""
    x = np.linspace(-6, 6, 241)
    if kind == "normal":
        w = np.exp(-0.5 * ((x - 1.6) / 1.1) ** 2)
    elif kind == "bimodal":
        w = 0.35 * np.exp(-0.5 * ((x + 0.2) / 0.6) ** 2) / 0.6 + 0.65 * np.exp(-0.5 * ((x - 2.6) / 0.7) ** 2) / 0.7
    elif kind == "points3":
        x = np.array([-0.5, 1.5, 3.2]); w = np.array([0.2, 0.5, 0.3])
    elif kind == "skew":
        z = (x - 2.8) / 1.3; w = np.exp(-0.5 * z ** 2) * (1 + np.tanh(-2.0 * z))
    return x, w / w.sum()


def truth_delta(gamma, ax, aw, lv, pi):
    s = ax[:, None] + lv[None, :]
    return float(aw @ (F(s + gamma) - F(s)) @ pi)


def simulate(seed, N, T, gamma, beta, e0, e1, akind, wkind, px=0.3, burn=150):
    rng = np.random.default_rng(seed)
    ax, aw = alpha_law(akind); lv, P, pi = w_chain(wkind)
    alpha = rng.choice(ax, size=N, p=aw)
    cP = np.cumsum(P, axis=1)
    j = rng.choice(len(lv), size=N, p=pi)
    s = (rng.random(N) < F(alpha + lv[j])).astype(int)
    S = np.zeros((N, T + 1), int); X = np.zeros((N, T + 1), int)
    for t in range(-burn, T + 1):
        u = rng.random(N); j = np.minimum((u[:, None] > cP[j]).sum(1), len(lv) - 1)
        x = (rng.random(N) < px).astype(int)
        s = (rng.random(N) < F(alpha + lv[j] + beta * x + gamma * s)).astype(int)
        if t >= 0:
            S[:, t] = s; X[:, t] = x
    flip = rng.random((N, T + 1))
    R = np.where(S == 1, (flip >= e1).astype(int), (flip < e0).astype(int))
    return R, X, S, dict(gamma=gamma, delta=truth_delta(gamma, ax, aw, lv, pi), corr1=lag1corr(lv, P, pi),
                         wsd=float(np.sqrt(pi @ lv ** 2)), emp=float(S.mean()))
