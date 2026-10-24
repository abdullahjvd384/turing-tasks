"""Prototype: fleet engine replacement (dynamic discrete choice) with an announced temporary subsidy.

Money in thousand EUR, time in months. State x in 0..X-1 (wear bin). Each month: keep (cost c(x)) or replace
(cost R_i - s_t(x), then wear restarts from 0). Gumbel shocks with scale sigma. Discount beta per month.
A subsidy is a vector over x (amount paid for a replacement at wear x).
"""
import numpy as np

X = 40


def trans(g):
    """Keep-transition matrix F[x, x'] for wear increments g[j] (capped at X-1)."""
    F = np.zeros((X, X))
    for x in range(X):
        for j, pj in enumerate(g):
            F[x, min(x + j, X - 1)] += pj
    return F


def subvec(s, xe=0):
    return s * (np.arange(X) >= xe)


def _bellman(V, u0, u1, beta, F):
    EV = V @ F.T
    v0 = u0[None, :] + beta * EV
    v1 = u1 + beta * EV[:, :1]
    m = np.maximum(v0, v1)
    TV = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))
    p1 = 1.0 / (1.0 + np.exp(v0 - v1))
    return TV, p1


def solve_stationary(c, R, sigma, beta, F, s=None, tol=1e-11):
    """Stationary soft value V[k, x] (sigma units) and replacement CCP p1[k, x] for types R[k];
    s = subsidy vector over x (None: no subsidy)."""
    R = np.atleast_1d(np.asarray(R, float))
    K = len(R)
    s = np.zeros(X) if s is None else np.broadcast_to(np.asarray(s, float), (X,))
    u0 = -np.asarray(c, float) / sigma
    u1 = -(R[:, None] - s[None, :]) / sigma
    V = np.zeros((K, X))
    I = np.eye(X)
    for it in range(100):
        TV, p1 = _bellman(V, u0, u1, beta, F)
        if np.abs(TV - V).max() < tol:
            V = TV
            break
        Vn = np.empty_like(V)
        for k in range(K):
            P = (1 - p1[k])[:, None] * F + p1[k][:, None] * F[0][None, :]
            Vn[k] = V[k] - np.linalg.solve(I - beta * P, V[k] - TV[k])
        V = Vn
    _, p1 = _bellman(V, u0, u1, beta, F)
    return V, p1


def window_ccps(c, R, sigma, beta, F, V0, subs):
    """CCPs for the months of an announced programme: subs = list of subsidy vectors, one per month from the
    announcement to the last subsidised month; after it the stationary no-subsidy value V0 applies."""
    R = np.atleast_1d(np.asarray(R, float))
    u0 = -np.asarray(c, float) / sigma
    Vn = V0.copy()
    out = []
    for s in subs[::-1]:
        u1 = -(R[:, None] - np.asarray(s)[None, :]) / sigma
        Vn, p1 = _bellman(Vn, u0, u1, beta, F)
        out.append(p1)
    return out[::-1]


def stationary_dist(p1k, F):
    P = (1 - p1k)[:, None] * F + p1k[:, None] * F[0][None, :]
    n = P.shape[0]
    M = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1); b[-1] = 1
    return np.linalg.lstsq(M, b, rcond=None)[0]


def longrun_rate(c, R, sigma, beta, F, s=None):
    V, p1 = solve_stationary(c, R, sigma, beta, F, s)
    return np.array([stationary_dist(p1[k], F) @ p1[k] for k in range(p1.shape[0])])


def programme(T, A, S, E, s_amt, xe):
    """per-month subsidy vectors for months A..E (indices); subsidy s_amt for x >= xe in months S..E"""
    return [subvec(s_amt, xe) if S <= t <= E else np.zeros(X) for t in range(A, E + 1)]


def all_ccps(c, R, sigma, beta, F, T, A, S, E, s_amt, xe):
    V0, p0 = solve_stationary(c, R, sigma, beta, F)
    wp = window_ccps(c, R, sigma, beta, F, V0, programme(T, A, S, E, s_amt, xe))
    P = np.empty((T,) + p0.shape)
    for t in range(T):
        P[t] = wp[t - A] if A <= t <= E else p0
    return P, p0


def simulate(rng, N, T, c, Rs, sigma, beta, g, A, S, E, s_amt, xe):
    """Panel x[i,t], d[i,t], t = 0..T-1. Fleet stationary under the no-subsidy policy at t = 0."""
    F = trans(g)
    uniq, inv = np.unique(Rs, return_inverse=True)
    P, p0 = all_ccps(c, uniq, sigma, beta, F, T, A, S, E, s_amt, xe)
    x = np.empty((N, T), np.int64)
    d = np.empty((N, T), np.int64)
    cg = np.cumsum(g)
    for k in range(len(uniq)):
        pi = np.clip(stationary_dist(p0[k], F), 0, None)
        idx = np.where(inv == k)[0]
        x[idx, 0] = rng.choice(X, size=len(idx), p=pi / pi.sum())
    for t in range(T):
        pr = P[t][inv, x[:, t]]
        d[:, t] = rng.random(N) < pr
        if t + 1 < T:
            base = np.where(d[:, t] == 1, 0, x[:, t])
            j = np.searchsorted(cg, rng.random(N) * cg[-1])
            x[:, t + 1] = np.minimum(base + j, X - 1)
    return x, d
