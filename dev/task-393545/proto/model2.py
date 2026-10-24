"""Tyre-replacement DDC, prototype 2 (tread states, mandatory replacement at the legal limit).

States x = 0..X-1, tread = 8.0 - 0.2 x mm (x = X-1 is 1.6 mm: replacement mandatory).
Money in EUR. Flow cost of keeping worn tyres c(x) (c(0) = 0, non-decreasing). Replacement costs R_i - b_t(x)
(b = bonus paid by the programme in force). Logit shocks scale sigma. Discount beta per month.
"""
import numpy as np

X = 33
TREAD = 8.0 - 0.2 * np.arange(X)


def trans(g):
    F = np.zeros((X, X))
    for x in range(X):
        for j, pj in enumerate(g):
            F[x, min(x + j, X - 1)] += pj
    return F


def bonus_vec(amount, max_tread):
    """bonus for a replacement at state x: paid if tread <= max_tread (mm)"""
    return amount * (TREAD <= max_tread + 1e-9)


def bellman(V, u0, u1, beta, F):
    """one soft Bellman step for K types. u0 (X,), u1 (K, X). Last state: replacement mandatory."""
    EV = V @ F.T
    v0 = u0[None, :] + beta * EV
    v1 = u1 + beta * EV[:, :1]
    v0[:, -1] = -np.inf
    m = np.maximum(v0, v1)
    TV = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))
    p1 = np.exp(v1 - TV)
    return TV, p1


def stationary(c, R, sigma, beta, F, b=None, tol=1e-10):
    R = np.atleast_1d(np.asarray(R, float))
    K = len(R)
    b = np.zeros(X) if b is None else b
    u0 = -np.asarray(c, float) / sigma
    u1 = -(R[:, None] - b[None, :]) / sigma
    V = np.zeros((K, X))
    I = np.eye(X)
    for it in range(60):
        TV, p1 = bellman(V, u0, u1, beta, F)
        if np.abs(TV - V).max() < tol:
            V = TV
            break
        Vn = np.empty_like(V)
        for k in range(K):
            P = (1 - p1[k])[:, None] * F + p1[k][:, None] * F[0][None, :]
            Vn[k] = V[k] - np.linalg.solve(I - beta * P, V[k] - TV[k])
        V = Vn
    TV, p1 = bellman(V, u0, u1, beta, F)
    return V, p1


def window(c, R, sigma, beta, F, V0, bonuses):
    """CCPs for months from the announcement to the last bonus month; bonuses[j] = bonus vector of month j."""
    R = np.atleast_1d(np.asarray(R, float))
    u0 = -np.asarray(c, float) / sigma
    V = V0
    out = []
    for b in bonuses[::-1]:
        V, p1 = bellman(V, u0, -(R[:, None] - b[None, :]) / sigma, beta, F)
        out.append(p1)
    return out[::-1]


def stat_dist(p1k, F):
    P = (1 - p1k)[:, None] * F + p1k[:, None] * F[0][None, :]
    M = np.vstack([P.T - np.eye(X), np.ones(X)])
    rhs = np.zeros(X + 1); rhs[-1] = 1
    pi = np.linalg.lstsq(M, rhs, rcond=None)[0]
    pi = np.clip(pi, 0, None)
    return pi / pi.sum()


def rates(c, R, sigma, beta, F, b=None):
    V, p1 = stationary(c, R, sigma, beta, F, b)
    return np.array([stat_dist(p1[k], F) @ p1[k] for k in range(p1.shape[0])])


def programme_bonuses(A, S, E, amount, max_tread):
    return [bonus_vec(amount, max_tread) if t >= S else np.zeros(X) for t in range(A, E + 1)]


def ccp_path(c, R, sigma, beta, F, T, prog):
    """CCPs for every month 0..T-1 (K, X each). prog = dict(A, S, E, amount, max_tread)"""
    V0, p0 = stationary(c, R, sigma, beta, F)
    wp = window(c, R, sigma, beta, F, V0, programme_bonuses(prog["A"], prog["S"], prog["E"], prog["amount"],
                                                              prog["max_tread"]))
    P = np.empty((T,) + p0.shape)
    for t in range(T):
        P[t] = wp[t - prog["A"]] if prog["A"] <= t <= prog["E"] else p0
    return P, p0


def simulate(rng, N, T, c, Rs, sigma, beta, g, prog):
    F = trans(g)
    uniq, inv = np.unique(Rs, return_inverse=True)
    P, p0 = ccp_path(c, uniq, sigma, beta, F, T, prog)
    x = np.empty((N, T), np.int64)
    d = np.empty((N, T), np.int64)
    cg = np.cumsum(g)
    for k in range(len(uniq)):
        idx = np.where(inv == k)[0]
        x[idx, 0] = rng.choice(X, size=len(idx), p=stat_dist(p0[k], F))
    for t in range(T):
        d[:, t] = rng.random(N) < P[t][inv, x[:, t]]
        if t + 1 < T:
            base = np.where(d[:, t] == 1, 0, x[:, t])
            j = np.minimum(np.searchsorted(cg, rng.random(N) * cg[-1]), len(g) - 1)
            x[:, t + 1] = np.minimum(base + j, X - 1)
    return x, d


def truth_changes(c, Rs, sigma, beta, g, scenarios):
    """relative change of the fleet's long-run replacement rate (average over the vans) per scenario"""
    F = trans(g)
    uniq, inv = np.unique(Rs, return_inverse=True)
    base = rates(c, uniq, sigma, beta, F)[inv].mean()
    out = []
    for sc in scenarios:
        r = rates(c, uniq, sigma, beta, F, bonus_vec(sc["amount"], sc["max_tread"]))[inv].mean()
        out.append(r / base - 1)
    return base, out
