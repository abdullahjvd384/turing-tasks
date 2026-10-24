"""Exp 2: heterogeneous replacement costs; homogeneous pseudo-true fit (pooled likelihood, infinite data).
Counterfactuals: permanent subsidy s (uniform), targeted subsidy (only x >= xt), transition change."""
import sys
import numpy as np
from scipy.optimize import minimize
from ddc import X, trans, solve_stationary, window_ccps, stationary_dist

g = np.array([0.15, 0.45, 0.30, 0.10])
F = trans(g)
xs = np.arange(X)
T, A, S, E, s_amt = 84, 36, 42, 47, 4.0
beta_true, sig_true = 0.98, 1.0
case = sys.argv[1] if len(sys.argv) > 1 else "two"
if case == "two":
    c_true = 0.06 * xs + 0.003 * xs ** 2
    Rk, wk = np.array([7.0, 16.0]), np.array([0.5, 0.5])
elif case == "wide":
    c_true = 0.06 * xs + 0.003 * xs ** 2
    Rk = np.linspace(5, 20, 16); wk = np.ones(16) / 16
elif case == "skew":
    c_true = 0.06 * xs + 0.003 * xs ** 2
    Rk, wk = np.array([6.0, 12.0, 24.0]), np.array([0.2, 0.5, 0.3])


def all_ccps(c, R, sigma, beta):
    V0, p0 = solve_stationary(c, R, sigma, beta, F)
    sub = np.zeros(T); sub[S:E + 1] = s_amt
    wp = window_ccps(c, R, sigma, beta, F, V0, sub, A, E)
    P = np.empty((T, len(np.atleast_1d(R)), X))
    for t in range(T):
        P[t] = wp[t - A] if A <= t <= E else p0
    return P, p0


def cf_rates(c, R, w, sigma, beta, s=0.0, xt=0, Fc=None):
    """long-run fleet rate with subsidy s for states >= xt; Fc = counterfactual keep transition"""
    Fc = F if Fc is None else Fc
    R = np.atleast_1d(R)
    # targeted subsidy: replacement payoff depends on x: solve with state-dependent u1
    u0 = -c / sigma
    out = []
    for k in range(len(R)):
        u1 = -(R[k] - s * (xs >= xt)) / sigma
        V = np.zeros(X)
        for it in range(200):
            EV = Fc @ V
            v0 = u0 + beta * EV
            v1 = u1 + beta * EV[0]
            mm = np.maximum(v0, v1)
            TV = mm + np.log(np.exp(v0 - mm) + np.exp(v1 - mm))
            p1 = 1 / (1 + np.exp(v0 - v1))
            if np.abs(TV - V).max() < 1e-12:
                break
            P = (1 - p1)[:, None] * Fc + p1[:, None] * Fc[0][None, :]
            V = V - np.linalg.solve(np.eye(X) - beta * P, V - TV)
        pi = stationary_dist(p1, Fc)
        out.append(pi @ p1)
    return np.dot(w, out)


P_true, p0_true = all_ccps(c_true, Rk, sig_true, beta_true)
K = len(Rk)
mk = np.empty((T, K, X))
for k in range(K):
    mk[0, k] = stationary_dist(p0_true[k], F)
for t in range(T - 1):
    for k in range(K):
        Pm = (1 - P_true[t, k])[:, None] * F + P_true[t, k][:, None] * F[0][None, :]
        mk[t + 1, k] = mk[t, k] @ Pm
m = np.einsum("k,tkx->tx", wk, mk)
pbar = np.einsum("k,tkx,tkx->tx", wk, mk, P_true) / m
N = 3000.0
knots = np.arange(0, X, 4)
kn = np.concatenate([knots, [X - 1]])


def unpack(th):
    inc = np.exp(th[:len(knots)])
    c = np.interp(xs, kn, np.concatenate([[0], np.cumsum(inc * np.diff(kn))]))
    return c, np.exp(th[len(knots)]), np.exp(th[len(knots) + 1])


def negll(th, beta):
    c, R, sig = unpack(th)
    P, _ = all_ccps(c, [R], sig, beta)
    P = np.clip(P[:, 0], 1e-12, 1 - 1e-12)
    return -N * np.sum(m * (pbar * np.log(P) + (1 - pbar) * np.log(1 - P)))


Fslow = trans(np.array([0.30, 0.45, 0.20, 0.05]))
cfs = [("s=4", dict(s=4.0)), ("s=2", dict(s=2.0)), ("tgt s=4 x>=20", dict(s=4.0, xt=20)), ("slow wear", dict(Fc=Fslow))]
base = cf_rates(c_true, Rk, wk, sig_true, beta_true)
print(case, "truth base rate", round(base, 5), " ".join(f"{n}: {cf_rates(c_true, Rk, wk, sig_true, beta_true, **kw)/base-1:+.4f}" for n, kw in cfs))
nk = len(knots)
th0 = np.concatenate([np.log(np.full(nk, 0.15)), [np.log(10.0), np.log(1.0)]])
Pc = np.clip(pbar, 1e-12, 1 - 1e-12)
ent = -N * np.sum(m * (pbar * np.log(Pc) + (1 - pbar) * np.log(1 - Pc)))
for beta in [0.95, 0.98, 0.99]:
    r = minimize(negll, th0, args=(beta,), method="L-BFGS-B", options={"maxiter": 3000})
    c, R, sig = unpack(r.x)
    b = cf_rates(c, [R], [1.0], sig, beta)
    print(f"homog beta {beta}: excess {r.fun-ent:8.2f} R {R:.2f} sig {sig:.2f} base {b:.5f} " +
          " ".join(f"{n}: {cf_rates(c, [R], [1.0], sig, beta, **kw)/b-1:+.4f}" for n, kw in cfs))
