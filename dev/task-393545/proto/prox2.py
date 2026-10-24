"""Proximal CI prototype 2: binary treatment, effect modification by the latent confounder.
Estimators: naive, OLS, OLS+proxies, linear P2SLS, sieve P2SLS (unregularised / ridge, several sizes)."""
import sys
from itertools import combinations_with_replacement
import numpy as np
from scipy.special import expit

seed = int(sys.argv[1]); n = int(sys.argv[2]); case = sys.argv[3]
rng = np.random.default_rng(seed)


def draw(n, rng):
    X = rng.normal(0, 1, (n, 2))
    comp = rng.random(n) < 0.35
    U = np.where(comp, rng.normal(1.0, 0.5, n), rng.normal(-0.55, 0.55, n))
    if case in ("a", "b"):
        Z = 1.3 * np.tanh(1.1 * U) + 0.3 * X[:, 0] + rng.normal(0, 0.45, n)
        W = U + 0.25 * X[:, 1] + rng.normal(0, 0.5, n)
    else:   # nonlinear outcome proxy
        Z = U + 0.3 * X[:, 0] + rng.normal(0, 0.5, n)
        W = np.exp(0.6 * U) + 0.25 * X[:, 1] + rng.normal(0, 0.4, n)
    A = (rng.random(n) < expit(-0.3 + 1.2 * U + 0.5 * Z + 0.3 * X[:, 0] - 0.2 * X[:, 1])).astype(float)
    return X, U, Z, W, A


def mfun(a, U, X):
    if case == "a":
        return 1.0 * U + 0.4 * U ** 2 + 0.3 * X[:, 0] + a * (1.0 - 0.6 * U + 0.2 * X[:, 1])
    if case == "b":
        return 0.8 * np.exp(0.8 * U) + 0.3 * X[:, 0] + a * (0.5 + 0.7 * np.maximum(U, 0))
    if case == "c":
        return U + 0.3 * X[:, 0] + a * (0.8 - 0.5 * U)


X, U, Z, W, A = draw(n, rng)
Y = mfun(A, U, X) + rng.normal(0, 0.6, n)
Xb, Ub, *_ = draw(2_000_000, np.random.default_rng(99))
truth = (mfun(1, Ub, Xb) - mfun(0, Ub, Xb)).mean()
sdY = Y.std()


def poly(cols, deg):
    out = [np.ones(len(cols[0]))]
    for d in range(1, deg + 1):
        for comb in combinations_with_replacement(range(len(cols)), d):
            v = np.ones(len(cols[0]))
            for c in comb:
                v = v * cols[c]
            out.append(v)
    return np.column_stack(out)


def std(v):
    return (v - v.mean()) / v.std()


Ws, Zs = std(W), std(Z)
res = {"naive": Y[A == 1].mean() - Y[A == 0].mean()}
D = np.column_stack([np.ones(n), A, X, A[:, None] * X])
b = np.linalg.lstsq(D, Y, rcond=None)[0]
res["ols"] = b[1] + b[4:6] @ X.mean(0)
Dp = poly([Ws, Zs, X[:, 0], X[:, 1]], 2)


def arm_fit(Phi_cols, Psi_cols, a, hdeg, gdeg, lam):
    sel = A == a
    Phi = poly([c[sel] for c in Phi_cols], hdeg)
    Psi = poly([c[sel] for c in Psi_cols], gdeg)
    m_ = sel.sum()
    G = Psi.T @ Psi / m_
    Pz = np.linalg.solve(G + 1e-9 * np.eye(len(G)), Psi.T @ Phi / m_)
    Ph = Psi @ Pz
    M = Ph.T @ Ph / m_
    reg = lam * np.diag(np.r_[0.0, np.ones(Phi.shape[1] - 1)])
    beta = np.linalg.solve(M + reg, Ph.T @ Y[sel] / m_)
    return poly(Phi_cols, hdeg) @ beta


for nm, proxies in [("ols+proxies", True)]:
    out = []
    for a in (0, 1):
        sel = A == a
        bb = np.linalg.lstsq(Dp[sel], Y[sel], rcond=None)[0]
        out.append(Dp @ bb)
    res[nm] = (out[1] - out[0]).mean()
for hd, gd, lam in [(1, 1, 0), (2, 2, 0), (2, 3, 0), (3, 3, 0), (3, 4, 0), (3, 4, 1e-3), (3, 4, 1e-2), (4, 5, 1e-2)]:
    h1 = arm_fit([Ws, X[:, 0], X[:, 1]], [Zs, X[:, 0], X[:, 1]], 1, hd, gd, lam)
    h0 = arm_fit([Ws, X[:, 0], X[:, 1]], [Zs, X[:, 0], X[:, 1]], 0, hd, gd, lam)
    res[f"p2sls h{hd}g{gd} l{lam}"] = (h1 - h0).mean()
print(f"case {case} seed {seed} n {n} truth ATE {truth:.4f} sdY {sdY:.2f} P(A) {A.mean():.2f}  " +
      "  ".join(f"{k}: {v - truth:+.3f}" for k, v in res.items()))
