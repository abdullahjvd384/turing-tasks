"""Proximal causal inference prototype: continuous dose A, latent U, proxies Z (treatment side), W (outcome side).
Truth: E[Y(a)] = E[m(a, U, X)] by construction. Estimators: OLS, OLS+proxies, linear P2SLS, sieve P2SLS."""
import sys
import numpy as np

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
case = sys.argv[3] if len(sys.argv) > 3 else "a"
doses = np.array([1.0, 2.0, 3.0])


def draw(n, rng):
    X = rng.normal(0, 1, (n, 2))
    comp = rng.random(n) < 0.4
    U = np.where(comp, rng.normal(0.9, 0.5, n), rng.normal(-0.6, 0.6, n))
    Z = 1.2 * np.tanh(1.2 * U) + 0.3 * X[:, 0] + rng.normal(0, 0.45, n)
    W = 1.0 * U + 0.3 * X[:, 1] + rng.normal(0, 0.5, n)
    A = 2.0 + 0.6 * U + 0.4 * Z + 0.3 * X[:, 0] - 0.2 * X[:, 1] + rng.normal(0, 0.6, n)
    return X, U, Z, W, A


def m(A, U, X):
    if case == "a":   # Emax dose effect, interaction with U, quadratic U
        return 2.0 * A / (1 + 0.5 * A) - 0.4 * A * U + 1.0 * U + 0.5 * U ** 2 + 0.3 * X[:, 0] - 0.2 * X[:, 1]
    if case == "b":   # exponential confounding
        return 1.5 * np.log1p(A ** 2) + 0.8 * np.exp(0.7 * U) - 0.3 * A * U + 0.3 * X[:, 0]


X, U, Z, W, A = draw(n, rng)
Y = m(A, U, X) + rng.normal(0, 0.5, n)
Xb, Ub, *_ = draw(2_000_000, np.random.default_rng(99))
mu = np.array([m(np.full(len(Ub), a), Ub, Xb).mean() for a in doses])
truth = np.diff(mu)
print(f"case {case} n {n}: truth contrasts {np.round(truth, 4)}  corr(Z,U) {np.corrcoef(Z, U)[0,1]:.2f} corr(W,U) {np.corrcoef(W, U)[0,1]:.2f}")


def poly(cols, deg):
    """all monomials up to total degree deg"""
    from itertools import combinations_with_replacement
    out = [np.ones(len(cols[0]))]
    for d in range(1, deg + 1):
        for comb in combinations_with_replacement(range(len(cols)), d):
            v = np.ones(len(cols[0]))
            for c in comb:
                v = v * cols[c]
            out.append(v)
    return np.column_stack(out)


def ols_effect(design_fn):
    D = design_fn(A)
    b = np.linalg.lstsq(D, Y, rcond=None)[0]
    mus = [design_fn(np.full(n, a)) @ b for a in doses]
    return np.diff([mm.mean() for mm in mus])


r = {}
r["ols"] = ols_effect(lambda a: poly([a, X[:, 0], X[:, 1]], 2))
r["ols+proxies"] = ols_effect(lambda a: poly([a, X[:, 0], X[:, 1], W, Z], 2))


def p2sls(hdeg, gdeg, lam=0.0):
    """h(W, A, X) basis of degree hdeg; instruments g(Z, A, X) degree gdeg; 2SLS with ridge lam"""
    Phi = poly([W, A, X[:, 0], X[:, 1]], hdeg)
    Psi = poly([Z, A, X[:, 0], X[:, 1]], gdeg)
    # 2SLS: project Phi on Psi
    G = Psi.T @ Psi / n
    Pz = np.linalg.solve(G + 1e-8 * np.eye(G.shape[0]), Psi.T @ Phi / n)
    Phihat = Psi @ Pz
    M = Phihat.T @ Phihat / n + lam * np.eye(Phi.shape[1])
    b = np.linalg.solve(M, Phihat.T @ Y / n)
    mus = [poly([W, np.full(n, a), X[:, 0], X[:, 1]], hdeg) @ b for a in doses]
    return np.diff([mm.mean() for mm in mus])


r["p2sls_linear"] = p2sls(1, 1)
for hd, gd in [(2, 2), (2, 3), (3, 3), (3, 4)]:
    r[f"p2sls_h{hd}g{gd}"] = p2sls(hd, gd)
for k, v in r.items():
    print(f"  {k:14s} est {np.round(v, 4)} err {np.round(v - truth, 4)}")
