"""Strongest generic control: flexible reduced-form replacement model (no optimisation model).

logit P(replace | tread, month) = spline(tread) + a * bonus_now + b * (bonus_now x spline basis) +
                                  dummies for months before / after the programme (anticipation, pull-forward)
The permanent scheme is predicted by setting bonus_now to the scheme's bonus in every month (the programme-timing
dummies off), then computing the stationary distribution of the implied tread chain."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def basis(xv, X, df):
    knots = np.linspace(0, X - 2, df)
    B = [np.ones_like(xv, float)]
    for k in knots[1:-1]:
        B.append(np.maximum(xv - k, 0.0))
    B.append(xv.astype(float))
    return np.stack(B, 1)


def fit_predict(x, d, prog, scenarios, X, F, df=6, tread=None):
    N, T = x.shape
    A, S, E = prog["A"], prog["S"], prog["E"]
    tr = tread if tread is not None else 8.0 - 0.2 * np.arange(X)
    xv = x.ravel(); dv = d.ravel(); tv = np.repeat(np.arange(T)[None], N, 0).ravel()
    keep = xv < X - 1                                    # forced replacements carry no information
    xv, dv, tv = xv[keep], dv[keep], tv[keep]
    elig = (tr[xv] <= prog["max_tread"] + 1e-9) & (tv >= S) & (tv <= E)
    bon = prog["amount"] * elig / 100.0
    Bx = basis(xv, X, df)
    pre = ((tv >= A) & (tv < S)).astype(float)
    post = ((tv > E) & (tv <= E + 6)).astype(float)
    Z = np.column_stack([Bx, bon[:, None] * Bx, pre[:, None] * Bx, post[:, None] * Bx])

    def nll(w):
        eta = Z @ w
        return -(dv * eta - np.logaddexp(0, eta)).sum(), -(Z.T @ (dv - expit(eta)))
    w = minimize(nll, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 5000}).x
    nb = Bx.shape[1]

    def chain_rate(bvec):
        xs = np.arange(X)
        Bs = basis(xs, X, df)
        eta = Bs @ w[:nb] + (bvec / 100.0)[:, None].ravel() * (Bs @ w[nb:2 * nb])
        p = expit(eta); p[-1] = 1.0
        P = F + p[:, None] * (np.tile(F[0], (X, 1)) - F)
        M = np.vstack([P.T - np.eye(X), np.ones(X)])
        rhs = np.zeros(X + 1); rhs[-1] = 1
        pi = np.clip(np.linalg.lstsq(M, rhs, rcond=None)[0], 0, None); pi /= pi.sum()
        return pi @ p, pi
    r0, pi0 = chain_rate(np.zeros(X))
    out = []
    for s in scenarios:
        bvec = s["amount"] * (tr <= s["max_tread"] + 1e-9)
        out.append(chain_rate(bvec))
    return r0, pi0, out
