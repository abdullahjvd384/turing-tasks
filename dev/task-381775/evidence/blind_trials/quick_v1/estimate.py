#!/usr/bin/env python3
"""Mean of the true-effect distribution G under unknown selective publication p(t).

Semi-parametric maximum likelihood for the published (y, s) pairs:
  G  = point masses on a fine grid (NPMLE weights),
  p  = step function of t = y/s on fine bins, constrained to [0.1, 1] (relative),
       with a total-variation penalty on log p,
  f(s) (standard-error density among all studies run) = power law s^-gamma on
       [0.1, 0.5]; gamma is free by default.
mode="cond" drops f(s) and uses only the likelihood of y given s.
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr, logsumexp


def fit(y, s, dtheta=0.05, dt=0.25, n_s=80, maxiter=4000, lam=3.0, qt=0.01,
        mode="fixed", gamma0=1.0, pfix=None, edges_in=None):
    n = len(y)
    t = y / s
    lo = min(-1.5, np.quantile(y, 0.001) - 0.3)
    hi = max(2.5, np.quantile(y, 0.999) + 0.3)
    theta = np.arange(lo, hi + 1e-9, dtheta)
    tl = max(2.0, min(8.0, -np.quantile(t, qt)))
    th = max(3.0, min(14.0, np.quantile(t, 1 - qt)))
    inner = np.arange(-np.ceil(tl / dt) * dt, np.ceil(th / dt) * dt + 1e-9, dt)
    edges = np.concatenate([[-np.inf], inner, [np.inf]]) if edges_in is None else edges_in
    J = len(edges) - 1
    K = len(theta)
    b = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, J - 1)
    cnt = np.bincount(b, minlength=J).astype(float)
    A = np.exp(-0.5 * ((y[:, None] - theta[None, :]) / s[:, None]) ** 2) / s[:, None]
    s_lo, s_hi = min(0.1, s.min()), max(0.5, s.max())
    ls = np.linspace(np.log(s_lo), np.log(s_hi), n_s)
    sg = np.exp(ls)
    B = np.diff(ndtr(edges[None, None, :] - theta[None, :, None] / sg[:, None, None]), axis=2)
    if mode == "cond":
        gi = np.abs(np.log(s)[:, None] - ls[None, :]).argmin(1)
        ng = np.bincount(gi, minlength=n_s).astype(float)
    else:
        om = np.full(n_s, ls[1] - ls[0])
        om[[0, -1]] *= 0.5
        sum_ls = np.log(s).sum()

    def nll(x):
        z = x[:K]
        lp = x[K:K + J]
        gam = x[K + J]
        w = np.exp(z - logsumexp(z))
        p = np.exp(lp)
        num = A @ w
        Bp = B @ p
        den = Bp @ w
        wB = np.einsum("k,gkj->gj", w, B)
        if mode == "cond":
            c = ng / den
            f = cnt @ lp + np.log(num).sum() - ng @ np.log(den)
            gg = 0.0
        else:
            c0 = om * sg ** (1.0 - gam)
            Z = c0 @ den
            c = n * c0 / Z
            f = cnt @ lp + np.log(num).sum() - gam * sum_ls - n * np.log(Z)
            gg = -sum_ls + (c * ls) @ den
        gw = (1.0 / num) @ A - c @ Bp
        gz = w * (gw - w @ gw)
        glp = cnt - p * (c @ wB)
        d = np.diff(lp)
        r_ = np.sqrt(d * d + 1e-4)
        gd = lam * d / r_
        gp = np.zeros(J)
        gp[1:] += gd
        gp[:-1] -= gd
        return -f + lam * r_.sum(), np.concatenate([-gz, -glp + gp, [-gg]])

    x0 = np.concatenate([np.zeros(K), np.full(J, -0.5), [gamma0]])
    bp = [(np.log(0.1), 0.0)] * J
    if pfix is not None:
        mid = np.concatenate([[edges[1] - 5], 0.5 * (edges[1:-2] + edges[2:-1]), [edges[-2] + 5]])
        v = np.log(pfix(mid))
        x0[K:K + J] = v
        bp = [(a_, a_) for a_ in v]
    bg = [(-3.0, 5.0)] if mode == "free" else [(gamma0, gamma0)]
    r = minimize(nll, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * K + bp + bg,
                 options={"maxiter": maxiter, "maxfun": maxiter * 2, "ftol": 1e-12, "gtol": 1e-7, "maxcor": 30})
    z = r.x[:K]
    w = np.exp(z - logsumexp(z))
    r.gamma = r.x[K + J]
    return float(w @ theta), theta, w, edges, np.exp(r.x[K:K + J]), r


def fit2(y, s, lam=10.0, thr=0.05, lam2=0.0, **kw):
    """TV-penalised fit to locate the structure of p, then refit with adjacent
    near-equal bins merged and no (or little) penalty, to remove the shrinkage."""
    m1, theta, w, edges, p, r = fit(y, s, lam=lam, **kw)
    lp = np.log(p)
    keep = np.concatenate([[True], np.abs(np.diff(lp)) > thr, [True]])
    e2 = edges[keep]
    out = fit(y, s, lam=lam2, edges_in=e2, **kw)
    return out + (m1,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    d = pd.read_csv(os.path.join(a.data_dir, "studies.csv"))
    y = d["estimate"].to_numpy(float)
    s = d["std_error"].to_numpy(float)
    m = np.isfinite(y) & np.isfinite(s) & (s > 0)
    mean = fit2(y[m], s[m])[0]
    with open(a.output, "w") as f:
        json.dump({"mean_effect": float(mean)}, f)


if __name__ == "__main__":
    main()
