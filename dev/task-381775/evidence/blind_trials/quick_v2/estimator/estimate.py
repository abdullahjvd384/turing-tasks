#!/usr/bin/env python3
"""Mean true effect under selective publication.

Semiparametric conditional maximum likelihood (Andrews-Kasy style, fully flexible):
  G   : discrete distribution on a fixed grid of theta values (NPMLE weights)
  p(t): step function on a fine grid of t = y/s, constrained to [0.1, 1]
Likelihood of each published study conditional on its standard error s_i:
  p(t_i) f_G(y_i|s_i) / int p(y/s_i) f_G(y|s_i) dy
so the distribution of standard errors drops out.
"""
import argparse
import time
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr, expit, logsumexp


EPS = 0.02


def build(y, s, n_sbins=200, theta_step=0.04, t_step=0.25, inner=None):
    t = y / s
    # theta grid
    lo = min(np.quantile(y, 0.001) - 0.3, -1.5)
    hi = max(np.quantile(y, 0.999) + 0.3, 1.5)
    lo, hi = max(lo, -6.0), min(hi, 6.0)
    theta = np.arange(lo, hi + 1e-9, theta_step)
    # t bins: constant tails beyond the bulk of the data
    if inner is None:
        tl = np.floor(max(np.quantile(t, 0.003), -12.0))
        th = np.ceil(min(np.quantile(t, 0.997), 14.0))
        tl, th = min(tl, -3.0), max(th, 3.0)
        inner = np.arange(tl, th + 1e-9, t_step)
        inner = np.unique(np.round(np.concatenate(
            [inner, [-2.576, -1.96, -1.645, 1.645, 1.96, 2.576]]), 6))
    inner = np.asarray(inner, float)
    edges = np.concatenate([[-np.inf], inner, [np.inf]])
    jbin = np.clip(np.searchsorted(inner, t, side="right"), 0, len(inner))
    J = len(edges) - 1
    # numerator kernel
    z = (y[:, None] - theta[None, :]) / s[:, None]
    logA = -0.5 * z * z - np.log(s)[:, None]
    # denominator: bin s finely
    qs = np.quantile(s, np.linspace(0, 1, n_sbins + 1))
    sb = np.clip(np.searchsorted(qs, s, side="right") - 1, 0, n_sbins - 1)
    cnt = np.bincount(sb, minlength=n_sbins).astype(float)
    sm = np.bincount(sb, weights=s, minlength=n_sbins) / np.maximum(cnt, 1)
    keep = cnt > 0
    cnt, sm = cnt[keep], sm[keep]
    cdf = ndtr(edges[None, :, None] - theta[None, None, :] / sm[:, None, None])
    B = np.diff(cdf, axis=1)  # (S, J, K)
    return dict(theta=theta, logA=logA, jbin=jbin, J=J, B=B, cnt=cnt,
                nj=np.bincount(jbin, minlength=J).astype(float), n=len(y),
                inner=inner)


TAU_MIN = 0.03


def mix_w(theta, g, M):
    """Grid weights of a normal mixture; g = [logit pi (M), mu (M), log tau (M)]."""
    a, mu, lt = g[:M], g[M:2 * M], g[2 * M:]
    pi = np.exp(a - logsumexp(a))
    tau = TAU_MIN + np.exp(np.clip(lt, -8, 1.5))
    z = (theta[:, None] - mu[None, :]) / tau[None, :]
    N = np.exp(-0.5 * z * z) / tau[None, :]
    u = N @ pi
    return u, N, z, pi, tau


def fit(m, M=3, lam_p=0.0, x0=None, maxiter=2500, deadline=None):
    theta, logA, jbin, J, B, cnt, nj, n = (m[k] for k in
                                           ("theta", "logA", "jbin", "J", "B", "cnt", "nj", "n"))
    A = np.exp(logA - logA.max(axis=1, keepdims=True))
    G3 = 3 * M

    def unpack(x):
        u, N, z, pi, tau = mix_w(theta, x[:G3], M)
        e = expit(x[G3:])
        return u, N, z, pi, tau, 0.1 + 0.9 * e, e

    def obj(x):
        u, N, z, pi, tau, p, e = unpack(x)
        su = u.sum()
        w = u / su
        num = A @ w
        Bp = B @ w
        den = Bp @ p
        ll = nj @ np.log(p) + np.log(num).sum() - cnt @ np.log(den)
        gw = (A / num[:, None]).sum(axis=0) - np.einsum("s,sjk,j->k", cnt / den, B, p)
        gu = (gw - w @ gw) / su
        gpi = gu @ N
        ga = pi * (gpi - pi @ gpi)
        gmu = pi * ((gu[:, None] * N * z).sum(axis=0) / tau)
        gtau = pi * ((gu[:, None] * N * (z * z - 1)).sum(axis=0) / tau)
        glt = gtau * (tau - TAU_MIN)
        gp = nj / p - (cnt / den) @ Bp
        d = np.diff(np.log(p))
        r_ = np.sqrt(d * d + EPS * EPS)
        pen = lam_p * np.sum(r_ - EPS)
        dd = d / r_
        gpen = np.zeros(J)
        gpen[1:] += dd
        gpen[:-1] -= dd
        gp = gp - lam_p * gpen / p
        gx = gp * 0.9 * e * (1 - e)
        return -(ll - pen) / n, -np.concatenate([ga, gmu, glt, gx]) / n

    last = [np.asarray(x0, float)]

    def cb(xk):
        last[0] = xk.copy()
        if deadline is not None and time.time() > deadline:
            raise StopIteration

    try:
        r = minimize(obj, x0, jac=True, method="L-BFGS-B", callback=cb,
                     options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=1e-12, gtol=1e-7))
    except StopIteration:
        class R:
            pass
        r = R()
        r.x = last[0]
        r.fun = obj(r.x)[0]
        r.nit = -1
    u, N, z, pi, tau, p, e = unpack(r.x)
    w = u / u.sum()
    return float(w @ theta), w, p, r


CUTS = np.array([-8, -6, -5, -4, -3, -2.576, -1.96, -1.645, -1, -.5, 0, .5, 1, 1.3, 1.645,
                 1.96, 2.3, 2.576, 3, 3.5, 4, 5, 6, 8, 10.0])
MIN_TAIL = 100


def choose_cuts(t, step=0.125):
    c = list(CUTS)
    while len(c) > 8 and np.sum(t < c[0]) < MIN_TAIL:
        c.pop(0)
    while len(c) > 8 and np.sum(t >= c[-1]) < MIN_TAIL:
        c.pop()
    fine = np.arange(max(c[0], -4.0), min(c[-1], 5.0) + 1e-9, step)
    return np.unique(np.round(np.concatenate([c, fine]), 6))


def starts(y, M, rng):
    out = []
    q = np.quantile(y, (np.arange(M) + 0.5) / M)
    out.append(np.concatenate([np.zeros(M), q, np.full(M, np.log(0.3))]))
    if M > 1:
        q2 = np.quantile(y, np.linspace(0.1, 0.9, M))
        lt = np.log(np.linspace(0.08, 0.5, M))
        out.append(np.concatenate([np.zeros(M), np.full(M, np.median(y)) + 0.05 * (np.arange(M) - M / 2), lt]))
        out.append(np.concatenate([np.zeros(M), q2, np.full(M, np.log(0.12))]))
    return out


def estimate(y, s, Mmax=3, lam_p=3.0, return_all=False, verbose=False, budget=330.0):
    T0 = time.time()
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    n = len(y)
    m = build(y, s, inner=choose_cuts(y / s))
    rng = np.random.default_rng(0)
    best = None
    for M in range(1, Mmax + 1):
        bm = None
        for i, g0 in enumerate(starts(y, M, rng)[:2]):
            if best is not None and time.time() - T0 > 0.8 * budget:
                break
            x0 = np.concatenate([g0, np.zeros(m["J"])])
            # every fit gets an equal share of the remaining budget
            left = (Mmax - M) * 2 + (2 - i)
            dl = time.time() + max(budget - (time.time() - T0), 5.0) / left
            mu, w, p, r = fit(m, M=M, lam_p=lam_p, x0=x0, deadline=dl)
            if bm is None or r.fun < bm[0]:
                bm = (r.fun, mu, w, p)
        if bm is None:
            break
        bic = bm[0] * n + 0.5 * (3 * M - 1) * np.log(n)
        if verbose:
            print("M", M, "mu", round(bm[1], 4), "pen.nll", round(bm[0] * n, 2), "bic", round(bic, 2),
                  "p", np.round(bm[3], 2), flush=True)
        if best is None or bic < best[0]:
            best = (bic, bm[1], bm[2], bm[3], M)
    if return_all:
        return best
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    import os
    d = pd.read_csv(os.path.join(a.data_dir, "studies.csv"))
    y = d["estimate"].to_numpy(float)
    s = d["std_error"].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    try:
        mu = estimate(y[ok], s[ok])
        if not np.isfinite(mu):
            raise ValueError
    except Exception:
        mu = float(np.sum(y[ok] / s[ok] ** 2) / np.sum(1 / s[ok] ** 2))
    with open(a.output, "w") as f:
        json.dump({"mean_effect": float(mu)}, f)


if __name__ == "__main__":
    main()
