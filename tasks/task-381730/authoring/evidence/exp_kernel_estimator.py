"""Flawed estimator kept as a control: the previous single-exponential-kernel MLE.
Correct background handling and outages, but kernel = A*beta*exp(-beta*s), which cannot represent
heavy-tailed reaction times and therefore under-estimates the branching ratio.
"""
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

D = 3
K_GRID = (13, 26, 52)       # candidate numbers of equal-width time-of-day bins (AIC-selected)


def load(data_dir):
    ev = pd.read_csv(f"{data_dir}/events.csv")
    ses = pd.read_csv(f"{data_dir}/sessions.csv")
    out = pd.read_csv(f"{data_dir}/outages.csv")
    t = ev["time"].to_numpy(float)
    c = ev["instrument"].to_numpy(np.int64)
    order = np.argsort(t, kind="stable")
    t, c = t[order], c[order]
    opens = ses["open"].to_numpy(float); closes = ses["close"].to_numpy(float)
    outs = [tuple(o) for o in out[["start", "end"]].to_numpy(float)]
    # recorded windows: each session minus the outages inside it
    win, win_sess = [], []
    for s, (a, b) in enumerate(zip(opens, closes)):
        cur = a
        for oa, ob in sorted(o for o in outs if o[1] > a and o[0] < b):
            if oa > cur:
                win.append((cur, oa)); win_sess.append(s)
            cur = max(cur, ob)
        if cur < b:
            win.append((cur, b)); win_sess.append(s)
    return t, c, opens, closes, np.asarray(win), np.asarray(win_sess)


def comp_offsets(t, opens, closes, win, win_sess):
    """For each event: offsets [a, b) of the recorded windows after it, up to its session close."""
    N = len(t)
    sess = np.searchsorted(opens, t, side="right") - 1
    maxw = max(1, np.bincount(win_sess).max())
    ca = np.zeros((N, maxw)); cb = np.zeros((N, maxw)); cn = np.zeros(N, np.int64)
    by_sess = [np.where(win_sess == s)[0] for s in range(len(opens))]
    for k in range(N):
        w = 0
        for idx in by_sess[sess[k]]:
            a, b = win[idx]
            if b <= t[k]:
                continue
            ca[k, w] = max(a, t[k]) - t[k]; cb[k, w] = b - t[k]; w += 1
        cn[k] = w
    return sess, ca, cb, cn


@njit(cache=False)
def negll(t, c, sess, binidx, A, beta, mu, exposure, ca, cb, cn):
    N = t.shape[0]; nb = mu.shape[1]
    R = np.zeros(D); S = np.zeros(D)
    ll = 0.0
    gA = np.zeros((D, D)); gB = np.zeros(D); gM = np.zeros((D, nb))
    last_t = -1.0; last_s = -1
    for n in range(N):
        if sess[n] != last_s:              # excitation does not survive the close
            for j in range(D):
                R[j] = 0.0; S[j] = 0.0
            last_s = sess[n]; last_t = t[n]
        dt = t[n] - last_t
        for j in range(D):
            e = np.exp(-beta[j] * dt)
            S[j] = e * (S[j] + dt * R[j]); R[j] = e * R[j]
        last_t = t[n]
        i = c[n]
        lam = mu[i, binidx[n]]
        for j in range(D):
            lam += A[i, j] * beta[j] * R[j]
        ll += np.log(lam)
        inv = 1.0 / lam
        gM[i, binidx[n]] += inv
        for j in range(D):
            gA[i, j] += beta[j] * R[j] * inv
            gB[j] += A[i, j] * (R[j] - beta[j] * S[j]) * inv
        R[i] += 1.0
    for i in range(D):
        for b in range(nb):
            ll -= mu[i, b] * exposure[b]; gM[i, b] -= exposure[b]
    for k in range(N):
        j = c[k]; I = 0.0; dI = 0.0
        for w in range(cn[k]):
            ea = np.exp(-beta[j] * ca[k, w]); eb = np.exp(-beta[j] * cb[k, w])
            I += ea - eb; dI += -ca[k, w] * ea + cb[k, w] * eb
        for i in range(D):
            ll -= A[i, j] * I; gA[i, j] -= I; gB[j] -= A[i, j] * dI
    return -ll, -gA, -gB, -gM


def bins_and_exposure(t, sess, opens, closes, win, win_sess, K):
    length = closes[0] - opens[0]
    edges = np.linspace(0.0, length, K + 1)
    binidx = np.minimum(((t - opens[sess]) / length * K).astype(np.int64), K - 1)
    exposure = np.zeros(K)
    for (a, b), s in zip(win, win_sess):
        lo, hi = a - opens[s], b - opens[s]
        exposure += np.clip(np.minimum(hi, edges[1:]) - np.maximum(lo, edges[:-1]), 0, None)
    return binidx, exposure


def fit(t, c, sess, binidx, exposure, ca, cb, cn, A0, tau0):
    K = len(exposure)
    rate0 = np.bincount(c, minlength=D) / exposure.sum()

    def unpack(x):
        return (np.exp(x[:D * D]).reshape(D, D), np.exp(x[D * D:D * D + D]),
                np.exp(x[D * D + D:]).reshape(D, K))

    def f(x):
        A, beta, mu = unpack(x)
        v, gA, gB, gM = negll(t, c, sess, binidx, A, beta, mu, exposure, ca, cb, cn)
        return v, np.concatenate([(gA * A).ravel(), gB * beta, (gM * mu).ravel()])

    x0 = np.concatenate([np.full(D * D, np.log(A0)), np.full(D, -np.log(tau0)),
                         np.log(np.repeat(np.maximum(rate0 * (1 - A0 * D), 1e-6), K))])
    bounds = [(-14.0, 1.0)] * (D * D) + [(np.log(1 / 300.0), np.log(1.0))] * D + [(-30.0, 3.0)] * (D * K)
    r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 3000, "maxfun": 6000})
    A, beta, mu = unpack(r.x)
    A[A < 1e-5] = 0.0
    return r.fun, A, beta, mu


def estimate(data_dir):
    t, c, opens, closes, win, win_sess = load(data_dir)
    sess, ca, cb, cn = comp_offsets(t, opens, closes, win, win_sess)
    best = None
    for K in K_GRID:
        binidx, exposure = bins_and_exposure(t, sess, opens, closes, win, win_sess, K)
        for A0, tau0 in ((0.1, 60.0), (0.3, 300.0)):
            nll, A, beta, mu = fit(t, c, sess, binidx, exposure, ca, cb, cn, A0, tau0)
            aic = 2 * nll + 2 * (D * D + D + D * K)
            if best is None or aic < best[0]:
                best = (aic, A, beta, mu, exposure)
    _, A, beta, mu, exposure = best
    n = np.bincount(c, minlength=D).astype(float)
    background = (mu * exposure[None, :]).sum(axis=1)
    frac = np.where(n > 0, 1.0 - background / np.maximum(n, 1.0), 0.0)
    return {"branching_matrix": A.round(6).tolist(),
            "endogenous_fraction": np.clip(frac, 0.0, 1.0).round(6).tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.output, "w") as fh:
        json.dump(estimate(args.data_dir), fh, indent=1)
