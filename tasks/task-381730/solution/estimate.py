"""Reference estimator: multivariate Hawkes MLE with
  * a nonparametric-in-shape kernel: each kernel is a non-negative mixture of exponentials on a
    fixed grid of time scales (1 s ... 5 min), so heavy-tailed reaction times are representable
  * a multiplicative background  mu_i(session s, time of day) = level_s * profile_i(bin):
    a market-wide activity level per session times a per-instrument time-of-day shape that is
    common to all sessions (piecewise constant, number of bins chosen by AIC)
  * the likelihood restricted to recorded time (sessions minus outages)

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

D = 3
K_GRID = (13, 26, 52)                                        # time-of-day bins, AIC-selected
SCALES = np.array([1.0, 4.0, 15.0, 60.0, 200.0])             # kernel component time scales (s)
RATES = 1.0 / SCALES
M = len(RATES)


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


def kernel_mass(t, c, ca, cb, cn, rates=RATES):
    """mass[j, m]: total recorded mass of the m-th unit exponential summed over type-j events."""
    mass = np.zeros((D, len(rates)))
    for m, r in enumerate(rates):
        I = np.zeros(len(t))
        for w in range(ca.shape[1]):
            act = cn > w
            I[act] += np.exp(-r * ca[act, w]) - np.exp(-r * cb[act, w])
        for j in range(D):
            mass[j, m] = I[c == j].sum()
    return mass


@njit(cache=False)
def negll(t, c, sess, binidx, W, rates, mu, exposure, mass):
    """W[i, j, m] >= 0 is the branching mass of component m from j to i (A = W.sum(-1))."""
    N = t.shape[0]; nb = mu.shape[1]; Mm = rates.shape[0]
    R = np.zeros((D, Mm))
    ll = 0.0
    gW = np.zeros((D, D, Mm)); gM = np.zeros((D, nb))
    last_t = -1.0; last_s = -1
    for n in range(N):
        if sess[n] != last_s:                     # excitation does not survive the close
            for j in range(D):
                for m in range(Mm):
                    R[j, m] = 0.0
            last_s = sess[n]; last_t = t[n]
        dt = t[n] - last_t
        for j in range(D):
            for m in range(Mm):
                R[j, m] *= np.exp(-rates[m] * dt)
        last_t = t[n]
        i = c[n]
        lam = mu[i, binidx[n]]
        for j in range(D):
            for m in range(Mm):
                lam += W[i, j, m] * rates[m] * R[j, m]
        ll += np.log(lam)
        inv = 1.0 / lam
        gM[i, binidx[n]] += inv
        for j in range(D):
            for m in range(Mm):
                gW[i, j, m] += rates[m] * R[j, m] * inv
        for m in range(Mm):
            R[i, m] += 1.0
    for i in range(D):
        for b in range(nb):
            ll -= mu[i, b] * exposure[b]; gM[i, b] -= exposure[b]
    for i in range(D):
        for j in range(D):
            for m in range(Mm):
                ll -= W[i, j, m] * mass[j, m]; gW[i, j, m] -= mass[j, m]
    return -ll, -gW, -gM


def bins_and_exposure(t, sess, opens, closes, win, win_sess, K):
    length = closes[0] - opens[0]
    edges = np.linspace(0.0, length, K + 1)
    binidx = np.minimum(((t - opens[sess]) / length * K).astype(np.int64), K - 1)
    exposure = np.zeros(K)
    for (a, b), s in zip(win, win_sess):
        lo, hi = a - opens[s], b - opens[s]
        exposure += np.clip(np.minimum(hi, edges[1:]) - np.maximum(lo, edges[:-1]), 0, None)
    return binidx, exposure


def fit(t, c, sess, binidx, exposure, mass, rates=RATES):
    """MLE over (W, background); returns (negative log-likelihood, A, mu)."""
    K = len(exposure); Mm = len(rates)
    n = np.bincount(c, minlength=D).astype(float)

    def unpack(x):
        return np.exp(x[:D * D * Mm]).reshape(D, D, Mm), np.exp(x[D * D * Mm:]).reshape(D, K)

    def f(x):
        W, mu = unpack(x)
        v, gW, gM = negll(t, c, sess, binidx, W, rates, mu, exposure, mass)
        return v, np.concatenate([(gW * W).ravel(), (gM * mu).ravel()])

    best = None
    for w0 in (0.03,):
        x0 = np.concatenate([np.full(D * D * Mm, np.log(w0)),
                             np.log(np.repeat(np.maximum(n * (1 - w0 * Mm * D) / exposure.sum(), 1e-6)[:, None], K, 1)).ravel()])
        bounds = [(-16.0, 1.0)] * (D * D * Mm) + [(-30.0, 3.0)] * (D * K)
        r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 5000, "maxfun": 10000})
        if best is None or r.fun < best.fun:
            best = r
    W, mu = unpack(best.x)
    return best.fun, W.sum(-1), mu


def session_bins(t, sess, opens, closes, win, win_sess, K):
    """Bin index session*K + time-of-day bin, and the recorded exposure of every (session, bin)."""
    binidx, _ = bins_and_exposure(t, sess, opens, closes, win, win_sess, K)
    S = len(opens)
    exposure = np.zeros(S * K)
    length = closes[0] - opens[0]
    edges = np.linspace(0.0, length, K + 1)
    for (a, b), s in zip(win, win_sess):
        lo, hi = a - opens[s], b - opens[s]
        exposure[s * K:(s + 1) * K] += np.clip(np.minimum(hi, edges[1:]) - np.maximum(lo, edges[:-1]), 0, None)
    return sess * K + binidx, exposure


def fit_product(t, c, sess, big, exposure, S, K, mass, rates=RATES):
    """MLE with background exp(lv[s] + lp[i, b]) (lv[0] = 0); returns (nll, A, mu[D, S*K])."""
    Mm = len(rates); nw = D * D * Mm
    n = np.bincount(c, minlength=D).astype(float)
    counts_s = np.bincount(sess, minlength=S).astype(float)
    expo_s = exposure.reshape(S, K).sum(1)
    rate_s = np.maximum(counts_s / np.maximum(expo_s, 1.0), 1e-6)

    def unpack(x):
        W = np.exp(x[:nw]).reshape(D, D, Mm)
        lv = np.concatenate([[0.0], x[nw:nw + S - 1]])
        lp = x[nw + S - 1:].reshape(D, K)
        mu = np.exp(lv[None, :, None] + lp[:, None, :]).reshape(D, S * K)
        return W, mu

    def f(x):
        W, mu = unpack(x)
        v, gW, gM = negll(t, c, sess, big, W, rates, mu, exposure, mass)
        gmu = (gM * mu).reshape(D, S, K)
        return v, np.concatenate([(gW * W).ravel(), gmu.sum(axis=(0, 2))[1:], gmu.sum(axis=1).ravel()])

    x0 = np.concatenate([np.full(nw, np.log(0.03)),
                         np.log(rate_s[1:] / rate_s[0]),
                         np.log(np.repeat(np.maximum(0.5 * n / exposure.sum(), 1e-6)[:, None], K, 1)).ravel()])
    bounds = [(-16.0, 1.0)] * nw + [(-6.0, 6.0)] * (S - 1) + [(-30.0, 3.0)] * (D * K)
    r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 8000, "maxfun": 16000})
    W, mu = unpack(r.x)
    return r.fun, W.sum(-1), mu


def estimate(data_dir):
    t, c, opens, closes, win, win_sess = load(data_dir)
    sess, ca, cb, cn = comp_offsets(t, opens, closes, win, win_sess)
    mass = kernel_mass(t, c, ca, cb, cn)
    S = len(opens)
    best = None
    for K in K_GRID:
        big, exposure = session_bins(t, sess, opens, closes, win, win_sess, K)
        nll, A, mu = fit_product(t, c, sess, big, exposure, S, K, mass)
        aic = 2 * nll + 2 * (D * D * M + (S - 1) + D * K)
        if best is None or aic < best[0]:
            best = (aic, A, mu, exposure)
    _, A, mu, exposure = best
    A = np.where(A < 1e-4, 0.0, A)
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
