#!/usr/bin/env python
"""Reference estimator: small-scale roughness exponent H of log-volatility from one-minute prices.

Model: log-volatility X = Y + Z, Y a stationary fOU with Hurst exponent H, Z an independent smooth
component that moves over weeks (unknown form). H is the small-scale roughness of X,
E[(X_{t+d} - X_t)^2] ~ c d^(2H) as d -> 0, so it is estimated from the small scales only. The
microstructure-noise level changes from day to day.

usage: python3 estimate.py --data-dir DIR --output FILE.json

1. One-minute log returns within each session (overnight moves dropped: the volatility clock
   runs in trading hours only). Isolated jumps are removed with a local bipower threshold
   (never below 7 ticks).
2. One noise variance for all days (median of the daily first-order return autocovariances).
   A per-day estimate is far too imprecise, and correcting one-minute returns with a wrong
   level leaves an error shared by every block of the day; so the proxy is built from sparse
   returns, where the noise correction, and any error in it, is small.
3. Integrated variance of 30-minute blocks (13 per day) from q-minute returns, q in
   Q_CHOICES (never 1), averaged over the q offsets, minus the noise bias; q minimises the lag-1
   variogram of the log proxy (least measurement error). Prices strictly inside each block are
   used, so block errors are independent. Y_n = log block IV with the time-of-day mean removed.
4. Y_n = 2 x (block average of X) + measurement error. At lags of m = 1..13 blocks (30 minutes to
   one trading day) the smooth component and the mean reversion are negligible, and
       E[(Y_{n+m} - Y_n)^2] = A g_H(m) + 2 s2,
   g_H(m) = ((m+1)^(2H+2) - 2 m^(2H+2) + |m-1|^(2H+2) - 2) / ((2H+1)(2H+2))
   is the exact variogram of unit-block averages of a process with variogram |t|^(2H). H is
   fitted by weighted least squares on a fine H grid (A > 0, s2 >= 0 solved in closed form for each
   H; non-negative least squares if no H admits an unconstrained fit).
"""
import argparse
import json
import math
import os
import warnings

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.optimize import nnls

M = 390                      # one-minute returns per day
TICK = 0.01
K_BLOCKS = 13                # 30-minute blocks per day
MAX_LAG = 13                 # variogram lags used: 30 minutes .. one trading day
Q_CHOICES = (2, 3, 4, 6)     # candidate return intervals (minutes) inside a block; never 1 minute


# ---------------------------------------------------------------- data
def load_prices(data_dir):
    import pandas as pd
    df = pd.read_csv(os.path.join(data_dir, 'prices.csv.gz'))
    df = df.dropna()
    days = np.unique(df['day'].values)
    P = np.full((len(days), M + 1), np.nan)
    di = np.searchsorted(days, df['day'].values)
    mi = df['minute'].values.astype(int)
    ok = (mi >= 0) & (mi <= M)
    P[di[ok], mi[ok]] = df['price'].values[ok]
    idx = np.arange(M + 1)
    for d in np.where(np.isnan(P).any(1))[0]:
        row = P[d]; g = ~np.isnan(row)
        if g.sum() >= 2:
            P[d] = np.interp(idx, idx[g], row[g])
    P = P[~np.isnan(P).any(1)]
    P = np.maximum(P, TICK / 2)
    return P


def clean_returns(lp, thr=7.0, half=15):
    r = np.diff(lp, axis=1)
    tick2 = (TICK / np.exp(lp[:, :-1])) ** 2   # a jump must exceed thr ticks
    a = np.abs(r)
    bp = np.zeros_like(a)
    bp[:, 1:] = a[:, 1:] * a[:, :-1]
    # local bipower variance from a centred window (robust to isolated jumps)
    loc = uniform_filter1d(bp, 2 * half + 1, axis=1, mode='nearest') * (np.pi / 2)
    dlev = (np.pi / 2) * bp[:, 1:].mean(1, keepdims=True)
    loc = np.maximum(np.maximum(loc, 0.2 * dlev), tick2)
    jump = a > thr * np.sqrt(np.maximum(loc, 1e-300))
    rc = np.where(jump, 0.0, r)
    return rc, jump


def noise_var(r, win=41):
    """smoothed day-by-day noise variance (used only for screening)"""
    g1 = (r[:, 1:] * r[:, :-1]).mean(1)
    om2 = -uniform_filter1d(g1, win, mode='nearest')
    return np.maximum(om2, 0.0)


def block_rv(lpc, om2, k, q):
    """Noise-corrected integrated variance of k blocks per day from q-minute returns,
    averaged over the q sampling offsets.  Each block uses only prices strictly inside
    it (no price shared with the next block), so block errors are independent."""
    D = lpc.shape[0]; m = M // k
    out = np.zeros((D, k))
    for b in range(k):
        start = b * m
        end = start + m - 1 if b < k - 1 else M
        acc = np.zeros(D); wsum = 0.0
        for o in range(q):
            pts = np.arange(start + o, end + 1, q)
            if len(pts) < 2:
                continue
            n = len(pts) - 1
            rv = (np.diff(lpc[:, pts], axis=1) ** 2).sum(1)
            # scale the covered n*q minutes to the block length
            acc += n * ((rv - 2 * om2 * n) * (m / (n * q)))
            wsum += n
        out[:, b] = acc / wsum
    return out


def log_series(rv):
    pos = rv[rv > 0]
    floor = np.quantile(pos, 0.002) if pos.size else 1e-12
    Y = np.log(np.maximum(rv, floor))
    return Y - Y.mean(0)


def segments(good, minlen):
    segs = []; d = 0; D = len(good)
    while d < D:
        if good[d]:
            e = d
            while e < D and good[e]:
                e += 1
            if e - d >= minlen:
                segs.append((d, e))
            d = e
        else:
            d += 1
    return segs


def noise_model(rc, P, use):
    """One noise variance for all days: the median of the daily first-order return
    autocovariances -mean(r_i r_{i+1}). A per-day estimate is far too noisy to use day by day
    (one-minute returns are dominated by the price moves, not by the noise), and the noise level
    changes from day to day anyway, so the block proxies use sparse sampling (Q_CHOICES), at which
    the noise correction, and any error in it, is small."""
    g1 = -(rc[:, 1:] * rc[:, :-1]).mean(1)
    sel = use if use.sum() >= 250 else np.ones(len(g1), bool)
    om2 = max(float(np.median(g1[sel & np.isfinite(g1)])), 0.0)
    return np.full(len(g1), om2), (om2, float('nan'))


def prepare(P, verbose=False, tau_max=1.0):
    lp = np.log(P)
    rc, jump = clean_returns(lp)
    om2s = noise_var(rc)
    lpc = np.concatenate([lp[:, :1], lp[:, :1] + np.cumsum(rc, axis=1)], axis=1)
    D = P.shape[0]
    # robust daily IV (10-minute subsampled, noise corrected) and day quality
    ivd = block_rv(lpc, om2s, 1, 10)[:, 0]
    ivs = np.maximum(median_filter(ivd, size=21, mode='nearest'), 1e-14)
    pbar = median_filter(P.mean(1), size=21, mode='nearest')
    tau = (TICK / pbar) ** 2 / (ivs / M)     # squared tick relative to 1-min variance
    om2, coef = noise_model(rc, P, tau <= tau_max)
    if verbose:
        print(f'  days={D} jumps removed={int(jump.sum())} noise var: model median={np.median(om2):.3g} '
              f'(pooled) smoothed median={np.median(om2s):.3g}; '
              f'tau quantiles={np.round(np.quantile(tau,[0,.5,.9,1]),3)}')
    return lpc, om2, tau


def choose_q(lpc, om2, k, good, qs):
    """sampling interval minimising the lag-1 variogram of log block IV (= min noise)"""
    best = None
    for q in qs:
        rv = block_rv(lpc[good], om2[good], k, q)
        Y = log_series(rv).ravel()
        v1 = np.mean(np.diff(Y) ** 2)
        if best is None or v1 < best[0]:
            best = (v1, q)
    return best[1]


# ---------------------------------------------------------------- variogram fit
def block_vario(m, H):
    """variogram at block lag m of unit-block averages of a process with variogram |t|^(2H)"""
    p = 2 * H + 2
    return ((m + 1.0) ** p - 2.0 * m ** p + np.abs(m - 1.0) ** p - 2.0) / ((2 * H + 1) * p)


def log_block_series(P, k=K_BLOCKS, q_choices=Q_CHOICES):
    lpc, om2, tau = prepare(P)
    good = tau <= 1.0
    segs = segments(good, 60) or [(0, P.shape[0])]
    use = np.zeros(P.shape[0], bool)
    for a, b in segs:
        use[a:b] = True
    q = choose_q(lpc, om2, k, use, q_choices)
    rv = block_rv(lpc, om2, k, q)
    pos = rv[use][rv[use] > 0]
    Y = np.log(np.maximum(rv, np.quantile(pos, 0.002)))
    return Y - Y[use].mean(0), segs


def empirical_variogram(Y, segs, max_lag):
    num = np.zeros(max_lag); cnt = np.zeros(max_lag)
    for a, b in segs:                      # pairs inside contiguous runs of usable days
        y = Y[a:b].ravel()
        for i, m in enumerate(range(1, max_lag + 1)):
            d = y[m:] - y[:-m]
            num[i] += np.sum(d * d); cnt[i] += len(d)
    return num / cnt


def fit_hurst(v):
    """Weighted least squares of v(m) = A g_H(m) + 2 s2 over an H grid. For each H, (A, 2 s2) is
    solved in closed form; fits with A <= 0 or s2 < 0 are inadmissible. If no H admits an
    unconstrained fit, (A, 2 s2) is solved by non-negative least squares instead, which is
    always admissible."""
    lags = np.arange(1, len(v) + 1, dtype=float)
    w = np.sqrt(1.0 / v ** 2)              # Var of a variogram estimate ~ v^2
    grid = np.arange(0.005, 0.95, 0.0025)
    best = None
    for H in grid:
        A = np.column_stack([block_vario(lags, H), np.ones_like(lags)])
        coef, *_ = np.linalg.lstsq(A * w[:, None], v * w, rcond=None)
        if coef[0] <= 0 or coef[1] < 0:
            continue
        rss = float(np.sum((w * (v - A @ coef)) ** 2))
        if best is None or rss < best[0]:
            best = (rss, H)
    if best is None:
        for H in grid:
            A = np.column_stack([block_vario(lags, H), np.ones_like(lags)])
            coef, rnorm = nnls(A * w[:, None], v * w)
            if best is None or rnorm ** 2 < best[0]:
                best = (rnorm ** 2, H)
    return best[1]


def estimate_from_prices(P, k=K_BLOCKS, max_lag=MAX_LAG, q_choices=Q_CHOICES):
    Y, segs = log_block_series(P, k, q_choices)
    return float(fit_hurst(empirical_variogram(Y, segs, max_lag)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H = estimate_from_prices(load_prices(a.data_dir))
    H = float(np.clip(H, 0.005, 0.95))
    with open(a.output, "w") as fh:
        json.dump({"hurst": round(H, 6)}, fh)


if __name__ == "__main__":
    main()
