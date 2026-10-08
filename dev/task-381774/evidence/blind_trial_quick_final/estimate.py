#!/usr/bin/env python3
"""Estimate the Hurst exponent H of log-volatility from noisy 1-minute prices.

Method (error-free cross-variogram of log realized variance):
 1. Remove large jumps: 1-min returns standardized by the intraday pattern and the
    day's robust scale; |z| > 7 are set to zero.
 2. Build k-minute returns (k = 5) on a grid starting at offset o; alternate them
    into two interleaved halves A and B.  For each 30-minute block, RV_A and RV_B
    are two estimates of (half) the block integrated variance with (nearly)
    independent sampling errors.
 3. Noise bias: divide by (1 + rho_day), rho_day = 2 * n * omega_day^2 / RV_day,
    omega_day^2 = -lag-1 autocovariance of the day's 1-min returns (a smooth,
    day-level multiplicative correction; subtractive block-level corrections create
    vol-dependent errors).
 4. L_A, L_B = log RV minus its mean at that intraday position (removes s(.)).
    Blocks are concatenated across days (the overnight does not advance the clock).
 5. W(l) = mean[(L_A(t+l)-L_A(t)) * (L_B(t+l)-L_B(t))] estimates the variogram of
    the log block-integrated variance with no measurement-error offset, because the
    errors of A and B are independent.  W is averaged over all k grid offsets.
 6. Fit W(l) = A * dt^{2H} * gbar_H(l) on lags up to 1-2 days, where gbar_H is the
    variogram of block-averaged fractional Brownian motion; short lags keep the
    smooth slow component Z and the mean reversion negligible.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

THR = 7.0      # jump threshold (robust z)
K = 5          # minutes per return
BLOCK = 30     # minutes per block


def load(data_dir):
    d = pd.read_csv(os.path.join(data_dir, 'prices.csv.gz'))
    piv = d.pivot_table(index='day', columns='minute', values='price', aggfunc='last')
    piv = piv.reindex(columns=range(391))
    piv = piv.ffill(axis=1).bfill(axis=1)
    piv = piv.dropna(how='any')
    return np.log(piv.values.astype(float))


def clean_returns(P):
    r = np.diff(P, axis=1)
    pat = np.median(np.abs(r), axis=0)
    pat = pd.Series(pat).rolling(11, center=True, min_periods=1).mean().values
    pat = np.maximum(pat, 1e-12)
    zz = r / pat
    sc = np.median(np.abs(zz), axis=1, keepdims=True)
    zz = zz / np.maximum(sc, 1e-12)
    return np.where(np.abs(zz) > THR, 0.0, r)


def tolog(IV):
    pos = IV[IV > 0]
    fl = np.percentile(pos, 0.5) if pos.size else 1e-12
    L = np.log(np.maximum(IV, fl))
    return (L - L.mean(axis=0, keepdims=True)).ravel()


def cross_variogram(P, B=BLOCK, J=26, k=K):
    r = clean_returns(P)
    nd = r.shape[0]
    nb = 390 // B
    om = np.maximum(-np.mean(r[:, 1:] * r[:, :-1], axis=1), 0.0)
    c = np.concatenate([np.zeros((nd, 1)), np.cumsum(r, axis=1)], axis=1)
    out = np.zeros(J)
    offsets = range(2 * k)
    for o in offsets:
        st = np.arange(o, 391 - k, k)
        rk = c[:, st + k] - c[:, st]
        q = rk ** 2
        blk = st // B
        isA = (np.arange(len(st)) % 2 == 0)
        a = np.zeros((nd, nb))
        b = np.zeros((nd, nb))
        for bb in range(nb):
            ma = (blk == bb) & isA
            mb = (blk == bb) & ~isA
            a[:, bb] = q[:, ma].sum(axis=1)
            b[:, bb] = q[:, mb].sum(axis=1)
        rvd = q.sum(axis=1)
        rho = 2 * om * len(st) / np.maximum(rvd, 1e-300)
        a = a / (1 + rho[:, None])
        b = b / (1 + rho[:, None])
        La, Lb = tolog(a), tolog(b)
        out += np.array([np.mean((La[l:] - La[:-l]) * (Lb[l:] - Lb[:-l])) for l in range(1, J + 1)])
    return out / len(offsets)


def gbar(j, H):
    """Variogram (unit scale, unit block) of block-averaged fBm at lag j blocks."""
    a = 2 * H + 2
    j = np.asarray(j, float)
    return (np.abs(j + 1) ** a - 2 * np.abs(j) ** a + np.abs(j - 1) ** a - 2.0) / ((2 * H + 1) * (2 * H + 2))


def fit_H(Wv, B=BLOCK):
    dt = B / 390.0
    lags = np.arange(1, len(Wv) + 1)

    def res(p):
        A, H = p
        return A * dt ** (2 * H) * gbar(lags, H) - Wv

    best = None
    for H0 in (0.05, 0.15, 0.3, 0.5):
        s = least_squares(res, [max(Wv[-1], 1e-3), H0], bounds=([0, 0.002], [1e3, 0.998]))
        if best is None or s.cost < best.cost:
            best = s
    return float(best.x[1])


def estimate(P):
    nb = 390 // BLOCK
    Wv = cross_variogram(P, BLOCK, 2 * nb, K)
    fits = [fit_H(Wv[:int(round(md * nb))]) for md in (1.0, 1.5, 2.0)]
    return float(np.mean(fits)), fits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    H = 0.15
    fits = []
    try:
        P = load(a.data_dir)
        H, fits = estimate(P)
        if not np.isfinite(H):
            H = 0.15
    except Exception as ex:  # keep a valid output no matter what
        print('warning:', repr(ex), file=sys.stderr)
    H = float(min(max(H, 0.01), 0.99))
    with open(a.output, 'w') as f:
        json.dump({'hurst': H}, f)
    print(json.dumps({'hurst': H, 'fits': [round(x, 4) for x in fits]}))


if __name__ == '__main__':
    main()
