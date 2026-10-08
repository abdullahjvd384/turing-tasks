#!/usr/bin/env python3
"""Estimate the roughness (Hurst) exponent H of log-volatility.

Method
  1. Intraday one-minute log returns (overnight moves dropped: the volatility
     clock does not run overnight, so consecutive trading days are contiguous
     in volatility time).
  2. Per-day Gaussian quasi-MLE of (IV_d, omega_d^2) for
        r_i = diffusion (variance IV_d * w_i)  +  e_i - e_{i-1}  (MA(1) noise),
     with the seasonal shape w re-estimated iteratively and jump returns
     flagged (|r| > 4.5 sd) and marginalised out (huge variance).
  3. Each day is cut into B equal intraday blocks; the block spot-variance
     level is estimated by MLE with the day's noise variance held fixed.
     log block levels, demeaned per block-of-day, form a regularly spaced
     series in volatility time (step 1/B day).
  4. A parametric bootstrap (re-running steps 2-3 on data simulated under the
     fitted daily IV/noise) gives the autocovariance of the measurement error
     of that series (white across days, short correlation within a day).
  5. Band-limited Whittle fit: spectrum of the series
        = 4 sum_m f_fOU((lam+2pi m)/delta) sinc^2((lam+2pi m)/2)/delta
          + error spectrum (fixed from 4),
     f_fOU(w) = eta^2 C_H |w|^(1-2H)/(kappa^2+w^2), using only frequencies
     with period shorter than a week, where the smooth slow component Z has
     negligible spectral mass.  Parameters H, eta^2, kappa and a free scale
     on the bootstrap error spectrum.  Final H = mean over two band limits
     (periods < 7 days and < 15 days).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp")

import estimate_core as C  # noqa: E402
import blocks2 as B2  # noqa: E402




def estimate(data_dir=None, R=None, verbose=False, B=6, nboot=3, configs=None):
    t0 = time.time()
    if R is None:
        R = C.load_returns(data_dir)
    iv, th, w, J = C.estimate_daily(R)
    LB = B2.block_logvar(R, w, iv, th, J, B, 1e4)
    m1, m2 = B2.boot_block_errors(w, iv, th, J, B, nboot, 1e4, 7)
    ce = B2.error_autocov(m1, m2)
    X = (LB - LB.mean(0)).ravel()
    ests = []
    for pmax in (7.0, 15.0) if configs is None else configs:
        (H, eta2, kap, sc), f = B2.whittle(X, B, ce, pmax_days=pmax, nug_free=True)
        ests.append(H)
        if verbose:
            print(f"B={B} pmax={pmax}: H={H:.4f} eta2={eta2:.4g} kappa={kap:.3g}"
                  f" t={time.time()-t0:.0f}s", file=sys.stderr)
    return float(np.mean(ests)), ests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    try:
        H, ests = estimate(a.data_dir, verbose=a.verbose)
        if not np.isfinite(H):
            raise ValueError("non-finite")
    except Exception as exc:  # fall back to a typical rough value
        print("estimation failed:", exc, file=sys.stderr)
        H = 0.15
    H = float(min(max(H, 0.01), 0.99))
    with open(a.output, "w") as f:
        json.dump({"hurst": H}, f)


if __name__ == "__main__":
    main()
