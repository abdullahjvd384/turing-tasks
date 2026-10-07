"""Daily full-band Whittle estimator (the reference solution of the previous version, kept as a
flawed control: it fits one fOU to the whole spectrum of the daily proxy, so the smooth multi-week
component biases it).

Original docstring:

  1. daily variance proxy: one-minute realized variance with jumps truncated (threshold from the
     day's bipower variation and the intraday variance profile), minus the microstructure-noise
     bias 2 n omega^2 (omega^2 from the pooled first-order autocovariance of returns)
  2. y_d = log proxy_d = log IV_d + e_d: e_d is the proxy's measurement error, roughly white
  3. Whittle likelihood of y with the exact spectral density of the model:
       4 * sum_k S_X(l + 2 pi k) |w_hat(l + 2 pi k)|^2  +  s2 / (2 pi)
     S_X: stationary fractional OU spectrum, w_hat: Fourier transform of the intraday weights that
     turn spot variance into integrated variance (the variance profile), aliased over k;
     free parameters H, eta, kappa, s2

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gamma

N_ALIAS = 60          # aliasing terms on each side
N_PROFILE_BINS = 26   # intraday weights are integrated over 15-minute bins


def load_log_prices(data_dir):
    df = pd.read_csv(f"{data_dir}/prices.csv.gz")
    wide = df.pivot(index="day", columns="minute", values="price").sort_index().sort_index(axis=1)
    wide = wide.dropna(axis=0, how="any")                    # keep complete sessions only
    return np.log(wide.to_numpy(float))


def daily_proxy(logp):
    """log of the jump-robust, noise-corrected realized variance of each day; intraday weights."""
    r = np.diff(logp, axis=1)                                 # within-day returns only
    n = r.shape[1]
    omega2 = max(-np.mean(r[:, 1:] * r[:, :-1]), 0.0)         # iid noise: Cov(r_k, r_k+1) = -omega^2
    raw = (r ** 2).sum(axis=1)
    bv = (np.pi / 2) * np.sum(np.abs(r[:, 1:]) * np.abs(r[:, :-1]), axis=1)
    share = np.median(r ** 2 / np.maximum(raw[:, None], 1e-300), axis=0)
    share /= share.sum()
    keep = np.abs(r) < 4.5 * np.sqrt(np.maximum(bv, 1e-300)[:, None] * share[None, :])
    rv = np.where(keep, r ** 2, 0.0).sum(axis=1) * n / np.maximum(keep.sum(axis=1), 1)
    rv_c = np.maximum(rv - 2 * n * omega2, 0.25 * rv)
    # intraday weights of spot variance in the daily integral (noise removed from each minute)
    prof = np.maximum(np.nanmedian(np.where(keep, r ** 2, np.nan) / rv[:, None], axis=0) - 2 * omega2 / np.median(rv), 0)
    prof = np.nan_to_num(prof)
    if n % N_PROFILE_BINS == 0:
        prof = prof.reshape(N_PROFILE_BINS, -1).sum(axis=1)
    return np.log(rv_c), prof / prof.sum()


def c_h(H):
    """normalising constant: fBm spectral density C |w|^(-1-2H) gives E|W_t - W_s|^2 = |t - s|^(2H)"""
    a = 2 * H
    integral = np.pi / 2 if abs(a - 1) < 1e-9 else gamma(1 - a) * np.cos(np.pi * a / 2) / a
    return 1.0 / (4 * integral)


def make_spectrum(lam, weights):
    om = lam[:, None] + 2 * np.pi * np.arange(-N_ALIAS, N_ALIAS + 1)[None, :]
    om = np.where(om == 0, 1e-12, om)
    m = len(weights)
    tau = (np.arange(m) + 0.5) / m
    re = np.cos(np.multiply.outer(om, tau)) @ weights
    im = np.sin(np.multiply.outer(om, tau)) @ weights
    transfer = (re ** 2 + im ** 2) * np.sinc(om / (2 * np.pi * m)) ** 2
    abs_om = np.abs(om)

    def f(H, eta, kappa, s2):
        sx = eta ** 2 * c_h(H) * abs_om ** (1 - 2 * H) / (om ** 2 + kappa ** 2) * transfer
        return 4 * sx.sum(axis=1) + s2 / (2 * np.pi)
    return f


def whittle(y, weights):
    y = y - y.mean()
    n = len(y)
    per = np.abs(np.fft.rfft(y)) ** 2 / (2 * np.pi * n)
    lam = 2 * np.pi * np.arange(len(per)) / n
    keep = slice(1, len(per) - 1 if n % 2 == 0 else len(per))   # drop frequency 0 (and pi)
    per, lam = per[keep], lam[keep]
    spec = make_spectrum(lam, weights)

    def obj(th):
        f = spec(th[0], np.exp(th[1]), np.exp(th[2]), np.exp(th[3]))
        return np.mean(np.log(f) + per / f)

    bounds = [(0.01, 0.95), (-5.0, 1.5), (np.log(1e-4), np.log(2.0)), (-12.0, 1.0)]
    best = None
    for H0 in (0.07, 0.2, 0.4):
        r = minimize(obj, [H0, np.log(0.3), np.log(0.02), np.log(0.01)], method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def estimate(data_dir):
    y, weights = daily_proxy(load_log_prices(data_dir))
    H = float(whittle(y, weights)[0])
    return {"hurst": round(H, 6)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.output, "w") as fh:
        json.dump(estimate(args.data_dir), fh, indent=1)
