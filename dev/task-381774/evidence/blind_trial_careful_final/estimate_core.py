#!/usr/bin/env python3
"""Estimate the Hurst exponent H of log-volatility from one-minute prices.

Pipeline
  1. Intraday log returns (overnight moves dropped).
  2. Per-day Gaussian quasi-MLE of (integrated variance IV_d, noise variance)
     under r = diffusion (variance IV_d * w_i, w = intraday seasonal shape)
     + MA(1) microstructure noise (e_i - e_{i-1}); jump returns are flagged
     and marginalised out.  The seasonal shape w is re-estimated iteratively.
  3. Parametric bootstrap of the per-day MLE gives the measurement-error
     variance of log(IV_d) (a white "nugget").
  4. Band-limited Whittle fit of the spectrum of log(IV_d):
        f(lambda) = 4 * sum_m f_fOU(lambda + 2 pi m) |W(lambda + 2 pi m)|^2
                    + nugget / (2 pi),
     where f_fOU(w) = eta^2 C_H |w|^(1-2H) / (kappa^2 + w^2) is the fOU
     spectral density and W the Fourier transform of the intraday averaging
     window.  Only frequencies with period shorter than a few days are used,
     so the smooth slow component Z (whose spectrum is negligible there)
     does not enter.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp")
import numba as nb  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import gammaln  # noqa: E402

NMIN = 390
NDAYS_EXPECTED = 3780


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_returns(data_dir):
    import pandas as pd
    df = pd.read_csv(os.path.join(data_dir, "prices.csv.gz"))
    df = df.sort_values(["day", "minute"])
    days = np.sort(df["day"].unique())
    nd = len(days)
    P = np.full((nd, NMIN + 1), np.nan)
    di = np.searchsorted(days, df["day"].values)
    P[di, df["minute"].values.astype(int)] = df["price"].values.astype(float)
    # fill any missing prices by previous value (should not happen)
    for d in range(nd):
        row = P[d]
        if np.isnan(row).any():
            idx = np.where(~np.isnan(row))[0]
            if len(idx) == 0:
                P[d] = P[d - 1, -1] if d > 0 else 1.0
                continue
            P[d] = np.interp(np.arange(NMIN + 1), idx, row[idx])
    lp = np.log(P)
    r = np.diff(lp, axis=1)
    return r


# ----------------------------------------------------------------------------
# per-day MLE for (IV, theta = omega^2 / IV)
# ----------------------------------------------------------------------------
@nb.njit(cache=False)
def _prof_ll(r, w, jmask, theta, big):
    """Profile log-lik over IV for covariance IV*(diag(w) + theta*T) (+ big on
    flagged returns). Returns (ll, IVhat)."""
    n = r.shape[0]
    b = -theta
    logdet = 0.0
    quad = 0.0
    dprev = 0.0
    zprev = 0.0
    for i in range(n):
        a = w[i] + 2.0 * theta
        if jmask[i]:
            a += big
        if i == 0:
            d = a
            z = r[i]
        else:
            l = b / dprev
            d = a - l * b
            z = r[i] - l * zprev
        logdet += math.log(d)
        quad += z * z / d
        dprev = d
        zprev = z
    nn = n - 0.0
    for i in range(n):
        if jmask[i]:
            nn -= 1.0
    iv = quad / nn
    ll = -0.5 * nn * math.log(iv) - 0.5 * logdet
    return ll, iv


@nb.njit(cache=False)
def _fit_day(r, w, jmask, big):
    # grid search on log theta then golden section refinement
    lo = math.log(1e-8)
    hi = math.log(5e-2)
    ng = 36
    best = -1e300
    bi = 0
    for k in range(ng):
        lt = lo + (hi - lo) * k / (ng - 1)
        ll, iv = _prof_ll(r, w, jmask, math.exp(lt), big)
        if ll > best:
            best = ll
            bi = k
    step = (hi - lo) / (ng - 1)
    a = lo + (bi - 1) * step
    c = lo + (bi + 1) * step
    gr = 0.6180339887498949
    x1 = c - gr * (c - a)
    x2 = a + gr * (c - a)
    f1 = _prof_ll(r, w, jmask, math.exp(x1), big)[0]
    f2 = _prof_ll(r, w, jmask, math.exp(x2), big)[0]
    for it in range(40):
        if f1 > f2:
            c = x2
            x2 = x1
            f2 = f1
            x1 = c - gr * (c - a)
            f1 = _prof_ll(r, w, jmask, math.exp(x1), big)[0]
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = a + gr * (c - a)
            f2 = _prof_ll(r, w, jmask, math.exp(x2), big)[0]
    lt = 0.5 * (a + c)
    th = math.exp(lt)
    ll, iv = _prof_ll(r, w, jmask, th, big)
    return iv, th


@nb.njit(cache=False)
def _fit_all(R, w, J, big):
    nd = R.shape[0]
    iv = np.empty(nd)
    th = np.empty(nd)
    for d in range(nd):
        iv[d], th[d] = _fit_day(R[d], w, J[d], big)
    return iv, th


@nb.njit(cache=False)
def _std_innov(r, w, jmask, theta, iv):
    """Standardised one-step prediction innovations (jump flags ignored)."""
    n = r.shape[0]
    b = -theta * iv
    out = np.empty(n)
    dprev = 0.0
    zprev = 0.0
    for i in range(n):
        a = (w[i] + 2.0 * theta) * iv
        if i == 0:
            d = a
            z = r[i]
        else:
            l = b / dprev
            d = a - l * b
            z = r[i] - l * zprev
        out[i] = z / math.sqrt(d)
        dprev = d
        zprev = z
    return out


def flag_jumps(R, w, iv, th, thr):
    nd, n = R.shape
    J = np.zeros((nd, n), dtype=np.bool_)
    for d in range(nd):
        # marginal sd of each return
        sd = np.sqrt(iv[d] * (w + 2.0 * th[d]))
        J[d] = np.abs(R[d]) > thr * sd
    return J


def estimate_daily(R, n_iter=4, thr=4.5):
    nd, n = R.shape
    rv = (R ** 2).sum(1)
    rv = np.where(rv > 0, rv, np.median(rv))
    w = np.median(R ** 2 / rv[:, None], axis=0)
    w = np.maximum(w, 1e-3 * w.mean())
    w /= w.sum()
    J = np.zeros((nd, n), dtype=np.bool_)
    big = 1e4
    for it in range(n_iter):
        iv, th = _fit_all(R, w, J, big)
        J = flag_jumps(R, w, iv, th, thr)
        # update seasonal shape: E r_i^2 = IV (w_i + 2 theta)
        num = (R ** 2 / iv[:, None] - 2.0 * th[:, None])
        num = np.where(J, np.nan, num)
        wn = np.nanmean(num, axis=0)
        wn = np.maximum(wn, 0.05 * np.nanmean(wn))
        w = wn / wn.sum()
    iv, th = _fit_all(R, w, J, big)
    return iv, th, w, J


@nb.njit(cache=False)
def _boot(w, iv, th, J, nrep, big, seed):
    np.random.seed(seed)
    nd = iv.shape[0]
    n = w.shape[0]
    ev = np.empty(nd)
    eb = np.empty(nd)
    r = np.empty(n)
    sw = np.sqrt(w)
    for d in range(nd):
        s1 = 0.0
        s2 = 0.0
        om = math.sqrt(th[d] * iv[d])
        siv = math.sqrt(iv[d])
        for k in range(nrep):
            eprev = om * np.random.randn()
            for i in range(n):
                e = om * np.random.randn()
                r[i] = siv * sw[i] * np.random.randn() + e - eprev
                eprev = e
            ivb, thb = _fit_day(r, w, J[d], big)
            x = math.log(ivb / iv[d])
            s1 += x
            s2 += x * x
        m = s1 / nrep
        eb[d] = m
        ev[d] = s2 / nrep - m * m
    return ev, eb



@nb.njit(cache=False)
def _ll_block(r, w, jm, s2, om2, big):
    n = r.shape[0]
    b = -om2
    logdet = 0.0
    quad = 0.0
    dprev = 0.0
    zprev = 0.0
    for i in range(n):
        a = s2 * w[i] + 2.0 * om2
        if jm[i]:
            a += big * (s2 * w[i] + 2.0 * om2)
        if i == 0:
            d = a
            z = r[i]
        else:
            l = b / dprev
            d = a - l * b
            z = r[i] - l * zprev
        logdet += math.log(d)
        quad += z * z / d
        dprev = d
        zprev = z
    return -0.5 * logdet - 0.5 * quad


