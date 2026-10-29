"""Standard-EM shortcuts used by science_controls.py (v2 data: cases.csv without importation flags, travel.csv,
surveillance.json). Each function takes a dataset directory and returns the spectral radius of its estimated
transmission matrix.

  naive_hawkes      three-type Hawkes EM on every detected case (gamma serial interval shape 3, mean 6 days), constant
                    importation rate per group; tracing and the travel volume ignored
  travel_hawkes     the same with importation rate mu_i V(t) (the published travel volume); tracing and eta ignored
  smoother_<w>d     travel_hawkes with a time-varying factor on the importations: mu_i V(t) L(t), L re-estimated at every
                    EM step as the Gaussian-smoothed (bandwidth w = 1, 2, 3, 7, 15, 30 or 60 days) ratio of the daily
                    importation responsibilities to the travel volume, mean 1: the generic nonparametric treatment of
                    a hidden importation factor (the pooled smoother that beat an earlier task)
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import gamma

K = 3
SERIAL_SHAPE, SERIAL_MEAN = 3.0, 6.0
CUT = 45.0          # longest infector-infectee lag considered (days); the serial interval's mass beyond it is about 5e-8
ITERS = 500


def _load(data_dir):
    c = pd.read_csv(f"{data_dir}/cases.csv")
    V = pd.read_csv(f"{data_dir}/travel.csv")["volume"].to_numpy(float)
    with open(f"{data_dir}/surveillance.json") as fh:
        s = json.load(fh)
    o = np.argsort(c["onset"].to_numpy(float), kind="stable")
    return (c["onset"].to_numpy(float)[o], c["age_group"].to_numpy(int)[o], V, float(s["days"]))


def _pairs(t):
    lo = np.searchsorted(t, t - CUT)
    child = np.repeat(np.arange(len(t)), np.arange(len(t)) - lo)
    parent = np.concatenate([np.arange(a, c) for c, a in enumerate(lo) if c > a])
    keep = t[child] > t[parent]                             # strictly earlier infector
    return child[keep], parent[keep]


def _em(t, g, T, V=None, width=None, iters=ITERS):
    """EM for A and a background mu_i b(t): b = 1, b = V(day), or b = V(day) L(day) with L smoothed (bandwidth width)."""
    sc = SERIAL_MEAN / SERIAL_SHAPE
    C, P = _pairs(t)
    gv = gamma.pdf(t[C] - t[P], SERIAL_SHAPE, scale=sc)
    expo = np.array([gamma.cdf(np.minimum(T - t[g == j], CUT), SERIAL_SHAPE, scale=sc).sum() for j in range(K)])
    nday = int(np.ceil(T))
    day = np.minimum(t.astype(int), nday - 1)
    Vd = np.ones(nday) if V is None else V[:nday] / V[:nday].mean()
    L = np.ones(nday)
    if width is not None:
        u = np.arange(-int(4 * width), int(4 * width) + 1)
        ker = np.exp(-0.5 * (u / width) ** 2)
        norm = np.convolve(np.ones(nday), ker, mode="same")      # edge correction
    A = np.full((K, K), 0.2)
    mu = np.full(K, len(t) / (K * T)) * 0.5
    for _ in range(iters):
        b = Vd * L
        lp = A[g[C], g[P]] * gv
        bg = mu[g] * b[day]
        tot = bg.copy()
        np.add.at(tot, C, lp)
        w = lp / np.maximum(tot[C], 1e-300)
        wb = bg / np.maximum(tot, 1e-300)
        if width is not None:
            daily = np.bincount(day, weights=wb, minlength=nday)
            sm = np.convolve(daily, ker, mode="same") / norm
            vs = np.convolve(Vd * mu.sum(), ker, mode="same") / norm
            L = np.maximum(sm / np.maximum(vs, 1e-12), 1e-6)
            L = L / L.mean()
            b = Vd * L
        mu = np.array([wb[g == i].sum() / b.sum() for i in range(K)])
        num = np.zeros((K, K))
        np.add.at(num, (g[C], g[P]), w)
        A = num / np.maximum(expo, 1e-9)[None]
    return A


def _rho(A):
    return float(max(abs(np.linalg.eigvals(A))))


def naive_hawkes(data_dir):
    t, g, V, T = _load(data_dir)
    return _rho(_em(t, g, T))


def travel_hawkes(data_dir):
    t, g, V, T = _load(data_dir)
    return _rho(_em(t, g, T, V=V))


def smoother(width):
    def fit(data_dir):
        t, g, V, T = _load(data_dir)
        return _rho(_em(t, g, T, V=V, width=width))
    return fit


METHODS = {"naive_hawkes": naive_hawkes, "travel_hawkes": travel_hawkes,
           **{f"smoother_{w}d": smoother(float(w)) for w in (1, 2, 3, 7, 15, 30, 60)}}
