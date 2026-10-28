"""Standard-EM shortcuts used by science_controls.py. Each function takes a dataset directory (cases.csv,
surveillance.json) and returns the spectral radius of its estimated transmission matrix.

  naive_hawkes      three-type Hawkes EM on every detected case (gamma serial interval shape 3, mean 6 days; constant
                    importation rate per group), import flags ignored
  rescaled_naive    naive_hawkes's matrix divided by the detection share of a branching process with this tracing,
                    q = ps / (1 - pt + ps) (ps = pi_symptom, pt = pi_trace + (1 - pi_trace) ps): the usual
                    "correct for under-ascertainment" step
  detected_parents  flagged importations as the only background; every other detected case is attributed to an
                    earlier detected case (parent weights normalised over detected cases only)
  smoother_<w>d     naive_hawkes with a time-varying background mu_i L(t): L is re-estimated at every EM step as the
                    Gaussian-smoothed daily background responsibility (bandwidth w = 7, 15, 20, 30 or 45 days,
                    mean 1), the generic nonparametric treatment of a hidden level; detection taken as a random sample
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
    with open(f"{data_dir}/surveillance.json") as fh:
        s = json.load(fh)
    o = np.argsort(c["onset"].to_numpy(float), kind="stable")
    return (c["onset"].to_numpy(float)[o], c["age_group"].to_numpy(int)[o], c["imported"].to_numpy(int)[o],
            float(s["days"]), float(s["pi_symptom"]), float(s["pi_trace"]))


def _pairs(t):
    lo = np.searchsorted(t, t - CUT)
    child = np.repeat(np.arange(len(t)), np.arange(len(t)) - lo)
    parent = np.concatenate([np.arange(a, c) for c, a in enumerate(lo) if c > a])
    keep = t[child] > t[parent]                             # strictly earlier infector
    return child[keep], parent[keep]


def _em(t, g, T, background, iters=ITERS, width=None):
    """EM for A (and a background per group when `background` is a boolean mask of cases allowed one): constant, or
    mu_i L(t) with L the Gaussian-smoothed (bandwidth `width` days) daily background responsibility, mean 1."""
    sc = SERIAL_MEAN / SERIAL_SHAPE
    C, P = _pairs(t)
    gv = gamma.pdf(t[C] - t[P], SERIAL_SHAPE, scale=sc)
    expo = np.array([gamma.cdf(np.minimum(T - t[g == j], CUT), SERIAL_SHAPE, scale=sc).sum() for j in range(K)])
    A = np.full((K, K), 0.2)
    mu = np.full(K, len(t) / (K * T)) * 0.5
    nday = int(np.ceil(T))
    day = np.minimum(t.astype(int), nday - 1)
    L = np.ones(nday)
    if width is not None:
        u = np.arange(-int(4 * width), int(4 * width) + 1)
        ker = np.exp(-0.5 * (u / width) ** 2)
        norm = np.convolve(np.ones(nday), ker, mode="same")      # edge correction
    for _ in range(iters):
        lp = A[g[C], g[P]] * gv
        bg = np.where(background, mu[g] * L[day], 0.0)
        tot = bg.copy()
        np.add.at(tot, C, lp)
        w = lp / np.maximum(tot[C], 1e-300)
        wb = bg / np.maximum(tot, 1e-300)
        if width is not None:
            daily = np.bincount(day, weights=wb, minlength=nday)
            L = np.convolve(daily, ker, mode="same") / norm
            L = np.maximum(L / L.mean(), 1e-6)
        mu = np.array([wb[g == i].sum() / L.sum() for i in range(K)])
        num = np.zeros((K, K))
        np.add.at(num, (g[C], g[P]), w)
        A = num / np.maximum(expo, 1e-9)[None]
    return A


def _rho(A):
    return float(max(abs(np.linalg.eigvals(A))))


def naive_hawkes(data_dir):
    t, g, imp, T, ps, ptr = _load(data_dir)
    return _rho(_em(t, g, T, np.ones(len(t), bool)))


def rescaled_naive(data_dir):
    t, g, imp, T, ps, ptr = _load(data_dir)
    pt = ptr + (1 - ptr) * ps
    return _rho(_em(t, g, T, np.ones(len(t), bool)) / (ps / (1 - pt + ps)))


def detected_parents(data_dir):
    t, g, imp, T, ps, ptr = _load(data_dir)
    # flagged importations have no infector; every other case must have a detected one (no background term)
    keep_child = imp == 0
    sc = SERIAL_MEAN / SERIAL_SHAPE
    C, P = _pairs(t)
    sel = keep_child[C]
    C, P = C[sel], P[sel]
    gv = gamma.pdf(t[C] - t[P], SERIAL_SHAPE, scale=sc)
    expo = np.array([gamma.cdf(np.minimum(T - t[g == j], CUT), SERIAL_SHAPE, scale=sc).sum() for j in range(K)])
    A = np.full((K, K), 0.2)
    for _ in range(ITERS):
        lp = A[g[C], g[P]] * gv
        tot = np.zeros(len(t))
        np.add.at(tot, C, lp)
        w = lp / np.maximum(tot[C], 1e-300)
        num = np.zeros((K, K))
        np.add.at(num, (g[C], g[P]), w)
        A = num / np.maximum(expo, 1e-9)[None]
    return _rho(A)


def smoother(width):
    def fit(data_dir):
        t, g, imp, T, ps, ptr = _load(data_dir)
        return _rho(_em(t, g, T, np.ones(len(t), bool), width=width))
    return fit


METHODS = {"naive_hawkes": naive_hawkes, "rescaled_naive": rescaled_naive, "detected_parents": detected_parents,
           **{f"smoother_{w}d": smoother(float(w)) for w in (7, 15, 20, 30, 45)}}
