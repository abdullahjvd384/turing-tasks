"""Generic baseline (negative control): linear Hawkes by deterministic EM with a kernel-smoothed spontaneous rate.

What an analyst writes without the crux: seet calls are taken from a two-component Gaussian mixture fitted to the
peak frequencies at or above 6.8 kHz (posterior >= 0.5) and left out; the remaining calls are a linear Hawkes
process with the stated delay family (0.3 s + truncated power law on [0, 480] s) whose spontaneous rate per
species is a Gaussian smoothing (width W minutes) of the calls' posterior spontaneous weights on 60-s bins, so it
can follow a freeze as a dip of the rate. 60 EM iterations. No silence term.

usage: python3 smoother.py --width-min W --data-dir DIR --output FILE.json
"""
import argparse
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.stats import norm

S = 3
LAT = 0.3
KW = 480.0
REACH = LAT + KW
BIN = 60.0


@njit(cache=False)
def pairs(t, ok):
    n = t.shape[0]
    head = np.zeros(n + 1, np.int64)
    for k in range(n):
        c = 0
        if ok[k]:
            l = k - 1
            while l >= 0 and t[k] - t[l] <= REACH:
                if ok[l] and t[l] < t[k] - LAT:
                    c += 1
                l -= 1
        head[k + 1] = head[k] + c
    par = np.zeros(head[n], np.int64)
    q = 0
    for k in range(n):
        if ok[k]:
            l = k - 1
            while l >= 0 and t[k] - t[l] <= REACH:
                if ok[l] and t[l] < t[k] - LAT:
                    par[q] = l
                    q += 1
                l -= 1
    return head, par


@njit(cache=False)
def estep(t, sp, ok, mu, A, cc, gg, head, par, w, bgw):
    for k in range(t.shape[0]):
        if not ok[k]:
            continue
        i = sp[k]
        tot = mu[k]
        for q in range(head[k], head[k + 1]):
            l = par[q]
            x = t[k] - t[l] - LAT
            j = sp[l]
            v = A[i, j] * (gg[j] / cc[j]) * (1.0 + x / cc[j]) ** (-(1.0 + gg[j])) / (1.0 - (1.0 + KW / cc[j]) ** (-gg[j]))
            w[q] = v
            tot += v
        bgw[k] = mu[k] / tot
        for q in range(head[k], head[k + 1]):
            w[q] /= tot


def gmm2(x, it=200):
    w, m1, m2, s1, s2 = 0.5, np.percentile(x, 30), np.percentile(x, 85), 0.4, 0.3
    for _ in range(it):
        a = w * norm.pdf(x, m1, s1); b = (1 - w) * norm.pdf(x, m2, s2)
        r = b / (a + b + 1e-300)
        w = 1 - r.mean(); m1 = np.sum((1 - r) * x) / np.sum(1 - r); m2 = np.sum(r * x) / np.sum(r)
        s1 = np.sqrt(np.sum((1 - r) * (x - m1) ** 2) / np.sum(1 - r)) + 1e-3
        s2 = np.sqrt(np.sum(r * (x - m2) ** 2) / np.sum(r)) + 1e-3
    return r


def run(width, d):
    ev = pd.read_csv(os.path.join(d, "calls.csv")); rec = pd.read_csv(os.path.join(d, "record.csv"))
    t = ev.time.to_numpy(float) - float(rec.start.iloc[0]); sp = ev.species.to_numpy(np.int64)
    x = ev.peak_khz.to_numpy(float)
    T = float(rec.end.iloc[0] - rec.start.iloc[0]); n = len(t)
    palarm = np.zeros(n)
    band = x >= 6.8
    if band.sum() > 10:
        palarm[band] = gmm2(x[band])
    seet = palarm >= 0.5
    ok = ~seet
    nb = int(np.ceil(T / BIN)); b = np.minimum((t / BIN).astype(int), nb - 1)
    head, par = pairs(t, ok)
    child = np.repeat(np.arange(n), np.diff(head))
    A = np.full((S, S), 0.1); cc = np.full(S, 5.0); gg = np.full(S, 0.75)
    rate = np.zeros((S, nb))
    for i in range(S):
        rate[i] = gaussian_filter1d(np.bincount(b[ok & (sp == i)], minlength=nb) * 0.6, width) / BIN
    w = np.zeros(len(par)); bgw = np.zeros(n)
    lag = t[child] - t[par] - LAT
    for _ in range(60):
        estep(t, sp, ok, np.maximum(rate[sp, b], 1e-12), A, cc, gg, head, par, w, bgw)
        for i in range(S):
            sel = ok & (sp == i)
            rate[i] = gaussian_filter1d(np.bincount(b[sel], weights=bgw[sel], minlength=nb).astype(float), width) / BIN
        for j in range(S):
            m = sp[par] == j
            ww, ll = w[m], lag[m]

            def nll(z, ww=ww, ll=ll):
                c, g = np.exp(z)
                dens = (g / c) * (1.0 + ll / c) ** (-(1.0 + g)) / (1.0 - (1.0 + KW / c) ** (-g))
                return -np.sum(ww * np.log(np.maximum(dens, 1e-300)))
            r = minimize(nll, np.log([cc[j], gg[j]]), method="L-BFGS-B",
                         bounds=[(np.log(2.0), np.log(15.0)), (np.log(0.5), np.log(1.0))])
            cc[j], gg[j] = np.exp(r.x)
            npar = max(int(np.sum(ok & (sp == j))), 1)
            for i in range(S):
                A[i, j] = np.sum(ww[sp[child[m]] == i]) / npar
    f = [float(np.sum((1 - bgw)[ok & (sp == i)]) / np.sum(sp == i)) for i in range(S)]
    return {"response_matrix": np.round(A, 6).tolist(), "response_fraction": np.round(f, 6).tolist(),
            "alarm_share": round(float(seet.mean()), 6)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--width-min", type=float, required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(run(a.width_min, a.data_dir), fh, indent=1)
