"""Generic baseline (negative control): a linear Hawkes fit by deterministic EM with a nonparametric spontaneous rate.

What an analyst writes without the crux: spontaneous rate of each species = Gaussian kernel smoothing (width w) of the
songs' posterior probabilities of being spontaneous; answers Poisson with mean A_ij per song (no listener cap, no
salience) and the stated delay family (1.5 s + truncated Lomax on [0, 120] s, MLE per singing species); the response
fraction from the EM responsibilities; the salience variance from the expected answer counts by the Poisson count moment
V = sum_l E[N_l (N_l - 1)] / sum_l m_l^2 - 1 (m_l the expected answers of song l), with E[N(N-1)] from the
responsibilities (sum over pairs of answer probabilities). 60 EM iterations.

usage: python smoother_controls.py WIDTH_MIN --data-dir DIR --output FILE.json
"""
import argparse
import json
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

S = 3
LAT = 1.5
SUP = 120.0
BIN = 60.0


@njit(cache=False)
def gpdf(s, c, g):
    x = s - LAT
    if x < 0.0 or x > SUP:
        return 0.0
    return (g / c) * (1.0 + x / c) ** (-(1.0 + g)) / (1.0 - (1.0 + SUP / c) ** (-g))


@njit(cache=False)
def estep(t, sp, mu_ev, A, cc, gg, resp_par, resp_lag, resp_k, bg, out_sum, out_sq, lagw):
    """Responsibilities: bg[k] = P(song k spontaneous); for every candidate pair the answer probability; per parent the
    sum and the sum of squares of its children's answer probabilities (for the pair moment)."""
    n = t.shape[0]; lo = 0; pos = 0
    for k in range(n):
        while t[k] - t[lo] > LAT + SUP:
            lo += 1
        tot = mu_ev[k]
        start = pos
        for l in range(lo, k):
            v = A[sp[k], sp[l]] * gpdf(t[k] - t[l], cc[sp[l]], gg[sp[l]])
            if v > 0.0:
                resp_par[pos] = l; resp_lag[pos] = t[k] - t[l]; resp_k[pos] = k; lagw[pos] = v
                tot += v; pos += 1
        bg[k] = mu_ev[k] / tot
        for r in range(start, pos):
            lagw[r] /= tot
            out_sum[resp_par[r]] += lagw[r]
            out_sq[resp_par[r]] += lagw[r] * lagw[r]
    return pos


def kcost(x, lags, w):
    c, g = np.exp(x)
    xs = lags - LAT
    v = np.log(g / c) - (1 + g) * np.log1p(xs / c) - np.log(1 - (1 + SUP / c) ** (-g))
    return -(w * v).sum()


def fit(data_dir, width_min, iters=60):
    ev = pd.read_csv(os.path.join(data_dir, "calls.csv")); rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; sp = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, sp = t[o], sp[o]
    n = len(t); T = t1 - t0
    nb = int(np.ceil(T / BIN)); b = np.minimum((t / BIN).astype(int), nb - 1)
    A = np.full((S, S), 0.1); cc = np.full(S, 3.0); gg = np.full(S, 1.0)
    bg = np.full(n, 0.6)
    cap = int(n * 40)
    for _ in range(iters):
        mu = np.zeros((S, nb))
        for i in range(S):
            x = np.bincount(b[sp == i], weights=bg[sp == i], minlength=nb).astype(float)
            mu[i] = np.maximum(gaussian_filter1d(x, width_min * 60.0 / BIN, mode="nearest"), 1e-9) / BIN
        mu_ev = mu[sp, b]
        rp = np.zeros(cap, np.int64); rl = np.zeros(cap); rk = np.zeros(cap, np.int64); lw = np.zeros(cap)
        osum = np.zeros(n); osq = np.zeros(n)
        m = estep(t, sp, mu_ev, A, cc, gg, rp, rl, rk, bg, osum, osq, lw)
        rp, rl, rk, lw = rp[:m], rl[:m], rk[:m], lw[:m]
        cnt = np.zeros((S, S)); np.add.at(cnt, (sp[rk], sp[rp]), lw)
        A = cnt / np.maximum(np.bincount(sp, minlength=S), 1)[None, :]
        for j in range(S):
            sel = sp[rp] == j
            r = minimize(kcost, np.log([cc[j], gg[j]]), args=(rl[sel], lw[sel]), method="L-BFGS-B",
                         bounds=[(0.0, math.log(10.0)), (math.log(0.7), math.log(1.5))], options={"maxiter": 30})
            cc[j], gg[j] = np.exp(r.x)
    f = np.array([1.0 - bg[sp == i].mean() for i in range(S)])
    mexp = A.sum(0)[sp]
    pairs = osum ** 2 - osq                         # E[N(N-1)] under independent answer indicators
    V = max(pairs.sum() / (mexp ** 2).sum() - 1.0, 0.0)
    return A, f, V


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("width", type=float)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    A, f, V = fit(a.data_dir, a.width)
    with open(a.output, "w") as fh:
        json.dump({"response_matrix": [[float(x) for x in r] for r in np.round(A, 6)],
                   "response_fraction": [float(x) for x in np.round(np.clip(f, 0, 1), 6)],
                   "salience_variance": float(round(V, 6))}, fh, indent=1)
