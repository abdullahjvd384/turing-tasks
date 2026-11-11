"""Generic baseline (negative control): linear Hawkes by deterministic EM with a kernel-smoothed spontaneous rate.

What an analyst writes without the crux: the spontaneous rate of each species is a Gaussian smoothing (width W
minutes) of the calls' posterior spontaneous weights on 60-s bins (it can follow a short silence as a dip of the
rate); responses use the stated truncated power law; alarm calls are taken from a two-component Gaussian mixture
fitted to the peak frequencies above the lower edge of the alarm band (marks only), excluded as parents and as
children. 60 EM iterations.

usage: python smoother.py WIDTH_MIN DATA_DIR OUT.json
"""
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.stats import norm

S = 3
KW = 60.0
LAT = 0.3
KMAX = KW + LAT
BIN = 60.0


@njit(cache=False)
def kd(s, c, g):
    x = s - LAT
    if x < 0.0:
        return 0.0
    return (g / c) * (1.0 + x / c) ** (-(1.0 + g)) / (1.0 - (1.0 + KW / c) ** (-g))


@njit(cache=False)
def estep(t, sp, ok, mu, A, cc, gg, pw, plag, ppar, bgw):
    n = t.shape[0]; q = 0
    for k in range(n):
        if not ok[k]:
            continue
        i = sp[k]
        tot = mu[k]
        l = k - 1
        m0 = q
        while l >= 0 and t[k] - t[l] <= KMAX:
            if ok[l] and t[l] < t[k]:
                v = A[i, sp[l]] * kd(t[k] - t[l], cc[sp[l]], gg[sp[l]])
                pw[q] = v; plag[q] = t[k] - t[l]; ppar[q] = l; tot += v; q += 1
            l -= 1
        bgw[k] = mu[k] / tot
        for r in range(m0, q):
            pw[r] /= tot
    return q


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
    ev = pd.read_csv(f"{d}/calls.csv"); rec = pd.read_csv(f"{d}/record.csv")
    t = ev.time.to_numpy(float); sp = ev.species.to_numpy(np.int64); x = ev.peak_khz.to_numpy(float)
    T = float(rec.end.iloc[0] - rec.start.iloc[0]); n = len(t)
    palarm = np.zeros(n)
    band = x >= 6.8
    palarm[band] = gmm2(x[band])
    ok = palarm < 0.5
    nb = int(np.ceil(T / BIN)); b = np.minimum((t / BIN).astype(int), nb - 1)
    A = np.full((S, S), 0.1); cc = np.full(S, 1.5); gg = np.full(S, 1.4)
    rate = np.zeros((S, nb))
    for i in range(S):
        rate[i] = np.bincount(b[ok & (sp == i)], minlength=nb) * 0.6 / BIN
    pw = np.zeros(n * 60); plag = np.zeros(n * 60); ppar = np.zeros(n * 60, np.int64); bgw = np.zeros(n)
    for _ in range(60):
        mu = rate[sp, b]
        q = estep(t, sp, ok, mu, A, cc, gg, pw, plag, ppar, bgw)
        w = pw[:q]; lg = plag[:q]; pr = ppar[:q]
        # child index for each pair
        child = np.repeat(np.arange(n), 0)
        # recompute child ids (pairs were written in call order)
        cnt_pairs = np.zeros(n, np.int64)
        tt = t
        lst = []
        for i in range(S):
            sel = ok & (sp == i)
            rate[i] = gaussian_filter1d(np.bincount(b[sel], weights=bgw[sel], minlength=nb).astype(float), width) / BIN
        # children species via pairs: reconstruct by scanning
        ch_sp = np.empty(q, np.int64)
        k_of = np.empty(q, np.int64)
        qq = 0
        for k in np.nonzero(ok)[0]:
            l = k - 1
            while l >= 0 and t[k] - t[l] <= KMAX:
                if ok[l] and t[l] < t[k]:
                    ch_sp[qq] = sp[k]; qq += 1
                l -= 1
        for j in range(S):
            sel = sp[pr] == j
            ww = w[sel]; ll = lg[sel]

            def nll(z):
                c, g = np.exp(z)
                return -np.sum(ww * np.log(np.maximum(kd_np(ll, c, g), 1e-300)))
            r = minimize(nll, np.log([cc[j], gg[j]]), method="L-BFGS-B",
                         bounds=[(np.log(.5), np.log(4)), (np.log(1.), np.log(2.))])
            cc[j], gg[j] = np.exp(r.x)
            npar = np.sum(ok & (sp == j) & (t < T - 1))
            for i in range(S):
                A[i, j] = np.sum(ww[ch_sp[sel] == i]) / max(npar, 1)
    f = [float(np.sum((1 - bgw)[ok & (sp == i)]) / np.sum(sp == i)) for i in range(S)]
    a = [float(np.sum(palarm[sp == i] >= 0.5) / np.sum(sp == i)) for i in range(S)]
    return dict(A=A.tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=f, a=a)


def kd_np(s, c, g):
    x = np.maximum(s - LAT, 0.0)
    return (g / c) * (1.0 + x / c) ** (-(1.0 + g)) / (1.0 - (1.0 + KW / c) ** (-g))


if __name__ == "__main__":
    wmin, d, out = float(sys.argv[1]), sys.argv[2], sys.argv[3]
    r = run(wmin, d)
    tr = json.load(open(f"{d}/truth.json"))
    r["dA"] = float(np.abs(np.asarray(r["A"]) - np.asarray(tr["response_matrix"])).max())
    r["drho"] = r["rho"] - tr["spectral_radius"]
    r["df"] = float(np.abs(np.asarray(r["f"]) - tr["response_fraction"]).max())
    r["da"] = float(np.abs(np.asarray(r["a"]) - tr["alarm_fraction"]).max())
    print("RESULT", d, f"smooth{wmin:g}", "dA %.4f drho %+.4f df %.4f da %.4f" % (r["dA"], r["drho"], r["df"], r["da"]))
    json.dump(r, open(out, "w"), indent=1)
