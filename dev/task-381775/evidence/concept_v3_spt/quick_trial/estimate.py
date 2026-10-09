"""Estimate the anomalous exponent alpha of blurred, noisy (possibly confined /
drifting) 2D fBm trajectories.

Method: noise-free increment cross-covariances.  For lag-n increments
D_n(k) = Y(k+n) - Y(k), the product D_n(k) * D_n(k+m) with m >= 1, m != n has
no common frame, so independent localisation error (whatever its time
dependence, i.e. photobleaching) drops out.  Its expectation is
  0.5*(S(n-m) + S(n+m)) - S(m)
with S the structure function of the exposure-averaged process.  S is
computed spectrally for fBm driven OU (lambda = 0 gives plain fBm) including
the motion-blur filter.  Ensemble means of these products (over molecules,
coordinates, positions) are fitted for (alpha, K, lambda).  Common stage
drift is removed first using the smoothed mean frame-to-frame displacement.
Missing frames (blinking) are handled on a frame grid with NaNs.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import gamma


def load(data_dir):
    t = pd.read_csv(os.path.join(data_dir, "tracks.csv"))
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    return t, meta


def remove_drift(t, win=15):
    t = t.sort_values(["track", "frame"]).copy()
    f0, f1 = int(t.frame.min()), int(t.frame.max())
    nf = f1 - f0 + 1
    g = t.groupby("track")
    dx = g.x.diff().values
    dy = g.y.diff().values
    df = g.frame.diff().values
    ok = df == 1
    fr = t.frame.values[ok] - f0
    sx = np.bincount(fr, dx[ok], minlength=nf)
    sy = np.bincount(fr, dy[ok], minlength=nf)
    cnt = np.bincount(fr, minlength=nf).astype(float)
    # smooth with a box window (sums then divide)
    ker = np.ones(2 * win + 1)
    msx = np.convolve(sx, ker, "same")
    msy = np.convolve(sy, ker, "same")
    mc = np.convolve(cnt, ker, "same")
    vx = np.where(mc > 0, msx / np.maximum(mc, 1), 0.0)
    vy = np.where(mc > 0, msy / np.maximum(mc, 1), 0.0)
    vx[0] = vy[0] = 0.0  # velocity at frame index i = displacement (i-1 -> i)
    px = np.cumsum(vx)
    py = np.cumsum(vy)
    idx = t.frame.values - f0
    t["x"] = t.x.values - px[idx]
    t["y"] = t.y.values - py[idx]
    return t


def stats(t, pairs):
    """Ensemble means of D_n(k) D_n(k+m) for (n, m) in pairs.
    Each molecule weighted equally (per-molecule means, then averaged)."""
    nP = len(pairs)
    acc = np.zeros(nP)
    sq = np.zeros(nP)
    ntr = np.zeros(nP)
    per = []
    for _, g in t.groupby("track"):
        fr = g.frame.values
        L = fr.max() - fr.min() + 1
        X = np.full((L, 2), np.nan)
        X[fr - fr.min()] = g[["x", "y"]].values
        row = np.full(nP, np.nan)
        for j, (n, m) in enumerate(pairs):
            if L < n + m + 1:
                continue
            d = X[n:] - X[:-n]
            p = d[:-m] * d[m:]
            v = p[np.isfinite(p)]
            if v.size >= 4:
                row[j] = v.mean()
        per.append(row)
    per = np.array(per)
    mean = np.nanmean(per, axis=0)
    se = np.nanstd(per, axis=0) / np.sqrt(np.sum(np.isfinite(per), axis=0))
    return mean, se


# ---------- structure function of blurred fBm-OU (frame units) ----------
_W = np.concatenate([np.logspace(-9, np.log10(0.5), 1000, endpoint=False),
                     np.arange(0.5, 80.0, 0.01)])


def Sfun(lags, alpha, K, lam, tau):
    w = _W
    # spectral normalisation: E[(B_t-B_0)^2] = 2 K t^alpha
    if abs(alpha - 1) < 1e-6:
        C = np.pi / 2
    else:
        C = gamma(2 - alpha) * np.cos(np.pi * alpha / 2) / (alpha * (1 - alpha))
    c = K / (2 * C)
    x = w * tau / 2
    sinc2 = (np.sin(x) / x) ** 2
    base = 4 * c * w ** (1 - alpha) * sinc2 / (lam ** 2 + w ** 2)
    out = []
    for L in lags:
        if L == 0:
            out.append(0.0)
            continue
        f = base * (1 - np.cos(w * L))
        val = np.trapz(f, w)
        # tail beyond W: sinc2 ~ 4/(w tau)^2 * 1/2 avg, (1-cos) ~ 1 avg
        Wm = w[-1]
        val += 4 * c * (2 / tau ** 2) * Wm ** (-3 - alpha) / (3 + alpha)
        # low-frequency piece below w[0]: (1-cos wL) ~ (wL)^2/2, sinc2 ~ 1
        w0 = w[0]
        if lam < w0:
            val += 4 * c * L ** 2 / 2 * w0 ** (2 - alpha) / (2 - alpha)
        else:
            val += 4 * c * L ** 2 / 2 * w0 ** (4 - alpha) / ((4 - alpha) * lam ** 2)
        out.append(val)
    return np.array(out)


def model(pairs, alpha, K, lam, tau):
    lags = sorted({abs(n - m) for n, m in pairs} | {n + m for n, m in pairs}
                  | {m for n, m in pairs})
    S = dict(zip(lags, Sfun(lags, alpha, K, lam, tau)))
    return np.array([0.5 * (S[abs(n - m)] + S[n + m]) - S[m] for n, m in pairs])


def fit(mean, se, pairs, tau, confine=True):
    scale = np.abs(mean).max()
    y = mean / scale
    s = se / scale

    def res(p):
        a, lk, ll = p
        lam = np.exp(ll) if confine else 0.0
        return (model(pairs, a, np.exp(lk), lam, tau) - y) / s

    best = None
    for a0 in (0.4, 0.8, 1.2, 1.6):
        for l0 in ((-4.0, -1.5) if confine else (-10.0,)):
            p0 = [a0, np.log(max(y[0], 1e-3) / 2), l0]
            lb = [0.02, -30, -12 if confine else -10.1]
            ub = [1.98, 10, 3 if confine else -9.9]
            try:
                r = least_squares(res, p0, bounds=(lb, ub))
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    t, meta = load(a.data_dir)
    tau = meta["exposure_s"] / meta["frame_interval_s"]
    t = remove_drift(t)
    N = 16
    pairs = [(n, 1) for n in range(2, N + 1)] + [(1, m) for m in range(2, 6)]
    mean, se = stats(t, pairs)
    ok = np.isfinite(mean) & np.isfinite(se) & (se > 0)
    pairs = [p for p, o in zip(pairs, ok) if o]
    mean, se = mean[ok], se[ok]
    r = fit(mean, se, pairs, tau, confine=True)
    r0 = fit(mean, se, pairs, tau, confine=False)
    # use the confined model only when it clearly improves the fit
    # (avoids spurious lambda inflating alpha variance/bias)
    alpha = float(r.x[0]) if (r0.cost - r.cost) > 2.0 else float(r0.x[0])
    if a.verbose:
        print("confine fit: alpha=%.4f K=%.4g lam=%.4g cost=%.2f"
              % (r.x[0], np.exp(r.x[1]), np.exp(r.x[2]), r.cost))
        print("fBm fit:     alpha=%.4f cost=%.2f" % (r0.x[0], r0.cost))
    with open(a.output, "w") as f:
        json.dump({"alpha": alpha}, f)


if __name__ == "__main__":
    main()
