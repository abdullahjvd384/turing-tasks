"""Reference (expert) estimator v2 for the SPT anomalous exponent.

  1. stage drift : common to all particles of the movie -> per absolute frame, the mean displacement of all
                   particles observed at frames t and t+1; its cumulative sum is subtracted from every position
  2. MSD         : pooled squared displacements by lag (1..L) and by bin of time-since-appearance
  3. model       : 2K * Phi(lag; alpha, lam) + 2 sigma^2(bin), Phi = MSD of a camera-blurred, confined
                   (fractional OU) fBm, computed spectrally:
                     MSD(tau) = 4 int_0^inf S(w) sinc^2(w e/2) (1 - cos w tau) dw,  e = exposure time
                     S(w) = C_a w^(1-a) / (w^2 + lam^2), normalised so that lam = 0 gives |tau|^a (no blur)
                   lam = 0 reproduces the closed form `est.phi_blur` (checked in __main__)
  4. weighted least squares on log scale (weights = pair counts), alpha, log K, log lam, log sigma^2(bin)
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import gamma

import est as Es

W = np.exp(np.linspace(np.log(1e-9), np.log(5e4), 9000))
DLW = np.log(W[1]) - np.log(W[0])


def c_alpha(a):
    I = np.pi / 2 if abs(a - 1) < 1e-9 else gamma(1 - a) * np.cos(np.pi * a / 2) / a
    return 1.0 / (4 * I)


def phi_spec(lags, a, lam, dt, f):
    """Blurred confined-fBm MSD per coordinate, divided by 2K, at integer lags (seconds via dt)."""
    w = W / dt
    e = f * dt
    S = c_alpha(a) * w ** (1 - a) / (w ** 2 + lam ** 2) * np.sinc(w * e / (2 * np.pi)) ** 2
    return np.array([4 * np.sum(S * (1 - np.cos(w * l * dt)) * w) * DLW for l in lags])


def remove_common_drift(trajs):
    tmax = max(int(t[1][-1]) for t in trajs) + 2
    sx, sy, cnt = np.zeros(tmax), np.zeros(tmax), np.zeros(tmax)
    for _, idx, x, y in trajs:
        cons = np.nonzero(np.diff(idx) == 1)[0]
        t0 = idx[cons]
        np.add.at(sx, t0, x[cons + 1] - x[cons])
        np.add.at(sy, t0, y[cons + 1] - y[cons])
        np.add.at(cnt, t0, 1)
    vx = np.where(cnt > 0, sx / np.maximum(cnt, 1), 0.0)
    vy = np.where(cnt > 0, sy / np.maximum(cnt, 1), 0.0)
    dx, dy = np.r_[0, np.cumsum(vx)], np.r_[0, np.cumsum(vy)]
    return [(i, idx, x - dx[idx], y - dy[idx]) for i, idx, x, y in trajs]


def msd_rel(trajs, L, n_bins, max_rel=200):
    """Pooled squared displacements by lag and by bin of the pair midpoint's time-since-appearance."""
    edges = np.linspace(0, max_rel, n_bins + 1)
    S = np.zeros((L + 1, n_bins)); C = np.zeros((L + 1, n_bins))
    for _, idx, x, y in trajs:
        rel = idx - idx[0]
        pos = {int(j): k for k, j in enumerate(rel)}
        for l in range(1, L + 1):
            a = np.array([pos[j] for j in rel if (j + l) in pos], dtype=int)
            if a.size == 0:
                continue
            b = np.array([pos[int(rel[k]) + l] for k in a])
            d2 = (x[b] - x[a]) ** 2 + (y[b] - y[a]) ** 2
            bins = np.clip(np.searchsorted(edges, rel[a] + l / 2, side="right") - 1, 0, n_bins - 1)
            np.add.at(S[l], bins, d2)
            np.add.at(C[l], bins, 2.0)
    return S, C


def reference(trajs, dt, f, L=20, n_bins=6, drift=True):
    tr = remove_common_drift(trajs) if drift else trajs
    S, C = msd_rel(tr, L, n_bins)
    lags = np.arange(1, L + 1)
    obs = S[1:] / np.maximum(C[1:], 1)
    mask = C[1:] > 40
    wgt = np.sqrt(C[1:])

    def res(th):
        a, lk, ll = th[0], th[1], th[2]
        ns = np.exp(th[3:])
        model = np.exp(lk) * phi_spec(lags, a, np.exp(ll), dt, f)[:, None] + 2 * ns[None, :]
        return ((np.log(model) - np.log(np.maximum(obs, 1e-30))) * wgt)[mask]
    best = None
    for a0, l0 in ((0.6, -3.0), (1.2, -3.0), (0.8, 1.0)):
        th0 = np.r_[a0, np.log(0.05), l0, np.full(n_bins, np.log(1e-3))]
        lo = np.r_[0.05, -15, -8, np.full(n_bins, -20)]; hi = np.r_[1.95, 5, 5, np.full(n_bins, 0)]
        r = least_squares(res, th0, bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    return float(best.x[0])


if __name__ == "__main__":
    lags = np.arange(1, 11)
    for a in (0.4, 1.0, 1.5):
        exact = Es.phi_blur(lags, a, 0.02, 0.8)
        spec = phi_spec(lags, a, 0.0, 0.02, 0.8)
        print(f"alpha={a}: max rel diff spectral vs closed form (lam=0) = {np.max(np.abs(spec / exact - 1)):.2e}")
