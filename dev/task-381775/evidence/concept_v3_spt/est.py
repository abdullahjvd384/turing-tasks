"""Estimators of the anomalous exponent alpha from a dataset of trajectories (prototype)."""
import numpy as np
from scipy.optimize import least_squares


def phi_blur(n, alpha, dt, f):
    """E[(xbar(n dt) - xbar(0))^2] / (2K) for fBm averaged over exposure windows of length w = f dt."""
    w = f * dt
    tau = n * dt
    a2 = alpha + 2
    return ((tau + w) ** a2 - 2 * tau ** a2 + np.abs(tau - w) ** a2 - 2 * w ** a2) / (w * w * (alpha + 1) * a2)


def msd_pairs(trajs, L, n_bins=1, max_frame=None):
    """Pooled squared displacements by lag (1..L) and by frame-position bin of the pair's later point.
    Returns sums S[l, b], counts C[l, b] over both coordinates (counts per coordinate pair)."""
    mf = max_frame or max(int(t[1][-1]) + 1 for t in trajs)
    edges = np.linspace(0, mf, n_bins + 1)
    S = np.zeros((L + 1, n_bins)); C = np.zeros((L + 1, n_bins))
    for _, idx, x, y in trajs:
        pos = {int(j): k for k, j in enumerate(idx)}
        for l in range(1, L + 1):
            a = [pos[j] for j in idx if (j + l) in pos]
            if not a:
                continue
            a = np.array(a); b = np.array([pos[int(idx[k]) + l] for k in a])
            d2 = (x[b] - x[a]) ** 2 + (y[b] - y[a]) ** 2
            bins = np.clip(np.searchsorted(edges, idx[a] + l / 2, side="right") - 1, 0, n_bins - 1)
            np.add.at(S[l], bins, d2)
            np.add.at(C[l], bins, 2.0)
    return S, C


def textbook(trajs, dt, L=10):
    S, C = msd_pairs(trajs, L)
    msd = S[1:, 0] / C[1:, 0]
    lags = np.arange(1, L + 1)
    return float(np.polyfit(np.log(lags * dt), np.log(msd), 1)[0])


def careful(trajs, dt, f, L=10):
    """Exact blur + constant-noise MSD model, lags 1..L, weighted least squares on log scale."""
    S, C = msd_pairs(trajs, L)
    msd = S[1:, 0] / C[1:, 0]
    lags = np.arange(1, L + 1)

    def res(th):
        alpha, lk, ls = th
        return np.log(np.exp(lk) * phi_blur(lags, alpha, dt, f) + 2 * np.exp(ls)) - np.log(msd)
    r = least_squares(res, [0.8, np.log(0.05), np.log(1e-3)], bounds=([0.05, -15, -20], [1.95, 5, 0]))
    return float(r.x[0])


def robust(trajs, dt, f, L=4, n_bins=8):
    """Exact blur model at short lags only, noise variance allowed to differ by frame-position bin."""
    S, C = msd_pairs(trajs, L, n_bins=n_bins)
    lags = np.arange(1, L + 1)
    mask = C[1:] > 50

    def res(th):
        alpha, lk = th[0], th[1]
        ns = np.exp(th[2:])                          # per-bin noise variance (per coordinate)
        model = np.exp(lk) * phi_blur(lags, alpha, dt, f)[:, None] + 2 * ns[None, :]
        obs = S[1:] / np.maximum(C[1:], 1)
        wgt = np.sqrt(C[1:])
        return ((np.log(model) - np.log(np.maximum(obs, 1e-30))) * wgt)[mask]
    th0 = np.r_[0.8, np.log(0.05), np.full(n_bins, np.log(1e-3))]
    lo = np.r_[0.05, -15, np.full(n_bins, -20)]; hi = np.r_[1.95, 5, np.full(n_bins, 0)]
    r = least_squares(res, th0, bounds=(lo, hi))
    return float(r.x[0])
