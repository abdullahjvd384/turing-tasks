"""Shortcut estimators an agent would write for bar data (negative-control candidates for #404499).

inar(p):        linear Poisson autoregression of each type's bar count on p lagged bars of all types plus half-hour
                time-of-day effects (Kirchner's INAR(p) approximation of a binned Hawkes process); lag 0 cannot enter.
smoother_inar:  the same, with the background multiplied by a level estimated by Gaussian smoothing of each
                session's own counts (width w bars): the GPT-style pooled-smoother family.
(the reference without its level, moments.estimate(fix_v=~0), and #381730's reference on jittered times are run
 from probe.py.)
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

D, NBAR = 3, 390
TOD = 30            # bars per time-of-day block


def _design(counts, mask, p):
    S = counts.shape[0]
    rows_y, rows_x, rows_b, rows_s, rows_t = [], [], [], [], []
    for s in range(S):
        for b in range(p, NBAR):
            if not mask[s, b - p:b + 1].all():
                continue
            rows_y.append(counts[s, b]); rows_x.append(counts[s, b - p:b][::-1].ravel())   # lag 1..p, all types
            rows_b.append(b // TOD); rows_s.append(s); rows_t.append(b)
    return (np.array(rows_y, float), np.array(rows_x, float), np.array(rows_b), np.array(rows_s), np.array(rows_t))


def _fit_linear_poisson(y, X, Z):
    """max sum y log(Z nu + X a) - (Z nu + X a), nu, a >= 0 (Z: one-hot blocks, possibly level-weighted)."""
    nz, nx = Z.shape[1], X.shape[1]

    def f(th):
        lam = Z @ th[:nz] + X @ th[nz:]
        lam = np.maximum(lam, 1e-10)
        val = -(y * np.log(lam) - lam).sum()
        r = 1.0 - y / lam
        g = np.concatenate([Z.T @ r, X.T @ r])
        return val, g
    th0 = np.concatenate([np.full(nz, max(y.mean(), 0.1) * 0.6), np.full(nx, 0.01)])
    res = minimize(f, th0, jac=True, method="L-BFGS-B", bounds=[(1e-8, None)] * (nz + nx),
                   options=dict(maxiter=2000))
    return res.x[:nz], res.x[nz:]


def inar(counts, mask, p=10, level=None):
    y, X, blk, ses, bar = _design(counts, mask, p)
    nblk = NBAR // TOD + 1
    A = np.zeros((D, D)); bg = np.zeros(D); tot = np.zeros(D)
    for i in range(D):
        Z = np.zeros((len(y), nblk)); Z[np.arange(len(y)), blk] = 1.0
        if level is not None:
            Z *= level[ses, bar, i][:, None]
        nu, a = _fit_linear_poisson(y[:, i], X, Z)
        A[i] = a.reshape(p, D).sum(0)
        bg[i] = (Z @ nu).sum(); tot[i] = bg[i] + (X @ a).sum()
    return dict(branching_matrix=A.tolist(), rho=float(np.max(np.abs(np.linalg.eigvals(A)))),
                endogenous_fraction=(1.0 - bg / tot).tolist())


def smoothed_level(counts, mask, w):
    """Per-session level: masked Gaussian smoothing of counts divided by the smoothed average bar of the day."""
    m = mask[:, :, None].astype(float)
    ybar = (counts * m).sum(0) / np.maximum(m.sum(0), 1)
    num = gaussian_filter1d(counts * m, w, axis=1, mode="nearest")
    den = gaussian_filter1d(np.broadcast_to(ybar, counts.shape) * m, w, axis=1, mode="nearest")
    lev = num / np.maximum(den, 1e-6)
    return np.clip(lev, 0.05, 20.0)


def smoother_inar(counts, mask, w, p=10):
    return inar(counts, mask, p, level=smoothed_level(counts, mask, w))
