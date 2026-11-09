"""Prototype reference for #404499: exact binned moments of a Cox-Hawkes process + Gaussian composite likelihood.

Model (per session): dN = Psi * (mu dt + dM), Psi = (delta - G)^-1 the resolvent of the kernel G_ij(s) = A_ij g_j(s),
mu_j(u) = shape_j(u) L_j(u) with a persistent exogenous level (mean 1, variance v, correlation exp(-|u|/tau)).
Hence  E dN = Psi * shape,   Cov dN = Psi * [ diag(E lambda) + Cov(mu) ] * Psi^T,
binned exactly on 1-s cells (each event uniform in its cell, first-generation offsets from the exact Lomax CDF).
The mean carries no information on A once the shape is free, so the shape (piecewise linear, 16 knots per type) is
profiled out by non-negative least squares on the average bar of the day; A, the kernel parameters and the level
(v, tau >= 420 s) maximise a Gaussian composite likelihood over overlapping 30-bar blocks of every session, using
only recorded bars (outages: the process runs on, the bars are just missing).

usage: python moments.py <npz from probe> <out.json>    (prototype; the shipped estimator reads CSV)
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize, nnls

D = 3
BAR = 60
NBAR = 390
L_CUT = 600.0
H = 8192            # resolvent horizon (s)
NFFT = 16384
KM = 90             # bins of descendants propagated for the mean and the level part
KC = 40             # bins of descendants propagated for the martingale part
BLK, STRIDE = 30, 15
KNOTS = np.array([0, 15, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, 375, 390], float)
TAU_MIN = 420.0


# ----------------------------------------------------------------------------- kernel and resolvent
def _int_cdf(s, c, g):
    """int_0^s G(x) dx for the truncated Lomax CDF G (G = 1 beyond the cut, 0 below 0)."""
    s = np.maximum(np.asarray(s, float), 0.0)
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    sc = np.minimum(s, L_CUT)
    part = (sc - c * ((1.0 + sc / c) ** (1.0 - g) - 1.0) / (1.0 - g)) / z
    return part + np.maximum(s - L_CUT, 0.0)


def cell_kernel(c, g):
    """P(child cell - parent cell = n), parent uniform in its 1-s cell: second difference of int G."""
    n = np.arange(0, int(L_CUT) + 2, dtype=float)
    I = _int_cdf(n + 1, c, g) - 2 * _int_cdf(n, c, g) + _int_cdf(n - 1, c, g)
    return np.clip(I, 0.0, None)


def resolvent(A, c, g):
    """Psi[n] (n = 0..H-1, 3x3): expected number of type-i events in cell t+n caused (incl. itself) by a type-j event
    in cell t."""
    q = np.zeros((D, NFFT))
    for j in range(D):
        k = cell_kernel(c[j], g[j]); q[j, :len(k)] = k
    qh = np.fft.rfft(q, axis=1)                       # (D, F)
    G = A[None, :, :] * qh.T[:, None, :]              # (F, i, j)
    Psi_h = np.linalg.inv(np.eye(D)[None] - G)
    Psi = np.fft.irfft(Psi_h, n=NFFT, axis=0)[:H]      # (H, i, j)
    return Psi


def bin_weights(Psi):
    """W[k, p, i, j]: expected type-i events in bar offset k from a type-j source in cell p of its bar."""
    C = np.concatenate([np.zeros((1, D, D)), np.cumsum(Psi, axis=0)])   # C[n] = sum_{m<n}
    k = np.arange(KM + 1)[:, None]; p = np.arange(BAR)[None, :]
    hi = np.clip((k + 1) * BAR - p, 0, H); lo = np.clip(k * BAR - p, 0, H)
    return C[hi] - C[lo]


# ----------------------------------------------------------------------------- moments
def basis_bar_mass():
    """Phi[kappa, a]: integral over bar a of the piecewise-linear hat function kappa (time in minutes)."""
    u = (np.arange(NBAR * BAR) + 0.5) / BAR                  # cell centres in minutes
    Phi = np.zeros((len(KNOTS), NBAR))
    for kk in range(len(KNOTS)):
        hat = np.zeros_like(u)
        if kk > 0:
            l, m = KNOTS[kk - 1], KNOTS[kk]; sel = (u >= l) & (u <= m); hat[sel] = (u[sel] - l) / (m - l)
        if kk < len(KNOTS) - 1:
            m, r = KNOTS[kk], KNOTS[kk + 1]; sel = (u >= m) & (u <= r); hat[sel] = (r - u[sel]) / (r - m)
        Phi[kk] = hat.reshape(NBAR, BAR).sum(1)
    return Phi


PHI = basis_bar_mass()


def propagate(B, Wbar):
    """E[N_{i,b}] = sum_j sum_a B[j, a] Wbar[b - a, i, j]."""
    out = np.zeros((NBAR, D))
    for i in range(D):
        for j in range(D):
            out[:, i] += np.convolve(B[j], Wbar[:, i, j])[:NBAR]
    return out


NF_SHAPE = 1024
PHI_HAT = np.fft.rfft(PHI, n=NF_SHAPE, axis=1)                    # (n_knots, F)


def fit_shape(ybar, wts, Wbar):
    """Background mass per bar B[j, a] = sum_kappa theta[j, kappa] Phi[kappa, a], theta >= 0, matched to ybar.
    Design columns (propagated hat functions) by one FFT convolution."""
    Wh = np.fft.rfft(Wbar, n=NF_SHAPE, axis=0)                     # (F, i, j)
    Xh = PHI_HAT[None, :, None, :] * np.transpose(Wh, (2, 1, 0))[:, None, :, :]   # (j, kappa, i, F)
    Xc = np.fft.irfft(Xh, n=NF_SHAPE, axis=3)[..., :NBAR]          # (j, kappa, i, b)
    X = np.transpose(Xc, (3, 2, 0, 1)).reshape(NBAR * D, D * len(KNOTS))   # rows (b, i), cols (j, kappa)
    sw = np.sqrt(wts.ravel())
    theta, _ = nnls(X * sw[:, None], ybar.ravel() * sw)
    B = theta.reshape(D, len(KNOTS)) @ PHI
    return B, (X @ theta).reshape(NBAR, D)


def level_corr(n, tau):
    """Correlation of bar averages of an exp(-|u|/tau) process, bar lags 0..n-1."""
    y = BAR / tau
    d = np.arange(n, dtype=float)
    r = np.exp(-d * y) * (np.sinh(y / 2) / (y / 2)) ** 2
    r[0] = 2.0 * (y - 1.0 + np.exp(-y)) / (y * y)
    return r


class CovBuilder:
    """Pre-computes, for one parameter value, everything the block covariances share.

    Martingale part: Q[k, i, l, m, j] = sum_p W[k, p, i, j] W[l, p, m, j] for bar offsets k, l (padded by BLK zero
    offsets on the negative side), so a source bar a adds sum_j lam_j(a) Q[b - a, :, b' - a, :, j].
    Level part: T[(b, i), s, j] = Wbar[b - a_s, i, j] for the KM + BLK source bars of a block (Toeplitz)."""

    def __init__(self, W, Wbar, B, mean, v, tau):
        K2 = KC + BLK
        Wp = np.zeros((BLK + K2, BAR, D, D)); Wp[BLK:] = W[:K2]          # offset k stored at k + BLK
        self.Q = np.einsum("kpij,lpmj->kilmj", Wp, Wp, optimize=True)    # (BLK+K2, D, BLK+K2, D, D)
        self.lam = mean / BAR
        ns = KM + BLK
        T = np.zeros((BLK, D, ns, D))
        for s in range(ns):                       # source s sits at bar b0 - KM + s
            for b in range(BLK):
                k = b + KM - s
                if 0 <= k <= KM:
                    T[b, :, s, :] = Wbar[k]
        self.T = T
        r = level_corr(ns, tau)
        idx = np.arange(ns)
        self.Kl = v * r[np.abs(idx[:, None] - idx[None, :])]
        self.B = B

    def block(self, b0):
        nb = BLK
        C = np.zeros((nb, D, nb, D))
        for a in range(max(0, b0 - KC), b0 + nb):
            k0 = b0 - a + BLK                     # padded index of offset b0 - a
            C += np.tensordot(self.Q[k0:k0 + nb, :, k0:k0 + nb, :, :], self.lam[a], axes=([4], [0]))
        s0 = max(0, KM - b0)                      # sources before the open do not exist
        srcs = np.arange(b0 - KM + s0, b0 + nb)
        Kl = self.Kl[s0:, s0:]
        for j in range(D):
            Tj = self.T[:, :, s0:, j].reshape(nb * D, -1)
            TB = Tj * self.B[j, srcs][None, :]
            C += (TB @ Kl @ TB.T).reshape(nb, D, nb, D)
        return C.reshape(nb * D, nb * D)


KQ = KC + BLK


class FastCov:
    def __init__(self, W, Wbar, B, mean, v, tau):
        Wk = W[:KQ]                                                     # (KQ, BAR, D, D)
        Q = np.einsum("kpij,lpmj->kilmj", Wk, Wk, optimize=True)         # (KQ, D, KQ, D, D)
        R = np.zeros((BLK, KQ, D, D, D))
        for d in range(BLK):
            k = np.arange(KQ - d)
            R[d, :KQ - d] = Q[k, :, k + d, :, :]
        lam = mean / BAR                                               # (NBAR, D)
        NB = lam.shape[0]
        idx = np.arange(NB)[:, None] - np.arange(KQ)[None, :]
        Lam = np.where(idx[:, :, None] >= 0, lam[np.clip(idx, 0, None)], 0.0)   # (NB, KQ, D)
        self.band = np.einsum("bkj,dkimj->bdim", Lam, R, optimize=True)  # (NB, BLK, D, D)
        ns = KM + BLK
        T = np.zeros((BLK, D, ns, D))
        for s in range(ns):
            for b in range(BLK):
                k = b + KM - s
                if 0 <= k <= KM:
                    T[b, :, s, :] = Wbar[k]
        self.T = T
        r = level_corr(ns, tau)
        ii = np.arange(ns)
        self.Kl = v * r[np.abs(ii[:, None] - ii[None, :])]
        self.B = B
        b = np.arange(BLK)
        self.lo = np.minimum(b[:, None], b[None, :]); self.dd = np.abs(b[:, None] - b[None, :])
        self.upper = (b[:, None] <= b[None, :])

    def block(self, b0):
        nb = BLK
        X = self.band[b0 + self.lo, self.dd]                             # (nb, nb, D, D): [i, m] if b <= b'
        X = np.where(self.upper[:, :, None, None], X, np.swapaxes(X, 2, 3))
        C = X.transpose(0, 2, 1, 3).copy()                               # (b, i, b', m)
        s0 = max(0, KM - b0)
        srcs = np.arange(b0 - KM + s0, b0 + nb)
        Kl = self.Kl[s0:, s0:]
        for j in range(D):
            TB = self.T[:, :, s0:, j].reshape(nb * D, -1) * self.B[j, srcs][None, :]
            C += (TB @ Kl @ TB.T).reshape(nb, D, nb, D)
        return C.reshape(nb * D, nb * D)


def block_cov(W, Wbar, B, mean, v, tau, b0):
    """Covariance of the counts of bars b0..b0+BLK-1 (all types), shape (BLK*D, BLK*D), index (bar, type)."""
    return CovBuilder(W, Wbar, B, mean, v, tau).block(b0)


# ----------------------------------------------------------------------------- likelihood
def unpack(x):
    """x = (A row-major, gamma, log c, log v, log(tau - 420)); box-bounded in the fit (BOUNDS)."""
    A = np.asarray(x[:9], float).reshape(D, D)
    g = np.asarray(x[9:12], float)
    c = np.exp(np.asarray(x[12:15], float))
    v = np.exp(x[15]); tau = TAU_MIN + np.exp(x[16])
    return A, c, g, v, tau


def pack(A, c, g, v, tau):
    return np.concatenate([np.asarray(A, float).ravel(), np.asarray(g, float), np.log(np.asarray(c, float)),
                           [np.log(v), np.log(tau - TAU_MIN)]])


BOUNDS = [(0.0, 1.2)] * 9 + [(0.4, 0.9)] * 3 + [(0.0, np.log(10.0))] * 3 + [(-6.0, 2.0), (0.0, 10.0)]


class Problem:
    def __init__(self, counts, mask, fix_v=None):
        self.y = counts.astype(float)            # (S, NBAR, D)
        self.mask = mask                          # (S, NBAR)
        S = counts.shape[0]
        n = mask.sum(0).astype(float)
        self.ybar = (self.y * mask[:, :, None]).sum(0) / np.maximum(n, 1)[:, None]
        self.wts = np.repeat(n[:, None], D, 1) / np.maximum(self.ybar, 0.2)
        self.blocks = list(range(0, NBAR - BLK + 1, STRIDE))
        self.fix_v = fix_v
        self.cache = {}

    def model(self, x):
        A, c, g, v, tau = unpack(x)
        if self.fix_v is not None:
            v = self.fix_v
        if np.max(np.abs(np.linalg.eigvals(A))) >= 0.98:
            return None
        Psi = resolvent(A, c, g)
        W = bin_weights(Psi)                       # (KM+1, BAR, D, D)
        Wbar = W.sum(1) / BAR                      # per-cell average source -> (KM+1, D, D)
        B, mean = fit_shape(self.ybar, self.wts, Wbar)
        return A, W, Wbar, B, mean, v, tau

    def nll(self, x):
        m = self.model(x)
        if m is None:
            return 1e12
        A, W, Wbar, B, mean, v, tau = m
        cb = FastCov(W, Wbar, B, mean, v, tau)
        tot = 0.0
        for b0 in self.blocks:
            C = cb.block(b0)
            mu = mean[b0:b0 + BLK].ravel()
            yb = self.y[:, b0:b0 + BLK, :].reshape(self.y.shape[0], -1)
            mb = np.repeat(self.mask[:, b0:b0 + BLK], D, axis=1)       # (S, BLK*D)
            full = mb.all(1)
            if full.any():
                L = np.linalg.cholesky(C + 1e-9 * np.eye(len(C)))
                z = np.linalg.solve(L, (yb[full] - mu).T)
                tot += 0.5 * (z * z).sum() + full.sum() * np.log(np.diag(L)).sum()
            for s in np.where(~full & mb.any(1))[0]:
                sel = mb[s]
                L = np.linalg.cholesky(C[np.ix_(sel, sel)] + 1e-9 * np.eye(sel.sum()))
                z = np.linalg.solve(L, yb[s, sel] - mu[sel])
                tot += 0.5 * (z @ z) + np.log(np.diag(L)).sum()
        return tot

    def fit(self, x0, maxiter=600):
        import grad                                # exact gradient (reverse + forward mode), grad.py
        r = minimize(lambda x: grad.nll_grad(self, x), x0, jac=True, method="L-BFGS-B", bounds=BOUNDS,
                     options=dict(maxiter=maxiter))
        return r


def endogenous_fraction(A, W, Wbar, B, mean, mask):
    """1 - E[background count in recorded bars] / E[count in recorded bars], per type (model-based)."""
    n_rec = mask.sum(0).astype(float)          # sessions in which bar b is recorded
    bg = (B.T * n_rec[:, None]).sum(0)          # background mass of type j in recorded bars
    tot = (mean * n_rec[:, None]).sum(0)
    return 1.0 - bg / tot


def estimate(counts, mask, fix_v=None, x0=None, maxiter=600):
    P = Problem(counts, mask, fix_v)
    if x0 is None:
        A0 = np.full((D, D), 0.08) + np.eye(D) * 0.15
        x0 = pack(A0, [3.0] * 3, [0.6] * 3, 0.3, 900.0)
    r = P.fit(x0, maxiter)
    A, W, Wbar, B, mean, v, tau = P.model(r.x)
    A_, c, g, v_, tau_ = unpack(r.x)
    f = endogenous_fraction(A, W, Wbar, B, mean, mask)
    return dict(branching_matrix=A.tolist(), rho=float(np.max(np.abs(np.linalg.eigvals(A)))),
                endogenous_fraction=f.tolist(), c=c.tolist(), gamma=g.tolist(), v=float(v), tau=float(tau),
                nll=float(r.fun), nit=int(r.nit), x=r.x.tolist())
