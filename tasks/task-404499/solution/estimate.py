"""Reference estimator for binned-error-cascades: exact binned moments of the Cox-Hawkes process inside a Gaussian
composite likelihood.

usage: python3 estimate.py --data-dir <DIR> --output <FILE>

Model. Per session, the error counts of the three services in the 1-s cells of the session follow
    dN = Psi * (mu dt + dM),   Psi = (delta - G)^-1,   G_ij(s) = A_ij g_j(s),
with mu_j = m_j s_j(tau) L_j(t) and M the compensated cluster-immigration martingale. Therefore
    E dN   = Psi * (m s),
    Cov dN = Psi * [ diag(E lambda) + Cov(mu) ] * Psi^T,
with Cov(mu_i(t), mu_j(t')) = m_i m_j s_i(t) s_j(t') K_ij(t' - t), K the cross-service covariance of the stated level
L_i = F M U_i (Problem.level_factors). Both moments are binned EXACTLY into the 1-minute bars:
  * Psi is the discrete resolvent on 1-s cells, computed by FFT from the cell kernel (the first-generation offset
    between the parent's and the child's cell when the parent is uniform in its cell: a second difference of the
    integrated truncated-Lomax CDF);
  * W[k, p, i, j] = expected service-i errors in bar offset k caused (itself included) by a service-j error in cell p of
    its bar; the martingale part of the bar covariance is sum_a sum_p lam_j(a) W[b-a, p, i, j] W[b'-a, p, m, j];
  * the level part uses the bar-averaged weights Wbar and the exact correlation of bar averages of an exponentially
    correlated process.
The mean carries no information on A once the daily profile is free, so the background mass per bar (a
non-negative piecewise-linear profile per service, 16 knots) is profiled out by non-negative least squares against the
mean bar of the day over all sessions. A, the kernel parameters (gamma_j, c_j) and the five level parameters maximise a
Gaussian composite likelihood over overlapping 30-bar blocks (stride 15) of every session, using only recorded bars:
during an outage the process runs on and only the bars are missing, so a block with lost bars uses the marginal of
its recorded bars. The gradient is exact (reverse mode through the block terms, forward mode for the kernel
parameters through the resolvent and the profile fit).

Outputs: the fitted A; endogenous fraction of service i = 1 - (expected background errors of i in recorded bars) /
(expected errors of i in recorded bars).
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np                                    # noqa: E402
from scipy.optimize import minimize, nnls             # noqa: E402

D = 3
BAR = 60
NBAR = 390
L_CUT = 600.0
H = 8192            # resolvent horizon (1-s cells)
NFFT = 16384
KM = 90             # bar offsets of descendants propagated for the mean and the level part
KC = 40             # bar offsets (beyond the block) of sources propagated for the martingale part
BLK, STRIDE = 30, 15
KQ = KC + BLK
KNOTS = np.array([0, 15, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, 375, 390], float)
TAU_MIN = 420.0
TIME_GUARD = 480.0  # seconds: stop the optimiser and report the best point found so far
POOL = ThreadPoolExecutor(max_workers=2)   # the stated 2 CPUs: block terms and gradient directions in two threads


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


def psi_hat(A, c, g):
    q = np.zeros((D, NFFT))
    for j in range(D):
        k = cell_kernel(c[j], g[j]); q[j, :len(k)] = k
    qh = np.fft.rfft(q, axis=1)                       # (D, F)
    G = A[None, :, :] * qh.T[:, None, :]              # (F, i, j)
    return np.linalg.inv(np.eye(D)[None] - G), qh


def bin_weights(Psi):
    """W[k, p, i, j]: expected type-i events in bar offset k from a type-j source in cell p of its bar."""
    C = np.concatenate([np.zeros((1, D, D)), np.cumsum(Psi, axis=0)])   # C[n] = sum_{m<n}
    k = np.arange(KM + 1)[:, None]; p = np.arange(BAR)[None, :]
    hi = np.clip((k + 1) * BAR - p, 0, H); lo = np.clip(k * BAR - p, 0, H)
    return C[hi] - C[lo]


# ----------------------------------------------------------------------------- daily profile
def basis_bar_mass():
    """Phi[kappa, a]: integral over bar a of the piecewise-linear hat function kappa (time in minutes)."""
    u = (np.arange(NBAR * BAR) + 0.5) / BAR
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
NF_SHAPE = 1024
PHI_HAT = np.fft.rfft(PHI, n=NF_SHAPE, axis=1)


def design(Wbar):
    """Mean bar counts of every (service j, knot kappa) background basis function: rows (bar, service i)."""
    Wh = np.fft.rfft(Wbar, n=NF_SHAPE, axis=0)
    Xh = PHI_HAT[None, :, None, :] * np.transpose(Wh, (2, 1, 0))[:, None, :, :]
    Xc = np.fft.irfft(Xh, n=NF_SHAPE, axis=3)[..., :NBAR]
    return np.transpose(Xc, (3, 2, 0, 1)).reshape(NBAR * D, D * len(KNOTS))


def level_corr(n, tau):
    """Correlation of bar averages of an exp(-|u|/tau) process, bar lags 0..n-1."""
    y = BAR / tau
    d = np.arange(n, dtype=float)
    r = np.exp(-d * y) * (np.sinh(y / 2) / (y / 2)) ** 2
    r[0] = 2.0 * (y - 1.0 + np.exp(-y)) / (y * y)
    return r


# ----------------------------------------------------------------------------- block covariances
class Cov:
    """Everything the block covariances of one parameter value share."""

    def __init__(self, W, Wbar, B, mean, Kc, Ko):
        """Level covariance of the bar averages over the NS source bars of a block: Kc (NS, NS) for every pair of
        services (shared part) plus Ko (NS, NS) for a service with itself (service-specific part), i.e. the full
        covariance is kron(ones(D, D), Kc) + kron(eye(D), Ko)."""
        Wk = W[:KQ]
        Q = np.einsum("kpij,lpmj->kilmj", Wk, Wk, optimize=True)         # (KQ, D, KQ, D, D)
        R = np.zeros((BLK, KQ, D, D, D))
        for d in range(BLK):
            k = np.arange(KQ - d)
            R[d, :KQ - d] = Q[k, :, k + d, :, :]
        lam = mean / BAR
        idx = np.arange(NBAR)[:, None] - np.arange(KQ)[None, :]
        self.valid = idx >= 0
        Lam = np.where(self.valid[:, :, None], lam[np.clip(idx, 0, None)], 0.0)    # (NBAR, KQ, D)
        self.band = np.einsum("bkj,dkimj->bdim", Lam, R, optimize=True)          # (NBAR, BLK, D, D)
        ns = KM + BLK
        T = np.zeros((BLK, D, ns, D))
        for s in range(ns):
            for b in range(BLK):
                k = b + KM - s
                if 0 <= k <= KM:
                    T[b, :, s, :] = Wbar[k]
        self.T, self.Q, self.R, self.Lam, self.Wk = T, Q, R, Lam, Wk
        self.Kc, self.Ko = Kc, Ko
        self.B = B
        b = np.arange(BLK)
        self.lo = np.minimum(b[:, None], b[None, :]); self.dd = np.abs(b[:, None] - b[None, :])
        self.upper = (b[:, None] <= b[None, :])

    def level_parts(self, b0):
        """Sources of block b0 (no sources before the open) and TB_j, the propagation of service j's sources."""
        nb = BLK
        s0 = max(0, KM - b0)
        srcs = np.arange(b0 - KM + s0, b0 + nb)
        TB = [self.T[:, :, s0:, j].reshape(nb * D, -1) * self.B[j, srcs][None, :] for j in range(D)]
        return s0, srcs, TB

    def block(self, b0):
        nb = BLK
        X = self.band[b0 + self.lo, self.dd]
        X = np.where(self.upper[:, :, None, None], X, np.swapaxes(X, 2, 3))
        C = X.transpose(0, 2, 1, 3).copy().reshape(nb * D, nb * D)       # (b, i, b', m)
        s0, srcs, TB = self.level_parts(b0)
        Kc, Ko = self.Kc[s0:, s0:], self.Ko[s0:, s0:]
        Ssum = TB[0] + TB[1] + TB[2]
        C += Ssum @ Kc @ Ssum.T
        for j in range(D):
            C += TB[j] @ Ko @ TB[j].T
        return C


# ----------------------------------------------------------------------------- parameters
def unpack(x):
    """x = (A row-major, gamma, log c, level parameters...)."""
    A = np.asarray(x[:9], float).reshape(D, D)
    g = np.asarray(x[9:12], float)
    c = np.exp(np.asarray(x[12:15], float))
    return A, c, g


def pack(A, c, g, level):
    return np.concatenate([np.asarray(A, float).ravel(), np.asarray(g, float), np.log(np.asarray(c, float)),
                           np.asarray(level, float)])


KERNEL_BOUNDS = [(0.0, 1.2)] * 9 + [(0.5, 0.9)] * 3 + [(0.0, np.log(5.0))] * 3   # stated kernel ranges
NS = KM + BLK                       # source bars of a block (level part)
LAG = np.abs(np.arange(NS)[:, None] - np.arange(NS)[None, :])


class Problem:
    """Level model of the reference (the stated law): L_i = F M U_i, three independent factors with mean 1,
    Cov(L_i(t), L_j(t + u)) = (1 + vF)(1 + vM rM(u))(1 + [i = j] vU rU(u)) - 1, r(u) = exp(-|u| / tau).
    Level parameters (log vF, log vM, log(tauM - 420), log vU, log(tauU - 420))."""
    LEVEL_BOUNDS = [(-8.0, 1.0), (-8.0, 1.0), (0.0, 10.0), (-8.0, 2.0), (0.0, 10.0)]
    LEVEL_START = [np.log(0.05), np.log(0.1), np.log(2400.0 - TAU_MIN), np.log(0.3), np.log(800.0 - TAU_MIN)]
    H_LEVEL = 1e-5

    def level_factors(self, xl):
        """(Kc, Ko): shared and service-specific parts of the level covariance of bar averages over NS bars."""
        vF, vM, vU = np.exp(xl[0]), np.exp(xl[1]), np.exp(xl[3])
        tM, tU = TAU_MIN + np.exp(xl[2]), TAU_MIN + np.exp(xl[4])
        rM = level_corr(NS, tM)[LAG]; rU = level_corr(NS, tU)[LAG]
        rMU = level_corr(NS, 1.0 / (1.0 / tM + 1.0 / tU))[LAG]
        return vF + (1.0 + vF) * vM * rM, (1.0 + vF) * (vU * rU + vM * vU * rMU)

    def level_matrix(self, xl):
        Kc, Ko = self.level_factors(xl)
        return np.kron(np.ones((D, D)), Kc) + np.kron(np.eye(D), Ko)

    def level_terms(self, xl):
        """Kc, Ko and their derivatives along each level parameter (central differences of the closed form)."""
        xl = np.asarray(xl, float)
        Kc, Ko = self.level_factors(xl)
        d = []
        for k in range(len(xl)):
            e = np.zeros_like(xl); e[k] = self.H_LEVEL
            cp, op = self.level_factors(xl + e); cm, om = self.level_factors(xl - e)
            d.append(((cp - cm) / (2 * self.H_LEVEL), (op - om) / (2 * self.H_LEVEL)))
        return Kc, Ko, d

    def level_cov(self, xl):
        """Full level covariance (D * NS, D * NS) and its derivatives (for checks and plots)."""
        Kc, Ko, d = self.level_terms(xl)
        full = lambda c, o: np.kron(np.ones((D, D)), c) + np.kron(np.eye(D), o)  # noqa: E731
        return full(Kc, Ko), [full(c, o) for c, o in d]

    def level_summary(self, xl):
        return dict(vF=float(np.exp(xl[0])), vM=float(np.exp(xl[1])), tauM=float(TAU_MIN + np.exp(xl[2])),
                    vU=float(np.exp(xl[3])), tauU=float(TAU_MIN + np.exp(xl[4])))

    def __init__(self, counts, mask):
        self.y = counts.astype(float)            # (S, NBAR, D)
        self.mask = mask                          # (S, NBAR)
        n = mask.sum(0).astype(float)
        self.ybar = (self.y * mask[:, :, None]).sum(0) / np.maximum(n, 1)[:, None]
        self.wts = np.repeat(n[:, None], D, 1) / np.maximum(self.ybar, 0.2)
        self.sw = np.sqrt(self.wts.ravel())
        self.blocks = list(range(0, NBAR - BLK + 1, STRIDE))
        # per block: sessions with every bar recorded, and the partly recorded ones
        self.block_sets = []
        for b0 in self.blocks:
            mb = np.repeat(mask[:, b0:b0 + BLK], D, axis=1)
            full = mb.all(1)
            part = np.where(~full & mb.any(1))[0]
            self.block_sets.append((mb, full, part))

    def model(self, x):
        A, c, g = unpack(x)
        Ph, qh = psi_hat(A, c, g)
        Psi = np.fft.irfft(Ph, n=NFFT, axis=0)[:H]
        W = bin_weights(Psi)
        Wbar = W.sum(1) / BAR
        X = design(Wbar)
        theta, _ = nnls(X * self.sw[:, None], self.ybar.ravel() * self.sw)
        B = theta.reshape(D, len(KNOTS)) @ PHI
        mean = (X @ theta).reshape(NBAR, D)
        return dict(A=A, c=c, g=g, Ph=Ph, qh=qh, W=W, Wbar=Wbar, X=X, theta=theta, B=B, mean=mean)

    def _block_terms(self, idx, cb, mean, B, Kc, Ko):
        """Value and adjoints (band, T, Kc, Ko, B, mean) of the block terms with indices idx."""
        band_b = np.zeros_like(cb.band); T_b = np.zeros_like(cb.T)
        Kc_b = np.zeros_like(Kc); Ko_b = np.zeros_like(Ko)
        B_b = np.zeros_like(B); mean_b = np.zeros_like(mean)
        tot = 0.0
        nb = BLK
        for k in idx:
            b0, (mb, full, part) = self.blocks[k], self.block_sets[k]
            C = cb.block(b0)
            mu = mean[b0:b0 + nb].ravel()
            yb = self.y[:, b0:b0 + nb, :].reshape(self.y.shape[0], -1)
            Gb = np.zeros_like(C); gb = np.zeros(len(C))
            if full.any():
                L = np.linalg.cholesky(C + 1e-9 * np.eye(len(C)))
                Rr = (yb[full] - mu).T
                z = np.linalg.solve(L, Rr)
                nf = full.sum()
                tot += 0.5 * (z * z).sum() + nf * np.log(np.diag(L)).sum()
                Li = np.linalg.solve(L, np.eye(len(C)))
                Ci = Li.T @ Li
                CiR = Ci @ Rr
                Gb += 0.5 * (nf * Ci - CiR @ CiR.T)
                gb -= CiR.sum(1)
            for s in part:
                sel = mb[s]
                L = np.linalg.cholesky(C[np.ix_(sel, sel)] + 1e-9 * np.eye(sel.sum()))
                r = yb[s, sel] - mu[sel]
                z = np.linalg.solve(L, r)
                tot += 0.5 * (z @ z) + np.log(np.diag(L)).sum()
                Li = np.linalg.solve(L, np.eye(sel.sum()))
                Ci = Li.T @ Li
                cr = Ci @ r
                Gb[np.ix_(sel, sel)] += 0.5 * (Ci - np.outer(cr, cr))
                gb[sel] -= cr
            mean_b[b0:b0 + nb] += gb.reshape(nb, D)
            G4 = Gb.reshape(nb, D, nb, D)
            Xp_b = G4.transpose(0, 2, 1, 3)
            X_b = np.where(cb.upper[:, :, None, None], Xp_b, np.swapaxes(Xp_b, 2, 3))
            np.add.at(band_b, (b0 + cb.lo, cb.dd), X_b)
            s0, srcs, TB = cb.level_parts(b0)
            Kcs, Kos = Kc[s0:, s0:], Ko[s0:, s0:]
            Ssum = TB[0] + TB[1] + TB[2]
            GS = Gb @ Ssum
            Kc_b[s0:, s0:] += Ssum.T @ GS
            GSK = GS @ Kcs
            for j in range(D):
                GTj = Gb @ TB[j]
                Ko_b[s0:, s0:] += TB[j].T @ GTj
                TBj_b = 2.0 * (GSK + GTj @ Kos)
                Tj = cb.T[:, :, s0:, j].reshape(nb * D, -1)
                Bj = B[j, srcs]
                T_b[:, :, s0:, j] += (TBj_b * Bj[None, :]).reshape(nb, D, -1)
                B_b[j, srcs] += (TBj_b * Tj).sum(0)
        return tot, band_b, T_b, Kc_b, Ko_b, B_b, mean_b

    def nll_grad(self, x, h=1e-5):
        A, c, g = unpack(x)
        if not np.all(np.isfinite(x)) or np.max(np.abs(np.linalg.eigvals(A))) >= 0.98:
            return 1e12, np.zeros_like(x)
        md = self.model(x)
        W, Wbar, X, theta, B, mean, Ph, qh = (md[k] for k in ("W", "Wbar", "X", "theta", "B", "mean", "Ph", "qh"))
        Kc, Ko, dK = self.level_terms(x[15:])
        cb = Cov(W, Wbar, B, mean, Kc, Ko)
        # block terms on two threads (LAPACK / BLAS release the GIL), summed in a fixed order: deterministic
        nbk = len(self.blocks)
        parts = list(POOL.map(lambda idx: self._block_terms(idx, cb, mean, B, Kc, Ko),
                              [range(0, nbk, 2), range(1, nbk, 2)]))
        tot = parts[0][0] + parts[1][0]
        band_b, T_b, Kc_b, Ko_b, B_b, mean_b = (parts[0][i] + parts[1][i] for i in range(1, 7))
        nb = BLK
        # reverse through the martingale band
        R_b = np.einsum("bkj,bdim->dkimj", cb.Lam, band_b, optimize=True)
        Lam_b = np.einsum("bdim,dkimj->bkj", band_b, cb.R, optimize=True)
        Q_b = np.zeros_like(cb.Q)
        for d in range(BLK):
            k = np.arange(KQ - d)
            Q_b[k, :, k + d, :, :] += R_b[d, :KQ - d]
        Wk_b = (np.einsum("kilmj,lpmj->kpij", Q_b, cb.Wk, optimize=True)
                + np.einsum("kilmj,kpij->lpmj", Q_b, cb.Wk, optimize=True))
        lam_b = np.zeros((NBAR, D))
        bb, kk = np.nonzero(cb.valid)
        np.add.at(lam_b, bb - kk, Lam_b[bb, kk])
        mean_b += lam_b / BAR
        Wbar_b = np.zeros_like(Wbar)
        for s in range(KM + BLK):
            for b in range(BLK):
                k = b + KM - s
                if 0 <= k <= KM:
                    Wbar_b[k] += T_b[b, :, s, :]
        # forward directions for A, gamma, c (NNLS differentiated on its active set)
        grad = np.zeros_like(x)
        act = theta > 0
        sw = self.sw
        Xa = (X * sw[:, None])[:, act]
        resid = self.ybar.ravel() * sw - Xa @ theta[act]
        XtX_inv = np.linalg.inv(Xa.T @ Xa)

        def through(dPh):
            dPsi = np.fft.irfft(dPh, n=NFFT, axis=0)[:H]
            dW = bin_weights(dPsi)
            dWbar = dW.sum(1) / BAR
            dX = design(dWbar)
            dXa = (dX * sw[:, None])[:, act]
            dth = np.zeros_like(theta)
            dth[act] = XtX_inv @ (dXa.T @ resid - Xa.T @ (dXa @ theta[act]))
            dB = dth.reshape(D, len(KNOTS)) @ PHI
            dmean = (dX @ theta + X @ dth).reshape(NBAR, D)
            return ((Wk_b * dW[:KQ]).sum() + (Wbar_b * dWbar).sum() + (B_b * dB).sum() + (mean_b * dmean).sum())

        def direction(k):
            if k < 9:
                i, j = divmod(k, D)
                return through(qh[j][:, None, None] * Ph[:, :, i][:, :, None] * Ph[:, j, :][:, None, :])
            off, j = (9, k - 9) if k < 12 else (12, k - 12)
            xp = x.copy(); xp[off + j] += h
            xm = x.copy(); xm[off + j] -= h
            _, cp, gp = unpack(xp); _, cm, gm = unpack(xm)
            dq = np.zeros(NFFT)
            kp = cell_kernel(cp[j], gp[j]); km = cell_kernel(cm[j], gm[j])
            dq[:len(kp)] = (kp - km) / (2 * h)
            dqh = np.fft.rfft(dq)
            dG = np.zeros((len(dqh), D, D), complex); dG[:, :, j] = A[None, :, j] * dqh[:, None]
            return through(Ph @ dG @ Ph)

        grad[:15] = list(POOL.map(direction, range(15)))
        for k, (dc, do) in enumerate(dK):
            grad[15 + k] = (Kc_b * dc).sum() + (Ko_b * do).sum()
        return tot, grad


class _Stop(Exception):
    pass


def fit(P, x0, deadline, maxiter=600, rounds=4):
    """L-BFGS-B with the exact gradient. A further round (restarted from the best point, which discards the curvature
    memory) runs only if the previous round stopped abnormally or after fewer than 50 iterations (an early stop of
    the line search at the stability barrier) and gained more than 1 in the objective. Later rounds after a normal
    convergence only crawl along the flat level directions (day factor against a slow traffic regime), which do not
    move the branching matrix."""
    best = {"f": np.inf, "x": np.array(x0, float)}
    bounds = KERNEL_BOUNDS + list(P.LEVEL_BOUNDS)

    def fun(x):
        if time.time() > deadline:
            raise _Stop()
        f, gr = P.nll_grad(x)
        if f < best["f"]:
            best["f"], best["x"] = f, np.array(x, float)
        return f, gr

    nit, log = 0, []
    for k in range(rounds):
        f_start = best["f"]
        try:
            r = minimize(fun, best["x"], jac=True, method="L-BFGS-B", bounds=bounds,
                         options=dict(maxiter=maxiter, maxcor=20, ftol=1e-13, gtol=1e-6))
            nit += int(r.nit); log.append(f"{int(r.nit)}:{r.message}")
        except _Stop:
            log.append("time guard"); break
        normal = "ABNORMAL" not in str(r.message).upper() and int(r.nit) >= 50
        if normal or not (k == 0 or f_start - best["f"] > 1.0):
            break
    return best["x"], best["f"], nit, log


def endogenous_fraction(B, mean, mask):
    """1 - E[background errors in recorded bars] / E[errors in recorded bars], per service."""
    n_rec = mask.sum(0).astype(float)
    bg = (B.T * n_rec[:, None]).sum(0)
    tot = (mean * n_rec[:, None]).sum(0)
    return 1.0 - bg / tot


def read_bars(path):
    raw = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    sess = raw[:, 0]; minute = raw[:, 1]
    ids = np.unique(sess)
    row = np.searchsorted(ids, sess)
    counts = np.zeros((len(ids), NBAR, D), np.int64)
    mask = np.zeros((len(ids), NBAR), bool)
    counts[row, minute] = raw[:, 2:2 + D]
    mask[row, minute] = True
    return counts, mask


def estimate(counts, mask, deadline, problem=None):
    P = (problem or Problem)(counts, mask)
    A0 = np.full((D, D), 0.08) + np.eye(D) * 0.15
    x0 = pack(A0, [3.0] * 3, [0.6] * 3, P.LEVEL_START)
    x, f, nit, log = fit(P, x0, deadline)
    md = P.model(x)
    A = md["A"]
    frac = endogenous_fraction(md["B"], md["mean"], mask)
    return dict(branching_matrix=A.tolist(), endogenous_fraction=np.clip(frac, 0.0, 1.0).tolist()), dict(
        nll=float(f), nit=nit, rounds=log, x=np.asarray(x).tolist(), c=md["c"].tolist(), gamma=md["g"].tolist(), **P.level_summary(x[15:]))


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    counts, mask = read_bars(os.path.join(a.data_dir, "bars.csv"))
    out, diag = estimate(counts, mask, t0 + TIME_GUARD)
    with open(a.output, "w") as fh:
        json.dump(out, fh)
    if os.environ.get("MBC_DEBUG"):
        print(json.dumps(dict(diag, seconds=round(time.time() - t0, 1))), file=sys.stderr)


if __name__ == "__main__":
    main()
