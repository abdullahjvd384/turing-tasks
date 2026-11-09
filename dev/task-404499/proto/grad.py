"""Exact gradient of moments.Problem.nll (prototype for #404499).

Reverse mode from the block Gaussian terms down to the intermediate arrays (W over the first KQ bar offsets, Wbar
through the level Toeplitz T, the background masses B, the mean counts, the level covariance Kl), then forward mode
for the 15 kernel parameters (A, gamma, c) through the cheap resolvent / bin-weight / shape-fit chain. The NNLS shape
fit is differentiated on its active set (inactive knots stay at zero). v and tau act only through Kl.
"""
import numpy as np

import moments as M

D, BAR, NBAR, BLK, KM, KQ = M.D, M.BAR, M.NBAR, M.BLK, M.KM, M.KQ


def _psi_hat(A, c, g):
    q = np.zeros((D, M.NFFT))
    for j in range(D):
        k = M.cell_kernel(c[j], g[j]); q[j, :len(k)] = k
    qh = np.fft.rfft(q, axis=1)
    G = A[None, :, :] * qh.T[:, None, :]
    return np.linalg.inv(np.eye(D)[None] - G), qh


def _design(Wbar):
    Wh = np.fft.rfft(Wbar, n=M.NF_SHAPE, axis=0)
    Xh = M.PHI_HAT[None, :, None, :] * np.transpose(Wh, (2, 1, 0))[:, None, :, :]
    Xc = np.fft.irfft(Xh, n=M.NF_SHAPE, axis=3)[..., :NBAR]
    return np.transpose(Xc, (3, 2, 0, 1)).reshape(NBAR * D, D * len(M.KNOTS))


def nll_grad(P, x, h=1e-5):
    A, c, g, v, tau = M.unpack(x)
    if P.fix_v is not None:
        v = P.fix_v
    if np.max(np.abs(np.linalg.eigvals(A))) >= 0.98:
        return 1e12, np.zeros_like(x)
    Ph, qh = _psi_hat(A, c, g)
    Psi = np.fft.irfft(Ph, n=M.NFFT, axis=0)[:M.H]
    W = M.bin_weights(Psi)
    Wbar = W.sum(1) / BAR
    X = _design(Wbar)
    sw = np.sqrt(P.wts.ravel())
    from scipy.optimize import nnls
    theta, _ = nnls(X * sw[:, None], P.ybar.ravel() * sw)
    B = theta.reshape(D, len(M.KNOTS)) @ M.PHI
    mean = (X @ theta).reshape(NBAR, D)
    cb = M.FastCov(W, Wbar, B, mean, v, tau)

    # ---------------------------------------------------------------- forward value + adjoints of C and mu per block
    band_b = np.zeros_like(cb.band)
    T_b = np.zeros_like(cb.T)
    Kl_b = np.zeros_like(cb.Kl)
    B_b = np.zeros_like(B)
    mean_b = np.zeros_like(mean)
    tot = 0.0
    nb = BLK
    for b0 in P.blocks:
        C = cb.block(b0)
        mu = mean[b0:b0 + nb].ravel()
        yb = P.y[:, b0:b0 + nb, :].reshape(P.y.shape[0], -1)
        mb = np.repeat(P.mask[:, b0:b0 + nb], D, axis=1)
        full = mb.all(1)
        Gb = np.zeros_like(C); gb = np.zeros(len(C))
        if full.any():
            L = np.linalg.cholesky(C + 1e-9 * np.eye(len(C)))
            Rr = (yb[full] - mu).T                                   # (n, S_full)
            z = np.linalg.solve(L, Rr)
            nf = full.sum()
            tot += 0.5 * (z * z).sum() + nf * np.log(np.diag(L)).sum()
            Li = np.linalg.solve(L, np.eye(len(C)))
            Ci = Li.T @ Li
            CiR = Ci @ Rr
            Gb += 0.5 * (nf * Ci - CiR @ CiR.T)
            gb -= CiR.sum(1)
        for s in np.where(~full & mb.any(1))[0]:
            sel = mb[s]
            Cs = C[np.ix_(sel, sel)] + 1e-9 * np.eye(sel.sum())
            L = np.linalg.cholesky(Cs)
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
        # martingale part: C4[b, i, b', m] = X'[b, b', i, m]
        Xp_b = G4.transpose(0, 2, 1, 3)
        X_b = np.where(cb.upper[:, :, None, None], Xp_b, np.swapaxes(Xp_b, 2, 3))
        np.add.at(band_b, (b0 + cb.lo, cb.dd), X_b)
        # level part
        s0 = max(0, KM - b0)
        srcs = np.arange(b0 - KM + s0, b0 + nb)
        Kls = cb.Kl[s0:, s0:]
        for j in range(D):
            Tj = cb.T[:, :, s0:, j].reshape(nb * D, -1)
            Bj = B[j, srcs]
            TB = Tj * Bj[None, :]
            GTB = Gb @ TB
            TB_b = 2.0 * GTB @ Kls
            T_b[:, :, s0:, j] += (TB_b * Bj[None, :]).reshape(nb, D, -1)
            B_b[j, srcs] += (TB_b * Tj).sum(0)
            Kl_b[s0:, s0:] += TB.T @ GTB

    # ---------------------------------------------------------------- reverse through the martingale band
    Wk = W[:KQ]
    Q = np.einsum("kpij,lpmj->kilmj", Wk, Wk, optimize=True)
    R = np.zeros((BLK, KQ, D, D, D))
    for d in range(BLK):
        k = np.arange(KQ - d)
        R[d, :KQ - d] = Q[k, :, k + d, :, :]
    lam = mean / BAR
    idx = np.arange(NBAR)[:, None] - np.arange(KQ)[None, :]
    valid = idx >= 0
    Lam = np.where(valid[:, :, None], lam[np.clip(idx, 0, None)], 0.0)
    R_b = np.einsum("bkj,bdim->dkimj", Lam, band_b, optimize=True)
    Lam_b = np.einsum("bdim,dkimj->bkj", band_b, R, optimize=True)
    Q_b = np.zeros_like(Q)
    for d in range(BLK):
        k = np.arange(KQ - d)
        Q_b[k, :, k + d, :, :] += R_b[d, :KQ - d]
    Wk_b = (np.einsum("kilmj,lpmj->kpij", Q_b, Wk, optimize=True)
            + np.einsum("kilmj,kpij->lpmj", Q_b, Wk, optimize=True))
    lam_b = np.zeros_like(lam)
    bb, kk = np.nonzero(valid)
    np.add.at(lam_b, bb - kk, Lam_b[bb, kk])
    mean_b += lam_b / BAR
    # level Toeplitz T[b, :, s, :] = Wbar[b + KM - s]
    Wbar_b = np.zeros_like(Wbar)
    ns = KM + BLK
    for s in range(ns):
        for b in range(BLK):
            k = b + KM - s
            if 0 <= k <= KM:
                Wbar_b[k] += T_b[b, :, s, :]

    # ---------------------------------------------------------------- forward directions for A, gamma, c
    grad = np.zeros_like(x)
    act = theta > 0
    Xa = (X * sw[:, None])[:, act]
    resid = P.ybar.ravel() * sw - Xa @ theta[act]
    XtX_inv = np.linalg.inv(Xa.T @ Xa)

    def through(dPh):
        dPsi = np.fft.irfft(dPh, n=M.NFFT, axis=0)[:M.H]
        dW = M.bin_weights(dPsi)
        dWbar = dW.sum(1) / BAR
        dX = _design(dWbar)
        dXa = (dX * sw[:, None])[:, act]
        dth = np.zeros_like(theta)
        dth[act] = XtX_inv @ (dXa.T @ resid - Xa.T @ (dXa @ theta[act]))
        dB = dth.reshape(D, len(M.KNOTS)) @ M.PHI
        dmean = (dX @ theta + X @ dth).reshape(NBAR, D)
        return ((Wk_b * dW[:KQ]).sum() + (Wbar_b * dWbar).sum() + (B_b * dB).sum() + (mean_b * dmean).sum())

    for i in range(D):
        for j in range(D):
            dPh = qh[j][:, None, None] * Ph[:, :, i][:, :, None] * Ph[:, j, :][:, None, :]
            grad[3 * i + j] = through(dPh)
    for j in range(D):
        for off in (9, 12):                      # gamma_j, c_j: finite difference of the cheap cell kernel only
            xp = x.copy(); xp[off + j] += h
            xm = x.copy(); xm[off + j] -= h
            _, cp, gp, _, _ = M.unpack(xp); _, cm, gm, _, _ = M.unpack(xm)
            dq = np.zeros(M.NFFT)
            kp = M.cell_kernel(cp[j], gp[j]); km = M.cell_kernel(cm[j], gm[j])
            dq[:len(kp)] = (kp - km) / (2 * h)
            dqh = np.fft.rfft(dq)
            dG = np.zeros((len(dqh), D, D), complex); dG[:, :, j] = A[None, :, j] * dqh[:, None]
            dPh = Ph @ dG @ Ph
            grad[off + j] = through(dPh)
    # level parameters
    ii = np.arange(ns)
    lag = np.abs(ii[:, None] - ii[None, :])
    if P.fix_v is None:
        grad[15] = (Kl_b * cb.Kl).sum()
    dt = (tau - M.TAU_MIN) * 1e-5
    dr = (M.level_corr(ns, tau + dt) - M.level_corr(ns, tau - dt)) / (2 * dt)
    grad[16] = (tau - M.TAU_MIN) * (Kl_b * (v * dr[lag])).sum()
    return tot, grad
