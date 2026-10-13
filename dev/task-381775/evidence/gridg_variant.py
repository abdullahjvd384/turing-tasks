"""Positive variant for #381775 with its own likelihood code and a different family for G.

G: free weights on a grid of true effects (softmax, light roughness penalty).
p: plateaus joined by normal-CDF ramps of free location and width, kept within the stated bound;
   the number of ramps (0 to 3) is chosen by BIC.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

import sp_core as sp

RATIO_FLOOR = 0.08
LAM_LO, LAM_HI = np.log(RATIO_FLOOR), np.log(1.0 / RATIO_FLOOR)
W_LO, W_HI = 0.05, 4.0
BOUND_WEIGHT = 1e5
T_GUARD = np.concatenate([[-1e6], np.linspace(-12.0, 16.0, 113), [1e6]])


def bound_penalty(L, D, m, w, R):
    """Squared shortfall of p below RATIO_FLOOR x its maximum on a grid of t, with gradient."""
    ug = (T_GUARD[:, None] - m[None, :]) / w[None, :]
    Phg = ndtr(ug)
    pg = L[0] + Phg @ D
    i_top = int(np.argmax(pg))
    short = RATIO_FLOOR * pg[i_top] - pg
    if short.max() <= 0.0:
        return 0.0, None
    short = np.maximum(short, 0.0)
    Phg_e = np.concatenate([np.ones((len(pg), 1)), Phg], axis=1)
    pug = sp.phi(ug)
    dp = np.concatenate([(Phg_e[:, :R] - Phg_e[:, 1:]) * L[None, :R],
                         -pug * D[None, :] / w[None, :], -pug * ug * D[None, :]], axis=1)
    return (BOUND_WEIGHT * float(short @ short),
            2.0 * BOUND_WEIGHT * (short @ (RATIO_FLOOR * dp[i_top][None, :] - dp)))


class GridG:
    def __init__(self, y, s, theta=sp.THETA_GRID, n_nodes=64, lam_g=0.01):
        self.y, self.s, self.t, self.K = y, s, y / s, len(y)
        self.theta, self.J, self.lam_g = theta, len(theta), lam_g
        self.A = sp.phi(self.t[:, None] - theta[None, :] / s[:, None])
        self.sn, self.W = sp._interp_matrix(s, n_nodes)
        self.WT = self.W.T.tocsr()
        self.U = theta[None, :] / self.sn[:, None]

    def obj(self, x, R):
        J = self.J
        a, lam, m, lw = x[:J], x[J:J + R], x[J + R:J + 2 * R], x[J + 2 * R:]
        e = np.exp(a - a.max()); w = e / e.sum()
        num = self.A @ w
        pen, gpen = 0.0, None
        if R > 0:
            L = np.concatenate([np.exp(lam), [1.0]]); D = np.diff(L); wd = np.exp(lw)
            pen, gpen = bound_penalty(L, D, m, wd, R)
            u = (self.t[:, None] - m[None, :]) / wd[None, :]
            Phu = ndtr(u)
            P = L[0] + Phu @ D
            dq = np.sqrt(1.0 + wd**2)
            aq = (self.U[:, :, None] - m[None, None, :]) / dq[None, None, :]
            Phq = ndtr(aq)
            q = L[0] + Phq @ D
        else:
            P = np.ones(self.K); q = np.ones_like(self.U)
        Z = self.W @ (q @ w)
        if P.min() <= 1e-9 or Z.min() <= 1e-12 or num.min() <= 1e-290:
            return 1e12, np.zeros_like(x)
        ll = np.sum(np.log(P)) + np.sum(np.log(num)) - np.sum(np.log(Z))
        qv = self.WT @ (1.0 / Z)
        gw = self.A.T @ (1.0 / num) - q.T @ qv
        g = [w * (gw - w @ gw)]
        if R > 0:
            gP = 1.0 / P
            Phu_e = np.concatenate([np.ones((self.K, 1)), Phu], axis=1)
            Phq_e = np.concatenate([np.ones(Phq.shape[:2] + (1,)), Phq], axis=2)

            def zw(arr):
                return np.einsum("njr,j,n->r", arr, w, qv)

            g.append(L[:R] * ((Phu_e[:, :R] - Phu_e[:, 1:]).T @ gP
                              - zw(Phq_e[:, :, :R] - Phq_e[:, :, 1:])))
            pu, pq = sp.phi(u), sp.phi(aq)
            g.append((-pu * D[None, :] / wd[None, :]).T @ gP
                     - zw(-pq * D[None, None, :] / dq[None, None, :]))
            g.append(wd * ((-pu * u * D[None, :] / wd[None, :]).T @ gP
                           - zw(-pq * aq * D[None, None, :] * wd[None, None, :]
                                / dq[None, None, :] ** 2)))
        grad = -np.concatenate(g)
        d2 = np.diff(a, 2)
        val = -ll + pen + self.lam_g * np.sum(d2**2)
        ga = np.zeros(J); ga[:-2] += 2 * d2; ga[1:-1] -= 4 * d2; ga[2:] += 2 * d2
        grad[:J] += self.lam_g * ga
        if gpen is not None:
            grad[J:] += gpen
        return val, grad

    def fit(self, x0, R, maxiter=1000):
        bnd = ([(-40.0, 10.0)] * self.J + [(LAM_LO, LAM_HI)] * R + [(-6.0, 9.0)] * R
               + [(np.log(W_LO), np.log(W_HI))] * R)
        x0 = np.clip(x0, [b[0] for b in bnd], [b[1] for b in bnd])
        f0 = self.obj(x0, R)[0]
        if f0 >= 1e11:
            return x0, -np.inf
        res = minimize(lambda z: self.obj(z, R), x0, jac=True, method="L-BFGS-B", bounds=bnd,
                       options=dict(maxiter=maxiter, maxfun=3 * maxiter, ftol=1e-13, gtol=1e-6,
                                    maxcor=30))
        return (res.x, -res.fun) if res.fun < f0 else (x0, -f0)

    def run(self, r_max=3):
        J = self.J
        x, ll = self.fit(-0.5 * ((self.theta - sp.re_dl(self.y, self.s)) / 0.35) ** 2, 0)
        best = (-2 * ll, x, 0)
        for R in range(0, r_max):
            a, lam, m, lw = x[:J], x[J:J + R], x[J + R:J + 2 * R], x[J + 2 * R:]
            L = np.concatenate([np.exp(lam), [1.0]])
            if R > 1:                                         # order the ramps, same p(t)
                o = np.argsort(m)
                Ls = L[0] + np.concatenate([[0.0], np.cumsum(np.diff(L)[o])])
                if Ls.min() > 1e-6:
                    L, m, lw = Ls, m[o], lw[o]
            starts = []
            for m0 in (-3.0, -2.0, -1.0, 0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
                k = int(np.sum(m < m0))
                for f in (np.exp(-0.7), np.exp(0.7)):
                    for w0 in (0.1, 0.8):
                        L2 = np.insert(L, k, L[k] * f)
                        starts.append(np.concatenate([a, np.log(L2[:-1]), np.insert(m, k, m0),
                                                      np.insert(lw, k, np.log(w0))]))
            scr = sorted((self.fit(x0, R + 1, 20) for x0 in starts), key=lambda c: -c[1])
            cands = [self.fit(c[0], R + 1) for c in scr[:3] if np.isfinite(c[1])]
            if not cands:
                break
            cand = max(cands, key=lambda c: c[1])
            crit = -2 * cand[1] + 3 * (R + 1) * np.log(self.K)
            if crit >= best[0]:
                break
            best = (crit, cand[0], R + 1)
            x = cand[0]
        a = best[1][:J]; e = np.exp(a - a.max())
        return float(e @ self.theta / e.sum()), best[2]
