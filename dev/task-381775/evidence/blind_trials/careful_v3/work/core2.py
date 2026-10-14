"""Core v2: profile likelihood over p-parameters, G solved by EM + SQUAREM for each p.

p(t) = l_0 + sum_k (l_k - l_{k-1}) Phi((t - c_k)/w_k),  c_1 < c_2 < ... (ordered by positive gaps)
params: b (nc+1 log-levels), c1, log-gaps (nc-1), log(w - wmin) (nc)
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, logsumexp

SQ2PI = np.sqrt(2 * np.pi)
LOG10 = np.log(10.0)


def npdf(z):
    return np.exp(-0.5 * z * z) / SQ2PI


class Data:
    def __init__(self, y, s, K=100, M=160, wmin=0.02, gapmin=0.05):
        y = np.asarray(y, float); s = np.asarray(s, float)
        self.y, self.s = y, s
        self.t = y / s; self.u = 1.0 / s; self.n = len(y)
        theta = np.linspace(y.min() - 0.1, y.max() + 0.1, K)
        self.theta, self.K = theta, K
        Z = self.t[:, None] - theta[None, :] * self.u[:, None]
        self.L = np.exp(-0.5 * Z * Z)
        self.LT = np.ascontiguousarray(self.L.T)
        ug = np.linspace(self.u.min(), self.u.max(), M)
        pos = (self.u - ug[0]) / (ug[1] - ug[0])
        i0 = np.clip(np.floor(pos).astype(int), 0, M - 2)
        self.i0, self.fr, self.M = i0, pos - i0, M
        self.MU = theta[None, :] * ug[:, None]  # M,K
        self.wmin, self.gapmin = wmin, gapmin
        self.tq = np.quantile(self.t, [0.003, 0.997])

    # ---------- interpolation helpers
    def interp(self, cm):
        return cm[self.i0] * (1 - self.fr) + cm[self.i0 + 1] * self.fr

    def scatter(self, v):
        return (np.bincount(self.i0, weights=(1 - self.fr) * v, minlength=self.M)
                + np.bincount(self.i0 + 1, weights=self.fr * v, minlength=self.M))

    # ---------- p model
    def unpack_p(self, xp, nc):
        b = xp[:nc + 1]
        if nc == 0:
            return b, np.array([]), np.array([])
        c1 = xp[nc + 1]
        lg = xp[nc + 2:2 * nc + 1]
        lw = xp[2 * nc + 1:3 * nc + 1]
        c = c1 + np.concatenate([[0.0], np.cumsum(self.gapmin + np.exp(lg))])
        w = self.wmin + np.exp(lw)
        return b, c, w

    def pack_p(self, levels, c, w):
        nc = len(c)
        xp = list(np.log(levels))
        if nc:
            xp += [c[0]]
            xp += list(np.log(np.maximum(np.diff(c) - self.gapmin, 1e-3)))
            xp += list(np.log(np.maximum(np.asarray(w) - self.wmin, 1e-4)))
        return np.array(xp, float)

    def p_eval(self, xp, nc):
        """returns pt (N,), Qm (M,K) normalised so that max level = 1, plus cache for gradients"""
        b, c, w = self.unpack_p(xp, nc)
        bm = b.max()
        lv = np.exp(b - bm)
        pt = np.full(self.n, lv[0]); Qm = np.full((self.M, self.K), lv[0])
        cache = []
        for k in range(nc):
            v = np.sqrt(1 + w[k] ** 2)
            z = (self.t - c[k]) / w[k]; zz = (self.MU - c[k]) / v
            P = ndtr(z); R = ndtr(zz)
            d = lv[k + 1] - lv[k]
            pt += d * P; Qm += d * R
            cache.append((z, zz, P, R, v))
        return pt, Qm, (b, c, w, lv, cache)

    # ---------- G given p: EM + SQUAREM
    def em_step(self, w, Qm):
        Lw = self.L @ w
        rs = w * ((1.0 / Lw) @ self.L)
        ci = self.interp(Qm @ w)
        ic = self.scatter(1.0 / ci)
        S = ic.sum()
        A = ic @ Qm
        wn = (rs + w * (S - A)) / S
        ll = np.sum(np.log(Lw)) - np.sum(np.log(ci))
        return wn, ll

    def loglik_w(self, w, Qm):
        return np.sum(np.log(self.L @ w)) - np.sum(np.log(self.interp(Qm @ w)))

    def solve_G(self, Qm, w0=None, tol=1e-8, maxit=3000):
        w = np.full(self.K, 1.0 / self.K) if w0 is None else np.maximum(w0, 1e-12)
        w = w / w.sum()
        ll_old = -np.inf
        it = 0
        while it < maxit:
            w1, ll0 = self.em_step(w, Qm)
            w2, ll1 = self.em_step(w1, Qm)
            r = w1 - w; v = w2 - w1 - r
            nv = np.sqrt(v @ v)
            if nv > 0:
                alpha = -np.sqrt(r @ r) / nv
                alpha = min(alpha, -1.0)
                wt = w - 2 * alpha * r + alpha * alpha * v
                if np.all(wt > 0):
                    wt /= wt.sum()
                    w3, llt = self.em_step(wt, Qm)
                    ll3 = self.loglik_w(w3, Qm)
                    if ll3 >= ll1:
                        wn, lln = w3, ll3
                    else:
                        wn, lln = w2, self.loglik_w(w2, Qm)
                else:
                    wn, lln = w2, self.loglik_w(w2, Qm)
            else:
                wn, lln = w2, self.loglik_w(w2, Qm)
            it += 1
            w = np.maximum(wn, 1e-300)
            if abs(lln - ll_old) < tol:
                break
            ll_old = lln
        return w, lln, it

    # ---------- profile objective
    def penalty(self, b, pen=200.0):
        sm = logsumexp(20 * b) / 20; ws = np.exp(20 * b - 20 * sm)
        viol = np.maximum(0, sm - LOG10 - b)
        val = pen * np.sum(viol ** 2)
        gv = 2 * pen * viol
        return val, -gv + gv.sum() * ws

    def p_grad(self, xp, nc, w):
        """log-likelihood (with G fixed at w) and its gradient wrt xp."""
        pt, Qm, (b, c, wd, lv, cache) = self.p_eval(xp, nc)
        if np.any(pt <= 0) or np.any(Qm <= 0):
            return -np.inf, np.zeros_like(xp), pt, Qm
        ci = self.interp(Qm @ w)
        Lw = self.L @ w
        ll = np.sum(np.log(pt)) + np.sum(np.log(Lw)) - np.sum(np.log(ci))
        ip = 1 / pt; ic = self.scatter(1 / ci)
        # gradient wrt log-levels (through lv = exp(b - max b); scale-invariant so ignore max)
        Pn = [None] + [ch[2] for ch in cache]
        Rn = [None] + [ch[3] @ w for ch in cache]
        sP = [ip.sum()] + [ip @ Pn[k + 1] for k in range(nc)] + [0.0]
        sR = [ic.sum()] + [ic @ Rn[k + 1] for k in range(nc)] + [0.0]
        g = np.zeros_like(xp)
        for j in range(nc + 1):
            g[j] = lv[j] * ((sP[j] - sP[j + 1]) - (sR[j] - sR[j + 1]))
        if nc:
            gc = np.zeros(nc); gwd = np.zeros(nc)
            for k in range(nc):
                z, zz, P, R, v = cache[k]
                d = lv[k + 1] - lv[k]
                phz = npdf(z); phzz = npdf(zz)
                gc[k] = d * (ip @ (phz * (-1 / wd[k])) - ic @ ((phzz @ w) * (-1 / v)))
                dP = phz * (-z / wd[k]); dR = (phzz * (-zz * wd[k] / v ** 2)) @ w
                gwd[k] = d * (ip @ dP - ic @ dR) * (wd[k] - self.wmin)
            g[nc + 1] = gc.sum()
            for k in range(1, nc):
                # gap k affects c_k..c_{nc-1}
                g[nc + 1 + k] = gc[k:].sum() * (np.diff(c)[k - 1] - self.gapmin)
            g[2 * nc + 1:3 * nc + 1] = gwd
        return ll, g, pt, Qm

    def fit(self, levels, c, w, w0=None, maxiter=200, verbose=False):
        nc = len(c)
        xp0 = self.pack_p(levels, c, w)
        state = dict(w=w0, best=None)
        lo, hi = self.tq

        def f(xp):
            pt, Qm, _ = self.p_eval(xp, nc)
            if np.any(pt <= 0) or np.any(Qm <= 0):
                return 1e10, np.zeros_like(xp)
            wG, _, _ = self.solve_G(Qm, state["w"])
            state["w"] = wG
            ll, g, _, _ = self.p_grad(xp, nc, wG)
            pv, pg = self.penalty(xp[:nc + 1])
            obj = -ll / self.n + pv
            gr = -g / self.n
            gr[:nc + 1] += pg
            if state["best"] is None or ll > state["best"][0]:
                state["best"] = (ll, xp.copy(), wG.copy())
            return obj, gr

        bounds = [(None, None)] * (nc + 1)
        if nc:
            bounds += [(lo - 1, hi + 1)] + [(np.log(1e-3), np.log(10))] * (nc - 1) + [(np.log(1e-4), np.log(4.0))] * nc
        res = minimize(f, xp0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-7))
        xp = res.x
        pt, Qm, (b, cc, wd, lv, _) = self.p_eval(xp, nc)
        wG, ll, _ = self.solve_G(Qm, state["w"], tol=1e-10)
        ll += np.sum(np.log(pt))
        return dict(ll=ll, mean=float(wG @ self.theta), w=wG, levels=lv, c=cc, wd=wd, xp=xp, nit=res.nit, nc=nc)
