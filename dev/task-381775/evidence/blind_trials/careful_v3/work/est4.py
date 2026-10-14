"""Prototype 4: NPMLE G on grid + p(t) = plateau levels joined by probit ramps/steps.
p(t) = e^{b0} + sum_k (e^{b_k} - e^{b_{k-1}}) Phi((t-c_k)/w_k),  k=1..nc (c sorted)
Constraint p_min >= 0.1 p_max imposed softly on plateau levels.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, logsumexp

SQ2PI = np.sqrt(2 * np.pi)
LOG10 = np.log(10.0)


def npdf(z):
    return np.exp(-0.5 * z * z) / SQ2PI


class Problem:
    def __init__(self, y, s, K=120, M=200, wmin=0.02):
        y = np.asarray(y, float); s = np.asarray(s, float)
        self.y, self.s = y, s
        self.t = y / s; self.u = 1.0 / s; self.n = len(y)
        theta = np.linspace(y.min() - 0.1, y.max() + 0.1, K)
        self.theta, self.K = theta, K
        Z = self.t[:, None] - theta[None, :] * self.u[:, None]
        self.L = np.exp(-0.5 * Z * Z)
        ug = np.linspace(self.u.min(), self.u.max(), M)
        pos = (self.u - ug[0]) / (ug[1] - ug[0])
        i0 = np.clip(np.floor(pos).astype(int), 0, M - 2)
        self.i0, self.fr, self.M = i0, pos - i0, M
        self.MU = theta[None, :] * ug[:, None]  # M,K
        self.wmin = wmin
        self.tq = np.quantile(self.t, [0.003, 0.997])

    def unpack(self, x, nc):
        K = self.K
        a = x[:K]; w = np.exp(a - logsumexp(a))
        b = x[K:K + nc + 1]
        c = x[K + nc + 1:K + 2 * nc + 1]
        lw = x[K + 2 * nc + 1:K + 3 * nc + 1]
        return w, b, c, lw

    def fobj(self, x, nc, pen=50.0):
        K, t, MU, L, n = self.K, self.t, self.MU, self.L, self.n
        w, b, c, lw = self.unpack(x, nc)
        eb = np.exp(b)
        wk = self.wmin + np.exp(lw)
        vk = np.sqrt(1 + wk * wk)
        Lw = L @ w
        # Phi values, with Phi_0 = 1, Phi_{nc+1} = 0
        Pn = [np.ones(n)]; Rm = [np.ones((self.M, K))]
        Z1 = []; Z2 = []
        for k in range(nc):
            z = (t - c[k]) / wk[k]; zz = (MU - c[k]) / vk[k]
            Pn.append(ndtr(z)); Rm.append(ndtr(zz)); Z1.append(z); Z2.append(zz)
        Pn.append(np.zeros(n)); Rm.append(np.zeros((self.M, K)))
        # basis for level j: Phi_j - Phi_{j+1}
        pnum = np.zeros(n); Qm = np.zeros((self.M, K))
        Bn = []; Bm = []
        for j in range(nc + 1):
            bn = Pn[j] - Pn[j + 1]; bm = Rm[j] - Rm[j + 1]
            Bn.append(bn); Bm.append(bm)
            pnum += eb[j] * bn; Qm += eb[j] * bm
        if np.any(pnum <= 0):
            return 1e10, np.zeros_like(x)
        cm = Qm @ w
        i0, fr = self.i0, self.fr
        ci = cm[i0] * (1 - fr) + cm[i0 + 1] * fr
        ll = np.sum(np.log(pnum)) + np.sum(np.log(Lw)) - np.sum(np.log(ci))
        ip = 1 / pnum
        ic = np.bincount(i0, weights=(1 - fr) / ci, minlength=self.M) + np.bincount(i0 + 1, weights=fr / ci, minlength=self.M)
        g = np.zeros_like(x)
        gw = (1.0 / Lw) @ L - ic @ Qm
        g[:K] = w * (gw - w @ gw)
        for j in range(nc + 1):
            g[K + j] = eb[j] * (ip @ Bn[j] - ic @ (Bm[j] @ w))
        for k in range(nc):
            dk = eb[k + 1] - eb[k]  # coefficient of Phi_{k+1}
            z, zz = Z1[k], Z2[k]
            phz = npdf(z); phzz = npdf(zz)
            # d/dc
            g[K + nc + 1 + k] = dk * (ip @ (phz * (-1 / wk[k])) - ic @ ((phzz @ w) * (-1 / vk[k])))
            dwdl = wk[k] - self.wmin
            dP = phz * (-z / wk[k]); dR = (phzz * (-zz * wk[k] / vk[k] ** 2)) @ w
            g[K + 2 * nc + 1 + k] = dk * (ip @ dP - ic @ dR) * dwdl
        obj = -ll / n; g = -g / n
        # scale normalisation
        mb = b.mean(); obj += 0.5 * mb * mb; g[K:K + nc + 1] += mb / (nc + 1)
        # soft constraint: b_j >= max(b) - log10  (smooth max via logsumexp with sharpness 20)
        sm = logsumexp(20 * b) / 20; ws = np.exp(20 * b - 20 * sm)
        viol = np.maximum(0, sm - LOG10 - b)
        obj += pen * np.sum(viol ** 2)
        gv = 2 * pen * viol
        gb = -gv + gv.sum() * ws
        g[K:K + nc + 1] += gb
        return obj, g

    def fit(self, levels, cs, ws, x0G=None, maxiter=3000):
        nc = len(cs)
        x0 = np.concatenate([np.zeros(self.K) if x0G is None else x0G, np.log(levels), cs,
                             np.log(np.maximum(np.asarray(ws) - self.wmin, 1e-4))])
        lo, hi = self.tq
        bounds = [(None, None)] * (self.K + nc + 1) + [(lo, hi)] * nc + [(np.log(1e-4), np.log(4.0))] * nc
        if x0G is None:
            # stage 1: G only with p fixed at its initial value
            xp = x0[self.K:].copy()
            def fG(a):
                o, gg = self.fobj(np.concatenate([a, xp]), nc)
                return o, gg[:self.K]
            r1 = minimize(fG, x0[:self.K], jac=True, method="L-BFGS-B", options=dict(maxiter=2000, ftol=1e-13, gtol=1e-9))
            x0[:self.K] = r1.x
        res = minimize(lambda x: self.fobj(x, nc), x0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=1e-14, gtol=1e-10))
        w, b, c, lw = self.unpack(res.x, nc)
        ll = -self.fobj(res.x, nc, pen=0.0)[0] * self.n  # includes tiny normalisation term; fine
        return dict(ll=ll, mean=float(w @ self.theta), w=w, levels=np.exp(b - b.max()), c=c, wd=self.wmin + np.exp(lw),
                    x=res.x, nit=res.nit, msg=res.message)
