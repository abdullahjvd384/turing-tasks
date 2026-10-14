"""Prototype 3: NPMLE G on grid + p(t) = a0 + sum_k a_k Phi((t-c_k)/w_k) (sigmoid/step components)."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, logsumexp

SQ2PI = np.sqrt(2 * np.pi)


def npdf(z):
    return np.exp(-0.5 * z * z) / SQ2PI


class Problem:
    def __init__(self, y, s, K=120, Ggrid=None):
        y = np.asarray(y, float); s = np.asarray(s, float)
        self.y, self.s = y, s
        self.t = y / s; self.u = 1.0 / s; self.n = len(y)
        theta = np.linspace(y.min() - 0.1, y.max() + 0.1, K) if Ggrid is None else Ggrid
        self.theta, self.K = theta, len(theta)
        Z = self.t[:, None] - theta[None, :] * self.u[:, None]
        self.L = np.exp(-0.5 * Z * Z)
        M = 200
        ug = np.linspace(self.u.min(), self.u.max(), M)
        pos = (self.u - ug[0]) / (ug[1] - ug[0])
        i0 = np.clip(np.floor(pos).astype(int), 0, M - 2)
        self.i0, self.fr, self.M = i0, pos - i0, M
        self.MU = theta[None, :] * ug[:, None]  # M,K

    def unpack(self, x, nc):
        K = self.K
        a = x[:K]; w = np.exp(a - logsumexp(a))
        la0 = x[K]
        comp = x[K + 1:].reshape(nc, 3)  # a_k (relative to a0), c_k, log w_k
        return w, la0, comp

    def fobj(self, x, nc, wmin=0.02):
        K, t, MU, L = self.K, self.t, self.MU, self.L
        w, la0, comp = self.unpack(x, nc)
        a0 = np.exp(la0)
        pnum = np.full(self.n, a0)
        cden = np.full(self.M, a0)
        Lw = L @ w
        cache = []
        for k in range(nc):
            ak, ck, lwk = comp[k]
            wk = wmin + np.exp(lwk)
            vk = np.sqrt(1 + wk * wk)
            z = (t - ck) / wk
            Pk = ndtr(z)
            zz = (MU - ck) / vk
            Rmat = ndtr(zz)
            Rk = Rmat @ w
            pnum += a0 * ak * Pk
            cden += a0 * ak * Rk
            cache.append((ak, ck, wk, vk, z, Pk, zz, Rmat, Rk))
        if np.any(pnum <= 0) or np.any(cden <= 0):
            return 1e10, np.zeros_like(x)
        i0, fr = self.i0, self.fr
        cm = cden
        ci = cm[i0] * (1 - fr) + cm[i0 + 1] * fr
        # penalise p negative anywhere on a grid
        ll = np.sum(np.log(pnum)) + np.sum(np.log(Lw)) - np.sum(np.log(ci))
        g = np.zeros_like(x)
        ip = 1 / pnum
        ic = np.bincount(i0, weights=(1 - fr) / ci, minlength=self.M) + np.bincount(i0 + 1, weights=fr / ci, minlength=self.M)
        # w grads
        gw = (L / Lw[:, None]).T @ np.ones(self.n) - a0 * ic.sum() * np.ones(K)
        # derivative of cden wrt w_theta: a0 + sum_k a0 ak Rmat[:,theta]
        # gw_theta = sum_i L/Lw - sum_i ic_i*(a0 + sum_k a0 ak Rmat_ik)
        gl0 = 0.0  # d/dla0 (everything scales with a0) = n - n = 0
        for k, (ak, ck, wk, vk, z, Pk, zz, Rmat, Rk) in enumerate(cache):
            gw -= a0 * ak * (ic @ Rmat)
            ga = a0 * (np.sum(ip * Pk) - np.sum(ic * Rk))
            phz = npdf(z)
            phzz = npdf(zz)
            gc = a0 * ak * (np.sum(ip * phz * (-1 / wk)) - np.sum(ic * ((phzz @ w) * (-1 / vk))))
            # d/dlwk: dwk/dlwk = wk - wmin
            dw = wk - 0.02 if False else (wk - wmin)
            dP = phz * (-z / wk)  # dPhi(z)/dwk
            dR = (phzz * (-zz * wk / (vk * vk))) @ w  # dPhi(zz)/dwk
            gwk = a0 * ak * (np.sum(ip * dP) - np.sum(ic * dR)) * dw
            g[K + 1 + 3 * k: K + 4 + 3 * k] = [ga, gc, gwk]
        g[:K] = w * (gw - w @ gw)
        g[K] = gl0
        n = self.n
        obj = -ll / n; g = -g / n
        obj += 0.5 * la0 * la0; g[K] += la0
        return obj, g

    def fit(self, comps, x0G=None, maxiter=3000, wmin=0.02):
        """comps: list of (a_rel, c, w) initial values"""
        nc = len(comps)
        xc = []
        for a, c, w in comps:
            xc += [a, c, np.log(max(w - wmin, 1e-4))]
        x0 = np.concatenate([np.zeros(self.K) if x0G is None else x0G, [0.0], xc])
        res = minimize(lambda x: self.fobj(x, nc, wmin), x0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=1e-14, gtol=1e-10))
        w, la0, comp = self.unpack(res.x, nc)
        out = []
        for ak, ck, lwk in comp:
            out.append((ak, ck, wmin + np.exp(lwk)))
        return dict(ll=-res.fun * self.n, mean=float(w @ self.theta), w=w, comps=out, x=res.x, nit=res.nit, msg=res.message)

    def pfun(self, r, t):
        p = np.ones_like(t)
        for ak, ck, wk in r["comps"]:
            p = p + ak * ndtr((t - ck) / wk)
        return p
