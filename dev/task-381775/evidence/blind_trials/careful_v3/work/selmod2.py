"""Joint ML: G = log-spline density on a theta grid; p = plateau levels joined by probit transitions.
Ordered transition locations (c_1 < c_2 < ...). Constraint p >= max p / 10 (soft, on levels).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, logsumexp
from scipy.interpolate import BSpline

SQ2PI = np.sqrt(2 * np.pi)
LOG10 = np.log(10.0)


def npdf(z):
    return np.exp(-0.5 * z * z) / SQ2PI


def bspline_basis(x, lo, hi, nb, deg=3):
    nint = nb - deg
    inner = np.linspace(lo, hi, nint + 1)
    h = inner[1] - inner[0]
    knots = np.concatenate([lo - h * np.arange(deg, 0, -1), inner, hi + h * np.arange(1, deg + 1)])
    B = np.empty((len(x), nb))
    for j in range(nb):
        c = np.zeros(nb); c[j] = 1
        B[:, j] = BSpline(knots, c, deg, extrapolate=False)(x)
    return np.nan_to_num(B)


class Model:
    def __init__(self, y, s, K=160, M=160, nb=24, wmin=0.02, gapmin=0.05, ridge=1e-4, ftol=1e-11):
        y = np.asarray(y, float); s = np.asarray(s, float)
        self.y, self.s = y, s
        self.t = y / s; self.u = 1.0 / s; self.n = len(y)
        lo, hi = y.min() - 0.15, y.max() + 0.15
        theta = np.linspace(lo, hi, K)
        self.theta, self.K = theta, K
        self.B = bspline_basis(theta, lo, hi, nb)
        self.nb = nb
        Z = self.t[:, None] - theta[None, :] * self.u[:, None]
        self.L = np.exp(-0.5 * Z * Z)
        ug = np.linspace(self.u.min(), self.u.max(), M)
        pos = (self.u - ug[0]) / (ug[1] - ug[0])
        i0 = np.clip(np.floor(pos).astype(int), 0, M - 2)
        self.i0, self.fr, self.M = i0, pos - i0, M
        self.MU = theta[None, :] * ug[:, None]
        self.wmin, self.gapmin, self.ridge, self.ftol = wmin, gapmin, ridge, ftol
        self.tq = np.quantile(self.t, [0.003, 0.997])
        D2 = np.diff(np.eye(nb), 2, axis=0)
        self.P2 = D2.T @ D2

    def interp(self, cm):
        return cm[self.i0] * (1 - self.fr) + cm[self.i0 + 1] * self.fr

    def scatter(self, v):
        return (np.bincount(self.i0, weights=(1 - self.fr) * v, minlength=self.M)
                + np.bincount(self.i0 + 1, weights=self.fr * v, minlength=self.M))

    def unpack(self, x, nc):
        nb = self.nb
        al = x[:nb]
        a = self.B @ al
        w = np.exp(a - logsumexp(a))
        b = x[nb:nb + nc + 1]
        if nc:
            c1 = x[nb + nc + 1]
            lg = x[nb + nc + 2:nb + 2 * nc + 1]
            lw = x[nb + 2 * nc + 1:nb + 3 * nc + 1]
            c = c1 + np.concatenate([[0.0], np.cumsum(self.gapmin + np.exp(lg))])
            wd = self.wmin + np.exp(lw)
        else:
            c = np.zeros(0); wd = np.zeros(0)
        return al, w, b, c, wd

    def pack(self, al, levels, c, wd):
        x = list(al) + list(np.log(levels))
        nc = len(c)
        if nc:
            x += [c[0]] + list(np.log(np.maximum(np.diff(c) - self.gapmin, 1e-3))) + list(np.log(np.maximum(np.asarray(wd) - self.wmin, 1e-4)))
        return np.array(x, float)

    def fobj(self, x, nc, pen=200.0, want_ll=False):
        nb, K, n = self.nb, self.K, self.n
        al, w, b, c, wd = self.unpack(x, nc)
        lv = np.exp(b)
        pt = np.full(n, lv[0]); Qm = np.full((self.M, K), lv[0])
        cache = []
        for k in range(nc):
            v = np.sqrt(1 + wd[k] ** 2)
            z = (self.t - c[k]) / wd[k]; zz = (self.MU - c[k]) / v
            P = ndtr(z); R = ndtr(zz)
            d = lv[k + 1] - lv[k]
            pt += d * P; Qm += d * R
            cache.append((z, zz, P, R, v))
        if np.any(pt <= 0) or np.any(Qm <= 0):
            return (1e10, np.zeros_like(x)) if not want_ll else -np.inf
        Lw = self.L @ w
        ci = self.interp(Qm @ w)
        ll = np.sum(np.log(pt)) + np.sum(np.log(Lw)) - np.sum(np.log(ci))
        if want_ll:
            return ll
        ip = 1 / pt; ic = self.scatter(1 / ci)
        g = np.zeros_like(x)
        gw = (1.0 / Lw) @ self.L - ic @ Qm
        ga = w * (gw - w @ gw)
        g[:nb] = self.B.T @ ga
        sP = [ip.sum()] + [ip @ cache[k][2] for k in range(nc)] + [0.0]
        sR = [ic.sum()] + [ic @ (cache[k][3] @ w) for k in range(nc)] + [0.0]
        for j in range(nc + 1):
            g[nb + j] = lv[j] * ((sP[j] - sP[j + 1]) - (sR[j] - sR[j + 1]))
        if nc:
            gc = np.zeros(nc)
            for k in range(nc):
                z, zz, P, R, v = cache[k]
                d = lv[k + 1] - lv[k]
                phz = npdf(z); phzz = npdf(zz)
                gc[k] = d * (ip @ (phz * (-1 / wd[k])) - ic @ ((phzz @ w) * (-1 / v)))
                dP = phz * (-z / wd[k]); dR = (phzz * (-zz * wd[k] / v ** 2)) @ w
                g[nb + 2 * nc + 1 + k] = d * (ip @ dP - ic @ dR) * (wd[k] - self.wmin)
            g[nb + nc + 1] = gc.sum()
            gaps = np.diff(c) - self.gapmin
            for k in range(1, nc):
                g[nb + nc + 1 + k] = gc[k:].sum() * gaps[k - 1]
        obj = -ll / n; g = -g / n
        # ridge on second differences of spline coefficients + centring
        r = self.ridge
        obj += 0.5 * r * al @ self.P2 @ al; g[:nb] += r * self.P2 @ al
        ma = al.mean(); obj += 0.5 * ma * ma; g[:nb] += ma / nb
        mb = b.mean(); obj += 0.5 * mb * mb; g[nb:nb + nc + 1] += mb / (nc + 1)
        if pen > 0:
            sm = logsumexp(20 * b) / 20; ws = np.exp(20 * b - 20 * sm)
            viol = np.maximum(0, sm - LOG10 - b)
            obj += pen * np.sum(viol ** 2)
            gv = 2 * pen * viol
            g[nb:nb + nc + 1] += -gv + gv.sum() * ws
        return obj, g

    def fit(self, levels, c, wd, al=None, maxiter=4000):
        nc = len(c)
        if al is None:
            # start: G ~ normal matched to published y
            m, sd = np.mean(self.y), np.std(self.y)
            target = -0.5 * ((self.theta - m) / sd) ** 2
            al = np.linalg.lstsq(self.B, target, rcond=None)[0]
        x0 = self.pack(al, levels, c, wd)
        lo, hi = self.tq
        bounds = [(None, None)] * (self.nb + nc + 1)
        if nc:
            bounds += [(lo - 1, hi + 1)] + [(np.log(1e-3), np.log(12))] * (nc - 1) + [(np.log(1e-4), np.log(4.0))] * nc
        nb = self.nb
        xp = x0[nb:].copy()

        def fG(a):
            o, gg = self.fobj(np.concatenate([a, xp]), nc)
            return o, gg[:nb]
        r1 = minimize(fG, x0[:nb], jac=True, method="L-BFGS-B", options=dict(maxiter=1000, ftol=1e-15, gtol=1e-9))
        x0[:nb] = r1.x
        res = minimize(lambda x: self.fobj(x, nc), x0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=self.ftol, gtol=1e-7))
        al, w, b, cc, wd2 = self.unpack(res.x, nc)
        ll = self.fobj(res.x, nc, want_ll=True)
        return dict(ll=ll, mean=float(w @ self.theta), w=w, al=al, levels=np.exp(b - b.max()), c=cc, wd=wd2,
                    x=res.x, nit=res.nit, nc=nc)


def pvals(r, t):
    lev = r["levels"]; c = r["c"]; wd = r["wd"]
    p = np.full(np.shape(t), lev[0], dtype=float)
    for k in range(len(c)):
        p = p + (lev[k + 1] - lev[k]) * ndtr((t - c[k]) / wd[k])
    return p
