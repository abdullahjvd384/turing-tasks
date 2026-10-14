"""Joint ML: G = log-spline density on a theta grid; p = plateau levels joined by transitions.
Transitions are either exact steps (location fixed during gradient optimisation, refined by grid
search) or probit ramps (location and width optimised).  Transitions are kept in sorted order by
construction of the starting values; the p-function is evaluated for whatever order results.
Levels: log-levels boxed in [-log 10, 0] (so p_min >= p_max/10), with a weak pull of the max to 0.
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
    def __init__(self, y, s, K=110, M=160, nb=22, wr_min=0.12, wr_max=3.0, ridge=1e-4, ftol=1e-11):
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
        self.wr_min, self.wr_max, self.ridge, self.ftol = wr_min, wr_max, ridge, ftol
        self.tq = np.quantile(self.t, [0.003, 0.997])
        D2 = np.diff(np.eye(nb), 2, axis=0)
        self.P2 = D2.T @ D2
        self.nfev = 0

    def interp(self, cm):
        return cm[self.i0] * (1 - self.fr) + cm[self.i0 + 1] * self.fr

    def scatter(self, v):
        return (np.bincount(self.i0, weights=(1 - self.fr) * v, minlength=self.M)
                + np.bincount(self.i0 + 1, weights=self.fr * v, minlength=self.M))

    # structure: list of transitions, each dict(kind='step'|'ramp', c=..., w=...)
    # parameter vector: [alpha (nb), b (nc+1), for each ramp: c, w]
    def pack(self, al, levels, comps):
        x = list(al) + list(np.log(np.clip(levels, 0.1, 1.0)))
        for cp in comps:
            if cp["kind"] == "ramp":
                x += [cp["c"], cp["w"]]
        return np.array(x, float)

    def unpack(self, x, comps):
        nb = self.nb; nc = len(comps)
        al = x[:nb]
        a = self.B @ al
        w = np.exp(a - logsumexp(a))
        b = x[nb:nb + nc + 1]
        cs = []; ws = []
        j = nb + nc + 1
        for cp in comps:
            if cp["kind"] == "ramp":
                cs.append(x[j]); ws.append(x[j + 1]); j += 2
            else:
                cs.append(cp["c"]); ws.append(0.0)
        return al, w, b, np.array(cs), np.array(ws)

    def p_parts(self, b, cs, ws):
        lv = np.exp(b)
        nc = len(cs)
        pt = np.full(self.n, lv[0]); Qm = np.full((self.M, self.K), lv[0])
        cache = []
        for k in range(nc):
            v = np.sqrt(1 + ws[k] ** 2)
            if ws[k] > 0:
                z = (self.t - cs[k]) / ws[k]; P = ndtr(z)
            else:
                z = None; P = (self.t >= cs[k]).astype(float)
            zz = (self.MU - cs[k]) / v; R = ndtr(zz)
            d = lv[k + 1] - lv[k]
            pt += d * P; Qm += d * R
            cache.append((z, zz, P, R, v))
        return lv, pt, Qm, cache

    def loglik(self, x, comps):
        al, w, b, cs, ws = self.unpack(x, comps)
        lv, pt, Qm, cache = self.p_parts(b, cs, ws)
        if np.any(pt <= 0) or np.any(Qm <= 0):
            return -np.inf
        return np.sum(np.log(pt)) + np.sum(np.log(self.L @ w)) - np.sum(np.log(self.interp(Qm @ w)))

    def fobj(self, x, comps):
        self.nfev += 1
        nb, n = self.nb, self.n
        nc = len(comps)
        al, w, b, cs, ws = self.unpack(x, comps)
        lv, pt, Qm, cache = self.p_parts(b, cs, ws)
        if np.any(pt <= 0) or np.any(Qm <= 0):
            return 1e10, np.zeros_like(x)
        Lw = self.L @ w
        ci = self.interp(Qm @ w)
        ll = np.sum(np.log(pt)) + np.sum(np.log(Lw)) - np.sum(np.log(ci))
        ip = 1 / pt; ic = self.scatter(1 / ci)
        g = np.zeros_like(x)
        gw = (1.0 / Lw) @ self.L - ic @ Qm
        ga = w * (gw - w @ gw)
        g[:nb] = self.B.T @ ga
        sP = [ip.sum()] + [ip @ cache[k][2] for k in range(nc)] + [0.0]
        sR = [ic.sum()] + [ic @ (cache[k][3] @ w) for k in range(nc)] + [0.0]
        for j in range(nc + 1):
            g[nb + j] = lv[j] * ((sP[j] - sP[j + 1]) - (sR[j] - sR[j + 1]))
        j = nb + nc + 1
        for k, cp in enumerate(comps):
            if cp["kind"] != "ramp":
                continue
            z, zz, P, R, v = cache[k]
            d = lv[k + 1] - lv[k]
            phz = npdf(z); phzz = npdf(zz)
            g[j] = d * (ip @ (phz * (-1 / ws[k])) - ic @ ((phzz @ w) * (-1 / v)))
            dP = phz * (-z / ws[k]); dR = (phzz * (-zz * ws[k] / v ** 2)) @ w
            g[j + 1] = d * (ip @ dP - ic @ dR)
            j += 2
        obj = -ll / n; g = -g / n
        r = self.ridge
        obj += 0.5 * r * al @ self.P2 @ al; g[:nb] += r * self.P2 @ al
        ma = al.mean(); obj += 0.5 * ma * ma; g[:nb] += ma / nb
        # pull max level towards 1 (scale is not identified)
        sm = logsumexp(50 * b) / 50; wsm = np.exp(50 * b - 50 * sm)
        obj += 0.5 * sm * sm; g[nb:nb + nc + 1] += sm * wsm
        return obj, g

    def bounds(self, comps):
        lo, hi = self.tq
        bd = [(None, None)] * self.nb + [(-LOG10, 0.0)] * (len(comps) + 1)
        for cp in comps:
            if cp["kind"] == "ramp":
                bd += [(lo - 1.0, hi + 1.0), (self.wr_min, self.wr_max)]
        return bd

    def default_al(self):
        m, sd = np.mean(self.y), np.std(self.y)
        target = -0.5 * ((self.theta - m) / sd) ** 2
        return np.linalg.lstsq(self.B, target, rcond=None)[0]

    def optimize(self, x0, comps, maxiter=3000, stage1=True):
        nb = self.nb
        x0 = np.array(x0, float)
        bd = self.bounds(comps)
        x0 = np.clip(x0, [l if l is not None else -np.inf for l, h in bd], [h if h is not None else np.inf for l, h in bd])
        if stage1:
            xp = x0[nb:].copy()

            def fG(a):
                o, gg = self.fobj(np.concatenate([a, xp]), comps)
                return o, gg[:nb]
            r1 = minimize(fG, x0[:nb], jac=True, method="L-BFGS-B", options=dict(maxiter=500, ftol=1e-13, gtol=1e-8))
            x0[:nb] = r1.x
        res = minimize(lambda x: self.fobj(x, comps), x0, jac=True, method="L-BFGS-B", bounds=bd,
                       options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=self.ftol, gtol=1e-7))
        return res.x, res.nit

    def refine_steps(self, x, comps, half=0.12, step=0.005):
        """grid search of each step location with all other parameters fixed."""
        comps = [dict(cp) for cp in comps]
        for k, cp in enumerate(comps):
            if cp["kind"] != "step":
                continue
            best = (self.loglik(x, comps), cp["c"])
            c0 = cp["c"]
            for c in np.arange(c0 - half, c0 + half + 1e-9, step):
                cp["c"] = c
                ll = self.loglik(x, comps)
                if ll > best[0]:
                    best = (ll, c)
            cp["c"] = best[1]
        return comps

    def fit(self, levels, comps, al=None, refine=True):
        comps = [dict(cp) for cp in comps]
        if al is None:
            al = self.default_al()
        x = self.pack(al, levels, comps)
        x, nit = self.optimize(x, comps)
        if refine and any(cp["kind"] == "step" for cp in comps):
            comps2 = self.refine_steps(x, comps)
            if any(abs(a["c"] - b["c"]) > 1e-9 for a, b in zip(comps, comps2)):
                comps = comps2
                x, nit2 = self.optimize(x, comps, stage1=False)
                nit += nit2
        return self.result(x, comps, nit)

    def result(self, x, comps, nit=0):
        al, w, b, cs, ws = self.unpack(x, comps)
        ll = self.loglik(x, comps)
        out = [dict(kind=cp["kind"], c=float(cs[k]), w=float(ws[k])) for k, cp in enumerate(comps)]
        return dict(ll=ll, mean=float(w @ self.theta), w=w, al=al, levels=np.exp(b - b.max()), comps=out,
                    x=x, nit=nit)


def pvals(r, t):
    lev = r["levels"]
    p = np.full(np.shape(t), lev[0], dtype=float)
    for k, cp in enumerate(r["comps"]):
        if cp["w"] > 0:
            P = ndtr((t - cp["c"]) / cp["w"])
        else:
            P = (t >= cp["c"]).astype(float)
        p = p + (lev[k + 1] - lev[k]) * P
    return p
