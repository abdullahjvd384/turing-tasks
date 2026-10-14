"""Joint ML: G = log-spline density on a theta grid (+ free tail points); p = plateau levels joined by
transitions of three kinds:
  step : exact jump at c (location refined by grid search, not by gradient)
  ramp : probit transition Phi((t-c)/w)
  lin  : linear transition clip((t-c+h)/(2h), 0, 1)
Levels: log-levels boxed in [-log 10, 0] (p_min >= p_max/10), weak pull of the max level to 1.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, logsumexp
from scipy.interpolate import BSpline

SQ2PI = np.sqrt(2 * np.pi)
LOG10 = np.log(10.0)


def npdf(z):
    return np.exp(-0.5 * z * z) / SQ2PI


def psi(x):
    return x * ndtr(x) + npdf(x)


# logistic CDF as a 5-term scale mixture of normal CDFs (max abs error 7e-7):
#   1/(1+exp(-x)) ~= sum_j LP[j] * Phi(LS[j] * x)
LP = np.array([0.02271801, 0.29986467, 0.20362537, 0.42739642, 0.04639554])
LS = np.array([0.2908632, 0.79966289, 0.40939472, 0.57332638, 1.11756132])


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
    def __init__(self, y, s, Kc=120, M=140, nb=32, wr=(0.12, 3.0), hr=(0.1, 3.0), ar=(0.07, 1.8), ridge=1e-6, ftol=1e-10):
        y = np.asarray(y, float); s = np.asarray(s, float)
        self.y, self.s = y, s
        self.t = y / s; self.u = 1.0 / s; self.n = len(y)
        q_lo, q_hi = np.quantile(y, [0.002, 0.998])
        lo, hi = q_lo - 0.3, q_hi + 0.3
        core = np.linspace(lo, hi, Kc)
        tails = np.sort(y[(y < lo) | (y > hi)])
        tp = []
        for v in tails:
            if not tp or v - tp[-1] > 0.15:
                tp.append(v)
        tp = np.array(tp)
        theta = np.concatenate([tp[tp < lo], core, tp[tp > hi]])
        self.theta, self.K = theta, len(theta)
        self.ntl = int(np.sum(tp < lo)); self.ntr = int(np.sum(tp > hi))
        self.Kc = Kc
        self.B = bspline_basis(core, lo, hi, nb)
        self.nb = nb
        self.nG = nb + self.ntl + self.ntr
        Z = self.t[:, None] - theta[None, :] * self.u[:, None]
        self.L = np.exp(-0.5 * Z * Z)
        ug = np.linspace(self.u.min(), self.u.max(), M)
        pos = (self.u - ug[0]) / (ug[1] - ug[0])
        i0 = np.clip(np.floor(pos).astype(int), 0, M - 2)
        self.i0, self.fr, self.M = i0, pos - i0, M
        self.MU = theta[None, :] * ug[:, None]
        self.wr, self.hr, self.ar, self.ridge, self.ftol = wr, hr, ar, ridge, ftol
        self.tq = np.quantile(self.t, [0.003, 0.997])
        D2 = np.diff(np.eye(nb), 2, axis=0)
        self.P2 = D2.T @ D2
        self.nfev = 0

    def interp(self, cm):
        return cm[self.i0] * (1 - self.fr) + cm[self.i0 + 1] * self.fr

    def scatter(self, v):
        return (np.bincount(self.i0, weights=(1 - self.fr) * v, minlength=self.M)
                + np.bincount(self.i0 + 1, weights=self.fr * v, minlength=self.M))

    # ---- G
    def G_from(self, g):
        nb, ntl = self.nb, self.ntl
        a = np.concatenate([g[nb:nb + ntl], self.B @ g[:nb], g[nb + ntl:]])
        return np.exp(a - logsumexp(a))

    def G_grad(self, ga):
        nb, ntl, Kc = self.nb, self.ntl, self.Kc
        out = np.empty(self.nG)
        out[:nb] = self.B.T @ ga[ntl:ntl + Kc]
        out[nb:nb + ntl] = ga[:ntl]
        out[nb + ntl:] = ga[ntl + Kc:]
        return out

    def default_g(self):
        q1, q99 = np.quantile(self.y, [0.01, 0.99])
        m = np.median(self.y); sd = np.std(self.y[(self.y > q1) & (self.y < q99)])
        core = self.theta[self.ntl:self.ntl + self.Kc]
        target = -0.5 * ((core - m) / sd) ** 2
        al = np.linalg.lstsq(self.B, target, rcond=None)[0]
        return np.concatenate([al, np.full(self.ntl + self.ntr, -12.0)])

    # ---- packing
    def pack(self, g, levels, comps):
        x = list(g) + list(np.log(np.clip(levels, 0.1, 1.0)))
        for cp in comps:
            if cp["kind"] != "step":
                x += [cp["c"], cp["w"]]
        return np.array(x, float)

    def unpack(self, x, comps):
        nG = self.nG; nc = len(comps)
        g = x[:nG]
        w = self.G_from(g)
        b = x[nG:nG + nc + 1]
        cs = []; ws = []
        j = nG + nc + 1
        for cp in comps:
            if cp["kind"] != "step":
                cs.append(x[j]); ws.append(x[j + 1]); j += 2
            else:
                cs.append(cp["c"]); ws.append(0.0)
        return g, w, b, np.array(cs), np.array(ws)

    def p_parts(self, b, cs, ws, comps):
        lv = np.exp(b)
        pt = np.full(self.n, lv[0]); Qm = np.full((self.M, self.K), lv[0])
        cache = []
        for k, cp in enumerate(comps):
            kind = cp["kind"]; c = cs[k]; wk = ws[k]
            d = lv[k + 1] - lv[k]
            if kind == "step":
                P = (self.t >= c).astype(float)
                R = ndtr(self.MU - c)
                extra = None
            elif kind == "ramp":
                v = np.sqrt(1 + wk * wk)
                z = (self.t - c) / wk; P = ndtr(z)
                zz = (self.MU - c) / v; R = ndtr(zz)
                extra = (z, zz, v)
            elif kind == "logi":
                P = np.zeros(self.n); R = np.zeros((self.M, self.K)); parts = []
                for pj, sj in zip(LP, LS):
                    wj = wk / sj; vj = np.sqrt(1 + wj * wj)
                    z = (self.t - c) / wj; zz = (self.MU - c) / vj
                    P += pj * ndtr(z); R += pj * ndtr(zz)
                    parts.append((pj, sj, wj, vj, z, zz))
                extra = parts
            else:  # lin, wk is half-width h
                h = wk
                arg = (self.t - c + h) / (2 * h)
                P = np.clip(arg, 0.0, 1.0)
                A = self.MU - c + h; Bm = self.MU - c - h
                R = (psi(A) - psi(Bm)) / (2 * h)
                extra = (arg, A, Bm, R)
            pt += d * P; Qm += d * R
            cache.append((P, R, extra))
        return lv, pt, Qm, cache

    def loglik(self, x, comps):
        g, w, b, cs, ws = self.unpack(x, comps)
        lv, pt, Qm, cache = self.p_parts(b, cs, ws, comps)
        if np.any(pt <= 0) or np.any(Qm <= 0):
            return -np.inf
        return np.sum(np.log(pt)) + np.sum(np.log(np.maximum(self.L @ w, 1e-300))) - np.sum(np.log(self.interp(Qm @ w)))

    def fobj(self, x, comps):
        self.nfev += 1
        nG, n = self.nG, self.n
        nc = len(comps)
        g, w, b, cs, ws = self.unpack(x, comps)
        lv, pt, Qm, cache = self.p_parts(b, cs, ws, comps)
        if np.any(pt <= 0) or np.any(Qm <= 0):
            return 1e10, np.zeros_like(x)
        Lw = np.maximum(self.L @ w, 1e-300)
        ci = self.interp(Qm @ w)
        ll = np.sum(np.log(pt)) + np.sum(np.log(Lw)) - np.sum(np.log(ci))
        ip = 1 / pt; ic = self.scatter(1 / ci)
        gr = np.zeros_like(x)
        gw = (1.0 / Lw) @ self.L - ic @ Qm
        ga = w * (gw - w @ gw)
        gr[:nG] = self.G_grad(ga)
        sP = [ip.sum()] + [ip @ cache[k][0] for k in range(nc)] + [0.0]
        sR = [ic.sum()] + [ic @ (cache[k][1] @ w) for k in range(nc)] + [0.0]
        for j in range(nc + 1):
            gr[nG + j] = lv[j] * ((sP[j] - sP[j + 1]) - (sR[j] - sR[j + 1]))
        j = nG + nc + 1
        for k, cp in enumerate(comps):
            kind = cp["kind"]
            if kind == "step":
                continue
            d = lv[k + 1] - lv[k]
            P, R, extra = cache[k]
            if kind == "ramp":
                z, zz, v = extra
                wk = ws[k]
                phz = npdf(z); phzz = npdf(zz)
                gc = d * (ip @ (phz * (-1 / wk)) - ic @ ((phzz @ w) * (-1 / v)))
                dP = phz * (-z / wk); dR = (phzz * (-zz * wk / v ** 2)) @ w
                gwk = d * (ip @ dP - ic @ dR)
            elif kind == "logi":
                gc = 0.0; gwk = 0.0
                for pj, sj, wj, vj, z, zz in extra:
                    phz = npdf(z); phzz = npdf(zz)
                    gc += pj * d * (ip @ (phz * (-1 / wj)) - ic @ ((phzz @ w) * (-1 / vj)))
                    dP = phz * (-z / wj); dR = (phzz * (-zz * wj / vj ** 2)) @ w
                    gwk += pj * d * (ip @ dP - ic @ dR) / sj
            else:
                arg, A, Bm, Rk = extra
                h = ws[k]
                inside = (arg > 0) & (arg < 1)
                dPc = np.where(inside, -1 / (2 * h), 0.0)
                dPh = np.where(inside, -(self.t - cs[k]) / (2 * h * h), 0.0)
                FA, FB = ndtr(A), ndtr(Bm)
                dRc = -(FA - FB) / (2 * h)
                dRh = (FA + FB) / (2 * h) - Rk / h
                gc = d * (ip @ dPc - ic @ (dRc @ w))
                gwk = d * (ip @ dPh - ic @ (dRh @ w))
            gr[j] = gc; gr[j + 1] = gwk
            j += 2
        obj = -ll / n; gr = -gr / n
        al = g[:self.nb]
        r = self.ridge
        obj += 0.5 * r * al @ self.P2 @ al; gr[:self.nb] += r * self.P2 @ al
        ma = al.mean(); obj += 0.5 * ma * ma; gr[:self.nb] += ma / self.nb
        sm = logsumexp(50 * b) / 50; wsm = np.exp(50 * b - 50 * sm)
        obj += 0.5 * sm * sm; gr[nG:nG + nc + 1] += sm * wsm
        return obj, gr

    def bounds(self, comps):
        lo, hi = self.tq
        bd = [(None, None)] * self.nb + [(-40.0, 10.0)] * (self.ntl + self.ntr) + [(-LOG10, 0.0)] * (len(comps) + 1)
        for cp in comps:
            if cp["kind"] == "ramp":
                bd += [(lo - 1.0, hi + 1.0), self.wr]
            elif cp["kind"] == "lin":
                bd += [(lo - 1.0, hi + 1.0), self.hr]
            elif cp["kind"] == "logi":
                bd += [(lo - 1.0, hi + 1.0), self.ar]
        return bd

    def optimize(self, x0, comps, maxiter=3000, stage1=True, ftol=None):
        nG = self.nG
        x0 = np.array(x0, float)
        bd = self.bounds(comps)
        lob = np.array([l if l is not None else -np.inf for l, h in bd])
        hib = np.array([h if h is not None else np.inf for l, h in bd])
        x0 = np.clip(x0, lob, hib)
        if stage1:
            xp = x0[nG:].copy()

            def fG(a):
                o, gg = self.fobj(np.concatenate([a, xp]), comps)
                return o, gg[:nG]
            r1 = minimize(fG, x0[:nG], jac=True, method="L-BFGS-B", bounds=bd[:nG],
                          options=dict(maxiter=min(500, maxiter), ftol=1e-13, gtol=1e-8))
            x0[:nG] = r1.x
        res = minimize(lambda x: self.fobj(x, comps), x0, jac=True, method="L-BFGS-B", bounds=bd,
                       options=dict(maxiter=maxiter, maxfun=maxiter * 2,
                                    ftol=self.ftol if ftol is None else ftol, gtol=1e-7))
        return res.x, res.nit

    def refine_steps(self, x, comps, half=0.12, step=0.005):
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

    def fit(self, levels, comps, g=None, refine=True, maxiter=3000, ftol=None):
        comps = [dict(cp) for cp in comps]
        if g is None:
            g = self.default_g()
        x = self.pack(g, levels, comps)
        x, nit = self.optimize(x, comps, maxiter=maxiter, ftol=ftol)
        if refine and any(cp["kind"] == "step" for cp in comps):
            comps2 = self.refine_steps(x, comps)
            if any(abs(a["c"] - b["c"]) > 1e-9 for a, b in zip(comps, comps2)):
                comps = comps2
                x, nit2 = self.optimize(x, comps, stage1=False, maxiter=maxiter, ftol=ftol)
                nit += nit2
        return self.result(x, comps, nit)

    def refit(self, r, maxiter=3000):
        """continue optimising a (screened) result to full precision"""
        x, nit = self.optimize(r["x"], r["comps"], maxiter=maxiter, stage1=False)
        comps = r["comps"]
        if any(cp["kind"] == "step" for cp in comps):
            comps2 = self.refine_steps(x, comps)
            if any(abs(a["c"] - b["c"]) > 1e-9 for a, b in zip(comps, comps2)):
                comps = comps2
                x, nit2 = self.optimize(x, comps, stage1=False, maxiter=maxiter)
        return self.result(x, comps, nit)

    def result(self, x, comps, nit=0):
        g, w, b, cs, ws = self.unpack(x, comps)
        ll = self.loglik(x, comps)
        out = [dict(kind=cp["kind"], c=float(cs[k]), w=float(ws[k])) for k, cp in enumerate(comps)]
        return dict(ll=ll, mean=float(w @ self.theta), w=w, g=g, levels=np.exp(b - b.max()), comps=out,
                    x=x, nit=nit)


def pvals(r, t):
    lev = r["levels"]
    p = np.full(np.shape(t), lev[0], dtype=float)
    for k, cp in enumerate(r["comps"]):
        if cp["kind"] == "step":
            P = (t >= cp["c"]).astype(float)
        elif cp["kind"] == "ramp":
            P = ndtr((t - cp["c"]) / cp["w"])
        elif cp["kind"] == "logi":
            P = sum(pj * ndtr(sj * (t - cp["c"]) / cp["w"]) for pj, sj in zip(LP, LS))
        else:
            P = np.clip((t - cp["c"] + cp["w"]) / (2 * cp["w"]), 0, 1)
        p = p + (lev[k + 1] - lev[k]) * P
    return p
