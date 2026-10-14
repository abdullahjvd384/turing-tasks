"""Mean of the true-effect distribution G under selective publication on t = y/s.

Method (maximum likelihood, conditional on each study's standard error):
  published density of t given s:  f(t | s) = p(t) g_s(t) / c(s),
      g_s(t) = int phi(t - theta/s) dG(theta),   c(s) = int p(t) g_s(t) dt.
  Conditioning on s removes the unknown distribution of standard errors among all studies.
  G   : log-spline density on a fine theta grid (plus free point masses for outlying estimates).
  p(t): plateau levels joined by transitions; each transition is an exact step, a probit ramp, a logistic
        ramp or a linear ramp.  min p >= max p / 10 is imposed through bounds on the levels.
  The transitions are found by forward selection: CUSUM of observed-minus-expected counts of t
  proposes where a transition is missing, candidate kinds are fitted, the best is kept when its
  likelihood-ratio statistic exceeds 20; after each addition the new transition may switch kind.
  Answer: the mean of the fitted G, averaged over the selected model, its single-transition kind
  swaps (BIC weights) and, for each of these, the sub-model whose lowest plateau sits exactly at
  the stated floor max p / 10 (prior odds 5).  For a free floor with smooth transitions the mean
  is first averaged along the profile likelihood of the transition location (flat prior): the
  shape of a smooth p and the location of G are only weakly separable, and the averages are
  steadier than a single maximiser.
"""
import sys
import time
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


# ----------------------------------------------------------------------------------------------
# Selection of the publication-function structure
# ----------------------------------------------------------------------------------------------

def expected_fine(m, r, edges):
    """expected number of published studies per fine t-bin under fitted model r"""
    fe = np.concatenate([[-np.inf], edges, [np.inf]])
    h = edges[1] - edges[0]
    mids = np.concatenate([[edges[0] - h / 2], (edges[:-1] + edges[1:]) / 2, [edges[-1] + h / 2]])
    pm = pvals(r, mids)
    w = r["w"]
    num = np.empty((m.M, len(fe) - 1))
    for i in range(m.M):
        C = ndtr(fe[None, :] - m.MU[i][:, None])
        num[i] = (w @ np.diff(C, axis=1)) * pm
    ci = m.interp(num.sum(1))
    ic = m.scatter(1 / ci)
    return ic @ num


def proposals(m, r, edges, O, mincount=40, ntop=2):
    """CUSUM of observed-minus-expected counts within each plateau: where is a transition missing?"""
    E = expected_fine(m, r, edges)
    E *= O.sum() / E.sum()
    cuts = np.sort([cp["c"] for cp in r["comps"]])
    binlo = np.concatenate([[-np.inf], edges])
    seg = np.searchsorted(cuts, binlo, side="right") if len(cuts) else np.zeros(len(O), int)
    props = []
    for gidx in np.unique(seg):
        idx = np.where(seg == gidx)[0]
        if len(idx) < 2:
            continue
        o = np.cumsum(O[idx])[:-1]; e = np.cumsum(E[idx])[:-1]
        Ot = O[idx].sum(); Et = E[idx].sum()
        frac = e / Et
        var = Ot * frac * (1 - frac)
        ok = (o >= mincount) & (Ot - o >= mincount)
        if not ok.any():
            continue
        dev = o - Ot * frac
        stat = np.where(ok, dev ** 2 / np.maximum(var, 1e-9), 0)
        j = int(np.argmax(stat))
        left = o[j] / max(Ot * frac[j], 1e-9); right = (Ot - o[j]) / max(Ot * (1 - frac[j]), 1e-9)
        props.append((float(stat[j]), float(edges[idx[j]]), float(right / max(left, 1e-9))))
    props.sort(reverse=True)
    return props[:ntop]


def insert(r, x, kind, w0, ratio):
    comps = [dict(cp) for cp in r["comps"]]
    lev = list(r["levels"])
    pos = int(np.searchsorted(np.array([cp["c"] for cp in comps]), x))
    newlev = lev[:pos + 1] + [l * ratio for l in lev[pos:]]
    comps.insert(pos, dict(kind=kind, c=float(x), w=float(w0)))
    newlev = np.array(newlev); newlev = np.clip(newlev / newlev.max(), 0.1, 1)
    return newlev, comps, pos


def alt_kinds(cp):
    k, c, w = cp["kind"], cp["c"], cp["w"]
    # rough width equivalences: probit w ~ 1.7 * logistic scale ~ lin half-width / 1.7
    if k == "step":
        ws = dict(ramp=0.3, logi=0.18, lin=0.5)
    elif k == "ramp":
        ws = dict(ramp=w, logi=w / 1.7, lin=1.7 * w)
    elif k == "logi":
        ws = dict(ramp=1.7 * w, logi=w, lin=2.9 * w)
    else:
        ws = dict(ramp=w / 1.7, logi=w / 2.9, lin=w)
    out = []
    for kind in ("step", "ramp", "logi", "lin"):
        if kind == k:
            continue
        out.append(dict(kind=kind, c=c, w=0.0 if kind == "step" else float(max(ws[kind], 0.12))))
    return out


def swap_pass(m, r, log, deadline, only=None, screen_iter=150):
    """try replacing transitions by the other kinds; keep any likelihood improvement.
    Each alternative is first fitted cheaply; it is refitted to full precision only when its
    penalised score is close to the current model's.  Returns the final model and the variants
    evaluated around it (complete only when the last sweep covered every transition)."""
    pen = 0.5 * np.log(m.n)
    improved = True
    evals = []
    complete = False
    while improved and time.time() < deadline:
        improved = False
        evals = []
        cur_score = r["ll"] - pen * n_shape_params(r)
        ks = range(len(r["comps"])) if only is None else [k for k in only if k < len(r["comps"])]
        for k in ks:
            for alt in alt_kinds(r["comps"][k]):
                if time.time() > deadline:
                    break
                comps = [dict(cp) for cp in r["comps"]]
                comps[k] = alt
                r2 = m.fit(r["levels"], comps, g=r["g"], maxiter=screen_iter, ftol=1e-9)
                sc2 = r2["ll"] - pen * n_shape_params(r2)
                if r2["ll"] > r["ll"] - 3.0 or sc2 > cur_score - 4.0:
                    r2 = m.refit(r2)
                log(f"   swap {k}->{alt['kind']}: ll={r2['ll']:.2f} (cur {r['ll']:.2f}) mean={r2['mean']:.4f}")
                evals.append(r2)
                if r2["ll"] > r["ll"] + 0.5:
                    r = r2
                    improved = True
                    break
            if improved:
                break
        else:
            complete = time.time() < deadline
    return r, (evals if complete else [])


def n_shape_params(r):
    return sum(2 for cp in r["comps"] if cp["kind"] != "step")


def c_index(m, comps, k):
    """position of transition k's location parameter in the parameter vector"""
    j = m.nG + len(comps) + 1
    for i in range(k):
        if comps[i]["kind"] != "step":
            j += 2
    return j


def fit_fixed_c(m, x0, comps, k, c):
    """refit with transition k's location held at c (all other parameters free)"""
    comps = [dict(cp) for cp in comps]
    comps[k]["c"] = float(c)
    bd = m.bounds(comps)
    j = c_index(m, comps, k)
    bd[j] = (float(c), float(c))
    lo = np.array([l if l is not None else -np.inf for l, h in bd])
    hi = np.array([h if h is not None else np.inf for l, h in bd])
    x = np.clip(np.array(x0, float), lo, hi)
    res = minimize(lambda z: m.fobj(z, comps), x, jac=True, method="L-BFGS-B", bounds=bd,
                   options=dict(maxiter=2000, ftol=m.ftol, gtol=1e-7))
    return m.result(res.x, comps)


def profile_mean(m, r, k, deadline, step=0.08, maxsteps=7, cut=5.0):
    """Average of the G-mean along the profile likelihood of a smooth transition's location,
    weighted by exp(profile log-likelihood) (flat prior on the location).  The likelihood is
    nearly flat along this direction for smooth publication functions, so the weighted average
    is a steadier estimate than the single maximiser."""
    c0 = r["comps"][k]["c"]
    lls = [r["ll"]]; means = [r["mean"]]
    for sgn in (-1, 1):
        x = r["x"]
        for i in range(1, maxsteps + 1):
            if time.time() > deadline:
                break
            q = fit_fixed_c(m, x, r["comps"], k, c0 + sgn * i * step)
            lls.append(q["ll"]); means.append(q["mean"])
            x = q["x"]
            if q["ll"] < r["ll"] - cut:
                break
    lls = np.array(lls); wts = np.exp(lls - max(lls.max(), r["ll"]))
    return float(wts @ np.array(means) / wts.sum())


def fit_floor(m, r):
    """refit model r with its lowest plateau held at exactly one tenth of the highest"""
    comps = r["comps"]
    x = m.pack(r["g"], r["levels"], comps)
    bd = m.bounds(comps)
    j = m.nG + int(np.argmin(r["levels"]))
    bd[j] = (-LOG10, -LOG10)
    x[j] = -LOG10
    lo = np.array([l if l is not None else -np.inf for l, h in bd])
    hi = np.array([h if h is not None else np.inf for l, h in bd])
    res = minimize(lambda z: m.fobj(z, comps), np.clip(x, lo, hi), jac=True, method="L-BFGS-B", bounds=bd,
                   options=dict(maxiter=3000, ftol=m.ftol, gtol=1e-7))
    return m.result(res.x, comps)


FLOOR_PRIOR = 5.0    # prior odds (incl. Occam factor) for "lowest level is exactly the stated floor"


def averaged_mean(r, variants, m, log, deadline):
    """Posterior-style average over the final model, its single-transition kind swaps (BIC
    weights) and, for each, the sub-model whose lowest plateau sits exactly at the stated floor
    p_max/10 (prior odds FLOOR_PRIOR).  The mean of a free-floor model with smooth transitions is
    replaced by its profile-likelihood average along the transition location."""
    n = m.n
    models = [r] + list(variants)
    sc = np.array([q["ll"] - 0.5 * np.log(n) * n_shape_params(q) for q in models])
    wts = np.exp(sc - sc.max()); wts /= wts.sum()
    scores, means = [], []
    for q, wq in zip(models, wts):
        pen = 0.5 * np.log(n) * n_shape_params(q)
        if wq <= 0.02 or time.time() > deadline:
            scores.append(q["ll"] - pen); means.append(q["mean"])
            continue
        mq = q["mean"]
        shift = 0.0
        for k, cp in enumerate(q["comps"]):
            if cp["kind"] != "step" and time.time() < deadline:
                shift += profile_mean(m, q, k, deadline) - q["mean"]
        mq += shift
        scores.append(q["ll"] - pen); means.append(mq)
        log(f"   variant ll={q['ll']:.2f} mean={q['mean']:.4f} profile-avg={mq:.4f} {fmt(q)} lev={np.round(q['levels'], 3)}")
        if time.time() < deadline:
            qb = fit_floor(m, q)
            scores.append(qb["ll"] - pen + np.log(FLOOR_PRIOR)); means.append(qb["mean"])
            log(f"   floor   ll={qb['ll']:.2f} mean={qb['mean']:.4f} (dLL {q['ll'] - qb['ll']:.2f})")
    scores = np.array(scores)
    w = np.exp(scores - scores.max()); w /= w.sum()
    return float(w @ np.array(means))


def select(y, s, thresh=20.0, maxc=5, width=0.05, ntop=2, screen_iter=150, nrefine=2,
           budget=300.0, hard=400.0, verbose=False, t_start=None, state=None):
    t0 = time.time() if t_start is None else t_start
    deadline = t0 + budget      # no new round starts after this
    hard_deadline = t0 + hard   # no new screening / swap fit starts after this

    def log(msg):
        if verbose:
            print(f"[{time.time() - t0:6.1f}s] {msg}", file=sys.stderr, flush=True)

    m = Model(y, s)
    lo, hi = m.tq
    edges = np.arange(np.floor(lo / width) * width, np.ceil(hi / width) * width + width / 2, width)
    O = np.bincount(np.searchsorted(edges, m.t, side="right"), minlength=len(edges) + 1).astype(float)
    if state is None:
        state = {}
    r = m.fit(np.array([1.0]), [])
    state["est"] = r["mean"]
    path = [dict(nc=0, ll=r["ll"], mean=r["mean"], lr=None, comps=[])]
    log(f"nc=0 ll={r['ll']:.2f} mean={r['mean']:.4f}")
    for nc in range(1, maxc + 1):
        if time.time() > deadline:
            log("time budget reached; stopping")
            break
        props = proposals(m, r, edges, O, ntop=ntop)
        cands = []
        for stat, x, ratio in props:
            rc = float(np.clip(ratio, 0.2, 5.0))
            for kind, w0, ra in [("step", 0.0, rc), ("ramp", 0.4, rc), ("lin", 0.6, rc)]:
                if time.time() > hard_deadline:
                    break
                lev, comps, pos = insert(r, x, kind, w0, ra)
                r2 = m.fit(lev, comps, g=r["g"], maxiter=screen_iter, ftol=1e-9)
                r2["newk"] = pos
                cands.append(r2)
                log(f"   screen {kind} x={x:.2f} w0={w0} stat={stat:.1f} ll={r2['ll']:.2f} LR~{2*(r2['ll']-r['ll']):.1f}")
        if not cands:
            break
        cands.sort(key=lambda q: -q["ll"])
        best = None
        for q in cands[:nrefine]:
            q2 = m.refit(q)
            q2["newk"] = q["newk"]
            log(f"   refit ll={q2['ll']:.2f} LR={2*(q2['ll']-r['ll']):.1f} mean={q2['mean']:.4f} {fmt(q2)}")
            if best is None or q2["ll"] > best["ll"]:
                best = q2
        lr = 2 * (best["ll"] - r["ll"])
        if lr < thresh:
            log(f"best addition LR={lr:.1f} < {thresh}: stop")
            break
        best, _ = swap_pass(m, best, log, hard_deadline, only=[best["newk"]])
        lr = 2 * (best["ll"] - r["ll"])
        r = best
        state["est"] = r["mean"]
        path.append(dict(nc=nc, ll=r["ll"], mean=r["mean"], lr=lr, comps=r["comps"], levels=list(r["levels"])))
        log(f"nc={nc} ll={r['ll']:.2f} LR={lr:.1f} mean={r['mean']:.4f} lev={np.round(r['levels'], 3)} {fmt(r)}")
    r["final_mean"] = r["mean"]
    if len(r["comps"]) >= 1 and time.time() < t0 + 360.0:
        r2, variants = swap_pass(m, r, log, hard_deadline)
        if r2 is not r:
            log(f"final swaps: ll={r2['ll']:.2f} mean={r2['mean']:.4f} {fmt(r2)}")
            path.append(dict(nc=len(r2["comps"]), ll=r2["ll"], mean=r2["mean"], lr=0.0, comps=r2["comps"],
                             levels=list(r2["levels"])))
        r = r2
        state["est"] = r["mean"]
        r["final_mean"] = averaged_mean(r, variants if variants else [], m, log, hard_deadline)
    log(f"final: mean(best)={r['mean']:.4f} averaged={r['final_mean']:.4f}")
    return r, path


def fmt(r):
    return " ".join(f"{cp['kind']}@{cp['c']:.2f}/{cp['w']:.2f}" for cp in r["comps"])


# ----------------------------------------------------------------------------------------------

def read_studies(path):
    import pandas as pd
    d = pd.read_csv(path)
    cols = {c.strip().lower(): c for c in d.columns}
    y = pd.to_numeric(d[cols["estimate"]], errors="coerce").to_numpy(float)
    s = pd.to_numeric(d[cols["std_error"]], errors="coerce").to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    return y[ok], s[ok]


def main():
    import argparse, json, os
    t_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    y, s = read_studies(os.path.join(args.data_dir, "studies.csv"))
    est = None
    state = {}
    try:
        r, path = select(y, s, verbose=args.verbose, t_start=t_start, state=state)
        est = float(r["final_mean"])
    except Exception as e:  # never leave without an answer: use the last accepted model
        print(f"selection failed: {e!r}", file=sys.stderr)
        est = state.get("est")
    if est is None or not np.isfinite(est):
        # fall back: inverse-variance weighted mean of the published estimates
        wt = 1.0 / s ** 2
        est = float(np.sum(wt * y) / np.sum(wt))
    with open(args.output, "w") as f:
        json.dump({"mean_effect": est}, f)
    if args.verbose:
        print(f"mean_effect={est:.5f} time={time.time() - t_start:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
