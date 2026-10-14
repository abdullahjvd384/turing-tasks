"""Selection-model estimator of the mean of G under publication selection on t = y/s.

Model (conditional on s, so the unknown distribution of s among all studies drops out):
  f(t | s) = p(t) g_s(t) / c(s),   g_s(t) = int phi(t - theta/s) dG(theta),
  c(s) = int p(t) g_s(t) dt.
G: discrete on a fine grid (NPMLE-type, weights free).
p: plateau levels joined by probit-shaped transitions (steps when narrow, ramps when wide):
  p(t) = e^{b_0} + sum_k (e^{b_k} - e^{b_{k-1}}) Phi((t - c_k)/w_k).
  Then c(s) has a closed form: int Phi((t-c)/w) phi(t - mu) dt = Phi((mu - c)/sqrt(1+w^2)).
Constraint min p >= max p / 10 (stated in the brief) imposed on the plateau levels.
Transitions are added by forward selection (CUSUM proposals + multi-start fits, LR threshold).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, logsumexp

SQ2PI = np.sqrt(2 * np.pi)
LOG10 = np.log(10.0)


def npdf(z):
    return np.exp(-0.5 * z * z) / SQ2PI


class Problem:
    def __init__(self, y, s, K=100, M=160, wmin=0.02):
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
        self.nfev = 0

    def unpack(self, x, nc):
        K = self.K
        a = x[:K]; w = np.exp(a - logsumexp(a))
        b = x[K:K + nc + 1]
        c = x[K + nc + 1:K + 2 * nc + 1]
        lw = x[K + 2 * nc + 1:K + 3 * nc + 1]
        return w, b, c, lw

    def fobj(self, x, nc, pen=50.0):
        self.nfev += 1
        K, t, MU, L, n = self.K, self.t, self.MU, self.L, self.n
        w, b, c, lw = self.unpack(x, nc)
        eb = np.exp(b)
        wk = self.wmin + np.exp(lw)
        vk = np.sqrt(1 + wk * wk)
        Lw = L @ w
        Pn = [None]; Rm = [None]; Z1 = []; Z2 = []
        for k in range(nc):
            z = (t - c[k]) / wk[k]; zz = (MU - c[k]) / vk[k]
            Pn.append(ndtr(z)); Rm.append(ndtr(zz)); Z1.append(z); Z2.append(zz)
        pnum = np.full(n, eb[0]); Qm = np.full((self.M, K), eb[0])
        for k in range(nc):
            dk = eb[k + 1] - eb[k]
            pnum += dk * Pn[k + 1]; Qm += dk * Rm[k + 1]
        if np.any(pnum <= 0) or np.any(Qm <= 0):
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
        # level gradients: basis_j = Phi_j - Phi_{j+1}, Phi_0 = 1, Phi_{nc+1} = 0
        sP = [float(n)] + [float(ip @ Pn[k + 1]) for k in range(nc)] + [0.0]
        sR = [float(ic.sum())] + [float(ic @ (Rm[k + 1] @ w)) for k in range(nc)] + [0.0]
        # note sP[0] uses ip @ 1 = sum(ip)
        sP[0] = float(ip.sum())
        for j in range(nc + 1):
            g[K + j] = eb[j] * ((sP[j] - sP[j + 1]) - (sR[j] - sR[j + 1]))
        for k in range(nc):
            dk = eb[k + 1] - eb[k]
            z, zz = Z1[k], Z2[k]
            phz = npdf(z); phzz = npdf(zz)
            g[K + nc + 1 + k] = dk * (ip @ (phz * (-1 / wk[k])) - ic @ ((phzz @ w) * (-1 / vk[k])))
            dwdl = wk[k] - self.wmin
            dP = phz * (-z / wk[k]); dR = (phzz * (-zz * wk[k] / vk[k] ** 2)) @ w
            g[K + 2 * nc + 1 + k] = dk * (ip @ dP - ic @ dR) * dwdl
        obj = -ll / n; g = -g / n
        mb = b.mean(); obj += 0.5 * mb * mb; g[K:K + nc + 1] += mb / (nc + 1)
        if pen > 0:
            sm = logsumexp(20 * b) / 20; ws = np.exp(20 * b - 20 * sm)
            viol = np.maximum(0, sm - LOG10 - b)
            obj += pen * np.sum(viol ** 2)
            gv = 2 * pen * viol
            g[K:K + nc + 1] += -gv + gv.sum() * ws
        return obj, g

    def fit(self, levels, cs, ws, aG=None, maxiter=3000):
        nc = len(cs)
        K = self.K
        x0 = np.concatenate([np.zeros(K) if aG is None else np.array(aG, float), np.log(levels), cs,
                             np.log(np.maximum(np.asarray(ws, float) - self.wmin, 1e-4))])
        lo, hi = self.tq
        bounds = [(None, None)] * (K + nc + 1) + [(lo, hi)] * nc + [(np.log(1e-4), np.log(4.0))] * nc
        # stage 1: G only, p fixed at its initial value
        xp = x0[K:].copy()

        def fG(a):
            o, gg = self.fobj(np.concatenate([a, xp]), nc)
            return o, gg[:K]
        r1 = minimize(fG, x0[:K], jac=True, method="L-BFGS-B", options=dict(maxiter=2000, ftol=1e-13, gtol=1e-9))
        x0[:K] = r1.x
        res = minimize(lambda x: self.fobj(x, nc), x0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=1e-14, gtol=1e-10))
        w, b, c, lw = self.unpack(res.x, nc)
        ll = -self.fobj(res.x, nc, pen=0.0)[0] * self.n
        a = res.x[:K] - res.x[:K].max()
        a = np.maximum(a, -30.0)
        return dict(ll=ll, mean=float(w @ self.theta), w=w, aG=a, levels=np.exp(b - b.max()), c=np.array(c),
                    wd=self.wmin + np.exp(lw), nit=res.nit)


def pvals(r, t):
    lev = r["levels"]; c = r["c"]; wd = r["wd"]
    p = np.full(np.shape(t), lev[0], dtype=float)
    for k in range(len(c)):
        p = p + (lev[k + 1] - lev[k]) * ndtr((t - c[k]) / wd[k])
    return p


def expected_fine(pr, r, edges):
    fe = np.concatenate([[-np.inf], edges, [np.inf]])
    h = edges[1] - edges[0]
    mids = np.concatenate([[edges[0] - h / 2], (edges[:-1] + edges[1:]) / 2, [edges[-1] + h / 2]])
    pm = pvals(r, mids)
    w = r["w"]
    num = np.empty((pr.M, len(fe) - 1))
    for m in range(pr.M):
        C = ndtr(fe[None, :] - pr.MU[m][:, None])  # K,J+1
        num[m] = (w @ np.diff(C, axis=1)) * pm
    cm = num.sum(1)
    ci = cm[pr.i0] * (1 - pr.fr) + cm[pr.i0 + 1] * pr.fr
    ic = np.bincount(pr.i0, weights=(1 - pr.fr) / ci, minlength=pr.M) + np.bincount(pr.i0 + 1, weights=pr.fr / ci, minlength=pr.M)
    return ic @ num


def proposals(pr, r, edges, O, mincount=40, ntop=2):
    E = expected_fine(pr, r, edges)
    E *= O.sum() / E.sum()
    cuts = np.sort(r["c"])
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


def insert_component(r, x, w0, ratio):
    cs = list(r["c"]); ws = list(r["wd"]); lev = list(r["levels"])
    pos = int(np.searchsorted(np.array(cs), x))
    newlev = lev[:pos + 1] + [l * ratio for l in lev[pos:]]
    cs.insert(pos, x); ws.insert(pos, w0)
    newlev = np.array(newlev); newlev = np.clip(newlev / newlev.max(), 0.1, 1)
    return newlev, np.array(cs), np.array(ws)


def run(y, s, maxc=4, thresh=0.0, verbose=False, width=0.05, log=None):
    pr = Problem(y, s)
    lo, hi = pr.tq
    edges = np.arange(np.floor(lo / width) * width, np.ceil(hi / width) * width + width / 2, width)
    O = np.bincount(np.searchsorted(edges, pr.t, side="right"), minlength=len(edges) + 1).astype(float)
    r = pr.fit([1.0], [], [])
    path = [dict(nc=0, ll=r["ll"], mean=r["mean"], r=r)]
    if verbose:
        print(f" nc=0 ll={r['ll']:.2f} mean={r['mean']:.4f}", flush=True)
    for nc in range(1, maxc + 1):
        props = proposals(pr, r, edges, O)
        best = None
        for stat, x, ratio in props:
            rc = float(np.clip(ratio, 0.2, 5.0))
            inits = [(0.03, rc), (0.6, rc), (0.6, float(np.clip(rc ** 2, 0.1, 10.0)))]
            for w0, ra in inits:
                lev, cs, ws = insert_component(r, x, w0, ra)
                r2 = pr.fit(lev, cs, ws, aG=r["aG"])
                if verbose:
                    print(f"   try x={x:.2f} w0={w0} ratio={ra:.2f} stat={stat:.1f} ll={r2['ll']:.2f} LR={2*(r2['ll']-r['ll']):.1f} mean={r2['mean']:.4f}", flush=True)
                if best is None or r2["ll"] > best["ll"]:
                    best = r2
        if best is None:
            break
        lr = 2 * (best["ll"] - r["ll"])
        if lr < thresh:
            break
        r = best
        path.append(dict(nc=nc, ll=r["ll"], mean=r["mean"], lr=lr, r=r))
        if verbose:
            print(f" nc={nc} ll={r['ll']:.2f} LR={lr:.1f} mean={r['mean']:.4f} lev={np.round(r['levels'],3)} c={np.round(r['c'],3)} w={np.round(r['wd'],3)}", flush=True)
    return path, pr
