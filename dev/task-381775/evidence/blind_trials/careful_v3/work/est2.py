"""Prototype 2: NPMLE G on grid + step-function p(t) with data-selected steps (binary segmentation)."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, logsumexp


class Problem:
    def __init__(self, y, s, K=120, M=200, width=0.05, tlo=None, thi=None):
        y = np.asarray(y, float); s = np.asarray(s, float)
        self.y, self.s = y, s
        t = y / s; u = 1.0 / s
        self.t, self.u, self.n = t, u, len(y)
        # fine bins
        lo, hi = np.quantile(t, [0.002, 0.998]) if tlo is None else (tlo, thi)
        lo = np.floor(lo / width) * width; hi = np.ceil(hi / width) * width
        self.edges = np.round(np.arange(lo, hi + width / 2, width), 10)
        J = len(self.edges) + 1
        self.J = J
        self.bidx = np.searchsorted(self.edges, t, side="right")
        self.nj = np.bincount(self.bidx, minlength=J).astype(float)
        theta = np.linspace(y.min() - 0.1, y.max() + 0.1, K)
        self.theta, self.K = theta, K
        Z = t[:, None] - theta[None, :] * u[:, None]
        self.L = np.exp(-0.5 * Z * Z)
        ug = np.linspace(u.min(), u.max(), M)
        pos = (u - ug[0]) / (ug[1] - ug[0])
        i0 = np.clip(np.floor(pos).astype(int), 0, M - 2)
        self.i0, self.fr, self.M = i0, pos - i0, M
        fe = np.concatenate([[-np.inf], self.edges, [np.inf]])
        mu = ug[:, None] * theta[None, :]
        C = ndtr(fe[None, None, :] - mu[:, :, None])
        self.P2 = np.diff(C, axis=2).reshape(M * K, J)

    def seg_matrix(self, cuts):
        """cuts: sorted list of fine-edge indices (into self.edges) where p may jump. returns segment id per fine bin"""
        seg = np.zeros(self.J, int)
        for c in cuts:
            seg[c + 1:] += 1
        return seg

    def fit(self, cuts, x0=None, maxiter=5000, pen=0.0, ratio=10.0):
        K, J, M, n = self.K, self.J, self.M, self.n
        seg = self.seg_matrix(cuts)
        q = seg.max() + 1
        nseg = np.bincount(seg, weights=self.nj, minlength=q)
        L, P2, i0, fr = self.L, self.P2, self.i0, self.fr

        def f(x):
            a = x[:K]; beta = x[K:]
            w = np.exp(a - logsumexp(a))
            b = beta[seg]; pi = np.exp(b)
            Lw = L @ w
            Q = (P2 @ pi).reshape(M, K)
            cm = Q @ w
            ci = cm[i0] * (1 - fr) + cm[i0 + 1] * fr
            ll = nseg @ beta + np.sum(np.log(Lw)) - np.sum(np.log(ci))
            D = np.bincount(i0, weights=(1 - fr) / ci, minlength=M) + np.bincount(i0 + 1, weights=fr / ci, minlength=M)
            gw = (L / Lw[:, None]).sum(0) - D @ Q
            ga = w * (gw - w @ gw)
            Wm = (D[:, None] * w[None, :]).reshape(M * K)
            Ej = pi * (Wm @ P2)
            gbeta = nseg - np.bincount(seg, weights=Ej, minlength=q)
            obj = -ll / n; g = -np.concatenate([ga, gbeta]) / n
            mb = beta.mean(); obj += 0.5 * mb * mb; g[K:] += mb / q
            if pen > 0:
                sm = logsumexp(20 * beta) / 20; ws = np.exp(20 * beta - 20 * sm)
                viol = np.maximum(0, sm - np.log(ratio) - beta)
                obj += pen * np.sum(viol ** 2)
                gv = 2 * pen * viol
                g[K:] += -gv + gv.sum() * ws
            return obj, g

        if x0 is None:
            x0 = np.zeros(K + q)
        res = minimize(f, x0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, maxfun=maxiter * 2, ftol=1e-14, gtol=1e-10))
        x = res.x
        a = x[:K]; beta = x[K:]
        w = np.exp(a - logsumexp(a))
        # final quantities
        pi = np.exp(beta[seg])
        Lw = L @ w
        Q = (P2 @ pi).reshape(M, K)
        cm = Q @ w
        ci = cm[i0] * (1 - fr) + cm[i0 + 1] * fr
        ll = nseg @ beta + np.sum(np.log(Lw)) - np.sum(np.log(ci))
        D = np.bincount(i0, weights=(1 - fr) / ci, minlength=M) + np.bincount(i0 + 1, weights=fr / ci, minlength=M)
        Wm = (D[:, None] * w[None, :]).reshape(M * K)
        Ej = pi * (Wm @ P2)
        return dict(ll=ll, w=w, beta=beta, seg=seg, Ej=Ej, mean=float(w @ self.theta), x=x, nit=res.nit, cuts=list(cuts))

    def best_split(self, fitr, mincount=30):
        """CUSUM score for splitting each segment at a fine edge."""
        O = self.nj; E = fitr["Ej"]; seg = fitr["seg"]
        best = (0.0, None)
        for g in range(seg.max() + 1):
            idx = np.where(seg == g)[0]
            if len(idx) < 2:
                continue
            o = np.cumsum(O[idx])[:-1]; e = np.cumsum(E[idx])[:-1]
            Ot = O[idx].sum(); Et = E[idx].sum()
            ok = (o >= mincount) & (Ot - o >= mincount)
            if not ok.any():
                continue
            # binomial-like variance of split counts
            frac = e / Et
            var = Ot * frac * (1 - frac)
            stat = np.where(ok, (o - Ot * frac) ** 2 / np.maximum(var, 1e-9), 0)
            j = np.argmax(stat)
            if stat[j] > best[0]:
                best = (stat[j], idx[j])  # cut after fine bin idx[j] -> edge index idx[j]
        return best


def estimate(y, s, thresh=20.0, maxsteps=10, verbose=False, **kw):
    pr = Problem(y, s, **kw)
    cuts = []
    r = pr.fit(cuts)
    hist = [(list(cuts), r["ll"], r["mean"])]
    for it in range(maxsteps):
        stat, j = pr.best_split(r)
        if j is None:
            break
        newcuts = sorted(cuts + [j])
        # warm start: insert beta
        seg_old = r["seg"]
        beta_new = np.empty(len(newcuts) + 1)
        seg_new = pr.seg_matrix(newcuts)
        for g in range(len(beta_new)):
            beta_new[g] = r["beta"][seg_old[np.where(seg_new == g)[0][0]]]
        x0 = np.concatenate([r["x"][:pr.K], beta_new])
        r2 = pr.fit(newcuts, x0=x0)
        lr = 2 * (r2["ll"] - r["ll"])
        if verbose:
            print(f"  try cut at {pr.edges[j]:.2f} score {stat:.1f} LR {lr:.1f} mean {r2['mean']:.4f}")
        if lr < thresh:
            break
        cuts, r = newcuts, r2
        hist.append((list(cuts), r["ll"], r["mean"]))
    r["edges_used"] = [pr.edges[c] for c in cuts]
    r["hist"] = hist
    r["pr"] = pr
    return r
