"""Fast oracle prototype: chunk-parallel forward-backward, SQUAREM-accelerated EM, alpha-grid pruning."""
import numpy as np
import numba as nb
from scipy.optimize import minimize
from gen import F, stat_dist


@nb.njit(parallel=True, cache=False)
def estep(R, X, ag, lw, PW, b, g, e0, e1, pinit, keep, nch):
    N, T1 = R.shape; K = ag.shape[0]; J = lw.shape[0]
    p1 = np.empty((K, J, 2, 2))
    for k in range(K):
        for j in range(J):
            for x in range(2):
                for ap in range(2):
                    p1[k, j, x, ap] = 1.0 / (1.0 + np.exp(-(ag[k] + lw[j] + b * x + g * ap)))
    em = np.empty((2, 2)); em[0, 0] = 1 - e0; em[0, 1] = e0; em[1, 0] = e1; em[1, 1] = 1 - e1
    LL = np.zeros(nch); P0 = np.zeros((nch, K, J, 2)); N1 = np.zeros((nch, K, J, 2, 2)); N0 = np.zeros((nch, K, J, 2, 2))
    CW = np.zeros((nch, J, J)); CM = np.zeros((nch, 2, 2))
    for c in nb.prange(nch):
        fa = np.empty((K, T1, J, 2)); ba = np.empty((K, T1, J, 2)); ck = np.empty((K, T1)); lk = np.empty(K)
        tr = np.empty((J, 2, J, 2))
        for i in range(c, N, nch):
            for k in range(K):
                lk[k] = -1e300
                if not keep[k]:
                    continue
                tot = 0.0
                for j in range(J):
                    for a in range(2):
                        v = pinit[k, j, a] * em[a, R[i, 0]]; fa[k, 0, j, a] = v; tot += v
                if tot <= 0:
                    continue
                for j in range(J):
                    for a in range(2):
                        fa[k, 0, j, a] /= tot
                lsum = np.log(tot); ck[k, 0] = tot
                for t in range(1, T1):
                    x = X[i, t]; tot = 0.0
                    for j2 in range(J):
                        for a in range(2):
                            acc = 0.0
                            for j in range(J):
                                pw = PW[j, j2]
                                acc += pw * (fa[k, t - 1, j, 0] * (p1[k, j2, x, 0] if a == 1 else 1 - p1[k, j2, x, 0])
                                             + fa[k, t - 1, j, 1] * (p1[k, j2, x, 1] if a == 1 else 1 - p1[k, j2, x, 1]))
                            v = acc * em[a, R[i, t]]; fa[k, t, j2, a] = v; tot += v
                    for j2 in range(J):
                        for a in range(2):
                            fa[k, t, j2, a] /= tot
                    ck[k, t] = tot; lsum += np.log(tot)
                lk[k] = lsum
            m = lk.max(); z = 0.0
            for k in range(K):
                if lk[k] > -1e299:
                    z += np.exp(lk[k] - m)
            lli = m + np.log(z); LL[c] += lli
            for k in range(K):
                if lk[k] < -1e299:
                    continue
                wk = np.exp(lk[k] - lli)
                if wk < 1e-10:
                    continue
                for j in range(J):
                    for a in range(2):
                        ba[k, T1 - 1, j, a] = 1.0
                for t in range(T1 - 1, 0, -1):
                    x = X[i, t]; rt = R[i, t]; inv = 1.0 / ck[k, t]
                    for j in range(J):
                        for ap in range(2):
                            acc = 0.0
                            for j2 in range(J):
                                pw = PW[j, j2]
                                q1 = p1[k, j2, x, ap]
                                v1 = pw * q1 * em[1, rt] * ba[k, t, j2, 1] * inv
                                v0 = pw * (1 - q1) * em[0, rt] * ba[k, t, j2, 0] * inv
                                tr[j, ap, j2, 1] = v1; tr[j, ap, j2, 0] = v0
                                acc += v1 + v0
                            ba[k, t - 1, j, ap] = acc
                    for j in range(J):
                        for ap in range(2):
                            f = wk * fa[k, t - 1, j, ap]
                            if f == 0:
                                continue
                            for j2 in range(J):
                                q1 = f * tr[j, ap, j2, 1]; q0 = f * tr[j, ap, j2, 0]
                                CW[c, j, j2] += q1 + q0
                                N1[c, k, j2, x, ap] += q1; N0[c, k, j2, x, ap] += q0
                for t in range(T1):
                    rt = R[i, t]
                    for j in range(J):
                        for a in range(2):
                            q = wk * fa[k, t, j, a] * ba[k, t, j, a]
                            CM[c, a, rt] += q
                            if t == 0:
                                P0[c, k, j, a] += q
    return LL.sum(), P0.sum(0), N1.sum(0), N0.sum(0), CW.sum(0), CM.sum(0)


def mstep_logit(ag, lw, b, g, n1, n0, fit_w=True, fix_g=None):
    J = n1.shape[1]; xs = np.arange(2.0)

    def nll(th):
        w = th[:J] if fit_w else lw
        bb = th[J] if fit_w else th[0]
        gg = fix_g if fix_g is not None else th[-1]
        z = ag[:, None, None, None] + w[None, :, None, None] + bb * xs[None, None, :, None] + gg * xs[None, None, None, :]
        f = (n1 * np.logaddexp(0, -z) + n0 * np.logaddexp(0, z)).sum()
        r = n1 - (n1 + n0) * F(z)
        gr = [-r.sum(axis=(0, 2, 3))] if fit_w else []
        gr.append([-r[:, :, 1, :].sum()])
        if fix_g is None:
            gr.append([-r[:, :, :, 1].sum()])
        return f, np.concatenate(gr)
    th0 = np.r_[lw if fit_w else [], b, [] if fix_g is not None else g]
    th = minimize(nll, th0, jac=True, method="L-BFGS-B").x
    w = th[:J] if fit_w else lw
    bb = th[J] if fit_w else th[0]
    gg = fix_g if fix_g is not None else th[-1]
    return w, bb, gg


class Model:
    def __init__(self, R, X, J=6, misclass=True, ag=None, nch=8, fix_g=None):
        self.R, self.X, self.J, self.misclass, self.nch, self.fix_g = R, X, J, misclass, nch, fix_g
        self.ag = np.arange(-6.0, 7.01, 1.0) if ag is None else ag
        self.N = R.shape[0]

    # theta packing (unconstrained) -------------------------------------------------
    def pack(self, p):
        lw, b, g, e0, e1, PW, pin = p
        lg = lambda v: np.log(np.clip(v, 1e-300, None))
        return np.concatenate([lw, [b, g, np.log(e0 / (1 - e0)) if self.misclass else 0, np.log(e1 / (1 - e1)) if self.misclass else 0],
                               lg(PW).ravel(), lg(pin).ravel()])

    def unpack(self, th):
        J, K = self.J, len(self.ag); o = 0
        lw = th[o:o + J]; o += J
        b, g, l0, l1 = th[o:o + 4]; o += 4
        e0 = 1 / (1 + np.exp(-l0)) if self.misclass else 0.0
        e1 = 1 / (1 + np.exp(-l1)) if self.misclass else 0.0
        lp = th[o:o + J * J].reshape(J, J); o += J * J
        PW = np.exp(lp - lp.max(1, keepdims=True)); PW /= PW.sum(1, keepdims=True)
        li = th[o:]; pin = np.exp(li - li.max()); pin = (pin / pin.sum()).reshape(K, J, 2)
        return [lw, b, g, e0, e1, PW, pin]

    def em_step(self, p):
        lw, b, g, e0, e1, PW, pin = p
        keep = pin.sum(axis=(1, 2)) > 1e-8
        ll, post0, n1, n0, cW, cm = estep(self.R, self.X, self.ag, lw, PW, b, g, e0, e1, pin, keep, self.nch)
        pin = np.maximum(post0 / self.N, 0)
        pin[pin.sum(axis=(1, 2)) < 1e-8] = 0; pin /= pin.sum()
        if self.J > 1:
            PW = np.maximum(cW / cW.sum(1)[:, None], 1e-12); PW /= PW.sum(1, keepdims=True)
        if self.misclass:
            e0 = min(max(cm[0, 1] / cm[0].sum(), 1e-6), 0.3); e1 = min(max(cm[1, 0] / cm[1].sum(), 1e-6), 0.3)
        lw, b, g = mstep_logit(self.ag, lw, b, g, n1, n0, fit_w=self.J > 1, fix_g=self.fix_g)
        return ll, [lw, b, g, e0, e1, PW, pin]

    def fit(self, p0=None, maxit=300, tol=1e-4, verbose=False):
        J, K = self.J, len(self.ag)
        if p0 is None:
            lw = np.linspace(-1.5, 1.5, J) if J > 1 else np.zeros(1)
            PW = np.full((J, J), 0.08 / max(J - 1, 1)); np.fill_diagonal(PW, 0.92 if J > 1 else 1.0)
            g0 = 0.5 if self.fix_g is None else self.fix_g
            p0 = [lw, 0.5, g0, 0.02, 0.02, PW, np.full((K, J, 2), 1.0 / (K * J * 2))]
        p = p0; ll_old = -np.inf; nE = 0; it = 0
        while it < maxit:
            it += 1
            ll0, p1 = self.em_step(p); ll1, p2 = self.em_step(p1); nE += 2
            t0, t1, t2 = self.pack(p), self.pack(p1), self.pack(p2)
            r = t1 - t0; v = t2 - 2 * t1 + t0
            nv = np.linalg.norm(v)
            if nv > 0:
                a = -np.linalg.norm(r) / nv; a = min(a, -1.0)
                tp = t0 - 2 * a * r + a * a * v
                try:
                    llp, pp = self.em_step(self.unpack(tp)); nE += 1
                except Exception:
                    llp = -np.inf
                if np.isfinite(llp) and llp > ll1:
                    p = pp; llc = llp
                else:
                    p = p2; llc = ll1
            else:
                p = p2; llc = ll1
            if verbose:
                print(it, nE, round(llc, 3), round(p[2], 4), round(p[1], 4), round(p[3], 4), round(p[4], 4), flush=True)
            if abs(llc - ll_old) < tol * 10 and it > 5:
                break
            ll_old = llc
        self.p, self.ll, self.nE = p, llc, nE
        return self

    def summary(self):
        lw, b, g, e0, e1, PW, pin = self.p
        piW = stat_dist(PW) if self.J > 1 else np.ones(1)
        pa = pin.sum(axis=(1, 2)); s = self.ag[:, None] + lw[None, :]
        return dict(gamma=float(g), delta=float(pa @ (F(s + g) - F(s)) @ piW), beta=float(b), e0=float(e0), e1=float(e1),
                    ll=float(self.ll), nE=self.nE)
