"""Incubation-period estimator for exported cases (conditional likelihood given each stay).

Model: infection hazard on day d of a stay = lambda(t) * r(i, j); onset day = floor(t + X).
Likelihood of each onset conditional on the stay and on onset <= T.
lambda: smooth (penalized 2nd differences of log lambda); r: arrival/departure-day effects
(selected by likelihood); X: generalized gamma / GB2 (AIC) averaged with a penalized log-spline."""
import json, os
import numpy as np
from scipy import special, optimize
import numba
from scipy import linalg

MAXINC = 21.0
NLAG = 22  # lags m = onset day - infection day = 0..21


def load(dir_):
    import pandas as pd
    df = pd.read_csv(os.path.join(dir_, 'cases.csv'))
    with open(os.path.join(dir_, 'study.json')) as f:
        st = json.load(f)
    return (df['arrival'].to_numpy(np.int64), df['departure'].to_numpy(np.int64),
            df['onset'].to_numpy(np.int64), int(st['study_end_day']), int(st['last_departure_day']))


# ---------------------------------------------------------------- incubation models (bin probabilities)
class GG:
    """Generalized gamma (Prentice parametrization), truncated to [0, 21]. theta = (mu, log sigma, Q)."""
    npar = 3

    def __init__(self, xmid):
        self.x = xmid
        self.lx = np.log(xmid)

    def logf(self, th):
        mu, ls, Q = th
        w = (self.lx - mu) / np.exp(ls)
        if abs(Q) < 1e-3:
            return -0.5 * w * w - ls - self.lx
        k = 1.0 / (Q * Q)
        qw = np.clip(Q * w, -700, 700)
        return np.log(abs(Q)) - ls - self.lx - special.gammaln(k) + k * np.log(k) + k * (qw - np.exp(qw))

    def probs(self, th):
        lf = self.logf(th)
        z = np.exp(lf - lf.max())
        return z / z.sum()

    def vjp(self, th, gp):
        p = self.probs(th)
        gl = p * (gp - gp @ p)
        g = np.zeros(3)
        for k in range(3):
            h = 1e-5
            tp = np.array(th, float); tp[k] += h
            tm = np.array(th, float); tm[k] -= h
            g[k] = gl @ ((self.logf(tp) - self.logf(tm)) / (2 * h))
        return g

    def init(self):
        return np.array([np.log(5.0), np.log(0.4), 0.3])

    def penalty(self, th):
        g = np.zeros(3)
        g[2] = th[2] / 9.0
        return 0.5 * th[2] ** 2 / 9.0, g

    def bounds(self):
        return [(np.log(0.3), np.log(25.0)), (np.log(0.02), np.log(3.0)), (-3.0, 3.0)]


class Spline:
    """Free log bin probabilities with a difference penalty."""

    def __init__(self, xmid, order=3, lam=1.0):
        self.x = xmid
        self.nb = xmid.size
        self.npar = self.nb
        Dm = np.eye(self.nb)
        for _ in range(order):
            Dm = np.diff(Dm, axis=0)
        self.Dm = Dm
        self.DtD = Dm.T @ Dm
        self.lam = lam

    def probs(self, c):
        z = np.exp(c - c.max())
        return z / z.sum()

    def vjp(self, c, gp):
        p = self.probs(c)
        return p * (gp - gp @ p)

    def init(self, med=5.0, s=0.45):
        return -0.5 * ((np.log(self.x) - np.log(med)) / s) ** 2 - np.log(self.x)

    def penalty(self, c):
        r = self.Dm @ c
        return 0.5 * self.lam * (r @ r), self.lam * (self.DtD @ c)

    def bounds(self):
        return [(-60, 60)] * self.nb


def quantiles_from_p(p, K, probs=(0.5, 0.95)):
    edges = np.arange(p.size + 1) / K
    C = np.concatenate([[0], np.cumsum(p)])
    return [float(np.interp(pp, C, edges)) for pp in probs]


@numba.njit(cache=False)
def _core(lam, lr, q, QT, ga, gL, go, ng, ha, hL, nh, ridx, nr):
    ND, NL = q.shape
    g_lam = np.zeros(ND)
    g_lr = np.zeros(nr)
    Gq = np.zeros((ND, NL))
    GQT = np.zeros(ND)
    ll = 0.0
    w = np.zeros(64)
    for g in range(ga.shape[0]):
        a = ga[g]; L = gL[g]; o = go[g]
        num = 0.0
        for i in range(L):
            d = a + i
            m = o - d
            if m < 0 or m >= NL:
                w[i] = 0.0
                continue
            wi = np.exp(lam[d] + lr[ridx[i, L - 1 - i]])
            w[i] = wi
            num += wi * q[d, m]
        if num < 1e-300:
            num = 1e-300
        ll += ng[g] * np.log(num)
        c = ng[g] / num
        for i in range(L):
            if w[i] == 0.0:
                continue
            d = a + i
            m = o - d
            A = c * w[i] * q[d, m]
            g_lam[d] += A
            g_lr[ridx[i, L - 1 - i]] += A
            Gq[d, m] += c * w[i]
    for h in range(ha.shape[0]):
        a = ha[h]; L = hL[h]
        den = 0.0
        for i in range(L):
            d = a + i
            wi = np.exp(lam[d] + lr[ridx[i, L - 1 - i]])
            w[i] = wi
            den += wi * QT[d]
        if den < 1e-300:
            den = 1e-300
        ll -= nh[h] * np.log(den)
        c = nh[h] / den
        for i in range(L):
            d = a + i
            B = c * w[i] * QT[d]
            g_lam[d] -= B
            g_lr[ridx[i, L - 1 - i]] -= B
            GQT[d] -= c * w[i]
    return ll, g_lam, g_lr, Gq, GQT



class GB2:
    """log X = mu + sigma * logit(Beta(p, q)) (generalized beta of the 2nd kind / log-F), truncated to [0, 21].
    theta = (mean of log X, log sd of log X, log p, log q)."""
    npar = 4

    def __init__(self, xmid):
        self.x = xmid
        self.lx = np.log(xmid)

    def logf(self, th):
        m, ls, lp, lq = th
        p, q = np.exp(lp), np.exp(lq)
        sig = np.exp(ls) / np.sqrt(special.polygamma(1, p) + special.polygamma(1, q))
        mu = m - sig * (special.digamma(p) - special.digamma(q))
        z = (self.lx - mu) / sig
        return p * z - (p + q) * np.logaddexp(0, z) - special.betaln(p, q) - np.log(sig) - self.lx

    def probs(self, th):
        lf = self.logf(th)
        z = np.exp(lf - lf.max())
        return z / z.sum()

    def vjp(self, th, gp):
        p = self.probs(th)
        gl = p * (gp - gp @ p)
        g = np.zeros(4)
        for k in range(4):
            h = 1e-5
            tp = np.array(th, float); tp[k] += h
            tm = np.array(th, float); tm[k] -= h
            g[k] = gl @ ((self.logf(tp) - self.logf(tm)) / (2 * h))
        return g

    def init(self):
        return np.array([np.log(5.0), np.log(0.4), np.log(3.0), np.log(3.0)])

    def penalty(self, th):
        # weak prior on log p, log q towards log 3
        c = np.log(3.0); s2 = 3.0 ** 2
        g = np.zeros(4)
        g[2] = (th[2] - c) / s2; g[3] = (th[3] - c) / s2
        return 0.5 * ((th[2] - c) ** 2 + (th[3] - c) ** 2) / s2, g

    def bounds(self):
        return [(np.log(0.3), np.log(25.0)), (np.log(0.02), np.log(3.0)), (np.log(0.05), np.log(500.0)), (np.log(0.05), np.log(500.0))]


def diffmat(n, k):
    D = np.eye(n)
    for _ in range(k):
        D = np.diff(D, axis=0)
    return D


class Model:
    def __init__(self, a, b, o, T, TB, K=8, inc='gg', rmode='additive',
                 sig_lam2=0.03, sig_u1=1.0, sig_u2=None, sig_e0=0.3, sig_e1=None, sig_e2=None,
                 spline_lam=1.0, spline_order=3, ridge=1e-4, Zfun=None, sig_c=3.0):
        self.T, self.TB, self.K = T, TB, K
        self.tau = (np.arange(K) + 0.5) / K
        self.ND = TB + 1
        L = b - a + 1
        LM = self.LMAX = int(max(21, L.max()))
        key = np.stack([a, b, o], 1)
        ukey, cnt = np.unique(key, axis=0, return_counts=True)
        self.n_g = cnt.astype(float)
        self.ga = ukey[:, 0].astype(np.int64)
        self.gL = (ukey[:, 1] - ukey[:, 0] + 1).astype(np.int64)
        self.go = ukey[:, 2].astype(np.int64)
        skey, scnt = np.unique(np.stack([a, b], 1), axis=0, return_counts=True)
        self.n_h = scnt.astype(float)
        self.ha = skey[:, 0].astype(np.int64)
        self.hL = (skey[:, 1] - skey[:, 0] + 1).astype(np.int64)
        self.ridx = -np.ones((LM, LM), np.int64)
        ri, rj = [], []
        for i in range(LM):
            for j in range(LM - i):
                self.ridx[i, j] = len(ri); ri.append(i); rj.append(j)
        self.ri, self.rj = np.array(ri), np.array(rj)
        self.nr = len(ri)
        self.nb = int(round(MAXINC * K))
        xmid = (np.arange(self.nb) + 0.5) / K
        self.inc = GG(xmid) if inc == 'gg' else (GB2(xmid) if inc == 'gb2' else Spline(xmid, spline_order, spline_lam))
        self.inc_kind = inc
        self.rmode = rmode
        nuv = LM if rmode in ('additive', 'uv') else 0
        use_table = rmode in ('additive', 'table', 'edges_table')
        self.Z = None
        E = np.stack([self.ri == 0, self.rj == 0], 1).astype(float)
        if rmode == 'design':
            Zd = np.asarray(Zfun(self.ri, self.rj), float).reshape(self.nr, -1)
        elif rmode in ('edges', 'edges_table'):
            Zd = E
        elif rmode.startswith('edges') and rmode[5:].isdigit():
            nk = int(rmode[5:])
            Zd = np.stack([self.ri == k for k in range(nk)] + [self.rj == k for k in range(nk)], 1).astype(float)
        else:
            Zd = np.zeros((self.nr, 0))
        nd = Zd.shape[1]
        if use_table:
            self.Z = np.hstack([Zd, np.eye(self.nr)])
        else:
            self.Z = Zd
        ne = self.Z.shape[1]
        self.sizes = [self.ND, nuv, nuv, ne, self.inc.npar]
        self.offs = np.cumsum([0] + self.sizes)
        n = np.arange(NLAG + 1)[None, :]
        s = np.arange(K)[:, None]
        self.kk = n * K - s - 1
        self.trunc = (np.arange(NLAG)[None, :] <= (T - np.arange(self.ND))[:, None]).astype(float)
        # ---- prior precision blocks
        blocks = []
        D2 = diffmat(self.ND, 2)
        blocks.append(D2.T @ D2 / sig_lam2 ** 2 + ridge * np.eye(self.ND))
        for _ in range(2):
            if nuv:
                Q = ridge * np.eye(nuv)
                if sig_u1:
                    D1 = diffmat(nuv, 1); Q += D1.T @ D1 / sig_u1 ** 2
                if sig_u2:
                    D2u = diffmat(nuv, 2); Q += D2u.T @ D2u / sig_u2 ** 2
                blocks.append(Q)
            else:
                blocks.append(np.zeros((0, 0)))
        if nd:
            blocks.append(np.eye(nd) / sig_c ** 2)
        if use_table:
            ne = self.nr
            Q = (ridge if not sig_e0 else 1.0 / sig_e0 ** 2) * np.eye(ne)
            rows1, rows2 = [], []
            for i in range(LM):
                for j in range(LM - i):
                    # along i (fixed j)
                    if i + 1 + j <= LM - 1:
                        rows1.append((self.ridx[i, j], self.ridx[i + 1, j]))
                    if i + 2 + j <= LM - 1:
                        rows2.append((self.ridx[i, j], self.ridx[i + 1, j], self.ridx[i + 2, j]))
                    if i + j + 1 <= LM - 1:
                        rows1.append((self.ridx[i, j], self.ridx[i, j + 1]))
                    if i + j + 2 <= LM - 1:
                        rows2.append((self.ridx[i, j], self.ridx[i, j + 1], self.ridx[i, j + 2]))
            if sig_e1:
                Dm = np.zeros((len(rows1), ne))
                for r, (p0, p1) in enumerate(rows1):
                    Dm[r, p0] = -1; Dm[r, p1] = 1
                Q += Dm.T @ Dm / sig_e1 ** 2
            if sig_e2:
                Dm = np.zeros((len(rows2), ne))
                for r, (p0, p1, p2) in enumerate(rows2):
                    Dm[r, p0] = 1; Dm[r, p1] = -2; Dm[r, p2] = 1
                Q += Dm.T @ Dm / sig_e2 ** 2
            blocks.append(Q)
        Qx = linalg.block_diag(*blocks)
        Lc = np.linalg.cholesky(Qx)
        Aw = linalg.solve_triangular(Lc.T, np.eye(Qx.shape[0]), lower=False)  # x = Aw y
        self.nw = Qx.shape[0]
        self.Aw = Aw

    def split(self, x):
        o = self.offs
        return [x[o[k]:o[k + 1]] for k in range(5)]

    def Fgrid(self, p):
        C = np.concatenate([[0.0], np.cumsum(p)])
        kc = np.clip(self.kk, 0, self.nb - 1)
        val = C[kc] + 0.5 * p[kc]
        val = np.where(self.kk >= self.nb, 1.0, val)
        return np.where(self.kk >= 0, val, 0.0)

    def Fgrid_vjp(self, GF):
        ok = (self.kk >= 0) & (self.kk < self.nb)
        k = self.kk[ok]; gf = GF[ok]
        gp = 0.5 * np.bincount(k, gf, self.nb)
        gC = np.bincount(k, gf, self.nb)
        gp += np.concatenate([np.cumsum(gC[::-1])[::-1][1:], [0.0]])
        return gp

    def omega(self, lam):
        rho = np.gradient(lam)
        e = np.exp(rho[:, None] * self.tau[None, :])
        return e / e.sum(1, keepdims=True)

    def logr(self, x):
        lam, u, v, e, th = self.split(x)
        lr = np.zeros(self.nr)
        if u.size:
            lr = lr + u[self.ri] + v[self.rj]
        if e.size:
            lr = lr + self.Z @ e
        return lr

    def negll(self, x):
        """negative log-likelihood and its gradient wrt x (no priors on lam/r)."""
        lam, u, v, e, th = self.split(x)
        lr = self.logr(x)
        p = self.inc.probs(th)
        Fg = self.Fgrid(p)
        P = np.diff(Fg, axis=1)
        om = self.omega(lam)
        q = om @ P
        QT = (q * self.trunc).sum(1)
        ll, g_lam, g_lr, Gq, GQT = _core(lam, lr, q, QT, self.ga, self.gL, self.go, self.n_g,
                                         self.ha, self.hL, self.n_h, self.ridx, self.nr)
        Gq = Gq + GQT[:, None] * self.trunc
        GP = om.T @ Gq
        Gom = Gq @ P.T
        Grho = (om * (Gom - (Gom * om).sum(1, keepdims=True))) @ self.tau
        g_lam = g_lam.copy()
        g_lam[1] += Grho[0]; g_lam[0] -= Grho[0]
        g_lam[-1] += Grho[-1]; g_lam[-2] -= Grho[-1]
        g_lam[2:] += 0.5 * Grho[1:-1]; g_lam[:-2] -= 0.5 * Grho[1:-1]
        GF = np.zeros_like(Fg)
        GF[:, 1:] += GP
        GF[:, :-1] -= GP
        g_th = self.inc.vjp(th, self.Fgrid_vjp(GF))
        parts = [g_lam]
        if u.size:
            parts += [np.bincount(self.ri, g_lr, u.size), np.bincount(self.rj, g_lr, v.size)]
        if e.size:
            parts.append(self.Z.T @ g_lr)
        parts.append(g_th)
        return -ll, -np.concatenate(parts)

    def fobj(self, z):
        y = z[:self.nw]; th = z[self.nw:]
        x = np.concatenate([self.Aw @ y, th])
        f, g = self.negll(x)
        ip, ig = self.inc.penalty(th)
        gy = self.Aw.T @ g[:self.nw] + y
        return f + 0.5 * (y @ y) + ip, np.concatenate([gy, g[self.nw:] + ig])

    def x0(self):
        lam = 0.1 * np.arange(self.ND)
        lam -= lam.mean()
        return np.concatenate([lam, np.zeros(self.offs[4] - self.ND), self.inc.init()])

    def fit(self, x=None, maxiter=5000, gtol=1e-5):
        if x is None:
            x = self.x0()
        y0 = np.linalg.lstsq(self.Aw, x[:self.nw], rcond=None)[0]
        z0 = np.concatenate([y0, x[self.nw:]])
        bnds = [(None, None)] * self.nw + self.inc.bounds()
        res = optimize.minimize(self.fobj, z0, jac=True, method='L-BFGS-B', bounds=bnds,
                                options=dict(maxiter=maxiter, maxcor=50, ftol=1e-13, gtol=gtol))
        self.res = res
        z = res.x
        return np.concatenate([self.Aw @ z[:self.nw], z[self.nw:]])

    def probs(self, x):
        return self.inc.probs(self.split(x)[4])

    def quantiles(self, x):
        return quantiles_from_p(self.probs(x), self.K)

