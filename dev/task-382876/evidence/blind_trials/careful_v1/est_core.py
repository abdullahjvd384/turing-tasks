"""Core penalized-likelihood estimator of the incubation-period distribution.

Model: infection times s ~ g(s) on [0, T+1) (epidemic curve, log-spline), incubation
X ~ f on [0, 21] (log-spline, flexible), onset day o = floor(s + X), right truncation o <= T,
coarsening of s into exposure windows assumed ignorable (coarsened at random).

Likelihood (joint, not conditional on the window):
    l = sum_i log int_{W_i} g(s) P(floor(s+X) = o_i) ds - n log int g(s) P(s+X < T+1) ds
Time is discretised in cells of width 1/m days for both s and X (uniform within cell).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.interpolate import BSpline

XMAX = 21


def bspline_basis(x, lo, hi, nseg, deg=3):
    dx = (hi - lo) / nseg
    knots = lo + dx * np.arange(-deg, nseg + deg + 1)
    nb = len(knots) - deg - 1
    B = np.zeros((len(x), nb))
    for i in range(nb):
        c = np.zeros(nb); c[i] = 1.0
        B[:, i] = BSpline(knots, c, deg, extrapolate=False)(x)
    B[np.isnan(B)] = 0.0
    return B


def diff_pen(nb, order):
    D = np.eye(nb)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D.T @ D


class Model:
    def __init__(self, a, b, o, T, m=4, xmax=XMAX, gseg=None, fseg=None, fscale="log",
                 gorder=2, forder=3):
        self.T = int(T)
        self.m = m
        D = self.T + 1
        J = D * m
        K = xmax * m
        self.J, self.K, self.D = J, K, D
        h = 1.0 / m
        self.h = h
        # aggregate cases
        key = np.stack([a, b, o], 1)
        uk, cnt = np.unique(key, axis=0, return_counts=True)
        self.ua, self.ub, self.uo = uk[:, 0], uk[:, 1], uk[:, 2]
        self.cnt = cnt.astype(float)
        self.N = float(len(a))
        # A tensor: A[j,k,o] = P(onset day o | s-cell j, x-cell k)
        q = np.arange(J)[:, None] + np.arange(K)[None, :]
        A = np.zeros((J, K, D + 1))
        d1 = q // m
        bnd = ((q + 1) % m) == 0
        w1 = np.where(bnd, 0.5, 1.0)
        jj, kk = np.meshgrid(np.arange(J), np.arange(K), indexing="ij")
        d1c = np.minimum(d1, D)
        np.add.at(A, (jj, kk, d1c), w1)
        d2c = np.minimum(d1 + 1, D)
        np.add.at(A, (jj[bnd], kk[bnd], d2c[bnd]), 0.5)
        self.A = A[:, :, :D]  # onset days 0..T
        self.AT = self.A.sum(2)  # P(onset <= T | j,k)
        # bases
        smid = (np.arange(J) + 0.5) * h
        xmid = (np.arange(K) + 0.5) * h
        self.smid, self.xmid = smid, xmid
        if gseg is None:
            gseg = max(4, int(round(D / 3.0)))
        self.Bg = bspline_basis(smid, 0.0, D, gseg)
        self.Pg = diff_pen(self.Bg.shape[1], gorder)
        if fseg is None:
            fseg = 20
        if fscale == "log":
            u = np.log(xmid)
            self.Bf = bspline_basis(u, np.log(0.5 * h) - 1e-9, np.log(xmax) + 1e-9, fseg)
        elif fscale == "lin":
            self.Bf = bspline_basis(xmid, 0.0, xmax, fseg)
        else:  # log(x + c)
            cc = float(fscale)
            u = np.log(xmid + cc)
            self.Bf = bspline_basis(u, np.log(cc) - 1e-9, np.log(xmax + cc) + 1e-9, fseg)
        self.Pf = diff_pen(self.Bf.shape[1], forder)
        self.ng = self.Bg.shape[1]
        self.nf = self.Bf.shape[1]
        self.lo_idx = self.ua * m
        self.hi_idx = (self.ub + 1) * m

    # ------------------------------------------------------------------
    def unpack(self, par):
        th = par[: self.ng]
        ph = par[self.ng:]
        lg = self.Bg @ th
        lg = lg - lg.max()
        g = np.exp(lg)
        lf = self.Bf @ ph
        lf = lf - lf.max()
        p = np.exp(lf)
        p = p / p.sum()
        return g, p

    def core(self, th, p, grad=True):
        """log-likelihood (unpenalised) and gradients wrt theta (g spline) and p (cell masses)."""
        lg = self.Bg @ th
        g = np.exp(lg - lg.max())
        R = np.einsum("jko,k->jo", self.A, p)  # J x D
        gR = g[:, None] * R
        C = np.vstack([np.zeros((1, self.D)), np.cumsum(gR, 0)])
        L = C[self.hi_idx, self.uo] - C[self.lo_idx, self.uo]
        L = np.maximum(L, 1e-300)
        S = self.AT @ p  # J
        Z = g @ S
        ll = self.cnt @ np.log(L) - self.N * np.log(Z)
        if not grad:
            return ll
        wv = self.cnt / L
        Dd = np.zeros((self.J + 1, self.D))
        np.add.at(Dd, (self.lo_idx, self.uo), wv)
        np.add.at(Dd, (self.hi_idx, self.uo), -wv)
        G = np.cumsum(Dd, 0)[: self.J]  # J x D
        dg = (G * R).sum(1) - self.N * S / Z
        dth = self.Bg.T @ (dg * g)
        dp = np.einsum("jko,jo->k", self.A, G * g[:, None]) - self.N * (g @ self.AT) / Z
        return ll, dth, dp

    def pmass(self, ph):
        lf = self.Bf @ ph
        lf = lf - lf.max()
        e = np.exp(lf)
        return e / e.sum()

    def negll(self, par, lam_g, lam_f, grad=True):
        th = par[: self.ng]
        ph = par[self.ng:]
        p = self.pmass(ph)
        pen = 0.5 * lam_g * th @ self.Pg @ th + 0.5 * lam_f * ph @ self.Pf @ ph
        if not grad:
            return -self.core(th, p, False) + pen
        ll, dth, dp = self.core(th, p)
        dlf = p * (dp - p @ dp)
        grad_th = -dth + lam_g * self.Pg @ th
        grad_ph = -self.Bf.T @ dlf + lam_f * self.Pf @ ph
        return -ll + pen, np.concatenate([grad_th, grad_ph])

    def init_par(self, med0=5.0, shape0=4.0, r0=0.1):
        # least squares fit of bases to initial shapes (gamma-like incubation, exponential growth)
        lg0 = r0 * self.smid
        th0 = np.linalg.lstsq(self.Bg, lg0, rcond=None)[0]
        x = self.xmid
        sc = med0 / (shape0 - 1.0 / 3.0)
        lf0 = (shape0 - 1.0) * np.log(x) - x / sc
        lf0 = np.maximum(lf0, lf0.max() - 20.0)
        B = self.Bf
        A = B.T @ B + 1e-3 * self.Pf + 1e-8 * np.eye(self.nf)
        ph0 = np.linalg.solve(A, B.T @ lf0)
        return np.concatenate([th0, ph0])

    def _obj(self, par, lam_g, lam_f):
        v, gr = self.negll(par, lam_g, lam_f)
        ng = self.ng
        st = par[:ng].sum(); sp = par[ng:].sum()
        v += 0.5e-2 * (st ** 2 + sp ** 2)
        gr = gr.copy(); gr[:ng] += 1e-2 * st; gr[ng:] += 1e-2 * sp
        return v, gr

    def fit(self, lam_g, lam_f, par0=None, maxiter=3000):
        if par0 is None:
            par0 = self.init_par()
        f0 = self._obj(par0, lam_g, lam_f)[0]
        res = minimize(self._obj, par0, args=(lam_g, lam_f), jac=True, method="BFGS",
                       options={"maxiter": maxiter, "gtol": 1e-6})
        if not (np.isfinite(res.fun) and np.all(np.isfinite(res.x))) or res.fun > f0 - 1e-6 * abs(f0)                 or (res.status != 0 and np.abs(res.jac).max() > 1e-2):
            r2 = minimize(self._obj, par0, args=(lam_g, lam_f), jac=True, method="L-BFGS-B",
                          options={"maxiter": maxiter, "maxfun": 2 * maxiter, "ftol": 1e-14, "gtol": 1e-8})
            r3 = minimize(self._obj, r2.x, args=(lam_g, lam_f), jac=True, method="BFGS",
                          options={"maxiter": maxiter, "gtol": 1e-6})
            best = min([res, r2, r3], key=lambda r: r.fun if np.isfinite(r.fun) else np.inf)
            res = best
        return res

    def quantiles(self, p, qs=(0.5, 0.95)):
        cdf = np.concatenate([[0], np.cumsum(p)])
        xs = np.arange(self.K + 1) * self.h
        return [float(np.interp(q, cdf, xs)) for q in qs]


# ----------------------------------------------------------------------------
# parametric incubation families (truncated to [0, XMAX])
from scipy import stats as _st


def family_cdf(name, psi, x):
    if name == "gamma":
        mean, cv = np.exp(psi[0]), np.exp(psi[1])
        k = 1.0 / cv**2
        return _st.gamma.cdf(x, k, scale=mean / k)
    if name == "lognorm":
        return _st.lognorm.cdf(x, np.exp(psi[1]), scale=np.exp(psi[0]))
    if name == "weibull":
        return _st.weibull_min.cdf(x, np.exp(psi[1]), scale=np.exp(psi[0]))
    if name == "loglogis":
        return _st.fisk.cdf(x, np.exp(psi[1]), scale=np.exp(psi[0]))
    if name == "gengamma":
        return _st.gengamma.cdf(x, np.exp(psi[1]), np.exp(psi[2]), scale=np.exp(psi[0]))
    raise ValueError(name)


FAMILY_INIT = {
    "gamma": [np.log(5.0), np.log(0.5)],
    "lognorm": [np.log(5.0), np.log(0.5)],
    "weibull": [np.log(5.5), np.log(2.0)],
    "loglogis": [np.log(5.0), np.log(4.0)],
    "gengamma": [np.log(2.0), np.log(3.0), np.log(1.0)],
}


def family_p(M, name, psi):
    xe = np.arange(M.K + 1) * M.h
    c = family_cdf(name, psi, xe)
    p = np.diff(c)
    tot = c[-1] - c[0]
    p = np.maximum(p, 0) / max(tot, 1e-300)
    return np.maximum(p, 1e-300)


def fit_family(M, name, lam_g, th0=None, psi0=None):
    if th0 is None:
        th0 = M.init_par()[: M.ng]
    if psi0 is None:
        psi0 = np.array(FAMILY_INIT[name], float)
    ng = M.ng

    def obj(par):
        th, psi = par[:ng], par[ng:]
        p = family_p(M, name, psi)
        ll, dth, dp = M.core(th, p)
        st = th.sum()
        v = -ll + 0.5 * lam_g * th @ M.Pg @ th + 0.5e-2 * st**2
        gth = -dth + lam_g * M.Pg @ th + 1e-2 * st
        gpsi = np.zeros(len(psi))
        for i in range(len(psi)):
            e = np.zeros(len(psi)); e[i] = 1e-5
            dpi = (family_p(M, name, psi + e) - family_p(M, name, psi - e)) / 2e-5
            gpsi[i] = -dpi @ dp
        if not np.isfinite(v):
            return 1e300, np.zeros(len(par))
        return v, np.concatenate([gth, gpsi])

    res = minimize(obj, np.concatenate([th0, psi0]), jac=True, method="BFGS",
                   options={"maxiter": 2000, "gtol": 1e-6})
    th, psi = res.x[:ng], res.x[ng:]
    p = family_p(M, name, psi)
    ll = M.core(th, p, False)
    return dict(res=res, th=th, psi=psi, p=p, ll=ll, k=len(psi))


def num_hess(fun_grad, x, eps=1e-4):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n); e[i] = eps
        H[:, i] = (fun_grad(x + e) - fun_grad(x - e)) / (2 * eps)
    return 0.5 * (H + H.T)


def spline_edf(M, par, lam_g, lam_f):
    ng = M.ng
    H0 = num_hess(lambda x: M.negll(x, 0.0, 0.0)[1], par)
    P = np.zeros_like(H0)
    P[:ng, :ng] = lam_g * M.Pg
    P[ng:, ng:] = lam_f * M.Pf
    # pin the two unidentified constants
    pin = np.zeros_like(H0)
    pin[:ng, :ng] = 1e-2
    pin[ng:, ng:] = 1e-2
    Hp = H0 + P + pin
    try:
        F = np.linalg.solve(Hp, H0)
    except np.linalg.LinAlgError:
        F = np.linalg.pinv(Hp) @ H0
    edf_all = np.trace(F)
    edf_f = np.trace(F[ng:, ng:])
    return edf_all, edf_f, H0, Hp
