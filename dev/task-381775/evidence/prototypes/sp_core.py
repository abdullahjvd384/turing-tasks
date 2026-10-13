"""Kill-test prototype for slot #381775 (mean true effect under selective publication).

Generator, two likelihood engines and every method named in docs/task-381775/PROJECT_LOG.md §2.2.
Prototype code: evidence for the kill test, not the task's reference solution.

Model: latent study with theta ~ G independent of s, y ~ N(theta, s^2), published with
probability p(t), t = y / s. Likelihood of a published study given its s:
    p(t) * m(y | s) / Z(s),   m = G convolved with N(0, s^2),   Z(s) = E[p(T) | s].
"""
import time

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import chi2, norm
from scipy.stats import t as student_t

SQ2PI = np.sqrt(2.0 * np.pi)
LB_LO, LB_HI = np.log(0.08), np.log(12.5)   # stated bound on p (min >= 0.1 max), with slack


def phi(x):
    return np.exp(-0.5 * x * x) / SQ2PI


# --------------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------------

P_FORMS = {
    "conv_steps": ("steps", [-1.96, 0.0, 1.96], [0.30, 0.15, 0.35, 1.0]),
    "odd_step": ("steps", [0.0, 1.3], [0.10, 0.40, 1.0]),
    "ramp": ("ramps", 0.1, [(0.9, 2.2, 1.0, +1)]),
    "asym_tails": ("ramps", 0.2, [(0.8, 1.8, 0.5, +1), (0.3, -2.2, 0.5, -1)]),
    "null_fav": ("steps", [-1.96, 1.96], [0.5, 1.0, 0.35]),
    "none": ("flat",),
    # smooth rises that are not probit ramps (family-robustness check F1)
    "ramp_pwl": ("pwl", 0.1, 1.0, 0.5, 4.0),
    "ramp_cloglog": ("cloglog", 0.1, 0.9, 2.6, 0.9),
}

TYPES = {
    1: dict(G=("gamma", 2.0, 0.20, 0.25, +1), p="conv_steps"),
    2: dict(G=("gamma", 2.0, 0.28, 0.30, -1), p="odd_step"),
    3: dict(G=("normal", 0.12, 0.22), p="ramp"),
    4: dict(G=("mix", [(0.7, 0.10, 0.14), (0.3, 0.55, 0.18)]), p="asym_tails"),
    5: dict(G=("normal", 0.30, 0.30), p="null_fav"),
    6: dict(G=("gamma", 3.0, 0.25, 0.28, +1), p="none"),
}


def p_eval(form, t):
    """Publication probability of a form (a P_FORMS key or a spec tuple) at t."""
    spec = P_FORMS[form] if isinstance(form, str) else form
    t = np.asarray(t, float)
    if spec[0] == "flat":
        return np.ones_like(t)
    if spec[0] == "steps":
        return np.asarray(spec[2])[np.searchsorted(np.asarray(spec[1]), t, side="right")]
    if spec[0] == "pwl":                       # linear from (t0, lo) to (t1, hi), flat outside
        lo, hi, t0, t1 = spec[1:]
        return lo + (hi - lo) * np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    if spec[0] == "cloglog":                   # asymmetric rise: base + h (1 - exp(-exp((t - m) / w)))
        base, h, m, w = spec[1:]
        return base + h * (-np.expm1(-np.exp(np.clip((t - m) / w, -50.0, 5.0))))
    out = np.full_like(t, spec[1])
    for h, m, w, d in spec[2]:                 # d > 0: rises through m; d < 0: falls through m
        out = out + h * ndtr((t - m) / w if d > 0 else (m - t) / w)
    return out


def g_mean(g):
    if g[0] in ("gamma", "normal"):
        return g[2] if g[0] == "gamma" else g[1]
    return float(sum(w * m for w, m, _ in g[1]))


def g_draw(g, n, rng):
    if g[0] == "normal":
        return rng.normal(g[1], g[2], n)
    if g[0] == "gamma":
        k, mean, sd, sign = g[1], g[2], g[3], g[4]
        b = sd / np.sqrt(k)
        x = rng.gamma(k, b, n)
        return mean - k * b + x if sign > 0 else mean + k * b - x
    comp = rng.choice(len(g[1]), size=n, p=[c[0] for c in g[1]])
    mu = np.array([c[1] for c in g[1]])[comp]
    sd = np.array([c[2] for c in g[1]])[comp]
    return rng.normal(mu, sd)


def generate(g, pform, seed, K=6000, s_lo=0.05, s_hi=0.5):
    """K published studies. Returns y, s, truth (analytic mean of G), share published."""
    rng = np.random.default_rng(seed)
    ys, ss, n_lat, n_pub = [], [], 0, 0
    while n_pub < K:
        n = 4 * K
        s = np.exp(rng.uniform(np.log(s_lo), np.log(s_hi), n))
        th = g_draw(g, n, rng)
        y = th + s * rng.standard_normal(n)
        keep = rng.random(n) < p_eval(pform, y / s)
        need = K - n_pub
        idx = np.flatnonzero(keep)
        if len(idx) > need:
            last = idx[need - 1]
            n_lat += last + 1
            idx = idx[:need]
        else:
            n_lat += n
        ys.append(y[idx]); ss.append(s[idx]); n_pub += len(idx)
    return np.concatenate(ys), np.concatenate(ss), g_mean(g), K / n_lat


def gen_type(type_id, rep, K=6000, s_lo=0.05, s_hi=0.5, base=381775000):
    spec = TYPES[type_id]
    return generate(spec["G"], spec["p"], base + 1000 * type_id + rep, K, s_lo, s_hi)


# --------------------------------------------------------------------------------------------
# Crude estimators
# --------------------------------------------------------------------------------------------

def re_dl(y, s):
    w = 1.0 / s**2
    mu_fe = np.sum(w * y) / np.sum(w)
    q = np.sum(w * (y - mu_fe) ** 2)
    c = np.sum(w) - np.sum(w**2) / np.sum(w)
    tau2 = max(0.0, (q - (len(y) - 1)) / c)
    ws = 1.0 / (s**2 + tau2)
    return float(np.sum(ws * y) / np.sum(ws))


def _wls(y, x, w):
    X = np.column_stack([np.ones_like(x), x])
    XtW = X.T * w
    beta = np.linalg.solve(XtW @ X, XtW @ y)
    res = y - X @ beta
    sig2 = np.sum(w * res**2) / (len(y) - 2)
    cov = sig2 * np.linalg.inv(XtW @ X)
    return beta, np.sqrt(np.diag(cov))


def pet_peese(y, s):
    w = 1.0 / s**2
    b, se = _wls(y, s, w)
    if student_t.sf(b[0] / se[0], len(y) - 2) < 0.05:      # PET rejects a zero effect
        b2, _ = _wls(y, s**2, w)
        return float(b2[0])
    return float(b[0])


def top10(y, s):
    k = max(1, int(round(0.1 * len(y))))
    return float(np.mean(y[np.argsort(s)[:k]]))


# --------------------------------------------------------------------------------------------
# Engine 1: G = mixture of C normals, p = levels joined by R probit ramps (closed form)
#   p(t) = L_0 + sum_r (L_r - L_{r-1}) Phi((t - m_r) / w_r),  L_R = 1
# --------------------------------------------------------------------------------------------

def _interp_matrix(s, n_nodes, s_range=None):
    """Nodes equally spaced in log s and the cubic Lagrange operator from nodes to studies."""
    lo, hi = (s.min(), s.max()) if s_range is None else s_range
    ln = np.linspace(np.log(lo) - 1e-9, np.log(hi) + 1e-9, n_nodes)
    h = ln[1] - ln[0]
    xq = (np.log(s) - ln[0]) / h
    k = np.clip(np.floor(xq).astype(int), 1, n_nodes - 3)
    uu = xq - k
    wts = np.stack([-uu * (uu - 1) * (uu - 2) / 6, (uu + 1) * (uu - 1) * (uu - 2) / 2,
                    -(uu + 1) * uu * (uu - 2) / 2, (uu + 1) * uu * (uu - 1) / 6], axis=1)
    rows = np.repeat(np.arange(len(s)), 4)
    cols = (k[:, None] + np.arange(-1, 3)[None, :]).ravel()
    return np.exp(ln), sparse.csr_matrix((wts.ravel(), (rows, cols)), shape=(len(s), n_nodes))


class E1:
    """The normaliser Z(s) is smooth in s: it is computed on nodes and interpolated (cubic)."""

    def __init__(self, y, s, n_nodes=96):
        self.y = np.asarray(y, float); self.s = np.asarray(s, float)
        self.t = self.y / self.s; self.K = len(self.y)
        self.sn, self.W = _interp_matrix(self.s, n_nodes)
        self.WT = self.W.T.tocsr()

    @staticmethod
    def split(x, C, R):
        i = 0
        al = np.concatenate([x[i:i + C - 1], [0.0]]); i += C - 1
        mu = x[i:i + C]; i += C
        lt = x[i:i + C]; i += C
        lam = x[i:i + R]; i += R
        m = x[i:i + R]; i += R
        lw = x[i:i + R]
        return al, mu, lt, lam, m, lw

    @staticmethod
    def bounds(C, R, lam_lo=LB_LO, lam_hi=LB_HI):
        return ([(-8, 8)] * (C - 1) + [(-3, 3)] * C + [(np.log(0.005), np.log(2.0))] * C
                + [(lam_lo, lam_hi)] * R + [(-6.0, 9.0)] * R + [(np.log(0.05), np.log(4.0))] * R)

    def nll(self, x, C, R):
        y, s, t, sn = self.y, self.s, self.t, self.sn
        al, mu, lt, lam, m, lw = self.split(x, C, R)
        e = np.exp(al - al.max()); pi = e / e.sum()
        tau = np.exp(lt)
        v2 = tau[None, :] ** 2 + s[:, None] ** 2
        v = np.sqrt(v2)
        r = (y[:, None] - mu[None, :]) / v
        n = np.exp(-0.5 * r * r) / (v * SQ2PI)
        N = n @ pi
        S = len(sn)
        if R > 0:
            L = np.concatenate([np.exp(lam), [1.0]]); D = np.diff(L)
            w = np.exp(lw)
            u = (t[:, None] - m[None, :]) / w[None, :]
            Phu = ndtr(u)
            P = L[0] + Phu @ D
            d2 = w[None, None, :] ** 2 + 1.0 + (tau[None, :] ** 2 / sn[:, None] ** 2)[:, :, None]
            d = np.sqrt(d2)
            a = (mu[None, :, None] / sn[:, None, None] - m[None, None, :]) / d
            Pha = ndtr(a)
            z = L[0] + Pha @ D                                # (nodes, C)
        else:
            P = np.ones(self.K); z = np.ones((S, C))
        Z = self.W @ (z @ pi)
        if P.min() <= 1e-9 or Z.min() <= 1e-12 or N.min() <= 1e-290 or not np.isfinite(N).all():
            return 1e12, np.zeros_like(x)
        ll = np.sum(np.log(P)) + np.sum(np.log(N)) - np.sum(np.log(Z))
        gN = 1.0 / N; q = self.WT @ (1.0 / Z)
        g = []
        g_pi = n.T @ gN - z.T @ q
        g.append((pi * g_pi)[:C - 1])
        if R > 0:
            pa = phi(a)
            dz_dmu = (pa / d) @ D / sn[:, None]
            dz_dtau = -((pa * a / d2) @ D) * tau[None, :] / sn[:, None] ** 2
        else:
            dz_dmu = np.zeros((S, C)); dz_dtau = dz_dmu
        g.append(pi * ((n * r / v).T @ gN - dz_dmu.T @ q))
        dn_dtau = n * (r * r - 1.0) / v2 * tau[None, :]
        g.append(tau * pi * (dn_dtau.T @ gN - dz_dtau.T @ q))
        if R > 0:
            gP = 1.0 / P
            Phu_e = np.concatenate([np.ones((self.K, 1)), Phu], axis=1)
            Pha_e = np.concatenate([np.ones((S, C, 1)), Pha], axis=2)
            dP_dL = Phu_e[:, :R] - Phu_e[:, 1:]
            dZ_dL = np.einsum("kcr,c->kr", Pha_e[:, :, :R] - Pha_e[:, :, 1:], pi)
            g.append(L[:R] * (dP_dL.T @ gP - dZ_dL.T @ q))
            pu = phi(u)
            dP_dm = -pu * D[None, :] / w[None, :]
            dZ_dm = -np.einsum("kcr,c->kr", pa / d, pi) * D[None, :]
            g.append(dP_dm.T @ gP - dZ_dm.T @ q)
            dP_dw = -pu * u * D[None, :] / w[None, :]
            dZ_dw = -np.einsum("kcr,c->kr", pa * a / d2, pi) * D[None, :] * w[None, :]
            g.append(w * (dP_dw.T @ gP - dZ_dw.T @ q))
        return -ll, -np.concatenate(g)

    def fit(self, C, R, x0, free=None, lam_lo=LB_LO, lam_hi=LB_HI, maxiter=4000):
        x0 = np.asarray(x0, float).copy()
        bnd = self.bounds(C, R, lam_lo, lam_hi)
        if free is None:
            free = np.ones(len(x0), bool)
        idx = np.flatnonzero(free)
        x0[idx] = np.clip(x0[idx], [bnd[i][0] for i in idx], [bnd[i][1] for i in idx])

        def f(xf):
            x = x0.copy(); x[idx] = xf
            v, gr = self.nll(x, C, R)
            return v, gr[idx]

        res = minimize(f, x0[idx], jac=True, method="L-BFGS-B", bounds=[bnd[i] for i in idx],
                       options=dict(maxiter=maxiter, maxfun=3 * maxiter, ftol=1e-14, gtol=1e-6,
                                    maxcor=20))
        x = x0.copy(); x[idx] = res.x
        return x, -res.fun

    def mean(self, x, C, R):
        al, mu = self.split(x, C, R)[:2]
        e = np.exp(al - al.max()); pi = e / e.sum()
        return float(pi @ mu)

    def p_curve(self, x, C, R, tg):
        _, _, _, lam, m, lw = self.split(x, C, R)
        if R == 0:
            return np.ones_like(tg)
        L = np.concatenate([np.exp(lam), [1.0]])
        return L[0] + ndtr((tg[:, None] - m[None, :]) / np.exp(lw)[None, :]) @ np.diff(L)

    def gof(self, x, C, R, n_strata=5):
        """Chi-square of observed against fitted counts of t in bins, within precision strata."""
        y, s, t = self.y, self.s, self.t
        al, mu, lt = self.split(x, C, R)[:3]
        e = np.exp(al - al.max()); pi = e / e.sum(); tau = np.exp(lt)
        edges = np.array([-3, -2, -1, 0, 1, 1.5, 2, 2.5, 3, 4, 6.0])
        hi = min(80.0, float(t.max()) + 4.0); lo = max(-60.0, float(t.min()) - 4.0)
        tg = np.concatenate([np.arange(lo, -4.0, 0.25), np.arange(-4.0, 7.0, 0.01),
                             np.arange(7.0, hi + 0.25, 0.25)])
        wq = np.gradient(tg)                                  # trapezoid-like weights
        pg = self.p_curve(x, C, R, tg)
        binid = np.searchsorted(edges, tg, side="right")
        strata = np.searchsorted(np.quantile(s, np.linspace(0, 1, n_strata + 1)[1:-1]), s)
        obs_bin = np.searchsorted(edges, t, side="right")
        stat, cells = 0.0, 0
        for h in range(n_strata):
            sel = strata == h
            sh = s[sel]
            dens = np.zeros((sel.sum(), len(tg)))
            for c in range(C):
                sd = np.sqrt(1.0 + (tau[c] / sh) ** 2)
                dens += pi[c] * phi((tg[None, :] - (mu[c] / sh)[:, None]) / sd[:, None]) / sd[:, None]
            dens *= (pg * wq)[None, :]
            dens /= dens.sum(axis=1, keepdims=True)
            col = dens.sum(axis=0)
            E = np.bincount(binid, weights=col, minlength=len(edges) + 1)
            O = np.bincount(obs_bin[sel], minlength=len(edges) + 1)
            ok = E >= 5
            stat += np.sum((O[ok] - E[ok]) ** 2 / E[ok]); cells += int(ok.sum()) - 1
        df = max(1, cells - len(x))
        return float(stat), int(df), float(chi2.sf(stat, df))


def e1_start(C, R, mu0=0.2, tau0=0.25, m=None, lam=None, lw=None):
    mus = mu0 + tau0 * np.linspace(-0.8, 0.8, C) if C > 1 else np.array([mu0])
    return np.concatenate([np.zeros(C - 1), mus, np.full(C, np.log(tau0 * (0.7 if C > 1 else 1.0))),
                           np.zeros(R) if lam is None else lam,
                           np.zeros(R) if m is None else m,
                           np.full(R, np.log(1e-4)) if lw is None else lw])


def _free_mask(C, R, lam=True, m=False, lw=False, lam_fixed=()):
    f = np.ones(3 * C - 1 + 3 * R, bool)
    o = 3 * C - 1
    f[o:o + R] = lam
    for k in lam_fixed:
        f[o + k] = False
    f[o + R:o + 2 * R] = m
    f[o + 2 * R:o + 3 * R] = lw
    return f


def step_model(y, s, cuts, C=1, lam0=None, lam_fixed=(), mu_starts=None,
               lam_lo=np.log(1e-3), lam_hi=np.log(1e3)):
    """Normal-mixture G with p a step function at fixed cuts. Returns (est, ll, x)."""
    eng = E1(y, s)
    R = len(cuts)
    free = _free_mask(C, R, lam_fixed=lam_fixed)
    if mu_starts is None:
        mu_starts = [re_dl(y, s), 0.0]
    best = None
    for mu0 in mu_starts:
        for l0 in ([0.0, -1.2] if lam0 is None else [None]):
            lam = np.full(R, l0) if lam0 is None else np.asarray(lam0, float).copy()
            x0 = e1_start(C, R, mu0=mu0, m=np.asarray(cuts, float), lam=lam)
            x, ll = eng.fit(C, R, x0, free, lam_lo=lam_lo, lam_hi=lam_hi)
            if best is None or ll > best[1]:
                best = (eng.mean(x, C, R), ll, x)
    return best


def sel3(y, s):
    return step_model(y, s, [1.96])[0]


def sel4(y, s):
    return step_model(y, s, [-1.96, 0.0, 1.96])[0]


def _split_starts(eng, x, C, R):
    """Starts for C+1 components: split each component of the current fit."""
    al, mu, lt, lam, m, lw = eng.split(x, C, R)
    e = np.exp(al - al.max()); pi = e / e.sum(); tau = np.exp(lt)
    out = []
    for c in range(C):
        for shift, shrink in ((0.7, 0.75), (1.4, 0.5)):
            pi2 = np.concatenate([pi, [pi[c] / 2]]); pi2[c] /= 2
            mu2 = np.concatenate([mu, [mu[c] + shift * tau[c]]]); mu2[c] -= shift * tau[c]
            tau2 = np.concatenate([tau, [tau[c] * shrink]]); tau2[c] *= shrink
            al2 = np.log(pi2) - np.log(pi2[-1])
            out.append(np.concatenate([al2[:-1], mu2, np.log(tau2), lam, m, lw]))
    return out


def mixG_steps(y, s, cuts, Cmax=4, lam_lo=np.log(1e-3), lam_hi=np.log(1e3)):
    """Normal-mixture G, number of components by BIC, p a step function at fixed cuts."""
    eng = E1(y, s)
    R = len(cuts); K = len(y)
    est, ll, x = step_model(y, s, cuts, lam_lo=lam_lo, lam_hi=lam_hi)
    C = 1
    bic = -2 * ll + (3 * C - 1 + R) * np.log(K)
    free_of = lambda c: _free_mask(c, R)
    while C < Cmax:
        cand = None
        for x0 in _split_starts(eng, x, C, R):
            x1, ll1 = eng.fit(C + 1, R, x0, free_of(C + 1), lam_lo=lam_lo, lam_hi=lam_hi)
            if cand is None or ll1 > cand[1]:
                cand = (x1, ll1)
        bic1 = -2 * cand[1] + (3 * (C + 1) - 1 + R) * np.log(K)
        if bic1 >= bic:
            break
        x, ll, bic, C = cand[0], cand[1], bic1, C + 1
    return eng.mean(x, C, R), C


def trunc_normal(y, s, cut, two_sided):
    """Truncated-likelihood fit with normal G on a subset where p is taken constant per sign."""
    t = y / s
    if two_sided:
        sel = np.abs(t) >= cut
        if sel.sum() < 30:
            return np.nan
        est = step_model(y[sel], s[sel], [-cut, cut], lam0=[0.0, -40.0], lam_fixed=(1,),
                         mu_starts=[re_dl(y, s), 0.0, 0.4])[0]
    else:
        sel = t >= cut
        est = step_model(y[sel], s[sel], [cut], lam0=[-40.0], lam_fixed=(0,),
                         mu_starts=[re_dl(y, s), 0.0, 0.4])[0]
    return est


# --------------------------------------------------------------------------------------------
# Reference: forward search over (C components of G, R ramps of p) by BIC, with a fit check
# --------------------------------------------------------------------------------------------

def _ramp_starts(eng, x, C, R):
    """Starts for R+1 ramps: insert a ramp at m0, splitting the level that holds there."""
    al, mu, lt, lam, m, lw = eng.split(_sorted(eng, x, C, R), C, R)
    L = np.concatenate([np.exp(lam), [1.0]])
    out = []
    for m0 in (-3.0, -2.0, -1.0, 0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        k = int(np.sum(m < m0))                       # level index in force at m0 (sorted ramps)
        for f in (np.exp(-0.7), np.exp(0.7)):
            for w0 in (0.1, 0.8):
                L2 = np.insert(L, k, L[k] * f)
                m2 = np.insert(m, k, m0); lw2 = np.insert(lw, k, np.log(w0))
                out.append(np.concatenate([al[:-1], mu, lt, np.log(L2[:-1]), m2, lw2]))
    return out


def _sorted(eng, x, C, R):
    """Reorder the ramps by location, re-deriving the levels so that p(t) is unchanged."""
    if R < 2:
        return x
    al, mu, lt, lam, m, lw = eng.split(x, C, R)
    o = np.argsort(m)
    if np.all(o == np.arange(R)):
        return x
    L = np.concatenate([np.exp(lam), [1.0]])
    Ls = L[0] + np.concatenate([[0.0], np.cumsum(np.diff(L)[o])])
    if Ls.min() <= 1e-6:
        return x
    return np.concatenate([al[:-1], mu, lt, np.log(Ls[:-1]), m[o], lw[o]])


def reference(y, s, Cmax=4, Rmax=4, gof_alpha=1e-3, verbose=False):
    t0 = time.time()
    eng = E1(y, s); K = len(y)
    npar = lambda C, R: 3 * C - 1 + 3 * R
    C, R = 1, 0
    best = None
    for mu0 in (re_dl(y, s), 0.0):
        x1, ll1 = eng.fit(C, R, e1_start(C, R, mu0=mu0))
        if best is None or ll1 > best[1]:
            best = (x1, ll1)
    x, ll = best
    bic = -2 * ll + npar(C, R) * np.log(K)
    path = [(C, R, round(ll, 2), round(bic, 2))]
    forced = 0
    while True:
        cands = []
        if C < Cmax:
            cg = None
            for x0 in _split_starts(eng, x, C, R):
                x1, ll1 = eng.fit(C + 1, R, x0)
                if cg is None or ll1 > cg[1]:
                    cg = (x1, ll1)
            cands.append((C + 1, R, cg[0], cg[1]))
        if R < Rmax:
            scr = []
            for x0 in _ramp_starts(eng, x, C, R):
                x1, ll1 = eng.fit(C, R + 1, x0, maxiter=25)
                scr.append((ll1, x1))
            scr.sort(key=lambda z: -z[0])
            cp = None
            for _, x0 in scr[:4]:
                x1, ll1 = eng.fit(C, R + 1, x0)
                if cp is None or ll1 > cp[1]:
                    cp = (x1, ll1)
            cands.append((C, R + 1, cp[0], cp[1]))
        if not cands:
            break
        cb = [(-2 * c[3] + npar(c[0], c[1]) * np.log(K), c) for c in cands]
        cb.sort(key=lambda z: z[0])
        bic1, c1 = cb[0]
        if bic1 < bic:
            C, R, x, ll, bic = c1[0], c1[1], c1[2], c1[3], bic1
            path.append((C, R, round(ll, 2), round(bic, 2)))
            continue
        stat, df, pv = eng.gof(x, C, R)
        if pv < gof_alpha:
            C, R, x, ll, bic = c1[0], c1[1], c1[2], c1[3], bic1
            forced += 1
            path.append((C, R, round(ll, 2), round(bic, 2), "forced"))
            continue
        break
    stat, df, pv = eng.gof(x, C, R)
    info = dict(C=C, R=R, ll=float(ll), bic=float(bic), gof_stat=stat, gof_df=df, gof_p=pv,
                forced=forced, path=path, secs=time.time() - t0,
                x=[float(v) for v in x])
    if verbose:
        print(info)
    return eng.mean(x, C, R), info


# --------------------------------------------------------------------------------------------
# Engine 2: G free on a theta grid, p piecewise constant on cells of t
# --------------------------------------------------------------------------------------------

THETA_GRID = np.arange(-1.5, 2.0001, 0.05)


class E2:
    def __init__(self, y, s, cuts, theta=THETA_GRID, n_nodes=64, s_range=None):
        self.y = np.asarray(y, float); self.s = np.asarray(s, float); self.t = self.y / self.s
        self.K = len(self.y); self.theta = theta; self.J = len(theta)
        self.cuts = np.asarray(cuts, float); self.M = len(self.cuts) + 1
        self.A = phi(self.t[:, None] - theta[None, :] / self.s[:, None])
        self.cell = np.searchsorted(self.cuts, self.t, side="right")
        sn, self.W = _interp_matrix(self.s, n_nodes, s_range)
        ext = np.concatenate([[-np.inf], self.cuts, [np.inf]])
        u = theta[None, :] / sn[:, None]
        self.B = np.diff(ndtr(ext[None, None, :] - u[:, :, None]), axis=2)   # (nodes, J, M)
        self.Bt = np.ascontiguousarray(self.B.transpose(0, 2, 1))            # (nodes, M, J)

    def setup(self, ref_cell=None, excluded=(), lam2=0.0, lam1=0.0, lamG=0.01,
              lp_lo=LB_LO, lp_hi=LB_HI):
        self.ref = self.M - 1 if ref_cell is None else ref_cell
        self.excl = np.zeros(self.M, bool); self.excl[list(excluded)] = True
        self.freep = np.flatnonzero(~self.excl & (np.arange(self.M) != self.ref))
        self.lam2, self.lam1, self.lamG = lam2, lam1, lamG
        self.lp_lo, self.lp_hi = lp_lo, lp_hi

    def _pvec(self, b):
        lp = np.zeros(self.M); lp[self.freep] = b
        p = np.exp(lp); p[self.excl] = 0.0
        return lp, p

    def obj(self, x, rows=None, penal=True):
        a = x[:self.J]; b = x[self.J:]
        e = np.exp(a - a.max()); w = e / e.sum()
        lp, p = self._pvec(b)
        A, W, cell = self.A, self.W, self.cell
        if rows is not None:
            A, W, cell = A[rows], W[rows], cell[rows]
        num = A @ w
        Bp = self.B @ p                                      # (nodes, J)
        Zn = Bp @ w
        Z = W @ Zn
        if num.min() <= 0 or Z.min() <= 0:
            return 1e12, np.zeros_like(x)
        ll = np.sum(lp[cell]) + np.sum(np.log(num)) - np.sum(np.log(Z))
        q = W.T @ (1.0 / Z)
        gw = A.T @ (1.0 / num) - Bp.T @ q
        ga = w * (gw - w @ gw)
        cnt = np.bincount(cell, minlength=self.M).astype(float)
        gp = cnt - p * ((self.Bt @ w).T @ q)
        gb = gp[self.freep]
        val = -ll; grad = -np.concatenate([ga, gb])
        if penal:
            d2a = np.diff(a, 2)
            val += self.lamG * np.sum(d2a**2)
            gA = np.zeros(self.J)
            gA[:-2] += 2 * d2a; gA[1:-1] -= 4 * d2a; gA[2:] += 2 * d2a
            grad[:self.J] += self.lamG * gA
            if (self.lam2 > 0 or self.lam1 > 0) and not self.excl.any():
                gl = np.zeros(self.M)
                if self.lam2 > 0:
                    d2 = np.diff(lp, 2)
                    val += self.lam2 * np.sum(d2**2)
                    gl[:-2] += 2 * self.lam2 * d2; gl[1:-1] -= 4 * self.lam2 * d2
                    gl[2:] += 2 * self.lam2 * d2
                if self.lam1 > 0:
                    d1 = np.diff(lp)
                    val += self.lam1 * np.sum(d1**2)
                    gl[:-1] -= 2 * self.lam1 * d1; gl[1:] += 2 * self.lam1 * d1
                grad[self.J:] += gl[self.freep]
        return val, grad

    def fit(self, rows=None, mu0=0.2, maxiter=1000):
        a0 = -0.5 * ((self.theta - mu0) / 0.35) ** 2
        x0 = np.concatenate([a0, np.zeros(len(self.freep))])
        bnd = [(-40, 10)] * self.J + [(self.lp_lo, self.lp_hi)] * len(self.freep)
        res = minimize(lambda x: self.obj(x, rows), x0, jac=True, method="L-BFGS-B", bounds=bnd,
                       options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=1e-13, gtol=1e-5,
                                    maxcor=30))
        a = res.x[:self.J]; e = np.exp(a - a.max()); w = e / e.sum()
        return float(w @ self.theta), res.x, res


def fine_cuts(width, lo=-4.0, hi=6.0):
    return np.arange(lo, hi + 1e-9, width)


def flexG(y, s, cuts, lam2=0.0, lam1=0.0, lamG=0.01):
    eng = E2(y, s, cuts); eng.setup(lam2=lam2, lam1=lam1, lamG=lamG)
    return eng.fit(mu0=re_dl(y, s))[0]


def trunc_flex(y, s, cut, two_sided):
    t = y / s
    if two_sided:
        sel = np.abs(t) >= cut
        if sel.sum() < 30:
            return np.nan
        eng = E2(y[sel], s[sel], [-cut, cut], s_range=(s.min(), s.max()))
        eng.setup(excluded=(1,), lp_lo=np.log(1e-3), lp_hi=np.log(1e3))
    else:
        sel = t >= cut
        eng = E2(y[sel], s[sel], [cut], s_range=(s.min(), s.max()))
        eng.setup(excluded=(0,))
    return eng.fit(mu0=re_dl(y, s))[0]


SIEVE_GRID = ([("w%g_l%g" % (wd, l2), dict(width=wd, lam2=l2)) for wd in (0.25, 0.5, 1.0)
               for l2 in (0.0, 1.0, 10.0, 100.0)]
              + [("w0.5_f%g" % l1, dict(width=0.5, lam1=l1)) for l1 in (1.0, 10.0)]
              + [("w0.5_l10_G1", dict(width=0.5, lam2=10.0, lamG=1.0))])


def sieve_all(y, s, seed=0):
    """Every sieve configuration, plus the configuration chosen by 2-fold held-out likelihood."""
    out = {}
    mu0 = re_dl(y, s)
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(y)) % 2
    engines = {}
    cv = {}
    for name, cfg in SIEVE_GRID:
        wd = cfg["width"]
        if wd not in engines:
            engines[wd] = E2(y, s, fine_cuts(wd))
        eng = engines[wd]
        eng.setup(lam2=cfg.get("lam2", 0.0), lam1=cfg.get("lam1", 0.0), lamG=cfg.get("lamG", 0.01))
        out["sieve_" + name] = eng.fit(mu0=mu0)[0]
        held = 0.0
        for f in (0, 1):
            tr = np.flatnonzero(fold != f); te = np.flatnonzero(fold == f)
            xf = eng.fit(rows=tr, mu0=mu0, maxiter=400)[1]
            held -= eng.obj(xf, rows=te, penal=False)[0]
        cv[name] = held
    pick = max(cv, key=cv.get)
    out["sieve_cv"] = out["sieve_" + pick]
    return out, pick


# --------------------------------------------------------------------------------------------
# All methods on one dataset
# --------------------------------------------------------------------------------------------

def run_all(y, s, groups=("i", "ii", "iii", "iv", "v"), seed=0):
    est, info = {}, {}

    def timed(name, fn):
        t0 = time.time()
        try:
            est[name] = fn()
        except Exception as ex:                                # recorded, never hidden
            est[name] = float("nan"); info[name + "_error"] = repr(ex)
        info[name + "_secs"] = round(time.time() - t0, 2)

    if "i" in groups:
        timed("re_dl", lambda: re_dl(y, s))
        timed("pet_peese", lambda: pet_peese(y, s))
        timed("top10", lambda: top10(y, s))
        timed("sel3", lambda: sel3(y, s))
        timed("sel4", lambda: sel4(y, s))
    if "ii" in groups:
        timed("flexG_4", lambda: flexG(y, s, [-1.96, 0.0, 1.96]))
        timed("flexG_8", lambda: flexG(y, s, [-2.58, -1.96, -1.645, 0.0, 1.645, 1.96, 2.58]))

        def _m():
            e, c = mixG_steps(y, s, [-1.96, 0.0, 1.96]); info["mixG_4_C"] = c
            return e
        timed("mixG_4", _m)
    if "iii" in groups:
        t0 = time.time()
        try:
            sv, pick = sieve_all(y, s, seed)
            est.update(sv); info["sieve_cv_pick"] = pick
        except Exception as ex:
            info["sieve_error"] = repr(ex)
        info["sieve_secs"] = round(time.time() - t0, 2)
        for wd in (0.5, 1.0):                  # mixture G by BIC with unpenalised fine cells
            def _mc(wd=wd):
                e, c = mixG_steps(y, s, fine_cuts(wd), lam_lo=LB_LO, lam_hi=LB_HI)
                info["mixcells_w%g_C" % wd] = c
                return e
            timed("mixcells_w%g" % wd, _mc)
    if "iv" in groups:
        timed("sigpos_norm", lambda: trunc_normal(y, s, 1.96, False))
        timed("sig2_norm", lambda: trunc_normal(y, s, 1.96, True))
        timed("t4_norm", lambda: trunc_normal(y, s, 4.0, True))
        timed("sigpos_flex", lambda: trunc_flex(y, s, 1.96, False))
        timed("sig2_flex", lambda: trunc_flex(y, s, 1.96, True))
        timed("t4_flex", lambda: trunc_flex(y, s, 4.0, True))
    if "v" in groups:
        def _r():
            e, inf = reference(y, s); info["ref"] = inf
            return e
        timed("ref", _r)
    return est, info


# --------------------------------------------------------------------------------------------
# Second round of candidate types (after the first kill test; PROJECT_LOG.md section 3)
# --------------------------------------------------------------------------------------------
P_FORMS.update({
    "sign_sig": ("steps", [0.0, 1.96], [0.15, 0.40, 1.0]),
    "ramp_right": ("ramps", 0.2, [(0.8, 1.8, 0.5, +1)]),
})
G2 = ("mix", [(0.7, 0.10, 0.14), (0.3, 0.55, 0.18)])
TYPES2 = {
    11: dict(G=("gamma", 2.0, 0.20, 0.25, +1), p="sign_sig"),
    12: dict(G=("gamma", 2.0, 0.28, 0.30, -1), p="odd_step"),
    13: dict(G=("normal", 0.12, 0.22), p="ramp"),
    14: dict(G=G2, p="ramp_right"),
    15: dict(G=("normal", 0.30, 0.30), p="null_fav"),
    16: dict(G=("gamma", 3.0, 0.25, 0.28, +1), p="none"),
    17: dict(G=("gamma", 2.0, 0.20, 0.25, +1), p="ramp"),
    18: dict(G=G2, p="asym_tails"),
}

P_FORMS.update({
    "high_step": ("steps", [2.8], [0.2, 1.0]),
    "null_fav_odd": ("steps", [-1.5, 1.5], [0.5, 1.0, 0.35]),
})
TYPES2.update({
    19: dict(G=("gamma", 2.0, 0.28, 0.30, -1), p="high_step"),
    20: dict(G=("normal", 0.30, 0.30), p="null_fav_odd"),
    # F1: the wide-ramp type with rises that are not normal-CDF ramps
    31: dict(G=("normal", 0.12, 0.22), p="ramp_pwl"),
    32: dict(G=("normal", 0.12, 0.22), p="ramp_cloglog"),
})

# Third round: candidates for the final hidden sets (K = 12,000)
P_FORMS.update({
    "ramp_mid": ("ramps", 0.1, [(0.9, 1.6, 0.7, +1)]),
    "step_ramp": ("ramps", 0.12, [(0.23, 0.0, 0.001, +1), (0.65, 2.0, 0.6, +1)]),
})
TYPES2.update({
    21: dict(G=G2, p="ramp_mid"),
    22: dict(G=("gamma", 4.0, 0.28, 0.30, -1), p="odd_step"),
    23: dict(G=("normal", 0.25, 0.25), p="step_ramp"),
    24: dict(G=("mix", [(0.85, 0.20, 0.18), (0.15, 0.20, 0.50)]), p="ramp"),
})

# Fourth round: the development literatures' forms and the family-robustness types, for the
# narrower range of standard errors
P_FORMS.update({
    "sign_odd": ("steps", [0.0, 1.3], [0.12, 0.45, 1.0]),
    "ramp_dev": ("ramps", 0.15, [(0.85, 1.9, 0.8, +1)]),
    "high_step_dev": ("steps", [2.8], [0.25, 1.0]),
})
TYPES2.update({
    41: dict(G=("gamma", 2.5, 0.22, 0.26, +1), p="sign_odd"),
    42: dict(G=("normal", 0.18, 0.24), p="ramp_dev"),
    43: dict(G=("gamma", 3.0, 0.30, 0.28, -1), p="high_step_dev"),
    46: dict(G=("gamma", 3.0, 0.16, 0.28, +1), p="none"),
})
