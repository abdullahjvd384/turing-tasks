"""Panel count forecaster.

Model (log link, per unit u and week t):
    y_ut ~ NegBin(mean mu_ut, size r_{z_ut})
    log mu_ut = log E_ut + s(t) + lev_ut + g_t + h_{k(u),t}
  s(t)      annual seasonal (Fourier, period 52)
  lev_ut    unit level, piecewise constant with random jumps (prob pj per week,
            jump ~ N(0, sj^2) added to the current level)
  z_ut      spell state (0 normal, 1 high-variance), 2-state Markov chain per unit
  g_t       common AR(1) shock
  h_kt      group AR(1) shocks, unit membership k(u) estimated from history

Inference: per-unit discrete filter on a (spell x level-lattice) grid, Gaussian
(Laplace) filter for the low-dimensional shock vector, combined through a
factorised (Boyen-Koller / cavity) projection each week.  Hyper-parameters are
fitted by maximising the filter's (Laplace) likelihood of the history; each
structure is kept only if it improves the likelihood clearly.
"""
import math
import numpy as np
import pandas as pd
import numba as nb

PERIOD = 52.0
DELTA = 0.02          # level lattice spacing (log scale)
GHALF = 80            # lattice half width -> G = 161 points (+-1.6)
G = 2 * GHALF + 1
YMAX = 600
NEWTON = 2
SOFT = True


# ----------------------------------------------------------------------------
# numba kernels
# ----------------------------------------------------------------------------
@nb.njit(cache=False)
def _nb_lp(y, x, r, cst):
    # log NB pmf with log-mean x, size r; cst = lgamma(y+r)-lgamma(r)-lgamma(y+1)+r*log(r)
    lr = math.log(r)
    if x > lr:
        l = x + math.log1p(math.exp(lr - x))
    else:
        l = lr + math.log1p(math.exp(x - lr))
    return cst + y * x - (r + y) * l


@nb.njit(cache=False)
def _nb_d(y, x, r):
    # first and second derivative of log NB pmf wrt log-mean x
    mu = math.exp(x)
    d1 = r * (y - mu) / (r + mu)
    d2 = -r * mu * (y + r) / ((r + mu) * (r + mu))
    return d1, d2


@nb.njit(cache=False)
def _lat_weights(v, w):
    # discretise N(0, v) on the lattice j*DELTA, j=-J..J ; returns J, weights in w[0..2J]
    d2 = DELTA * DELTA
    if v <= 1e-14:
        w[0] = 1.0
        return 0
    if v <= d2:
        q = v / (2.0 * d2)
        w[0] = q
        w[1] = 1.0 - 2.0 * q
        w[2] = q
        return 1
    sd = math.sqrt(v)
    J = int(math.ceil(5.0 * sd / DELTA))
    if J > 60:
        J = 60
    s = 0.0
    for j in range(-J, J + 1):
        e = math.exp(-0.5 * (j * DELTA) ** 2 / v)
        w[j + J] = e
        s += e
    for j in range(2 * J + 1):
        w[j] /= s
    return J


@nb.njit(cache=False)
def _support(P, thr):
    # index range of lattice points carrying mass
    Gn = P.shape[1]
    lo = Gn
    hi = -1
    for i in range(Gn):
        m = P[0, i] + P[1, i]
        if m > thr:
            if i < lo:
                lo = i
            hi = i
    if hi < 0:
        lo = Gn // 2
        hi = Gn // 2
    return lo, hi


EKOFF = 200
EK = np.exp((np.arange(G + 2 * EKOFF) - EKOFF - GHALF) * DELTA)   # EK[k+EKOFF] = exp((k-GHALF)*DELTA)


@nb.njit(cache=False)
def _unit_like(P, y, base, rr, cst, lo, hi, J, w, Lbuf, post, nspell):
    # evaluates sum_{s,i} P[s,i] sum_j w_j NB(y; base+(i-GHALF+j)DELTA, r_s)
    # fills post[s,i] (unnormalised) and returns the total (as log)
    # Lbuf[s, k] for k in lo-J .. hi+J stored at k-(lo-J)
    mx = -1e300
    emu = math.exp(base)
    for s in range(nspell):
        r = rr[s]
        c0 = cst[s]
        for k in range(lo - J, hi + J + 1):
            mu = emu * EK[k + EKOFF]
            lv = c0 + y * (base + (k - GHALF) * DELTA) - (r + y) * math.log(r + mu)
            Lbuf[s, k - lo + J] = lv
            if lv > mx:
                mx = lv
    for s in range(nspell):
        for k in range(lo - J, hi + J + 1):
            Lbuf[s, k - lo + J] = math.exp(Lbuf[s, k - lo + J] - mx)
    tot = 0.0
    for s in range(nspell):
        for i in range(lo, hi + 1):
            p = P[s, i]
            if p <= 0.0:
                post[s, i] = 0.0
                continue
            acc = 0.0
            for j in range(2 * J + 1):
                acc += w[j] * Lbuf[s, i - lo + j]
            v = p * acc
            post[s, i] = v
            tot += v
    if tot <= 0.0:
        return -1e10
    return math.log(tot) + mx


@nb.njit(cache=False)
def _unit_deriv(P, y, base, rr, lo, hi, nspell, cst, B1, B2):
    # log L(eta) and derivatives at eta=0, L(eta) = sum P[s,i] NB(y; base+lev_i+eta)
    mx = -1e300
    emu = math.exp(base)
    for s in range(nspell):
        r = rr[s]
        c0 = cst[s]
        for i in range(lo, hi + 1):
            if P[s, i] > 0.0:
                mu = emu * EK[i + EKOFF]
                lv = c0 + y * (base + (i - GHALF) * DELTA) - (r + y) * math.log(r + mu)
                B1[s, i] = lv
                B2[s, i] = mu
                if lv > mx:
                    mx = lv
    tot = 0.0
    m1 = 0.0
    m2 = 0.0
    m11 = 0.0
    for s in range(nspell):
        r = rr[s]
        for i in range(lo, hi + 1):
            p = P[s, i]
            if p <= 0.0:
                continue
            q = p * math.exp(B1[s, i] - mx)
            mu = B2[s, i]
            rm = r + mu
            d1 = r * (y - mu) / rm
            d2 = -r * mu * (y + r) / (rm * rm)
            tot += q
            m1 += q * d1
            m2 += q * d2
            m11 += q * d1 * d1
    m1 /= tot
    m2 /= tot
    m11 /= tot
    g = m1
    h = m2 + m11 - m1 * m1
    return math.log(tot) + mx, g, h


@nb.njit(cache=False)
def _jump_transition(P, pj, sj, tmp, kern, nspell):
    if pj <= 0.0:
        return
    Gn = P.shape[1]
    Dj = int(math.ceil(4.5 * sj / DELTA))
    if Dj > Gn - 1:
        Dj = Gn - 1
    if Dj < 1:
        Dj = 1
    s_ = 0.0
    for d in range(-Dj, Dj + 1):
        e = math.exp(-0.5 * (d * DELTA / sj) ** 2)
        kern[d + Dj] = e
        s_ += e
    for d in range(2 * Dj + 1):
        kern[d] /= s_
    # tmp holds padded convolution result of length Gn + 2Dj
    for s in range(nspell):
        L = Gn + 2 * Dj
        for k in range(L):
            tmp[k] = 0.0
        for i in range(Gn):
            p = P[s, i]
            if p < 1e-15:
                continue
            for d in range(2 * Dj + 1):
                tmp[i + d] += p * kern[d]
        # fold mass that left the lattice onto the end points
        lo_m = 0.0
        for k in range(Dj):
            lo_m += tmp[k]
        hi_m = 0.0
        for k in range(Gn + Dj, L):
            hi_m += tmp[k]
        for i in range(Gn):
            P[s, i] = (1.0 - pj) * P[s, i] + pj * tmp[i + Dj]
        P[s, 0] += pj * lo_m
        P[s, Gn - 1] += pj * hi_m


@nb.njit(cache=False)
def _recenter(P, cen, u):
    Gn = P.shape[1]
    m = 0.0
    tot = 0.0
    for s in range(P.shape[0]):
        for i in range(Gn):
            m += P[s, i] * i
            tot += P[s, i]
    m /= tot
    sh = int(round(m - GHALF))
    if abs(sh) < GHALF // 3:
        return
    newP = np.zeros_like(P)
    for s in range(P.shape[0]):
        for i in range(Gn):
            k = i - sh
            if k < 0:
                k = 0
            if k > Gn - 1:
                k = Gn - 1
            newP[s, k] += P[s, i]
    P[:, :] = newP
    cen[u] += sh * DELTA


@nb.njit(cache=False)
def _solve_small(A, b):
    return np.linalg.solve(A, b)


@nb.njit(cache=False)
def _moments(P, base, rr, lo, hi, nspell, pmo, u, t):
    # mean and variance of y under lattice distribution P at offset base
    m1 = 0.0
    m2 = 0.0
    emu = math.exp(base)
    for s in range(nspell):
        for i in range(lo, hi + 1):
            p = P[s, i]
            if p <= 0.0:
                continue
            mu = emu * EK[i + EKOFF]
            m1 += p * mu
            m2 += p * (mu + mu * mu / rr[s] + mu * mu)
    pmo[0, u, t] = m1
    pmo[1, u, t] = m2 - m1 * m1


@nb.njit(cache=False)
def _cst(y, rr, lgr, nspell, out):
    for s in range(nspell):
        out[s] = math.lgamma(y + rr[s]) - lgr[s] - math.lgamma(y + 1.0) + rr[s] * math.log(rr[s])


@nb.njit(cache=False)
def _normalise_post(P, post, lo, hi, nspell):
    Gn = P.shape[1]
    tot = 0.0
    for s in range(nspell):
        for i in range(lo, hi + 1):
            tot += post[s, i]
    for s in range(nspell):
        for i in range(Gn):
            if i >= lo and i <= hi:
                P[s, i] = post[s, i] / tot
            else:
                P[s, i] = 0.0


def _filter_run_py(Y, OFF, cen, P, fm, fP, load, t0, t1,
               rr, nspell, p01, p10, phi, Qd, pj, sj,
               do_score, scores, do_pred_first, pmo, mload):
    """Run the filter over weeks t0..t1-1.

    Y (U,T) counts; OFF (U,T) log exposure + seasonal.
    cen (U,) lattice centres; P (U,2,G) joint spell x level probs (predictive for t0
    if do_pred_first == 0, otherwise posterior of t0-1 and transition applied first).
    fm, fP: shock mean/cov over active dims (D,), (D,D) (same convention).
    load (U,D) 0/1 loadings. phi (D,), Qd (D,) innovation variances.
    Returns joint (Laplace) log-likelihood sum; per-cell marginal log scores in scores;
    predictive mean / variance of the counts in pmo (if do_score).
    """
    U = Y.shape[0]
    D = fm.shape[0]
    Gn = P.shape[2]
    wU = np.zeros((U, 130))
    tmpU = np.zeros((U, 3 * Gn + 2))
    kernU = np.zeros((U, 2 * Gn + 1))
    LbufU = np.zeros((U, 2, Gn + 130))
    postU = np.zeros((U, 2, Gn))
    B1U = np.zeros((U, 2, Gn))
    B2U = np.zeros((U, 2, Gn))
    cstU = np.zeros((U, 2))
    lgr = np.zeros(2)
    for s in range(nspell):
        lgr[s] = math.lgamma(rr[s])
    ll = 0.0
    eta = np.zeros(U)
    gu = np.zeros(U)
    cu = np.zeros(U)
    lu = np.zeros(U)
    los = np.zeros(U, dtype=np.int64)
    his = np.zeros(U, dtype=np.int64)
    for t in range(t0, t1):
        if do_pred_first == 1 or t > t0:
            # ---- transition
            for d in range(D):
                fm[d] = phi[d] * fm[d]
            for d in range(D):
                for e in range(D):
                    fP[d, e] = phi[d] * phi[e] * fP[d, e]
                fP[d, d] += Qd[d]
            for u in nb.prange(U):
                _jump_transition(P[u], pj, sj, tmpU[u], kernU[u], nspell)
                if nspell == 2:
                    for i in range(Gn):
                        a0 = P[u, 0, i]
                        a1 = P[u, 1, i]
                        P[u, 0, i] = (1.0 - p01) * a0 + p10 * a1
                        P[u, 1, i] = p01 * a0 + (1.0 - p10) * a1
        for u in nb.prange(U):
            lo, hi = _support(P[u], 1e-13)
            los[u] = lo
            his[u] = hi
            _cst(Y[u, t], rr, lgr, nspell, cstU[u])
        # ---- marginal predictive scores (before update)
        if do_score == 1:
            for u in nb.prange(U):
                m = 0.0
                v = 0.0
                for d in range(D):
                    m += load[u, d] * fm[d]
                    for e in range(D):
                        v += load[u, d] * load[u, e] * fP[d, e]
                J = _lat_weights(v, wU[u])
                scores[u, t] = _unit_like(P[u], Y[u, t], cen[u] + OFF[u, t] + m, rr, cstU[u],
                                          los[u], his[u], J, wU[u], LbufU[u], postU[u], nspell)
        # ---- shock update (Laplace / Newton)
        if D > 0:
            Pinv = np.linalg.inv(fP)
            f = fm.copy()
            H = np.zeros((D, D))
            for it in range(NEWTON + 1):
                for u in nb.prange(U):
                    e_ = 0.0
                    for d in range(D):
                        e_ += load[u, d] * f[d]
                    lval, g1, h1 = _unit_deriv(P[u], Y[u, t], cen[u] + OFF[u, t] + e_, rr, los[u], his[u],
                                               nspell, cstU[u], B1U[u], B2U[u])
                    c = -h1
                    if c < 1e-6:
                        c = 1e-6
                    eta[u] = e_
                    gu[u] = g1
                    cu[u] = c
                    lu[u] = lval
                grad = -Pinv @ (f - fm)
                H[:, :] = Pinv
                for u in range(U):
                    for d in range(D):
                        if load[u, d] != 0.0:
                            grad[d] += gu[u] * load[u, d]
                            for e in range(D):
                                H[d, e] += cu[u] * load[u, d] * load[u, e]
                if it < NEWTON:
                    step = np.linalg.solve(H, grad)
                    mxs = 0.0
                    for d in range(D):
                        if abs(step[d]) > mxs:
                            mxs = abs(step[d])
                    if mxs > 0.5:
                        step *= 0.5 / mxs
                    f = f + step
            Sig = np.linalg.inv(H)
            dvec = f - fm
            quad = dvec @ (Pinv @ dvec)
            sgn1, ld1 = np.linalg.slogdet(fP)
            sgn2, ld2 = np.linalg.slogdet(H)
            ll += lu.sum() - 0.5 * quad - 0.5 * ld1 - 0.5 * ld2
            # ---- per unit update with cavity
            for u in nb.prange(U):
                if do_score == 1:
                    e0 = 0.0
                    for d in range(D):
                        e0 += mload[u, d] * f[d]
                    _moments(P[u], cen[u] + OFF[u, t] + e0, rr, los[u], his[u], nspell, pmo, u, t)
                sv = 0.0
                for d in range(D):
                    for e in range(D):
                        sv += load[u, d] * load[u, e] * Sig[d, e]
                mc = 0.0
                vc = 0.0
                if sv <= 1e-14:
                    for d in range(D):
                        mc += load[u, d] * f[d]
                else:
                    pc = 1.0 / sv - cu[u]
                    if pc < 1e-6:
                        # unit dominates its shock: fall back to predictive marginal
                        for d in range(D):
                            mc += load[u, d] * fm[d]
                            for e in range(D):
                                vc += load[u, d] * load[u, e] * fP[d, e]
                    else:
                        vc = 1.0 / pc
                        mc = vc * (eta[u] / sv - gu[u] - cu[u] * eta[u])
                J = _lat_weights(vc, wU[u])
                _unit_like(P[u], Y[u, t], cen[u] + OFF[u, t] + mc, rr, cstU[u], los[u], his[u], J, wU[u],
                           LbufU[u], postU[u], nspell)
                _normalise_post(P[u], postU[u], los[u], his[u], nspell)
                _recenter(P[u], cen, u)
            fm[:] = f
            fP[:, :] = Sig
        else:
            for u in nb.prange(U):
                if do_score == 1:
                    _moments(P[u], cen[u] + OFF[u, t], rr, los[u], his[u], nspell, pmo, u, t)
                wU[u, 0] = 1.0
                lu[u] = _unit_like(P[u], Y[u, t], cen[u] + OFF[u, t], rr, cstU[u], los[u], his[u], 0, wU[u],
                                   LbufU[u], postU[u], nspell)
                _normalise_post(P[u], postU[u], los[u], his[u], nspell)
                _recenter(P[u], cen, u)
            ll += lu.sum()
    return ll


filter_run_par = nb.njit(cache=False, parallel=True)(_filter_run_py)
filter_run_ser = nb.njit(cache=False)(_filter_run_py)


def filter_run(*args):
    nspell = args[10]
    pj = args[15]
    if len(args) == 21:
        args = args + (args[6],)
    if nspell == 2 or pj > 0:
        return filter_run_par(*args)
    return filter_run_ser(*args)


@nb.njit(cache=False)
def predictive_pmf(P, cen, off, fm, fP, load, rr, nspell, lgy, out, umask):
    """Predictive pmf over 0..YMAX for every unit with umask[u] != 0
    (P, fm, fP already predictive)."""
    U = P.shape[0]
    D = fm.shape[0]
    Gn = P.shape[2]
    w = np.zeros(130)
    ny = out.shape[1]
    q = np.zeros((2, Gn + 130))
    lr = np.zeros(2)
    for s in range(nspell):
        lr[s] = math.log(rr[s])
    for u in range(U):
        if umask[u] == 0:
            continue
        m = 0.0
        v = 0.0
        for d in range(D):
            m += load[u, d] * fm[d]
            for e in range(D):
                v += load[u, d] * load[u, e] * fP[d, e]
        J = _lat_weights(v, w)
        lo, hi = _support(P[u], 1e-13)
        nk = hi - lo + 2 * J + 1
        for s in range(nspell):
            for k in range(nk):
                q[s, k] = 0.0
            for i in range(lo, hi + 1):
                p = P[u, s, i]
                if p <= 0.0:
                    continue
                for j in range(2 * J + 1):
                    q[s, i - lo + j] += p * w[j]
        for y in range(ny):
            out[u, y] = 0.0
        base = cen[u] + off[u] + m
        for s in range(nspell):
            r = rr[s]
            for k in range(nk):
                wt = q[s, k]
                if wt < 1e-12:
                    continue
                x = base + (k + lo - J - GHALF) * DELTA
                if x > lr[s]:
                    l = x + math.log1p(math.exp(lr[s] - x))
                else:
                    l = lr[s] + math.log1p(math.exp(x - lr[s]))
                a = r * (lr[s] - l)        # r log(r/(r+mu))
                b = x - l                  # log(mu/(r+mu))
                for y in range(ny):
                    out[u, y] += wt * math.exp(lgy[s, y] + a + y * b)
    return out


# ----------------------------------------------------------------------------
# model container
# ----------------------------------------------------------------------------
def seasonal_design(weeks, nh=1):
    cols = []
    for k in range(1, nh + 1):
        cols.append(np.cos(2 * np.pi * k * weeks / PERIOD))
        cols.append(np.sin(2 * np.pi * k * weeks / PERIOD))
    return np.array(cols).T


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


class Model:
    """Holds a parameter configuration and runs the filter."""

    def __init__(self, Y, E, nh=1):
        self.Y = np.ascontiguousarray(Y, dtype=np.float64)
        self.E = E
        self.U, self.T = Y.shape
        self.nh = nh
        self.S = seasonal_design(np.arange(self.T), nh)
        self.logE = np.log(E)

    def init_state(self, beta, member, use_g, K, prm, init_sd=0.35, cen=None):
        U, T = self.U, self.T
        seas = self.S @ beta
        if cen is None:
            # initial lattice centre: rate over first 26 weeks
            n0 = 26
            rate = self.Y[:, :n0].sum(1) / (self.E[:, :n0] * np.exp(seas[:n0])[None]).sum(1)
            cen = np.log(np.maximum(rate, 0.05))
        cen = np.array(cen, dtype=float)
        P = np.zeros((U, 2, G))
        lat = (np.arange(G) - GHALF) * DELTA
        if init_sd > 0:
            pr = np.exp(-0.5 * (lat / init_sd) ** 2)
            pr /= pr.sum()
        else:
            pr = np.zeros(G)
            pr[GHALF] = 1.0
        nspell = 2 if prm.get('spell', False) else 1
        if nspell == 2:
            p01, p10 = prm['p01'], prm['p10']
            pi1 = p01 / (p01 + p10)
            P[:, 0, :] = (1 - pi1) * pr
            P[:, 1, :] = pi1 * pr
        else:
            P[:, 0, :] = pr
        load, phi, Qd = self.loadings(member, use_g, K, prm)
        D = load.shape[1]
        fm = np.zeros(D)
        fP = np.diag(Qd / np.maximum(1 - phi ** 2, 1e-6)) if D > 0 else np.zeros((0, 0))
        return cen, P, fm, fP, load, phi, Qd, nspell

    @staticmethod
    def loadings(member, use_g, K, prm):
        U = len(member)
        cols, phis, qs = [], [], []
        if use_g:
            cols.append(np.ones(U))
            phis.append(prm['phig'])
            qs.append(prm['sg'] ** 2)
        for k in range(K):
            if member.ndim == 2:
                cols.append(member[:, k].astype(float))
            else:
                cols.append((member == k).astype(float))
            phis.append(prm['phih'])
            qs.append(prm['sh'] ** 2)
        if cols:
            load = np.ascontiguousarray(np.array(cols).T)
        else:
            load = np.zeros((U, 0))
        return load, np.array(phis, dtype=float), np.array(qs, dtype=float)

    def run(self, beta, member, use_g, K, prm, t1=None, scores=False, init_sd=0.35, cen=None,
            mom_exclude_groups=False):
        t1 = self.T if t1 is None else t1
        cen, P, fm, fP, load, phi, Qd, nspell = self.init_state(beta, member, use_g, K, prm, init_sd, cen)
        OFF = np.ascontiguousarray(self.logE + (self.S @ beta)[None, :])
        rr = np.array([prm['r0'], prm.get('r1', prm['r0'])], dtype=float)
        sc = np.zeros((self.U, self.T))
        pmo = np.zeros((2, self.U, self.T))
        mload = load.copy()
        if mom_exclude_groups:
            mload[:, :] = 0.0
        ll = filter_run(self.Y, OFF, cen, P, fm, fP, load, 0, t1,
                        rr, nspell, prm.get('p01', 0.0), prm.get('p10', 0.0), phi, Qd,
                        prm.get('pj', 0.0), max(prm.get('sj', 0.1), 1e-3),
                        1 if scores else 0, sc, 0, pmo, mload)
        self.pmo = pmo
        state = dict(cen=cen, P=P, fm=fm, fP=fP, load=load, phi=phi, Qd=Qd,
                     nspell=nspell, rr=rr)
        return ll, sc, state


# ----------------------------------------------------------------------------
# parameter handling and fitting
# ----------------------------------------------------------------------------
def _logit(p):
    return math.log(p / (1.0 - p))


DEFAULTS = dict(b0=0.0, b1=0.0, lr0=math.log(40.0), ls1=math.log(1.5), lp01=_logit(0.02),
                lp10=_logit(0.1), lphig=_logit(0.8), lsg=math.log(0.04), lphih=_logit(0.8),
                lsh=math.log(0.04), lpj=_logit(0.005), lsj=math.log(0.1))
GROUP_NAMES = dict(spell=['ls1', 'lp01', 'lp10'], g=['lphig', 'lsg'], K=['lphih', 'lsh'],
                   jump=['lpj', 'lsj'])
BOUNDS = dict(b0=(-2, 2), b1=(-2, 2), lr0=(0.0, 8.0), ls1=(-6, 3), lp01=(-9, -0.5),
              lp10=(-7, 1.5), lphig=(-3, 6), lsg=(-7, -0.5), lphih=(-3, 6), lsh=(-7, -0.5),
              lpj=(-11, -0.5), lsj=(math.log(0.02), math.log(1.5)))


def build(th, cfg):
    beta = np.array([th['b0'], th['b1']])
    prm = dict(r0=math.exp(th['lr0']))
    if cfg.get('spell'):
        prm['spell'] = True
        prm['r1'] = prm['r0'] * math.exp(-math.exp(th['ls1']))
        prm['p01'] = _expit(th['lp01'])
        prm['p10'] = _expit(th['lp10'])
    if cfg.get('g'):
        prm['phig'] = _expit(th['lphig'])
        prm['sg'] = math.exp(th['lsg'])
    if cfg.get('K', 0) > 0:
        prm['phih'] = _expit(th['lphih'])
        prm['sh'] = math.exp(th['lsh'])
    if cfg.get('jump'):
        prm['pj'] = _expit(th['lpj'])
        prm['sj'] = math.exp(th['lsj'])
    return beta, prm


def loglik(M, th, cfg):
    beta, prm = build(th, cfg)
    member = cfg.get('soft', cfg.get('member'))
    if member is None:
        member = -np.ones(M.U, dtype=np.int64)
    ll, _, _ = M.run(beta, member, cfg.get('g', False), cfg.get('K', 0), prm)
    return ll


def fit_params(M, cfg, th, free, maxiter=40):
    """Maximise the filter likelihood over the parameters named in `free`."""
    from scipy.optimize import minimize
    th = dict(th)
    x0 = np.array([th[n] for n in free])
    bnds = [BOUNDS[n] for n in free]
    x0 = np.clip(x0, [b[0] + 1e-6 for b in bnds], [b[1] - 1e-6 for b in bnds])

    def f(x):
        for n, v in zip(free, x):
            th[n] = float(v)
        return -loglik(M, th, cfg)

    res = minimize(f, x0, method='L-BFGS-B', bounds=bnds,
                   options=dict(maxiter=maxiter, eps=2e-4, ftol=2e-9))
    for n, v in zip(free, res.x):
        th[n] = float(v)
    return th, -res.fun


def base_glm(Y, E):
    U, T = Y.shape
    S = seasonal_design(np.arange(T), 1)
    b = np.zeros(2)
    for it in range(30):
        s = S @ b
        a = np.log(Y.sum(1) / (E * np.exp(s)[None]).sum(1))
        mu = E * np.exp(a[:, None] + s[None])
        g = S.T @ (Y - mu).sum(0)
        H = (S.T * mu.sum(0)) @ S
        b = b + np.linalg.solve(H, g)
    mu = E * np.exp(a[:, None] + (S @ b)[None])
    return b, mu


def cluster_units(Y, mu, K, remove_common=True, w=6):
    from scipy.cluster.hierarchy import linkage, fcluster
    Z = np.log((Y + 0.5) / mu)
    ker = np.ones(w) / w
    Mv = np.array([np.convolve(Z[u], ker, 'valid') for u in range(Y.shape[0])])
    Mv = Mv - Mv.mean(1, keepdims=True)
    if remove_common:
        Mv = Mv - Mv.mean(0, keepdims=True)
    C = np.corrcoef(Mv)
    D = np.clip(1 - C, 0, 2)
    iu = np.triu_indices(Y.shape[0], 1)
    L = linkage(D[iu], 'average')
    return fcluster(L, K, 'maxclust') - 1


def sweep_members(M, cfg, th, log=None, max_sweeps=2):
    """Coordinate-wise re-assignment of units to groups (or none) by filter likelihood."""
    K = cfg['K']
    member = cfg['member'].copy()
    cur = loglik(M, th, dict(cfg, member=member))
    for sw in range(max_sweeps):
        changed = 0
        for u in range(M.U):
            best_k, best_ll = member[u], cur
            for k in range(-1, K):
                if k == member[u]:
                    continue
                m2 = member.copy()
                m2[u] = k
                ll = loglik(M, th, dict(cfg, member=m2))
                if ll > best_ll + 1e-6:
                    best_k, best_ll = k, ll
            if best_k != member[u]:
                member[u] = best_k
                cur = best_ll
                changed += 1
        if log:
            log('  sweep %d: %d changes, ll=%.2f, sizes=%s' % (sw, changed, cur,
                np.bincount(member + 1, minlength=K + 1).tolist()))
        if changed == 0:
            break
    # drop empty groups / relabel
    labs = [k for k in range(K) if (member == k).sum() > 0]
    new = -np.ones_like(member)
    for j, k in enumerate(labs):
        new[member == k] = j
    return new, len(labs), cur


@nb.njit(cache=False)
def transition(P, fm, fP, phi, Qd, pj, sj, p01, p10, nspell):
    D = fm.shape[0]
    U = P.shape[0]
    Gn = P.shape[2]
    tmp = np.zeros(3 * Gn + 2)
    kern = np.zeros(2 * Gn + 1)
    for d in range(D):
        fm[d] = phi[d] * fm[d]
    for d in range(D):
        for e in range(D):
            fP[d, e] = phi[d] * phi[e] * fP[d, e]
        fP[d, d] += Qd[d]
    for u in range(U):
        _jump_transition(P[u], pj, sj, tmp, kern, nspell)
        if nspell == 2:
            for i in range(Gn):
                a0 = P[u, 0, i]
                a1 = P[u, 1, i]
                P[u, 0, i] = (1.0 - p01) * a0 + p10 * a1
                P[u, 1, i] = p01 * a0 + (1.0 - p10) * a1


def read_panel(path):
    d = pd.read_csv(path)
    d = d.sort_values(['unit', 'week'])
    Y = d.pivot(index='unit', columns='week', values='count').values.astype(float)
    E = d.pivot(index='unit', columns='week', values='exposure').values.astype(float)
    weeks = np.sort(d['week'].unique())
    return Y, E, weeks


class Forecaster:
    def __init__(self, history_csv, log=None):
        from scipy.special import gammaln
        Y, E, weeks = read_panel(history_csv)
        self.U = Y.shape[0]
        M, cfg, th, ll = select_and_fit(Y, E, log=log)
        self.cfg, self.th = cfg, th
        beta, prm = build(th, cfg)
        self.beta, self.prm = beta, prm
        member = cfg.get('soft', cfg['member'])
        _, _, st = M.run(beta, member, cfg.get('g', False), cfg.get('K', 0), prm)
        self.st = st
        self.pj = prm.get('pj', 0.0)
        self.sj = max(prm.get('sj', 0.1), 1e-3)
        self.p01 = prm.get('p01', 0.0)
        self.p10 = prm.get('p10', 0.0)
        ys = np.arange(YMAX + 1, dtype=float)
        rr = st['rr']
        self.lgy = np.array([gammaln(ys + r) - gammaln(r) - gammaln(ys + 1) for r in rr])
        self.pred = None
        self.last_logE = np.log(E[:, -1])
        # group-membership weights (columns: groups..., no group); learned online
        self.K = cfg.get('K', 0)
        self.goff = 1 if cfg.get('g', False) else 0
        if self.K > 0:
            if 'soft' in cfg:
                s = np.clip(cfg['soft'], 0.0, 1.0)
            else:
                s = np.zeros((self.U, self.K))
                for u in range(self.U):
                    if cfg['member'][u] >= 0:
                        s[u, cfg['member'][u]] = 1.0
            self.w = np.c_[s, np.clip(1.0 - s.sum(1), 0.0, 1.0)]
            self.w /= self.w.sum(1, keepdims=True)

    def _off(self, week, exposure):
        s = seasonal_design(np.array([float(week)]), 1)[0] @ self.beta
        return np.log(np.maximum(np.asarray(exposure, dtype=float), 1e-12)) + s

    def _predicted_state(self):
        st = self.st
        P = st['P'].copy()
        fm = st['fm'].copy()
        fP = st['fP'].copy()
        transition(P, fm, fP, st['phi'], st['Qd'], self.pj, self.sj, self.p01, self.p10, st['nspell'])
        return P, fm, fP

    def predict(self, week, exposure):
        st = self.st
        P, fm, fP = self._predicted_state()
        off = self._off(week, exposure)
        if self.K == 0:
            out = np.zeros((self.U, YMAX + 1))
            predictive_pmf(P, st['cen'], off, fm, fP, st['load'], st['rr'], st['nspell'], self.lgy, out,
                           np.ones(self.U, dtype=np.int64))
            outs = None
        else:
            # mixture over the possible group memberships of each unit
            D = st['load'].shape[1]
            out = np.zeros((self.U, YMAX + 1))
            outs = []
            for o in range(self.K + 1):
                lo_ = np.zeros((self.U, D))
                if self.goff:
                    lo_[:, 0] = 1.0
                if o < self.K:
                    lo_[:, self.goff + o] = 1.0
                mask = (self.w[:, o] > 1e-6).astype(np.int64)
                oo = np.zeros((self.U, YMAX + 1))
                if mask.any():
                    predictive_pmf(P, st['cen'], off, fm, fP, lo_, st['rr'], st['nspell'], self.lgy, oo, mask)
                    sm = oo.sum(1, keepdims=True)
                    oo = np.where(sm > 0, oo / np.maximum(sm, 1e-300), 0.0)
                outs.append((mask, oo))
                out += self.w[:, o:o + 1] * oo
        out = np.maximum(out, 1e-300)
        out /= out.sum(1, keepdims=True)
        self.pred = (week, P, fm, fP, off, outs)
        self.last_logE = np.log(np.maximum(np.asarray(exposure, dtype=float), 1e-12))
        return out

    def update(self, week, counts):
        st = self.st
        outs = None
        if self.pred is not None and self.pred[0] == week:
            _, P, fm, fP, off, outs = self.pred
        else:
            P, fm, fP = self._predicted_state()
            off = self._off(week, np.exp(self.last_logE))
        if self.K > 0 and outs is not None:
            # Bayesian update of the membership weights with this week's counts
            yi = np.clip(np.asarray(counts, dtype=np.int64), 0, YMAX)
            lik = np.ones((self.U, self.K + 1))
            for o, (mask, oo) in enumerate(outs):
                lik[:, o] = np.where(mask > 0, oo[np.arange(self.U), yi], 0.0)
            act = self.w > 1e-6
            lik = np.where(act, lik, 0.0)
            ok = (lik * self.w).sum(1) > 0
            nw = self.w * lik
            nw[ok] /= nw[ok].sum(1, keepdims=True)
            self.w[ok] = nw[ok]
            st['load'][:, self.goff:self.goff + self.K] = self.w[:, :self.K]
        y = np.asarray(counts, dtype=float).reshape(self.U, 1)
        off = np.asarray(off, dtype=float).reshape(self.U, 1)
        sc = np.zeros((self.U, 1))
        filter_run(np.ascontiguousarray(y), np.ascontiguousarray(off), st['cen'], P, fm, fP, st['load'],
                   0, 1, st['rr'], st['nspell'], self.p01, self.p10, st['phi'], st['Qd'],
                   self.pj, self.sj, 0, sc, 0, np.zeros((2, self.U, 1)))
        st['P'], st['fm'], st['fP'] = P, fm, fP
        self.pred = None


# ----------------------------------------------------------------------------
# Gaussian (log-residual) group analysis: membership and number of groups
# ----------------------------------------------------------------------------
@nb.njit(cache=False)
def _kf_gain(A, B, phi, q):
    """Log-likelihood gain of a group with AR(1) shock (phi, innovation var q) for
    members whose per-week precision sum is A[t] and precision-weighted sum B[t],
    relative to the same members without a shock."""
    T = A.shape[0]
    m = 0.0
    P = q / (1.0 - phi * phi)
    g = 0.0
    for t in range(T):
        if t > 0:
            m = phi * m
            P = phi * phi * P + q
        a = A[t]
        if a <= 0.0:
            continue
        zb = B[t] / a
        S = P + 1.0 / a
        e = zb - m
        g += -0.5 * (math.log(2 * math.pi * S) + e * e / S)
        g += 0.5 * B[t] * B[t] / a + 0.5 * math.log(2 * math.pi / a)
        K = P / S
        m = m + K * e
        P = (1.0 - K) * P
    return g


@nb.njit(cache=False)
def _sweep_gauss(W, WZ, member, K, phi, q, nsweep):
    U, T = W.shape
    A = np.zeros((K, T))
    B = np.zeros((K, T))
    for u in range(U):
        k = member[u]
        if k >= 0:
            for t in range(T):
                A[k, t] += W[u, t]
                B[k, t] += WZ[u, t]
    base = np.zeros(K)
    for k in range(K):
        base[k] = _kf_gain(A[k], B[k], phi, q)
    A2 = np.zeros(T)
    B2 = np.zeros(T)
    for sw in range(nsweep):
        changed = 0
        for u in range(U):
            k0 = member[u]
            if k0 >= 0:
                for t in range(T):
                    A[k0, t] -= W[u, t]
                    B[k0, t] -= WZ[u, t]
                base[k0] = _kf_gain(A[k0], B[k0], phi, q)
            best = 0.0
            bk = -1
            for k in range(K):
                for t in range(T):
                    A2[t] = A[k, t] + W[u, t]
                    B2[t] = B[k, t] + WZ[u, t]
                d = _kf_gain(A2, B2, phi, q) - base[k]
                if d > best:
                    best = d
                    bk = k
            member[u] = bk
            if bk != k0:
                changed += 1
            if bk >= 0:
                for t in range(T):
                    A[bk, t] += W[u, t]
                    B[bk, t] += WZ[u, t]
                base[bk] = _kf_gain(A[bk], B[bk], phi, q)
        if changed == 0:
            break
    tot = 0.0
    for k in range(K):
        tot += base[k]
    return tot


@nb.njit(cache=False)
def _soft_gauss(W, WZ, member, K, phi, q):
    U, T = W.shape
    A = np.zeros((K, T))
    B = np.zeros((K, T))
    for u in range(U):
        k = member[u]
        if k >= 0:
            for t in range(T):
                A[k, t] += W[u, t]
                B[k, t] += WZ[u, t]
    S = np.zeros((U, K))
    A2 = np.zeros(T)
    B2 = np.zeros(T)
    A3 = np.zeros(T)
    B3 = np.zeros(T)
    dl = np.zeros(K + 1)
    for u in range(U):
        k0 = member[u]
        for k in range(K):
            for t in range(T):
                A3[t] = A[k, t]
                B3[t] = B[k, t]
                if k == k0:
                    A3[t] -= W[u, t]
                    B3[t] -= WZ[u, t]
                A2[t] = A3[t] + W[u, t]
                B2[t] = B3[t] + WZ[u, t]
            dl[k] = _kf_gain(A2, B2, phi, q) - _kf_gain(A3, B3, phi, q)
        dl[K] = 0.0
        mx = dl.max()
        tot = 0.0
        for k in range(K + 1):
            dl[k] = math.exp(dl[k] - mx)
            tot += dl[k]
        for k in range(K):
            S[u, k] = dl[k] / tot
    return S


def _total_gain(W, WZ, member, K, phi, q):
    tot = 0.0
    for k in range(K):
        m = member == k
        if m.sum() > 0:
            tot += _kf_gain(W[m].sum(0), WZ[m].sum(0), phi, q)
    return tot


PHI_GRID = np.array([0.6, 0.7, 0.78, 0.84, 0.88, 0.92, 0.95])
SIG_GRID = np.exp(np.linspace(np.log(0.008), np.log(0.2), 15))


@nb.njit(cache=False)
def _joint_ll(WS, BS, A, B, K, use_g, phig, qg, phih, qh):
    """Gaussian log-likelihood (up to membership-independent terms) of log residuals
    under a common AR(1) shock (optional) + K group AR(1) shocks.  A[k,t], B[k,t] are
    the precision and precision-weighted sums of group k; WS, BS the totals over all
    units.  Group pseudo-observations are processed as sequential scalar updates."""
    T = WS.shape[0]
    off = 1 if use_g else 0
    D = K + off
    if D == 0:
        return 0.0
    phi = np.zeros(D)
    q = np.zeros(D)
    if use_g:
        phi[0] = phig
        q[0] = qg
    for k in range(K):
        phi[off + k] = phih
        q[off + k] = qh
    m = np.zeros(D)
    P = np.zeros((D, D))
    for d in range(D):
        P[d, d] = q[d] / (1.0 - phi[d] * phi[d])
    Pa = np.zeros(D)
    LL = 0.0
    l2pi = math.log(2.0 * math.pi)
    for t in range(T):
        if t > 0:
            for d in range(D):
                m[d] = phi[d] * m[d]
            for d in range(D):
                for e in range(D):
                    P[d, e] = phi[d] * phi[e] * P[d, e]
                P[d, d] += q[d]
        an = WS[t]
        bn = BS[t]
        for j in range(K + 1):
            if j < K:
                a = A[j, t]
                bb = B[j, t]
                an -= a
                bn -= bb
                i1 = off + j
            else:
                if not use_g:
                    break
                a = an
                bb = bn
                i1 = -1
            if a <= 1e-12:
                continue
            r = 1.0 / a
            zb = bb / a
            # loading: g (index 0) if use_g, group index i1 if i1 >= 0
            for d in range(D):
                v = 0.0
                if use_g:
                    v += P[d, 0]
                if i1 >= 0:
                    v += P[d, i1]
                Pa[d] = v
            pred = 0.0
            S = r
            if use_g:
                pred += m[0]
                S += Pa[0]
            if i1 >= 0:
                pred += m[i1]
                S += Pa[i1]
            e_ = zb - pred
            LL += -0.5 * (l2pi + math.log(S) + e_ * e_ / S) + 0.5 * bb * bb / a + 0.5 * (l2pi - math.log(a))
            for d in range(D):
                m[d] += Pa[d] * e_ / S
            for d in range(D):
                for e in range(D):
                    P[d, e] -= Pa[d] * Pa[e] / S
    return LL


@nb.njit(cache=False)
def _group_sums(W, WZ, member, K):
    U, T = W.shape
    A = np.zeros((K, T))
    B = np.zeros((K, T))
    for u in range(U):
        k = member[u]
        if k >= 0:
            for t in range(T):
                A[k, t] += W[u, t]
                B[k, t] += WZ[u, t]
    return A, B


@nb.njit(cache=False)
def _sweep_joint(W, WZ, WS, BS, member, K, use_g, phig, qg, phih, qh, nsweep, soft_out):
    """Greedy unit re-assignment; the last pass only computes soft assignment weights."""
    U, T = W.shape
    A, B = _group_sums(W, WZ, member, K)
    lls = np.zeros(K + 1)
    sw = 0
    final = False
    while True:
        if sw >= nsweep:
            final = True
        changed = 0
        for u in range(U):
            k0 = member[u]
            if k0 >= 0:
                for t in range(T):
                    A[k0, t] -= W[u, t]
                    B[k0, t] -= WZ[u, t]
            lls[K] = _joint_ll(WS, BS, A, B, K, use_g, phig, qg, phih, qh)
            for k in range(K):
                for t in range(T):
                    A[k, t] += W[u, t]
                    B[k, t] += WZ[u, t]
                lls[k] = _joint_ll(WS, BS, A, B, K, use_g, phig, qg, phih, qh)
                for t in range(T):
                    A[k, t] -= W[u, t]
                    B[k, t] -= WZ[u, t]
            if final:
                mx = lls.max()
                for k in range(K + 1):
                    soft_out[u, k] = lls[k] - mx
                bk = k0
            else:
                bk = -1
                best = lls[K]
                for k in range(K):
                    if lls[k] > best + 1e-9:
                        best = lls[k]
                        bk = k
                if k0 >= 0 and lls[k0] >= best - 1e-9:
                    bk = k0
            if bk >= 0:
                for t in range(T):
                    A[bk, t] += W[u, t]
                    B[bk, t] += WZ[u, t]
            if bk != k0:
                changed += 1
            member[u] = bk
        if final:
            break
        sw += 1
        if changed == 0:
            final = True
    return _joint_ll(WS, BS, A, B, K, use_g, phig, qg, phih, qh)


def _soft_from_ll(lrel, iters=50):
    """Posterior membership weights with mixing proportions estimated by EM.
    lrel[u, k]: relative log-likelihood of unit u in group k (last column: no group)."""
    U, K1 = lrel.shape
    pi = np.full(K1, 1.0 / K1)
    for it in range(iters):
        a = lrel + np.log(np.maximum(pi, 1e-6))[None, :]
        a = np.exp(a - a.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        pi = a.mean(0)
    return a[:, :-1]


def _relabel(mem, K):
    labs = [k for k in range(K) if (mem == k).sum() > 0]
    new = -np.ones(len(mem), dtype=np.int64)
    for j, k in enumerate(labs):
        new[mem == k] = j
    return new, len(labs), labs


def gauss_groups(z, tau2, Kmax=6, log=None, Ks=None, use_g=False, phig=0.8, sg=0.0):
    """Number of groups and membership from the Gaussian log-residual model.
    Returns list of (K, gain, member, phi, sig, soft) for K in Ks (default 1..Kmax)."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.cluster.vq import kmeans2
    U, T = z.shape
    W = 1.0 / tau2
    WZ = z * W
    WS = W.sum(0)
    BS = WZ.sum(0)
    Z0 = np.zeros((0, T))
    ll0 = _joint_ll(WS, BS, Z0, Z0, 0, use_g, phig, sg * sg, 0.8, 1e-4)
    if use_g:
        for ph in PHI_GRID:
            for s_ in SIG_GRID:
                v = _joint_ll(WS, BS, Z0, Z0, 0, True, ph, s_ * s_, 0.8, 1e-4)
                if v > ll0:
                    ll0, phig, sg = v, ph, s_
    # smoothed-residual correlation for initialisation
    ker = np.ones(6) / 6
    Mv = np.array([np.convolve(z[u], ker, 'valid') for u in range(U)])
    Mv = Mv - Mv.mean(1, keepdims=True)
    if use_g:
        Mv = Mv - Mv.mean(0, keepdims=True)
    C = np.corrcoef(Mv)
    D = np.clip(1 - C, 0, 2)
    iu = np.triu_indices(U, 1)
    Lk = linkage(D[iu], 'average')
    ev, V = np.linalg.eigh(C)
    V = V[:, ::-1]

    def fit_params_grid(mem, K, pg, sgg):
        A, B = _group_sums(W, WZ, mem, K)
        best = None
        for ph in PHI_GRID:
            for s_ in SIG_GRID:
                g = _joint_ll(WS, BS, A, B, K, use_g, pg, sgg * sgg, ph, s_ * s_)
                if best is None or g > best[0]:
                    best = (g, ph, s_)
        phi, sig = best[1], best[2]
        if use_g:
            best = None
            for ph in PHI_GRID:
                for s_ in SIG_GRID:
                    g = _joint_ll(WS, BS, A, B, K, use_g, ph, s_ * s_, phi, sig * sig)
                    if best is None or g > best[0]:
                        best = (g, ph, s_)
            pg, sgg = best[1], best[2]
        return phi, sig, pg, sgg

    def optimise(mem, K):
        phi, sig, pg, sgg = 0.85, 0.04, phig, sg
        soft = np.zeros((U, K + 1))
        tot = -1e300
        for it in range(3):
            phi, sig, pg, sgg = fit_params_grid(mem, K, pg, sgg)
            mem2 = mem.copy()
            tot = _sweep_joint(W, WZ, WS, BS, mem2, K, use_g, pg, sgg * sgg, phi, sig * sig, 8, soft)
            same = np.array_equal(mem2, mem)
            mem = mem2
            if same:
                break
        return tot, mem, phi, sig, soft

    def inits(K, prev):
        res = []
        if K == 1:
            lab = fcluster(Lk, 2, 'maxclust') - 1
            for k in range(2):
                if (lab == k).sum() >= 2:
                    res.append(np.where(lab == k, 0, -1).astype(np.int64))
            v = V[:, 0] * np.sign(V[:, 0].sum() + 1e-12)
            res.append(np.where(v > np.median(v), 0, -1).astype(np.int64))
            return res
        res.append((fcluster(Lk, K, 'maxclust') - 1).astype(np.int64))
        X = V[:, :K] / np.maximum(np.linalg.norm(V[:, :K], axis=1, keepdims=True), 1e-12)
        for seed in range(3):
            try:
                _, lab = kmeans2(X, K, minit='++', seed=seed)
                res.append(lab.astype(np.int64))
            except Exception:
                pass
        if prev is not None:
            pm, pK = prev
            # bisect each sizeable group of the previous solution
            for k in range(pK):
                idx = np.where(pm == k)[0]
                if len(idx) < 4:
                    continue
                sub = C[np.ix_(idx, idx)]
                w_, v_ = np.linalg.eigh(sub)
                vv = v_[:, -2] if len(idx) > 2 else v_[:, -1]
                new = pm.copy()
                new[idx[vv > 0]] = pK
                res.append(new)
            # promote unassigned units to a new group
            idx = np.where(pm < 0)[0]
            if len(idx) >= 2:
                new = pm.copy()
                new[idx] = pK
                res.append(new)
        return res

    out = []
    prev = None
    Klist = list(range(1, Kmax + 1)) if Ks is None else list(Ks)
    for K in range(1, max(Klist) + 1):
        best = None
        for mem0 in inits(K, prev):
            r = optimise(mem0.copy(), K)
            if best is None or r[0] > best[0]:
                best = r
        tot, mem, phi, sig, lrel = best
        new, Kn, labs = _relabel(mem, K)
        soft = _soft_from_ll(lrel[:, labs + [K]]) if Kn > 0 else np.zeros((U, 0))
        prev = (new, Kn)
        if K in Klist:
            gain = tot - ll0
            out.append((Kn, gain, new, phi, sig, soft))
            if log:
                log('  gauss K=%d -> %d groups, gain=%.2f phi=%.2f sig=%.3f sizes=%s' % (
                    K, Kn, gain, phi, sig, np.bincount(new + 1, minlength=Kn + 1).tolist()))
    return out


def residuals_for_groups(M, th, cfg, burn=26):
    beta, prm = build(th, cfg)
    member = cfg.get('soft', cfg.get('member'))
    if member is None:
        member = -np.ones(M.U, dtype=np.int64)
    M.run(beta, member, cfg.get('g', False), cfg.get('K', 0), prm, scores=True, mom_exclude_groups=True)
    ey = M.pmo[0]
    vy = M.pmo[1]
    z = np.log(M.Y + 0.5) - np.log(ey + 0.5)
    tau2 = vy / (ey + 0.5) ** 2
    z = z[:, burn:]
    tau2 = tau2[:, burn:]
    z = z - (z / tau2).sum(1, keepdims=True) / (1 / tau2).sum(1, keepdims=True)
    # robustify: winsorise standardised residuals
    sd = np.sqrt(tau2)
    z = np.clip(z, -3.0 * sd, 3.0 * sd)
    return z, tau2


def choose_K(out, pen0=20.0, pen1=6.0):
    best = (0.0, 0, None, None, None, None)
    for K, gain, mem, phi, sig, soft in out:
        if K == 0:
            continue
        sc = gain - pen0 - pen1 * K
        if sc > best[0]:
            best = (sc, K, mem, phi, sig, soft)
    return best


def _gargs(th, cfg):
    if cfg.get('g'):
        return dict(use_g=True, phig=_expit(th['lphig']), sg=math.exp(th['lsg']))
    return dict(use_g=False)


def _free_of(c):
    f = ['lr0']
    for key in ('spell', 'g', 'jump'):
        if c.get(key):
            f += GROUP_NAMES[key]
    if c.get('K', 0) > 0:
        f += GROUP_NAMES['K']
    return f


def select_and_fit(Y, E, log=None, thr=6.0, budget=300.0):
    """Forward selection of the four structures by filter likelihood, then joint refit.
    `budget` (seconds) shortens the optional refinement steps on slow machines."""
    import time
    t0 = time.time()

    def L(s):
        if log:
            log('%s  (%.0fs)' % (s, time.time() - t0))

    def left():
        return budget - (time.time() - t0)

    def gthr(K):
        return 8.0 + 4.0 * K

    M = Model(Y, E)
    U = M.U
    b, mu = base_glm(Y, E)
    th = dict(DEFAULTS)
    th['b0'], th['b1'] = float(b[0]), float(b[1])
    none = -np.ones(U, dtype=np.int64)
    cfg = dict(member=none, K=0)
    th, ll = fit_params(M, cfg, th, ['lr0'], maxiter=20)
    L('base ll=%.2f' % ll)
    # --- forward steps for the common shock and the per-unit structures
    for key in ('g', 'spell', 'jump'):
        c2 = dict(cfg)
        c2[key] = True
        th2, ll2 = fit_params(M, c2, th, ['lr0'] + GROUP_NAMES[key], maxiter=25)
        L('%s: dll=%.2f' % (key, ll2 - ll))
        if ll2 - ll > thr:
            cfg, th, ll = c2, th2, ll2
    cfg = drop_degenerate(cfg, th)
    # --- groups (membership from Gaussian log-residual analysis)
    z, tau2 = residuals_for_groups(M, th, cfg)
    out = gauss_groups(z, tau2, log=log, **_gargs(th, cfg))
    sc, K, mem, phi, sig, soft = choose_K(out)
    L('gauss choice K=%d' % K)
    if K > 0:
        c2 = dict(cfg, K=K, member=mem)
        if SOFT:
            c2['soft'] = soft
        th2 = dict(th)
        th2['lphih'] = _logit(min(phi, 0.98))
        th2['lsh'] = math.log(sig)
        th2, ll2 = fit_params(M, c2, th2, ['lr0'] + GROUP_NAMES['K'], maxiter=25)
        L('groups K=%d: dll=%.2f' % (K, ll2 - ll))
        if ll2 - ll > gthr(K):
            cfg, th, ll = c2, th2, ll2
            # structures accepted before the groups may only have stood in for them
            for key in ('g', 'spell', 'jump'):
                if not cfg.get(key):
                    continue
                c3 = dict(cfg)
                c3[key] = False
                th3, ll3 = fit_params(M, c3, th, ['lr0'] + GROUP_NAMES['K'], maxiter=15)
                L('  drop %s: dll=%.2f' % (key, ll - ll3))
                if ll - ll3 < thr:
                    cfg, th, ll = drop_degenerate(c3, th3), th3, ll3
            # refine membership / number of groups from residuals of the group model
            for rep in range(2):
                if left() < 120:
                    break
                z, tau2 = residuals_for_groups(M, th, cfg)
                Kc = cfg['K']
                o2 = gauss_groups(z, tau2, log=log, Ks=sorted(set([max(1, Kc - 1), Kc, Kc + 1])),
                                  **_gargs(th, cfg))
                sc2, K2, mem2, phi2, sig2, soft2 = choose_K(o2)
                if K2 == 0 or (K2 == Kc and np.array_equal(mem2, cfg['member'])):
                    break
                c4 = dict(cfg, K=K2, member=mem2)
                if SOFT:
                    c4['soft'] = soft2
                th4, ll4 = fit_params(M, c4, th, ['lr0'] + GROUP_NAMES['K'], maxiter=15)
                L('  refined K=%d: dll=%.2f' % (K2, ll4 - ll))
                if ll4 > ll + (4.0 * (K2 - Kc) if K2 > Kc else 0.0):
                    cfg, th, ll = c4, th4, ll4
                else:
                    break
    # --- joint refit of all hyper-parameters (incl. seasonal)
    cfg = drop_degenerate(cfg, th)
    free = ['b0', 'b1'] + _free_of(cfg)
    mi = 20 if left() > 150 else (8 if left() > 60 else 0)
    if mi > 0:
        th, ll = fit_params(M, cfg, th, free, maxiter=mi)
    cfg2 = drop_degenerate(cfg, th)
    if _sig(cfg2) != _sig(cfg):
        cfg = cfg2
        th, ll = fit_params(M, cfg, th, _free_of(cfg), maxiter=10 if left() > 60 else 3)
    L('final ll=%.2f cfg=%s' % (ll, {k: v for k, v in cfg.items() if k != 'member'}))
    return M, cfg, th, ll


def _sig(c):
    return tuple(sorted((k, bool(v) if k != 'K' else int(v)) for k, v in c.items() if k not in ('member', 'soft')))


def drop_degenerate(cfg, th):
    beta, prm = build(th, cfg)
    c = dict(cfg)
    if c.get('g') and prm['sg'] / math.sqrt(1 - prm['phig'] ** 2) < 0.01:
        c['g'] = False
    if c.get('K', 0) > 0 and prm['sh'] / math.sqrt(1 - prm['phih'] ** 2) < 0.01:
        c['K'] = 0
        c['member'] = -np.ones_like(c['member'])
        c.pop('soft', None)
    if c.get('spell'):
        frac = prm['p01'] / (prm['p01'] + prm['p10'])
        if prm['r1'] > 0.85 * prm['r0'] or frac < 0.003:
            c['spell'] = False
    if c.get('jump') and 52 * prm['pj'] * prm['sj'] ** 2 < 1e-4:
        c['jump'] = False
    for k in ('g', 'spell', 'jump'):
        if k in c and not c[k]:
            del c[k]
    if c.get('K', 0) == 0:
        c['K'] = 0
    return c
