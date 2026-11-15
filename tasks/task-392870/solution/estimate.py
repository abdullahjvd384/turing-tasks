"""Reference estimator for news-spike-reflexivity (#392870).

Latent structure (one role per trade and sweep):
  0  base exogenous primary trade: Cox process, rate L_i(t) phi_i(hour), L_i = C D_i, each factor a Markov
     refresh process on a log grid with 60-s steps; phi_i a 24-bin daily profile;
  3  news-driven primary trade: member of a latent NEWS EVENT e (time tau_e, unrecorded) that evokes
     Poisson(E_e a_i) decisions on instrument i at delays from one profile psi (non-increasing histogram on
     [0, 1800] s); event sizes E are integrated out against a Gamma(alpha, alpha) law (collapsed sampler: an
     existing event with n other members has predictive weight (alpha + n) / (alpha + Lambda_e) a_i psi(lag),
     a new event nu a_i (alpha / (alpha + Lambda))^(alpha + 1) Psi(available)); empty events vanish;
  2  evoked primary trade, parent an earlier trade within 600 s: (1 + kappa b_l) B[i][j] g_j(lag), g_j the stated
     truncated power law and b_l = 1 if the parent lies within 600 s after a news event (the stated after-news
     window), else 0;
  1  leg: later trade 0.01-2 s after an earlier primary of its decision (Janossy ratio of an unrestricted size
     law p_n, n <= 15, leg-instrument matrix q, delay histogram h); legs never lead legs.
Cause inheritance: a leg has its primary's cause (base exogenous, endogenous or news). News event times are
re-sampled on a grid given their members after every sweep.

The window flags b_l follow the current event times; an event-time update carries the change of the evocation
likelihood of every trade whose flag it flips (births and deaths inside the role sweep use the flags of the start
of the sweep, an approximation measured in the README).
Fit: stochastic EM. M-step per sweep: factor paths by FFBS from the base exogenous primaries, daily profile,
(c_j, gamma_j) with B profiled out, B and kappa (closed-form alternation), burst law, news rate nu, loadings a,
size shape alpha, profile psi.
Scored (averages over the second half of the sweeps):
  branching_matrix[i][j] = endogenous instrument-i trades (evoked primaries and their legs) whose parent is of
                           instrument j, divided by the kernel mass of the instrument-j trades outside the
                           after-news windows plus (1 + kappa) times that of the ones inside (the calm-market A);
  endogenous_fraction, news_fraction: Rao-Blackwellised probabilities that a trade's decision is evoked / news.

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import math

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.special import gammaln

D = 3
CUT = 600.0
NCUT = 1800.0
DAY = 86400.0
LEG_A, LEG_B = 0.0085, 2.0015
NLEG = 15
HL = 8
DT = 60.0
QL = 37
LOGR = 2.7
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
PSI_MAX = 1.0 / 30.0
NEWS_WINDOW = 600.0
K_HI = 1.0
KAPPA_INIT = 0.3
PSI_EDGES = np.array([0.0, 10, 20, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1080, 1440, 1800])
NPB = PSI_EDGES.shape[0] - 1
SWEEPS = 300
B_INIT = 0.05
PJ_MAX = DT / 1200.0          # stated persistence: corr(L(t), L(t + u)) >= 1 - u / 1200
EVCAP = 40000


@njit(cache=False)
def neighbours(t):
    N = t.shape[0]
    bp = np.zeros(N + 1, np.int64)
    lo = 0
    for k in range(N):
        while t[k] - t[lo] > CUT:
            lo += 1
        bp[k + 1] = bp[k] + (k - lo)
    bi = np.empty(bp[N], np.int64); bl = np.empty(bp[N])
    lo = 0; w = 0
    for k in range(N):
        while t[k] - t[lo] > CUT:
            lo += 1
        for l in range(k - 1, lo - 1, -1):
            bi[w] = l; bl[w] = t[k] - t[l]; w += 1
    fe = np.empty(N, np.int64)
    e = 0
    for k in range(N):
        if e <= k:
            e = k + 1
        while e < N and t[e] - t[k] <= LEG_B:
            e += 1
        fe[k] = e
    return bp, bi, bl, fe


@njit(cache=False)
def lomax_pdf(s, c, g):
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    return g / (c * z) * (1.0 + s / c) ** (-1.0 - g)


@njit(cache=False)
def lomax_mass(x, c, g):
    if x >= CUT:
        return 1.0
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    return (1.0 - (1.0 + x / c) ** (-g)) / z


@njit(cache=False)
def psi_at(u, edges, dens):
    if u < 0.0 or u > NCUT:
        return 0.0
    b = 0
    while b < dens.shape[0] - 1 and u >= edges[b + 1]:
        b += 1
    return dens[b]


@njit(cache=False)
def psi_cdf(x, edges, dens):
    if x <= 0.0:
        return 0.0
    v = 0.0
    for b in range(dens.shape[0]):
        if x >= edges[b + 1]:
            v += dens[b] * (edges[b + 1] - edges[b])
        else:
            v += dens[b] * (x - edges[b])
            break
    return min(v, 1.0)


@njit(cache=False)
def psi_draw(umax, edges, dens, r1, r2):
    """A lag from psi restricted to [0, umax]."""
    tot = psi_cdf(umax, edges, dens)
    x = r1 * tot; acc = 0.0
    for b in range(dens.shape[0]):
        lo = edges[b]; hi = min(edges[b + 1], umax)
        if hi <= lo:
            break
        m = dens[b] * (hi - lo)
        if x <= acc + m or hi >= umax:
            return lo + r2 * (hi - lo)
        acc += m
    return umax * r2


@njit(cache=False)
def ev_insert(st, sid, nalive, tau, e):
    """Insert event e with time tau into the sorted arrays (st times, sid ids); returns the new count."""
    pos = nalive
    while pos > 0 and st[pos - 1] > tau:
        st[pos] = st[pos - 1]; sid[pos] = sid[pos - 1]; pos -= 1
    st[pos] = tau; sid[pos] = e
    return nalive + 1


@njit(cache=False)
def ev_remove(st, sid, nalive, e):
    pos = 0
    while pos < nalive and sid[pos] != e:
        pos += 1
    for x in range(pos, nalive - 1):
        st[x] = st[x + 1]; sid[x] = sid[x + 1]
    return nalive - 1


@njit(cache=False)
def lam_of(tau, T, a, edges, dens):
    """Expected number of recorded members of an event at tau per unit size (censoring at the record end)."""
    return (a[0] + a[1] + a[2]) * psi_cdf(min(NCUT, T - tau), edges, dens)


@njit(cache=False)
def sweep(t, c, step, hb, bp, bi, bl, fe, T, lev, phi, B, kc, kg, p, q, h, bursts, inherit, news,
          nu, alpha, a, edges, dens, lab, par, nleg, nch, cause, evid, ev_t, ev_n, ev_free, nfree,
          st, sid, nal, u, u2, u3, pendE, pendN, frozen, bst, kap):
    """One Gibbs pass over the roles in time order (trades with frozen[k] keep their role). Returns (nfree, nal)."""
    N = t.shape[0]
    hw = (LEG_B - LEG_A) / HL
    R = np.zeros(NLEG + 1)
    for n in range(NLEG):
        R[n] = (n + 1) * p[n + 1] / max(p[n], 1e-300)
    MAXC = 8192
    lw = np.empty(MAXC); kd = np.empty(MAXC, np.int64); wh = np.empty(MAXC, np.int64); zc = np.empty(MAXC, np.int64)
    asum = a[0] + a[1] + a[2]
    for k in range(N):
        i = c[k]; tk = t[k]
        if frozen[k]:
            pendE[k] = 0.0; pendN[k] = 1.0
            continue
        # remove k from its current role
        if lab[k] == 1:
            nleg[par[k]] -= 1
        elif lab[k] == 2:
            nch[par[k], i] -= 1
        elif lab[k] == 3:
            e = evid[k]
            ev_n[e] -= 1
            if ev_n[e] == 0:
                nal = ev_remove(st, sid, nal, e)
                ev_free[nfree] = e; nfree += 1
            evid[k] = -1
        lead = nleg[k] > 0
        p0 = 0.0 if lead else math.log(max(p[0], 1e-300))
        m = 0
        lw[m] = math.log(max(lev[i, step[k]] * phi[i, hb[k]], 1e-300)) + p0
        kd[m] = 0; wh[m] = -1; zc[m] = 0; m += 1
        if news:
            # existing events with tau in [tk - NCUT, tk]
            lo = 0; hi = nal
            while lo < hi:
                mid = (lo + hi) // 2
                if st[mid] < tk - NCUT:
                    lo = mid + 1
                else:
                    hi = mid
            x = lo
            while x < nal and st[x] <= tk and m < MAXC - 4:
                e = sid[x]
                ps = psi_at(tk - st[x], edges, dens)
                if ps > 0.0:
                    lam = lam_of(st[x], T, a, edges, dens)
                    lw[m] = math.log((alpha + ev_n[e]) / (alpha + lam) * a[i] * ps) + p0
                    kd[m] = 3; wh[m] = e; zc[m] = 2; m += 1
                x += 1
            # a new event
            lam = lam_of(tk, T, a, edges, dens)
            av = psi_cdf(min(NCUT, tk), edges, dens)
            if av > 0.0:
                lw[m] = math.log(nu * a[i] * av) + (alpha + 1.0) * math.log(alpha / (alpha + lam)) + p0
                kd[m] = 4; wh[m] = -1; zc[m] = 2; m += 1
        for pp in range(bp[k], bp[k + 1]):
            if m >= MAXC - 2:
                break
            l = bi[pp]; s = bl[pp]; j = c[l]
            b = B[i, j] * (1.0 + kap * bst[l])
            if b > 0.0:
                lw[m] = math.log(b * lomax_pdf(s, kc[j], kg[j])) + p0
                kd[m] = 2; wh[m] = l; zc[m] = 1; m += 1
            if bursts and (not lead) and s >= LEG_A and s <= LEG_B and lab[l] != 1 and nleg[l] < NLEG:
                bb = min(int((s - LEG_A) / hw), HL - 1)
                v = R[nleg[l]] * q[j, i] * h[bb] / hw
                if v > 0.0:
                    z = cause[l] if inherit else 0
                    lw[m] = math.log(v)
                    kd[m] = 1; wh[m] = l; zc[m] = z; m += 1
        top = lw[0]
        for r in range(1, m):
            if lw[r] > top:
                top = lw[r]
        tot = 0.0; ten = 0.0; tnw = 0.0
        for r in range(m):
            v = math.exp(lw[r] - top); lw[r] = v; tot += v
            if zc[r] == 1:
                ten += v
            elif zc[r] == 2:
                tnw += v
        pendE[k] = ten / tot; pendN[k] = tnw / tot
        x = u[k] * tot; acc = 0.0; s_ = m - 1
        for r in range(m):
            acc += lw[r]
            if x <= acc:
                s_ = r; break
        kind = kd[s_]
        if kind == 4:
            e = ev_free[nfree - 1]; nfree -= 1
            tau = tk - psi_draw(min(NCUT, tk), edges, dens, u2[k], u3[k])
            ev_t[e] = tau; ev_n[e] = 0
            nal = ev_insert(st, sid, nal, tau, e)
            kind = 3; wh[s_] = e
        lab[k] = kind; cause[k] = zc[s_]
        if kind == 1:
            par[k] = wh[s_]; nleg[wh[s_]] += 1
        elif kind == 2:
            par[k] = wh[s_]; nch[wh[s_], i] += 1
        elif kind == 3:
            par[k] = -1; evid[k] = wh[s_]; ev_n[wh[s_]] += 1
        else:
            par[k] = -1
        if inherit and nleg[k] > 0:
            for y in range(k + 1, fe[k]):
                if lab[y] == 1 and par[y] == k:
                    cause[y] = cause[k]
    return nfree, nal


@njit(cache=False)
def coverage(t, st, nal, cov):
    """cov[l] = number of current events whose after-news window (tau, tau + NEWS_WINDOW] holds trade l."""
    cov[:] = 0
    N = t.shape[0]
    for x in range(nal):
        tau = st[x]
        lo = np.searchsorted(t, tau, side="right")
        hi = np.searchsorted(t, tau + NEWS_WINDOW, side="right")
        for l in range(lo, min(hi, N)):
            cov[l] += 1


@njit(cache=False)
def tau_update(t, order, start, cnt_e, ids, ev_t, T, alpha, a, edges, dens, st, sid, nal, ur, uj,
               cov, nkid, fmass, kap):
    """Re-sample every event time on a grid given its members (members of event ids[g] are
    order[start[g]:start[g] + cnt_e[g]]). The weight of a time also carries, for every trade l whose after-news flag
    it changes, nkid[l] log(1 + kappa) - kappa fmass[l] (nkid: decisions evoked by l, fmass: its expected number
    without boost); cov is kept current."""
    N = t.shape[0]
    lk = math.log(1.0 + kap)
    for g in range(ids.shape[0]):
        e = ids[g]
        # remove this event's coverage
        lo0 = np.searchsorted(t, ev_t[e], side="right")
        hi0 = min(np.searchsorted(t, ev_t[e] + NEWS_WINDOW, side="right"), N)
        for l in range(lo0, hi0):
            cov[l] -= 1
        lo_t = 0.0; hi_t = 1e300
        for x in range(start[g], start[g] + cnt_e[g]):
            tm = t[order[x]]
            if tm - NCUT > lo_t:
                lo_t = tm - NCUT
            if tm < hi_t:
                hi_t = tm
        if hi_t <= lo_t:
            for l in range(lo0, hi0):
                cov[l] += 1
            continue
        ng = 120
        width = (hi_t - lo_t) / ng
        if width < 0.25:
            ng = max(int((hi_t - lo_t) / 0.25), 1); width = (hi_t - lo_t) / ng
        w = np.empty(ng); best = -1e300
        n = cnt_e[g]
        for r in range(ng):
            tau = lo_t + (r + 0.5) * width
            v = 0.0
            for x in range(start[g], start[g] + n):
                ps = psi_at(t[order[x]] - tau, edges, dens)
                v += math.log(max(ps, 1e-300))
            v -= (alpha + n) * math.log(alpha + lam_of(tau, T, a, edges, dens))
            if kap > 0.0:
                lo1 = np.searchsorted(t, tau, side="right")
                hi1 = min(np.searchsorted(t, tau + NEWS_WINDOW, side="right"), N)
                for l in range(lo1, hi1):
                    if cov[l] == 0:
                        v += nkid[l] * lk - kap * fmass[l]
            w[r] = v
            if v > best:
                best = v
        tot = 0.0
        for r in range(ng):
            w[r] = math.exp(w[r] - best); tot += w[r]
        x = ur[g] * tot; acc = 0.0; pick = ng - 1
        for r in range(ng):
            acc += w[r]
            if x <= acc:
                pick = r; break
        tau = lo_t + (pick + uj[g]) * width
        nal = ev_remove(st, sid, nal, e)
        ev_t[e] = tau
        nal = ev_insert(st, sid, nal, tau, e)
        lo1 = np.searchsorted(t, tau, side="right")
        hi1 = min(np.searchsorted(t, tau + NEWS_WINDOW, side="right"), N)
        for l in range(lo1, hi1):
            cov[l] += 1
    return nal


@njit(cache=False)
def refresh_ffbs(cnt, E, grid, prior, pj, ua, ub, idx):
    R = cnt.shape[0]; nst = cnt.shape[1]; Q = grid.shape[0]
    lg = np.log(grid)
    F = np.empty((nst, Q))
    nref = 0.0; ss = 0.0; nd = 0.0
    for r in range(R):
        for s in range(nst):
            e = E[r, s]; best = -1e300
            for a_ in range(Q):
                v = cnt[r, s] * lg[a_] - grid[a_] * e
                F[s, a_] = v
                if v > best:
                    best = v
            for a_ in range(Q):
                F[s, a_] = np.exp(F[s, a_] - best)
        z = 0.0
        for a_ in range(Q):
            F[0, a_] *= prior[a_]; z += F[0, a_]
        for a_ in range(Q):
            F[0, a_] /= z
        for s in range(1, nst):
            z = 0.0
            for a_ in range(Q):
                F[s, a_] *= (1.0 - pj) * F[s - 1, a_] + pj * prior[a_]; z += F[s, a_]
            for a_ in range(Q):
                F[s, a_] /= z
        x = ua[r, nst - 1]; acc = 0.0; cur = Q - 1
        for a_ in range(Q):
            acc += F[nst - 1, a_]
            if x <= acc:
                cur = a_; break
        idx[r, nst - 1] = cur
        for s in range(nst - 2, -1, -1):
            keep = (1.0 - pj) * F[s, cur]; jump = pj * prior[cur]
            if ub[r, s] * (keep + jump) < jump:
                nref += 1.0; ss += lg[cur] ** 2; nd += 1.0
                x = ua[r, s]; acc = 0.0; nxt = Q - 1
                for a_ in range(Q):
                    acc += F[s, a_]
                    if x <= acc:
                        nxt = a_; break
                cur = nxt
            idx[r, s] = cur
        ss += lg[idx[r, 0]] ** 2; nd += 1.0
    return nref, ss, nd


class Refresh:
    def __init__(self, rows, nst):
        self.grid = np.exp(np.linspace(-LOGR, LOGR, QL)); self.sig = 0.4; self.pj = DT / 1800.0
        self.idx = np.full((rows, nst), QL // 2, np.int64)

    def values(self):
        return self.grid[self.idx]

    def sample(self, cnt, E, rng):
        rows, nst = cnt.shape
        prior = np.exp(-0.5 * (np.log(self.grid) / self.sig) ** 2); prior /= prior.sum()
        nref, ss, nd = refresh_ffbs(cnt, E, self.grid, prior, self.pj, rng.uniform(size=(rows, nst)),
                                    rng.uniform(size=(rows, nst)), self.idx)
        self.sig = float(min(max(np.sqrt(ss / nd), 0.02), 1.5))
        self.pj = float(min(max(nref / (rows * (nst - 1)), 1e-6), PJ_MAX))
        return self.values()


class FactorLevel:
    """The stated level L_i = C D_i: one common path and three instrument paths with one law, mutually
    independent; within a sweep the D_i given C, then C given the D_i."""
    component = Refresh

    def __init__(self, nst):
        self.common = self.component(1, nst); self.own = self.component(D, nst)

    def path(self):
        return self.common.values() * self.own.values()

    def update(self, cnt, phi, sbin, rng):
        base = phi[:, sbin] * DT
        dv = self.own.sample(cnt, base * self.common.values(), rng)
        cv = self.common.sample(cnt.sum(0, keepdims=True), (base * dv).sum(0, keepdims=True), rng)
        return cv * dv


@njit(cache=False)
def kernel_negll(x, lags, expo, wexp):
    """Minus the log-likelihood of (log c, gamma) of one parent instrument with B profiled out:
    sum log g(lags) - n log(sum_l w_l G_l), w_l = 1 + kappa b_l."""
    c = np.exp(x[0]); g = x[1]
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    v = 0.0
    for s in lags:
        v += np.log(g / (c * z)) - (1.0 + g) * np.log(1.0 + s / c)
    ex = 0.0
    for k in range(expo.shape[0]):
        ex += wexp[k] * lomax_mass(expo[k], c, g)
    return -(v - lags.shape[0] * np.log(max(ex, 1e-300)))


@njit(cache=False)
def masses(expo, c, kc, kg):
    out = np.empty(expo.shape[0])
    for k in range(expo.shape[0]):
        out[k] = lomax_mass(expo[k], kc[c[k]], kg[c[k]])
    return out


def histo(x, lo, width, nb):
    hh = np.bincount(np.clip(((x - lo) / width).astype(np.int64), 0, nb - 1), minlength=nb).astype(float) + 0.5
    return hh / hh.sum()


def pava_decreasing(y, w):
    """Weighted least-squares non-increasing fit (pool adjacent violators)."""
    vals = []; wts = []; cnts = []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); cnts.append(1)
        while len(vals) > 1 and vals[-2] < vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            ww = wts[-2] + wts[-1]; cc = cnts[-2] + cnts[-1]
            vals.pop(); wts.pop(); cnts.pop()
            vals[-1] = v; wts[-1] = ww; cnts[-1] = cc
    out = []
    for v, cc in zip(vals, cnts):
        out.extend([v] * cc)
    return np.asarray(out)


def psi_mstep(lags, monotone=True):
    """Histogram of the news delays on PSI_EDGES, made non-increasing (PAVA) and capped at the stated maximum
    density (monotone=False: capped only)."""
    widths = np.diff(PSI_EDGES)
    cnt = np.bincount(np.clip(np.searchsorted(PSI_EDGES, lags, side="right") - 1, 0, NPB - 1),
                      minlength=NPB).astype(float) + 0.2
    dens = cnt / cnt.sum() / widths
    for _ in range(3):
        if monotone:
            dens = pava_decreasing(dens, widths * cnt.sum())
        dens = np.minimum(dens, PSI_MAX)
        dens = dens / (dens * widths).sum()
    return dens


def alpha_mstep(n_e, lam_e, alpha):
    """Zero-truncated negative-binomial ML of the size shape (mean size 1)."""
    best, arg = -np.inf, alpha
    for al in np.exp(np.linspace(np.log(0.3), np.log(30.0), 61)):
        p0 = (al / (al + lam_e)) ** al
        ll = (gammaln(al + n_e) - gammaln(al) + al * np.log(al / (al + lam_e))
              + n_e * np.log(lam_e / (al + lam_e)) - np.log1p(-p0)).sum()
        if ll > best:
            best, arg = ll, al
    return float(arg)


def detect_spikes(t, T, width=20.0, half=180, z=4.0):
    """Deterministic initialisation: runs of 20-s bins whose trade count exceeds a rolling median (+- 1 h) by z
    Poisson standard deviations. Returns a list of (start, end) times."""
    nb = int(np.ceil(T / width))
    cnt = np.bincount(np.minimum((t // width).astype(np.int64), nb - 1), minlength=nb).astype(float)
    base = pd.Series(cnt).rolling(2 * half + 1, center=True, min_periods=1).median().to_numpy()
    base = np.maximum(base, 0.5)
    hot = cnt >= base + z * np.sqrt(base) + 2.0
    spikes = []
    b = 0
    while b < nb:
        if hot[b]:
            e = b
            while e + 1 < nb and (hot[e + 1] or (e + 2 < nb and hot[e + 2])):
                e += 1
            spikes.append((b * width, (e + 1) * width))
            b = e + 1
        else:
            b += 1
    return spikes


def load(data_dir):
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rc = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rc["start"].iloc[0]), float(rc["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    c = tr["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable")
    return np.ascontiguousarray(t[o]), np.ascontiguousarray(c[o]), t0, t1


def fit(data_dir, sweeps=SWEEPS, seed=0, bursts=True, inherit=True, news=True, verbose=False,
        level_model=FactorLevel, level=True, draw=False, count_fractions=False, psi_monotone=True, detect=False,
        boost=True):
    """Defaults: the reference. Switches (controls and alternatives, solution/evidence): news=False (no news
    layer), bursts=False (no legs), inherit=False (legs always base exogenous), level=False (no activity level),
    level_model (another model of the factors), draw (B drawn from its conditional Gamma posterior every sweep
    instead of the M-step), count_fractions (shares of the sampled causes instead of Rao-Blackwellised
    probabilities), psi_monotone=False (free histogram profile), detect=True (the spike detector's trades are
    news, frozen; no news sampler), boost=False (no after-news reactivity: kappa fixed at 0)."""
    rng = np.random.default_rng(seed)
    t, c, t0, t1 = load(data_dir)
    N = t.shape[0]; T = t1 - t0
    nst = int(np.ceil(T / DT))
    step = np.minimum((t // DT).astype(np.int64), nst - 1)
    hb = (((t + t0) % DAY) // 3600.0).astype(np.int64) % 24
    sbin = ((((np.arange(nst) + 0.5) * DT + t0) % DAY) // 3600.0).astype(np.int64) % 24
    expo = T - t
    bp, bi, bl, fe = neighbours(t)
    nby = np.bincount(c, minlength=D).astype(float)
    hw = (LEG_B - LEG_A) / HL

    B = np.full((D, D), B_INIT)
    kc = np.full(D, 6.0); kg = np.full(D, 0.6)
    p = np.r_[0.7, np.full(NLEG, 0.3 / NLEG)]
    q = np.full((D, D), 1.0 / D); h = np.full(HL, 1.0 / HL)
    phi = np.repeat((0.3 * nby / T)[:, None], 24, 1)
    lvm = level_model(nst) if level else None
    lev = lvm.path() if level else np.ones((D, nst))
    nu = 10.0 / DAY; alpha = 0.5; a = 0.1 * nby / T / nu
    dens = np.exp(-0.5 * (PSI_EDGES[:-1] + PSI_EDGES[1:]) / 120.0)
    dens = np.minimum(dens / (dens * np.diff(PSI_EDGES)).sum(), PSI_MAX); dens /= (dens * np.diff(PSI_EDGES)).sum()
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64)
    nleg = np.zeros(N, np.int64); nch = np.zeros((N, D), np.int64); cause = np.zeros(N, np.int64)
    evid = np.full(N, -1, np.int64)
    ev_t = np.zeros(EVCAP); ev_n = np.zeros(EVCAP, np.int64)
    ev_free = np.arange(EVCAP - 1, -1, -1).astype(np.int64); nfree = EVCAP
    st = np.zeros(EVCAP); sid = np.zeros(EVCAP, np.int64); nal = 0
    pendE = np.zeros(N); pendN = np.zeros(N)
    cov = np.zeros(N, np.int64); kap = KAPPA_INIT * float(boost)       # starting value; 0 keeps the boost off
    gm = masses(expo, c, kc, kg)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); accN = np.zeros(D); nacc = 0
    frozen = np.zeros(N, np.bool_)
    if news or detect:
        # spike-detector initialisation: one event per detected run, its non-leg-like trades as members
        for (s0, s1) in detect_spikes(t, T):
            e = ev_free[nfree - 1]; nfree -= 1
            ev_t[e] = max(s0 - 10.0, 0.0); ev_n[e] = 0
            k0, k1 = np.searchsorted(t, [s0, min(s1, s0 + NCUT - 10.0)])
            for k in range(k0, k1):
                if k > 0 and t[k] - t[k - 1] <= LEG_B:
                    continue
                lab[k] = 3; evid[k] = e; cause[k] = 2; ev_n[e] += 1
            if ev_n[e] == 0:
                ev_free[nfree] = e; nfree += 1
            else:
                nal = ev_insert(st, sid, nal, ev_t[e], e)
        nwi = lab == 3
        a = (np.bincount(c[nwi], minlength=D) + 1.0) / max(nal, 1)
        nu = max(nal, 1) / T
        if detect:
            frozen = lab == 3
            news = False
    for sw in range(sweeps):
        coverage(t, st, nal, cov)
        bst = (cov > 0).astype(np.int64)
        nfree, nal = sweep(t, c, step, hb, bp, bi, bl, fe, T, lev, phi, B, kc, kg, p, q, h, bursts, inherit, news,
                           nu, alpha, a, PSI_EDGES, dens, lab, par, nleg, nch, cause, evid, ev_t, ev_n, ev_free,
                           nfree, st, sid, nal, rng.uniform(size=N), rng.uniform(size=N), rng.uniform(size=N),
                           pendE, pendN, frozen, bst, kap)
        # news events: time update, then rate, loadings, size shape, profile
        nw = np.flatnonzero(lab == 3)
        if news and len(nw):
            order = nw[np.argsort(evid[nw], kind="stable")]
            ids, start, cnt_e = np.unique(evid[order], return_index=True, return_counts=True)
            coverage(t, st, nal, cov)
            nkid = nch.sum(1).astype(np.float64)
            fmass = B.sum(0)[c] * gm
            nal = tau_update(t, order, start.astype(np.int64), cnt_e.astype(np.int64), ids.astype(np.int64), ev_t,
                             T, alpha, a, PSI_EDGES, dens, st, sid, nal, rng.uniform(size=len(ids)),
                             rng.uniform(size=len(ids)), cov, nkid, fmass, kap)
            lags = t[order] - ev_t[evid[order]]
            dens = psi_mstep(lags, psi_monotone)
            Phi = np.array([min(1.0, (dens * np.clip(np.minimum(PSI_EDGES[1:], T - ev_t[e]) - PSI_EDGES[:-1], 0,
                                                     None)).sum()) for e in ids])
            nei = np.zeros((len(ids), D)); np.add.at(nei, (np.searchsorted(ids, evid[order]), c[order]), 1.0)
            ne = nei.sum(1)
            Ehat = rng.gamma(alpha + ne) / (alpha + a.sum() * Phi)
            a = (nei.sum(0) + 0.1) / max((Ehat * Phi).sum(), 1e-9)
            alpha = alpha_mstep(ne, a.sum() * Phi, alpha)
            p0 = (alpha / (alpha + a.sum())) ** alpha
            nu = len(ids) / (T * max(1.0 - p0, 1e-6))
        # level and daily profile from the base exogenous primaries
        ex = lab == 0
        cnt = np.zeros((D, nst)); np.add.at(cnt, (c[ex], step[ex]), 1.0)
        if level:
            lev = lvm.update(cnt, phi, sbin, rng)
        num = np.zeros((D, 24)); np.add.at(num, (c[ex], hb[ex]), 1.0)
        den = np.zeros((D, 24))
        for i in range(D):
            np.add.at(den[i], sbin, lev[i] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        # evocation kernel per parent instrument with B profiled out, then B
        coverage(t, st, nal, cov)
        bst = (cov > 0).astype(np.int64)
        wexp = 1.0 + kap * bst
        ev = np.flatnonzero(lab == 2); pa = par[ev]; lg = t[ev] - t[pa]
        for j in range(D):
            sel = c[pa] == j
            if sel.sum() < 5:
                continue
            res = minimize(kernel_negll, np.array([np.log(kc[j]), kg[j]]), args=(lg[sel], expo[c == j], wexp[c == j]),
                           method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (G_LO, G_HI)],
                           options={"maxiter": 40})
            kc[j], kg[j] = float(np.exp(res.x[0])), float(res.x[1])
        gm = masses(expo, c, kc, kg)
        e_c = np.bincount(c, weights=gm * (1 - bst), minlength=D)
        e_b = np.bincount(c, weights=gm * bst, minlength=D)
        nz = np.zeros((D, D)); np.add.at(nz, (c[ev], c[pa]), 1.0)
        n_b = np.zeros((D, D)); np.add.at(n_b, (c[ev], c[pa]), bst[pa].astype(float))
        for _ in range(20 if boost else 1):
            em = e_c + (1.0 + kap) * e_b
            if draw:
                B = rng.gamma(nz + 0.5 / D) / np.maximum(em, 1e-9)[None, :]
            else:
                B = (nz + 0.5 / D) / np.maximum(em, 1e-9)[None, :]
            if boost:
                kap = float(np.clip(n_b.sum() / max((B * e_b[None, :]).sum(), 1e-12) - 1.0, 0.0, K_HI))
        em = e_c + (1.0 + kap) * e_b
        if bursts:
            prim = lab != 1
            hp = np.bincount(np.minimum(nleg[prim], NLEG), minlength=NLEG + 1).astype(float) + 0.5
            p = hp / hp.sum()
            lgs = np.flatnonzero(lab == 1); lpr = par[lgs]
            qq = np.zeros((D, D)); np.add.at(qq, (c[lpr], c[lgs]), 1.0); qq += 0.5
            q = qq / qq.sum(1, keepdims=True)
            h = histo(t[lgs] - t[lpr], LEG_A, hw, HL)
        else:
            p = np.r_[1.0, np.zeros(NLEG)]; lgs = np.zeros(0, np.int64); lpr = lgs
        if verbose and sw % 25 == 0:
            print(sw, "events", nal, "nu/day", round(nu * DAY, 2), "alpha", round(alpha, 2), "a", a.round(2),
                  "roles", np.bincount(lab, minlength=4), "B", B.round(3).tolist(), flush=True)
        if sw >= burn:
            ntr = nz.copy()
            if inherit and len(lgs):
                evl = lgs[lab[lpr] == 2]
                gp = par[par[evl]]
                np.add.at(ntr, (c[evl], c[gp]), 1.0)
            accA += ntr / np.maximum(em, 1e-9)[None, :]
            if count_fractions:
                accF += np.bincount(c, weights=(cause == 1).astype(float), minlength=D) / nby
                accN += np.bincount(c, weights=(cause == 2).astype(float), minlength=D) / nby
            else:
                accF += np.bincount(c, weights=pendE, minlength=D) / nby
                accN += np.bincount(c, weights=pendN, minlength=D) / nby
            nacc += 1
    nacc = max(nacc, 1)
    est = {"A": accA / nacc, "f": accF / nacc, "n": accN / nacc}
    diag = dict(B=B.round(4).tolist(), kappa=round(kap, 4), c=kc.round(3).tolist(), gamma=kg.round(4).tolist(),
                nu_per_day=round(nu * DAY, 3), alpha=round(alpha, 3), load=a.round(3).tolist(),
                psi=dens.round(6).tolist(), events=int(nal), roles=np.bincount(lab, minlength=4).tolist())
    return est, diag


def answer(est):
    A = np.where(est["A"] < 1e-4, 0.0, est["A"])
    return {"branching_matrix": [[float(x) for x in row] for row in A.round(6)],
            "endogenous_fraction": [float(x) for x in np.clip(est["f"], 0.0, 1.0).round(6)],
            "news_fraction": [float(x) for x in np.clip(est["n"], 0.0, 1.0).round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    est, _ = fit(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(answer(est), fh, indent=1)
