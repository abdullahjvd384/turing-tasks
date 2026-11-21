"""Correct alternative for remediation-audit-cascades with a different model class for the level factors:
each factor (C and the type factors D_i) is a Gaussian AR(1) chain of its log value on a 61-point grid per
5-min block (a discretised log-Ornstein-Uhlenbeck process: stationary N(0, sigma^2), autocorrelation a per block,
transitions restricted to +-BAND grid points), sigma and a re-estimated from the sampled paths each sweep and
the paths drawn by a banded forward filter and backward sampler. The reference instead uses a Markov jump
chain with a free jump law. The latent action times, the labels, the duration histogram and the M-step are the
reference's code.

Reference description (the level paragraph is replaced as above):

Model (the stated one, with the unstated parts made flexible):
  * cascades: every event of type j causes Poisson(A[i, j]) events of type i at delays from the stated truncated
    power law g_j (1 <= c_j <= 10 s, 0.4 <= gamma_j <= 0.9, support [0, 600] s), within the epoch;
  * exogenous events: Cox process L_i(t) * phi_i(hour of day) per epoch, phi a 24-bin daily profile, L_i a hidden
    load level, the stated product L_i = C D_i of a common factor C and a type factor D_i (the D_i one law), each
    factor modelled as a Markov jump process on a 41-point log grid (keep with probability 1 - p per 60-s step,
    otherwise redraw from a free jump law on the grid; p and the jump law are estimated per factor);
  * audit records: the confirmation attempt of an action is made D after it, D iid on [0, 300] s with a free
    histogram law (29 bins); while the gate fails (an alert in the preceding 60 s) the record waits for the end of
    the hold period. So a recorded insertion time r is either a free write (r = tau + D) or the end of a hold
    period [b, r) (the attempt tau + D fell in it); which one is read off the alert record.

Fit: stochastic EM. Latent: the true time tau of every action (Metropolis-Hastings given all other times, the
cause labels integrated out: independence proposals from the gate rule with the current duration law, under which
the observation term cancels, and Gaussian random walks of 0.5 s and 5 s), the cause of every event (background or
an earlier event), the level factor paths (forward filtering / backward sampling from the background events: the
type factors given the common factor, then the common factor given the type factors; the jump law of each factor
is a free distribution on the 41-point grid). Each sweep ends with the M-step (A and (c_j, gamma_j) by the
truncated likelihood with end-of-epoch censoring, the duration histogram, the profile, the level parameters).
Estimates are averaged over the second half of the sweeps; the caused fraction is the average label probability
(Rao-Blackwellised). Epochs never interact (separated by more than the kernel support), so the latent updates run in
parallel over epochs.

usage: python3 ou_level.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json

import numba
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize

numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))   # 2 CPUs per run

D = 3
L_CUT = 600.0
DAY = 86400.0
DT = 60.0
K = 24
NQ = 41
LOG_RANGE = 3.0
Q_HOLD = 60.0
DMAX = 300.0
C_LO, C_HI, G_LO, G_HI = 1.0, 10.0, 0.4, 0.9
EDGES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90, 105, 120, 140, 160,
                  180, 200, 220, 240, 260, 280, 300.0])
NMH = 9
NQ_OU = 61               # grid of the AR(1) level factors (step 0.1 in log L)
BS = 5                   # AR(1) block: 5 steps of 60 s
BAND = 12                # AR(1) transitions reach +-12 grid points (+-1.2 in log L) per block
NB = len(EDGES) - 1
OFFS = np.array([1e-3, 4e-3, .015, .04, .1, .2, .4, .7, 1.1, 1.7, 2.6, 4.0])
COARSE = 5.0
TAB_SPLIT, TAB_H1, TAB_H2 = 20.0, 0.002, 0.1
TAB_N1 = int(TAB_SPLIT / TAB_H1) + 1
TAB_N2 = int((L_CUT - TAB_SPLIT) / TAB_H2) + 2


@njit(cache=True)
def kern(c, g, s):
    if s < 0.0 or s > L_CUT:
        return 0.0
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return (g / c) * (1.0 + s / c) ** (-1.0 - g) / z


@njit(cache=True)
def kcdf(c, g, s):
    if s <= 0.0:
        return 0.0
    if s >= L_CUT:
        return 1.0
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return (1.0 - (1.0 + s / c) ** (-g)) / z


@njit(cache=True)
def make_tab(c, g):
    tab = np.zeros((D, TAB_N1 + TAB_N2 + 1))
    for j in range(D):
        for n in range(TAB_N1 + 1):
            tab[j, n] = kern(c[j], g[j], n * TAB_H1)
        for n in range(TAB_N2):
            tab[j, TAB_N1 + 1 + n] = kern(c[j], g[j], min(TAB_SPLIT + n * TAB_H2, L_CUT))
    return tab


@njit(cache=True)
def kt(tab, j, s):
    """g_j(s), linear interpolation in a two-resolution table (relative error below 1e-5)."""
    if s <= 0.0 or s > L_CUT:
        return 0.0
    if s < TAB_SPLIT:
        x = s / TAB_H1
        n = int(x)
        w = x - n
        return tab[j, n] * (1.0 - w) + tab[j, n + 1] * w
    x = (s - TAB_SPLIT) / TAB_H2
    n = int(x)
    w = x - n
    return tab[j, TAB_N1 + 1 + n] * (1.0 - w) + tab[j, TAB_N1 + 2 + n] * w


@njit(cache=True)
def dcdf(p, d):
    if d <= 0.0:
        return 0.0
    if d >= EDGES[-1]:
        return 1.0
    acc = 0.0
    for b in range(NB):
        if d >= EDGES[b + 1]:
            acc += p[b]
        else:
            acc += p[b] * (d - EDGES[b]) / (EDGES[b + 1] - EDGES[b])
            break
    return acc


@njit(cache=True)
def dpdf(p, d):
    if d < 0.0 or d > EDGES[-1]:
        return 0.0
    for b in range(NB):
        if d <= EDGES[b + 1]:
            return p[b] / (EDGES[b + 1] - EDGES[b])
    return 0.0


@njit(cache=True)
def bgrate(u, typ, st, t_start, soff, nst, Lv, phi):
    s = int((u - t_start[st]) / DT)
    if s >= nst[st]:
        s = nst[st] - 1
    if s < 0:
        s = 0
    b = int((u % DAY) / 3600.0) % K
    return Lv[typ, soff[st] + s] * phi[typ, b]


@njit(cache=True)
def lam_at(u, excl, dst, st, ta, ka, tau, r, wmax, A, tab, t_start, soff, nst, Lv, phi):
    """Intensity of type dst at time u from the events strictly before u (action excl left out)."""
    v = bgrate(u, dst, st, t_start, soff, nst, Lv, phi)
    lo = np.searchsorted(ta, u - L_CUT)
    for q in range(lo, len(ta)):
        if ta[q] >= u:
            break
        v += A[dst, ka[q]] * kt(tab, ka[q], u - ta[q])
    lo = np.searchsorted(r, u - L_CUT)
    hi = np.searchsorted(r, u + wmax)
    for q in range(lo, hi):
        if q == excl:
            continue
        if tau[q] < u and u - tau[q] <= L_CUT:
            v += A[dst, 2] * kt(tab, 2, u - tau[q])
    return v


@njit(cache=True, parallel=True)
def all_lams(ta, ka, sta, tau, r, sti, wmax, A, tab, t_start, soff, nst, Lv, phi, lam_a, lam_i):
    for q in prange(len(ta)):
        lam_a[q] = lam_at(ta[q], -1, ka[q], sta[q], ta, ka, tau, r, wmax, A, tab, t_start, soff, nst, Lv, phi)
    for q in prange(len(r)):
        lam_i[q] = lam_at(tau[q], q, 2, sti[q], ta, ka, tau, r, wmax, A, tab, t_start, soff, nst, Lv, phi)


@njit(cache=True)
def delta_ll(k, u, told, st, ta, ka, tau, r, wmax, cut, A, tab, c2, g2, t_start, soff, nst, Lv, phi, lam_a, lam_i):
    """Log-likelihood of the cascade part with action k at time u (up to a constant; observation term apart)."""
    csum = A[0, 2] + A[1, 2] + A[2, 2]
    ll = np.log(lam_at(u, k, 2, st, ta, ka, tau, r, wmax, A, tab, t_start, soff, nst, Lv, phi))
    lo_u = min(u, told); hi_u = max(u, told) + L_CUT
    q0 = np.searchsorted(ta, lo_u)
    for q in range(q0, len(ta)):
        if ta[q] > hi_u:
            break
        base = lam_a[q] - A[ka[q], 2] * kt(tab, 2, ta[q] - told)
        ll += np.log(base + A[ka[q], 2] * kt(tab, 2, ta[q] - u)) - np.log(lam_a[q])
    q0 = np.searchsorted(r, lo_u)
    q1 = np.searchsorted(r, hi_u + wmax)
    for q in range(q0, q1):
        if q == k:
            continue
        if tau[q] > lo_u and tau[q] <= hi_u:
            base = lam_i[q] - A[2, 2] * kt(tab, 2, tau[q] - told)
            ll += np.log(base + A[2, 2] * kt(tab, 2, tau[q] - u)) - np.log(lam_i[q])
    ll -= csum * kcdf(c2, g2, cut[k] - u)
    return ll


@njit(cache=True)
def obs_lik(k, u, r, defer, sa, p):
    if defer[k]:
        return dcdf(p, r[k] - u) - dcdf(p, sa[k] - u)
    return dpdf(p, r[k] - u)


@njit(cache=True)
def draw_d0(p, x01):
    acc = 0.0
    for bb in range(NB):
        if acc + p[bb] >= x01:
            return EDGES[bb] + (x01 - acc) / max(p[bb], 1e-300) * (EDGES[bb + 1] - EDGES[bb])
        acc += p[bb]
    return EDGES[-1]


@njit(cache=True)
def move_one(k, ta, ka, tau, r, sti, wlo, whi, defer, sa, wmax, cut, A, tab, c2, g2, p, t_start, soff, nst, Lv,
             phi, lam_a, lam_i, uq, ul):
    """Metropolis-Hastings for the true time of action k: NMH proposals, alternating independence proposals
    from the observation model (free write: tau = r - D0; held: x uniform on the hold period, tau = x - D0, D0 from
    the current delay law; the observation term cancels in the acceptance ratio) and Gaussian random walks (0.5 s,
    5 s). uq: NMH x 3 uniforms."""
    lo_w, hi_w = wlo[k], whi[k]
    if hi_w - lo_w <= 0.0:
        return
    st = sti[k]
    cur = tau[k]
    told = tau[k]
    llc = delta_ll(k, cur, told, st, ta, ka, tau, r, wmax, cut, A, tab, c2, g2, t_start, soff, nst, Lv, phi,
                   lam_a, lam_i)
    obc = obs_lik(k, cur, r, defer, sa, p)
    for m in range(NMH):
        u1 = uq[3 * m]; u2 = uq[3 * m + 1]; u3 = uq[3 * m + 2]
        kind = m % 3
        if kind == 0:
            x = sa[k] + u1 * (r[k] - sa[k]) if defer[k] else r[k]
            prop = x - draw_d0(p, u2)
        else:
            sd = 0.5 if kind == 1 else 5.0
            # Box-Muller from two uniforms
            z = np.sqrt(-2.0 * np.log(max(u1, 1e-300))) * np.cos(2.0 * np.pi * u2)
            prop = cur + sd * z
        if prop < lo_w or prop > hi_w:
            continue
        obp = obs_lik(k, prop, r, defer, sa, p)
        if obp <= 0.0:
            continue
        llp = delta_ll(k, prop, told, st, ta, ka, tau, r, wmax, cut, A, tab, c2, g2, t_start, soff, nst, Lv, phi,
                       lam_a, lam_i)
        if kind == 0:
            lr = llp - llc                          # independence proposal from the observation model
        else:
            lr = llp - llc + np.log(obp) - np.log(obc)
        if np.log(max(u3, 1e-300)) < lr:
            cur = prop; llc = llp; obc = obp
    tnew = cur
    if tnew == told:
        return
    lo_u = min(told, tnew)
    q0 = np.searchsorted(ta, lo_u)
    for q in range(q0, len(ta)):
        if ta[q] - lo_u > L_CUT + abs(told - tnew):
            break
        lam_a[q] += A[ka[q], 2] * (kt(tab, 2, ta[q] - tnew) - kt(tab, 2, ta[q] - told))
    q0 = np.searchsorted(r, lo_u)
    q1 = np.searchsorted(r, max(told, tnew) + L_CUT + wmax)
    for q in range(q0, q1):
        if q == k:
            continue
        lam_i[q] += A[2, 2] * (kt(tab, 2, tau[q] - tnew) - kt(tab, 2, tau[q] - told))
    tau[k] = tnew
    lam_i[k] = lam_at(tnew, k, 2, st, ta, ka, tau, r, wmax, A, tab, t_start, soff, nst, Lv, phi)


@njit(cache=True, parallel=True)
def move_taus(i_lo, i_hi, ta, ka, tau, r, sti, wlo, whi, defer, sa, wmax, cut, A, tab, c2, g2, p, t_start, soff, nst, Lv,
              phi, lam_a, lam_i, uq, ul):
    """One Gibbs pass over the actions; epochs (index ranges i_lo..i_hi) run in parallel."""
    for s in prange(len(i_lo)):
        for k in range(i_lo[s], i_hi[s]):
            move_one(k, ta, ka, tau, r, sti, wlo, whi, defer, sa, wmax, cut, A, tab, c2, g2, p, t_start, soff, nst, Lv,
                     phi, lam_a, lam_i, uq[k], ul[k])


@njit(cache=True)
def label_one(u, dst, st, excl, x01, ta, ka, tau, r, wmax, A, tab, t_start, soff, nst, Lv, phi):
    """Sample the cause of one event at time u of type dst: returns (parent type or -1, lag, P(caused))."""
    na = len(ta)
    b0 = bgrate(u, dst, st, t_start, soff, nst, Lv, phi)
    tot = b0
    lo = np.searchsorted(ta, u - L_CUT)
    for q in range(lo, na):
        if ta[q] >= u:
            break
        tot += A[dst, ka[q]] * kt(tab, ka[q], u - ta[q])
    lo2 = np.searchsorted(r, u - L_CUT)
    hi2 = np.searchsorted(r, u + wmax)
    for q in range(lo2, hi2):
        if q == excl:
            continue
        if tau[q] < u and u - tau[q] <= L_CUT:
            tot += A[dst, 2] * kt(tab, 2, u - tau[q])
    x = x01 * tot
    acc = b0
    if acc >= x:
        return -1, 0.0, 1.0 - b0 / tot
    for q in range(lo, na):
        if ta[q] >= u:
            break
        acc += A[dst, ka[q]] * kt(tab, ka[q], u - ta[q])
        if acc >= x:
            return ka[q], u - ta[q], 1.0 - b0 / tot
    last_t = -1; last_l = 0.0
    for q in range(lo2, hi2):
        if q == excl:
            continue
        if tau[q] < u and u - tau[q] <= L_CUT:
            acc += A[dst, 2] * kt(tab, 2, u - tau[q])
            last_t = 2; last_l = u - tau[q]
            if acc >= x:
                return 2, u - tau[q], 1.0 - b0 / tot
    return last_t, last_l, 1.0 - b0 / tot


@njit(cache=True, parallel=True)
def sample_labels(ta, ka, sta, tau, r, sti, wmax, A, tab, t_start, soff, nst, Lv, phi, ua, ui, par_t, lag_e, pch):
    """Cause of every event (alerts first, then actions): par_t = -1 background, else the parent's type;
    lag_e the parent lag; pch the probability of being caused."""
    na = len(ta)
    for e in prange(na):
        res, lag, pc = label_one(ta[e], ka[e], sta[e], -1, ua[e], ta, ka, tau, r, wmax, A, tab, t_start, soff, nst, Lv,
                                 phi)
        par_t[e] = res; lag_e[e] = lag; pch[e] = pc
    for e in prange(len(r)):
        res, lag, pc = label_one(tau[e], 2, sti[e], e, ui[e], ta, ka, tau, r, wmax, A, tab, t_start, soff, nst, Lv,
                                 phi)
        par_t[na + e] = res; lag_e[na + e] = lag; pch[na + e] = pc


@njit(cache=True)
def sample_d0(tau, r, defer, sa, p, u, out):
    for k in range(len(r)):
        if not defer[k]:
            out[k] = r[k] - tau[k]
            continue
        a = max(sa[k] - tau[k], 0.0); b = min(r[k] - tau[k], EDGES[-1])
        fa = dcdf(p, a); fb = dcdf(p, b)
        x = fa + u[k] * (fb - fa)
        acc = 0.0
        val = b
        for bb in range(NB):
            if acc + p[bb] >= x:
                val = EDGES[bb] + (x - acc) / max(p[bb], 1e-300) * (EDGES[bb + 1] - EDGES[bb])
                break
            acc += p[bb]
        out[k] = min(max(val, a), b)


@njit(cache=True, parallel=True)
def ffbs(cnt, expo, Lq, pri, p, u_jump, u_pick, Lidx, soff, nst):
    """Path of one level factor for every (row, epoch) from background counts per 60-s step and the exposure per
    step (the profile times the other factor); a Markov jump chain started from the prior in every epoch. A row is a
    type (type factor) or the sum over types (common factor). Returns jumps, sum of log L^2 over draws, draws,
    transitions."""
    Qn = Lq.shape[0]
    logL = np.log(Lq)
    ns = len(nst)
    R = cnt.shape[0]
    nmax = 0
    for s in range(ns):
        nmax = max(nmax, nst[s])
    stats = np.zeros((R * ns, 4))
    for job in prange(R * ns):
        i = job // ns; s = job % ns
        al = np.zeros((nmax, Qn))
        o = soff[s]; n = nst[s]
        for t in range(n):
            mx = -1e300
            for q in range(Qn):
                v = cnt[i, o + t] * logL[q] - Lq[q] * expo[i, o + t]
                al[t, q] = v
                if v > mx:
                    mx = v
            for q in range(Qn):
                al[t, q] = np.exp(al[t, q] - mx)
        tot = 0.0
        for q in range(Qn):
            al[0, q] *= pri[q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        for t in range(1, n):
            tot = 0.0
            for q in range(Qn):
                al[t, q] *= (1.0 - p) * al[t - 1, q] + p * pri[q]; tot += al[t, q]
            for q in range(Qn):
                al[t, q] /= tot
        uu = u_pick[i, o + n - 1]; acc = 0.0; cur = Qn - 1
        for q in range(Qn):
            acc += al[n - 1, q]
            if uu <= acc:
                cur = q; break
        Lidx[i, o + n - 1] = cur
        jumps = 0.0; ss2 = 0.0; nd = 0.0; ntr = 0.0
        for t in range(n - 2, -1, -1):
            stay = (1.0 - p) * al[t, cur]
            jmp = p * pri[cur]
            ntr += 1.0
            if u_jump[i, o + t] < jmp / (jmp + stay):
                jumps += 1.0; ss2 += logL[cur] ** 2; nd += 1.0
                uu = u_pick[i, o + t]; acc = 0.0; nq = Qn - 1
                for q in range(Qn):
                    acc += al[t, q]
                    if uu <= acc:
                        nq = q; break
                cur = nq
            Lidx[i, o + t] = cur
        ss2 += logL[Lidx[i, o]] ** 2; nd += 1.0
        stats[job, 0] = jumps; stats[job, 1] = ss2; stats[job, 2] = nd; stats[job, 3] = ntr
    return stats.sum(axis=0)


@njit(cache=True)
def kernel_obj(x, lags_j, cb_j):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for s in lags_j:
        v += np.log(max(kern(cc, gg, s), 1e-300))
    M = 0.0
    for b in cb_j:
        M += kcdf(cc, gg, b)
    return -(v - lags_j.shape[0] * np.log(M))


@njit(cache=True)
def masses(typ, cb, cpar, gpar):
    M = np.zeros(D)
    for l in range(typ.shape[0]):
        M[typ[l]] += kcdf(cpar[typ[l]], gpar[typ[l]], cb[l])
    return M


def hold_periods(ta):
    st, en = [], []
    for a in ta:
        if st and a < en[-1]:
            en[-1] = a + Q_HOLD
        else:
            st.append(a); en.append(a + Q_HOLD)
    return np.asarray(st), np.asarray(en)


def load(data_dir):
    ev = pd.read_csv(f"{data_dir}/events.csv")
    ep = pd.read_csv(f"{data_dir}/epochs.csv")
    t = ev["time"].to_numpy(float); k = ev["type"].to_numpy(np.int64)
    o = np.lexsort((k, t))
    return t[o], k[o], ep["start"].to_numpy(float), ep["end"].to_numpy(float)


class JumpFactor:
    """One factor of the level, `rows` paths with one law: a Markov jump chain on the 41-point log grid (per 60-s
    step keep the value with probability 1 - pj, else redraw it from the jump law); the jump law is a free
    distribution on the grid (occupation histogram of the sampled paths), pj the observed jump share."""

    def __init__(self, rows, NS, Lq):
        self.Lq = Lq; self.logL = np.log(Lq)
        self.idx = np.full((rows, NS), len(Lq) // 2, np.int64)
        self.sigma = 0.35; self.pj = 1.0 - np.exp(-DT / 1800.0)
        self.prior = np.exp(-0.5 * (self.logL / self.sigma) ** 2); self.prior /= self.prior.sum()

    def values(self):
        return self.Lq[self.idx]

    def sample(self, cnt, expo, rng, soff, nst):
        rows, NS = cnt.shape
        jumps, ss2, ndraw, ntr = ffbs(cnt, expo, self.Lq, self.prior, self.pj, rng.uniform(size=(rows, NS)),
                                      rng.uniform(size=(rows, NS)), self.idx, soff, nst)
        self.sigma = float(np.sqrt(ss2 / ndraw)); self.pj = min(max(jumps / ntr, 1e-6), 0.5)

    def shift(self, sh):
        self.idx = np.clip(self.idx + sh, 0, len(self.Lq) - 1)

    def recentre(self):
        """Keep each path row's mean log value at 0 by moving whole grid steps (the daily profile, re-estimated
        right after, absorbs the constant: only the product of the factors and the profile enters)."""
        step = self.logL[1] - self.logL[0]
        for i in range(self.idx.shape[0]):
            sh = int(np.rint(self.logL[self.idx[i]].mean() / step))
            if sh:
                self.idx[i] = np.clip(self.idx[i] - sh, 0, len(self.Lq) - 1)

    def refresh_prior(self):
        self.prior = np.bincount(self.idx.ravel(), minlength=len(self.Lq)).astype(float) + 1.0
        self.prior /= self.prior.sum()


@njit(cache=True, parallel=True)
def ffbs_ou(cnt, expo, Lq, T, pri, u_pick, Lidx, soff, nst):
    """Path of one level factor for every (row, epoch): a Gaussian AR(1) chain of log L on the grid with the banded
    transition T[q, d] (from grid point q to q + d - B), started from the stationary law pri; forward filtering from
    the background counts per 60-s step and the exposure per step, then backward sampling."""
    Qn = Lq.shape[0]
    B = (T.shape[1] - 1) // 2
    logL = np.log(Lq)
    ns = len(nst)
    R = cnt.shape[0]
    nmax = 0
    for s in range(ns):
        nmax = max(nmax, nst[s])
    for job in prange(R * ns):
        i = job // ns; s = job % ns
        al = np.zeros((nmax, Qn))
        pred = np.zeros(Qn)
        w = np.zeros(Qn)
        o = soff[s]; n = nst[s]
        for t in range(n):
            mx = -1e300
            for q in range(Qn):
                v = cnt[i, o + t] * logL[q] - Lq[q] * expo[i, o + t]
                al[t, q] = v
                if v > mx:
                    mx = v
            for q in range(Qn):
                al[t, q] = np.exp(al[t, q] - mx)
        tot = 0.0
        for q in range(Qn):
            al[0, q] *= pri[q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        for t in range(1, n):
            for q in range(Qn):
                pred[q] = 0.0
            for q in range(Qn):
                wq = al[t - 1, q]
                if wq == 0.0:
                    continue
                for d in range(-B, B + 1):
                    q2 = q + d
                    if q2 >= 0 and q2 < Qn:
                        pred[q2] += wq * T[q, d + B]
            tot = 0.0
            for q in range(Qn):
                tot += al[t, q] * pred[q]
            if tot > 0.0:
                for q in range(Qn):
                    al[t, q] = al[t, q] * pred[q] / tot
            else:                                   # observation and prediction do not overlap (underflow)
                tot = 0.0
                for q in range(Qn):
                    tot += pred[q]
                for q in range(Qn):
                    al[t, q] = pred[q] / tot
        uu = u_pick[i, o + n - 1]; acc = 0.0; cur = Qn - 1
        for q in range(Qn):
            acc += al[n - 1, q]
            if uu <= acc:
                cur = q; break
        Lidx[i, o + n - 1] = cur
        for t in range(n - 2, -1, -1):
            tot = 0.0
            for q in range(Qn):
                d = cur - q
                if d >= -B and d <= B:
                    w[q] = al[t, q] * T[q, d + B]
                else:
                    w[q] = 0.0
                tot += w[q]
            nq = cur
            if tot > 0.0:
                uu = u_pick[i, o + t] * tot; acc = 0.0
                for q in range(Qn):
                    acc += w[q]
                    if w[q] > 0.0 and uu <= acc:
                        nq = q; break
            cur = nq
            Lidx[i, o + t] = cur


class OUFactor:
    """One factor of the level, `rows` paths with one law: a Gaussian AR(1) chain of log L on its own 61-point grid
    over blocks of BS 60-s steps (stationary N(0, sigma^2), autocorrelation a per block, transitions within +-BAND
    grid points); sigma and a are re-estimated from the sampled (recentred) block paths every sweep. The block length
    (5 min) keeps each AR(1) innovation about two grid points wide, so the discretised chain does not freeze."""

    def __init__(self, rows, NS, Lq):
        self.logL = np.linspace(-LOG_RANGE, LOG_RANGE, NQ_OU); self.Lq = np.exp(self.logL)
        self.rows = rows
        self.idx = np.full((rows, NS), NQ_OU // 2, np.int64)
        self.bidx = None
        self.sigma = 0.35; self.a = float(np.exp(-BS * DT / 1800.0)); self.pj = 1.0 - self.a
        self._law()

    def _law(self):
        x = self.logL
        self.prior = np.exp(-0.5 * (x / self.sigma) ** 2); self.prior /= self.prior.sum()
        v = self.sigma ** 2 * (1.0 - self.a ** 2)
        T = np.zeros((len(x), 2 * BAND + 1))
        for q in range(len(x)):
            for d in range(-BAND, BAND + 1):
                if 0 <= q + d < len(x):
                    T[q, d + BAND] = np.exp(-0.5 * (x[q + d] - self.a * x[q]) ** 2 / v)
            T[q] /= T[q].sum()
        self.T = T

    def _blocks(self, soff, nst):
        nb = (nst + BS - 1) // BS
        self.nb = nb.astype(np.int64); self.boff = np.r_[0, np.cumsum(nb)[:-1]].astype(np.int64)
        self.blk = np.concatenate([self.boff[s] + np.arange(nst[s]) // BS for s in range(len(nst))])
        self.NB = int(nb.sum())
        self.bidx = np.full((self.rows, self.NB), NQ_OU // 2, np.int64)
        self.pair = np.ones(self.NB - 1, bool); self.pair[self.boff[1:] - 1] = False   # pairs inside an epoch

    def values(self):
        return self.Lq[self.idx]

    def sample(self, cnt, expo, rng, soff, nst):
        if self.bidx is None:
            self._blocks(soff, nst)
        rows = cnt.shape[0]
        cb = np.zeros((rows, self.NB)); eb = np.zeros((rows, self.NB))
        for i in range(rows):
            cb[i] = np.bincount(self.blk, weights=cnt[i], minlength=self.NB)
            eb[i] = np.bincount(self.blk, weights=expo[i], minlength=self.NB)
        ffbs_ou(cb, eb, self.Lq, self.T, self.prior, rng.uniform(size=(rows, self.NB)), self.bidx, self.boff, self.nb)
        self.idx = self.bidx[:, self.blk]

    def recentre(self):
        """Keep each path row's mean log value at 0 (the daily profile absorbs the constant)."""
        step = self.logL[1] - self.logL[0]
        for i in range(self.rows):
            sh = int(np.rint(self.logL[self.bidx[i]].mean() / step))
            if sh:
                self.bidx[i] = np.clip(self.bidx[i] - sh, 0, NQ_OU - 1)
        self.idx = self.bidx[:, self.blk]

    def refresh_prior(self):
        x = self.logL[self.bidx]
        self.sigma = float(np.clip(np.sqrt((x ** 2).mean()), 0.05, 1.5))
        x0 = x[:, :-1][:, self.pair]; x1 = x[:, 1:][:, self.pair]
        den = (x0 ** 2).sum()
        if den > 0:
            self.a = float(np.clip((x0 * x1).sum() / den, 0.3, 0.999))
        self.pj = (1.0 - self.a) / BS                # per 60-s step (type_dwell / common_dwell = DT / pj)
        self._law()


def fit(data_dir, sweeps=1000, seed=0, burn=None, mode="exact", level="factor", smooth=0.0, accel=0.0):
    """mode: exact (the reference) | naive (actions at their write times) | iid (latent times, iid delay, no
    deferral) | busystart (held records at the start of their hold period, free ones at the write time).
    level: factor (the reference: L_i = C D_i, a common factor times a type factor) | indep (three independent
    type levels, no common factor) | none (daily profile only). The non-default settings are the controls."""
    rng = np.random.default_rng(seed)
    t, k, t_start, t_end = load(data_dir)
    epoch_of = np.searchsorted(t_start, t, side="right") - 1
    ma = k < 2
    ta = t[ma]; ka = k[ma]; sta = epoch_of[ma]
    r = t[~ma]; sti = epoch_of[~ma]; ar = np.full(len(r), np.nan)   # known true times (shortcut modes only)
    nst = np.ceil((t_end - t_start) / DT).astype(np.int64); soff = np.r_[0, np.cumsum(nst)[:-1]].astype(np.int64)
    NS = int(nst.sum())
    bst, ben = hold_periods(ta)
    j = np.searchsorted(ben, r - 5e-4)
    jj = np.minimum(j, len(ben) - 1)
    defer = (j < len(ben)) & (np.abs(ben[jj] - r) < 5e-4)
    sa = np.where(defer, bst[jj], 0.0)
    wlo = np.maximum(np.where(defer, sa - DMAX, r - DMAX), t_start[sti]); whi = r.copy()
    known = np.isfinite(ar)
    if mode == "iid":
        defer = np.zeros(len(r), np.bool_)
        wlo = np.maximum(r - DMAX, t_start[sti])
    if mode == "naive":
        ar = r.copy()
    if mode == "busystart":
        ar = np.where(defer, sa, r)
    known = known | (mode in ("naive", "busystart"))
    wlo = np.where(known, ar, wlo); whi = np.where(known, ar, whi)
    wmax = float(max((r - wlo).max(), 0.0)) + 1.0
    cut_i = t_end[sti]
    wid = np.diff(EDGES)
    short = EDGES[1:] <= 2.0                 # bins inside [0, 2] s (the stated floor P(D <= 2) >= 0.25)
    p = np.where(short, 0.5 * wid / wid[short].sum(), 0.5 * wid / wid[~short].sum())
    # start: every unknown action time drawn from the gate rule with the initial duration law (free write: r - D;
    # held: an attempt uniform on the hold period minus D), inside its admissible window
    u0 = rng.uniform(size=(len(r), 2))
    tau0 = np.empty(len(r))
    for q in range(len(r)):
        x = sa[q] + u0[q, 0] * (r[q] - sa[q]) if defer[q] else r[q]
        tau0[q] = min(max(x - draw_d0(p, u0[q, 1]), wlo[q]), whi[q])
    tau = np.where(known, ar, tau0)
    i_lo = np.searchsorted(sti, np.arange(len(t_start))); i_hi = np.searchsorted(sti, np.arange(len(t_start)), side="right")
    n_typ = np.bincount(k, minlength=D).astype(float)
    Ttot = float((t_end - t_start).sum())
    sbin = np.zeros(NS, np.int64); steplen = np.full(NS, DT)
    for s in range(len(t_start)):
        sbin[soff[s]:soff[s] + nst[s]] = (((t_start[s] + (np.arange(nst[s]) + 0.5) * DT) % DAY) / 3600.0).astype(np.int64) % K
        steplen[soff[s] + nst[s] - 1] = (t_end[s] - t_start[s]) - (nst[s] - 1) * DT
    phi = np.repeat((0.5 * n_typ / Ttot)[:, None], K, 1)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, NQ); Lq = np.exp(logL)
    typf = OUFactor(D, NS, Lq)                                   # type factors D_i (one law)
    comf = OUFactor(1, NS, Lq) if level == "factor" else None    # common factor C
    Lv = np.ones((D, NS))
    A = np.full((D, D), 0.1); cpar = np.full(D, 4.0); gpar = np.full(D, 0.6)
    lam_a = np.zeros(len(ta)); lam_i = np.zeros(len(r))
    na = len(ta); N = na + len(r)
    par_t = np.zeros(N, np.int64); lag_e = np.zeros(N); pch = np.zeros(N)
    d0 = np.zeros(len(r))
    alltyp = np.r_[ka, np.full(len(r), 2)]
    burn = sweeps // 2 if burn is None else burn
    accA = np.zeros((D, D)); accF = np.zeros(D); nacc = 0
    hist = []
    trace = []
    for sw in range(sweeps):
        tab = make_tab(cpar, gpar)
        all_lams(ta, ka, sta, tau, r, sti, wmax, A, tab, t_start, soff, nst, Lv, phi, lam_a, lam_i)
        move_taus(i_lo, i_hi, ta, ka, tau, r, sti, wlo, whi, defer, sa, wmax, cut_i, A, tab, cpar[2], gpar[2], p, t_start,
                  soff, nst, Lv, phi, lam_a, lam_i, rng.uniform(size=(len(r), 3 * NMH)),
                  rng.uniform(size=len(r)))
        sample_labels(ta, ka, sta, tau, r, sti, wmax, A, tab, t_start, soff, nst, Lv, phi,
                      rng.uniform(size=na), rng.uniform(size=len(r)), par_t, lag_e, pch)
        # ---- levels and profile from the background events
        alltime = np.r_[ta, tau]; allst = np.r_[sta, sti]
        bg = par_t == -1
        stp = np.minimum(((alltime[bg] - t_start[allst[bg]]) / DT).astype(np.int64), nst[allst[bg]] - 1) + soff[allst[bg]]
        cnt = np.zeros((D, NS)); np.add.at(cnt, (alltyp[bg], stp), 1.0)
        expo = phi[:, sbin] * steplen[None, :]
        if smooth > 0:
            # shortcut control: plug-in level = Gaussian-smoothed background counts / expected counts per type and
            # epoch (width `smooth` steps of 60 s, prior weight 2 events), snapped to the level grid
            from scipy.ndimage import gaussian_filter1d
            for s_ in range(len(t_start)):
                sl = slice(soff[s_], soff[s_] + nst[s_])
                lv = ((gaussian_filter1d(cnt[:, sl], smooth, axis=1, mode="nearest") + 2.0)
                      / (gaussian_filter1d(expo[:, sl], smooth, axis=1, mode="nearest") + 2.0))
                Lv[:, sl] = Lq[np.clip(np.rint((np.log(lv) + LOG_RANGE) / (2 * LOG_RANGE / (NQ - 1))), 0,
                                       NQ - 1).astype(np.int64)]
        elif level == "factor":
            # Gibbs within the sweep: the type factors D_i given C (exposure C phi_i, each type's own counts), then
            # C given the D_i (exposure sum_i D_i phi_i, the summed counts)
            cv = comf.values()
            typf.sample(cnt, expo * cv, rng, soff, nst)
            comf.sample(cnt.sum(0, keepdims=True), (expo * typf.values()).sum(0, keepdims=True), rng, soff, nst)
            # only the product with the profile enters the likelihood: keep every factor's mean log value at 0 (the
            # profile M-step below absorbs the constant)
            comf.recentre(); typf.recentre()
            comf.refresh_prior(); typf.refresh_prior()
            Lv = comf.values() * typf.values()
        elif level == "indep":
            typf.sample(cnt, expo, rng, soff, nst)
            typf.recentre()
            typf.refresh_prior()
            Lv = typf.values()
        num = np.zeros((D, K)); den = np.zeros((D, K))
        for i in range(D):
            np.add.at(num[i], sbin, cnt[i])
            np.add.at(den[i], sbin, Lv[i] * steplen)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        # ---- cascade M-step
        ch = par_t >= 0
        cb = np.r_[t_end[sta], cut_i] - alltime
        for jt in range(D):
            sel = ch & (par_t == jt)
            if sel.sum() < 10:
                continue
            res = minimize(kernel_obj, np.log([cpar[jt], gpar[jt]]), args=(lag_e[sel], cb[alltyp == jt]),
                           method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                           options={"maxiter": 30})
            cpar[jt], gpar[jt] = np.exp(res.x)
        M = masses(alltyp, cb, cpar, gpar)
        cnt2 = np.zeros((D, D)); np.add.at(cnt2, (alltyp[ch], par_t[ch]), 1.0)
        A = cnt2 / np.maximum(M[None, :], 1e-12)
        sample_d0(tau, r, defer, sa, p, rng.uniform(size=len(r)), d0)
        h = np.histogram(np.clip(d0, 0, DMAX - 1e-9), bins=EDGES)[0]
        p = (h + 5.0 * wid / wid.sum()) / (h.sum() + 5.0)
        ps = p[short].sum()
        if ps < 0.25:                        # the stated restriction: project onto P(D <= 2) >= 0.25
            p = np.where(short, p * 0.25 / ps, p * 0.75 / (1.0 - ps))
        trace.append([sw, round(float(A[0, 2]), 4), round(float(A[2, 0]), 4), round(float(p[:4].sum()), 4)])
        if accel > 0 and sw < burn:
            # parameter extrapolation along the slow drift (burn-in only): every 20 sweeps compare the means of the
            # last two 10-sweep windows and step accel times their difference further
            hist.append((A.copy(), np.log(cpar), np.log(gpar), np.log(p)))
            if len(hist) == 20:
                m1 = [np.mean([h[q] for h in hist[:10]], axis=0) for q in range(4)]
                m2 = [np.mean([h[q] for h in hist[10:]], axis=0) for q in range(4)]
                A = np.maximum(m2[0] + accel * (m2[0] - m1[0]), 0.0)
                cpar = np.clip(np.exp(m2[1] + accel * (m2[1] - m1[1])), C_LO, C_HI)
                gpar = np.clip(np.exp(m2[2] + accel * (m2[2] - m1[2])), G_LO, G_HI)
                lp = m2[3] + accel * (m2[3] - m1[3]); p = np.exp(lp - lp.max()); p /= p.sum()
                hist = []
        if sw >= burn:
            accA += A
            accF += np.bincount(alltyp, weights=pch, minlength=D) / np.bincount(alltyp, minlength=D)
            nacc += 1
    A = accA / nacc; f = accF / nacc
    return dict(A=A.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=f.round(4).tolist(),
                c=cpar.round(3).tolist(), gamma=gpar.round(3).tolist(), p=p.round(4).tolist(),
                type_sigma=round(typf.sigma, 3), type_dwell=round(DT / typf.pj, 1),
                common_sigma=None if comf is None else round(comf.sigma, 3),
                common_dwell=None if comf is None else round(DT / comf.pj, 1),
                deferred=float(defer.mean()), trace=trace)


def estimate(data_dir):
    est = fit(data_dir)
    A = np.where(np.asarray(est["A"]) < 1e-4, 0.0, np.asarray(est["A"]))
    f = np.clip(np.asarray(est["f"]), 0.0, 1.0)
    return {"cascade_matrix": [[float(x) for x in row] for row in A.round(6)],
            "caused_fraction": [float(x) for x in f.round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--mode", default="exact")
    ap.add_argument("--level", default="factor", choices=["factor", "indep", "none"])
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--accel", type=float, default=0.0)
    ap.add_argument("--sweeps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.diag:
        import time
        t0 = time.time()
        est = fit(args.data_dir, sweeps=args.sweeps, seed=args.seed, mode=args.mode, level=args.level,
                  smooth=args.smooth, accel=args.accel)
        est["seconds"] = round(time.time() - t0, 1)
        with open(args.output, "w") as fh:
            json.dump(est, fh, indent=1)
    else:
        out = estimate(args.data_dir)
        with open(args.output, "w") as fh:
            json.dump(out, fh, indent=1)
