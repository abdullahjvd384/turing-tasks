"""Reference estimator for patient-order-reflexivity.

Latent role of every trade (updated by a Gibbs sweep in time order):
  0 X  impatient exogenous primary trade (trades when its decision arises)
  1 T  patient exogenous primary trade whose patience ran out
  2 R  patient exogenous primary trade released by an earlier trade of its instrument (its trigger), 0.05-3 s before
  3 E  evoked primary trade (parent: an earlier trade, 0.05-600.05 s before)
  4 F  later trade (leg) of an earlier primary trade, 0.01-2 s before it; legs never lead legs

Given the level path and the parameters, primary trades on instrument i occur at rate
    (1 - q_i) L0_i(t)                                     impatient decisions, L0_i = L_i(t) phi_i(hour)
  + q_i int_{t_last}^{t} L0_i(u) f_i(t - u) du            patience runs out (no trade on i since the decision arose)
  + sum_{trades l on i} Pi_l r_i(t - t_l)                 released by trade l
  + sum_{trades l} B[i, c_l] g_{c_l}(t - t_l)             evoked
with f_i / S_i the patience density / survival (piecewise-constant hazard on 11 age bins, unrestricted), r_i the
release-delay density (12 log-spaced bins on [0.05, 3] s) and Pi_l = q_i int_{t_prev(l)}^{t_l} L0_i(u) S_i(t_l - u) du
the expected number of patient decisions waiting on i when trade l occurs (t_prev(l): the previous trade on i). The
pools depend on trade times only, so a role change moves no other trade's factor. Integrals are exact: on every piece
of a waiting interval both the level cell and the hazard bin are constant. Legs: Janossy ratios (n + 1) p_{n+1} / p_n
of an unrestricted count law p_0..p_15, a free instrument matrix and a delay histogram. Cause inheritance: a leg has
the kind of its primary.
Level: Markov jump process on a 41-point log grid per instrument (60-s steps), sampled by forward filtering and
backward sampling from the ARRIVAL times of all exogenous decisions, which form a Cox process: impatient decisions
arrive at their trade, patient ones at a latent time sampled exactly in their waiting interval.
M-step after every sweep: q_i, the patience hazard (events / exposure of the augmented patient decisions), the release
delays, the daily profile, B and (c_j, gamma_j) (exact truncated likelihood with end-of-record censoring), the burst
law, the level parameters. Reported: A = (I + M) B with M = E[n] mix^T, endogenous and released fractions as average
role probabilities (Rao-Blackwellised), averaged over the second half of 300 sweeps; fixed seed (deterministic).

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

D = 3
DAY = 86400.0
DT = 60.0
NH = 24
Q = 41
LOGR = 3.0
LAT = 0.05                      # reaction latency: evocations and releases come at least 0.05 s after their trade
L_CUT = 600.0
G_HI = LAT + L_CUT
LEG_W = 2.0
HB = 8
NMAX = 15
REL_LO, REL_HI = 0.05, 3.0
RB = 12
REDGE = np.exp(np.linspace(np.log(REL_LO - 0.001), np.log(REL_HI + 0.001), RB + 1))
AEDGE = np.array([0.0, 15, 30, 60, 120, 240, 480, 960, 1920, 3840, 7680, 1e12])
NA = AEDGE.size - 1
C_LO, C_HI, GA_LO, GA_HI = 2.0, 20.0, 0.4, 0.9
MODES = dict(full=1, none=0, const=2, notimeout=3, react=4)


@njit(cache=False)
def build_pairs(t):
    n = t.size
    ptr = np.zeros(n + 1, np.int64)
    a = 0
    for k in range(n):
        while t[k] - t[a] > G_HI:
            a += 1
        ptr[k + 1] = ptr[k] + k - a
    pl = np.empty(ptr[n], np.int64)
    lg = np.empty(ptr[n])
    a = 0
    m = 0
    for k in range(n):
        while t[k] - t[a] > G_HI:
            a += 1
        for l in range(a, k):
            pl[m] = l
            lg[m] = t[k] - t[l]
            m += 1
    return ptr, pl, lg


@njit(cache=False)
def gpdf(s, cc, gg):
    if s < LAT:
        return 0.0
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return gg / cc * (1.0 + (s - LAT) / cc) ** (-1.0 - gg) / z


@njit(cache=False)
def gcdf(s, cc, gg):
    if s <= LAT:
        return 0.0
    if s >= G_HI:
        return 1.0
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (1.0 - (1.0 + (s - LAT) / cc) ** (-gg)) / z


@njit(cache=False)
def pieces(tk, g0, i, lam0, hz, Hc, use_f, inf_pat, pw, pa0, pa1, ph):
    """Split the waiting interval (g0, tk] into pieces with constant level cell and hazard bin.
    pw[m]: integral over the piece of L0(u) S(tk - u) (use_f False) or L0(u) f(tk - u) (use_f True);
    pa0 / pa1: ages at the piece ends (pa0 < pa1); ph: hazard on the piece. Returns the number of pieces."""
    m = 0
    a = 0.0
    amax = tk - g0
    b = 0
    while a < amax and m < pw.size:
        u = tk - a
        cell = int(u / DT)
        if cell * DT >= u:
            cell -= 1
        a_cell = tk - cell * DT                     # age at the start of the level cell
        while b < NA - 1 and a >= AEDGE[b + 1]:
            b += 1
        a1 = min(amax, a_cell, AEDGE[b + 1])
        if a1 <= a:
            a1 = min(amax, a + 1e-9)
        lv = lam0[i, max(cell, 0)]
        if inf_pat:
            h = 0.0
            s0 = 1.0
        else:
            h = hz[i, b]
            s0 = np.exp(-(Hc[i, b] + h * (a - AEDGE[b])))
        w = a1 - a
        if use_f:
            v = lv * s0 * (1.0 - np.exp(-h * w))
        elif h > 0.0:
            v = lv * s0 * (1.0 - np.exp(-h * w)) / h
        else:
            v = lv * s0 * w
        pw[m] = v; pa0[m] = a; pa1[m] = a1; ph[m] = h
        m += 1
        a = a1
    return m


@njit(cache=False)
def gap_integrals(t, c, prev, lam0, hz, Hc, q, inf_pat, PI, IT, pw, pa0, pa1, ph):
    for k in range(t.size):
        i = c[k]
        g0 = 0.0 if prev[k] < 0 else t[prev[k]]
        m = pieces(t[k], g0, i, lam0, hz, Hc, False, inf_pat, pw, pa0, pa1, ph)
        s = 0.0
        for r in range(m):
            s += pw[r]
        PI[k] = q[i] * s
        if inf_pat:
            IT[k] = 0.0
        else:
            m = pieces(t[k], g0, i, lam0, hz, Hc, True, inf_pat, pw, pa0, pa1, ph)
            s = 0.0
            for r in range(m):
                s += pw[r]
            IT[k] = q[i] * s


@njit(cache=False)
def sample_age(tk, g0, i, lam0, hz, Hc, use_f, inf_pat, u1, u2, pw, pa0, pa1, ph):
    """Age (tk - arrival) of a patient decision waiting in (g0, tk], density ~ L0 S (released at tk) or L0 f
    (timed out at tk); exact within each piece (truncated exponential in the age)."""
    m = pieces(tk, g0, i, lam0, hz, Hc, use_f, inf_pat, pw, pa0, pa1, ph)
    tot = 0.0
    for r in range(m):
        tot += pw[r]
    if m == 0 or tot <= 0.0:
        return 0.0
    x = u1 * tot
    r = m - 1
    acc = 0.0
    for s in range(m):
        acc += pw[s]
        if x <= acc:
            r = s
            break
    w = pa1[r] - pa0[r]
    h = ph[r]
    if h * w < 1e-9:
        return pa0[r] + u2 * w
    return pa0[r] - np.log(1.0 - u2 * (1.0 - np.exp(-h * w))) / h


@njit(cache=False)
def gibbs(t, c, cell, ptr, pl, lg, lam0, B, cp, gp, pc, mixq, legh, q, rd, PI, IT, role, link, nleg,
          mode, u, pE, pR, pEp, pRp, wbuf, kbuf, lbuf):
    n = t.size
    Rn = np.zeros(NMAX + 1)
    for m in range(NMAX):
        Rn[m] = (m + 1) * pc[m + 1] / max(pc[m], 1e-300)
    hw = LEG_W / HB
    p0 = pc[0]
    for k in range(n):
        if role[k] == 4:
            nleg[link[k]] -= 1
        leader = nleg[k] > 0
        i = c[k]
        L0 = lam0[i, cell[k]]
        if mode == 1 or mode == 3:
            wx = (1.0 - q[i]) * L0 * p0
        else:
            wx = L0 * p0
        wbuf[0] = wx; kbuf[0] = 0; lbuf[0] = -1
        tot = wx; te = 0.0; tr = 0.0; tep = 0.0; trp = 0.0
        m = 1
        if mode == 1:
            v = IT[k] * p0
            wbuf[m] = v; kbuf[m] = 1; lbuf[m] = -1; tot += v; m += 1
        for pp in range(ptr[k], ptr[k + 1]):
            if m >= wbuf.size - 3:
                break
            l = pl[pp]; s = lg[pp]; j = c[l]
            if s >= LAT:
                v = B[i, j] * gpdf(s, cp[j], gp[j]) * p0
                wbuf[m] = v; kbuf[m] = 3; lbuf[m] = l; tot += v; te += v; tep += v; m += 1
            if mode != 0 and j == i and s >= REDGE[0] and s <= REDGE[RB]:
                b = 0
                while b < RB - 1 and s >= REDGE[b + 1]:
                    b += 1
                v = PI[l] * rd[i, b] / (REDGE[b + 1] - REDGE[b]) * p0
                wbuf[m] = v; kbuf[m] = 2; lbuf[m] = l; tot += v
                if mode == 4:
                    te += v; tep += v
                else:
                    tr += v; trp += v
                m += 1
            if (not leader) and s > 0.0 and s <= LEG_W + 0.001 and role[l] != 4 and nleg[l] < NMAX:
                b = min(int(s / hw), HB - 1)
                v = Rn[nleg[l]] * mixq[j, i] * legh[b] / hw
                wbuf[m] = v; kbuf[m] = 4; lbuf[m] = l; tot += v
                if role[l] == 3 or (role[l] == 2 and mode == 4):
                    te += v
                elif role[l] == 2:
                    tr += v
                m += 1
        pE[k] = te / tot; pR[k] = tr / tot; pEp[k] = tep / tot; pRp[k] = trp / tot
        x = u[k] * tot
        acc = 0.0
        sel = m - 1
        for r in range(m):
            acc += wbuf[r]
            if x <= acc:
                sel = r
                break
        role[k] = kbuf[sel]; link[k] = lbuf[sel]
        if kbuf[sel] == 4:
            nleg[lbuf[sel]] += 1


@njit(cache=False)
def arrivals(t, c, prev, role, link, lam0, hz, Hc, mode, U, cntc, ev, ex, pw, pa0, pa1, ph):
    """Arrival cells of all exogenous decisions (level counts) and the patience data (events / exposure)."""
    nc = cntc.shape[1]
    for k in range(t.size):
        r = role[k]
        i = c[k]
        if r == 0 or (r == 2 and (mode == 2 or mode == 4)):
            if r == 0:
                cntc[i, min(int(t[k] / DT), nc - 1)] += 1.0
            continue
        if r == 1 or r == 2:
            if r == 1:
                end = t[k]; g0 = 0.0 if prev[k] < 0 else t[prev[k]]
            else:
                l = link[k]; end = t[l]; g0 = 0.0 if prev[l] < 0 else t[prev[l]]
            a = sample_age(end, g0, i, lam0, hz, Hc, r == 1, mode == 3, U[k, 0], U[k, 1], pw, pa0, pa1, ph)
            cntc[i, min(max(int((end - a) / DT), 0), nc - 1)] += 1.0
            for b in range(NA):
                lo = AEDGE[b]
                if a <= lo:
                    break
                hi = AEDGE[b + 1]
                ex[i, b] += min(a, hi) - lo
                if r == 1 and a <= hi:
                    ev[i, b] += 1.0


@njit(cache=False)
def ffbs(cnt, phicell, Lq, prior, p, uj, up, Lidx):
    nI, nc = cnt.shape
    lq = np.log(Lq)
    al = np.empty((nc, Q))
    jumps = 0.0; ss = 0.0; nd = 0.0
    for i in range(nI):
        for s in range(nc):
            mx = -1e300
            for g in range(Q):
                v = cnt[i, s] * lq[g] - Lq[g] * phicell[i, s] * DT
                al[s, g] = v
                if v > mx:
                    mx = v
            for g in range(Q):
                al[s, g] = np.exp(al[s, g] - mx)
        z = 0.0
        for g in range(Q):
            al[0, g] *= prior[g]; z += al[0, g]
        for g in range(Q):
            al[0, g] /= z
        for s in range(1, nc):
            z = 0.0
            for g in range(Q):
                al[s, g] *= (1 - p) * al[s - 1, g] + p * prior[g]; z += al[s, g]
            for g in range(Q):
                al[s, g] /= z
        x = up[i, nc - 1]; acc = 0.0; cur = Q - 1
        for g in range(Q):
            acc += al[nc - 1, g]
            if x <= acc:
                cur = g; break
        Lidx[i, nc - 1] = cur
        for s in range(nc - 2, -1, -1):
            stay = (1 - p) * al[s, cur]
            jp = p * prior[cur]
            if uj[i, s] < jp / (jp + stay):
                jumps += 1.0; ss += lq[cur] ** 2; nd += 1.0
                x = up[i, s]; acc = 0.0; nx = Q - 1
                for g in range(Q):
                    acc += al[s, g]
                    if x <= acc:
                        nx = g; break
                cur = nx
            Lidx[i, s] = cur
        ss += lq[Lidx[i, 0]] ** 2; nd += 1.0
    return jumps, ss, nd


@njit(cache=False)
def kobj(x, lags, cens):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for s in lags:
        v += np.log(max(gpdf(s, cc, gg), 1e-300))
    mm = 0.0
    for b in cens:
        mm += gcdf(b, cc, gg)
    return -(v - lags.size * np.log(mm))


@njit(cache=False)
def exposure(c, cens, cp, gp):
    out = np.zeros(D)
    for l in range(c.size):
        out[c[l]] += gcdf(cens[l], cp[c[l]], gp[c[l]])
    return out


class JumpLevel:
    """Markov jump level on a 41-point log grid: keep with probability 1 - p per 60-s step, otherwise a fresh value
    from a discretised log-normal prior (log-sd sigma); p and sigma by the M-step; FFBS per instrument."""

    def __init__(self, nc):
        self.lgrid = np.linspace(-LOGR, LOGR, Q); self.Lq = np.exp(self.lgrid)
        self.sig = 0.5; self.p = 1 - np.exp(-DT / 1800.0)
        self.idx = np.full((D, nc), Q // 2, np.int64)

    def values(self):
        return self.Lq[self.idx]

    def update(self, cntc, phicell, rng):
        prior = np.exp(-0.5 * (self.lgrid / self.sig) ** 2); prior /= prior.sum()
        nc = cntc.shape[1]
        jumps, ss, nd = ffbs(cntc, phicell, self.Lq, prior, self.p, rng.uniform(size=(D, nc)),
                             rng.uniform(size=(D, nc)), self.idx)
        self.sig = float(np.sqrt(ss / nd)); self.p = min(max(jumps / (D * (nc - 1)), 1e-6), 0.5)

    def diag(self):
        return dict(sigma=round(self.sig, 4), dwell=round(DT / self.p, 1))


class FlatLevel:
    """No level (control): L = 1."""

    def __init__(self, nc):
        self.v = np.ones((D, nc))

    def values(self):
        return self.v

    def update(self, cntc, phicell, rng):
        pass

    def diag(self):
        return {}


def fit(data_dir, mode="full", nolevel=False, sweeps=300, seed=0, level_cls=None, counted=False):
    md = MODES[mode]
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    c = tr["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    n = t.size; T = t1 - t0
    nc = int(np.ceil(T / DT))
    cell = np.minimum((t / DT).astype(np.int64), nc - 1)
    hcell = (((np.arange(nc) + 0.5) * DT + t0) % DAY / 3600.0).astype(np.int64) % NH
    prev = np.full(n, -1, np.int64)
    last = np.full(D, -1, np.int64)
    for k in range(n):
        prev[k] = last[c[k]]; last[c[k]] = k
    cens = T - t
    ptr, pl, lg = build_pairs(t)
    nI = np.maximum(np.bincount(c, minlength=D).astype(float), 1.0)
    B = np.full((D, D), 0.08); cp = np.full(D, 6.0); gp = np.full(D, 0.6)
    pc = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    mixq = np.full((D, D), 1.0 / D); legh = np.full(HB, 1.0 / HB)
    q = np.full(D, 0.3 if md in (1, 3) else 0.0)
    hz = np.full((D, NA), 1.0 / 300.0)
    rd = np.full((D, RB), 1.0 / RB)
    amp_c = np.full(D, 0.05)
    phi = np.repeat((0.4 * nI / T)[:, None], NH, 1)
    level = (FlatLevel if nolevel else (level_cls or JumpLevel))(nc)
    role = np.zeros(n, np.int64); link = np.full(n, -1, np.int64); nleg = np.zeros(n, np.int64)
    pE = np.zeros(n); pR = np.zeros(n); pEp = np.zeros(n); pRp = np.zeros(n)
    PI = np.zeros(n); IT = np.zeros(n)
    wbuf = np.zeros(16384); kbuf = np.zeros(16384, np.int64); lbuf = np.zeros(16384, np.int64)
    pw = np.zeros(4096); pa0 = np.zeros(4096); pa1 = np.zeros(4096); ph = np.zeros(4096)
    burn = sweeps // 2
    acc = dict(A=np.zeros((D, D)), f=np.zeros(D), r=np.zeros(D), B=np.zeros((D, D)), fp=np.zeros(D), rp=np.zeros(D))
    na = 0
    tic = time.time()
    for sw in range(sweeps):
        Lv = level.values()
        lam0 = Lv * phi[:, hcell]
        Hc = np.zeros((D, NA))
        Hc[:, 1:] = np.cumsum(hz[:, :-1] * np.diff(AEDGE)[None, :-1], axis=1)
        if md in (1, 3):
            gap_integrals(t, c, prev, lam0, hz, Hc, q, md == 3, PI, IT, pw, pa0, pa1, ph)
        elif md in (2, 4):
            PI[:] = amp_c[c]; IT[:] = 0.0
        gibbs(t, c, cell, ptr, pl, lg, lam0, B, cp, gp, pc, mixq, legh, q, rd, PI, IT, role, link, nleg, md,
              rng.uniform(size=n), pE, pR, pEp, pRp, wbuf, kbuf, lbuf)
        cntc = np.zeros((D, nc)); ev = np.zeros((D, NA)); ex = np.zeros((D, NA))
        arrivals(t, c, prev, role, link, lam0, hz, Hc, md, rng.uniform(size=(n, 2)), cntc, ev, ex, pw, pa0, pa1, ph)
        level.update(cntc, phi[:, hcell], rng)
        Lv = level.values()
        # ---- M-step
        num = np.zeros((D, NH)); den = np.zeros((D, NH))
        for i in range(D):
            np.add.at(num[i], hcell, cntc[i]); np.add.at(den[i], hcell, Lv[i] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        nX = np.bincount(c[role == 0], minlength=D); nT = np.bincount(c[role == 1], minlength=D)
        nR = np.bincount(c[role == 2], minlength=D)
        if md in (1, 3):
            q = np.clip((nT + nR) / np.maximum(nX + nT + nR, 1), 1e-4, 0.999)
        if md == 1:
            hz = (ev + 0.05) / (ex + 0.05 * 300.0)
        if md in (2, 4):
            amp_c = np.maximum(nR / nI, 1e-5)
        if md != 0:
            for i in range(D):
                sel = (role == 2) & (c == i)
                h = np.histogram(t[sel] - t[link[sel]], REDGE)[0] + 0.2
                rd[i] = h / h.sum()
        ch = role == 3
        pa = link[ch]; lag = t[ch] - t[pa]
        for j in range(D):
            sel = c[pa] == j
            if sel.sum() >= 5:
                res = minimize(kobj, np.log([cp[j], gp[j]]), args=(lag[sel], cens[c == j]), method="L-BFGS-B",
                               bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(GA_LO), np.log(GA_HI))],
                               options={"maxiter": 20})
                cp[j], gp[j] = np.exp(res.x)
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pa]), 1.0)
        B = cnt / np.maximum(exposure(c, cens, cp, gp)[None, :], 1e-12)
        prim = role != 4
        hist = np.bincount(nleg[prim], minlength=NMAX + 1)[:NMAX + 1] + 0.5
        pc = hist / hist.sum()
        fo = role == 4; pf = link[fo]
        mq = np.zeros((D, D)); np.add.at(mq, (c[pf], c[fo]), 1.0); mq += 0.5
        mixq = mq / mq.sum(1, keepdims=True)
        hh = np.bincount(np.minimum(((t[fo] - t[pf]) / (LEG_W / HB)).astype(int), HB - 1), minlength=HB) + 0.5
        legh = hh / hh.sum()
        if sw >= burn:
            Mb = (np.arange(NMAX + 1) * pc).sum() * mixq.T
            acc["A"] += (np.eye(D) + Mb) @ B
            acc["B"] += B
            if counted:                                   # fractions from the sampled roles (cause inherited)
                kind = np.where(role == 4, role[np.maximum(link, 0)], role)
                acc["f"] += np.bincount(c, weights=(kind == 3) * 1.0, minlength=D) / nI
                acc["r"] += np.bincount(c, weights=(kind == 2) * 1.0, minlength=D) / nI
            else:
                acc["f"] += np.bincount(c, weights=pE, minlength=D) / nI
                acc["r"] += np.bincount(c, weights=pR, minlength=D) / nI
            acc["fp"] += np.bincount(c, weights=pEp, minlength=D) / nI
            acc["rp"] += np.bincount(c, weights=pRp, minlength=D) / nI
            na += 1
    est = {k: v / na for k, v in acc.items()}
    meanpat = [float(np.sum(np.exp(-np.r_[0.0, np.cumsum(hz[i, :-1] * np.diff(AEDGE)[:-1])]) *
                            (1 - np.exp(-hz[i] * np.diff(AEDGE))) / hz[i])) for i in range(D)]
    diag = dict(q=q.round(4).tolist(), mean_patience=np.round(meanpat, 1).tolist(), c=cp.round(3).tolist(),
                gamma=gp.round(4).tolist(), level=level.diag(),
                burst_count=pc.round(4).tolist(), seconds=round(time.time() - tic, 1),
                noinherit=dict(branching_matrix=est["B"].round(6).tolist(), endogenous_fraction=est["fp"].round(6).tolist(),
                               released_fraction=est["rp"].round(6).tolist()))
    return est, diag


def answer(est):
    """The output object: A rounded, fractions clipped to [0, 1] with endogenous + released <= 1."""
    A = np.where(est["A"] < 1e-6, 0.0, est["A"]).round(6)
    f = np.clip(est["f"], 0.0, 1.0).round(6)
    r = np.minimum(np.clip(est["r"], 0.0, 1.0).round(6), (1.0 - f).round(6))
    return {"branching_matrix": [[float(x) for x in row] for row in A],
            "endogenous_fraction": [float(x) for x in f],
            "released_fraction": [float(max(x, 0.0)) for x in r]}


def estimate(data_dir):
    return answer(fit(data_dir)[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)
