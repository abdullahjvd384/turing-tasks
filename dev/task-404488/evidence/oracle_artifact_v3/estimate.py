"""Reference estimator for superseded-reaction reflexivity (task 404488).

Model (the stated one, with the unstated parts made flexible):
  * decisions: a decision is exogenous or evoked; its primary (first) trade may be followed by legs (later trades of
    the same decision) 0.01-2 s after it; legs never lead bursts; every trade of a decision has its cause;
  * evocation with supersession by cuts: every trade on instrument j after the first is a cut with probability
    1 - delta if its decision differs from the previous trade's on j and eps if it is the same (eps <= 0.5,
    delta <= 0.15, one pair per dataset, fitted); a trade y of instrument j is LIVE until 0.05 s after the first
    later cut on j (inf if none); the rate of evoked primary trades on instrument i is
    lam_i(t) = sum over live trades y of B[i, c_y] g_{c_y}(t - t_y), g the stated truncated power law shifted by the
    0.05-s latency (c in [2, 20] s, gamma in [0.4, 0.9]);
  * exogenous primaries: Cox process L_i(t) phi_i(hour), phi a 24-bin daily profile, L_i = C D_i a common factor
    times an instrument factor, each on a 41-point log grid with a jump-or-drift Markov transition per 60-s step
    (stay / move one grid point with probability a each way, or with probability p a fresh draw from a log-normal
    prior); p, a, the prior sd are fitted per factor kind, with the stated correlation bound (one minus the 60-s
    correlation at most 60/1200) imposed on (p, a);
  * bursts: count law p_n (n = 0..15), leg-instrument matrix and an 8-bin delay histogram, unrestricted, shared by
    every decision.

Fit: stochastic EM (Celeux and Diebolt 1985). Each sweep: forward filtering / backward sampling of the factor
paths from the exogenous primaries (Carter and Kohn 1994), D_i given C, then C given D; a Gibbs sweep over the
trades in time order, drawing jointly each trade's role (exogenous primary, evoked primary, or leg of an earlier
primary within 2 s), its cut flag and the cut flag of the next trade on its instrument from their exact full
conditional. Given the flags, liveness does not depend on the roles; the partition enters through the flag prior
(eps, delta), and a flag change changes the liveness of the run it ends or extends: the compensator change and the
change of the evoked rate at every later evoked primary trade in the affected window (checked against brute-force
complete-data likelihoods in solution/evidence/gibbs_unit_test.txt). M-step: B and (c_j, gamma_j) by the exact
likelihood with the parents integrated out (responsibilities) and each parent's exposure G_j(e_y - t_y) up to the
end of its liveness (or of the record); eps and delta, the burst law, the profile and the level parameters by
counts.
Reported (averages over the second half of 400 sweeps, fixed seed):
  A = (I + M) B with M[i][k] = E[n] mix[k][i]; the endogenous fraction as the Rao-Blackwellised probability that a
  trade's decision is evoked; the abandoned share of instrument j as the mean over its trades of 1 - G_j(e_y - t_y).
Alternatives used only by the negative controls: mode "perfect" (exact reading, eps = delta = 0), "lastprint"
(every trade is a cut), "linear" (nothing is superseded), "merge2" (trades within 2 s of a run's first trade on an
instrument count as one decision, no reading errors); level options "indep" (three independent levels, no common
factor), "none" (level fixed at 1) and "smooth:W" (a Gaussian smoother of width W seconds).

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import time as _time

import numpy as np
import pandas as pd
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

D = 3
CUT = 600.0
LAT = 0.05
SUP_HI = LAT + CUT + 0.002          # beyond this lag a trade's kernel is exhausted
LAG_LO = LAT - 0.0015              # recorded (ms-rounded) evocation lags start here
LEG_LO, LEG_HI = 0.0085, 2.0015     # recorded leg lags
DAY = 86400.0
DT = 60.0
NH = 24
Q = 41
LOGSPAN = 3.0
HB = 8
NMAX = 15
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
INF = 1e30
MODE_FULL, MODE_LAST, MODE_LIN = 0, 1, 2
SWEEPS = 400
EPS_MAX, DELTA_MAX = 0.5, 0.15        # stated bounds of the recognition errors
CORR_RATE = DT / 1200.0             # stated: a level factor loses at most u/1200 of its correlation in u seconds
GSTEP = 2 * LOGSPAN / (Q - 1)        # log-level grid step


@njit(cache=False)
def kdens(s, cc, gg):
    x = s - LAT
    if x < 0.0:
        x = 0.0
    if x > CUT:
        return 0.0
    z = 1.0 - (1.0 + CUT / cc) ** (-gg)
    return (gg / cc) * (1.0 + x / cc) ** (-(1.0 + gg)) / z


@njit(cache=False)
def kcdf(s, cc, gg):
    x = s - LAT
    if x <= 0.0:
        return 0.0
    if x >= CUT:
        return 1.0
    z = 1.0 - (1.0 + CUT / cc) ** (-gg)
    return (1.0 - (1.0 + x / cc) ** (-gg)) / z


@njit(cache=False)
def build_pairs(t):
    N = t.shape[0]
    ptr = np.zeros(N + 1, np.int64)
    lo = 0
    for k in range(N):
        while t[k] - t[lo] > SUP_HI:
            lo += 1
        cnt = 0
        for y in range(lo, k):
            if t[k] - t[y] >= LAG_LO:
                cnt += 1
        ptr[k + 1] = ptr[k] + cnt
    src = np.zeros(ptr[N], np.int64)
    lo = 0
    m = 0
    for k in range(N):
        while t[k] - t[lo] > SUP_HI:
            lo += 1
        for y in range(lo, k):
            if t[k] - t[y] >= LAG_LO:
                src[m] = y
                m += 1
    return ptr, src


@njit(cache=False)
def same_inst_links(c):
    N = c.shape[0]
    prv = np.full(N, -1, np.int64)
    nxt = np.full(N, N, np.int64)
    last = np.full(D, -1, np.int64)
    for k in range(N):
        j = c[k]
        if last[j] >= 0:
            prv[k] = last[j]
            nxt[last[j]] = k
        last[j] = k
    return prv, nxt


@njit(cache=False)
def recompute_S(t, R, nxt, mode, S):
    """End of liveness of every trade: 0.05 s after the first later print on its instrument read as a new parent
    (R = 1); inf if none. MODE_LAST: every print is read as new; MODE_LIN: nothing ends liveness."""
    N = t.shape[0]
    for k in range(N - 1, -1, -1):
        z = nxt[k]
        if mode == MODE_LIN or z >= N:
            S[k] = INF
        elif mode == MODE_LAST or R[z] == 1:
            S[k] = t[z] + LAT
        else:
            S[k] = S[z]


@njit(cache=False)
def flags_from(dec, prv, R):
    """Re-key flags of exact recognition: a print is read as new iff its decision differs from the previous print's."""
    for k in range(dec.shape[0]):
        R[k] = 1 if prv[k] < 0 or dec[prv[k]] != dec[k] else 0


@njit(cache=False)
def recompute_lam(t, c, ptr, src, S, B, cpar, gpar, lam):
    N = t.shape[0]
    for k in range(N):
        v = 0.0
        i = c[k]
        for m in range(ptr[k], ptr[k + 1]):
            y = src[m]
            if S[y] >= t[k]:
                v += B[i, c[y]] * kdens(t[k] - t[y], cpar[c[y]], gpar[c[y]])
        lam[k] = v


@njit(cache=False)
def scan_R(t, R, nxt, start, N, tcap):
    """0.05 s after the first print at or after `start` on the chain that is read as new (inf beyond tcap / none)."""
    z = start
    while z < N:
        if t[z] > tcap:
            return INF
        if R[z] == 1:
            return t[z] + LAT
        z = nxt[z]
    return INF


@njit(cache=False)
def log_flag(same, f, le1, le0, ld1, ld0):
    """log P(flag f | the print's decision equals (same) or differs from the previous print's)."""
    if same:
        return le1 if f == 1 else le0
    return ld1 if f == 1 else ld0


@njit(cache=False)
def gibbs_sweep(t, c, T, ptr, src, prv, nxt, mode, role, lead, nleg, dec, R, S, lam,
                mu, B, cpar, gpar, pn, mix, hb, leps, u, pendo, probe, pout):
    """One Gibbs sweep in time order. Each trade k gets a JOINT draw of its role (exogenous primary, evoked primary,
    or leg of an earlier primary within 2 s) and, in MODE_FULL, of the re-key flags of k and of the next print on its
    instrument, from their exact full conditional. Given the flags, liveness does not depend on the roles: the flags
    of k and of the next print fix the liveness of the run of trades still live before k and of k itself (the
    non-local part: compensator and evoked-rate changes, at most four flag scenarios), and the roles enter through
    the flag prior (a print of the previous print's decision is read as new w.p. eps, a print of another decision is
    read as continuing w.p. delta). leps = (log eps, log(1 - eps), log(1 - delta), log delta)."""
    N = t.shape[0]
    hw = 2.0 / HB
    le1, le0, ld1, ld0 = leps[0], leps[1], leps[2], leps[3]
    ratio = np.zeros(NMAX + 1)
    for n in range(NMAX):
        ratio[n] = (n + 1) * pn[n + 1] / max(pn[n], 1e-300)
    colB = np.zeros(D)
    for j in range(D):
        for i in range(D):
            colB[j] += B[i, j]
    MAXC = 64
    cand_role = np.zeros(MAXC, np.int64)
    cand_lead = np.zeros(MAXC, np.int64)
    cand_dec = np.zeros(MAXC, np.int64)
    loc = np.zeros(MAXC)
    MAXY = 64
    Y = np.zeros(MAXY, np.int64)
    Scur = np.zeros(MAXY)
    NS = 4
    sfk = np.zeros(NS, np.int64)
    sfn = np.zeros(NS, np.int64)
    Snew = np.zeros((NS, MAXY))
    nonloc = np.zeros(NS)
    MAXE = 512
    evs = np.zeros(MAXE, np.int64)
    contrib = np.zeros((MAXE, MAXY))
    newlam = np.zeros((NS, MAXE))
    W = np.zeros((MAXC, NS))
    for k in range(N):
        if probe >= 0 and k != probe:
            continue
        j = c[k]
        if role[k] == 2:
            nleg[lead[k]] -= 1
        # ---- role candidates and their local weights
        nc = 0
        own0 = pn[0] if nleg[k] == 0 else 1.0
        cand_role[nc] = 0; cand_lead[nc] = -1; cand_dec[nc] = k
        loc[nc] = np.log(max(mu[k] * own0, 1e-300)); nc += 1
        lamk = 0.0
        for m in range(ptr[k], ptr[k + 1]):
            y = src[m]
            if S[y] >= t[k]:
                lamk += B[j, c[y]] * kdens(t[k] - t[y], cpar[c[y]], gpar[c[y]])
        if lamk > 0.0:
            cand_role[nc] = 1; cand_lead[nc] = -1; cand_dec[nc] = k
            loc[nc] = np.log(lamk * own0); nc += 1
        if nleg[k] == 0:
            y = k - 1
            while y >= 0 and t[k] - t[y] <= LEG_HI and nc < MAXC:
                if t[k] - t[y] >= LEG_LO and role[y] != 2 and nleg[y] < NMAX:
                    b = min(int((t[k] - t[y]) / hw), HB - 1)
                    v = ratio[nleg[y]] * mix[c[y], j] * hb[b] / hw
                    if v > 0.0:
                        cand_role[nc] = 2; cand_lead[nc] = y; cand_dec[nc] = y
                        loc[nc] = np.log(v); nc += 1
                y -= 1
        # ---- flag scenarios and their non-local log-likelihood
        ns = 1
        sfk[0] = R[k]; sfn[0] = 0
        nonloc[0] = 0.0
        nz = nxt[k]
        ny = 0
        ne = 0
        if mode == MODE_FULL:
            y = prv[k]
            while y >= 0 and ny < MAXY - 1:
                if t[k] - t[y] > SUP_HI:
                    break
                Y[ny] = y; Scur[ny] = S[y]; ny += 1
                if R[y] == 1:
                    break
                y = prv[y]
            Y[ny] = k; Scur[ny] = S[k]
            ns = 0
            for fk in range(2):
                if prv[k] < 0 and fk == 0:
                    continue                          # first print on the instrument: flag fixed at 1
                for fn in range(2):
                    if nz >= N and fn == 1:
                        continue                      # no next print: its flag does not exist
                    sfk[ns] = fk; sfn[ns] = fn
                    if nz >= N:
                        sa = INF
                    elif fn == 1:
                        sa = t[nz] + LAT
                    else:
                        sa = scan_R(t, R, nxt, nxt[nz], N, t[k] + SUP_HI)
                    for a in range(ny):
                        Snew[ns, a] = t[k] + LAT if fk == 1 else sa
                    Snew[ns, ny] = sa
                    ns += 1
            ny += 1
            for f in range(ns):
                dc = 0.0
                for a in range(ny):
                    yy = Y[a]
                    dc += colB[j] * (kcdf(min(Snew[f, a], T) - t[yy], cpar[j], gpar[j])
                                     - kcdf(min(Scur[a], T) - t[yy], cpar[j], gpar[j]))
                nonloc[f] = -dc
            tmax = 0.0
            for a in range(ny):
                v = min(Scur[a], t[Y[a]] + SUP_HI)
                if v > tmax:
                    tmax = v
                for f in range(ns):
                    v = min(Snew[f, a], t[Y[a]] + SUP_HI)
                    if v > tmax:
                        tmax = v
            e = k + 1
            while e < N and t[e] <= tmax and ne < MAXE:
                if role[e] == 1:
                    evs[ne] = e
                    for a in range(ny):
                        yy = Y[a]
                        lg = t[e] - t[yy]
                        contrib[ne, a] = B[c[e], j] * kdens(lg, cpar[j], gpar[j]) if lg >= LAG_LO else 0.0
                    ne += 1
                e += 1
            for q in range(ne):
                e = evs[q]
                base = lam[e]
                for a in range(ny):
                    if Scur[a] >= t[e]:
                        base -= contrib[q, a]
                if base < 1e-12 * lam[e]:
                    base = 0.0
                for f in range(ns):
                    v = base
                    for a in range(ny):
                        if Snew[f, a] >= t[e]:
                            v += contrib[q, a]
                    newlam[f, q] = v
                    if v <= 0.0:
                        nonloc[f] = -INF
                    elif nonloc[f] > -1e29:
                        nonloc[f] += np.log(v / lam[e])
        # ---- joint weights: local x flag prior x non-local
        for r in range(nc):
            for f in range(ns):
                w = loc[r] + nonloc[f]
                if mode == MODE_FULL:
                    if prv[k] >= 0:
                        w += log_flag(cand_dec[r] == dec[prv[k]], sfk[f], le1, le0, ld1, ld0)
                    if nz < N:
                        w += log_flag(dec[nz] == cand_dec[r], sfn[f], le1, le0, ld1, ld0)
                if nonloc[f] < -1e29 or w < -1e29:
                    w = -INF
                W[r, f] = w
        if probe >= 0:
            m = 0
            for r in range(nc):
                for f in range(ns):
                    pout[m, 0] = cand_role[r]; pout[m, 1] = cand_lead[r]; pout[m, 2] = sfk[f]
                    pout[m, 3] = sfn[f]; pout[m, 4] = W[r, f]; m += 1
            if role[k] == 2:
                nleg[lead[k]] += 1
            return m
        # ---- sample (role, flags)
        mx = -INF
        for r in range(nc):
            for f in range(ns):
                if W[r, f] > mx:
                    mx = W[r, f]
        tot = 0.0
        pe = 0.0
        for r in range(nc):
            for f in range(ns):
                w = np.exp(W[r, f] - mx) if W[r, f] > -1e29 else 0.0
                W[r, f] = w
                tot += w
                if cand_role[r] == 1 or (cand_role[r] == 2 and role[cand_lead[r]] == 1):
                    pe += w
        pendo[k] = pe / tot
        x = u[k] * tot
        acc = 0.0
        sr = nc - 1
        sf = ns - 1
        done = False
        for r in range(nc):
            for f in range(ns):
                acc += W[r, f]
                if x <= acc and W[r, f] > 0.0:
                    sr = r; sf = f; done = True
                    break
            if done:
                break
        role[k] = cand_role[sr]; lead[k] = cand_lead[sr]; dec[k] = cand_dec[sr]
        if role[k] == 2:
            nleg[lead[k]] += 1
        if role[k] == 1:
            lam[k] = lamk
        if mode == MODE_FULL:
            R[k] = sfk[sf]
            if nz < N:
                R[nz] = sfn[sf]
            for a in range(ny):
                S[Y[a]] = Snew[sf, a]
            for q in range(ne):
                lam[evs[q]] = newlam[sf, q]
    return 0


@njit(cache=False)
def kernel_negll(x, lags, wts, expo_t, expo_s):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    W = 0.0
    for m in range(lags.shape[0]):
        v += wts[m] * np.log(max(kdens(lags[m], cc, gg), 1e-300))
        W += wts[m]
    ex = 0.0
    for m in range(expo_t.shape[0]):
        ex += kcdf(expo_s[m] - expo_t[m], cc, gg)
    return -(v - W * np.log(max(ex, 1e-300)))


@njit(cache=False)
def responsibilities(t, c, ptr, src, S, role, lam, B, cpar, gpar, Ncnt, lags, wts, pj):
    m2 = 0
    for k in range(t.shape[0]):
        if role[k] != 1 or lam[k] <= 0.0:
            continue
        i = c[k]
        for m in range(ptr[k], ptr[k + 1]):
            y = src[m]
            if S[y] >= t[k]:
                v = B[i, c[y]] * kdens(t[k] - t[y], cpar[c[y]], gpar[c[y]]) / lam[k]
                if v > 0.0:
                    Ncnt[i, c[y]] += v
                    lags[m2] = t[k] - t[y]; wts[m2] = v; pj[m2] = c[y]; m2 += 1
    return m2


@njit(cache=False)
def ffbs_level(cnt, expo, Lq, pri, p, a, uu, path):
    """Level on a log grid: per step stay / move one grid point (prob a each way) with prob 1 - p, else a fresh
    draw from pri. cnt / expo: exogenous primaries and expected count per unit level in each step.
    Returns (#jumps, #moves, #drift steps, sum of squared log-level of fresh draws, #fresh draws)."""
    nst = cnt.shape[0]
    Qn = Lq.shape[0]
    lg = np.log(Lq)
    al = np.zeros((nst, Qn))
    for s in range(nst):
        mx = -1e300
        for q in range(Qn):
            v = cnt[s] * lg[q] - Lq[q] * expo[s]
            al[s, q] = v
            if v > mx:
                mx = v
        for q in range(Qn):
            al[s, q] = np.exp(al[s, q] - mx)
    tmp = np.zeros(Qn)
    tot = 0.0
    for q in range(Qn):
        al[0, q] *= pri[q]; tot += al[0, q]
    for q in range(Qn):
        al[0, q] /= tot
    for s in range(1, nst):
        for q in range(Qn):
            dr = (1.0 - 2.0 * a) * al[s - 1, q]
            if q > 0:
                dr += a * al[s - 1, q - 1]
            else:
                dr += a * al[s - 1, q]
            if q < Qn - 1:
                dr += a * al[s - 1, q + 1]
            else:
                dr += a * al[s - 1, q]
            tmp[q] = (1.0 - p) * dr + p * pri[q]
        tot = 0.0
        for q in range(Qn):
            al[s, q] *= tmp[q]; tot += al[s, q]
        for q in range(Qn):
            al[s, q] /= tot
    # backward sampling
    x = uu[nst - 1, 0]; acc = 0.0; cur = Qn - 1
    for q in range(Qn):
        acc += al[nst - 1, q]
        if x <= acc:
            cur = q; break
    path[nst - 1] = cur
    nj = 0.0; nm = 0.0; nd = 0.0; ss = lg[cur] ** 2; nf = 1.0
    for s in range(nst - 2, -1, -1):
        # predecessor q of cur: weight al[s, q] * T(q -> cur)
        wj = p * pri[cur]                       # times sum_q al[s, q] = 1
        ws = (1.0 - p) * (1.0 - 2.0 * a) * al[s, cur]
        wl = (1.0 - p) * a * al[s, cur - 1] if cur > 0 else (1.0 - p) * a * al[s, cur]
        wr = (1.0 - p) * a * al[s, cur + 1] if cur < Qn - 1 else (1.0 - p) * a * al[s, cur]
        tw = wj + ws + wl + wr
        x = uu[s, 0] * tw
        if x < wj:
            nj += 1.0
            x2 = uu[s, 1]; acc = 0.0; nq = Qn - 1
            for q in range(Qn):
                acc += al[s, q]
                if x2 <= acc:
                    nq = q; break
            cur = nq
            ss += lg[cur] ** 2; nf += 1.0
        else:
            nd += 1.0
            if x < wj + ws:
                pass
            elif x < wj + ws + wl:
                nm += 1.0
                if cur > 0:
                    cur -= 1
            else:
                nm += 1.0
                if cur < Qn - 1:
                    cur += 1
        path[s] = cur
    return nj, nm, nd, ss, nf


def _level_stats(r):
    return np.array([r[0], r[1], r[2], r[3], r[4]])


def fit(data_dir, mode="full", sweeps=SWEEPS, seed=0, level="factor", verbose=False, recog_fixed=None,
        init=None, mu_true=None):
    """mode: full (the stated model: recognition flags with eps, delta fitted), perfect (eps = delta = 0: a print is
    read as new iff its decision differs from the previous print's), lastprint, linear, merge2 (controls).
    level: factor (C(t) D_i(t), the stated structure), indep (three independent levels, no common factor), none,
    smooth:W (a Gaussian smoother of width W seconds of the exogenous counts)."""
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(f"{data_dir}/trades.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    c = tr["instrument"].to_numpy(np.int64)
    o = np.lexsort((c, t)); t, c = t[o], c[o]
    N = t.size; T = t1 - t0
    md = {"full": MODE_FULL, "perfect": MODE_FULL, "lastprint": MODE_LAST, "linear": MODE_LIN,
          "merge2": MODE_LAST}[mode]
    recog = mode == "full"
    ptr, src = build_pairs(t)
    prv, nxt = same_inst_links(c)
    nst = int(np.ceil(T / DT))
    step = np.minimum((t / DT).astype(np.int64), nst - 1)
    hour = (((t + t0) % DAY) / 3600.0).astype(np.int64) % NH
    shour = ((((np.arange(nst) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % NH
    slen = np.minimum(DT, T - np.arange(nst) * DT)
    n_i = np.bincount(c, minlength=D).astype(float)
    role = np.zeros(N, np.int64); lead = np.full(N, -1, np.int64); nleg = np.zeros(N, np.int64)
    dec = np.arange(N, dtype=np.int64)
    R = np.ones(N, np.int64)                     # every trade its own decision: every print read as new
    S = np.zeros(N); lam = np.zeros(N); pendo = np.zeros(N)
    B = np.full((D, D), 0.08); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pn = np.r_[0.7, np.full(NMAX, 0.3 / NMAX)]
    mix = np.full((D, D), 1.0 / D); hb = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.5 * n_i / T)[:, None], NH, 1)
    logL = np.linspace(-LOGSPAN, LOGSPAN, Q); Lq = np.exp(logL)
    # level components: common factor C (one path) and pair factors D_i (one law); (sd, jump prob, move prob)
    par_lv = {"C": [0.4, 1.0 - np.exp(-DT / 2400.0), 0.1], "D": [0.4, 1.0 - np.exp(-DT / 2400.0), 0.1]}
    pathC = np.full(nst, Q // 2, np.int64)
    pathD = np.full((D, nst), Q // 2, np.int64)
    eps, delta = (0.15, 0.05) if recog else (0.0, 0.0)
    if recog_fixed is not None:                  # diagnostics only: recognition errors held at given values
        eps, delta = recog_fixed
    grp = None
    if mode == "merge2":                         # heuristic decisions: runs of an instrument's trades within 2 s
        grp = np.zeros(N, np.int64)
        start_t = np.full(D, -INF); gid = np.full(D, -1, np.int64)
        for k in range(N):
            j = c[k]
            if t[k] - start_t[j] > 2.0:
                start_t[j] = t[k]; gid[j] = k
            grp[k] = gid[j]
        flags_from(grp, prv, R)
        recompute_S(t, R, nxt, MODE_FULL, S)
    elif mode == "lastprint":
        recompute_S(t, R, nxt, MODE_LAST, S)
    else:
        recompute_S(t, R, nxt, md, S)
    if init is not None:                         # diagnostics only: start from a given state (roles, flags, B, kernel)
        role[:], lead[:], dec[:], R[:] = init["role"], init["lead"], init["dec"], init["R"]
        nleg[:] = np.bincount(lead[role == 2], minlength=N)
        B = np.asarray(init["B"], float).copy(); cpar = np.asarray(init["c"], float).copy()
        gpar = np.asarray(init["g"], float).copy()
        recompute_S(t, R, nxt, md, S)
    burn = sweeps // 2
    acc = dict(A=np.zeros((D, D)), f=np.zeros(D), q=np.zeros(D), B=np.zeros((D, D)), eps=0.0, delta=0.0, n=0)
    maxp = ptr[-1]
    lags = np.zeros(maxp); wts = np.zeros(maxp); pjj = np.zeros(maxp, np.int64)
    hw = 2.0 / HB
    tstart = _time.time()
    for sw in range(sweeps):
        # ---- level paths (Cox likelihood of the exogenous primaries): D_i given C, then C given the D_i
        exo = role == 0
        cnt = np.zeros((D, nst))
        for i in range(D):
            cnt[i] = np.bincount(step[exo & (c == i)], minlength=nst)
        base = np.vstack([phi[i, shour] * slen for i in range(D)])
        stD = np.zeros(5); stC = np.zeros(5)
        if level == "none":
            pathC[:] = Q // 2; pathD[:] = Q // 2
        elif level.startswith("smooth:"):
            pathC[:] = Q // 2
            w = float(level.split(":")[1]) / DT
            for i in range(D):
                lv = gaussian_filter1d(cnt[i], w, mode="nearest") / np.maximum(
                    gaussian_filter1d(base[i], w, mode="nearest"), 1e-12)
                lv = lv / max(np.mean(lv), 1e-12)
                pathD[i] = np.clip(np.round((np.log(np.maximum(lv, 1e-6)) + LOGSPAN) / (2 * LOGSPAN) * (Q - 1)),
                                   0, Q - 1)
        else:
            sd, pj, am = par_lv["D"]
            pri = np.exp(-0.5 * (logL / sd) ** 2); pri /= pri.sum()
            cl = Lq[pathC]
            for i in range(D):
                stD += _level_stats(ffbs_level(cnt[i], base[i] * cl, Lq, pri, pj, am,
                                               rng.uniform(size=(nst, 2)), pathD[i]))
            if level == "factor":
                sd, pj, am = par_lv["C"]
                pri = np.exp(-0.5 * (logL / sd) ** 2); pri /= pri.sum()
                stC = _level_stats(ffbs_level(cnt.sum(0), (base * Lq[pathD]).sum(0), Lq, pri, pj, am,
                                              rng.uniform(size=(nst, 2)), pathC))
            else:
                pathC[:] = Q // 2
        lev = Lq[pathC][None, :] * Lq[pathD]
        mu = lev[c, step] * phi[c, hour]
        if mu_true is not None:                  # diagnostics only: the exact exogenous rate of every trade
            mu = np.asarray(mu_true, float)
        # ---- roles (and, in the stated model, recognition flags)
        le = np.array([np.log(eps) if eps > 0 else -INF, np.log1p(-eps),
                       np.log1p(-delta), np.log(delta) if delta > 0 else -INF])
        recompute_lam(t, c, ptr, src, S, B, cpar, gpar, lam)
        gibbs_sweep(t, c, T, ptr, src, prv, nxt, md, role, lead, nleg, dec, R, S, lam,
                    mu, B, cpar, gpar, pn, mix, hb, le, rng.uniform(size=N), pendo, -1, np.zeros((256, 5)))
        if md == MODE_FULL and mode != "merge2":
            recompute_S(t, R, nxt, MODE_FULL, S)
        recompute_lam(t, c, ptr, src, S, B, cpar, gpar, lam)
        # ---- M-step
        for key, st, npath in (("D", stD, D), ("C", stC, 1)):
            if st[4] > 0:
                sd = float(np.sqrt(st[3] / st[4]))
                pj = float(np.clip(st[0] / (npath * (nst - 1)), 1e-6, 0.5))
                am = float(np.clip(st[1] / max(2.0 * st[2], 1.0), 1e-4, 0.45))
                # the stated class: corr(X(t), X(t + u)) >= 1 - u/1200, i.e. one minus the 60-s correlation
                # (about pj + am * grid step^2 / sd^2 for this jump-or-drift chain) at most 60/1200
                rate = pj + am * GSTEP ** 2 / max(sd * sd, 1e-6)
                if rate > CORR_RATE:
                    pj *= CORR_RATE / rate; am *= CORR_RATE / rate
                par_lv[key] = [sd, pj, am]
        if recog and recog_fixed is None:
            hasp = prv >= 0
            same = hasp & (dec == dec[np.maximum(prv, 0)])
            diff = hasp & ~same
            eps = float(np.clip((R[same].sum() + 0.5) / (same.sum() + 1.0), 1e-4, EPS_MAX))
            delta = float(np.clip(((1 - R[diff]).sum() + 0.5) / (diff.sum() + 1.0), 1e-4, DELTA_MAX))
        exo = role == 0
        num = np.zeros((D, NH)); np.add.at(num, (c[exo], hour[exo]), 1.0)
        den = np.zeros((D, NH))
        for i in range(D):
            np.add.at(den[i], shour, lev[i] * slen)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        Ncnt = np.zeros((D, D))
        m2 = responsibilities(t, c, ptr, src, S, role, lam, B, cpar, gpar, Ncnt, lags, wts, pjj)
        Sc = np.minimum(S, T)
        for j in range(D):
            sel = pjj[:m2] == j
            if wts[:m2][sel].sum() < 5:
                continue
            sj = c == j
            res = minimize(kernel_negll, np.log([cpar[j], gpar[j]]),
                           args=(lags[:m2][sel], wts[:m2][sel], t[sj], Sc[sj]), method="L-BFGS-B",
                           bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                           options={"maxiter": 20})
            cpar[j], gpar[j] = np.exp(res.x)
        expo = np.array([sum_cdf(t[c == j], Sc[c == j], cpar[j], gpar[j]) for j in range(D)])
        B = Ncnt / np.maximum(expo[None, :], 1e-12)
        prim = role != 2
        legs = np.flatnonzero(role == 2); ld = lead[legs]
        h = np.bincount(np.minimum(nleg[prim], NMAX), minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pn = h / h.sum()
        mc = np.zeros((D, D)); np.add.at(mc, (c[ld], c[legs]), 1.0); mc += 0.5
        mix = mc / mc.sum(1, keepdims=True)
        hh = np.bincount(np.minimum(((t[legs] - t[ld]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        hb = hh / hh.sum()
        if sw >= burn:
            En = len(legs) / max(prim.sum(), 1)
            M = En * mix.T
            A = (np.eye(D) + M) @ B
            acc["A"] += A; acc["B"] += B
            acc["f"] += np.bincount(c, weights=pendo, minlength=D) / n_i
            qv = np.zeros(D)
            for j in range(D):
                sj = c == j
                qv[j] = 1.0 - sum_cdf(t[sj], S[sj], cpar[j], gpar[j]) / sj.sum()
            acc["q"] += qv
            acc["eps"] += eps; acc["delta"] += delta
            acc["n"] += 1
        if verbose and (sw % 25 == 0 or sw == sweeps - 1):
            print(f"sw {sw} {(_time.time() - tstart):.0f}s B={np.round(B, 3).tolist()} c={np.round(cpar, 2)} "
                  f"g={np.round(gpar, 2)} legs={np.mean(role == 2):.3f} evo={np.mean(role == 1):.3f} "
                  f"eps={eps:.3f} delta={delta:.3f} C={np.round(par_lv['C'], 3)} D={np.round(par_lv['D'], 3)}",
                  flush=True)
    n = acc["n"]
    A = acc["A"] / n
    return dict(A=A.tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=(acc["f"] / n).tolist(),
                q=(acc["q"] / n).tolist(), B=(acc["B"] / n).tolist(), c=cpar.tolist(), g=gpar.tolist(),
                eps=acc["eps"] / n, delta=acc["delta"] / n, level_C=par_lv["C"], level_D=par_lv["D"],
                secs=_time.time() - tstart)


@njit(cache=False)
def sum_cdf(ty, sy, cc, gg):
    v = 0.0
    for m in range(ty.shape[0]):
        v += kcdf(sy[m] - ty[m], cc, gg)
    return v


def answer(est):
    """The output contract: the three keys, values clipped to their ranges."""
    A = np.asarray(est["A"], float)
    A = np.where(A < 1e-6, 0.0, A)
    f = np.clip(np.asarray(est["f"], float), 0.0, 1.0)
    q = np.clip(np.asarray(est["q"], float), 0.0, 1.0)
    return {"branching_matrix": [[float(x) for x in row] for row in A.round(6)],
            "endogenous_fraction": [float(x) for x in f.round(6)],
            "abandoned_share": [float(x) for x in q.round(6)]}


def estimate(data_dir):
    return answer(fit(data_dir))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)
