"""Reference estimator for superseded-reaction reflexivity (task 404488).

Model (the stated one, with the unstated parts made flexible):
  * decisions: a decision is exogenous or evoked; its primary (first) trade may be followed by legs (later trades of
    the same decision) 0.01-2 s after it; legs never lead bursts; every trade of a decision has its cause;
  * evocation with decision-level supersession: a trade y of instrument j is LIVE until 0.05 s after the first later
    trade on instrument j that belongs to a different decision (inf if none); the rate of evoked primary trades on
    instrument i is lam_i(t) = sum over live trades y of B[i, c_y] g_{c_y}(t - t_y), g the stated truncated power law
    shifted by the 0.05-s latency (c in [2, 20] s, gamma in [0.4, 0.9]);
  * exogenous primaries: Cox process L_i(t) phi_i(hour), phi a 24-bin daily profile, L_i a hidden level on a
    41-point log grid with a jump-or-drift Markov transition per 60-s step (stay / move one grid point with
    probability a each way, or with probability p a fresh draw from a log-normal prior); p, a, the prior sd are fitted;
  * bursts: count law p_n (n = 0..15), leg-instrument matrix and an 8-bin delay histogram, unrestricted, shared by
    every decision.

Fit: stochastic EM (Celeux and Diebolt 1985). Each sweep: forward filtering / backward sampling of the level paths
from the exogenous primaries (Carter and Kohn 1994); a Gibbs sweep over the trades in time order, each trade's role
(exogenous primary, evoked primary, or leg of an earlier primary within 2 s) drawn from its exact full conditional.
Because a role change can change the trade's decision, the conditional includes the change of the survival of the
live run of the trade's instrument just before it and of the trade itself: the compensator change and the change of
the evoked rate at every later evoked primary trade in the affected window (the conditional is checked against
brute-force complete-data likelihoods in solution/evidence/gibbs_unit_test.txt). M-step: B and (c_j, gamma_j) by the
exact likelihood with the parents integrated out (responsibilities) and each parent's exposure G_j(e_y - t_y) up to
the end of its liveness (or of the record); the burst law, the profile and the level parameters by counts.
Reported (averages over the second half of 400 sweeps, fixed seed):
  A = (I + M) B with M[i][k] = E[n] mix[k][i]; the endogenous fraction as the Rao-Blackwellised probability that a
  trade's decision is evoked; the abandoned share of instrument j as the mean over its trades of 1 - G_j(e_y - t_y).
The liveness rule has two alternatives used only by the negative controls (mode "lastprint": every later trade on
the instrument supersedes; "linear": nothing is superseded; "merge2": trades within 2 s of a run's first trade on an
instrument count as one decision) and two level options (nolevel, a Gaussian smoother of width W seconds).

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
CORR_SEC = 1200.0                  # stated: corr(L(t), L(t+u)) >= 1 - u / CORR_SEC
V_MAX = float(np.log(1.0 + 0.9 ** 2))  # stated: sd / mean <= 0.9, so var(log L) <= log(1.81)
HB = 8
NMAX = 15
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
INF = 1e30
MODE_FULL, MODE_LAST, MODE_LIN = 0, 1, 2
SWEEPS = 400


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
def recompute_S(t, c, dec, nxt, mode, S):
    N = t.shape[0]
    for k in range(N - 1, -1, -1):
        z = nxt[k]
        if mode == MODE_LIN or z >= N:
            S[k] = INF
        elif mode == MODE_LAST or dec[z] != dec[k]:
            S[k] = t[z] + LAT
        else:
            S[k] = S[z]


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
def scan_S(t, dec, nxt, start, d, N, tcap):
    """End of liveness (0.05 s after the first trade at or after `start` on the chain whose decision differs from d)."""
    z = start
    while z < N:
        if t[z] > tcap:
            return INF
        if dec[z] != d:
            return t[z] + LAT
        z = nxt[z]
    return INF


@njit(cache=False)
def gibbs_sweep(t, c, T, ptr, src, prv, nxt, mode, role, lead, nleg, dec, S, lam,
                mu, B, cpar, gpar, pn, mix, hb, u, pendo, probe, pout):
    N = t.shape[0]
    hw = 2.0 / HB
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
    logw = np.zeros(MAXC)
    MAXY = 64
    Y = np.zeros(MAXY, np.int64)
    Scur = np.zeros(MAXY)
    Snew = np.zeros((MAXC, MAXY))
    MAXE = 512
    evs = np.zeros(MAXE, np.int64)
    contrib = np.zeros((MAXE, MAXY))
    newlam = np.zeros((MAXC, MAXE))
    for k in range(N):
        if probe >= 0 and k != probe:
            continue
        j = c[k]
        if role[k] == 2:
            nleg[lead[k]] -= 1
        # ---- candidates
        nc = 0
        own0 = pn[0] if nleg[k] == 0 else 1.0
        cand_role[nc] = 0; cand_lead[nc] = -1; cand_dec[nc] = k
        logw[nc] = np.log(max(mu[k] * own0, 1e-300)); nc += 1
        lamk = 0.0
        for m in range(ptr[k], ptr[k + 1]):
            y = src[m]
            if S[y] >= t[k]:
                lamk += B[j, c[y]] * kdens(t[k] - t[y], cpar[c[y]], gpar[c[y]])
        if lamk > 0.0:
            cand_role[nc] = 1; cand_lead[nc] = -1; cand_dec[nc] = k
            logw[nc] = np.log(lamk * own0); nc += 1
        if nleg[k] == 0:
            y = k - 1
            while y >= 0 and t[k] - t[y] <= LEG_HI and nc < MAXC:
                if t[k] - t[y] >= LEG_LO and role[y] != 2 and nleg[y] < NMAX:
                    b = min(int((t[k] - t[y]) / hw), HB - 1)
                    v = ratio[nleg[y]] * mix[c[y], j] * hb[b] / hw
                    if v > 0.0:
                        cand_role[nc] = 2; cand_lead[nc] = y; cand_dec[nc] = y
                        logw[nc] = np.log(v); nc += 1
                y -= 1
        # ---- affected trades: the live run before k on its instrument, and k itself
        ny = 0
        if mode == MODE_FULL:
            y = prv[k]
            if y >= 0:
                E = dec[y]
                while y >= 0 and dec[y] == E and ny < MAXY - 1:
                    if t[k] - t[y] <= SUP_HI:
                        Y[ny] = y; Scur[ny] = S[y]; ny += 1
                    y = prv[y]
                for r in range(nc):
                    d = cand_dec[r]
                    if d != E:
                        sp = t[k] + LAT
                    else:
                        sp = scan_S(t, dec, nxt, nxt[k], E, N, t[k] + SUP_HI)
                    for a in range(ny):
                        Snew[r, a] = sp
            Y[ny] = k; Scur[ny] = S[k]
            for r in range(nc):
                Snew[r, ny] = scan_S(t, dec, nxt, nxt[k], cand_dec[r], N, t[k] + SUP_HI)
            ny += 1
            # ---- compensator change
            for r in range(nc):
                dc = 0.0
                for a in range(ny):
                    yy = Y[a]
                    dc += colB[j] * (kcdf(min(Snew[r, a], T) - t[yy], cpar[j], gpar[j])
                                     - kcdf(min(Scur[a], T) - t[yy], cpar[j], gpar[j]))
                logw[r] -= dc
            # ---- evoked primaries after k whose intensity changes
            tmax = 0.0
            for a in range(ny):
                v = min(Scur[a], t[Y[a]] + SUP_HI)
                if v > tmax:
                    tmax = v
                for r in range(nc):
                    v = min(Snew[r, a], t[Y[a]] + SUP_HI)
                    if v > tmax:
                        tmax = v
            ne = 0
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
                for r in range(nc):
                    v = base
                    for a in range(ny):
                        if Snew[r, a] >= t[e]:
                            v += contrib[q, a]
                    newlam[r, q] = v
                    if v <= 0.0:
                        logw[r] = -INF
                    else:
                        logw[r] += np.log(v / lam[e])
        if probe >= 0:
            for r in range(nc):
                pout[r, 0] = cand_role[r]; pout[r, 1] = cand_lead[r]; pout[r, 2] = logw[r]
            if role[k] == 2:
                nleg[lead[k]] += 1
            return nc
        # ---- sample
        mx = -INF
        for r in range(nc):
            if logw[r] > mx:
                mx = logw[r]
        tot = 0.0
        pe = 0.0
        for r in range(nc):
            w = np.exp(logw[r] - mx) if logw[r] > -1e29 else 0.0
            logw[r] = w
            tot += w
            if cand_role[r] == 1 or (cand_role[r] == 2 and role[cand_lead[r]] == 1):
                pe += w
        pendo[k] = pe / tot
        x = u[k] * tot
        acc = 0.0
        s = nc - 1
        for r in range(nc):
            acc += logw[r]
            if x <= acc and logw[r] > 0.0:
                s = r
                break
        role[k] = cand_role[s]; lead[k] = cand_lead[s]; dec[k] = cand_dec[s]
        if role[k] == 2:
            nleg[lead[k]] += 1
        if role[k] == 1:
            lam[k] = lamk
        if mode == MODE_FULL:
            for a in range(ny):
                S[Y[a]] = Snew[s, a]
            for q in range(ne):
                lam[evs[q]] = newlam[s, q]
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


def level_class(sig, pj, amove):
    """Project the level parameters onto the stated class. Per DT step the log level takes a fresh N(0, sig^2) value
    with probability pj, else moves one grid point (h) each way with probability amove. For L = exp(log level) the
    mean squared change per step is 2 var(L) pj + 2 amove h^2 E[L^2], and the stated corr(L(t), L(t+u)) >= 1 - u/1200
    allows at most 2 var(L) DT / 1200: pj + amove h^2 e^V / (e^V - 1) <= DT / 1200 with V = sig^2 (log-normal
    E[L^2] / var(L)); the stated sd / mean <= 0.9 gives V <= log 1.81. The drift is cut first."""
    h2 = (2.0 * LOGSPAN / (Q - 1)) ** 2
    sig = min(sig, float(np.sqrt(V_MAX)))
    pj = min(pj, DT / CORR_SEC)
    v = max(sig * sig, 1e-6)
    room = DT / CORR_SEC - pj
    amove = float(np.clip(min(amove, room * (1.0 - np.exp(-v)) / h2), 1e-4, 0.45))
    return sig, pj, amove


def fit(data_dir, mode="full", sweeps=SWEEPS, seed=0, level="markov", verbose=False):
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(f"{data_dir}/trades.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    c = tr["instrument"].to_numpy(np.int64)
    o = np.lexsort((c, t)); t, c = t[o], c[o]
    N = t.size; T = t1 - t0
    md = {"full": MODE_FULL, "lastprint": MODE_LAST, "linear": MODE_LIN, "merge2": MODE_LAST}[mode]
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
    S = np.zeros(N); lam = np.zeros(N); pendo = np.zeros(N)
    B = np.full((D, D), 0.08); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pn = np.r_[0.7, np.full(NMAX, 0.3 / NMAX)]
    mix = np.full((D, D), 1.0 / D); hb = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.5 * n_i / T)[:, None], NH, 1)
    logL = np.linspace(-LOGSPAN, LOGSPAN, Q); Lq = np.exp(logL)
    sig = 0.5; pj = 1.0 - np.exp(-DT / 2400.0); amove = 0.1
    path = np.full((D, nst), Q // 2, np.int64)
    grp = None
    if mode == "merge2":                         # heuristic decisions: runs of an instrument's trades within 2 s
        grp = np.zeros(N, np.int64)
        start_t = np.full(D, -INF); gid = np.full(D, -1, np.int64)
        for k in range(N):
            j = c[k]
            if t[k] - start_t[j] > 2.0:
                start_t[j] = t[k]; gid[j] = k
            grp[k] = gid[j]
    _liveness(t, c, dec, nxt, md, S, grp)
    burn = sweeps // 2
    acc = dict(A=np.zeros((D, D)), f=np.zeros(D), q=np.zeros(D), B=np.zeros((D, D)), n=0)
    maxp = ptr[-1]
    lags = np.zeros(maxp); wts = np.zeros(maxp); pjj = np.zeros(maxp, np.int64)
    hw = 2.0 / HB
    tstart = _time.time()
    for sw in range(sweeps):
        # ---- level paths (Cox likelihood of the exogenous primaries)
        pri = np.exp(-0.5 * (logL / sig) ** 2); pri /= pri.sum()
        exo = role == 0
        jumps = moves = drift = ss = nf = 0.0
        for i in range(D):
            cnt = np.bincount(step[exo & (c == i)], minlength=nst).astype(float)
            expo = phi[i, shour] * slen
            if level == "none":
                path[i] = Q // 2
            elif level.startswith("smooth:"):
                w = float(level.split(":")[1]) / DT
                lv = gaussian_filter1d(cnt, w, mode="nearest") / np.maximum(gaussian_filter1d(expo, w, mode="nearest"), 1e-12)
                lv = lv / max(np.mean(lv), 1e-12)
                path[i] = np.clip(np.round((np.log(np.maximum(lv, 1e-6)) + LOGSPAN) / (2 * LOGSPAN) * (Q - 1)), 0, Q - 1)
            else:
                r = ffbs_level(cnt, expo, Lq, pri, pj, amove, rng.uniform(size=(nst, 2)), path[i])
                jumps += r[0]; moves += r[1]; drift += r[2]; ss += r[3]; nf += r[4]
        mu = Lq[path[c, step]] * phi[c, hour]
        # ---- roles
        recompute_lam(t, c, ptr, src, S, B, cpar, gpar, lam)
        gibbs_sweep(t, c, T, ptr, src, prv, nxt, md, role, lead, nleg, dec, S, lam,
                    mu, B, cpar, gpar, pn, mix, hb, rng.uniform(size=N), pendo, -1, np.zeros((64, 3)))
        _liveness(t, c, dec, nxt, md, S, grp)
        recompute_lam(t, c, ptr, src, S, B, cpar, gpar, lam)
        # ---- M-step
        if level == "markov":
            sig = float(np.sqrt(ss / nf)); pj = float(np.clip(jumps / (D * (nst - 1)), 1e-6, 0.5))
            amove = float(np.clip(moves / max(2.0 * drift, 1.0), 1e-4, 0.45))
            sig, pj, amove = level_class(sig, pj, amove)
        exo = role == 0
        num = np.zeros((D, NH)); np.add.at(num, (c[exo], hour[exo]), 1.0)
        den = np.zeros((D, NH))
        for i in range(D):
            np.add.at(den[i], shour, Lq[path[i]] * slen)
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
            acc["n"] += 1
        if verbose and (sw % 25 == 0 or sw == sweeps - 1):
            print(f"sw {sw} {(_time.time() - tstart):.0f}s B={np.round(B, 3).tolist()} c={np.round(cpar, 2)} "
                  f"g={np.round(gpar, 2)} legs={np.mean(role == 2):.3f} evo={np.mean(role == 1):.3f} "
                  f"sig={sig:.2f} pj={pj:.4f} a={amove:.3f}", flush=True)
    n = acc["n"]
    A = acc["A"] / n
    return dict(A=A.tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=(acc["f"] / n).tolist(),
                q=(acc["q"] / n).tolist(), B=(acc["B"] / n).tolist(), c=cpar.tolist(), g=gpar.tolist(),
                secs=_time.time() - tstart)


@njit(cache=False)
def sum_cdf(ty, sy, cc, gg):
    v = 0.0
    for m in range(ty.shape[0]):
        v += kcdf(sy[m] - ty[m], cc, gg)
    return v


def _liveness(t, c, dec, nxt, md, S, grp):
    if grp is None:
        recompute_S(t, c, dec, nxt, md, S)
    else:
        recompute_S(t, c, grp, nxt, MODE_FULL, S)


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
