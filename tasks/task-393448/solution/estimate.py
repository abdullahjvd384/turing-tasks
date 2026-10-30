"""Reference estimator: multivariate Hawkes stochastic EM with
  * the stated kernel family: A[i, j] * g(s), ONE truncated Lomax (power law) density g on [0, 600] s
    for every pair of types, with unknown (c, gamma) inside the stated ranges (3 <= c <= 30 s,
    0.4 <= gamma <= 0.9), fitted from the lag histograms of all pairs (the per-type arrays cpar/gpar
    below always hold the same value);
  * a doubly stochastic background mu_i(t) = L(t) * profile_i(time of day): a per-type daily profile
    shared by all shifts (piecewise constant, 15-min bins) times ONE process-disturbance LEVEL L(t)
    shared by the three types, modelled as a hidden Markov jump process (redrawn at every shift start
    and at the times of a Poisson process, each time from one lognormal distribution; switching rate
    and log-sd estimated). The level path of every shift is integrated out by a forward-backward
    recursion on a 30-s grid and a 61-point log grid, with the alarms of all three types in one chain;
  * SUPPRESSED ALARMS AS LATENT EVENTS: every recorded alarm of type j opens a re-annunciation lockout
    (t, t + lockout_j) in which further type-j alarms happen but are not recorded. They are real
    events: they trigger later alarms of every type, and they are counted by the level. Their number
    and times inside each lockout window are latent. Masking the lockout windows out of type j's
    likelihood (treating them as unobserved time for type j only) fixes the missing self-excitation
    but leaves the children of the suppressed alarms without their parents, so those children are
    read as background or credited to the wrong alarm; ignoring the lockout altogether also reads the
    enforced spacing of recorded same-type alarms as an absence of self-excitation;
  * the content of every lockout window is re-drawn in each iteration by an independence Metropolis-
    Hastings move whose proposal is the window's conditional law under the current model (Ogata
    thinning of type j's intensity inside the window given every other alarm, recorded or imputed, the
    parameters and a level path drawn by forward-filtering backward-sampling), so that the acceptance
    ratio involves only the likelihood of the alarms after the window and of the other types inside
    it (stochastic EM); the final estimate averages the last AVG iterations;
  * the likelihood restricted to recorded time (shifts minus historian outages), excitation reset at
    every end of shift (shifts are 16 h apart, beyond the 600-s kernel support). Approximation: the
    alarms during outages are not imputed, so a recorded alarm whose parent fell in an outage is read as
    background or credited to another alarm (0.1-0.4 % of the recorded alarms in the hidden sets;
    README, Outage approximation; solution/evidence/full_imputation_variant.py imputes them too).

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import time

import numba
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize

numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))

D = 3
L_CUT = 600.0
DT = 30.0
KB = 32                         # daily-profile bins (15 min for an 8-h shift)
Q = 61
LOG_RANGE = 3.0
CAP = 64                        # most suppressed alarms imputed in one lockout window
LAG_EDGES = np.concatenate([[0.0], np.logspace(np.log10(0.005), np.log10(L_CUT), 300)])
NB = len(LAG_EDGES) - 1
NCHUNK = 64
FILES = {"events": "alarms.csv", "shifts": "shifts.csv", "outages": "outages.csv", "lockouts": "lockouts.csv"}
WARM, BURN, AVG = 15, 50, 50     # masked-likelihood EM warm-up, stochastic-EM burn-in, averaged iterations
INNER = 2                        # EM updates on the complete data per imputation sweep during the burn-in


# ----------------------------------------------------------------------------- data
def load(data_dir):
    ev = pd.read_csv(f"{data_dir}/{FILES['events']}")
    sh = pd.read_csv(f"{data_dir}/{FILES['shifts']}")
    out = pd.read_csv(f"{data_dir}/{FILES['outages']}")
    lk = pd.read_csv(f"{data_dir}/{FILES['lockouts']}")
    t = ev["time"].to_numpy(float)
    c = ev["type"].to_numpy(np.int64)
    order = np.lexsort((c, t)); t, c = t[order], c[order]
    opens = sh["start"].to_numpy(float); closes = sh["end"].to_numpy(float)
    o = np.argsort(opens); opens, closes = opens[o], closes[o]
    outs = sorted(tuple(x) for x in out[["start", "end"]].to_numpy(float))
    tau = np.zeros(D)
    for ty, sec in zip(lk["type"].to_numpy(np.int64), lk["seconds"].to_numpy(float)):
        tau[ty] = sec
    win, win_sess = [], []
    for s, (a, b) in enumerate(zip(opens, closes)):
        cur = a
        for oa, ob in (x for x in outs if x[1] > a and x[0] < b):
            if oa > cur:
                win.append((cur, oa)); win_sess.append(s)
            cur = max(cur, ob)
        if cur < b:
            win.append((cur, b)); win_sess.append(s)
    win = np.asarray(win); win_sess = np.asarray(win_sess, np.int64)
    # lockout window of every recorded alarm: (t, t + lockout of its type), clipped to its recorded window
    w = np.clip(np.searchsorted(win[:, 0], t, side="right") - 1, 0, len(win) - 1)
    wb = np.minimum(t + tau[c], win[w, 1])
    sess = np.searchsorted(opens, t, side="right") - 1
    return dict(t=t, c=c, sess=sess, opens=opens, closes=closes, win=win, win_sess=win_sess, tau=tau, wb=wb)


def regions(dat, mask_lockouts):
    """Observed region of every type as sorted disjoint intervals (rwa, rwb, rptr): the recorded windows,
    minus the type's own lockout windows if mask_lockouts."""
    rwa, rwb, rptr = [], [], [0]
    for i in range(D):
        if mask_lockouts:
            sel = dat["c"] == i
            la, lb = dat["t"][sel], dat["wb"][sel]
            q = 0
            for a, b in dat["win"]:
                cur = a
                while q < len(la) and la[q] < b:
                    if la[q] >= a:
                        if la[q] > cur:
                            rwa.append(cur); rwb.append(la[q])
                        cur = max(cur, lb[q])
                    q += 1
                if cur < b:
                    rwa.append(cur); rwb.append(b)
        else:
            rwa.extend(dat["win"][:, 0]); rwb.extend(dat["win"][:, 1])
        rptr.append(len(rwa))
    return np.asarray(rwa), np.asarray(rwb), np.asarray(rptr, np.int64)


@njit(cache=False)
def build_expo(rwa, rwb, rptr, opens, nst):
    """Length of every type's observed region in every 30-s level step."""
    S = opens.shape[0]
    expo = np.zeros((D, S * nst))
    for i in range(D):
        for q in range(rptr[i], rptr[i + 1]):
            a = rwa[q]; b = rwb[q]
            s = np.searchsorted(opens, a, side="right") - 1
            o = opens[s]
            x = a
            while x < b:
                k = min(int((x - o) / DT), nst - 1)
                y = b if k == nst - 1 else min(b, o + (k + 1) * DT)
                if y <= x:
                    y = b
                expo[i, s * nst + k] += y - x
                x = y
    return expo


class Static:
    """Event-independent arrays: shifts, recorded windows, observed regions, exposure per level step."""
    def __init__(self, dat, mask_lockouts):
        self.opens, self.win, self.win_sess = dat["opens"], dat["win"], dat["win_sess"]
        S = len(self.opens); L = dat["closes"][0] - dat["opens"][0]
        self.S, self.L = S, L
        self.nst = int(round(L / DT)); self.nsteps = S * self.nst
        self.rwa, self.rwb, self.rptr = regions(dat, mask_lockouts)
        self.nreg = D if mask_lockouts else 1          # unmasked: the three regions are the same
        self.expo = build_expo(self.rwa, self.rwb, self.rptr, self.opens, self.nst)
        mids = (np.arange(self.nst) + 0.5) * DT
        self.sbin = np.tile(np.minimum((mids / L * KB).astype(np.int64), KB - 1), S)


@njit(cache=False)
def make_pairs(t):
    N = t.shape[0]
    kptr = np.zeros(N + 1, np.int64); ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        n = 0
        for l in range(ptr, k):
            if t[l] < t[k]:
                n += 1
        kptr[k + 1] = kptr[k] + n
    pl = np.zeros(kptr[N], np.int64); lag = np.zeros(kptr[N])
    idx = 0; ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        for l in range(ptr, k):
            if t[l] < t[k]:
                pl[idx] = l; lag[idx] = t[k] - t[l]; idx += 1
    return kptr, pl, lag


def prep(u, c, st):
    """Arrays of the EM for complete-data alarm times u (sorted) and types c."""
    sess = np.searchsorted(st.opens, u, side="right") - 1
    tau = u - st.opens[sess]
    binidx = np.minimum((tau / st.L * KB).astype(np.int64), KB - 1)
    step = sess * st.nst + np.minimum((tau / DT).astype(np.int64), st.nst - 1)
    kptr, pl, lag = make_pairs(u)
    lagbin = np.minimum(np.searchsorted(LAG_EDGES, lag, side="right") - 1, NB - 1)
    return dict(binidx=binidx, step=step, kptr=kptr, pl=pl, lag=lag, lagbin=lagbin)


# ----------------------------------------------------------------------------- kernel family
@njit(cache=False)
def gdens(s, cc, gg):
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (gg / cc) * (1.0 + s / cc) ** (-(1.0 + gg)) / z


@njit(cache=False)
def gcdf(s, cc, gg):
    if s >= L_CUT:
        return 1.0
    if s <= 0.0:
        return 0.0
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (1.0 - (1.0 + s / cc) ** (-gg)) / z


@njit(cache=False)
def region_offsets(t, idx, rwa, rwb, rptr, nreg):
    """For every type-j alarm idx[q] and region i < nreg: the pieces of the region inside (t, t + 600],
    as offsets from t (flat arrays: region index, start, end)."""
    n = idx.shape[0]
    cnt = 0
    for q in range(n):
        x = t[idx[q]]
        for i in range(nreg):
            lo = rptr[i]; hi = rptr[i + 1]
            k = lo + np.searchsorted(rwb[lo:hi], x, side="right")
            while k < hi and rwa[k] < x + L_CUT:
                cnt += 1; k += 1
    oi = np.zeros(cnt, np.int64); oa = np.zeros(cnt); ob = np.zeros(cnt)
    w = 0
    for q in range(n):
        x = t[idx[q]]
        for i in range(nreg):
            lo = rptr[i]; hi = rptr[i + 1]
            k = lo + np.searchsorted(rwb[lo:hi], x, side="right")
            while k < hi and rwa[k] < x + L_CUT:
                oi[w] = i; oa[w] = max(rwa[k], x) - x; ob[w] = min(rwb[k], x + L_CUT) - x
                w += 1; k += 1
    return oi, oa, ob


@njit(cache=False)
def masses_off(oi, oa, ob, cc, gg):
    """M[i] = kernel mass of the type-j alarms that falls in type i's observed region (from region_offsets;
    when the three regions are the same, only region 0 was listed and is copied)."""
    M = np.zeros(D); used = 0
    for w in range(oi.shape[0]):
        M[oi[w]] += gcdf(ob[w], cc, gg) - gcdf(oa[w], cc, gg)
        used = max(used, oi[w] + 1)
    if used == 1:
        M[1] = M[0]; M[2] = M[0]
    return M


@njit(cache=False, parallel=True)
def excite(c, kptr, pl, lag, A, cpar, gpar):
    N = c.shape[0]; e = np.zeros(N)
    for k in prange(N):
        v = 0.0
        for p in range(kptr[k], kptr[k + 1]):
            j = c[pl[p]]
            v += A[c[k], j] * gdens(lag[p], cpar[j], gpar[j])
        e[k] = v
    return e


@njit(cache=False, parallel=True)
def pair_stats(c, kptr, pl, lag, lagbin, A, cpar, gpar, zeta):
    N = c.shape[0]
    Tc = np.zeros((NCHUNK, D, D)); Hc = np.zeros((NCHUNK, D, NB)); Sc = np.zeros((NCHUNK, D, NB))
    size = (N + NCHUNK - 1) // NCHUNK
    for ch in prange(NCHUNK):
        for k in range(ch * size, min(N, (ch + 1) * size)):
            i = c[k]
            for p in range(kptr[k], kptr[k + 1]):
                j = c[pl[p]]
                rho = A[i, j] * gdens(lag[p], cpar[j], gpar[j]) * zeta[k]
                Tc[ch, i, j] += rho; Hc[ch, j, lagbin[p]] += rho; Sc[ch, j, lagbin[p]] += rho * lag[p]
    return Tc.sum(axis=0), Hc.sum(axis=0), Sc.sum(axis=0)


@njit(cache=False)
def _hist_loglik(x, hist, lagmean):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for b in range(hist.shape[0]):
        if hist[b] > 0:
            v += hist[b] * np.log(max(gdens(lagmean[b], cc, gg), 1e-300))
    return v


def kernel_obj(x, hist, lagmean, Tcol, oi, oa, ob):
    M = masses_off(oi, oa, ob, np.exp(x[0]), np.exp(x[1]))
    return -(_hist_loglik(x, hist, lagmean) - float(np.sum(Tcol * np.log(np.maximum(M, 1e-300)))))


def kernel_obj_shared(x, hist, lagmeans, T, offs):
    v = 0.0
    for j in range(D):
        if T[:, j].sum() > 1e-12:
            v += kernel_obj(x, hist[j], lagmeans[j], T[:, j], *offs[j])
    return v


# ----------------------------------------------------------------------------- E-step: levels
@njit(cache=False, parallel=True)
def level_posterior(c, binidx, step, e, phi, PH, nst, nsteps, Lq, lw, p, unif):
    """Forward-backward over the shared level path of every shift (PH[step]: the summed background
    exposure of the three types in the step at level 1), plus one level path drawn from the posterior
    (forward filtering, backward sampling) with the uniforms `unif`."""
    N = c.shape[0]; Qn = Lq.shape[0]; S = nsteps // nst
    pri = np.exp(lw); logL = np.log(Lq)
    logem = np.zeros((nsteps, Qn))
    for n in range(N):
        ph = phi[c[n], binidx[n]]
        for q in range(Qn):
            logem[step[n], q] += np.log(Lq[q] * ph + e[n])
    post = np.zeros((nsteps, Qn)); EL = np.zeros(nsteps); path = np.zeros(nsteps)
    ch_jump = np.zeros(S); ch_ss2 = np.zeros(S); ch_ll = np.zeros(S)
    for ch in prange(S):
        o = ch * nst
        em = np.zeros((nst, Qn)); al = np.zeros((nst, Qn)); be = np.zeros((nst, Qn))
        ll = 0.0; jumps = 0.0; ss2 = 0.0
        for t in range(nst):
            Ph = PH[o + t]
            mx = -1e300
            for q in range(Qn):
                v = logem[o + t, q] - Lq[q] * Ph
                em[t, q] = v
                if v > mx:
                    mx = v
            for q in range(Qn):
                em[t, q] = np.exp(em[t, q] - mx)
            ll += mx
        tot = 0.0
        for q in range(Qn):
            al[0, q] = pri[q] * em[0, q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        ll += np.log(tot)
        for t in range(1, nst):
            tot = 0.0
            for q in range(Qn):
                al[t, q] = ((1.0 - p) * al[t - 1, q] + p * pri[q]) * em[t, q]; tot += al[t, q]
            for q in range(Qn):
                al[t, q] /= tot
            ll += np.log(tot)
        # backward sampling of one path
        u0 = unif[o + nst - 1, 1]; acc = 0.0; qs = Qn - 1
        for q in range(Qn):
            acc += al[nst - 1, q]
            if acc >= u0:
                qs = q
                break
        path[o + nst - 1] = Lq[qs]
        for t in range(nst - 2, -1, -1):
            wst = (1.0 - p) * al[t, qs]; wj = p * pri[qs]
            if unif[o + t, 0] * (wst + wj) >= wst:
                u0 = unif[o + t, 1]; acc = 0.0; qn = Qn - 1
                for q in range(Qn):
                    acc += al[t, q]
                    if acc >= u0:
                        qn = q
                        break
                qs = qn
            path[o + t] = Lq[qs]
        for q in range(Qn):
            be[nst - 1, q] = 1.0
        for t in range(nst - 2, -1, -1):
            W = 0.0; stay = 0.0
            for q in range(Qn):
                w = em[t + 1, q] * be[t + 1, q]
                W += pri[q] * w; stay += al[t, q] * w
            jmp = p * W; stay *= (1.0 - p)
            pj = jmp / (jmp + stay)
            jumps += pj
            tot = 0.0
            for q in range(Qn):
                w = em[t + 1, q] * be[t + 1, q]
                ss2 += pj * pri[q] * w / W * logL[q] ** 2
                be[t, q] = (1.0 - p) * w + p * W; tot += be[t, q]
            for q in range(Qn):
                be[t, q] /= tot
        for t in range(nst):
            tot = 0.0
            for q in range(Qn):
                post[o + t, q] = al[t, q] * be[t, q]; tot += post[o + t, q]
            v = 0.0
            for q in range(Qn):
                post[o + t, q] /= tot
                v += post[o + t, q] * Lq[q]
            EL[o + t] = v
        for q in range(Qn):
            ss2 += post[o, q] * logL[q] ** 2
        ch_jump[ch] = jumps; ch_ss2[ch] = ss2; ch_ll[ch] = ll
    zeta = np.zeros(N); r = np.zeros(N)
    for n in prange(N):
        ph = phi[c[n], binidx[n]]; s = step[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += post[s, q] / den; eta += post[s, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    jumps = ch_jump.sum()
    return r, zeta, EL, jumps, ch_ss2.sum(), jumps + S, ch_ll.sum(), path


class LevelHMM:
    """The reference's model of the shared level: a jump process on a 61-point log grid with a lognormal
    draw at each jump (log-sd and switching rate estimated). fixed_p freezes the switching probability
    per 30-s step (fixed_p ~ 0: one level per shift; used only by a negative control)."""
    def __init__(self, fixed_p=None):
        self.sigma = 0.4
        self.fixed_p = fixed_p
        # starting switching probability per 30-s step (one jump per 10 minutes); re-estimated in every
        # M-step unless frozen by a control
        self.p = 1.0 - np.exp(-DT / 600.0)
        if fixed_p is not None:
            self.p = fixed_p
        self.logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); self.Lq = np.exp(self.logL)

    def posterior(self, c, binidx, step, e, phi, PH, st, rng):
        lw = -0.5 * (self.logL / self.sigma) ** 2; lw -= np.log(np.sum(np.exp(lw)))
        unif = rng.uniform(size=(st.nsteps, 2))
        r, zeta, EL, jumps, ss2, ndraw, ll, path = level_posterior(
            c, binidx, step, e, phi, PH, st.nst, st.nsteps, self.Lq, lw, self.p, unif)
        self.sigma = max(float(np.sqrt(ss2 / ndraw)), 0.05)     # floor: a collapsed spread would divide by 0
        if self.fixed_p is None:
            self.p = min(max(jumps / ((st.nst - 1) * st.S), 1e-5), 0.5)
        return r, zeta, EL, path, ll

    def describe(self):
        return f"sigma={self.sigma:.3f} dwell={DT / self.p:.0f}s"


# ----------------------------------------------------------------------------- latent suppressed alarms
@njit(cache=False)
def _bgv(x, i, s, opens, Lpath, phi, nst, Lsh):
    tau = x - opens[s]
    b = min(max(int(tau / Lsh * KB), 0), KB - 1)
    st = s * nst + min(max(int(tau / DT), 0), nst - 1)
    return Lpath[st] * phi[i, b]


@njit(cache=False)
def _exc(x, i, kex, tr, cr, imp, nimp, A, cpar, gpar, taumax):
    """Excitation of type i at time x from every alarm strictly before x, recorded or imputed, leaving
    out the imputed content of lockout window kex."""
    lo = np.searchsorted(tr, x - L_CUT - taumax)
    hi = np.searchsorted(tr, x)
    v = 0.0
    for l in range(lo, hi):
        j = cr[l]
        d = x - tr[l]
        if d > 0.0 and d <= L_CUT:
            v += A[i, j] * gdens(d, cpar[j], gpar[j])
        if l != kex:
            for m in range(nimp[l]):
                d = x - imp[l, m]
                if d > 0.0 and d <= L_CUT:
                    v += A[i, j] * gdens(d, cpar[j], gpar[j])
    return v


@njit(cache=False)
def _mass_after(x, wa, wz, cc, gg):
    """Kernel mass of an alarm at x that falls in recorded time (recorded windows (wa, wz), sorted)."""
    v = 0.0
    k = np.searchsorted(wz, x, side="right")
    while k < wz.shape[0] and wa[k] < x + L_CUT:
        v += gcdf(min(wz[k], x + L_CUT) - x, cc, gg) - gcdf(max(wa[k], x) - x, cc, gg)
        k += 1
    return v


@njit(cache=False)
def _contrib(x, i, j, pts, n, A, cpar, gpar):
    v = 0.0
    for m in range(n):
        d = x - pts[m]
        if d > 0.0 and d <= L_CUT:
            v += A[i, j] * gdens(d, cpar[j], gpar[j])
    return v


@njit(cache=False, parallel=True)
def gibbs_windows(tr, cr, sr, wb, imp, nimp, A, cpar, gpar, phi, Lpath, opens, nst, Lsh, wa, wz, taumax, seed):
    """One sweep over the lockout windows. Window k (type j = cr[k], interval (tr[k], wb[k])) holds the
    suppressed type-j alarms. Proposal: a fresh draw of the window's content from type j's conditional
    intensity inside the window given every other alarm (Ogata thinning; independence proposal).
    Target: the complete-data Hawkes likelihood. The proposal density is exactly the factor of the
    likelihood that belongs to type j inside the window, so the acceptance ratio is the ratio of the
    likelihood of everything else: the log-intensities of the later alarms (and of the other types
    inside the window) plus the compensator of the new and old points outside the window."""
    N = tr.shape[0]
    colsum = np.zeros(D)
    for j in range(D):
        colsum[j] = A[:, j].sum()
    S = opens.shape[0]
    kb = np.searchsorted(sr, np.arange(S + 1))
    accs = np.zeros(S); trys = np.zeros(S)
    # cached excitation of every recorded and imputed alarm (from all earlier alarms); a move then only
    # adds or removes the window's own contribution, and the cache is updated when a move is accepted
    e_rec = np.zeros(N); e_imp = np.zeros((N, CAP))
    # shifts are 16 h apart, far beyond the 600-s kernel support: their windows never interact, so the
    # shifts are swept in parallel, each with its own seed (deterministic whatever the thread schedule)
    for sh in prange(S):
        np.random.seed(seed + 7919 * sh)
        newp = np.zeros(CAP); oth = np.zeros(1024)
        nacc = 0; ntry = 0
        for l in range(kb[sh], kb[sh + 1]):
            e_rec[l] = _exc(tr[l], cr[l], -1, tr, cr, imp, nimp, A, cpar, gpar, taumax)
            for m in range(nimp[l]):
                e_imp[l, m] = _exc(imp[l, m], cr[l], -1, tr, cr, imp, nimp, A, cpar, gpar, taumax)
        for k in range(kb[sh], kb[sh + 1]):
            a = tr[k]; b = wb[k]
            if b - a <= 1e-9:
                continue
            j = cr[k]; s = sr[k]; o = opens[s]
            cc = cpar[j]; gg = gpar[j]
            # jump times of the other alarms inside the window (recorded and imputed, other types)
            no = 0
            l0 = np.searchsorted(tr, a, side="right"); l1 = np.searchsorted(tr, b)
            for l in range(l0, l1):
                if no < 1024:
                    oth[no] = tr[l]; no += 1
            w0 = np.searchsorted(tr, a - taumax); w1 = np.searchsorted(tr, b)
            for k2 in range(w0, w1):
                if k2 == k:
                    continue
                for m in range(nimp[k2]):
                    x = imp[k2, m]
                    if x > a and x < b and no < 1024:
                        oth[no] = x; no += 1
            oth[:no] = np.sort(oth[:no])
            # upper bound of the background inside the window (piecewise constant on the 30-s grid)
            bgmax = 0.0
            x = a
            while x < b:
                bgmax = max(bgmax, _bgv(x + 1e-7, j, s, opens, Lpath, phi, nst, Lsh))
                x = o + (np.floor((x - o) / DT) + 1.0) * DT
            # proposal by thinning
            nn = 0; x = a; io = 0; ok = True; steps = 0
            while True:
                xe = x + 1e-9
                B = bgmax + _exc(xe, j, k, tr, cr, imp, nimp, A, cpar, gpar, taumax) + _contrib(xe, j, j, newp, nn, A, cpar, gpar)
                steps += 1
                if not (B > 0.0 and B < 1e12) or steps > 20000:
                    ok = False                            # degenerate intensity: keep the old content
                    break
                xp = x + np.random.exponential(1.0 / B)
                while io < no and oth[io] <= x:
                    io += 1
                if io < no and oth[io] < xp and oth[io] < b:
                    x = oth[io]
                    continue
                if xp >= b:
                    break
                lam = (_bgv(xp, j, s, opens, Lpath, phi, nst, Lsh) + _exc(xp, j, k, tr, cr, imp, nimp, A, cpar, gpar, taumax)
                       + _contrib(xp, j, j, newp, nn, A, cpar, gpar))
                if np.random.random() * B < lam:
                    if nn >= CAP:
                        ok = False
                        break
                    newp[nn] = xp; nn += 1
                x = xp
            u = np.random.random()
            if not ok:
                continue
            no_ = nimp[k]
            if nn == 0 and no_ == 0:
                continue
            old = imp[k]
            ntry += 1
            dl = 0.0
            # later recorded alarms (any type) and the other types' recorded alarms inside the window
            h1 = np.searchsorted(tr, b + L_CUT, side="right")
            for l in range(l0, h1):
                i = cr[l]; xt = tr[l]
                co = _contrib(xt, i, j, old, no_, A, cpar, gpar); cn = _contrib(xt, i, j, newp, nn, A, cpar, gpar)
                if co == 0.0 and cn == 0.0:
                    continue
                base = _bgv(xt, i, sr[l], opens, Lpath, phi, nst, Lsh) + e_rec[l] - co
                dl += np.log(max(base + cn, 1e-300)) - np.log(max(base + co, 1e-300))
            # imputed alarms of the other windows after the window start
            for k2 in range(w0, h1):
                if k2 == k:
                    continue
                i = cr[k2]
                for m in range(nimp[k2]):
                    xt = imp[k2, m]
                    if xt <= a:
                        continue
                    co = _contrib(xt, i, j, old, no_, A, cpar, gpar); cn = _contrib(xt, i, j, newp, nn, A, cpar, gpar)
                    if co == 0.0 and cn == 0.0:
                        continue
                    base = _bgv(xt, i, sr[k2], opens, Lpath, phi, nst, Lsh) + e_imp[k2, m] - co
                    dl += np.log(max(base + cn, 1e-300)) - np.log(max(base + co, 1e-300))
            # compensator of the points' excitation outside (type j, window)
            for m in range(nn):
                p = newp[m]
                dl -= colsum[j] * _mass_after(p, wa, wz, cc, gg) - A[j, j] * gcdf(b - p, cc, gg)
            for m in range(no_):
                p = old[m]
                dl += colsum[j] * _mass_after(p, wa, wz, cc, gg) - A[j, j] * gcdf(b - p, cc, gg)
            if np.log(max(u, 1e-300)) < dl:
                nacc += 1
                # update the cached excitation of every alarm the window's content reaches
                for l in range(l0, h1):
                    i = cr[l]; xt = tr[l]
                    e_rec[l] += _contrib(xt, i, j, newp, nn, A, cpar, gpar) - _contrib(xt, i, j, old, no_, A, cpar, gpar)
                for k2 in range(w0, h1):
                    if k2 == k:
                        continue
                    i = cr[k2]
                    for m in range(nimp[k2]):
                        xt = imp[k2, m]
                        if xt > a:
                            e_imp[k2, m] += (_contrib(xt, i, j, newp, nn, A, cpar, gpar)
                                             - _contrib(xt, i, j, old, no_, A, cpar, gpar))
                for m in range(nn):
                    imp[k, m] = newp[m]
                nimp[k] = nn
                for m in range(nn):
                    e_imp[k, m] = (_exc(newp[m], j, k, tr, cr, imp, nimp, A, cpar, gpar, taumax)
                                   + _contrib(newp[m], j, j, newp, nn, A, cpar, gpar))
        accs[sh] = nacc; trys[sh] = ntry
    return accs.sum() / max(trys.sum(), 1.0)


def complete_data(dat, imp, nimp):
    """Recorded plus imputed alarms, sorted, with a recorded flag."""
    tr, cr = dat["t"], dat["c"]
    mask = np.arange(imp.shape[1])[None, :] < nimp[:, None]
    ti = imp[mask]; ci = np.repeat(cr, nimp)
    t = np.concatenate([tr, ti]); c = np.concatenate([cr, ci]).astype(np.int64)
    isrec = np.concatenate([np.ones(len(tr), bool), np.zeros(len(ti), bool)])
    order = np.lexsort((c, t))
    return t[order], c[order], isrec[order]


# ----------------------------------------------------------------------------- stochastic EM
def em_update(t, c, st, A, cpar, gpar, phi, level, rng, fit_kernel=True):
    """One EM update on the complete data (t, c): E-step over the parents and the level path, M-step of the
    profile, the kernel parameters and the branching matrix. Returns the new parameters, each alarm's
    background responsibility r and a level path drawn from the posterior."""
    P = prep(t, c, st)
    e = excite(c, P["kptr"], P["pl"], P["lag"], A, cpar, gpar)
    PH = (phi[:, st.sbin] * st.expo).sum(axis=0)
    r, zeta, EL, path, ll = level.posterior(c, P["binidx"], P["step"], e, phi, PH, st, rng)
    T, hist, lagsum = pair_stats(c, P["kptr"], P["pl"], P["lag"], P["lagbin"], A, cpar, gpar, zeta)
    num = np.zeros((D, KB)); np.add.at(num, (c, P["binidx"]), r)
    den = np.zeros((D, KB))
    for i in range(D):
        den[i] = np.bincount(st.sbin, weights=EL * st.expo[i], minlength=KB)
    phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
    cpar = cpar.copy(); gpar = gpar.copy()
    offs, lagmeans = [], []
    for j in range(D):
        offs.append(region_offsets(t, np.flatnonzero(c == j), st.rwa, st.rwb, st.rptr, st.nreg))
        lagmeans.append(np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:])))
    if fit_kernel and T.sum() > 1e-9:
        # one delay density for every triggering type: all pairs inform (c, gamma)
        res = minimize(kernel_obj_shared, np.array([np.log(cpar[0]), np.log(gpar[0])]),
                       args=(hist, lagmeans, T, offs), method="L-BFGS-B",
                       bounds=[(np.log(3.0), np.log(30.0)), (np.log(0.4), np.log(0.9))], options={"maxiter": 50})
        cpar[:], gpar[:] = np.exp(res.x)
    M = np.zeros((D, D))
    for j in range(D):
        M[:, j] = masses_off(*offs[j], cpar[j], gpar[j])
    A = T / np.maximum(M, 1e-12)
    return A, cpar, gpar, phi, r, path, ll


def estimate(data_dir, seed=20261020, warm=WARM, burn=BURN, avg=AVG, lost="impute", level=None, verbose=False, init=None, inner=INNER):
    """lost: how the alarms suppressed by the lockouts are treated. "impute" (the reference) draws them
    from their full conditional. The other settings are used only by the verifier's negative controls,
    which reuse this code to isolate one crux: "mask" removes each type's own lockout windows from that
    type's observed time (no latent alarms); "ignore" fits the recorded alarms as if nothing were
    suppressed. level: the model of the shared level (default LevelHMM())."""
    dat = load(data_dir)
    st_mask = Static(dat, mask_lockouts=True)
    # the warm-up iterations fit the masked likelihood (each type's lockout windows removed from its own
    # observed time), which estimates the self-excitation consistently to first order; plain EM on the
    # recorded alarms would drive it to zero, because the lockouts hide every short same-type lag
    st_full = st_mask if lost == "mask" else Static(dat, mask_lockouts=False)
    st = st_mask
    level = level or LevelHMM()
    rng = np.random.default_rng(seed)
    tr, cr = dat["t"], dat["c"]
    Nr = len(tr)
    imp = np.zeros((Nr, CAP)); nimp = np.zeros(Nr, np.int64)
    taumax = float(dat["tau"].max())
    n_rec = np.bincount(cr, minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 8.0); gpar = np.full(D, 0.6)
    if init is not None:                        # diagnostics only: start from given parameters
        A = np.asarray(init["A"], float).copy(); cpar = np.asarray(init["c"], float).copy(); gpar = np.asarray(init["g"], float).copy()
    phi = np.repeat((0.5 * n_rec / st.expo.sum(axis=1))[:, None], KB, 1)
    if init is not None and init.get("presweep"):   # diagnostics only: impute at the given parameters first
        st = st_full
        for _ in range(init["presweep"]):
            t, c, isrec = complete_data(dat, imp, nimp)
            P = prep(t, c, st)
            e = excite(c, P["kptr"], P["pl"], P["lag"], A, cpar, gpar)
            PH = (phi[:, st.sbin] * st.expo).sum(axis=0)
            r, zeta, EL, path, ll = level.posterior(c, P["binidx"], P["step"], e, phi, PH, st, rng)
            gibbs_windows(tr, cr, dat["sess"], dat["wb"], imp, nimp, A, cpar, gpar, phi, path, st.opens, st.nst, st.L,
                          st.win[:, 0].copy(), st.win[:, 1].copy(), taumax, int(rng.integers(1, 2**31 - 1)))
    accA = np.zeros((D, D)); accR = np.zeros(D); nacc = 0
    total = warm + burn + avg
    ar = 1.0
    t_start = time.time()
    for it in range(total):
        if it == warm or lost == "ignore" or (init is not None and init.get("presweep")):
            st = st_full
        t, c, isrec = complete_data(dat, imp, nimp)
        for _ in range(inner if it < warm + burn else 1):
            A, cpar, gpar, phi, r, path, ll = em_update(t, c, st, A, cpar, gpar, phi, level, rng,
                                                        fit_kernel=not (init is not None and init.get("fix_kernel")))
        if it >= warm + burn:
            accA += A; accR += np.bincount(c[isrec], weights=r[isrec], minlength=D); nacc += 1
        if lost == "impute" and warm - 1 <= it < total - 1:
            # (the first sweep runs at the end of the warm-up, from the masked fit)
            ar = gibbs_windows(tr, cr, dat["sess"], dat["wb"], imp, nimp, A, cpar, gpar, phi, path, st.opens, st.nst, st.L,
                               st.win[:, 0].copy(), st.win[:, 1].copy(), taumax, int(rng.integers(1, 2**31 - 1)))
        if verbose:
            print(it, round(ll, 2), np.round(A, 3).tolist(), np.round(cpar, 2), np.round(gpar, 2), level.describe(),
                  round(ar, 3), np.bincount(cr, weights=nimp, minlength=D).astype(int).tolist(), round(time.time() - t_start), flush=True)
    A = accA / nacc
    f = 1.0 - accR / nacc / np.maximum(n_rec, 1.0)
    A = np.where(A < 1e-4, 0.0, A)
    return {"branching_matrix": A.round(6).tolist(), "endogenous_fraction": np.clip(f, 0, 1).round(6).tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.output, "w") as fh:
        json.dump(estimate(args.data_dir), fh, indent=1)
