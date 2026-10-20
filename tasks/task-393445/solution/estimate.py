"""Reference estimator: multivariate Hawkes EM with
  * the stated kernel family: A[i, j] * g_j(s), g_j a truncated Lomax (power law) on [0, 600] s with
    unknown (c_j, gamma_j) inside the stated ranges (3 <= c_j <= 30 s, 0.4 <= gamma_j <= 0.9);
  * a doubly stochastic background mu_i(t) = L(t) * profile_i(time of day): a per-type daily profile
    shared by all sessions (piecewise constant, 15-min bins) times ONE clinical-activity LEVEL L(t)
    shared by the three types, modelled as a hidden Markov jump process (redrawn at every session
    start and at the times of a Poisson process, each time from one lognormal distribution;
    switching rate and log-sd estimated). The level path of every session is integrated out by a
    forward-backward recursion on a 30-s grid and a 61-point log grid, with the events of all three
    types in one chain;
  * UNSYNCHRONISED CLOCKS: pump alarms (types 1 and 2) are stamped by the pump system's clock, which
    reads the reference time plus an unknown offset in [-60, 60] s that is the same for the five
    sessions of a week (sessions 0-4, 5-9, 10-14, 15-19) and can differ between weeks. The offsets are
    parameters of the likelihood: each week's offset is set to the maximiser of the summed
    log-likelihood of its sessions (all other parameters and the posterior-mean level held fixed),
    found on a 0.5-s grid over [-60, 60] s and refined on 0.02-s and 0.002-s grids. Offsets that put a
    pump alarm outside its session's recorded time (session minus outages, on the reference clock)
    are impossible under the model and are excluded. The offsets are re-estimated every OFFSET_EVERY
    iterations of the first OFFSET_UNTIL EM iterations (over the whole range at iterations 0 and 9,
    within +- 1 s of the current values otherwise) and then held fixed. Taking the pump stamps as
    reference times moves every monitor-pump pair by the offset: the knock-on alarms across the two
    clocks land at the wrong lag or before their cause, and the cross-clock entries of the matrix
    collapse or swap direction;
  * the likelihood restricted to recorded time (sessions minus outages), excitation reset at every
    end of session.

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import argparse
import json

import numba
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize

numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))

D = 3
L_CUT = 600.0
DT = 30.0
K = 26
Q = 61
LOG_RANGE = 3.0
PUMP = (1, 2)                   # types stamped by the pump system's clock
MAX_OFFSET = 60.0
COARSE = 0.5                    # offset grid steps (s): whole range, local, final
FINE = 0.002
FINE_HALF = 0.04
EPS_T = 0.002                   # stamp rounding slack (s) in the feasibility check
LAG_EDGES = np.concatenate([[0.0], np.logspace(np.log10(0.005), np.log10(L_CUT), 300)])
NB = len(LAG_EDGES) - 1
NCHUNK = 64
FILES = {"events": "alarms.csv", "type": "type", "sessions": "sessions.csv", "outages": "outages.csv"}
N_ITER = 110
OFFSET_EVERY, OFFSET_UNTIL = 9, 36
FULL_SEARCH = (0, 9)            # iterations with the offset grid over the whole [-60, 60] s
LOCAL, LOCAL_STEP = 1.0, 0.02   # other updates: +- 1 s around the current offsets
WEEK = 5                        # sessions per week: the pump clock keeps one offset for a week
PILOT_ITER = 25                 # same-clock pilot iterations before the offset phase


# ----------------------------------------------------------------------------- data
def load(data_dir):
    ev = pd.read_csv(f"{data_dir}/{FILES['events']}")
    ses = pd.read_csv(f"{data_dir}/{FILES['sessions']}")
    out = pd.read_csv(f"{data_dir}/{FILES['outages']}")
    t = ev["time"].to_numpy(float)
    c = ev[FILES["type"]].to_numpy(np.int64)
    opens = ses.iloc[:, 1].to_numpy(float); closes = ses.iloc[:, 2].to_numpy(float)
    outs = sorted(tuple(o) for o in out[["start", "end"]].to_numpy(float))
    win, win_sess = [], []
    for s, (a, b) in enumerate(zip(opens, closes)):
        cur = a
        for oa, ob in (o for o in outs if o[1] > a and o[0] < b):
            if oa > cur:
                win.append((cur, oa)); win_sess.append(s)
            cur = max(cur, ob)
        if cur < b:
            win.append((cur, b)); win_sess.append(s)
    # session of every alarm: a pump stamp can lie up to MAX_OFFSET outside its session
    sess = np.searchsorted(opens - MAX_OFFSET - 1.0, t, side="right") - 1
    return t, c, sess, opens, closes, np.asarray(win), np.asarray(win_sess, np.int64)


@njit(cache=False)
def comp_offsets(t, sess, win, win_sess, maxw):
    N = t.shape[0]
    ca = np.zeros((N, maxw)); cb = np.zeros((N, maxw)); cn = np.zeros(N, np.int64)
    W = win.shape[0]
    for k in range(N):
        w = 0
        for idx in range(W):
            if win_sess[idx] != sess[k]:
                continue
            a = win[idx, 0]; b = win[idx, 1]
            if b <= t[k]:
                continue
            ca[k, w] = max(a, t[k]) - t[k]; cb[k, w] = b - t[k]; w += 1
        cn[k] = w
    return ca, cb, cn


@njit(cache=False)
def make_pairs(t, sess):
    N = t.shape[0]
    kptr = np.zeros(N + 1, np.int64); ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        n = 0
        for l in range(ptr, k):
            if sess[l] == sess[k] and t[l] < t[k]:
                n += 1
        kptr[k + 1] = kptr[k] + n
    pl = np.zeros(kptr[N], np.int64); lag = np.zeros(kptr[N])
    idx = 0; ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        for l in range(ptr, k):
            if sess[l] == sess[k] and t[l] < t[k]:
                pl[idx] = l; lag[idx] = t[k] - t[l]; idx += 1
    return kptr, pl, lag


class Static:
    """Event-independent arrays: sessions, recorded windows, exposure per level step."""
    def __init__(self, opens, closes, win, win_sess):
        self.opens, self.closes, self.win, self.win_sess = opens, closes, win, win_sess
        S = len(opens); L = closes[0] - opens[0]
        self.S, self.L = S, L
        self.nst = int(round(L / DT)); self.nsteps = S * self.nst
        edges = np.arange(self.nst + 1) * DT
        expo = np.zeros(self.nsteps)
        for (a, b), s in zip(win, win_sess):
            lo, hi = a - opens[s], b - opens[s]
            expo[s * self.nst:(s + 1) * self.nst] += np.clip(np.minimum(hi, edges[1:]) - np.maximum(lo, edges[:-1]), 0, None)
        self.expo = expo
        mids = (edges[:-1] + edges[1:]) / 2
        self.sbin = np.tile(np.minimum((mids / L * K).astype(np.int64), K - 1), S)
        self.maxw = max(1, int(np.bincount(win_sess).max()))


def prep(u, c, sess, st):
    """Arrays of the EM for reference-clock event times u (sorted) and types c."""
    tau = np.clip(u - st.opens[sess], 0.0, st.L - 1e-9)
    binidx = np.minimum((tau / st.L * K).astype(np.int64), K - 1)
    step = sess * st.nst + np.minimum((tau / DT).astype(np.int64), st.nst - 1)
    ca, cb, cn = comp_offsets(u, sess, st.win, st.win_sess, st.maxw)
    kptr, pl, lag = make_pairs(u, sess)
    lagbin = np.minimum(np.searchsorted(LAG_EDGES, lag, side="right") - 1, NB - 1)
    return dict(t=u, c=c, sess=sess, binidx=binidx, step=step, ca=ca, cb=cb, cn=cn,
                kptr=kptr, pl=pl, lag=lag, lagbin=lagbin)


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
def masses(c, ca, cb, cn, cpar, gpar):
    N = c.shape[0]; M = np.zeros(D)
    for l in range(N):
        j = c[l]; v = 0.0
        for w in range(cn[l]):
            v += gcdf(cb[l, w], cpar[j], gpar[j]) - gcdf(ca[l, w], cpar[j], gpar[j])
        M[j] += v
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
def kernel_obj(x, hist, lagmean, Tj, j_sel, c, ca, cb, cn):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for b in range(hist.shape[0]):
        if hist[b] > 0:
            v += hist[b] * np.log(max(gdens(lagmean[b], cc, gg), 1e-300))
    M = 0.0
    N = c.shape[0]
    for l in range(N):
        if c[l] == j_sel:
            for w in range(cn[l]):
                M += gcdf(cb[l, w], cc, gg) - gcdf(ca[l, w], cc, gg)
    return -(v - Tj * np.log(M))


# ----------------------------------------------------------------------------- E-step: levels
@njit(cache=False, parallel=True)
def level_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lq, lw, p):
    """Forward-backward over the shared level path of every session (one chain per session, all
    three types' events in it)."""
    N = c.shape[0]; Qn = Lq.shape[0]; S = nsteps // nst
    pri = np.exp(lw); logL = np.log(Lq)
    logem = np.zeros((nsteps, Qn))
    for n in range(N):
        ph = phi[c[n], binidx[n]]
        for q in range(Qn):
            logem[step[n], q] += np.log(Lq[q] * ph + e[n])
    phis = np.zeros(phi.shape[1])
    for i in range(phi.shape[0]):
        phis += phi[i]
    post = np.zeros((nsteps, Qn)); EL = np.zeros(nsteps)
    ch_jump = np.zeros(S); ch_ss2 = np.zeros(S); ch_ll = np.zeros(S)
    for ch in prange(S):
        o = ch * nst
        em = np.zeros((nst, Qn)); al = np.zeros((nst, Qn)); be = np.zeros((nst, Qn))
        ll = 0.0; jumps = 0.0; ss2 = 0.0
        for t in range(nst):
            Ph = phis[sbin[o + t]] * expo[o + t]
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
    return r, zeta, EL, jumps, ch_ss2.sum(), jumps + S, ch_ll.sum()


# ----------------------------------------------------------------------------- clock offsets
@njit(cache=False)
def _session_ll(delta, ts0, c0, tsb, cb, s, opens, closes, win, win_sess, A, cpar, gpar, colsum, phi, EL,
                nst, L, uu, cc_):
    """Log-likelihood terms of session s that depend on the pump-clock offset delta: sum of
    log-intensities of every alarm of the session minus the excitation compensator. -inf when a pump
    alarm would fall outside the session's recorded time. ts0/c0: monitor alarms (sorted);
    tsb/cb: pump alarms (sorted stamps). uu/cc_: work arrays."""
    n0 = ts0.shape[0]; nb = tsb.shape[0]
    # feasibility of every pump alarm and merge into one sorted array of reference times
    for k in range(nb):
        x = tsb[k] - delta
        ok = False
        for w in range(win.shape[0]):
            if win_sess[w] == s and x >= win[w, 0] - EPS_T and x < win[w, 1] + EPS_T:
                ok = True
                break
        if not ok:
            return -np.inf
    a = 0; b = 0; n = 0
    while a < n0 or b < nb:
        if b >= nb or (a < n0 and ts0[a] <= tsb[b] - delta):
            uu[n] = ts0[a]; cc_[n] = c0[a]; a += 1
        else:
            uu[n] = tsb[b] - delta; cc_[n] = cb[b]; b += 1
        n += 1
    ll = 0.0
    ptr = 0
    o = opens[s]
    for k in range(n):
        while uu[k] - uu[ptr] > L_CUT:
            ptr += 1
        e = 0.0
        ck = cc_[k]
        for l in range(ptr, k):
            d = uu[k] - uu[l]
            if d > 0.0:
                j = cc_[l]
                e += A[ck, j] * gdens(d, cpar[j], gpar[j])
        tau = min(max(uu[k] - o, 0.0), L - 1e-9)
        bg = EL[s * nst + min(int(tau / DT), nst - 1)] * phi[ck, min(int(tau / L * K), K - 1)]
        ll += np.log(bg + e)
        # compensator of the excitation this alarm generates in recorded time
        m = 0.0
        for w in range(win.shape[0]):
            if win_sess[w] != s or win[w, 1] <= uu[k]:
                continue
            m += gcdf(win[w, 1] - uu[k], cpar[ck], gpar[ck]) - gcdf(max(win[w, 0], uu[k]) - uu[k], cpar[ck], gpar[ck])
        ll -= colsum[ck] * m
    return ll


@njit(cache=False, parallel=True)
def offset_table(grid, ts0_all, c0_all, ptr0, tsb_all, cb_all, ptrb, opens, closes, win, win_sess, A, cpar, gpar,
                 phi, EL, nst, L):
    """Session log-likelihood (offset-dependent part) at the offsets grid[s, :] of every session s."""
    S = opens.shape[0]; G = grid.shape[1]
    colsum = np.zeros(D)
    for j in range(D):
        colsum[j] = A[:, j].sum()
    out = np.empty((S, G))
    for s in prange(S):
        ts0 = ts0_all[ptr0[s]:ptr0[s + 1]]; c0 = c0_all[ptr0[s]:ptr0[s + 1]]
        tsb = tsb_all[ptrb[s]:ptrb[s + 1]]; cb = cb_all[ptrb[s]:ptrb[s + 1]]
        n = ts0.shape[0] + tsb.shape[0]
        uu = np.empty(n); cc_ = np.empty(n, np.int64)
        for g in range(G):
            out[s, g] = _session_ll(grid[s, g], ts0, c0, tsb, cb, s, opens, closes, win, win_sess, A, cpar, gpar,
                                    colsum, phi, EL, nst, L, uu, cc_)
    return out


def offset_groups(S, mode):
    """Sessions that share one pump-clock offset: the five sessions of each week (the reference),
    every session on its own, or all sessions together."""
    if mode == "week":
        return np.arange(S) // WEEK
    if mode == "global":
        return np.zeros(S, np.int64)
    return np.arange(S)


def fit_offsets(t, c, sess, st, A, cpar, gpar, phi, EL, mode="week", center=None):
    """Maximum-likelihood pump-clock offsets, one per group of sessions (offset_groups): the group's
    log-likelihood is the sum of its sessions' (an offset that puts any pump alarm of the group outside
    recorded time is impossible). A 0.5-s grid over [-60, 60] s, then a 0.02-s grid within +- 1 s of
    the best point, then a 0.002-s grid within +- 0.04 s of that. With `center` (the current offsets,
    one per session) the search starts at the 0.02-s grid, for the updates after the parameters have
    settled. Returns the offset of every session."""
    S = st.S
    grp = offset_groups(S, mode); G = int(grp.max()) + 1
    first = np.array([int(np.flatnonzero(grp == g)[0]) for g in range(G)])
    isb = np.isin(c, PUMP)
    o = np.lexsort((t, sess))
    o0 = o[~isb[o]]; ob = o[isb[o]]
    ptr0 = np.searchsorted(sess[o0], np.arange(S + 1)); ptrb = np.searchsorted(sess[ob], np.arange(S + 1))
    args = (t[o0], c[o0], ptr0, t[ob], c[ob], ptrb, st.opens, st.closes, st.win, st.win_sess,
            A, cpar, gpar, phi, EL, st.nst, st.L)

    def search(cand):
        """cand[g, :]: candidate offsets of group g; returns the best candidate of every group."""
        tab = offset_table(cand[grp], *args)
        tot = np.zeros((G, cand.shape[1]))
        np.add.at(tot, grp, tab)
        k = np.argmax(np.where(np.isfinite(tot), tot, -1e300), axis=1)
        return cand[np.arange(G), k]

    if center is None:
        coarse = np.arange(-MAX_OFFSET, MAX_OFFSET + COARSE / 2, COARSE)
        best = search(np.tile(coarse, (G, 1)))
    else:
        best = center[first]
    local = np.arange(-LOCAL, LOCAL + LOCAL_STEP / 2, LOCAL_STEP)
    best = search(np.clip(best[:, None] + local[None, :], -MAX_OFFSET, MAX_OFFSET))
    fine = np.arange(-FINE_HALF, FINE_HALF + FINE / 2, FINE)
    best = search(np.clip(best[:, None] + fine[None, :], -MAX_OFFSET, MAX_OFFSET))
    return best[grp]


def _ref_times(stamp, c, sess, delta, st):
    """Reference-clock times for given offsets; alarms outside their session's recorded time (only
    possible for offsets that are not maximum-likelihood, e.g. delta = 0) are flagged."""
    u = np.where(np.isin(c, PUMP), stamp - delta[sess], stamp)
    keep = np.zeros(len(u), bool)
    for (a, b), s in zip(st.win, st.win_sess):
        keep |= (sess == s) & (u >= a - EPS_T) & (u < b + EPS_T)
    return u, keep


# ----------------------------------------------------------------------------- EM
def _init(data, c0):
    """Starting state of the EM: flat matrix, kernels of scale c0, flat profile, level 1."""
    stamp, c_all, sess_all, opens, closes, win, win_sess = data
    st = Static(opens, closes, win, win_sess)
    n = np.bincount(c_all, minlength=D).astype(float)
    return dict(st=st, n=n, A=np.full((D, D), 0.1), cpar=np.full(D, float(c0)), gpar=np.full(D, 0.6),
                phi=np.repeat((0.5 * n / st.expo.sum())[:, None], K, 1), EL=np.ones(st.nsteps), sigma=0.4,
                p=1.0 - np.exp(-DT / 600.0), delta=np.zeros(st.S), P=None, full_ll=-np.inf)


def _em(data, S, it0, it1, offsets, fixed_offsets=None, verbose=False, same_clock_only=False):
    """EM iterations it0 .. it1-1 on the state S (updated in place). same_clock_only: the cross-clock
    entries of the matrix (monitor <-> pump) are held at 0 (pilot fit, which the offsets cannot affect)."""
    if it1 <= it0:
        return
    stamp, c_all, sess_all = data[0], data[1], data[2]
    st = S["st"]
    A, cpar, gpar, phi, EL, sigma, p, delta = S["A"], S["cpar"], S["gpar"], S["phi"], S["EL"], S["sigma"], S["p"], S["delta"]
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    ntrans = (st.nst - 1) * st.S
    for it in range(it0, it1):
        if S["P"] is None or (offsets != "none" and it <= OFFSET_UNTIL and it % OFFSET_EVERY == 0):
            if fixed_offsets is not None:          # diagnostics only: offsets given
                delta = np.asarray(fixed_offsets, float)
            elif offsets != "none":
                delta = fit_offsets(stamp, c_all, sess_all, st, A, cpar, gpar, phi, EL, mode=offsets,
                                    center=None if it in FULL_SEARCH else delta)
            u, keep = _ref_times(stamp, c_all, sess_all, delta, st)
            order = np.argsort(u[keep], kind="stable")
            S["c"] = c_all[keep][order]
            S["P"] = prep(u[keep][order], S["c"], sess_all[keep][order], st)
        P, c = S["P"], S["c"]
        e = excite(c, P["kptr"], P["pl"], P["lag"], A, cpar, gpar)
        lw = -0.5 * (logL / sigma) ** 2; lw -= np.log(np.sum(np.exp(lw)))
        r, zeta, EL, jumps, ss2, ndraw, ll = level_posterior(
            c, P["binidx"], P["step"], e, phi, st.expo, st.sbin, st.nst, st.nsteps, Lq, lw, p)
        T, hist, lagsum = pair_stats(c, P["kptr"], P["pl"], P["lag"], P["lagbin"], A, cpar, gpar, zeta)
        # log-likelihood at the parameters of this E-step: the level-marginal term minus the
        # excitation compensator
        full_ll = ll - float((A.sum(axis=0) * masses(c, P["ca"], P["cb"], P["cn"], cpar, gpar)).sum())
        sigma = float(np.sqrt(ss2 / ndraw))
        p = min(max(jumps / ntrans, 1e-5), 0.5)
        num = np.zeros((D, K)); np.add.at(num, (c, P["binidx"]), r)
        den = np.zeros(K); np.add.at(den, st.sbin, EL * st.expo)
        phi = np.maximum(num / np.maximum(den[None, :], 1e-12), 1e-12)
        for j in range(D):
            Tj = T[:, j].sum()
            if Tj <= 1e-9:
                continue
            lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:]))
            res = minimize(kernel_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]),
                           args=(hist[j], lagmean, Tj, j, c, P["ca"], P["cb"], P["cn"]), method="L-BFGS-B",
                           bounds=[(np.log(3.0), np.log(30.0)), (np.log(0.4), np.log(0.9))], options={"maxiter": 50})
            cpar[j], gpar[j] = np.exp(res.x)
        Mj = masses(c, P["ca"], P["cb"], P["cn"], cpar, gpar)
        A = T / np.maximum(Mj[None, :], 1e-12)
        if same_clock_only:
            A[0, 1:] = 0.0; A[1:, 0] = 0.0
        if verbose:
            print(it, round(full_ll, 2), np.round(A, 3).tolist(), np.round(cpar, 2), np.round(gpar, 2), round(sigma, 3),
                  round(DT / p, 1), flush=True)
    S.update(A=A, cpar=cpar, gpar=gpar, phi=phi, EL=EL, sigma=sigma, p=p, delta=delta, r=r, full_ll=full_ll)


def estimate(data_dir, n_iter=N_ITER, offsets="week", verbose=False, return_offsets=False, fixed_offsets=None, state=None):
    """offsets: "week" (the reference: one maximum-likelihood offset per week of five sessions); the
    other settings are used only by the verifier's controls, which reuse this code to isolate the
    treatment of the clocks: "none" pump stamps taken as reference times (offset 0), "global" one
    maximum-likelihood offset for all sessions, "session" one offset per session.
    The joint likelihood in (offsets, kernels) can have more than one stationary point: a Lomax delay
    beyond a shift is again a Lomax with a larger scale, so a too-large offset can be absorbed by
    broader kernels. The offset phase (iterations 0 .. OFFSET_UNTIL) is therefore run from two starts,
    and the EM continues from the one with the higher log-likelihood: "pilot" (kernels, profile and
    level first fitted for PILOT_ITER iterations from the same-clock pairs alone, monitor -> monitor
    and pump -> pump, which no offset can move) and "flat" (generic initial values)."""
    data = load(data_dir)
    starts = ("pilot", "flat") if (offsets != "none" and fixed_offsets is None) else ("flat",)
    best = None
    for start in starts:
        S = _init(data, 8.0)
        if start == "pilot":
            # kernels, profile and level from the same-clock pairs only (offsets play no part), then
            # the cross-clock entries restart at 0.1 and the offsets are searched from these kernels
            S["A"][0, 1:] = 0.0; S["A"][1:, 0] = 0.0
            _em(data, S, 0, PILOT_ITER, "none", None, verbose, same_clock_only=True)
            S["A"][0, 1:] = 0.1; S["A"][1:, 0] = 0.1; S["P"] = None
        _em(data, S, 0, min(OFFSET_UNTIL + 1, n_iter), offsets, fixed_offsets, verbose)
        if verbose:
            print("start", start, "log-likelihood", round(S["full_ll"], 2), "offsets", np.round(S["delta"][::WEEK], 3).tolist(), flush=True)
        if best is None or S["full_ll"] > best["full_ll"]:
            best = S
    S = best
    _em(data, S, min(OFFSET_UNTIL + 1, n_iter), n_iter, offsets, fixed_offsets, verbose)
    n, c, r = S["n"], S["c"], S["r"]
    # endogenous fractions over the recorded alarms (alarms dropped as infeasible count as background)
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0) - (n - np.bincount(c, minlength=D)) / np.maximum(n, 1.0)
    A = np.where(S["A"] < 1e-4, 0.0, S["A"])
    out = {"branching_matrix": A.round(6).tolist(), "endogenous_fraction": np.clip(f, 0, 1).round(6).tolist()}
    if state is not None:                     # diagnostics only: final parameters
        state.update(S, stamp=data[0], c=data[1], sess=data[2])
    if return_offsets:
        return out, S["delta"]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.output, "w") as fh:
        json.dump(estimate(args.data_dir), fh, indent=1)
