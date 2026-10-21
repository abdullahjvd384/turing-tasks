"""Reference estimator: multivariate Hawkes stochastic EM with
  * the stated kernel family: A[i, j] * g(s), g a truncated Lomax (power law) on [0, 600] s, the same for
    every pair of types, with unknown (c, gamma) inside the stated ranges (3 <= c <= 30 s,
    0.4 <= gamma <= 0.9);
  * a doubly stochastic background mu_i(t) = L(t) * profile_i(time of night): a per-type nightly profile
    shared by all nights (piecewise constant, 15-min bins) times ONE backup-load LEVEL L(t) shared by
    the three types. Its form is not given, so it is modelled by a hidden Markov chain that contains the
    usual forms of a persistent random level: in each 30-s step the log level either jumps to a fresh
    draw from a free distribution (regime switching, including a few discrete values) or moves locally by
    an AR(1) step (a continuous log-Gaussian diffusion); the jump probability, the AR coefficient and
    innovation, and the jump distribution are estimated (LevelHMM). The level path of every night is
    integrated out by a forward-backward recursion on a 30-s grid and a 61-point log grid, with the
    errors of all three types in one chain;
  * SUPPRESSED ERRORS AS LATENT EVENTS: one rate limiter is shared by the three types. In every interval of
    `interval` seconds (ratelimit.csv) the first `burst` errors of any type that reach the logger are logged
    with time and type; the rest are suppressed and only their total number is logged (suppressed.csv). So
    a suppressed interval holds exactly `count` further errors, all after its last logged error, of unknown
    times and types; errors during outages are never logged and their number is unknown. Every unlogged
    error is a real event: it triggers later errors of every type and is counted by the level. Ignoring
    them removes the core of every burst; filling them in at fixed positions with a guessed type mix
    misallocates the cross-type excitation, because the type mix of a burst is not the dataset's mix;
  * imputation blocks: each suppressed interval is one block of fixed size whose points (time and type
    jointly) are moved one at a time by an independence Metropolis-Hastings step with a proposal
    proportional to the intensities on a 64-cell grid (gibbs_blocks, kind 1); each outage is cut into
    pieces of at most 20 s whose content (number, times, types) is re-drawn by an independence MH move whose
    proposal is Ogata thinning of the intensities given every other error (kind 0). Both use a level path
    drawn by forward-filtering backward-sampling; the acceptance ratios involve every later error and the
    compensator (stochastic EM); the final estimate averages the last AVG iterations;
  * start: the EM on the logged errors alone (outages removed from the observed time), then the suppressed
    errors at uniform positions with the types of their interval's logged errors;
  * excitation reset at every end of window (windows are 16 h apart, beyond the 600-s kernel support).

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
KB = 32                         # nightly-profile bins (15 min for an 8-h window)
Q = 61
LOG_RANGE = 3.0
BW = 20.0                       # longest imputation block (s)
CAP = 160                       # most errors imputed in one block (outage piece or suppressed cell)
LAG_EDGES = np.concatenate([[0.0], np.logspace(np.log10(0.005), np.log10(L_CUT), 300)])
NB = len(LAG_EDGES) - 1
NCHUNK = 64
FILES = {"events": "errors.csv", "nights": "nights.csv", "outages": "outages.csv", "ratelimit": "ratelimit.csv",
         "suppressed": "suppressed.csv"}
NG = 64                         # proposal grid of a suppressed cell
WARM, PRE, BURN, AVG = 15, 4, 60, 40   # logged-only EM, imputation sweeps at the start values, burn-in, averaged
INNER = 2                              # EM updates on the complete data per imputation sweep during the burn-in


# ----------------------------------------------------------------------------- data
def load(data_dir):
    ev = pd.read_csv(f"{data_dir}/{FILES['events']}")
    sh = pd.read_csv(f"{data_dir}/{FILES['nights']}")
    out = pd.read_csv(f"{data_dir}/{FILES['outages']}")
    rl = pd.read_csv(f"{data_dir}/{FILES['ratelimit']}")
    sp = pd.read_csv(f"{data_dir}/{FILES['suppressed']}")
    t = ev["time"].to_numpy(float)
    c = ev["type"].to_numpy(np.int64)
    order = np.lexsort((c, t)); t, c = t[order], c[order]
    opens = sh["start"].to_numpy(float); closes = sh["end"].to_numpy(float)
    o = np.argsort(opens); opens, closes = opens[o], closes[o]
    outs = sorted(tuple(x) for x in out[["start", "end"]].to_numpy(float))
    burst = int(rl["burst"].to_numpy(np.int64)[0])
    win, win_sess = [], []
    # imputation blocks: kind 0 = a piece (at most BW s) of an outage, holding an unknown number of errors
    # of every type; kind 1 = one suppressed interval, holding exactly `count` errors of unknown types, all
    # after the last logged error of the interval (the burst-th one: the limiter is shared by the types)
    blk = []
    for s, (a, b) in enumerate(zip(opens, closes)):
        cur = a
        for oa, ob in (x for x in outs if x[1] > a and x[0] < b):
            oa, ob = max(oa, a), min(ob, b)
            if oa > cur:
                win.append((cur, oa)); win_sess.append(s)
            if ob > max(oa, cur):
                x0 = max(oa, cur)
                n = max(1, int(np.ceil((ob - x0) / BW - 1e-9)))
                edges = np.linspace(x0, ob, n + 1)
                for x, y in zip(edges[:-1], edges[1:]):
                    blk.append((x, y, s, 0, -1, x, 0))
            cur = max(cur, ob)
        if cur < b:
            win.append((cur, b)); win_sess.append(s)
    for a, b, n in zip(sp["start"].to_numpy(float), sp["end"].to_numpy(float), sp["count"].to_numpy(np.int64)):
        if n <= 0:
            continue
        s = int(np.searchsorted(opens, a, side="right") - 1)
        l0, l1 = np.searchsorted(t, a), np.searchsorted(t, b)
        lo = float(t[min(l1, l0 + burst) - 1]) if l1 > l0 else a
        blk.append((a, b, s, 1, -1, lo, int(n)))
    blk.sort(key=lambda r: (r[0], r[3], r[4]))
    win = np.asarray(win); win_sess = np.asarray(win_sess, np.int64)
    sess = np.searchsorted(opens, t, side="right") - 1
    bk = np.asarray(blk, float).reshape(-1, 7)
    return dict(t=t, c=c, sess=sess, opens=opens, closes=closes, win=win, win_sess=win_sess, burst=burst,
                ba=bk[:, 0].copy(), bb=bk[:, 1].copy(), bs=bk[:, 2].astype(np.int64), bkind=bk[:, 3].astype(np.int64),
                bty=bk[:, 4].astype(np.int64), blo=bk[:, 5].copy(), bn=bk[:, 6].astype(np.int64))


def regions(dat, complete):
    """Observed region of every type as sorted disjoint intervals (rwa, rwb, rptr): the whole windows for
    the complete data, the logged time (windows minus outages) for the logged errors alone."""
    if complete:
        a, b = dat["opens"], dat["closes"]
    else:
        a, b = dat["win"][:, 0], dat["win"][:, 1]
    rwa = np.concatenate([a] * D); rwb = np.concatenate([b] * D)
    rptr = np.arange(D + 1, dtype=np.int64) * len(a)
    return rwa, rwb, rptr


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
    """Event-independent arrays: nights, observed regions, exposure per level step."""
    def __init__(self, dat, complete):
        self.opens, self.closes = dat["opens"], dat["closes"]
        S = len(self.opens); L = dat["closes"][0] - dat["opens"][0]
        self.S, self.L = S, L
        self.nst = int(round(L / DT)); self.nsteps = S * self.nst
        self.rwa, self.rwb, self.rptr = regions(dat, complete)
        self.nreg = 1                                   # the three types share one observed region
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
    """Arrays of the EM for error times u (sorted) and types c."""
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
    """For every type-j error idx[q] and region i < nreg: the pieces of the region inside (t, t + 600],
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
    """M[i] = kernel mass of the type-j errors that falls in type i's observed region (one shared region:
    region 0 is listed and copied)."""
    M = np.zeros(D)
    for w in range(oi.shape[0]):
        M[oi[w]] += gcdf(ob[w], cc, gg) - gcdf(oa[w], cc, gg)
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
def level_posterior(c, binidx, step, e, phi, PH, nst, nsteps, Lq, w0, T, unif):
    """Forward-backward over the shared level path of every night on the log-level grid Lq, with
    transition matrix T per 30-s step and initial distribution w0 (PH[step]: the summed background
    exposure of the three types in the step at level 1). Returns each error's background responsibility r
    and zeta, the posterior mean level per step, the expected transition counts xi (summed over nights),
    the posterior of the first step (summed), the log-likelihood and one level path drawn from the
    posterior (forward filtering, backward sampling) with the uniforms `unif`."""
    N = c.shape[0]; Qn = Lq.shape[0]; S = nsteps // nst
    logem = np.zeros((nsteps, Qn))
    for n in range(N):
        ph = phi[c[n], binidx[n]]
        for q in range(Qn):
            logem[step[n], q] += np.log(Lq[q] * ph + e[n])
    post = np.zeros((nsteps, Qn)); EL = np.zeros(nsteps); path = np.zeros(nsteps)
    ch_xi = np.zeros((S, Qn, Qn)); ch_p0 = np.zeros((S, Qn)); ch_ll = np.zeros(S)
    for ch in prange(S):
        o = ch * nst
        em = np.zeros((nst, Qn)); al = np.zeros((nst, Qn)); be = np.zeros((nst, Qn))
        tmp = np.zeros(Qn); wgt = np.zeros(Qn)
        ll = 0.0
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
            al[0, q] = w0[q] * em[0, q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        ll += np.log(tot)
        for t in range(1, nst):
            for q2 in range(Qn):
                tmp[q2] = 0.0
            for q in range(Qn):
                a_ = al[t - 1, q]
                if a_ > 0.0:
                    for q2 in range(Qn):
                        tmp[q2] += a_ * T[q, q2]
            tot = 0.0
            for q2 in range(Qn):
                al[t, q2] = tmp[q2] * em[t, q2]; tot += al[t, q2]
            for q2 in range(Qn):
                al[t, q2] /= tot
            ll += np.log(tot)
        # backward sampling of one path
        u0 = unif[o + nst - 1]; acc = 0.0; qs = Qn - 1
        for q in range(Qn):
            acc += al[nst - 1, q]
            if acc >= u0:
                qs = q
                break
        path[o + nst - 1] = Lq[qs]
        for t in range(nst - 2, -1, -1):
            tot = 0.0
            for q in range(Qn):
                wgt[q] = al[t, q] * T[q, qs]; tot += wgt[q]
            u0 = unif[o + t] * tot; acc = 0.0; qn = Qn - 1
            for q in range(Qn):
                acc += wgt[q]
                if acc >= u0:
                    qn = q
                    break
            qs = qn
            path[o + t] = Lq[qs]
        # backward recursion and expected transitions
        for q in range(Qn):
            be[nst - 1, q] = 1.0
        for t in range(nst - 2, -1, -1):
            for q2 in range(Qn):
                tmp[q2] = em[t + 1, q2] * be[t + 1, q2]
            tot = 0.0; z = 0.0
            for q in range(Qn):
                v = 0.0
                for q2 in range(Qn):
                    v += T[q, q2] * tmp[q2]
                be[t, q] = v; tot += v
                z += al[t, q] * v
            for q in range(Qn):
                a_ = al[t, q]
                if a_ > 0.0:
                    f = a_ / z
                    for q2 in range(Qn):
                        ch_xi[ch, q, q2] += f * T[q, q2] * tmp[q2]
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
            ch_p0[ch, q] = post[o, q]
        ch_ll[ch] = ll
    zeta = np.zeros(N); r = np.zeros(N)
    for n in prange(N):
        ph = phi[c[n], binidx[n]]; s = step[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += post[s, q] / den; eta += post[s, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    return r, zeta, EL, ch_xi.sum(axis=0), ch_p0.sum(axis=0), ch_ll.sum(), path


def _local_kernel(logL, a, sl):
    """Discretised AR(1) step of the log level on the grid: row q is N(a * logL[q], sl^2), normalised."""
    d = logL[None, :] - a * logL[:, None]
    K = np.exp(-0.5 * (d / sl) ** 2)
    return K / K.sum(axis=1, keepdims=True)


class LevelHMM:
    """The reference's model of the shared level, chosen to contain every usual form of a persistent random
    level: a Markov chain on a 61-point log-level grid in which, in each 30-s step, the level either jumps
    (probability p) to a fresh draw from a FREE distribution w over the grid, or moves locally by a
    discretised AR(1) step log L' = a log L + N(0, sl^2). Pure regime switching (a = 1, sl -> 0, any jump
    distribution, including a few discrete values), a continuous log-Gaussian diffusion (p = 0) and mixtures
    of the two are all members; p, a, sl and w (also the distribution at the window start) are estimated
    by EM from the expected transitions. fixed_p freezes p and removes the local moves (fixed_p ~ 0: one
    level per night; used only by a negative control)."""
    def __init__(self, fixed_p=None):
        self.fixed_p = fixed_p
        self.logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); self.Lq = np.exp(self.logL)
        w = np.exp(-0.5 * (self.logL / 0.4) ** 2); self.w = w / w.sum()
        # start: one jump per 10 minutes, slow local drift; all re-estimated in every M-step
        self.p = 1.0 - np.exp(-DT / 600.0) if fixed_p is None else fixed_p
        self.a, self.sl = 0.995, 0.15
        self.dl = self.logL[1] - self.logL[0]

    def transition(self):
        K = np.eye(Q) if self.fixed_p is not None else _local_kernel(self.logL, self.a, self.sl)
        return (1.0 - self.p) * K + self.p * self.w[None, :]

    def posterior(self, c, binidx, step, e, phi, PH, st, rng):
        T = self.transition()
        unif = rng.uniform(size=st.nsteps)
        r, zeta, EL, xi, p0, ll, path = level_posterior(
            c, binidx, step, e, phi, PH, st.nst, st.nsteps, self.Lq, self.w, T, unif)
        # M-step of the level model: split every expected transition into "jump" and "local move"
        J = xi * (self.p * self.w[None, :] / np.maximum(T, 1e-300))
        w = J.sum(axis=0) + p0
        # light smoothing over neighbouring grid points (the grid is finer than the data can resolve)
        w = np.convolve(np.pad(w, 2, mode="edge"), np.array([0.05, 0.2, 0.5, 0.2, 0.05]), mode="valid")
        w = np.maximum(w, 1e-8 * w.max()); self.w = w / w.sum()
        if self.fixed_p is None:
            self.p = float(np.clip(J.sum() / max(xi.sum(), 1e-12), 1e-5, 0.5))
            Lc = np.maximum(xi - J, 0.0)
            logL = self.logL

            def obj(x):
                return -float(np.sum(Lc * np.log(np.maximum(_local_kernel(logL, x[0], np.exp(x[1])), 1e-300))))
            res = minimize(obj, np.array([self.a, np.log(self.sl)]), method="L-BFGS-B",
                           bounds=[(0.8, 1.0), (np.log(0.3 * self.dl), np.log(1.0))], options={"maxiter": 30})
            self.a, self.sl = float(res.x[0]), float(np.exp(res.x[1]))
        return r, zeta, EL, path, ll

    def describe(self):
        m = np.sum(self.w * self.logL); sd = np.sqrt(np.sum(self.w * (self.logL - m) ** 2))
        return f"p={self.p:.4f} a={self.a:.3f} sl={self.sl:.3f} w_logsd={sd:.2f}"


# ----------------------------------------------------------------------------- latent unlogged errors
@njit(cache=False)
def _bgv(x, i, s, opens, Lpath, phi, nst, Lsh):
    tau = x - opens[s]
    b = min(max(int(tau / Lsh * KB), 0), KB - 1)
    st = s * nst + min(max(int(tau / DT), 0), nst - 1)
    return Lpath[st] * phi[i, b]


@njit(cache=False)
def _exc_all(x, kex, tr, cr, ba, bb, imp, impc, nimp, A, gc, gg, out):
    """out[i] = excitation of type i at time x from every error strictly before x (within 600 s), logged
    or imputed, leaving out the imputed content of block kex."""
    out[0] = 0.0; out[1] = 0.0; out[2] = 0.0
    lo = np.searchsorted(tr, x - L_CUT)
    hi = np.searchsorted(tr, x)
    for l in range(lo, hi):
        d = x - tr[l]
        if d > 0.0 and d <= L_CUT:
            w = gdens(d, gc, gg); j = cr[l]
            out[0] += A[0, j] * w; out[1] += A[1, j] * w; out[2] += A[2, j] * w
    k0 = np.searchsorted(bb, x - L_CUT, side="right")
    k1 = np.searchsorted(ba, x)
    for k in range(k0, k1):
        if k == kex:
            continue
        for m in range(nimp[k]):
            d = x - imp[k, m]
            if d > 0.0 and d <= L_CUT:
                w = gdens(d, gc, gg); j = impc[k, m]
                out[0] += A[0, j] * w; out[1] += A[1, j] * w; out[2] += A[2, j] * w


@njit(cache=False)
def _contrib(x, i, pts, ptc, n, A, gc, gg):
    """Excitation of type i at x from the points pts[:n] (types ptc)."""
    v = 0.0
    for m in range(n):
        d = x - pts[m]
        if d > 0.0 and d <= L_CUT:
            v += A[i, ptc[m]] * gdens(d, gc, gg)
    return v


@njit(cache=False)
def _kern(d, gc, gg):
    if d > 0.0 and d <= L_CUT:
        return gdens(d, gc, gg)
    return 0.0


@njit(cache=False, parallel=True)
def gibbs_blocks(tr, cr, sr, ba, bb, bs, bkind, bty, blo, imp, impc, nimp, A, gc, gg, phi, Lpath, opens, closes, nst,
                 Lsh, seed, move_cells):
    """One sweep over the imputation blocks of every night.

    Kind 0 (a piece [ba[k], bb[k]) of an outage): its errors of every type are unrecorded and their number is
    unknown. Proposal: a fresh draw of the block's content from the intensities lambda_i(t) given every other
    error (Ogata thinning; independence proposal). The proposal density is exactly the factor of the
    complete-data likelihood that belongs to the block's own errors, so the acceptance ratio is the ratio of
    the rest: the log-intensities of every error after the block, minus the compensator of the excitation of
    the new (plus that of the old) points beyond the block: for a point u of type j,
        sum_i A[i, j] * (G(close - u) - G(b - u)),  G the kernel's CDF.

    Kind 1 (a suppressed cell: type i = bty[k], interval [ba[k], bb[k])): it holds exactly nimp[k] errors of
    type i, all in [blo[k], bb[k]) where blo[k] is the time of the last logged type-i error of the interval
    (the burst-th): the rate limiter logs the first `burst` errors of the interval, so any configuration with
    that many points after the burst-th logged one reproduces the observed record, and the posterior of the
    positions is the complete-data likelihood restricted to that set. Each point is moved in turn by an
    independence Metropolis-Hastings step whose proposal q is piecewise constant on NG cells of [blo, bb),
    proportional to lambda_i at the cell midpoints without the cell's own points. Log acceptance ratio for a
    move s -> s':
        log lambda_i(s') - log lambda_i(s)           (intensities without the moved point itself)
        + sum over every later error e of log(lambda(e) with s' / lambda(e) with s)
        - sum_l A[l, i] * (G(close - s') - G(close - s))
        + log q(s) - log q(s').
    move_cells = False keeps the cells' points where they are (control "uniform")."""
    N = tr.shape[0]
    colsum = np.zeros(D)
    for j in range(D):
        colsum[j] = A[:, j].sum()
    S = opens.shape[0]
    kb = np.searchsorted(bs, np.arange(S + 1))
    lb = np.searchsorted(sr, np.arange(S + 1))
    accs = np.zeros(S); trys = np.zeros(S)
    # cached excitation of every logged and imputed error (from all earlier errors); a move then only adds
    # or removes the moved points' own contribution, and the cache is updated when a move is accepted
    e_rec = np.zeros(N); e_imp = np.zeros(imp.shape)
    # windows are 16 h apart, far beyond the 600-s kernel support: their blocks never interact, so the
    # nights are swept in parallel, each with its own seed (deterministic whatever the thread schedule)
    for sh in prange(S):
        np.random.seed(seed + 7919 * sh)
        newp = np.zeros(CAP); newc = np.zeros(CAP, np.int64)
        ex = np.zeros(D); ex2 = np.zeros(D); bgm = np.zeros(D); lam = np.zeros(D)
        wg = np.zeros((NG, D)); cw = np.zeros(NG * D)
        nacc = 0; ntry = 0
        close = closes[sh]; o = opens[sh]
        for l in range(lb[sh], lb[sh + 1]):
            _exc_all(tr[l], -1, tr, cr, ba, bb, imp, impc, nimp, A, gc, gg, ex)
            e_rec[l] = ex[cr[l]]
        for k in range(kb[sh], kb[sh + 1]):
            for m in range(nimp[k]):
                _exc_all(imp[k, m], -1, tr, cr, ba, bb, imp, impc, nimp, A, gc, gg, ex)
                e_imp[k, m] = ex[impc[k, m]]
        for k in range(kb[sh], kb[sh + 1]):
            a = ba[k]; b = bb[k]
            if bkind[k] == 1:
                if move_cells == 0:
                    continue
                lo = blo[k]; n = nimp[k]
                h = (b - lo) / NG
                if n == 0 or h <= 1e-6:
                    continue
                tot = 0.0
                for g in range(NG):
                    xm = lo + (g + 0.5) * h
                    _exc_all(xm, k, tr, cr, ba, bb, imp, impc, nimp, A, gc, gg, ex)
                    for i in range(D):
                        wg[g, i] = max(_bgv(xm, i, sh, opens, Lpath, phi, nst, Lsh) + ex[i], 1e-300)
                        tot += wg[g, i]
                        cw[g * D + i] = tot
                for m in range(n):
                    s0 = imp[k, m]; i0 = impc[k, m]
                    g0 = min(max(int((s0 - lo) / h), 0), NG - 1)
                    if move_cells == 1:
                        uu = np.random.random() * tot
                        q1 = min(np.searchsorted(cw, uu), NG * D - 1)
                        g1 = q1 // D; i1 = q1 - g1 * D
                        s1 = lo + (g1 + np.random.random()) * h
                        if s1 >= b:
                            s1 = b - 1e-7
                    else:
                        # types only (control "type_only"): the time stays, the type is drawn from its grid cell
                        g1 = g0; s1 = s0
                        tt = 0.0
                        for i in range(D):
                            tt += wg[g0, i]
                        uu = np.random.random() * tt; i1 = 0; acc = wg[g0, 0]
                        while i1 < D - 1 and uu >= acc:
                            i1 += 1
                            acc += wg[g0, i1]
                    ntry += 1
                    dl = np.log(wg[g0, i0]) - np.log(wg[g1, i1])
                    _exc_all(s1, -1, tr, cr, ba, bb, imp, impc, nimp, A, gc, gg, ex)
                    e1 = ex[i1] - A[i1, i0] * _kern(s1 - s0, gc, gg)
                    lam1 = _bgv(s1, i1, sh, opens, Lpath, phi, nst, Lsh) + e1
                    lam0 = _bgv(s0, i0, sh, opens, Lpath, phi, nst, Lsh) + e_imp[k, m]
                    dl += np.log(max(lam1, 1e-300)) - np.log(max(lam0, 1e-300))
                    dl -= colsum[i1] * gcdf(close - s1, gc, gg) - colsum[i0] * gcdf(close - s0, gc, gg)
                    t0 = min(s0, s1)
                    l0 = np.searchsorted(tr, t0, side="right"); l1 = np.searchsorted(tr, t0 + L_CUT, side="right")
                    for l in range(l0, l1):
                        ty = cr[l]; xt = tr[l]
                        dd = A[ty, i1] * _kern(xt - s1, gc, gg) - A[ty, i0] * _kern(xt - s0, gc, gg)
                        if dd != 0.0:
                            lm = _bgv(xt, ty, sh, opens, Lpath, phi, nst, Lsh) + e_rec[l]
                            dl += np.log(max(lm + dd, 1e-300)) - np.log(max(lm, 1e-300))
                    k2a = np.searchsorted(bb, t0, side="right"); k2b = np.searchsorted(ba, t0 + L_CUT)
                    for k2 in range(k2a, k2b):
                        for m2 in range(nimp[k2]):
                            if k2 == k and m2 == m:
                                continue
                            ty = impc[k2, m2]; xt = imp[k2, m2]
                            dd = A[ty, i1] * _kern(xt - s1, gc, gg) - A[ty, i0] * _kern(xt - s0, gc, gg)
                            if dd != 0.0:
                                lm = _bgv(xt, ty, sh, opens, Lpath, phi, nst, Lsh) + e_imp[k2, m2]
                                dl += np.log(max(lm + dd, 1e-300)) - np.log(max(lm, 1e-300))
                    if np.log(max(np.random.random(), 1e-300)) < dl:
                        nacc += 1
                        for l in range(l0, l1):
                            ty = cr[l]; xt = tr[l]
                            e_rec[l] += A[ty, i1] * _kern(xt - s1, gc, gg) - A[ty, i0] * _kern(xt - s0, gc, gg)
                        for k2 in range(k2a, k2b):
                            for m2 in range(nimp[k2]):
                                if k2 == k and m2 == m:
                                    continue
                                ty = impc[k2, m2]; xt = imp[k2, m2]
                                e_imp[k2, m2] += A[ty, i1] * _kern(xt - s1, gc, gg) - A[ty, i0] * _kern(xt - s0, gc, gg)
                        imp[k, m] = s1; impc[k, m] = i1
                        e_imp[k, m] = e1
                continue
            # ---- kind 0: an outage piece, every type unrecorded, unknown number
            # upper bound of the background inside the block (piecewise constant on the 30-s grid)
            for i in range(D):
                bgm[i] = 0.0
            x = a
            while x < b:
                for i in range(D):
                    bgm[i] = max(bgm[i], _bgv(x + 1e-7, i, sh, opens, Lpath, phi, nst, Lsh))
                x = o + (np.floor((x - o) / DT) + 1.0) * DT
            # logged errors inside the block (none during an outage; kept for generality): jump times
            l0 = np.searchsorted(tr, a); l1 = np.searchsorted(tr, b)
            # proposal by thinning (the excitation only decreases between jumps)
            nn = 0; x = a; io = l0; ok = True; steps = 0
            while True:
                xe = x + 1e-9
                _exc_all(xe, k, tr, cr, ba, bb, imp, impc, nimp, A, gc, gg, ex)
                B = 0.0
                for i in range(D):
                    B += bgm[i] + ex[i] + _contrib(xe, i, newp, newc, nn, A, gc, gg)
                steps += 1
                if not (B >= 0.0 and B < 1e12) or steps > 20000:
                    ok = False                              # degenerate intensity: keep the old content
                    break
                if B <= 0.0:
                    xp = b
                else:
                    xp = x + np.random.exponential(1.0 / B)
                while io < l1 and tr[io] <= x:
                    io += 1
                if io < l1 and tr[io] < xp:
                    x = tr[io]
                    continue
                if xp >= b:
                    break
                _exc_all(xp, k, tr, cr, ba, bb, imp, impc, nimp, A, gc, gg, ex2)
                tot = 0.0
                for i in range(D):
                    lam[i] = (_bgv(xp, i, sh, opens, Lpath, phi, nst, Lsh) + ex2[i]
                              + _contrib(xp, i, newp, newc, nn, A, gc, gg))
                    tot += lam[i]
                uu = np.random.random() * B
                if uu < tot:
                    if nn >= CAP:
                        ok = False
                        break
                    ty = 0
                    acc = lam[0]
                    while ty < D - 1 and uu >= acc:
                        ty += 1
                        acc += lam[ty]
                    newp[nn] = xp; newc[nn] = ty; nn += 1
                x = xp
            u = np.random.random()
            if not ok:
                continue
            no_ = nimp[k]
            if nn == 0 and no_ == 0:
                continue
            ntry += 1
            dl = 0.0
            # logged errors inside the block and after it (any type)
            h1 = np.searchsorted(tr, b + L_CUT, side="right")
            for l in range(l0, h1):
                i = cr[l]; xt = tr[l]
                co = _contrib(xt, i, imp[k], impc[k], no_, A, gc, gg); cn = _contrib(xt, i, newp, newc, nn, A, gc, gg)
                if co == 0.0 and cn == 0.0:
                    continue
                base = _bgv(xt, i, sh, opens, Lpath, phi, nst, Lsh) + e_rec[l] - co
                dl += np.log(max(base + cn, 1e-300)) - np.log(max(base + co, 1e-300))
            # imputed errors of the later blocks (outage pieces and suppressed cells after this block)
            k2e = np.searchsorted(ba, b + L_CUT)
            for k2 in range(k + 1, k2e):
                for m in range(nimp[k2]):
                    i = impc[k2, m]; xt = imp[k2, m]
                    co = _contrib(xt, i, imp[k], impc[k], no_, A, gc, gg); cn = _contrib(xt, i, newp, newc, nn, A, gc, gg)
                    if co == 0.0 and cn == 0.0:
                        continue
                    base = _bgv(xt, i, sh, opens, Lpath, phi, nst, Lsh) + e_imp[k2, m] - co
                    dl += np.log(max(base + cn, 1e-300)) - np.log(max(base + co, 1e-300))
            # compensator of the points' excitation beyond the block (inside it, it is part of the proposal)
            for m in range(nn):
                j = newc[m]; pt = newp[m]
                dl -= colsum[j] * (gcdf(close - pt, gc, gg) - gcdf(b - pt, gc, gg))
            for m in range(no_):
                j = impc[k, m]; pt = imp[k, m]
                dl += colsum[j] * (gcdf(close - pt, gc, gg) - gcdf(b - pt, gc, gg))
            if np.log(max(u, 1e-300)) < dl:
                nacc += 1
                # update the cached excitation of every error the block's content reaches
                for l in range(l0, h1):
                    i = cr[l]; xt = tr[l]
                    e_rec[l] += _contrib(xt, i, newp, newc, nn, A, gc, gg) - _contrib(xt, i, imp[k], impc[k], no_, A, gc, gg)
                for k2 in range(k + 1, k2e):
                    for m in range(nimp[k2]):
                        i = impc[k2, m]; xt = imp[k2, m]
                        e_imp[k2, m] += (_contrib(xt, i, newp, newc, nn, A, gc, gg)
                                         - _contrib(xt, i, imp[k], impc[k], no_, A, gc, gg))
                for m in range(nn):
                    imp[k, m] = newp[m]; impc[k, m] = newc[m]
                nimp[k] = nn
                for m in range(nn):
                    _exc_all(newp[m], k, tr, cr, ba, bb, imp, impc, nimp, A, gc, gg, ex)
                    e_imp[k, m] = ex[newc[m]] + _contrib(newp[m], newc[m], newp, newc, nn, A, gc, gg)
        accs[sh] = nacc; trys[sh] = ntry
    return accs.sum() / max(trys.sum(), 1.0)


def complete_data(dat, imp, impc, nimp):
    """Logged plus imputed errors, sorted, with a logged flag."""
    tr, cr = dat["t"], dat["c"]
    mask = np.arange(imp.shape[1])[None, :] < nimp[:, None]
    ti = imp[mask]; ci = impc[mask]
    t = np.concatenate([tr, ti]); c = np.concatenate([cr, ci]).astype(np.int64)
    isrec = np.concatenate([np.ones(len(tr), bool), np.zeros(len(ti), bool)])
    order = np.lexsort((c, t))
    return t[order], c[order], isrec[order]


# ----------------------------------------------------------------------------- stochastic EM
def em_update(t, c, st, A, cpar, gpar, phi, level, rng, fit_kernel=True):
    """One EM update on the errors (t, c) observed over st's regions: E-step over the parents and the level
    path, M-step of the profile, the kernel parameters and the branching matrix. Returns the new
    parameters, each error's background responsibility r and a level path drawn from the posterior."""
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
        # one delay density for every pair of types: all pairs inform (c, gamma)
        res = minimize(kernel_obj_shared, np.array([np.log(cpar[0]), np.log(gpar[0])]),
                       args=(hist, lagmeans, T, offs), method="L-BFGS-B",
                       bounds=[(np.log(3.0), np.log(30.0)), (np.log(0.4), np.log(0.9))], options={"maxiter": 50})
        cpar[:], gpar[:] = np.exp(res.x)
    M = np.zeros((D, D))
    for j in range(D):
        M[:, j] = masses_off(*offs[j], cpar[j], gpar[j])
    A = T / np.maximum(M, 1e-12)
    return A, cpar, gpar, phi, r, path, ll


def estimate(data_dir, seed=20261020, warm=WARM, pre=PRE, burn=BURN, avg=AVG, lost="impute", level=None, verbose=False,
             inner=INNER):
    """lost: how the suppressed errors are treated. "impute" (the reference) draws their positions from their
    full conditional (exactly `count` per suppressed cell, after the cell's last logged error). The other
    settings are used only by the verifier's negative controls, which reuse this code to isolate one crux:
    "ignore" fits the logged errors as if they were all the errors (outages removed from the observed time,
    suppression counts unused); "uniform" puts each cell's suppressed errors at independent uniform positions
    between the cell's last logged error and the end of its interval and keeps them there (the outage
    errors are still imputed as in the reference). level: the model of the shared level (default LevelHMM())."""
    dat = load(data_dir)
    st_log = Static(dat, complete=False)
    level = level or LevelHMM()
    rng = np.random.default_rng(seed)
    tr, cr = dat["t"], dat["c"]
    n_rec = np.bincount(cr, minlength=D).astype(float)
    n_sup = dat["bn"][dat["bkind"] == 1].sum() * n_rec / n_rec.sum()
    A = np.full((D, D), 0.05); cpar = np.full(D, 8.0); gpar = np.full(D, 0.6)
    phi = np.repeat((0.5 * n_rec / st_log.expo.sum(axis=1))[:, None], KB, 1)
    t_start = time.time()
    nwarm = warm + (burn + avg if lost == "ignore" else 0)
    accR = np.zeros(D); accA = np.zeros((D, D)); nacc = 0
    for it in range(nwarm):
        A, cpar, gpar, phi, r, path, ll = em_update(tr, cr, st_log, A, cpar, gpar, phi, level, rng)
        if it >= warm:
            accA += A; accR += np.bincount(cr, weights=r, minlength=D); nacc += 1
        if verbose:
            print("warm", it, round(ll, 2), np.round(A, 3).tolist(), round(cpar[0], 2), round(gpar[0], 2), level.describe(),
                  round(time.time() - t_start), flush=True)
    if lost == "ignore":
        A = accA / nacc
        f = 1.0 - accR / nacc / np.maximum(n_rec, 1.0)
        A = np.where(A < 1e-4, 0.0, A)
        return {"branching_matrix": A.round(6).tolist(), "endogenous_fraction": np.clip(f, 0, 1).round(6).tolist()}
    # complete data over the whole windows. Start: every suppressed cell's errors at uniform positions after
    # its last logged error, the outage pieces empty; the background of all errors is the logged background
    # scaled by (logged + suppressed) / logged
    st = Static(dat, complete=True)
    phi = phi * ((n_rec + n_sup) / np.maximum(n_rec, 1.0))[:, None]
    nb = len(dat["ba"])
    cap = CAP
    imp = np.zeros((nb, cap)); impc = np.zeros((nb, cap), np.int64); nimp = np.zeros(nb, np.int64)
    share = n_rec / n_rec.sum()
    for k in np.flatnonzero(dat["bkind"] == 1):
        n = int(dat["bn"][k])
        imp[k, :n] = np.sort(rng.uniform(dat["blo"][k], dat["bb"][k], n))
        if lost == "uniform_global":
            pr = share
        else:
            # types in proportion to the logged errors of the same interval (the first `burst` of it)
            l0, l1 = np.searchsorted(tr, dat["ba"][k]), np.searchsorted(tr, dat["bb"][k])
            pr = np.bincount(cr[l0:l1], minlength=D).astype(float) + 1e-9
            pr = pr / pr.sum()
        impc[k, :n] = rng.choice(D, size=n, p=pr); nimp[k] = n
    ar = 1.0
    move_cells = {"impute": 1, "type_only": 2}.get(lost, 0)
    args = (dat["sess"], dat["ba"], dat["bb"], dat["bs"], dat["bkind"], dat["bty"], dat["blo"])

    def sweep(path):
        return gibbs_blocks(tr, cr, *args, imp, impc, nimp, A, float(cpar[0]), float(gpar[0]), phi, path,
                            st.opens, st.closes, st.nst, st.L, int(rng.integers(1, 2**31 - 1)), move_cells)

    def n_imputed():
        return np.bincount(impc[np.arange(cap)[None, :] < nimp[:, None]], minlength=D).tolist()

    for it in range(pre):
        # imputation at the start values: the complete data is filled in before the parameters move
        t, c, isrec = complete_data(dat, imp, impc, nimp)
        P = prep(t, c, st)
        e = excite(c, P["kptr"], P["pl"], P["lag"], A, cpar, gpar)
        PH = (phi[:, st.sbin] * st.expo).sum(axis=0)
        _, _, _, path, _ = level.posterior(c, P["binidx"], P["step"], e, phi, PH, st, rng)
        ar = sweep(path)
        if verbose:
            print("pre", it, round(ar, 3), n_imputed(), flush=True)
    for it in range(burn + avg):
        t, c, isrec = complete_data(dat, imp, impc, nimp)
        for _ in range(inner if it < burn else 1):
            A, cpar, gpar, phi, r, path, ll = em_update(t, c, st, A, cpar, gpar, phi, level, rng)
        if it >= burn:
            accA += A; accR += np.bincount(c[isrec], weights=r[isrec], minlength=D); nacc += 1
        if it < burn + avg - 1:
            ar = sweep(path)
        if verbose:
            print(it, round(ll, 2), np.round(A, 3).tolist(), round(cpar[0], 2), round(gpar[0], 2), level.describe(),
                  round(ar, 3), n_imputed(), round(time.time() - t_start), flush=True)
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
