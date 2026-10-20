"""Reference estimator: multivariate Hawkes EM with
  * the stated kernel family: A[i, j] * g_j(s), g_j a truncated Lomax (power law) on [0, 600] s with
    unknown (c_j, gamma_j) inside the stated ranges (3 <= c_j <= 30 s, 0.4 <= gamma_j <= 0.9);
  * a doubly stochastic background mu_i(t) = L(t) * profile_i(time of day): a per-type daily profile
    shared by all sessions (piecewise constant, 15-min bins) times ONE market-activity LEVEL L(t) shared
    by the three types, modelled as a hidden Markov jump process (redrawn at every session start and at
    the times of a Poisson process, each time from one lognormal distribution; switching rate and log-sd
    estimated). The level path of every session is integrated out by a forward-backward recursion
    on a 30-s grid and a 61-point log grid, with the events of all three types in one chain;
  * LATENT POLLED TIMES: an order-gateway alert (type 1) or market-data feed alert (type 2) is stamped
    with the first poll of the monitoring agent after it, so its true time is a latent variable on the
    interval between that poll and the previous poll (polls.csv; gaps of 15-75 s). Taking the poll time
    (or the middle of the interval) as exact turns same-interval alerts into instantaneous excitation
    and shifts every polled alert relative to the exactly timed engine breaches; drawing the time
    uniformly in the interval (ignoring the other events) loses their order relative to the breaches
    and to each other;
  * LATENT TYPES: a polled alert whose code was lost (type -1) is a gateway or a feed alert; both lose
    their code with the same probability, so the code loss is ignorable and the true type is a latent
    variable whose full conditional is proportional to the type's intensity at the alert and to the
    likelihood of the later alerts it may have triggered. Dropping these alerts thins rows 1-2 and
    removes parents; assigning them once at random mixes the rows and columns of types 1 and 2;
  * times and types are imputed together from their full conditional distribution by Metropolis-within-
    Gibbs moves (proposals: a uniform time on the interval with the type kept, alternating for an unmapped
    alert with a flip to the other type with the time kept; target = the Hawkes likelihood given every other event, the parameters and a level
    path drawn by forward-filtering backward-sampling), alternated with EM updates (stochastic EM); the
    final estimate averages the last AVG iterations;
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
POLLED = (1, 2)                 # types stamped with the next poll of the monitoring agent (polls.csv)
UNMAPPED = -1                   # label of a polled alert whose code was lost: type 1 or 2, latent
LAG_EDGES = np.concatenate([[0.0], np.logspace(np.log10(0.005), np.log10(L_CUT), 300)])
NB = len(LAG_EDGES) - 1
NCHUNK = 64
FILES = {"events": "alerts.csv", "type": "type", "sessions": "sessions.csv", "outages": "outages.csv", "polls": "polls.csv"}
WARM, BURN, AVG = 30, 30, 40     # plain EM iterations, stochastic-EM burn-in, averaged iterations
MH_STEPS = 2


# ----------------------------------------------------------------------------- data
def load(data_dir):
    ev = pd.read_csv(f"{data_dir}/{FILES['events']}")
    ses = pd.read_csv(f"{data_dir}/{FILES['sessions']}")
    out = pd.read_csv(f"{data_dir}/{FILES['outages']}")
    t = ev["time"].to_numpy(float)
    c = ev[FILES["type"]].to_numpy(np.int64)
    opens = ses.iloc[:, 1].to_numpy(float); closes = ses.iloc[:, 2].to_numpy(float)
    outs = sorted(tuple(o) for o in out[["start", "end"]].to_numpy(float))
    # latent interval [lo, hi) of every event: the gap between its poll and the previous poll for the
    # polled types (mapped or not), a zero-width interval at the recorded time for the exact type
    p = np.sort(pd.read_csv(f"{data_dir}/{FILES['polls']}")["time"].to_numpy(float))
    lo = t.copy(); hi = t.copy()
    sel = c != 0
    k = np.searchsorted(p, t[sel], side="left")
    lo[sel] = p[np.maximum(k - 1, 0)]
    win, win_sess = [], []
    for s, (a, b) in enumerate(zip(opens, closes)):
        cur = a
        for oa, ob in (o for o in outs if o[1] > a and o[0] < b):
            if oa > cur:
                win.append((cur, oa)); win_sess.append(s)
            cur = max(cur, ob)
        if cur < b:
            win.append((cur, b)); win_sess.append(s)
    return t, c, opens, closes, np.asarray(win), np.asarray(win_sess, np.int64), lo, hi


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


def prep(u, c, st):
    """Arrays of the EM for event times u (sorted) and types c."""
    sess = np.searchsorted(st.opens, u, side="right") - 1
    tau = u - st.opens[sess]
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
def level_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lq, lw, p, unif):
    """392739's forward-backward over the shared level path of every session, plus one level path
    drawn from the posterior (forward filtering, backward sampling) with the uniforms `unif`."""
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
    post = np.zeros((nsteps, Qn)); EL = np.zeros(nsteps); path = np.zeros(nsteps)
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


# ----------------------------------------------------------------------------- latent times
@njit(cache=False)
def _bg(x, typ, s, opens, Lpath, phi, nst, L):
    tau = x - opens[s]
    b = min(int(tau / L * K), K - 1)
    st = s * nst + min(int(tau / DT), nst - 1)
    return Lpath[st] * phi[typ, b]


@njit(cache=False)
def _mass_after(x, s, win, win_sess, cc, gg):
    v = 0.0
    for w in range(win.shape[0]):
        if win_sess[w] != s or win[w, 1] <= x:
            continue
        v += gcdf(win[w, 1] - x, cc, gg) - gcdf(max(win[w, 0], x) - x, cc, gg)
    return v


@njit(cache=False)
def gibbs_sweep(ts, cur, c, sess, islat, unk, lo_k, wd_k, marg, opens, win, win_sess, A, cpar, gpar, phi, Lpath,
                nst, L, unif, nsteps_mh, flip, move_t):
    """Metropolis-within-Gibbs over the latent times of the polled events and the latent types of the
    unmapped ones. ts: times at the start of the sweep (sorted, used only for neighbour search; no
    event moves by more than marg); cur: current times and c: current types (updated in place).
    Proposals: a time move, uniform on the event's poll interval [lo_k, lo_k + wd_k) with the type kept
    (if move_t), and, if flip and the event is unmapped, alternating with it a type move to the other
    polled type with the time kept (both symmetric; separate moves mix far better than a joint
    time-and-type proposal, whose type changes are rarely accepted); target: the full conditional of
    the Hawkes likelihood given the other events, the parameters and the drawn level path (the code
    loss has the same probability for both types, so it cancels)."""
    N = ts.shape[0]
    # current excitation of every event
    e = np.zeros(N)
    for n in range(N):
        lo = np.searchsorted(ts, cur[n] - L_CUT - marg)
        hi = np.searchsorted(ts, cur[n] + marg)
        v = 0.0
        for l in range(lo, min(hi + 1, N)):
            if l == n or sess[l] != sess[n]:
                continue
            d = cur[n] - cur[l]
            if d > 0.0 and d <= L_CUT:
                v += A[c[n], c[l]] * gdens(d, cpar[c[l]], gpar[c[l]])
        e[n] = v
    colsum = np.zeros(D)
    for j in range(D):
        colsum[j] = A[:, j].sum()
    nacc = 0; ntry = 0; ui = 0
    for k in range(N):
        if not islat[k]:
            continue
        s = sess[k]
        nrep = 2 * nsteps_mh if (flip and unk[k]) else nsteps_mh
        for rep in range(nrep):
            x0 = cur[k]; ka = c[k]; kb = ka; x1 = x0
            if flip and unk[k] and rep % 2 == 1:
                kb = 3 - ka                                   # type flip 1 <-> 2, time kept
            elif move_t:
                x1 = lo_k[k] + wd_k[k] * unif[ui, 0]          # time move, type kept
            ua = unif[ui, 1]; ui += 1
            lo_t = min(x0, x1); hi_t = max(x0, x1)
            # own intensity at x0 and x1 (parents: every other event before it)
            lo = np.searchsorted(ts, lo_t - L_CUT - marg)
            hi = np.searchsorted(ts, hi_t + L_CUT + marg)
            e0 = 0.0; e1 = 0.0
            for l in range(lo, min(hi, N)):
                if l == k or sess[l] != s:
                    continue
                d0 = x0 - cur[l]; d1 = x1 - cur[l]
                j = c[l]
                if d0 > 0.0 and d0 <= L_CUT:
                    e0 += A[ka, j] * gdens(d0, cpar[j], gpar[j])
                if d1 > 0.0 and d1 <= L_CUT:
                    e1 += A[kb, j] * gdens(d1, cpar[j], gpar[j])
            bg0 = _bg(x0, ka, s, opens, Lpath, phi, nst, L)
            bg1 = _bg(x1, kb, s, opens, Lpath, phi, nst, L)
            dl = np.log(bg1 + e1) - np.log(bg0 + e0)
            # children: every other event after x0 or x1 within the kernel support
            for n in range(lo, min(hi, N)):
                if n == k or sess[n] != s:
                    continue
                d0 = cur[n] - x0; d1 = cur[n] - x1
                c0 = A[c[n], ka] * gdens(d0, cpar[ka], gpar[ka]) if (d0 > 0.0 and d0 <= L_CUT) else 0.0
                c1 = A[c[n], kb] * gdens(d1, cpar[kb], gpar[kb]) if (d1 > 0.0 and d1 <= L_CUT) else 0.0
                if c0 == 0.0 and c1 == 0.0:
                    continue
                base = _bg(cur[n], c[n], s, opens, Lpath, phi, nst, L) + e[n] - c0
                dl += np.log(max(base + c1, 1e-300)) - np.log(max(base + c0, 1e-300))
            dl -= (colsum[kb] * _mass_after(x1, s, win, win_sess, cpar[kb], gpar[kb])
                   - colsum[ka] * _mass_after(x0, s, win, win_sess, cpar[ka], gpar[ka]))
            ntry += 1
            if np.log(max(ua, 1e-300)) < dl:
                nacc += 1
                for n in range(lo, min(hi, N)):
                    if n == k or sess[n] != s:
                        continue
                    d0 = cur[n] - x0; d1 = cur[n] - x1
                    c0 = A[c[n], ka] * gdens(d0, cpar[ka], gpar[ka]) if (d0 > 0.0 and d0 <= L_CUT) else 0.0
                    c1 = A[c[n], kb] * gdens(d1, cpar[kb], gpar[kb]) if (d1 > 0.0 and d1 <= L_CUT) else 0.0
                    e[n] += c1 - c0
                e[k] = e1
                cur[k] = x1
                c[k] = kb
    return nacc / max(ntry, 1)


# ----------------------------------------------------------------------------- stochastic EM
def estimate(data_dir, seed=20261019, warm=WARM, burn=BURN, avg=AVG, times="impute", labels="impute", verbose=False):
    """times: how the polled alerts' latent times are treated; labels: how the unmapped alerts' latent
    types are treated. "impute" / "impute" (the reference) draws both from their full conditional. The
    other settings are used only by the verifier's negative controls, which reuse this code to isolate
    one crux. times: "jitter" one uniform draw on the interval, never revised; "poll" the recorded poll
    time; "mid" the middle of the interval; "redraw" a fresh uniform draw on the interval at every
    iteration (the uniform position averaged over, ignoring the other events). labels: "drop" the
    unmapped alerts are discarded; "drop_rescale" discarded, then rows 1 and 2 of the matrix divided by
    the share of polled alerts that kept their code; "fixed" each is given a type once, at random in
    the proportions of the mapped polled alerts, never revised."""
    t_rec, c0, opens, closes, win, win_sess, lo0, hi0 = load(data_dir)
    keep_q = 1.0
    if labels in ("drop", "drop_rescale"):
        npol = np.isin(c0, POLLED).sum()
        keep_q = npol / max(npol + (c0 == UNMAPPED).sum(), 1)
        sel = c0 != UNMAPPED
        t_rec, c0, lo0, hi0 = t_rec[sel], c0[sel], lo0[sel], hi0[sel]
    st = Static(opens, closes, win, win_sess)
    rng = np.random.default_rng(seed)
    unk0 = c0 == UNMAPPED
    n_map = np.bincount(c0[~unk0], minlength=D).astype(float)
    # initial type of every unmapped alert: drawn in the proportions of the mapped polled alerts
    p1 = n_map[1] / max(n_map[1] + n_map[2], 1.0)
    c0 = np.where(unk0, np.where(rng.uniform(0.0, 1.0, len(c0)) < p1, 1, 2), c0).astype(np.int64)
    islat0 = np.isin(c0, POLLED)
    wd0 = np.where(islat0, hi0 - lo0, 0.0)
    marg = float(wd0.max()) + 1.0
    frac = {"poll": np.ones(len(t_rec)), "mid": np.full(len(t_rec), 0.5)}.get(times)
    if frac is None:
        frac = rng.uniform(0.0, 1.0, len(t_rec))
    u0 = np.where(islat0, lo0 + wd0 * frac, t_rec)
    if times == "poll":
        u0 = t_rec.copy()
    order = np.argsort(u0, kind="stable")
    u, c, islat, unk, lo_k, wd_k = u0[order], c0[order], islat0[order], unk0[order], lo0[order], wd0[order]
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 8.0); gpar = np.full(D, 0.6)
    phi = np.repeat((0.5 * n / st.expo.sum())[:, None], K, 1)
    sigma = 0.4; p = 1.0 - np.exp(-DT / 600.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    ntrans = (st.nst - 1) * st.S
    accA = np.zeros((D, D)); accR = np.zeros(D); accN = np.zeros(D); nacc = 0
    total = warm + burn + avg
    flip = labels == "impute"
    for it in range(total):
        P = prep(u, c, st)
        e = excite(c, P["kptr"], P["pl"], P["lag"], A, cpar, gpar)
        lw = -0.5 * (logL / sigma) ** 2; lw -= np.log(np.sum(np.exp(lw)))
        unif = rng.uniform(size=(st.nsteps, 2))
        r, zeta, EL, jumps, ss2, ndraw, ll, path = level_posterior(
            c, P["binidx"], P["step"], e, phi, st.expo, st.sbin, st.nst, st.nsteps, Lq, lw, p, unif)
        T, hist, lagsum = pair_stats(c, P["kptr"], P["pl"], P["lag"], P["lagbin"], A, cpar, gpar, zeta)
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
        if it >= warm + burn:
            accA += A; accR += np.bincount(c, weights=r, minlength=D); accN += np.bincount(c, minlength=D); nacc += 1
        ar = 1.0
        if times == "redraw" and it < total - 1:
            cur = np.where(islat, lo_k + wd_k * rng.uniform(0.0, 1.0, len(u)), u)
            order = np.argsort(cur, kind="stable")
            u, c, islat, unk, lo_k, wd_k = cur[order], c[order], islat[order], unk[order], lo_k[order], wd_k[order]
        if warm - 1 <= it < total - 1 and (times == "impute" or flip):
            # impute the latent times and the unmapped alerts' types given the new parameters and a drawn
            # level path (the time controls keep their times and impute only the types)
            cur = u.copy()
            sess = np.searchsorted(st.opens, u, side="right") - 1
            nmh = int(islat.sum() + unk.sum()) * MH_STEPS
            ar = gibbs_sweep(u, cur, c, sess, islat, unk, lo_k, wd_k, marg, st.opens, st.win, st.win_sess, A, cpar,
                             gpar, phi, path, st.nst, st.L, rng.uniform(size=(nmh, 3)), MH_STEPS, flip, times == "impute")
            order = np.argsort(cur, kind="stable")
            u, c, islat, unk, lo_k, wd_k = cur[order], c[order], islat[order], unk[order], lo_k[order], wd_k[order]
        if verbose and it >= warm - 1:
            print(it, round(ll, 2), np.round(A, 3).tolist(), np.round(cpar, 2), np.round(gpar, 2), round(sigma, 3),
                  round(DT / p, 1), round(ar, 3), np.bincount(c[unk], minlength=D)[1:].tolist(), flush=True)
    A = accA / nacc
    f = 1.0 - accR / np.maximum(accN, 1.0)
    if labels == "drop_rescale":
        A[1:] /= keep_q
    A = np.where(A < 1e-4, 0.0, A)
    return {"branching_matrix": A.round(6).tolist(), "endogenous_fraction": np.clip(f, 0, 1).round(6).tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.output, "w") as fh:
        json.dump(estimate(args.data_dir), fh, indent=1)
