"""Switchable EM for the stated model (hidden Markov or log-AR(1) level by forward-backward; alpha-function filters with latency;
recorded time only) + presynaptic efficacy classes (time unit: ms).

Efficacy of a recorded spike l of neuron j = eff[class_l]; class from j's own recorded spikes in the
500 ms before l: none -> class 0 (efficacy 1, fixed); artifact overlapping that window -> ART (free);
otherwise (min(n, 4), age bin of the most recent spike) (free). --no-eff: every efficacy = 1.
"""
import argparse
import json
import os

import numba
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize

numba.set_num_threads(min(int(os.environ.get("NTHREADS", "2")), numba.config.NUMBA_NUM_THREADS))

D = 3
L_CUT = 100.0
REFR = 2.0                                       # absolute refractory period (ms), stated
RECOV = 5.0                                      # excitability back to 1 at 5 ms (linear from 2 ms), stated
DT = float(os.environ.get("DT", "50"))
K = 24
Q = int(os.environ.get("QGRID", "41"))
LOG_RANGE = 3.0
LAG_EDGES = np.concatenate([[0.0], np.logspace(np.log10(0.005), np.log10(L_CUT), 300)])
NB = len(LAG_EDGES) - 1
NCHUNK = 64
WIN = 500.0
AGE_EDGES = np.array([0.0, 25.0, 75.0, 150.0, 300.0, WIN + 1e-9])
NA = len(AGE_EDGES) - 1
MODE = os.environ.get("EFFMODE", "classes")
NCLS = 2 + 4 * NA            # 0: empty window (fixed 1), 1: artifact overlap, then (n-1)*NA + age bin


def load(data_dir):
    ev = pd.read_csv(f"{data_dir}/spikes.csv")
    blk = pd.read_csv(f"{data_dir}/blocks.csv")
    out = pd.read_csv(f"{data_dir}/artifacts.csv")
    t = ev["time"].to_numpy(float); c = ev["neuron"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    opens = blk["start"].to_numpy(float); closes = blk["end"].to_numpy(float)
    outs = [tuple(x) for x in out[["start", "end"]].to_numpy(float)]
    win, win_sess = [], []
    for s, (a, b) in enumerate(zip(opens, closes)):
        cur = a
        for oa, ob in sorted(x for x in outs if x[1] > a and x[0] < b):
            if oa > cur:
                win.append((cur, oa)); win_sess.append(s)
            cur = max(cur, ob)
        if cur < b:
            win.append((cur, b)); win_sess.append(s)
    return t, c, opens, closes, np.asarray(win), np.asarray(win_sess), np.asarray(outs).reshape(-1, 2)


def comp_offsets(t, opens, win, win_sess):
    N = len(t)
    sess = np.searchsorted(opens, t, side="right") - 1
    maxw = max(1, np.bincount(win_sess).max())
    ca = np.zeros((N, maxw)); cb = np.zeros((N, maxw)); cn = np.zeros(N, np.int64)
    by_sess = [np.where(win_sess == s)[0] for s in range(len(opens))]
    for k in range(N):
        w = 0
        for idx in by_sess[sess[k]]:
            a, b = win[idx]
            if b <= t[k]:
                continue
            if a - t[k] >= L_CUT:
                break
            ca[k, w] = max(a, t[k]) - t[k]; cb[k, w] = b - t[k]; w += 1
        cn[k] = w
    return sess, ca, cb, cn


REN_EDGES = np.array([0.0, 10, 25, 50, 75, 100, 150, 200, 300, 400, WIN + 1e-9])


def renewal_classes(t, c, outs):
    N = len(t); cls = np.zeros(N, np.int64); lastt = np.full(D, -1e18)
    oa = outs[:, 0] if len(outs) else np.zeros(0); ob = outs[:, 1] if len(outs) else np.zeros(0)
    for k in range(N):
        j = c[k]; age = t[k] - lastt[j]
        if np.any((ob > t[k] - WIN) & (oa < t[k])):
            cls[k] = 1
        elif age >= WIN:
            cls[k] = 0
        else:
            cls[k] = 2 + int(np.searchsorted(REN_EDGES, age, side="right") - 1)
        lastt[j] = t[k]
    return cls


PROD_EDGES = np.array([0.0, 10, 25, 50, 100, 175, 250, 350, WIN + 1e-9])
NPB = len(PROD_EDGES) - 1
NPF = NPB + 5


def prod_features(t, c, outs):
    """F[l] = counts of own recorded spikes per age bin in the preceding 500 ms, an artifact flag, and count
    corrections 1[n >= m] for m = 2..5 (log e is additive over the earlier spikes' ages plus a saturation term in
    their number n)."""
    N = len(t); F = np.zeros((N, NPF)); last = [[] for _ in range(D)]
    oa = outs[:, 0] if len(outs) else np.zeros(0); ob = outs[:, 1] if len(outs) else np.zeros(0)
    for k in range(N):
        j = c[k]; h = last[j]
        while h and t[k] - h[0] >= WIN:
            h.pop(0)
        for s_ in h:
            F[k, int(np.searchsorted(PROD_EDGES, t[k] - s_, side="right") - 1)] += 1
        F[k, NPB] = float(np.any((ob > t[k] - WIN) & (oa < t[k])))
        for m_ in range(2, 6):
            F[k, NPB + m_ - 1] = float(len(h) >= m_)
        h.append(t[k])
    return F


def eff_classes(t, c, outs, opens):
    N = len(t); cls = np.zeros(N, np.int64)
    last = [[] for _ in range(D)]
    oa = outs[:, 0] if len(outs) else np.zeros(0); ob = outs[:, 1] if len(outs) else np.zeros(0)
    for k in range(N):
        j = c[k]; h = last[j]
        while h and t[k] - h[0] >= WIN:
            h.pop(0)
        art = bool(np.any((ob > t[k] - WIN) & (oa < t[k])))
        if art:
            cls[k] = 1
        elif not h:
            cls[k] = 0
        else:
            n = min(len(h), 4); age = t[k] - h[-1]
            ab = min(int(np.searchsorted(AGE_EDGES, age, side="right") - 1), NA - 1)
            cls[k] = 2 + (n - 1) * NA + ab
        h.append(t[k])
    return cls


def prep(data_dir, dt=DT):
    t, c, op, cl, win, ws, outs = load(data_dir)
    sess, ca, cb, cn = comp_offsets(t, op, win, ws)
    S = len(op); L = cl[0] - op[0]
    tau = t - op[sess]
    binidx = np.minimum((tau / L * K).astype(np.int64), K - 1)
    nst = int(round(L / dt))
    step = sess * nst + np.minimum((tau / dt).astype(np.int64), nst - 1)
    expo = np.zeros(S * nst)
    edges = np.arange(nst + 1) * dt
    for (a, b), s in zip(win, ws):
        lo, hi = a - op[s], b - op[s]
        i0 = max(0, int(lo // dt)); i1 = min(nst, int(np.ceil(hi / dt)))
        e = edges[i0:i1 + 1]
        expo[s * nst + i0:s * nst + i1] += np.clip(np.minimum(hi, e[1:]) - np.maximum(lo, e[:-1]), 0, None)
    mids = (edges[:-1] + edges[1:]) / 2
    sbin = np.tile(np.minimum((mids / L * K).astype(np.int64), K - 1), S)
    kptr, pl, lag = make_pairs(t, sess)
    lagbin = np.minimum(np.searchsorted(LAG_EDGES, lag, side="right") - 1, NB - 1)
    cls = renewal_classes(t, c, outs) if MODE == "renewal" else eff_classes(t, c, outs, op)
    F = prod_features(t, c, outs) if MODE == "product" else None
    _bk = np.searchsorted(op, t, side="right") - 1
    wend = recov_windows(t, c, cl[_bk])
    expo2 = expo_refr(t, c, wend, op[_bk], expo, nst, L / nst, _bk)
    return dict(t=t, c=c, binidx=binidx, step=step, expo=expo, expo2=expo2, wend=wend, sbin=sbin, nst=nst, nsteps=S * nst,
                ca=ca, cb=cb, cn=cn, kptr=kptr, pl=pl, lag=lag, lagbin=lagbin, cls=cls, F=F)


@njit(cache=False)
def make_pairs(t, sess):
    N = t.shape[0]
    kptr = np.zeros(N + 1, np.int64); ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        n = 0
        for l in range(ptr, k):
            if sess[l] == sess[k]:
                n += 1
        kptr[k + 1] = kptr[k] + n
    pl = np.zeros(kptr[N], np.int64); lag = np.zeros(kptr[N])
    idx = 0; ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        for l in range(ptr, k):
            if sess[l] == sess[k]:
                pl[idx] = l; lag[idx] = t[k] - t[l]; idx += 1
    return kptr, pl, lag


@njit(cache=False)
def gdens(s, cc, gg):
    """Alpha-function transmission filter with latency cc (ms) and time constant gg (ms), truncated at L_CUT."""
    if s < cc or s > L_CUT:
        return 0.0
    x = (L_CUT - cc) / gg
    z = 1.0 - np.exp(-x) * (1.0 + x)
    y = (s - cc) / gg
    return y * np.exp(-y) / (gg * z)


@njit(cache=False)
def gcdf(s, cc, gg):
    if s <= cc:
        return 0.0
    if s >= L_CUT:
        return 1.0
    x = (L_CUT - cc) / gg
    z = 1.0 - np.exp(-x) * (1.0 + x)
    y = (s - cc) / gg
    return (1.0 - np.exp(-y) * (1.0 + y)) / z


@njit(cache=False)
def wloss(u):
    """1 - excitability at time u after the neuron's own latest spike (stated refractory recovery)."""
    if u < REFR:
        return 1.0
    if u < RECOV:
        return 1.0 - (u - REFR) / (RECOV - REFR)
    return 0.0


@njit(cache=False)
def wcum(x):
    """Integral of wloss over [0, x]."""
    if x <= 0.0:
        return 0.0
    if x <= REFR:
        return x
    if x <= RECOV:
        y = x - REFR
        return REFR + y - y * y / (2.0 * (RECOV - REFR))
    return REFR + 0.5 * (RECOV - REFR)


@njit(cache=False)
def recov_windows(t, c, bend):
    """End of each spike's recovery window: min(t + RECOV, the neuron's next spike, the block end)."""
    N = t.shape[0]; wend = np.empty(N); nxt = np.full(D, 1e300)
    for k in range(N - 1, -1, -1):
        j = c[k]
        wend[k] = min(t[k] + RECOV, nxt[j], bend[k])
        nxt[j] = t[k]
    return wend


@njit(cache=False)
def expo_refr(t, c, wend, bstart, expo, nst, dts, bk):
    """Per-neuron background exposure: the recorded exposure of each level step minus the integral of 1 - h over the
    neuron's recovery windows (clipped at zero)."""
    N = t.shape[0]; S = expo.shape[0]
    expo2 = np.empty((D, S))
    for i in range(D):
        expo2[i, :] = expo
    for k in range(N):
        i = c[k]; a = t[k] - bstart[k]; b = wend[k] - bstart[k]
        if b <= a:
            continue
        s0 = int(a // dts); s1 = min(int((b - 1e-9) // dts), nst - 1)
        for s in range(s0, s1 + 1):
            lo = max(a, s * dts); hi = min(b, (s + 1) * dts)
            if hi > lo:
                idx = bk[k] * nst + s
                expo2[i, idx] = max(0.0, expo2[i, idx] - (wcum(hi - a) - wcum(lo - a)))
    return expo2


@njit(cache=False)
def refr_loss(t, c, kptr, pl, lag, wend, cpar, gpar):
    """Lm[l, i] = integral over neuron i's recovery windows of (1 - h_i) g_j(. - t_l), for every source spike l."""
    N = t.shape[0]; Lm = np.zeros((N, D)); nq = 12
    for k in range(N):
        i = c[k]; wk = wend[k] - t[k]
        if wk <= 0.0:
            continue
        h = wk / nq
        for p in range(kptr[k], kptr[k + 1]):          # earlier spikes (lag = t_k - t_l)
            l = pl[p]; j = c[l]; lg = lag[p]
            v = wloss(0.0) * gdens(lg, cpar[j], gpar[j]) + wloss(wk) * gdens(lg + wk, cpar[j], gpar[j])
            for q in range(1, nq):
                u = q * h
                v += (4.0 if q % 2 == 1 else 2.0) * wloss(u) * gdens(lg + u, cpar[j], gpar[j])
            Lm[l, i] += v * h / 3.0
        m = k
        while m < N and t[m] < wend[k]:                # the window owner itself and later spikes inside the window
            j = c[m]; off = t[m] - t[k]; span = wk - off
            if span > 0.0:
                hh = span / nq
                v = wloss(off) * gdens(0.0, cpar[j], gpar[j]) + wloss(wk) * gdens(span, cpar[j], gpar[j])
                for q in range(1, nq):
                    u = q * hh
                    v += (4.0 if q % 2 == 1 else 2.0) * wloss(off + u) * gdens(u, cpar[j], gpar[j])
                Lm[m, i] += v * hh / 3.0
            m += 1
    return Lm


@njit(cache=False)
def masses_each(c, ca, cb, cn, cpar, gpar):
    N = c.shape[0]; m = np.zeros(N)
    for l in range(N):
        j = c[l]; v = 0.0
        for w in range(cn[l]):
            v += gcdf(cb[l, w], cpar[j], gpar[j]) - gcdf(ca[l, w], cpar[j], gpar[j])
        m[l] = v
    return m


@njit(cache=False, parallel=True)
def excite(c, kptr, pl, lag, A, cpar, gpar, effl):
    N = c.shape[0]; e = np.zeros(N)
    for k in prange(N):
        v = 0.0
        for p in range(kptr[k], kptr[k + 1]):
            l = pl[p]; j = c[l]
            v += A[c[k], j] * effl[l] * gdens(lag[p], cpar[j], gpar[j])
        e[k] = v
    return e


@njit(cache=False, parallel=True)
def pair_stats(c, cls, kptr, pl, lag, lagbin, A, cpar, gpar, zeta, effl, ncls):
    N = c.shape[0]
    Tc = np.zeros((NCHUNK, D, D)); Hc = np.zeros((NCHUNK, D, NB)); Sc = np.zeros((NCHUNK, D, NB))
    Wc = np.zeros((NCHUNK, D, ncls))
    size = (N + NCHUNK - 1) // NCHUNK
    for ch in prange(NCHUNK):
        for k in range(ch * size, min(N, (ch + 1) * size)):
            i = c[k]
            for p in range(kptr[k], kptr[k + 1]):
                l = pl[p]; j = c[l]
                rho = A[i, j] * effl[l] * gdens(lag[p], cpar[j], gpar[j]) * zeta[k]
                Tc[ch, i, j] += rho; Hc[ch, j, lagbin[p]] += rho; Sc[ch, j, lagbin[p]] += rho * lag[p]
                Wc[ch, j, cls[l]] += rho
    return Tc.sum(axis=0), Hc.sum(axis=0), Sc.sum(axis=0), Wc.sum(axis=0)


@njit(cache=False)
def parent_w(c, kptr, pl, lag, A, cpar, gpar, zeta, effl):
    N = c.shape[0]; w = np.zeros(N)
    for k in range(N):
        i = c[k]
        for p in range(kptr[k], kptr[k + 1]):
            l = pl[p]; j = c[l]
            w[l] += A[i, j] * effl[l] * gdens(lag[p], cpar[j], gpar[j]) * zeta[k]
    return w


@njit(cache=False)
def tm_eff(t, c, U, tau):
    """Tsodyks-Markram depression with exponential recovery, on recorded spikes."""
    e = np.ones(t.shape[0]); x = np.ones(D); tl = np.full(D, -1e18)
    for k in range(t.shape[0]):
        j = c[k]
        xx = 1.0 - (1.0 - x[j]) * np.exp(-(t[k] - tl[j]) / tau[j])
        e[k] = xx; x[j] = xx * (1.0 - U[j]); tl[j] = t[k]
    return e


@njit(cache=False, parallel=True)
def refr_loss_j(dj, tj, jsel, t, c, kptr, pl, lag, wend, A, effl):
    """sum over source spikes l of neuron jsel of e_l sum_i A[i, jsel] Lm[l, i] for the candidate kernel (dj, tj)."""
    N = t.shape[0]; out = np.zeros(N); nq = 12
    for k in prange(N):
        i = c[k]; wk = wend[k] - t[k]
        if wk <= 0.0:
            continue
        h = wk / nq; acc = 0.0
        for p in range(kptr[k], kptr[k + 1]):
            l = pl[p]
            if c[l] != jsel:
                continue
            lg = lag[p]
            v = wloss(0.0) * gdens(lg, dj, tj) + wloss(wk) * gdens(lg + wk, dj, tj)
            for q in range(1, nq):
                u = q * h
                v += (4.0 if q % 2 == 1 else 2.0) * wloss(u) * gdens(lg + u, dj, tj)
            acc += A[i, jsel] * effl[l] * v * h / 3.0
        m = np.int64(k)
        while m < N and t[m] < wend[k]:
            if c[m] == jsel:
                off = t[m] - t[k]; span = wk - off
                if span > 0.0:
                    hh = span / nq
                    v = wloss(off) * gdens(0.0, dj, tj) + wloss(wk) * gdens(span, dj, tj)
                    for q in range(1, nq):
                        u = q * hh
                        v += (4.0 if q % 2 == 1 else 2.0) * wloss(off + u) * gdens(u, dj, tj)
                    acc += A[i, jsel] * effl[m] * v * hh / 3.0
            m += np.int64(1)
        out[k] = acc
    return out.sum()


@njit(cache=False, parallel=True)
def kernel_obs_obj(dj, tj, jsel, c, kptr, pl, lag, A, cpar, gpar, effl, bk, ca, cb, cn):
    """Negative observed log-likelihood in the kernel parameters of presynaptic neuron jsel (others fixed)."""
    N = c.shape[0]
    terms = np.zeros(N)
    for k in prange(N):
        i = c[k]; v = bk[k]
        for p in range(kptr[k], kptr[k + 1]):
            l = pl[p]; j = c[l]
            if j == jsel:
                v += A[i, j] * effl[l] * gdens(lag[p], dj, tj)
            else:
                v += A[i, j] * effl[l] * gdens(lag[p], cpar[j], gpar[j])
        terms[k] = np.log(max(v, 1e-300))
    colA = 0.0
    for i in range(D):
        colA += A[i, jsel]
    comp = 0.0
    for l in range(N):
        if c[l] == jsel:
            mm = 0.0
            for w in range(cn[l]):
                mm += gcdf(cb[l, w], dj, tj) - gcdf(ca[l, w], dj, tj)
            comp += effl[l] * mm
    return -(terms.sum() - colA * comp)


@njit(cache=False)
def kernel_obj(x, hist, lagmean, Tj, j_sel, c, ca, cb, cn, effl):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for b in range(hist.shape[0]):
        if hist[b] > 0:
            v += hist[b] * np.log(max(gdens(lagmean[b], cc, gg), 1e-300))
    M = 0.0
    for l in range(c.shape[0]):
        if c[l] == j_sel:
            mm = 0.0
            for w in range(cn[l]):
                mm += gcdf(cb[l, w], cc, gg) - gcdf(ca[l, w], cc, gg)
            M += effl[l] * mm
    return -(v - Tj * np.log(M))


@njit(cache=False, parallel=True)
def level_posterior(c, binidx, step, e, phi, expo2, sbin, nst, nsteps, Lq, lw, p):
    N = c.shape[0]; Qn = Lq.shape[0]; S = nsteps // nst
    pri = np.exp(lw); logL = np.log(Lq)
    logem = np.zeros((D, nsteps, Qn))
    for n in range(N):
        i = c[n]; ph = phi[i, binidx[n]]
        for q in range(Qn):
            logem[i, step[n], q] += np.log(Lq[q] * ph + e[n])
    post = np.zeros((D, nsteps, Qn)); EL = np.zeros((D, nsteps))
    ch_jump = np.zeros(D * S); ch_ss2 = np.zeros(D * S); ch_ll = np.zeros(D * S)
    for ch in prange(D * S):
        i = ch // S; o = (ch % S) * nst
        em = np.zeros((nst, Qn)); al = np.zeros((nst, Qn)); be = np.zeros((nst, Qn))
        ll = 0.0; jumps = 0.0; ss2 = 0.0
        for t in range(nst):
            Ph = phi[i, sbin[o + t]] * expo2[i, o + t]
            mx = -1e300
            for q in range(Qn):
                v = logem[i, o + t, q] - Lq[q] * Ph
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
                post[i, o + t, q] = al[t, q] * be[t, q]; tot += post[i, o + t, q]
            v = 0.0
            for q in range(Qn):
                post[i, o + t, q] /= tot
                v += post[i, o + t, q] * Lq[q]
            EL[i, o + t] = v
        for q in range(Qn):
            ss2 += post[i, o, q] * logL[q] ** 2
        ch_jump[ch] = jumps; ch_ss2[ch] = ss2; ch_ll[ch] = ll
    zeta = np.zeros(N); r = np.zeros(N)
    for n in prange(N):
        i = c[n]; ph = phi[i, binidx[n]]; s = step[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += post[i, s, q] / den; eta += post[i, s, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    jumps = ch_jump.sum()
    return r, zeta, EL, jumps, ch_ss2.sum(), jumps + D * S, ch_ll.sum()


LEVELMODE = os.environ.get("LEVELMODE", "jump")


@njit(cache=False, parallel=True)
def level_posterior_mat(c, binidx, step, e, phi, expo2, sbin, nst, nsteps, Lq, Tm, pri):
    """Forward-backward with a general transition matrix Tm (AR(1) on log level); fresh draw from pri at each
    block start. Returns r, zeta, EL, expected transition counts XI (Q x Q), expected initial counts, ll."""
    N = c.shape[0]; Qn = Lq.shape[0]; S = nsteps // nst
    logem = np.zeros((D, nsteps, Qn))
    for n in range(N):
        i = c[n]; ph = phi[i, binidx[n]]
        for q in range(Qn):
            logem[i, step[n], q] += np.log(Lq[q] * ph + e[n])
    post = np.zeros((D, nsteps, Qn)); EL = np.zeros((D, nsteps))
    XI = np.zeros((D * S, Qn, Qn)); INI = np.zeros((D * S, Qn)); ch_ll = np.zeros(D * S)
    for ch in prange(D * S):
        i = ch // S; o = (ch % S) * nst
        em = np.zeros((nst, Qn)); al = np.zeros((nst, Qn)); be = np.zeros((nst, Qn))
        tmp = np.zeros(Qn)
        ll = 0.0
        for t in range(nst):
            Ph = phi[i, sbin[o + t]] * expo2[i, o + t]
            mx = -1e300
            for q in range(Qn):
                v = logem[i, o + t, q] - Lq[q] * Ph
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
            for q2 in range(Qn):
                v = 0.0
                for q in range(Qn):
                    v += al[t - 1, q] * Tm[q, q2]
                al[t, q2] = v * em[t, q2]; tot += al[t, q2]
            for q in range(Qn):
                al[t, q] /= tot
            ll += np.log(tot)
        for q in range(Qn):
            be[nst - 1, q] = 1.0
        for t in range(nst - 2, -1, -1):
            for q2 in range(Qn):
                tmp[q2] = em[t + 1, q2] * be[t + 1, q2]
            tot = 0.0; z = 0.0
            for q in range(Qn):
                v = 0.0
                for q2 in range(Qn):
                    v += Tm[q, q2] * tmp[q2]
                be[t, q] = v; tot += v; z += al[t, q] * v
            for q in range(Qn):
                aq = al[t, q] / z
                for q2 in range(Qn):
                    XI[ch, q, q2] += aq * Tm[q, q2] * tmp[q2]
            for q in range(Qn):
                be[t, q] /= tot
        for t in range(nst):
            tot = 0.0
            for q in range(Qn):
                post[i, o + t, q] = al[t, q] * be[t, q]; tot += post[i, o + t, q]
            v = 0.0
            for q in range(Qn):
                post[i, o + t, q] /= tot
                v += post[i, o + t, q] * Lq[q]
            EL[i, o + t] = v
        for q in range(Qn):
            INI[ch, q] = post[i, o, q]
        ch_ll[ch] = ll
    zeta = np.zeros(N); r = np.zeros(N)
    for n in prange(N):
        i = c[n]; ph = phi[i, binidx[n]]; s = step[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += post[i, s, q] / den; eta += post[i, s, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    return r, zeta, EL, XI.sum(axis=0), INI.sum(axis=0), ch_ll.sum()


def ar1_mats(logL, a, sig):
    mu = -0.5 * sig * sig
    pri = np.exp(-0.5 * ((logL - mu) / sig) ** 2); pri /= pri.sum()
    sd = sig * np.sqrt(max(1.0 - a * a, 1e-8))
    Tm = np.exp(-0.5 * ((logL[None, :] - mu - a * (logL[:, None] - mu)) / sd) ** 2)
    Tm /= Tm.sum(axis=1, keepdims=True)
    return Tm, pri


def ar1_mstep(logL, XI, INI, a, sig):
    def nq(x):
        aa = 1 / (1 + np.exp(-x[0])); ss = np.exp(x[1])
        Tm, pri = ar1_mats(logL, aa, ss)
        return -(np.sum(XI * np.log(np.maximum(Tm, 1e-300))) + np.sum(INI * np.log(np.maximum(pri, 1e-300))))
    a = min(max(a, 1e-4), 1 - 1e-6)
    res = minimize(nq, np.array([np.log(a / (1 - a)), np.log(sig)]), method="Nelder-Mead",
                   options={"maxiter": 80, "xatol": 1e-4, "fatol": 1e-3})
    return 1 / (1 + np.exp(-res.x[0])), float(np.exp(res.x[1]))


def prod_mstep(F, wl, al_, phi_prod, n_newton=8):
    """Maximise sum_l w_l log e_l - a_l e_l with log e_l = F_l . phi (concave)."""
    x = phi_prod.copy()
    for _ in range(n_newton):
        le = np.clip(F @ x, -30, 5); e = np.exp(le)
        g = F.T @ (wl - al_ * e)
        H = (F * (al_ * e)[:, None]).T @ F + 1e-6 * np.eye(len(x))
        x = np.clip(x + np.linalg.solve(H, g), -10, 2)
    return x


def fit(P, use_eff=True, iters=300, tol=0.05, sigma0=0.4, dwell0=600.0):
    t, c, binidx, step, expo, sbin, nst, nsteps = (P[k] for k in ("t", "c", "binidx", "step", "expo", "sbin", "nst", "nsteps"))
    expo2, wend = P["expo2"], P["wend"]
    ca, cb, cn, kptr, pl, lag, lagbin, cls = (P[k] for k in ("ca", "cb", "cn", "kptr", "pl", "lag", "lagbin", "cls"))
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.1); cpar = np.full(D, 4.0); gpar = np.full(D, 3.0)  # latency starts at its stated upper bound
    phi_prod = np.zeros((D, NPF)); Fm = P["F"]; ar_a = np.exp(-DT / dwell0)
    eff = np.ones((D, NCLS)); tmU = np.full(D, 0.3); tmT = np.full(D, 200.0)
    phi = np.repeat((0.5 * n / expo.sum())[:, None], K, 1)
    sigma = sigma0; p = 1.0 - np.exp(-DT / dwell0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    ntrans = (nst - 1) * (nsteps // nst) * D
    ll_prev = -np.inf
    for it in range(iters):
        if use_eff and MODE == "product":
            effl = np.exp(np.clip(np.einsum("nb,nb->n", Fm, phi_prod[c]), -30, 5))
        elif not (use_eff and MODE == "tm"):
            effl = eff[c, cls]
        elif it == 0:
            effl = tm_eff(t, c, tmU, tmT)
        e = excite(c, kptr, pl, lag, A, cpar, gpar, effl)
        lw = -0.5 * (logL / sigma) ** 2; lw -= np.log(np.sum(np.exp(lw)))
        if LEVELMODE == "ar1":
            Tm, pri = ar1_mats(logL, ar_a, sigma)
            r, zeta, EL, XI, INI, ll = level_posterior_mat(c, binidx, step, e, phi, expo2, sbin, nst, nsteps, Lq, Tm, pri)
        else:
            r, zeta, EL, jumps, ss2, ndraw, ll = level_posterior(c, binidx, step, e, phi, expo2, sbin, nst, nsteps, Lq, lw, p)
        ml = masses_each(c, ca, cb, cn, cpar, gpar)
        mlm = ml[:, None] - refr_loss(t, c, kptr, pl, lag, wend, cpar, gpar)
        ll -= np.sum(effl * (A[:, c].T * mlm).sum(axis=1))
        T, hist, lagsum, Wcls = pair_stats(c, cls, kptr, pl, lag, lagbin, A, cpar, gpar, zeta, effl, NCLS)
        if LEVELMODE == "ar1":
            ar_a, sigma = ar1_mstep(logL, XI, INI, ar_a, sigma)
            p = 1.0 - ar_a
        else:
            sigma = float(np.sqrt(ss2 / ndraw))
            p = min(max(jumps / ntrans, 1e-5), 0.5)
        num = np.zeros((D, K)); np.add.at(num, (c, binidx), r)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, EL[i] * expo2[i])
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        for j in range(D):
            Tj = T[:, j].sum()
            if Tj <= 1e-9 or (it >= 15 and it % 5 != 0):   # filter step: every iteration first, then every 5th
                continue
            bk = EL[c, step] * phi[c, binidx]          # posterior-mean background intensity at every spike
            def f_obj(x, j=j, bk=bk):
                dj = min(max(np.exp(x[0]), 1.0), 6.0); tj = min(max(np.exp(x[1]), 0.3), 30.0)
                return (kernel_obs_obj(dj, tj, j, c, kptr, pl, lag, A, cpar, gpar, effl, bk, ca, cb, cn)
                        - refr_loss_j(dj, tj, j, t, c, kptr, pl, lag, wend, A, effl))
            res = minimize(f_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]), method="Nelder-Mead",
                           options={"maxiter": 40, "xatol": 1e-4, "fatol": 1e-3})
            res.x = np.array([np.log(min(max(np.exp(res.x[0]), 1.0), 6.0)), np.log(min(max(np.exp(res.x[1]), 0.3), 30.0))])
            cpar[j], gpar[j] = np.exp(res.x)
        ml = masses_each(c, ca, cb, cn, cpar, gpar)
        mlm = ml[:, None] - refr_loss(t, c, kptr, pl, lag, wend, cpar, gpar)
        # coordinate ascent on (A, eff): both closed form given the other
        if use_eff and MODE == "tm":
            wl = parent_w(c, kptr, pl, lag, A, cpar, gpar, zeta, effl)
            colA = A.sum(axis=0)
            for j in range(D):
                sel = c == j
                Tj = T[:, j].sum()
                def negq(x, j=j, sel=sel, Tj=Tj):
                    Uj = min(max(x[0], 0.0), 0.95); tj = min(max(x[1], 5.0), 3000.0)
                    UU = tmU.copy(); TT = tmT.copy(); UU[j] = Uj; TT[j] = tj
                    ee = tm_eff(t, c, UU, TT)[sel]
                    return -(np.sum(wl[sel] * np.log(np.maximum(ee, 1e-12))) - Tj * np.log(np.sum(ee * (A[:, j][None, :] * mlm[sel]).sum(axis=1)) / max(A[:, j].sum(), 1e-12)))
                if it < 3:
                    grid = [(u, tt) for u in (0.1, 0.3, 0.5, 0.7) for tt in (50.0, 150.0, 400.0, 1000.0)]
                    x0 = min(grid, key=negq)
                else:
                    x0 = (tmU[j], tmT[j])
                res = minimize(negq, np.array(x0), method="Nelder-Mead",
                               options={"maxiter": 80, "xatol": 1e-3, "fatol": 1e-3})
                tmU[j] = min(max(res.x[0], 0.0), 0.95); tmT[j] = min(max(res.x[1], 5.0), 3000.0)
            effl = tm_eff(t, c, tmU, tmT)
            for _ in range(5):
                MjT = np.zeros((D, D)); np.add.at(MjT, c, effl[:, None] * mlm)
                A = T / np.maximum(MjT.T, 1e-12)
        if use_eff and MODE == "product":
            wl = parent_w(c, kptr, pl, lag, A, cpar, gpar, zeta, effl)
            for _ in range(4):
                colA = A.sum(axis=0)
                for j in range(D):
                    sel = c == j
                    phi_prod[j] = prod_mstep(Fm[sel], wl[sel], (A[:, j][None, :] * mlm[sel]).sum(axis=1), phi_prod[j])
                effl = np.exp(np.clip(np.einsum("nb,nb->n", Fm, phi_prod[c]), -30, 5))
                MjT = np.zeros((D, D)); np.add.at(MjT, c, effl[:, None] * mlm)
                A = T / np.maximum(MjT.T, 1e-12)
        for _ in range(0 if (use_eff and MODE in ("tm", "product")) else 20):
            MjT = np.zeros((D, D)); np.add.at(MjT, c, effl[:, None] * mlm)
            A = T / np.maximum(MjT.T, 1e-12)
            if use_eff:
                colA = A.sum(axis=0)
                den = np.zeros((D, NCLS)); np.add.at(den, (c, cls), (A[:, c].T * mlm).sum(axis=1))
                eff = np.where(den > 1e-9, Wcls / np.maximum(den, 1e-12), 1.0)
                eff[:, 0] = 1.0
                eff = np.clip(eff, 1e-3, 5.0)
                effl = eff[c, cls]
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    return A, np.clip(f, 0.0, 1.0), dict(ll=float(ll), sigma=sigma, dwell=DT / p, c=cpar.tolist(), gamma=gpar.tolist(),
                                         iters=it + 1, eff=eff.round(3).tolist(), tmU=tmU.tolist(), tmT=tmT.tolist(), phi_prod=phi_prod.round(3).tolist())


if __name__ == "__main__":
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--no-eff", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    P = prep(a.data_dir)
    A, f, info = fit(P, use_eff=not a.no_eff)
    A = np.where(A < 0.01, 0.0, A)          # as the reference: entries below 0.01 reported as 0
    info["seconds"] = time.time() - t0
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    with open(a.output, "w") as fh:
        json.dump({"coupling_matrix": A.round(6).tolist(), "evoked_fraction": f.round(6).tolist(), "rho": rho, "info": info}, fh, indent=1)
    print(a.output, "rho", round(rho, 3), "secs", round(info["seconds"], 1))
