"""Reference estimator for unrecorded-caller-cascades.

Model (the stated one, with the unstated parts made flexible):
  * vocal responses: every call of species j (recorded or not) evokes Poisson(A[i, j]) calls of species i
    at delays from the stated truncated power law g_j (c_j in [2, 20] s, gamma_j in [0.4, 0.9], support
    [0, 600] s);
  * exogenous calls: Cox process L_i(t) * phi_i(hour of day), phi a 24-bin daily profile, L_i a hidden
    activity level modelled as a Markov jump process on a 41-point log grid (keep with probability 1 - p
    per 60-s step, otherwise redraw from a log-normal prior; p and the log-sd are estimated);
  * co-evoked calls: each exogenous call leads a cluster of n >= 0 co-evoked calls ("followers") at delays
    in (0, 2] s; the count law p_n (n = 0..10), the follower-species matrix q and the delay histogram h
    (8 bins) are unrestricted and estimated;
  * the unrecorded species: a homogeneous Poisson process of latent calls (rate mu_u), each evoking
    Poisson(B_i) recorded calls of species i at delays from g_u (same family). Only latent calls with at
    least one recorded direct child ("events") are represented; the childless ones are integrated out.

Fit: stochastic EM. The latent label of every recorded call (exogenous leader, co-evoked follower of an
earlier leader within 2 s, response to an earlier recorded call within 600 s, or child of an unrecorded
call) is updated by a Gibbs sweep in time order. Adding a follower to a leader with n followers multiplies
the likelihood by (n + 1) p_{n+1} / p_n * q * h (Janossy densities of the cluster), a new leader by p_0.
A call joins an existing unrecorded call at tau with weight B_i g_u(t - tau), or opens a new one with
weight mu_u exp(-S G_u(T - t)) B_i G_u(min(t, 600)) (S = sum_i B_i; its time is then drawn from g_u).
After the sweep every unrecorded call's time is resampled given its children (an exact draw for one child,
an independence Metropolis-Hastings step otherwise). The level paths are sampled by forward filtering /
backward sampling from the exogenous calls. Every sweep ends with the M-step (A and the kernel parameters
by the exact truncated likelihood with the end-of-record censoring; p_n, q, h, the profile, the level
parameters; S from the zero-truncated Poisson mean of the children per unrecorded call, then B and mu_u;
(c_u, gamma_u) by the truncated likelihood of the child delays). Estimates are averaged over the second
half of the sweeps; the response fraction is the average label probability (Rao-Blackwellised).

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

D = 3
L_CUT = 600.0
DAY = 86400.0
DT = 60.0
K = 24
Q = 41
LOG_RANGE = 3.0
W = 2.0
HB = 8
NMAX = 10
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
BW = 600.0


@njit(cache=False)
def make_pairs(t):
    N = t.shape[0]
    kptr = np.zeros(N + 1, np.int64); ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        kptr[k + 1] = kptr[k] + (k - ptr)
    pl = np.zeros(kptr[N], np.int64); lag = np.zeros(kptr[N])
    idx = 0; ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        for l in range(ptr, k):
            pl[idx] = l; lag[idx] = t[k] - t[l]; idx += 1
    return kptr, pl, lag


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
def tl_draw(u, up, cc, gg):
    """Draw from the truncated Lomax restricted to [0, up]."""
    z = 1.0 - (1.0 + up / cc) ** (-gg)
    return cc * ((1.0 - u * z) ** (-1.0 / gg) - 1.0)


@njit(cache=False)
def ffbs(c, step, isbg, phi, sbin, nsteps, Lq, pri, p, u_jump, u_pick, Lidx):
    Qn = Lq.shape[0]
    logL = np.log(Lq)
    cnt = np.zeros((D, nsteps))
    for k in range(c.shape[0]):
        if isbg[k]:
            cnt[c[k], step[k]] += 1.0
    jumps = 0.0; ss2 = 0.0; ndraw = 0.0
    al = np.zeros((nsteps, Qn))
    for i in range(D):
        for t in range(nsteps):
            Ph = phi[i, sbin[t]] * DT
            mx = -1e300
            for q in range(Qn):
                v = cnt[i, t] * logL[q] - Lq[q] * Ph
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
        for t in range(1, nsteps):
            tot = 0.0
            for q in range(Qn):
                al[t, q] *= (1.0 - p) * al[t - 1, q] + p * pri[q]; tot += al[t, q]
            for q in range(Qn):
                al[t, q] /= tot
        u = u_pick[i, nsteps - 1]; acc = 0.0; cur = Qn - 1
        for q in range(Qn):
            acc += al[nsteps - 1, q]
            if u <= acc:
                cur = q; break
        Lidx[i, nsteps - 1] = cur
        for t in range(nsteps - 2, -1, -1):
            stay = (1.0 - p) * al[t, cur]
            jmp = p * pri[cur]
            if u_jump[i, t] < jmp / (jmp + stay):
                jumps += 1.0; ss2 += logL[cur] ** 2; ndraw += 1.0
                u = u_pick[i, t]; acc = 0.0; nq = Qn - 1
                for q in range(Qn):
                    acc += al[t, q]
                    if u <= acc:
                        nq = q; break
                cur = nq
            Lidx[i, t] = cur
        ss2 += logL[Lidx[i, 0]] ** 2; ndraw += 1.0
    return jumps, ss2, ndraw


@njit(cache=False)
def ev_add(tau, ev_t, ev_n, ev_b, bk, bkn, free, nfree):
    e = free[nfree - 1]; nfree -= 1
    b = int(tau / BW)
    ev_t[e] = tau; ev_n[e] = 0; ev_b[e] = b
    bk[b, bkn[b]] = e; bkn[b] += 1
    return e, nfree


@njit(cache=False)
def ev_unlink(e, ev_b, bk, bkn):
    b = ev_b[e]
    for r in range(bkn[b]):
        if bk[b, r] == e:
            bk[b, r] = bk[b, bkn[b] - 1]; bkn[b] -= 1
            break


@njit(cache=False)
def gibbs(t, c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol, u, u2,
          pchild, T, Bu, muu, cu, gu, ev_t, ev_n, ev_b, bk, bkn, free, nfree, use_u):
    """lab: 0 exogenous leader, 1 co-evoked follower, 2 response to a recorded call, 3 child of an unrecorded call."""
    N = c.shape[0]; hw = W / HB
    S = Bu[0] + Bu[1] + Bu[2]
    R = np.zeros(NMAX + 1)
    for n in range(NMAX):
        R[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    wbuf = np.zeros(4096); kind = np.zeros(4096, np.int64); who = np.zeros(4096, np.int64)
    nb = bkn.shape[0]
    for k in range(N):
        if lab[k] == 0 and nfol[k] > 0:
            pchild[k] = 0.0
            continue
        if lab[k] == 1:
            nfol[par[k]] -= 1
        elif lab[k] == 3:
            e = par[k]; ev_n[e] -= 1
            if ev_n[e] == 0:
                ev_unlink(e, ev_b, bk, bkn); free[nfree] = e; nfree += 1
        i = c[k]; tk = t[k]
        wbuf[0] = Lq[Lidx[i, step[k]]] * phi[i, binidx[k]] * pcount[0]; kind[0] = 0; who[0] = -1
        tot = wbuf[0]; tch = 0.0
        m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 4000:
                break
            l = pl[pp]; j = c[l]
            v = A[i, j] * gdens(lag[pp], cpar[j], gpar[j])
            wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; tch += v; m += 1
            if lag[pp] <= W and lag[pp] > 0.0 and lab[l] == 0 and nfol[l] < NMAX:
                b = min(int(lag[pp] / hw), HB - 1)
                v = R[nfol[l]] * q[j, i] * h[b] / hw
                wbuf[m] = v; kind[m] = 1; who[m] = l; tot += v; m += 1
        if use_u:
            b0 = int(tk / BW)
            for b in range(max(b0 - 1, 0), min(b0 + 1, nb - 1) + 1):
                for r in range(bkn[b]):
                    e = bk[b, r]; d = tk - ev_t[e]
                    if d > 0.0 and d <= L_CUT and m < 4090:
                        v = Bu[i] * gdens(d, cu, gu)
                        wbuf[m] = v; kind[m] = 3; who[m] = e; tot += v; tch += v; m += 1
            v = muu * np.exp(-S * gcdf(T - tk, cu, gu)) * Bu[i] * gcdf(min(tk, L_CUT), cu, gu)
            wbuf[m] = v; kind[m] = 4; who[m] = -1; tot += v; tch += v; m += 1
        pchild[k] = tch / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += wbuf[r]
            if x <= acc:
                s = r; break
        kd = kind[s]
        if kd == 4:
            d = tl_draw(u2[k], min(tk, L_CUT), cu, gu)
            e, nfree = ev_add(tk - d, ev_t, ev_n, ev_b, bk, bkn, free, nfree)
            ev_n[e] = 1; lab[k] = 3; par[k] = e
        else:
            lab[k] = kd; par[k] = who[s]
            if kd == 1:
                nfol[who[s]] += 1
            elif kd == 3:
                ev_n[who[s]] += 1
    return nfree


@njit(cache=False)
def move_events(t, lab, par, ev_t, ev_n, ev_b, bk, bkn, alive, cu, gu, S, T, u1, u2):
    """Resample every event's time given its children (exact for one child, independence MH otherwise)."""
    N = t.shape[0]; E = ev_t.shape[0]
    first = np.full(E, np.inf); last = np.full(E, -np.inf)
    for k in range(N):
        if lab[k] == 3:
            e = par[k]
            if t[k] < first[e]:
                first[e] = t[k]
            if t[k] > last[e]:
                last[e] = t[k]
    # children lists (CSR)
    cnt = np.zeros(E + 1, np.int64)
    for k in range(N):
        if lab[k] == 3:
            cnt[par[k] + 1] += 1
    for e in range(E):
        cnt[e + 1] += cnt[e]
    fill = cnt[:-1].copy(); ch = np.zeros(cnt[E], np.int64)
    for k in range(N):
        if lab[k] == 3:
            ch[fill[par[k]]] = k; fill[par[k]] += 1
    nacc = 0
    for e in range(E):
        if not alive[e]:
            continue
        up = min(first[e], L_CUT - (last[e] - first[e]))
        d = tl_draw(u1[e], up, cu, gu)
        tnew = first[e] - d
        if ev_n[e] > 1:
            lr = -S * (gcdf(T - tnew, cu, gu) - gcdf(T - ev_t[e], cu, gu))
            skipped = False
            for r in range(cnt[e], cnt[e + 1]):
                kk = ch[r]
                if t[kk] == first[e] and not skipped:
                    skipped = True
                    continue
                lr += np.log(gdens(t[kk] - tnew, cu, gu)) - np.log(gdens(t[kk] - ev_t[e], cu, gu))
            if np.log(u2[e]) > lr:
                continue
        nacc += 1
        nb = int(tnew / BW)
        if nb != ev_b[e]:
            ev_unlink(e, ev_b, bk, bkn)
            ev_b[e] = nb; bk[nb, bkn[nb]] = e; bkn[nb] += 1
        ev_t[e] = tnew
    return nacc


@njit(cache=False)
def block_moves(t, c, step, binidx, Lq, Lidx, phi, A, cpar, gpar, pcount, lab, par, nfol, T, Bu, muu, cu, gu,
                ev_t, ev_n, ev_b, bk, bkn, free, nfree, kpick, ucoin, utau, uacc):
    """Split / merge Metropolis-Hastings moves between 'exogenous call x with responses' and 'unrecorded call
    with children x and a subset of x's responses'. Split: a call x (every call is visited once per pass, in random order; it must
    be an exogenous leader without co-evoked followers) moves, with each of its responses independently with
    probability 1/2, to a new unrecorded call at tau = t_x - d, d from g_u truncated to the admissible range.
    Merge (its reverse): a visited call x that is the earliest child of an unrecorded call becomes an
    exogenous leader and every other child of that unrecorded call becomes a response of x. A call is visited
    once per pass (a pass with replacement would let a moved call move again in one direction only). Calls and
    unrecorded calls touched by an accepted move are not proposed again in this pass."""
    N = t.shape[0]; E = ev_t.shape[0]
    S = Bu[0] + Bu[1] + Bu[2]
    # responses of every recorded call and children of every unrecorded call (CSR, time order)
    rc = np.zeros(N + 1, np.int64); ec = np.zeros(E + 1, np.int64)
    for k in range(N):
        if lab[k] == 2:
            rc[par[k] + 1] += 1
        elif lab[k] == 3:
            ec[par[k] + 1] += 1
    for k in range(N):
        rc[k + 1] += rc[k]
    for e in range(E):
        ec[e + 1] += ec[e]
    rf = rc[:-1].copy(); ef = ec[:-1].copy()
    rl = np.zeros(rc[N], np.int64); el = np.zeros(ec[E], np.int64)
    for k in range(N):
        if lab[k] == 2:
            rl[rf[par[k]]] = k; rf[par[k]] += 1
        elif lab[k] == 3:
            el[ef[par[k]]] = k; ef[par[k]] += 1
    tc = np.zeros(N, np.bool_); te = np.zeros(E, np.bool_)
    sel = np.zeros(4096, np.int64)
    nsplit = 0; nmerge = 0
    for r in range(kpick.shape[0]):
        x = kpick[r]
        if tc[x]:
            continue
        i = c[x]
        if lab[x] == 0 and nfol[x] == 0:
            # ---- split
            nr = 0; ns = 0; tl = t[x]
            for q in range(rc[x], rc[x + 1]):
                y = rl[q]
                if lab[y] != 2 or par[y] != x or tc[y]:
                    continue
                nr += 1
                if ucoin[r, nr % 64] < 0.5 and ns < 4096:
                    sel[ns] = y; ns += 1
                    if t[y] > tl:
                        tl = t[y]
            if nr > 63:
                continue
            up = min(t[x], L_CUT - (tl - t[x]))
            if up <= 0.0:
                continue
            d = tl_draw(utau[r], up, cu, gu)
            tau = t[x] - d
            if d <= 0.0:
                continue
            la = (np.log(muu) - S * gcdf(T - tau, cu, gu) + np.log(Bu[i]) + np.log(gcdf(up, cu, gu))
                  + nr * np.log(2.0) - np.log(Lq[Lidx[i, step[x]]] * phi[i, binidx[x]] * pcount[0]))
            for q in range(ns):
                y = sel[q]
                la += np.log(Bu[c[y]] * gdens(t[y] - tau, cu, gu)) - np.log(A[c[y], i] * gdens(t[y] - t[x], cpar[i], gpar[i]))
            if np.log(uacc[r]) < la:
                e, nfree = ev_add(tau, ev_t, ev_n, ev_b, bk, bkn, free, nfree)
                lab[x] = 3; par[x] = e; ev_n[e] = 1 + ns; tc[x] = True; te[e] = True
                for q in range(ns):
                    y = sel[q]; lab[y] = 3; par[y] = e; tc[y] = True
                nsplit += 1
        elif lab[x] == 3:
            # ---- merge
            e = par[x]
            if te[e]:
                continue
            first = -1
            for q in range(ec[e], ec[e + 1]):
                if first < 0 or t[el[q]] < t[first]:
                    first = el[q]
            if first != x:
                continue
            ns = 0; tl = t[x]; ok = True
            for q in range(ec[e], ec[e + 1]):
                y = el[q]
                if y == x:
                    continue
                if tc[y] or ns >= 4096 or t[y] <= t[x]:
                    ok = False; break
                sel[ns] = y; ns += 1
                if t[y] > tl:
                    tl = t[y]
            if not ok:
                continue
            nr = ns
            for q in range(rc[x], rc[x + 1]):
                y = rl[q]
                if lab[y] == 2 and par[y] == x and not tc[y]:
                    nr += 1
            if nr > 63:
                continue
            up = min(t[x], L_CUT - (tl - t[x]))
            if up <= 0.0:
                continue
            tau = ev_t[e]
            la = (np.log(muu) - S * gcdf(T - tau, cu, gu) + np.log(Bu[i]) + np.log(gcdf(up, cu, gu))
                  + nr * np.log(2.0) - np.log(Lq[Lidx[i, step[x]]] * phi[i, binidx[x]] * pcount[0]))
            for q in range(ns):
                y = sel[q]
                la += np.log(Bu[c[y]] * gdens(t[y] - tau, cu, gu)) - np.log(A[c[y], i] * gdens(t[y] - t[x], cpar[i], gpar[i]))
            if np.log(uacc[r]) < -la:
                ev_n[e] = 0; ev_unlink(e, ev_b, bk, bkn); free[nfree] = e; nfree += 1; te[e] = True
                lab[x] = 0; par[x] = -1; tc[x] = True
                for q in range(ns):
                    y = sel[q]; lab[y] = 2; par[y] = x; tc[y] = True
                nmerge += 1
    return nfree, nsplit, nmerge


@njit(cache=False)
def kernel_obj(x, lags_j, cb_j):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for s in lags_j:
        v += np.log(max(gdens(s, cc, gg), 1e-300))
    M = 0.0
    for b in cb_j:
        M += gcdf(b, cc, gg)
    return -(v - lags_j.shape[0] * np.log(M))


@njit(cache=False)
def masses(c, cb, cpar, gpar):
    M = np.zeros(D)
    for l in range(c.shape[0]):
        M[c[l]] += gcdf(cb[l], cpar[c[l]], gpar[c[l]])
    return M


def ztp_S(m):
    """Solve S / (1 - exp(-S)) = m (zero-truncated Poisson mean)."""
    if m <= 1.0 + 1e-9:
        return 1e-6
    S = max(2.0 * (m - 1.0), 1e-3)
    for _ in range(100):
        S = m * (1.0 - np.exp(-S))
    return S


def fit(data_dir, sweeps=400, seed=0, use_u=True):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/calls.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    N = len(t); T = t1 - t0
    nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    kptr, pl, lag = make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.5 * n / T)[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    Lidx = np.zeros((D, nsteps), np.int64)
    pchild = np.zeros(N)
    Bu = np.full(D, 0.3) * float(use_u); muu = 0.1 * n.sum() / T; cu, gu = 6.0, 0.6
    nbk = int(T / BW) + 2
    # every event has a recorded child within 600 s, so N events suffice, and the events of one 600-s
    # bucket are at most the calls of that bucket and the next one
    ECAP = N + 16
    bc = np.bincount((t / BW).astype(np.int64), minlength=nbk)
    BCAP = int((bc[:-1] + bc[1:]).max()) + 2
    ev_t = np.zeros(ECAP); ev_n = np.zeros(ECAP, np.int64); ev_b = np.zeros(ECAP, np.int64)
    bk = np.zeros((nbk, BCAP), np.int64); bkn = np.zeros(nbk, np.int64)
    free = np.arange(ECAP - 1, -1, -1).astype(np.int64); nfree = ECAP
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); accB = np.zeros(D); accU = np.zeros(3); nacc = 0
    hw = W / HB
    nsplit = nmerge = 0
    for sw in range(sweeps):
        pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
        jumps, ss2, ndraw = ffbs(c, step, lab == 0, phi, sbin, nsteps, Lq, pri, p,
                                 rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx)
        nfree = gibbs(t, c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol,
                      rng.uniform(size=N), rng.uniform(size=N), pchild, T, Bu, muu, cu, gu,
                      ev_t, ev_n, ev_b, bk, bkn, free, nfree, use_u)
        alive = ev_n > 0
        if use_u:
            move_events(t, lab, par, ev_t, ev_n, ev_b, bk, bkn, alive, cu, gu, Bu.sum(), T,
                        rng.uniform(size=ECAP), rng.uniform(size=ECAP))
            nfree, nsplit, nmerge = block_moves(t, c, step, binidx, Lq, Lidx, phi, A, cpar, gpar, pcount, lab, par,
                                                nfol, T, Bu, muu, cu, gu, ev_t, ev_n, ev_b, bk, bkn, free, nfree,
                                                rng.permutation(N), rng.uniform(size=(N, 64)),
                                                rng.uniform(size=N), rng.uniform(size=N))
            alive = ev_n > 0
        # ---- M-step
        sigma = float(np.sqrt(ss2 / ndraw)); p = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lq[Lidx[i]] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            res = minimize(kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], cb[c == j]), method="L-BFGS-B",
                           bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))], options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        M = masses(c, cb, cpar, gpar)
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        A = cnt / np.maximum(M[None, :], 1e-12)
        if use_u:
            uc = lab == 3
            nplus = int(alive.sum())
            Ni = np.bincount(c[uc], minlength=D).astype(float)
            if nplus > 0:
                S = ztp_S(Ni.sum() / nplus)
                Bu = Ni * (1.0 - np.exp(-S)) / nplus
                muu = nplus / (T * (1.0 - np.exp(-S)))
                lu = t[uc] - ev_t[par[uc]]
                if len(lu) >= 5:
                    res = minimize(kernel_obj, np.log([cu, gu]), args=(lu, T - ev_t[alive]), method="L-BFGS-B",
                                   bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                                   options={"maxiter": 30})
                    cu, gu = np.exp(res.x)
        fo = lab == 1; pf = par[fo]
        hist = np.bincount(nfol[bg], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pcount = hist / hist.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        if sw >= burn:
            accA += A; accF += np.bincount(c, weights=pchild, minlength=D) / n; accB += Bu
            accU += [muu, cu, gu]; nacc += 1
    A = accA / nacc
    return dict(A=A.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=(accF / nacc).round(4).tolist(),
                B=(accB / nacc).round(4).tolist(), mu_u=float(accU[0] / nacc), c_u=float(accU[1] / nacc),
                g_u=float(accU[2] / nacc), c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(),
                pcount=pcount.round(3).tolist(), sigma=round(sigma, 3), dwell=round(DT / p, 1),
                un_share=float((lab == 3).mean()), n_events=int((ev_n > 0).sum()),
                moves=[int(nsplit), int(nmerge)])


def estimate(data_dir):
    est = fit(data_dir)
    A = np.where(np.asarray(est["A"]) < 1e-4, 0.0, np.asarray(est["A"]))
    f = np.clip(np.asarray(est["f"]), 0.0, 1.0)
    return {"response_matrix": [[float(x) for x in row] for row in A.round(6)],
            "response_fraction": [float(x) for x in f.round(6)]}


def main_eval(args):
    """Development CLI: python estimate.py DATA_DIR OUT.json [--no-unrec] [--sweeps N] [--seed S]."""
    use_u = "--no-unrec" not in args
    sweeps = int(args[args.index("--sweeps") + 1]) if "--sweeps" in args else 400
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 0
    t_start = time.time()
    est = fit(args[0], sweeps=sweeps, seed=seed, use_u=use_u)
    est["seconds"] = round(time.time() - t_start, 1)
    try:
        tr = json.load(open(f"{args[0]}/truth.json"))
        A0 = np.asarray(tr["response_matrix"]); A1 = np.asarray(est["A"])
        un = tr["unrecorded"] if "unrecorded" in tr else tr["spec"]["un"]
        est["err"] = dict(maxA=float(np.abs(A1 - A0).max()), drho=est["rho"] - tr["spectral_radius"],
                          df=(np.asarray(est["f"]) - tr["response_fraction"]).round(4).tolist(),
                          dB=(np.asarray(est["B"]) - un["B"]).round(4).tolist())
    except FileNotFoundError:
        pass
    with open(args[1], "w") as fh:
        json.dump(est, fh, indent=1)
    print(args[0], json.dumps(est.get("err")), est["seconds"], "s")


if __name__ == "__main__":
    if "--data-dir" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--data-dir", required=True)
        ap.add_argument("--output", required=True)
        a = ap.parse_args()
        out = estimate(a.data_dir)
        with open(a.output, "w") as fh:
            json.dump(out, fh, indent=1)
    else:
        main_eval(sys.argv[1:])
