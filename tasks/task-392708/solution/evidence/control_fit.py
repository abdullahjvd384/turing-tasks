"""Kill-fast prototype of storage-selected-cascades, shipped for the science controls (science_controls.py).
#393534's stochastic EM with several treatments of the discarded segments:

  win   stored segments only; the unobserved time is treated as silent history (pairs across a gap are kept,
        compensators and the level likelihood only over stored time). The natural default.
  mar   discarded segments imputed every sweep from the model given the past, WITHOUT the storage constraint
        (missing-at-random gaps), Metropolis-Hastings correction for the calls they evoke later.
  full  as mar, but every imputed segment must hold fewer than KMIN calls (the storage rule): the exact
        observed-data likelihood by data augmentation (the reference's method).
  cnomh full without the MH step (every constrained proposal accepted).
  winint win, response fraction averaged over the calls with a full 600-s stored history only.

usage: python fit.py DATA_DIR MODE [--sweeps N] [--seed S] [--out FILE]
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
NTRY = 20


@njit(cache=False)
def gdens(s, cc, gg):
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (gg / cc) * (1.0 + s / cc) ** (-(1.0 + gg)) / z


@njit(cache=False)
def gcdf(s, cc, gg):
    if s <= 0.0:
        return 0.0
    if s >= L_CUT:
        return 1.0
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (1.0 - (1.0 + s / cc) ** (-gg)) / z


@njit(cache=False)
def ginv(u, cc, gg):
    """Inverse of gcdf (u in [0, 1])."""
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return cc * ((1.0 - u * z) ** (-1.0 / gg) - 1.0)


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
def ffbs(c, step, isbg, phi, sbin, obs, nsteps, Lq, pri, p, u_jump, u_pick, Lidx):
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
            Ph = phi[i, sbin[t]] * DT * obs[t]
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
def gibbs(c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol, u, pchild):
    N = c.shape[0]; hw = W / HB
    R = np.zeros(NMAX + 1)
    for n in range(NMAX):
        R[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    wbuf = np.zeros(4096); kind = np.zeros(4096, np.int64); who = np.zeros(4096, np.int64)
    for k in range(N):
        if lab[k] == 0 and nfol[k] > 0:
            pchild[k] = 0.0
            continue
        if lab[k] == 1 and par[k] >= 0:
            nfol[par[k]] -= 1
        i = c[k]
        wbuf[0] = Lq[Lidx[i, step[k]]] * phi[i, binidx[k]] * pcount[0]; kind[0] = 0; who[0] = -1
        tot = wbuf[0]; tch = 0.0
        m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 4094:
                break
            l = pl[pp]; j = c[l]
            v = A[i, j] * gdens(lag[pp], cpar[j], gpar[j])
            wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; tch += v; m += 1
            if lag[pp] <= W and lag[pp] > 0.0 and lab[l] == 0 and nfol[l] < NMAX:
                b = min(int(lag[pp] / hw), HB - 1)
                v = R[nfol[l]] * q[j, i] * h[b] / hw
                wbuf[m] = v; kind[m] = 1; who[m] = l; tot += v; m += 1
        pchild[k] = tch / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += wbuf[r]
            if x <= acc:
                s = r; break
        lab[k] = kind[s]; par[k] = who[s]
        if kind[s] == 1:
            nfol[who[s]] += 1


@njit(cache=False)
def masses_iv(own_c, lo, hi, cpar, gpar):
    M = np.zeros(D)
    for r in range(own_c.shape[0]):
        j = own_c[r]
        M[j] += gcdf(hi[r], cpar[j], gpar[j]) - gcdf(lo[r], cpar[j], gpar[j])
    return M


@njit(cache=False)
def kernel_obj(x, lags_j, lo_j, hi_j):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for s in lags_j:
        v += np.log(max(gdens(s, cc, gg), 1e-300))
    M = 0.0
    for r in range(lo_j.shape[0]):
        M += gcdf(hi_j[r], cc, gg) - gcdf(lo_j[r], cc, gg)
    return -(v - lags_j.shape[0] * np.log(M))


# ---------------------------------------------------------------- imputation of discarded segments
@njit(cache=False)
def _poisson(lam):
    return np.random.poisson(lam) if lam > 0.0 else 0


@njit(cache=False)
def propose(s, SEG, T2, C2, N2, Lq, Lidx, phi, sbin_seg, A, cpar, gpar, pcount, q, h, cap,
            pt, pc, plab, ppar, nb):
    """Simulate segment s from the model given the past (segments s-1, s-2). Returns the count
    (or cap + 1 if it overflows). Parents: >= 0 encoded past call (seg * CAPS + slot), or -(1 + local)."""
    a = s * SEG; b = a + SEG
    CAPS = T2.shape[1]
    n = 0
    cumP = np.cumsum(pcount)
    cumh = np.cumsum(h)
    # exogenous calls and their clusters
    for i in range(D):
        for st in range(int(SEG / DT)):
            gstep = int(a / DT) + st
            lam = Lq[Lidx[i, gstep]] * phi[i, sbin_seg[st]] * DT
            m = _poisson(lam)
            for r in range(m):
                if n >= cap:
                    return cap + 1
                t0 = a + st * DT + np.random.random() * DT
                lead = n
                pt[n] = t0; pc[n] = i; plab[n] = 0; ppar[n] = -1; n += 1
                uu = np.random.random(); nf = 0
                while nf < NMAX and uu > cumP[nf]:
                    nf += 1
                for f in range(nf):
                    u2 = np.random.random(); j = 0
                    acc = 0.0
                    for jj in range(D):
                        acc += q[i, jj]
                        if u2 <= acc:
                            j = jj; break
                    u3 = np.random.random(); bb = 0
                    while bb < HB - 1 and u3 > cumh[bb]:
                        bb += 1
                    tf = t0 + (bb + np.random.random()) * W / HB
                    if tf < b:
                        if n >= cap:
                            return cap + 1
                        pt[n] = tf; pc[n] = j; plab[n] = 1; ppar[n] = -(1 + lead); n += 1
    # responses to the past
    for sp in range(max(s - nb, 0), s):
        for slot in range(N2[sp]):
            tl = T2[sp, slot]; j = C2[sp, slot]
            G0 = gcdf(a - tl, cpar[j], gpar[j]); G1 = gcdf(b - tl, cpar[j], gpar[j])
            for i in range(D):
                m = _poisson(A[i, j] * (G1 - G0))
                for r in range(m):
                    if n >= cap:
                        return cap + 1
                    uu = G0 + np.random.random() * (G1 - G0)
                    pt[n] = tl + ginv(uu, cpar[j], gpar[j]); pc[n] = i; plab[n] = 2
                    ppar[n] = sp * CAPS + slot; n += 1
    # cascades inside the segment
    k = 0
    while k < n:
        j = pc[k]; tk = pt[k]
        G1 = gcdf(b - tk, cpar[j], gpar[j])
        for i in range(D):
            m = _poisson(A[i, j] * G1)
            for r in range(m):
                if n >= cap:
                    return cap + 1
                pt[n] = tk + ginv(np.random.random() * G1, cpar[j], gpar[j]); pc[n] = i; plab[n] = 2
                ppar[n] = -(1 + k); n += 1
        k += 1
    return n


@njit(cache=False)
def seg_effect(s, tk, ck, T2, C2, N2, A, cpar, gpar):
    v = 0.0
    for slot in range(N2[s]):
        lg = tk - T2[s, slot]
        if lg > 0.0 and lg <= L_CUT:
            j = C2[s, slot]
            v += A[ck, j] * gdens(lg, cpar[j], gpar[j])
    return v


@njit(cache=False)
def impute(disc, nseg, SEG, Tend, kmin, constrained, T2, C2, LAB2, PAR2, NF2, N2, Lq, Lidx, phi, sbin,
           A, cpar, gpar, pcount, q, h, seed, use_mh, nb):
    np.random.seed(seed)
    CAPS = T2.shape[1]
    cap = CAPS - 1
    if constrained:
        cap = min(cap, kmin - 1)
    pt = np.zeros(CAPS + 1); pc = np.zeros(CAPS + 1, np.int64)
    plab = np.zeros(CAPS + 1, np.int64); ppar = np.zeros(CAPS + 1, np.int64)
    nst = int(SEG / DT)
    sbin_seg = np.zeros(nst, np.int64)
    R = np.zeros(NMAX + 1)
    for n in range(NMAX):
        R[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    hw = W / HB
    nacc = 0; nprop = 0; nfail = 0
    for di in range(disc.shape[0]):
        s = disc[di]
        a = s * SEG; b = a + SEG
        for st in range(nst):
            sbin_seg[st] = sbin[int(a / DT) + st]
        n = cap + 1
        for tr in range(NTRY):
            n = propose(s, SEG, T2, C2, N2, Lq, Lidx, phi, sbin_seg, A, cpar, gpar, pcount, q, h, cap,
                        pt, pc, plab, ppar, nb)
            if n <= cap:
                break
        if n > cap:
            nfail += 1
            continue
        nprop += 1
        # MH ratio over the later calls (segments s+1, s+2)
        lr = 0.0
        for sf in range(s + 1, min(s + nb + 1, nseg)):
            for slot in range(N2[sf]):
                tk = T2[sf, slot]
                if tk - b >= L_CUT:
                    continue
                lb = LAB2[sf, slot]
                if lb == 0 and NF2[sf, slot] > 0:
                    continue
                if lb == 1 and PAR2[sf, slot] >= 0 and PAR2[sf, slot] // CAPS != s:
                    continue
                ck = C2[sf, slot]
                rest = Lq[Lidx[ck, min(int(tk / DT), Lidx.shape[1] - 1)]] * phi[ck, sbin[min(int(tk / DT), sbin.shape[0] - 1)]] * pcount[0]
                for so in range(max(sf - nb, 0), sf + 1):
                    if so == s:
                        continue
                    for o in range(N2[so]):
                        to = T2[so, o]
                        lg = tk - to
                        if lg <= 0.0 or lg > L_CUT:
                            continue
                        j = C2[so, o]
                        rest += A[ck, j] * gdens(lg, cpar[j], gpar[j])
                        if lg <= W and LAB2[so, o] == 0 and NF2[so, o] < NMAX:
                            bb = min(int(lg / hw), HB - 1)
                            rest += R[NF2[so, o]] * q[j, ck] * h[bb] / hw
                old = seg_effect(s, tk, ck, T2, C2, N2, A, cpar, gpar)
                new = 0.0
                for r in range(n):
                    lg = tk - pt[r]
                    if lg > 0.0 and lg <= L_CUT:
                        new += A[ck, pc[r]] * gdens(lg, cpar[pc[r]], gpar[pc[r]])
                lr += np.log(rest + new) - np.log(rest + old)
        comp_old = 0.0
        for slot in range(N2[s]):
            j = C2[s, slot]; tl = T2[s, slot]
            m = gcdf(Tend - tl, cpar[j], gpar[j]) - gcdf(b - tl, cpar[j], gpar[j])
            for i in range(D):
                comp_old += A[i, j] * m
        comp_new = 0.0
        for r in range(n):
            j = pc[r]; tl = pt[r]
            m = gcdf(Tend - tl, cpar[j], gpar[j]) - gcdf(b - tl, cpar[j], gpar[j])
            for i in range(D):
                comp_new += A[i, j] * m
        lr -= comp_new - comp_old
        if not use_mh:
            lr = 0.0
        if np.log(np.random.random()) < lr:
            nacc += 1
            # sort the proposal by time, remap local parents
            o = np.argsort(pt[:n])
            inv = np.empty(n, np.int64)
            for r in range(n):
                inv[o[r]] = r
            for r in range(n):
                src = o[r]
                T2[s, r] = pt[src]; C2[s, r] = pc[src]; LAB2[s, r] = plab[src]; NF2[s, r] = 0
                pp = ppar[src]
                if pp < 0:
                    PAR2[s, r] = s * CAPS + inv[-pp - 1]
                else:
                    PAR2[s, r] = pp
            for r in range(n):
                if LAB2[s, r] == 1:
                    NF2[s, PAR2[s, r] - s * CAPS] += 1
            N2[s] = n
            # later calls that pointed into the old content are re-labelled exogenous (re-sampled next sweep)
            for sf in range(s + 1, min(s + nb + 1, nseg)):
                for slot in range(N2[sf]):
                    pp = PAR2[sf, slot]
                    if pp >= 0 and pp // CAPS == s:
                        LAB2[sf, slot] = 0; PAR2[sf, slot] = -1
    return nacc, nprop, nfail


def fit(data_dir, mode, sweeps=300, seed=0, a0=0.1):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/calls.csv")
    sg = pd.read_csv(f"{data_dir}/segments.csv")
    sto = pd.read_csv(f"{data_dir}/storage.csv")
    T = float(sto["record_end"].iloc[0]); SEG = float(sto["segment_length"].iloc[0])
    kmin = int(sto["min_calls"].iloc[0])
    nseg = int(round(T / SEG))
    nb = int(np.ceil(L_CUT / SEG - 1e-9))
    kept = np.zeros(nseg, bool)
    kept[np.round(sg["start"].to_numpy(float) / SEG).astype(int)] = True
    to = ev["time"].to_numpy(float); co = ev["species"].to_numpy(np.int64)
    o = np.argsort(to, kind="stable"); to, co = to[o], co[o]
    nsteps = int(T / DT)
    sbin = ((((np.arange(nsteps) + 0.5) * DT) % DAY) / 3600.0).astype(np.int64) % K
    obs_step = np.repeat(kept.astype(float), int(SEG / DT))
    segof = np.minimum((to / SEG).astype(np.int64), nseg - 1)
    nobs_seg = np.bincount(segof, minlength=nseg)
    CAPS = int(max(nobs_seg.max(), 64 if mode == "mar" else kmin)) + 1
    T2 = np.zeros((nseg, CAPS)); C2 = np.zeros((nseg, CAPS), np.int64)
    LAB2 = np.zeros((nseg, CAPS), np.int64); PAR2 = np.full((nseg, CAPS), -1, np.int64)
    NF2 = np.zeros((nseg, CAPS), np.int64); N2 = np.zeros(nseg, np.int64)
    OBS2 = np.zeros((nseg, CAPS), bool)
    start = np.r_[0, np.cumsum(nobs_seg)]
    for s in np.flatnonzero(nobs_seg):
        m = nobs_seg[s]
        T2[s, :m] = to[start[s]:start[s + 1]]; C2[s, :m] = co[start[s]:start[s + 1]]
        N2[s] = m; OBS2[s, :m] = True
    disc = np.flatnonzero(~kept).astype(np.int64)
    # stretch start of every kept segment (for winint)
    sstart = np.zeros(nseg)
    for s_ in range(nseg):
        sstart[s_] = sstart[s_ - 1] if (s_ > 0 and kept[s_] and kept[s_ - 1]) else s_ * SEG
    interior = OBS2 & ((T2 - sstart[:, None]) >= L_CUT)
    n_obs = np.bincount(co, minlength=D).astype(float)
    stored_time = kept.sum() * SEG
    A = np.full((D, D), a0); cpar = np.full(D, 6.0 if a0 <= 0.15 else 15.0); gpar = np.full(D, 0.6 if a0 <= 0.15 else 0.45)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.6 * n_obs / stored_time)[:, None], K, 1)
    if mode == "full":   # the discarded segments are quieter: start their level lower
        pass
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    Lidx = np.full((D, nsteps), Q // 2, np.int64)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); nacc = 0
    hw = W / HB
    stats = []
    t_start = time.time()
    for sw in range(sweeps):
        if mode in ("mar", "full", "cnomh"):
            ia, ip, iff = impute(disc, nseg, SEG, T, kmin, mode != "mar", T2, C2, LAB2, PAR2, NF2, N2, Lq, Lidx,
                                 phi, sbin, A, cpar, gpar, pcount, q, h, int(rng.integers(1 << 30)),
                                 mode != "cnomh", nb)
            stats.append((ia, ip, iff))
        # flatten (segment order is time order; within a segment sort by time)
        idx_s, idx_j = [], []
        for s in range(nseg):
            m = N2[s]
            if m:
                oo = np.argsort(T2[s, :m], kind="stable")
                idx_s.append(np.full(m, s)); idx_j.append(oo)
        fs = np.concatenate(idx_s); fj = np.concatenate(idx_j)
        t = T2[fs, fj]; c = C2[fs, fj]; isobs = OBS2[fs, fj]
        enc = fs * CAPS + fj
        pos = np.full(nseg * CAPS, -1, np.int64); pos[enc] = np.arange(len(t))
        lab = LAB2[fs, fj].copy(); pe = PAR2[fs, fj]
        par = np.where(pe >= 0, pos[np.maximum(pe, 0)], -1)
        bad = (lab != 0) & (par < 0)
        lab[bad] = 0
        nfol = np.zeros(len(t), np.int64)
        fo = (lab == 1)
        np.add.at(nfol, par[fo], 1)
        # followers must follow a leader (lab 0) within W
        N = len(t)
        step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
        binidx = ((t % DAY) / 3600.0).astype(np.int64) % K
        kptr, pl, lag = make_pairs(t)
        pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
        obs_ff = obs_step if mode in ("win", "winint") else np.ones(nsteps)
        jumps, ss2, ndraw = ffbs(c, step, lab == 0, phi, sbin, obs_ff, nsteps, Lq, pri, p,
                                 rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx)
        pchild = np.zeros(N)
        gibbs(c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol,
              rng.uniform(size=N), pchild)
        # write labels back
        LAB2[fs, fj] = lab; PAR2[fs, fj] = np.where(par >= 0, enc[np.maximum(par, 0)], -1); NF2[fs, fj] = nfol
        # ---- M-step
        sigma = float(np.sqrt(ss2 / ndraw)); p = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lq[Lidx[i]] * DT * obs_ff)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        # exposure intervals of every call's kernel (lag bounds)
        if mode in ("win", "winint"):
            own, lo, hi = [], [], []
            for d in range(nb + 1):
                sg_ = np.minimum(fs + d, nseg - 1)
                ok = kept[sg_] & (fs + d < nseg)
                a_ = sg_ * SEG; b_ = a_ + SEG
                l0 = np.maximum(a_ - t, 0.0); l1 = np.minimum(b_ - t, L_CUT)
                ok &= l1 > l0
                own.append(c[ok]); lo.append(l0[ok]); hi.append(l1[ok])
            own = np.concatenate(own); lo = np.concatenate(lo); hi = np.concatenate(hi)
        else:
            own = c; lo = np.zeros(N); hi = np.minimum(T - t, L_CUT)
        ch = lab == 2
        pc_ = par[ch]; lagc = t[ch] - t[pc_]
        for j in range(D):
            sel = c[pc_] == j
            if sel.sum() < 5:
                continue
            res = minimize(kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], lo[own == j], hi[own == j]),
                           method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                           options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        M = masses_iv(own, lo, hi, cpar, gpar)
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc_]), 1.0)
        A = cnt / np.maximum(M[None, :], 1e-12)
        fo = lab == 1; pf = par[fo]
        hist = np.bincount(nfol[bg], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pcount = hist / hist.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        if sw >= burn:
            accA += A
            if mode == "winint":   # fraction from calls with a complete 600-s stored history only
                sel = isobs & interior[fs, fj]
                accF += np.bincount(c[sel], weights=pchild[sel], minlength=D) / np.bincount(c[sel], minlength=D)
            else:
                accF += np.bincount(c[isobs], weights=pchild[isobs], minlength=D) / n_obs
            nacc += 1
        if sw % 50 == 0:
            print(sw, round(time.time() - t_start, 1), "rho", round(float(max(abs(np.linalg.eigvals(A)))), 3),
                  "N", N, "imp", stats[-1] if stats else None, flush=True)
    A = accA / nacc; f = accF / nacc
    return dict(A=A.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=f.round(4).tolist(),
                c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(), pcount=pcount.round(3).tolist(),
                sigma=round(sigma, 3), dwell=round(DT / p, 1), secs=round(time.time() - t_start, 1),
                imp_last=list(stats[-1]) if stats else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir"); ap.add_argument("mode", choices=["win", "mar", "full", "cnomh", "winint"])
    ap.add_argument("--sweeps", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out"); ap.add_argument("--a0", type=float, default=0.1)
    a = ap.parse_args()
    est = fit(a.data_dir, a.mode, a.sweeps, a.seed, a.a0)
    tr = json.load(open(f"{a.data_dir}/truth.json"))
    At = np.asarray(tr["A"]); Ae = np.asarray(est["A"])
    err = dict(maxA=float(np.abs(Ae - At).max()), drho=est["rho"] - tr["rho"],
               df=(np.asarray(est["f"]) - np.asarray(tr["f"])).round(4).tolist())
    rec = dict(data=a.data_dir, mode=a.mode, sweeps=a.sweeps, seed=a.seed, a0=a.a0, est=est, err=err)
    print(json.dumps(err))
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
