"""Prototype reference (task 392869): stochastic EM over the latent decision structure with role-dependent
responses. Labels: 0 exogenous primary, 1 follow-on trade of an earlier primary within 2 s, 2 evoked primary of an
earlier trade within 600 s. A trade evokes with BP if it is a primary trade (label 0 or 2), BL if follow-on.
Changing a trade's role changes the likelihood of the decisions it evoked (factor prod_i B[i,j]^n_i exp(-sum_i
B[i,j] G)), which the Gibbs update includes. --pooled ties BL = BP (#393492's model).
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
NMAX = 15
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9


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
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (1.0 - (1.0 + s / cc) ** (-gg)) / z


@njit(cache=False)
def ffbs(c, step, isbg, phi, sbin, nsteps, Lq, pri, p, u_jump, u_pick, Lidx, uselevel):
    Qn = Lq.shape[0]
    logL = np.log(Lq)
    cnt = np.zeros((D, nsteps))
    for k in range(c.shape[0]):
        if isbg[k]:
            cnt[c[k], step[k]] += 1.0
    jumps = 0.0; ss2 = 0.0; ndraw = 0.0
    if not uselevel:
        mid = Qn // 2
        for i in range(D):
            for t in range(nsteps):
                Lidx[i, t] = mid
        return 0.0, 0.0, 1.0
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
def gibbs(c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, BP, BL, Gm, cpar, gpar, pcount, q, h, lab, par, nfol, nch,
          u, pchild, useburst):
    N = c.shape[0]; hw = W / HB
    R = np.zeros(NMAX + 1)
    for n in range(NMAX):
        R[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    lBP = np.log(np.maximum(BP, 1e-12)); lBL = np.log(np.maximum(BL, 1e-12))
    wbuf = np.zeros(8192); kind = np.zeros(8192, np.int64); who = np.zeros(8192, np.int64)
    for k in range(N):
        primary_only = nfol[k] > 0
        if lab[k] == 1:
            nfol[par[k]] -= 1
        elif lab[k] == 2:
            nch[par[k], c[k]] -= 1
        i = c[k]
        # role factor for k as a follow-on trade relative to k as a primary trade
        lr = 0.0
        for a in range(D):
            lr += nch[k, a] * (lBL[a, i] - lBP[a, i]) - (BL[a, i] - BP[a, i]) * Gm[k]
        rfac = np.exp(min(lr, 700.0))
        wbuf[0] = Lq[Lidx[i, step[k]]] * phi[i, binidx[k]] * pcount[0]; kind[0] = 0; who[0] = -1
        tot = wbuf[0]; tch = 0.0
        m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 8190:
                break
            l = pl[pp]; j = c[l]
            Bv = BL[i, j] if lab[l] == 1 else BP[i, j]
            v = Bv * gdens(lag[pp], cpar[j], gpar[j]) * pcount[0]
            wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; tch += v; m += 1
            if useburst and (not primary_only) and lag[pp] <= W and lag[pp] > 0.0 and lab[l] != 1 and nfol[l] < NMAX:
                b = min(int(lag[pp] / hw), HB - 1)
                v = R[nfol[l]] * q[j, i] * h[b] / hw * rfac
                wbuf[m] = v; kind[m] = 1; who[m] = l; tot += v
                if lab[l] == 2:
                    tch += v
                m += 1
        pchild[k] = tch / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += wbuf[r]
            if x <= acc:
                s = r; break
        lab[k] = kind[s]; par[k] = who[s]
        if kind[s] == 1:
            nfol[who[s]] += 1
        elif kind[s] == 2:
            nch[who[s], i] += 1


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
def gmass(c, cb, cpar, gpar, out):
    for l in range(c.shape[0]):
        out[l] = gcdf(cb[l], cpar[c[l]], gpar[c[l]])


def fit(data_dir, sweeps=300, seed=0, pooled=False, uselevel=True, useburst=True, followzero=False):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/trades.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    N = len(t); T = t1 - t0
    nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    kptr, pl, lag = make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    BP = np.full((D, D), 0.1); BL = np.full((D, D), 0.1)
    cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.4 * n / T)[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    nch = np.zeros((N, D), np.int64)
    Lidx = np.zeros((D, nsteps), np.int64)
    pchild = np.zeros(N); Gm = np.zeros(N)
    burn = sweeps // 2
    acc = dict(BP=np.zeros((D, D)), BL=np.zeros((D, D)), C=np.zeros((D, D)), f=np.zeros(D), R=0.0, fop=0.0)
    nacc = 0
    hw = W / HB
    for sw in range(sweeps):
        pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
        jumps, ss2, ndraw = ffbs(c, step, lab == 0, phi, sbin, nsteps, Lq, pri, p,
                                 rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx, uselevel)
        gmass(c, cb, cpar, gpar, Gm)
        gibbs(c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, BP, BL, Gm, cpar, gpar, pcount, q, h, lab, par, nfol, nch,
              rng.uniform(size=N), pchild, useburst)
        if uselevel:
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
        gmass(c, cb, cpar, gpar, Gm)
        isF = lab == 1
        froleL = isF[pc]
        cntP = np.zeros((D, D)); np.add.at(cntP, (c[ch][~froleL], c[pc][~froleL]), 1.0)
        cntL = np.zeros((D, D)); np.add.at(cntL, (c[ch][froleL], c[pc][froleL]), 1.0)
        MP = np.bincount(c[~isF], weights=Gm[~isF], minlength=D)
        ML = np.bincount(c[isF], weights=Gm[isF], minlength=D)
        if pooled:
            BP = (cntP + cntL) / np.maximum((MP + ML)[None, :], 1e-12); BL = BP.copy()
        else:
            BP = cntP / np.maximum(MP[None, :], 1e-12); BL = cntL / np.maximum(ML[None, :], 1e-12)
            if followzero:
                BL = np.full((D, D), 1e-9)
        prim = ~isF
        fo = isF; pf = par[fo]
        hist = np.bincount(nfol[prim], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pcount = hist / hist.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        if sw >= burn:
            En = float((np.arange(NMAX + 1) * pcount).sum())
            C = En * q.T
            acc["BP"] += BP; acc["BL"] += BL; acc["C"] += C
            acc["R"] += float(max(abs(np.linalg.eigvals(BP + BL @ C))))
            acc["f"] += np.bincount(c, weights=pchild, minlength=D) / n
            acc["fop"] += float(froleL.mean()) if len(froleL) else 0.0
            nacc += 1
    out = {k: (v / nacc) for k, v in acc.items()}
    BPm, BLm, Cm = out["BP"], out["BL"], out["C"]
    return dict(BP=BPm.round(4).tolist(), BL=BLm.round(4).tolist(), C=Cm.round(4).tolist(),
                R=float(max(abs(np.linalg.eigvals(BPm + BLm @ Cm)))), R_avg=out["R"], f=out["f"].round(4).tolist(),
                fop=out["fop"], c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(), sigma=round(sigma, 3),
                dwell=round(DT / p, 1), follower_share=float((lab == 1).mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--sweeps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pooled", action="store_true")
    ap.add_argument("--nolevel", action="store_true")
    ap.add_argument("--noburst", action="store_true")
    ap.add_argument("--followzero", action="store_true")
    a = ap.parse_args()
    s = time.time()
    r = fit(a.data_dir, a.sweeps, a.seed, a.pooled, not a.nolevel, not a.noburst, a.followzero)
    r["seconds"] = round(time.time() - s, 1)
    with open(a.output, "w") as fh:
        json.dump(r, fh, indent=1)
