"""Kill-fast prototype SEM for #380007: bursts with cause inheritance, fertility by cause (mode 'two') or shared
(mode 'one', the #393492 model). Per-instrument Markov-jump level (prototype only). usage: sem.py DIR MODE [SWEEPS]"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

D = 3
CUT = 600.0
DAY = 86400.0
DT = 60.0
K = 24
Q = 41
WL, WH = 0.0085, 2.0015
HB = 8
NMAX = 15


@njit(cache=False)
def pairs(t):
    N = t.shape[0]
    kp = np.zeros(N + 1, np.int64); p = 0
    for k in range(N):
        while t[k] - t[p] > CUT:
            p += 1
        kp[k + 1] = kp[k] + (k - p)
    pl = np.zeros(kp[N], np.int64); lg = np.zeros(kp[N]); x = 0; p = 0
    for k in range(N):
        while t[k] - t[p] > CUT:
            p += 1
        for l in range(p, k):
            pl[x] = l; lg[x] = t[k] - t[l]; x += 1
    fe = np.zeros(N, np.int64); e = 0
    for k in range(N):
        if e < k + 1:
            e = k + 1
        while e < N and t[e] - t[k] <= WH:
            e += 1
        fe[k] = e
    return kp, pl, lg, fe


@njit(cache=False)
def gpdf(s, c, g):
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    return (g / c) * (1.0 + s / c) ** (-(1.0 + g)) / z


@njit(cache=False)
def gcdf(s, c, g):
    if s >= CUT:
        return 1.0
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    return (1.0 - (1.0 + s / c) ** (-g)) / z


@njit(cache=False)
def fert(m, z, c, nch, G, B0, B1):
    v = 0.0
    j = c[m]
    for i in range(D):
        b = B0[i, j] if z == 0 else B1[i, j]
        b = max(b, 1e-12)
        v += nch[m, i] * np.log(b) - b * G[m]
    return v


@njit(cache=False)
def ffbs(c, step, isbg, phi, sbin, nst, Lq, pri, p, ua, ub, uc, Lidx):
    Qn = Lq.shape[0]; logL = np.log(Lq)
    cnt = np.zeros((D, nst))
    for k in range(c.shape[0]):
        if isbg[k]:
            cnt[c[k], step[k]] += 1.0
    jumps = 0.0; ss2 = 0.0; nd = 0.0
    al = np.zeros((nst, Qn))
    for i in range(D):
        for t in range(nst):
            Ph = phi[i, sbin[t]] * DT; mx = -1e300
            for q in range(Qn):
                v = cnt[i, t] * logL[q] - Lq[q] * Ph; al[t, q] = v
                if v > mx:
                    mx = v
            for q in range(Qn):
                al[t, q] = np.exp(al[t, q] - mx)
        tot = 0.0
        for q in range(Qn):
            al[0, q] *= pri[q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        for t in range(1, nst):
            tot = 0.0
            for q in range(Qn):
                al[t, q] *= (1.0 - p) * al[t - 1, q] + p * pri[q]; tot += al[t, q]
            for q in range(Qn):
                al[t, q] /= tot
        u = ua[i]; acc = 0.0; cur = Qn - 1
        for q in range(Qn):
            acc += al[nst - 1, q]
            if u <= acc:
                cur = q; break
        Lidx[i, nst - 1] = cur
        for t in range(nst - 2, -1, -1):
            stay = (1.0 - p) * al[t, cur]; jmp = p * pri[cur]
            if ub[i, t] < jmp / (jmp + stay):
                jumps += 1.0; ss2 += logL[cur] ** 2; nd += 1.0
                u = uc[i, t]; acc = 0.0; nq = Qn - 1
                for q in range(Qn):
                    acc += al[t, q]
                    if u <= acc:
                        nq = q; break
                cur = nq
            Lidx[i, t] = cur
        ss2 += logL[Lidx[i, 0]] ** 2; nd += 1.0
    return jumps, ss2, nd


@njit(cache=False)
def sweep(t, c, step, hb, kp, pl, lg, fe, Lq, Lidx, phi, B0, B1, kc, kg, pc, q, h, G,
          lab, par, nfol, nch, typ, u, pend):
    N = c.shape[0]; hw = (WH - WL) / HB
    R = np.zeros(NMAX + 1)
    for n in range(NMAX):
        R[n] = (n + 1) * pc[n + 1] / max(pc[n], 1e-300)
    lw = np.zeros(16384); kind = np.zeros(16384, np.int64); who = np.zeros(16384, np.int64); zz = np.zeros(16384, np.int64)
    mem = np.zeros(64, np.int64)
    for k in range(N):
        i = c[k]
        if lab[k] == 1:
            nfol[par[k]] -= 1
        elif lab[k] == 2:
            nch[par[k], i] -= 1
        # members of k's decision if k leads followers
        nm = 1; mem[0] = k
        for x in range(k + 1, fe[k]):
            if lab[x] == 1 and par[x] == k and nm < 64:
                mem[nm] = x; nm += 1
        lead = nm > 1
        F0 = 0.0; F1 = 0.0
        for a in range(nm):
            F0 += fert(mem[a], 0, c, nch, G, B0, B1); F1 += fert(mem[a], 1, c, nch, G, B0, B1)
        m = 0
        lw[m] = np.log(max(Lq[Lidx[i, step[k]]] * phi[i, hb[k]] * pc[0], 1e-300)) + F0; kind[m] = 0; who[m] = -1; zz[m] = 0; m += 1
        for pp in range(kp[k], kp[k + 1]):
            if m >= 16380:
                break
            l = pl[pp]; j = c[l]
            b = B0[i, j] if typ[l] == 0 else B1[i, j]
            if b > 0.0:
                lw[m] = np.log(b * gpdf(lg[pp], kc[j], kg[j]) * pc[0]) + F1; kind[m] = 2; who[m] = l; zz[m] = 1; m += 1
            if (not lead) and lg[pp] > WL and lg[pp] <= WH and lab[l] != 1 and nfol[l] < NMAX:
                bb = min(int((lg[pp] - WL) / hw), HB - 1)
                v = R[nfol[l]] * q[j, i] * h[bb] / hw
                if v > 0.0:
                    lw[m] = np.log(v) + (F0 if typ[l] == 0 else F1); kind[m] = 1; who[m] = l; zz[m] = typ[l]; m += 1
        mx = -1e300
        for r in range(m):
            if lw[r] > mx:
                mx = lw[r]
        tot = 0.0; te = 0.0
        for r in range(m):
            w = np.exp(lw[r] - mx); lw[r] = w; tot += w
            if zz[r] == 1:
                te += w
        pend[k] = te / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += lw[r]
            if x <= acc:
                s = r; break
        lab[k] = kind[s]; par[k] = who[s]; typ[k] = zz[s]
        if kind[s] == 1:
            nfol[who[s]] += 1
        elif kind[s] == 2:
            nch[who[s], i] += 1
        for a in range(1, nm):
            typ[mem[a]] = typ[k]


@njit(cache=False)
def kobj(x, lags, Es):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for s in lags:
        v += np.log(max(gpdf(s, cc, gg), 1e-300))
    return -v


def kernel_negll(x, lags, cb, z, n_by_z):
    cc, gg = np.exp(x)
    zt = 1.0 - (1.0 + CUT / cc) ** (-gg)
    v = np.sum(np.log(gg / cc) - (1 + gg) * np.log1p(lags / cc) - np.log(zt))
    mass = np.where(cb >= CUT, 1.0, (1.0 - (1.0 + np.minimum(cb, CUT) / cc) ** (-gg)) / zt)
    for zz in (0, 1):
        E = mass[z == zz].sum()
        if n_by_z[zz] > 0:
            v -= n_by_z[zz] * np.log(max(E, 1e-12))
    return -v


def fit(d, mode, sweeps=300, seed=0):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{d}/trades.csv"); rec = pd.read_csv(f"{d}/record.csv")
    t = ev["time"].to_numpy(float); c = ev["instrument"].to_numpy(np.int64)
    Tt = float(rec["end"].iloc[0]); N = len(t)
    nst = int(Tt / DT)
    step = np.minimum((t / DT).astype(np.int64), nst - 1)
    hb = ((t % DAY) / 3600).astype(np.int64) % K
    sbin = ((((np.arange(nst) + 0.5) * DT) % DAY) / 3600).astype(np.int64) % K
    cb = Tt - t
    kp, pl, lg, fe = pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    B0 = np.full((D, D), 0.1); B1 = np.full((D, D), 0.1)
    kc = np.full(D, 6.0); kg = np.full(D, 0.6)
    pc = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]; q = np.full((D, D), 1 / D); h = np.full(HB, 1 / HB)
    phi = np.repeat((0.4 * n / Tt)[:, None], K, 1)
    sig = 0.5; pj = 1 - np.exp(-DT / 1800)
    logL = np.linspace(-3, 3, Q); Lq = np.exp(logL)
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    nch = np.zeros((N, D), np.int64); typ = np.zeros(N, np.int64)
    Lidx = np.zeros((D, nst), np.int64); pend = np.zeros(N)
    G = np.array([gcdf(x, kc[ci], kg[ci]) for x, ci in zip(cb, c)])
    burn = sweeps // 2
    kap = 0.5; acck = 0.0
    acc0 = np.zeros((D, D)); acc1 = np.zeros((D, D)); accf = np.zeros(D); na = 0
    hw = (WH - WL) / HB
    for sw in range(sweeps):
        pri = np.exp(-0.5 * (logL / sig) ** 2); pri /= pri.sum()
        jm, ss2, nd = ffbs(c, step, lab == 0, phi, sbin, nst, Lq, pri, pj, rng.uniform(size=D),
                           rng.uniform(size=(D, nst)), rng.uniform(size=(D, nst)), Lidx)
        sweep(t, c, step, hb, kp, pl, lg, fe, Lq, Lidx, phi, B0, B1, kc, kg, pc, q, h, G,
              lab, par, nfol, nch, typ, rng.uniform(size=N), pend)
        sig = float(np.sqrt(ss2 / nd)); pj = min(max(jm / ((nst - 1) * D), 1e-6), 0.5)
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], hb[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lq[Lidx[i]] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 2; pc_ = par[ch]; lagc = t[ch] - t[pc_]
        for j in range(D):
            sel = c[pc_] == j
            if sel.sum() < 5:
                continue
            nz = np.bincount(typ[pc_[sel]], minlength=2)
            res = minimize(kernel_negll, np.log([kc[j], kg[j]]), args=(lagc[sel], cb[c == j], typ[c == j], nz),
                           method="L-BFGS-B", bounds=[(np.log(2), np.log(20)), (np.log(.4), np.log(.9))],
                           options={"maxiter": 30})
            kc[j], kg[j] = np.exp(res.x)
        G = np.where(cb >= CUT, 1.0, (1 - (1 + np.minimum(cb, CUT) / kc[c]) ** (-kg[c])) / (1 - (1 + CUT / kc[c]) ** (-kg[c])))
        E = np.zeros((2, D))
        for z in (0, 1):
            E[z] = np.bincount(c[typ == z], weights=G[typ == z], minlength=D)
        cnt = np.zeros((2, D, D)); np.add.at(cnt, (typ[pc_], c[ch], c[pc_]), 1.0)
        if mode == "two":
            B0 = cnt[0] / np.maximum(E[0][None, :], 1e-12); B1 = cnt[1] / np.maximum(E[1][None, :], 1e-12)
        elif mode == "kappa":
            for _ in range(20):
                B0 = (cnt[0] + cnt[1]) / np.maximum((E[0] + kap * E[1])[None, :], 1e-12)
                kap = float(min(max(cnt[1].sum() / max((B0 * E[1][None, :]).sum(), 1e-12), 1e-3), 1.0))
            B1 = kap * B0
        else:
            B0 = B1 = cnt.sum(0) / np.maximum(E.sum(0)[None, :], 1e-12)
        prim = lab != 1; fo = lab == 1; pf = par[fo]
        hist = np.bincount(nfol[prim], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5; pc = hist / hist.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5; q = qc / qc.sum(1, keepdims=True)
        hh = np.bincount(np.minimum(((t[fo] - t[pf] - WL) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hh / hh.sum()
        if sw >= burn:
            # trade-level counts: evoked primaries and legs of evoked decisions, by parent cause
            cc2 = cnt.copy()
            ev_l = fo & (lab[np.where(fo, par, 0)] == 2)
            lead = par[ev_l]; gp = par[lead]
            np.add.at(cc2, (typ[gp], c[ev_l], c[gp]), 1.0)
            if mode == "kappa":
                A0 = (cc2[0] + cc2[1]) / np.maximum((E[0] + kap * E[1])[None, :], 1e-12)
                acc0 += A0; acc1 += kap * A0; acck += kap
            elif mode == "two":
                acc0 += cc2[0] / np.maximum(E[0][None, :], 1e-12); acc1 += cc2[1] / np.maximum(E[1][None, :], 1e-12)
            else:
                A = cc2.sum(0) / np.maximum(E.sum(0)[None, :], 1e-12); acc0 += A; acc1 += A
            accf += np.bincount(c, weights=pend, minlength=D) / n; na += 1
    A0 = acc0 / na; A1 = acc1 / na
    return dict(kappa=acck / na, A0=A0.round(4).tolist(), A1=A1.round(4).tolist(), rho1=float(max(abs(np.linalg.eigvals(A1)))),
                f=(accf / na).round(4).tolist(), c=kc.round(2).tolist(), g=kg.round(3).tolist(),
                pc=pc.round(3).tolist(), legshare=float(fo.mean()))


if __name__ == "__main__":
    d, mode = sys.argv[1], sys.argv[2]
    sw = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    t0 = time.time()
    est = fit(d, mode, sw)
    tr = json.load(open(f"{d}/truth.json"))
    eA0 = np.abs(np.array(est["A0"]) - tr["A0"]).max(); eA1 = np.abs(np.array(est["A1"]) - tr["A1"]).max()
    er = est["rho1"] - tr["rho1"]; ef = np.abs(np.array(est["f"]) - tr["f"]).max()
    print(json.dumps(dict(dir=d, mode=mode, secs=round(time.time() - t0), errA0=round(eA0, 4), errA1=round(eA1, 4),
                          drho1=round(er, 4), errf=round(ef, 4), est=est, truth=tr)))
