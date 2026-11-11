"""Control variants of the prototype reference (same code, mode flags).

Prototype reference for #393445: stochastic EM over the latent role of every trade.

Roles: 0 exogenous primary; 1 later trade (leg) of an earlier primary trade within the 2-s window; 2 primary evoked
by an earlier trade through the slow (truncated power-law) reaction; 3 primary evoked through the fast
(latency-bound) reaction, delay in [F_LO, F_HI] with an unrestricted histogram law phi shared by all pairs.
Legs never lead legs; every trade (any role) can evoke slow and fast reactions. Bursts follow every primary trade,
one count law (Janossy ratios), a free leg-instrument matrix q and a leg-delay histogram h. The level is a Markov
jump process on a log grid sampled by FFBS. Reported per sweep (second half averaged): A = trade-level branching
matrix with cause inheritance (evoked primaries plus their legs by the parent's instrument, per unit exposure),
rho(A), the Rao-Blackwellised endogenous fraction and the fast share sum_i Bf[i, j] / sum_i B[i, j].

usage: python ref.py --data-dir DIR --output FILE [--mode full|nofast|noasym] [--sweeps N]
  nofast: no fast reactions (every fast excess must be a leg or a slow reaction)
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
NB_DAY = 24
NQ = 41
W = 2.0
HB = 40
F_LO, F_HI = 0.019, 0.501
FB = 12
NMAX = 15
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
FLAGS = {"full": 0, "nofast": 0, "nolegs": 1, "noasym": 2, "legnofast": 4}


@njit(cache=False)
def pairs(t):
    n = t.shape[0]
    ptr = np.zeros(n + 1, np.int64); lo = 0
    for k in range(n):
        while t[k] - t[lo] > L_CUT:
            lo += 1
        ptr[k + 1] = ptr[k] + (k - lo)
    src = np.zeros(ptr[n], np.int64); lag = np.zeros(ptr[n])
    lo = 0; m = 0
    for k in range(n):
        while t[k] - t[lo] > L_CUT:
            lo += 1
        for l in range(lo, k):
            src[m] = l; lag[m] = t[k] - t[l]; m += 1
    return ptr, src, lag


@njit(cache=False)
def lomax_pdf(s, c, g):
    return (g / c) * (1.0 + s / c) ** (-(1.0 + g)) / (1.0 - (1.0 + L_CUT / c) ** (-g))


@njit(cache=False)
def lomax_cdf(s, c, g):
    if s >= L_CUT:
        return 1.0
    return (1.0 - (1.0 + s / c) ** (-g)) / (1.0 - (1.0 + L_CUT / c) ** (-g))


@njit(cache=False)
def ffbs(inst, step, isexo, phi, sbin, nsteps, Lq, prior, pj, uj, up, Lidx):
    nq = Lq.shape[0]
    logL = np.log(Lq)
    cnt = np.zeros((D, nsteps))
    for k in range(inst.shape[0]):
        if isexo[k]:
            cnt[inst[k], step[k]] += 1.0
    jumps = 0.0; ss = 0.0; nd = 0.0
    a = np.zeros((nsteps, nq))
    for i in range(D):
        for s in range(nsteps):
            e = phi[i, sbin[s]] * DT
            mx = -1e300
            for q in range(nq):
                v = cnt[i, s] * logL[q] - Lq[q] * e
                a[s, q] = v
                mx = max(mx, v)
            for q in range(nq):
                a[s, q] = np.exp(a[s, q] - mx)
        z = 0.0
        for q in range(nq):
            a[0, q] *= prior[q]; z += a[0, q]
        for q in range(nq):
            a[0, q] /= z
        for s in range(1, nsteps):
            z = 0.0
            for q in range(nq):
                a[s, q] *= (1.0 - pj) * a[s - 1, q] + pj * prior[q]; z += a[s, q]
            for q in range(nq):
                a[s, q] /= z
        u = up[i, nsteps - 1]; acc = 0.0; cur = nq - 1
        for q in range(nq):
            acc += a[nsteps - 1, q]
            if u <= acc:
                cur = q; break
        Lidx[i, nsteps - 1] = cur
        for s in range(nsteps - 2, -1, -1):
            stay = (1.0 - pj) * a[s, cur]; jmp = pj * prior[cur]
            if uj[i, s] < jmp / (jmp + stay):
                jumps += 1.0; ss += logL[cur] ** 2; nd += 1.0
                u = up[i, s]; acc = 0.0; nxt = nq - 1
                for q in range(nq):
                    acc += a[s, q]
                    if u <= acc:
                        nxt = q; break
                cur = nxt
            Lidx[i, s] = cur
        ss += logL[Lidx[i, 0]] ** 2; nd += 1.0
    return jumps, ss, nd


@njit(cache=False)
def sweep(inst, step, hbin, ptr, src, lag, Lq, Lidx, phi, Bs, Bf, cpar, gpar, fh, pc, q, h, role, par, nleg, u,
          pend, usefast, flags):
    # flags: 1 no legs at all, 2 legs may lead legs (no role asymmetry), 4 legs evoke no fast reactions
    n = inst.shape[0]
    hw = W / HB; fw = (F_HI - F_LO) / FB
    ratio = np.zeros(NMAX + 1)
    for m in range(NMAX):
        ratio[m] = (m + 1) * pc[m + 1] / max(pc[m], 1e-300)
    wt = np.zeros(16384); rk = np.zeros(16384, np.int64); wh = np.zeros(16384, np.int64)
    for k in range(n):
        leads = nleg[k] > 0
        if role[k] == 1:
            nleg[par[k]] -= 1
        i = inst[k]
        wt[0] = Lq[Lidx[i, step[k]]] * phi[i, hbin[k]] * pc[0]; rk[0] = 0; wh[0] = -1
        tot = wt[0]; endo = 0.0; m = 1
        for x in range(ptr[k], ptr[k + 1]):
            if m >= 16380:
                break
            l = src[x]; j = inst[l]; s = lag[x]
            v = Bs[i, j] * lomax_pdf(s, cpar[j], gpar[j]) * pc[0]
            wt[m] = v; rk[m] = 2; wh[m] = l; tot += v; endo += v; m += 1
            if usefast and s >= F_LO and s <= F_HI and not ((flags & 4) and role[l] == 1):
                v = Bf[i, j] * fh[min(int((s - F_LO) / fw), FB - 1)] / fw * pc[0]
                wt[m] = v; rk[m] = 3; wh[m] = l; tot += v; endo += v; m += 1
            if (flags & 1) == 0 and (not leads) and s > 0.0 and s <= W and (role[l] != 1 or (flags & 2)) and nleg[l] < NMAX:
                v = ratio[nleg[l]] * q[j, i] * h[min(int(s / hw), HB - 1)] / hw
                wt[m] = v; rk[m] = 1; wh[m] = l; tot += v
                if role[l] >= 2:
                    endo += v
                m += 1
        pend[k] = endo / tot
        r = u[k] * tot; acc = 0.0; pick = m - 1
        for y in range(m):
            acc += wt[y]
            if r <= acc:
                pick = y; break
        role[k] = rk[pick]; par[k] = wh[pick]
        if rk[pick] == 1:
            nleg[wh[pick]] += 1


@njit(cache=False)
def kern_nll(x, lags, rem):
    c = np.exp(x[0]); g = np.exp(x[1])
    v = 0.0
    for s in lags:
        v += np.log(max(lomax_pdf(s, c, g), 1e-300))
    mass = 0.0
    for b in rem:
        mass += lomax_cdf(b, c, g)
    return -(v - lags.shape[0] * np.log(mass))


@njit(cache=False)
def exposure(inst, rem, cpar, gpar):
    e = np.zeros(D)
    for l in range(inst.shape[0]):
        e[inst[l]] += lomax_cdf(rem[l], cpar[inst[l]], gpar[inst[l]])
    return e


def fit(data_dir, sweeps=400, seed=0, mode="full"):
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0; inst = tr["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, inst = t[o], inst[o]
    n = len(t); T = t1 - t0; nsteps = int(np.ceil(T / DT))
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    hbin = (((t + t0) % DAY) / 3600.0).astype(np.int64) % NB_DAY
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % NB_DAY
    rem = T - t
    ptr, src, lag = pairs(t)
    nby = np.bincount(inst, minlength=D).astype(float)
    usefast = mode != "nofast"
    Bs = np.full((D, D), 0.08); Bf = np.full((D, D), 0.04 if usefast else 0.0)
    cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    fh = np.full(FB, 1.0 / FB)
    pc = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.4 * nby / T)[:, None], NB_DAY, 1)
    sig = 0.5; pj = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-3.0, 3.0, NQ); Lq = np.exp(logL)
    role = np.zeros(n, np.int64); par = np.full(n, -1, np.int64); nleg = np.zeros(n, np.int64)
    Lidx = np.zeros((D, nsteps), np.int64); pend = np.zeros(n)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); accS = np.zeros(D); accB = np.zeros((D, D)); na = 0
    hw = W / HB; fw = (F_HI - F_LO) / FB
    fexp = nby.copy()   # exposure of fast reactions: every trade except the last half second (negligible)
    for sw in range(sweeps):
        prior = np.exp(-0.5 * (logL / sig) ** 2); prior /= prior.sum()
        jumps, ss, nd = ffbs(inst, step, role == 0, phi, sbin, nsteps, Lq, prior, pj,
                             rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx)
        sweep(inst, step, hbin, ptr, src, lag, Lq, Lidx, phi, Bs, Bf, cpar, gpar, fh, pc, q, h, role, par, nleg,
              rng.uniform(size=n), pend, usefast, FLAGS[mode])
        sig = float(np.sqrt(ss / nd)); pj = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
        ex = role == 0
        num = np.zeros((D, NB_DAY)); np.add.at(num, (inst[ex], hbin[ex]), 1.0)
        den = np.zeros((D, NB_DAY))
        for i in range(D):
            np.add.at(den[i], sbin, Lq[Lidx[i]] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        sl = role == 2; ps = par[sl]; lgs = t[sl] - t[ps]
        for j in range(D):
            sel = inst[ps] == j
            if sel.sum() < 5:
                continue
            r = minimize(kern_nll, np.log([cpar[j], gpar[j]]), args=(lgs[sel], rem[inst == j]), method="L-BFGS-B",
                         bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))], options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(r.x)
        es = exposure(inst, rem, cpar, gpar)
        cs = np.zeros((D, D)); np.add.at(cs, (inst[sl], inst[ps]), 1.0)
        Bs = cs / np.maximum(es[None, :], 1e-12)
        fa = role == 3; pf = par[fa]
        cf = np.zeros((D, D)); np.add.at(cf, (inst[fa], inst[pf]), 1.0)
        if usefast:
            Bf = cf / fexp[None, :]
            hb = np.bincount(np.minimum(((t[fa] - t[pf] - F_LO) / fw).astype(int), FB - 1), minlength=FB) + 0.5
            fh = hb / hb.sum()
        prim = role != 1
        hist = np.bincount(nleg[prim], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pc = hist / hist.sum()
        lg = role == 1; pl = par[lg]
        qc = np.zeros((D, D)); np.add.at(qc, (inst[pl], inst[lg]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb2 = np.bincount(np.minimum(((t[lg] - t[pl]) / hw).astype(int), HB - 1), minlength=HB) + 0.5
        h = hb2 / hb2.sum()
        if sw >= burn:
            # legs of evoked decisions are endogenous trades of the decision's parent
            cs2, cf2 = cs.copy(), cf.copy()
            lead = pl; sl_lead = role[lead] == 2; fa_lead = role[lead] == 3
            np.add.at(cs2, (inst[lg][sl_lead], inst[par[lead[sl_lead]]]), 1.0)
            np.add.at(cf2, (inst[lg][fa_lead], inst[par[lead[fa_lead]]]), 1.0)
            accA += cs2 / np.maximum(es[None, :], 1e-12) + cf2 / fexp[None, :]
            accF += np.bincount(inst, weights=pend, minlength=D) / nby
            Btot = Bs + Bf
            accS += Bf.sum(0) / np.maximum(Btot.sum(0), 1e-12)
            accB += Btot; na += 1
    A = accA / na
    return dict(branching_matrix=A.round(5).tolist(), spectral_radius=float(max(abs(np.linalg.eigvals(A)))),
                endogenous_fraction=(accF / na).round(5).tolist(), fast_share=(accS / na).round(5).tolist(),
                decision_matrix=(accB / na).round(5).tolist(), Bs=Bs.round(4).tolist(), Bf=Bf.round(4).tolist(),
                c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(), fh=fh.round(3).tolist(),
                pc=pc.round(3).tolist(), q=q.round(3).tolist(), h=h.round(3).tolist(), sigma=round(sig, 3),
                dwell=round(DT / pj, 1), leg_share=float((role == 1).mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--mode", default="full"); ap.add_argument("--sweeps", type=int, default=400)
    a = ap.parse_args()
    t_start = time.time()
    res = fit(a.data_dir, sweeps=a.sweeps, mode=a.mode)
    res["seconds"] = round(time.time() - t_start, 1)
    with open(a.output, "w") as fh:
        json.dump(res, fh, indent=1)
