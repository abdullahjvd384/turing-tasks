"""Correct alternative 2 for hedge-burst-reflexivity: the reference (solution/estimate.py) without its
approximations. Identical code except: leg count capped at 30 instead of 15 (the generated laws exceed 15 legs
in at most 0.13 % of the bursts of a hidden specification, geometric with mean 2.8; 0.23 % on dev_2), the level on a 30-s, 61-point log grid (reference 60 s, 41 points), the leg-delay
histogram 80 bins and the fast-delay histogram 24 bins (reference 40 and 12), seed 2 instead of 0.

Reference description follows.

Latent structure (the stated model; the parts whose form is not given are estimated without restriction):
  * every trade is one of four roles: an exogenous primary trade; a leg (later trade) of an earlier primary
    trade at most 2 s before it; a primary trade evoked by an earlier trade through the power-law reaction
    (shifted truncated Lomax on [0.02, 600] s, 2 <= c_j <= 20, 0.4 <= gamma_j <= 0.9); a primary trade evoked
    by an earlier trade through the fast reaction (delay law phi on [0.02, 0.5] s, the same for every pair,
    a 12-bin histogram);
  * legs follow primary trades only (never legs) and may lie on any instrument; the leg count has one free law
    p_n (n = 0..NMAX, Janossy ratios (n + 1) p_{n+1} / p_n), the leg instruments a free row-stochastic matrix q
    (row = primary instrument), the leg delays a free 40-bin histogram h on the window;
  * every trade, whatever its role, evokes both kinds of reaction in the same way (matrices Bs and Bf);
  * exogenous primary trades: Cox process L_i(t) phi_i(hour), a 24-bin daily profile times a hidden level,
    a Markov jump process on a 41-point log grid (stay with probability 1 - p per 60-s step, otherwise redraw
    from a log-normal prior), sampled by forward filtering / backward sampling;
  * cause inheritance: the legs of an evoked decision are endogenous trades of the decision's parent.

Fit: stochastic EM. Each iteration samples the level paths given the current exogenous primary trades, then
one Gibbs sweep over the trades in time order updates every role and parent, then the M-step (Bs and the kernel parameters by the exact truncated likelihood with
end-of-record exposure, Bf and phi, p_n, q, h, the profile, the level parameters). Reported, averaged over the
second half of the sweeps: the trade-level branching matrix A (evoked primary trades plus the legs of evoked
decisions, by the instrument of the parent, per unit exposure of the parents), the endogenous fraction (average
probability that a trade belongs to an evoked decision, Rao-Blackwellised over its role) and the fast share
sum_i Bf[i, j] / sum_i (Bs + Bf)[i, j]. Fixed seed: deterministic.

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

D = 3
L_CUT = 600.0           # support of the power-law reaction (s)
D0 = 0.02               # latency floor of every reaction (s)
DAY = 86400.0
DT = 30.0               # level grid step (s)
NB_DAY = 24             # daily profile bins
NQ = 61                 # level grid points
W = 2.001               # leg window on recorded (ms-rounded) times
HB = 80                 # leg-delay histogram bins
F_LO, F_HI = 0.019, 0.501   # fast window on recorded times
FB = 24                 # fast-delay histogram bins
NMAX = 30               # largest leg count represented
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
SWEEPS = 400


@njit(cache=False)
def neighbours(t):
    """CSR list of every earlier trade within L_CUT of each trade, with the lags."""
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
def plaw_pdf(s, c, g):
    if s < D0 or s > L_CUT:
        return 0.0
    return (g / c) * (1.0 + (s - D0) / c) ** (-(1.0 + g)) / (1.0 - (1.0 + (L_CUT - D0) / c) ** (-g))


@njit(cache=False)
def plaw_cdf(s, c, g):
    if s <= D0:
        return 0.0
    if s >= L_CUT:
        return 1.0
    return (1.0 - (1.0 + (s - D0) / c) ** (-g)) / (1.0 - (1.0 + (L_CUT - D0) / c) ** (-g))


@njit(cache=False)
def sample_levels(inst, step, isexo, phi, sbin, nsteps, Lq, prior, pj, uj, up, Lidx):
    """FFBS of every instrument's level path from its exogenous primary trades. Returns the number of
    jumps, the sum of squared log levels over fresh draws and the number of draws."""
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
                if v > mx:
                    mx = v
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
def gibbs_roles(inst, step, hbin, ptr, src, lag, Lq, Lidx, phi, Bs, Bf, cpar, gpar, fh, pc, q, h,
                role, par, nleg, u, pend):
    """One sweep in time order. role: 0 exogenous primary, 1 leg, 2 power-law evoked primary,
    3 fast evoked primary. pend: probability that the trade belongs to an evoked decision."""
    n = inst.shape[0]
    hw = W / HB; fw = (F_HI - F_LO) / FB
    ratio = np.zeros(NMAX + 1)
    for m in range(NMAX):
        ratio[m] = (m + 1) * pc[m + 1] / max(pc[m], 1e-300)
    cap = 16384
    wt = np.zeros(cap); rk = np.zeros(cap, np.int64); wh = np.zeros(cap, np.int64)
    for k in range(n):
        leads = nleg[k] > 0               # a trade that has legs stays a primary trade
        if role[k] == 1:
            nleg[par[k]] -= 1
        i = inst[k]
        wt[0] = Lq[Lidx[i, step[k]]] * phi[i, hbin[k]] * pc[0]; rk[0] = 0; wh[0] = -1
        tot = wt[0]; endo = 0.0; m = 1
        for x in range(ptr[k], ptr[k + 1]):
            if m >= cap - 4:
                break
            l = src[x]; j = inst[l]; s = lag[x]
            v = Bs[i, j] * plaw_pdf(s, cpar[j], gpar[j]) * pc[0]
            if v > 0.0:
                wt[m] = v; rk[m] = 2; wh[m] = l; tot += v; endo += v; m += 1
            if s >= F_LO and s <= F_HI:
                v = Bf[i, j] * fh[min(int((s - F_LO) / fw), FB - 1)] / fw * pc[0]
                wt[m] = v; rk[m] = 3; wh[m] = l; tot += v; endo += v; m += 1
            if (not leads) and s > 0.0 and s <= W and role[l] != 1 and nleg[l] < NMAX:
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
def kernel_nll(x, lags, rem):
    c = np.exp(x[0]); g = np.exp(x[1])
    v = 0.0
    for s in lags:
        v += np.log(max(plaw_pdf(s, c, g), 1e-300))
    mass = 0.0
    for b in rem:
        mass += plaw_cdf(b, c, g)
    return -(v - lags.shape[0] * np.log(mass))


@njit(cache=False)
def plaw_exposure(inst, rem, cpar, gpar):
    e = np.zeros(D)
    for l in range(inst.shape[0]):
        e[inst[l]] += plaw_cdf(rem[l], cpar[inst[l]], gpar[inst[l]])
    return e


def fit(data_dir, sweeps=SWEEPS, seed=2):
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    inst = tr["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, inst = t[o], inst[o]
    n = len(t); T = t1 - t0; nsteps = int(np.ceil(T / DT))
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    hbin = (((t + t0) % DAY) / 3600.0).astype(np.int64) % NB_DAY
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % NB_DAY
    rem = T - t
    ptr, src, lag = neighbours(t)
    nby = np.bincount(inst, minlength=D).astype(float)
    fexp = np.bincount(inst, weights=(rem >= F_HI).astype(float), minlength=D)
    Bs = np.full((D, D), 0.08); Bf = np.full((D, D), 0.04)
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
    accA = np.zeros((D, D)); accF = np.zeros(D); accS = np.zeros(D); na = 0
    hw = W / HB; fw = (F_HI - F_LO) / FB
    for sw in range(sweeps):
        prior = np.exp(-0.5 * (logL / sig) ** 2); prior /= prior.sum()
        jumps, ss, nd = sample_levels(inst, step, role == 0, phi, sbin, nsteps, Lq, prior, pj,
                                      rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx)
        gibbs_roles(inst, step, hbin, ptr, src, lag, Lq, Lidx, phi, Bs, Bf, cpar, gpar, fh, pc, q, h,
                    role, par, nleg, rng.uniform(size=n), pend)
        # ---- M-step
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
            r = minimize(kernel_nll, np.log([cpar[j], gpar[j]]), args=(lgs[sel], rem[inst == j]),
                         method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                         options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(r.x)
        es = plaw_exposure(inst, rem, cpar, gpar)
        cs = np.zeros((D, D)); np.add.at(cs, (inst[sl], inst[ps]), 1.0)
        Bs = cs / np.maximum(es[None, :], 1e-12)
        fa = role == 3; pf = par[fa]
        cf = np.zeros((D, D)); np.add.at(cf, (inst[fa], inst[pf]), 1.0)
        Bf = cf / np.maximum(fexp[None, :], 1e-12)
        hb = np.bincount(np.minimum(((t[fa] - t[pf] - F_LO) / fw).astype(np.int64), FB - 1), minlength=FB) + 0.5
        fh = hb / hb.sum()
        prim = role != 1
        hist = np.bincount(nleg[prim], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pc = hist / hist.sum()
        lg = role == 1; pl = par[lg]
        qc = np.zeros((D, D)); np.add.at(qc, (inst[pl], inst[lg]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb2 = np.bincount(np.minimum(((t[lg] - t[pl]) / hw).astype(np.int64), HB - 1), minlength=HB) + 0.5
        h = hb2 / hb2.sum()
        if sw >= burn:
            cs2, cf2 = cs.copy(), cf.copy()
            lead = pl
            by_plaw = role[lead] == 2; by_fast = role[lead] == 3
            np.add.at(cs2, (inst[lg][by_plaw], inst[par[lead[by_plaw]]]), 1.0)
            np.add.at(cf2, (inst[lg][by_fast], inst[par[lead[by_fast]]]), 1.0)
            accA += cs2 / np.maximum(es[None, :], 1e-12) + cf2 / np.maximum(fexp[None, :], 1e-12)
            accF += np.bincount(inst, weights=pend, minlength=D) / nby
            accS += Bf.sum(0) / np.maximum((Bs + Bf).sum(0), 1e-12)
            na += 1
    return dict(A=accA / na, f=accF / na, s=accS / na, Bs=Bs, Bf=Bf, c=cpar, gamma=gpar, fh=fh, pc=pc, q=q,
                sigma=sig, dwell=DT / pj, leg_share=float((role == 1).mean()))


def estimate(data_dir):
    est = fit(data_dir)
    A = np.where(est["A"] < 1e-5, 0.0, est["A"])
    f = np.clip(est["f"], 0.0, 1.0)
    s = np.clip(est["s"], 0.0, 1.0)
    return {"branching_matrix": [[float(x) for x in row] for row in A.round(6)],
            "endogenous_fraction": [float(x) for x in f.round(6)],
            "fast_share": [float(x) for x in s.round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)
