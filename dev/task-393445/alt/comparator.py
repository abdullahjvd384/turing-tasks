"""Structurally independent correct comparator for hedge-burst-reflexivity (correct alternative 1).

Self-contained (imports nothing from the reference). What differs from solution/estimate.py:
  * activity level: a FINITE-STATE Markov-modulated Poisson process per instrument, KS = 12 free level values and a
    free KS x KS transition matrix per 60-s step, fitted by Baum-Welch (weak Dirichlet prior) from the exogenous
    primary trades of the current labelling, with the stated persistence bound imposed (probability of leaving a
    state within one step at most 60 / 1200); the label sweep uses one level path drawn from its posterior
    (the reference: a parametric keep-or-redraw jump process on a fixed 41-point log grid, FFBS);
  * the fast-delay law and the leg-delay law are histograms with LOG-SPACED bins (12 on [0.019, 0.501] s, 30 on
    [0.009, 2.001] s; the reference: uniform bins), the leg count is capped at 25 (reference 15);
  * 600 sweeps from seed 1 (reference 400 from seed 0), last 300 averaged.
Shared with the reference (the stated model leaves no choice): the four roles of a trade (exogenous primary, leg of
an earlier primary within the window, power-law evoked, fast evoked), legs only after primary trades, cause
inheritance, the shifted truncated power-law family fitted by its exact likelihood, a 24-bin daily profile.

usage: python3 comparator.py --data-dir DIR --output FILE.json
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
L_CUT = 600.0
D0 = 0.02
DAY = 86400.0
DT = 60.0
NB_DAY = 24
KS = 12
LEAVE_MAX = DT / 1200.0
W = 2.001
NMAX = 25
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
F_EDGES = np.exp(np.linspace(np.log(0.019), np.log(0.501), 13))
L_EDGES = np.exp(np.linspace(np.log(0.009), np.log(W), 31))
SWEEPS = 600


@njit(cache=False)
def neighbours(t):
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
def bin_of(s, edges):
    """Index of the log-spaced bin containing s, or -1 outside."""
    nb = edges.shape[0] - 1
    if s < edges[0] or s > edges[nb]:
        return -1
    b = int(nb * (np.log(s) - np.log(edges[0])) / (np.log(edges[nb]) - np.log(edges[0])))
    return min(max(b, 0), nb - 1)


@njit(cache=False)
def baum_welch(cnt, expo, Lk, P, pi0, u):
    """One Baum-Welch pass (counts cnt[t] ~ Poisson(L_state expo[t])); returns a posterior path and new Lk, P, pi0."""
    T = cnt.shape[0]; K = Lk.shape[0]
    al = np.zeros((T, K)); be = np.zeros((T, K)); em = np.zeros((T, K))
    for t in range(T):
        mx = -1e300
        for k in range(K):
            v = cnt[t] * np.log(Lk[k]) - Lk[k] * expo[t]
            em[t, k] = v
            mx = max(mx, v)
        for k in range(K):
            em[t, k] = np.exp(em[t, k] - mx)
    tot = 0.0
    for k in range(K):
        al[0, k] = pi0[k] * em[0, k]; tot += al[0, k]
    for k in range(K):
        al[0, k] /= tot
    for t in range(1, T):
        tot = 0.0
        for k in range(K):
            v = 0.0
            for j in range(K):
                v += al[t - 1, j] * P[j, k]
            al[t, k] = v * em[t, k]; tot += al[t, k]
        for k in range(K):
            al[t, k] /= tot
    for k in range(K):
        be[T - 1, k] = 1.0
    xi = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        tot = 0.0
        for j in range(K):
            v = 0.0
            for k in range(K):
                v += P[j, k] * em[t + 1, k] * be[t + 1, k]
            be[t, j] = v; tot += v
        for j in range(K):
            be[t, j] /= tot
        z = 0.0
        for j in range(K):
            for k in range(K):
                z += al[t, j] * P[j, k] * em[t + 1, k] * be[t + 1, k]
        for j in range(K):
            for k in range(K):
                xi[j, k] += al[t, j] * P[j, k] * em[t + 1, k] * be[t + 1, k] / z
    num = np.zeros(K); den = np.zeros(K); g0 = np.zeros(K)
    for t in range(T):
        tot = 0.0
        for k in range(K):
            tot += al[t, k] * be[t, k]
        for k in range(K):
            g = al[t, k] * be[t, k] / tot
            num[k] += g * cnt[t]; den[k] += g * expo[t]
            if t == 0:
                g0[k] = g
    path = np.zeros(T)
    acc = 0.0; cur = K - 1
    for k in range(K):
        acc += al[T - 1, k]
        if u[T - 1] <= acc:
            cur = k; break
    path[T - 1] = Lk[cur]
    w = np.zeros(K)
    for t in range(T - 2, -1, -1):
        tot = 0.0
        for k in range(K):
            w[k] = al[t, k] * P[k, cur]; tot += w[k]
        x = u[t] * tot; acc = 0.0; nk = K - 1
        for k in range(K):
            acc += w[k]
            if x <= acc:
                nk = k; break
        cur = nk
        path[t] = Lk[cur]
    Lnew = np.empty(K)
    for k in range(K):
        Lnew[k] = (num[k] + 0.05) / (den[k] + 0.05 / Lk[k])
    Pn = np.empty((K, K))
    for j in range(K):
        s = 0.0
        for k in range(K):
            Pn[j, k] = xi[j, k] + 0.1
            s += Pn[j, k]
        for k in range(K):
            Pn[j, k] /= s
        off = 1.0 - Pn[j, j]
        if off > LEAVE_MAX:
            for k in range(K):
                if k != j:
                    Pn[j, k] *= LEAVE_MAX / off
            Pn[j, j] = 1.0 - LEAVE_MAX
    return path, Lnew, Pn, g0 * 0.9 + 0.1 / K


@njit(cache=False)
def sweep(inst, step, hbin, ptr, src, lag, lev, phi, Bs, Bf, cpar, gpar, fdens, ldens, pc, q, role, par, nleg, u,
          pend):
    """lev[i, step]: the sampled level path. fdens / ldens: densities (per second) on the log bins."""
    n = inst.shape[0]
    ratio = np.zeros(NMAX + 1)
    for m in range(NMAX):
        ratio[m] = (m + 1) * pc[m + 1] / max(pc[m], 1e-300)
    cap = 16384
    wt = np.zeros(cap); rk = np.zeros(cap, np.int64); wh = np.zeros(cap, np.int64)
    for k in range(n):
        leads = nleg[k] > 0
        if role[k] == 1:
            nleg[par[k]] -= 1
        i = inst[k]
        wt[0] = lev[i, step[k]] * phi[i, hbin[k]] * pc[0]; rk[0] = 0; wh[0] = -1
        tot = wt[0]; endo = 0.0; m = 1
        for x in range(ptr[k], ptr[k + 1]):
            if m >= cap - 4:
                break
            l = src[x]; j = inst[l]; s = lag[x]
            v = Bs[i, j] * plaw_pdf(s, cpar[j], gpar[j]) * pc[0]
            if v > 0.0:
                wt[m] = v; rk[m] = 2; wh[m] = l; tot += v; endo += v; m += 1
            b = bin_of(s, F_EDGES)
            if b >= 0:
                v = Bf[i, j] * fdens[b] * pc[0]
                wt[m] = v; rk[m] = 3; wh[m] = l; tot += v; endo += v; m += 1
            if (not leads) and role[l] != 1 and nleg[l] < NMAX:
                b = bin_of(s, L_EDGES)
                if b >= 0:
                    v = ratio[nleg[l]] * q[j, i] * ldens[b]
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


def log_hist_density(x, edges):
    nb = len(edges) - 1
    b = np.clip((nb * (np.log(x) - np.log(edges[0])) / (np.log(edges[-1]) - np.log(edges[0]))).astype(np.int64), 0, nb - 1)
    c = np.bincount(b, minlength=nb).astype(float) + 0.5
    return c / c.sum() / np.diff(edges)


def fit(data_dir, sweeps=SWEEPS, seed=1):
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
    fexp = np.bincount(inst, weights=(rem >= F_EDGES[-1]).astype(float), minlength=D)
    Bs = np.full((D, D), 0.08); Bf = np.full((D, D), 0.04)
    cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    fdens = np.full(12, 1.0) / np.diff(F_EDGES) / 12
    ldens = np.full(30, 1.0) / np.diff(L_EDGES) / 30
    pc = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D)
    phi = np.repeat((0.4 * nby / T)[:, None], NB_DAY, 1)
    Lk = [np.exp(np.linspace(-1.5, 1.5, KS)) for _ in range(D)]
    Pm = [np.full((KS, KS), 0.02 / (KS - 1)) + np.eye(KS) * (0.98 - 0.02 / (KS - 1)) for _ in range(D)]
    pi0 = [np.full(KS, 1.0 / KS) for _ in range(D)]
    lev = np.ones((D, nsteps))
    role = np.zeros(n, np.int64); par = np.full(n, -1, np.int64); nleg = np.zeros(n, np.int64)
    pend = np.zeros(n)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); accS = np.zeros(D); na = 0
    for sw in range(sweeps):
        ex = role == 0
        for i in range(D):
            cnt = np.bincount(step[ex & (inst == i)], minlength=nsteps).astype(float)
            lev[i], Lk[i], Pm[i], pi0[i] = baum_welch(cnt, phi[i, sbin] * DT, Lk[i], Pm[i], pi0[i],
                                                      rng.uniform(size=nsteps))
        sweep(inst, step, hbin, ptr, src, lag, lev, phi, Bs, Bf, cpar, gpar, fdens, ldens, pc, q, role, par, nleg,
              rng.uniform(size=n), pend)
        ex = role == 0
        num = np.zeros((D, NB_DAY)); np.add.at(num, (inst[ex], hbin[ex]), 1.0)
        den = np.zeros((D, NB_DAY))
        for i in range(D):
            np.add.at(den[i], sbin, lev[i] * DT)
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
        if fa.any():
            fdens = log_hist_density(t[fa] - t[pf], F_EDGES)
        hist = np.bincount(nleg[role != 1], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pc = hist / hist.sum()
        lg = role == 1; pl = par[lg]
        qc = np.zeros((D, D)); np.add.at(qc, (inst[pl], inst[lg]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        if lg.any():
            ldens = log_hist_density(np.maximum(t[lg] - t[pl], L_EDGES[0]), L_EDGES)
        if sw >= burn:
            cs2, cf2 = cs.copy(), cf.copy()
            by_plaw = role[pl] == 2; by_fast = role[pl] == 3
            np.add.at(cs2, (inst[lg][by_plaw], inst[par[pl[by_plaw]]]), 1.0)
            np.add.at(cf2, (inst[lg][by_fast], inst[par[pl[by_fast]]]), 1.0)
            accA += cs2 / np.maximum(es[None, :], 1e-12) + cf2 / np.maximum(fexp[None, :], 1e-12)
            accF += np.bincount(inst, weights=pend, minlength=D) / nby
            accS += Bf.sum(0) / np.maximum((Bs + Bf).sum(0), 1e-12)
            na += 1
    A = accA / na
    A = np.where(A < 1e-5, 0.0, A)
    return {"branching_matrix": [[float(x) for x in row] for row in A.round(6)],
            "endogenous_fraction": [float(x) for x in np.clip(accF / na, 0, 1).round(6)],
            "fast_share": [float(x) for x in np.clip(accS / na, 0, 1).round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    out = fit(a.data_dir)
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)
