"""Structurally independent comparator for the tolerance rationale (graded by the real verifier as the
control `independent`; see the README's Verification section).

The activity level of each instrument is modelled as a FINITE-STATE Markov-modulated Poisson process: 12
free level values and a FREE 12 x 12 transition matrix per 60-s step, estimated by Baum-Welch (weak Dirichlet
prior on every row) from the exogenous plan starts of the current labelling, with the stated persistence bound
imposed (probability of leaving a state within one step at most 60 / 1200). A general transition matrix between
free values represents abrupt jumps as well as gradual drift. This is a different model class from the
reference, whose level lives on a fixed 41-point log grid with a parametric keep-or-redraw transition; the label
updates use one level path drawn from this model's posterior in every sweep. The label sweep (exogenous plan
start / burst follower / evoked plan start / continuation of an earlier decision of the same plan, with cause
inheritance through the plan) and the kernel (one density shared by every instrument pair), branching-matrix,
burst and plan M-steps are shared with the reference (imported from ../estimate.py), so the comparison isolates
the model of the activity level. It runs 600 sweeps (the reference: 400) from a different seed; the second half
is averaged.

A Poissonized (mean-field) plan model, in which every earlier same-instrument decision 30-300 s before offers a
continuation at rate rbar f(gap) with no limit of one continuation per decision, was tried first as the
comparator's plan model and is NOT correct: on development-style data it reads same-instrument evocations as
second continuations (decision-level diagonal 0.015-0.02 low, endogenous fractions about 0.04 low, with this
level model and with the reference's alike). The chain constraint is part of the crux.

usage: python mmpp_comparator.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as R              # noqa: E402  the reference: pairs, kernel, gap histogram helpers

KS = 12
LEAVE_MAX = 60.0 / 1200.0     # one 60-s step (R.DT) of the stated correlation bound
D, W, HB, NMAX = R.D, R.W, R.HB, R.NMAX
GAP_LO, GW, KMAX = R.GAP_LO, R.GW, R.KMAX


@njit(cache=False)
def baum_welch(cnt, expo, Lk, P, pi0, u):
    """One Baum-Welch pass for one instrument: counts cnt[t] ~ Poisson(L_state * expo[t]).
    Returns one level path drawn from the posterior (backward sampling with uniforms u), new Lk, P, pi0
    and the log-likelihood."""
    T = cnt.shape[0]; K = Lk.shape[0]
    al = np.zeros((T, K)); be = np.zeros((T, K)); em = np.zeros((T, K)); sc = np.zeros(T)
    for t in range(T):
        mx = -1e300
        for k in range(K):
            v = cnt[t] * np.log(Lk[k]) - Lk[k] * expo[t]
            em[t, k] = v
            if v > mx:
                mx = v
        for k in range(K):
            em[t, k] = np.exp(em[t, k] - mx)
        sc[t] = mx
    ll = 0.0
    tot = 0.0
    for k in range(K):
        al[0, k] = pi0[k] * em[0, k]; tot += al[0, k]
    for k in range(K):
        al[0, k] /= tot
    ll += np.log(tot) + sc[0]
    for t in range(1, T):
        tot = 0.0
        for k in range(K):
            v = 0.0
            for j in range(K):
                v += al[t - 1, j] * P[j, k]
            al[t, k] = v * em[t, k]; tot += al[t, k]
        for k in range(K):
            al[t, k] /= tot
        ll += np.log(tot) + sc[t]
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
    # backward sampling of one path from the filtered probabilities
    EL = np.zeros(T)
    acc = 0.0; cur = K - 1
    for k in range(K):
        acc += al[T - 1, k]
        if u[T - 1] <= acc:
            cur = k; break
    EL[T - 1] = Lk[cur]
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
        EL[t] = Lk[cur]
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
        # the stated bound corr(L(t), L(t + u)) >= 1 - u / 1200 caps the probability of leaving a state
        # within one step at DT / 1200 (a chain that leaves faster decorrelates faster than the bound)
        off = 1.0 - Pn[j, j]
        if off > LEAVE_MAX:
            for k in range(K):
                if k != j:
                    Pn[j, k] *= LEAVE_MAX / off
            Pn[j, j] = 1.0 - LEAVE_MAX
    return EL, Lnew, Pn, g0 * 0.9 + 0.1 / K, ll


def fit(data_dir, sweeps=600, seed=1):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/trades.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    DT, K = R.DT, R.K
    N = len(t); T = t1 - t0
    nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    kptr, pl, lag = R.make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    B = np.full((D, D), 0.05); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    r = np.zeros(KMAX + 1); r[1:KMAX] = 0.3
    fg = np.full(R.GB, 1.0 / R.GB)
    phi = np.repeat((0.3 * n / T)[:, None], K, 1)
    Lk = [np.exp(np.linspace(-1.5, 1.5, KS)) for _ in range(D)]
    Pm = [np.full((KS, KS), 0.02 / (KS - 1)) + np.eye(KS) * (0.98 - 0.02 / (KS - 1)) for _ in range(D)]
    pi0 = [np.full(KS, 1.0 / KS) for _ in range(D)]
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    child = np.full(N, -1, np.int64); pos = np.ones(N, np.int64)
    Lflat = np.ones(D * nsteps); Lidx = (np.arange(D)[:, None] * nsteps + np.arange(nsteps)[None, :]).astype(np.int64)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); nacc = 0
    hw = W / HB
    for sw in range(sweeps):
        bg = lab == 0
        for i in range(D):
            cnt = np.bincount(step[bg & (c == i)], minlength=nsteps).astype(float)
            expo = phi[i, sbin] * DT
            EL, Lk[i], Pm[i], pi0[i], _ = baum_welch(cnt, expo, Lk[i], Pm[i], pi0[i], rng.uniform(size=nsteps))
            Lflat[i * nsteps:(i + 1) * nsteps] = EL
        R.gibbs(c, t, cb, step, binidx, kptr, pl, lag, Lflat, Lidx, phi, B, cpar, gpar, pcount, q, h, r, fg, True,
                lab, par, nfol, child, pos, rng.uniform(size=N))
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lflat[i * nsteps:(i + 1) * nsteps] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        # one delay density shared by every instrument pair: a single fit over all evoked lags
        if ch.sum() >= 5:
            res = minimize(R.kernel_obj, np.log([cpar[0], gpar[0]]), args=(lagc, cb), method="L-BFGS-B",
                           bounds=[(np.log(R.C_LO), np.log(R.C_HI)), (np.log(R.G_LO), np.log(R.G_HI))],
                           options={"maxiter": 30})
            cpar[:], gpar[:] = np.exp(res.x)
        M = R.masses(c, cb, cpar, gpar)
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        B = cnt / np.maximum(M[None, :], 1e-12)
        prim = lab != 1
        fo = lab == 1; pf = par[fo]
        hist = np.bincount(nfol[prim], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pcount = hist / hist.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        # plans: gap histogram and the position-wise continuation probability, as in the reference
        ct = lab == 3
        gaps = t[ct] - t[par[ct]]
        fgc = np.bincount(np.clip(((gaps - GAP_LO) / GW).astype(int), 0, R.GB - 1), minlength=R.GB).astype(float) + 0.2
        fg = fgc / fgc.sum()
        hasch = prim & (child >= 0)
        Fc = np.array([R.gapcdf(x, fg) for x in cb[prim & (child < 0)]])
        pp_ = pos[prim & (child < 0)]
        a_all = float(hasch.sum()); e_all = float(Fc.sum())
        rbar = a_all / max(a_all + e_all, 1e-12)
        for pz in range(1, KMAX):
            a = float((pos[hasch] == pz).sum()); e = float(Fc[pp_ == pz].sum())
            r[pz] = min((a + 5.0 * rbar) / (a + e + 5.0), 0.98)
        if sw >= burn:
            rt = R.roots(lab, par)
            endo = lab[rt] == 2
            parent = np.where(endo, par[rt], -1)
            cntA = np.zeros((D, D)); np.add.at(cntA, (c[endo], c[parent[endo]]), 1.0)
            accA += cntA / np.maximum(M[None, :], 1e-12)
            accF += np.bincount(c, weights=endo.astype(float), minlength=D) / n; nacc += 1
    A = accA / nacc; f = np.clip(accF / nacc, 0.0, 1.0)
    A = np.where(A < 1e-4, 0.0, A)
    return {"branching_matrix": [[float(x) for x in row] for row in A.round(6)],
            "endogenous_fraction": [float(x) for x in f.round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(fit(a.data_dir), fh, indent=1)
