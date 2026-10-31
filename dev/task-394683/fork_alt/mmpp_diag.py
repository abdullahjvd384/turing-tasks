"""Structurally independent comparator for the tolerance rationale (graded by the real verifier as the
control `independent`; see the README's Verification section).

Two parts of the model differ from the reference (../estimate.py):

  * Activity level: a FINITE-STATE Markov-modulated Poisson process per instrument: 12 free level values and a
    FREE 12 x 12 transition matrix per 60-s step, estimated by Baum-Welch (weak Dirichlet prior on every row)
    from the exogenous plan starts of the current labelling, with the stated persistence bound imposed
    (probability of leaving a state within one step at most 60 / 1200). One level path drawn from this model's
    posterior is used by the label sweep in every sweep. The reference's level lives on a fixed 41-point log
    grid with a parametric keep-or-redraw transition.
  * Trading plans: a POISSONIZED continuation channel (mean field). Every earlier primary trade of the same
    instrument 30-300 s before contributes a continuation intensity rbar * f(gap), with one pooled rate rbar
    (expected continuations per decision) and the free 27-bin gap histogram f; a decision may get any number of
    continuations and positions in the plan are not tracked. The reference instead models each plan as a chain
    (at most one continuation per decision) with a position-dependent continuation probability. The two plan
    models share their first moments (expected continuations per decision and their gap law), which is what the
    scored branching matrix and fractions depend on, so both are consistent for the scored quantities; they
    differ in the latent configurations they allow and in the label weights.
  * Cause inheritance is the stated one: a continuation decision has the cause of its plan's first decision
    (followed through the chain of continuation parents), so every trade of an evoked plan is an endogenous
    trade of the plan's parent.

Bursts (followers within 2 s, free count law, instrument matrix, delay histogram), the evocation kernel and the
branching-matrix M-steps are the reference's (imported). Runs 600 sweeps (the reference: 400); the second half is
averaged.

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

sys.path.insert(0, "C:/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-394683/solution")
import estimate as R              # noqa: E402  the reference: pairs, kernel, gap histogram helpers

KS = 12
LEAVE_MAX = 60.0 / 1200.0     # one 60-s step (R.DT) of the stated correlation bound
D, W, HB, NMAX = R.D, R.W, R.HB, R.NMAX
GAP_LO, GAP_HI, GW, EPS = R.GAP_LO, R.GAP_HI, R.GW, R.EPS
gdens, gapbin, gapcdf = R.gdens, R.gapbin, R.gapcdf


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


@njit(cache=False)
def gibbs_mf(c, cens, step, binidx, kptr, pl, lag, Lq, Lidx, phi, B, cpar, gpar, pcount, q, h, rbar, fg,
             lab, par, nfol, ncont, u):
    """One sweep in time order. lab: 0 exogenous plan start, 1 follower, 2 evoked plan start, 3 continuation of
    an earlier same-instrument primary trade (Poissonized: any number of continuations per decision).
    A primary trade also carries its own continuation compensator exp(-rbar F(time left))."""
    N = c.shape[0]; hw = W / HB
    Rr = np.zeros(NMAX + 1)
    for n in range(NMAX):
        Rr[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    wbuf = np.zeros(16384); kind = np.zeros(16384, np.int64); who = np.zeros(16384, np.int64)
    for k in range(N):
        primary_only = nfol[k] > 0 or ncont[k] > 0
        if lab[k] == 1:
            nfol[par[k]] -= 1
        elif lab[k] == 3:
            ncont[par[k]] -= 1
        i = c[k]
        ek = np.exp(-rbar * gapcdf(cens[k], fg))
        wbuf[0] = Lq[Lidx[i, step[k]]] * phi[i, binidx[k]] * pcount[0] * ek; kind[0] = 0; who[0] = -1
        tot = wbuf[0]
        m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 16380:
                break
            l = pl[pp]; j = c[l]
            v = B[i, j] * gdens(lag[pp], cpar[j], gpar[j]) * pcount[0] * ek
            wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; m += 1
            if (not primary_only) and lag[pp] <= W and lag[pp] > 0.0 and lab[l] != 1 and nfol[l] < NMAX:
                b = min(int(lag[pp] / hw), HB - 1)
                v = Rr[nfol[l]] * q[j, i] * h[b] / hw
                wbuf[m] = v; kind[m] = 1; who[m] = l; tot += v; m += 1
            if j == i and lab[l] != 1 and lag[pp] >= GAP_LO - EPS and lag[pp] <= GAP_HI + EPS:
                v = rbar * fg[gapbin(lag[pp])] / GW * pcount[0] * ek
                wbuf[m] = v; kind[m] = 3; who[m] = l; tot += v; m += 1
        x = u[k] * tot; acc = 0.0; s = m - 1
        for rr in range(m):
            acc += wbuf[rr]
            if x <= acc:
                s = rr; break
        lab[k] = kind[s]; par[k] = who[s]
        if kind[s] == 1:
            nfol[who[s]] += 1
        elif kind[s] == 3:
            ncont[who[s]] += 1


def fit(data_dir, sweeps=int(os.environ.get("SW", "600")), seed=1):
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
    rbar = 0.3; fg = np.full(R.GB, 1.0 / R.GB)
    phi = np.repeat((0.3 * n / T)[:, None], K, 1)
    Lk = [np.exp(np.linspace(-1.5, 1.5, KS)) for _ in range(D)]
    Pm = [np.full((KS, KS), 0.02 / (KS - 1)) + np.eye(KS) * (0.98 - 0.02 / (KS - 1)) for _ in range(D)]
    pi0 = [np.full(KS, 1.0 / KS) for _ in range(D)]
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    ncont = np.zeros(N, np.int64)
    Lflat = np.ones(D * nsteps); Lidx = (np.arange(D)[:, None] * nsteps + np.arange(nsteps)[None, :]).astype(np.int64)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); nacc = 0
    hw = W / HB
    for sw in range(sweeps):
        if os.environ.get("LEVEL") == "grid":
            if sw == 0:
                sig = 0.5; pj = 1.0 - np.exp(-DT / 1800.0)
                logLg = np.linspace(-R.LOG_RANGE, R.LOG_RANGE, R.Q); Lqg = np.exp(logLg)
                Lig = np.zeros((D, nsteps), np.int64)
            pri = np.exp(-0.5 * (logLg / sig) ** 2); pri /= pri.sum()
            jumps, ss2, ndraw = R.ffbs(c, step, lab == 0, phi, sbin, nsteps, Lqg, pri, pj,
                                       rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lig)
            sig = float(np.sqrt(ss2 / ndraw)); pj = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
            for i in range(D):
                Lflat[i * nsteps:(i + 1) * nsteps] = Lqg[Lig[i]]
        else:
            bg = lab == 0
            for i in range(D):
                cnt = np.bincount(step[bg & (c == i)], minlength=nsteps).astype(float)
                expo = phi[i, sbin] * DT
                EL, Lk[i], Pm[i], pi0[i], _ = baum_welch(cnt, expo, Lk[i], Pm[i], pi0[i], rng.uniform(size=nsteps))
                Lflat[i * nsteps:(i + 1) * nsteps] = EL
        gibbs_mf(c, cb, step, binidx, kptr, pl, lag, Lflat, Lidx, phi, B, cpar, gpar, pcount, q, h, rbar, fg,
                 lab, par, nfol, ncont, rng.uniform(size=N))
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lflat[i * nsteps:(i + 1) * nsteps] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            res = minimize(R.kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], cb[c == j]), method="L-BFGS-B",
                           bounds=[(np.log(R.C_LO), np.log(R.C_HI)), (np.log(R.G_LO), np.log(R.G_HI))],
                           options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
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
        # Poissonized plan channel: gap histogram from the continuation gaps, pooled rate = continuations per
        # unit of continuation exposure (sum over primary trades of the gap CDF of the time left)
        ct = lab == 3
        gaps = t[ct] - t[par[ct]]
        fgc = np.bincount(np.clip(((gaps - GAP_LO) / GW).astype(int), 0, R.GB - 1), minlength=R.GB).astype(float) + 0.2
        fg = fgc / fgc.sum()
        expo_c = float(sum(gapcdf(x, fg) for x in cb[prim]))
        rbar = float(min(ct.sum() / max(expo_c, 1e-12), 0.98))
        if sw >= burn:
            rt = R.roots(lab, par)
            endo = lab[rt] == 2
            parent = np.where(endo, par[rt], -1)
            cntA = np.zeros((D, D)); np.add.at(cntA, (c[endo], c[parent[endo]]), 1.0)
            accA += cntA / np.maximum(M[None, :], 1e-12)
            accF += np.bincount(c, weights=endo.astype(float), minlength=D) / n; nacc += 1
        if sw >= burn:
            Mb = (np.arange(NMAX + 1) * pcount).sum() * q.T
            EK = 1.0 / (1.0 - rbar)
            Ap = (np.eye(D) + Mb) @ (EK * B)
            n0 = np.bincount(c[lab == 0], minlength=D).astype(float)
            exo = (np.eye(D) + Mb) @ (EK * n0)
            accAp = Ap if sw == burn else accAp + Ap
            accFp = (1 - exo / n) if sw == burn else accFp + (1 - exo / n)
            accR = rbar if sw == burn else accR + rbar
    A = accA / nacc; f = np.clip(accF / nacc, 0.0, 1.0)
    print("DIAG rbar", accR / nacc, "Ap", (accAp / nacc).round(3).tolist(), "fp", (accFp / nacc).round(3).tolist(),
          "B", B.round(3).tolist(), "c", cpar.round(2).tolist(), "g", gpar.round(2).tolist(),
          "share", [float((lab == z).mean()) for z in range(4)], file=sys.stderr)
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
