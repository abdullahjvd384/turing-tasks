"""Structurally independent comparator for the tolerance rationale (graded by the real verifier as the
control `independent`; see the README's Verification section).

The activity level of each species is modelled as a FINITE-STATE Markov-modulated Poisson process: K = 12
free level values and a FREE K x K transition matrix per 60-s step, estimated by Baum-Welch (weak
Dirichlet prior on every row) from the exogenous calls of the current labelling with their silenced
exposure, with the stated persistence bound imposed (probability of leaving a state within one step at most
60 / 1200). A general transition matrix between free values represents abrupt jumps as well as gradual
drift. This is a different model class from the reference, whose level lives on a fixed 41-point log grid
with a parametric keep-or-redraw transition; the label updates use one level path drawn from this model's
posterior in every sweep. The label sweep (exogenous / alarm follower / response, with the latent
disturbances and their silence) and the kernel, response-matrix, cluster and silence M-steps are shared with
the reference (imported from ../estimate.py), so the comparison isolates the model of the activity level.
It runs 400 sweeps (reference: 300) with its own seed, from the reference's start (fast groups formed).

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
import estimate as R              # noqa: E402  the reference: pairs, kernel, label sweep, silence

KS = 12
LEAVE_MAX = 60.0 / 1200.0     # one 60-s step (R.DT) of the stated correlation bound


@njit(cache=False)
def baum_welch(cnt, expo, Lk, P, pi0, u):
    """One Baum-Welch pass for one species: counts cnt[t] ~ Poisson(L_state * expo[t]).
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


def fit(data_dir, sweeps=400, seed=1):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/calls.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    D, DT, K, W, HB, NMAX, GDT = R.D, R.DT, R.K, R.W, R.HB, R.NMAX, R.GDT
    SE, LE = R.SE, R.LE
    N = len(t); T = t1 - t0
    nsteps = int(T / DT); per = int(round(DT / GDT)); NG = nsteps * per
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    gstep = np.arange(NG) // per
    gbin = sbin[gstep]
    kptr, pl, lag = R.make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.6 * n / T)[:, None], K, 1)
    Lk = [np.exp(np.linspace(-1.5, 1.5, KS)) for _ in range(D)]
    Pm = [np.full((KS, KS), 0.02 / (KS - 1)) + np.eye(KS) * (0.98 - 0.02 / (KS - 1)) for _ in range(D)]
    pi0 = [np.full(KS, 1.0 / KS) for _ in range(D)]
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    for k in range(N):                                   # the reference's start: fast groups formed
        if lab[k] == 1 or (k > 0 and t[k] - t[k - 1] <= W):
            continue
        m = k + 1
        while m < N and t[m] - t[k] <= W and nfol[k] < NMAX:
            if t[m] > t[k]:
                lab[m] = 1; par[m] = k; nfol[k] += 1
            m += 1
    logpsi = np.full(len(SE) - 1, np.log(0.7))
    logPhiC, logPhiG = R.rebuild_phi(t, (lab == 0) & (nfol > 0), logpsi, SE, NG)
    Lflat = np.ones(D * nsteps); Lidx = (np.arange(D)[:, None] * nsteps + np.arange(nsteps)[None, :]).astype(np.int64)
    pchild = np.zeros(N)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); nacc = 0
    hw = W / HB
    for sw in range(sweeps):
        expo_step = np.exp(logPhiG).reshape(nsteps, per).sum(1) * GDT
        bg = lab == 0
        for i in range(D):
            cnt = np.bincount(step[bg & (c == i)], minlength=nsteps).astype(float)
            EL, Lk[i], Pm[i], pi0[i], _ = baum_welch(cnt, phi[i, sbin] * expo_step, Lk[i], Pm[i], pi0[i],
                                                     rng.uniform(size=nsteps))
            Lflat[i * nsteps:(i + 1) * nsteps] = EL
        lamG = R.resp_grid(t, c, A.sum(0), cpar, gpar, NG)
        for i in range(D):
            lamG += Lflat[Lidx[i, gstep]] * phi[i, gbin]
        R.gibbs(t, c, step, binidx, kptr, pl, lag, Lflat, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol,
                rng.uniform(size=N), pchild, logpsi, SE, logPhiC, logPhiG, lamG, NG)
        bg = lab == 0
        isdist = bg & (nfol > 0)
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lflat[i * nsteps:(i + 1) * nsteps] * expo_step)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        Wm = R.lag_exposure(t, c, T, logpsi, SE, isdist, LE)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            res = minimize(R.kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], Wm[j]), method="L-BFGS-B",
                           bounds=[(np.log(R.C_LO), np.log(R.C_HI)), (np.log(R.G_LO), np.log(R.G_HI))],
                           options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        M = np.array([np.sum(Wm[j] * np.diff((1.0 - (1.0 + LE / cpar[j]) ** (-gpar[j])) /
                                           (1.0 - (1.0 + R.L_CUT / cpar[j]) ** (-gpar[j])))) for j in range(D)])
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        A = cnt / np.maximum(M[None, :], 1e-12)
        fo = lab == 1; pf = par[fo]
        hist = np.bincount(nfol[bg], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pcount = hist / hist.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        lamG = R.resp_grid(t, c, A.sum(0), cpar, gpar, NG)
        for i in range(D):
            lamG += Lflat[Lidx[i, gstep]] * phi[i, gbin]
        nb_, eb_ = R.psi_stats(t, lab, isdist, lamG, logPhiG, SE, NG)
        ps = np.exp(logpsi)
        newp = np.where(eb_ > 0, ps * (nb_ + 0.5) / (eb_ + 0.5), ps)
        newp = np.minimum(R.pava_nondec(np.minimum(newp, 1.0), eb_ / np.maximum(ps, 1e-9) + 1e-9), 1.0)
        logpsi = np.log(np.maximum(newp, 1e-3))
        logPhiC, logPhiG = R.rebuild_phi(t, isdist, logpsi, SE, NG)
        if sw >= burn:
            accA += A; accF += np.bincount(c, weights=pchild, minlength=D) / n; nacc += 1
    A = accA / nacc; f = np.clip(accF / nacc, 0.0, 1.0)
    A = np.where(A < 1e-4, 0.0, A)
    return {"response_matrix": [[float(x) for x in row] for row in A.round(6)],
            "response_fraction": [float(x) for x in f.round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(fit(a.data_dir), fh, indent=1)
