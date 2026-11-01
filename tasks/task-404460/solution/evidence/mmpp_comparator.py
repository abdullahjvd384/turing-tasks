"""Structurally independent comparator (graded by the real verifier as the control `independent`; README,
Verification).

Two parts differ from the reference (../estimate.py):
  * the activity level of each instrument is a FINITE-STATE Markov-modulated Poisson process: KS = 12 free level
    values and a FREE KS x KS transition matrix per 60-s step, estimated by Baum-Welch from the exogenous primary
    trades of the current labelling (weak Dirichlet prior on every row; probability of leaving a state within
    one step capped at 60 / 1200, the stated persistence bound); the label sweep uses one level path drawn from
    this model's posterior in every sweep (the reference: a keep-or-redraw jump process on a fixed 41-point grid);
  * the reflexivity index is the spectral radius of the next-generation matrix COUNTED from the sampled
    cascades: every endogenous trade adds one to the cell (its instrument, the burst status of its decision) x
    (the instrument of its decision's parent, the burst status of the parent's decision), and each column is
    divided by the exposure of the parent trades of that type (the evocation mass of the kernel left before the
    end of the record). The reference instead assembles the matrix from fitted parameters (B, pi_S, pi_H, the
    mean burst size, the burst instrument matrix) by the multitype identity.
The label sweep (exogenous primary / later trade / evoked primary with cause inheritance and the inherited
burst probability) and the kernel and burst M-steps are imported from the reference. It runs twice as many
sweeps as the reference, from a different seed.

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
import estimate as R              # noqa: E402  the reference: pairs, kernel, label sweep

KS = 12
LEAVE_MAX = 60.0 / 1200.0     # one 60-s step (R.DT) of the stated correlation bound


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



def counted_next_generation(c, lab, par, nfol, cb, cpar, gpar):
    """6 x 6 next-generation matrix counted from one sampled labelling (index status * 3 + instrument)."""
    D = R.D
    N = c.shape[0]
    status = np.where(lab == 1, 1, (nfol > 0).astype(np.int64))      # burst status of each trade's decision
    prim = np.where(lab == 1, par, np.arange(N))                        # primary trade of each trade's decision
    endo = lab[prim] == 2
    x = np.flatnonzero(endo)
    p = par[prim[x]]                                                    # parent trade of the decision
    cnt = np.zeros((2 * D, 2 * D))
    np.add.at(cnt, (status[x] * D + c[x], status[p] * D + c[p]), 1.0)
    expo = np.zeros(2 * D)
    cc, gg = cpar[c], gpar[c]
    z = 1.0 - (1.0 + R.L_CUT / cc) ** (-gg)
    mass = np.where(cb >= R.L_CUT, 1.0, (1.0 - (1.0 + np.minimum(cb, R.L_CUT) / cc) ** (-gg)) / z)
    np.add.at(expo, status * D + c, mass)
    return cnt / np.maximum(expo[None, :], 1e-12)


def fit(data_dir, sweeps=800, seed=1):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/trades.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    D, DT, K, W, HB, NMAX = R.D, R.DT, R.K, R.W, R.HB, R.NMAX
    N = len(t); T = t1 - t0
    nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    kptr, pl, lag = R.make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    B = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    piv = np.array([0.2, 0.2, 0.2]); r = np.r_[0.0, np.full(NMAX, 1.0 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.4 * n / T)[:, None], K, 1)
    Lk = [np.exp(np.linspace(-1.5, 1.5, KS)) for _ in range(D)]
    Pm = [np.full((KS, KS), 0.02 / (KS - 1)) + np.eye(KS) * (0.98 - 0.02 / (KS - 1)) for _ in range(D)]
    pi0 = [np.full(KS, 1.0 / KS) for _ in range(D)]
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    cH = np.zeros(N, np.int64); cS = np.zeros(N, np.int64)
    Lflat = np.ones(D * nsteps); Lidx = (np.arange(D)[:, None] * nsteps + np.arange(nsteps)[None, :]).astype(np.int64)
    pchild = np.zeros(N)
    burn = sweeps // 2
    accB = np.zeros((D, D)); accK = np.zeros((2 * D, 2 * D)); accF = np.zeros(D); nacc = 0
    hw = W / HB
    for sw in range(sweeps):
        bg = lab == 0
        for i in range(D):
            cnt = np.bincount(step[bg & (c == i)], minlength=nsteps).astype(float)
            expo = phi[i, sbin] * DT
            EL, Lk[i], Pm[i], pi0[i], _ = baum_welch(cnt, expo, Lk[i], Pm[i], pi0[i], rng.uniform(size=nsteps))
            Lflat[i * nsteps:(i + 1) * nsteps] = EL
        R.gibbs(c, step, binidx, kptr, pl, lag, Lflat, Lidx, phi, B, cpar, gpar, piv, r, q, h, lab, par, nfol,
                cH, cS, rng.uniform(size=N), pchild)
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
        prim = np.flatnonzero(lab != 1)
        status = nfol[prim] > 0
        a = np.zeros(len(prim), np.int64)
        ev_ = lab[prim] == 2
        pp = par[prim[ev_]]
        a[ev_] = 1 + ((lab[pp] == 1) | (nfol[pp] > 0)).astype(np.int64)
        for g in range(3):
            sel = a == g
            piv[g] = (status[sel].sum() + 0.5) / (sel.sum() + 1.0)
        piv = np.clip(piv, 1e-4, 1 - 1e-4)
        hist = np.bincount(nfol[prim[status]], minlength=NMAX + 1)[:NMAX + 1].astype(float)
        hist[1:] += 0.5; hist[0] = 0.0
        r = hist / hist.sum()
        fo = lab == 1; pf = par[fo]
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        if sw >= burn:
            accB += B; accK += counted_next_generation(c, lab, par, nfol, cb, cpar, gpar)
            accF += np.bincount(c, weights=pchild, minlength=D) / n; nacc += 1
    Bm = accB / nacc; f = np.clip(accF / nacc, 0.0, 1.0)
    Bm = np.where(Bm < 1e-4, 0.0, Bm)
    Rm = float(np.max(np.abs(np.linalg.eigvals(accK / nacc))))
    return {"decision_matrix": [[float(x) for x in row] for row in Bm.round(6)],
            "reflexivity_index": round(Rm, 6),
            "endogenous_fraction": [float(x) for x in f.round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(fit(a.data_dir), fh, indent=1)
