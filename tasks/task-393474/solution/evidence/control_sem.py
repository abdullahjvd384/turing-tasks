"""Science controls: the reference fit (../estimate.py) with one crux treatment changed or removed.

Each control is selected by name (CONTROLS below) and returns the task's deliverable:
  plain        Poisson responses (#393534's model, 400 sweeps as #393534): salience law fixed at nu = 1; the variance is read
               off the sampled response counts by the count moment sum n (n - 1) / sum m^2 - 1
  warmstart    the correct salience model, started from a near-Poisson law (normal, mean 1, sd 0.3) and run
               300 sweeps (a Poisson warm start with a common sweep budget)
  nocm         the correct salience model without co-evoked clusters
  nolevel      the correct salience model without an activity level (daily profile only)
  hourblocks   the correct salience model with a free level per clock hour instead of a persistent level
               (a flexible level model: passes five of the six hidden files, fails hidden_5 by a hairline)
nocm, nolevel and hourblocks run 400 sweeps from a wide start on [0, 6] (the settings their stored answers were
computed with; the reference runs 600 sweeps from a start on [0, 8]).

usage: python control_sem.py <control> --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as R              # noqa: E402

GRID = R.GRID
CONTROLS = {
    "plain": dict(pi_init="delta", V_report="labels", sweeps=400),
    "warmstart": dict(pi_init="narrow", sweeps=300),
    "nocm": dict(use_cm=False, sweeps=400, start_max=6.0),
    "nolevel": dict(level="none", sweeps=400, start_max=6.0),
    "hourblocks": dict(level="hour", sweeps=400, start_max=6.0),
}


def fit(data_dir, pi_init="wide", sweeps=600, V_report="law", use_cm=True, level="ffbs", seed=0, start_max=8.0):
    D, DT, K, Q, W, HB, NMAX, L_CUT = R.D, R.DT, R.K, R.Q, R.W, R.HB, R.NMAX, R.L_CUT
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/calls.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    N = len(t); T = t1 - t0
    nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    cidx = np.nonzero(cb < L_CUT)[0]
    kptr, pl, lag = R.make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 1.0)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)] if use_cm else np.r_[1.0, np.zeros(NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.6 * n / T)[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-R.LOG_RANGE, R.LOG_RANGE, Q); Lq = np.exp(logL)
    if pi_init == "delta":
        pi = np.where(np.isclose(GRID, 1.0), 1.0, 0.0)
    elif pi_init == "narrow":
        pi = np.exp(-0.5 * ((GRID - 1.0) / 0.3) ** 2)
    else:
        pi = np.where(GRID <= start_max, 1.0, 0.0); pi[0] = pi.sum()
    pi = pi / pi.sum()
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    nch = np.zeros(N, np.int64)
    if level == "ffbs":
        Lidx = np.zeros((D, nsteps), np.int64); Lval = Lq
    else:            # level values per step held directly in Lval, indexed by Lidx
        Lval = np.ones(D * nsteps)
        Lidx = (np.arange(D)[:, None] * nsteps + np.arange(nsteps)[None, :]).astype(np.int64)
    hour = np.arange(nsteps) // 60
    pchild = np.zeros(N)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); accV = 0.0; nacc = 0
    hw = W / HB
    for sw in range(sweeps):
        bg = lab == 0
        if level == "ffbs":
            pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
            jumps, ss2, ndraw = R.ffbs(c, step, bg, phi, sbin, nsteps, Lq, pri, p,
                                       rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx)
            sigma = float(np.sqrt(ss2 / ndraw)); p = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
        elif level == "hour":
            for i in range(D):
                cnt = np.bincount(hour[step[bg & (c == i)]], minlength=hour[-1] + 1).astype(float)
                ex = np.bincount(hour, weights=phi[i, sbin] * DT, minlength=hour[-1] + 1)
                Lval[i * nsteps:(i + 1) * nsteps] = ((cnt + 0.5) / (ex + 0.5))[hour]
        logpi = np.log(np.maximum(pi, 1e-300))
        msum = A.sum(0)
        ET = np.array([[R.post_mean(logpi, GRID, nn, msum[j]) for nn in range(R.NT)] for j in range(D)])
        if use_cm:
            R.gibbs(c, step, binidx, kptr, pl, lag, Lval, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol,
                    nch, rng.uniform(size=N), pchild, ET, cb, logpi, GRID)
        else:
            nofol = np.full(N, R.NMAX, np.int64)          # every cluster "full": no follower can attach
            sav = nfol
            R.gibbs(c, step, binidx, kptr, pl, lag, Lval, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nofol,
                    nch, rng.uniform(size=N), pchild, ET, cb, logpi, GRID)
            nfol = sav
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            lv = Lq[Lidx[i]] if level == "ffbs" else Lval[i * nsteps:(i + 1) * nsteps]
            np.add.at(den[i], sbin, lv * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        Gfac = np.ones(N)
        Gfac[cidx] = [R.gcdf(cb[l], cpar[c[l]], gpar[c[l]]) for l in cidx]
        mlist = A.sum(0)[c] * Gfac
        w = R.salience_posterior(logpi, nch.astype(float), mlist)
        Enu = w @ GRID
        if pi_init != "delta":
            pi = w.mean(0)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            cj = c == j
            res = minimize(R.kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], cb[cj], Enu[cj]),
                           method="L-BFGS-B", bounds=[(np.log(R.C_LO), np.log(R.C_HI)), (np.log(R.G_LO), np.log(R.G_HI))],
                           options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        Mw = np.bincount(c, weights=Enu, minlength=D).astype(float)
        Gc = np.array([R.gcdf(cb[l], cpar[c[l]], gpar[c[l]]) for l in cidx])
        np.subtract.at(Mw, c[cidx], Enu[cidx] * (1.0 - Gc))
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        A = cnt / np.maximum(Mw[None, :], 1e-12)
        if use_cm:
            fo = lab == 1; pf = par[fo]
            hist = np.bincount(nfol[bg], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
            pcount = hist / hist.sum()
            qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
            q = qc / qc.sum(1, keepdims=True)
            hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
            h = hb / hb.sum()
        if sw >= burn:
            mu = float(pi @ GRID)
            if V_report == "labels":
                Vs = float((nch * (nch - 1.0)).sum() / ((A.sum(0)[c] * Gfac * mu) ** 2).sum() - 1.0)
            else:
                Vs = float(pi @ GRID ** 2) / mu ** 2 - 1.0
            accA += A * mu; accV += Vs
            accF += np.bincount(c, weights=pchild, minlength=D) / n; nacc += 1
    A = accA / nacc; f = np.clip(accF / nacc, 0.0, 1.0)
    A = np.where(A < 1e-4, 0.0, A)
    return {"response_matrix": [[float(x) for x in row] for row in A.round(6)],
            "response_fraction": [float(x) for x in f.round(6)],
            "salience_variance": float(round(max(accV / nacc, 0.0), 6))}


def make(name):
    return lambda data_dir: fit(data_dir, **CONTROLS[name])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("control", choices=sorted(CONTROLS))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(make(a.control)(a.data_dir), fh, indent=1)
