"""Shared fit loop of the two correct alternatives (ar_level_variant.py, mmpp_comparator.py) of #392708.

The role sampler (exogenous primary / later trade / evoked primary, impact weights updated exactly), the kernel and
the burst M-steps are imported from the reference (../estimate.py). What differs from the reference: the model of
the hidden activity level (passed in as an object with `init(n_exo_shape)`, `sample(n_exo, prof_step, rng)` ->
(level values, state index per step) and `update()`), the number of sweeps and the seed, and the impact exponent,
which is fitted on a fixed grid of the stated range (step 0.01, parabolic refinement) instead of by a bounded
scalar search.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as R              # noqa: E402  the reference (role sampler, kernel, helpers)

D = R.D
AGRID = np.arange(R.ALPHA_LO, R.ALPHA_HI + 1e-9, 0.01)


def alpha_on_grid(prof):
    vals = np.array([prof(a) for a in AGRID])
    k = int(np.argmin(vals))
    if 0 < k < len(AGRID) - 1:
        y0, y1, y2 = vals[k - 1], vals[k], vals[k + 1]
        den = y0 - 2 * y1 + y2
        if den > 0:
            return float(AGRID[k] + 0.5 * (y0 - y2) / den * (AGRID[1] - AGRID[0]))
    return float(AGRID[k])


def fit(data_dir, level_model, sweeps, seed):
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    inst = tr["instrument"].to_numpy(np.int64)
    v = tr["value"].to_numpy(float)
    o = np.argsort(t, kind="stable")
    t, inst, v = t[o], inst[o], v[o]
    n = len(t)
    T = t1 - t0
    ns = int(np.ceil(T / R.STEP))
    stp = np.minimum((t / R.STEP).astype(np.int64), ns - 1)
    hbin = (((t + t0) % R.DAY) // 3600).astype(np.int64) % R.NPROF
    shour = ((((np.arange(ns) + 0.5) * R.STEP + t0) % R.DAY) // 3600).astype(np.int64) % R.NPROF
    rem = T - t
    start, src, gap = R.candidate_lists(t)
    cnt_i = np.bincount(inst, minlength=D).astype(float)
    B = np.full((D, D), 0.1)
    kc = np.full(D, 6.0)
    kg = np.full(D, 0.6)
    al = 0.5
    pn = np.r_[0.6, np.full(R.NFMAX, 0.4 / R.NFMAX)]
    qmix = np.full((D, D), 1.0 / D)
    hden = np.full(R.NB_H, 1.0 / R.NB_H)
    prof = np.repeat((0.4 * cnt_i / T)[:, None], R.NPROF, 1)
    role = np.zeros(n, np.int64)
    head = np.full(n, -1, np.int64)
    nfol = np.zeros(n, np.int64)
    nch = np.zeros(n, np.int64)
    w = v ** al
    pendo = np.zeros(n)
    Gc = R.censored_mass(inst, rem, kc, kg)
    Cm = B[:, inst].sum(0) * Gc
    level_model.init((D, ns))
    burn = sweeps // 2
    accB = np.zeros((D, D))
    accA = 0.0
    accF = np.zeros(D)
    nacc = 0
    hw = R.WIN / R.NB_H
    for it in range(sweeps):
        exo = role == 0
        n_exo = np.zeros((D, ns))
        np.add.at(n_exo, (inst[exo], stp[exo]), 1.0)
        lev, li = level_model.sample(n_exo, prof[:, shour] * R.STEP, rng)
        R.sweep(t, inst, v, stp, hbin, start, src, gap, lev, li, prof, B, kc, kg, al, pn, qmix, hden,
                role, head, nfol, nch, w, Cm, rng.uniform(size=n), pendo)
        level_model.update()
        exo = role == 0
        num = np.zeros((D, R.NPROF))
        np.add.at(num, (inst[exo], hbin[exo]), 1.0)
        den = np.zeros((D, R.NPROF))
        for i in range(D):
            np.add.at(den[i], shour, lev[li[i]] * R.STEP)
        prof = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ev = np.flatnonzero(role == 2)
        pa = head[ev]
        for j in range(D):
            sel = inst[pa] == j
            if sel.sum() < 5:
                continue
            mj = inst == j
            r = minimize(R.kernel_nll, np.log([kc[j], kg[j]]), args=(t[ev[sel]] - t[pa[sel]], w[mj], rem[mj]),
                         method="L-BFGS-B", bounds=[(np.log(R.C_LO), np.log(R.C_HI)), (np.log(R.G_LO), np.log(R.G_HI))],
                         options={"maxiter": 30})
            kc[j], kg[j] = np.exp(r.x)
        Gc = R.censored_mass(inst, rem, kc, kg)
        cnt = np.zeros((D, D))
        np.add.at(cnt, (inst[ev], inst[pa]), 1.0)
        nchild = np.bincount(pa, minlength=n).astype(float)
        S = R.prior_value(t, inst, v, role, head)

        def profile(a):
            ww = (S + v) ** a - S ** a
            expo = np.bincount(inst, weights=ww * Gc, minlength=D)
            return -(np.sum(nchild * np.log(ww)) - np.sum(cnt.sum(0) * np.log(np.maximum(expo, 1e-300))))

        al = alpha_on_grid(profile)
        w = (S + v) ** al - S ** al
        expo = np.bincount(inst, weights=w * Gc, minlength=D)
        B = cnt / np.maximum(expo[None, :], 1e-12)
        Cm = B[:, inst].sum(0) * Gc
        prim = role != 1
        hist = np.bincount(nfol[prim], minlength=R.NFMAX + 1)[:R.NFMAX + 1].astype(float) + 0.5
        pn = hist / hist.sum()
        fo = np.flatnonzero(role == 1)
        pf = head[fo]
        qc = np.zeros((D, D))
        np.add.at(qc, (inst[pf], inst[fo]), 1.0)
        qc += 0.5
        qmix = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(np.int64), R.NB_H - 1), minlength=R.NB_H) + 0.5
        hden = hb / hb.sum()
        if it >= burn:
            accB += B
            accA += al
            accF += np.bincount(inst, weights=pendo, minlength=D) / cnt_i
            nacc += 1
    B = accB / nacc
    B = np.where(B < 1e-4, 0.0, B)
    return {"reaction_matrix": [[float(x) for x in row] for row in B.round(6)],
            "impact_exponent": float(round(accA / nacc, 6)),
            "endogenous_fraction": [float(x) for x in np.clip(accF / nacc, 0.0, 1.0).round(6)]}
