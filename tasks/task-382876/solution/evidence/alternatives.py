"""Two correct alternatives to the reference (informed-trade-cascades), run LIVE in the verifier.

Both reuse the reference's role sampler (`sweep_roles`, the latent decision / cause structure the instruction states)
and its kernel code, imported from a copy of solution/estimate.py shipped next to this file as ref_core.py. They
differ from the reference in everything else:

  level  mmpp: an 8-state Markov-modulated level with FREE state values and a FREE 8 x 8 transition matrix
               (Baum-Welch-style updates from the sampled paths), shared by the three instruments;
         ar:   a log-AR(1) level on a 41-point grid with the full discretised Gaussian transition matrix,
               coefficient and spread estimated from the sampled paths;
         (reference: Markov jump process, keep-or-redraw from a log-normal prior)
  R      mmpp: the spectral radius of the COUNTED endogenous trade-level matrix (endogenous trades whose parent is
               an endogenous trade, every trade of each evoked decision, per unit kernel mass of the parents);
         ar:   (I + M) B1 as in the reference;
  f      mmpp: share of trades labelled endogenous in the sampled configurations (no Rao-Blackwellisation);
         ar:   Rao-Blackwellised, as in the reference;
  sweeps / seed: mmpp 340 sweeps seed 11; ar 320 sweeps seed 23 (reference: 300, seed 0).

usage (inside an estimator directory with ref_core.py): python3 alternatives.py --level mmpp|ar --data-dir D --output F
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import sys

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_core as rc  # noqa: E402

D = rc.D


@njit(cache=False)
def ffbs_full(counts, expo, vals, P, init, u_end, u_step, path, lo, hi):
    """FFBS with a transition matrix P (states x states), Poisson counts with means vals[q] * expo. Column q of P is
    used on rows lo[q]..hi[q] only (band): the entries outside are below 1e-17 of their row's largest (see band()),
    so the sums are those of the full matrix to double precision."""
    ns = counts.shape[1]; nq = vals.shape[0]
    lv = np.log(vals)
    filt = np.zeros((ns, nq)); pred = np.zeros(nq)
    for i in range(D):
        for s in range(ns):
            top = -1e300
            for q in range(nq):
                v = counts[i, s] * lv[q] - vals[q] * expo[i, s]
                filt[s, q] = v
                if v > top:
                    top = v
            for q in range(nq):
                filt[s, q] = np.exp(filt[s, q] - top)
        z = 0.0
        for q in range(nq):
            filt[0, q] *= init[q]; z += filt[0, q]
        for q in range(nq):
            filt[0, q] /= z
        for s in range(1, ns):
            for q in range(nq):
                acc = 0.0
                for r in range(lo[q], hi[q] + 1):
                    acc += filt[s - 1, r] * P[r, q]
                pred[q] = acc
            z = 0.0
            for q in range(nq):
                filt[s, q] *= pred[q]; z += filt[s, q]
            for q in range(nq):
                filt[s, q] /= z
        acc = 0.0; cur = nq - 1
        for q in range(nq):
            acc += filt[ns - 1, q]
            if u_end[i] <= acc:
                cur = q; break
        path[i, ns - 1] = cur
        for s in range(ns - 2, -1, -1):
            z = 0.0
            for q in range(lo[cur], hi[cur] + 1):
                z += filt[s, q] * P[q, cur]
            x = u_step[i, s] * z; acc = 0.0; nxt = hi[cur]
            for q in range(lo[cur], hi[cur] + 1):
                acc += filt[s, q] * P[q, cur]
                if x <= acc:
                    nxt = q; break
            cur = nxt
            path[i, s] = cur


def band(P, rel=1e-17):
    """Row range per column of P holding every entry >= rel x the largest entry of its row."""
    keep = P >= rel * P.max(1, keepdims=True)
    lo = np.array([np.flatnonzero(keep[:, q])[0] for q in range(P.shape[1])], np.int64)
    hi = np.array([np.flatnonzero(keep[:, q])[-1] for q in range(P.shape[1])], np.int64)
    return lo, hi


def ar_transition(grid, a, sd):
    """Discretised log-AR(1) transition on the grid (rows sum to 1)."""
    s = sd * np.sqrt(max(1.0 - a * a, 1e-6))
    P = np.exp(-0.5 * ((grid[None, :] - a * grid[:, None]) / s) ** 2)
    return P / P.sum(1, keepdims=True)


def fit(data_dir, level="mmpp", sweeps=None, seed=None):
    sweeps = sweeps or (340 if level == "mmpp" else 320)
    seed = (11 if level == "mmpp" else 23) if seed is None else seed
    rng = np.random.default_rng(seed)
    trades = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t_start, t_end = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = trades["time"].to_numpy(float) - t_start
    inst = trades["instrument"].to_numpy(np.int64)
    order = np.argsort(t, kind="stable"); t, inst = t[order], inst[order]
    n = len(t); span = t_end - t_start
    nsteps = int(span / rc.STEP)
    step = np.minimum((t / rc.STEP).astype(np.int64), nsteps - 1)
    hour = (((t + t_start) % rc.DAY) / 3600.0).astype(np.int64) % rc.HOURS
    step_hour = ((((np.arange(nsteps) + 0.5) * rc.STEP + t_start) % rc.DAY) / 3600.0).astype(np.int64) % rc.HOURS
    horizon = span - t
    start, who, gap = rc.earlier_within(t)
    n_by = np.bincount(inst, minlength=D).astype(float)
    B0 = np.full((D, D), 0.15); B1 = np.full((D, D), 0.08)
    cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    rcount = np.r_[0.8, np.full(rc.MAX_FURTHER, 0.2 / rc.MAX_FURTHER)]
    qmat = np.full((D, D), 1.0 / D); hist = np.full(rc.DELAY_BINS, 1.0 / rc.DELAY_BINS)
    prof = np.repeat((0.4 * n_by / span)[:, None], rc.HOURS, 1)
    if level == "mmpp":
        nq = 8
        vals = np.exp(np.linspace(-1.5, 1.5, nq))
        P = np.full((nq, nq), 0.02 / (nq - 1)); np.fill_diagonal(P, 0.98)
        init = np.full(nq, 1.0 / nq)
    else:
        nq = 41
        grid = np.linspace(-3.0, 3.0, nq); vals = np.exp(grid)
        a_coef, sd = np.exp(-rc.STEP / 1800.0), 0.5
        P = ar_transition(grid, a_coef, sd)
        init = np.exp(-0.5 * (grid / sd) ** 2); init /= init.sum()
    role = np.zeros(n, np.int64); parent = np.full(n, -1, np.int64); nfur = np.zeros(n, np.int64)
    kids = np.zeros((n, D), np.int64)
    path = np.zeros((D, nsteps), np.int64); p_endo = np.zeros(n)
    mass = np.empty(n)
    for j in range(D):
        sel = inst == j
        mass[sel] = rc.kern_cdf(horizon[sel], cpar[j], gpar[j])
    burn = sweeps // 2
    accB0 = np.zeros((D, D)); accB1 = np.zeros((D, D)); accF = np.zeros(D); accR = 0.0; nacc = 0
    for sw in range(sweeps):
        exo = role == rc.EXO
        counts = np.zeros((D, nsteps)); np.add.at(counts, (inst[exo], step[exo]), 1.0)
        expo = prof[:, step_hour] * rc.STEP
        lo, hi = band(P)
        ffbs_full(counts, expo, vals, P, init, rng.uniform(size=D), rng.uniform(size=(D, nsteps)), path, lo, hi)
        logratio = np.log(np.maximum(B0, rc.FLOOR)) - np.log(np.maximum(B1, rc.FLOOR))
        comp = ((B0 - B1).T[inst] * mass[:, None]).sum(1)
        gain = (kids * logratio.T[inst]).sum(1) - comp
        lead = np.where(role == rc.FURTHER, parent, np.arange(n))
        dgain = np.bincount(lead, weights=gain, minlength=n)
        rc.sweep_roles(inst, step, hour, start, who, gap, vals, path, prof, B0, B1, cpar, gpar, rcount, qmat, hist,
                       role, parent, nfur, kids, gain, dgain, logratio, rng.uniform(size=n), p_endo, 0)
        # level parameters from the sampled paths
        if level == "mmpp":
            tr = np.zeros((nq, nq))
            for i in range(D):
                np.add.at(tr, (path[i, :-1], path[i, 1:]), 1.0)
            tr += 0.1 + np.eye(nq) * 5.0
            P = tr / tr.sum(1, keepdims=True)
            occ = np.bincount(path.ravel(), minlength=nq).astype(float)
            init = (occ + 1.0) / (occ.sum() + nq)
            num = np.zeros(nq); den = np.zeros(nq)
            for i in range(D):
                np.add.at(num, path[i], counts[i]); np.add.at(den, path[i], expo[i])
            newv = (num + 0.5) / (den + 0.5 / vals)
            order_v = np.argsort(newv); vals = newv[order_v]
            scale = (vals * init[order_v]).sum() / init.sum()
            vals = vals / scale
            P = P[np.ix_(order_v, order_v)]; init = init[order_v]
        else:
            x = grid[path]
            sd = float(np.clip(x.std(), 0.05, 1.5))
            xc = x - x.mean(1, keepdims=True)
            a_coef = float(np.clip((xc[:, 1:] * xc[:, :-1]).sum() / max((xc[:, :-1] ** 2).sum(), 1e-12), 0.0, 0.99999))
            P = ar_transition(grid, a_coef, sd)
            init = np.exp(-0.5 * (grid / sd) ** 2); init /= init.sum()
            vals = np.exp(grid - 0.5 * sd * sd)
        exo = role == rc.EXO
        num = np.zeros((D, rc.HOURS)); np.add.at(num, (inst[exo], hour[exo]), 1.0)
        den = np.zeros((D, rc.HOURS))
        for i in range(D):
            np.add.at(den[i], step_hour, vals[path[i]] * rc.STEP)
        prof = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ev = np.flatnonzero(role == rc.EVOKED); par = parent[ev]; lags = t[ev] - t[par]
        for j in range(D):
            sel = inst[par] == j
            if sel.sum() < 5:
                continue
            res = minimize(rc.kern_negloglik, np.log([cpar[j], gpar[j]]), args=(lags[sel], horizon[inst == j]),
                           method="L-BFGS-B", bounds=[np.log(rc.C_RANGE), np.log(rc.G_RANGE)], options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        for j in range(D):
            sel = inst == j
            mass[sel] = rc.kern_cdf(horizon[sel], cpar[j], gpar[j])
        lead = np.where(role == rc.FURTHER, parent, np.arange(n))
        endo_trade = role[lead] == rc.EVOKED
        for cause, Bc in ((False, B0), (True, B1)):
            pick = endo_trade[par] == cause
            cnt = np.zeros((D, D)); np.add.at(cnt, (inst[ev[pick]], inst[par[pick]]), 1.0)
            expos = np.bincount(inst[endo_trade == cause], weights=mass[endo_trade == cause], minlength=D)
            Bc[:] = cnt / np.maximum(expos[None, :], 1e-12)
        prim = role != rc.FURTHER
        fur = np.flatnonzero(role == rc.FURTHER); fl = parent[fur]
        h = np.bincount(nfur[prim], minlength=rc.MAX_FURTHER + 1)[:rc.MAX_FURTHER + 1].astype(float) + 0.5
        rcount = h / h.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (inst[fl], inst[fur]), 1.0); qc += 0.5
        qmat = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fur] - t[fl]) / (rc.WINDOW / rc.DELAY_BINS)).astype(int), rc.DELAY_BINS - 1),
                         minlength=rc.DELAY_BINS).astype(float) + 0.5
        hist = hb / hb.sum()
        if sw >= burn:
            accB0 += B0; accB1 += B1; nacc += 1
            if level == "mmpp":
                # counted endogenous trade-level matrix: endogenous trades (every trade of each evoked decision)
                # whose parent (the decision's parent) is an endogenous trade, per unit kernel mass of those parents
                endo_idx = np.flatnonzero(endo_trade)
                dec_parent = parent[lead[endo_idx]]
                ok = endo_trade[dec_parent]
                cnt = np.zeros((D, D)); np.add.at(cnt, (inst[endo_idx[ok]], inst[dec_parent[ok]]), 1.0)
                expos = np.bincount(inst[endo_trade], weights=mass[endo_trade], minlength=D)
                accR += rc.spectral_radius(cnt / np.maximum(expos[None, :], 1e-12))
                accF += np.bincount(inst, weights=endo_trade.astype(float), minlength=D) / n_by
            else:
                M = np.zeros((D, D)); np.add.at(M, (inst[fur], inst[fl]), 1.0)
                M /= np.maximum(np.bincount(inst[prim], minlength=D), 1)[None, :]
                accR += rc.spectral_radius((np.eye(D) + M) @ B1)
                accF += np.bincount(inst, weights=p_endo, minlength=D) / n_by
    B0m = accB0 / nacc; B1m = accB1 / nacc
    return {"exogenous_response": [[float(x) for x in r] for r in np.where(B0m < 1e-4, 0.0, B0m).round(6)],
            "endogenous_response": [[float(x) for x in r] for r in np.where(B1m < 1e-4, 0.0, B1m).round(6)],
            "reflexivity": float(round(accR / nacc, 6)),
            "endogenous_fraction": [float(x) for x in np.clip(accF / nacc, 0.0, 1.0).round(6)]}


def main(level, argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--level", default=level)
    ap.add_argument("--sweeps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--diag", default=None)
    a = ap.parse_args(argv)
    out = fit(a.data_dir, a.level, a.sweeps, a.seed)
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main("mmpp")
