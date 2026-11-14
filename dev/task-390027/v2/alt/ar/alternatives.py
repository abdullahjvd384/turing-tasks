"""Two correct alternatives to the reference (common-shock-contagion, task 390027), run LIVE in the verifier.

Both reuse the reference's latent-label sampler (`sweep_roles`: background / follow-on / evoked / common-shock labels
with the shock time integrated out) and its kernel and cluster code, imported from a copy of solution/estimate.py
shipped next to this file as ref_core.py. They differ from the reference in everything else:

  level  mmpp: an 8-state Markov-modulated level with FREE state values and a FREE 8 x 8 transition matrix
               (updated from the sampled paths), shared law for the three instruments;
         ar:   a log-AR(1) level on a 41-point grid with the full discretised Gaussian transition matrix,
               coefficient and spread estimated from the sampled paths;
         (reference: Markov jump process, keep-or-redraw from a log-normal prior)
  R      mmpp: spectral radius of the COUNTED decision-level matrix (evoked decisions on i whose parent trade
               belongs to a decision with primary trade on j, per unit kernel mass of the primary trades on j);
         ar:   B (I + C) with C COUNTED (follow-on trades on k per primary trade on j in the sampled labels);
         (reference: B (I + C) with C = E[n] q from the fitted burst law)
  f, s   mmpp: shares of trades labelled endogenous / shock in the sampled configurations (no Rao-Blackwellisation);
         ar:   Rao-Blackwellised, as in the reference;
  shock  mmpp: shock-set law pi fixed uniform over the four sets for the first 40 sweeps, then estimated; trigger
               rate a 3-state Markov-modulated Poisson process with FREE rates and a FREE 3 x 3 transition matrix per
               60-s step (forward filtering / backward sampling from the cluster times);
         ar:   pi as the reference; trigger rate the reference's keep-or-redraw jump process (ref_core.sample_path);
         both: one lag histogram per instrument, as the reference (cluster code shared);
  sweeps / seed: mmpp 340 sweeps seed 11; ar 320 sweeps seed 23 (reference: 300, seed 0).

usage (inside an estimator directory with ref_core.py): python3 alternatives.py --level mmpp|ar --data-dir D --output F
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_core as rc  # noqa: E402

NI = rc.NI


@njit(cache=False)
def ffbs_banded(counts, expo, vals, P, init, u_end, u_step, path, lo, hi):
    """FFBS with transition matrix P, Poisson counts with means vals[q] * expo. Column q of P is used on rows
    lo[q]..hi[q] only: the entries outside are below 1e-17 of their row's largest (band()), so the sums equal those
    of the full matrix to double precision."""
    ns = counts.shape[1]; nq = vals.shape[0]
    lv = np.log(vals)
    filt = np.zeros((ns, nq)); pred = np.zeros(nq)
    for i in range(NI):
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


@njit(cache=False)
def ffbs_one(counts, expo, vals, P, init, u_end, u_step, path):
    """FFBS of one Markov-modulated Poisson path (full transition matrix P, few states)."""
    ns = counts.shape[0]; nq = vals.shape[0]
    filt = np.zeros((ns, nq))
    for s in range(ns):
        z = 0.0
        for q in range(nq):
            v = np.exp(counts[s] * np.log(vals[q]) - vals[q] * expo[s])
            if s == 0:
                v *= init[q]
            else:
                pr = 0.0
                for r in range(nq):
                    pr += filt[s - 1, r] * P[r, q]
                v *= pr
            filt[s, q] = v; z += v
        for q in range(nq):
            filt[s, q] /= z
    acc = 0.0; cur = nq - 1
    for q in range(nq):
        acc += filt[ns - 1, q]
        if u_end <= acc:
            cur = q; break
    path[ns - 1] = cur
    w = np.zeros(nq)
    for s in range(ns - 2, -1, -1):
        z = 0.0
        for q in range(nq):
            w[q] = filt[s, q] * P[q, cur]; z += w[q]
        acc = 0.0; nxt = nq - 1
        for q in range(nq):
            acc += w[q] / z
            if u_step[s] <= acc:
                nxt = q; break
        cur = nxt; path[s] = cur


def band(P, rel=1e-17):
    keep = P >= rel * P.max(1, keepdims=True)
    lo = np.array([np.flatnonzero(keep[:, q])[0] for q in range(P.shape[1])], np.int64)
    hi = np.array([np.flatnonzero(keep[:, q])[-1] for q in range(P.shape[1])], np.int64)
    return lo, hi


def ar_transition(grid, a, sd):
    s = sd * np.sqrt(max(1.0 - a * a, 1e-6))
    P = np.exp(-0.5 * ((grid[None, :] - a * grid[:, None]) / s) ** 2)
    return P / P.sum(1, keepdims=True)


def fit(data_dir, level="mmpp", sweeps=None, seed=None):
    sweeps = sweeps or (340 if level == "mmpp" else 320)
    seed = (11 if level == "mmpp" else 23) if seed is None else seed
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t_start, t_end = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t_start
    inst = tr["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, inst = t[o], inst[o]
    n = len(t); span = t_end - t_start
    nslot = int(span / rc.STEP_S)
    slot = np.minimum((t / rc.STEP_S).astype(np.int64), nslot - 1)
    hbin = (((t + t_start) % rc.DAY_S) / 3600.0).astype(np.int64) % rc.NBIN
    slot_bin = ((((np.arange(nslot) + 0.5) * rc.STEP_S + t_start) % rc.DAY_S) / 3600.0).astype(np.int64) % rc.NBIN
    room = span - t
    start, src, gap = rc.lag_pairs(t)
    per_inst = np.bincount(inst, minlength=NI).astype(float)
    B = np.full((NI, NI), 0.12)
    cpar = np.full(NI, 6.0); gpar = np.full(NI, 0.6)
    pn = np.r_[0.8, np.full(rc.NCAP, 0.2 / rc.NCAP)]
    q = np.full((NI, NI), 1.0 / NI); h = np.full(rc.NH, 1.0 / rc.NH)
    prof = np.repeat((0.4 * per_inst / span)[:, None], rc.NBIN, 1)
    if level == "mmpp":
        nq = 8
        vals = np.exp(np.linspace(-1.5, 1.5, nq))
        P = np.full((nq, nq), 0.02 / (nq - 1)); np.fill_diagonal(P, 0.98)
        init = np.full(nq, 1.0 / nq)
    else:
        nq = 41
        grid = np.linspace(-3.0, 3.0, nq); vals = np.exp(grid)
        a_coef, sd = np.exp(-rc.STEP_S / 1800.0), 0.5
        P = ar_transition(grid, a_coef, sd)
        init = np.exp(-0.5 * (grid / sd) ** 2); init /= init.sum()
    lab = np.zeros(n, np.int64); par = np.full(n, -1, np.int64); nfo = np.zeros(n, np.int64)
    path = np.zeros((NI, nslot), np.int64); pendo = np.zeros(n); pshock = np.zeros(n); mass = np.zeros(n)
    ncap = n // 2 + 1
    clu = np.full(n, -1, np.int64); cmem = np.full((ncap, NI), -1, np.int64)
    cfree = np.arange(ncap - 1, -1, -1).astype(np.int64); nfree = np.array([ncap], np.int64)
    nu = 0.15 * per_inst.sum() / span / NI; pis = np.full(4, 0.25); dh = np.full((NI, rc.ND), 1.0 / rc.ND)
    nut = np.full(nslot, nu)
    if level == "mmpp":                                   # trigger rate: 3-state MMPP (relative rates)
        tv = np.array([0.2, 1.0, 5.0]); tP = np.full((3, 3), 0.01); np.fill_diagonal(tP, 0.98)
        tinit = np.full(3, 1.0 / 3); tpath = np.ones(nslot, np.int64)
    else:                                                 # trigger rate: the reference's keep-or-redraw path
        tvals = vals.copy() if len(vals) == rc.NGRID else np.exp(np.linspace(-rc.LOG_SPAN, rc.LOG_SPAN, rc.NGRID))
        tprior = np.exp(-0.5 * np.log(tvals) ** 2); tprior /= tprior.sum(); tpj = 1.0 - np.exp(-rc.STEP_S / 600.0)
        tstate = np.full(nslot, rc.NGRID // 2, np.int64)
    fixed = np.zeros(n, bool)
    rc.kernel_mass(inst, room, cpar, gpar, mass)
    keep_from = sweeps // 2
    sB = np.zeros((NI, NI)); sF = np.zeros(NI); sS = np.zeros(NI); sR = 0.0; kept = 0
    for sw in range(sweeps):
        exo = lab == 0
        counts = np.zeros((NI, nslot)); np.add.at(counts, (inst[exo], slot[exo]), 1.0)
        expo = prof[:, slot_bin] * rc.STEP_S
        lo, hi = band(P)
        ffbs_banded(counts, expo, vals, P, init, rng.uniform(size=NI), rng.uniform(size=(NI, nslot)), path, lo, hi)
        rc.sweep_roles(t, inst, slot, hbin, start, src, gap, vals, path, prof, B, mass, cpar, gpar, pn, q, h,
                       lab, par, nfo, rng.uniform(size=n), pendo, pshock, True, True, True, nut, pis, dh,
                       clu, cmem, cfree, nfree, fixed)
        exo = lab == 0
        counts = np.zeros((NI, nslot)); np.add.at(counts, (inst[exo], slot[exo]), 1.0)
        if level == "mmpp":
            trn = np.zeros((nq, nq))
            for i in range(NI):
                np.add.at(trn, (path[i, :-1], path[i, 1:]), 1.0)
            trn += 0.1 + np.eye(nq) * 5.0
            P = trn / trn.sum(1, keepdims=True)
            occ = np.bincount(path.ravel(), minlength=nq).astype(float)
            init = (occ + 1.0) / (occ.sum() + nq)
            num = np.zeros(nq); den = np.zeros(nq)
            for i in range(NI):
                np.add.at(num, path[i], counts[i]); np.add.at(den, path[i], expo[i])
            newv = (num + 0.5) / (den + 0.5 / vals)
            ov = np.argsort(newv); vals = newv[ov]
            vals = vals / ((vals * init[ov]).sum() / init.sum())
            P = P[np.ix_(ov, ov)]; init = init[ov]
        else:
            x = grid[path]
            sd = float(np.clip(x.std(), 0.05, 1.5))
            xc = x - x.mean(1, keepdims=True)
            a_coef = float(np.clip((xc[:, 1:] * xc[:, :-1]).sum() / max((xc[:, :-1] ** 2).sum(), 1e-12), 0.0, 0.99999))
            P = ar_transition(grid, a_coef, sd)
            init = np.exp(-0.5 * (grid / sd) ** 2); init /= init.sum()
            vals = np.exp(grid - 0.5 * sd * sd)
        prof = rc.update_profile(inst, hbin, lab, vals, path, slot_bin)
        rc.update_kernel(t, inst, lab, par, room, cpar, gpar)
        rc.kernel_mass(inst, room, cpar, gpar, mass)
        B = rc.update_responses(inst, lab, par, mass)
        pn, q, h = rc.update_bursts(t, inst, lab, par, nfo)
        sub, ncl, hist, anchor = rc.shock_stats(t, cmem, dh, rng.uniform(size=ncap))
        nu = max(ncl, 1) / span
        ca = np.bincount(np.clip((anchor / rc.STEP_S).astype(np.int64), 0, nslot - 1), minlength=nslot).astype(float)
        if level == "mmpp":
            ffbs_one(ca, np.full(nslot, nu * rc.STEP_S), tv, tP, tinit, rng.uniform(), rng.uniform(size=nslot), tpath)
            trn = np.zeros((3, 3)); np.add.at(trn, (tpath[:-1], tpath[1:]), 1.0); trn += 0.1 + np.eye(3) * 2.0
            tP = trn / trn.sum(1, keepdims=True)
            occ = np.bincount(tpath, minlength=3).astype(float); tinit = (occ + 1.0) / (occ.sum() + 3)
            num = np.bincount(tpath, weights=ca, minlength=3); den = occ * nu * rc.STEP_S
            tv = np.sort((num + 0.05) / (den + 0.05 / tv))
            rel = tv[tpath]
        else:
            used = np.zeros(rc.NGRID)
            rd = rc.sample_path(ca, np.full(nslot, nu * rc.STEP_S), tvals, tprior, tpj, rng.uniform(size=nslot),
                                rng.uniform(size=nslot), tstate, used)
            tpj = min(max(rd / (nslot - 1), 1e-6), 0.5); tprior = (used + 0.1) / (used + 0.1).sum()
            rel = tvals[tstate]
        nut = nu * rel / rel.mean()
        if level != "mmpp" or sw >= 40:
            pis = (sub + 0.5) / (sub + 0.5).sum()
        dh = (hist + 0.5) / (hist + 0.5).sum(1, keepdims=True)
        if sw >= keep_from:
            sB += B; kept += 1
            fo = lab == 1
            lead = np.where(fo, par, np.arange(n))          # the primary trade of every trade's decision
            if level == "mmpp":
                ev = np.flatnonzero(lab == 2)
                dec_of_parent = lead[par[ev]]
                cnt = np.zeros((NI, NI)); np.add.at(cnt, (inst[ev], inst[dec_of_parent]), 1.0)
                expos = np.bincount(inst[~fo], weights=mass[~fo], minlength=NI)
                sR += rc.spectral_radius(cnt / np.maximum(expos[None, :], 1e-12))
                sF += np.bincount(inst, weights=(lab[lead] == 2).astype(float), minlength=NI) / per_inst
                sS += np.bincount(inst, weights=(lab[lead] == 3).astype(float), minlength=NI) / per_inst
            else:
                C = np.zeros((NI, NI)); np.add.at(C, (inst[fo], inst[par[fo]]), 1.0)
                C /= np.maximum(np.bincount(inst[~fo], minlength=NI), 1)[None, :]
                sR += rc.spectral_radius(B @ (np.eye(NI) + C))
                sF += np.bincount(inst, weights=pendo, minlength=NI) / per_inst
                sS += np.bincount(inst, weights=pshock, minlength=NI) / per_inst
    mat = lambda M: [[float(x) for x in r] for r in np.where(M < 1e-6, 0.0, M).round(6)]
    vec = lambda v: [float(x) for x in np.clip(v, 0.0, 1.0).round(6)]
    return {"response_matrix": mat(sB / kept), "reflexivity": float(round(sR / kept, 6)),
            "endogenous_fraction": vec(sF / kept), "shock_fraction": vec(sS / kept)}


def main(level, argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--level", default=level)
    ap.add_argument("--sweeps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--diag", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    out = fit(a.data_dir, a.level, a.sweeps, a.seed)
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)
    if a.diag:
        with open(a.diag, "w") as fh:
            json.dump({"seconds": round(time.time() - t0, 1), "level": a.level}, fh)


if __name__ == "__main__":
    main("mmpp")
