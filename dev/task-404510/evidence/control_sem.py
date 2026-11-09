"""Negative science controls for #404510: the reference's stochastic EM with ONE part changed or removed.

usage: python control_sem.py <mode> --data-dir DIR --output FILE
modes:
  naive        no incompleteness model: ETAS on the recorded catalog (hidden events never imputed; missed = 0)
  thinned      incompleteness-aware thinning (the masked region and its thresholds are estimated exactly as in the
               reference) but hidden events do not trigger: they are imputed as children of recorded events or the
               background and are never parents (the 'undetected events do not trigger' approximation)
  nolevel      reference, constant background rate
  smoother_wX  reference, the forcing level replaced by a Gaussian kernel smoother of the sampled background events
               with standard deviation X days (generic nonparametric background)
  highcut      standard practice: raise the completeness magnitude to M 4.0 and fit ETAS above it (naive mode);
               missed = 0
Imports the reference (solution/estimate.py) as `estimate` for every shared helper.
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(HERE, "..", "..", "..", "tasks", "task-404510", "solution"), os.path.join(HERE, "..")):
    if os.path.exists(os.path.join(cand, "estimate.py")):
        sys.path.insert(0, os.path.abspath(cand))
        break
import numpy as np  # noqa: E402
from numba import njit  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from scipy.optimize import minimize, minimize_scalar  # noqa: E402

import estimate as E  # noqa: E402


@njit(cache=True)
def roots_only(t, m, trig, rate, K, alpha, c, p, beta, bA, bB, bH, mk_ptr, mk_idx, tM, mM, delta, kappa,
               out_t, out_m, out_par):
    """Hidden events as non-triggering children of triggering events (trig) or the background."""
    n = t.size
    z = E._Z(c, p)
    lo = 0
    hi = 0
    nout = 0
    wbuf = np.empty(n + 1)
    ncell = rate.size
    eb = 1.0 - math.exp(-beta * E.MMAX)
    for j in range(bA.size):
        x0 = bA[j]
        x1 = bB[j]
        hmax = bH[j]
        if hmax <= 0.0:
            continue
        FH = (1.0 - math.exp(-beta * hmax)) / eb
        while lo < n and t[lo] < x1 - E.TT:
            lo += 1
        while hi < n and t[hi] < x1:
            hi += 1
        ci = min(int(0.5 * (x0 + x1) / E.W_LEV), ncell - 1)
        wb = rate[ci] * (x1 - x0) * FH
        tot = wb
        for l in range(lo, hi):
            v = 0.0
            if trig[l]:
                a = max(x0 - t[l], 0.0)
                v = K * math.exp(alpha * m[l]) * (E._G(x1 - t[l], c, p, z) - E._G(a, c, p, z)) * FH
            wbuf[l - lo] = v
            tot += v
        nn = np.random.poisson(tot)
        for _ in range(nn):
            u = np.random.random() * tot
            comp = -1
            if u >= wb:
                u -= wb
                comp = lo
                while comp < hi - 1 and u >= wbuf[comp - lo]:
                    u -= wbuf[comp - lo]
                    comp += 1
            if comp < 0:
                x = x0 + np.random.random() * (x1 - x0)
            else:
                a = max(x0 - t[comp], 0.0)
                ga = E._G(a, c, p, z)
                gb = E._G(x1 - t[comp], c, p, z)
                x = min(max(t[comp] + E._Ginv(ga + np.random.random() * (gb - ga), c, p, z), x0), x1)
            mm = -math.log(1.0 - np.random.random() * (1.0 - math.exp(-beta * hmax))) / beta
            if mm >= E._h_at(x, mk_ptr[j], mk_ptr[j + 1], mk_idx, tM, mM, delta, kappa):
                continue
            if nout < out_t.size:
                out_t[nout] = x
                out_m[nout] = mm
                out_par[nout] = comp
                nout += 1
    return nout


def cp_safe(x, *args):
    """The reference's (c, p) objective; a degenerate step (p -> 1) is rejected instead of raising."""
    try:
        return E.cp_nll(x, *args)
    except ZeroDivisionError:
        return 1e300


def chain(tR, mR, T, seed, deadline, mode, width):
    if mode == "highcut":
        E.MMAX = 3.0                                  # M 4.0 to 7.0 (Python-level helpers read it at call time)
    E.seed_rng(seed)
    nR = tR.size
    ncell = int(math.ceil(T / E.W_LEV))
    clen = np.minimum(E.W_LEV, T - np.arange(ncell) * E.W_LEV)
    beta = E.beta_mle(mR)
    K, alpha, c, p = 0.1, 1.5, 0.01, 1.3
    K = 0.5 / (beta / max(beta - alpha, 0.2))
    r0 = 0.5 * nR / T
    grid = r0 * np.exp(np.linspace(math.log(0.03), math.log(8.0), E.S_LEV))
    pi = np.full(E.S_LEV, 1.0 / E.S_LEV)
    q = 0.5 * E.W_LEV / E.TAU_MIN
    rate = np.full(ncell, r0)
    t, m = tR.copy(), mR.copy()
    isU = np.zeros(nR, bool)
    par = np.full(nR, -1, np.int64)
    bins = None
    delta = kappa = float("nan")
    stats = []
    out_t, out_m, out_p = np.empty(400000), np.empty(400000), np.empty(400000, np.int64)
    impute = mode not in ("naive", "highcut")
    for sweep in range(E.N_PILOT + E.N_SWEEP):
        if time.time() > deadline and sweep > E.N_PILOT + 40:
            break
        if mode == "thinned":
            mrel = np.where(isU, -80.0, m)          # hidden events are never parents
            E.relabel(t, mrel, rate, K, alpha, c, p, par)
        else:
            E.relabel(t, m, rate, K, alpha, c, p, par)
        if sweep == E.N_PILOT and impute:
            delta, kappa = E.estimate_stai(tR, mR, K, alpha, c, p, beta)
            bins = E.build_bins(tR, mR, delta, kappa, T)
        if bins is not None:
            if mode == "thinned":
                keep = ~isU
            else:
                keep = E.visible_core(par, isU)
            if not keep.all():
                newidx = np.cumsum(keep) - 1
                par = np.where(par >= 0, newidx[np.maximum(par, 0)], -1)[keep]
                t, m, isU = t[keep], m[keep], isU[keep]
            if mode == "thinned":
                nn = roots_only(t, m, ~isU, rate, K, alpha, c, p, beta, bins["a"], bins["b"], bins["h"],
                                bins["ptr"], bins["idx"], bins["tM"], bins["mM"], delta, kappa, out_t, out_m, out_p)
            else:
                nn = E.leaves(t, m, rate, K, alpha, c, p, beta, T, bins["a"], bins["b"], bins["h"], bins["ptr"],
                              bins["idx"], bins["tM"], bins["mM"], delta, kappa, out_t, out_m, out_p)
            if nn:
                n0 = t.size
                op = out_p[:nn]
                op = np.where(op <= -2, n0 + (-2 - op), op)
                t_all = np.concatenate([t, out_t[:nn]])
                m_all = np.concatenate([m, out_m[:nn]])
                u_all = np.concatenate([isU, np.ones(nn, bool)])
                p_all = np.concatenate([par, op])
                order = np.argsort(t_all, kind="stable")
                inv = np.empty_like(order)
                inv[order] = np.arange(order.size)
                p_all = np.where(p_all >= 0, inv[np.maximum(p_all, 0)], -1)
                t, m, isU, par = t_all[order], m_all[order], u_all[order], p_all[order]
        n = t.size
        nc = E.count_children(par, n)
        beta = E.beta_mle(m)
        rem = np.minimum(T - t, E.TT)
        if mode == "thinned":
            rem = np.where(isU, 0.0, rem)            # hidden events have no productivity
        z = 1.0 - (1.0 + E.TT / c) ** (1.0 - p)
        Gl = (1.0 - (1.0 + rem / c) ** (1.0 - p)) / z
        S = float(nc.sum())
        sm = float(np.dot(nc, m))

        def nll_a(a):
            e = np.sum(np.exp(a * m) * Gl)
            Kh = S / e
            return -(S * math.log(Kh) + a * sm - Kh * e)
        alpha = minimize_scalar(nll_a, bounds=(0.2, 3.5), method="bounded", options=dict(xatol=1e-5)).x
        K = S / np.sum(np.exp(alpha * m) * Gl)
        ch = np.where(par >= 0)[0]
        delays = t[ch] - t[par[ch]]
        r = minimize(cp_safe, np.array([math.log(c), math.log(p - 1.0)]), args=(delays, K * np.exp(alpha * m), rem),
                     method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-5, maxiter=400))
        c = float(min(max(math.exp(r.x[0]), 1e-5), 1.0))
        p = float(min(max(1.0 + math.exp(r.x[1]), 1.001), 3.0))
        bgt = t[par < 0]
        y = np.bincount(np.minimum((bgt / E.W_LEV).astype(np.int64), ncell - 1), minlength=ncell).astype(float)
        if mode == "nolevel":
            rate = np.full(ncell, y.sum() / T)
        elif mode.startswith("smoother"):
            sm_y = gaussian_filter1d(y, width / E.W_LEV, mode="nearest")
            rate = np.maximum(sm_y / clen, 1e-3 * y.sum() / T)
        else:
            st = E.ffbs(y, clen, grid, pi, q)
            rate = grid[st]
            cnt = np.bincount(st, minlength=E.S_LEV).astype(float)
            pi = (cnt + 0.5) / (cnt.sum() + 0.5 * E.S_LEV)
            q = float(np.sum(st[1:] != st[:-1])) / max(ncell - 1, 1) / max(1.0 - float(np.sum(pi * pi)), 1e-3)
            q = min(max(q, 1e-4), E.W_LEV / E.TAU_MIN)
        if sweep >= E.N_PILOT:
            stats.append((alpha, beta / math.log(10.0), p, float(np.mean(par >= 0)), float(isU.sum()),
                          float(np.mean(((par)[~isU] >= 0) & isU[np.maximum((par)[~isU], 0)]))))
    ks = np.array(stats)
    return ks[ks.shape[0] // 2:].mean(axis=0)


def _worker(a):
    return chain(*a)


def _own_module():
    """This file imported under its own name, so spawned workers find the worker function even when the file
    runs through runpy (an entry point) rather than as the main script."""
    import importlib
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module(os.path.splitext(os.path.basename(__file__))[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    t0 = time.time()
    cat = np.genfromtxt(os.path.join(a.data_dir, "catalog.csv"), delimiter=",", names=True)
    rec = np.genfromtxt(os.path.join(a.data_dir, "record.csv"), delimiter=",", names=True)
    start, end = float(rec["start"]), float(rec["end"])
    tR = np.ascontiguousarray(cat["time"] - start, float)
    mR = np.ascontiguousarray(cat["magnitude"] - E.M0, float)
    o = np.argsort(tR, kind="stable")
    tR, mR = tR[o], mR[o]
    mode, width = a.mode, 0.0
    if mode.startswith("smoother_w"):
        width = float(mode[len("smoother_w"):])
    if mode == "highcut":
        cut = 2.0                                     # M 4.0
        sel = mR >= cut
        tR, mR = tR[sel], mR[sel] - cut
    deadline = t0 + E.TIME_GUARD
    jobs = [(tR, mR, end - start, 20261108 + 7919 * k, deadline, mode, width) for k in range(2)]
    import multiprocessing as mp
    own = _own_module()            # before the pool: spawned workers inherit sys.path at creation
    with mp.get_context("spawn").Pool(2) as pool:
        res = pool.map(own._worker, jobs)
    est = np.mean(res, axis=0)
    out = dict(alpha=float(est[0]), b_value=float(est[1]), triggered_fraction=float(min(max(est[3], 0.0), 1.0)), missed_events=float(max(est[4], 0.0)),
               hidden_parent_fraction=float(min(max(est[5], 0.0), 1.0)))
    with open(a.output, "w") as f:
        json.dump(out, f)
    print(json.dumps(dict(out, mode=mode, seconds=round(time.time() - t0, 1))), file=sys.stderr)


if __name__ == "__main__":
    main()
