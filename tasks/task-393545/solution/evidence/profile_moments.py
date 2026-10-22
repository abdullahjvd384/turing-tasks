"""Profile likelihood of each scored quantity on a hidden file (task 393545; REVIEW_CHECKS D3b).

For a hidden file, a state s and a quantity q in {mean, tw_mean}, the reference's EM is rerun with q_s pinned
at truth x (1 - tol) and at truth x (1 + tol), everything else free (both bout-length pmfs, emissions, loss
probabilities, animal factors). The constrained dwell M-step is exact: maximise
    sum_s sum_d n_s(d) log p_s(d) - A log(mu_E + mu_T)
subject to sum_d p_s(d) = 1 and sum_d g(d) p_s(d) = 0 for the pinned state, with g(d) = d - mu0 (mean) or
g(d) = d^2 - lambda0 d (time-weighted mean); stationarity gives p(d) = n(d) / (kappa + A d / M + eta g(d)),
with (kappa, eta) found by nested root finding and M updated by fixed point. The free fit is the reference
itself. Output: one JSON line per (file, state, quantity, side) with the log-likelihood drop.

usage: python profile_moments.py OUT.jsonl WORKERS TOL_MEAN TOL_TW hidden_1 [hidden_2 ...]
"""
import json
import math
import os
import shutil
import sys
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393545"


def _kappa_for(n, c, g, eta):
    """kappa with sum n / (kappa + c + eta g) = 1 (denominators positive)."""
    mask = n > 0
    base = c + eta * g
    bmin = base[mask].min()
    lo = -bmin + max(1e-12, 1e-12 * abs(bmin))
    hi = lo + n.sum() + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        tot = np.sum(n[mask] / (mid + base[mask]))
        if tot > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    p = np.where(mask, n / np.maximum(k + base, 1e-300), 0.0)
    return p / p.sum()


def _constrained_pmf(n, c, g):
    """Maximise sum n log p - sum c p (c = A d / M linearised) s.t. sum p = 1, sum g p = 0."""
    from scipy.optimize import brentq
    f = lambda eta: float(np.sum(g * _kappa_for(n, c, g, eta)))
    a, b = -1e-3, 1e-3
    fa, fb = f(a), f(b)
    k = 0
    while fa * fb > 0 and k < 60:
        a, b = a * 2, b * 2
        fa, fb = f(a), f(b)
        k += 1
    if fa * fb > 0:
        raise RuntimeError("constraint not attainable")
    eta = brentq(f, a, b, xtol=1e-14, rtol=1e-12, maxiter=200)
    return _kappa_for(n, c, g, eta)


def make_mstep(O, state, kind, value):
    d = np.arange(O.DMAX + 1, dtype=float)
    mask = (d >= O.DMIN) & (d <= O.SUPPORT[state])
    g = (d - value) if kind == "mean" else (d * d - value * d)
    g = np.where(mask, g, 0.0)

    def mstep(n, n_tracks, p_old):
        n = np.maximum(n, 0.0)
        M = float(np.sum(d * p_old))
        p = p_old.copy()
        for _ in range(100):
            c = n_tracks * d / M
            for s in range(2):
                ms = (d >= O.DMIN) & (d <= O.SUPPORT[s])
                if s == state:
                    # a pseudo-count of 1e-6 on every allowed length lets the constrained maximum put mass where
                    # the current fit has none (otherwise an unreachable target is silently not met)
                    p[s] = _constrained_pmf(np.where(ms, n[s] + 1e-6, 0.0), np.where(ms, c, 0.0), g)
                else:
                    p[s] = _kappa_for(np.where(ms, n[s], 0.0), np.where(ms, c, 0.0), np.zeros_like(g), 0.0)
            M_new = float(np.sum(d * p))
            if abs(M_new - M) < 1e-11 * M:
                break
            M = M_new
        return p
    return mstep


def job(args):
    name, which, side, tol = args
    os.environ["NUMBA_NUM_THREADS"] = "1"
    sys.path.insert(0, str(TASK / "solution"))
    import estimate as O
    truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())[name]
    tmp = Path(tempfile.mkdtemp(prefix="prof_"))
    shutil.copy(TASK / "tests" / "data" / name / "hidden_records.csv", tmp / "records.csv")
    Z, AB, MS, off = O.load(str(tmp))
    shutil.rmtree(tmp)
    t0 = time.time()
    if which == "free":
        p, em, ll = O.fit(Z, AB, MS, off, max_iter=600)
        res = O.summarise(p, em)
        return {"file": name, "which": "free", "ll": ll, "est": res, "sec": round(time.time() - t0, 1)}
    state_name, kind = which.split(":")
    # the reference initialises internal state 0 as the short-step state (Emis.init); checked after the fit
    s_int = 0 if state_name == "encamped" else 1
    target = truth[f"{'mean' if kind == 'mean' else 'tw_mean'}_{state_name}"] * (1 + side * tol)
    p, em, ll = O.fit(Z, AB, MS, off, max_iter=600, dwell_mstep=make_mstep(O, s_int, kind, target))
    res = O.summarise(p, em)
    med = [em.grid[np.searchsorted(np.cumsum(em.w[s]), 0.5)] for s in range(2)]
    assert int(np.argmin(med)) == 0, "label switch: internal state 0 is not the encamped state"
    return {"file": name, "which": which, "side": side, "target": target, "ll": ll, "est": res,
            "sec": round(time.time() - t0, 1)}


def main():
    out = Path(sys.argv[1])
    workers = int(sys.argv[2])
    tol = {"mean": float(sys.argv[3]), "tw": float(sys.argv[4])}
    files = sys.argv[5:]
    jobs = []
    for f in files:
        jobs.append((f, "free", 0, 0.0))
        for st in ("encamped", "travelling"):
            for kind in ("mean", "tw"):
                for side in (-1, 1):
                    jobs.append((f, f"{st}:{kind}", side, tol[kind]))
    with get_context("spawn").Pool(workers) as pool:
        for rec in pool.imap_unordered(job, jobs):
            print(json.dumps(rec), flush=True)
            with open(out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
