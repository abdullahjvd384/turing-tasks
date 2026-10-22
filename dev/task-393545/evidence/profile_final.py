"""Profile likelihood of every scored quantity on every hidden file (task 393545; REVIEW_CHECKS D3b).

Stage "free": the reference fit (solution/estimate.py) continued to strict convergence (log-likelihood gain
< 1e-3 per EM iteration), state saved to logs/prof_state_<file>.pkl.
Stage "con": for each file, state s, quantity q (mean, tw) and side, EM with q_s pinned at truth x (1 -/+ tol),
warm-started from the saved free fit and run to the same criterion; the constrained bout-length M-step is
exact (profile_moments.make_mstep: Lagrange solution with the stationary-start term). Records the drop
ll_free - ll_constrained; the review rule asks for >= 3.0 at both boundaries.

usage: python profile_final.py free OUT WORKERS hidden_1 ...
       python profile_final.py con  OUT WORKERS TOL_MEAN TOL_TW hidden_1 ... [--only file:state:kind:side ...]
"""
import copy
import json
import math
import os
import pickle
import shutil
import sys
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393545"


def _setup():
    os.environ["NUMBA_NUM_THREADS"] = "1"
    sys.path.insert(0, str(TASK / "solution"))
    sys.path.insert(0, str(HERE))
    import estimate as O
    return O


def _load(O, name):
    tmp = Path(tempfile.mkdtemp(prefix="pf_"))
    shutil.copy(TASK / "tests" / "data" / name / "hidden_records.csv", tmp / "records.csv")
    out = O.load(str(tmp))
    shutil.rmtree(tmp)
    return out


def strict_fit(O, Z, AB, MS, off, em, p, mstep, max_iter=4000):
    n_tracks = len(off) - 1
    d = np.arange(O.DMAX + 1)
    old = -np.inf
    for it in range(max_iter):
        logp, logS, logTail = O.dwell_tables(p)
        M = float(np.sum(d * p))
        ll, cnt, comp, occ = O.estep(em.logem(), off, logp, logS, logTail, math.log(M), 1, 1)
        n = O.complete_counts(cnt, comp, p)
        p = mstep(n, n_tracks, p)
        em.mstep(occ)
        if it > 10 and ll - old < 1e-3:
            break
        old = ll
    # log-likelihood at the final parameters
    logp, logS, logTail = O.dwell_tables(p)
    ll, *_ = O.estep(em.logem(), off, logp, logS, logTail, math.log(float(np.sum(d * p))), 1, 1)
    return p, em, ll, it


def free_job(name):
    O = _setup()
    Z, AB, MS, off = _load(O, name)
    t0 = time.time()
    p, em, _ = O.fit(Z, AB, MS, off)
    p, em, ll, it = strict_fit(O, Z, AB, MS, off, em, p, lambda n, A, q: O.mstep_dwell(n, A, 1, q))
    with open(HERE / "logs" / f"prof_state_{name}.pkl", "wb") as fh:
        pickle.dump({"p": p, "em": em, "ll": ll}, fh)
    return {"file": name, "which": "free", "ll": ll, "iters": it, "est": O.summarise(p, em),
            "sec": round(time.time() - t0, 1)}


def con_job(args):
    name, st, kind, side, tol = args
    O = _setup()
    import profile_moments as P
    Z, AB, MS, off = _load(O, name)
    with open(HERE / "logs" / f"prof_state_{name}.pkl", "rb") as fh:
        free = pickle.load(fh)
    em = copy.deepcopy(free["em"])
    em.Z, em.AB, em.MS, em.off = Z, AB, MS, off
    truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())[name]
    target = truth[f"{'mean' if kind == 'mean' else 'tw_mean'}_{st}"] * (1 + side * tol)
    s_int = 0 if st == "encamped" else 1
    t0 = time.time()
    p, em, ll, it = strict_fit(O, Z, AB, MS, off, em, free["p"].copy(), P.make_mstep(O, s_int, kind, target))
    res = O.summarise(p, em)
    key = f"{'mean' if kind == 'mean' else 'tw_mean'}_{st}"
    attained = abs(res[key] / target - 1) < 1e-4          # the pinned value really holds at the end
    return {"file": name, "which": f"{st}:{kind}", "attained": attained, "side": side, "tol": tol, "target": target, "ll": ll,
            "drop": free["ll"] - ll, "iters": it, "est": res, "sec": round(time.time() - t0, 1)}


def main():
    mode, out, workers = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    if mode == "free":
        jobs, fn = sys.argv[4:], free_job
    else:
        tol = {"mean": float(sys.argv[4]), "tw": float(sys.argv[5])}
        rest = sys.argv[6:]
        only = None
        if "--only" in rest:
            only = set(rest[rest.index("--only") + 1:])
            rest = rest[:rest.index("--only")]
        jobs = [(f, st, k, side, tol[k]) for f in rest for st in ("encamped", "travelling") for k in ("mean", "tw")
                for side in (-1, 1) if only is None or f"{f}:{st}:{k}:{side}" in only]
        fn = con_job
    with get_context("spawn").Pool(workers) as pool:
        for rec in pool.imap_unordered(fn, jobs):
            print(json.dumps(rec), flush=True)
            with open(out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
