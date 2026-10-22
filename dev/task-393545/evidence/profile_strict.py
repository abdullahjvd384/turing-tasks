"""Strict profile check (task 393545): free fit run to strict convergence (log-likelihood change < 1e-3
per iteration, up to 3000 iterations), then each constrained fit warm-started from the free fit's
emissions and bout pmfs and run to the same criterion. usage: python profile_strict.py OUT WORKERS TOLM TOLT file:state:kind:side ...
"""
import json, os, shutil, sys, tempfile, time, math
from multiprocessing import get_context
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393545"


def strict_fit(O, Z, AB, MS, off, em, p, mstep, max_iter=3000):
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
    return p, em, ll, it


def job(spec):
    name, groups, tols = spec
    os.environ["NUMBA_NUM_THREADS"] = "1"
    sys.path.insert(0, str(TASK / "solution")); sys.path.insert(0, str(HERE))
    import estimate as O
    import profile_moments as P
    import copy
    truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())[name]
    tmp = Path(tempfile.mkdtemp(prefix="profs_"))
    shutil.copy(TASK / "tests" / "data" / name / "hidden_records.csv", tmp / "records.csv")
    Z, AB, MS, off = O.load(str(tmp)); shutil.rmtree(tmp)
    t0 = time.time()
    p0, em0, _ = O.fit(Z, AB, MS, off)
    free_m = lambda n, A, p: O.mstep_dwell(n, A, 1, p)
    pf, emf, llf, itf = strict_fit(O, Z, AB, MS, off, em0, p0, free_m)
    out = [{"file": name, "which": "free", "ll": llf, "iters": itf, "est": O.summarise(pf, emf)}]
    for st, kind, side in groups:
        s_int = 0 if st == "encamped" else 1
        target = truth[f"{'mean' if kind == 'mean' else 'tw_mean'}_{st}"] * (1 + side * tols[kind])
        ms = P.make_mstep(O, s_int, kind, target)
        em = copy.deepcopy(emf)
        pc, emc, llc, itc = strict_fit(O, Z, AB, MS, off, em, pf.copy(), ms)
        out.append({"file": name, "which": f"{st}:{kind}", "side": side, "target": target, "ll": llc, "iters": itc,
                    "drop": llf - llc, "est": O.summarise(pc, emc)})
    for r in out:
        r["sec"] = round(time.time() - t0, 1)
    return out


def main():
    outp, workers = sys.argv[1], int(sys.argv[2])
    tols = {"mean": float(sys.argv[3]), "tw": float(sys.argv[4])}
    by = {}
    for item in sys.argv[5:]:
        f, st, kind, side = item.split(":")
        by.setdefault(f, []).append((st, kind, int(side)))
    jobs = [(f, g, tols) for f, g in by.items()]
    with get_context("spawn").Pool(workers) as pool:
        for recs in pool.imap_unordered(job, jobs):
            with open(outp, "a") as fh:
                for r in recs:
                    print(json.dumps(r), flush=True); fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
