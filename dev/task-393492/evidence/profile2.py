"""Near-side profile-likelihood scan (dev only). usage: python profile2.py <tol_q> <tol_q23> <out.jsonl> [workers]

The profile log-likelihood of ln q_k is unimodal, so on each shipped hidden file the binding boundary of
[ln(truth) - tol, ln(truth) + tol] is the one nearer the maximum-likelihood estimate. This scan fits that
boundary for every file and quantity (24 fits; ln q_k held fixed, every other parameter maximised, warm-started
from the best fit), ordered by the margin predicted from the observed information (se_scan.py), smallest first.
The far boundaries (predicted >= 30 units, e.g. hidden_1 q12: near 11.4, far 34.7) are not refitted.
Best-fit parameter vectors are cached in best_theta.json.
"""
import glob
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393492"
sys.path.insert(0, str(TASK / "solution"))
TRUTH = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
KEYS = ("q12", "q21", "q23", "q32")


def _dir(ds):
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix=f"prof_{ds}_")
    for n in ("visits.csv", "patients.csv"):
        shutil.copyfile(TASK / "tests" / "data" / ds / f"hidden_{n}", Path(d) / n)
    return d


def best(ds):
    import estimate as E
    out, model, res, th = E.fit(_dir(ds), "npmle", return_model=True)
    return ds, dict(estimate=out, nll=float(model.f(th)[0]), theta=th.tolist(), names=model.names)


def boundary(arg):
    ds, key, sign, tol, b = arg
    import estimate as E
    lname = "l" + key
    val = math.log(TRUTH[ds][key]) + sign * tol
    free0 = [x for n, x in zip(b["names"], b["theta"]) if n != lname]
    out, model, res, th2 = E.fit(_dir(ds), "npmle", return_model=True, fix={lname: val}, x0=free0)
    return ds, key, sign, tol, float(model.f(th2)[0]), out


def main():
    tols = {"q12": float(sys.argv[1]), "q21": float(sys.argv[1]), "q32": float(sys.argv[1]), "q23": float(sys.argv[2])}
    out = Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    se = {}
    for f in glob.glob(str(HERE / "se_scan_hidden_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            se[r["dataset"]] = r
    cache = HERE / "best_theta.json"
    bests = json.loads(cache.read_text()) if cache.exists() else {}
    with Pool(workers, maxtasksperchild=1) as pool:
        todo = [ds for ds in sorted(TRUTH) if ds not in bests]
        for ds, b in pool.imap_unordered(best, todo):
            bests[ds] = b
            cache.write_text(json.dumps(bests))
            print(ds, "best", b["estimate"], b["nll"], flush=True)
        jobs = []
        for ds in sorted(TRUTH):
            for k in KEYS:
                err = math.log(bests[ds]["estimate"][k] / TRUTH[ds][k])
                sign = -1 if err < 0 else 1                   # boundary on the side of the estimate
                pred = 0.5 * ((tols[k] - abs(err)) / se[ds][k]["se"]) ** 2
                jobs.append((pred, (ds, k, sign, tols[k], bests[ds])))
        jobs.sort(key=lambda j: j[0])
        jobs = jobs[:int(os.environ.get("PROFILE_N", len(jobs)))]       # the tightest near-side points
        with open(out, "a") as fh:
            for ds, key, sign, tol, nll, est in pool.imap(boundary, [j[1] for j in jobs]):
                delta = nll - bests[ds]["nll"]
                pred = [p for p, j in jobs if j[0] == ds and j[1] == key][0]
                row = dict(dataset=ds, quantity=key, side="+" if sign > 0 else "-", tol=tol, best_nll=bests[ds]["nll"],
                           boundary_nll=nll, delta_loglik=delta, predicted_quadratic=pred,
                           best=bests[ds]["estimate"], boundary_fit=est)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(ds, key, row["side"], "delta", round(delta, 2), "predicted", round(pred, 2), flush=True)


if __name__ == "__main__":
    main()
