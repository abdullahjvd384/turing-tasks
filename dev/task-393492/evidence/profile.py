"""Profile-likelihood identifiability scan of every scored quantity on every shipped hidden file.

usage: python profile.py <tol_q> <tol_q23> <out.jsonl> [workers]
For each hidden file: the reference's maximum (penalised) likelihood fit, then for each of q12, q21, q23,
q32 and each sign, the fit with ln q held at ln(truth) +/- tol and every other parameter (rates, visit
factors, every piece of g, misclassification, entry distribution) maximised, warm-started from the best
fit (tol = tol_q for q12, q21, q32 and tol_q23 for q23). Records delta = loglik(best) - loglik(boundary); the requirement is delta >= 3.0 at both boundaries
(the reviewers' 2-df 95 % threshold).
"""
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-393492"
sys.path.insert(0, str(TASK / "solution"))
TRUTH = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())


def _dir(ds):
    """The hidden files under their documented names (a temporary copy)."""
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix=f"prof_{ds}_")
    for n in ("visits.csv", "patients.csv"):
        shutil.copyfile(TASK / "tests" / "data" / ds / f"hidden_{n}", Path(d) / n)
    return d


def best(ds):
    import estimate as E
    d = _dir(ds)
    out, model, res, th, names = E.fit(d, "full", return_model=True)
    return ds, out, float(res.fun), th.tolist(), names


def boundary(arg):
    ds, key, sign, tol, th, names = arg
    import estimate as E
    d = _dir(ds)
    val = math.log(TRUTH[ds][key]) + sign * tol
    lname = "l" + key
    free0 = [x for n, x in zip(names, th) if n != lname]
    out, model, res, th2, _ = E.fit(d, "full", return_model=True, fix={lname: val}, x0=free0)
    return ds, key, sign, float(res.fun), out


def main():
    tols = {"q12": float(sys.argv[1]), "q21": float(sys.argv[1]), "q32": float(sys.argv[1]), "q23": float(sys.argv[2])}
    out = Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    sets = sorted(TRUTH)
    with Pool(workers, maxtasksperchild=1) as pool:
        bests = {r[0]: r for r in pool.imap_unordered(best, sets)}
        for ds in sets:
            print(ds, "best", bests[ds][1], bests[ds][2], flush=True)
        jobs = [(ds, k, s, tols[k], bests[ds][3], bests[ds][4]) for ds in sets for k in ("q12", "q21", "q23", "q32")
                for s in (-1, 1)]
        with open(out, "w") as fh:
            for ds, key, sign, nll, est in pool.imap_unordered(boundary, jobs):
                delta = nll - bests[ds][2]
                row = dict(dataset=ds, quantity=key, side="+" if sign > 0 else "-", tol=tols[key],
                           best_nll=bests[ds][2], boundary_nll=nll, delta_loglik=delta, best=bests[ds][1],
                           boundary_fit=est)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(ds, key, row["side"], round(delta, 2), flush=True)


if __name__ == "__main__":
    main()
