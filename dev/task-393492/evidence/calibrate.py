"""Monte Carlo calibration of the tolerance (dev only, never uploaded).

usage: python calibrate.py <out.jsonl> <replicates> [workers]
For every hidden parameter set, cohorts are drawn with seeds spec_seed + 1000 r (r = 0 is the shipped file).
The reference (solution/estimate.py) is fitted on `replicates` fresh cohorts (r = 1 .. replicates; its fits of
the shipped files are in se_scan.jsonl), the structurally independent comparator
(solution/evidence/discrete_comparator.py) on r = 0 .. replicates - 1.
Each row: dataset, replicate, estimator, seconds, estimates, |ln(est / truth)| per intensity.
Rows already present in <out.jsonl> are skipped (restartable).
"""
import json
import math
import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-393492"
sys.path.insert(0, str(TASK / "tests"))
sys.path.insert(0, str(TASK / "solution"))
sys.path.insert(0, str(TASK / "solution" / "evidence"))
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import generate_data as G  # noqa: E402


def job(arg):
    name, r, est = arg
    import estimate as E
    import discrete_comparator as C
    spec = dict(G.SPECS[name])
    spec["seed"] = spec["seed"] + 1000 * r
    d = tempfile.mkdtemp(prefix=f"cal_{name}_{r}_")
    G.write_dataset(spec, Path(d))
    t0 = time.time()
    res = E.estimate(d) if est == "reference" else C.estimate(d)
    tr = G.truth_of(spec)
    err = {k: abs(math.log(res[k] / tr[k])) for k in tr}
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    os.rmdir(d)
    return dict(dataset=name, replicate=r, estimator=est, seconds=round(time.time() - t0, 1), estimate=res, abs_log_err=err)


def main():
    out = Path(sys.argv[1])
    reps = int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            done.add((row["dataset"], row["replicate"], row["estimator"]))
    hidden = [n for n in G.SPECS if n.startswith("hidden_")]
    # comparator first (the long fits): replicates 0 (the shipped seed) .. reps-1; reference: fresh replicates
    # 1 .. reps (its fits on the shipped files come from se_scan.py)
    jobs = ([(n, r, "comparator") for r in range(0, int(os.environ.get("COMP_REPS", reps))) for n in hidden]
            + [(n, r, "reference") for r in range(1, reps + 1) for n in hidden])
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} fits to run", flush=True)
    with Pool(workers, maxtasksperchild=1) as pool, open(out, "a") as fh:
        for row in pool.imap_unordered(job, jobs):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(row["dataset"], row["replicate"], row["estimator"], row["seconds"],
                  {k: round(v, 3) for k, v in row["abs_log_err"].items()}, flush=True)


if __name__ == "__main__":
    main()
