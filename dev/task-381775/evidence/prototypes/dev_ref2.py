"""The task's reference (tasks/task-381775/solution/estimate.py) on candidate types.

Usage: python dev_ref2.py OUT.jsonl TYPES(e.g. 11,12) REP_FROM REP_TO [base seed] [K] [n_proc] [s_lo] [s_hi]
Types are looked up in sp_core.TYPES2, then sp_core.TYPES.
"""
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import sp_core as sp

SOL = Path(__file__).resolve().parents[4] / "tasks" / "task-381775" / "solution" / "estimate.py"


def solution():
    spec = importlib.util.spec_from_file_location("ref_solution", SOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def work(job):
    tid, rep, base, K, s_lo, s_hi = job
    spec = sp.TYPES2.get(tid) or sp.TYPES[tid]
    y, s, truth, share = sp.generate(spec["G"], spec["p"], base + 1000 * tid + rep, K, s_lo, s_hi)
    est, rec = solution().estimate(y, s)
    return dict(type=tid, rep=rep, base=base, K=K, s_range=[s_lo, s_hi], truth=truth, est=est,
                err=est - truth, **rec)


if __name__ == "__main__":
    out = sys.argv[1]
    types = [int(v) for v in sys.argv[2].split(",")]
    r0, r1 = int(sys.argv[3]), int(sys.argv[4])
    base = int(sys.argv[5]) if len(sys.argv) > 5 else 500000
    K = int(sys.argv[6]) if len(sys.argv) > 6 else 6000
    n_proc = int(sys.argv[7]) if len(sys.argv) > 7 else 3
    s_lo = float(sys.argv[8]) if len(sys.argv) > 8 else 0.05
    s_hi = float(sys.argv[9]) if len(sys.argv) > 9 else 0.5
    jobs = [(t, r, base, K, s_lo, s_hi) for r in range(r0, r1) for t in types]
    t0 = time.time()
    with mp.Pool(n_proc) as pool, open(out, "a", encoding="utf-8", newline="\n") as f:
        for i, row in enumerate(pool.imap_unordered(work, jobs), 1):
            f.write(json.dumps(row) + "\n"); f.flush()
            print("[%3d/%d %5.0fs] T%d rep %2d err %+.4f  C=%d R=%d  check p=%.3g  %3.0fs  %s" % (
                i, len(jobs), time.time() - t0, row["type"], row["rep"], row["err"], row["C"],
                row["R"], row["fit_check_p"], row["seconds"], row["searched"]), flush=True)
