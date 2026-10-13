"""Kill-test runner (docs/task-381775/PROJECT_LOG.md §2). Resumable; one JSON row per method.

Usage: python run_kill.py SET OUT.jsonl [n_proc] [groups] [rep_from] [rep_to]
SET is a key of SETS below. Seeds: base + 1000 * type + replicate.
"""
import json
import multiprocessing as mp
import os
import sys
import time

import sp_core as sp

BASE = 381775000
T = sp.TYPES
# type id -> (G, p form, K, s_lo, s_hi)
SETS = {
    "main": {t: (T[t]["G"], T[t]["p"], 6000, 0.05, 0.5) for t in range(1, 7)},
    # F1: the smooth-ramp type with rises that are not probit ramps
    "f1": {31: (T[3]["G"], "ramp_pwl", 6000, 0.05, 0.5),
           32: (T[3]["G"], "ramp_cloglog", 6000, 0.05, 0.5)},
    # C3 confirmation runs use replicates 500-519 of "main"
}


def work(job):
    set_name, tid, rep, groups = job
    g, pform, K, s_lo, s_hi = SETS[set_name][tid]
    y, s, truth, share = sp.generate(g, pform, BASE + 1000 * tid + rep, K, s_lo, s_hi)
    t0 = time.time()
    est, info = sp.run_all(y, s, groups, seed=rep)
    rows = [dict(set=set_name, type=tid, rep=rep, method=m, est=v, truth=truth, err=v - truth,
                 secs=info.get(m + "_secs")) for m, v in est.items()]
    extra = {k: v for k, v in info.items() if not k.endswith("_secs") or k == "sieve_secs"}
    rows.append(dict(set=set_name, type=tid, rep=rep, method="__done__", groups=list(groups),
                     share=share, total_secs=round(time.time() - t0, 1), info=extra))
    return rows


def main():
    set_name, out = sys.argv[1], sys.argv[2]
    n_proc = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    groups = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("i", "ii", "iii", "iv", "v")
    r0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    r1 = int(sys.argv[6]) if len(sys.argv) > 6 else 20
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["method"] == "__done__":
                    done.add((r["type"], r["rep"]))
    jobs = [(set_name, tid, rep, groups) for rep in range(r0, r1) for tid in SETS[set_name]
            if (tid, rep) not in done]
    print("%d jobs (%d already done), %d processes" % (len(jobs), len(done), n_proc), flush=True)
    t0 = time.time()
    with mp.Pool(n_proc) as pool, open(out, "a", encoding="utf-8", newline="\n") as f:
        for i, rows in enumerate(pool.imap_unordered(work, jobs), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            d = rows[-1]
            ref = next((r for r in rows if r["method"] == "ref"), None)
            print("[%3d/%d %6.0fs] T%d rep %2d  %5.0fs  ref %s" % (
                i, len(jobs), time.time() - t0, d["type"], d["rep"], d["total_secs"],
                "%+.4f" % ref["err"] if ref else "-"), flush=True)


if __name__ == "__main__":
    main()
