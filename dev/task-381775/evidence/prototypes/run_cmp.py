"""Second-round comparison: the task's reference against the competing methods, per type.

Usage: python run_cmp.py OUT.jsonl TYPES REP_FROM REP_TO [base] [K] [s_lo] [s_hi] [groups] [n_proc]
  TYPES   comma list, looked up in sp_core.TYPES2 then sp_core.TYPES
  groups  comma list of: ref, i (defaults), ii (flexible G, conventional cells), s (four sieves and
          the one chosen by cross-validation, plus mixture G with cells), iv (truncated subsets)
Rows have the layout summarize_kill.py reads.
"""
import json
import multiprocessing as mp
import sys
import time

import sp_core as sp
from dev_ref2 import solution

SIEVES = [("w0.25_l10", dict(width=0.25, lam2=10.0)), ("w0.5_l10", dict(width=0.5, lam2=10.0)),
          ("w0.5_l100", dict(width=0.5, lam2=100.0)), ("w1_l100", dict(width=1.0, lam2=100.0))]


def work(job):
    tid, rep, base, K, s_lo, s_hi, groups = job
    spec = sp.TYPES2.get(tid) or sp.TYPES[tid]
    y, s, truth, share = sp.generate(spec["G"], spec["p"], base + 1000 * tid + rep, K, s_lo, s_hi)
    est, info = {}, {}
    t0 = time.time()
    if "ref" in groups:
        est["ref"], rec = solution().estimate(y, s)
        info["ref"] = dict(C=rec["C"], R=rec["R"], secs=rec["seconds"], forced=0,
                           gof_p=rec["fit_check_p"], searched=rec["searched"])
    rest = tuple(g for g in groups if g in ("i", "ii", "iv"))
    if rest:
        e2, i2 = sp.run_all(y, s, rest, seed=rep)
        est.update(e2); info.update({k: v for k, v in i2.items() if k.endswith("_error")})
    if "s" in groups:
        grid_backup = sp.SIEVE_GRID
        sp.SIEVE_GRID = SIEVES
        try:
            sv, pick = sp.sieve_all(y, s, seed=rep)
        finally:
            sp.SIEVE_GRID = grid_backup
        est.update(sv); info["sieve_cv_pick"] = pick
        if "nomix" not in groups:
            est["mixcells_w0.5"] = sp.mixG_steps(y, s, sp.fine_cuts(0.5), lam_lo=sp.LB_LO,
                                                 lam_hi=sp.LB_HI)[0]
    rows = [dict(set="cmp", type=tid, rep=rep, method=m, est=v, truth=truth, err=v - truth)
            for m, v in est.items()]
    rows.append(dict(set="cmp", type=tid, rep=rep, method="__done__", share=share, K=K,
                     s_range=[s_lo, s_hi], base=base, total_secs=round(time.time() - t0, 1),
                     info=info))
    return rows


if __name__ == "__main__":
    a = sys.argv
    out = a[1]
    types = [int(v) for v in a[2].split(",")]
    r0, r1 = int(a[3]), int(a[4])
    base = int(a[5]) if len(a) > 5 else 600000
    K = int(a[6]) if len(a) > 6 else 6000
    s_lo = float(a[7]) if len(a) > 7 else 0.05
    s_hi = float(a[8]) if len(a) > 8 else 0.5
    groups = tuple(a[9].split(",")) if len(a) > 9 else ("ref", "i", "ii", "s")
    n_proc = int(a[10]) if len(a) > 10 else 3
    done = set()
    try:
        with open(out, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["method"] == "__done__":
                    done.add((r["type"], r["rep"]))
    except FileNotFoundError:
        pass
    jobs = [(t, r, base, K, s_lo, s_hi, groups) for r in range(r0, r1) for t in types
            if (t, r) not in done]
    print("%d jobs" % len(jobs), flush=True)
    t0 = time.time()
    with mp.Pool(n_proc) as pool, open(out, "a", encoding="utf-8", newline="\n") as f:
        for i, rows in enumerate(pool.imap_unordered(work, jobs), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            d = rows[-1]
            e = {r["method"]: r["err"] for r in rows[:-1]}
            print("[%3d/%d %5.0fs] T%d rep %2d %4.0fs  %s" % (
                i, len(jobs), time.time() - t0, d["type"], d["rep"], d["total_secs"],
                " ".join("%s %+.3f" % (k, e[k]) for k in ("ref", "sel4", "flexG_8", "sieve_cv",
                                                           "mixcells_w0.5") if k in e)), flush=True)
