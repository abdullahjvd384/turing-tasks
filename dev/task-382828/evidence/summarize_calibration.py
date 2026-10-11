"""Summarise calibration_runs.jsonl.

usage: python summarize_calibration.py <runs.jsonl> [tol_zp tol_slope]
Prints, per variant: fits, median/worst error per hidden spec, the share of datasets that pass,
and the share of replicates in which all six hidden specs pass together.
"""
import json
import sys
from collections import defaultdict

import numpy as np


def main():
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    tz = float(sys.argv[2]) if len(sys.argv) > 2 else 0.03
    ts = float(sys.argv[3]) if len(sys.argv) > 3 else 0.20
    by = defaultdict(list)
    for r in rows:
        by[r["variant"]].append(r)
    specs = sorted({r["spec"] for r in rows})
    print(f"tolerances: zero_point {tz}, slope {ts}")
    for v, rs in by.items():
        ez = np.array([r["err_zp"] for r in rs]); es = np.array([r["err_slope"] for r in rs])
        ok = (np.abs(ez) <= tz) & (np.abs(es) <= ts)
        reps = defaultdict(dict)
        for r, o in zip(rs, ok):
            reps[r["rep"]][r["spec"]] = o
        full = [all(d.values()) for d in reps.values() if len(d) == len(specs)]
        print(f"\n{v}: {len(rs)} fits, worst |zp| {np.abs(ez).max():.4f}, worst |slope| {np.abs(es).max():.3f}, "
              f"datasets passed {ok.mean():.0%}, joint (all {len(specs)}) {np.mean(full) if full else float('nan'):.0%} of {len(full)}")
        for s in specs:
            k = [i for i, r in enumerate(rs) if r["spec"] == s]
            if not k:
                continue
            print(f"   {s}: n={len(k)} zp med {np.median(ez[k]):+.4f} sd {ez[k].std():.4f} max|{np.abs(ez[k]).max():.4f}| "
                  f"| slope med {np.median(es[k]):+.3f} sd {es[k].std():.3f} max|{np.abs(es[k]).max():.3f}| pass {ok[k].mean():.0%}")


if __name__ == "__main__":
    main()
