"""Errors of every calibration / control fit in cal/ against the truth (task 392869).

stem: <method>_k<k>_hidden_<i>  (k = 0: shipped file, truth from tests/data/ground_truth.json; k >= 1: val/)
      <method>_dev_<d>          (development file, truth from dev_truth.json)
usage: python evalcal.py [--tol BP BL R F] [--methods m1,m2]
"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GT = json.load(open(os.path.join(HERE, "../../tasks/task-392869/tests/data/ground_truth.json")))
DEV = json.load(open(os.path.join(HERE, "dev_truth.json")))
KEYS = ("primary_response", "followon_response", "reflexivity", "endogenous_fraction")


def truth_for(stem):
    m = re.match(r"(.+)_k(\d+)_hidden_(\d)$", stem)
    if m:
        meth, k, i = m.group(1), int(m.group(2)), m.group(3)
        if k == 0:
            return meth, f"k0", f"hidden_{i}", GT[f"hidden_{i}"]
        return meth, f"k{k}", f"hidden_{i}", json.load(open(os.path.join(HERE, f"val/hidden_{i}_k{k}/truth.json")))
    m = re.match(r"(.+)_dev_(\d)$", stem)
    if m:
        return m.group(1), "dev", f"dataset_{m.group(2)}", DEV[f"dataset_{m.group(2)}"]
    return None


def errors(est, tr):
    out = []
    for k in KEYS:
        e = np.abs(np.asarray(est[k], float) - np.asarray(tr[k], float))
        out.append(float(e.max()))
    return out


def main():
    args = sys.argv[1:]
    tol = None
    if "--tol" in args:
        k = args.index("--tol"); tol = [float(x) for x in args[k + 1:k + 5]]; del args[k:k + 5]
    only = None
    if "--methods" in args:
        k = args.index("--methods"); only = set(args[k + 1].split(",")); del args[k:k + 2]
    rows = []
    for fn in sorted(glob.glob(os.path.join(HERE, "cal/*.json"))):
        stem = os.path.basename(fn)[:-5]
        if stem.endswith(".diag"):
            continue
        tt = truth_for(stem)
        if tt is None:
            continue
        meth, k, ds, tr = tt
        if only and meth not in only:
            continue
        try:
            est = json.load(open(fn))
        except Exception:
            continue
        e = errors(est, tr)
        sec = None
        dp = fn[:-5] + ".diag.json"
        if os.path.exists(dp):
            try:
                sec = json.load(open(dp)).get("seconds")
            except Exception:
                pass
        rows.append((meth, k, ds, e, sec))
    for meth, k, ds, e, sec in rows:
        s = f"{meth:16s} {k:4s} {ds:10s} BP {e[0]:.4f} BL {e[1]:.4f} R {e[2]:.4f} f {e[3]:.4f}"
        if tol:
            r = [a / b for a, b in zip(e, tol)]
            s += f"  worst/tol {max(r):5.2f} ({KEYS[int(np.argmax(r))].split('_')[0]})"
        if sec:
            s += f"  {sec:.0f}s"
        print(s)
    by = {}
    for meth, k, ds, e, sec in rows:
        by.setdefault(meth, []).append(e)
    print("\nworst per method (BP / BL / R / f):")
    for meth, es in by.items():
        es = np.asarray(es)
        print(f"  {meth:16s} n={len(es):2d} " + " / ".join(f"{x:.4f}" for x in es.max(0)))


if __name__ == "__main__":
    main()
