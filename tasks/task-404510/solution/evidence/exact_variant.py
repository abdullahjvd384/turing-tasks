"""Second correct alternative for #404510 ('exact_variant'). NOT independent of the reference: it runs the reference's
own code (solution/estimate.py, imported as `estimate`) with its numerical approximations tightened and other seeds,
so it can only show that those approximations are harmless:
  * every recorded event whose masking lasts at least 1e-5 day (0.9 s) is binned (reference: 1e-4 day);
  * 6 log bins per decade after each masker (reference: 3) and single bins only below 1e-3 day (reference: 1e-2);
  * a 61-point level grid (reference: 40);
  * other chain seeds.
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "..", "tasks", "task-404510", "solution")):
    if os.path.exists(os.path.join(cand, "estimate.py")):
        sys.path.insert(0, os.path.abspath(cand))
        break
import numpy as np  # noqa: E402

import estimate as E  # noqa: E402


def _tighten():
    E.DMIN = 1e-5
    E.PER_DEC = 6
    E.SMALL_D = 1e-3
    E.S_LEV = 61


def _worker(args):
    _tighten()
    tR, mR, T, seed, deadline = args
    return E.run_chain(tR, mR, T, seed, deadline)


def _own_module():
    """This file imported under its own name, so spawned workers find the worker function even when the file
    runs through runpy (an entry point) rather than as the main script."""
    import importlib
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module(os.path.splitext(os.path.basename(__file__))[0])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    t0 = time.time()
    cat = np.genfromtxt(os.path.join(a.data_dir, "catalog.csv"), delimiter=",", names=True)
    rec = np.genfromtxt(os.path.join(a.data_dir, "record.csv"), delimiter=",", names=True)
    s0, s1 = float(rec["start"]), float(rec["end"])
    tR = np.ascontiguousarray(cat["time"] - s0, float)
    mR = np.ascontiguousarray(cat["magnitude"] - E.M0, float)
    o = np.argsort(tR, kind="stable")
    tR, mR = tR[o], mR[o]
    jobs = [(tR, mR, s1 - s0, 4242 + 101 * k, t0 + E.TIME_GUARD) for k in range(2)]
    import multiprocessing as mp
    own = _own_module()            # before the pool: spawned workers inherit sys.path at creation
    with mp.get_context("spawn").Pool(2) as pool:
        res = pool.map(own._worker, jobs)
    est = np.mean([r[0] for r in res], axis=0)
    out = dict(alpha=float(est[0]), b_value=float(est[1]),
               triggered_fraction=float(min(max(est[3], 0.0), 1.0)), missed_events=float(max(est[4], 0.0)),
               hidden_parent_fraction=float(min(max(est[9], 0.0), 1.0)))
    with open(a.output, "w") as f:
        json.dump(out, f)
    print(json.dumps(dict(out, sweeps=[r[1] for r in res], seconds=round(time.time() - t0, 1))), file=sys.stderr)


if __name__ == "__main__":
    main()
