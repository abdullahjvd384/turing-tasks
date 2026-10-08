"""Tolerance calibration by Monte Carlo.

For every parameter set in generate_data.SPECS, simulate replicates with fresh seeds (same
parameters) and record each estimator's signed error H_hat - H. Estimators: variants.ESTIMATORS
(reference solution, two positive variants, five flawed methods).

usage: python calibrate.py <out.jsonl> <rep_start> <rep_end> [n_procs]
       CALIB_SPECS=hidden/dataset_1,...  restricts the parameter sets
       CALIB_ESTIMATORS=reference,...    restricts the estimators (default: all in variants.py)
       Re-running with the same out.jsonl resumes: finished (spec, rep) pairs are skipped.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "provenance"))
import generate_data as G  # noqa: E402
import variants as V       # noqa: E402


def one(job):
    name, rep = job
    spec = G.SPECS[name]
    sim = G.simulate(spec, np.random.default_rng(1_000_003 * (rep + 1) + spec["seed"]))
    out = {"spec": name, "rep": rep, "H": spec["H"]}
    keys = [k for k in os.environ.get("CALIB_ESTIMATORS", "").split(",") if k] or list(V.ESTIMATORS)
    for key in keys:
        fn = V.ESTIMATORS[key]
        t0 = time.time()
        try:
            out[key] = round(fn(sim["price"]) - spec["H"], 5)
        except Exception as exc:          # recorded, never silently dropped
            out[key] = None
            out[f"{key}_error"] = repr(exc)[:200]
        out[f"{key}_sec"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    out_path, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    only = [x for x in os.environ.get("CALIB_SPECS", "").split(",") if x]
    done = set()                                   # resume: skip replicates already in the output
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    done.add((r["spec"], r["rep"]))
                except (ValueError, KeyError):
                    pass
    jobs = [(name, rep) for rep in range(r0, r1) for name in G.SPECS
            if (not only or name in only) and (name, rep) not in done]
    print(f"{len(done)} replicates already done, {len(jobs)} to run", flush=True)
    with Pool(nproc) as pool, open(out_path, "a", encoding="utf-8") as fh:
        for res in pool.imap_unordered(one, jobs):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
