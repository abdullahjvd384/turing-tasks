"""Monte Carlo calibration for rainfall-tail-shape-hidden-scale.

For every hidden parameter set (and optionally the dev sets) and replicate, simulate a fresh record
with the generator (seed = base seed + 1000 * (replicate + 1)), run the reference and the selected
controls on it, and append one JSON row per (set, replicate, method) to the output file.  Resumable:
rows already present are skipped.

usage: python calibrate.py <out.jsonl> <rep0> <rep1> [methods=oracle,...] [sets=hidden_1,...] [workers=2]
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "provenance"))
sys.path.insert(0, str(ROOT / "tasks" / "task-382828" / "solution"))
sys.path.insert(0, str(HERE))

import numpy as np                                   # noqa: E402
import generate_data as gd                           # noqa: E402
import estimate as oracle_core                       # noqa: E402  (the shipped reference)
sys.modules["oracle_core"] = oracle_core
import controls                                      # noqa: E402


def one(args):
    name, rep, method = args
    spec = gd.SPECS[name]
    seed = spec["seed"] + 1000 * (rep + 1)
    x = gd.simulate(spec, seed)
    t0 = time.time()
    if method == "oracle":
        xi, _ = oracle_core.estimate(x, workers=1)
    else:
        xi = controls.METHODS[method](x)
    return {"set": name, "rep": rep, "method": method, "xi": float(xi), "truth": spec["xi"],
            "err": float(xi) - spec["xi"], "n": int(x.size), "seconds": round(time.time() - t0, 1)}


def main():
    out = Path(sys.argv[1])
    rep0, rep1 = int(sys.argv[2]), int(sys.argv[3])
    methods = sys.argv[4].split(",") if len(sys.argv) > 4 else ["oracle"]
    sets = sys.argv[5].split(",") if len(sys.argv) > 5 else gd.HIDDEN
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["set"], r["rep"], r["method"]))
    jobs = [(s, r, m) for r in range(rep0, rep1) for s in sets for m in methods if (s, r, m) not in done]
    print(f"{len(jobs)} jobs, {workers} workers", flush=True)
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            for row in pool.imap_unordered(one, jobs):
                with open(out, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(row, flush=True)
    else:
        for job in jobs:
            row = one(job)
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(row, flush=True)


if __name__ == "__main__":
    main()
