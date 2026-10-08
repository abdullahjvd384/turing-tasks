"""Tolerance calibration by Monte Carlo (#381775).

For each hidden parameter set in generate_data.SPECS, simulate replicate cohorts with fresh seeds
(same parameters) and record each estimator's signed errors on alpha, slope and treatment.

usage: python calibrate.py <out.jsonl> <rep_start> <rep_end> <n_procs> <estimator,...>
       CALIB_SPECS=hidden/cohort_1,...   restricts the parameter sets (default: the six hidden ones)
Resumable: (spec, rep, estimator) triples already in out.jsonl are skipped.
Seeds: replicate r of a spec uses default_rng(1_000_003 * (r + 1) + spec seed), never the seed of
the shipped/hidden cohort itself.
"""
import json
import os
import shutil
import sys
import tempfile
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
    name, rep, ests = job
    spec = G.SPECS[name]
    sim = G.simulate(spec, np.random.default_rng(1_000_003 * (rep + 1) + spec["seed"]))
    w = Path(tempfile.mkdtemp(prefix="jm_calib_"))
    G.write_cohort(w, sim)
    data, meas = V.load_with_meas(w)
    shutil.rmtree(w, ignore_errors=True)
    p = sim["p"]
    truth = {"alpha": p["alpha"], "slope": p["b1"], "treatment": p["gam"]}
    rows = []
    for est in ests:
        t0 = time.time()
        row = {"spec": name, "rep": rep, "estimator": est}
        try:
            r = V.ESTIMATORS[est](data, meas)
            for key in truth:
                row[key] = round(r[key] - truth[key], 5)
        except Exception as exc:                        # recorded, never silently dropped
            row["error"] = repr(exc)[:200]
        row["sec"] = round(time.time() - t0, 1)
        rows.append(row)
    return rows


if __name__ == "__main__":
    out_path, r0, r1, nproc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    ests = sys.argv[5].split(",")
    specs = [s for s in os.environ.get("CALIB_SPECS", "").split(",") if s] or \
        [s for s in G.SPECS if s.startswith("hidden/")]
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["spec"], r["rep"], r["estimator"]))
    jobs = []
    for rep in range(r0, r1):
        for s in specs:
            todo = [e for e in ests if (s, rep, e) not in done]
            if todo:
                jobs.append((s, rep, todo))
    print(f"{len(jobs)} (spec, replicate) jobs to run", flush=True)
    with Pool(nproc) as pool, open(out_path, "a", encoding="utf-8") as fh:
        for rows in pool.imap_unordered(one, jobs):
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
