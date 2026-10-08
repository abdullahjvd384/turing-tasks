"""Tolerance calibration by Monte Carlo (v4).

For every parameter set in generate_data.SPECS, re-simulate R independent replicates (fresh
seeds, same parameters) and record, for each estimator, the errors against the realised truth:
  max_ij |A_hat - A|, rho(A_hat) - rho(A) (signed), max_i |f_hat_i - f_i|

Estimators (implementations shared with controls.py, so calibration and controls cannot drift):
  oracle          solution/estimate.py (random-effect 15-min activity levels integrated out,
                  shared profile, exact truncated-Lomax kernel, recorded windows)
  fixed_effects   the same model with the ~1560 cell levels as free parameters (Neyman-Scott)
  session_level   one free level per session x shared profile (the v3 oracle's background)
  exp_kernel      oracle background, single-exponential kernel (profiled time scale)
  gaps_ignored    oracle model, outages treated as recorded time without events
  per_session     free levels on 30-min cells (milder fixed-effects variant)
  re_expmix       positive variant: random-effect levels, exponential-mixture kernel
  re_gamma        positive variant: gamma instead of lognormal random effects
  CALIB_METHODS=oracle,fixed_effects,...  restricts the estimators (default: all of the above)

usage: python calibrate.py <task_dir> <out.jsonl> <rep_start> <rep_end> [n_procs]
       CALIB_SPECS=hidden/dataset_4,...  restricts the parameter sets
       Re-running with the same out.jsonl resumes: finished (spec, rep) pairs are skipped.
"""
import json
import os
import shutil
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TASK = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TASK / "solution"))
HERE = Path(__file__).resolve().parent                     # dev/task-<id>/evidence (not uploaded)
sys.path.insert(0, str(HERE.parent / "provenance"))
sys.path.insert(0, str(HERE))
import estimate as E                    # noqa: E402
sys.modules["oracle_core"] = E          # controls.py imports the oracle under this name
import controls as C                    # noqa: E402
import generate_data as G               # noqa: E402

D = 3
METHODS = [x for x in os.environ.get("CALIB_METHODS", "oracle,fixed_effects,session_level,exp_kernel,gaps_ignored,per_session,re_expmix,re_gamma").split(",") if x]
assert METHODS[0] == "oracle"


def errors(A_hat, f_hat, A, f):
    A_hat = np.asarray(A_hat, float); A = np.asarray(A, float)
    return {"maxA": float(np.abs(A_hat - A).max()),
            "rho": float(np.max(np.abs(np.linalg.eigvals(A_hat))) - np.max(np.abs(np.linalg.eigvals(A)))),
            "maxf": float(np.abs(np.asarray(f_hat) - f).max())}


def one(job):
    name, rep = job
    spec = dict(G.SPECS[name])
    rng = np.random.default_rng(1_000_003 * (rep + 1) + spec["seed"])
    sim = G.simulate(spec, rng)
    A_true = spec["A"]
    f_true = np.array([float(sim["trig"][sim["types"] == i].mean()) for i in range(D)])
    path = Path(tempfile.mkdtemp(prefix="hawkes_calib_"))
    G.write_dataset(path, sim)
    out = {"spec": name, "rep": rep, "n": int(len(sim["times"]))}
    try:
        r = E.estimate(str(path))
        out["oracle"] = errors(r["branching_matrix"], r["endogenous_fraction"], A_true, f_true)
        out["n_unrecorded"] = int(sim["n_unrecorded"])
        for name_m in METHODS[1:]:
            out[name_m] = errors(*C.METHODS[name_m](str(path)), A_true, f_true)
    finally:
        shutil.rmtree(path, ignore_errors=True)
    return out


if __name__ == "__main__":
    out_path, r0, r1 = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    nproc = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    only = [x for x in os.environ.get("CALIB_SPECS", "").split(",") if x]
    done = set()                                   # resume: skip replicates already in the output
    if os.path.exists(out_path):
        with open(out_path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    done.add((r["spec"], r["rep"]))
                except (ValueError, KeyError):
                    pass
    jobs = [(name, rep) for rep in range(r0, r1) for name in G.SPECS
            if (not only or name in only) and (name, rep) not in done]
    print(f"{len(done)} replicates already done, {len(jobs)} to run", flush=True)
    with Pool(nproc) as pool, open(out_path, "a") as fh:
        for res in pool.imap_unordered(one, jobs):
            fh.write(json.dumps(res) + "\n"); fh.flush()
