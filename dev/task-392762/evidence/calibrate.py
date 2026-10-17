"""Tolerance calibration by Monte Carlo (task 390027, v1).

For every parameter set in generate_data.SPECS, re-simulate R independent replicates (fresh
seeds, same parameters) and record, for each estimator, the errors against the realised truth:
  max_ij |A_hat - A|, rho(A_hat) - rho(A) (signed), max_i |f_hat_i - f_i|

Estimators (implementations shared with controls.py, so calibration and controls cannot drift):
  oracle          solution/estimate.py (one market-wide hidden Markov level integrated out by
                  forward-backward, per-instrument profiles, exact truncated-Lomax kernel)
  indep_hmm       381730 reference: a hidden Markov level per instrument (sharing missed)
  indep_ar1       a log-Gaussian AR(1) level per instrument (sharing missed)
  shared_blocks   one shared iid level per 15-minute block (persistence missed)
  blocks_re15     iid random-effect levels per (instrument, 15-minute block)
  fixed_effects   free levels per (instrument, 15-minute block) (Neyman-Scott)
  fixed_effects_60 free levels per (instrument, 1-hour block)
  session_level   one free level per session x shared profile
  hmm_coarse      positive variant: coarser discretisation of the reference model
  shared_ar1      positive variant: shared Gaussian AR(1) log-level (a different persistent process)
  CALIB_METHODS=oracle,indep_hmm,...  restricts the estimators (default: all of the above)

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
sys.path.insert(0, str(TASK / "tests"))           # the shipped generator
sys.path.insert(0, str(HERE))
import estimate as E                    # noqa: E402
sys.modules["oracle_core"] = E          # controls.py imports the oracle under this name
import controls as C                    # noqa: E402
import generate_data as G               # noqa: E402

D = 3
METHODS = [x for x in os.environ.get("CALIB_METHODS", "oracle,indep_hmm,indep_ar1,shared_blocks,blocks_re15,fixed_effects,fixed_effects_60,session_level,hmm_coarse,shared_ar1").split(",") if x]
assert METHODS[0] == "oracle"


def errors(A_hat, lam_hat, A, k_true, r_true):
    A_hat = np.clip(np.asarray(A_hat, float), 0, None); A = np.asarray(A, float)
    k, r = E.derived(A_hat, lam_hat)
    k = np.clip(k, 0, None); r = np.clip(r, 0, 1)
    return {"maxK": float(np.abs(k - k_true).max()), "maxR": float(np.abs(r - r_true).max()),
            "maxA": float(np.abs(A_hat - A).max()),
            "rho": float(np.max(np.abs(np.linalg.eigvals(A_hat))) - np.max(np.abs(np.linalg.eigvals(A)))),
            "A_hat": np.round(A_hat, 5).tolist(), "kappa": np.round(k, 5).tolist(), "reduction": np.round(r, 5).tolist()}


def one(job):
    name, rep = job
    spec = dict(G.SPECS[name])
    rng = np.random.default_rng(1_000_003 * (rep + 1) + spec["seed"])
    sim = G.simulate(spec, rng)
    A_true = spec["A"]
    k_true, r_true = G.cascade_quantities(A_true, spec["m"])
    path = Path(tempfile.mkdtemp(prefix="stops_calib_", dir=os.environ.get("CALIB_TMP")))
    G.write_dataset(path, sim)
    out = {"spec": name, "rep": rep, "n": int(len(sim["times"])), "kappa_true": k_true, "reduction_true": r_true}
    try:
        lam = E.empirical_rates(str(path))
        A_o, _ = E.estimate_A(str(path))
        out["oracle"] = errors(A_o, lam, A_true, k_true, r_true)
        out["n_unrecorded"] = int(sim["n_unrecorded"])
        for name_m in METHODS[1:]:
            A_m, _ = C.METHODS[name_m](str(path))
            out[name_m] = errors(A_m, lam, A_true, k_true, r_true)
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
