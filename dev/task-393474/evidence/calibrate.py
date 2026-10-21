"""Tolerance calibration by Monte Carlo (task 393474).

For every hidden parameter set in tests/generate_data.SPECS, re-simulate replicates with fresh seeds
(same parameters, same logging: outages and sampling probabilities) and record, for each estimator,
the errors against the realised truth: max_ij |A_hat - A|, rho(A_hat) - rho(A) (signed),
max_i |f_hat_i - f_i|. Estimators are those of controls.py (the same code the real-verifier controls
run), so calibration and controls cannot drift:
  oracle            solution/estimate.py
  mmpp              structurally independent comparator (solution/evidence/mmpp_comparator.py)
  ignore_sampling   reference level model, logged errors fitted as if they were all the errors
  rescale_sampling  the same fit, row i divided by p_i (first-order thinning correction)
  session_level     unlogged errors imputed as in the reference, one constant level per night
  rescale_session   rescaled logged-only fit and one level per night
  smoother_1p5min   GPT-6's pooled smoother of the level (sibling task), width 1.5 min
  smoother_1min     the same, width 1 min

usage: python calibrate.py <task_dir> <out.jsonl> <rep_start> <rep_end> [n_procs]
       CALIB_METHODS=oracle,mmpp,...  CALIB_SPECS=hidden/dataset_1,...
       Re-running with the same out.jsonl resumes: finished (spec, rep, method) rows are skipped.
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

TASK = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK / "solution"))
sys.path.insert(0, str(TASK / "solution" / "evidence"))
sys.path.insert(0, str(TASK / "tests"))
sys.path.insert(0, str(HERE))
import estimate as E                    # noqa: E402
sys.modules["oracle_core"] = E
import mmpp_comparator as MM            # noqa: E402
sys.modules["mmpp_core"] = MM
import controls as C                    # noqa: E402
import generate_data as G               # noqa: E402

METHODS = [x for x in os.environ.get("CALIB_METHODS", "oracle,mmpp,ignore_suppressed,uniform_local,uniform_global,session_level,global_session,smoother_1p5min,smoother_1min").split(",") if x]


def errors(A_hat, f_hat, A, f):
    A_hat = np.asarray(A_hat, float); A = np.asarray(A, float)
    return {"maxA": float(np.abs(A_hat - A).max()),
            "rho": float(np.max(np.abs(np.linalg.eigvals(A_hat))) - np.max(np.abs(np.linalg.eigvals(A)))),
            "maxf": float(np.abs(np.asarray(f_hat) - f).max())}


def one(job):
    name, rep, method = job
    spec = dict(G.SPECS[name])
    rng = np.random.default_rng(1_000_003 * (rep + 1) + spec["seed"])
    sim = G.simulate(spec, rng)
    truth = G.truth_record(spec, sim)
    tmp = Path(tempfile.mkdtemp(prefix="calib_"))
    try:
        G.write_dataset(tmp, sim)
        t0 = time.time()
        A_hat, f_hat = C.METHODS[method](str(tmp))
        sec = round(time.time() - t0, 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    row = {"spec": name, "rep": rep, "method": method, "n_logged": truth["n_logged"], "seconds": sec,
           **errors(A_hat, f_hat, truth["branching_matrix"], np.asarray(truth["endogenous_fraction"])),
           "A_hat": np.round(np.asarray(A_hat, float), 4).tolist(), "f_hat": np.round(np.asarray(f_hat, float), 4).tolist()}
    return row


def main():
    out, r0, r1 = Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    nproc = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    specs = [s for s in os.environ.get("CALIB_SPECS", ",".join(k for k in G.SPECS if k.startswith("hidden"))).split(",") if s]
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line); done.add((r["spec"], r["rep"], r["method"]))
    jobs = [(s, r, m) for r in range(r0, r1) for m in METHODS for s in specs if (s, r, m) not in done]
    with Pool(nproc) as pool:
        for row in pool.imap_unordered(one, jobs):
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{row['spec']} rep{row['rep']} {row['method']:16s} maxA={row['maxA']:.3f} rho={row['rho']:+.3f} maxf={row['maxf']:.3f} {row['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
