"""Monte Carlo spread of the reference on the shipped hidden files (task 393413): the reference is a
stochastic EM; a different sampler path (another seed, or another CPU's floating-point rounding
flipping one Metropolis decision) gives a different estimate. Run it with several seeds and report
the errors against the truth.

usage: python seed_spread.py <task_dir> <out.jsonl> <seeds,comma> <hidden_k,comma> [n_procs] [avg]
"""
import json
import shutil
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TASK = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TASK / "solution"))


def job(arg):
    ds, seed, avg = arg
    import estimate as E
    truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())[ds]
    tmp = Path(tempfile.mkdtemp(prefix="seed_"))
    try:
        for f in (TASK / "tests" / "data" / ds).iterdir():
            shutil.copy(f, tmp / f.name.replace("hidden_", ""))
        r = E.estimate(str(tmp), seed=seed, avg=avg)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    A = np.asarray(r["branching_matrix"]); At = np.asarray(truth["branching_matrix"])
    return {"ds": ds, "seed": seed, "avg": avg, "maxA": float(np.abs(A - At).max()),
            "rho": float(np.max(np.abs(np.linalg.eigvals(A))) - truth["spectral_radius"]),
            "maxf": float(np.abs(np.asarray(r["endogenous_fraction"]) - truth["endogenous_fraction"]).max()),
            "dA": np.round(A - At, 3).tolist()}


if __name__ == "__main__":
    out = Path(sys.argv[2]); seeds = [int(x) for x in sys.argv[3].split(",")]
    dss = sys.argv[4].split(","); nproc = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    avg = int(sys.argv[6]) if len(sys.argv) > 6 else 40
    with Pool(nproc) as pool, open(out, "a") as fh:
        for r in pool.imap_unordered(job, [(d, s, avg) for d in dss for s in seeds]):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"{r['ds']} seed={r['seed']} avg={r['avg']} maxA={r['maxA']:.3f} rho={r['rho']:+.3f} maxf={r['maxf']:.3f}", flush=True)
