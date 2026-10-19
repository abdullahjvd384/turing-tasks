"""Prototype check on the shipped hidden files (task 393406): reference and the polled-time crux
variants, errors against tests/data/ground_truth.json.

usage: python proto.py <task_dir> <out.jsonl> <methods,comma> [n_procs] [hidden_k,...]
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
sys.path.insert(0, str(TASK / "solution"))


def job(arg):
    ds, method = arg
    import estimate as E
    truth = json.load(open(TASK / "tests" / "data" / "ground_truth.json"))[ds]
    src = TASK / "tests" / "data" / ds
    tmp = Path(tempfile.mkdtemp(prefix="proto_"))
    try:
        for f in src.iterdir():
            shutil.copy(f, tmp / f.name.replace("hidden_", ""))
        t0 = time.time()
        if method.startswith("mmpp"):
            sys.path.insert(0, str(TASK / "solution" / "evidence"))
            import mmpp_comparator as M
            A_hat, f_hat = M.fit_mmpp(str(tmp))
        else:
            r = E.estimate(str(tmp), times=method)
            A_hat, f_hat = r["branching_matrix"], r["endogenous_fraction"]
        A_hat = np.asarray(A_hat, float); A = np.asarray(truth["branching_matrix"])
        rec = {"ds": ds, "method": method, "sec": round(time.time() - t0, 1),
               "maxA": float(np.abs(A_hat - A).max()),
               "rho": float(np.max(np.abs(np.linalg.eigvals(A_hat))) - truth["spectral_radius"]),
               "maxf": float(np.abs(np.asarray(f_hat) - truth["endogenous_fraction"]).max()),
               "A_hat": np.round(A_hat, 3).tolist(), "f_hat": np.round(f_hat, 3).tolist()}
        return rec
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    out = Path(sys.argv[2]); methods = sys.argv[3].split(",")
    nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    sets = sys.argv[5].split(",") if len(sys.argv) > 5 else [f"hidden_{k}" for k in range(1, 7)]
    jobs = [(d, m) for m in methods for d in sets]
    with Pool(nproc) as pool, open(out, "a") as fh:
        for rec in pool.imap_unordered(job, jobs):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"{rec['ds']} {rec['method']:8s} maxA={rec['maxA']:.3f} rho={rec['rho']:+.3f} maxf={rec['maxf']:.3f} {rec['sec']}s", flush=True)
