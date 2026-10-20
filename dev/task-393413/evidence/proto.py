"""Design prototype (task 393413): run the reference and the crux variants of solution/estimate.py on
the shipped hidden datasets (or fresh replicates of their specs) and print the errors against the truth.

usage: python proto.py <task_dir> <out.jsonl> <rep> [n_procs]      rep = -1: the shipped hidden files
       PROTO_MODES=impute/impute,drop/impute,...   (labels/times)   PROTO_SPECS=hidden/dataset_1,...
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
sys.path.insert(0, str(TASK / "tests"))
import estimate as E          # noqa: E402
import generate_data as G     # noqa: E402

MODES = os.environ.get("PROTO_MODES", "impute/impute,drop/impute,drop_rescale/impute,fixed/impute,impute/jitter").split(",")


def one(job):
    name, rep, mode = job
    labels, times = mode.split("/")
    spec = dict(G.SPECS[name])
    rng = np.random.default_rng(spec["seed"] if rep < 0 else 1_000_003 * (rep + 1) + spec["seed"])
    sim = G.simulate(spec, rng)
    truth = G.truth_record(spec, sim)
    tmp = Path(tempfile.mkdtemp(prefix="proto_"))
    try:
        G.write_dataset(tmp, sim)
        r = E.estimate(str(tmp), labels=labels, times=times)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    A = np.asarray(r["branching_matrix"]); At = np.asarray(truth["branching_matrix"])
    f = np.asarray(r["endogenous_fraction"]); ft = np.asarray(truth["endogenous_fraction"])
    rho = float(np.max(np.abs(np.linalg.eigvals(A)))) - truth["spectral_radius"]
    return {"spec": name, "rep": rep, "mode": mode, "maxA": float(np.abs(A - At).max()), "rho": rho,
            "maxf": float(np.abs(f - ft).max()), "A_hat": np.round(A, 3).tolist(), "f_hat": np.round(f, 3).tolist(),
            "f_true": np.round(ft, 3).tolist()}


def main():
    out, rep = Path(sys.argv[2]), int(sys.argv[3])
    nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    specs = [s for s in os.environ.get("PROTO_SPECS", ",".join(k for k in G.SPECS if k.startswith("hidden"))).split(",") if s]
    jobs = [(s, rep, m) for m in MODES for s in specs]
    with Pool(nproc) as pool:
        for row in pool.imap_unordered(one, jobs):
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            ok = row["maxA"] <= 0.10 and abs(row["rho"]) <= 0.16 and row["maxf"] <= 0.15
            print(f"{row['spec']} rep{rep} {row['mode']:22s} maxA={row['maxA']:.3f} rho={row['rho']:+.3f} "
                  f"maxf={row['maxf']:.3f} {'PASS' if ok else 'fail'}", flush=True)


if __name__ == "__main__":
    main()
