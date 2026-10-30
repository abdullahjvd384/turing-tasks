"""Run estimator jobs (one line each: <label> <program> <data_dir>) with at most 2 at a time and score
them against <data_dir>/truth.json. Appends one JSON line per job to <out.jsonl>.
usage: python run_queue.py <jobs.txt> <out.jsonl> [workers]
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

PY = os.path.abspath(sys.executable)
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", NUMBA_NUM_THREADS="2")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def score(est, tr):
    A = np.asarray(est["propagation_matrix"], float); At = np.asarray(tr["propagation_matrix"])
    rho = float(max(abs(np.linalg.eigvals(A))))
    f = np.asarray(est["propagated_fraction"], float); ft = np.asarray(tr["propagated_fraction"])
    return dict(maxA=round(float(np.abs(A - At).max()), 4), drho=round(rho - tr["spectral_radius"], 4),
                maxf=round(float(np.abs(f - ft).max()), 4), df=(f - ft).round(4).tolist())


def job(line):
    label, prog, d = line.split()[:3]
    extra = line.split()[3:]
    digest = sha(os.path.join(d, "trips.csv"))          # hash BEFORE the fit
    out = tempfile.mktemp(suffix=".json")
    t0 = time.time()
    p = subprocess.run([PY, prog, "--data-dir", d, "--output", out] + extra, env=ENV, capture_output=True, text=True)
    secs = round(time.time() - t0, 1)
    rec = dict(label=label, prog=prog, data=d, sha256=digest, secs=secs, rc=p.returncode)
    if p.returncode == 0:
        est = json.load(open(out)); os.remove(out)
        rec["est"] = est
        tp = os.path.join(d, "truth.json")
        if os.path.exists(tp):
            rec.update(score(est, json.load(open(tp))))
    else:
        rec["stderr"] = p.stderr[-2000:]
    return rec


def main(jobs, outp, workers=2):
    lines = [l.strip() for l in open(jobs) if l.strip() and not l.startswith("#")]
    with ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(job, l) for l in lines]):
            rec = fut.result()
            with open(outp, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(rec["label"], rec["data"], rec["secs"], rec.get("maxA"), rec.get("drho"), rec.get("maxf"), rec["rc"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
