"""Run one method on one dataset folder (calls.csv, record.csv, truth.json) and append a result line.
usage: python run_method.py <method_file.py> <data_dir> <out_jsonl> [tag]
The method file must define estimate(data_dir) returning the deliverable dict (or a tuple whose first item is it,
like ../estimate.py). Record fields as dev/task-404488/proto/run_proto.py: tag (= mode), data, secs, maxA, rho (signed
error of the spectral radius), maxf, V, Vt, relV [2], corr, corr_t, est."""
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

mfile, ddir, out = sys.argv[1], sys.argv[2], sys.argv[3]
tag = sys.argv[4] if len(sys.argv) > 4 else os.path.basename(mfile)
spec = importlib.util.spec_from_file_location("m", mfile)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
t0 = time.time()
est = m.estimate(ddir)
if isinstance(est, tuple):
    est = est[0]
secs = time.time() - t0
tr = json.load(open(os.path.join(ddir, "truth.json")))
A = np.asarray(est["response_matrix"], float); At = np.asarray(tr["response_matrix"])
f = np.asarray(est["response_fraction"], float); ft = np.asarray(tr["response_fraction"])
V = [float(v) for v in est["salience_variance"]]; Vt = tr["salience_variance"]
C = float(est["salience_correlation"]); Ct = tr["salience_correlation"]
parts = ddir.replace("\\", "/").rstrip("/").split("/")
rec = dict(tag=tag, mode=tag, data="/".join(parts[-2:]), secs=round(secs, 1),
           maxA=round(float(np.abs(A - At).max()), 4),
           rho=round(float(max(abs(np.linalg.eigvals(A)))) - tr["spectral_radius"], 4),
           maxf=round(float(np.abs(f - ft).max()), 4), V=[round(v, 4) for v in V], Vt=[round(v, 4) for v in Vt],
           relV=[round((V[k] - Vt[k]) / Vt[k], 4) for k in range(2)], corr=round(C, 4), corr_t=round(Ct, 4), est=est)
print(json.dumps(rec), flush=True)          # full record in the log too, in case the result file is locked
for attempt in range(30):                     # OneDrive can lock the file for a moment ("Bad file descriptor")
    try:
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        break
    except OSError:
        time.sleep(2)
print(json.dumps({k: v for k, v in rec.items() if k != "est"}))
