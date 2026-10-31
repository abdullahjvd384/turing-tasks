"""Run one method on one dataset folder (with truth.json) and append a result line.
usage: python run_method.py <method_file.py> <data_dir> <out_jsonl> [tag]
The method file must define estimate(data_dir) -> deliverable dict (the task's output contract)."""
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
secs = time.time() - t0
tr = json.load(open(os.path.join(ddir, "truth.json")))
A = np.asarray(est["response_matrix"]); At = np.asarray(tr["response_matrix"])
rho = float(max(abs(np.linalg.eigvals(A))))
f = np.asarray(est["response_fraction"]); ft = np.asarray(tr["response_fraction"])
V = float(est["salience_variance"]); Vt = tr["salience_variance"]
rec = dict(tag=tag, data=ddir.replace("\\", "/"), secs=round(secs, 1),
           maxA=round(float(np.abs(A - At).max()), 4), drho=round(rho - tr["spectral_radius"], 4),
           maxf=round(float(np.abs(f - ft).max()), 4), V=round(V, 4), V_true=round(Vt, 4),
           relV=round((V - Vt) / Vt, 4), est=est)
print(json.dumps(rec), flush=True)          # full record in the log too, in case the result file is locked
for attempt in range(30):                     # OneDrive can lock the file for a moment ("Bad file descriptor")
    try:
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        break
    except OSError:
        time.sleep(2)
print(json.dumps({k: v for k, v in rec.items() if k != "est"}))
