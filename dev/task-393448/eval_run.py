"""Run one estimator script by its command line on one dataset folder and score it against the folder's truth.

usage: python eval_run.py SCRIPT DATA_DIR OUT.json [extra args for the script...]
DATA_DIR holds calls.csv, record.csv and truth.json (validation realisations) or is a shipped hidden folder given
as tests/data/hidden_k (then the truth comes from tests/data/ground_truth.json and the files are hidden_*.csv,
copied to a scratch folder under their documented names).
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

script, data, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
extra = sys.argv[4:]
tmp = None
if (data / "truth.json").exists():
    truth = json.load(open(data / "truth.json"))
    run_dir = data
else:
    truth = json.load(open(data.parent / "ground_truth.json"))[data.name]
    tmp = Path(tempfile.mkdtemp(prefix="eval_"))
    for n in ("calls.csv", "record.csv"):
        shutil.copy(data / f"hidden_{n}", tmp / n)
    run_dir = tmp
res_file = out.with_suffix(".output.json")
t0 = time.time()
p = subprocess.run([sys.executable, script, "--data-dir", str(run_dir), "--output", str(res_file)] + extra,
                   capture_output=True, text=True, env={**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1",
                                                        "OPENBLAS_NUM_THREADS": "1"})
secs = round(time.time() - t0, 1)
if tmp:
    shutil.rmtree(tmp, ignore_errors=True)
rec = {"script": script, "data": str(data), "extra": extra, "secs": secs, "rc": p.returncode}
if p.returncode == 0 and res_file.exists():
    r = json.load(open(res_file))
    A = np.asarray(r["response_matrix"]); f = np.asarray(r["response_fraction"]); sh = float(r["alarm_share"])
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    rec.update(output=r, dA=float(np.abs(A - np.asarray(truth["response_matrix"])).max()),
               drho=rho - truth["spectral_radius"], df=float(np.abs(f - np.asarray(truth["response_fraction"])).max()),
               dshare=sh - truth["alarm_share"], share_true=truth["alarm_share"])
else:
    rec["stderr"] = p.stderr[-2000:]
out.write_text(json.dumps(rec, indent=1))
print(json.dumps({k: rec.get(k) for k in ("data", "secs", "rc", "dA", "drho", "df", "dshare")}))
