"""Run one method on one dataset outside the verifier and append its record to fits.jsonl.

usage: python run_method.py <method> <dataset dir>
  method: reference (solution/estimate.py), comparator (comparator.py), or a method of science_controls.py
A hidden dataset (hidden_arrivals.csv, hidden_query.json) is copied under the documented names (arrivals.csv,
query.json) to a temporary directory first. Each record holds the SHA-256 of arrivals.csv, taken before the run, so
the stored output can only be replayed on that exact dataset (answers.json, controls.py).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
method, d = sys.argv[1], sys.argv[2]
hidden = os.path.exists(os.path.join(d, "hidden_arrivals.csv"))
names = {"arrivals.csv": "hidden_arrivals.csv" if hidden else "arrivals.csv",
         "query.json": "hidden_query.json" if hidden else "query.json"}
with open(os.path.join(d, names["arrivals.csv"]), "rb") as fh:
    digest = hashlib.sha256(fh.read()).hexdigest()                 # taken before the run
tmp = tempfile.mkdtemp(prefix="run_")
for dst, srcname in names.items():
    shutil.copyfile(os.path.join(d, srcname), os.path.join(tmp, dst))
out = os.path.join(tmp, "out.json")
if method == "reference":
    cmd = [sys.executable, os.path.join(HERE, "..", "estimate.py")]
elif method == "comparator":
    cmd = [sys.executable, os.path.join(HERE, "comparator.py")]
else:
    cmd = [sys.executable, os.path.join(HERE, "science_controls.py"), method]
t0 = time.time()
subprocess.run(cmd + ["--data-dir", tmp, "--output", out], check=True)
rec = {"method": method, "dataset": os.path.basename(os.path.normpath(d)), "sha256": digest,
       "answer": json.load(open(out)), "seconds": round(time.time() - t0, 1)}
with open(os.environ.get("FITS_OUT", os.path.join(HERE, "fits.jsonl")), "a", newline="\n") as fh:
    fh.write(json.dumps(rec) + "\n")
print(json.dumps({k: rec[k] for k in ("method", "dataset", "seconds", "answer")}), flush=True)
shutil.rmtree(tmp, ignore_errors=True)
