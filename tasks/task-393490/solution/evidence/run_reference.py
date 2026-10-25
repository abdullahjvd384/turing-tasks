"""Run the reference (solution/estimate.py) on one dataset outside the verifier and append its record to fits.jsonl.

usage: python run_reference.py <dataset dir> [--hidden]
A hidden dataset (hidden_frames.csv, ...) is copied under the documented names to a temporary directory first."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
HERE = os.path.dirname(os.path.abspath(__file__))
d = sys.argv[1]
hidden = "--hidden" in sys.argv
pre = "hidden_" if hidden else ""
with open(os.path.join(d, pre + "frames.csv"), "rb") as fh:
    digest = hashlib.sha256(fh.read()).hexdigest()                 # taken before the fit
tmp = tempfile.mkdtemp(prefix="ref_")
for n in ("frames.csv", "setup.json", "query.json"):
    shutil.copyfile(os.path.join(d, pre + n), os.path.join(tmp, n))
t0 = time.time()
out = os.path.join(tmp, "out.json")
subprocess.run([sys.executable, os.path.join(HERE, "..", "estimate.py"), "--data-dir", tmp, "--output", out], check=True)
ans = json.load(open(out))
rec = {"method": "reference", "dataset": os.path.basename(os.path.normpath(d)), "sha256": digest, "answer": ans,
       "seconds": round(time.time() - t0, 1)}
with open(os.environ.get("FITS_OUT", os.path.join(HERE, "fits.jsonl")), "a") as fh:
    fh.write(json.dumps(rec) + "\n")
print(json.dumps(rec), flush=True)
shutil.rmtree(tmp, ignore_errors=True)
