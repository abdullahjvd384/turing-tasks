"""Assemble solution/evidence/fits.jsonl from the outside runs: the reference (fits_<version>.jsonl, chosen by the
REFERENCE_FITS environment variable, default fits_v1.jsonl), the comparator and the science controls
(fits_controls*.jsonl), plus the reference on development dataset 1 (fits_dev.jsonl) for fixed_answer.json; then run
make_answers.py (answers.json for replay)."""
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TASK = os.path.join(ROOT, "tasks", "task-392739")
EV = os.path.join(TASK, "solution", "evidence")

records = []
ref = os.path.join(HERE, os.environ.get("REFERENCE_FITS", "fits_v1.jsonl"))
for p in [ref] + sorted(glob.glob(os.path.join(HERE, "fits_controls*.jsonl"))) + [os.path.join(HERE, "fits_dev.jsonl")]:
    if os.path.exists(p):
        records += [json.loads(l) for l in open(p) if l.strip()]
seen = {}
for r in records:                       # keep the last record per (method, dataset)
    seen[(r["method"], r["dataset"])] = r
records = list(seen.values())
with open(os.path.join(EV, "fits.jsonl"), "w", newline="\n") as fh:
    for r in records:
        fh.write(json.dumps(r) + "\n")
print(len(records), "records;", {m: sum(1 for r in records if r["method"] == m) for m in {r["method"] for r in records}})
subprocess.run([sys.executable, os.path.join(EV, "make_answers.py")], check=True)
