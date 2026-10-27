"""Assemble solution/evidence/fits.jsonl from the outside runs (fits_hidden.jsonl: comparator and science controls;
fits_dev.jsonl: the reference on development dataset 1) plus the reference's answers on the hidden datasets taken
from the LIVE verifier run (logs/controls_a.log, RESULT lines: estimate per quantile), then run make_answers.py."""
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TASK = os.path.join(ROOT, "tasks", "task-394683")
EV = os.path.join(TASK, "solution", "evidence")

records = []
for name in ("fits_hidden.jsonl", "fits_dev.jsonl"):
    p = os.path.join(HERE, name)
    if os.path.exists(p):
        records += [r for r in (json.loads(l) for l in open(p) if l.strip()) if r["method"] != "comparator"]
import glob
for p in sorted(glob.glob(os.path.join(HERE, "fits_comparator_*.jsonl"))):
    records += [json.loads(l) for l in open(p) if l.strip()]
# the reference (v3): records computed outside the verifier by run_method.py (fits_v3.jsonl), one per hidden dataset
for p in [os.path.join(HERE, "fits_v5.jsonl")]:
    if os.path.exists(p):
        records += [r for r in (json.loads(l) for l in open(p) if l.strip()) if r["dataset"].startswith("hidden_")]
with open(os.path.join(EV, "fits.jsonl"), "w", newline="\n") as fh:
    for r in records:
        fh.write(json.dumps(r) + "\n")
print(len(records), "records;", {m: sum(1 for r in records if r["method"] == m) for m in {r["method"] for r in records}})
subprocess.run([sys.executable, os.path.join(EV, "make_answers.py")], check=True)
