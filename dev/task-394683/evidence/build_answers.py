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
# the live oracle: run_controls.py stores the RESULT lines (estimate, truth, relative error per quantile) in
# control_results_a.json under "estimates"
res = json.load(open(os.path.join(EV, "control_results_a.json")))["oracle"]
est = {ds: {k: v[0] for k, v in d.items()} for ds, d in res["estimates"].items()}
for ds, ans in sorted(est.items()):
    with open(os.path.join(TASK, "tests", "data", ds, "hidden_arrivals.csv"), "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    records.append({"method": "reference", "dataset": ds, "sha256": digest, "answer": ans, "seconds": None,
                    "source": "live verifier run (controls_a.log)"})
with open(os.path.join(EV, "fits.jsonl"), "w", newline="\n") as fh:
    for r in records:
        fh.write(json.dumps(r) + "\n")
print(len(records), "records;", {m: sum(1 for r in records if r["method"] == m) for m in {r["method"] for r in records}})
subprocess.run([sys.executable, os.path.join(EV, "make_answers.py")], check=True)
