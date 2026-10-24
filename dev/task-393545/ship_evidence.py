"""Copy the evidence the README cites into tasks/task-393545/solution/evidence/ (dev only).

usage: python ship_evidence.py
"""
import json
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "tasks", "task-393545")
OUT = os.path.join(TASK, "solution", "evidence")
EV = os.path.join(HERE, "evidence")
B3 = os.path.join(HERE, "proto", "b6")
os.makedirs(OUT, exist_ok=True)


def lf_copy(src, dst):
    data = open(src, encoding="utf-8").read().replace("\r\n", "\n")
    # no local paths in shipped records
    data = re.sub(r"[A-Za-z]:\\\\?Users\\\\?[^\s\"']*", "<local path>", data)
    data = data.replace("/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks", "<repo>")
    open(dst, "w", encoding="utf-8", newline="\n").write(data)


for name in ("calibration_runs.jsonl", "calibration_table.txt", "profile_scan.jsonl", "profile_table.txt"):
    lf_copy(os.path.join(B3, name), os.path.join(OUT, name))
for name in ("facts.txt", "controls.py", "profile.py", "isolation_check.py"):
    lf_copy(os.path.join(EV, name), os.path.join(OUT, name))
merged = {}
import glob
for p in sorted(glob.glob(os.path.join(EV, "control_results_*.json"))):
    merged.update(json.load(open(p)))
json.dump(merged, open(os.path.join(OUT, "control_results.json"), "w", newline="\n"), indent=1)
iso = open(os.path.join(EV, "logs", "image_checks.log"), encoding="utf-8").read()
open(os.path.join(OUT, "isolation_check.txt"), "w", encoding="utf-8", newline="\n").write(
    iso[iso.index("== isolation"):].replace("\r\n", "\n"))
lf_copy(os.path.join(EV, "runs.txt"), os.path.join(OUT, "runs.txt"))
for junk in ("__pycache__",):
    shutil.rmtree(os.path.join(OUT, junk), ignore_errors=True)
print(sorted(os.listdir(OUT)))
