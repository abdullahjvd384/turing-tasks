"""Stage the shipped datasets under dev/task-404404/shipped/ (plain file names + truth.json) and write the job list of the
calibration fits (reference, exact_variant, independent on the six hidden files; exact_variant on the k1 realisations)
and of the science controls (control_sem.py x 7, smoother_controls.py at 5 and 30 min) on the six hidden files.

usage: python make_cal_jobs.py OUT_JOBS.txt
"""
import json
import os
import shutil
import sys

TASK = "tasks/task-404404"
E = f"{TASK}/solution/evidence"
BASE = "dev/task-404404/shipped"
OUT = "dev/task-404404/evidence/cal"
CONTROLS = ("mixed_poisson", "no_salience", "plain", "warmstart", "nolevel", "mixed_poisson_nolevel", "nobusy")

gt = json.load(open(f"{TASK}/tests/data/ground_truth.json"))
dev_truth = json.load(open("dev/task-404404/dev_truth.json"))
for k in range(1, 7):
    d = f"{BASE}/hidden_{k}"; os.makedirs(d, exist_ok=True)
    for b in ("calls", "record", "census"):
        shutil.copyfile(f"{TASK}/tests/data/hidden_{k}/hidden_{b}.csv", f"{d}/{b}.csv")
    json.dump(gt[f"hidden_{k}"], open(f"{d}/truth.json", "w"))
for k in range(1, 4):
    d = f"{BASE}/dev_{k}"; os.makedirs(d, exist_ok=True)
    for b in ("calls", "record", "census"):
        shutil.copyfile(f"{TASK}/environment/data/dataset_{k}/{b}.csv", f"{d}/{b}.csv")
    json.dump(dev_truth[f"dataset_{k}"], open(f"{d}/truth.json", "w"))
os.makedirs(OUT, exist_ok=True)
jobs = []


def add(tag, ds_dir, cmd):
    o = f"{OUT}/{tag}__{os.path.basename(ds_dir)}.json"
    jobs.append(f"{o} PY {cmd} --data-dir {ds_dir} --output {o}\n")


for k in range(1, 7):
    d = f"{BASE}/hidden_{k}"
    add("ref", d, f"{TASK}/solution/estimate.py")
    add("exact", d, f"{E}/exact_variant.py")
    add("ind", d, f"{E}/independent.py")
for k in range(1, 7):
    d = f"{BASE}/hidden_{k}"
    for c in CONTROLS:
        add(c, d, f"{E}/control_sem.py {c}")
    for w in (5, 30):
        add(f"smoother_w{w}", d, f"{E}/smoother_controls.py {w}")
for a, r in (("dev", (1, 2, 3)), ("hidden", (1, 2, 3, 4, 5, 6))):
    for i in r:
        add("exact", f"dev/task-404404/val/k1_{a}_dataset_{i}", f"{E}/exact_variant.py")
open(sys.argv[1], "w", newline="\n").write("".join(jobs))
print(len(jobs), "jobs")
