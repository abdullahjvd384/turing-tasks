"""Merge the calibration queues and the live oracle run into solution/evidence/fits.jsonl.
The reference's k = 0 rows are its live verifier-image estimates (control_results.json)."""
import json, os
TASK = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tasks", "task-393492"))
EV = os.path.join(TASK, "solution", "evidence")
rows = {}
for f in ("fits_b.jsonl", "fits_a.jsonl", "fits_c.jsonl"):
    if os.path.exists(f):
        for l in open(f):
            r = json.loads(l)
            if f == "fits_b.jsonl" and r["method"] == "comparator":
                r["method"] = "comparator_uncorrected"      # cascade-resolvent fit before the bootstrap correction
            rows[(r["method"], r["dataset"], r["k"])] = r
orc = json.load(open(os.path.join(EV, "control_results.json")))["oracle"]
for ds, est in orc["estimates"].items():
    n, tn, _ = est["branching_ratio"]; f, tf, _ = est["background_fraction"]
    rows[("reference", ds, 0)] = dict(method="reference", dataset=ds, k=0, branching_ratio=n, background_fraction=f,
                                     truth_n=tn, truth_f=tf, err_n=n - tn, err_f=f - tf, source="live verifier run")
d1 = json.loads(open(os.path.join("logs", "ref_d1.log")).read().strip().splitlines()[-1])   # reference on development set 1
rows[("reference", "dataset_1", 0)] = dict(method="reference", dataset="dataset_1", k=0, branching_ratio=d1["branching_ratio"],
                                          background_fraction=d1["background_fraction"], truth_n=0.30, truth_f=0.7053,
                                          err_n=d1["branching_ratio"] - 0.30, err_f=d1["background_fraction"] - 0.7053,
                                          source="local run, logs/ref_d1.log")
with open(os.path.join(EV, "fits.jsonl"), "w", newline="\n") as fh:
    for k in sorted(rows):
        fh.write(json.dumps(rows[k]) + "\n")
print(len(rows), "rows")
