"""Copy the evidence the README cites into tasks/task-393490/solution/evidence/ (task 393490, two-path version)."""
import glob
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "tasks" / "task-393490" / "solution" / "evidence"
DEST.mkdir(parents=True, exist_ok=True)

# calibration rows (parameter vectors dropped): reference, replicates, comparator, reference continued (polish)
rows = []
for p in sorted(glob.glob(str(HERE / "ref_[ab].jsonl"))) + sorted(glob.glob(str(HERE / "rep_*.jsonl"))) + \
        sorted(glob.glob(str(HERE / "cmp_*.jsonl"))):
    rows += [json.loads(l) for l in open(p) if l.strip()]
for l in open(HERE / "polish.jsonl"):
    r = json.loads(l)
    rows.append({"name": r["name"], "r": 0, "method": "ref+polish(400 L-BFGS)", "gain_pen_loglik": r["gain"],
                 "err_ln_tau_ab": r["err_ln_tau_ab"], "err_ln_tau_ba": r["err_ln_tau_ba"], "sec": r["sec"]})
with open(DEST / "calibration_runs.jsonl", "w", encoding="utf-8", newline="\n") as fh:
    for r in sorted(rows, key=lambda r: (r["name"], r["r"], r["method"])):
        fh.write(json.dumps({k: v for k, v in r.items() if k != "theta"}) + "\n")
shutil.copyfile(HERE / "se.jsonl", DEST / "standard_errors.jsonl")
shutil.copyfile(HERE / "replay_answers.json", DEST / "control_estimates.json")

# controls: merge the streams
res = {}
for p in sorted(glob.glob(str(HERE / "control_results_s*.json"))):
    res.update(json.loads(Path(p).read_text()))
(HERE / "control_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

for name in ("calibration_table.txt", "facts.txt", "naive_methods.py", "one_path_ref.py", "control_results.json",
             "runs.txt", "isolation_check.py", "isolation_check.txt"):
    if (HERE / name).exists():
        shutil.copyfile(HERE / name, DEST / name)
for stale in ("profile_scan.jsonl", "profile_table.txt", "profile_extra.jsonl"):
    if (DEST / stale).exists():
        (DEST / stale).unlink()
print(sorted(p.name for p in DEST.iterdir()))
