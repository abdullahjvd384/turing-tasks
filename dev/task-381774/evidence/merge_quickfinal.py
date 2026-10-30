"""Merge the quick_trial_final column (calibration_runs_quickfinal.jsonl, calibrate.py with
CALIB_ESTIMATORS=quick_trial_final, same seeds) into calibration_runs.jsonl by (spec, rep), then print the
pass rate. usage: python merge_quickfinal.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
main = [json.loads(l) for l in (HERE / "calibration_runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
new = {}
for l in (HERE / "calibration_runs_quickfinal.jsonl").read_text(encoding="utf-8").splitlines():
    if l.strip():
        r = json.loads(l)
        new[(r["spec"], r["rep"])] = r
missing = [(r["spec"], r["rep"]) for r in main if (r["spec"], r["rep"]) not in new]
assert not missing, f"{len(missing)} replicates not yet fitted, e.g. {missing[:3]}"
for r in main:
    src = new[(r["spec"], r["rep"])]
    assert src["H"] == r["H"]
    for k in ("quick_trial_final", "quick_trial_final_sec", "quick_trial_final_error"):
        if k in src:
            r[k] = src[k]
with open(HERE / "calibration_runs.jsonl", "w", encoding="utf-8", newline="\n") as fh:
    for r in main:
        fh.write(json.dumps(r) + "\n")
reps = {}
for r in main:
    reps.setdefault(r["rep"], []).append(r)
full = [v for v in reps.values() if len(v) == 6]
ok = sum(1 for v in full if all(r.get("quick_trial_final") is not None and abs(r["quick_trial_final"]) <= 0.09 for r in v))
worst = max(abs(r["quick_trial_final"]) for r in main if r.get("quick_trial_final") is not None)
errs = [r for r in main if r.get("quick_trial_final") is None]
print(f"quick_trial_final: {ok}/{len(full)} replicates pass all six at 0.09; worst |error| {worst:.3f}; "
      f"{len(errs)} failed fits")
