"""Stage calibration + control fits on the SHIPPED files (run after generate_data.py has written the task folder).
cal/data/hidden_<h>_k0   byte copy of tests/data/hidden_<h>/ (renamed trades.csv, record.csv) + its truth.json
cal/data/hidden_<h>_k<o> fresh realisation, seed + 1000 o (o = 1, 2, 3), via generate_data.run_one
cal/data/dev_<d>         byte copy of environment/data/dataset_<d> + truth from dev_truth.json
Writes jobs_cal.txt:  ref on k0..k3 and dev_1..3; alt_ar, alt_mmpp on k0, k1; every negative control on k0.
usage: stage_cal.py"""
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1] / "tasks" / "task-380007"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

CAL = HERE / "cal"; DATA = CAL / "data"; OUT = CAL / "out"
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
dt = json.loads((HERE / "dev_truth.json").read_text())
jobs = []
for h in range(1, 7):
    d = DATA / f"hidden_{h}_k0"; d.mkdir(parents=True, exist_ok=True)
    for b in ("trades.csv", "record.csv"):
        shutil.copyfile(TASK / "tests" / "data" / f"hidden_{h}" / f"hidden_{b}", d / b)
    (d / "truth.json").write_text(json.dumps(gt[f"hidden_{h}"], indent=1), encoding="utf-8")
    for o in (1, 2, 3):
        d = DATA / f"hidden_{h}_k{o}"
        if not (d / "truth.json").exists():
            G.run_one(f"hidden/dataset_{h}", d, o)
    for o in range(4):
        jobs.append(("ref", f"hidden_{h}_k{o}"))
    for o in (0, 1):
        jobs += [("alt_ar", f"hidden_{h}_k{o}"), ("alt_mmpp", f"hidden_{h}_k{o}")]
    for m in ("shared", "firstgen", "nobursts", "noinherit", "nolevel", "indep", "smoother_s3", "smoother_s15"):
        jobs.append((m, f"hidden_{h}_k0"))
for k in (1, 2, 3):
    d = DATA / f"dev_{k}"; d.mkdir(parents=True, exist_ok=True)
    for b in ("trades.csv", "record.csv"):
        shutil.copyfile(TASK / "environment" / "data" / f"dataset_{k}" / b, d / b)
    (d / "truth.json").write_text(json.dumps(dt[f"dataset_{k}"], indent=1), encoding="utf-8")
    jobs.append(("ref", f"dev_{k}"))
# reference and controls first (they feed the tolerance rule and the replay), alternatives last
order = {"ref": 0, "alt_ar": 2, "alt_mmpp": 2}
jobs.sort(key=lambda j: order.get(j[0], 1))
rel = lambda p: p.relative_to(HERE.parents[1]).as_posix()  # noqa: E731
(HERE / "jobs_cal.txt").write_text("".join(f"{m} {rel(DATA / t)} {rel(OUT / f'{m}_{t}.json')}\n" for m, t in jobs),
                                   encoding="utf-8")
print(len(jobs), "jobs")
