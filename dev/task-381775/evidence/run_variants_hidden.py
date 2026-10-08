"""Run every estimator in variants.ESTIMATORS on the actual hidden cohorts and record errors.

usage: python run_variants_hidden.py <repo_root> <out.jsonl> [estimator ...]
Appends one JSON line per (cohort, estimator); already-recorded pairs are skipped (resumable).
"""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import variants as V  # noqa: E402

names = sys.argv[3:] or list(V.ESTIMATORS)
data_root = ROOT / "tasks" / "task-381775" / "tests" / "data"
truth = json.loads((data_root / "ground_truth.json").read_text())
done = set()
if OUT.exists():
    for line in OUT.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        done.add((r["cohort"], r["estimator"]))
for cohort in sorted(truth):
    w = Path(tempfile.mkdtemp())
    for f in ("patients", "measurements"):
        shutil.copy(data_root / cohort / f"hidden_{f}.csv", w / f"{f}.csv")
    data, meas = V.load_with_meas(w)
    for name in names:
        if (cohort, name) in done:
            continue
        t0 = time.time()
        est = V.ESTIMATORS[name](data, meas)
        row = {"cohort": cohort, "estimator": name, "sec": round(time.time() - t0, 1)}
        for key in ("alpha", "slope", "treatment"):
            row[key] = round(est[key], 5)
            row[f"err_{key}"] = round(est[key] - truth[cohort][key], 5)
        with open(OUT, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{cohort} {name:15s} alpha {row['err_alpha']:+.3f} slope {row['err_slope']:+.3f} "
              f"treatment {row['err_treatment']:+.3f}  {row['sec']}s", flush=True)
    shutil.rmtree(w, ignore_errors=True)
