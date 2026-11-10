"""Working copies of the shipped files with their truth, for fits outside the verifier (never uploaded).

usage: python make_shipped.py OUT_DIR    -> OUT_DIR/hidden_1..6 and OUT_DIR/dev_1..3, each calls.csv, record.csv, truth.json
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-393445"
out = Path(sys.argv[1])
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text(encoding="utf-8"))
for ds, rec in gt.items():
    d = out / ds; d.mkdir(parents=True, exist_ok=True)
    shutil.copy(TASK / "tests" / "data" / ds / "hidden_calls.csv", d / "calls.csv")
    shutil.copy(TASK / "tests" / "data" / ds / "hidden_record.csv", d / "record.csv")
    (d / "truth.json").write_text(json.dumps(rec), encoding="utf-8")
dev = json.loads((ROOT / "dev" / "task-393445" / "dev_truth.json").read_text(encoding="utf-8"))
for ds, rec in dev.items():
    d = out / ds.replace("dataset_", "dev_"); d.mkdir(parents=True, exist_ok=True)
    for f in ("calls.csv", "record.csv"):
        shutil.copy(TASK / "environment" / "data" / ds / f, d / f)
    (d / "truth.json").write_text(json.dumps(rec), encoding="utf-8")
print(sorted(p.name for p in out.iterdir()))
